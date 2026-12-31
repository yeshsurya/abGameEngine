//! Open sea: wind waves and the things that float on them.
//!
//! The surface is a sum of deep-water waves whose heights follow the Pierson-Moskowitz spectrum of a
//! fully developed sea, so one number, the wind speed, sets a believable swell. Each wave moves at
//! the speed physics gives it (frequency squared = gravity times wave number) and water circles as
//! it does under real waves (Gerstner waves).
//!
//! Source: Pierson & Moskowitz (1964), with constants 8.1e-3 and 0.74 and the wind measured 19.5 m
//! above the water.
//!
//! The sea pushes floating bodies, but bodies do not disturb the sea: no wakes. Use
//! [`crate::Water`] for that. Drag is an estimate for blunt shapes.

use ab_math::gravity::world_gravity::EARTH;
use ab_math::DVec3;

use crate::rigid::RigidBody;
use crate::water::DENSITY;

/// Drag coefficient of a blunt body (estimate).
const DRAG: f64 = 1.0;
/// Energy a bobbing body loses by making waves, 1/s of the water it displaces (estimate).
const WAVE_LOSS: f64 = 0.7;

/// One train of waves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wave {
    /// Direction of travel times wave number, rad/m, as `(x, z)`.
    pub number: [f64; 2],
    /// Height above the mean, m.
    pub amplitude: f64,
    pub phase: f64,
}

impl Wave {
    fn size(&self) -> f64 {
        self.number[0].hypot(self.number[1])
    }

    /// Angular frequency in deep water, rad/s, for a gravity in m/s^2.
    pub fn frequency(&self, gravity: f64) -> f64 {
        (gravity * self.size()).sqrt()
    }
}

/// Sea level is `level`; `+Y` is up.
#[derive(Clone, Debug)]
pub struct Sea {
    pub waves: Vec<Wave>,
    pub level: f64,
    pub time: f64,
    /// How far water moves sideways compared to a real wave, 0..1. Lower is smoother.
    pub choppiness: f64,
    /// m/s^2; change it with [`Self::set_gravity`].
    gravity: f64,
    /// Surface around each body: heights, slopes and water velocity on a 3 by 3 grid.
    patches: Vec<Option<[Spot; 9]>>,
    /// While the sea answers to a new wind: amplitude each wave is going to, and seconds left.
    change: Option<(Vec<f64>, f64)>,
}

/// The surface at one place.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spot {
    pub height: f64,
    pub normal: DVec3,
    /// Water velocity at the surface.
    pub velocity: DVec3,
    /// How much the surface is squeezed together sideways, 0..1 and more; crests break near 1.
    pub squeeze: f64,
}

impl Spot {
    fn mix(a: Self, b: Self, t: f64) -> Self {
        Self {
            height: a.height + (b.height - a.height) * t,
            normal: a.normal.lerp(b.normal, t),
            velocity: a.velocity.lerp(b.velocity, t),
            squeeze: a.squeeze + (b.squeeze - a.squeeze) * t,
        }
    }
}

impl Sea {
    pub fn calm(level: f64) -> Self {
        Self { waves: Vec::new(), level, time: 0.0, choppiness: 0.8, gravity: EARTH, patches: Vec::new(), change: None }
    }

    /// Fully developed sea for a wind in m/s blowing toward `(x, z)`, made of `count` waves.
    /// The same `seed` gives the same sea.
    pub fn from_wind(level: f64, wind: f64, toward: [f64; 2], count: usize, seed: u32) -> Self {
        Self::with_gravity(EARTH, level, wind, toward, count, seed)
    }

    /// [`Self::from_wind`] on another world. Weaker gravity gives higher, longer, slower waves.
    pub fn with_gravity(gravity: f64, level: f64, wind: f64, toward: [f64; 2], count: usize, seed: u32) -> Self {
        let g = gravity.max(0.01);
        let mut sea = Self { gravity: g, ..Self::calm(level) };
        if wind <= 0.0 || count == 0 {
            return sea;
        }
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        // Energy of all waves slower than w is a/(4b) g^2/w0^4 exp(-b (w0/w)^4). Inverting it
        // splits the sea into waves of equal energy, dense near the peak.
        let (alpha, beta, w0) = (8.1e-3, 0.74, g / wind);
        let total = alpha * g * g / (4.0 * beta * w0.powi(4));
        let heading = toward[1].atan2(toward[0]);
        for i in 0..count {
            let share = (i as f64 + 0.3 + 0.4 * random()) / count as f64;
            let w = w0 * (-beta / share.ln()).powf(0.25);
            // Waves fan out around the wind, most of them within 45 degrees.
            let spread = (2.0 * random() - 1.0).clamp(-0.98, 0.98).asin() * 0.75;
            let k = w * w / g;
            sea.waves.push(Wave {
                number: [(heading + spread).cos() * k, (heading + spread).sin() * k],
                amplitude: (2.0 * total / count as f64).sqrt(),
                phase: random() * std::f64::consts::TAU,
            });
        }
        sea
    }

    /// Lets another wind take over within `over` seconds: its waves grow while the present ones die
    /// down. Real seas take hours.
    pub fn change_wind(&mut self, wind: f64, toward: [f64; 2], count: usize, over: f64, seed: u32) {
        if let Some((goals, _)) = self.change.take() {
            // Still changing: keep only what was to stay.
            let mut keep = goals.iter().map(|g| *g > 0.0);
            self.waves.retain(|_| keep.next().unwrap_or(true));
        }
        let new = Self::with_gravity(self.gravity, self.level, wind, toward, count, seed);
        let mut goals = vec![0.0; self.waves.len()];
        for mut w in new.waves {
            goals.push(w.amplitude);
            w.amplitude = 0.0;
            self.waves.push(w);
        }
        self.change = Some((goals, over.max(0.1)));
    }

    /// Changes how fast the present waves move. Their height stays until the next
    /// [`Self::change_wind`].
    pub fn set_gravity(&mut self, gravity: f64) {
        let gravity = gravity.max(0.01);
        if gravity == self.gravity {
            return;
        }
        for w in &mut self.waves {
            // Keeps each wave where it is now.
            w.phase += (w.frequency(gravity) - w.frequency(self.gravity)) * self.time;
        }
        self.gravity = gravity;
    }

    fn settle(&mut self, h: f64) {
        let Some((goals, left)) = &mut self.change else { return };
        let share = (h / *left).min(1.0);
        for (w, goal) in self.waves.iter_mut().zip(goals.iter()) {
            w.amplitude += (goal - w.amplitude) * share;
        }
        *left -= h;
        if *left <= 0.0 {
            self.waves.retain(|w| w.amplitude > 1e-6);
            self.change = None;
        }
    }

    /// Height of the surface at a body, if it is near the water.
    pub(crate) fn surface_near(&self, body: usize) -> Option<f64> {
        self.patches.get(body)?.as_ref().map(|p| p[4].height)
    }

    /// Mean height of the highest third of waves, m.
    pub fn significant_height(&self) -> f64 {
        4.0 * self.waves.iter().map(|w| w.amplitude * w.amplitude / 2.0).sum::<f64>().sqrt()
    }

    /// Where the water that rests at `(x, z)` is now, with the surface there.
    pub fn surface(&self, x: f64, z: f64) -> (DVec3, Spot) {
        self.surface_at_scale(x, z, 0.0)
    }

    /// [`Self::surface`] without the waves that points `spacing` apart cannot show.
    pub fn surface_at_scale(&self, x: f64, z: f64, spacing: f64) -> (DVec3, Spot) {
        let mut p = DVec3::new(x, self.level, z);
        let mut velocity = DVec3::ZERO;
        // Slopes of the displaced position along x and z.
        let (mut dx, mut dz) = (DVec3::X, DVec3::Z);
        for w in &self.waves {
            let [kx, kz] = w.number;
            let k = w.size();
            let shown = if spacing > 0.0 {
                (std::f64::consts::TAU / (k * spacing) / 3.0 - 1.0).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if shown == 0.0 {
                continue;
            }
            let amplitude = w.amplitude * shown;
            let frequency = w.frequency(self.gravity);
            let (sin, cos) = (kx * x + kz * z - frequency * self.time + w.phase).sin_cos();
            // Very steep waves would loop over themselves.
            let side = self.choppiness * amplitude / k;
            let (sx, sz) = (kx * side, kz * side);
            p += DVec3::new(-sx * sin, amplitude * cos, -sz * sin);
            velocity += DVec3::new(sx * cos, amplitude * sin, sz * cos) * frequency;
            dx += DVec3::new(-sx * cos, -amplitude * sin, -sz * cos) * kx;
            dz += DVec3::new(-sx * cos, -amplitude * sin, -sz * cos) * kz;
        }
        let normal = dz.cross(dx).normalize_or(DVec3::Y);
        let squeeze = 1.0 - (dx.x * dz.z - dx.z * dz.x);
        (p, Spot { height: p.y, normal, velocity, squeeze })
    }

    /// The surface straight above or below a point.
    pub fn at(&self, x: f64, z: f64) -> Spot {
        let (mut rx, mut rz) = (x, z);
        for _ in 0..3 {
            let (p, _) = self.surface(rx, rz);
            rx += x - p.x;
            rz += z - p.z;
        }
        self.surface(rx, rz).1
    }

    /// Moves time on and pushes bodies. `refresh` looks the surface up again; between times it
    /// is taken as still, which is accurate enough for a few milliseconds.
    pub(crate) fn carry(&mut self, h: f64, refresh: bool, bodies: &mut [RigidBody]) {
        self.time += h;
        self.settle(h);
        if refresh || self.patches.len() != bodies.len() {
            let highest: f64 = self.waves.iter().map(|w| w.amplitude).sum();
            self.patches = bodies
                .iter()
                .map(|b| {
                    let r = b.reach();
                    (!b.is_fixed() && b.position.y - r < self.level + highest).then(|| {
                        std::array::from_fn(|i| {
                            let (i, j) = ((i % 3) as f64 - 1.0, (i / 3) as f64 - 1.0);
                            self.at(b.position.x + i * r, b.position.z + j * r)
                        })
                    })
                })
                .collect();
        }
        for (b, patch) in bodies.iter_mut().zip(&self.patches) {
            if let Some(patch) = patch {
                float(b, patch, self.gravity, h);
            }
        }
    }
}

/// Buoyancy and drag on one body.
fn float(b: &mut RigidBody, patch: &[Spot; 9], g: f64, h: f64) {
    let r = b.reach();
    let count = b.samples().len() as f64;
    let part = b.volume() / count;
    let size = part.cbrt();
    // Front area of the whole body, shared out.
    let area = b.volume().powf(2.0 / 3.0) / count;
    let (mut impulse, mut twist, mut wet) = (DVec3::ZERO, DVec3::ZERO, 0.0);
    for s in b.samples() {
        let arm = b.rotation * *s;
        let p = b.position + arm;
        let (u, v) = ((arm.x / r + 1.0).clamp(0.0, 2.0), (arm.z / r + 1.0).clamp(0.0, 2.0));
        let (i, j) = ((u as usize).min(1), (v as usize).min(1));
        let row = |j: usize| Spot::mix(patch[j * 3 + i], patch[j * 3 + i + 1], u - i as f64);
        let spot = Spot::mix(row(j), row(j + 1), v - j as f64);
        let under = ((spot.height - p.y) / size + 0.5).clamp(0.0, 1.0);
        if under <= 0.0 {
            continue;
        }
        wet += under / count;
        // Pressure rises at right angles to the surface.
        let lift = spot.normal / spot.normal.y.max(0.3) * (DENSITY * g * part * under);
        let slip = spot.velocity - b.velocity_at(p);
        let drag = slip * (0.5 * DENSITY * DRAG * area * slip.length() + WAVE_LOSS * DENSITY * part) * under;
        impulse += (lift + drag) * h;
        twist += arm.cross((lift + drag) * h);
    }
    if wet == 0.0 {
        return;
    }
    // Water that must move along makes a light body harder to start (added mass, about half the
    // displaced water).
    let added = 0.5 * DENSITY * b.volume() * wet;
    let slow = b.mass / (b.mass + added);
    let gravity = DVec3::Y * (g * b.mass * h);
    let (dv, dw) = b.response((impulse - gravity) * slow + gravity, twist * slow);
    b.wake();
    b.velocity += dv;
    b.spin += dw;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::{PhysicsWorld, Shape};
    use ab_math::DQuat;

    #[test]
    fn wind_sets_wave_height_and_length() {
        for wind in [6.0, 10.0, 15.0] {
            let sea = Sea::from_wind(0.0, wind, [1.0, 0.0], 64, 3);
            // 0.0214 U^2 for a fully developed sea.
            let want = 0.0214 * wind * wind;
            assert!((sea.significant_height() / want - 1.0).abs() < 0.03, "{} vs {want}", sea.significant_height());
            // Half of the energy lies near the spectral peak, 0.877 g / U.
            let peak = 0.877 * EARTH / wind;
            let middle = sea.waves[32].frequency(EARTH);
            assert!((middle / peak - 1.0).abs() < 0.25, "{middle} vs {peak}");
        }
    }

    #[test]
    fn a_new_wind_takes_over() {
        let mut sea = Sea::from_wind(0.0, 5.0, [1.0, 0.0], 16, 1);
        sea.change_wind(12.0, [0.0, 1.0], 16, 10.0, 2);
        let mut before = sea.significant_height();
        for i in 0..1100 {
            sea.carry(0.01, false, &mut []);
            let now = sea.significant_height();
            assert!((now - before).abs() < 0.02, "{i}");
            before = now;
        }
        assert_eq!(sea.waves.len(), 16);
        assert!((sea.significant_height() / (0.0214 * 144.0) - 1.0).abs() < 0.04);
    }

    #[test]
    fn the_surface_is_consistent() {
        let mut sea = Sea::from_wind(1.0, 8.0, [0.6, 0.8], 24, 9);
        sea.time = 12.3;
        let (p, spot) = sea.surface(3.0, -2.0);
        // Looking the height up from above finds the same place.
        assert!((sea.at(p.x, p.z).height - p.y).abs() < 2e-3);
        // The normal is at right angles to the surface.
        let e = 1e-3;
        for (q, _) in [sea.surface(3.0 + e, -2.0), sea.surface(3.0, -2.0 + e)] {
            assert!((q - p).normalize().dot(spot.normal).abs() < 2e-3);
        }
        // Velocity is the change of position.
        sea.time += e;
        let moved = (sea.surface(3.0, -2.0).0 - p) / e;
        assert!(moved.distance(spot.velocity) < 5e-3);
    }

    #[test]
    fn bodies_float_as_deep_as_their_density_says() {
        for density in [250.0, 500.0, 900.0] {
            let mut world = PhysicsWorld::with_sea(Sea::calm(0.0));
            let half = 0.2;
            let tilt = DQuat::from_rotation_x(0.2);
            let shape = Shape::Cuboid { half: DVec3::splat(half) };
            let body = RigidBody::new(shape, MILD_STEEL, DVec3::Y * 0.3, tilt).with_density(density);
            world.add_body(body);
            for _ in 0..2400 {
                world.step(1.0 / 60.0);
            }
            let b = &world.rigid.bodies[0];
            // Half-density cubes settle tilted, so compare the volume under water instead.
            let part = b.volume() / b.samples().len() as f64;
            let under: f64 = b
                .samples()
                .iter()
                .map(|s| (0.5 - (b.position + b.rotation * *s).y / part.cbrt()).clamp(0.0, 1.0) * part)
                .sum();
            assert!((under * DENSITY / b.mass - 1.0).abs() < 0.03, "{density}: {under}");
            assert!(b.velocity.length() < 0.05, "{density}: {}", b.velocity);
        }
        // Steel sinks, and drag stops it from speeding up for ever.
        let mut world = PhysicsWorld::with_sea(Sea::calm(0.0));
        let radius = 0.1;
        world.add_body(RigidBody::new(Shape::Sphere { radius }, MILD_STEEL, DVec3::ZERO, DQuat::IDENTITY));
        for _ in 0..300 {
            world.step(1.0 / 60.0);
        }
        let b = &world.rigid.bodies[0];
        let area = b.volume().powf(2.0 / 3.0);
        let terminal = (2.0 * (b.mass - DENSITY * b.volume()) * EARTH / (DENSITY * DRAG * area)).sqrt();
        assert!((-b.velocity.y / terminal - 1.0).abs() < 0.12, "{} vs {terminal}", b.velocity.y);
    }

    #[test]
    fn floating_things_ride_the_waves() {
        let mut world = PhysicsWorld::with_sea(Sea::from_wind(0.0, 9.0, [1.0, 0.0], 24, 5));
        let shape = Shape::Cuboid { half: DVec3::new(0.5, 0.15, 0.4) };
        world.add_body(RigidBody::new(shape, MILD_STEEL, DVec3::ZERO, DQuat::IDENTITY).with_density(400.0));
        for i in 0..1800 {
            world.step(1.0 / 60.0);
            let b = &world.rigid.bodies[0];
            let sea = world.sea.as_ref().unwrap();
            let above = b.position.y - sea.at(b.position.x, b.position.z).height;
            assert!(i < 120 || above.abs() < 0.45, "{i}: {above}");
            assert!(b.velocity.length() < 8.0 && b.spin.length() < 12.0);
        }
    }
}
