//! A meadow that bends.
//!
//! Each blade is a thin springy beam fixed in the ground. Wind drags on it, and as it bends it
//! offers less face to the wind. The meadow is split into small patches of ground whose blades move
//! together: a patch swings at the pace that the length, width and stiffness of its blades give, so
//! gusts run over the grass as waves. Things that roll or lie on it press it down; it springs back
//! slowly, and not at once all the way.
//!
//! Sizes and stiffness of blades are typical for meadow grasses (estimates).

use ab_math::{DVec3, Vec3};
use ab_physics::{RigidBody, Wind};

/// Air, kg/m^3.
const AIR: f32 = 1.2;

/// One blade of grass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blade {
    /// m.
    pub width: f32,
    /// Thickness that bends like the folded, ribbed blade, m.
    pub thickness: f32,
    /// Pa.
    pub stiffness: f32,
    /// kg/m^3, sap included.
    pub density: f32,
}

impl Default for Blade {
    fn default() -> Self {
        Self { width: 0.004, thickness: 0.0009, stiffness: 5.0e8, density: 750.0 }
    }
}

impl Blade {
    fn bending(&self) -> f32 {
        self.stiffness * self.width * self.thickness.powi(3) / 12.0
    }

    /// Weight of one meter, kg; the blade is hollow or grooved, so half of the box around it.
    fn heft(&self) -> f32 {
        0.5 * self.density * self.width * self.thickness
    }

    /// Swings per second of a blade of a length, m: a beam fixed at one end.
    pub fn frequency(&self, length: f32) -> f32 {
        3.516 / std::f32::consts::TAU * (self.bending() / (self.heft() * length.powi(4))).sqrt()
    }

    /// How far the blade leans in steady wind of a speed at its top, rad.
    pub fn lean(&self, length: f32, wind: f32) -> f32 {
        let push = self.push(length, wind);
        // The upright share of the blade shrinks as it leans.
        let (mut low, mut high) = (0.0_f32, 1.5_f32);
        for _ in 0..24 {
            let angle = 0.5 * (low + high);
            if push * angle.cos() > angle { low = angle } else { high = angle }
        }
        0.5 * (low + high)
    }

    /// Lean that wind would cause if the blade stayed upright, rad.
    fn push(&self, length: f32, wind: f32) -> f32 {
        // Even load on a beam: slope at the end is w l^3 / (6 EI). Blades stand close and shelter
        // each other, so the average wind they feel is about half of that at the top.
        let load = 0.5 * AIR * 1.2 * self.width * (0.5 * wind).powi(2);
        load * length.powi(3) / (6.0 * self.bending())
    }
}

/// State of one patch of ground.
#[derive(Clone, Copy, Debug, Default)]
struct Patch {
    /// Lean toward `(x, z)`, rad, and how fast it changes.
    lean: [f32; 2],
    speed: [f32; 2],
    /// How far it is pressed down, 0..1, and which way it was pushed.
    pressed: f32,
    aside: [f32; 2],
}

/// Grass over a square of ground.
#[derive(Clone, Debug)]
pub struct Meadow {
    pub blade: Blade,
    /// Average length of the blades, m.
    pub length: f32,
    corner: [f32; 2],
    cell: f32,
    count: usize,
    patches: Vec<Patch>,
    /// Seconds in which most of pressed grass stands up again.
    pub recovery: f32,
}

/// What a point of the meadow looks like now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stand {
    /// Lean toward `(x, z)`, rad.
    pub lean: [f32; 2],
    /// Share of its height that it has lost by being pressed, 0..1.
    pub pressed: f32,
}

impl Meadow {
    /// `count` by `count` patches of side `cell` m, with the lowest corner at `(x, z)`.
    pub fn new(corner: [f32; 2], cell: f32, count: usize, length: f32) -> Self {
        Self { blade: Blade::default(), length, corner, cell, count, patches: vec![Patch::default(); count * count], recovery: 40.0 }
    }

    pub fn cell(&self) -> f32 {
        self.cell
    }

    pub fn size(&self) -> f32 {
        self.cell * self.count as f32
    }

    /// Energy-weighted meadow patch center and blade-swish motion level.
    pub fn swish_activity(&self, ground_y: f32) -> (Vec3, f32) {
        let mut center = Vec3::ZERO;
        let mut sum = 0.0_f32;
        for (i, p) in self.patches.iter().enumerate() {
            let e = (p.speed[0] * p.speed[0] + p.speed[1] * p.speed[1]) * (1.0 - 0.5 * p.pressed);
            if e > 1e-5 {
                center += self.place(i) * e;
                sum += e;
            }
        }
        let avg = sum / (self.patches.len().max(1) as f32);
        let pos = if sum > 1e-5 {
            (center / sum).with_y(ground_y + 0.5 * self.length)
        } else {
            Vec3::new(self.corner[0] + 0.5 * self.size(), ground_y, self.corner[1] + 0.5 * self.size())
        };
        (pos, (avg * self.length * 1.4).min(3.0))
    }

    fn place(&self, i: usize) -> Vec3 {
        let at = |n: usize, low: f32| low + (n as f32 + 0.5) * self.cell;
        Vec3::new(at(i % self.count, self.corner[0]), self.length, at(i / self.count, self.corner[1]))
    }

    /// Lets time pass in the wind of a scene, with things that press on the grass.
    pub fn step(&mut self, dt: f32, wind: &Wind, bodies: &[RigidBody]) {
        let gale: Vec<Vec3> = (0..self.patches.len()).map(|i| wind.at(self.place(i).as_dvec3()).as_vec3()).collect();
        self.step_in(dt, &gale, bodies);
    }

    /// [`Self::step`] with the wind at the top of the grass given for each patch, by x, then z.
    pub fn step_in(&mut self, dt: f32, wind: &[Vec3], bodies: &[RigidBody]) {
        self.press(bodies);
        let pace = std::f32::consts::TAU * self.blade.frequency(self.length);
        // Blades rub on each other and stir the air: they swing only a few times.
        let damping = 2.0 * 0.12 * pace;
        let parts = (dt * pace / 0.5).ceil().max(1.0);
        let h = dt / parts;
        let rise = 1.0 - (-dt / self.recovery).exp();
        for (p, v) in self.patches.iter_mut().zip(wind) {
            for _ in 0..parts as usize {
                // Wind relative to the moving tips.
                let tip = [0, 1].map(|a| p.speed[a] * self.length * 0.7);
                let flow = [v.x - tip[0], v.z - tip[1]];
                let speed = flow[0].hypot(flow[1]);
                let push = self.blade.push(self.length, speed);
                let lean = p.lean[0].hypot(p.lean[1]);
                let upright = lean.min(1.5).cos();
                for (a, flow) in flow.iter().enumerate() {
                    let toward = if speed > 1e-4 { flow / speed } else { 0.0 };
                    let pull = pace * pace * (push * upright * toward - p.lean[a]);
                    // Half implicit, which cannot blow up.
                    p.speed[a] = (p.speed[a] + h * pull) / (1.0 + h * damping + h * h * pace * pace);
                    p.lean[a] = (p.lean[a] + h * p.speed[a]).clamp(-1.45, 1.45);
                }
            }
            p.pressed -= p.pressed * rise;
        }
    }

    fn press(&mut self, bodies: &[RigidBody]) {
        for b in bodies.iter().filter(|b| !b.is_fixed()) {
            let (low, high) = b.bounds();
            if low.y as f32 > self.length {
                continue;
            }
            let index = |v: f64, corner: f32| ((v as f32 - corner) / self.cell).floor();
            let (x0, x1) = (index(low.x, self.corner[0]), index(high.x, self.corner[0]));
            let (z0, z1) = (index(low.z, self.corner[1]), index(high.z, self.corner[1]));
            let limit = |v: f32| v.clamp(0.0, self.count as f32 - 1.0) as usize;
            if x1 < 0.0 || z1 < 0.0 || x0 >= self.count as f32 || z0 >= self.count as f32 {
                continue;
            }
            let half = (high - low) / 2.0;
            for k in limit(z0)..=limit(z1) {
                for i in limit(x0)..=limit(x1) {
                    let c = i + k * self.count;
                    let away = self.place(c).as_dvec3() - b.position;
                    // As if round: the underside rises toward the edge.
                    let r = (DVec3::new(away.x, 0.0, away.z) / half.with_y(1.0)).length();
                    if r > 1.0 {
                        continue;
                    }
                    let under = low.y as f32 + half.y as f32 * (1.0 - (1.0 - r as f32 * r as f32).sqrt());
                    let down = (1.0 - under.max(0.0) / self.length).clamp(0.0, 1.0);
                    let p = &mut self.patches[c];
                    if down > p.pressed {
                        p.pressed = down;
                        // Grass lies down the way things roll, or away from things that stand.
                        let way = if b.velocity.length() > 0.2 { b.velocity } else { away };
                        let long = way.x.hypot(way.z).max(1e-6);
                        p.aside = [(way.x / long) as f32, (way.z / long) as f32];
                    }
                }
            }
        }
    }

    fn patch(&self, i: isize, k: isize) -> Option<&Patch> {
        let n = self.count as isize;
        ((0..n).contains(&i) && (0..n).contains(&k)).then(|| &self.patches[(i + k * n) as usize])
    }

    /// How the grass stands at a place, m, blended between patches. Upright outside the meadow.
    pub fn at(&self, x: f32, z: f32) -> Stand {
        let (gx, gz) = ((x - self.corner[0]) / self.cell - 0.5, (z - self.corner[1]) / self.cell - 0.5);
        let (i, k) = (gx.floor(), gz.floor());
        let (tx, tz) = (gx - i, gz - k);
        let mut out = Stand::default();
        for (di, dk, share) in [(0, 0, (1.0 - tx) * (1.0 - tz)), (1, 0, tx * (1.0 - tz)), (0, 1, (1.0 - tx) * tz), (1, 1, tx * tz)] {
            let n = self.count as isize;
            let (i, k) = ((i as isize + di).clamp(0, n - 1), (k as isize + dk).clamp(0, n - 1));
            if let Some(p) = self.patch(i, k) {
                for a in 0..2 {
                    // Pressed grass lies nearly flat.
                    out.lean[a] += share * (p.lean[a] * (1.0 - p.pressed) + 1.35 * p.aside[a] * p.pressed);
                }
                out.pressed += share * p.pressed;
            }
        }
        out
    }

    /// [`Self::at`], but beyond its edges the meadow repeats, without what was pressed. For grass so far
    /// away that nobody sees the repeats.
    pub fn at_or_like(&self, x: f32, z: f32) -> Stand {
        let side = self.size();
        let (u, v) = ((x - self.corner[0]) / side, (z - self.corner[1]) / side);
        if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
            return self.at(x, z);
        }
        // Mirrored, so that the edges fit together.
        let fold = |t: f32| 1.0 - (t.rem_euclid(2.0) - 1.0).abs();
        let mut s = self.at(self.corner[0] + fold(u) * side, self.corner[1] + fold(v) * side);
        s.lean = s.lean.map(|l| l * (1.0 - s.pressed));
        s.pressed = 0.0;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_math::DQuat;
    use ab_physics::material::MILD_STEEL;
    use ab_physics::Shape;

    #[test]
    fn blades_swing_and_lean_as_beams_do() {
        let b = Blade::default();
        // Tall grass sways a few times a second, and four times slower at twice the length.
        let f = b.frequency(0.4);
        assert!((0.8..5.0).contains(&f), "{f}");
        assert!((b.frequency(0.2) / f - 4.0).abs() < 0.01);
        let lean = [1.0, 3.0, 6.0, 12.0].map(|v| b.lean(0.35, v).to_degrees());
        println!("{f} Hz, {lean:?} degrees");
        assert!(lean[0] < 8.0 && lean[2] > 15.0 && lean[3] < 88.0);
        assert!(lean.windows(2).all(|w| w[1] > w[0]));
        // Short lawns hardly move.
        assert!(b.lean(0.06, 6.0).to_degrees() < 2.0);
    }

    #[test]
    fn a_patch_settles_at_the_lean_of_its_blades_and_swings_back() {
        let mut m = Meadow::new([0.0; 2], 0.25, 4, 0.35);
        let wind = vec![Vec3::X * 5.0; 16];
        for _ in 0..600 {
            m.step_in(1.0 / 60.0, &wind, &[]);
        }
        let want = m.blade.lean(0.35, 5.0);
        let lean = m.at(0.5, 0.5).lean;
        assert!((lean[0] - want).abs() < 0.02 && lean[1].abs() < 1e-3, "{lean:?} {want}");
        // Let go, it swings through the upright at its own pace.
        let calm = vec![Vec3::ZERO; 16];
        let mut crossed = Vec::new();
        let mut before = lean[0];
        for i in 0..240 {
            m.step_in(1.0 / 240.0, &calm, &[]);
            let now = m.at(0.5, 0.5).lean[0];
            if before * now < 0.0 {
                crossed.push(i as f32 / 240.0);
            }
            before = now;
        }
        let pace = 0.5 / (crossed[1] - crossed[0]);
        assert!((pace / m.blade.frequency(0.35) - 1.0).abs() < 0.12, "{pace} {}", m.blade.frequency(0.35));
    }

    #[test]
    fn a_ball_leaves_a_trail_that_fades() {
        let mut m = Meadow::new([-2.0, -2.0], 0.2, 20, 0.3);
        let mut ball = RigidBody::new(Shape::Sphere { radius: 0.4 }, MILD_STEEL, DVec3::new(0.0, 0.4, 0.0), DQuat::IDENTITY);
        ball.velocity = DVec3::X * 2.0;
        m.step(1.0 / 60.0, &Wind::calm(), std::slice::from_ref(&ball));
        let under = m.at(0.0, 0.0);
        assert!(under.pressed > 0.8 && under.lean[0] > 0.9 && m.at(1.5, 1.5).pressed == 0.0, "{under:?}");
        for _ in 0..60 * 90 {
            m.step(1.0 / 60.0, &Wind::calm(), &[]);
        }
        assert!(m.at(0.0, 0.0).pressed < 0.15);
    }
}
