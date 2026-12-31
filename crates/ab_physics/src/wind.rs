//! Wind that everything in a scene shares.
//!
//! The average wind grows with height by the logarithmic law, from standstill at the ground, and
//! depends on how rough the land is. Gusts ride on it: a frozen pattern of swirls of all sizes that
//! blows past, as real turbulence nearly does. Near walls, an [`AirFlow`] can take over.
//!
//! Sources:
//! - Roughness of land and sea: Davenport's classes as updated by Wieringa.
//! - Gust strength along, across and up in the ratio 1 : 0.8 : 0.5 (IEC 61400-1), spread over sizes
//!   by von Karman's spectrum.
//!
//! The strength along the wind, 2.5 times the friction speed, is the usual rule for flat land.

use std::sync::Arc;

use ab_math::{DVec3, Vec3};

use crate::firewind::{Break, FireAir, Land, Plume};
use crate::rigid::RigidBody;
use crate::sky::AirMap;
use crate::tunnel::AirFlow;

/// How rough the ground is: height at which the average wind would stop, m.
pub mod roughness {
    pub const OPEN_SEA: f64 = 0.0002;
    pub const SNOW: f64 = 0.005;
    pub const GRASS: f64 = 0.03;
    pub const LOW_CROPS: f64 = 0.1;
    pub const TALL_CROPS: f64 = 0.25;
    pub const PARKLAND: f64 = 0.5;
    pub const SUBURB: f64 = 1.0;
    pub const CITY: f64 = 2.0;
}

/// Weather stations measure at this height, m.
const STATION: f64 = 10.0;
const VON_KARMAN: f64 = 0.4;
/// Gusts along, across and up, against those along.
const SHARES: [f64; 3] = [1.0, 0.8, 0.5];
/// Size of the largest swirls, m.
const LARGEST: f64 = 25.0;
const SWIRLS: usize = 40;

/// One wave of the gust pattern: direction and size as a wave number, flow, and phase. The flow is
/// at right angles to the wave number, so air does not pile up. Axes: along, up, across the wind.
#[derive(Clone, Copy, Debug)]
struct Swirl {
    number: DVec3,
    flow: DVec3,
    phase: f64,
}

/// Air of a [`crate::Sky`] between two of its moments, with its rising and sinking parts.
#[derive(Clone, Debug)]
pub struct Aloft {
    pub past: Arc<AirMap>,
    pub next: Arc<AirMap>,
    /// 0 for the past moment, 1 for the next.
    pub blend: f32,
}

impl Aloft {
    /// Air that stays as it is.
    pub fn still(map: AirMap) -> Self {
        let map = Arc::new(map);
        Self { past: map.clone(), next: map, blend: 0.0 }
    }

    pub fn at(&self, p: Vec3) -> Vec3 {
        self.past.at(p).lerp(self.next.at(p), self.blend)
    }
}

/// Wind over level ground at height zero.
#[derive(Clone, Debug)]
pub struct Wind {
    /// Average speed 10 m above the ground, m/s.
    pub speed: f64,
    /// Where it blows to, as `(x, z)`.
    pub toward: [f64; 2],
    /// See [`roughness`].
    pub roughness: f64,
    /// Strength of the gusts: 0 for none, 1 for what is usual over such ground.
    pub gustiness: f64,
    /// Simulated air around obstacles; the wind blows into it and is replaced by it inside.
    pub flow: Option<AirFlow>,
    /// The air of a simulated sky, which then replaces the average wind at every height; see
    /// [`Self::follow_sky`].
    pub aloft: Option<Aloft>,
    /// Hills. Heights in [`Self::at`] are then taken from the ground there.
    pub land: Option<Arc<Land>>,
    /// Walls that keep the wind off.
    pub breaks: Vec<Break>,
    /// Air that fires set in motion; see [`Self::burn`].
    pub fires: FireAir,
    pub time: f64,
    /// How far the gust pattern has blown.
    carried: DVec3,
    swirls: Vec<Swirl>,
}

impl Wind {
    /// Wind of `speed` m/s (at 10 m) toward `(x, z)` over ground of a [`roughness`]. The same seed
    /// gives the same gusts.
    pub fn new(speed: f64, toward: [f64; 2], roughness: f64, seed: u32) -> Self {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1).max(1);
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f64::from(state) / f64::from(u32::MAX)
        };
        // Sizes evenly spread by ratio, from the largest swirls down to half a meter around.
        let (low, high) = (0.15 / LARGEST, 14.0_f64);
        let ratio = (high / low).powf(1.0 / SWIRLS as f64);
        let mut swirls = Vec::with_capacity(SWIRLS);
        let mut energy = DVec3::ZERO;
        for i in 0..SWIRLS {
            let k = low * ratio.powf(i as f64 + random());
            let up = 2.0 * random() - 1.0;
            let (sin, cos) = (random() * std::f64::consts::TAU).sin_cos();
            let flat = (1.0 - up * up).sqrt();
            let n = DVec3::new(flat * cos, up, flat * sin);
            let (a, b) = n.any_orthonormal_pair();
            let (sin, cos) = (random() * std::f64::consts::TAU).sin_cos();
            let x = k * LARGEST;
            // Energy per octave: wave number times von Karman's spectrum.
            let strength = (x * x.powi(4) / (1.0 + x * x).powf(17.0 / 6.0)).sqrt();
            let flow = (a * cos + b * sin) * strength;
            energy += flow * flow * 0.5;
            swirls.push(Swirl { number: n * k, flow, phase: random() * std::f64::consts::TAU });
        }
        // Scale each axis to its share. Squeezing the pattern the other way keeps it free of
        // sources.
        let scale = DVec3::new(SHARES[0], SHARES[2], SHARES[1]) / DVec3::new(energy.x, energy.y, energy.z).powf(0.5);
        let middle = (scale.x * scale.y * scale.z).cbrt();
        for s in &mut swirls {
            s.flow *= scale;
            s.number *= middle / scale;
        }
        Self {
            speed,
            toward,
            roughness,
            gustiness: 1.0,
            flow: None,
            aloft: None,
            land: None,
            breaks: Vec::new(),
            fires: FireAir::default(),
            time: 0.0,
            carried: DVec3::ZERO,
            swirls,
        }
    }

    /// Still air. Things in it still feel drag as they move.
    pub fn calm() -> Self {
        Self::new(0.0, [1.0, 0.0], roughness::GRASS, 1)
    }

    /// Unit vector the wind blows along.
    pub fn direction(&self) -> DVec3 {
        DVec3::new(self.toward[0], 0.0, self.toward[1]).normalize_or(DVec3::X)
    }

    /// Average speed at a height, m/s.
    pub fn speed_at(&self, height: f64) -> f64 {
        let law = |z: f64| ((z.max(0.0) + self.roughness) / self.roughness).ln();
        self.speed * law(height.min(600.0)) / law(STATION)
    }

    /// Usual strength of gusts along the wind (standard deviation), m/s.
    pub fn gust_strength(&self) -> f64 {
        let friction = VON_KARMAN * self.speed / ((STATION + self.roughness) / self.roughness).ln();
        2.5 * friction * self.gustiness
    }

    /// Sets the speed and direction from a measurement at some height, for example in an
    /// [`crate::Sky`].
    pub fn follow(&mut self, velocity: DVec3, height: f64) {
        let speed = velocity.x.hypot(velocity.z);
        if speed > 1e-3 {
            self.toward = [velocity.x / speed, velocity.z / speed];
        }
        let law = |z: f64| ((z + self.roughness) / self.roughness).ln();
        self.speed = speed * law(STATION) / law(height.max(1.0));
    }

    /// Takes over the air of a sky, up and down included. Speed, direction and gusts near the ground
    /// follow it around a place.
    pub fn follow_sky(&mut self, air: Aloft, around: DVec3) {
        let height = f64::from(air.next.lowest());
        let v = air.at(around.with_y(height).as_vec3());
        self.follow(v.with_y(0.0).as_dvec3(), height);
        self.aloft = Some(air);
    }

    /// Average wind at a point: that of the sky, slowed near the ground, or the same everywhere.
    fn mean(&self, p: DVec3) -> DVec3 {
        let height = p.y.max(0.0);
        let Some(air) = &self.aloft else { return self.direction() * self.speed_at(height) };
        let lowest = f64::from(air.next.lowest());
        let v = air.at(p.with_y(height).as_vec3()).as_dvec3();
        if height >= lowest {
            return v;
        }
        let law = |z: f64| ((z + self.roughness) / self.roughness).ln();
        let share = law(height) / law(lowest);
        DVec3::new(v.x * share, v.y, v.z * share)
    }

    /// Wind over open ground, leaving out [`Self::flow`].
    pub fn open(&self, p: DVec3) -> DVec3 {
        let ahead = self.direction();
        let across = DVec3::new(-ahead.z, 0.0, ahead.x);
        let height = p.y.max(0.0);
        let mean = self.mean(p);
        // Gusts made by the ground die out within a kilometer or so.
        let strength = self.gust_strength() * (1.0 - height / 1500.0).max(0.15);
        if strength <= 0.0 {
            return mean;
        }
        let q = p - self.carried;
        let q = DVec3::new(q.dot(ahead), q.y, q.dot(across));
        let gust: DVec3 = self.swirls.iter().map(|s| s.flow * (s.number.dot(q) + s.phase).cos()).sum();
        // The ground stops swirls that reach it: sideways late, up and down early.
        let flat = (height / (height + 4.0 * self.roughness)).min(1.0);
        let up = height / (height + 2.0);
        mean + (ahead * gust.x * flat + across * gust.z * flat + DVec3::Y * gust.y * up) * strength
    }

    /// Air velocity at a point, m/s, with hills, walls and the pull of fires, but without the hot air that rises over them.
    pub fn at(&self, p: DVec3) -> DVec3 {
        if self.land.is_none() && self.breaks.is_empty() && self.fires.is_still() {
            return self.around(p);
        }
        let q = self.above_ground(p);
        let v = self.over_land(q);
        if self.fires.is_still() { v } else { v + (self.fires.inflow(q, None) + self.fires.swirl(q)).as_dvec3() }
    }

    /// A point with its height taken from the ground below it.
    pub fn above_ground(&self, p: DVec3) -> DVec3 {
        self.land.as_ref().map_or(p, |l| p - DVec3::Y * f64::from(l.height(p.x as f32, p.z as f32)))
    }

    /// Wind without that of fires, by height above ground.
    fn over_land(&self, q: DVec3) -> DVec3 {
        let mut v = self.around(q);
        let (x, z, up) = (q.x as f32, q.z as f32, q.y.max(0.0) as f32);
        if let Some(l) = &self.land {
            // Hills shape the lower air most.
            let near = (1.0 - up / 80.0).clamp(0.0, 1.0);
            let share = f64::from(1.0 + (l.share(x, z) - 1.0) * near);
            (v.x, v.z) = (v.x * share, v.z * share);
            let [a, b] = l.slope(x, z);
            v.y += (v.x * f64::from(a) + v.z * f64::from(b)) * f64::from(near);
        }
        if !self.breaks.is_empty() {
            let way = self.direction().as_vec3();
            let share: f32 = self.breaks.iter().map(|b| b.share(x, z, up, way)).product();
            (v.x, v.z) = (v.x * f64::from(share), v.z * f64::from(share));
        }
        v
    }

    /// Wind that drives a grass fire at a place on the ground, as if measured 10 m up: with hills, walls, and the pull of
    /// all other fires. The measured speeds of grass fires already hold their own pull.
    pub fn at_grass_fire(&self, p: DVec3, group: u32) -> DVec3 {
        let q = self.above_ground(p).with_y(STATION);
        let mut v = self.open(q);
        let (x, z) = (q.x as f32, q.z as f32);
        let way = self.direction().as_vec3();
        let share = self.land.as_ref().map_or(1.0, |l| l.share(x, z)) * self.breaks.iter().map(|b| b.share(x, z, 1.0, way)).product::<f32>();
        v *= f64::from(share);
        v + self.fires.inflow(q.with_y(1.5), Some(group)).as_dvec3() * 1.5
    }

    /// Tells the wind what burns now, and lets fire whirls form and move.
    pub fn burn(&mut self, dt: f64, plumes: Vec<Plume>) {
        let mut fires = std::mem::take(&mut self.fires);
        fires.plumes = plumes;
        fires.step(dt as f32, &|p| self.over_land(p));
        self.fires = fires;
    }

    /// Wind around obstacles in the simulated air, or over open ground.
    fn around(&self, p: DVec3) -> DVec3 {
        let Some((inside, share)) = self.flow.as_ref().and_then(|f| f.at(p.as_vec3())) else {
            return self.open(p);
        };
        if share >= 1.0 {
            return inside.as_dvec3();
        }
        self.open(p).lerp(inside.as_dvec3(), f64::from(share))
    }

    /// [`Self::at`] in single precision.
    pub fn at_point(&self, p: Vec3) -> Vec3 {
        self.at(p.as_dvec3()).as_vec3()
    }

    /// Lets time pass. Fixed bodies block the simulated air, if there is any.
    pub fn step(&mut self, dt: f64, bodies: &[RigidBody]) {
        self.time += dt;
        // Swirls travel with the wind at the height where most of them live.
        self.carried += self.direction() * self.speed_at(STATION) * dt;
        if let Some(mut flow) = self.flow.take() {
            flow.step(dt as f32, bodies, &|p| self.open(p.as_dvec3()).as_vec3());
            self.flow = Some(flow);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_grows_with_height() {
        let over = |roughness| Wind::new(10.0, [1.0, 0.0], roughness, 1);
        for r in [roughness::OPEN_SEA, roughness::GRASS, roughness::SUBURB] {
            let w = over(r);
            assert!((w.speed_at(10.0) - 10.0).abs() < 1e-9 && w.speed_at(0.0) == 0.0);
        }
        // ln(100 / 0.03) / ln(10 / 0.03) = 1.396.
        assert!((over(roughness::GRASS).speed_at(100.0) - 13.96).abs() < 0.02);
        // A town slows the wind at head height far more than the sea does.
        assert!(over(roughness::SUBURB).speed_at(1.7) < 0.55 * over(roughness::OPEN_SEA).speed_at(1.7));
        let mut w = over(roughness::GRASS);
        w.follow(DVec3::new(0.0, 0.0, 13.96), 100.0);
        assert!((w.speed - 10.0).abs() < 0.02 && w.toward == [0.0, 1.0]);
    }

    #[test]
    fn gusts_have_the_strength_of_the_standard() {
        let mut w = Wind::new(10.0, [0.6, 0.8], roughness::GRASS, 5);
        let (ahead, across) = (w.direction(), DVec3::new(-0.8, 0.0, 0.6));
        let (mut sum, mut square, mut n) = (DVec3::ZERO, DVec3::ZERO, 0.0);
        for i in 0..60 {
            // Many places far apart, so that all swirls are seen.
            for j in 0..100 {
                let p = DVec3::new(f64::from(j % 10) * 173.0, 40.0, f64::from(j / 10) * 211.0);
                let v = w.at(p);
                let v = DVec3::new(v.dot(ahead), v.y, v.dot(across));
                sum += v;
                square += v * v;
                n += 1.0;
            }
            w.step(1.0 + f64::from(i % 7), &[]);
        }
        let mean = sum / n;
        let spread = (square / n - mean * mean).powf(0.5);
        // Gustiness 1 / ln(z / z0) = 17 % at the station.
        let along = 10.0 / (10.03_f64 / 0.03).ln();
        assert!((mean.x - w.speed_at(40.0)).abs() < 0.4 && mean.z.abs() < 0.4, "{mean}");
        assert!((spread.x / along - 1.0).abs() < 0.2, "{spread} vs {along}");
        assert!((spread.z / spread.x - 0.8).abs() < 0.15 && (spread.y / spread.x - 0.5).abs() < 0.12, "{spread}");
    }

    #[test]
    fn gusts_neither_gather_nor_thin_out_air() {
        let mut w = Wind::new(12.0, [1.0, 0.0], roughness::GRASS, 9);
        w.speed = 12.0;
        let e = 1e-3;
        // High up, where the ground no longer bends the pattern.
        for i in 0..20 {
            let p = DVec3::new(f64::from(i) * 3.7, 20_000.0, f64::from(i) * -5.1);
            let part = |axis: DVec3| (w.at(p + axis * e) - w.at(p - axis * e)).dot(axis) / (2.0 * e);
            let gain = part(DVec3::X) + part(DVec3::Y) + part(DVec3::Z);
            assert!(gain.abs() < 2e-3 * w.gust_strength() * 14.0, "{gain}");
        }
    }
}
