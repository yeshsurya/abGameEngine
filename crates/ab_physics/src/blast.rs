//! Sand that streams low over the ground in strong wind, and what it does to things in its way.
//!
//! Most hopping grains stay below the knee: their number falls off with height by the same share for each few
//! centimeters. The few that get higher stay in the wind for longer and are faster, so they hit hardest some way up.
//! There posts, bricks and rocks get cut into a waist.
//!
//! Sources:
//! - Height of the layer: near 190 grain sizes in any wind (Martin & Kok 2017, six field sites: 138 to 218). Over
//!   stony ground grains bounce higher: half within 13 cm and nine tenths within 64 cm (Sharp 1964).
//! - Wear goes with the energy that arrives (Anderson 1986; Greeley et al. 1984). How bricks, gypsum cement and acrylic
//!   compare, and that gneiss did not wear in ten years: Sharp (1964, 1980).
//!
//! Estimates: speed of the grains, from how long they are in the wind; and wear for each joule, for which 100 m^3 of sand
//! are taken to have passed each meter of Sharp's plot in a year.

use ab_math::{DVec3, Vec3};

use crate::dunes::{friction_speed, starts_to_hop, Drift};
use crate::ground::Ground;
use crate::rigid::RigidBody;

const G: f32 = 9.81;
const AIR: f32 = 1.2;
const QUARTZ: f32 = 2650.0;
/// Roughness of drifting sand, and of a plain with boulders, m.
const ROUGH: f32 = 1.0e-3;
const STONY: f32 = 1.0e-2;
/// Heights over which a body is looked at.
const BANDS: usize = 10;

/// How fast a grain of sand falls in air in the end, m/s, by the law of Ferguson & Church (2004).
pub fn falls(grain: f32) -> f32 {
    let r = QUARTZ / AIR * G;
    r * grain * grain / (18.0 * 1.5e-5 + (0.75 * r * grain.powi(3)).sqrt())
}

/// The layer of streaming sand.
#[derive(Clone, Copy, Debug)]
pub struct Blast {
    pub grain: f32,
    /// Height over which its flow falls to 37 %, m.
    pub deep: f32,
    /// Friction speed of the wind, m/s.
    pub friction: f32,
    /// Height at which the wind stops, m.
    pub rough: f32,
    /// Way that it runs.
    pub toward: Vec3,
}

impl Blast {
    /// Over sand of a grain size, m, in wind of a speed 10 m up.
    pub fn new(grain: f32, wind: f32, toward: Vec3) -> Self {
        Self { grain, deep: 190.0 * grain, friction: friction_speed(wind), rough: ROUGH, toward: toward.with_y(0.0).normalize_or(Vec3::X) }
    }

    /// Over stones, from which grains bounce higher.
    pub fn over_stones(mut self) -> Self {
        self.deep = 0.13 / std::f32::consts::LN_2;
        self.friction *= (10.0 / self.rough).ln() / (10.0 / STONY).ln();
        self.rough = STONY;
        self
    }

    /// Wind at a height, m/s.
    pub fn wind(&self, up: f32) -> f32 {
        self.friction / 0.4 * (up.max(self.rough) / self.rough).ln()
    }

    /// Speed of grains at a height, m/s: the wind takes them along for as long as they need to fall from there twice.
    pub fn speed(&self, up: f32) -> f32 {
        let aloft = (8.0 * up.max(0.0) / G).sqrt();
        (self.wind(up) * (1.0 - (-aloft * G / falls(self.grain)).exp())).max(0.5)
    }

    /// Sand that flies through a square meter at a height, kg/(m^2 s), when `flux` kg/(m s) hop in all.
    pub fn passes(&self, flux: f32, up: f32) -> f32 {
        if up < 0.0 { 0.0 } else { flux / self.deep * (-up / self.deep).exp() }
    }

    /// Energy that it brings to a square meter, W.
    pub fn energy(&self, flux: f32, up: f32) -> f32 {
        0.5 * self.passes(flux, up) * self.speed(up).powi(2)
    }

    /// Push on a wall, Pa, with a third of the speed coming back.
    pub fn push(&self, flux: f32, up: f32) -> f32 {
        1.33 * self.passes(flux, up) * self.speed(up)
    }

    /// Sand in the air over a square meter, kg.
    pub fn load(&self, flux: f32) -> f32 {
        (0..40).map(|i| (i as f32 + 0.5) * 0.15 * self.deep).map(|z| self.passes(flux, z) / self.speed(z)).sum::<f32>() * 0.15 * self.deep
    }

    /// Shade of that load, seen from above.
    pub fn shade(&self, flux: f32) -> f32 {
        1.5 / (QUARTZ * self.grain) * self.load(flux)
    }

    /// Sand that comes at a body, kg/(m s), and height of the ground before it.
    fn meets(&self, drift: &Drift, ground: &Ground, b: &RigidBody) -> (f32, f32) {
        let way = self.toward.as_dvec3();
        let p = b.position + way * (b.span(way).0 - b.position.dot(way) - 1.5 * f64::from(ground.cell));
        let (x, z) = (p.x as f32, p.z as f32);
        (drift.at(ground, x, z), ground.height(x, z))
    }

    /// Lets the sand push loose bodies for `dt` s. The wind itself does so in [`crate::PhysicsWorld`]. Returns the
    /// strongest push, N.
    pub fn press(&self, dt: f64, drift: &Drift, ground: &Ground, bodies: &mut [RigidBody]) -> f64 {
        let way = self.toward.as_dvec3();
        let side = DVec3::new(-way.z, 0.0, way.x);
        let mut most = 0.0_f64;
        for b in bodies.iter_mut().filter(|b| !b.is_fixed()) {
            let (flux, level) = self.meets(drift, ground, b);
            let (low, high) = b.span(DVec3::Y);
            if flux <= 0.0 || high < f64::from(level) || low > f64::from(level) + 1.0 {
                continue;
            }
            let (left, right) = b.span(side);
            let tall = (high - low) / BANDS as f64;
            // Things that go with the wind are hit less.
            let slower = f64::from(self.speed(self.deep));
            let left_over = (1.0 - b.velocity.dot(way) / slower).clamp(0.0, 2.0);
            let (mut sum, mut at) = (0.0, 0.0);
            for i in 0..BANDS {
                let y = low + (i as f64 + 0.5) * tall;
                let f = f64::from(self.push(flux, (y - f64::from(level)) as f32)) * (right - left) * tall * left_over;
                sum += f;
                at += f * y;
            }
            most = most.max(sum);
            if sum > 0.0 && (!b.is_asleep() || sum > 0.02 * b.mass * f64::from(G)) {
                let p = DVec3::new(b.position.x, at / sum, b.position.z);
                b.push(way * sum * dt, p);
            }
        }
        most
    }
}

/// How well something stands up to sand.
#[derive(Clone, Copy, Debug)]
pub struct Stuff {
    pub name: &'static str,
    /// Depth lost for the energy that a square meter gets, m^3/J.
    pub wears: f32,
    pub color: [f32; 3],
}

/// Energy that sand brought to a square meter of Sharp's plot in a year where it hit hardest, J: an estimate.
const SHARPS_YEAR: f32 = 7.0e6;
pub const BRICK: Stuff = Stuff { name: "brick", wears: 6.8e-3 / SHARPS_YEAR, color: [0.36, 0.13, 0.075] };
pub const GYPSUM: Stuff = Stuff { name: "gypsum cement", wears: 4.8e-3 / SHARPS_YEAR, color: [0.62, 0.60, 0.55] };
pub const ACRYLIC: Stuff = Stuff { name: "acrylic", wears: 9.7e-5 / SHARPS_YEAR, color: [0.55, 0.62, 0.64] };
/// At most: he could not measure any wear.
pub const GNEISS: Stuff = Stuff { name: "gneiss", wears: 1.0e-5 / SHARPS_YEAR, color: [0.30, 0.285, 0.265] };

/// The windward face of an upright post, and how deep sand has cut into it.
#[derive(Clone, Debug)]
pub struct Worn {
    pub stuff: Stuff,
    /// Foot of the post, and its height, m.
    pub foot: f32,
    pub tall: f32,
    /// Depth cut away, m, from the foot up.
    pub cut: Vec<f32>,
    /// How many times faster than real it wears.
    pub haste: f32,
}

impl Worn {
    pub fn new(stuff: Stuff, foot: f32, tall: f32, haste: f32) -> Self {
        Self { stuff, foot, tall, cut: vec![0.0; 48], haste }
    }

    /// Height of a band above the foot, m.
    pub fn up(&self, band: usize) -> f32 {
        (band as f32 + 0.5) / self.cut.len() as f32 * self.tall
    }

    /// `level` is the height of the ground before it, and `most` its depth along the wind, m.
    pub fn step(&mut self, dt: f32, blast: &Blast, flux: f32, level: f32, most: f32) {
        for i in 0..self.cut.len() {
            let up = self.foot + self.up(i) - level;
            // Sand slips off along a cut that is deeper than it is high.
            let glances = 1.0 / (1.0 + (self.cut[i] / (2.0 * blast.deep)).powi(2));
            self.cut[i] = (self.cut[i] + blast.energy(flux, up) * self.stuff.wears * self.haste * glances * dt).min(most);
        }
    }

    /// Lets sand that streams over the ground wear a body.
    pub fn feel(&mut self, dt: f32, blast: &Blast, drift: &Drift, ground: &Ground, b: &RigidBody) {
        let (flux, level) = blast.meets(drift, ground, b);
        let (back, front) = b.span(blast.toward.as_dvec3());
        self.step(dt, blast, flux, level, 0.8 * (front - back) as f32);
    }

    /// Deepest cut, m, and its height above the foot.
    pub fn waist(&self) -> (f32, f32) {
        let i = (0..self.cut.len()).fold(0, |a, b| if self.cut[b] > self.cut[a] { b } else { a });
        (self.cut[i], self.up(i))
    }
}

/// Wind 10 m up at which dry sand of a grain size starts to hop, m/s.
pub fn starts_at(grain: f32) -> f32 {
    starts_to_hop(grain) / friction_speed(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dunes::{hopping, pile_ahead, pile_scale};
    use crate::ground::SAND;
    use crate::material::MILD_STEEL;
    use crate::wind::Wind;
    use crate::Shape;
    use ab_math::DQuat;

    fn hops(wind: f32) -> f32 {
        hopping(friction_speed(wind), 0.82 * starts_to_hop(SAND.grain))
    }

    #[test]
    fn sand_stays_low_and_cuts_a_waist() {
        // Beach sand of 0.25 mm: 4.9 cm (Namikas 2003).
        let b = Blast::new(2.5e-4, 12.0, Vec3::X);
        assert!((b.deep / 0.049 - 1.0).abs() < 0.10, "{}", b.deep);
        let sum: f32 = (0..2000).map(|i| b.passes(0.05, (i as f32 + 0.5) * 1e-3) * 1e-3).sum();
        assert!((sum / 0.05 - 1.0).abs() < 0.02);
        // Sharp's stony plain: nine tenths below 64 cm, most wear at 23 cm.
        let s = b.over_stones();
        let below = 1.0 - (-0.635 / s.deep).exp();
        let mut post = Worn::new(ACRYLIC, 0.0, 1.2, 1.0);
        post.step(1.0, &s, 0.05, 0.0, 1.0);
        let (_, up) = post.waist();
        println!("falls {:.2} m/s; grains at 5 cm {:.1} m/s, at 50 cm {:.1}; {:.0} % below 64 cm; waist at {:.0} cm, Sharp 23", falls(2.5e-4), b.speed(0.05), b.speed(0.5), 100.0 * below, up * 100.0);
        assert!((0.85..0.99).contains(&below) && (up / 0.23 - 1.0).abs() < 0.25);
        for w in [8.0, 12.0, 18.0, 25.0] {
            let b = Blast::new(SAND.grain, w, Vec3::X);
            let q = hops(w);
            println!("wind {w} m/s: {:.0} g/(m s), {:.0} g/m2 in the air, shade {:.3}, push on a wall {:.1} Pa at 5 cm", q * 1e3, b.load(q) * 1e3, b.shade(q), b.push(q, 0.05));
        }
    }

    #[test]
    fn sand_piles_up_before_and_behind_a_box() {
        // As in the tests of Poppema et al. on a beach: a box 0.5 m wide and high.
        let mut g = Ground::new([-4.0, -2.5], 0.1, [100, 50], SAND, 0.02, |_, _| (0.0, 0.5));
        let wind = Wind::new(10.0, [1.0, 0.0], 0.001, 1);
        let mut d = Drift::new(1500.0);
        d.comes_in = 1.0;
        let box_ = RigidBody::new(Shape::Cuboid { half: DVec3::splat(0.25) }, MILD_STEEL, DVec3::new(0.0, 0.25, 0.0), DQuat::IDENTITY).fixed();
        let before = g.totals()[0];
        for _ in 0..600 {
            d.shelter(&g, &wind, 10.0, std::slice::from_ref(&box_));
            d.step(&mut g, &wind, 10.0, 1.0 / 60.0);
            g.step(1.0 / 60.0);
        }
        let at = |x: f32, z: f32| g.columns[g.slot(x, z).unwrap()].top * 100.0;
        for z in [0.05, 0.15, 0.25, 0.35, 0.55, 1.05] {
            println!("{z:.2} m aside: {:.0?} cm", (0..24).map(|i| at(-1.95 + 0.25 * i as f32, z)).collect::<Vec<_>>());
        }
        let line = |a: f32, b: f32| (0..((b - a) / 0.1) as usize).map(|i| a + 0.05 + 0.1 * i as f32).map(|x| (x, at(x, 0.05))).fold((0.0, f32::MIN), |m, v| if v.1 > m.1 { v } else { m });
        let (front, back) = (line(-2.0, -0.3), line(0.3, 3.0));
        let want = pile_ahead(pile_scale(0.5, 0.5));
        let hold = 25.0 * SAND.friction;
        println!("crest {:.2} m ahead, measured {want:.2}; {:.0} cm high; tail {:.0} cm high, slopes of 33 deg allow {hold:.0}", -0.25 - front.0, front.1, back.1);
        assert!((-0.25 - front.0 - want).abs() < 0.2 && front.1 > 3.0);
        assert!(back.1 > 0.4 * hold && back.1 < 1.5 * hold);
        // The tail ends, and open sand stays level.
        assert!(at(5.0, 0.05).abs() < 3.0 && at(1.0, 2.0).abs() < 3.0);
        let gained = g.totals()[0] - before;
        println!("sand {before:.4} + {gained:.4}, by its flow {:.4}", d.gained);
    }

    #[test]
    fn sand_pushes_boxes_less_than_air_does() {
        let mut g = Ground::new([-3.0, -2.0], 0.1, [60, 40], SAND, 0.02, |_, _| (0.0, 0.5));
        let wind = Wind::new(16.0, [1.0, 0.0], 0.001, 1);
        let mut d = Drift::new(1.0);
        d.comes_in = 1.0;
        d.step(&mut g, &wind, 16.0, 1.0 / 60.0);
        let b = Blast::new(SAND.grain, 16.0, Vec3::X);
        let mut boxes = vec![RigidBody::new(Shape::Cuboid { half: DVec3::splat(0.2) }, MILD_STEEL, DVec3::new(0.0, 0.2, 0.0), DQuat::IDENTITY).with_density(30.0)];
        let most = b.press(1.0 / 60.0, &d, &g, &mut boxes);
        let v = boxes[0].velocity.x;
        let air = 0.5 * 1.2 * f64::from(b.wind(0.2)).powi(2) * 1.05 * 0.16;
        println!("sand pushes a 40 cm box with {most:.2} N, the air with about {air:.1} N; {v:.4} m/s after a frame");
        assert!(v > 0.0 && most > 0.1 && most < 0.5 * air);
        assert!((v - most / 60.0 / boxes[0].mass).abs() < 1e-6);
    }
}
