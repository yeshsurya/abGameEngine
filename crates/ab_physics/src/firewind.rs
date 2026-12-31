//! What large fires do to the air, and the lay of the land and walls to the wind that drives them.
//!
//! Hot air rises over a fire, and more air streams in from all sides to replace it. So two fires pull each other in,
//! and where the inflow meets air that already turns a little, it winds that up into a whirl with flames in it. The
//! rising air also lifts bits of glowing bark and grass, which the wind carries on over roads and breaks.
//!
//! Sources:
//! - Air that a fire draws in: Heskestad, as in the SFPE handbook, from memory: 0.0056 kg/s for each kW up to the tips of
//!   the flames, and above them 0.071 Q^(1/3) z^(5/3).
//! - Whirls need a wind that is neither too weak nor too strong, near 1 m/s for flames of the size of a person (Kuwana et
//!   al. 2008 and later; Rajib & Kuwana 2026), and their flames get taller with their spin (Lei et al. 2011, 2012).
//! - Embers that light dry litter: tests of CSIRO (Ellis 2015). Flaming ones light half of the time at 9 % of water without
//!   wind and at 13 % with it; glowing ones need wind, and light half of the time only below 4 %.
//!
//! Estimates: how much turning a whirl needs and how fast it winds up, how much taller its flames get, how many embers fires
//! throw and how long those burn, wind over hills, and calm behind walls. Whirls do not make fuel burn faster here.

use std::f32::consts::{PI, TAU};

use ab_math::{DVec3, Vec3};

use crate::fire::{plume_speed, Spark};
use crate::wind::Wind;

const AIR: f32 = 1.2;
const G: f32 = 9.81;

/// Hills under a scene, on a grid.
#[derive(Clone, Debug)]
pub struct Land {
    pub corner: [f32; 2],
    pub cell: f32,
    pub count: [usize; 2],
    pub heights: Vec<f32>,
    /// Wind near the ground against that over flat land.
    shares: Vec<f32>,
}

impl Land {
    pub fn new(corner: [f32; 2], cell: f32, count: [usize; 2], shape: impl Fn(f32, f32) -> f32) -> Self {
        let heights: Vec<f32> = (0..count[0] * count[1]).map(|i| shape(corner[0] + (i % count[0]) as f32 * cell, corner[1] + (i / count[0]) as f32 * cell)).collect();
        Self { corner, cell, count, shares: vec![1.0; heights.len()], heights }
    }

    fn look(&self, of: &[f32], x: f32, z: f32) -> f32 {
        let u = ((x - self.corner[0]) / self.cell).clamp(0.0, (self.count[0] - 1) as f32 - 1e-3);
        let v = ((z - self.corner[1]) / self.cell).clamp(0.0, (self.count[1] - 1) as f32 - 1e-3);
        let (i, k, a, b) = (u as usize, v as usize, u.fract(), v.fract());
        let at = |i: usize, k: usize| of[i + k * self.count[0]];
        (at(i, k) * (1.0 - a) + at(i + 1, k) * a) * (1.0 - b) + (at(i, k + 1) * (1.0 - a) + at(i + 1, k + 1) * a) * b
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.look(&self.heights, x, z)
    }

    /// Rise for each meter toward `x` and `z`.
    pub fn slope(&self, x: f32, z: f32) -> [f32; 2] {
        let d = self.cell;
        [(self.height(x + d, z) - self.height(x - d, z)) / (2.0 * d), (self.height(x, z + d) - self.height(x, z - d)) / (2.0 * d)]
    }

    /// Wind near the ground against that over flat land: more on crests, less behind them.
    pub fn share(&self, x: f32, z: f32) -> f32 {
        self.look(&self.shares, x, z)
    }

    /// Finds how wind along `way` goes over the hills. Call it again when the wind turns.
    pub fn blow(&mut self, way: Vec3) {
        let way = way.with_y(0.0).normalize_or(Vec3::X);
        self.shares = (0..self.heights.len())
            .map(|i| {
                let p = Vec3::new(self.corner[0] + (i % self.count[0]) as f32 * self.cell, 0.0, self.corner[1] + (i / self.count[0]) as f32 * self.cell);
                let own = self.heights[i];
                let at = |s: f32| self.height(p.x + way.x * s, p.z + way.z * s);
                // Air is squeezed over a crest, by about twice height over half length.
                let bulge = [15.0, 30.0].map(|d| (own - 0.5 * (at(d) + at(-d))) / d).into_iter().fold(0.0_f32, |a, b| if b.abs() > a.abs() { b } else { a });
                // Behind it lies calm air that reaches down 1 in 5.
                let hidden = (1..24).map(|s| s as f32 * 4.0).map(|s| at(-s) - 0.2 * s - own).fold(0.0, f32::max);
                (1.0 + 2.5 * bulge).clamp(0.5, 1.8) * (1.0 - 0.65 * (hidden / 2.0).min(1.0))
            })
            .collect();
    }
}

/// An upright wall between two places on the ground that keeps the wind off.
#[derive(Clone, Copy, Debug)]
pub struct Break {
    pub from: [f32; 2],
    pub to: [f32; 2],
    pub tall: f32,
}

impl Break {
    /// Wind at a place at height `up` against that without the wall, for wind along a unit vector.
    pub fn share(&self, x: f32, z: f32, up: f32, way: Vec3) -> f32 {
        let (a, b) = (Vec3::new(self.from[0], 0.0, self.from[1]), Vec3::new(self.to[0], 0.0, self.to[1]));
        let side = Vec3::new(-way.z, 0.0, way.x);
        let p = Vec3::new(x, 0.0, z);
        let (sa, sb, s) = (a.dot(side), b.dot(side), p.dot(side));
        let (low, high) = (sa.min(sb), sa.max(sb));
        // It gets less sharp at the ends.
        let soft = 0.5 * self.tall;
        let covers = ((s - low) / soft + 0.5).clamp(0.0, 1.0) * ((high - s) / soft + 0.5).clamp(0.0, 1.0);
        if covers <= 0.0 || high - low < 1e-3 {
            return 1.0;
        }
        let t = ((s - sa) / (sb - sa)).clamp(0.0, 1.0);
        let d = (p - a.lerp(b, t)).dot(way) / self.tall;
        let calm = if d < 0.0 { 0.4 * (1.0 + d / 4.0).max(0.0) } else if d < 4.0 { 0.7 + 0.025 * d } else { 0.8 * (-(d - 4.0) / 8.0).exp() };
        1.0 - calm * covers * (2.0 - up / self.tall).clamp(0.0, 1.0)
    }
}

/// A patch of fire.
#[derive(Clone, Copy, Debug)]
pub struct Plume {
    pub at: DVec3,
    /// All of its heat, W.
    pub power: f32,
    /// Length of its flames and how wide it is, m.
    pub long: f32,
    pub wide: f32,
    /// Patches of the same fire share a number.
    pub group: u32,
}

/// A column of air and flames that spins.
#[derive(Clone, Copy, Debug)]
pub struct Whirl {
    pub at: DVec3,
    /// Circulation, m^2/s; its sign tells the way it turns.
    pub spin: f32,
    /// Radius at which it is fastest, m.
    pub core: f32,
    /// Height of its flames, m.
    pub tall: f32,
    pub age: f32,
    /// Height of the flames without spin, m.
    pub plain: f32,
    /// Turning that someone gave it, and for how many more seconds.
    given: (f32, f32),
}

impl Whirl {
    /// Speed of the air around it at a distance from its axis, m/s.
    pub fn speed(&self, r: f32) -> f32 {
        let r = r.max(1e-3);
        self.spin / (TAU * r) * (1.0 - (-(r / self.core).powi(2)).exp())
    }
}

/// Air that flames as long as `long` set in motion, m/s: what a wind or turning has to match.
fn own_speed(long: f32) -> f32 {
    (G * long.max(0.1)).sqrt()
}

/// Distance around a fire over which its turning is taken, m.
fn ring(long: f32) -> f32 {
    (1.8 * long).clamp(1.5, 12.0)
}

/// Share of [`own_speed`] at which the air around a fire must turn for a whirl, and wind in which it cannot stand.
const TURNS: f32 = 0.15;
const TEARS: f32 = 0.9;

/// Air set in motion by fires.
#[derive(Clone, Debug, Default)]
pub struct FireAir {
    pub plumes: Vec<Plume>,
    pub whirls: Vec<Whirl>,
}

impl FireAir {
    pub fn is_still(&self) -> bool {
        self.plumes.is_empty() && self.whirls.is_empty()
    }

    /// Heat that rises with the air, kW.
    fn heat(&self, but: Option<u32>) -> (f32, f32) {
        let (mut q, mut long) = (0.0, 0.0);
        for p in self.plumes.iter().filter(|p| Some(p.group) != but) {
            q += 0.7e-3 * p.power;
            long += 0.7e-3 * p.power * p.long;
        }
        (q, long / q.max(1e-9))
    }

    /// Air that all fires draw in at a height, kg/s for each meter of height, by their heat in kW.
    pub fn draws(heat: f32, long: f32, up: f32) -> f32 {
        if up < long { 0.0056 * heat / long.max(0.1) } else { 0.118 * heat.cbrt() * up.powf(2.0 / 3.0) }
    }

    /// Air that streams toward the fires at a place, leaving out one of them; `y` is height above ground.
    pub fn inflow(&self, at: DVec3, but: Option<u32>) -> Vec3 {
        let (heat, long) = self.heat(but);
        if heat <= 0.0 {
            return Vec3::ZERO;
        }
        let up = (at.y as f32).clamp(0.3, 60.0);
        let all = Self::draws(heat, long, up) / (TAU * AIR);
        let mut sum = Vec3::ZERO;
        for p in self.plumes.iter().filter(|p| Some(p.group) != but) {
            let to = (p.at - at).as_vec3().with_y(0.0);
            let wide = 0.5 * p.wide + 0.12 * up;
            sum += to * (all * 0.7e-3 * p.power / heat / (to.length_squared() + wide * wide));
        }
        sum.clamp_length_max(1.2 * own_speed(long))
    }

    /// Air that turns around the whirls.
    pub fn swirl(&self, at: DVec3) -> Vec3 {
        self.whirls
            .iter()
            .map(|w| {
                let off = (at - w.at).as_vec3().with_y(0.0);
                let r = off.length();
                let fades = (2.0 - at.y as f32 / (2.0 * w.tall)).clamp(0.0, 1.0);
                Vec3::new(-off.z, 0.0, off.x) / r.max(1e-3) * w.speed(r) * fades
            })
            .sum()
    }

    /// Speed at which hot air rises at a place, m/s; `y` is height above ground. Smoke and embers need it; [`Wind::at`] leaves it out, as smoke has its
    /// own lift.
    pub fn lift(&self, at: DVec3, wind: Vec3) -> f32 {
        let mut most = 0.0_f32;
        for p in &self.plumes {
            let up = at.y as f32;
            let v = plume_speed(f64::from(p.power), f64::from(up.max(0.3))) as f32;
            // It leans with the wind.
            let axis = p.at.as_vec3() + wind.with_y(0.0) * (up / v.max(1.0));
            let off = (at.as_vec3() - axis).with_y(0.0).length() / (0.5 * p.wide + 0.12 * up.max(0.0));
            most = most.max(v * (-off * off).exp());
        }
        for w in &self.whirls {
            let off = (at - w.at).as_vec3().with_y(0.0).length() / (1.5 * w.core);
            // The low pressure in it pulls air up about as fast as it turns.
            let v = own_speed(w.plain) + 0.6 * w.spin.abs() / (TAU * w.core);
            most = most.max(v * (-off * off).exp() * (2.0 - at.y as f32 / (1.5 * w.tall)).clamp(0.0, 1.0));
        }
        most
    }

    /// Mean speed at which `air` turns on a ring, and its mean, m/s.
    fn turning(air: &dyn Fn(DVec3) -> DVec3, at: DVec3, radius: f32, up: f32) -> (f32, DVec3) {
        const N: usize = 16;
        let (mut turn, mut mean) = (0.0, DVec3::ZERO);
        for i in 0..N {
            let (s, c) = (i as f64 / N as f64 * std::f64::consts::TAU).sin_cos();
            let v = air(DVec3::new(at.x + c * f64::from(radius), f64::from(up), at.z + s * f64::from(radius)));
            turn += v.x * -s + v.z * c;
            mean += v;
        }
        ((turn / N as f64) as f32, mean / N as f64)
    }

    /// Gives the air at a fire a twist for some seconds, as a gust around a corner would. `turn` is its speed at a ring
    /// about twice as wide as the flames are high.
    pub fn twist(&mut self, turn: f32, seconds: f32) {
        let Some(p) = self.plumes.iter().max_by(|a, b| a.long.total_cmp(&b.long)).copied() else { return };
        self.whirls.clear();
        self.whirls.push(Self::start(&p, turn.signum() * 0.2, (turn, seconds)));
    }

    fn start(p: &Plume, turn: f32, given: (f32, f32)) -> Whirl {
        Whirl { at: p.at, spin: turn * TAU * ring(p.long), core: 0.12 * ring(p.long), tall: p.long, age: 0.0, plain: p.long, given }
    }

    /// Lets whirls form, move and die. `air` is the wind without fires, by place and height above ground.
    pub fn step(&mut self, dt: f32, air: &dyn Fn(DVec3) -> DVec3) {
        let mut whirls = std::mem::take(&mut self.whirls);
        for w in &mut whirls {
            w.age += dt;
            w.given.1 -= dt;
            let around = ring(w.plain);
            let near = self.plumes.iter().filter(|p| p.at.distance(w.at) < f64::from(around + 0.5 * p.wide)).max_by(|a, b| a.long.total_cmp(&b.long));
            let (turn, mean) = Self::turning(air, w.at, around, 0.5 * w.plain);
            let turn = if w.given.1 > 0.0 { w.given.0 } else { turn };
            let Some(p) = near else {
                // Away from the flames it runs down.
                w.at += mean.with_y(0.0) * 0.8 * f64::from(dt);
                w.spin *= (-dt / 2.5).exp();
                w.tall += (0.0 - w.tall) * (dt / 1.5).min(1.0);
                continue;
            };
            w.plain += (p.long - w.plain) * (dt / 1.0).min(1.0);
            // Inflow carries the turning of the air around it to its axis.
            let draws = Self::draws(0.7e-3 * p.power, p.long, 0.5 * p.long) / (TAU * AIR * around);
            let holds = mean.with_y(0.0).length() as f32 / own_speed(w.plain) < TEARS && turn.abs() > 0.6 * TURNS * own_speed(w.plain);
            let aim = if holds { turn * TAU * around } else { 0.0 };
            let takes = if holds { (around / draws.max(0.3)).clamp(1.0, 6.0) } else { 2.0 };
            w.spin += (aim - w.spin) * (dt / takes).min(1.0);
            w.core = 0.12 * around;
            // Flames get taller in step with the spin.
            let more = 1.0 + 0.9 * w.spin.abs() / (TAU * w.core) / own_speed(w.plain);
            w.tall += (w.plain * more.min(5.0) - w.tall) * (dt / 0.8).min(1.0);
            // It wanders with the wind but stays with its fuel.
            let to = (p.at - w.at).with_y(0.0);
            w.at += (mean.with_y(0.0) * 0.4 + to * 2.2).clamp_length_max(6.0) * f64::from(dt);
            w.at.y = p.at.y;
        }
        whirls.retain(|w| w.spin.abs() > 0.25 * TURNS * own_speed(w.plain) * TAU * ring(w.plain) || (w.age < 1.5 && w.given.1 > 0.0));
        // Only the largest flames are looked at.
        let mut first: Vec<&Plume> = self.plumes.iter().collect();
        first.sort_by(|a, b| b.long.total_cmp(&a.long));
        for p in first.into_iter().take(8) {
            let around = ring(p.long);
            if whirls.len() >= 4 || whirls.iter().any(|w| w.at.distance(p.at) < f64::from(4.0 * around)) {
                continue;
            }
            let (turn, mean) = Self::turning(air, p.at, around, 0.5 * p.long);
            let own = own_speed(p.long);
            if turn.abs() > TURNS * own && (mean.with_y(0.0).length() as f32) < TEARS * own {
                whirls.push(Self::start(p, 0.4 * turn, (0.0, 0.0)));
            }
        }
        self.whirls = whirls;
    }
}

/// Chance that a bit of burning bark, a hand long, lights dry litter that it falls on. `moisture` 0..1; `wind` at the litter, m/s.
pub fn catches(moisture: f32, wind: f32, flames: bool) -> f32 {
    let m = moisture * 100.0;
    let blows = (wind / 2.0).clamp(0.0, 1.0);
    let half = |middle: f32, wide: f32| 1.0 / (1.0 + ((m - middle) / wide).exp());
    if flames { half(9.0 + 4.0 * blows, 1.1 + 0.7 * blows) } else { half(4.0, 1.4) * blows }
}

/// A bit of burning bark, twig or grass in the air.
#[derive(Clone, Copy, Debug)]
pub struct Ember {
    pub spark: Spark,
    /// Seconds for which it still has a flame; it glows on after that.
    pub flames: f64,
    /// Where it came from.
    pub from: DVec3,
}

/// Embers that fires throw.
#[derive(Clone, Debug)]
pub struct Embers {
    pub flying: Vec<Ember>,
    landed: Vec<Ember>,
    pub most: usize,
    /// How many are thrown for each MJ of heat.
    pub each: f32,
    due: f32,
    seed: u32,
}

impl Default for Embers {
    fn default() -> Self {
        Self { flying: Vec::new(), landed: Vec::new(), most: 700, each: 0.03, due: 0.0, seed: 77 }
    }
}

impl Embers {
    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.seed >> 8) / f64::from(1 << 24)
    }

    /// Whether something with a chance happens.
    pub fn chance(&mut self, share: f32) -> bool {
        self.random() < f64::from(share)
    }

    pub fn throw(&mut self, from: DVec3) {
        if self.flying.len() >= self.most {
            return;
        }
        let (a, b, c, d) = (self.random(), self.random(), self.random(), self.random());
        // Many small ones, few large ones.
        let size = 0.0006 + 0.0045 * c * c * c;
        let left = size * 12_000.0 * (0.6 + 0.8 * d);
        let spark = Spark { position: from + DVec3::new(a - 0.5, 0.3, b - 0.5), velocity: DVec3::Y * 2.0, size, left };
        self.flying.push(Ember { spark, flames: 0.3 * left, from });
    }

    /// Fires throw embers, which rise with the hot air, drift and fall. `ground` is the height of the ground at a place.
    pub fn step(&mut self, dt: f64, wind: &Wind, ground: &dyn Fn(f64, f64) -> f64) {
        let plumes = &wind.fires.plumes;
        let all: f32 = plumes.iter().map(|p| p.power).sum();
        self.due = (self.due + dt as f32 * all * 1e-6 * self.each).min(40.0);
        while self.due >= 1.0 && all > 0.0 {
            self.due -= 1.0;
            let mut pick = self.random() as f32 * all;
            let p = plumes.iter().find(|p| { pick -= p.power; pick <= 0.0 }).unwrap_or(&plumes[0]);
            let off = DVec3::new(self.random() - 0.5, 0.0, self.random() - 0.5) * f64::from(p.wide);
            self.throw(p.at + off + DVec3::Y * f64::from(0.5 * p.long));
        }
        let n = (dt / 0.05).ceil().max(1.0);
        let h = dt / n;
        for e in &mut self.flying {
            let s = &mut e.spark;
            for _ in 0..n as usize {
                let level = ground(s.position.x, s.position.z);
                if s.position.y <= level {
                    break;
                }
                let blows = wind.at(s.position);
                let above = s.position - DVec3::Y * level;
                let up = f64::from(wind.fires.lift(above, blows.as_vec3()));
                let air = blows + DVec3::Y * up;
                // Char flakes of 200 kg/m^3 fall at this speed.
                let falls = (2.0 * 200.0 * 9.81 * s.size / (1.2 * 1.2)).sqrt();
                // Drag brings them to the speed of the air within a moment.
                let takes = 1.0 - (-9.81 / falls * h).exp();
                s.velocity += (air - DVec3::Y * falls - s.velocity) * takes;
                s.position += s.velocity * h;
            }
            s.left -= dt;
            e.flames -= dt;
        }
        let (down, up): (Vec<Ember>, Vec<Ember>) = std::mem::take(&mut self.flying).into_iter().filter(|e| e.spark.left > 0.0).partition(|e| e.spark.position.y <= ground(e.spark.position.x, e.spark.position.z));
        (self.flying, self.landed) = (up, down);
    }

    /// Those that reached the ground in the last step while they still burned.
    pub fn take_landed(&mut self) -> Vec<Ember> {
        std::mem::take(&mut self.landed)
    }

    /// Chance that one of them lights grass: large ones are like the bark of the tests, small ones have less heat.
    pub fn lights(ember: &Ember, moisture: f32, wind: f32) -> f32 {
        catches(moisture, wind, ember.flames > 0.0) * (ember.spark.size as f32 / 0.005).min(1.0)
    }

    pub fn sparks(&self) -> Vec<Spark> {
        self.flying.iter().map(|e| e.spark).collect()
    }
}

/// Speed at which air streams toward a round fire at a distance, m/s: for tests and rules of thumb.
pub fn inflow_speed(power: f32, long: f32, away: f32) -> f32 {
    FireAir::draws(0.7e-3 * power, long, 0.5 * long) / (2.0 * PI * AIR * away)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roughness;

    fn pan(power: f32, group: u32, x: f64) -> Plume {
        Plume { at: DVec3::X * x, power, long: crate::fire::flame_height(f64::from(power), 1.2) as f32, wide: 1.2, group }
    }

    #[test]
    fn as_much_air_streams_in_as_rises() {
        let mut f = FireAir { plumes: vec![pan(4.0e6, 0, 0.0)], ..Default::default() };
        let long = f.plumes[0].long;
        let (n, r) = (64, 6.0);
        let sum: f32 = (0..n)
            .map(|i| {
                let a = i as f32 / n as f32 * TAU;
                let out = Vec3::new(a.cos(), 0.0, a.sin());
                -f.inflow((out * r).as_dvec3() + DVec3::Y, None).dot(out) * TAU * r / n as f32 * AIR
            })
            .sum();
        let want = 0.0056 * 2800.0 / long;
        println!("flames {long:.1} m; {sum:.2} kg/s stream in for each meter of height, Heskestad {want:.2}; {:.2} m/s at {r} m", f.inflow(DVec3::new(6.0, 1.0, 0.0), None).length());
        assert!((sum / want - 1.0).abs() < 0.05);
        // Two fires: one feels only the other.
        f.plumes.push(pan(4.0e6, 1, 10.0));
        assert!(f.inflow(DVec3::Y, Some(0)).x > 0.02 && f.inflow(DVec3::new(10.0, 1.0, 0.0), Some(1)).x < -0.02);
    }

    /// A fuel pan in the corner of two walls, in wind of a speed; returns the whirl after a while.
    fn corner(speed: f64, walls: bool) -> (f32, f32) {
        let mut w = Wind::new(speed, [1.0, 0.0], roughness::GRASS, 4);
        w.gustiness = 0.0;
        if walls {
            w.breaks = vec![Break { from: [-3.0, -9.0], to: [-3.0, 0.0], tall: 4.0 }];
        }
        let p = pan(1.0e6, 0, 0.0);
        let mut best = (p.long, 0.0_f32);
        for _ in 0..60 * 20 {
            w.burn(1.0 / 60.0, vec![p]);
            for v in &w.fires.whirls {
                best = (best.0.max(v.tall), best.1.max(v.speed(v.core).abs()));
            }
        }
        (best.0 / p.long, best.1)
    }

    #[test]
    fn whirls_need_turning_air_and_the_right_wind() {
        let seen: Vec<_> = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 20.0].map(|u| (u, corner(u, true))).to_vec();
        for (u, (tall, fast)) in &seen {
            println!("wind {u} m/s: flames {tall:.1} times as tall, air turns at {fast:.1} m/s");
        }
        assert!(corner(4.0, false).0 < 1.01);
        assert!(seen[0].1 .0 < 1.01 && seen.last().unwrap().1 .0 < 1.01);
        assert!(seen.iter().any(|s| s.1 .0 > 1.6));
    }

    #[test]
    fn embers_light_what_tests_say() {
        for (m, wind, flames, want) in [(0.09, 0.0, true, 0.5), (0.13, 2.0, true, 0.5), (0.04, 2.0, false, 0.5)] {
            assert!((catches(m, wind, flames) - want).abs() < 0.02);
        }
        assert!(catches(0.14, 0.0, true) < 0.02 && catches(0.21, 2.0, true) < 0.02 && catches(0.10, 2.0, false) < 0.02 && catches(0.03, 0.0, false) == 0.0);
        assert!(catches(0.05, 0.0, true) > 0.95);
    }

    #[test]
    fn embers_fly_farther_in_wind() {
        let far = |speed: f64| {
            let mut w = Wind::new(speed, [1.0, 0.0], roughness::GRASS, 4);
            let mut e = Embers { each: 0.4, ..Default::default() };
            let mut out = Vec::new();
            for _ in 0..60 * 30 {
                w.burn(1.0 / 60.0, vec![pan(2.0e7, 0, 0.0)]);
                w.step(1.0 / 60.0, &[]);
                e.step(1.0 / 60.0, &w, &|_, _| 0.0);
                out.extend(e.take_landed().iter().map(|e| e.spark.position.x - e.from.x));
            }
            out.sort_by(f64::total_cmp);
            (out.len(), out[out.len() / 2], out[out.len() * 95 / 100])
        };
        let (calm, windy) = (far(1.0), far(8.0));
        println!("landed burning, half of them farther than, and one in twenty: 1 m/s {calm:.1?}, 8 m/s {windy:.1?}");
        assert!(windy.1 > 3.0 * calm.1.max(0.5) && windy.2 > 25.0);
    }

    #[test]
    fn hills_and_walls_shape_the_wind() {
        let mut l = Land::new([-150.0, -20.0], 5.0, [61, 9], |x, _| 14.0 * (-(x / 32.0).powi(2)).exp());
        l.blow(Vec3::X);
        let at = |x| l.share(x, 0.0);
        println!("over a hill of 14 m: {:.2?}", [-100.0, -30.0, 0.0, 30.0, 60.0, 130.0].map(at));
        assert!(at(0.0) > 1.3 && at(40.0) < 0.75 && (at(-140.0) - 1.0).abs() < 0.05);
        let b = Break { from: [0.0, -10.0], to: [0.0, 10.0], tall: 2.0 };
        let behind = |d: f32| b.share(d, 0.0, 1.0, Vec3::X);
        println!("behind a wall of 2 m: {:.2?}", [2.0, 8.0, 20.0, 40.0, 80.0].map(behind));
        assert!(behind(8.0) < 0.3 && behind(40.0) > 0.8 && b.share(8.0, 14.0, 1.0, Vec3::X) == 1.0 && b.share(8.0, 0.0, 5.0, Vec3::X) == 1.0);
    }
}
