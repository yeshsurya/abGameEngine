//! Wind on sand: grains that hop, dunes that wander, and the dust that they knock loose.
//!
//! Above a certain wind, grains hop along the ground, and the harder it blows the more of them do. Where the wind speeds up,
//! as on the way up a dune, sand is taken; where it slows it falls. Behind a crest the air is still, so the lee side
//! grows until it slides at its angle of rest. So dunes move. Damp sand holds on, so rain stops all this.
//!
//! Sources:
//! - Wind that starts it: Bagnold (1941), 0.1 of the root of grain weight over air density; once going it goes on at 0.82 of that.
//! - How much moves: the formula of Kok et al. (2012), with a factor of 5. Damp sand: Fecan et al. (1999), from memory.
//! - Speed-up over slopes and the still air behind crests: after Kroy, Sauermann & Herrmann (2002), much simplified.
//! - Piles before and behind things: Poppema et al. (2021), whose size goes with width^(2/3) height^(1/3) and whose crest
//!   upwind lies 0.1 m + 0.8 times that away; tails behind narrow to a point as Hesp (1981) saw.
//! - Dust set free: Marticorena & Bergametti (1995) by share of clay, from memory.
//! - Dust storms run ahead of cold air from thunderstorms: speed 0.77 sqrt(g' H), as heavy fluids do.
//!
//! Estimates: how much wind rises on a slope, how calm it is behind things and how long their tails get, dust near the
//! ground and its falling off with height in a storm.

use ab_math::{DVec3, Vec3};

use crate::ground::{Ground, Soil};
use crate::smoke::{washout, Mix, Puff};
use crate::rigid::RigidBody;
use crate::wind::Wind;

const AIR: f32 = 1.2;
const G: f32 = 9.81;
/// Roughness of drifting sand, m.
const ROUGH: f32 = 1.0e-3;
/// Way that hopping sand needs to reach its full amount, m.
const CATCHES_UP: f32 = 1.0;

/// Friction speed of wind, m/s, from its speed 10 m up.
pub fn friction_speed(wind: f32) -> f32 {
    0.4 * wind / (10.0 / ROUGH).ln()
}

/// Friction speed at which grains of dry sand start to hop, m/s.
pub fn starts_to_hop(grain: f32) -> f32 {
    0.1 * ((2650.0 - AIR) / AIR * G * grain).sqrt()
}

/// How many times more wind damp soil needs, by its filling, 0..1.
pub fn damp_holds(soil: &Soil, wet: f32) -> f32 {
    let clay = 12.0 * soil.fine;
    let water = soil.water_content(wet) * 100.0 - soil.water_content(0.0) * 100.0;
    let dry = 0.0014 * clay * clay + 0.17 * clay;
    (1.0 + 1.21 * (water - dry).max(0.0).powf(0.68)).sqrt()
}

/// Sand that hops over a meter of width, kg/(m s), at a friction speed and one at which hopping stops.
pub fn hopping(friction: f32, stops: f32) -> f32 {
    5.0 * AIR / G * stops * (friction * friction - stops * stops).max(0.0)
}

/// What a body does to the wind over one column.
#[derive(Clone, Copy, Debug)]
struct Lee {
    /// Wind there against that over open ground.
    share: f32,
    /// How far eddies sweep sand to the left of the wind on each meter of its way.
    sweeps: f32,
    /// A body stands on it.
    shut: bool,
}

const OPEN: Lee = Lee { share: 1.0, sweeps: 0.0, shut: false };

/// Sand on the move over a [`Ground`].
#[derive(Clone, Debug, Default)]
pub struct Drift {
    /// Hopping sand, kg/(m s), at each column.
    pub flux: Vec<f32>,
    /// Sand that comes in over the upwind edge, as a share of what could.
    pub comes_in: f32,
    /// How many times faster than real the ground changes.
    pub haste: f32,
    /// Sand that came in less what left, m^3 of bulk.
    pub gained: f64,
    /// Dust set free, kg/s over all of the ground.
    pub dust: f64,
    lee: Vec<Lee>,
}

/// Size that sets how far sand piles up around a thing, m, from its width across the wind and its height.
pub fn pile_scale(wide: f32, high: f32) -> f32 {
    (wide * wide * high).cbrt()
}

/// How far upwind of a thing the crest of the pile before it lies, m.
pub fn pile_ahead(scale: f32) -> f32 {
    0.1 + 0.8 * scale
}

impl Drift {
    pub fn new(haste: f32) -> Self {
        Self { haste, ..Default::default() }
    }

    /// Hopping sand over a place, kg/(m s).
    pub fn at(&self, ground: &Ground, x: f32, z: f32) -> f32 {
        ground.slot(x, z).and_then(|i| self.flux.get(i)).copied().unwrap_or(0.0)
    }

    /// Lets bodies on the ground break the wind, for the steps that follow. Call it again when they move or get buried.
    pub fn shelter(&mut self, ground: &Ground, wind: &Wind, speed: f32, bodies: &[RigidBody]) {
        self.lee.clear();
        self.lee.resize(ground.columns.len(), OPEN);
        let way = wind.direction();
        let side = DVec3::new(-way.z, 0.0, way.x);
        for b in bodies {
            if b.velocity.length_squared() > 0.25 || !b.position.is_finite() {
                continue;
            }
            let (back, front) = b.span(way);
            let (left, right) = b.span(side);
            let (low, high) = b.span(DVec3::Y);
            let (wide, middle) = ((right - left) as f32, (right + left) / 2.0);
            // Open sand upwind of it.
            let before = way * (back - 0.5 * f64::from(wide)) + side * middle;
            let base = ground.height(before.x as f32, before.z as f32);
            let tall = high as f32 - base;
            if tall < 0.03 || low as f32 > base + 0.3 * tall {
                continue;
            }
            let scale = pile_scale(wide, tall);
            // Tails grow with the wind.
            let long = 5.0 * scale * (speed / 10.0).clamp(0.5, 1.6);
            let crest = pile_ahead(scale);
            let far = f64::from(2.5 * crest);
            let corners = [(back - far, -1.0), (back - far, 1.0), (front + f64::from(long), -1.0), (front + f64::from(long), 1.0)].map(|(a, s)| way * a + side * (middle + s * f64::from(wide * 1.3)));
            let ends = |of: fn(&DVec3) -> f64, corner: f32, most: usize| {
                let v = corners.iter().map(of);
                let (a, b) = (v.clone().fold(f64::MAX, f64::min), v.fold(f64::MIN, f64::max));
                let to = |v: f64| (((v as f32 - corner) / ground.cell).floor().max(0.0) as usize).min(most);
                to(a)..to(b + f64::from(ground.cell))
            };
            for k in ends(|c| c.z, ground.corner[1], ground.count[1]) {
                for i in ends(|c| c.x, ground.corner[0], ground.count[0]) {
                    let j = i + k * ground.count[0];
                    let [x, z] = ground.place(j);
                    let top = ground.columns[j].top;
                    let p = DVec3::new(f64::from(x), f64::from(top), f64::from(z));
                    let l = &mut self.lee[j];
                    if p.y + 0.04 < high && b.distance(p + DVec3::Y * 0.04).0 < 0.0 {
                        l.shut = true;
                        continue;
                    }
                    let (along, off) = (p.dot(way), (p.dot(side) - middle).abs() as f32);
                    let hand = (p.dot(side) - middle).signum() as f32;
                    let (after, ahead) = ((along - (back + front) / 2.0) as f32, (back - along) as f32);
                    if after > 0.0 {
                        // Calm air behind it, which narrows and gets lower.
                        let t = ((along - front) as f32 / long).max(0.0);
                        let half = 0.5 * wide * (1.0 - t);
                        // Two eddies behind it turn inward and bring sand from both sides.
                        if t < 1.0 && off < half + 0.5 * wide {
                            l.sweeps -= 0.35 * hand * (off / (0.3 * wide)).min(1.0);
                        }
                        if t < 1.0 && off < half {
                            let lid = base + tall * (1.0 - t);
                            let calm = ((lid - top) / (0.2 * tall)).clamp(0.0, 1.0) * ((half - off) / (0.15 * wide)).min(1.0);
                            l.share *= 1.0 - 0.85 * calm;
                            continue;
                        }
                    }
                    if ahead > 0.0 {
                        // Air that is held up before it, and turns down and digs at its foot.
                        let sideways = (-(off / (0.6 * wide)).powi(2)).exp();
                        let dams = 0.75 * (-((ahead - crest) / (0.4 * crest)).powi(2)).exp() * ((base + 0.2 * tall - top) / (0.1 * tall)).clamp(0.0, 1.0);
                        let digs = 0.25 * (1.0 - ahead / (0.4 * crest)).max(0.0);
                        l.share *= 1.0 + (digs - dams) * sideways;
                    } else if after < scale && off < wide {
                        // It speeds up around the sides.
                        l.share *= 1.0 + 0.2 * (1.0 - (off - 0.5 * wide).max(0.0) / (0.5 * wide));
                    }
                }
            }
        }
    }

    /// Lets wind of a speed 10 m up blow for `dt` s. Only soils that are sand hop.
    pub fn step(&mut self, ground: &mut Ground, wind: &Wind, speed: f32, dt: f32) {
        let [n, m] = ground.count;
        let cell = ground.cell;
        let way = wind.direction().as_vec3();
        if self.lee.len() != n * m {
            self.lee = vec![OPEN; n * m];
        }
        // Row by row along the axis nearest to the wind. All that leaves one row lands in the next, so no sand gets lost.
        let by_x = way.x.abs() >= way.z.abs();
        let (rows, wide) = if by_x { (n, m) } else { (m, n) };
        let (ahead, aside) = if by_x { (way.x, way.z) } else { (way.z, way.x) };
        let slot = |r: usize, j: usize| {
            let r = if ahead < 0.0 { rows - 1 - r } else { r };
            if by_x { r + j * n } else { j + r * n }
        };
        let (share_ahead, shift) = (ahead.abs(), aside / ahead.abs());
        let long = cell / share_ahead;
        // Grains also scatter sideways, a hand for each meter or so.
        let scatter = (0.02 / cell).min(0.2);
        let left = if by_x { way.x.signum() } else { -way.z.signum() };
        let friction = friction_speed(speed);
        let mut flux = vec![0.0_f32; n * m];
        let mut change = vec![0.0_f32; n * m];
        // What lands in the row, its share that comes from within, and the height of still air behind crests.
        let (mut lands, mut known) = (vec![0.0_f32; wide], vec![0.0_f32; wide]);
        let mut still = vec![f32::NEG_INFINITY; wide];
        self.dust = 0.0;
        let top = |x: f32, z: f32| -> f32 { ground.height(ground.corner[0] + (x + 0.5) * cell, ground.corner[1] + (z + 0.5) * cell) };
        for r in 0..rows {
            let stops_at = |i: usize| {
                let c = &ground.columns[i];
                let soil = &ground.soils[c.soil as usize];
                0.82 * starts_to_hop(soil.grain) * damp_holds(soil, c.wet)
            };
            for j in 0..wide {
                lands[j] += (1.0 - known[j]).max(0.0) * self.comes_in * hopping(friction, stops_at(slot(r, j)));
            }
            // What meets a body goes around it.
            let mut j = 0;
            while j < wide {
                if !self.lee[slot(r, j)].shut {
                    j += 1;
                    continue;
                }
                let first = j;
                while j < wide && self.lee[slot(r, j)].shut {
                    j += 1;
                }
                for k in first..j {
                    let left = first > 0 && (k - first < j - 1 - k || j == wide);
                    let to = if left { first - 1 } else { j };
                    if to < wide {
                        lands[to] += std::mem::take(&mut lands[k]);
                    }
                }
            }
            let mut next = (vec![0.0_f32; wide], vec![0.0_f32; wide]);
            let old = std::mem::take(&mut still);
            still = vec![0.0; wide];
            for j in 0..wide {
                let i = slot(r, j);
                let (x, z) = ((i % n) as f32, (i / n) as f32);
                let c = ground.columns[i];
                let soil = ground.soils[c.soil as usize];
                let comes = lands[j];
                let mut goes = comes;
                // Still air reaches down from the crest at 1 in 4 or so.
                let from = j as f32 - shift;
                let reach = if r == 0 || from < 0.0 || from > (wide - 1) as f32 {
                    f32::NEG_INFINITY
                } else {
                    let (a, f) = (from.floor() as usize, from.fract());
                    old[a] * (1.0 - f) + old[(a + 1).min(wide - 1)] * f - 0.25 * long
                };
                still[j] = c.top.max(reach);
                let lee = self.lee[i];
                if !lee.shut {
                    let stops = stops_at(i);
                    // Wind presses on the rising side of a hill and more so near its crest.
                    let rise = (top(x + 2.0 * way.x, z + 2.0 * way.z) - top(x - 2.0 * way.x, z - 2.0 * way.z)) / (4.0 * cell);
                    let bulge = (top(x, z) - 0.5 * (top(x + 8.0 * way.x, z + 8.0 * way.z) + top(x - 8.0 * way.x, z - 8.0 * way.z))) / (8.0 * cell);
                    let more = (1.0 + 4.0 * bulge + 0.5 * rise).clamp(0.2, 2.6);
                    let hidden = c.top < reach - 0.02;
                    let here = if hidden { 0.0 } else { friction * more.sqrt() * lee.share };
                    let full = if soil.fine < 0.3 && c.flow < 1e-3 { hopping(here, stops) } else { 0.0 };
                    // It takes a while to pick up, but falls at once in still air.
                    let share = 1.0 - (-long / if full > comes { CATCHES_UP } else { 0.4 * CATCHES_UP }).exp();
                    let bulk = soil.density(0.0);
                    let there = (c.top - c.rock).max(0.0) * bulk * cell / (dt * self.haste * share_ahead).max(1e-6);
                    goes = (comes + (full - comes) * share).min(comes + 0.2 * there);
                    change[i] = (comes - goes) * share_ahead / (cell * bulk) * dt * self.haste;
                    // Grains that land knock dust loose: more with clay between them.
                    let clay = (0.02 + 0.1 * soil.fine).min(0.2);
                    self.dust += f64::from(goes * 100.0 * 10.0_f32.powf(13.4 * clay - 6.0) * cell * cell);
                    flux[i] = goes;
                }
                let to = j as f32 + shift + (lee.sweeps * left).clamp(-0.9, 0.9);
                let (a, f) = (to.floor(), to - to.floor());
                for (q, w) in [(a, 1.0 - f), (a + 1.0, f)] {
                    if q < 0.0 || q >= wide as f32 {
                        continue;
                    }
                    let q = q as usize;
                    for (q, w) in [(q.saturating_sub(1), scatter * w), (q, (1.0 - 2.0 * scatter) * w), ((q + 1).min(wide - 1), scatter * w)] {
                        next.0[q] += w * goes;
                    }
                }
                // Where wind blows in over the side, sand comes with it.
                let from = j as f32 - shift;
                next.1[j] = (from + 1.0).clamp(0.0, 1.0).min((wide as f32 - from).clamp(0.0, 1.0));
            }
            (lands, known) = next;
        }
        for (i, d) in change.iter().enumerate() {
            let c = &mut ground.columns[i];
            c.top += d;
            if *d > 0.0 {
                // Fresh sand is dry.
                c.wet = (c.wet * c.reach + 0.02 * d) / (c.reach + d);
                c.reach += d;
            } else {
                c.reach = (c.reach + d).max(0.01);
            }
            self.gained += f64::from(*d) * f64::from(cell * cell);
        }
        self.flux = flux;
        // What time runs ahead for wind it does for sliding sand too.
        for _ in 0..(self.haste * dt / 4.0).ceil().clamp(1.0, 6.0) as usize {
            ground.crumble();
        }
    }
}

/// A wall of dust ahead of cold air that rushes out of a thunderstorm.
#[derive(Clone, Debug)]
pub struct DustStorm {
    /// How deep the cold air is, m, and how much colder, K.
    pub deep: f64,
    pub colder: f64,
    /// Way that it runs.
    pub toward: DVec3,
    /// How far its front has come along that way, m.
    pub front: f64,
    /// Dust near the ground, kg/m^3.
    pub dust: f64,
    pub haste: f64,
    seed: u32,
}

impl DustStorm {
    pub fn new(deep: f64, colder: f64, toward: DVec3, front: f64) -> Self {
        Self { deep, colder, toward: toward.with_y(0.0).normalize_or(DVec3::X), front, dust: 1.2e-4, haste: 1.0, seed: 41 }
    }

    /// Speed of the front, m/s.
    pub fn speed(&self) -> f64 {
        0.77 * (9.81 * self.colder / 300.0 * self.deep).sqrt()
    }

    /// Wind in it, 10 m up, m/s: a third faster than its front, which keeps rolling over.
    pub fn wind(&self) -> f64 {
        1.35 * self.speed()
    }

    pub fn step(&mut self, dt: f64, rain: f64) {
        self.front += self.speed() * dt;
        self.dust *= (-washout(rain) * self.haste * dt).exp();
    }

    /// How far a place is behind the front, m; negative ahead of it.
    pub fn behind(&self, at: DVec3) -> f64 {
        // The front leans forward a little above the ground, and has lobes and clefts.
        let across = at.x * -self.toward.z + at.z * self.toward.x;
        let lobes = 0.06 * self.deep * ((across / (0.35 * self.deep)).sin() + 0.6 * (across / (0.13 * self.deep) + 1.0).sin());
        let nose = 0.10 * self.deep * (1.0 - ((at.y / self.deep - 0.12) / 0.25).powi(2)).max(0.0);
        self.front + lobes + nose - at.dot(self.toward)
    }

    /// Height of the dust at a distance behind the front, m: a raised head, then lower.
    fn top(&self, behind: f64) -> f64 {
        let x = behind / self.deep;
        self.deep * ((3.0 * x).clamp(0.0, 1.0).sqrt() * (0.6 + 0.4 * (-(x - 0.4).powi(2) / 0.3).exp()))
    }

    /// Dust at a place, kg/m^3.
    pub fn density(&self, at: DVec3) -> f64 {
        let behind = self.behind(at);
        if behind <= 0.0 {
            return 0.0;
        }
        let top = self.top(behind).max(1.0);
        let up = at.y.max(0.0) / top;
        self.dust * (behind / (0.02 * self.deep)).min(1.0) * (-2.0 * up).exp() * (1.0 - (up - 0.8).clamp(0.0, 0.3) / 0.3)
    }

    /// How far one sees in it, m.
    pub fn sight(&self, at: DVec3) -> f64 {
        crate::smoke::sight(600.0 * self.density(at))
    }

    /// Share of sunlight that gets down to a place, most of it from all sides after many turns in the dust.
    pub fn light(&self, at: DVec3, sun: Vec3) -> f64 {
        let depth = self.depth(at, sun);
        // Two streams: thick layers of bright dust still let some through.
        (-0.06 * depth).exp() / (1.0 + 0.2 * depth)
    }

    /// Shade along the way to the sun.
    pub fn depth(&self, at: DVec3, sun: Vec3) -> f64 {
        let sun = sun.as_dvec3().normalize_or(DVec3::Y);
        let step = self.deep / 12.0;
        (0..20).map(|i| 600.0 * self.density(at + sun * (f64::from(i) + 0.5) * step) * step).sum()
    }

    /// Puffs that show it to `eye`: the wall from afar, and what lies near the eye once inside.
    pub fn puffs(&self, eye: DVec3, most: usize) -> Vec<Puff> {
        let mut state = self.seed;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1 << 24)
        };
        let side = DVec3::new(-self.toward.z, 0.0, self.toward.x);
        let mut out = Vec::with_capacity(most);
        let here = self.behind(eye);
        let wall = if here > 0.0 { most / 3 } else { most };
        for i in 0..wall {
            // Billows near the front stay with it, and roll up and back.
            let (a, b, c, d) = (random(), random(), random(), random());
            let back = self.deep * (0.03 + 0.9 * a * a);
            let top = self.top(back);
            let r = self.deep * (0.07 + 0.09 * b);
            let up = (top - r).max(0.0) * c.powf(1.8) + r * 0.3;
            let across = (d - 0.5) * 9.0 * self.deep;
            let roll = self.front * 0.004 + i as f64;
            let at = self.toward * (self.front - back + 0.02 * self.deep * roll.sin()) + side * (across + eye.dot(side)) + DVec3::Y * (up + 0.02 * self.deep * roll.cos());
            let mass = self.density(at) * std::f64::consts::PI.powf(1.5) * r.powi(3) * 0.14;
            out.push(Puff::still(at, r, Mix { dust: mass, ..Default::default() }, b as f32));
        }
        // Drifts around the eye.
        let speed = self.wind();
        for _ in wall..most {
            let (a, b, c, d) = (random(), random(), random(), random());
            let span = 160.0;
            let run = ((a * span + self.front / self.speed() * speed * (0.7 + 0.5 * d)) % span) - span / 2.0;
            let r = 5.0 + 9.0 * b;
            let at = DVec3::new(eye.x, 0.0, eye.z) + self.toward * run + side * ((d * 7.13).fract() - 0.5) * span + DVec3::Y * (c * c * 26.0 + r * 0.3);
            // Together they fill the space around as densely as the storm is there.
            let count = (most - wall) as f64;
            let mass = self.density(at) * span * span * 30.0 / count;
            // They come and go at the rim, not at once.
            let fades = (1.0 - (run.abs() / (span / 2.0)).powi(6)).max(0.0);
            out.push(Puff::still(at, r, Mix { dust: mass * fades, ..Default::default() }, b as f32));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground::{CLAY, SAND};

    fn dune(haste: f32) -> (Ground, Drift, Wind) {
        // A ridge 1.5 m high across the wind, on hard ground.
        let shape = |x: f32, _: f32| ((1.5 * (-((x - 14.0) / 4.0).powi(2)).exp() - 0.02).max(0.0) + 0.001, (1.5 * (-((x - 14.0) / 4.0).powi(2)).exp() - 0.02).max(0.0) + 0.001);
        let g = Ground::new([0.0, 0.0], 0.25, [240, 5], SAND, 0.02, shape);
        (g, Drift::new(haste), Wind::new(10.0, [1.0, 0.0], 0.001, 1))
    }

    #[test]
    fn sand_starts_to_hop_where_bagnold_found() {
        // Quartz sand of 0.25 mm: a friction speed near 0.23 m/s, wind of 5 to 6 m/s.
        let u = starts_to_hop(2.5e-4);
        let wind = u / friction_speed(1.0);
        println!("friction speed {u:.3} m/s, wind {wind:.1} m/s; at 10 m/s {:.1} g/(m s) hop", 1000.0 * hopping(friction_speed(10.0), 0.82 * u));
        assert!((0.21..0.26).contains(&u) && (4.5..6.5).contains(&wind));
        // Two percent of water more than double the wind that is needed squared.
        let more = damp_holds(&SAND, 0.08);
        assert!(more > 1.3 && damp_holds(&CLAY, 0.02) < 1.01, "{more}");
    }

    #[test]
    fn dunes_walk_as_fast_as_their_sand_allows() {
        let (mut g, mut d, w) = dune(4000.0);
        let stats = |g: &Ground| {
            let row: Vec<f32> = (0..240).map(|i| g.columns[i + 2 * 240].top).collect();
            let sum: f32 = row.iter().sum();
            (row.iter().copied().fold(0.0, f32::max), row.iter().enumerate().map(|(i, h)| i as f32 * h).sum::<f32>() / sum * 0.25, sum, row)
        };
        let before = stats(&g);
        for _ in 0..60 * 20 {
            d.step(&mut g, &w, 10.0, 1.0 / 60.0);
            g.step(1.0 / 60.0);
        }
        let half = stats(&g);
        for _ in 0..60 * 20 {
            d.step(&mut g, &w, 10.0, 1.0 / 60.0);
            g.step(1.0 / 60.0);
        }
        let after = stats(&g);
        let days = 20.0 * 4000.0 / 86_400.0;
        let speed = (after.1 - half.1) / days;
        let crest = d.flux[2 * 240..3 * 240].iter().copied().fold(0.0, f32::max);
        let want = crest / SAND.density(0.0) / after.0 * 86_400.0;
        let row = &after.3;
        let steep = (1..240).map(|i| (row[i - 1] - row[i]) / 0.25).fold(0.0, f32::max).atan().to_degrees();
        let gentle = (1..240).map(|i| (row[i] - row[i - 1]) / 0.25).fold(0.0, f32::max).atan().to_degrees();
        println!("{:.2?}", (0..240).step_by(6).map(|i| row[i]).collect::<Vec<_>>());
        println!("dune {:.2} m high walks {speed:.2} m a day, flux over height says {want:.2}; lee {steep:.0} deg, windward {gentle:.0}; sand {:.1} then {:.1}", after.0, before.2, after.2);
        assert!((speed / want - 1.0).abs() < 0.35 && (26.0..39.0).contains(&steep) && gentle < 0.8 * steep);
        // Rain holds it.
        let (mut g, mut d, w) = dune(4000.0);
        g.columns.iter_mut().for_each(|c| c.wet = 0.5);
        d.step(&mut g, &w, 10.0, 1.0);
        assert!(d.flux.iter().all(|f| *f == 0.0));
    }

    #[test]
    fn dust_storms_run_and_blind_like_real_ones() {
        let mut s = DustStorm::new(1000.0, 8.0, DVec3::X, -2000.0);
        let v = s.speed();
        println!("front {:.0} km/h, wind {:.0} km/h", v * 3.6, s.wind() * 3.6);
        assert!((35.0..100.0).contains(&(v * 3.6)));
        let eye = DVec3::Y * 2.0;
        assert!(s.density(eye) == 0.0 && s.light(eye, Vec3::Y) > 0.999);
        (0..60 * 200).for_each(|_| s.step(1.0 / 60.0, 0.0));
        let see = s.sight(eye);
        println!("inside one sees {see:.1} m far, {:.1} % of the sun gets through", 100.0 * s.light(eye, Vec3::Y));
        assert!(see < 1000.0 && see > 0.5);
        let before = s.dust;
        (0..60 * 600).for_each(|_| s.step(1.0 / 60.0, 25.0));
        println!("after ten minutes of rain {:.0} % of the dust is left", 100.0 * s.dust / before);
        assert!(s.dust < 0.7 * before);
        assert!(s.puffs(eye, 200).len() == 200);
    }
}
