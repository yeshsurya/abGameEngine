//! Loose grains: heaps, slides, and sandcastles that stand while damp.
//!
//! Each grain is a ball that stands for a clump of real ones. They push apart, rub, and do not roll, as clumps of sand
//! would not. Water between grains pulls them together: a little gives damp sand its hold, but where all room is full of water
//! the pull is gone. So dry sand runs, damp sand stands in walls, and a tide brings them down.
//!
//! Method: positions are corrected until nothing overlaps (Macklin et al. 2014), many small steps per frame. The pull of water is taken from
//! [`Soil::damp_hold`] over the face of a clump, so that a wall stands as high as one of real sand, whatever the size of the clumps.
//!
//! Checked against how far columns of sand run when let go, Lube et al. (2004).
//!
//! Limits: grains do not turn; water in the grains drains and creeps by simple rules, and does not flow between them.

use ab_math::Vec3;

use crate::ground::{Soil, SAND};
use crate::rigid::RigidBody;

const G: f32 = 9.81;

#[derive(Clone, Copy, Debug)]
pub struct Grain {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Filling of the pores in this clump, 0..1.
    pub wet: f32,
    /// Seconds that it has been at rest.
    rest: f32,
}

/// Grains of one size on level ground.
#[derive(Clone, Debug)]
pub struct Grains {
    pub grains: Vec<Grain>,
    pub radius: f32,
    pub soil: Soil,
    /// Height of the ground.
    pub floor: f32,
    /// Height of water around, if any.
    pub water: Option<f32>,
    /// Rain, mm/h, and how many times faster than real wetting and drying run.
    pub rain: f32,
    pub haste: f32,
    clock: f32,
    joined: f32,
    /// Bridges of water: two grains and how the second lay from the first when they joined.
    bridges: Vec<(u32, u32, Vec3)>,
    // Grains by cell of a hashed grid.
    heads: Vec<u32>,
    next: Vec<u32>,
}

const NONE: u32 = u32::MAX;
const SUBSTEPS: usize = 6;
/// Friction between clumps as a share of that within the soil, set so that columns run as far as measured.
const RUBS: f32 = 0.21;

impl Grains {
    pub fn new(radius: f32, soil: Soil) -> Self {
        Self { grains: Vec::new(), radius, soil, floor: 0.0, water: None, rain: 0.0, haste: 1.0, clock: 0.0, joined: 0.0, bridges: Vec::new(), heads: Vec::new(), next: Vec::new() }
    }

    /// Fills a shape with grains: loose if dry, joined by water if damp; `inside` tells whether a point belongs to it.
    pub fn fill(&mut self, low: Vec3, high: Vec3, wet: f32, inside: impl Fn(Vec3) -> bool) {
        let damp = self.soil.damp_hold(wet) > 100.0;
        let (d, stirs) = (2.0 * self.radius * 1.03, 0.35);
        let (row, layer) = (d * 0.866_025_4, d * 0.816_496_6);
        let first = self.grains.len();
        let mut k = 0;
        let mut y = low.y + self.radius;
        let mut i = 0_u32;
        while y < high.y {
            let mut j = 0;
            let mut z = low.z + (k % 2) as f32 * row / 3.0;
            while z < high.z {
                let mut x = low.x + ((j + k) % 2) as f32 * 0.5 * d;
                while x < high.x {
                    i = i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // A little disorder, or they would stand like stacked cannonballs.
                    let r = |s: u32| ((i >> s) & 255) as f32 / 255.0 - 0.5;
                    let p = Vec3::new(x, y, z) + Vec3::new(r(8), 0.3 * r(24), r(16)) * self.radius * stirs;
                    if inside(p) {
                        self.grains.push(Grain { at: p, velocity: Vec3::ZERO, wet, rest: 0.0 });
                    }
                    x += d;
                }
                z += row;
                j += 1;
            }
            y += layer;
            k += 1;
        }
        if damp {
            self.join();
            // A damp shape that its strength can bear stands at rest until something wets, hits or undermines it.
            if high.y - low.y < self.stands(wet) {
                self.grains[first..].iter_mut().for_each(|g| g.rest = 1.0);
            }
        }
    }

    /// Height up to which a free-standing column of this soil bears its own weight, m: its crushing strength by Mohr and
    /// Coulomb over its weight.
    pub fn stands(&self, wet: f32) -> f32 {
        let slope = (std::f32::consts::FRAC_PI_4 + self.soil.friction.atan() / 2.0).tan();
        2.0 * (self.soil.cohesion + self.soil.damp_hold(wet)) * slope / (self.soil.density(wet) * G)
    }

    /// Grains that lie still side by side and are damp are joined by water.
    fn join(&mut self) {
        self.sort();
        let d = 2.0 * self.radius;
        let known: std::collections::HashSet<(u32, u32)> = self.bridges.iter().map(|b| (b.0, b.1)).collect();
        for (i, j) in self.pairs() {
            let (a, b) = (&self.grains[i as usize], &self.grains[j as usize]);
            let gap = b.at - a.at;
            let still = a.velocity.length_squared().max(b.velocity.length_squared()) < 0.25 * d * d;
            if still && gap.length() < 1.10 * d && !known.contains(&(i, j)) && self.soil.damp_hold(a.wet).min(self.soil.damp_hold(b.wet)) > 100.0 {
                // Not closer than they fit, or bridge and contact would work against each other.
                self.bridges.push((i, j, gap * (d / gap.length().max(1e-6)).max(1.0)));
            }
        }
    }

    /// Weight of a clump, kg.
    pub fn mass(&self) -> f32 {
        // Clumps stand for the room between them too.
        (2.0 * self.radius).powi(3) * 0.707 * self.soil.density(0.0)
    }

    fn cell(&self, p: Vec3) -> [i32; 3] {
        let s = 1.0 / (2.2 * self.radius);
        [(p.x * s).floor() as i32, (p.y * s).floor() as i32, (p.z * s).floor() as i32]
    }

    fn hash(&self, c: [i32; 3]) -> usize {
        let h = (c[0].wrapping_mul(73_856_093)) ^ (c[1].wrapping_mul(19_349_663)) ^ (c[2].wrapping_mul(83_492_791));
        h as u32 as usize & (self.heads.len() - 1)
    }

    fn sort(&mut self) {
        let size = (self.grains.len() * 2).next_power_of_two().max(64);
        self.heads.clear();
        self.heads.resize(size, NONE);
        self.next.clear();
        self.next.resize(self.grains.len(), NONE);
        for i in 0..self.grains.len() {
            let h = self.hash(self.cell(self.grains[i].at));
            self.next[i] = self.heads[h];
            self.heads[h] = i as u32;
        }
    }

    /// Pairs of grains that are close.
    fn pairs(&self) -> Vec<(u32, u32)> {
        let far = (2.2 * self.radius).powi(2);
        let mut out = Vec::with_capacity(self.grains.len() * 6);
        for (i, g) in self.grains.iter().enumerate() {
            let c = self.cell(g.at);
            let mut seen = [usize::MAX; 27];
            let mut n = 0;
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        let h = self.hash([c[0] + x, c[1] + y, c[2] + z]);
                        // Two cells can share a place in the table.
                        if seen[..n].contains(&h) {
                            continue;
                        }
                        seen[n] = h;
                        n += 1;
                        let mut j = self.heads[h];
                        while j != NONE {
                            if (j as usize) > i {
                                let o = &self.grains[j as usize];
                                if g.at.distance_squared(o.at) < far && (g.rest < 0.5 || o.rest < 0.5) {
                                    out.push((i as u32, j));
                                }
                            }
                            j = self.next[j as usize];
                        }
                    }
                }
            }
        }
        out
    }

    /// Lets time pass. Bodies push grains aside and are held up by them; `bodies` that are fixed only push.
    pub fn step(&mut self, dt: f32, bodies: &mut [RigidBody]) {
        let dt = dt.min(1.0 / 30.0);
        self.clock += dt;
        if self.clock > 0.1 {
            self.soak(self.clock * self.haste);
            // Bridges to grains that got too wet are gone, and new ones form now and then.
            let soil = self.soil;
            let grains = &self.grains;
            self.bridges.retain(|b| soil.damp_hold(grains[b.0 as usize].wet).min(soil.damp_hold(grains[b.1 as usize].wet)) > 100.0);
            self.joined += 0.1;
            if self.joined > 1.0 && self.grains.iter().any(|g| g.wet > 0.05 && g.wet < 0.8 && g.rest < 0.5) {
                self.joined = 0.0;
                self.join();
            }
            self.clock = 0.0;
        }
        self.sort();
        let pairs = self.pairs();
        let h = dt / SUBSTEPS as f32;
        let d = 2.0 * self.radius;
        let mass = self.mass();
        // Balls that cannot roll hold a heap better than their friction says, so it is set lower.
        let friction = RUBS * self.soil.friction;
        // Pull between two clumps, N: the hold of damp sand over the face of one.
        let holds: Vec<f32> = self.grains.iter().map(|g| self.soil.damp_hold(g.wet.max(0.02)) * d * d * 0.5).collect();
        let mut before: Vec<Vec3> = self.grains.iter().map(|g| g.at).collect();
        for _ in 0..SUBSTEPS {
            for (g, b) in self.grains.iter_mut().zip(&mut before) {
                *b = g.at;
                if g.rest >= 0.5 {
                    continue;
                }
                let under = self.water.is_some_and(|w| g.at.y < w);
                let pull = if under { G * (1.0 - 1000.0 / self.soil.density(1.0)) } else { G };
                g.velocity.y -= pull * h;
                if under {
                    g.velocity *= 1.0 - (10.0 * h).min(0.5);
                }
                // Clumps lose nearly all speed when they hit.
                g.velocity = g.velocity.clamp_length_max(0.4 * self.radius / h);
                g.at += g.velocity * h;
            }
            for _ in 0..2 {
                for &(i, j) in &pairs {
                    let (i, j) = (i as usize, j as usize);
                    let (a, b) = (self.grains[i], self.grains[j]);
                    let gap = b.at - a.at;
                    let hold = holds[i].min(holds[j]);
                    let far = if hold > 0.0 { 1.08 * d } else { d };
                    let square = gap.length_squared();
                    if square > far * far {
                        continue;
                    }
                    let long = square.sqrt();
                    let over = d - long;
                    let n = gap / long.max(1e-6);
                    // A sleeping grain counts as very heavy.
                    let (wa, wb) = (if a.rest >= 0.5 { 0.0 } else { 1.0 }, if b.rest >= 0.5 { 0.0 } else { 1.0 });
                    // The lower of two gives way less, so that heaps bear their own weight in few rounds. Only up and down: sideways
                    // an unequal share would make heaps creep, and between joined grains it would lift them.
                    let tall = if hold > 0.0 { 0.0 } else { (gap.y / long.max(1e-6)).clamp(-1.0, 1.0) * 0.7 };
                    let all: f32 = wa + wb;
                    if all == 0.0 {
                        continue;
                    }
                    // How much opening the pull of water can undo in this step. It holds, but does not squeeze.
                    let most = hold * h * h / mass;
                    // Grains that already overlapped part gently; only what they close in now is stopped at once.
                    let closes = -((b.at - before[j]) - (a.at - before[i])).dot(n);
                    let push = if over > 0.0 { over } else { -((-closes).max(0.0).min(most)) };
                    let gentle = (push - closes.max(0.0) - 0.05 * h).max(0.0);
                    let (sa, sb) = (wa / all, wb / all);
                    let (ua, ub) = { let (a, b) = (wa * (1.0 - tall), wb * (1.0 + tall)); (a / (a + b), b / (a + b)) };
                    let (na, nb) = (Vec3::new(n.x * sa, n.y * ua, n.z * sa), Vec3::new(n.x * sb, n.y * ub, n.z * sb));
                    let (pa, pb) = (-na * push, nb * push);
                    // Rubbing undoes sliding as far as the push, and the pull of water, allow.
                    let slid = (b.at + pb - before[j]) - (a.at + pa - before[i]);
                    let slid = slid - n * slid.dot(n);
                    let can = friction * push.max(0.0) + most;
                    let back = slid.clamp_length_max(can) / all;
                    self.grains[i].at += pa + back * wa;
                    self.grains[j].at += pb - back * wb;
                    before[i] -= na * gentle;
                    before[j] += nb * gentle;
                }
                // A bridge holds its grains as they lay, up to its strength, and snaps when stretched.
                let mut snapped = false;
                for b in &mut self.bridges {
                    let (i, j) = (b.0 as usize, b.1 as usize);
                    let off = self.grains[j].at - self.grains[i].at - b.2;
                    if off.length_squared() > (0.06 * d).powi(2) {
                        b.0 = NONE;
                        snapped = true;
                        continue;
                    }
                    let (wa, wb) = (if self.grains[i].rest >= 0.5 { 0.0 } else { 1.0 }, if self.grains[j].rest >= 0.5 { 0.0 } else { 1.0 });
                    let all: f32 = wa + wb;
                    if all > 0.0 {
                        let pull = off.clamp_length_max(4.0 * holds[i].min(holds[j]) * h * h / mass) * 0.5;
                        self.grains[i].at += pull * (wa / all);
                        self.grains[j].at -= pull * (wb / all);
                    }
                }
                if snapped {
                    self.bridges.retain(|b| b.0 != NONE);
                }
                for (i, g) in self.grains.iter_mut().enumerate() {
                    let low = self.floor + self.radius;
                    if g.at.y < low {
                        let push = low - g.at.y;
                        g.at.y = low;
                        let slid = (g.at - before[i]).with_y(0.0);
                        g.at -= slid.clamp_length_max(friction * push + holds[i] * h * h / mass);
                    }
                }
            }
            self.press(&before, bodies, h, mass);
            for (g, b) in self.grains.iter_mut().zip(&before) {
                g.velocity = (g.at - *b) / h;
            }
        }
        let still = 0.6 * self.radius;
        for g in &mut self.grains {
            if g.velocity.length() < still {
                g.rest += dt;
            } else {
                g.rest = 0.0;
            }
        }
        // Grains near one that moves wake up.
        let quick: Vec<Vec3> = self.grains.iter().filter(|g| g.velocity.length() > 1.5 * still).map(|g| g.at).collect();
        for p in quick {
            self.wake(p, 2.3 * self.radius);
        }
    }

    /// Bodies and grains push each other.
    fn press(&mut self, before: &[Vec3], bodies: &mut [RigidBody], h: f32, mass: f32) {
        for b in bodies {
            let reach = b.reach() as f32 + self.radius;
            let middle = b.position.as_vec3();
            if !middle.is_finite() || middle.y < -500.0 {
                continue;
            }
            for i in 0..self.grains.len() {
                let g = self.grains[i];
                if g.at.distance_squared(middle) > reach * reach {
                    continue;
                }
                let (gap, out) = b.distance(g.at.as_dvec3());
                let over = self.radius - gap as f32;
                if over <= 0.0 {
                    continue;
                }
                let out = out.as_vec3();
                // Shared by weight; a clump that lies on others is as good as heavier.
                let wg = 1.0 / (mass * 3.0);
                let wb = if b.is_fixed() { 0.0 } else { 1.0 / b.mass as f32 };
                let push = out * over * wg / (wg + wb);
                let moves = b.velocity_at(g.at.as_dvec3()).as_vec3() * h;
                let slid = g.at + push - before[i] - moves;
                let slid = slid - out * slid.dot(out);
                let back = slid.clamp_length_max(self.soil.friction * over);
                let g = &mut self.grains[i];
                g.at += push - back;
                g.rest = 0.0;
                if wb > 0.0 {
                    let impulse = (back - push).as_dvec3() * f64::from(mass * 3.0 / h);
                    // No more than stops it.
                    let speed = b.velocity_at(g.at.as_dvec3()).length() + 0.02;
                    b.push(impulse.clamp_length_max(b.mass * speed * 0.5), g.at.as_dvec3());
                }
            }
        }
    }

    /// Wakes grains around a place.
    pub fn wake(&mut self, at: Vec3, far: f32) {
        for g in &mut self.grains {
            if g.at.distance_squared(at) < far * far {
                g.rest = 0.0;
            }
        }
    }

    /// Rain, tides, creeping and drying.
    fn soak(&mut self, dt: f32) {
        // Water that reaches grains from below creeps up as high as sand can pull it.
        let rises = self.soil.suction * 1.6;
        let room = self.soil.room * (2.0 * self.radius).powi(3) * 0.707;
        let falls = self.rain / 3.6e6 * dt * (2.0 * self.radius).powi(2) * 0.866 / room;
        let mut tops: std::collections::HashMap<(i32, i32), f32> = std::collections::HashMap::new();
        let size = 2.0 * self.radius;
        if falls > 0.0 {
            for g in &self.grains {
                let t = tops.entry(((g.at.x / size).floor() as i32, (g.at.z / size).floor() as i32)).or_insert(f32::MIN);
                *t = t.max(g.at.y);
            }
        }
        for g in &mut self.grains {
            let was = g.wet;
            if let Some(w) = self.water {
                let up = g.at.y - w;
                let wants = if up < 0.0 { 1.0 } else { 0.9 * (1.0 - up / rises).max(0.0) };
                if wants > g.wet {
                    let pace = if up < 0.0 { 2.0 } else { 0.05 };
                    g.wet += (wants - g.wet) * (pace * dt).min(1.0);
                }
            }
            if falls > 0.0 {
                let top = tops[&((g.at.x / size).floor() as i32, (g.at.z / size).floor() as i32)];
                // Sand lets rain through: a few layers share it.
                let deep = (top - g.at.y) / size;
                g.wet = (g.wet + falls * (-deep / 4.0).exp() / 4.0).min(1.0);
            }
            // Sand that loses its hold gives way, and wakes what stands on it once it moves.
            if g.wet > was + 1e-4 && g.wet > 0.7 {
                g.rest = 0.0;
            }
        }
    }

    /// Highest grain, and distance from an axis within which 99 % of all lie, m.
    pub fn spread(&self, x: f32, z: f32) -> (f32, f32) {
        let mut out: Vec<f32> = self.grains.iter().map(|g| (g.at.x - x).hypot(g.at.z - z)).collect();
        out.sort_by(f32::total_cmp);
        let high = self.grains.iter().map(|g| g.at.y + self.radius).fold(self.floor, f32::max);
        (high - self.floor, out.get(out.len() * 99 / 100).copied().unwrap_or(0.0))
    }
}

impl Default for Grains {
    fn default() -> Self {
        Self::new(0.02, SAND)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::rigid::Shape;
    use ab_math::{DQuat, DVec3};

    fn column(radius: f32, high: f32, wet: f32) -> Grains {
        let mut g = Grains::new(0.012, SAND);
        g.fill(Vec3::new(-radius, 0.0, -radius), Vec3::new(radius, high, radius), wet, |p| p.x.hypot(p.z) < radius - 0.008 && p.y < high - 0.008);
        g
    }

    #[test]
    fn dry_columns_run_as_far_as_measured() {
        for a in [0.8_f32, 1.4] {
            let r = 0.15;
            let mut g = column(r, a * r, 0.0);
            (0..60 * 4).for_each(|_| g.step(1.0 / 60.0, &mut []));
            let (high, out) = g.spread(0.0, 0.0);
            let want = r * (1.0 + 1.24 * a);
            println!("{} grains, height over radius {a}: runs to {out:.3} m, Lube {want:.3}; {high:.3} m high", g.grains.len());
            assert!((out / want - 1.0).abs() < 0.20);
        }
    }

    #[test]
    fn castles_stand_when_damp_and_fall_when_flooded() {
        let run = |wet: f32, tide: Option<f32>| {
            let mut g = column(0.12, 0.30, wet);
            (0..60 * 2).for_each(|_| g.step(1.0 / 60.0, &mut []));
            g.water = tide;
            g.haste = 20.0;
            (0..60 * 5).for_each(|_| g.step(1.0 / 60.0, &mut []));
            g.spread(0.0, 0.0)
        };
        let (dry, damp, flooded) = (run(0.0, None), run(0.2, None), run(0.2, Some(0.12)));
        println!("30 cm tower: dry {dry:.2?}, damp {damp:.2?}, flooded {flooded:.2?}");
        let most = column(0.12, 0.30, 0.2).stands(0.2);
        println!("by its strength a tower can stand {most:.2} m");
        assert!((0.3..0.8).contains(&most));
        assert!(dry.0 < 0.18 && damp.0 > 0.27 && flooded.0 < 0.8 * damp.0);
    }

    #[test]
    fn a_ball_makes_a_crater_and_is_held() {
        let mut g = column(0.28, 0.14, 0.0);
        let n = g.grains.len();
        let start = std::time::Instant::now();
        let mut b = [RigidBody::new(Shape::Sphere { radius: 0.05 }, MILD_STEEL, DVec3::new(0.0, 0.5, 0.0), DQuat::IDENTITY).with_density(4000.0)];
        for _ in 0..120 {
            b[0].velocity.y -= 9.81 / 60.0;
            let v = b[0].velocity;
            b[0].position += v / 60.0;
            g.step(1.0 / 60.0, &mut b);
        }
        println!("{n} grains, {:.2} ms a frame; ball rests at {:.3} m with {:.3} m/s", start.elapsed().as_secs_f64() * 1000.0 / 120.0, b[0].position.y, b[0].velocity.length());
        assert!(b[0].position.y > 0.03 && b[0].position.y < 0.20 && b[0].velocity.length() < 0.3);
    }
}
