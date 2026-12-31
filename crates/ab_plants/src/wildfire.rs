//! Fire that runs through grass and up into trees.
//!
//! Grass fire spreads at the speeds that Cheney, Gould & Catchpole (1998) measured in Australia, by wind, dryness of
//! the dead grass and how much of it is dead; green grass hardly burns. The flames lean and stretch downwind, so a fire
//! that starts at a point grows into an oval.
//!
//! In a tree, leaves catch fire once heat has boiled their water off, and light the leaves above them. Whether the whole crown goes up
//! depends on how much water is in it. Wood chars from outside as in [`ab_physics::wood`]; thin
//! limbs burn through and fall.
//!
//! Sources: spread in grass, code of the CSIRO grassland models; heat to light leaves: Rothermel (1972); length of flames in grass:
//! Byram (1959); warmth above flames: Heskestad for trees, Van Wagner (1973) for grass. All but Heskestad from memory. How long
//! grass and leaves burn and how heat gets to leaves are estimates.
//!
//! Uphill it doubles its speed for each 10 degrees (McArthur); downhill it slows as CSIRO's Kataburn has it, to 0.57 at 20 degrees.
//! Narrow fires are slower than wide ones, the more so in strong wind (Cheney & Gould 1995; numbers from memory). Fires pull each
//! other in and throw embers through [`ab_physics::firewind`].
//!
//! Limits: small fires that spread slowly at first are only so with [`GrassFire::grows`].

use std::sync::Arc;

use ab_math::{DVec3, Vec3};
use ab_physics::firewind::{Land, Plume};
use ab_physics::fire::{plume_warmth, Flame};
use ab_physics::smoke::{Mix, Source};
use ab_physics::wood::{settled_moisture, Around, Timber};

use crate::life::Habit;
use crate::sway::Sway;
use crate::tree::Tree;

/// Heat of dry leaves and grass, J/kg.
const HEAT: f64 = 1.86e7;
/// Seconds that a spot of grass flames.
const GRASS_BURNS: f32 = 9.0;

/// Speed of a grass fire with the wind, m/s. `wind` is 10 m up, m/s; `moisture` that of dead grass, 0..1; `dead`
/// the share of dead grass, 0..1.
pub fn grass_speed(wind: f32, moisture: f32, dead: f32) -> f32 {
    let w = wind * 3.6;
    let m = moisture * 100.0;
    let wet = if m <= 12.0 {
        (-0.108 * m).exp()
    } else if w <= 10.0 {
        0.684 - 0.0342 * m
    } else {
        0.547 - 0.0228 * m
    };
    let d = dead * 100.0;
    let cured = if d < 20.0 { 0.0 } else { 1.036 / (1.0 + 103.989 * (-0.0996 * (d - 20.0)).exp()) };
    let run = if w < 5.0 { 0.054 + 0.269 * w } else { 1.4 + 0.838 * (w - 5.0).powf(0.844) };
    run * wet.max(0.0) * cured / 3.6
}

/// Moisture of dead grass in air of a temperature, K, and relative humidity, 0..1.
pub fn grass_moisture(temperature: f32, humidity: f32) -> f32 {
    ((9.58 - 0.205 * (temperature - 273.15) + 13.8 * humidity) / 100.0).clamp(0.02, 0.35)
}

/// How much longer than wide a fire gets, by the wind in m/s.
fn stretch(wind: f32) -> f32 {
    let w = wind * 3.6;
    if w < 5.0 { 1.0 } else { 1.1 * w.powf(0.464) }
}

/// Speed on a slope against that on level ground. `tilt` is the rise for each meter along the way of the fire.
pub fn slope_speed(tilt: f32) -> f32 {
    let c = (0.1 * tilt.atan().to_degrees().abs().min(20.0)).exp2();
    if tilt >= 0.0 { c } else { c / (2.0 * c - 1.0) }
}

/// Speed of a head fire as wide as `wide` m, against that of a very wide one.
pub fn narrow_speed(wide: f32, wind: f32) -> f32 {
    (-(0.859 + 2.036 * wind) / wide.max(0.5)).exp()
}

/// Fire in a square field of grass.
#[derive(Clone, Debug)]
pub struct GrassFire {
    corner: [f32; 2],
    cell: f32,
    count: usize,
    /// Time at which each spot caught fire; infinite before.
    lit: Vec<f32>,
    /// How far the fire has come toward each spot, 0..1.
    near: Vec<f32>,
    /// Time by which a spot that has just caught fire was ahead of the step, s.
    ahead: Vec<f32>,
    /// Dry grass, kg/m^2.
    pub fuel: f32,
    /// Share that is dead, 0..1, and its moisture.
    pub dead: f32,
    pub moisture: f32,
    pub time: f32,
    /// Speed of the front last step, m/s.
    front: Vec<f32>,
    /// Whether narrow fires are slower than wide ones.
    pub grows: bool,
    land: Option<Arc<Land>>,
    /// Fire that each spot belongs to, and with which other each fire has met.
    fire: Vec<u32>,
    met: Vec<u32>,
    /// Width of each fire across the wind, m.
    wide: Vec<f32>,
}

impl GrassFire {
    pub fn new(corner: [f32; 2], cell: f32, count: usize, fuel: f32, dead: f32, moisture: f32) -> Self {
        let n = count * count;
        Self { corner, cell, count, lit: vec![f32::INFINITY; n], near: vec![0.0; n], ahead: vec![0.0; n], fuel, dead, moisture, time: 0.0, front: vec![0.0; n], grows: false, land: None, fire: vec![0; n], met: Vec::new(), wide: Vec::new() }
    }

    /// Lays the field over hills.
    pub fn on(mut self, land: Arc<Land>) -> Self {
        self.land = Some(land);
        self
    }

    /// Fire that a fire has become after it met others.
    fn root(&self, mut fire: u32) -> u32 {
        while self.met[fire as usize] != fire {
            fire = self.met[fire as usize];
        }
        fire
    }

    /// Number of fires that have not met.
    pub fn fires(&self) -> usize {
        (0..self.met.len()).filter(|i| self.met[*i] == *i as u32).count()
    }

    fn slot(&self, x: f32, z: f32) -> Option<usize> {
        let [i, k] = [(x - self.corner[0]) / self.cell, (z - self.corner[1]) / self.cell].map(f32::floor);
        let n = self.count as f32;
        (i >= 0.0 && k >= 0.0 && i < n && k < n).then(|| i as usize + k as usize * self.count)
    }

    fn place(&self, slot: usize) -> Vec3 {
        let (i, k) = (slot % self.count, slot / self.count);
        let (x, z) = (self.corner[0] + (i as f32 + 0.5) * self.cell, self.corner[1] + (k as f32 + 0.5) * self.cell);
        Vec3::new(x, self.land.as_ref().map_or(0.0, |l| l.height(x, z)), z)
    }

    /// Sets grass on fire. Returns whether it caught: green or wet grass does not.
    pub fn light(&mut self, x: f32, z: f32) -> bool {
        // Below this moisture dead grass keeps burning in light wind.
        if self.dead < 0.3 || self.moisture > 0.19 {
            return false;
        }
        match self.slot(x, z) {
            Some(i) if self.lit[i].is_infinite() => {
                self.lit[i] = self.time;
                self.front[i] = 0.05;
                // Next to a fire it is part of that.
                let (n, x, z) = (self.count as i32, (i % self.count) as i32, (i / self.count) as i32);
                let near = (-1..=1).flat_map(|k| (-1..=1).map(move |j| (x + j, z + k))).filter(|(x, z)| *x >= 0 && *z >= 0 && *x < n && *z < n).map(|(x, z)| (x + z * n) as usize).find(|j| *j != i && self.lit[*j].is_finite());
                self.fire[i] = near.map_or(self.met.len() as u32, |j| self.fire[j]);
                if near.is_none() {
                    self.met.push(self.met.len() as u32);
                    self.wide.push(self.cell);
                }
                true
            }
            _ => false,
        }
    }

    /// Makes a strip bare, such as a path, or wets it.
    pub fn clear(&mut self, x: f32, z: f32) {
        if let Some(i) = self.slot(x, z) {
            self.lit[i] = f32::NEG_INFINITY;
        }
    }

    /// Lets time pass. Rain, mm per hour, ends it.
    pub fn step(&mut self, dt: f32, wind: &dyn Fn(Vec3) -> Vec3, rain: f32) {
        self.step_in(dt, &|p, _| wind(p + Vec3::Y * 10.0), rain);
    }

    /// [`Self::step`] with wind by place on the ground and number of the fire there, as [`ab_physics::Wind::at_grass_fire`]
    /// gives it.
    pub fn step_in(&mut self, dt: f32, wind: &dyn Fn(Vec3, u32) -> Vec3, rain: f32) {
        self.time += dt;
        self.moisture = (self.moisture + rain * dt / 3600.0 * 0.6).min(0.6);
        let around: Vec<(i32, i32)> = (-2..=2).flat_map(|k| (-2..=2).map(move |i| (i, k))).filter(|(i, k)| (i % 2 != 0 || k % 2 != 0) && (*i, *k) != (0, 0)).collect();
        let n = self.count as i32;
        let mut near = std::mem::take(&mut self.near);
        let mut speed = vec![0.0_f32; near.len()];
        let mut lights = vec![0_u32; near.len()];
        let mut ends = vec![(f32::MAX, f32::MIN); self.met.len()];
        for s in 0..self.lit.len() {
            let t = self.time - self.lit[s];
            // Old ash lights nothing.
            if !(0.0..240.0).contains(&t) {
                continue;
            }
            // Fires that touch become one.
            for (i, k) in [(1, 0), (0, 1), (1, 1), (-1, 1)] {
                let (x, z) = (s as i32 % n + i, s as i32 / n + k);
                if x >= 0 && x < n && z < n && self.lit[(x + z * n) as usize].is_finite() {
                    let (a, b) = (self.root(self.fire[s]), self.root(self.fire[(x + z * n) as usize]));
                    self.met[a.max(b) as usize] = a.min(b);
                }
            }
            let own = self.root(self.fire[s]);
            let open: Vec<(i32, i32)> = around
                .iter()
                .copied()
                .filter(|(i, k)| {
                    let (x, z) = (s as i32 % n + i, s as i32 / n + k);
                    x >= 0 && z >= 0 && x < n && z < n && self.lit[(x + z * n) as usize] == f32::INFINITY
                })
                .collect();
            if open.is_empty() {
                continue;
            }
            let here = self.place(s);
            let v = wind(here, own).with_y(0.0);
            let blows = v.length();
            let mut head = grass_speed(blows, self.moisture, self.dead);
            if t < GRASS_BURNS && blows > 0.1 {
                let off = here.dot(Vec3::new(-v.z, 0.0, v.x) / blows);
                let e = &mut ends[own as usize];
                *e = (e.0.min(off), e.1.max(off));
            }
            if self.grows {
                let creeps = grass_speed(0.0, self.moisture, self.dead);
                head = creeps + (head - creeps) * narrow_speed(self.wide[own as usize], blows);
            }
            let tilt = self.land.as_ref().map_or([0.0; 2], |l| l.slope(here.x, here.z));
            let long = stretch(blows);
            let out = (1.0 - 1.0 / (long * long)).max(0.0).sqrt();
            for (i, k) in open {
                let way = Vec3::new(i as f32, 0.0, k as f32);
                let along = if blows > 0.1 { way.normalize().dot(v / blows) } else { 0.0 };
                let d = way.normalize();
                let run = head * (1.0 - out) / (1.0 - out * along) * slope_speed(d.x * tilt[0] + d.z * tilt[1]);
                let to = ((s as i32 % n + i) + (s as i32 / n + k) * n) as usize;
                let share = run * (dt + self.ahead[s]) / (way.length() * self.cell);
                if share > speed[to] {
                    speed[to] = share;
                    lights[to] = own;
                    self.front[to] = run;
                }
            }
        }
        self.ahead.fill(0.0);
        for (i, s) in speed.into_iter().enumerate() {
            near[i] += s;
            if near[i] >= 1.0 && self.lit[i] == f32::INFINITY {
                self.ahead[i] = ((near[i] - 1.0) / s * dt).min(dt);
                self.lit[i] = self.time - self.ahead[i];
                self.fire[i] = lights[i];
            }
        }
        for (w, (a, b)) in self.wide.iter_mut().zip(ends) {
            // Gusts turn, so the width is evened out over some seconds.
            let now = (b - a).max(0.0) + self.cell;
            *w += (now - *w) * if b > a && now > *w { 1.0 } else { (dt / 10.0).min(1.0) };
        }
        self.near = near;
    }

    /// Burnt ground, m^2.
    pub fn burnt(&self) -> f32 {
        self.lit.iter().filter(|t| t.is_finite()).count() as f32 * self.cell * self.cell
    }

    /// How black the ground is at a place, 0..1.
    pub fn ash_at(&self, x: f32, z: f32) -> f32 {
        self.slot(x, z).map_or(0.0, |i| if self.lit[i].is_finite() { ((self.time - self.lit[i]) / GRASS_BURNS).clamp(0.0, 1.0) } else { 0.0 })
    }

    /// Places in flames now, with the length of the flames, m, and heat, W/m^2 of ground.
    pub fn flames(&self) -> impl Iterator<Item = (Vec3, f32, f32)> + '_ {
        (0..self.lit.len()).filter_map(|i| {
            let t = self.time - self.lit[i];
            (0.0..GRASS_BURNS).contains(&t).then(|| {
                let burns = self.fuel * self.dead.max(0.3);
                // Byram: heat of each meter of front, kW, and what length of flame it makes.
                let front = HEAT as f32 / 1000.0 * burns * self.front[i];
                let fades = (1.0 - t / GRASS_BURNS).powf(0.6);
                (self.place(i), 0.0775 * front.max(1.0).powf(0.46) * (0.35 + 0.65 * fades), HEAT as f32 * burns / GRASS_BURNS)
            })
        })
    }

    /// Flames gathered into patches as wide as `size` m, for [`ab_physics::Wind::burn`].
    pub fn plumes(&self, size: f32) -> Vec<Plume> {
        let mut all: std::collections::BTreeMap<(i32, i32, u32), (DVec3, f32, f32)> = Default::default();
        let ground = self.cell * self.cell;
        for (at, long, heat) in self.flames() {
            let own = self.slot(at.x, at.z).map_or(0, |i| self.root(self.fire[i]));
            let e = all.entry(((at.x / size).floor() as i32, (at.z / size).floor() as i32, own)).or_default();
            let power = heat * ground;
            *e = (e.0 + at.as_dvec3() * f64::from(power), e.1 + power, e.2 + long * power);
        }
        all.into_iter().map(|((_, _, group), (at, power, long))| Plume { at: at / f64::from(power), power, long: long / power, wide: (power / (HEAT as f32 * self.fuel * self.dead.max(0.3) / GRASS_BURNS)).sqrt().max(self.cell), group }).collect()
    }

    /// Where smoke rises now.
    pub fn sources(&self) -> impl Iterator<Item = Source> + '_ {
        let ground = f64::from(self.cell * self.cell);
        self.flames().map(move |(at, long, heat)| {
            let heat = f64::from(heat) * ground;
            Source { at: (at + Vec3::Y * long * 0.8).as_dvec3(), width: f64::from(self.cell), heat: 0.7 * heat, mix: Mix::of_leaves(heat / HEAT, f64::from(self.moisture)) }
        })
    }

    pub fn is_out(&self) -> bool {
        self.flames().next().is_none()
    }
}

/// What burns on one limb.
#[derive(Clone, Debug)]
struct LimbFire {
    /// Dry leaves with the finest twigs, kg, at first and now.
    leaves: f64,
    left: f64,
    /// Heat that they have taken up, J for each kg.
    warmed: f64,
    burning: bool,
    /// Heat of burning leaves, W, and their smoke, kg/s.
    power: f64,
    smoke: Mix,
    wood: Timber,
    flame: Flame,
    /// Middle of the limb.
    at: Vec3,
    gone: bool,
}

/// Fire in the crown of a tree.
#[derive(Clone, Debug)]
pub struct TreeFire {
    limbs: Vec<LimbFire>,
    /// Water in the leaves for each kg that is dry: 1 to 1.5 in live ones, 0.1 in dead ones.
    pub moisture: f64,
    /// Area of a kg of leaves, both sides, m^2.
    area: f64,
    pub around: Around,
}

impl TreeFire {
    /// `moisture` of the leaves; the wood is as wet as in a living tree if they are, and air-dry if they are dead.
    pub fn new(tree: &Tree, sway: &Sway, moisture: f32, leafiness: f32) -> Self {
        let habit = Habit::of(&tree.species);
        let n = sway.limbs();
        let mut leaves = vec![0.0_f64; n];
        for i in 0..tree.joints.len() {
            let b = sway.limb_of[i];
            if tree.has_leaves(i) {
                leaves[b] += f64::from(tree.species.leaf_area * habit.leaf_mass / 1000.0 * leafiness);
            }
            // Twigs thinner than a pencil burn with the leaves.
            if tree.joints[i].radius < 0.0045 {
                leaves[b] += f64::from(tree.joint_mass(i)) * 0.45;
            }
        }
        let wood = tree.species.timber();
        let damp = if moisture > 0.5 { wood.living } else { f64::from(moisture).min(0.25) };
        let limbs = (0..n)
            .map(|b| {
                let (_, at, thick) = sway.limb_place(b);
                let wood = Timber::log(wood, f64::from(thick).max(0.006), 1.0, damp);
                LimbFire { leaves: leaves[b], left: leaves[b], warmed: 0.0, burning: false, power: 0.0, smoke: Mix::default(), wood, flame: Flame::default(), at, gone: false }
            })
            .collect();
        Self { limbs, moisture: f64::from(moisture), area: 2000.0 / f64::from(habit.leaf_mass), around: Around::default() }
    }

    /// Heat of all flames, W.
    pub fn power(&self) -> f32 {
        self.limbs.iter().map(|l| l.power + l.flame.power).sum::<f64>() as f32
    }

    /// Share of the leaves that has burned.
    pub fn burnt(&self) -> f32 {
        let (all, left) = self.limbs.iter().fold((0.0, 0.0), |s, l| (s.0 + l.leaves, s.1 + l.left));
        (1.0 - left / f64::max(all, 1e-9)) as f32
    }

    /// Burning limbs: middle of each, heat, W, and temperature of the wood, K.
    pub fn flames(&self) -> impl Iterator<Item = (Vec3, f32, f32)> + '_ {
        self.limbs.iter().filter(|l| !l.gone && l.power + l.flame.power > 100.0).map(|l| (l.at, (l.power + l.flame.power) as f32, l.wood.skin() as f32))
    }

    /// Where smoke rises now; the tree is taken at its own place.
    pub fn sources(&self) -> impl Iterator<Item = Source> + '_ {
        self.limbs.iter().filter(|l| !l.gone).filter_map(|l| {
            let mix = l.smoke + l.flame.smoke;
            let heat = 0.7 * (l.power + l.flame.power) + 2000.0 * 100.0 * mix.water;
            (mix.dry() + mix.water > 1e-7).then(|| Source { at: l.at.as_dvec3() + DVec3::Y * if l.power > 0.0 { 1.0 } else { 0.2 }, width: 0.8, heat, mix })
        })
    }

    /// How much of the bark of a limb has turned to char, 0..1.
    pub fn black(&self, limb: usize) -> f32 {
        (self.limbs[limb].wood.charred() / 0.002).clamp(0.0, 1.0) as f32
    }

    /// Lets time pass and weakens the tree. `below` are flames under or beside it: place, length of flame, m, and heat,
    /// W, as those of [`GrassFire::flames`] times the ground they stand on. The tree is taken at its own place, unturned.
    pub fn step(&mut self, dt: f32, sway: &mut Sway, wind: Vec3, below: &[(Vec3, f32, f32)]) {
        let dt = f64::from(dt);
        let air = self.around.temperature;
        for (b, l) in self.limbs.iter_mut().enumerate() {
            l.gone = sway.is_gone(b);
        }
        // Flames of leaves stand over the whole limb, not over a point.
        let sources: Vec<(DVec3, f64, f64)> = self
            .limbs
            .iter()
            .filter(|l| !l.gone && l.power + l.flame.power > 100.0)
            .map(|l| (l.at.as_dvec3(), l.power + l.flame.power, 0.4))
            .collect();
        let total: f64 = sources.iter().map(|s| s.1).sum::<f64>() + below.iter().map(|s| f64::from(s.2)).sum::<f64>();
        // Hot air leans with the wind as it rises.
        let rises = 1.93 * (total / 1000.0).max(0.1).powf(0.2);
        let slant = wind.with_y(0.0).as_dvec3() / rises;
        for i in 0..self.limbs.len() {
            let l = &self.limbs[i];
            if l.gone || (l.left <= 0.0 && l.wood.is_gone()) {
                continue;
            }
            let at = l.at.as_dvec3();
            let (mut shine, mut plume, mut height) = (0.0, 0.0, 0.0);
            for (p, power, size) in &sources {
                let up = at.y - p.y;
                let d = at.distance(*p).max(0.5);
                shine += 0.3 * power / (4.0 * std::f64::consts::PI * d * d);
                if up > -0.3 {
                    let off = (at - *p - slant * up.max(0.0)).with_y(0.0).length();
                    let wide = 0.4 + size + 0.13 * up.max(0.0);
                    let part = power * (-(off / wide).powi(2)).exp();
                    plume += part;
                    height += part * up.max(0.0);
                }
            }
            let mut warmth = if plume > 0.0 { plume_warmth(plume, (height / plume).max(0.6)) } else { 0.0 };
            // A front of burning grass is a line: Van Wagner (1973) found 3.9 I^(2/3) / z, with I in kW for each meter.
            for (p, long, power) in below {
                let (p, long) = (p.as_dvec3(), f64::from(*long));
                let up = (at.y - p.y).max(0.1);
                let d = at.distance(p + DVec3::Y * long.min(up) * 0.5).max(0.5);
                shine += 0.3 * f64::from(*power) / (4.0 * std::f64::consts::PI * d * d);
                let off = (at - p - slant * up).with_y(0.0).length();
                let near = (-(off / (1.0 + 0.13 * up)).powi(2)).exp();
                let front = (long / 0.0775).powf(1.0 / 0.46);
                let over = if up < 0.8 * long { 900.0 } else { (3.9 * front.powf(2.0 / 3.0) / up).min(900.0) };
                warmth = warmth.max(over * near);
            }
            let l = &mut self.limbs[i];
            // Thin leaves take heat from hot air well.
            let gets = (shine.min(60_000.0) * 0.5 + 45.0 * warmth) - 45.0 * (l.warmed / 2500.0).min(280.0) * 0.6;
            let needs = 1000.0 * (581.0 + 2594.0 * self.moisture);
            if l.left > 0.0 && !l.burning {
                // Leaves of a bunch shade each other: a third of their area is open to the heat.
                l.warmed = (l.warmed + gets * self.area * 0.33 * dt).max(0.0);
                l.burning = l.warmed > needs && (shine > 2000.0 || warmth > 250.0);
            }
            l.power = 0.0;
            // Leaves that heat up give off steam, and scorched ones some tar.
            let boils = if l.left > 0.0 && !l.burning && l.warmed > 200_000.0 { (gets * self.area * 0.33 * l.left / 2.6e6).max(0.0) } else { 0.0 };
            let dries = boils.min(self.moisture * l.left / 5.0);
            l.smoke = Mix { soot: 0.0, tar: 0.01 * dries, water: dries, dust: 0.0 };
            if l.burning {
                // Gone within half a minute, more slowly when damp.
                let lasts = 9.0 * (1.0 + self.moisture);
                let burned = (l.leaves / lasts * dt).min(l.left);
                l.left -= burned;
                // Water that boils off takes its part.
                l.power = burned / dt * (HEAT * 0.85 - 2.6e6 * self.moisture);
                l.smoke = Mix::of_leaves(burned / dt, self.moisture);
                l.burning = l.left > 0.0;
            }
            let own = if l.power > 0.0 { 25_000.0 } else { 0.0 };
            let skin = l.wood.skin();
            let around = Around {
                heat: shine.min(60_000.0) + 25.0 * (warmth + air - skin).max(0.0) + own + l.flame.back(l.wood.size[0], skin),
                wind: f64::from(wind.length()) * 0.5,
                ..self.around
            };
            l.wood.step(dt, &around);
            l.flame.follow(&l.wood, own > 0.0 || warmth > 500.0, around.wind * 0.5, dt);
            let wood = &l.wood;
            let sound = 1.0 - wood.charred() / (wood.size[0] / 2.0);
            let left = if l.leaves > 0.0 { l.left / l.leaves } else { 1.0 };
            sway.char_limb(i, sound as f32, left as f32);
        }
        for (b, l) in self.limbs.iter_mut().enumerate() {
            if !l.gone {
                l.at = sway.limb_place(b).1;
            }
        }
    }
}

/// Moisture of dead leaves and twigs in this air.
pub fn dead_moisture(temperature: f32, humidity: f32) -> f32 {
    settled_moisture(f64::from(temperature), f64::from(humidity)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Species;

    #[test]
    fn grass_fire_runs_as_fast_as_measured() {
        // 21 km/h of wind, 34 C and 19 % humidity: 5.2 % of moisture; a fire there was forecast to run at 6.1 km/h.
        let m = grass_moisture(307.15, 0.19);
        let v = grass_speed(21.0 / 3.6, m, 1.0) * 3.6;
        println!("moisture {m:.3}, {v:.1} km/h");
        assert!((m - 0.052).abs() < 0.003 && (v / 6.1 - 1.0).abs() < 0.06);
        assert!(grass_speed(6.0, 0.05, 0.15) == 0.0 && grass_speed(6.0, 0.25, 1.0) < 0.05);

        let run = |wind: f32| {
            let mut f = GrassFire::new([-60.0, -60.0], 1.0, 160, 0.4, 0.95, 0.08);
            assert!(f.light(0.0, 0.0));
            while f.time < 60.0 {
                f.step(0.5, &|_| Vec3::X * wind, 0.0);
            }
            let reach = |way: fn(Vec3) -> f32| (0..f.lit.len()).filter(|i| f.lit[*i].is_finite()).map(|i| way(f.place(i))).fold(0.0, f32::max);
            (reach(|p| p.x), reach(|p| -p.x), reach(|p| p.z), f.flames().map(|x| x.1).fold(0.0, f32::max))
        };
        let (calm, windy) = (run(0.0), run(4.0));
        let want = grass_speed(4.0, 0.08, 0.95) * 60.0;
        println!("calm {calm:?}, wind {windy:?}, by the formula {want:.0} m");
        assert!((windy.0 / want - 1.0).abs() < 0.1 && windy.0 > 6.0 * windy.1 && windy.0 > 2.5 * windy.2);
        // Without wind it only creeps.
        assert!(calm.0 < 2.0 && windy.3 > 1.0);
        let mut wet = GrassFire::new([0.0; 2], 1.0, 10, 0.4, 0.95, 0.30);
        assert!(!wet.light(5.0, 5.0));
    }

    /// How far a fire on a field gets along `x` in some seconds, from a line `wide` m long across it.
    fn reach(wide: f32, wind: f32, tilt: f32, seconds: f32) -> f32 {
        let land = Arc::new(Land::new([-100.0, -100.0], 10.0, [31, 21], |x, _| tilt * x));
        let mut f = GrassFire::new([-20.0, -60.0], 1.0, 130, 0.4, 0.95, 0.08).on(land);
        f.grows = true;
        let half = (wide / 2.0) as i32;
        (-half..=half).for_each(|k| { f.light(0.5, k as f32); });
        assert_eq!(f.fires(), 1);
        while f.time < seconds {
            f.step(0.5, &|_| Vec3::X * wind, 0.0);
        }
        (0..f.lit.len()).filter(|i| f.lit[*i].is_finite()).map(|i| f.place(i).x).fold(0.0, f32::max)
    }

    #[test]
    fn fire_climbs_hills_and_wide_fronts_run_faster() {
        assert!((slope_speed(10_f32.to_radians().tan()) - 2.0).abs() < 1e-3 && (slope_speed(-20_f32.to_radians().tan()) - 4.0 / 7.0).abs() < 1e-3 && slope_speed(9.0) < 4.01);
        let t = 10_f32.to_radians().tan();
        let (flat, up, down) = (reach(60.0, 3.0, 0.0, 60.0), reach(60.0, 3.0, t, 60.0), reach(60.0, 3.0, -t, 60.0));
        println!("flat {flat} m, 10 degrees up {up}, down {down}");
        assert!((up / flat - 2.0).abs() < 0.2 && (down / flat - 0.667).abs() < 0.1);
        let (narrow, wide) = (reach(6.0, 5.0, 0.0, 40.0), reach(100.0, 5.0, 0.0, 40.0));
        let full = grass_speed(5.0, 0.08, 0.95) * 40.0;
        println!("from a line of 6 m {narrow} m, of 100 m {wide}, at full speed {full:.0}");
        assert!(narrow < 0.5 * wide && wide / full > 0.8 && wide / full < 1.05);
    }

    #[test]
    fn a_wall_slows_the_fire_behind_it() {
        let run = |walls: bool| {
            let mut w = ab_physics::Wind::new(6.0, [1.0, 0.0], 0.03, 1);
            w.gustiness = 0.0;
            if walls {
                w.breaks = vec![ab_physics::Break { from: [-2.0, -30.0], to: [-2.0, 30.0], tall: 3.0 }];
            }
            let mut f = GrassFire::new([-10.0, -40.0], 1.0, 80, 0.4, 0.95, 0.06);
            (-10..=10).for_each(|k| { f.light(0.5, k as f32); });
            while f.time < 25.0 {
                f.step_in(0.25, &|p, g| w.at_grass_fire(p.as_dvec3(), g).as_vec3(), 0.0);
            }
            (0..f.lit.len()).filter(|i| f.lit[*i].is_finite()).map(|i| f.place(i).x).fold(0.0, f32::max)
        };
        let (open, behind) = (run(false), run(true));
        println!("in 25 s: {open} m in the open, {behind} m behind a wall of 3 m");
        assert!(behind < 0.6 * open);
    }

    #[test]
    fn a_backfire_is_drawn_toward_the_main_fire() {
        // A fire comes with the wind; another is lit ahead of it, as firefighters do.
        let run = |pulls: bool, speed: f64| {
            let mut w = ab_physics::Wind::new(speed, [1.0, 0.0], 0.03, 1);
            w.gustiness = 0.0;
            let mut f = GrassFire::new([-75.0, -60.0], 1.0, 120, 0.5, 0.95, 0.05);
            (-50..50).for_each(|k| { f.light(-69.5, k as f32 + 0.5); });
            let (mut fast, mut lit) = (0.0_f32, false);
            let mut back = 0.0;
            while f.time < 300.0 {
                w.burn(0.25, if pulls { f.plumes(4.0) } else { Vec::new() });
                f.step_in(0.25, &|p, g| w.at_grass_fire(p.as_dvec3(), g).as_vec3(), 0.0);
                let head = (0..f.lit.len()).filter(|i| f.lit[*i].is_finite() && f.root(f.fire[*i]) == 0 && f.place(*i).z.abs() < 5.0).map(|i| f.place(i).x).fold(f32::MIN, f32::max);
                if !lit && head > -25.0 {
                    lit = true;
                    (-50..50).for_each(|k| { f.light(0.5, k as f32 + 0.5); });
                    assert_eq!(f.fires(), 2);
                }
                if lit {
                    if f.fires() == 1 {
                        break;
                    }
                    back = (0..f.lit.len()).filter(|i| f.lit[*i].is_finite() && f.root(f.fire[*i]) == 1 && f.place(*i).z.abs() < 5.0).map(|i| 0.5 - f.place(i).x).fold(0.0, f32::max);
                    fast = fast.max(-w.fires.inflow(DVec3::new(0.0, 1.5, 0.0), Some(1)).x);
                }
            }
            (back, fast)
        };
        for speed in [1.0, 2.0, 4.0] {
            let (alone, pulled) = (run(false, speed), run(true, speed));
            println!("wind {speed} m/s: the backfire gets {:.0} m toward the main fire, {:.0} m without its pull of up to {:.1} m/s", pulled.0, alone.0, pulled.1);
            assert!(pulled.0 >= alone.0 && pulled.1 > 0.2);
        }
        assert!(run(true, 2.0).0 > run(false, 2.0).0);
    }

    fn crown(species: Species, years: u16, moisture: f32) -> (TreeFire, usize, f32, f32) {
        let tree = Tree::grown(species, Vec3::ZERO, 3, years);
        let mut sway = Sway::new(&tree);
        let mut fire = TreeFire::new(&tree, &sway, moisture, 1.0);
        let (mut fell, mut peak, mut mass) = (0, 0.0_f32, 0.0);
        for s in 0..60 * 4 {
            // A grass fire passes below for half a minute.
            let below: Vec<_> = if s < 30 { (0..9).map(|i| (Vec3::new((i % 3) as f32 - 1.0, 0.0, (i / 3) as f32 - 1.0), 1.2, 250_000.0)).collect() } else { Vec::new() };
            fire.step(1.0, &mut sway, Vec3::X * 2.0, &below);
            (0..60).for_each(|_| sway.step_in(1.0 / 60.0, &|_| DVec3::X * 2.0));
            for b in sway.take_broken() {
                fell += 1;
                mass += b.mass;
            }
            peak = peak.max(fire.power());
        }
        (fire, fell, peak, mass)
    }

    #[test]
    fn dead_trees_go_up_and_green_ones_do_not() {
        let mut share = Vec::new();
        for (species, years, moisture) in [(Species::SPRUCE, 16, 0.10), (Species::SPRUCE, 16, 1.2), (Species::OAK, 16, 0.10), (Species::OAK, 16, 1.4)] {
            let (fire, fell, peak, mass) = crown(species, years, moisture);
            println!("conifer {} moisture {moisture}: {:.0} % of leaves burnt, {:.1} MW at most, {fell} limbs of {mass:.0} kg fell", species.conifer, 100.0 * fire.burnt(), peak / 1e6);
            share.push(fire.burnt());
        }
        // Needles stand close and carry fire up; the thin crown of the oak hardly does.
        assert!(share[0] > 0.8 && share[1] < 0.5 * share[0] && share[3] < 0.5 * share[2]);
    }
}
