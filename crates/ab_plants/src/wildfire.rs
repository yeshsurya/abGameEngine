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
//! Limits: a small fire spreads as fast as a wide one, though real ones need some tens of meters to get to full
//! speed; slopes and firebrands from trees are left out.

use ab_math::{DVec3, Vec3};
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
}

impl GrassFire {
    pub fn new(corner: [f32; 2], cell: f32, count: usize, fuel: f32, dead: f32, moisture: f32) -> Self {
        let n = count * count;
        Self { corner, cell, count, lit: vec![f32::INFINITY; n], near: vec![0.0; n], ahead: vec![0.0; n], fuel, dead, moisture, time: 0.0, front: vec![0.0; n] }
    }

    fn slot(&self, x: f32, z: f32) -> Option<usize> {
        let [i, k] = [(x - self.corner[0]) / self.cell, (z - self.corner[1]) / self.cell].map(f32::floor);
        let n = self.count as f32;
        (i >= 0.0 && k >= 0.0 && i < n && k < n).then(|| i as usize + k as usize * self.count)
    }

    fn place(&self, slot: usize) -> Vec3 {
        let (i, k) = (slot % self.count, slot / self.count);
        Vec3::new(self.corner[0] + (i as f32 + 0.5) * self.cell, 0.0, self.corner[1] + (k as f32 + 0.5) * self.cell)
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
        self.time += dt;
        self.moisture = (self.moisture + rain * dt / 3600.0 * 0.6).min(0.6);
        let around: Vec<(i32, i32)> = (-2..=2).flat_map(|k| (-2..=2).map(move |i| (i, k))).filter(|(i, k)| (i % 2 != 0 || k % 2 != 0) && (*i, *k) != (0, 0)).collect();
        let n = self.count as i32;
        let mut near = std::mem::take(&mut self.near);
        let mut speed = vec![0.0_f32; near.len()];
        for s in 0..self.lit.len() {
            let t = self.time - self.lit[s];
            // Old ash lights nothing.
            if !(0.0..240.0).contains(&t) {
                continue;
            }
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
            let v = wind(self.place(s) + Vec3::Y * 10.0).with_y(0.0);
            let blows = v.length();
            let head = grass_speed(blows, self.moisture, self.dead);
            let long = stretch(blows);
            let out = (1.0 - 1.0 / (long * long)).max(0.0).sqrt();
            for (i, k) in open {
                let way = Vec3::new(i as f32, 0.0, k as f32);
                let along = if blows > 0.1 { way.normalize().dot(v / blows) } else { 0.0 };
                let run = head * (1.0 - out) / (1.0 - out * along);
                let to = ((s as i32 % n + i) + (s as i32 / n + k) * n) as usize;
                let share = run * (dt + self.ahead[s]) / (way.length() * self.cell);
                if share > speed[to] {
                    speed[to] = share;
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
            }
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
