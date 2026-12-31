//! Lava that flows, grows a crust, glows, sets things on fire, boils water and turns to rock.
//!
//! Fresh basalt runs like honey. It loses heat to the air and the ground, and gets a hundred times stiffer over 60 K, so it slows
//! down and stops. A crust grows on top, which keeps the heat in; where the lava moves fast the crust tears and it glows through the
//! cracks. What has frozen through becomes rock of the [`Ground`].
//!
//! Sources:
//! - Stiffness: about 100 Pa s at 1150 C, measured for Kilauea 2018, and 10^1.5 to 10^4.5 between 1150 and 1090 C for Mauna Loa 2022
//!   (Kolzenburg et al. 2026), after which it soon sets. Yield: 10^-3 to 10^4 Pa from vent to front, Harris & Rowland (FLOWGO).
//! - Crust: Stefan's problem; it is checked against 7.8 cm in the first hour, growing with the root of time, and 70 % of that below
//!   (Hon et al. 1994).
//! - Speed of a sheet on a slope: Jeffreys (1925). Emissivity 0.95.
//!
//! Estimates: heat conduction in vesicular crust (set so that the crust grows as measured), how fast motion tears crust, heat that lava gives to water.
//!
//! Limits: no gas, no fountains, no tubes; steam explosions are left out; the ground below does not melt; heat goes only up and down.

use ab_math::DVec3;

use crate::ground::{Ground, Soil};
use crate::rigid::RigidBody;
use crate::smoke::{Mix, Source};

const G: f32 = 9.81;
/// Density with its bubbles, kg/m^3.
pub const DENSITY: f32 = 2200.0;
const HEAT: f32 = 1150.0;
/// Heat set free as it freezes, J/kg.
const FREEZES: f32 = 3.5e5;
const CONDUCTS: f32 = 2.0;
const STEFAN_BOLTZMANN: f32 = 5.67e-8;
const EMITS: f32 = 0.95;
/// Lava as it comes out, and where it no longer flows, K.
pub const FRESH: f32 = 1423.0;
pub const SETS: f32 = 1343.0;
const FILM: f32 = 1.0e-3;
/// Thickness of a front that moves on, m.
const TOE: f32 = 0.06;

/// Rock that lava leaves.
pub const BASALT: Soil = Soil {
    name: "Basalt",
    pores: 0.15,
    room: 0.05,
    suction: 0.01,
    soak: 0.0,
    fine: 0.0,
    friction: 0.9,
    cohesion: 5.0e6,
    plastic: 0.2,
    liquid: 0.3,
    grain: 0.05,
    starts: 1.0e6,
    color: [0.045, 0.042, 0.042],
};

/// Stiffness of lava at a temperature, K, in Pa s.
pub fn viscosity(temperature: f32) -> f32 {
    let below = FRESH - temperature;
    let steep = if below > 0.0 { 2.44 } else { 0.5 };
    // It sets quickly below 1090 C.
    let sets = ((below - 60.0) / 10.0).max(0.0).min(3.0);
    10.0_f32.powf(2.06 + steep * below / 60.0 + sets)
}

/// Push below which it stands still, Pa.
pub fn yields(temperature: f32) -> f32 {
    10.0_f32.powf(((FRESH - temperature) / 60.0 * 5.0 - 2.0).clamp(-3.0, 4.5))
}

/// Heat that leaves through a crust, W/m^2, and temperature of its skin, K. `takes` is what the air takes for each K.
pub fn through_crust(core: f32, crust: f32, air: f32, takes: f32) -> (f32, f32) {
    let k = CONDUCTS / crust.max(2.0e-4);
    let (mut low, mut high) = (air, core);
    for _ in 0..22 {
        let t = 0.5 * (low + high);
        let out = EMITS * STEFAN_BOLTZMANN * (t.powi(4) - air.powi(4)) + takes * (t - air);
        if out > k * (core - t) { high = t } else { low = t }
    }
    let skin = 0.5 * (low + high);
    (k * (core - skin), skin)
}

/// Growth of crust, m/s, when this much heat leaves: it freezes, and cools halfway to its skin on average.
fn grows(heat: f32, core: f32, skin: f32) -> f32 {
    heat / (DENSITY * (FREEZES + HEAT * 0.5 * (core - skin)))
}

/// Lava on a column of ground.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    /// All of it, m, with its crust.
    pub deep: f32,
    pub core: f32,
    pub crust: f32,
    /// Crust at the bottom, m.
    pub base: f32,
    pub skin: f32,
    /// Rock below that still glows: how thick it has cooled, m; 0 for cold ground.
    pub ember: f32,
}

impl Default for Spot {
    fn default() -> Self {
        Self { deep: 0.0, core: SETS, crust: 0.0, base: 0.0, skin: 300.0, ember: 0.0 }
    }
}

/// Lava on a [`Ground`].
#[derive(Clone, Debug)]
pub struct Lava {
    pub spots: Vec<Spot>,
    pub count: [usize; 2],
    pub cell: f32,
    /// Air, K.
    pub air: f32,
    /// Wind over it, m/s.
    pub wind: f32,
    /// How many times faster than real it cools.
    pub haste: f32,
    /// Water that it boiled off in the last step, kg/s, and where.
    pub steam: Vec<(usize, f32)>,
    /// Lava that has turned to rock, m^3.
    pub frozen: f64,
    east: Vec<f32>,
    south: Vec<f32>,
    rock: Option<u8>,
}

impl Lava {
    pub fn on(ground: &Ground) -> Self {
        let [n, m] = ground.count;
        Self {
            spots: vec![Spot::default(); n * m],
            count: ground.count,
            cell: ground.cell,
            air: 293.0,
            wind: 1.0,
            haste: 1.0,
            steam: Vec::new(),
            frozen: 0.0,
            east: vec![0.0; (n + 1) * m],
            south: vec![0.0; n * (m + 1)],
            rock: None,
        }
    }

    /// Adds fresh lava to a column, m.
    pub fn pour(&mut self, i: usize, deep: f32, core: f32) {
        let s = &mut self.spots[i];
        let all = s.deep + deep;
        if all > 0.0 {
            s.core = (s.core * s.deep + core * deep) / all;
            s.crust *= s.deep / all;
        }
        s.deep = all;
    }

    /// Volume that still flows, m^3.
    pub fn volume(&self) -> f64 {
        self.spots.iter().map(|s| f64::from(s.deep)).sum::<f64>() * f64::from(self.cell * self.cell)
    }

    /// Lets it flow, cool and freeze.
    pub fn step(&mut self, dt: f32, ground: &mut Ground) {
        let mut widest = 0.0_f32;
        for s in &self.spots {
            if s.deep > FILM {
                // How fast unevenness spreads in a thick fluid.
                widest = widest.max(DENSITY * G * s.deep.powi(3) / (3.0 * viscosity(s.core)) + (G * s.deep).sqrt() * 0.01);
            }
        }
        if widest > 0.0 {
            let steps = (dt * widest / (0.2 * self.cell * self.cell)).ceil().clamp(1.0, 24.0);
            // Where that is too few, it is taken as a little thicker.
            let most = 0.2 * self.cell * self.cell * steps / dt;
            (0..steps as usize).for_each(|_| self.flow(dt / steps, ground, most));
        }
        self.cool(dt, ground);
    }

    fn flow(&mut self, dt: f32, ground: &Ground, most: f32) {
        let [n, m] = self.count;
        let dx = self.cell;
        let level: Vec<f32> = self.spots.iter().zip(&ground.columns).map(|(s, c)| c.top + s.deep).collect();
        let spots = &self.spots;
        let columns = &ground.columns;
        let tilt = |c: usize, low: Option<usize>, high: Option<usize>| -> f32 {
            let at = |o: Option<usize>| o.filter(|o| columns[*o].top < level[c]).map_or(level[c], |o| level[o]);
            (at(high) - at(low)) / (2.0 * dx)
        };
        // Thick fluids do as they are pushed at once: Jeffreys' formula with a yield.
        let side = |a: usize, b: usize, across: f32| -> f32 {
            let (from, to) = if level[a] >= level[b] { (a, b) } else { (b, a) };
            // Fronts are lobes: they move on only once they are as thick as a hand is wide.
            if spots[to].deep < FILM && spots[from].deep < TOE {
                return 0.0;
            }
            let deep = level[from] - columns[a].top.max(columns[b].top);
            let s = &spots[from];
            if deep < FILM || s.deep < FILM {
                return 0.0;
            }
            let fall = (level[a] - level[b]) / dx;
            let slope = fall.hypot(across);
            // A thick crust holds the front back.
            let holds = yields(s.core) + 2.0e4 * (s.crust * s.crust) / deep.max(0.02);
            let plug = holds / (DENSITY * G * slope.max(1e-6));
            if plug >= deep {
                return 0.0;
            }
            // Bingham sheet on a slope.
            let shear = deep - plug;
            let spreads = (DENSITY * G * shear * shear * (3.0 * deep - shear) / (6.0 * viscosity(s.core))).min(most);
            let open = (1.0 - columns[a].shut).min(1.0 - columns[b].shut);
            (spreads * fall).clamp(-8.0 * deep, 8.0 * deep) * open
        };
        let opt = |on: bool, i: usize| on.then_some(i);
        for k in 0..m {
            for i in 1..n {
                let (a, b) = (i - 1 + k * n, i + k * n);
                self.east[i + k * (n + 1)] = if spots[a].deep < FILM && spots[b].deep < FILM {
                    0.0
                } else {
                    let t = 0.5 * (tilt(a, opt(k > 0, a.wrapping_sub(n)), opt(k + 1 < m, a + n)) + tilt(b, opt(k > 0, b.wrapping_sub(n)), opt(k + 1 < m, b + n)));
                    side(a, b, t)
                };
            }
        }
        for k in 1..m {
            for i in 0..n {
                let (a, b) = (i + (k - 1) * n, i + k * n);
                self.south[i + k * n] = if spots[a].deep < FILM && spots[b].deep < FILM {
                    0.0
                } else {
                    let t = 0.5 * (tilt(a, opt(i > 0, a.wrapping_sub(1)), opt(i + 1 < n, a + 1)) + tilt(b, opt(i > 0, b.wrapping_sub(1)), opt(i + 1 < n, b + 1)));
                    side(a, b, t)
                };
            }
        }
        // No column gives more than it has.
        let give: Vec<f32> = (0..n * m)
            .map(|c| {
                let (i, k) = (c % n, c / n);
                let away = (-self.east[i + k * (n + 1)]).max(0.0) + self.east[i + 1 + k * (n + 1)].max(0.0) + (-self.south[c]).max(0.0) + self.south[c + n].max(0.0);
                let loses = away * dt / dx;
                if loses > self.spots[c].deep { self.spots[c].deep / loses } else { 1.0 }
            })
            .collect();
        let old = self.spots.clone();
        // What arrives brings its heat and its crust along.
        let mut pass = |q: &mut f32, a: usize, b: usize| {
            if *q == 0.0 {
                return;
            }
            let (from, to) = if *q > 0.0 { (a, b) } else { (b, a) };
            *q *= give[from];
            let d = q.abs() * dt / dx;
            let s = old[from];
            let t = &mut self.spots[to];
            let all = t.deep + d;
            t.core = (t.core * t.deep + s.core * d) / all.max(1e-9);
            // Crust drifts along but does not pile up.
            t.crust = (t.crust * t.deep + s.crust * d) / all.max(1e-9);
            t.base = t.base * t.deep / all.max(1e-9);
            t.deep = all;
            self.spots[from].deep = (self.spots[from].deep - d).max(0.0);
        };
        for k in 0..m {
            for i in 1..n {
                pass(&mut self.east[i + k * (n + 1)], i - 1 + k * n, i + k * n);
            }
        }
        for k in 1..m {
            for i in 0..n {
                pass(&mut self.south[i + k * n], i + (k - 1) * n, i + k * n);
            }
        }
    }

    /// Speed, m/s, along x and z.
    pub fn speed(&self, i: usize) -> [f32; 2] {
        let deep = self.spots[i].deep;
        if deep < 5.0 * FILM {
            return [0.0; 2];
        }
        let n = self.count[0];
        let j = i % n + i / n * (n + 1);
        [0.5 * (self.east[j] + self.east[j + 1]) / deep, 0.5 * (self.south[i] + self.south[i + n]) / deep]
    }

    fn cool(&mut self, dt: f32, ground: &mut Ground) {
        self.steam.clear();
        let t = dt * self.haste;
        let area = self.cell * self.cell;
        let takes = 10.0 + 12.0 * self.wind.max(0.0).powf(0.8);
        for i in 0..self.spots.len() {
            let [u, v] = self.speed(i);
            let (n, j) = (self.count[0], i % self.count[0] + i / self.count[0] * (self.count[0] + 1));
            let fed = self.east[j].max(0.0) + (-self.east[j + 1]).max(0.0) + self.south[i].max(0.0) + (-self.south[i + n]).max(0.0) > 1e-6;
            let s = &mut self.spots[i];
            let c = &mut ground.columns[i];
            if s.deep < FILM {
                if s.ember > 0.0 {
                    // Rock that has just set goes on cooling, ever more slowly.
                    let (heat, skin) = through_crust(SETS, s.ember, self.air, takes);
                    s.skin = skin;
                    s.ember += grows(heat, SETS, skin) * t;
                    if s.skin < 330.0 || s.ember > 0.4 {
                        s.ember = 0.0;
                    }
                    if c.flow > 1e-4 && skin > 373.0 {
                        let off = (heat.max(20_000.0) / 2.6e9 * dt).min(c.flow - c.silt).max(0.0);
                        c.flow -= off;
                        s.ember += off * 2.6e9 / (DENSITY * HEAT * 800.0);
                        self.steam.push((i, off * area * 1000.0 / dt));
                    }
                } else {
                    s.skin = self.air;
                }
                continue;
            }
            // Motion tears the crust; the pieces melt into the core and cool it.
            let rate = u.hypot(v);
            let torn = (rate / (0.6 + 20.0 * s.crust) * dt).min(0.5) * s.crust;
            s.crust -= torn;
            s.core -= torn / s.deep * (FREEZES / HEAT + 0.5 * (s.core - s.skin)) * 0.5;
            let (mut heat, skin) = through_crust(s.core, s.crust, self.air, takes);
            s.skin = skin;
            // Water on it, or in its way, boils: 0.2 MW/m^2 and more.
            let water = (c.flow - c.silt).max(0.0);
            if water > 1e-4 {
                let boils = 3.0e5_f32.max(heat);
                let off = (boils / 2.6e9 * dt).min(water);
                c.flow -= off;
                self.steam.push((i, off * area * 1000.0 / dt));
                heat += boils / self.haste.max(1.0);
                s.skin = s.skin.min(600.0);
            }
            s.crust += grows(heat, s.core, s.skin) * t;
            // The ground takes heat too: the lower crust grows at 0.7 of the speed of the upper.
            s.base += grows(CONDUCTS * (s.core - self.air) / s.base.max(2e-3), s.core, self.air) * 0.45 * t;
            if c.wet > 0.2 && t > 0.0 {
                c.wet = (c.wet - 0.02 * t / 60.0).max(0.05);
            }
            // Fresh lava from behind keeps a front from setting.
            if fed {
                (s.crust, s.base) = (s.crust.min(0.4 * s.deep), s.base.min(0.3 * s.deep));
            }
            // The core also cools a little as heat passes on to the crusts.
            let left = (s.deep - s.crust - s.base).max(0.0);
            s.core -= 0.06 * heat * t / (DENSITY * HEAT * left.max(0.02));
            if left <= 0.0 || s.core < SETS {
                freeze(s, c, &mut self.rock, &mut ground.soils);
                self.frozen += f64::from(s.deep * area);
                s.deep = 0.0;
            }
        }
    }

    /// Heat that shines on a surface at a place, W/m^2.
    pub fn heat_at(&self, at: DVec3, ground: &Ground) -> f64 {
        let Some(i) = ground.slot(at.x as f32, at.z as f32) else { return 0.0 };
        let [n, m] = self.count;
        let (x, z) = ((i % n) as i32, (i / n) as i32);
        let r = (1.5 / self.cell).ceil() as i32;
        let mut sum = 0.0;
        for k in (z - r).max(0)..=(z + r).min(m as i32 - 1) {
            for q in (x - r).max(0)..=(x + r).min(n as i32 - 1) {
                let j = q as usize + k as usize * n;
                let s = &self.spots[j];
                if s.skin < 450.0 {
                    continue;
                }
                let [px, pz] = ground.place(j);
                let top = f64::from(ground.columns[j].top + s.deep);
                let d2 = at.distance_squared(DVec3::new(f64::from(px), top, f64::from(pz))).max(0.25 * f64::from(self.cell * self.cell));
                // Cracks let the core through.
                let shines = f64::from(EMITS * STEFAN_BOLTZMANN) * (0.93 * f64::from(s.skin).powi(4) + 0.07 * f64::from(if s.deep > FILM { s.core } else { s.skin }).powi(4));
                sum += shines * f64::from(self.cell * self.cell) / (std::f64::consts::TAU * d2);
            }
        }
        sum.min(120_000.0)
    }

    /// Where steam rises, for [`crate::Smoke::feed`].
    pub fn sources(&self, ground: &Ground) -> Vec<Source> {
        self.steam
            .iter()
            .filter(|s| s.1 > 1e-5)
            .map(|(i, kg)| {
                let [x, z] = ground.place(*i);
                let y = ground.columns[*i].top + self.spots[*i].deep;
                Source { at: DVec3::new(f64::from(x), f64::from(y) + 0.05, f64::from(z)), width: f64::from(self.cell) * 2.0, heat: f64::from(*kg) * 2000.0 * 80.0 + 200.0, mix: Mix { water: f64::from(*kg), ..Default::default() } }
            })
            .collect()
    }

    /// Lava carries what floats on it and holds what stands in it.
    pub(crate) fn carry(&self, h: f64, gravity: f64, ground: &Ground, bodies: &mut [RigidBody]) {
        for b in bodies {
            if b.is_fixed() || b.is_asleep() {
                continue;
            }
            let count = b.samples().len() as f64;
            let part = b.volume() / count;
            let r = (b.volume() * 0.239).cbrt();
            let (mut lift, mut twist, mut wet, mut flow, mut thick) = (0.0, DVec3::ZERO, 0.0, DVec3::ZERO, 0.0);
            for s in b.samples() {
                let arm = b.rotation * *s;
                let p = b.position + arm;
                let Some(i) = ground.slot(p.x as f32, p.z as f32) else { continue };
                let s = &self.spots[i];
                let top = f64::from(ground.columns[i].top + s.deep);
                if s.deep < 5.0 * FILM || p.y > top {
                    continue;
                }
                let f = f64::from(DENSITY) * gravity * part * h;
                lift += f;
                twist += arm.cross(DVec3::Y * f);
                wet += 1.0 / count;
                let [u, v] = self.speed(i);
                flow += DVec3::new(f64::from(u), 0.0, f64::from(v)) / count;
                thick += f64::from(viscosity(s.core).min(1e5)) / count;
            }
            if wet == 0.0 {
                continue;
            }
            b.wake();
            let (dv, dw) = b.response(DVec3::Y * lift, twist);
            b.velocity += dv;
            b.spin += dw;
            let slip = flow / wet - b.velocity - DVec3::NEG_Y * gravity * h;
            let drag = 6.0 * std::f64::consts::PI * (thick / wet) * r * wet;
            b.velocity += slip * (1.0 - (-drag * h / b.mass).exp());
            b.spin *= (-drag * h / b.mass).exp();
        }
    }
}

/// Lava that has set is part of the ground.
fn freeze(s: &mut Spot, c: &mut crate::ground::Column, rock: &mut Option<u8>, soils: &mut Vec<Soil>) {
    let id = *rock.get_or_insert_with(|| {
        soils.push(BASALT);
        soils.len() as u8 - 1
    });
    c.top += s.deep;
    c.rock = c.top - 0.02;
    c.soil = id;
    (c.wet, c.deep_wet, c.reach) = (0.0, 0.0, 0.01);
    s.ember = s.crust.max(2e-3);
    (s.crust, s.base) = (0.0, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground::LOAM;

    fn plate(n: usize, m: usize, cell: f32, slope: f32) -> Ground {
        Ground::new([0.0, 0.0], cell, [n, m], LOAM, 0.3, |x, _| (-slope * x, 1.0))
    }

    #[test]
    fn crust_grows_as_in_hawaii() {
        let g = &mut plate(3, 3, 1.0, 0.0);
        let mut l = Lava::on(g);
        (0..9).for_each(|i| l.pour(i, 3.0, FRESH));
        l.haste = 60.0;
        let mut out = Vec::new();
        for minute in 1..=240 {
            (0..10).for_each(|_| l.step(0.1, g));
            if [60, 240].contains(&minute) {
                out.push((l.spots[4].crust, l.spots[4].base, l.spots[4].skin));
            }
        }
        let want = [0.0779, 0.0779 * 2.0];
        println!("crust after 1 and 4 h: {:.3} and {:.3} m, Hon {want:.3?}; below {:.3}; skin {:.0} and {:.0} C", out[0].0, out[1].0, out[0].1, out[0].2 - 273.0, out[1].2 - 273.0);
        assert!((out[0].0 / want[0] - 1.0).abs() < 0.12 && (out[1].0 / want[1] - 1.0).abs() < 0.12);
        assert!((0.5..0.9).contains(&(out[0].1 / out[0].0)));
    }

    #[test]
    fn it_runs_downhill_as_jeffreys_says_and_slows_as_it_cools() {
        let mut g = plate(120, 3, 0.25, 0.1);
        let mut l = Lava::on(&g);
        l.haste = 0.0;
        for i in 0..360 {
            l.pour(i, 0.25, FRESH);
        }
        (0..60).for_each(|_| l.step(1.0 / 60.0, &mut g));
        let i = 60 + 120;
        let want = DENSITY * G * 0.0625 * 0.1 / (3.0 * viscosity(FRESH));
        println!("{:.3} m/s, Jeffreys {want:.3}; stiffness {:.0} Pa s fresh, {:.0} at 1115 C, {:.0} at 1090", l.speed(i)[0], viscosity(FRESH), viscosity(1388.0), viscosity(1363.0));
        assert!((l.speed(i)[0] / want - 1.0).abs() < 0.1);
        assert!((90.0..170.0).contains(&viscosity(FRESH)) && (1e4..5e4).contains(&viscosity(1363.0)));
    }

    #[test]
    fn a_stream_of_lava_stops_and_becomes_rock() {
        let mut g = plate(100, 20, 0.2, 0.15);
        let mut l = Lava::on(&g);
        let mut poured = 0.0;
        for s in 0..60 * 240 {
            l.haste = if s < 60 * 180 { 2.0 } else { 300.0 };
            if s < 60 * 120 {
                for k in 8..12 {
                    l.pour(3 + k * 100, 0.02 / 60.0 / (4.0 * 0.04), FRESH);
                }
                poured += 0.02 / 60.0;
            }
            l.step(1.0 / 60.0, &mut g);
        }
        let far = (0..2000).filter(|i| g.columns[*i].soil == 1 || l.spots[*i].deep > 0.01).map(|i| i % 100).max().unwrap() as f32 * 0.2;
        println!("poured {poured:.2} m3; {:.2} still flows, {:.2} is rock; reached {far:.1} m", l.volume(), l.frozen);
        assert!(((l.volume() + l.frozen) / poured - 1.0).abs() < 0.02 && l.frozen > 0.5 * poured && far > 3.0 && far < 19.0);
        // It is hot nearby, and water on it boils.
        let mut l2 = Lava::on(&g);
        l2.pour(50 + 10 * 100, 0.3, FRESH);
        g.columns[50 + 10 * 100].flow = 0.05;
        l2.step(1.0 / 60.0, &mut g);
        assert!(!l2.steam.is_empty() && l2.heat_at(DVec3::new(10.1, 0.0, 2.6), &g) > 2000.0);
    }
}
