//! Ground that soaks, softens, gives way, turns to mud and washes away.
//!
//! The ground is a grid of soil columns on rock, with a layer that can flow on top. That layer is water with
//! any share of soil in it: clear water, brown water and thick mud are the same thing with more or less soil. What it
//! does follows from that share:
//! - rain soaks in as fast as the soil lets it ([`Soil::soak`]); the rest stands in hollows and runs off;
//! - water that rubs hard enough takes soil along, turns brown, and drops it where it slows;
//! - mud holds still until it is thick or steep enough, then creeps or runs, and stops again;
//! - a soaked slope loses its hold, slides, and goes on as mud.
//!
//! Bodies sink until the ground bears them. They push soil aside, so wheels leave ruts and feet leave prints, and those fill
//! with water. Stones dam and part what flows, sink in thin mud, and rest in mud that is stiff enough. Wet fine soil gives little grip, but holds on to what is pulled out of it.
//!
//! Sources:
//! - Soaking: Green & Ampt, with pores, suction and speeds that Rawls, Brakensiek & Miller (1983) measured for each kind of soil; how
//!   water spreads on after rain follows Ogden & Saghafian (1997), simplified.
//! - Strength of wet fine soil: 1.7 kPa at the liquid limit and a hundred times that at the plastic limit, Wroth & Wood (1978).
//! - What ground bears: Terzaghi and Meyerhof. When slopes slide: the formula for a long even slope.
//! - Stiffness of mud by its share of soil: O'Brien & Julien (1988), sample "Glenwood 4", as used by FLO-2D.
//! - Flow: the shallow water formula of Bates et al. (2010) with the resistance of O'Brien, Julien & Fullerton (1993).
//! - Stones in mud: Beris et al. (1985): a ball sinks only if its weight in the mud beats 14 times the yield of the mud on its cross-section.
//! - Settling: Ferguson & Church (2004). Lifting of grains: van Rijn (1984); of clay: Partheniades (1965); both from memory.
//!
//! Estimates: limits, cohesion and wear of the four soils, which are typical of each kind; hold by suction in half-dry soil; suction
//! on what is pulled out. Soil under a foot is only pushed aside, though dry soil also packs.
//!
//! Limits: flow has no momentum of its own beyond that of its place, so fast mud does not climb as far up as it should; soil has no layers and no roots, and does not swell or crack.

use ab_math::DVec3;

use crate::rigid::RigidBody;

const WATER: f32 = 1000.0;
/// Density of the grains, kg/m^3.
const GRAINS: f32 = 2650.0;
const G: f32 = 9.81;
/// Thinner films do not flow, m.
const FILM: f32 = 2.0e-4;
/// Resistance to flow over bare ground (Manning).
const ROUGH: f32 = 0.03;

/// A kind of soil. Shares are 0..1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Soil {
    pub name: &'static str,
    /// Share of all room that is pores, and of that which water can fill and leave again.
    pub pores: f32,
    pub room: f32,
    /// Pull of dry soil on water, as a height, m.
    pub suction: f32,
    /// Speed at which water sinks through when full, m/s.
    pub soak: f32,
    /// How far it behaves like clay (1) rather than sand (0).
    pub fine: f32,
    /// Friction within, as a slope.
    pub friction: f32,
    /// Hold that does not depend on water, Pa.
    pub cohesion: f32,
    /// Water for each weight of dry soil at which it can be molded, and at which it flows.
    pub plastic: f32,
    pub liquid: f32,
    /// Size of its grains or flocks, m.
    pub grain: f32,
    /// Rub of water that starts to carry it off, Pa.
    pub starts: f32,
    /// Dry color.
    pub color: [f32; 3],
}

const CM_H: f32 = 0.01 / 3600.0;

pub const SAND: Soil = Soil { name: "Sand", pores: 0.437, room: 0.417, suction: 0.0495, soak: 11.78 * CM_H, fine: 0.0, friction: 0.65, cohesion: 0.0, plastic: 0.2, liquid: 0.25, grain: 3.0e-4, starts: 0.2, color: [0.46, 0.36, 0.22] };
pub const LOAM: Soil = Soil { name: "Loam", pores: 0.463, room: 0.434, suction: 0.0889, soak: 0.34 * CM_H, fine: 0.6, friction: 0.58, cohesion: 1500.0, plastic: 0.20, liquid: 0.31, grain: 5.0e-5, starts: 1.5, color: [0.19, 0.125, 0.075] };
pub const SILT: Soil = Soil { name: "Silt", pores: 0.501, room: 0.486, suction: 0.1668, soak: 0.65 * CM_H, fine: 0.7, friction: 0.55, cohesion: 1000.0, plastic: 0.22, liquid: 0.33, grain: 3.0e-5, starts: 0.8, color: [0.30, 0.215, 0.13] };
pub const CLAY: Soil = Soil { name: "Clay", pores: 0.475, room: 0.385, suction: 0.3163, soak: 0.03 * CM_H, fine: 1.0, friction: 0.40, cohesion: 5000.0, plastic: 0.21, liquid: 0.42, grain: 1.5e-5, starts: 3.0, color: [0.33, 0.16, 0.085] };

impl Soil {
    /// Weight of water for each weight of dry soil when its pores are filled to a share.
    pub fn water_content(&self, wet: f32) -> f32 {
        let bound = self.pores - self.room;
        (bound + self.room * wet) * WATER / ((1.0 - self.pores) * GRAINS)
    }

    /// Density with its water, kg/m^3.
    pub fn density(&self, wet: f32) -> f32 {
        (1.0 - self.pores) * GRAINS + (self.pores - self.room + self.room * wet) * WATER
    }

    /// Strength of fine soil against quick loads, Pa.
    pub fn stiffness(&self, wet: f32) -> f32 {
        let index = (self.water_content(wet) - self.plastic) / (self.liquid - self.plastic);
        (1700.0 * 100.0_f32.powf(1.0 - index)).min(200_000.0)
    }

    /// Hold from water that pulls the grains together, Pa: none when full, none in dry sand.
    pub fn damp_hold(&self, wet: f32) -> f32 {
        let s = wet.clamp(0.02, 1.0);
        let pull = WATER * G * self.suction * (s.powi(-4) - 1.0) * s * self.friction;
        // A trace of water is not enough to join grains of sand.
        let joins = ((s - 0.02) / (s + 0.03)).max(0.0);
        pull.min(2500.0 + 60_000.0 * self.fine) * (joins * (1.0 - self.fine) + self.fine)
    }

    /// Pressure that the ground bears below something `wide` m across that has sunk in `deep` m, Pa.
    pub fn bears(&self, wet: f32, wide: f32, deep: f32) -> f32 {
        let deep = deep.max(0.0);
        let weight = self.density(wet) * G;
        // Quick loads on fine soil: 5.14 times its strength, a fifth more for a square foot.
        let fine = 6.2 * self.stiffness(wet) + weight * deep;
        // Grains hold by friction: factors for this angle.
        let angle = self.friction.atan();
        let q = (std::f32::consts::PI * self.friction).exp() * (std::f32::consts::FRAC_PI_4 + angle / 2.0).tan().powi(2);
        let (nc, ng) = ((q - 1.0) / self.friction, (q - 1.0) * (1.4 * angle).tan());
        let light = if wet > 0.97 { weight - WATER * G } else { weight };
        let coarse = 1.3 * nc * (self.cohesion * 0.2 + self.damp_hold(wet)) + light * (deep * q + 0.4 * wide * ng);
        fine * self.fine + coarse * (1.0 - self.fine)
    }

    /// Grip on a surface that presses with `pressure`, Pa.
    pub fn grip(&self, wet: f32, pressure: f32) -> f32 {
        let dry = pressure * self.friction * 1.05 + 0.1 * self.cohesion;
        // Water between fine grains cannot leave in time, so pressing harder does not help.
        let quick = self.stiffness(wet) * 0.8;
        dry.min(quick * self.fine + dry * (1.0 - self.fine))
    }

    /// Strength of a long even slope against its weight: below 1 it slides. `tilt` is the slope, rise over run; `deep` how far
    /// down the wet soil reaches, m; `full` how much of that stands in water that cannot leave, 0..1.
    pub fn slope_holds(&self, tilt: f32, deep: f32, wet: f32, full: f32) -> f32 {
        let c2 = 1.0 / (1.0 + tilt * tilt);
        let weight = self.density(wet) * G * deep.max(1e-3) * c2;
        let float = WATER * G * deep * full * c2;
        (self.cohesion + self.damp_hold(wet) + (weight - float).max(0.0) * self.friction) / (weight * tilt.max(1e-4))
    }

    /// Speed at which its grains sink in water, m/s.
    pub fn sinks(&self) -> f32 {
        let (r, d) = (1.65, self.grain);
        r * G * d * d / (18.0 * 1.0e-6 + (0.75 * r * G * d.powi(3)).sqrt())
    }
}

/// Push at which mud with this share of soil by volume starts to move, Pa.
pub fn mud_yield(share: f32) -> f32 {
    0.1 * 0.00172 * ((29.5 * share).exp() - 1.0)
}

/// How thick it is once it moves, Pa s. Clear water: 0.001.
pub fn mud_viscosity(share: f32) -> f32 {
    0.001 + 0.1 * 0.000602 * ((33.1 * share).exp() - 1.0)
}

/// Mud from a share of soil in it, kg/m^3.
pub fn mud_density(share: f32) -> f32 {
    WATER + (GRAINS - WATER) * share
}

/// A column of ground.
#[derive(Clone, Copy, Debug)]
pub struct Column {
    /// Height of the firm surface and of the rock below it, m.
    pub top: f32,
    pub rock: f32,
    /// Which soil of [`Ground::soils`].
    pub soil: u8,
    /// Filling of the pores near the surface and below, 0..1, and how deep the upper filling reaches, m.
    pub wet: f32,
    pub deep_wet: f32,
    pub reach: f32,
    /// Layer that can flow, m, and the part of it that is soil, m.
    pub flow: f32,
    pub silt: f32,
    /// How much its surface has been worked by feet and wheels, 0..1, for looks.
    pub worked: f32,
    /// How far a body closes it to flow, 0..1.
    pub shut: f32,
}

impl Column {
    /// Share of soil in the layer that can flow.
    pub fn share(&self) -> f32 {
        if self.flow > 1e-6 { (self.silt / self.flow).clamp(0.0, 0.62) } else { 0.0 }
    }
}

/// Where a body touches the ground.
#[derive(Clone, Copy, Debug)]
struct Print {
    /// In the frame of the body.
    at: DVec3,
    /// Outward side of the body, in its frame.
    out: DVec3,
    area: f64,
}

/// What a body is bathed in.
#[derive(Clone, Copy, Debug, Default)]
struct Bath {
    /// Volume below the surface, m^3, and flow and share of soil times it.
    volume: f64,
    flow: DVec3,
    share: f64,
    /// Push of what is around, N s, and its twist.
    lift: DVec3,
    twist: DVec3,
}

impl Bath {
    /// Drag of water or mud. Mud holds a body until enough force pulls at it.
    fn hold(&self, b: &mut RigidBody, h: f64, gravity: f64) {
        let share = (self.share / self.volume) as f32;
        let density = f64::from(mud_density(share));
        // A ball of the same volume.
        let whole = b.volume();
        let part = (self.volume / whole).min(1.0);
        let r = (whole * 0.75 / std::f64::consts::PI).cbrt();
        let front = std::f64::consts::PI * r * r * part;
        // Gravity comes after this and is counted in.
        let falls = DVec3::NEG_Y * gravity * h;
        let slip = self.flow / self.volume - b.velocity - falls;
        let rate = slip.length();
        if rate < 1e-9 {
            return;
        }
        let force = 14.0 * front * f64::from(mud_yield(share)) + 6.0 * std::f64::consts::PI * f64::from(mud_viscosity(share)) * r * part * rate + 0.45 * 0.5 * density * front * rate * rate;
        b.velocity += slip * (force * h / (b.mass * rate)).min(0.98);
        b.spin *= 1.0 - (force * h / (b.mass * rate)).min(0.5) * 0.5;
    }
}

#[derive(Clone, Debug, Default)]
struct Touch {
    prints: Vec<Print>,
    /// Width of the foot, m.
    wide: f32,
}

/// Soil on rock over a rectangle.
#[derive(Clone, Debug)]
pub struct Ground {
    pub corner: [f32; 2],
    pub cell: f32,
    pub count: [usize; 2],
    pub soils: Vec<Soil>,
    pub columns: Vec<Column>,
    /// Rain, mm per hour, and drying by sun and wind, mm of water per day.
    pub rain: f32,
    pub drying: f32,
    /// How many times faster than real soaking, rain and drying run, for scenes that would take hours. Flow keeps its speed.
    pub haste: f32,
    /// How many times more the bed wears and grows than the water takes and drops. Rivers need days; above 1 the total
    /// of soil is no longer kept exactly.
    pub wear_more: f32,
    /// Whether flow leaves over the edges: low x, high x, low z, high z.
    pub open: [bool; 4],
    /// Water and soil that left, m^3.
    pub left: [f64; 2],
    /// Flow between columns, m^2/s, along x and z.
    east: Vec<f32>,
    south: Vec<f32>,
    touches: Vec<Touch>,
    clock: f32,
    changed: bool,
}

impl Ground {
    /// Ground whose surface and depth of soil, m, are given by `shape(x, z)`.
    pub fn new(corner: [f32; 2], cell: f32, count: [usize; 2], soil: Soil, wet: f32, shape: impl Fn(f32, f32) -> (f32, f32)) -> Self {
        let [n, m] = count;
        let columns = (0..n * m)
            .map(|i| {
                let (x, z) = (corner[0] + ((i % n) as f32 + 0.5) * cell, corner[1] + ((i / n) as f32 + 0.5) * cell);
                let (top, deep) = shape(x, z);
                Column { top, rock: top - deep, soil: 0, wet, deep_wet: wet, reach: 0.01, flow: 0.0, silt: 0.0, worked: 0.0, shut: 0.0 }
            })
            .collect();
        Self {
            corner,
            cell,
            count,
            soils: vec![soil],
            columns,
            rain: 0.0,
            drying: 0.0,
            haste: 1.0,
            wear_more: 1.0,
            open: [false; 4],
            left: [0.0; 2],
            east: vec![0.0; (n + 1) * m],
            south: vec![0.0; n * (m + 1)],
            touches: Vec::new(),
            clock: 0.0,
            changed: true,
        }
    }

    /// Changes the soil where `which(x, z)` names another one of [`Self::soils`].
    pub fn lay(&mut self, which: impl Fn(f32, f32) -> u8) {
        for i in 0..self.columns.len() {
            let [x, z] = self.place(i);
            self.columns[i].soil = which(x, z).min(self.soils.len() as u8 - 1);
        }
    }

    /// Middle of a column.
    pub fn place(&self, i: usize) -> [f32; 2] {
        let n = self.count[0];
        [self.corner[0] + ((i % n) as f32 + 0.5) * self.cell, self.corner[1] + ((i / n) as f32 + 0.5) * self.cell]
    }

    pub fn slot(&self, x: f32, z: f32) -> Option<usize> {
        let (i, k) = (((x - self.corner[0]) / self.cell).floor(), ((z - self.corner[1]) / self.cell).floor());
        (i >= 0.0 && k >= 0.0 && i < self.count[0] as f32 && k < self.count[1] as f32).then(|| i as usize + k as usize * self.count[0])
    }

    pub fn soil_at(&self, i: usize) -> &Soil {
        &self.soils[self.columns[i].soil as usize]
    }

    /// Smooth height of the firm surface; beyond the edge that of the edge.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let [n, m] = self.count;
        let u = ((x - self.corner[0]) / self.cell - 0.5).clamp(0.0, n as f32 - 1.0);
        let v = ((z - self.corner[1]) / self.cell - 0.5).clamp(0.0, m as f32 - 1.0);
        let (i, k) = ((u as usize).min(n.max(2) - 2), (v as usize).min(m.max(2) - 2));
        let (a, b) = (u - i as f32, v - k as f32);
        let h = |i: usize, k: usize| self.columns[i.min(n - 1) + k.min(m - 1) * n].top;
        (h(i, k) * (1.0 - a) + h(i + 1, k) * a) * (1.0 - b) + (h(i, k + 1) * (1.0 - a) + h(i + 1, k + 1) * a) * b
    }

    /// Water on, in and gone from the ground, and soil likewise, m^3.
    pub fn totals(&self) -> [f64; 2] {
        let area = f64::from(self.cell * self.cell);
        let (mut water, mut soil) = (self.left[0], self.left[1]);
        for c in &self.columns {
            let s = &self.soils[c.soil as usize];
            let deep = c.top - c.rock;
            let pores = c.wet * c.reach.min(deep) + c.deep_wet * (deep - c.reach).max(0.0);
            water += area * f64::from(c.flow - c.silt + s.room * pores + (s.pores - s.room) * deep);
            soil += area * f64::from(c.silt + (1.0 - s.pores) * deep);
        }
        [water, soil]
    }

    /// Puts mud, or water if `share` is 0, on a round spot, `deep` m in the middle.
    pub fn pour(&mut self, x: f32, z: f32, radius: f32, deep: f32, share: f32) {
        for i in 0..self.columns.len() {
            let p = self.place(i);
            if (p[0] - x).hypot(p[1] - z) < radius {
                self.columns[i].flow += deep;
                self.columns[i].silt += deep * share;
            }
        }
    }

    /// Energy-weighted 3D center, clear-water stream hydraulic power (W), and mudflow shear power (W).
    pub fn acoustic_flow(&self) -> (DVec3, f32, f32) {
        let [n, m] = self.count;
        let dx = self.cell;
        let mut center = DVec3::ZERO;
        let mut total_w = 0.0_f64;
        let mut water_power = 0.0_f32;
        let mut mud_power = 0.0_f32;

        for k in 0..m {
            for i in 0..n {
                let idx = i + k * n;
                let c = &self.columns[idx];
                if c.flow <= FILM * 2.0 {
                    continue;
                }
                let qx = 0.5 * (self.east[i + k * (n + 1)].abs() + self.east[i + 1 + k * (n + 1)].abs());
                let qz = 0.5 * (self.south[idx].abs() + self.south[i + (k + 1) * n].abs());
                let q = qx.hypot(qz);
                if q <= 1e-5 {
                    continue;
                }
                let speed = (q / c.flow.max(0.005)).min(12.0);
                let share = (c.silt / c.flow.max(1e-4)).clamp(0.0, 0.65);
                let rho = WATER * (1.0 - share) + GRAINS * share;
                // Bed & internal dissipation rate per cell ~ rho * g * Q * dx * friction_slope.
                let slope_est = (ROUGH * ROUGH * speed * speed / c.flow.max(0.008).powf(4.0 / 3.0)).min(0.8);
                let cell_power = rho * G * q * dx * slope_est.max(0.01);
                let muddiness = ((share - 0.18) / 0.22).clamp(0.0, 1.0);
                water_power += cell_power * (1.0 - muddiness);
                mud_power += cell_power * muddiness;
                let [x, z] = self.place(idx);
                let w = f64::from(cell_power);
                center += DVec3::new(f64::from(x), f64::from(c.top + c.flow), f64::from(z)) * w;
                total_w += w;
            }
        }
        let pos = if total_w > 1e-5 {
            center / total_w
        } else {
            let [x0, z0] = self.corner;
            DVec3::new(f64::from(x0 + 0.5 * n as f32 * dx), 0.0, f64::from(z0 + 0.5 * m as f32 * dx))
        };
        (pos, water_power, mud_power)
    }

    /// Lets time pass for soil and flow. Bodies are handled by [`crate::PhysicsWorld`].
    pub fn step(&mut self, dt: f32) {
        let falls = self.rain / 3.6e6 * self.haste * dt;
        if falls > 0.0 {
            self.columns.iter_mut().for_each(|c| c.flow += falls);
        }
        self.clock += dt;
        if self.clock >= 0.1 {
            let t = self.clock * self.haste;
            self.clock = 0.0;
            for i in 0..self.columns.len() {
                self.soak(i, t);
            }
            self.slide();
            self.crumble();
        }
        self.run(dt);
        self.wear(dt);
        self.changed = true;
    }

    /// Soaking, spreading and drying of a column.
    fn soak(&mut self, i: usize, dt: f32) {
        let s = self.soils[self.columns[i].soil as usize];
        let dries = self.drying / 1000.0 / 86_400.0 * dt;
        let c = &mut self.columns[i];
        let deep = (c.top - c.rock).max(0.01);
        // Thick mud lets its water go only slowly, and clogs the pores below.
        let share = c.share();
        let free = (c.flow - c.silt / (1.0 - s.pores)).max(0.0);
        let clog = (1.0 - share / 0.35).clamp(0.0, 1.0);
        // Long steps are cut where soaking is quick at first.
        let n = (dt / 10.0).ceil().clamp(1.0, 12.0);
        let h = dt / n;
        let mut there = free * clog;
        for _ in 0..n as usize {
            let gap = ((c.wet.max(0.999) - c.deep_wet) * s.room).max(1e-3);
            let taken = ((c.wet - c.deep_wet) * s.room * c.reach).max(1e-4);
            let mut most = s.soak * (1.0 + (s.suction + there) * gap / taken) * h;
            if c.reach >= deep {
                // On rock the pores can only fill up.
                most = most.min((1.0 - c.wet).max(0.0) * s.room * deep);
            }
            let goes = there.min(most);
            if goes > 0.0 {
                there -= goes;
                c.flow -= goes;
                let mut rest = goes;
                // The surface gets as wet as this rain needs, then the wet part grows downward.
                let need = (goes / h / s.soak).powf(1.0 / 11.0).min(1.0);
                if need > c.wet {
                    let fill = ((need - c.wet) * s.room * c.reach).min(rest);
                    c.wet += fill / (s.room * c.reach);
                    rest -= fill;
                }
                let step = (c.wet - c.deep_wet) * s.room;
                if step > 1e-4 && c.reach < deep {
                    let more = (rest / step).min(deep - c.reach);
                    c.reach += more;
                    rest -= more * step;
                }
                if rest > 0.0 {
                    let fill = rest.min((1.0 - c.wet).max(0.0) * s.room * c.reach);
                    c.wet += fill / (s.room * c.reach);
                    c.flow += rest - fill;
                }
            } else if c.wet > c.deep_wet + 1e-3 && c.reach < deep {
                // After rain the water sinks on and spreads.
                let pull = s.suction * (c.wet.powi(3) - c.deep_wet.powi(3)).max(0.0) / c.reach;
                let water = (c.wet - c.deep_wet) * s.room * c.reach;
                let down = (s.soak * (c.wet.powi(11) + pull) * h).min(0.2 * water);
                let more = (down / ((c.wet - c.deep_wet) * s.room)).min(deep - c.reach);
                c.reach += more;
                c.wet = c.deep_wet + water / (s.room * c.reach);
            }
        }
        // Sun and wind take standing water first, then what the upper soil holds.
        if dries > 0.0 {
            let water = (c.flow - c.silt).max(0.0);
            let off = dries.min(water);
            c.flow -= off;
            let more = (dries - off) * (c.wet * 3.0).min(1.0);
            if c.reach < 0.03 {
                let want = 0.03_f32.min(deep);
                c.wet = (c.wet * c.reach + c.deep_wet * (want - c.reach).max(0.0)) / want.max(c.reach);
                c.reach = want.max(c.reach);
            }
            c.wet = (c.wet - more / (s.room * c.reach)).max(0.0);
            // A dry skin draws water up, so it gets thicker rather than ever drier.
            if c.wet < 0.5 * c.deep_wet && c.reach < deep {
                let more = (c.reach * (0.5 * c.deep_wet - c.wet) / (0.5 * c.deep_wet)).min(deep - c.reach);
                c.wet = (c.wet * c.reach + c.deep_wet * more) / (c.reach + more);
                c.reach += more;
            }
        }
        // Mud that holds no more water than soil does is soil again.
        if c.silt > 0.0 && c.flow <= c.silt / (1.0 - s.pores) * 1.001 {
            let more = c.silt / (1.0 - s.pores);
            let water = c.flow - c.silt;
            settle(c, &s, more, water);
            (c.flow, c.silt) = (0.0, 0.0);
        }
    }

    /// Turns soaked slopes that no longer hold into mud.
    fn slide(&mut self) {
        let [n, m] = self.count;
        let mut falls = Vec::new();
        for k in 0..m {
            for i in 0..n {
                let c = &self.columns[i + k * n];
                if c.wet < 0.9 {
                    continue;
                }
                let deep = (c.top - c.rock).max(0.0);
                if c.reach < 0.02 || deep < 0.02 {
                    continue;
                }
                // The formula is for slopes much longer than deep, so ruts and the edges of old slides do not count.
                let at = |i: usize, k: usize| self.columns[i + k * n].top;
                let far = ((2.0 * c.reach.min(deep) / self.cell).ceil() as usize).max(2);
                let (a, b) = (i.saturating_sub(far), (i + far).min(n - 1));
                let (p, q) = (k.saturating_sub(far), (k + far).min(m - 1));
                let dx = (at(b, k) - at(a, k)) / ((b - a).max(1) as f32 * self.cell);
                let dz = (at(i, q) - at(i, p)) / ((q - p).max(1) as f32 * self.cell);
                let tilt = dx.hypot(dz);
                if tilt < 0.05 {
                    continue;
                }
                let s = &self.soils[c.soil as usize];
                let down = c.reach.min(deep);
                let full = if c.reach >= deep * 0.98 { ((c.wet - 0.95) / 0.04).clamp(0.0, 1.0) } else { 0.0 };
                if s.slope_holds(tilt, down, c.wet, full) < 1.0 {
                    falls.push((i + k * n, down));
                }
            }
        }
        for (i, down) in falls {
            let s = self.soils[self.columns[i].soil as usize];
            let c = &mut self.columns[i];
            let soil = down * (1.0 - s.pores);
            c.top -= down;
            c.silt += soil;
            c.flow += soil + down * (s.pores - s.room + s.room * c.wet);
            (c.wet, c.reach) = (c.deep_wet.max(0.9), 0.01);
            // The water that this needs comes from the mud above it.
            let takes = (c.wet - c.deep_wet) * s.room * 0.01_f32.min(c.top - c.rock);
            c.flow -= takes.min(c.flow - c.silt);
            c.worked = 1.0;
        }
    }

    /// Walls that are too steep crumble.
    pub(crate) fn crumble(&mut self) {
        let [n, m] = self.count;
        for k in 0..m {
            for i in 0..n {
                for (di, dk) in [(1, 0), (0, 1)] {
                    let (a, b) = (i + k * n, (i + di) + (k + dk) * n);
                    if i + di >= n || k + dk >= m {
                        continue;
                    }
                    let (high, low) = if self.columns[a].top >= self.columns[b].top { (a, b) } else { (b, a) };
                    let c = self.columns[high];
                    let drop = c.top - self.columns[low].top;
                    if drop < 0.2 * self.cell {
                        continue;
                    }
                    let s = self.soils[c.soil as usize];
                    // Soil that has been stirred has lost most of its hold.
                    let hold = (s.cohesion + s.damp_hold(c.wet)) * (1.0 - 0.9 * c.worked);
                    let stands = s.friction * self.cell + 2.0 * hold / (s.density(c.wet) * G);
                    if drop > stands {
                        self.shift(high, low, 0.25 * (drop - stands));
                    }
                }
            }
        }
    }

    /// Moves firm soil from one column to another with its water.
    fn shift(&mut self, from: usize, to: usize, thick: f32) {
        let s = self.soils[self.columns[from].soil as usize];
        let c = &mut self.columns[from];
        let thick = thick.min(c.top - c.rock).max(0.0);
        if thick <= 0.0 {
            return;
        }
        let water = cut(c, &s, thick);
        let to_soil = self.soils[self.columns[to].soil as usize];
        let solid = thick * (1.0 - s.pores);
        settle(&mut self.columns[to], &to_soil, solid / (1.0 - to_soil.pores), water);
    }

    /// Lets the upper layer flow.
    fn run(&mut self, dt: f32) {
        let n = self.count[0];
        let (mut deepest, mut fastest) = (0.0_f32, 0.0_f32);
        for (i, c) in self.columns.iter().enumerate() {
            if c.flow > FILM {
                deepest = deepest.max(c.flow);
                let (x, z) = (i % n, i / n);
                let q = self.east[x + z * (n + 1)].abs().max(self.south[i].abs());
                fastest = fastest.max(q / c.flow.max(0.01));
            }
        }
        if deepest == 0.0 {
            return;
        }
        let quick = (G * deepest).sqrt() + fastest.min(12.0);
        let steps = (dt * quick / (0.45 * self.cell)).ceil().clamp(1.0, 16.0);
        let h = dt / steps;
        for _ in 0..steps as usize {
            self.flow(h, 0.45 * self.cell / h);
        }
    }

    fn flow(&mut self, dt: f32, most: f32) {
        let [n, m] = self.count;
        let dx = self.cell;
        let (east, south) = (std::mem::take(&mut self.east), std::mem::take(&mut self.south));
        let (mut e2, mut s2) = (vec![0.0_f32; east.len()], vec![0.0_f32; south.len()]);
        let level: Vec<f32> = self.columns.iter().map(|c| c.top + c.flow).collect();
        // Slope of the surface at a column along one direction, only where there is something that flows.
        let tilt = |c: usize, low: Option<usize>, high: Option<usize>| -> f32 {
            let at = |o: Option<usize>| o.filter(|o| self.columns[*o].top < level[c]).map_or(level[c], |o| level[o]);
            (at(high) - at(low)) / (2.0 * dx)
        };
        // Flow across a side, from the push of the slope along it, and what flows and pushes the other way there: mud holds
        // against both together.
        let side = |a: &Column, b: &Column, q: f32, beside: f32, across: f32, tilt: f32, fine: f32| -> f32 {
            let (ya, yb) = (a.top + a.flow, b.top + b.flow);
            let deep = ya.max(yb) - a.top.max(b.top);
            if deep < FILM {
                return 0.0;
            }
            let from = if ya >= yb { a } else { b };
            let share = from.share();
            let density = mud_density(share);
            // Averaging with the flow beside it keeps the surface calm.
            let keep = 0.85;
            let pushed = keep * q + (1.0 - keep) * beside - G * deep * dt * (yb - ya) / dx;
            // Coarse mud holds by friction between its grains.
            let grains = (1.0 - fine) * ((share - 0.40) / 0.15).clamp(0.0, 1.0) * 0.5 * density * G * deep;
            let holds = dt * (mud_yield(share) + grains) / density;
            let all = pushed.hypot(across - G * deep * dt * tilt);
            if all <= holds {
                return 0.0;
            }
            let moved = pushed * (1.0 - holds / all);
            let drag = 3.0 * mud_viscosity(share) / (density * deep * deep) + G * ROUGH * ROUGH * q.hypot(across) / deep.powf(7.0 / 3.0);
            let open = (1.0 - a.shut).min(1.0 - b.shut);
            (moved / (1.0 + dt * drag)).clamp(-most * deep, most * deep) * open
        };
        let along = |a: usize, b: usize, step: usize, low: bool, high: bool| 0.5 * (tilt(a, low.then(|| a - step), high.then(|| a + step)) + tilt(b, low.then(|| b - step), high.then(|| b + step)));
        let fine = |c: &Column| self.soils[c.soil as usize].fine;
        for k in 0..m {
            for i in 1..n {
                let (a, b) = (&self.columns[i - 1 + k * n], &self.columns[i + k * n]);
                if a.flow < FILM && b.flow < FILM {
                    continue;
                }
                let j = i + k * (n + 1);
                let across = 0.25 * (south[i - 1 + k * n] + south[i + k * n] + south[i - 1 + (k + 1) * n] + south[i + (k + 1) * n]);
                e2[j] = side(a, b, east[j], 0.5 * (east[j - 1] + east[j + 1]), across, along(i - 1 + k * n, i + k * n, n, k > 0, k + 1 < m), fine(a));
            }
        }
        for k in 1..m {
            for i in 0..n {
                let (a, b) = (&self.columns[i + (k - 1) * n], &self.columns[i + k * n]);
                if a.flow < FILM && b.flow < FILM {
                    continue;
                }
                let j = i + k * n;
                let across = 0.25 * (east[i + (k - 1) * (n + 1)] + east[i + 1 + (k - 1) * (n + 1)] + east[i + k * (n + 1)] + east[i + 1 + k * (n + 1)]);
                s2[j] = side(a, b, south[j], 0.5 * (south[j - n] + south[(j + n).min(south.len() - 1)]), across, along(i + (k - 1) * n, i + k * n, 1, i > 0, i + 1 < n), fine(a));
            }
        }
        // Over an open edge it leaves as over a weir, unless the mud is too stiff.
        let out = |c: &Column, was: f32| {
            if c.flow < FILM {
                return 0.0;
            }
            let share = c.share();
            let push = mud_density(share) * G * c.flow * 0.3;
            let pull = (1.0 - mud_yield(share) / push).max(0.0);
            0.5 * was + 0.5 * pull * (0.54 * c.flow * (G * c.flow).sqrt()) / (1.0 + mud_viscosity(share) * 3.0 / (mud_density(share) * c.flow * c.flow))
        };
        for k in 0..m {
            if self.open[0] {
                let j = k * (n + 1);
                e2[j] = -out(&self.columns[k * n], -east[j]);
            }
            if self.open[1] {
                let j = n + k * (n + 1);
                e2[j] = out(&self.columns[n - 1 + k * n], east[j]);
            }
        }
        for i in 0..n {
            if self.open[2] {
                s2[i] = -out(&self.columns[i], -south[i]);
            }
            if self.open[3] {
                let j = i + m * n;
                s2[j] = out(&self.columns[i + (m - 1) * n], south[j]);
            }
        }
        // No column gives more than it has.
        let give: Vec<f32> = (0..n * m)
            .map(|c| {
                let (i, k) = (c % n, c / n);
                let away = (-e2[i + k * (n + 1)]).max(0.0) + e2[i + 1 + k * (n + 1)].max(0.0) + (-s2[c]).max(0.0) + s2[c + n].max(0.0);
                let loses = away * dt / dx;
                if loses > self.columns[c].flow { self.columns[c].flow / loses } else { 1.0 }
            })
            .collect();
        let (mut change, mut soil) = (vec![0.0_f32; n * m], vec![0.0_f32; n * m]);
        let shares: Vec<f32> = self.columns.iter().map(Column::share).collect();
        let area = f64::from(dx * dt);
        let mut pass = |q: &mut f32, a: Option<usize>, b: Option<usize>| {
            if *q == 0.0 {
                return;
            }
            let from = if *q > 0.0 { a } else { b };
            let Some(from) = from else {
                *q = 0.0;
                return;
            };
            *q *= give[from];
            let (all, silt) = (*q * dt / dx, *q * shares[from] * dt / dx);
            if let Some(a) = a {
                change[a] -= all;
                soil[a] -= silt;
            }
            if let Some(b) = b {
                change[b] += all;
                soil[b] += silt;
            }
            if a.is_none() || b.is_none() {
                self.left[0] += f64::from((*q).abs() * (1.0 - shares[from])) * area;
                self.left[1] += f64::from((*q).abs() * shares[from]) * area;
            }
        };
        for k in 0..m {
            for i in 0..=n {
                pass(&mut e2[i + k * (n + 1)], (i > 0).then(|| i - 1 + k * n), (i < n).then(|| i + k * n));
            }
        }
        for k in 0..=m {
            for i in 0..n {
                pass(&mut s2[i + k * n], (k > 0).then(|| i + (k - 1) * n), (k < m).then(|| i + k * n));
            }
        }
        for (c, (d, s)) in self.columns.iter_mut().zip(change.into_iter().zip(soil)) {
            c.flow = (c.flow + d).max(0.0);
            c.silt = (c.silt + s).clamp(0.0, c.flow);
        }
        (self.east, self.south) = (e2, s2);
    }

    /// Speed of the flow in a column, m/s, along x and z.
    pub fn speed(&self, i: usize) -> [f32; 2] {
        let deep = self.columns[i].flow;
        if deep < 10.0 * FILM {
            return [0.0; 2];
        }
        let n = self.count[0];
        let (x, z) = (i % n, i / n);
        let j = x + z * (n + 1);
        let (u, v) = (0.5 * (self.east[j] + self.east[j + 1]) / deep, 0.5 * (self.south[i] + self.south[i + n]) / deep);
        // Where a thick flow meets a thin spot this would be far too fast: no more than three times the speed of its waves.
        let cap = (3.0 * (G * deep).sqrt() / u.hypot(v).max(1e-6)).min(1.0);
        [u * cap, v * cap]
    }

    /// Rub of flowing water on the grains of the bed, Pa.
    fn rub(deep: f32, speed: f32, share: f32) -> f32 {
        // Part of the resistance is form: only grains count.
        0.5 * mud_density(share) * G * (ROUGH * speed).powi(2) / deep.max(0.003).cbrt()
    }

    /// Takes soil up where flow rubs hard and drops it where it is slow.
    fn wear(&mut self, dt: f32) {
        for i in 0..self.columns.len() {
            if self.columns[i].flow < 10.0 * FILM {
                // A film that dries up leaves its soil behind.
                continue;
            }
            let [u, v] = self.speed(i);
            let c = &mut self.columns[i];
            let s = self.soils[c.soil as usize];
            let share = c.share();
            let rub = Self::rub(c.flow, u.hypot(v), share);
            let more = self.wear_more;
            if rub > s.starts && c.top > c.rock {
                let over = rub / s.starts - 1.0;
                // kg for each m^2 and second.
                let grains = {
                    let size = s.grain * (1.65 * G / 1.0e-12_f32).cbrt();
                    0.00033 * GRAINS * (1.65 * G * s.grain).sqrt() * size.powf(0.3) * over.powf(1.5)
                };
                let clay = 4.0e-4 * over;
                let takes = (clay * s.fine + grains.min(1.0) * (1.0 - s.fine)) * (1.0 - share / 0.45).max(0.0);
                let thick = (takes * dt / (GRAINS * (1.0 - s.pores))).min((c.top - c.rock) / more).min(0.1 * c.flow);
                let water = cut(c, &s, thick * more) / more;
                c.silt += thick * (1.0 - s.pores);
                c.flow += thick * (1.0 - s.pores) + water;
            }
            if c.silt > 0.0 && rub < s.starts {
                let crowd = (1.0 - share).powf(4.65);
                let drops = (s.sinks() * share * crowd * (1.0 - rub / s.starts) * dt).min(0.5 * c.silt);
                let thick = drops / (1.0 - s.pores);
                // Its pores keep some of the water, as far as there is any.
                let water = (thick * s.pores).min(c.flow - c.silt);
                settle(c, &s, thick * more, water * more);
                c.silt -= drops;
                c.flow = (c.flow - drops - water).max(c.silt);
            }
        }
    }

    /// Finds where bodies are close to the ground.
    pub(crate) fn meet(&mut self, bodies: &mut [RigidBody]) {
        self.dam(bodies);
        let mut touches = std::mem::take(&mut self.touches);
        touches.resize_with(bodies.len(), Touch::default);
        for (b, t) in bodies.iter_mut().zip(&mut touches) {
            if b.is_asleep() && !t.prints.is_empty() {
                // Wakes when the ground no longer bears it or flow reaches it.
                let at = b.position.as_vec3();
                let area: f64 = t.prints.iter().map(|p| p.area).sum();
                let bad = self.slot(at.x, at.z).is_some_and(|i| {
                    let c = &self.columns[i];
                    let bears = f64::from(self.soil_at(i).bears(c.wet, t.wide, 0.0)) * area;
                    c.flow > 0.03 || bears < 1.1 * b.mass * f64::from(G)
                });
                if bad {
                    b.wake();
                }
                continue;
            }
            t.prints.clear();
            let (low, high) = b.bounds();
            if b.is_fixed() || !low.is_finite() {
                continue;
            }
            let small = (high.x - low.x).min(high.z - low.z);
            let foot = (high.x - low.x) * (high.z - low.z);
            let cell = f64::from(self.cell);
            let gap = (small / 5.0).clamp(cell / 5.0, cell).max((foot / 300.0).sqrt());
            let (nx, nz) = (((high.x - low.x) / gap).ceil().max(1.0), ((high.z - low.z) / gap).ceil().max(1.0));
            let (sx, sz) = ((high.x - low.x) / nx, (high.z - low.z) / nz);
            for k in 0..nz as usize {
                for i in 0..nx as usize {
                    let (x, z) = (low.x + (i as f64 + 0.5) * sx, low.z + (k as f64 + 0.5) * sz);
                    let above = self.slot(x as f32, z as f32).map_or(0.0, |i| self.columns[i].flow);
                    let top = f64::from(self.height(x as f32, z as f32) + above) + 0.03;
                    if low.y > top {
                        continue;
                    }
                    // Up from below until it meets the body.
                    let mut p = DVec3::new(x, low.y - 1e-3, z);
                    for _ in 0..14 {
                        let (d, out) = b.distance(p);
                        if d < 1.0e-3 {
                            let back = b.rotation.inverse();
                            t.prints.push(Print { at: back * (p - b.position), out: back * out, area: sx * sz });
                            break;
                        }
                        p.y += d;
                        if p.y > top {
                            break;
                        }
                    }
                }
            }
            t.wide = t.prints.iter().map(|p| p.area).sum::<f64>().sqrt() as f32;
        }
        self.touches = touches;
    }

    /// Pushes bodies and presses the ground for a short step.
    pub(crate) fn carry(&mut self, h: f64, gravity: f64, bodies: &mut [RigidBody]) {
        let touches = std::mem::take(&mut self.touches);
        for (b, t) in bodies.iter_mut().zip(&touches) {
            if t.prints.is_empty() || b.is_asleep() || b.is_fixed() {
                continue;
            }
            self.bear(h, gravity, b, t);
        }
        self.touches = touches;
    }

    fn bear(&mut self, h: f64, gravity: f64, b: &mut RigidBody, t: &Touch) {
        // As stiff as the step allows; soil gives far more by yielding than by springing back.
        let area: f64 = t.prints.iter().map(|p| p.area).sum();
        let spring = 0.08 * b.mass / (h * h) / area;
        let damping = 0.5 * (spring * area * b.mass).sqrt() / area;
        let (mut impulse, mut twist) = (DVec3::ZERO, DVec3::ZERO);
        let (mut pressed, mut middle, mut grip) = (0.0, DVec3::ZERO, 0.0);
        let mut bath = Bath::default();
        for p in &t.prints {
            let arm = b.rotation * p.at;
            let at = b.position + arm;
            let Some(i) = self.slot(at.x as f32, at.z as f32) else {
                // Beyond the edge the ground goes on, hard and level.
                let gap = f64::from(self.height(at.x as f32, at.z as f32)) - at.y;
                if gap > 0.0 {
                    let push = (spring * gap - damping * b.velocity_at(at).y).max(0.0) * p.area;
                    impulse.y += push * h;
                    twist += arm.cross(DVec3::Y * push * h);
                    pressed += push;
                    middle += at * push;
                    grip += 0.5 * push;
                }
                continue;
            };
            let c = self.columns[i];
            let s = self.soils[c.soil as usize];
            let v = b.velocity_at(at);
            let top = f64::from(c.top);
            // The layer on top lifts and drags like any fluid.
            // Mud that the body has pushed aside still stands around it.
            let level = if c.shut > 0.3 { self.brim(i, t.wide) } else { c.top + c.flow };
            let under = (f64::from(level) - at.y).min(f64::from(level - c.top)).max(0.0);
            if under > 0.002 {
                let share = c.share();
                let density = f64::from(mud_density(share));
                let lift = density * gravity * under * p.area;
                // It stands higher on the side that it comes from, and pushes.
                let [a, c] = self.lean(i, t.wide);
                let f = DVec3::new(-f64::from(a), 1.0, -f64::from(c)) * lift;
                bath.lift += f * h;
                bath.twist += arm.cross(f * h);
                let [u, w] = self.speed(i);
                bath.volume += under * p.area;
                bath.flow += DVec3::new(f64::from(u), 0.0, f64::from(w)) * under * p.area;
                bath.share += f64::from(share) * under * p.area;
            }
            let mut sunk = top - at.y;
            let soft = c.wet > 0.85 && s.fine > 0.5;
            if sunk <= 0.0 {
                // Wet fine soil holds on to what leaves it.
                if soft && sunk > -0.004 && v.y > 0.0 {
                    let f = f64::from(s.stiffness(c.wet).min(4000.0)) * 0.5 * p.area;
                    let f = f.min(0.3 * b.mass * v.y / h / t.prints.len() as f64);
                    impulse.y -= f * h;
                    twist += arm.cross(DVec3::NEG_Y * f * h);
                }
                continue;
            }
            // How far below the ground around it this is.
            let around = self.around(i, t.wide);
            let below = (around - at.y as f32).max(0.0);
            let most = f64::from(s.bears(c.wet, t.wide, below));
            let mut push = spring * sunk;
            if push > most {
                // It yields: the surface goes down with the body.
                let gives = (push - most) / spring;
                let gives = gives.min((c.top - c.rock) as f64 - 1e-3).max(0.0);
                sunk -= gives;
                push = spring * sunk;
                self.press(i, gives as f32, p.area as f32, t.wide);
            }
            let push = (push - damping * v.y).clamp(0.0, 1.5 * most.max(spring * sunk)) * p.area;
            // Pressure stands at right angles to the body, so what lies ahead of a wheel holds it back.
            let out = b.rotation * p.out;
            let lean = -DVec3::new(out.x, 0.0, out.z) / out.y.min(-0.35).abs();
            let f = (DVec3::Y + lean.clamp_length_max(1.5)) * push;
            impulse += f * h;
            twist += arm.cross(f * h);
            pressed += push;
            middle += at * push;
            grip += f64::from(s.grip(c.wet, (push / p.area) as f32)) * p.area;
            // Soil that stands against its sides must be pushed on.
            if below > 0.01 {
                let holds = 2.0 * s.stiffness(c.wet) * s.fine + s.density(c.wet) * G * below * (1.0 + 2.0 * (1.0 - s.fine));
                grip += f64::from(holds * below * t.wide) / t.prints.len() as f64;
            }
        }
        if impulse == DVec3::ZERO && pressed == 0.0 && bath.volume == 0.0 {
            return;
        }
        // What lies on top of a body presses it down again.
        let part = (b.volume() / bath.volume.max(1e-9)).min(1.0);
        let (dv, dw) = b.response(impulse + bath.lift * part, twist + bath.twist * part);
        b.velocity += dv;
        b.spin += dw;
        if bath.volume > 0.0 {
            bath.hold(b, h, gravity);
        }
        if pressed <= 0.0 {
            return;
        }
        // Friction at the middle of the pressure stops it there if it can.
        let arm = middle / pressed - b.position;
        let slip = b.velocity + b.spin.cross(arm);
        let (x, z) = (DVec3::X, DVec3::Z);
        let gives = |d: DVec3| {
            let (v, w) = b.response(d, arm.cross(d));
            v + w.cross(arm)
        };
        let (a, c) = (gives(x), gives(z));
        let (m00, m01, m10, m11) = (a.x, c.x, a.z, c.z);
        let det = m00 * m11 - m01 * m10;
        if det.abs() > 1e-20 {
            let j = DVec3::new(-(slip.x * m11 - slip.z * m01) / det, 0.0, -(m00 * slip.z - m10 * slip.x) / det).clamp_length_max(grip * h);
            let (dv, dw) = b.response(j, arm.cross(j));
            b.velocity += dv;
            b.spin += dw;
        }
        // Turning on the spot rubs too, and so does rolling through what gives.
        let one = b.response(DVec3::ZERO, DVec3::Y).1.y;
        if one > 0.0 {
            let most = 0.4 * grip * f64::from(t.wide) * h;
            let j = (-b.spin.y / one).clamp(-most, most);
            b.spin += b.response(DVec3::ZERO, DVec3::Y * j).1;
        }
    }

    /// Surface of what flows around a body that stands in it.
    fn brim(&self, i: usize, wide: f32) -> f32 {
        let [n, m] = self.count;
        let (x, z) = ((i % n) as i32, (i / n) as i32);
        let (mut sum, mut count) = (0.0, 0.0);
        let r = (wide / self.cell).ceil().max(1.0) as i32;
        for k in 1..=3 {
            for (a, b) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)] {
                let (p, q) = (x + a * r * k / 2, z + b * r * k / 2);
                if p < 0 || q < 0 || p >= n as i32 || q >= m as i32 {
                    continue;
                }
                let c = &self.columns[p as usize + q as usize * n];
                if c.shut < 0.1 && c.flow > 0.002 {
                    sum += c.top + c.flow;
                    count += 1.0;
                }
            }
            if count >= 4.0 {
                break;
            }
        }
        if count > 0.0 { sum / count } else { self.columns[i].top + self.columns[i].flow }
    }

    /// Slope of the surface of what flows around a body.
    fn lean(&self, i: usize, wide: f32) -> [f32; 2] {
        let [n, m] = self.count;
        let r = (0.6 * wide / self.cell).ceil().max(1.0) as usize;
        let (x, z) = (i % n, i / n);
        let own = &self.columns[i];
        let at = |x: usize, z: usize| {
            let c = &self.columns[x + z * n];
            // Dry spots around tell nothing.
            if c.flow > 0.002 { c.top + c.flow } else { own.top + own.flow }
        };
        let (a, b, p, q) = (x.saturating_sub(r), (x + r).min(n - 1), z.saturating_sub(r), (z + r).min(m - 1));
        [(at(b, z) - at(a, z)) / ((b - a).max(1) as f32 * self.cell), (at(x, q) - at(x, p)) / ((q - p).max(1) as f32 * self.cell)].map(|v| v.clamp(-0.8, 0.8))
    }

    /// Closes columns to flow where bodies stand in them, and moves what was there aside.
    fn dam(&mut self, bodies: &[RigidBody]) {
        for c in &mut self.columns {
            c.shut = 0.0;
        }
        let [n, m] = self.count;
        for b in bodies {
            let (low, high) = b.bounds();
            if !low.is_finite() || low.y < -500.0 {
                continue;
            }
            let at = |v: f64, corner: f32, most: usize| (((v - f64::from(corner)) / f64::from(self.cell)).floor().max(0.0) as usize).min(most - 1);
            let (i0, i1) = (at(low.x, self.corner[0], n), at(high.x, self.corner[0], n));
            let (k0, k1) = (at(low.z, self.corner[1], m), at(high.z, self.corner[1], m));
            let half = f64::from(self.cell) * 0.5;
            let mut out = Vec::new();
            for k in k0..=k1 {
                for i in i0..=i1 {
                    let j = i + k * n;
                    let c = self.columns[j];
                    // Mud closes over what has sunk.
                    if c.flow < 0.002 || low.y > f64::from(c.top + c.flow) || high.y < f64::from(c.top + c.flow) {
                        continue;
                    }
                    let [x, z] = self.place(j);
                    let inside = b.distance(DVec3::new(f64::from(x), f64::from(c.top + 0.5 * c.flow), f64::from(z))).0;
                    let shut = ((half * 0.6 - inside) / (half * 1.2)).clamp(0.0, 1.0) as f32;
                    if shut > 0.0 {
                        self.columns[j].shut = self.columns[j].shut.max(shut);
                        out.push(j);
                    }
                }
            }
            // The body takes the place of what flows, which wells up around it.
            let middle = [b.position.x as f32, b.position.z as f32];
            for j in out {
                let shut = self.columns[j].shut;
                if shut < 0.5 {
                    continue;
                }
                let [x, z] = self.place(j);
                let way = [(x - middle[0]), (z - middle[1])];
                let long = way[0].hypot(way[1]).max(1e-4);
                let mut to = None;
                for s in 1..40 {
                    let r = s as f32 * self.cell;
                    match self.slot(x + way[0] / long * r, z + way[1] / long * r) {
                        Some(o) if self.columns[o].shut < 0.5 => {
                            to = Some(o);
                            break;
                        }
                        Some(_) => {}
                        None => break,
                    }
                }
                let Some(o) = to else { continue };
                // A film stays, so that it can come back.
                let mut p = DVec3::new(f64::from(x), low.y, f64::from(z));
                for _ in 0..8 {
                    p.y += b.distance(p).0.max(0.0);
                }
                let mut q = DVec3::new(p.x, high.y, p.z);
                for _ in 0..8 {
                    q.y -= b.distance(q).0.max(0.0);
                }
                if q.y < f64::from(self.brim(j, 2.0 * self.cell)) + 0.01 {
                    // Mud closes over a stone that is under it.
                    self.columns[j].shut = 0.0;
                    continue;
                }
                // What lies below it stays.
                let c = &mut self.columns[j];
                let gap = ((p.y - f64::from(c.top)) as f32).max(0.003);
                let (all, silt) = ((c.flow - gap).max(0.0) * 0.3, c.share());
                c.flow -= all;
                c.silt -= all * silt;
                self.columns[o].flow += all;
                self.columns[o].silt += all * silt;
            }
        }
    }

    /// Height of the ground a foot's width away.
    fn around(&self, i: usize, wide: f32) -> f32 {
        let [n, m] = self.count;
        let r = (wide / self.cell).ceil().max(1.0) as usize + 1;
        let (x, z) = (i % n, i / n);
        let at = |x: usize, z: usize| self.columns[x + z * n].top;
        0.25 * (at(x.saturating_sub(r), z) + at((x + r).min(n - 1), z) + at(x, z.saturating_sub(r)) + at(x, (z + r).min(m - 1)))
    }

    /// Lowers a column under a load. What it held wells up beside the foot.
    fn press(&mut self, i: usize, gives: f32, area: f32, wide: f32) {
        let part = (area / (self.cell * self.cell)).min(1.0);
        let down = gives * part;
        let c = &mut self.columns[i];
        c.worked = (c.worked + down * 30.0).min(1.0);
        let [n, m] = self.count;
        let r = ((0.6 * wide / self.cell).round() as i32 + 1).max(1);
        let (x, z) = ((i % n) as i32, (i / n) as i32);
        let ring: Vec<usize> = [(r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, r), (r, -r), (-r, -r)]
            .iter()
            .filter_map(|(a, b)| {
                let (x, z) = (x + a, z + b);
                (x >= 0 && z >= 0 && x < n as i32 && z < m as i32).then(|| x as usize + z as usize * n)
            })
            .collect();
        for j in &ring {
            self.shift(i, *j, down / ring.len() as f32);
        }
    }
}

/// Takes soil off the top of a column. Returns the water in it, m.
fn cut(c: &mut Column, s: &Soil, thick: f32) -> f32 {
    let upper = thick.min(c.reach);
    let water = s.room * (upper * c.wet + (thick - upper) * c.deep_wet) + (s.pores - s.room) * thick;
    c.top -= thick;
    c.reach -= upper;
    let deep = c.top - c.rock;
    if c.reach < 0.01 && deep > 0.0 {
        // A new thin skin, as wet as before; its water comes out of the balance of what was cut.
        let want = 0.01_f32.min(deep);
        let add = want - c.reach;
        let wet = (c.wet * c.reach + c.deep_wet * add) / want;
        (c.reach, c.wet) = (want, wet);
    }
    water
}

/// Puts firm soil with some water, m, on a column.
fn settle(c: &mut Column, s: &Soil, thick: f32, water: f32) {
    if thick <= 0.0 {
        c.flow += water.max(0.0);
        return;
    }
    let old = c.reach.min((c.top - c.rock).max(0.0));
    let held = c.wet * old * s.room + water - (s.pores - s.room) * thick;
    c.top += thick;
    c.reach = old + thick;
    c.wet = held / (s.room * c.reach);
    if c.wet > 1.0 {
        c.flow += (c.wet - 1.0) * s.room * c.reach;
        c.wet = 1.0;
    }
    c.wet = c.wet.max(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::rigid::{ConvexHull, Shape};
    use crate::PhysicsWorld;
    use ab_math::DQuat;

    fn flat(soil: Soil, wet: f32, n: usize, cell: f32) -> Ground {
        let half = n as f32 * cell / 2.0;
        Ground::new([-half; 2], cell, [n, n], soil, wet, |_, _| (0.0, 1.0))
    }

    #[test]
    fn rain_soaks_in_as_in_the_textbook() {
        // Worked example (Chow et al., University of Iowa): 2 cm/h on silt loam that is 30 % full. Water stands after 1.366 h, and once
        // 6 cm have soaked in, 1.27 cm/h still do.
        let mut g = flat(SILT, 0.3, 2, 1.0);
        g.columns.iter_mut().for_each(|c| c.rock = -10.0);
        g.rain = 20.0;
        g.haste = 10.0;
        let water = |g: &Ground| f64::from(g.columns[0].flow);
        let (mut stands, mut rate, mut last) = (None, 0.0, 0.0);
        let mut hours = 0.0_f64;
        while hours < 6.0 {
            g.step(0.1);
            hours += 1.0 / 3600.0;
            let inside = hours * 0.02 - water(&g);
            if stands.is_none() && water(&g) > 3e-5 {
                stands = Some(hours);
            }
            if inside > 0.06 {
                rate = (inside - last) * 3600.0 * 100.0;
                break;
            }
            last = inside;
        }
        println!("water stands after {stands:.3?} h, 6 cm in after {hours:.2} h, then {rate:.2} cm/h");
        assert!((stands.unwrap() / 1.366 - 1.0).abs() < 0.06 && (rate / 1.27 - 1.0).abs() < 0.08);
    }

    #[test]
    fn sand_drinks_a_cloudburst_and_clay_does_not() {
        let mut left = Vec::new();
        for soil in [SAND, LOAM, SILT, CLAY] {
            let mut g = flat(soil, 0.35, 4, 0.5);
            let before = g.totals();
            (g.rain, g.haste) = (50.0, 20.0);
            (0..1800).for_each(|_| g.step(0.1));
            let after = g.totals();
            let fell = 0.05 * 4.0;
            println!("{}: {:.1} of 50 mm stand, top {:.0} % full, wet down to {:.0} mm; water {:.4} of {fell}", soil.name, g.columns[5].flow * 1000.0, g.columns[5].wet * 100.0, g.columns[5].reach * 1000.0, after[0] - before[0]);
            assert!(((after[0] - before[0]) / fell - 1.0).abs() < 0.02, "water is lost");
            assert!((after[1] / before[1] - 1.0).abs() < 1e-3, "soil is lost");
            left.push(g.columns[5].flow);
        }
        assert!(left[0] < 1e-3 && left[3] > 0.02 && left[3] > left[1]);
        // A sunny week dries the ground, and it gets hard.
        let mut g = flat(CLAY, 0.9, 4, 0.5);
        let soft = CLAY.stiffness(g.columns[0].wet);
        (g.drying, g.haste) = (6.0, 3600.0);
        (0..1680).for_each(|_| g.step(0.1));
        println!("clay after {} days: {:.0} % full, {:.0} to {:.0} kPa", 168.0 / 24.0, g.columns[0].wet * 100.0, soft / 1000.0, CLAY.stiffness(g.columns[0].wet) / 1000.0);
        assert!(CLAY.stiffness(g.columns[0].wet) > 3.0 * soft);
    }

    /// A long channel, one column wide, of a slope.
    fn channel(cells: usize, cell: f32, slope: f32) -> Ground {
        let mut g = Ground::new([0.0, 0.0], cell, [cells, 1], SOLID, 1.0, |x, _| (-x * slope, 1.0));
        g.open = [false, true, false, false];
        g
    }

    /// Soil that does not wear or soak, to look at flow alone.
    const SOLID: Soil = Soil { starts: 1e9, soak: 0.0, cohesion: 1e9, grain: 1e-9, fine: 1.0, ..CLAY };

    #[test]
    fn water_runs_downhill_at_the_measured_speed() {
        let mut g = channel(200, 0.1, 0.01);
        let q = 0.02;
        for _ in 0..60 * 60 {
            g.columns[0].flow += q / 60.0 / 0.1;
            g.step(1.0 / 60.0);
        }
        let deep = g.columns[100].flow;
        let want = (ROUGH * q / 0.01_f32.sqrt()).powf(0.6);
        println!("{:.1} mm deep at {:.2} m/s, Manning {:.1} mm", deep * 1000.0, g.speed(100)[0], want * 1000.0);
        assert!((deep / want - 1.0).abs() < 0.05);
    }

    #[test]
    fn mud_slumps_and_stops_as_theory_says() {
        // Dam break of mud on level ground: it stops with h^2 = 2 yield (L - x) / (density g).
        for share in [0.40_f32, 0.45] {
            let mut g = Ground::new([0.0, 0.0], 0.05, [400, 1], SOLID, 1.0, |_, _| (0.0, 1.0));
            for i in 0..20 {
                g.columns[i].flow = 0.5;
                g.columns[i].silt = 0.5 * share;
            }
            (0..60 * 60).for_each(|_| g.step(1.0 / 60.0));
            let front = g.columns.iter().rposition(|c| c.flow > 0.004).unwrap() as f32 * 0.05;
            let (y, w) = (mud_yield(share), mud_density(share) * G);
            let volume = 0.5_f32;
            let want = (9.0 * volume * volume * w / (8.0 * y)).cbrt();
            println!("share {share}: yield {y:.0} Pa, front at {front:.2} m, theory {want:.2}; {:.3} m at the wall, theory {:.3}", g.columns[0].flow, (2.0 * y * want / w).sqrt());
            assert!((front / want - 1.0).abs() < 0.12, "{front} {want}");
        }
        // On a slope a layer thinner than yield / (weight x slope) stays.
        let stay = mud_yield(0.45) / (mud_density(0.45) * G * 0.2);
        let moves = |deep: f32| {
            let mut g = channel(60, 0.1, 0.2);
            g.columns.iter_mut().for_each(|c| (c.flow, c.silt) = (deep, deep * 0.45));
            (0..120).for_each(|_| g.step(1.0 / 60.0));
            g.speed(30)[0]
        };
        println!("mud {stay:.3} m thick just holds on 1 in 5: {:.4} m/s below, {:.4} above", moves(0.9 * stay), moves(1.3 * stay));
        assert!(moves(0.9 * stay) == 0.0 && moves(1.3 * stay) > 1e-3);
    }

    #[test]
    fn soaked_slopes_slide_and_dry_ones_hold() {
        let hill = |wet: f32, tilt: f32| {
            let mut g = Ground::new([0.0, 0.0], 0.2, [60, 20], SILT, wet, |x, _| ((8.0 - x).max(0.0) * tilt, 0.8));
            g.haste = 120.0;
            g.open[1] = true;
            g
        };
        // Dry limit of the formula: friction alone.
        let bare = Soil { cohesion: 0.0, ..SAND };
        assert!((bare.slope_holds(0.5, 1.0, 1.0, 0.0) - 0.65 / 0.5).abs() < 1e-3);
        // Full of water that seeps along: the buoyant weight counts.
        let full = bare.slope_holds(0.5, 1.0, 1.0, 1.0);
        let want = (bare.density(1.0) - 1000.0) / bare.density(1.0) * 0.65 / 0.5;
        assert!((full - want).abs() < 1e-3);
        let run = |g: &mut Ground| {
            let before = g.totals();
            let old = g.columns.clone();
            (0..60 * 270).for_each(|_| g.step(1.0 / 60.0));
            let after = g.totals();
            let toe: f32 = (45..60).map(|i| g.columns[i + 10 * 60]).map(|c| c.top + c.silt).sum::<f32>() / 15.0;
            let down = g.columns.iter().zip(&old).map(|(a, b)| b.top - a.top).fold(0.0, f32::max);
            println!("went down {down:.2} m, {toe:.2} m of soil at the foot; soil {:.4} then {:.4}", before[1], after[1]);
            assert!((after[1] / before[1] - 1.0).abs() < 2e-3);
            (down, toe)
        };
        let dry = run(&mut hill(0.4, 0.6));
        let mut g = hill(0.8, 0.6);
        g.rain = 25.0;
        let wet = run(&mut g);
        assert!(dry.0 < 0.01 && wet.0 > 0.3 && wet.1 > 0.05);
    }

    #[test]
    fn running_water_cuts_and_turns_brown_and_clears_when_still() {
        let mut g = Ground::new([0.0, 0.0], 0.1, [80, 24], SILT, 0.95, |x, z| ((if x < 5.0 { 0.12 * (5.0 - x) } else { -0.25 }) + 0.04 * (z - 1.2).abs(), 1.5));
        g.wear_more = 20.0;
        for _ in 0..60 * 60 {
            for k in 11..13 {
                g.columns[k * 80].flow += 0.004 / 60.0 / 0.01 / 2.0;
            }
            g.step(1.0 / 60.0);
        }
        let cut = 0.12 * (5.0 - 2.55) + 0.04 * 0.05 - g.columns[25 + 12 * 80].top;
        let brown = (0..24).map(|k| g.columns[40 + k * 80]).filter(|c| c.flow > 2e-3).map(|c| c.share()).fold(0.0, f32::max);
        println!("cut {:.0} mm deep; {:.1} g/l in the stream", cut * 1000.0, brown * 2650.0);
        assert!(cut > 0.02 && (1e-4..0.1).contains(&brown));
        let mut pond = flat(SOLID, 1.0, 6, 0.2);
        pond.soils[0].grain = SILT.grain;
        pond.pour(0.0, 0.0, 5.0, 0.2, 0.01);
        let start = pond.columns[8].share();
        (0..60 * 600).for_each(|_| pond.step(1.0 / 60.0));
        println!("pond clears from {:.1} to {:.2} g/l in ten minutes, silt sinks {:.2} mm/s", start * 2650.0, pond.columns[8].share() * 2650.0, SILT.sinks() * 1000.0);
        assert!(pond.columns[8].share() < 0.2 * start);
        assert!((SAND.sinks() - 0.038).abs() < 0.008);
    }

    #[test]
    fn stones_sink_in_thin_mud_and_rest_in_thick() {
        // Beris: it rests if 1.5 yield / (radius x difference in weight) is above 0.143.
        let drop = |share: f32, r: f64| {
            let mut w = PhysicsWorld::with_ground(flat(SOLID, 1.0, 30, 0.1));
            let g = w.ground.as_mut().unwrap();
            g.pour(0.0, 0.0, 5.0, 0.6, share);
            w.add_body(RigidBody::new(Shape::Sphere { radius: r }, MILD_STEEL, DVec3::Y * (0.62 - r), DQuat::IDENTITY).with_density(2600.0));
            (0..600).for_each(|_| w.step(1.0 / 60.0));
            let y = w.rigid.bodies[0].position.y - r;
            let number = 1.5 * f64::from(mud_yield(share)) / (r * 9.81 * (2600.0 - f64::from(mud_density(share))));
            println!("stone of {:.0} cm in {share} mud: {:.0} cm above the bed after 10 s; number {number:.3}", r * 200.0, y * 100.0);
            (y, number)
        };
        for (share, r) in [(0.30, 0.10), (0.44, 0.10), (0.50, 0.10), (0.50, 0.20), (0.54, 0.16)] {
            let (y, number) = drop(share, r);
            if number > 0.17 {
                assert!(y > 0.15, "should rest");
            } else if number < 0.11 {
                assert!(y < 0.05, "should sink");
            }
        }
    }

    #[test]
    fn a_boulder_dams_a_stream() {
        let mut w = PhysicsWorld::with_ground(Ground::new([0.0, 0.0], 0.1, [60, 9], SOLID, 1.0, |x, _| (-0.02 * x, 1.0)));
        w.ground.as_mut().unwrap().open = [false, true, false, false];
        let run = |w: &mut PhysicsWorld| {
            for _ in 0..60 * 30 {
                for k in 0..9 {
                    w.ground.as_mut().unwrap().columns[k * 60].flow += 0.02 / 60.0 / 0.1;
                }
                w.step(1.0 / 60.0);
            }
            let g = w.ground.as_ref().unwrap();
            (g.columns[22 + 4 * 60].flow, g.columns[40 + 4 * 60].flow)
        };
        let free = run(&mut w);
        w.add_body(RigidBody::new(Shape::Cuboid { half: DVec3::new(0.15, 0.4, 0.35) }, MILD_STEEL, DVec3::new(2.8, 0.2, 0.45), DQuat::IDENTITY).fixed());
        let dammed = run(&mut w);
        println!("above the boulder {:.0} mm deep, then {:.0}; below {:.0}, then {:.0}", free.0 * 1e3, dammed.0 * 1e3, free.1 * 1e3, dammed.1 * 1e3);
        assert!(dammed.0 > 1.5 * free.0 && (dammed.1 / free.1 - 1.0).abs() < 0.6);
    }

    fn drop_box(soil: Soil, wet: f32, mass: f64) -> (f64, f64, PhysicsWorld) {
        let mut w = PhysicsWorld::with_ground(flat(soil, wet, 40, 0.05));
        let half = DVec3::new(0.2, 0.2, 0.2);
        let b = RigidBody::new(Shape::Cuboid { half }, MILD_STEEL, DVec3::Y * 0.205, DQuat::IDENTITY).with_density(mass / 0.064);
        w.add_body(b);
        (0..300).for_each(|_| w.step(1.0 / 60.0));
        let b = &w.rigid.bodies[0];
        (0.2 - b.position.y, b.velocity.length(), w)
    }

    #[test]
    fn things_sink_until_the_ground_bears_them() {
        assert!((LOAM.stiffness(1.0) - 1700.0 * 100.0_f32.powf(1.0 - (LOAM.water_content(1.0) - 0.20) / 0.11)).abs() < 1.0);
        for (soil, wet, mass, least, most) in [(CLAY, 0.4, 200.0, -0.002, 0.006), (SAND, 0.3, 200.0, -0.002, 0.02), (SAND, 1.0, 200.0, -0.002, 0.05), (LOAM, 1.0, 200.0, -0.002, 0.02), (LOAM, 1.0, 600.0, 0.03, 0.5), (SILT, 1.0, 200.0, 0.03, 0.5), (SILT, 1.0, 40.0, -0.002, 0.08)] {
            let (sunk, speed, w) = drop_box(soil, wet, mass);
            let presses = mass * 9.81 / 0.16;
            println!("{} {:.0} % full, {mass} kg ({:.1} kPa): sinks {:.0} mm; bears {:.1} kPa on top, {:.1} there", soil.name, wet * 100.0, presses / 1000.0, sunk * 1000.0, soil.bears(wet, 0.4, 0.0) / 1000.0, soil.bears(wet, 0.4, sunk as f32) / 1000.0);
            assert!(speed < 0.01 && (least..most).contains(&sunk), "{sunk} {speed}");
            let t = w.ground.as_ref().unwrap().totals();
            let fresh = flat(soil, wet, 40, 0.05).totals();
            assert!((t[1] / fresh[1] - 1.0).abs() < 1e-3, "soil {} {}", t[1], fresh[1]);
        }
    }

    #[test]
    fn wet_soil_is_slippery_and_wheels_leave_ruts() {
        let pull = |wet: f32| {
            let (_, _, mut w) = drop_box(LOAM, wet, 150.0);
            let mut force = 0.0;
            loop {
                force += 10.0;
                let start = w.rigid.bodies[0].position.x;
                for _ in 0..30 {
                    let b = &mut w.rigid.bodies[0];
                    b.push(DVec3::X * force / 60.0, b.position);
                    w.step(1.0 / 60.0);
                }
                if w.rigid.bodies[0].position.x - start > 0.01 || force > 4000.0 {
                    return force / (150.0 * 9.81);
                }
            }
        };
        let (dry, wet) = (pull(0.35), pull(1.0));
        println!("friction of a crate on loam: dry {dry:.2}, wet {wet:.2}");
        assert!((0.3..0.7).contains(&dry) && wet < 0.8 * dry);

        let mut w = PhysicsWorld::with_ground(Ground::new([-2.0, -0.8], 0.05, [100, 32], LOAM, 0.95, |_, _| (0.0, 1.0)));
        let wheel = RigidBody::new(Shape::Hull(ConvexHull::cylinder(0.3, 0.08, 24).unwrap()), MILD_STEEL, DVec3::new(-1.4, 0.31, 0.0), DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2)).with_density(1800.0);
        w.add_body(wheel);
        for _ in 0..240 {
            let b = &mut w.rigid.bodies[0];
            b.wake();
            b.spin.z = -2.5;
            w.step(1.0 / 60.0);
        }
        let b = &w.rigid.bodies[0];
        let g = w.ground.as_ref().unwrap();
        let rut = -g.height(-0.8, 0.0);
        let rim = g.height(-0.8, 0.15).max(g.height(-0.8, 0.2));
        println!("wheel of {:.0} kg rolled to {:.2} m, rut {:.0} mm deep, rim {:.0} mm high", b.mass, b.position.x, rut * 1000.0, rim * 1000.0);
        assert!(b.position.x > -0.6 && rut > 0.01 && rim > 0.002);
    }
}
