//! Air that rises, cools and makes clouds and rain.
//!
//! The sky is a grid of moving air that wraps around sideways. Warm or damp air is lighter and
//! rises; rising air cools; once it cannot hold its vapor, droplets form and the heat they give off
//! drives the cloud higher. Droplets that grow too many merge into rain, which falls, drags air
//! down and cools it by evaporating. Clouds are not placed anywhere: they come out of this.
//!
//! The air is anelastic: density falls with height but sound is left out, so steps can be seconds
//! long. Pressure is solved exactly with a Fourier transform sideways and elimination upward.
//! Heat and water move as liquid-water potential temperature and total water, which condensation
//! does not change, so water is neither made nor lost.
//!
//! Sources:
//! - Rain: Kessler (1969) scheme in the form of Klemp & Wilhelmson (1978), constants from the DCMIP
//!   2016 reference code.
//! - Saturation vapor pressure: Bolton (1980).
//! - Trade-wind cumulus: BOMEX case of Siebesma et al. (2003).
//! - Storm: Weisman & Klemp (1982).
//! - Tests: rising bubbles of Bryan & Fritsch (2002).
//!
//! What falls through air below 0 C is snow, in the manner of Dudhia's (1989) simple ice: it forms
//! from thinner cloud, falls slowly, gives off the heat of freezing and takes it back when it melts.
//!
//! The weather outside the box reaches it through [`Sky::steer`], [`Sky::lift`] and
//! [`Sky::turning`]; [`crate::Region`], a forecast, or [`crate::sun`] can supply them.
//!
//! Left out: hail, ice inside clouds (droplets stay liquid until they fall), the effect of the sun on
//! the air itself, and terrain.

use ab_math::Vec3;

use crate::water::threads;

pub const G: f32 = 9.81;
/// Gas constants of dry air and vapor, and heat capacity of air, J/(kg K).
const R_DRY: f32 = 287.0;
const R_VAPOR: f32 = 461.5;
const CP: f32 = 1004.0;
/// Heat released by condensation, J/kg.
const LATENT: f32 = 2.5e6;
/// Heat released by freezing, J/kg.
const FUSION: f32 = 3.34e5;
const EPSILON: f32 = R_DRY / R_VAPOR;
const KAPPA: f32 = R_DRY / CP;
/// Pressure at which potential temperature equals temperature, Pa.
const P0: f32 = 1e5;

/// Most vapor that air can hold, kg per kg of air, at a temperature in K and pressure in Pa.
pub fn saturation(temperature: f32, pressure: f32) -> f32 {
    let c = temperature - 273.15;
    let e = 611.2 * (17.67 * c / (c + 243.5).max(1.0)).exp();
    // Limited where the thin air high up would boil.
    EPSILON * e / (pressure - e).max(0.5 * pressure)
}

/// Water that must be droplets, in air that would have the temperature `cold` if it were all vapor.
fn droplets(cold: f32, water: f32, pressure: f32) -> f32 {
    let mut most = saturation(cold, pressure);
    if water <= most {
        return 0.0;
    }
    // Droplets warm the air, which then holds more vapor. Newton's method.
    let warming = LATENT / CP;
    let mut t = cold;
    for _ in 0..3 {
        let slope = most * LATENT / (R_VAPOR * t * t);
        t -= (t - cold - warming * (water - most)) / (1.0 + warming * slope);
        most = saturation(t, pressure);
    }
    (water - most).max(0.0)
}

/// Share of falling water that is snow: all of it below 0 C, none above 2 C, as flakes take a while
/// to melt.
pub fn frozen(temperature: f32) -> f32 {
    ((275.15 - temperature) / 2.0).clamp(0.0, 1.0)
}

/// Speed at which snow falls near the ground, m/s. Flakes and crystals fall at 0.1 to 3 m/s.
const SNOW_SPEED: f32 = 1.2;
/// Speed at which droplets of 10 millionths of a meter sink (Stokes), m/s.
const FOG_SPEED: f32 = 0.012;
/// Snow that melts in a day for each degree above freezing, mm of water (estimate; 2 to 6 usual).
const MELT: f32 = 4.0;

/// One level of a [`Sounding`].
#[derive(Clone, Copy, Debug)]
pub struct Level {
    /// Height above the ground, m.
    pub height: f32,
    /// Potential temperature, K: the temperature the air would have at 1000 hPa.
    pub theta: f32,
    /// Water vapor, kg per kg of air.
    pub vapor: f32,
    /// Wind toward `(x, z)`, m/s.
    pub wind: [f32; 2],
}

/// The state of the air by height, as a weather balloon would measure it.
#[derive(Clone, Debug)]
pub struct Sounding {
    /// Pressure at the ground, Pa.
    pub pressure: f32,
    /// Lowest first; straight lines in between.
    pub levels: Vec<Level>,
}

impl Sounding {
    /// Fair weather over a warm sea: scattered low cumulus (BOMEX, Siebesma et al. 2003).
    pub fn trade_wind() -> Self {
        let level = |height, theta, grams: f32, x| Level { height, theta, vapor: grams * 1e-3, wind: [x, 0.0] };
        Self {
            pressure: 101_500.0,
            levels: vec![
                level(0.0, 298.7, 17.0, -8.75),
                level(520.0, 298.7, 16.3, -8.75),
                level(700.0, 299.4, 15.25, -8.75),
                level(1480.0, 302.4, 10.7, -7.35),
                level(2000.0, 308.2, 4.2, -6.4),
                level(3000.0, 311.85, 3.0, -4.61),
            ],
        }
    }

    /// Unstable summer air that feeds thunderstorms (Weisman & Klemp 1982), with at most `grams` of
    /// vapor per kg near the ground (they used 11 to 16) and wind that grows by `shear` m/s with
    /// height.
    pub fn storm(grams: f32, shear: f32) -> Self {
        const TOP: f32 = 12_000.0;
        let mut out = Self { pressure: 1e5, levels: Vec::new() };
        let (mut exner, mut before) = (1.0_f32, 300.0_f32);
        for i in 0..=80 {
            let height = i as f32 * 250.0;
            let up = (height / TOP).powf(1.25);
            let (theta, humidity) = if height <= TOP {
                (300.0 + 43.0 * up, 1.0 - 0.75 * up)
            } else {
                (343.0 * (G / (CP * 213.0) * (height - TOP)).exp(), 0.25)
            };
            if i > 0 {
                exner -= G * 250.0 / (CP * 0.5 * (theta + before));
            }
            before = theta;
            let most = saturation(theta * exner, P0 * exner.powf(1.0 / KAPPA));
            out.levels.push(Level {
                height,
                theta,
                vapor: (humidity * most).min(grams * 1e-3),
                wind: [shear * (height / 3000.0).tanh(), 0.0],
            });
        }
        out
    }

    /// Damp, evenly mixed air under a warm lid: a gray, lumpy layer of cloud. An estimate.
    pub fn overcast() -> Self {
        let level = |height, theta, grams: f32, x| Level { height, theta, vapor: grams * 1e-3, wind: [x, 1.0] };
        Self {
            pressure: 101_500.0,
            levels: vec![
                level(0.0, 289.0, 9.6, 5.0),
                level(850.0, 289.0, 9.4, 6.0),
                level(960.0, 296.5, 3.0, 7.0),
                level(3000.0, 306.0, 2.0, 9.0),
            ],
        }
    }

    /// Builds the air from what a balloon reads at each height, lowest first: height above the
    /// ground in m, temperature in K, relative humidity 0..1, and wind toward `(x, z)` in m/s.
    pub fn from_readings(pressure: f32, readings: &[(f32, f32, f32, [f32; 2])]) -> Self {
        let mut levels: Vec<Level> = Vec::new();
        let (mut p, mut last) = (pressure, None::<(f32, f32)>);
        for &(height, temperature, humidity, wind) in readings {
            if let Some((below, colder)) = last {
                // Weight of the air in between, at its average temperature.
                p *= (-G * (height - below) / (R_DRY * 0.5 * (temperature + colder))).exp();
            }
            last = Some((height, temperature));
            levels.push(Level {
                height,
                theta: temperature * (P0 / p).powf(KAPPA),
                vapor: humidity.clamp(0.0, 1.0) * saturation(temperature, p),
                wind,
            });
        }
        assert!(levels.len() > 1, "a sounding needs two readings or more");
        Self { pressure, levels }
    }

    pub fn at(&self, height: f32) -> Level {
        let above = self.levels.partition_point(|l| l.height <= height).clamp(1, self.levels.len() - 1);
        let (a, b) = (self.levels[above - 1], self.levels[above]);
        let t = ((height - a.height) / (b.height - a.height)).clamp(0.0, 1.0);
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Level {
            height,
            theta: mix(a.theta, b.theta),
            vapor: mix(a.vapor, b.vapor),
            wind: [mix(a.wind[0], b.wind[0]), mix(a.wind[1], b.wind[1])],
        }
    }

    /// Temperature of the air at the ground, K.
    pub fn ground_temperature(&self) -> f32 {
        self.at(0.0).theta * (self.pressure / P0).powf(KAPPA)
    }

    /// Dew point at the ground, K.
    pub fn ground_dew_point(&self) -> f32 {
        let vapor = self.at(0.0).vapor;
        let e = vapor * self.pressure / (EPSILON + vapor);
        let l = (e / 611.2).ln();
        273.15 + 243.5 * l / (17.67 - l)
    }

    /// Height at which air lifted from the ground turns to cloud: 125 m for each degree between
    /// temperature and dew point (Espy's rule with Lawrence's 2005 factor).
    pub fn cloud_base(&self) -> f32 {
        125.0 * (self.ground_temperature() - self.ground_dew_point()).max(0.0)
    }
}

/// How to build a [`Sky`].
#[derive(Clone, Debug)]
pub struct SkySetup {
    pub sounding: Sounding,
    /// Cells along x, up, and along z. Sideways they must be powers of two.
    pub cells: [usize; 3],
    /// Size of a cell sideways and upward, m.
    pub cell: [f32; 2],
    /// Heat from the ground, K m/s. Sea: 0.008. Land in the sun: up to about 0.2.
    pub heating: f32,
    /// Vapor from the ground, m/s. Sea: 5e-5. Land in the sun: up to about 1.5e-4.
    pub moistening: f32,
    /// Time in which the average air drifts back to the sounding, s; stands for all the weather
    /// outside the grid. Zero turns it off.
    pub renewal: f32,
    pub seed: u32,
}

/// A box of moving air. Cells are stored by x, then z, then height.
#[derive(Clone, Debug)]
pub struct Sky {
    cells: [usize; 3],
    cell: [f32; 2],
    /// Flow through the low side of each cell, relative to `drift`: x, up, z. One level more than
    /// there are cells, for the lid.
    pub(crate) flow: [Vec<f32>; 3],
    /// Liquid-water potential temperature, minus that of `base`, K.
    heat: Vec<f32>,
    /// Vapor and droplets together.
    water: Vec<f32>,
    rain: Vec<f32>,
    /// Droplets, worked out from the others.
    cloud: Vec<f32>,
    /// The sky at rest, by height.
    base: Vec<Base>,
    /// The grid moves along with this wind, which keeps steps long.
    pub drift: [f32; 2],
    /// How far the grid has moved, m.
    pub offset: [f32; 2],
    pub time: f64,
    /// Rain on the ground so far, by column, mm.
    pub puddles: Vec<f32>,
    pub heating: f32,
    pub moistening: f32,
    pub renewal: f32,
    /// Snow lying on the ground, by column, mm of water; ten times as deep when fresh.
    pub snow: Vec<f32>,
    /// Whether droplets may merge into rain.
    pub rains: bool,
    /// Whether falling water freezes where it is cold.
    pub freezes: bool,
    /// Share of the ground's heat and vapor that each column gets, by x, then z. Empty means all of
    /// it everywhere. Land beside water makes a sea breeze.
    pub warm_ground: Vec<f32>,
    /// Turning of the Earth, 1/s; see [`crate::sun::turning`]. Wind that strays from that of the
    /// sounding is bent to the right where this is positive. Zero turns it off.
    pub turning: f32,
    /// Drag of the ground on the lowest air: 0.001 over sea, 0.01 over woods and towns. Zero turns
    /// it off.
    pub drag: f32,
    /// Slow rise of all the air, m/s at mid-height, which cools it: a few cm/s in a low, negative in
    /// a high.
    pub lift: f32,
    /// Where [`Self::renewal`] leads, when the weather outside has changed.
    goals: Option<Vec<Goal>>,
    seed: u32,
    solver: Solver,
    /// Longest step taken, s.
    pub longest_step: f32,
}

/// Air that a level is drawn to: warmth beyond that of its [`Base`], vapor and wind.
#[derive(Clone, Copy, Debug)]
struct Goal {
    heat: f32,
    vapor: f32,
    wind: [f32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
struct Base {
    theta: f32,
    vapor: f32,
    density: f32,
    /// Density at the low side of the level.
    density_below: f32,
    pressure: f32,
    /// Temperature over potential temperature.
    exner: f32,
    wind: [f32; 2],
}

/// Everything about a [`Sky`] worth a glance.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkyReport {
    /// Share of the ground with cloud above it.
    pub cover: f32,
    /// Height of the lowest and highest cloud, m. Zero without clouds.
    pub base: f32,
    pub top: f32,
    /// Fastest rise and fall of air, m/s.
    pub updraft: f32,
    pub downdraft: f32,
    /// Most droplets anywhere, g/m^3.
    pub densest: f32,
    /// Heaviest rain or snow at the ground now, mm of water per hour.
    pub rain_rate: f32,
    /// Where the strongest updraft stands, and how fast it is, m/s; see [`crate::Lightning`].
    pub tower: Vec3,
    /// Height above which it is freezing, m.
    pub freezing: f32,
}

/// Weather at one place on the ground.
#[derive(Clone, Copy, Debug, Default)]
pub struct Surface {
    /// K.
    pub temperature: f32,
    /// Relative, 0..1.
    pub humidity: f32,
    /// mm of water per hour.
    pub rain: f32,
    pub snow: f32,
    /// Snow lying, mm of water.
    pub snow_cover: f32,
    /// Droplets in the lowest air, g/m^3.
    pub fog: f32,
}

impl Surface {
    /// Light lost per meter to fog and to what falls. Fog after Kunkel (1984); rain and snow are
    /// estimates.
    pub fn haze(&self) -> f32 {
        144.7e-3 * self.fog.powf(0.88) + 1.5e-4 * self.rain.powf(0.63) + 2.0e-3 * self.snow
    }

    /// How far one can see, m: where 2 percent of the contrast is left.
    pub fn visibility(&self) -> f32 {
        3.912 / (self.haze() + 6.5e-5)
    }
}

/// The wind of a [`Sky`] at one moment, for things that fly in it.
#[derive(Clone, Debug)]
pub struct AirMap {
    cells: [usize; 3],
    cell: [f32; 2],
    offset: [f32; 2],
    drift: [f32; 2],
    flow: [Vec<f32>; 3],
}

impl AirMap {
    /// The same wind everywhere.
    pub fn even(velocity: Vec3) -> Self {
        Self {
            cells: [1, 4, 1],
            cell: [100.0, 100.0],
            offset: [0.0; 2],
            drift: [velocity.x, velocity.z],
            flow: [vec![0.0; 5], vec![0.0, velocity.y, velocity.y, velocity.y, velocity.y], vec![0.0; 5]],
        }
    }

    /// Lowest height at which sideways wind is known, m.
    pub fn lowest(&self) -> f32 {
        0.5 * self.cell[1]
    }

    /// Air velocity at a point, m/s, rising and sinking included.
    pub fn at(&self, p: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.cells;
        let layer = nx * nz;
        // Each part of the flow sits on its own side of the cells.
        let part = |axis: usize, shift: Vec3, most: usize| {
            let q = Vec3::new((p.x - self.offset[0]) / self.cell[0], p.y / self.cell[1], (p.z - self.offset[1]) / self.cell[0]) - shift;
            let (x, z) = (q.x.floor(), q.z.floor());
            let y = q.y.clamp(0.0, most as f32 - 1.001);
            let j = y.floor();
            let wrap = |v: f32, n: usize| (v as i64).rem_euclid(n as i64) as usize;
            let row = |j: usize, k: f32| {
                let at = |i: f32| self.flow[axis][wrap(i, nx) + nx * wrap(k, nz) + layer * j];
                at(x) + (at(x + 1.0) - at(x)) * (q.x - x)
            };
            let flat = |j: usize| row(j, z) + (row(j, z + 1.0) - row(j, z)) * (q.z - z);
            let j0 = j as usize;
            flat(j0) + (flat(j0 + 1) - flat(j0)) * (y - j)
        };
        Vec3::new(
            part(0, Vec3::new(0.0, 0.5, 0.5), ny) + self.drift[0],
            part(1, Vec3::new(0.5, 0.0, 0.5), ny + 1),
            part(2, Vec3::new(0.5, 0.5, 0.0), ny) + self.drift[1],
        )
    }
}

/// Droplets thinner than this, kg/kg, are not called cloud.
const VISIBLE: f32 = 1e-5;

impl Sky {
    pub fn new(setup: &SkySetup) -> Self {
        let [nx, ny, nz] = setup.cells;
        assert!(nx.is_power_of_two() && nz.is_power_of_two() && ny >= 4, "bad sky grid {:?}", setup.cells);
        let count = nx * ny * nz;
        let [_, dy] = setup.cell;
        let sounding = &setup.sounding;

        // Air at rest: each level carries the weight of those above.
        let mut base = vec![Base::default(); ny + 1];
        let mut exner_below = (sounding.pressure / P0).powf(KAPPA);
        for (k, b) in base.iter_mut().enumerate() {
            let level = sounding.at((k as f32 + 0.5) * dy);
            // Air that starts out cloudy is warmer and holds less vapor.
            let guess = exner_below - 0.5 * G * dy / (CP * level.theta);
            let cloud = droplets(level.theta * guess, level.vapor, P0 * guess.powf(1.0 / KAPPA));
            let theta = level.theta + LATENT / (CP * guess) * cloud;
            let heavy = theta * (1.0 + 0.61 * (level.vapor - cloud) - cloud);
            let drop = G * dy / (CP * heavy);
            let density = |exner: f32| P0 * exner.powf(1.0 / KAPPA) / (R_DRY * heavy * exner);
            b.density_below = density(exner_below);
            b.exner = exner_below - 0.5 * drop;
            exner_below -= drop;
            b.density = density(b.exner);
            b.pressure = P0 * b.exner.powf(1.0 / KAPPA);
            b.vapor = level.vapor;
            b.theta = level.theta;
            b.wind = level.wind;
        }

        // Follow the wind where clouds are, weighted by mass over the lower half.
        let lower = &base[..(ny / 2).max(1)];
        let mass: f32 = lower.iter().map(|b| b.density).sum();
        let drift = [0, 1].map(|a| lower.iter().map(|b| b.density * b.wind[a]).sum::<f32>() / mass);

        let mut sky = Self {
            cells: setup.cells,
            cell: setup.cell,
            flow: std::array::from_fn(|_| vec![0.0; count + nx * nz]),
            heat: vec![0.0; count],
            water: vec![0.0; count],
            rain: vec![0.0; count],
            cloud: vec![0.0; count],
            solver: Solver::new(setup.cells, setup.cell),
            base,
            drift,
            offset: [0.0; 2],
            time: 0.0,
            puddles: vec![0.0; nx * nz],
            heating: setup.heating,
            moistening: setup.moistening,
            renewal: setup.renewal,
            snow: vec![0.0; nx * nz],
            rains: true,
            freezes: true,
            warm_ground: Vec::new(),
            turning: 0.0,
            drag: 0.0,
            lift: 0.0,
            goals: None,
            seed: setup.seed.max(1),
            longest_step: 12.0,
        };
        for k in 0..ny {
            let b = sky.base[k];
            for c in k * nx * nz..(k + 1) * nx * nz {
                sky.flow[0][c] = b.wind[0] - drift[0];
                sky.flow[2][c] = b.wind[1] - drift[1];
                sky.water[c] = b.vapor;
                // Unevenness that thermals can grow from.
                if (k as f32 + 0.5) * dy < 1600.0 && nz > 1 {
                    sky.heat[c] = 0.1 * (2.0 * sky.random() - 1.0);
                    sky.water[c] *= 1.0 + 0.0025 * (2.0 * sky.random() - 1.0);
                }
            }
        }
        sky.condense();
        sky
    }

    fn random(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32
    }

    /// Cells along x, up, and along z.
    pub fn cells(&self) -> [usize; 3] {
        self.cells
    }

    /// Size of the box, m. Sideways the sky repeats after this.
    pub fn extent(&self) -> Vec3 {
        let [nx, ny, nz] = self.cells;
        Vec3::new(nx as f32 * self.cell[0], ny as f32 * self.cell[1], nz as f32 * self.cell[0])
    }

    /// Droplets, kg per kg of air, by x, then z, then height.
    pub fn cloud(&self) -> &[f32] {
        &self.cloud
    }

    pub fn rain(&self) -> &[f32] {
        &self.rain
    }

    /// Density of the air by level, kg/m^3.
    pub fn density(&self, level: usize) -> f32 {
        self.base[level].density
    }

    /// Temperature of the undisturbed air by level, K.
    pub fn temperature(&self, level: usize) -> f32 {
        self.base[level].theta * self.base[level].exner
    }

    /// Air velocity at a place in the box, m/s, wind included.
    pub fn wind_at(&self, p: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.cells;
        let wrap = |v: f32, n: usize| (v / self.cell[0]).floor().rem_euclid(n as f32) as usize % n;
        let (i, k) = (wrap(p.x - self.offset[0], nx), wrap(p.z - self.offset[1], nz));
        let j = ((p.y / self.cell[1]).max(0.0) as usize).min(ny - 1);
        let c = i + nx * (k + nz * j);
        Vec3::new(self.flow[0][c] + self.drift[0], self.flow[1][c], self.flow[2][c] + self.drift[1])
    }

    /// Lets other air move in: within about `seconds` the average of each level becomes that of the
    /// sounding, while clouds and gusts live on. Real weather changes over hours.
    pub fn steer(&mut self, sounding: &Sounding, seconds: f32) {
        let goal = |(j, b): (usize, &Base)| {
            let level = sounding.at((j as f32 + 0.5) * self.cell[1]);
            Goal { heat: level.theta - b.theta, vapor: level.vapor, wind: level.wind }
        };
        self.goals = Some(self.base.iter().enumerate().map(goal).collect());
        self.renewal = seconds.max(1.0);
    }

    fn goal(&self, j: usize) -> Goal {
        let b = &self.base[j];
        self.goals.as_ref().map_or(Goal { heat: 0.0, vapor: b.vapor, wind: b.wind }, |g| g[j])
    }

    /// Sets [`Self::warm_ground`] from a function of the place in the box, m.
    pub fn shape_ground(&mut self, share: impl Fn(f32, f32) -> f32) {
        let [nx, _, nz] = self.cells;
        let at = |i: usize| (i as f32 + 0.5) * self.cell[0];
        self.warm_ground = (0..nx * nz).map(|c| share(at(c % nx), at(c / nx))).collect();
    }

    /// Temperature in a cell, K.
    fn warmth(&self, c: usize, j: usize) -> f32 {
        let b = &self.base[j];
        (b.theta + self.heat[c]) * b.exner + LATENT / CP * self.cloud[c]
    }

    /// Keeps the present wind, for things that fly.
    pub fn air_map(&self) -> AirMap {
        AirMap { cells: self.cells, cell: self.cell, offset: self.offset, drift: self.drift, flow: self.flow.clone() }
    }

    /// Weather on the ground at a place, m.
    pub fn surface(&self, x: f32, z: f32) -> Surface {
        let [nx, _, nz] = self.cells;
        let wrap = |v: f32, n: usize| (v / self.cell[0]).floor().rem_euclid(n as f32) as usize % n;
        self.surface_of(wrap(x - self.offset[0], nx) + nx * wrap(z - self.offset[1], nz))
    }

    /// [`Self::surface`] of a column, counted by x, then z.
    pub fn surface_of(&self, c: usize) -> Surface {
        let b = self.base[0];
        // From the middle of the lowest cell down to the ground, evenly mixed.
        let temperature = self.warmth(c, 0) + G / CP * 0.5 * self.cell[1];
        let vapor = self.water[c] - self.cloud[c];
        let share = if self.freezes { frozen(temperature) } else { 0.0 };
        let falls = self.rain[c] * b.density * self.sinking(self.rain[c], b.density, share) * 3600.0;
        Surface {
            temperature,
            humidity: (vapor / saturation(self.warmth(c, 0), b.pressure)).clamp(0.0, 1.0),
            rain: falls * (1.0 - share),
            snow: falls * share,
            snow_cover: self.snow[c],
            fog: self.cloud[c] * b.density * 1e3,
        }
    }

    /// Wind along the ground, by x and z, m/s, and the height it belongs to, m.
    pub fn ground_wind(&self) -> (Vec<[f32; 2]>, f32) {
        let layer = self.cells[0] * self.cells[2];
        let wind = (0..layer).map(|c| [self.flow[0][c] + self.drift[0], self.flow[2][c] + self.drift[1]]).collect();
        (wind, 0.5 * self.cell[1])
    }

    /// Warms (in K) and dampens (as a share of the vapor) a ball of air. Starts a cloud by hand.
    pub fn add_bubble(&mut self, center: Vec3, radius: Vec3, warmth: f32, damp: f32) {
        let [nx, ny, nz] = self.cells;
        let extent = self.extent();
        for j in 0..ny {
            for k in 0..nz {
                for i in 0..nx {
                    let p = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5)
                        * Vec3::new(self.cell[0], self.cell[1], self.cell[0]);
                    let mut away = p - center;
                    away.x -= extent.x * (away.x / extent.x).round();
                    away.z -= extent.z * (away.z / extent.z).round();
                    let far = (away / radius).length();
                    if far < 1.0 {
                        let share = (std::f32::consts::FRAC_PI_2 * far).cos().powi(2);
                        let c = i + nx * (k + nz * j);
                        self.heat[c] += warmth * share;
                        self.water[c] *= 1.0 + damp * share;
                    }
                }
            }
        }
        self.condense();
    }

    /// Kilograms of water over each square meter: vapor, droplets, rain, and what fell.
    pub fn total_water(&self) -> f64 {
        let layer = self.cells[0] * self.cells[2];
        let air: f64 = (0..self.cells[1])
            .map(|j| {
                let sum: f64 = (j * layer..(j + 1) * layer).map(|c| f64::from(self.water[c]) + f64::from(self.rain[c])).sum();
                sum * f64::from(self.base[j].density * self.cell[1])
            })
            .sum();
        (air + self.puddles.iter().map(|p| f64::from(*p)).sum::<f64>()) / layer as f64
    }

    pub fn report(&self) -> SkyReport {
        let [nx, ny, nz] = self.cells;
        let layer = nx * nz;
        let mut out = SkyReport::default();
        let mut covered = vec![false; layer];
        let mut tower = 0;
        out.freezing = ny as f32 * self.cell[1];
        for j in 0..ny {
            let low = j as f32 * self.cell[1];
            for (c, covered) in covered.iter_mut().enumerate() {
                let cloud = self.cloud[c + j * layer];
                if cloud > VISIBLE {
                    *covered = true;
                    if out.top == 0.0 {
                        out.base = low;
                    }
                    out.top = low + self.cell[1];
                    out.densest = out.densest.max(cloud * self.base[j].density * 1e3);
                }
                let up = self.flow[1][c + j * layer];
                if up > out.updraft {
                    tower = c;
                }
                out.updraft = out.updraft.max(up);
                out.downdraft = out.downdraft.min(up);
            }
        }
        out.cover = covered.iter().filter(|c| **c).count() as f32 / layer as f32;
        for c in 0..layer {
            let s = self.surface_of(c);
            out.rain_rate = out.rain_rate.max(s.rain + s.snow);
        }
        out.tower = Vec3::new(
            ((tower % nx) as f32 + 0.5) * self.cell[0] + self.offset[0],
            out.updraft,
            ((tower / nx) as f32 + 0.5) * self.cell[0] + self.offset[1],
        );
        for j in (0..ny).rev() {
            if self.temperature(j) < 273.15 {
                out.freezing = (j as f32 + 0.5) * self.cell[1];
            }
        }
        out
    }

    /// Longest step the present wind allows, s.
    fn safe_step(&self) -> f32 {
        let size = [self.cell[0], self.cell[1], self.cell[0]];
        let layer = self.cells[0] * self.cells[2];
        let mut fastest = 1e-3_f32;
        for c in 0..layer * self.cells[1] {
            let rate = (0..3).map(|a| self.flow[a][c].abs() / size[a]).sum::<f32>();
            fastest = fastest.max(rate);
        }
        (0.7 / fastest).min(self.longest_step)
    }

    /// Advances by `seconds`, in as many steps as it takes. Returns how many.
    pub fn advance(&mut self, seconds: f32) -> usize {
        let mut left = seconds;
        let mut steps = 0;
        while left > 1e-3 {
            let dt = self.safe_step().min(left);
            // Two equal steps rather than a long and a tiny one.
            let dt = if left > dt && left < 2.0 * dt { left / 2.0 } else { dt };
            self.step(dt);
            left -= dt;
            steps += 1;
        }
        steps
    }

    fn step(&mut self, dt: f32) {
        self.warm_ground(dt);
        // Two evaluations averaged (Heun's method in the form that keeps limits intact).
        let before = (self.flow.clone(), self.heat.clone(), self.water.clone(), self.rain.clone());
        for part in 0..2 {
            self.carry(dt);
            if part == 1 {
                let mean = |now: &mut Vec<f32>, old: &[f32]| now.iter_mut().zip(old).for_each(|(n, o)| *n = 0.5 * (*n + o));
                for (now, old) in self.flow.iter_mut().zip(&before.0) {
                    mean(now, old);
                }
                mean(&mut self.heat, &before.1);
                mean(&mut self.water, &before.2);
                mean(&mut self.rain, &before.3);
            }
            self.condense();
            self.solver.project(&mut self.flow, &self.base);
        }
        if self.rains {
            self.make_rain(dt);
        }
        self.melt(dt);
        self.outside(dt);
        self.renew(dt);
        self.time += f64::from(dt);
        for a in 0..2 {
            self.offset[a] += self.drift[a] * dt;
        }
    }

    /// Snow on the ground goes where the air is warm, and fog slowly settles as dew.
    fn melt(&mut self, dt: f32) {
        let b = self.base[0];
        let settled = 1.0 - (-FOG_SPEED * dt / self.cell[1]).exp();
        for c in 0..self.snow.len() {
            if self.rains && self.cloud[c] > 0.0 {
                let gone = self.cloud[c] * settled;
                self.cloud[c] -= gone;
                self.water[c] -= gone;
                self.heat[c] += LATENT / (CP * b.exner) * gone;
                self.puddles[c] += gone * b.density * self.cell[1];
            }
        }
        for c in 0..self.snow.len() {
            if self.snow[c] > 0.0 {
                let warm = (self.warmth(c, 0) - 273.15).max(0.0);
                self.snow[c] = (self.snow[c] - MELT * warm * dt / 86_400.0).max(0.0);
            }
        }
    }

    /// Drag of the ground, the turning of the Earth, and slow rise of the whole sky.
    fn outside(&mut self, dt: f32) {
        let layer = self.cells[0] * self.cells[2];
        if self.drag > 0.0 {
            for c in 0..layer {
                let v = [self.flow[0][c] + self.drift[0], self.flow[2][c] + self.drift[1]];
                let slow = 1.0 / (1.0 + dt * self.drag * v[0].hypot(v[1]) / self.cell[1]);
                self.flow[0][c] = v[0] * slow - self.drift[0];
                self.flow[2][c] = v[1] * slow - self.drift[1];
            }
        }
        if self.turning != 0.0 {
            // `x` is east and `z` south. Pressure balances the wind of the sounding.
            let (sin, cos) = (self.turning * dt).sin_cos();
            for j in 0..self.cells[1] {
                let goal = self.goal(j).wind;
                let wind = [goal[0] - self.drift[0], goal[1] - self.drift[1]];
                for c in j * layer..(j + 1) * layer {
                    let (u, v) = (self.flow[0][c] - wind[0], self.flow[2][c] - wind[1]);
                    self.flow[0][c] = wind[0] + u * cos - v * sin;
                    self.flow[2][c] = wind[1] + u * sin + v * cos;
                }
            }
        }
        if self.lift != 0.0 {
            let ny = self.cells[1];
            // Strongest near 5 km, none at the ground and above 10.
            let rise = |j: usize| self.lift * (std::f32::consts::PI * ((j as f32 + 0.5) * self.cell[1] / 10_000.0).min(1.0)).sin();
            let means: Vec<[f32; 2]> = (0..ny)
                .map(|j| {
                    let mean = |f: &[f32]| f[j * layer..(j + 1) * layer].iter().sum::<f32>() / layer as f32;
                    [self.base[j].theta + mean(&self.heat), mean(&self.water)]
                })
                .collect();
            for j in 0..ny {
                let (a, b) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                let step = dt * rise(j) / ((b - a) as f32 * self.cell[1]);
                let (cool, dry) = (step * (means[b][0] - means[a][0]), step * (means[b][1] - means[a][1]));
                for c in j * layer..(j + 1) * layer {
                    self.heat[c] -= cool;
                    self.water[c] = (self.water[c] - dry).max(0.0);
                }
            }
        }
    }

    /// Speed at which rain that is partly snow falls, m/s.
    fn sinking(&self, rain: f32, density: f32, share: f32) -> f32 {
        let ground = self.base[0].density_below;
        let snow = if rain > 0.0 { SNOW_SPEED * (ground / density).powf(0.4) } else { 0.0 };
        fall_speed(rain, density, ground) * (1.0 - share) + snow * share
    }

    /// Heat and vapor rising from the ground, a little uneven.
    fn warm_ground(&mut self, dt: f32) {
        if self.heating == 0.0 && self.moistening == 0.0 {
            return;
        }
        let share = dt / self.cell[1];
        for c in 0..self.cells[0] * self.cells[2] {
            let uneven = (0.6 + 0.8 * self.random()) * self.warm_ground.get(c).copied().unwrap_or(1.0);
            self.heat[c] += self.heating * share * uneven;
            self.water[c] = (self.water[c] + self.moistening * share * uneven).max(0.0);
        }
    }

    /// Splits water into vapor and droplets.
    fn condense(&mut self) {
        let layer = self.cells[0] * self.cells[2];
        let base = &self.base;
        let (heat, water) = (&self.heat, &self.water);
        in_layers(&mut self.cloud, layer, |j, cloud| {
            let b = base[j];
            for (c, out) in cloud.iter_mut().enumerate() {
                let cold = (b.theta + heat[c + j * layer]) * b.exner;
                *out = droplets(cold, water[c + j * layer], b.pressure);
            }
        });
    }

    /// Moves everything with the air, and lets light air rise.
    fn carry(&mut self, dt: f32) {
        let layer = self.cells[0] * self.cells[2];
        let ny = self.cells[1];
        let cells = self.cells;
        let nx = cells[0];
        let base = &self.base;
        let flow = &self.flow;
        let mut mass = flow[1].clone();
        in_layers(&mut mass, layer, |j, m| m.iter_mut().for_each(|m| *m *= base[j].density_below));
        let scalar = Carrier { x: &flow[0], mass: &mass, z: &flow[2] };
        let moved = |field: &[f32]| transport(cells, self.cell, field, &scalar, &|j| base[j].density, dt);
        let (heat, water, mut rain) = (moved(&self.heat), moved(&self.water), moved(&self.rain));
        rain.iter_mut().for_each(|r| *r = r.max(0.0));
        // The base sky warms with height; air that moves through it brings its own warmth along.
        let mut heat = heat;
        in_layers(&mut heat, layer, |j, heat| {
            let here = &self.base[j];
            let side = |j: usize| 0.5 * (self.base[j].theta + self.base[j - 1].theta);
            let low = if j > 0 { side(j) - here.theta } else { 0.0 };
            let high = if j + 1 < ny { side(j + 1) - here.theta } else { 0.0 };
            let scale = dt / (self.cell[1] * here.density);
            let below = if j > 0 { here.density_below } else { 0.0 };
            let above = if j + 1 < ny { self.base[j + 1].density_below } else { 0.0 };
            for (c, h) in heat.iter_mut().enumerate() {
                let c = c + j * layer;
                *h += scale * (flow[1][c] * below * low - flow[1][c + layer] * above * high);
            }
        });

        // The flow moves itself. It sits on cell sides, so the air that carries it is averaged from
        // the two cells it lies between.
        let mut next: [Vec<f32>; 3] = std::array::from_fn(|axis| {
            if axis == 2 && cells[2] == 1 {
                return flow[2].clone();
            }
            let between = |f: &[f32]| {
                let mut out = f.to_vec();
                in_layers(&mut out, layer, |j, out| {
                    let f = &f[j * layer..(j + 1) * layer];
                    match axis {
                        0 => {
                            for (out, f) in out.chunks_mut(nx).zip(f.chunks(nx)) {
                                out[0] = 0.5 * (f[0] + f[nx - 1]);
                                for (o, w) in out[1..].iter_mut().zip(f.windows(2)) {
                                    *o = 0.5 * (w[0] + w[1]);
                                }
                            }
                        }
                        _ => {
                            for (c, o) in out.iter_mut().enumerate() {
                                *o = 0.5 * (f[c] + f[(c + layer - nx) % layer]);
                            }
                        }
                    }
                });
                out
            };
            let lower = |f: &[f32], scale: &(dyn Fn(usize) -> f32 + Sync)| {
                let mut out = f.to_vec();
                in_layers(&mut out, layer, |j, out| {
                    if j > 0 {
                        let (a, b) = (&f[(j - 1) * layer..j * layer], &f[j * layer..(j + 1) * layer]);
                        let scale = 0.5 * scale(j);
                        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                            *o = scale * (a + b);
                        }
                    }
                });
                out
            };
            let (x, m, z) = if axis == 1 {
                (lower(&flow[0], &|_| 1.0), lower(&flow[1], &|j| base[j - 1].density), lower(&flow[2], &|_| 1.0))
            } else {
                (between(&flow[0]), between(&mass), between(&flow[2]))
            };
            let by = Carrier { x: &x, mass: &m, z: &z };
            let density = |j: usize| if axis == 1 { base[j].density_below } else { base[j].density };
            transport(cells, self.cell, &flow[axis], &by, &density, dt)
        });
        // Weight of vapor, droplets and rain, against that of the base sky.
        let lift = |c: usize, j: usize| {
            let b = self.base[j];
            let vapor = self.water[c] - self.cloud[c];
            let warm = self.heat[c] + LATENT / (CP * b.exner) * self.cloud[c];
            G * (warm / b.theta + 0.61 * (vapor - b.vapor) - self.cloud[c] - self.rain[c])
        };
        in_layers(&mut next[1], layer, |j, up| {
            if j == 0 || j >= ny {
                up.fill(0.0);
                return;
            }
            // Waves would bounce off the lid; the top fifth soaks them up.
            let high = (j as f32 / ny as f32 - 0.8).max(0.0) * 5.0;
            let calm = 1.0 / (1.0 + dt * 0.02 * high * high);
            for (c, w) in up.iter_mut().enumerate() {
                let c = c + j * layer;
                *w = (*w + dt * 0.5 * (lift(c, j) + lift(c - layer, j - 1))) * calm;
            }
        });
        self.flow = next;
        (self.heat, self.water, self.rain) = (heat, water, rain);
    }

    /// Kessler's scheme: droplets merge, rain sweeps up droplets, falls and evaporates.
    fn make_rain(&mut self, dt: f32) {
        let layer = self.cells[0] * self.cells[2];
        let busy = self.cloud.iter().any(|c| *c > 1e-4) || self.rain.iter().any(|r| *r > 1e-9);
        if !busy {
            return;
        }
        for j in 0..self.cells[1] {
            let b = self.base[j];
            let warming = LATENT / (CP * b.exner);
            for c in j * layer..(j + 1) * layer {
                let (cloud, rain) = (self.cloud[c], self.rain[c]);
                if cloud <= 0.0 && rain <= 0.0 {
                    continue;
                }
                let ice = if self.freezes { frozen(self.warmth(c, j)) } else { 0.0 };
                let freezing = FUSION / (CP * b.exner) * ice;
                if cloud > 0.0 {
                    // Snow grows out of far thinner cloud than rain (estimate).
                    let merging = 1e-3 * (cloud - 1e-3 + 9e-4 * ice).max(0.0);
                    let sweeping = 2.2 * rain.powf(0.875);
                    let left = (cloud - dt * merging) / (1.0 + dt * sweeping);
                    let made = (cloud - left).clamp(0.0, cloud);
                    self.cloud[c] -= made;
                    self.water[c] -= made;
                    self.rain[c] += made;
                    // The heat of these droplets now counts as warmth of the air itself.
                    self.heat[c] += (warming + freezing) * made;
                } else if rain > 0.0 {
                    let t = (b.theta + self.heat[c]) * b.exner;
                    let most = saturation(t, b.pressure);
                    let dry = (most - self.water[c]).max(0.0);
                    // Grams per cubic centimeter, as in the original.
                    let r = 1e-3 * b.density * rain;
                    let vent = (1.6 + 124.9 * r.powf(0.2046)) * r.powf(0.525);
                    let slow = 2.55e8 / (b.pressure * most) + 5.4e5;
                    let rate = vent / slow * dry / (1e-3 * b.density * most);
                    // Not more than saturates the air.
                    let enough = dry / (1.0 + warming * b.exner * most * LATENT / (R_VAPOR * t * t));
                    let gone = (dt * rate).min(enough).min(rain);
                    self.rain[c] -= gone;
                    self.water[c] += gone;
                    self.heat[c] -= (warming + freezing) * gone;
                }
            }
        }
        // Fall, in steps short enough not to skip a level.
        let shares: Vec<f32> = if self.freezes {
            (0..self.rain.len()).map(|c| if self.rain[c] > 0.0 || c + layer < self.rain.len() && self.rain[c + layer] > 0.0 { frozen(self.warmth(c, c / layer)) } else { 0.0 }).collect()
        } else {
            vec![0.0; self.rain.len()]
        };
        let fastest = (0..self.rain.len())
            .filter(|c| self.rain[*c] > 0.0)
            .map(|c| self.sinking(self.rain[c], self.base[c / layer].density, shares[c]))
            .fold(0.0, f32::max);
        let parts = (fastest * dt / (0.8 * self.cell[1])).ceil().max(1.0);
        let part = dt / parts;
        for _ in 0..parts as usize {
            // Mass that leaves each level through its floor, from the ground up.
            for j in 0..self.cells[1] {
                let b = self.base[j];
                let share = part / (b.density * self.cell[1]);
                for c in 0..layer {
                    let here = c + j * layer;
                    let r = self.rain[here];
                    if r <= 0.0 {
                        continue;
                    }
                    let gone = (r * self.sinking(r, b.density, shares[here]) * b.density * share).min(r);
                    self.rain[here] -= gone;
                    let mass = gone * b.density * self.cell[1];
                    if j == 0 {
                        self.puddles[c] += mass;
                        self.snow[c] += mass * shares[here];
                    } else {
                        let below = &self.base[j - 1];
                        let gain = mass / (below.density * self.cell[1]);
                        self.rain[here - layer] += gain;
                        // Melting cools the air, freezing warms it.
                        let melted = shares[here] - shares[here - layer];
                        self.heat[here - layer] -= FUSION / (CP * below.exner) * melted * gain;
                    }
                }
            }
        }
    }

    /// Draws the average of each level back to the sounding.
    fn renew(&mut self, dt: f32) {
        if self.renewal <= 0.0 {
            return;
        }
        let layer = self.cells[0] * self.cells[2];
        let share = dt / self.renewal.max(dt);
        for j in 0..self.cells[1] {
            let b = self.goal(j);
            let range = j * layer..(j + 1) * layer;
            let mean = |f: &[f32]| f[range.clone()].iter().sum::<f32>() / layer as f32;
            let winds = [b.wind[0] - self.drift[0], b.wind[1] - self.drift[1]];
            let changes = [
                (b.heat - mean(&self.heat)) * share,
                (b.vapor - mean(&self.water)) * share,
                (winds[0] - mean(&self.flow[0])) * share,
                (winds[1] - mean(&self.flow[2])) * share,
            ];
            let [_, _, flow_z] = &mut self.flow;
            for c in range.clone() {
                self.heat[c] += changes[0];
                self.water[c] = (self.water[c] + changes[1]).max(0.0);
                flow_z[c] += changes[3];
            }
            for c in range {
                self.flow[0][c] += changes[2];
            }
        }
    }
}

/// Speed at which rain falls, m/s; faster in thin air.
pub fn fall_speed(rain: f32, density: f32, ground_density: f32) -> f32 {
    if rain <= 0.0 {
        return 0.0;
    }
    36.34 * (1e-3 * density * rain).powf(0.1364) * (ground_density / density).sqrt()
}

/// Runs `work` on each level, sharing the levels between threads.
fn in_layers(data: &mut [f32], layer: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    let levels = data.len() / layer;
    let n = if data.len() > 60_000 { threads().min(levels) } else { 1 };
    if n < 2 {
        for (j, part) in data.chunks_mut(layer).enumerate() {
            work(j, part);
        }
        return;
    }
    let share = levels.div_ceil(n);
    let work = &work;
    std::thread::scope(|s| {
        for (t, part) in data.chunks_mut(layer * share).enumerate() {
            s.spawn(move || {
                for (j, part) in part.chunks_mut(layer).enumerate() {
                    work(t * share + j, part);
                }
            });
        }
    });
}

#[inline]
fn least(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Value at a cell side with the flow coming from `b`: third order, but never beyond its
/// neighbors, so nothing overshoots or turns negative (Koren 1993).
#[inline]
fn face(a: f32, b: f32, c: f32) -> f32 {
    let (up, down) = (b - a, c - b);
    // The limiter, written without a division that could be by zero.
    let s = 1.0_f32.copysign(down);
    let (u, d) = (up * s, down * s);
    b + 0.5 * s * least(2.0 * least(u, d), (2.0 * d + u) * (1.0 / 3.0)).max(0.0)
}

/// What crosses a side, given the flow and the four values around it.
#[inline]
fn upwind(flow: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    // Both ways are worked out so that the compiler can do several sides at once.
    -least(-flow, 0.0) * face(a, b, c) + least(flow, 0.0) * face(d, c, b)
}

/// Air through the low sides of a set of cells: speed along x and z, and mass upward.
struct Carrier<'a> {
    x: &'a [f32],
    mass: &'a [f32],
    z: &'a [f32],
}

/// Moves `field` for a time `dt`. `density` gives that of each level.
fn transport(
    cells: [usize; 3],
    cell: [f32; 2],
    field: &[f32],
    by: &Carrier,
    density: &(dyn Fn(usize) -> f32 + Sync),
    dt: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = cells;
    let layer = nx * nz;
    let (rx, ry) = (dt / cell[0], dt / cell[1]);
    let mut out = field.to_vec();
    in_layers(&mut out, layer, |j, out| {
        if j >= ny {
            return;
        }
        let here = j * layer;
        let mut line = vec![0.0; nx + 1];
        let mut wide = vec![0.0; nx + 3];
        for k in 0..nz {
            let row = here + k * nx;
            let (f, u) = (&field[row..row + nx], &by.x[row..row + nx]);
            // The row with its neighbors from the other side of the box.
            wide[0] = f[nx.wrapping_sub(2) & (nx - 1)];
            wide[1] = f[nx - 1];
            wide[2..nx + 2].copy_from_slice(f);
            wide[nx + 2] = f[0];
            let [a, b, c, d] = [0, 1, 2, 3].map(|o| &wide[o..][..nx]);
            let sides = &mut line[..nx];
            for i in 0..nx {
                sides[i] = rx * upwind(u[i], a[i], b[i], c[i], d[i]);
            }
            line[nx] = line[0];
            for (o, w) in out[k * nx..(k + 1) * nx].iter_mut().zip(line.windows(2)) {
                *o += w[0] - w[1];
            }
        }
        // Sides along z and upward are done a row at a time.
        let through = |rows: [usize; 4], flow: &[f32], scale: f32, line: &mut [f32]| {
            // Equal lengths let the compiler drop its checks.
            let [a, b, c, d] = rows.map(|r| &field[r..][..nx]);
            let (flow, line) = (&flow[..nx], &mut line[..nx]);
            for i in 0..nx {
                line[i] = scale * upwind(flow[i], a[i], b[i], c[i], d[i]);
            }
        };
        if nz > 1 {
            for k in 0..nz {
                let row = |o: usize| here + ((k + nz + o - 2) & (nz - 1)) * nx;
                through([row(0), row(1), row(2), row(3)], &by.z[row(2)..row(2) + nx], rx, &mut line);
                let last = ((k + nz - 1) & (nz - 1)) * nx;
                for (o, t) in out[k * nx..(k + 1) * nx].iter_mut().zip(&line) {
                    *o += t;
                }
                for (o, t) in out[last..last + nx].iter_mut().zip(&line) {
                    *o -= t;
                }
            }
        }
        for (side, sign) in [(j, 1.0), (j + 1, -1.0)] {
            let level = |o: usize| (side + o).saturating_sub(2).min(ny - 1) * layer;
            for k in 0..nz {
                let rows = [level(0), level(1), level(2), level(3)].map(|l| l + k * nx);
                let mass = &by.mass[side * layer + k * nx..][..nx];
                through(rows, mass, sign * ry / density(j), &mut line);
                for (o, t) in out[k * nx..(k + 1) * nx].iter_mut().zip(&line) {
                    *o += t;
                }
            }
        }
    });
    out
}

/// Finds the pressure that keeps air from piling up.
#[derive(Clone, Debug)]
struct Solver {
    cells: [usize; 3],
    cell: [f32; 2],
    /// Size of each wave's sideways second difference, by x and z.
    bend: [Vec<f32>; 2],
    turns: [Vec<[f32; 2]>; 2],
}

impl Solver {
    fn new(cells: [usize; 3], cell: [f32; 2]) -> Self {
        let bend = |n: usize| {
            (0..n)
                .map(|i| {
                    let s = (std::f32::consts::PI * i as f32 / n as f32).sin();
                    4.0 * s * s / (cell[0] * cell[0])
                })
                .collect()
        };
        let turns = |n: usize| {
            (0..n / 2)
                .map(|i| {
                    let a = -std::f64::consts::TAU * i as f64 / n as f64;
                    [a.cos() as f32, a.sin() as f32]
                })
                .collect()
        };
        Self {
            cells,
            cell,
            bend: [bend(cells[0]), bend(cells[2])],
            turns: [turns(cells[0]), turns(cells[2])],
        }
    }

    /// Fourier transform of one level along x and z. Unscaled.
    fn transform(&self, data: &mut [[f32; 2]], back: bool) {
        let [nx, _, nz] = self.cells;
        for row in data.chunks_mut(nx) {
            fft(row, &self.turns[0], back);
        }
        if nz > 1 {
            let mut column = vec![[0.0; 2]; nz];
            for i in 0..nx {
                for (k, c) in column.iter_mut().enumerate() {
                    *c = data[i + k * nx];
                }
                fft(&mut column, &self.turns[1], back);
                for (k, c) in column.iter().enumerate() {
                    data[i + k * nx] = *c;
                }
            }
        }
    }

    fn project(&self, flow: &mut [Vec<f32>; 3], base: &[Base]) {
        let [nx, ny, nz] = self.cells;
        let layer = nx * nz;
        let [dx, dy] = self.cell;
        let n = if layer * ny > 60_000 { threads().min(ny) } else { 1 };

        // How much air each cell gains. Two real levels travel as one complex level.
        let pairs = ny.div_ceil(2);
        let gain = |c: usize, j: usize| {
            let (i, k) = (c % nx, c / nx);
            let here = c + j * layer;
            let b = base[j].density;
            let x = flow[0][j * layer + k * nx + (i + 1) % nx] - flow[0][here];
            let z = flow[2][j * layer + ((k + 1) % nz) * nx + i] - flow[2][here];
            let top = if j + 1 < ny { flow[1][here + layer] * base[j + 1].density_below } else { 0.0 };
            let bottom = if j > 0 { flow[1][here] * base[j].density_below } else { 0.0 };
            b * (x + z) / dx + (top - bottom) / dy
        };
        let mut waves = vec![[0.0_f32; 2]; pairs * layer];
        let share = pairs.div_ceil(n);
        let each = |back: bool, waves: &mut Vec<[f32; 2]>, before: &(dyn Fn(usize, &mut [[f32; 2]]) + Sync)| {
            let one = |p: usize, part: &mut [[f32; 2]]| {
                before(p, part);
                self.transform(part, back);
            };
            if n < 2 {
                waves.chunks_mut(layer).enumerate().for_each(|(p, part)| one(p, part));
            } else {
                let one = &one;
                std::thread::scope(|s| {
                    for (t, part) in waves.chunks_mut(share * layer).enumerate() {
                        s.spawn(move || part.chunks_mut(layer).enumerate().for_each(|(p, part)| one(t * share + p, part)));
                    }
                });
            }
        };
        each(false, &mut waves, &|p, part| {
            for (c, v) in part.iter_mut().enumerate() {
                v[0] = gain(c, 2 * p);
                v[1] = if 2 * p + 1 < ny { gain(c, 2 * p + 1) } else { 0.0 };
            }
        });

        // Each wave has its own small problem up the column. The operator is real, so the two
        // levels in one complex number must be told apart first: F = A + iB with A and B those of
        // real data, whose value at the mirrored wave is the conjugate.
        let mut slope = vec![0.0_f32; ny];
        let mut right = vec![[0.0_f32; 2]; ny];
        for kz in 0..nz {
            for kx in 0..nx {
                let c = kx + nx * kz;
                let m = (nx - kx) % nx + nx * ((nz - kz) % nz);
                if m < c {
                    continue;
                }
                for p in 0..pairs {
                    let (f, g) = (waves[c + p * layer], waves[m + p * layer]);
                    right[2 * p] = [0.5 * (f[0] + g[0]), 0.5 * (f[1] - g[1])];
                    if 2 * p + 1 < ny {
                        right[2 * p + 1] = [0.5 * (f[1] + g[1]), 0.5 * (g[0] - f[0])];
                    }
                }
                let bend = self.bend[0][kx] + self.bend[1][kz];
                let r = 1.0 / (dy * dy);
                // Elimination from the ground up, then back down.
                let mut last = 0.0_f32;
                for j in 0..ny {
                    let below = if j > 0 { base[j].density_below * r } else { 0.0 };
                    let above = if j + 1 < ny { base[j + 1].density_below * r } else { 0.0 };
                    let mut middle = -(base[j].density * bend + below + above);
                    if c == 0 && j == 0 {
                        // The average pressure is free; pin it.
                        middle *= 2.0;
                    }
                    let pivot = 1.0 / (middle - below * last);
                    let prior = if j > 0 { right[j - 1] } else { [0.0; 2] };
                    for (part, prior) in right[j].iter_mut().zip(prior) {
                        *part = (*part - below * prior) * pivot;
                    }
                    last = above * pivot;
                    slope[j] = last;
                }
                for j in (0..ny - 1).rev() {
                    for part in 0..2 {
                        right[j][part] -= slope[j] * right[j + 1][part];
                    }
                }
                for p in 0..pairs {
                    let a = right[2 * p];
                    let b = if 2 * p + 1 < ny { right[2 * p + 1] } else { [0.0; 2] };
                    waves[c + p * layer] = [a[0] - b[1], a[1] + b[0]];
                    waves[m + p * layer] = [a[0] + b[1], b[0] - a[1]];
                }
            }
        }

        each(true, &mut waves, &|_, _| {});
        let scale = 1.0 / layer as f32;
        let pressure = |c: usize, j: usize| waves[c + (j / 2) * layer][j % 2] * scale;
        let [x, up, z] = flow;
        in_layers(x, layer, |j, x| {
            if j < ny {
                for (c, v) in x.iter_mut().enumerate() {
                    let left = c - c % nx + (c % nx + nx - 1) % nx;
                    *v -= (pressure(c, j) - pressure(left, j)) / dx;
                }
            }
        });
        in_layers(z, layer, |j, z| {
            if j < ny && nz > 1 {
                for (c, v) in z.iter_mut().enumerate() {
                    *v -= (pressure(c, j) - pressure((c + layer - nx) % layer, j)) / dx;
                }
            }
        });
        in_layers(up, layer, |j, up| {
            for (c, v) in up.iter_mut().enumerate() {
                *v = if j > 0 && j < ny { *v - (pressure(c, j) - pressure(c, j - 1)) / dy } else { 0.0 };
            }
        });
    }
}

/// In-place Fourier transform; the length is a power of two.
fn fft(data: &mut [[f32; 2]], turns: &[[f32; 2]], back: bool) {
    let n = data.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let stride = n / (2 * half);
        for block in data.chunks_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (i, (a, b)) in low.iter_mut().zip(high).enumerate() {
                let [c, s] = turns[i * stride];
                let s = if back { -s } else { s };
                let t = [b[0] * c - b[1] * s, b[0] * s + b[1] * c];
                *b = [a[0] - t[0], a[1] - t[1]];
                *a = [a[0] + t[0], a[1] + t[1]];
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(sounding: Sounding, cells: [usize; 3], cell: [f32; 2]) -> SkySetup {
        SkySetup { sounding, cells, cell, heating: 0.0, moistening: 0.0, renewal: 0.0, seed: 7 }
    }

    fn even_air(theta: f32, vapor: f32) -> Sounding {
        let level = |height| Level { height, theta, vapor, wind: [0.0; 2] };
        Sounding { pressure: 1e5, levels: vec![level(0.0), level(10_000.0)] }
    }

    /// Warm bubble of Bryan & Fritsch (2002) after 1000 s; returns the fastest rise and fall.
    fn bubble(sounding: Sounding, warmth: f32) -> (f32, f32) {
        let mut sky = Sky::new(&quiet(sounding, [256, 128, 1], [78.125; 2]));
        sky.rains = false;
        sky.add_bubble(Vec3::new(10_000.0, 2000.0, 0.0), Vec3::new(2000.0, 2000.0, 1e9), warmth, 0.0);
        sky.advance(1000.0);
        let r = sky.report();
        (r.updraft, r.downdraft)
    }

    #[test]
    fn a_dry_bubble_rises_as_in_the_benchmark() {
        let (up, down) = bubble(even_air(300.0, 0.0), 2.0);
        // Published: 14.54 and -8.58; on a grid like this one 13.94 and -8.30.
        assert!((up - 14.54).abs() < 1.0 && (down + 8.58).abs() < 1.0, "{up} {down}");
    }

    #[test]
    fn a_cloudy_bubble_rises_as_in_the_benchmark() {
        // Cloudy air of neutral balance with 20 g/kg of water and an equivalent potential
        // temperature of 320 K at the ground.
        let mut t = 280.0;
        while t * (LATENT * saturation(t, P0) / (CP * t)).exp() < 320.0 {
            t += 0.01;
        }
        let cold = t - LATENT / CP * (0.02 - saturation(t, P0));
        // Warm it until it is as light as the dry bubble: 2 K in 300.
        let p = P0 * 0.93_f32.powf(1.0 / KAPPA);
        let light = |theta: f32| {
            let cloud = droplets(theta * 0.93, 0.02, p);
            (theta + LATENT / (CP * 0.93) * cloud) * (1.0 + 0.61 * (0.02 - cloud) - cloud)
        };
        let mut warmth = 0.0;
        while light(cold + warmth) / light(cold) < 1.0 + 2.0 / 300.0 {
            warmth += 0.01;
        }
        let (up, down) = bubble(even_air(cold, 0.02), warmth);
        // Published: 15.71 and -9.93.
        assert!((up - 15.71).abs() < 2.0 && (down + 9.93).abs() < 2.0, "{up} {down}");
    }

    #[test]
    fn cloud_starts_at_the_lifting_level() {
        for grams in [8.0_f32, 12.0] {
            let mut air = even_air(300.0, grams * 1e-3);
            // A dry lid stops the bubble from going far above the level.
            air.levels[1] = Level { height: 4000.0, theta: 303.0, vapor: grams * 1e-3, wind: [0.0; 2] };
            let want = air.cloud_base();
            let mut sky = Sky::new(&quiet(air, [64, 80, 1], [50.0; 2]));
            sky.add_bubble(Vec3::new(1600.0, 400.0, 0.0), Vec3::new(500.0, 400.0, 1e9), 1.0, 0.0);
            let mut lowest = f32::INFINITY;
            for _ in 0..80 {
                sky.advance(20.0);
                let r = sky.report();
                if r.top > 0.0 {
                    lowest = r.base;
                    break;
                }
            }
            // The bubble is a little warmer than the ground air, so its cloud starts higher.
            assert!((lowest - want - 125.0).abs() < 160.0, "{lowest} vs {want}");
        }
    }

    #[test]
    fn trade_wind_clouds_match_the_field_campaign() {
        let mut sky = Sky::new(&SkySetup {
            sounding: Sounding::trade_wind(),
            cells: [32, 44, 32],
            cell: [120.0, 62.5],
            heating: 0.008,
            moistening: 5.2e-5,
            renewal: 7200.0,
            seed: 7,
        });
        sky.advance(2400.0);
        let (mut cover, mut base, mut top, mut up) = (0.0, 0.0, 0.0_f32, 0.0_f32);
        const LOOKS: usize = 10;
        for _ in 0..LOOKS {
            sky.advance(240.0);
            let r = sky.report();
            cover += r.cover / LOOKS as f32;
            base += r.base / LOOKS as f32;
            top = top.max(r.top);
            up = up.max(r.updraft);
        }
        // Ten models of the campaign: 8 to 17 percent cover, base near 500 m, tops near 1500 m.
        assert!((0.04..0.18).contains(&cover), "{cover}");
        assert!((480.0..700.0).contains(&base), "{base}");
        assert!((1200.0..2100.0).contains(&top) && (1.5..7.0).contains(&up), "{top} {up}");
    }

    #[test]
    fn a_storm_rains_and_stays_within_its_energy() {
        let sounding = Sounding::storm(14.0, 12.0);
        // Energy of a parcel lifted from the ground without mixing.
        let (mut energy, mut exner) = (0.0_f32, (sounding.pressure / P0).powf(KAPPA));
        let parcel = sounding.at(0.0);
        for i in 0..160 {
            let around = sounding.at(i as f32 * 100.0 + 50.0);
            exner -= G * 100.0 / (CP * around.theta);
            let cloud = droplets(parcel.theta * exner, parcel.vapor, P0 * exner.powf(1.0 / KAPPA));
            let warm = parcel.theta + LATENT / (CP * exner) * cloud - around.theta;
            energy += (G * warm / around.theta * 100.0).max(0.0);
        }
        let limit = (2.0 * energy).sqrt();

        let mut sky = Sky::new(&SkySetup {
            sounding,
            cells: [32, 40, 32],
            cell: [1000.0, 450.0],
            heating: 0.0,
            moistening: 0.0,
            renewal: 0.0,
            seed: 7,
        });
        sky.add_bubble(Vec3::new(16_000.0, 1400.0, 16_000.0), Vec3::new(8000.0, 1400.0, 8000.0), 2.0, 0.0);
        let before = sky.total_water();
        let (mut up, mut top) = (0.0_f32, 0.0_f32);
        for _ in 0..12 {
            sky.advance(300.0);
            let r = sky.report();
            (up, top) = (up.max(r.updraft), top.max(r.top));
        }
        assert!(up > 0.35 * limit && up < limit, "{up} vs {limit}");
        // It spreads out under the stratosphere, which starts at 12 km.
        assert!((9000.0..15_000.0).contains(&top), "{top}");
        assert!(sky.puddles.iter().any(|p| *p > 5.0));
        // Rain on the ground came out of the air.
        assert!((sky.total_water() / before - 1.0).abs() < 1e-4);
    }

    #[test]
    fn air_does_not_pile_up() {
        let mut sky = Sky::new(&quiet(Sounding::storm(12.0, 20.0), [16, 24, 32], [500.0, 400.0]));
        let mut n = 0.3_f32;
        for f in &mut sky.flow {
            for v in f.iter_mut() {
                n = (n * 7.13 + 0.31).fract();
                *v = 10.0 * (n - 0.5);
            }
        }
        sky.solver.project(&mut sky.flow, &sky.base);
        let layer = 16 * 32;
        for j in 0..24 {
            for c in 0..layer {
                let (i, k) = (c % 16, c / 16);
                let at = |i: usize, k: usize| i % 16 + 16 * (k % 32) + j * layer;
                let b = &sky.base;
                let x = sky.flow[0][at(i + 1, k)] - sky.flow[0][at(i, k)];
                let z = sky.flow[2][at(i, k + 1)] - sky.flow[2][at(i, k)];
                let up = sky.flow[1][at(i, k) + layer] * b[j + 1].density_below - sky.flow[1][at(i, k)] * b[j].density_below;
                let gain = b[j].density * (x + z) / 500.0 + up / 400.0;
                assert!(gain.abs() < 2e-5, "{gain}");
            }
        }
    }

    #[test]
    fn rain_falls_at_the_measured_speed() {
        // Kessler: about 5 m/s in light rain (1 g/m^3), faster when heavier or higher.
        let light = fall_speed(1e-3, 1.0, 1.2);
        assert!((4.5..7.0).contains(&light), "{light}");
        assert!(fall_speed(5e-3, 1.0, 1.2) > light && fall_speed(1e-3 / 0.5, 0.5, 1.2) > light);
    }
}
