//! Wood: strong along the grain, weak across it, thirsty, and it burns.
//!
//! A [`Wood`] is a kind of wood with its measured properties. A [`Timber`] is one piece of it: a
//! plank, beam, log or branch, known in layers from the surface inward. Each layer has its own
//! moisture, temperature and share of char, so a beam can be wet outside and dry inside, or charred
//! outside and sound inside. From the layers follow its weight, size, stiffness and strength now.
//!
//! - **Water.** In air, wood dries or dampens toward a moisture that humidity and warmth set. In water it
//!   soaks slowly, along the grain far faster than across. Up to about 30 % the water sits in the
//!   cell walls: wood swells, softens and weakens. Beyond that it fills the cells and only
//!   adds weight, until the piece sinks.
//! - **Fire.** Heat dries a layer at 100 C and turns it to gas and char around 300 C. Char keeps heat
//!   away from what lies below. The gas is what flames burn, see [`crate::fire`]; char glows away where air reaches it.
//!
//! Sources:
//! - Strength and stiffness, green and at 12 % moisture: Wood Handbook (US Forest Service), tables 5-3 and
//!   5-5; shrinking, moisture of air-dry wood, most water that fits and conductivity: its chapter on moisture. How
//!   strength changes with moisture in between is its formula, from memory.
//! - Share of strength left at 100 C and none at 300 C: Eurocode 5, part 1-2.
//! - Char has about 20 % of the density of wood; wood catches fire from a flame at 12 kW/m^2 or some 350 C; gas flow
//!   that flames need: review by Bartlett, Hadden & Bisby (2019).
//! - Apple, how fast each wood soaks, colors, and conductivity of char are estimates. With them spruce chars as fast as
//!   Mikkola measured, see the tests.
//!
//! Limits: a piece is the same all along its length; a board does not cup or split as it dries; rot is left out.

use crate::material::{Failure, Metal, MetalKind, ROOM_TEMPERATURE};
use crate::metal::{MetalFrame, Section};
use crate::rigid::{RigidBody, Shape};
use ab_math::{DQuat, DVec3};

/// Moisture at which the cell walls are full, kg of water for each kg of dry wood.
pub const WALLS_FULL: f64 = 0.30;
/// Density of the cell walls themselves, against water.
const WALL: f64 = 1.54;
const WATER: f64 = 1000.0;
/// Where wood has turned to char, K.
pub const CHAR_TEMPERATURE: f64 = 573.0;
const BOIL: f64 = 373.15;
/// Heat to boil water off, J/kg, with that which frees it from the walls.
const BOILING: f64 = 2.5e6;
/// Heat to turn wood into gas and char, J/kg (estimate).
const PYROLYSIS: f64 = 3.0e5;
/// Density of char against that of the dry wood.
pub const CHAR_LEFT: f64 = 0.20;
const STEFAN_BOLTZMANN: f64 = 5.67e-8;
/// Heat from burning char, J/kg.
pub(crate) const CHAR_HEAT: f64 = 3.2e7;

/// Stiffness and strengths, Pa.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    /// Along the grain.
    pub stiffness: f64,
    /// Stress at the outer face when a beam breaks.
    pub bending: f64,
    /// Crushing along and across the grain.
    pub crushing: f64,
    pub crushing_across: f64,
    /// Sliding along the grain.
    pub shear: f64,
    /// Pulling apart across the grain: how it splits.
    pub splitting: f64,
}

impl Strength {
    const fn new(gpa: f64, mpa: [f64; 5]) -> Self {
        Self { stiffness: gpa * 1e9, bending: mpa[0] * 1e6, crushing: mpa[1] * 1e6, crushing_across: mpa[2] * 1e6, shear: mpa[3] * 1e6, splitting: mpa[4] * 1e6 }
    }

    fn mix(self, o: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            stiffness: f(self.stiffness, o.stiffness),
            bending: f(self.bending, o.bending),
            crushing: f(self.crushing, o.crushing),
            crushing_across: f(self.crushing_across, o.crushing_across),
            shear: f(self.shear, o.shear),
            splitting: f(self.splitting, o.splitting),
        }
    }
}

/// A kind of wood.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wood {
    pub name: &'static str,
    /// Dry weight over the volume when green, against water.
    pub gravity: f64,
    /// Fresh from the tree, and at 12 % moisture.
    pub green: Strength,
    pub dry: Strength,
    /// Shrinking from green to bone dry, across the rings and along them, 0..1.
    pub shrink: [f64; 2],
    /// Moisture in the living tree.
    pub living: f64,
    /// How fast liquid water creeps in across and along the grain, m^2/s.
    pub soak: [f64; 2],
    /// Share of light thrown back.
    pub color: [f32; 3],
}

/// White oak. Its pores are plugged, so it hardly lets water in: barrels are made of it.
pub const OAK: Wood = Wood {
    name: "Oak",
    gravity: 0.60,
    green: Strength::new(8.6, [57.0, 24.5, 4.6, 8.6, 5.3]),
    dry: Strength::new(12.3, [105.0, 51.3, 7.4, 13.8, 5.5]),
    shrink: [0.056, 0.105],
    living: 0.70,
    soak: [4.0e-12, 3.0e-11],
    color: [0.42, 0.27, 0.13],
};
/// Paper birch.
pub const BIRCH: Wood = Wood {
    name: "Birch",
    gravity: 0.48,
    green: Strength::new(8.1, [44.0, 16.3, 1.9, 5.8, 2.6]),
    // Splitting is not in the tables; as when green.
    dry: Strength::new(11.0, [85.0, 39.2, 4.1, 8.3, 2.6]),
    shrink: [0.063, 0.086],
    living: 0.80,
    soak: [4.0e-11, 1.2e-9],
    color: [0.60, 0.44, 0.27],
};
/// Sitka spruce.
pub const SPRUCE: Wood = Wood {
    name: "Spruce",
    gravity: 0.37,
    green: Strength::new(8.5, [39.0, 18.4, 1.9, 5.2, 1.7]),
    dry: Strength::new(10.8, [70.0, 38.7, 4.0, 7.9, 2.6]),
    shrink: [0.043, 0.075],
    living: 0.90,
    soak: [2.0e-11, 4.0e-10],
    color: [0.66, 0.49, 0.29],
};
/// Red pine; its sapwood drinks fast.
pub const PINE: Wood = Wood {
    name: "Pine",
    gravity: 0.41,
    green: Strength::new(8.8, [40.0, 18.8, 1.8, 4.8, 2.1]),
    dry: Strength::new(11.2, [76.0, 41.9, 4.1, 8.4, 3.2]),
    shrink: [0.038, 0.072],
    living: 0.90,
    soak: [8.0e-11, 2.0e-9],
    color: [0.64, 0.42, 0.21],
};
/// Lightest of all.
pub const BALSA: Wood = Wood {
    name: "Balsa",
    gravity: 0.16,
    // Only the dry values are published; when green about six tenths, as in other woods.
    green: Strength::new(2.6, [13.0, 7.0, 0.5, 1.3, 0.6]),
    dry: Strength::new(3.4, [21.6, 14.9, 1.0, 2.1, 1.0]),
    shrink: [0.030, 0.076],
    living: 2.0,
    soak: [1.0e-10, 2.0e-9],
    color: [0.76, 0.64, 0.47],
};
/// Apple; all estimates from woods as dense.
pub const APPLE: Wood = Wood {
    name: "Apple",
    gravity: 0.61,
    green: Strength::new(7.2, [51.0, 21.0, 4.7, 8.8, 5.0]),
    dry: Strength::new(8.8, [88.0, 42.0, 9.0, 12.0, 6.0]),
    shrink: [0.056, 0.101],
    living: 0.80,
    soak: [1.0e-11, 2.0e-10],
    color: [0.45, 0.24, 0.12],
};

pub const WOODS: [Wood; 6] = [OAK, BIRCH, SPRUCE, PINE, BALSA, APPLE];

/// Moisture that wood settles at in air of a temperature, K, and relative humidity, 0..1.
pub fn settled_moisture(temperature: f64, humidity: f64) -> f64 {
    let t = (temperature - 273.15).clamp(-20.0, 95.0);
    let h = humidity.clamp(0.0, 0.99);
    let w = 349.0 + 1.29 * t + 0.0135 * t * t;
    let k = 0.805 + 0.000_736 * t - 0.000_002_73 * t * t;
    let k1 = 6.27 - 0.009_38 * t - 0.000_303 * t * t;
    let k2 = 1.91 + 0.0407 * t - 0.000_293 * t * t;
    let kh = k * h;
    18.0 / w * (kh / (1.0 - kh) + (k1 * kh + 2.0 * k1 * k2 * kh * kh) / (1.0 + k1 * kh + k1 * k2 * kh * kh))
}

/// Share of the strength that holds for a load of some seconds, against one of a few minutes as in tests
/// (the "Madison curve", from memory). After ten years about 0.6.
pub fn lasting(seconds: f64) -> f64 {
    (0.183 + 1.084 * seconds.max(1.0).powf(-0.046_35)).min(1.27)
}

impl Wood {
    /// Properties at a moisture, at room temperature.
    pub fn at(&self, moisture: f64) -> Strength {
        // Changes stop at 25 % (some woods a little higher or lower).
        let m = moisture.clamp(0.04, 0.25);
        self.dry.mix(self.green, |d, g| d * (d / g).powf((0.12 - m) / 0.13))
    }

    /// Volume against that when green: 1 above 30 % moisture, least when bone dry.
    pub fn volume(&self, moisture: f64) -> f64 {
        let dry = 1.0 - (moisture / WALLS_FULL).clamp(0.0, 1.0);
        (1.0 - self.shrink[0] * dry) * (1.0 - self.shrink[1] * dry)
    }

    /// Weight of a cubic meter at a moisture, kg.
    pub fn density(&self, moisture: f64) -> f64 {
        WATER * self.gravity * (1.0 + moisture) / self.volume(moisture)
    }

    /// Moisture when every pore is full.
    pub fn most_water(&self) -> f64 {
        (WALL - self.gravity) / (WALL * self.gravity)
    }

    /// Moisture above which it sinks in fresh water.
    pub fn sinks_at(&self) -> f64 {
        1.0 / self.gravity - 1.0
    }

    /// Heat flow across the grain, W/(m K).
    pub fn conductivity(&self, moisture: f64) -> f64 {
        self.gravity * (0.1941 + 0.4064 * moisture) + 0.018_64
    }

    /// How fast bound water moves across the grain at 20 C, m^2/s: slower in dense wood (estimate, within
    /// the 1e-11 to 1e-10 that is measured).
    fn seep(&self) -> f64 {
        2.0e-10 * (1.0 - self.gravity / WALL).powf(4.5)
    }

    /// Wood as the stuff of a body or [`MetalFrame`]. A frame made of it bends and snaps as a beam
    /// does. In plain crushing it holds too much, since beams are what it is meant for.
    pub fn stuff(&self, moisture: f64) -> Metal {
        let s = self.at(moisture);
        Metal {
            kind: MetalKind::Wood,
            name: self.name,
            density: self.density(moisture),
            stiffness: s.stiffness,
            // Wood is about 16 times softer in twisting than in bending, unlike anything even.
            poisson: 7.0,
            yield_stress: s.bending,
            hardening: (0.0, 1.0),
            rate: 0.0,
            softening: 1.0,
            specific_heat: 1240.0 + 4180.0 * moisture,
            conductivity: self.conductivity(moisture),
            expansion: 4.0e-6,
            melting: CHAR_TEMPERATURE,
            failure: Failure::Brittle { tension: s.bending, compression: s.bending },
            bounce: 0.4,
            color: self.color,
        }
    }

    /// A body of solid wood.
    pub fn body(&self, shape: Shape, moisture: f64, position: DVec3, rotation: DQuat) -> RigidBody {
        RigidBody::new(shape, self.stuff(moisture), position, rotation)
    }
}

/// What a piece of wood lies in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Around {
    /// Air, K, and its relative humidity, 0..1.
    pub temperature: f64,
    pub humidity: f64,
    /// Wind over the surface, m/s.
    pub wind: f64,
    /// Share of the surface under water, 0..1.
    pub under_water: f64,
    /// Water that falls on it, kg per m^2 and second; 1 mm of rain in an hour is 0.00028.
    pub rain: f64,
    /// Heat that shines or blows on the surface from fire, W/m^2.
    pub heat: f64,
    /// Share of the surface that air reaches for glowing, 0..1.
    pub air: f64,
}

impl Default for Around {
    fn default() -> Self {
        Self { temperature: ROOM_TEMPERATURE, humidity: 0.5, wind: 0.0, under_water: 0.0, rain: 0.0, heat: 0.0, air: 1.0 }
    }
}

/// One layer, from the surface inward.
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    /// How deep it begins, m, in the size of green wood.
    pub from: f64,
    /// kg of water for each kg of dry wood.
    pub moisture: f64,
    /// K.
    pub temperature: f64,
    /// Share that has turned to char, 0..1, and of that char what has burned to ash.
    pub char: f64,
    pub ash: f64,
}

/// What a piece gave off in the last step, for the whole piece.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fumes {
    /// Gas that can burn, kg/s, and steam, kg/s.
    pub gas: f64,
    pub steam: f64,
    /// Rain that boils off its surface, kg/s.
    pub rain: f64,
    /// Heat of glowing char, W.
    pub glow: f64,
}

/// A piece of wood.
#[derive(Clone, Debug)]
pub struct Timber {
    pub wood: Wood,
    /// Thickness, width and length along the grain when green, m.
    pub size: [f64; 3],
    /// A log or branch; thickness and width are its diameter.
    pub round: bool,
    pub layers: Vec<Layer>,
    pub fumes: Fumes,
}

impl Timber {
    /// A squared piece of even moisture. Sizes are what it measures at that moisture.
    pub fn plank(wood: Wood, thickness: f64, width: f64, length: f64, moisture: f64) -> Self {
        let grown = wood.volume(moisture).sqrt();
        Self::new(wood, [thickness.min(width) / grown, thickness.max(width) / grown, length], false, moisture)
    }

    pub fn log(wood: Wood, diameter: f64, length: f64, moisture: f64) -> Self {
        let d = diameter / wood.volume(moisture).sqrt();
        Self::new(wood, [d, d, length], true, moisture)
    }

    fn new(wood: Wood, size: [f64; 3], round: bool, moisture: f64) -> Self {
        // Thin layers outside, where things change fast; each a little thicker than the one before.
        const RATIO: f64 = 1.05;
        let deep = size[0] / 2.0;
        let count = ((deep / 0.0006 * (RATIO - 1.0)).ln_1p() / RATIO.ln()).round().clamp(4.0, 44.0) as usize;
        let ratio = if count < 8 { 1.0 } else { RATIO };
        let total: f64 = (0..count).map(|i| ratio.powi(i as i32)).sum();
        let mut from = 0.0;
        let layers = (0..count)
            .map(|i| {
                let l = Layer { from, moisture, temperature: ROOM_TEMPERATURE, char: 0.0, ash: 0.0 };
                from += deep / total * ratio.powi(i as i32);
                l
            })
            .collect();
        Self { wood, size, round, layers, fumes: Fumes::default() }
    }

    fn deep(&self) -> f64 {
        self.size[0] / 2.0
    }

    fn end_of(&self, i: usize) -> f64 {
        self.layers.get(i + 1).map_or(self.deep(), |l| l.from)
    }

    /// Cross-section inside a depth, m^2, and the way around it, m.
    fn inside(&self, depth: f64) -> (f64, f64) {
        let [a, b, _] = self.size.map(|s| (s - 2.0 * depth).max(0.0));
        if self.round {
            (std::f64::consts::FRAC_PI_4 * a * a, std::f64::consts::PI * a)
        } else {
            (a * b, 2.0 * (a + b))
        }
    }

    /// Green volume of a layer, m^3.
    fn part(&self, i: usize) -> f64 {
        (self.inside(self.layers[i].from).0 - self.inside(self.end_of(i)).0) * self.size[2]
    }

    /// Outer surface without the ends, m^2.
    pub fn surface(&self) -> f64 {
        self.inside(self.bare()).1 * self.size[2]
    }

    /// Depth to which the wood has burned away altogether, m.
    pub fn bare(&self) -> f64 {
        let mut at = 0.0;
        for (i, l) in self.layers.iter().enumerate() {
            at = l.from + (self.end_of(i) - l.from) * l.char * l.ash;
            if l.char * l.ash < 0.999 {
                break;
            }
        }
        at
    }

    /// Depth of wood that is gone or char, m.
    pub fn charred(&self) -> f64 {
        self.layers.iter().enumerate().map(|(i, l)| (self.end_of(i) - l.from) * l.char).sum()
    }

    /// Weight now, kg.
    pub fn mass(&self) -> f64 {
        let dry = WATER * self.wood.gravity;
        self.layers.iter().enumerate().map(|(i, l)| self.part(i) * dry * ((1.0 - l.char) * (1.0 + l.moisture) + l.char * CHAR_LEFT * (1.0 - l.ash))).sum()
    }

    /// Average moisture of the sound wood.
    pub fn moisture(&self) -> f64 {
        self.average(|l| l.moisture)
    }

    /// Average over the sound wood.
    fn average(&self, f: impl Fn(&Layer) -> f64) -> f64 {
        let (mut sum, mut all) = (0.0, 0.0);
        for (i, l) in self.layers.iter().enumerate() {
            let v = self.part(i) * (1.0 - l.char);
            sum += f(l) * v;
            all += v;
        }
        if all > 0.0 { sum / all } else { 0.0 }
    }

    /// Thickness, width and length now, swelled or shrunk, with burned wood gone, m.
    pub fn extent(&self) -> [f64; 3] {
        let grown = self.average(|l| self.wood.volume(l.moisture)).max(0.7).sqrt();
        let gone = 2.0 * self.bare();
        [((self.size[0] - gone) * grown).max(1e-4), ((self.size[1] - gone) * grown).max(1e-4), self.size[2]]
    }

    pub fn volume(&self) -> f64 {
        let [a, b, c] = self.extent();
        a * b * c * if self.round { std::f64::consts::FRAC_PI_4 } else { 1.0 }
    }

    pub fn density(&self) -> f64 {
        self.mass() / self.volume()
    }

    /// Temperature of the surface, K.
    pub fn skin(&self) -> f64 {
        self.layers[self.outermost()].temperature
    }

    /// Outermost layer that is not all ash.
    fn outermost(&self) -> usize {
        self.layers.iter().position(|l| l.char * l.ash < 0.999).unwrap_or(self.layers.len() - 1)
    }

    /// Whether nothing solid is left. The last few millimeters of char crumble.
    pub fn is_gone(&self) -> bool {
        let thin = self.size[0] - 2.0 * self.bare() < 0.004_f64.min(0.3 * self.size[0]);
        thin && self.layers.iter().all(|l| l.char > 0.95)
    }

    /// Share of strength and of stiffness left at a temperature: straight lines from 20 C over 100 C to 300 C.
    fn warm(t: f64) -> (f64, f64) {
        // Bending lies between pulling (0.65 at 100 C) and crushing (0.25).
        let line = |mid: f64| {
            if t < BOIL { 1.0 - (1.0 - mid) * ((t - ROOM_TEMPERATURE) / 80.0).max(0.0) } else { mid * ((CHAR_TEMPERATURE - t) / 200.0).clamp(0.0, 1.0) }
        };
        (line(0.45), line(0.45))
    }

    /// Stiffness against bending over its thickness, N m^2, and the moment at which it breaks, N m. Sound layers inside
    /// carry on when the outside has charred.
    pub fn bending(&self) -> (f64, f64) {
        let [a, b, _] = self.size;
        // Second moment of area inside a depth.
        let second = |d: f64| {
            let (a, b) = ((a - 2.0 * d).max(0.0), (b - 2.0 * d).max(0.0));
            if self.round { std::f64::consts::PI * a.powi(4) / 64.0 } else { b * a.powi(3) / 12.0 }
        };
        let (mut stiff, mut strong, mut edge) = (0.0, 0.0, 0.0_f64);
        for (i, l) in self.layers.iter().enumerate() {
            let share = second(l.from) - second(self.end_of(i));
            let s = self.wood.at(l.moisture);
            let (s_left, e_left) = Self::warm(l.temperature);
            let grown = self.wood.volume(l.moisture).powi(2);
            stiff += share * (1.0 - l.char) * s.stiffness * e_left * grown;
            strong += share * (1.0 - l.char) * s.bending * s_left * grown.powf(0.75);
            if edge == 0.0 && l.char < 0.5 {
                edge = a / 2.0 - l.from;
            }
        }
        (stiff, if edge > 0.0 { strong / edge } else { 0.0 })
    }

    /// Stuff and outline for a [`MetalFrame`] that bends and breaks as this piece does now.
    pub fn beam(&self) -> (Metal, Section) {
        let [a, b, _] = self.extent();
        let mut section = if self.round { Section::round(a / 2.0) } else { Section::rectangle(b, a) };
        let mut stuff = self.wood.stuff(self.moisture());
        let (stiff, strong) = self.bending();
        // The outline stays; the wood in it stands for the sound part.
        stuff.stiffness = (stiff / section.bend[0]).max(1.0);
        stuff.density = self.mass() / (self.size[2] * section.area);
        let stress = (strong * section.reach[0] / section.bend[0]).max(1.0);
        stuff.yield_stress = stress;
        stuff.failure = Failure::Brittle { tension: stress, compression: stress };
        section.share = 1.0;
        (stuff, section)
    }

    /// Passes the present weight, stiffness and strength on to a frame that is this piece alone.
    pub fn refresh_frame(&self, frame: &mut MetalFrame) {
        let (stuff, section) = self.beam();
        frame.reshape(stuff, section);
    }

    /// Shape for a rigid body: grain along `y`, thickness along `z` and width along `x`.
    pub fn shape(&self) -> Shape {
        let [a, b, c] = self.extent();
        if self.round {
            let r = a / 2.0;
            Shape::Capsule { half_length: (c / 2.0 - r).max(0.01 * r), radius: r }
        } else {
            Shape::Cuboid { half: DVec3::new(b, c, a) / 2.0 }
        }
    }

    pub fn body(&self, position: DVec3, rotation: DQuat) -> RigidBody {
        let shape = self.shape();
        let body = RigidBody::new(shape, self.wood.stuff(self.moisture()), position, rotation);
        let density = self.mass() / body.volume();
        body.with_density(density)
    }

    /// Passes the present weight and size on to the body of this piece.
    /// What has burned away altogether is put out of the way, deep below the ground.
    pub fn refresh(&self, body: &mut RigidBody) {
        if self.is_gone() {
            if !body.is_fixed() {
                *body = RigidBody::new(Shape::Sphere { radius: 0.01 }, body.metal, body.position - DVec3::Y * 1000.0, DQuat::IDENTITY).fixed();
            }
            return;
        }
        let change = (self.mass() / body.mass - 1.0).abs();
        let size = (self.volume() / body.volume() - 1.0).abs();
        if (change > 0.004 || size > 0.004) && !body.is_fixed() {
            let mut now = self.body(body.position, body.rotation);
            (now.velocity, now.spin) = (body.velocity, body.spin);
            if body.is_asleep() && size < 0.02 && change < 0.02 {
                return;
            }
            *body = now;
        }
    }

    /// Bending stress of a blow against the strength: above 1 the piece snaps in the middle. The blow stops
    /// it at `speed`, m/s, in the middle of its span while its ends go on. A beam that can take up the
    /// energy of its motion by bending holds.
    pub fn blow(&self, speed: f64) -> f64 {
        let (stiff, strong) = self.bending();
        if stiff <= 0.0 || strong <= 0.0 {
            return f64::INFINITY;
        }
        // Energy that a beam holds when its middle is at the limit: M^2 L / (6 EI).
        let holds = strong * strong * self.size[2] / (6.0 * stiff);
        // Bending of the whole piece takes up about half of the energy; the rest goes into dents and bounce.
        (0.5 * 0.5 * self.mass() * speed * speed / holds).sqrt()
    }

    /// Cuts it in two; `at` is the share of the length that the first part gets.
    pub fn split(&self, at: f64) -> [Self; 2] {
        [at, 1.0 - at].map(|s| Self { size: [self.size[0], self.size[1], self.size[2] * s], ..self.clone() })
    }

    /// Lets time pass, s. Steps of up to a second are good for fire, of hours for drying and soaking.
    pub fn step(&mut self, dt: f64, around: &Around) {
        self.fumes = Fumes::default();
        if self.is_gone() || dt <= 0.0 {
            return;
        }
        let calm = around.heat < 50.0 && self.layers.iter().all(|l| (l.temperature - around.temperature).abs() < 3.0);
        if calm {
            // Nothing burns: only warmth and water settle.
            for l in &mut self.layers {
                l.temperature = around.temperature;
            }
        } else {
            let parts = (dt / 0.5).ceil().max(1.0);
            for _ in 0..parts as usize {
                self.burn(dt / parts, around);
            }
        }
        self.drink(dt, around);
    }

    /// Water between layers and the outside.
    fn drink(&mut self, dt: f64, around: &Around) {
        let n = self.layers.len();
        let first = self.outermost();
        let most = self.wood.most_water();
        // Bound water moves faster in warm wood.
        let t = self.layers[first].temperature.clamp(253.0, 363.0);
        let seep = self.wood.seep() * (4300.0 * (1.0 / ROOM_TEMPERATURE - 1.0 / t)).exp();
        let [across, along] = self.wood.soak;
        let settled = settled_moisture(around.temperature, around.humidity);
        let raining = around.rain > 0.0;
        let wet = around.under_water.clamp(0.0, 1.0);
        // The ends let water through along the grain, which the layers feel all at once.
        let half = self.size[2] / 2.0;
        let ends = |d: f64| 2.47 * d / (half * half);

        for (outside, share, liquid) in [(most, wet, true), (if raining { most } else { settled }, 1.0 - wet, raining)] {
            if share <= 0.0 {
                continue;
            }
            // Implicit, so that long steps are safe.
            let old: Vec<f64> = self.layers.iter().map(|l| l.moisture).collect();
            let (mut low, mut mid, mut up, mut right) = (vec![0.0; n], vec![1.0; n], vec![0.0; n], old.clone());
            // Full walls pass water on only through the pores.
            let speed = |a: f64, b: f64| {
                if a.min(b) > WALLS_FULL { across } else if a.max(b) > WALLS_FULL { across.max(seep) } else { seep }
            };
            for i in first..n {
                let v = self.part(i) / self.size[2];
                let middle = |k: usize| (self.layers[k].from + self.end_of(k)) / 2.0;
                if i > first {
                    let d = speed(old[i], old[i - 1]);
                    let g = d * self.inside(self.layers[i].from).1 / (middle(i) - middle(i - 1)) * dt / v;
                    low[i] = -g;
                    mid[i] += g;
                } else {
                    // Air takes water up from the surface only so fast.
                    let d = speed(old[i], outside);
                    let film = if liquid { 0.0 } else { 0.3e-3 / (1.0 + around.wind) * d / 2.0e-10 };
                    let g = d * self.inside(self.layers[i].from).1 / (middle(i) - self.layers[i].from + film) * dt / v;
                    mid[i] += g;
                    right[i] += g * outside;
                }
                if i + 1 < n {
                    let d = speed(old[i], old[i + 1]);
                    let g = d * self.inside(self.layers[i + 1].from).1 / (middle(i + 1) - middle(i)) * dt / v;
                    up[i] = -g;
                    mid[i] += g;
                }
                let d = if liquid { along } else { 8.0 * seep };
                // Rain runs off the ends of most pieces.
                let g = ends(d) * dt * if raining && !(outside == most && wet > 0.0) { 0.2 } else { 1.0 };
                mid[i] += g;
                right[i] += g * outside;
            }
            let new = thomas(&low, &mut mid, &up, right);
            // Rain cannot bring more than what falls: on the upper half of the surface.
            let limit = if raining && share < 1.0 + 1e-9 && outside == most && wet < 1.0 {
                let brought = around.rain * 0.4 * self.inside(self.layers[first].from).1 * dt;
                let taken: f64 = (first..n).map(|i| (new[i] - old[i]).max(0.0) * self.part(i) / self.size[2] * WATER * self.wood.gravity).sum();
                if taken > 0.0 { (brought / taken).min(1.0) } else { 1.0 }
            } else {
                1.0
            };
            for i in first..n {
                let l = &mut self.layers[i];
                l.moisture = (l.moisture + (new[i] - old[i]) * share * limit).clamp(0.0, most);
            }
        }
    }

    /// Heat, drying, charring and glowing for a short step.
    fn burn(&mut self, dt: f64, around: &Around) {
        let n = self.layers.len();
        let first = self.outermost();
        let dry = WATER * self.wood.gravity;
        let conduct = |l: &Layer| {
            let wood = self.wood.conductivity(l.moisture);
            // Char itself is a good insulator, but heat shines through its cracks when it is hot.
            let coal = 0.075 + 0.23 * (l.temperature / 1000.0).powi(3);
            wood * (1.0 - l.char) + coal * l.char
        };
        let holds = |l: &Layer| {
            let wood = 103.1 + 3.867 * l.temperature.min(600.0);
            dry * ((1.0 - l.char) * (wood + 4180.0 * l.moisture) + l.char * CHAR_LEFT * (1.0 - l.ash).max(0.1) * 1300.0)
        };
        let skin = self.layers[first].temperature;
        let air = around.temperature;
        // Free convection, and wind over a piece this thick.
        let thick = self.size[0].max(0.004);
        let blown = 4.0 * around.wind.max(0.0).powf(0.6) / thick.powf(0.4);
        let loses = 5.3 / thick.powf(0.25) + blown;
        let shine = 0.9 * STEFAN_BOLTZMANN;
        let area = self.inside(self.layers[first].from).1;

        // Char glows as fast as air brings oxygen to it.
        let outer = self.layers[first];
        let mut glow = 0.0;
        if outer.char > 0.2 && skin > 700.0 {
            // 23 % of air is oxygen, and 12 g of carbon take 24 g of it (half burns to monoxide first).
            let brought = loses / 1005.0 * 0.23 * 0.5 * around.air * (1.0 - around.under_water);
            let rate = brought * ((skin - 700.0) / 150.0).clamp(0.0, 1.0);
            let there = self.part(first) / self.size[2] * dry * CHAR_LEFT * outer.char * (1.0 - outer.ash) / area;
            let burned = (rate * dt).min(there);
            glow = burned / dt;
            if there > 0.0 {
                self.layers[first].ash += (1.0 - outer.ash) * burned / there;
            }
        }
        // Most stays at the surface; some monoxide burns farther out.
        let from_glow = glow * CHAR_HEAT * 0.75;
        // Water on hot wood boils off and takes the heat with it.
        let boils = ((skin - BOIL) / 50.0).clamp(0.0, 1.0) * around.rain * 0.4;
        let doused = if skin > BOIL { boils * BOILING + around.under_water * 4.0e5 * ((skin - BOIL) / 50.0).min(1.0) } else { 0.0 };

        let old: Vec<f64> = self.layers.iter().map(|l| l.temperature).collect();
        let (mut low, mut mid, mut up, mut right) = (vec![0.0; n], vec![1.0; n], vec![0.0; n], old.clone());
        for i in first..n {
            let v = self.part(i) / self.size[2];
            let c = holds(&self.layers[i]) * v / dt;
            let half = |k: usize| (self.end_of(k) - self.layers[k].from) / 2.0;
            if i > first {
                let g = self.inside(self.layers[i].from).1 / (half(i) / conduct(&self.layers[i]) + half(i - 1) / conduct(&self.layers[i - 1])) / c;
                low[i] = -g;
                mid[i] += g;
            } else {
                // Heat shining away grows with the fourth power; take its slope at the present.
                let slope = 4.0 * shine * skin.powi(3) + loses;
                let net = around.heat + from_glow - doused - shine * (skin.powi(4) - air.powi(4)) - loses * (skin - air) + slope * skin;
                mid[i] += slope * area / c;
                right[i] += net * area / c;
            }
            if i + 1 < n {
                let g = self.inside(self.layers[i + 1].from).1 / (half(i) / conduct(&self.layers[i]) + half(i + 1) / conduct(&self.layers[i + 1])) / c;
                up[i] = -g;
                mid[i] += g;
            }
        }
        let new = thomas(&low, &mut mid, &up, right);
        let (mut gas, mut steam) = (0.0, 0.0);
        for i in first..n {
            let volume = self.part(i);
            let l = self.layers[i];
            let c = holds(&l);
            let mut t = new[i].clamp(200.0, 2000.0);
            let l = &mut self.layers[i];
            let sound = dry * (1.0 - l.char);
            if t > BOIL && l.moisture > 0.0 && sound > 0.0 {
                let off = (c * (t - BOIL) / (BOILING * sound)).min(l.moisture);
                l.moisture -= off;
                t -= off * sound * BOILING / c;
                steam += off * sound * volume;
            }
            // Wood falls apart within minutes at 300 C and within seconds at 400 C (125 kJ/mol).
            let pace = 0.004 * (15_000.0 * (1.0 / CHAR_TEMPERATURE - 1.0 / t)).exp();
            if t > 470.0 && l.char < 1.0 {
                let left = (1.0 - l.char) * (-pace * dt).exp();
                let due = if left < 0.004 { 1.0 } else { 1.0 - left };
                let more = due - l.char;
                let cooled = more * dry * PYROLYSIS / c;
                t -= cooled.min(0.5 * (t - 470.0));
                gas += more * dry * (1.0 - CHAR_LEFT) * volume;
                l.char = due;
            }
            l.temperature = t;
        }
        self.fumes.gas = gas / dt;
        self.fumes.steam = steam / dt;
        self.fumes.rain = boils * area * self.size[2];
        self.fumes.glow = glow * CHAR_HEAT * area * self.size[2];
    }
}

/// Solves equations in which each unknown is tied to its neighbors only.
fn thomas(low: &[f64], mid: &mut [f64], up: &[f64], mut right: Vec<f64>) -> Vec<f64> {
    let n = right.len();
    for i in 1..n {
        let w = low[i] / mid[i - 1];
        mid[i] -= w * up[i - 1];
        right[i] -= w * right[i - 1];
    }
    right[n - 1] /= mid[n - 1];
    for i in (0..n - 1).rev() {
        right[i] = (right[i] - up[i] * right[i + 1]) / mid[i];
    }
    right
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: f64 = 86_400.0;

    #[test]
    fn moisture_follows_the_handbook() {
        // Tables give 9.2 % at 21 C and half humidity, and 16.0 % at 80 %.
        let (m, damp) = (settled_moisture(294.26, 0.5), settled_moisture(294.26, 0.8));
        assert!((m - 0.092).abs() < 0.002 && (damp - 0.160).abs() < 0.004, "{m} {damp}");
        // Green values above 25 %, dry ones at 12 %, stronger still when drier.
        assert_eq!(OAK.at(0.12), OAK.dry);
        assert!((OAK.at(0.5).bending / 57.0e6 - 1.0).abs() < 1e-9 && OAK.at(0.06).bending > 105.0e6);
        // Air-dry oak weighs 0.7 to 0.77 t, balsa 0.14 to 0.2 t.
        assert!((700.0..790.0).contains(&OAK.density(0.12)) && (140.0..200.0).contains(&BALSA.density(0.12)));
        assert!((lasting(10.0 * 365.0 * DAY) - 0.62).abs() < 0.03);
    }

    #[test]
    fn beams_break_at_the_load_that_was_measured() {
        // The standard test: a bar two inches square on supports 28 inches apart, loaded in the middle.
        let (side, span) = (0.0508, 0.7112);
        for wood in [OAK, SPRUCE, BALSA] {
            for moisture in [0.12, 0.40] {
                let t = Timber::plank(wood, side, side, span, moisture);
                let s = wood.at(moisture);
                let load = 4.0 * s.bending * side.powi(3) / 6.0 / span;
                let run = |force: f64| {
                    let (stuff, section) = t.beam();
                    let mut f = MetalFrame::new(stuff);
                    let bar = f.add_bar(DVec3::Y, DVec3::new(span, 1.0, 0.0), 8, section, DVec3::Y);
                    // Turned over: held in the middle and lifted at both ends, which are free to slide.
                    f.clamp(bar[4]);
                    let mut sag = 0.0;
                    for k in 0..300 {
                        for end in [bar[0], bar[8]] {
                            f.nodes[end].force = DVec3::Y * force / 2.0 * (f64::from(k) / 200.0).min(1.0);
                        }
                        f.step(1.0 / 60.0, None);
                        sag = f.nodes[bar[0]].position.y - 1.0;
                    }
                    (f.elements.iter().any(|e| e.broken), sag)
                };
                let (held, broke) = (run(0.9 * load), run(1.12 * load));
                let sag = 0.9 * load * span.powi(3) / (48.0 * s.stiffness * side.powi(4) / 12.0);
                println!("{} at {:.0} %: breaks near {:.1} kN, sags {:.1} mm (book {:.1})", wood.name, moisture * 100.0, load / 1000.0, held.1 * 1000.0, sag * 1000.0);
                assert!(!held.0 && broke.0 && (held.1 / sag - 1.0).abs() < 0.08, "{held:?} {broke:?}");
            }
        }
    }

    #[test]
    fn wood_soaks_swells_and_sinks_in_the_right_order() {
        let water = Around { under_water: 1.0, ..Default::default() };
        let mut days = Vec::new();
        for wood in [PINE, SPRUCE, OAK] {
            let mut t = Timber::plank(wood, 0.05, 0.05, 0.10, 0.10);
            let (start, wide) = (t.density(), t.extent()[1]);
            let mut sank = 0;
            for d in 1..3000 {
                t.step(DAY, &water);
                if sank == 0 && t.density() > 1000.0 {
                    sank = d;
                }
            }
            println!("{}: {start:.0} to {:.0} kg/m3, sinks after {sank} days, {:.1} % wider", wood.name, t.density(), 100.0 * (t.extent()[1] / wide - 1.0));
            assert!(t.density() > 1000.0 && t.density() < 1300.0);
            assert!((1.03..1.08).contains(&(t.extent()[1] / wide)));
            days.push(sank);
        }
        // Pine blocks go under within weeks; oak starts heavy but drinks slowly.
        assert!((5..120).contains(&days[0]) && days[1] > days[0]);
    }

    #[test]
    fn boards_dry_in_months_and_get_stronger() {
        let mut t = Timber::plank(OAK, 0.025, 0.15, 2.0, 0.70);
        let green = t.bending().1;
        let mut dry = 0;
        for d in 1..800 {
            t.step(DAY, &Around { humidity: 0.65, wind: 1.0, ..Default::default() });
            if dry == 0 && t.moisture() < 0.20 {
                dry = d;
            }
        }
        println!("oak board below 20 % after {dry} days, {:.1} % in the end, {:.2} times as strong", t.moisture() * 100.0, t.bending().1 / green);
        // Rule of thumb: inch boards of oak dry in air for two months to a year.
        assert!((40..365).contains(&dry) && (0.105..0.14).contains(&t.moisture()) && t.bending().1 > 1.4 * green);
        // Rain wets the surface only.
        let mut wet = Timber::plank(SPRUCE, 0.1, 0.1, 1.0, 0.12);
        (0..6).for_each(|_| wet.step(3600.0, &Around { rain: 5.0 / 3600.0, humidity: 0.95, ..Default::default() }));
        println!("after six hours of rain: skin {:.2}, core {:.2}", wet.layers[0].moisture, wet.layers.last().unwrap().moisture);
        assert!(wet.layers[0].moisture > 0.5 && wet.layers.last().unwrap().moisture < 0.13);
    }

    /// Charring in mm per minute under a steady heat, W/m^2.
    fn chars(wood: Wood, moisture: f64, heat: f64) -> f64 {
        let mut t = Timber::plank(wood, 0.10, 0.10, 1.0, moisture);
        // Between the tenth and the thirtieth minute.
        let mut at = [0.0; 2];
        for s in 0..1800 {
            t.step(1.0, &Around { heat, air: 0.0, ..Default::default() });
            if s == 600 {
                at[0] = t.charred();
            }
        }
        at[1] = t.charred();
        (at[1] - at[0]) * 1000.0 / 20.0
    }

    #[test]
    fn wood_chars_as_fast_as_in_the_furnace() {
        // Heaters give 50 kW/m^2 in these tests, and the flame of the wood itself some 15 more.
        const FLAME: f64 = 15_000.0;
        let by_water: Vec<f64> = [0.0, 0.10, 0.20].map(|m| chars(SPRUCE, m, 50_000.0 + FLAME)).to_vec();
        let by_heat: Vec<f64> = [30.0, 50.0, 75.0].map(|q| chars(SPRUCE, 0.10, q * 1000.0 + FLAME)).to_vec();
        let by_wood: Vec<f64> = [SPRUCE, PINE, OAK].map(|w| chars(w, 0.12, 50_000.0 + FLAME)).to_vec();
        println!("by moisture {by_water:.2?}, by heat {by_heat:.2?}, by wood {by_wood:.2?} mm/min");
        // Mikkola: 1.07, 0.80 and 0.64 at 0, 10 and 20 %.
        for (m, book) in by_water.iter().zip([1.07, 0.80, 0.64]) {
            assert!((m / book - 1.0).abs() < 0.16, "{m} {book}");
        }
        assert!(by_heat[2] > 1.4 * by_heat[0]);
        // Oak chars at about two thirds of the speed of softwood.
        assert!((0.55..0.85).contains(&(by_wood[2] / by_wood[0])));
    }
}
