//! What sun, warmth and rain do to plants, day by day.
//!
//! Leaves make sugar as [`crate::leaf`] works out. Water comes from a store in the soil that rain
//! fills and the sun empties. What single trees do with their sugar is in [`crate::life`].
//!
//! Water use of grass follows Priestley & Taylor (1972) in short form. The answers to warmth, the
//! timing of leaves, and how matter is shared are estimates.

use crate::leaf::{day_of_leaves, Leaf};
use ab_physics::sun::toward_sun;

/// Weather of one day.
#[derive(Clone, Copy, Debug)]
pub struct Day {
    /// Average temperature, K.
    pub temperature: f32,
    /// Sunlight on level ground, MJ per square meter.
    pub sunlight: f32,
    /// mm.
    pub rain: f32,
    /// Hours between sunrise and sunset.
    pub length: f32,
    /// Sine of the height of the sun at noon.
    pub noon: f32,
}

impl Day {
    /// A usual day at a latitude, `day` counted from 1 January. `warmth` is the yearly average
    /// temperature in K, `swing` half the difference between summer and winter, `cover` the share
    /// of cloud and `rain` that of the day, mm.
    pub fn usual(latitude: f32, day: f32, warmth: f32, swing: f32, cover: f32, rain: f32) -> Self {
        let mut sunlight = 0.0;
        let mut length = 0.0;
        let mut noon = 0.0_f32;
        for quarter in 0..96 {
            let up = toward_sun(latitude, day, quarter as f32 * 0.25).y;
            noon = noon.max(up);
            if up > 0.0 {
                length += 0.25;
                sunlight += 1361.0 * up * 0.75_f32.powf(1.0 / up.max(0.05)) * 900.0 / 1e6;
            }
        }
        // The warmest day comes about four weeks after the longest.
        let turn = ((day - 200.0) / 365.25 * std::f32::consts::TAU).cos() * latitude.signum();
        Self { temperature: warmth + swing * turn, sunlight: sunlight * (1.0 - 0.7 * cover), rain, length, noon }
    }

    /// Share of the sunlight above the air that got through, 0..1.
    pub fn clearness(&self) -> f32 {
        let above = 1361.0 * self.noon * std::f32::consts::FRAC_2_PI * self.length * 3600.0 / 1e6;
        if above > 0.01 { (self.sunlight / above).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Lowest temperature of the night, K. Clear skies make cold nights (an estimate).
    pub fn coldest(&self) -> f32 {
        self.temperature - 1.5 - 6.0 * self.clearness()
    }
}

/// Days that differ from each other as real ones do: dry and wet spells, bright and dull days, warm
/// and cold weeks. The same seed gives the same weather.
#[derive(Clone, Copy, Debug)]
pub struct Seasons {
    pub latitude: f32,
    /// Average temperature of the year, K, and half the difference between summer and winter.
    pub warmth: f32,
    pub swing: f32,
    /// Share of days with rain, and what falls on one, mm.
    pub wet: f32,
    pub rain: f32,
    /// Where the chances stand; see [`Seasons::with_seed`].
    pub seed: u32,
    pub raining: bool,
    /// How much warmer than usual it is now, K.
    pub odd: f32,
}

impl Seasons {
    /// Low country by the North Sea: 9.6 C on average, 2.2 in January, 17 in July (Fu et al. 2012, for
    /// Belgium). Rain is about 800 mm a year.
    pub const BELGIUM: Self = Self { latitude: 51.2, warmth: 282.75, swing: 7.4, wet: 0.5, rain: 4.4, seed: 7, raining: false, odd: 0.0 };

    #[must_use]
    pub fn with_seed(self, seed: u32) -> Self {
        Self { seed: seed.wrapping_mul(2_654_435_761) ^ 0x5bd1_e995, ..self }
    }

    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1 << 24) as f32
    }

    /// The weather of a day of the year, counted from 1 January. Call it day after day.
    pub fn next(&mut self, day: f32) -> Day {
        // Rain follows rain more often than not.
        let chance = self.wet + if self.raining { 0.22 } else { -0.22 } * (1.0 - self.wet).min(self.wet) * 2.0;
        self.raining = self.random() < chance;
        let bell = self.random() + self.random() + self.random() - 1.5;
        self.odd = 0.8 * self.odd + 3.6 * bell;
        let u = self.random();
        let cover = if self.raining { 0.65 + 0.35 * u } else { 0.85 * u };
        let rain = if self.raining { self.rain * 2.0 * self.random() } else { 0.0 };
        let mut out = Day::usual(self.latitude, day, self.warmth, self.swing, cover, rain);
        out.temperature += self.odd;
        out
    }
}

/// Share of the bound carbon that stays in the plant as new matter; about half in most stands.
const KEPT: f32 = 0.5;
/// Carbon in dry matter.
const CARBON_SHARE: f32 = 0.45;
/// Extinction of light by grass leaves.
const EXTINCTION: f32 = 0.5;

/// How well plants of cool climates work at a temperature, 0..1.
pub fn warmth(temperature: f32) -> f32 {
    let c = temperature - 273.15;
    // Nothing below 4 C, best from 16 to 24, nothing above 36.
    if c < 16.0 { ((c - 4.0) / 12.0).clamp(0.0, 1.0) } else { ((36.0 - c) / 12.0).clamp(0.0, 1.0) }
}

/// Water that plants can reach.
#[derive(Clone, Copy, Debug)]
pub struct Soil {
    /// mm, now and at most.
    pub water: f32,
    pub room: f32,
}

impl Default for Soil {
    fn default() -> Self {
        Self { water: 110.0, room: 120.0 }
    }
}

impl Soil {
    /// How freely plants drink, 0..1: at will until half the water is gone.
    pub fn ease(&self) -> f32 {
        (self.water / self.room / 0.5).clamp(0.0, 1.0)
    }

    /// A day below leaves of an area per ground area that use `drunk` mm.
    pub fn pass_below(&mut self, day: &Day, leaves: f32, drunk: f32) {
        // A quarter of the rain on a full crown dries off the leaves; the ground dries where the sun
        // gets to it. Both are estimates.
        let shade = (-EXTINCTION * leaves).exp();
        let bare = 0.13 * day.sunlight * shade * self.ease();
        self.water = (self.water + day.rain * (0.75 + 0.25 * shade) - bare - drunk).clamp(0.0, self.room);
    }

    /// Rain comes in and leaves of an area per ground area draw water out.
    pub fn pass(&mut self, day: &Day, leaves: f32) {
        // Heat that sunlight brings, less what the ground sends back, evaporates water.
        let net = (0.62 * day.sunlight - 1.5).max(0.0);
        let t = day.temperature - 273.15;
        let share = (0.40 + 0.013 * t).clamp(0.2, 0.8);
        let most = 1.26 * share * net / 2.45;
        let covered = 1.0 - (-EXTINCTION * leaves).exp();
        self.water = (self.water + day.rain - most * (0.15 + 0.85 * covered) * self.ease()).clamp(0.0, self.room);
    }
}

/// A stand of grass.
#[derive(Clone, Copy, Debug)]
pub struct Sward {
    pub soil: Soil,
    /// Living leaves, g of dry matter per square meter.
    pub green: f32,
    /// Dead leaves still standing.
    pub straw: f32,
    /// Grown since the start, g per square meter.
    pub grown: f32,
    /// Sugar in stubble and roots, g per square meter, from which cut or dried grass starts again.
    pub store: f32,
}

/// Leaf area that a gram of grass makes, m^2.
const LEAF_PER_GRAM: f32 = 0.022;
/// Most sugar in store, g per square meter; an estimate.
const FULL: f32 = 90.0;

impl Default for Sward {
    fn default() -> Self {
        Self { soil: Soil::default(), green: 90.0, straw: 10.0, grown: 0.0, store: FULL }
    }
}

impl Sward {
    /// Leaf area over ground area.
    pub fn leaves(&self) -> f32 {
        self.green * LEAF_PER_GRAM
    }

    /// Height of the stand, m.
    pub fn height(&self) -> f32 {
        // About 1 cm for each 10 g, less in tall grass, where stems weigh more.
        let g = self.green + 0.6 * self.straw;
        (0.02 + 0.0013 * g / (1.0 + g / 700.0)).max(0.02)
    }

    /// Share that is green, 0..1.
    pub fn greenness(&self) -> f32 {
        self.green / (self.green + self.straw).max(1e-3)
    }

    /// Lets a day pass. Returns what grew, g per square meter.
    pub fn pass(&mut self, day: &Day) -> f32 {
        let leaves = self.leaves();
        self.soil.pass(day, leaves);
        let ease = self.soil.ease();
        let made = day_of_leaves(&Leaf::GRASS, leaves, day, ease, 0.8).gross * KEPT / CARBON_SHARE;
        // Two fifths go into roots, and some into the store until it is full.
        let saved = (0.25 * made).min(FULL - self.store).max(0.0);
        // Where few leaves are left, the store pays for new ones.
        let spent = self.store * 0.07 * warmth(day.temperature) * ease * (-1.2 * leaves).exp();
        self.store += saved - spent;
        let grown = 0.6 * (made - saved) + spent;
        // Leaves live about six weeks in summer and longer in the cold; drought ages them.
        let pace = 1.0 / 45.0 * (0.25 + 0.75 * warmth(day.temperature)) * (1.0 + 4.0 * (1.0 - ease).powi(2));
        let died = self.green * pace;
        self.green = (self.green + grown - died).max(0.5);
        // Worms and mold clear dead leaves away.
        self.straw = (self.straw + died) * (1.0 - 0.035 * (0.3 + 0.7 * ease));
        self.grown += grown;
        grown
    }

    /// Cuts everything above a height. Returns the hay, g per square meter.
    pub fn mow(&mut self, height: f32) -> f32 {
        let share = (height / self.height()).min(1.0);
        let before = self.green + self.straw;
        self.green *= share;
        self.straw *= share;
        before - self.green - self.straw
    }
}

/// The leaves of trees that drop them.
#[derive(Clone, Copy, Debug)]
pub struct TreeSeason {
    /// Warmth added up since midwinter, K days above 5 C.
    pub sum: f32,
    /// How far leaves have opened, and how many still hang, 0..1.
    pub open: f32,
    pub hanging: f32,
    /// From green to autumn colors, 0..1.
    pub color: f32,
}

impl Default for TreeSeason {
    fn default() -> Self {
        Self { sum: 0.0, open: 0.0, hanging: 1.0, color: 0.0 }
    }
}

impl TreeSeason {
    /// Leaves on the tree, 0..1.
    pub fn leaves(&self) -> f32 {
        self.open * self.hanging
    }

    /// Lets a day pass; `wind` is its strongest, m/s, and `rising` whether days get longer.
    pub fn pass(&mut self, day: &Day, wind: f32, rising: bool) {
        let c = day.temperature - 273.15;
        if rising && day.length < 12.0 {
            // The old year is over.
            *self = Self { sum: self.sum * f32::from(u8::from(self.hanging > 0.99)), ..Self::default() };
        }
        self.sum += (c - 5.0).max(0.0);
        if rising || self.open > 0.0 {
            // Buds open after about 150 degree days and leaves are full two or three weeks later.
            self.open = self.open.max(((self.sum - 150.0) / 170.0).clamp(0.0, 1.0));
        }
        self.turn(day, wind, rising, 12.3);
    }

    /// Short days and cool nights turn the leaves, from a length of day on, in hours.
    pub(crate) fn turn(&mut self, day: &Day, wind: f32, rising: bool, from: f32) {
        let c = day.temperature - 273.15;
        if !rising && day.length < from {
            let pace = 0.018 + 0.004 * (14.0 - c).clamp(0.0, 10.0);
            self.color = (self.color + pace).min(1.0);
            let loose = ((self.color - 0.55) / 0.45).max(0.0);
            let fall = loose * (0.05 + 0.012 * wind);
            self.hanging *= 1.0 - fall.min(0.6);
            if self.hanging < 0.01 {
                self.hanging = 0.0;
            }
        }
    }
}

/// How good a year is for trees, 0..1, for [`crate::Tree::grow`]: the sugar that a full crown would make
/// of these days, against a fine year in the middle latitudes.
pub fn year_of_growth(days: impl IntoIterator<Item = Day>) -> f32 {
    let mut soil = Soil { water: 200.0, room: 220.0 };
    let mut sum = 0.0;
    for day in days {
        // Leaves are out while it is warm.
        let leaves = if day.temperature > 281.0 { 4.0 } else { 0.0 };
        let made = day_of_leaves(&Leaf::BROAD, leaves, &day, soil.ease(), 0.8);
        soil.pass_below(&day, leaves, made.water);
        sum += made.gross;
    }
    (sum / GOOD_YEAR).clamp(0.0, 1.0)
}

/// Carbon that a full crown binds in a fine year, g per square meter of ground.
const GOOD_YEAR: f32 = 2000.0;

#[cfg(test)]
mod tests {
    use super::*;

    /// A year at 52 degrees north with rain every third day.
    fn year(rain: f32, warmth: f32) -> Vec<Day> {
        (0..365).map(|d| Day::usual(52.0, d as f32, warmth, 5.5, 0.55, if d % 3 == 0 { rain } else { 0.0 })).collect()
    }

    #[test]
    fn grass_yields_what_farms_measure() {
        // Ireland: wet, mild, cloudy. Farms there grow 13.1 t per hectare on average.
        let mut s = Sward { green: 60.0, ..Default::default() };
        let mut peak = 0.0_f32;
        for (i, day) in year(8.0, 283.0).iter().enumerate() {
            peak = peak.max(s.pass(day) * 10.0);
            // Grazed about every four weeks.
            if i > 80 && i % 28 == 0 {
                s.mow(0.05);
            }
        }
        let tonnes = s.grown / 100.0;
        println!("{tonnes:.1} t/ha, best day {peak:.0} kg/ha");
        assert!((9.0..17.0).contains(&tonnes), "{tonnes}");
        assert!((60.0..180.0).contains(&peak), "{peak}");
    }

    #[test]
    fn drought_turns_grass_to_straw_and_rain_brings_it_back() {
        let mut s = Sward::default();
        let day = |rain| Day { temperature: 298.0, sunlight: 25.0, rain, length: 15.0, noon: 0.85 };
        (0..30).for_each(|_| { s.pass(&day(5.0)); });
        let lush = (s.greenness(), s.height());
        (0..80).for_each(|_| { s.pass(&day(0.0)); });
        let dry = s.greenness();
        (0..70).for_each(|_| { s.pass(&day(6.0)); });
        println!("{lush:?} {dry} {}", s.greenness());
        assert!(lush.0 > 0.7 && dry < 0.45 && s.greenness() > 0.65);
        let before = s.height();
        assert!(s.mow(0.05) > 0.0 && s.height() < before);
        // Cut to the ground every few days, grass uses up its store.
        let full = s.store;
        for _ in 0..12 {
            s.mow(0.022);
            (0..5).for_each(|_| { s.pass(&day(6.0)); });
        }
        assert!(s.store < 0.5 * full, "{} {full}", s.store);
    }

    #[test]
    fn trees_leaf_in_spring_and_shed_in_autumn() {
        let mut t = TreeSeason::default();
        let (mut open, mut half, mut bare) = (0, 0, 0);
        for (i, day) in year(6.0, 283.0).iter().enumerate() {
            let rising = !(172..355).contains(&i);
            t.pass(day, 8.0, rising);
            if open == 0 && t.leaves() > 0.5 {
                open = i;
            }
            if half == 0 && t.color > 0.5 {
                half = i;
            }
            if half > 0 && bare == 0 && t.leaves() < 0.1 {
                bare = i;
            }
        }
        println!("leaves on day {open}, color on {half}, bare on {bare}");
        // April or May; October; November.
        assert!((95..145).contains(&open) && (268..310).contains(&half) && (290..345).contains(&bare), "{open} {half} {bare}");
    }

    #[test]
    fn dry_and_cold_years_are_poor() {
        let good = year_of_growth(year(8.0, 283.0));
        let dry = year_of_growth(year(1.5, 283.0));
        let cold = year_of_growth(year(8.0, 276.0));
        println!("{good} {dry} {cold}");
        assert!(good > 0.6 && dry < 0.8 * good && cold < 0.6 * good);
    }
}
