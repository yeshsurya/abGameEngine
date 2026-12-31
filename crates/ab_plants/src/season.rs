//! What sun, warmth and rain do to plants, day by day.
//!
//! Leaves catch light by Beer's law and turn it into plant matter at a fixed rate for each unit of
//! light, slowed by cold and by drought. Water comes from a store in the soil that rain fills and
//! the sun empties.
//!
//! Sources: about 3 g of dry matter for each MJ of light that plants can use, and an extinction of
//! 0.4 to 0.5, are measured in cereals and grasses (Fukai et al. 1976; barley trials at
//! Hermitage). Water use follows Priestley & Taylor (1972) in short form. The answers to warmth, the
//! timing of leaves, and how matter is shared are estimates.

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
}

impl Day {
    /// A usual day at a latitude, `day` counted from 1 January. `warmth` is the yearly average
    /// temperature in K, `swing` half the difference between summer and winter, `cover` the share
    /// of cloud and `rain` that of the day, mm.
    pub fn usual(latitude: f32, day: f32, warmth: f32, swing: f32, cover: f32, rain: f32) -> Self {
        let mut sunlight = 0.0;
        let mut length = 0.0;
        for quarter in 0..96 {
            let up = toward_sun(latitude, day, quarter as f32 * 0.25).y;
            if up > 0.0 {
                length += 0.25;
                sunlight += 1361.0 * up * 0.75_f32.powf(1.0 / up.max(0.05)) * 900.0 / 1e6;
            }
        }
        // The warmest day comes about four weeks after the longest.
        let turn = ((day - 200.0) / 365.25 * std::f32::consts::TAU).cos() * latitude.signum();
        Self { temperature: warmth + swing * turn, sunlight: sunlight * (1.0 - 0.7 * cover), rain, length }
    }
}

/// Dry matter made from light that plants can use, breathing taken off, g per MJ.
const EFFICIENCY: f32 = 3.0;
/// Share of sunlight that plants can use.
const USABLE: f32 = 0.48;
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
}

/// Leaf area that a gram of grass makes, m^2.
const LEAF_PER_GRAM: f32 = 0.022;

impl Default for Sward {
    fn default() -> Self {
        Self { soil: Soil::default(), green: 90.0, straw: 10.0, grown: 0.0 }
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
        let caught = USABLE * day.sunlight * (1.0 - (-EXTINCTION * leaves).exp());
        // A fifth goes into roots.
        let grown = 0.8 * EFFICIENCY * caught * warmth(day.temperature) * ease;
        // Leaves live about six weeks in summer and longer in the cold; drought ages them.
        let pace = 1.0 / 45.0 * (0.25 + 0.75 * warmth(day.temperature)) * (1.0 + 4.0 * (1.0 - ease).powi(2));
        let died = self.green * pace;
        // A few leaves are always left to start again.
        self.green = (self.green + grown - died).max(12.0);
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
        // Short days and cool nights turn the leaves.
        if !rising && day.length < 12.3 {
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

/// How good a year is for trees, 0..1, for [`crate::Tree::grow`]: light, warmth and water of each day,
/// against a fine year in the middle latitudes.
pub fn year_of_growth(days: impl IntoIterator<Item = Day>) -> f32 {
    let mut soil = Soil { water: 200.0, room: 220.0 };
    let mut sum = 0.0;
    for day in days {
        soil.pass(&day, 4.0);
        sum += day.sunlight * warmth(day.temperature) * soil.ease();
    }
    (sum / 2300.0).clamp(0.0, 1.0)
}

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
        let day = |rain| Day { temperature: 298.0, sunlight: 25.0, rain, length: 15.0 };
        (0..30).for_each(|_| { s.pass(&day(5.0)); });
        let lush = (s.greenness(), s.height());
        (0..80).for_each(|_| { s.pass(&day(0.0)); });
        let dry = s.greenness();
        (0..70).for_each(|_| { s.pass(&day(6.0)); });
        println!("{lush:?} {dry} {}", s.greenness());
        assert!(lush.0 > 0.7 && dry < 0.45 && s.greenness() > 0.65);
        let before = s.height();
        assert!(s.mow(0.05) > 0.0 && s.height() < before);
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
