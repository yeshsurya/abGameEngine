//! What a tree does with its sugar through the year, and when its buds and flowers open.
//!
//! All sugar comes from the leaves ([`crate::leaf`]) and goes through one store. Breathing is paid first,
//! then new leaves, fine roots and flowers; what is left grows wood or fills the store for winter and
//! spring. Everything is counted in grams of carbon and none gets lost, see [`Ledger`].
//!
//! Buds rest until they have felt enough cold and then open after enough warmth. Next year's flower buds
//! form at midsummer, more of them the fuller the store is.
//!
//! Sources:
//! - Cold needed: about 50 days for birch and 100 for oak (Fu et al. 2012); 1050 hours for the apple
//!   Golden Delicious, and 4980 degree hours of warmth to its bloom in Belgium (review of chilling and heat
//!   requirements of apple, Frontiers in Horticulture 2023). Cold counts most at 3.5 C and
//!   nothing below -4 or above 13 C (the "CU apple" rule in the same review).
//! - The store: 3.6 % of the mass of a forest is sugar and starch (Furze et al. 2019).
//! - Leaves lose power as they age; leaving this out makes a forest bind about 300 g of carbon per square
//!   meter and year too much (Wilson, Baldocchi & Hanson 2001).
//! - Breathing of wood and roots goes by their nitrogen as in the LPJ model (Sitch et al. 2003), and
//!   building costs a quarter on top; both from memory, as are the temperatures at which
//!   apple flowers freeze.
//! - Warmth that oak, birch and spruce need was set to when they open in Belgium. Costs of flowers, how
//!   long they last and the age of first bloom are estimates.

use crate::leaf::{day_of_leaves, Harvest, Leaf};
use crate::season::{Day, Soil};
use crate::{Species, Tree, TreeSeason};

/// What the flowers of a tree look like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bloom {
    /// Open flowers with petals, for bees.
    Petals,
    /// Hanging strings that give pollen to the wind.
    Catkins,
    /// Small upright cones.
    Cones,
}

/// How a kind of tree lives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habit {
    pub leaf: Leaf,
    /// Dry matter of a square meter of leaf, g.
    pub leaf_mass: f32,
    /// Living outer wood, m deep.
    pub sapwood: f32,
    /// Full days of cold that buds need.
    pub cold: f32,
    /// Warmth to the first leaves, to full leaves and to the first flowers, in degree days above 5 C
    /// after the cold.
    pub leaves: [f32; 2],
    pub flowers: f32,
    /// Degree days from the first flower to the last, and that a flower lasts.
    pub flowering: f32,
    pub lasting: f32,
    /// Length of day, hours, below which leaves turn.
    pub turns: f32,
    pub bloom: Bloom,
    /// Carbon in a full bloom, g for each square meter of leaves.
    pub flower_cost: f32,
    /// Years to the first flowers, for trees in the open.
    pub ripe: u16,
    /// Carbon in the wood that a square meter of leaves pays for in a usual year, g: what this model
    /// gives for a young tree in the open.
    pub usual: f32,
}

impl Habit {
    pub const OAK: Self = Self {
        leaf: Leaf::BROAD,
        leaf_mass: 75.0,
        sapwood: 0.03,
        cold: 100.0,
        leaves: [185.0, 370.0],
        flowers: 200.0,
        flowering: 60.0,
        lasting: 60.0,
        turns: 11.6,
        bloom: Bloom::Catkins,
        flower_cost: 1.5,
        ripe: 20,
        usual: 190.0,
    };
    pub const BIRCH: Self = Self {
        leaf_mass: 65.0,
        sapwood: 0.10,
        cold: 50.0,
        leaves: [140.0, 300.0],
        flowers: 135.0,
        flowering: 45.0,
        lasting: 45.0,
        turns: 12.4,
        flower_cost: 2.0,
        ripe: 10,
        usual: 217.0,
        ..Self::OAK
    };
    pub const SPRUCE: Self = Self {
        leaf: Leaf::NEEDLE,
        leaf_mass: 200.0,
        sapwood: 0.05,
        cold: 60.0,
        leaves: [240.0, 450.0],
        flowers: 230.0,
        flowering: 60.0,
        lasting: 90.0,
        turns: 0.0,
        bloom: Bloom::Cones,
        flower_cost: 0.6,
        ripe: 20,
        usual: 106.0,
    };
    pub const APPLE: Self = Self {
        leaf_mass: 80.0,
        sapwood: 0.04,
        cold: 1050.0 / 24.0,
        leaves: [130.0, 370.0],
        // 4980 degree hours, less what lies between 4.4 and 5 C.
        flowers: 185.0,
        flowering: 50.0,
        lasting: 60.0,
        turns: 11.4,
        bloom: Bloom::Petals,
        flower_cost: 4.0,
        ripe: 5,
        usual: 220.0,
        ..Self::OAK
    };

    pub fn of(species: &Species) -> Self {
        if species.conifer {
            Self::SPRUCE
        } else if *species == Species::BIRCH {
            Self::BIRCH
        } else if *species == Species::APPLE {
            Self::APPLE
        } else {
            Self::OAK
        }
    }

    /// Carbon in a square meter of leaves, g.
    fn leaf_carbon(&self) -> f32 {
        self.leaf_mass * CARBON
    }
}

/// Share of carbon in dry matter.
const CARBON: f32 = 0.47;
/// Building a gram of plant breathes out a quarter of one.
const BUILD: f32 = 1.25;
/// Dry matter in fresh wood.
const DRY: f32 = 0.55;
/// Coarse roots for each gram of wood above the ground.
const ROOTS: f32 = 0.25;
/// Sugar and starch in the plant when the store is full, of its dry matter.
const STORED: f32 = 0.036;

/// Size of a tree as far as its sugar goes. Carbon in g.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    /// Leaves when full, m^2, and the ground below the crown, m^2.
    pub leaves: f32,
    pub ground: f32,
    /// Carbon in all wood, coarse roots included, and in its living part.
    pub wood: f32,
    pub living: f32,
    pub age: u16,
}

impl Body {
    pub fn of(tree: &Tree) -> Self {
        let habit = Habit::of(&tree.species);
        let (mut wood, mut living) = (0.0, 0.0);
        for (i, j) in tree.joints.iter().enumerate() {
            let carbon = tree.joint_mass(i) * 1000.0 * DRY * CARBON;
            let heart = (j.radius - habit.sapwood).max(0.0) / j.radius;
            wood += carbon;
            living += carbon * (1.0 - heart * heart);
        }
        // The crown reaches out unevenly: its farthest twig in each of 16 directions.
        let mut reach = [0.15_f32; 16];
        for j in &tree.joints {
            let out = j.end - tree.root();
            let way = (out.z.atan2(out.x) / std::f32::consts::TAU + 1.0).fract();
            let r = &mut reach[(way * 16.0) as usize % 16];
            *r = r.max(out.with_y(0.0).length());
        }
        let ground = std::f32::consts::PI * reach.iter().map(|r| r * r).sum::<f32>() / 16.0;
        Self { leaves: tree.leaf_area(), ground, wood: wood * (1.0 + ROOTS), living: living * (1.0 + ROOTS), age: tree.age }
    }

    /// Most sugar that the tree can put by, g of carbon. Small trees are all twigs, which hold more: enough at
    /// least for two sets of leaves.
    pub fn room(&self, habit: &Habit) -> f32 {
        // Sugar is 40 % carbon, wood 47.
        (self.wood / CARBON * STORED * 0.40).max(2.0 * self.new_leaves(habit) * BUILD)
    }

    /// Carbon in the leaves of one year, g.
    fn new_leaves(&self, habit: &Habit) -> f32 {
        // Needles are renewed over seven years or so.
        self.leaves * habit.leaf_carbon() * if habit.turns == 0.0 { 1.0 / 7.0 } else { 1.0 }
    }
}

/// Where the carbon went, g.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ledger {
    /// Bound by the leaves.
    pub made: f32,
    /// Breathed out to stay alive and to build.
    pub breathed: f32,
    pub leaves: f32,
    pub roots: f32,
    pub flowers: f32,
    /// Wood of stem, branches and coarse roots.
    pub wood: f32,
}

impl Ledger {
    /// Share of what was bound that became plant. Waring et al. (1998) found 0.47 in forests.
    pub fn kept(&self) -> f32 {
        1.0 - self.breathed / self.made.max(1e-6)
    }

    /// All that left the store.
    pub fn spent(&self) -> f32 {
        self.breathed + self.leaves + self.roots + self.flowers + self.wood
    }
}

/// Buds from rest to leaf and flower.
#[derive(Clone, Copy, Debug, Default)]
pub struct Buds {
    /// Full days of cold so far, and warmth since, degree days above 5 C.
    pub cold: f32,
    pub warmth: f32,
}

/// Flowers of this year.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flowers {
    /// Buds that can flower this year, 0..1 of a full bloom.
    pub set: f32,
    /// Buds that form for next year.
    pub next: f32,
    /// Share that has opened, and that has faded again, 0..1.
    pub opened: f32,
    pub faded: f32,
    /// Share of the open ones that frost has killed.
    pub frozen: f32,
}

impl Flowers {
    /// Flowers now to be seen, 0..1 of a full bloom.
    pub fn open(&self) -> f32 {
        self.set * (self.opened - self.faded).max(0.0)
    }
}

/// How cold counts toward the rest of buds, 0..1.
pub fn chill(temperature: f32) -> f32 {
    let c = temperature - 273.15;
    if c < 3.5 { ((c + 4.0) / 7.5).clamp(0.0, 1.0) } else { ((13.0 - c) / 9.5).clamp(0.0, 1.0) }
}

/// Warmth above 5 C through the hours of a day, K days. Mild afternoons of cold days count too.
pub fn degree_days(day: &Day) -> f32 {
    let swing = day.temperature - day.coldest();
    let hours = (0..8).map(|h| (day.temperature + swing * (std::f32::consts::TAU * (h as f32 + 0.5) / 8.0).sin() - 278.15).max(0.0));
    hours.sum::<f32>() / 8.0
}

/// The year of a living tree.
#[derive(Clone, Copy, Debug)]
pub struct Life {
    pub habit: Habit,
    pub body: Body,
    /// Sugar and starch, g of carbon.
    pub store: f32,
    pub soil: Soil,
    pub buds: Buds,
    pub flowers: Flowers,
    /// Leaves as [`crate::TreeSeason`] has them, for drawing and swaying.
    pub season: TreeSeason,
    /// This year since midwinter, and last year.
    pub year: Ledger,
    pub last: Ledger,
    /// Days on which there was no sugar left to breathe.
    pub hungry: u32,
    /// Power of the leaves, falling as they age; for needles, how far they have woken from winter.
    pub power: f32,
    /// What the leaves did today, for each square meter of ground.
    pub today: Harvest,
    /// Warmth of the last days, K.
    mild: f32,
    /// Share of this year's fine roots and leaves that is paid for.
    built: [f32; 2],
    rising: bool,
    length: f32,
}

impl Life {
    /// A tree at midwinter.
    pub fn new(tree: &Tree) -> Self {
        let (habit, body) = (Habit::of(&tree.species), Body::of(tree));
        let mut life = Self {
            habit,
            body,
            store: 0.85 * body.room(&habit),
            soil: Soil { water: 200.0, room: 220.0 },
            // What autumn has brought.
            buds: Buds { cold: 40.0, warmth: 0.0 },
            flowers: Flowers::default(),
            season: TreeSeason::default(),
            year: Ledger::default(),
            last: Ledger::default(),
            hungry: 0,
            power: 1.0,
            today: Harvest::default(),
            mild: 278.0,
            built: [0.0; 2],
            rising: true,
            length: 0.0,
        };
        life.flowers.set = if body.age >= habit.ripe { 0.7 } else { 0.0 };
        life
    }

    fn evergreen(&self) -> bool {
        self.habit.turns == 0.0
    }

    /// How full the store is, 0..1.
    pub fn fullness(&self) -> f32 {
        (self.store / self.body.room(&self.habit)).clamp(0.0, 1.0)
    }

    /// Leaves on the tree, 0..1.
    pub fn leafiness(&self) -> f32 {
        if self.evergreen() { 1.0 } else { self.season.leaves() }
    }

    /// Takes over the size of the tree after it has grown.
    pub fn grown(&mut self, tree: &Tree) {
        self.body = Body::of(tree);
    }

    /// How good the last whole year was for wood, 0..1, for [`Tree::grow`].
    pub fn good_year(&self) -> f32 {
        (self.last.wood / (self.body.leaves * self.habit.usual).max(1e-3)).clamp(0.0, 1.0)
    }

    /// Takes carbon out of the store, at most what is there. Returns what it got.
    fn take(&mut self, carbon: f32) -> f32 {
        let got = carbon.min(self.store).max(0.0);
        self.store -= got;
        got
    }

    /// Builds something that holds `carbon`, or as much of it as the store allows.
    fn build(&mut self, carbon: f32) -> f32 {
        let got = self.take(carbon * BUILD);
        self.year.breathed += got * (1.0 - 1.0 / BUILD);
        got / BUILD
    }

    /// Lets a day pass; `wind` is its strongest, m/s.
    pub fn pass(&mut self, day: &Day, wind: f32) {
        if self.length > 0.0 && day.length != self.length {
            let rising = day.length > self.length;
            if rising && !self.rising {
                self.new_year();
            } else if !rising && self.rising {
                self.midsummer();
            }
            self.rising = rising;
        }
        self.length = day.length;
        self.mild += (day.temperature - self.mild) / 7.0;
        let c = day.temperature - 273.15;

        self.wake(day);
        if !self.evergreen() {
            self.season.turn(day, wind, self.rising, self.habit.turns);
        }
        self.feed(day);
        self.bloom(day, wind);
        self.keep_alive(c);
        self.grow(c);
    }

    fn new_year(&mut self) {
        self.last = std::mem::take(&mut self.year);
        self.built = [0.0; 2];
        self.season = TreeSeason::default();
        self.buds.warmth = 0.0;
        self.flowers = Flowers { set: self.flowers.next, ..Flowers::default() };
        self.power = 1.0;
    }

    /// Next year's flower buds form, if there is sugar to spare.
    fn midsummer(&mut self) {
        let ripe = f32::from(u8::from(self.body.age >= self.habit.ripe));
        self.flowers.next = ripe * ((self.fullness() - 0.45) / 0.35).clamp(0.0, 1.0);
        self.buds.cold = 0.0;
    }

    /// Cold ends the rest of the buds; warmth opens them.
    fn wake(&mut self, day: &Day) {
        let resting = if self.rising { self.season.open == 0.0 } else { self.season.color > 0.0 || day.length < 11.6 };
        if resting {
            self.buds.cold += chill(day.temperature);
        }
        if !self.rising {
            return;
        }
        // Without enough cold, buds take up to three times the warmth and do not start before the days
        // are long.
        let short = (1.0 - self.buds.cold / self.habit.cold).max(0.0);
        if short == 0.0 || day.length > 12.0 {
            self.buds.warmth += degree_days(day) / (1.0 + 2.0 * short);
        }
        let [first, full] = self.habit.leaves;
        let due = ((self.buds.warmth - first) / (full - first)).clamp(0.0, 1.0);
        // New leaves are paid from the store as they unfold.
        let step = (due - self.built[0]).max(0.0);
        if step > 0.0 {
            let cost = self.body.new_leaves(&self.habit);
            let paid = self.build(step * cost);
            self.year.leaves += paid;
            self.built[0] += paid / cost.max(1e-6);
            self.season.open = self.built[0].min(1.0);
            self.season.sum = self.buds.warmth;
        }
    }

    fn feed(&mut self, day: &Day) {
        let ease = self.soil.ease();
        if self.evergreen() {
            // Needles wake and tire with the warmth of the last days.
            self.power = 0.8 * ((self.mild - 271.0) / 12.0).clamp(0.1, 1.0);
        } else if self.season.open > 0.95 {
            self.power = (self.power - 0.0028).max(0.45);
        }
        let area = self.body.leaves * self.leafiness() / self.body.ground;
        // Leaves that have turned no longer work.
        let fit = self.power * (1.0 - self.season.color * 1.4).max(0.0);
        self.today = day_of_leaves(&self.habit.leaf, area, day, ease, fit.max(0.02));
        self.soil.pass_below(day, area, self.today.water);
        let made = self.today.gross * self.body.ground;
        self.store += made;
        self.year.made += made;
    }

    fn bloom(&mut self, day: &Day, wind: f32) {
        let f = &mut self.flowers;
        if f.set <= 0.0 || !self.rising && f.opened == 0.0 {
            return;
        }
        let since = self.buds.warmth - self.habit.flowers;
        let opened = (since / self.habit.flowering).clamp(f.opened, 1.0);
        let step = opened - f.opened;
        f.opened = opened;
        let mut faded = ((since - self.habit.lasting) / self.habit.flowering).clamp(f.faded, 1.0);
        // Wind and rain tear petals off sooner.
        if self.habit.bloom == Bloom::Petals && f.opened > 0.5 {
            faded += (f.opened - faded).max(0.0) * (0.004 * (wind - 8.0).max(0.0) + 0.006 * day.rain).min(0.4);
        }
        // Open apple flowers begin to freeze at -2.2 C; at -3.9 C nearly all are lost.
        let frost = ((270.95 - day.coldest()) / 1.7).clamp(0.0, 1.0) * (f.opened - f.faded).max(0.0);
        f.frozen = f.frozen.max(frost);
        f.faded = faded.min(1.0);
        let cost = step * f.set * self.habit.flower_cost * self.body.leaves;
        let paid = self.build(cost);
        self.year.flowers += paid;
    }

    fn keep_alive(&mut self, c: f32) {
        let warm = 2.0_f32.powf((c - 10.0) / 10.0);
        // 0.066 g of carbon a day for each gram of nitrogen at 10 C; wood has one part in 330, fine roots
        // one in 29. There are as many fine roots as leaves of a year.
        let roots = self.body.new_leaves(&self.habit);
        let need = self.today.breath * self.body.ground + 0.066 * warm * (self.body.living / 330.0 + roots / 29.0);
        let got = self.take(need);
        self.year.breathed += got;
        if got < need * 0.999 {
            self.hungry += 1;
        }
    }

    /// Roots, and then wood from what the store does not need.
    fn grow(&mut self, c: f32) {
        let working = self.leafiness() * (1.0 - self.season.color) * ((c - 5.0) / 8.0).clamp(0.0, 1.0);
        if working <= 0.0 || self.season.open < 0.5 {
            return;
        }
        // Fine roots are renewed once a year.
        let step = (0.012 * working).min(1.0 - self.built[1]);
        let cost = self.body.new_leaves(&self.habit);
        if step > 0.0 && self.fullness() > 0.55 {
            let paid = self.build(step * cost);
            self.year.roots += paid;
            self.built[1] += paid / cost.max(1e-6);
        }
        // The store is filled up slowly toward autumn; what is above that line grows wood.
        let line = if self.rising { 0.70 } else { 0.70 + 0.30 * ((16.0 - self.length) / 3.5).clamp(0.0, 1.0) };
        let spare = (self.store - line * self.body.room(&self.habit)).max(0.0);
        let paid = self.build(spare * 0.25 * working / BUILD);
        self.year.wood += paid;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::season::Seasons;
    use ab_math::Vec3;

    fn tree(species: Species, years: u16) -> Tree {
        Tree::grown(species, Vec3::ZERO, 3, years)
    }

    /// Lets years pass and hands each day to `see`.
    fn live(life: &mut Life, mut climate: Seasons, years: u32, see: &mut dyn FnMut(u32, u32, &Life)) {
        for y in 0..years {
            for d in 0..365 {
                life.pass(&climate.next(d as f32), 9.0);
                see(y, d, life);
            }
        }
    }

    const KINDS: [(Species, &str, u16); 4] = [(Species::OAK, "oak", 24), (Species::BIRCH, "birch", 19), (Species::SPRUCE, "spruce", 26), (Species::APPLE, "apple", 12)];

    #[test]
    fn carbon_adds_up_and_half_of_it_stays() {
        for (s, name, years) in KINDS {
            let mut life = Life::new(&tree(s, years));
            let (start, mut spent, mut made) = (life.store, 0.0, 0.0);
            let (mut low, mut high) = ((1.0_f32, 0), (0.0_f32, 0));
            live(&mut life, Seasons::BELGIUM, 3, &mut |y, d, l| {
                if d == 364 {
                    // The year turns a few days before.
                    spent += l.last.spent();
                    made += l.last.made;
                }
                if y == 2 {
                    if l.fullness() < low.0 { low = (l.fullness(), d); }
                    if l.fullness() > high.0 { high = (l.fullness(), d); }
                }
            });
            spent += life.year.spent();
            made += life.year.made;
            let y = life.last;
            let g = life.body.ground;
            println!(
                "{name}: leaf index {:.1}, {:.0} g/m2 bound, kept {:.2} (leaves {:.0} roots {:.0} flowers {:.1} wood {:.0} g/m2, {:.0} g per m2 leaf), store {:.2} on {} to {:.2} on {}, room {:.1} kg of {:.0} kg wood, hungry {}",
                life.body.leaves / g, y.made / g, y.kept(), y.leaves / g, y.roots / g, y.flowers / g, y.wood / g, y.wood / life.body.leaves, low.0, low.1, high.0, high.1, life.body.room(&life.habit) / 1000.0, life.body.wood / 1000.0, life.hungry
            );
            let mut next = tree(s, years);
            let before = Body::of(&next).wood;
            next.grow(1.0, &|_| 1.0);
            println!("  wood grown: {:.1} kg by sugar, {:.1} by buds", y.wood / 1000.0, (Body::of(&next).wood - before) / 1000.0);
            assert!((start + made - spent - life.store).abs() < 2e-3 * made, "{name}: {start} {made} {spent} {}", life.store);
            assert_eq!(life.hungry, 0);
            assert!((0.30..0.65).contains(&y.kept()), "{name} {}", y.kept());
        }
    }

    #[test]
    fn a_forest_balances_as_measured_ones_do() {
        // Harvard Forest holds 1.03 kg of sugar in 3.6 % of its mass per square meter; about a quarter of its
        // wood is alive. For each square meter of ground, 4.5 of leaves.
        let mut life = Life::new(&tree(Species::OAK, 24));
        let wood = 1030.0 / STORED * CARBON;
        life.body = Body { leaves: 4.5, ground: 1.0, wood, living: 0.25 * wood, age: 80 };
        life.store = 0.85 * life.body.room(&life.habit);
        let (mut low, mut high, mut on) = (f32::MAX, 0.0_f32, (0, 0));
        live(&mut life, Seasons::BELGIUM, 4, &mut |y, d, l| {
            if y == 3 && l.store < low { (low, on.0) = (l.store, d); }
            if y == 3 && l.store > high { (high, on.1) = (l.store, d); }
        });
        let y = life.last;
        println!("forest: {y:?} kept {:.2}, store {low:.0} on {} to {high:.0} on {}", y.kept(), on.0, on.1);
        // Flux towers in temperate forests find 1500 to 1600 g a year, and forests keep 0.47 +- 0.12 of it
        // (Collalti & Prentice 2019). Towers do not see what leaves breathe out by day, up to a tenth.
        assert!((1350.0..1800.0).contains(&y.made) && (0.35..0.59).contains(&y.kept()));
        // Lowest in spring, highest in autumn. Measured swings are 25 % in large trees of Harvard Forest and 72 %
        // in boreal birches; this lies between.
        assert!((90..160).contains(&on.0) && (230..320).contains(&on.1) && (0.25..0.72).contains(&(1.0 - low / high)));
    }

    #[test]
    fn buds_open_when_they_do_in_belgium() {
        for (s, name, years) in KINDS {
            let mut life = Life::new(&tree(s, years));
            let mut dates = Vec::new();
            for seed in 0..5 {
                let (mut leaf, mut flower, mut last) = (0, 0, 0);
                live(&mut life, Seasons::BELGIUM.with_seed(seed), 1, &mut |_, d, l| {
                    if d > 20 && leaf == 0 && l.season.open > 0.02 { leaf = d; }
                    if d > 20 && flower == 0 && l.flowers.opened >= 0.5 { flower = d; }
                    if d > 20 && l.flowers.opened - l.flowers.faded > 0.3 { last = d; }
                });
                dates.push((leaf, flower, last));
            }
            println!("{name}: first leaf, half bloom, end of bloom {dates:?}");
            let mean = |f: fn(&(u32, u32, u32)) -> u32| dates.iter().map(f).sum::<u32>() as f32 / dates.len() as f32;
            let (leaf, flower) = (mean(|d| d.0), mean(|d| d.1));
            // Birch by mid-April and oak in early May (Fu et al. 2012); apples bloom in late April.
            match name {
                "birch" => assert!((95.0..114.0).contains(&leaf), "{leaf}"),
                "oak" => assert!((115.0..132.0).contains(&leaf), "{leaf}"),
                "apple" => assert!((108.0..130.0).contains(&flower) && flower > leaf, "{leaf} {flower}"),
                _ => {}
            }
        }
    }

    #[test]
    fn warm_springs_come_early_but_buds_need_their_winter() {
        let first = |warmer: f32, swing: f32, cold: &mut f32| {
            let mut life = Life::new(&tree(Species::APPLE, 8));
            let climate = Seasons { warmth: Seasons::BELGIUM.warmth + warmer, swing, ..Seasons::BELGIUM };
            let mut day = 0;
            live(&mut life, climate, 2, &mut |y, d, l| {
                if y == 1 && d > 20 && day == 0 && l.flowers.opened > 0.5 {
                    (day, *cold) = (d, l.buds.cold);
                }
            });
            day
        };
        let mut cold = [0.0; 3];
        let usual = first(0.0, 7.4, &mut cold[0]);
        let warm = first(2.0, 7.4, &mut cold[1]);
        // Where winter stays at 13 C, warmth comes first but buds are not ready.
        let mild = first(7.0, 3.0, &mut cold[2]);
        println!("apple blooms on {usual}, {warm} when 2 K warmer, {mild} without winter; cold {cold:?}");
        assert!(warm + 7 < usual && warm > 60);
        assert!(cold[2] < 0.6 * Habit::APPLE.cold && mild > warm);
    }

    #[test]
    fn frost_drought_and_shortage_cost_flowers() {
        // A frosty night in full bloom kills flowers, one in winter does not.
        let mut life = Life::new(&tree(Species::APPLE, 10));
        let mut frozen = 0.0;
        let mut c = Seasons::BELGIUM;
        for d in 0..150 {
            let mut day = c.next(d as f32);
            if life.flowers.opened > 0.6 && frozen == 0.0 {
                assert!(life.flowers.frozen < 0.5);
                day.temperature = 271.0;
                life.pass(&day, 3.0);
                frozen = life.flowers.frozen;
                continue;
            }
            life.pass(&day, 3.0);
        }
        assert!(frozen > 0.5, "{frozen}");
        // Years without enough rain leave fewer flowers and less wood.
        let after = |wet: f32| {
            let mut life = Life::new(&tree(Species::APPLE, 10));
            life.soil.water = 60.0;
            live(&mut life, Seasons { wet, ..Seasons::BELGIUM }, 3, &mut |_, _, _| {});
            (life.flowers.next, life.last.wood, life.good_year())
        };
        let (rainy, dry) = (after(0.5), after(0.08));
        println!("flowers and wood: {rainy:?} {dry:?}");
        assert!(dry.1 < 0.6 * rainy.1 && dry.0 <= rainy.0 && rainy.2 > 0.8 && dry.2 < 0.7 * rainy.2);
        // Young trees have no flowers.
        let mut young = Life::new(&tree(Species::OAK, 8));
        live(&mut young, Seasons::BELGIUM, 2, &mut |_, _, l| assert!(l.flowers.open() == 0.0));
    }

    #[test]
    fn a_tree_kept_in_the_dark_starves() {
        let mut life = Life::new(&tree(Species::BIRCH, 12));
        let mut c = Seasons::BELGIUM;
        for d in 0..1100 {
            let mut day = c.next((d % 365) as f32);
            day.sunlight *= 0.02;
            life.pass(&day, 5.0);
        }
        println!("hungry on {} days, store {:.2}", life.hungry, life.fullness());
        assert!(life.hungry > 100 && life.fullness() < 0.05);
    }
}
