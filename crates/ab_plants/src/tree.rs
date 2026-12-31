//! Trees that grow by themselves.
//!
//! Every bud competes for light and space, in the manner of Palubicki et al. (2009). Leaves cast
//! shade on what lies below them. Each year the light that buds catch is added up toward the root;
//! what the tree can make of it flows back up and is shared at every fork, more to the side with
//! more light and, by the habit of the species, to the leader (Borchert & Honda). Strong buds grow
//! long shoots, weak ones none, and branches that do not earn their keep are dropped. No outline is
//! given anywhere.
//!
//! Wood thickens so that the area of a stem is that of the branches it carries, which Leonardo
//! already saw, with an exponent a little above two as measured trees show. Dead branches leave
//! their wood behind in the stem.
//!
//! Fresh ("green") wood of oak, birch and spruce is as strong and stiff as the Wood Handbook of the US Forest
//! Service says; apple is an estimate.
//! Shapes of the species (angles, shoot lengths, how strongly the leader rules) are estimates.

use ab_math::{Quat, Vec3};

/// Fresh wood.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wood {
    /// kg/m^3 as it stands, sap included.
    pub density: f32,
    /// Stiffness in bending, Pa.
    pub stiffness: f32,
    /// Stress at which clear pieces break in bending, Pa.
    pub strength: f32,
}

/// Habits of a kind of tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Species {
    pub wood: Wood,
    /// Needles stay for several years and shoots stand in whorls.
    pub conifer: bool,
    /// How much of its strength a fork gives to the leader: 0.5 is even.
    pub leader: f32,
    /// Growth for each bud's worth of light.
    pub vigor: f32,
    /// Length between two buds, m.
    pub step: f32,
    /// Angle between a shoot and its side buds, rad.
    pub spread: f32,
    /// How strongly shoots turn upward, and toward light.
    pub upward: f32,
    pub lightward: f32,
    /// Light per bud below which a branch is dropped.
    pub thrift: f32,
    /// Shade that one leafy joint casts right below itself, of 1 for full light.
    pub shade: f32,
    /// Leaf area of one leafy joint, m^2.
    pub leaf_area: f32,
    /// Years that leaves stay.
    pub leaf_life: u16,
    /// Radius of the thinnest twigs, m, and exponent of the rule for thicker ones.
    pub twig: f32,
    pub pipe: f32,
    /// Most buds that one shoot adds in a year.
    pub longest: u32,
}

impl Species {
    /// Broad and gnarled.
    pub const OAK: Self = Self {
        wood: Wood { density: 1000.0, stiffness: 8.6e9, strength: 57.0e6 },
        conifer: false,
        leader: 0.50,
        vigor: 1.55,
        step: 0.30,
        spread: 1.0,
        upward: -0.02,
        lightward: 0.22,
        thrift: 0.17,
        shade: 0.17,
        leaf_area: 0.16,
        leaf_life: 1,
        twig: 0.0042,
        pipe: 2.15,
        longest: 4,
    };
    /// Slender, with fine hanging twigs.
    pub const BIRCH: Self = Self {
        wood: Wood { density: 850.0, stiffness: 8.1e9, strength: 44.0e6 },
        conifer: false,
        leader: 0.55,
        vigor: 1.35,
        step: 0.30,
        spread: 0.8,
        upward: 0.03,
        lightward: 0.12,
        thrift: 0.19,
        shade: 0.15,
        leaf_area: 0.10,
        leaf_life: 1,
        twig: 0.0038,
        pipe: 2.05,
        longest: 4,
    };
    /// Low and round, on a short stem.
    pub const APPLE: Self = Self {
        wood: Wood { density: 950.0, stiffness: 7.2e9, strength: 51.0e6 },
        conifer: false,
        leader: 0.47,
        vigor: 1.30,
        step: 0.20,
        spread: 1.05,
        upward: 0.0,
        lightward: 0.20,
        thrift: 0.17,
        shade: 0.16,
        leaf_area: 0.09,
        leaf_life: 1,
        twig: 0.0035,
        pipe: 2.2,
        longest: 4,
    };
    /// One straight stem with whorls of level branches.
    pub const SPRUCE: Self = Self {
        wood: Wood { density: 750.0, stiffness: 8.5e9, strength: 39.0e6 },
        conifer: true,
        leader: 0.70,
        vigor: 0.92,
        step: 0.24,
        spread: 1.25,
        upward: 0.03,
        lightward: 0.05,
        thrift: 0.035,
        shade: 0.022,
        leaf_area: 0.065,
        leaf_life: 7,
        twig: 0.0028,
        pipe: 2.15,
        longest: 2,
    };
}

impl Species {
    /// Its wood when cut: boards, logs and what falls off.
    pub fn timber(&self) -> ab_physics::Wood {
        use ab_physics::wood;
        if self.conifer {
            wood::SPRUCE
        } else if *self == Self::BIRCH {
            wood::BIRCH
        } else if *self == Self::APPLE {
            wood::APPLE
        } else {
            wood::OAK
        }
    }
}

const NONE: u32 = u32::MAX;

/// A piece of stem between two buds. It runs from its parent's end to `end`.
#[derive(Clone, Debug)]
pub struct Joint {
    /// Joint below, or `u32::MAX` for the first.
    pub parent: u32,
    pub end: Vec3,
    /// Direction of growth.
    pub way: Vec3,
    /// Radius of the wood, m.
    pub radius: f32,
    /// Year in which it grew.
    pub born: u16,
    /// 0 for the stem, 1 for its branches and so on.
    pub order: u8,
    /// Whether it goes on the line of its parent instead of leaving to the side.
    pub leads: bool,
    /// Light at its end, 0..1.
    pub light: f32,
    /// Directions of buds that have not grown yet; the first may be the tip.
    buds: Vec<Vec3>,
    tip: bool,
    gone: bool,
}

/// Conditions of one year, 0..1 each: how much of a good year's growth light, rain and warmth allow.
/// See [`crate::season::year_of_growth`].
pub type Year = f32;

#[derive(Clone, Debug)]
pub struct Tree {
    pub species: Species,
    /// From the root up: a joint always comes after its parent.
    pub joints: Vec<Joint>,
    pub age: u16,
    /// Width of the rings of the lowest wood, m, one for each year.
    pub rings: Vec<f32>,
    seed: u32,
}

/// Light above the crown at a point, 0..1, for trees that stand below or beside others.
pub type Sky<'a> = &'a dyn Fn(Vec3) -> f32;

/// Shade in cells of the space around a crown.
struct Shade {
    cell: f32,
    low: Vec3,
    size: [usize; 3],
    dark: Vec<f32>,
}

/// Levels that shade reaches down.
const REACH: i32 = 7;

impl Shade {
    fn index(&self, p: Vec3) -> [i32; 3] {
        let q = (p - self.low) / self.cell;
        [q.x.floor() as i32, q.y.floor() as i32, q.z.floor() as i32]
    }

    fn slot(&self, [x, y, z]: [i32; 3]) -> Option<usize> {
        let fits = |v: i32, n: usize| v >= 0 && (v as usize) < n;
        (fits(x, self.size[0]) && fits(y, self.size[1]) && fits(z, self.size[2]))
            .then(|| x as usize + self.size[0] * (y as usize + self.size[1] * z as usize))
    }

    /// A leafy joint darkens a widening pyramid below it, half as much with each level.
    fn cast(&mut self, p: Vec3, strength: f32) {
        let [x, y, z] = self.index(p);
        let mut part = strength;
        for q in 0..REACH {
            for dz in -q..=q {
                for dx in -q..=q {
                    if let Some(i) = self.slot([x + dx, y - q, z + dz]) {
                        self.dark[i] += part;
                    }
                }
            }
            part /= 1.9;
        }
    }

    fn at(&self, p: Vec3) -> f32 {
        self.slot(self.index(p)).map_or(0.0, |i| self.dark[i])
    }

    /// Direction in which it gets lighter.
    fn lighter(&self, p: Vec3) -> Vec3 {
        let d = |v: Vec3| self.at(p - v * self.cell) - self.at(p + v * self.cell);
        Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z))
    }
}

impl Tree {
    /// A seedling at a point.
    pub fn new(species: Species, at: Vec3, seed: u32) -> Self {
        let mut tree = Self { species, joints: Vec::new(), age: 0, rings: Vec::new(), seed: seed.wrapping_mul(2_654_435_761).wrapping_add(0x9E37_79B9).max(1) };
        let way = (Vec3::Y + Vec3::new(tree.random() - 0.5, 0.0, tree.random() - 0.5) * 0.1).normalize();
        tree.joints.push(Joint {
            parent: NONE,
            end: at + way * species.step,
            way,
            radius: species.twig,
            born: 0,
            order: 0,
            leads: true,
            light: 1.0,
            buds: vec![way],
            tip: true,
            gone: false,
        });
        tree
    }

    /// A tree that has seen `years` good years in the open.
    pub fn grown(species: Species, at: Vec3, seed: u32, years: u16) -> Self {
        let mut tree = Self::new(species, at, seed);
        for _ in 0..years {
            tree.grow(1.0, &|_| 1.0);
        }
        tree
    }

    fn random(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32
    }

    pub fn root(&self) -> Vec3 {
        self.start(0)
    }

    /// Where a joint begins.
    pub fn start(&self, joint: usize) -> Vec3 {
        let j = &self.joints[joint];
        if j.parent == NONE { j.end - j.way * self.species.step } else { self.joints[j.parent as usize].end }
    }

    pub fn height(&self) -> f32 {
        self.joints.iter().map(|j| j.end.y).fold(0.0, f32::max) - self.root().y
    }

    /// Widest reach of the crown, m.
    pub fn width(&self) -> f32 {
        let root = self.root();
        2.0 * self.joints.iter().map(|j| (j.end - root).with_y(0.0).length()).fold(0.0, f32::max)
    }

    /// Thickness of the stem at breast height, 1.3 m, as foresters measure it. Zero for smaller
    /// trees.
    pub fn stem_width(&self) -> f32 {
        let breast = self.root().y + 1.3;
        let stem = self.joints.iter().filter(|j| j.order == 0 && j.end.y >= breast);
        2.0 * stem.map(|j| j.radius).fold(0.0, f32::max)
    }

    /// Whether a joint carries leaves this year.
    pub fn has_leaves(&self, joint: usize) -> bool {
        let j = &self.joints[joint];
        self.age.saturating_sub(j.born) < self.species.leaf_life && j.radius < 4.0 * self.species.twig
    }

    /// m^2.
    pub fn leaf_area(&self) -> f32 {
        (0..self.joints.len()).filter(|j| self.has_leaves(*j)).count() as f32 * self.species.leaf_area
    }

    /// Fresh weight of the wood above the ground, kg.
    pub fn wood_mass(&self) -> f32 {
        (0..self.joints.len()).map(|j| self.joint_mass(j)).sum()
    }

    pub(crate) fn joint_mass(&self, joint: usize) -> f32 {
        let j = &self.joints[joint];
        std::f32::consts::PI * j.radius * j.radius * self.start(joint).distance(j.end) * self.species.wood.density
    }

    fn shade(&self) -> Shade {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for j in &self.joints {
            low = low.min(j.end);
            high = high.max(j.end);
        }
        let cell = self.species.step * 1.5;
        let margin = Vec3::splat(3.0 * cell);
        let low = low - margin;
        let size = ((high + margin - low) / cell).ceil();
        let size = [size.x as usize, size.y as usize, size.z as usize];
        let mut shade = Shade { cell, low, size, dark: vec![0.0; size[0] * size[1] * size[2]] };
        for i in 0..self.joints.len() {
            if self.has_leaves(i) {
                shade.cast(self.joints[i].end, self.species.shade);
            }
        }
        shade
    }

    /// One year. `year` is how good it was, 0..1, and `sky` the light that neighbors leave.
    pub fn grow(&mut self, year: Year, sky: Sky) {
        let shade = self.shade();
        let sp = self.species;
        let n = self.joints.len();
        // Light at the buds; a joint's own shade does not count.
        let mut caught = vec![0.0_f32; n];
        let mut buds = vec![1.0_f32; n];
        for (i, j) in self.joints.iter_mut().enumerate() {
            j.light = ((1.0 + sp.shade - shade.at(j.end)) * sky(j.end)).clamp(0.0, 1.0);
            caught[i] = if j.buds.is_empty() { 0.0 } else { j.light * j.buds.len() as f32 };
        }
        for i in (1..n).rev() {
            let p = self.joints[i].parent as usize;
            caught[p] += caught[i];
            buds[p] += buds[i];
        }

        // Branches that catch too little for their size die and fall.
        for i in 1..n {
            let p = self.joints[i].parent as usize;
            let old = self.age.saturating_sub(self.joints[i].born) > 2;
            let poor = !self.joints[i].leads && old && caught[i] / buds[i] < sp.thrift;
            if self.joints[p].gone || poor {
                self.joints[i].gone = true;
            }
        }

        // Strength flows from the root up and is shared at each fork.
        let mut strength = vec![0.0_f32; n];
        strength[0] = sp.vigor * year * caught[0];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 1..n {
            if !self.joints[i].gone {
                children[self.joints[i].parent as usize].push(i);
            }
        }
        self.age += 1;
        for i in 0..n {
            if self.joints[i].gone {
                continue;
            }
            let j = self.joints[i].clone();
            // The leader is the joint or bud that goes on; all others are at the side.
            let mut shares: Vec<(Option<usize>, usize, f32, bool)> = Vec::new();
            for &c in &children[i] {
                shares.push((Some(c), 0, caught[c], self.joints[c].leads));
            }
            for b in 0..j.buds.len() {
                shares.push((None, b, j.light, b == 0 && j.tip));
            }
            // The stem of a conifer rules, but its branches share evenly.
            let leader = if sp.conifer && j.order > 0 { 0.52 } else { sp.leader };
            let total: f32 = shares.iter().map(|s| s.2 * if s.3 { leader } else { 1.0 - leader }).sum();
            if total <= 0.0 {
                continue;
            }
            let mut used = Vec::new();
            for (child, bud, light, leads) in shares {
                let part = strength[i] * light * if leads { leader } else { 1.0 - leader } / total;
                match child {
                    Some(c) => strength[c] = part,
                    None => {
                        // A part of a joint is a chance of one.
                        let count = (part.floor() + f32::from(u8::from(self.random() < part.fract()))) as u32;
                        if count > 0 {
                            self.sprout(i, j.buds[bud], leads, count.min(sp.longest), &shade);
                            used.push(bud);
                        }
                    }
                }
            }
            let keep = &mut self.joints[i];
            if used.contains(&0) {
                keep.tip = false;
            }
            for bud in used.iter().rev() {
                keep.buds.remove(*bud);
            }
        }
        self.drop_dead();
        self.thicken();
    }

    /// Grows a shoot of `count` joints from a bud.
    fn sprout(&mut self, from: usize, bud: Vec3, leads: bool, count: u32, shade: &Shade) {
        let sp = self.species;
        let order = self.joints[from].order + u8::from(!leads);
        let mut parent = from;
        let mut way = bud;
        for k in 0..count {
            let at = self.joints[parent].end;
            let lighter = (shade.lighter(at) * 1.5).clamp_length_max(1.0);
            let wander = Vec3::new(self.random() - 0.5, self.random() - 0.5, self.random() - 0.5) * if sp.conifer { 0.10 } else { 0.34 };
            // The stem rights itself; branches follow their habit.
            let up = if order == 0 { 0.5 } else { sp.upward };
            way = (way + Vec3::Y * up + lighter * if order == 0 { 0.15 * sp.lightward } else { sp.lightward } + wander).normalize_or(Vec3::Y);
            if sp.conifer && order > 0 {
                // Branches of spruce stay level, the lowest hang a little.
                way = way.with_y(way.y * 0.9).normalize();
            }
            if way.y < -0.3 {
                way = way.with_y(-0.3).normalize();
            }
            let end = at + way * sp.step;
            // Nothing grows into the ground.
            if end.y < self.joints[0].end.y {
                return;
            }
            let last = k + 1 == count;
            let buds = self.new_buds(way, parent, last, order);
            self.joints.push(Joint {
                parent: parent as u32,
                end,
                way,
                radius: sp.twig,
                born: self.age,
                order,
                leads: if k == 0 { leads } else { true },
                light: 1.0,
                buds,
                tip: last,
                gone: false,
            });
            parent = self.joints.len() - 1;
        }
    }

    /// The bud at the tip, if this joint ends a shoot, and those at its sides.
    fn new_buds(&mut self, way: Vec3, parent: usize, last: bool, order: u8) -> Vec<Vec3> {
        let sp = self.species;
        let mut buds = if last { vec![way] } else { Vec::new() };
        let across = way.any_orthonormal_vector();
        let side = |turn: f32, angle: f32| Quat::from_axis_angle(way, turn) * Quat::from_axis_angle(across, angle) * way;
        // Buds follow each other at the golden angle.
        let turn = self.joints.len() as f32 * 2.399_963 + parent as f32 * 0.7;
        if sp.conifer {
            if order == 0 && last {
                for k in 0..5 {
                    let jitter = 0.5 * (self.random() - 0.5);
                    buds.push(side(turn + (k as f32 + jitter) * std::f32::consts::TAU / 5.0, sp.spread + 0.2 * (self.random() - 0.5)));
                }
            } else if order > 0 && order < 3 {
                // Branches of spruce spread flat, left and right.
                let flat = way.cross(Vec3::Y).normalize_or(Vec3::X);
                let odd = self.joints.len() % 2 == 1;
                for (s, grows) in [(1.0, last || odd), (-1.0, last || !odd)] {
                    if grows {
                        buds.push((way * 0.65 + flat * s).normalize());
                    }
                }
            }
        } else {
            buds.push(side(turn, sp.spread + 0.25 * (self.random() - 0.5)));
        }
        buds
    }

    /// Takes joints out whose branch has fallen.
    fn drop_dead(&mut self) {
        let mut place = vec![NONE; self.joints.len()];
        let mut kept = Vec::with_capacity(self.joints.len());
        for (i, mut j) in std::mem::take(&mut self.joints).into_iter().enumerate() {
            if j.gone || (j.parent != NONE && place[j.parent as usize] == NONE) {
                continue;
            }
            if j.parent != NONE {
                j.parent = place[j.parent as usize];
            }
            place[i] = kept.len() as u32;
            kept.push(j);
        }
        self.joints = kept;
    }

    /// Wood never gets thinner, so stems remember branches they have lost.
    fn thicken(&mut self) {
        let sp = self.species;
        let before = self.joints[0].radius;
        let mut area = vec![0.0_f32; self.joints.len()];
        for i in (0..self.joints.len()).rev() {
            let own = if area[i] == 0.0 { sp.twig.powf(sp.pipe) } else { area[i] };
            let radius = own.powf(1.0 / sp.pipe);
            let j = &mut self.joints[i];
            // Even a stem that gains no branches lays on a thin ring.
            let ring = if self.age > j.born { 0.0004 } else { 0.0 };
            j.radius = radius.max(j.radius + ring);
            if j.parent != NONE {
                area[j.parent as usize] += j.radius.powf(sp.pipe);
            }
        }
        self.rings.push(self.joints[0].radius - before);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn species_grow_into_their_own_shapes() {
        let size = |s, years| {
            let t = Tree::grown(s, Vec3::ZERO, 3, years);
            println!("height {:.1} width {:.1} stem {:.3} joints {} leaves {:.0} m2 wood {:.0} kg", t.height(), t.width(), t.stem_width(), t.joints.len(), t.leaf_area(), t.wood_mass());
            (t.height(), t.width(), t.stem_width(), t)
        };
        let (oak, birch, spruce) = (size(Species::OAK, 25), size(Species::BIRCH, 22), size(Species::SPRUCE, 25));
        // In the open, oaks grow about as wide as high; spruces stay narrow.
        assert!(oak.1 > 0.75 * oak.0, "{} {}", oak.1, oak.0);
        assert!(spruce.1 < 0.75 * spruce.0 && spruce.1 < 0.8 * oak.1 / oak.0 * spruce.0);
        for (h, _, stem, tree) in [&oak, &birch, &spruce] {
            assert!((5.0..19.0).contains(h), "{h}");
            // Open-grown trees: stems are 1/25 to 1/100 of the height, birches the thinnest.
            assert!((25.0..120.0).contains(&(h / stem)), "{h} {stem}");
            assert!(tree.joints.iter().enumerate().skip(1).all(|(i, j)| (j.parent as usize) < i));
        }
    }

    #[test]
    fn stems_carry_the_area_of_their_branches() {
        let t = Tree::grown(Species::OAK, Vec3::ZERO, 5, 14);
        for (i, j) in t.joints.iter().enumerate() {
            let above: f32 = t.joints.iter().filter(|c| c.parent == i as u32).map(|c| c.radius.powf(2.15)).sum();
            assert!(j.radius.powf(2.15) >= above * 0.999);
        }
    }

    #[test]
    fn shade_bad_years_and_neighbors_hold_trees_back() {
        let grow = |year: f32, light: f32| {
            let mut t = Tree::new(Species::BIRCH, Vec3::ZERO, 4);
            for _ in 0..15 {
                t.grow(year, &|_| light);
            }
            t
        };
        let (good, dry, shaded) = (grow(1.0, 1.0), grow(0.5, 1.0), grow(1.0, 0.45));
        assert!(dry.wood_mass() < 0.5 * good.wood_mass() && shaded.wood_mass() < 0.5 * good.wood_mass());
        // Light from one side only draws the crown over.
        let mut t = Tree::new(Species::OAK, Vec3::ZERO, 4);
        for _ in 0..18 {
            t.grow(1.0, &|p| if p.x > 0.0 { 1.0 } else { (1.0 + p.x * 0.6).clamp(0.05, 1.0) });
        }
        let lean: f32 = t.joints.iter().map(|j| j.end.x).sum::<f32>() / t.joints.len() as f32;
        assert!(lean > 0.3, "{lean}");
        // A dry year leaves a narrow ring.
        let mut t = Tree::grown(Species::OAK, Vec3::ZERO, 4, 14);
        t.grow(0.15, &|_| 1.0);
        let last = t.rings.len() - 1;
        assert!(t.rings[last] < 0.6 * t.rings[last - 1], "{:?}", t.rings);
    }
}
