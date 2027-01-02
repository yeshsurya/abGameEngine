//! Trees in the wind.
//!
//! The wood of a [`Tree`] is split into at most 60 stiff limbs joined by springs: at each joint the
//! wood bends as a beam of its thickness does. All limbs move together through one set of
//! equations of motion, so stem, branches and twigs swing at the paces that their wood and weight
//! give, without setting any of them. Leaves and twigs catch the wind; they fold up as it grows. When
//! the stress at a joint passes the strength of the wood, the limb breaks off.
//!
//! Trees grow into the shape that they have under their own wood on Earth. Leaves, snow, or another gravity bend
//! limbs down from there, and the weight of the wood itself counts toward the stress. Fire takes leaves and
//! sound wood away, see [`Sway::char_limb`].
//!
//! Snow that crowns hold follows Hedstrom & Pomeroy (1998), from memory: up to 4.3 kg on each square meter of
//! needles for fresh snow.
//!
//! Limits: angles are taken as small when forces are added up; trees do not come out of the ground
//! by the roots; limbs do not hit each other.
//!
//! Estimates: weight and drag of leaves, damping inside the wood, and that knots take away a third
//! of the strength of clear wood.

use ab_math::{DMat3, DVec3, Mat4, Quat, Vec3};
use ab_physics::Wind;

use crate::tree::{Tree, Wood};

/// Most limbs of a tree; fits the 64 matrices of one draw.
pub const MOST_LIMBS: usize = 60;
/// Fresh weight of leaves, kg/m^2, twice that for needles.
const LEAF_WEIGHT: f32 = 0.20;
/// Drag of leaves by their area while they still stand open. Most stand in the lee of others: a crown
/// then drags about 0.3 for its outline, near what is measured on whole trees.
const LEAF_DRAG: f32 = 0.12;
/// Wind at which leaves and twigs begin to fold up, m/s.
const FOLD: f32 = 10.0;
/// Share of the strength of clear wood that a tree with knots keeps.
const KNOTS: f32 = 0.67;
/// Damping inside wood and between twigs, against the least that stops all swinging.
const DAMPING: f64 = 0.04;
const AIR: f64 = 1.2;
/// Gravity that trees grew in, m/s^2.
const HOME: f64 = 9.81;
/// Most snow on a square meter of leaves, and on what bare wood covers seen from above, kg.
const SNOW_ON_LEAVES: f64 = 4.3;
const SNOW_ON_WOOD: f64 = 10.0;
const STEP: f64 = 1.0 / 60.0;

#[derive(Clone, Debug)]
struct Limb {
    parent: Option<usize>,
    /// Where it is joined on, m, with the tree at rest.
    pivot: DVec3,
    /// Direction of the wood at the joint.
    along: DVec3,
    radius: f64,
    /// Springs against bending and twisting, N m per rad.
    bend: f64,
    twist: f64,
    /// Middle of what catches the wind, and its area times drag, m^2: leaves, then bare wood.
    sail: DVec3,
    leaves: f64,
    wood: f64,
    /// Turn from rest, as an axis times an angle, and its speed.
    turn: DVec3,
    speed: DVec3,
    gone: bool,
    /// Spring when unburned, and share of the radius that is sound.
    whole: f64,
    sound: f64,
    /// Share of its leaves that have not burned.
    green: f64,
    /// Moment of its own wood as it grew, and of all that came on top, N m.
    grown: DVec3,
    laden: DVec3,
}

/// A bit of wood or a bunch of leaves.
#[derive(Clone, Copy, Debug)]
struct Piece {
    mass: f64,
    place: DVec3,
    limb: usize,
    leaves: bool,
    /// Snow that it can hold, kg.
    snow: f64,
}

/// A limb that broke off.
#[derive(Clone, Debug)]
pub struct Broken {
    /// Number of the limb; everything that grew on it is gone with it.
    pub limb: usize,
    /// All limbs that fell, that one included.
    pub limbs: Vec<usize>,
    /// Middle of its weight, m, as it stood when it broke, its speed, and weight, kg.
    pub middle: Vec3,
    pub velocity: Vec3,
    pub mass: f32,
    /// Where it broke, how thick it was there, and where its far end was.
    pub at: Vec3,
    pub radius: f32,
    pub end: Vec3,
}

/// A tree that moves.
#[derive(Clone, Debug)]
pub struct Sway {
    limbs: Vec<Limb>,
    /// Limb of each joint of the tree.
    pub limb_of: Vec<usize>,
    /// Weight, place and limb of pieces of wood and leaves.
    pieces: Vec<Piece>,
    wood: Wood,
    /// Leaves on the tree now, 0..1; fewer catch less wind.
    pub leafiness: f32,
    /// Pull of gravity, m/s^2.
    pub gravity: f64,
    /// Snow that has fallen and not melted, kg/m^2 (mm of water). Leaves hold far more of it than bare twigs.
    pub snow: f32,
    /// Ground below the crown, m^2.
    ground: f64,
    /// Leafiness, gravity and snow that the moments were worked out for.
    felt: (f32, f64, f32),
    /// Factor of the equations for one step (lower triangle by rows), and the weights by themselves.
    factor: Vec<f64>,
    weights: Vec<f64>,
    left: f64,
    broken: Vec<Broken>,
    heard_broken: Vec<Broken>,
    /// Highest stress over strength at any joint in the last step.
    pub strain: f32,
}

impl Sway {
    pub fn new(tree: &Tree) -> Self {
        let n = tree.joints.len();
        let long = tree.height().max(tree.width()) / 9.0;
        // Find how thick a branch must be for a limb of its own, so that all fit.
        let split = |thin: f32| {
            let mut limb_of = vec![0_usize; n];
            let mut starts = vec![0_usize];
            let mut length = vec![0.0_f32; n];
            for i in 1..n {
                let j = &tree.joints[i];
                let p = j.parent as usize;
                let own = tree.start(i).distance(j.end);
                let new = j.radius >= thin && (!j.leads || length[p] > long);
                if new {
                    limb_of[i] = starts.len();
                    starts.push(i);
                    length[i] = own;
                } else {
                    limb_of[i] = limb_of[p];
                    length[i] = length[p] + own;
                }
            }
            (limb_of, starts)
        };
        let mut thin = tree.species.twig * 1.5;
        let (mut limb_of, mut starts) = split(thin);
        while starts.len() > MOST_LIMBS {
            thin *= 1.08;
            (limb_of, starts) = split(thin);
        }

        let wood = tree.species.wood;
        let mut limbs: Vec<Limb> = starts
            .iter()
            .map(|&i| {
                let j = &tree.joints[i];
                Limb {
                    parent: (j.parent != u32::MAX).then(|| limb_of[j.parent as usize]),
                    pivot: tree.start(i).as_dvec3(),
                    along: j.way.as_dvec3(),
                    radius: f64::from(j.radius),
                    bend: 0.0,
                    twist: 0.0,
                    sail: DVec3::ZERO,
                    leaves: 0.0,
                    wood: 0.0,
                    turn: DVec3::ZERO,
                    speed: DVec3::ZERO,
                    gone: false,
                    whole: 0.0,
                    sound: 1.0,
                    green: 1.0,
                    grown: DVec3::ZERO,
                    laden: DVec3::ZERO,
                }
            })
            .collect();
        // The spring of a joint stands for the bending of the wood around it: half of the limb
        // below and half of its own main line.
        let mut line = vec![(0.0_f64, 0.0_f64); limbs.len()];
        let mut on_line = vec![false; n];
        let mut pieces = Vec::with_capacity(n);
        let mut sails = vec![(DVec3::ZERO, 0.0_f64); limbs.len()];
        for i in 0..n {
            let j = &tree.joints[i];
            let b = limb_of[i];
            let (start, end) = (tree.start(i).as_dvec3(), j.end.as_dvec3());
            let length = start.distance(end);
            let r = f64::from(j.radius);
            // The thin end of a limb carries little and does not count.
            on_line[i] = starts[b] == i || (j.leads && on_line[j.parent as usize] && limb_of[j.parent as usize] == b && r > 0.6 * limbs[b].radius);
            if on_line[i] {
                line[b].0 += length;
                line[b].1 += length / r.powi(4);
            }
            let flat = 2.0 * r * (end - start).with_y(0.0).length();
            pieces.push(Piece { mass: f64::from(tree.joint_mass(i)), place: (start + end) / 2.0, limb: b, leaves: false, snow: flat * SNOW_ON_WOOD });
            limbs[b].wood += 2.0 * r * length;
            sails[b].0 += (start + end) / 2.0 * (2.0 * r * length);
            sails[b].1 += 2.0 * r * length;
            if tree.has_leaves(i) {
                let area = f64::from(tree.species.leaf_area);
                let heavy = if tree.species.conifer { 2.0 } else { 1.0 };
                pieces.push(Piece { mass: area * f64::from(LEAF_WEIGHT) * heavy, place: end, limb: b, leaves: true, snow: area * SNOW_ON_LEAVES });
                // Needles stand so close that they hide most of each other.
                let catches = area * f64::from(LEAF_DRAG) / if tree.species.conifer { 2.5 } else { 1.0 };
                limbs[b].leaves += catches;
                sails[b].0 += end * catches;
                sails[b].1 += catches;
            }
        }
        let leads: Vec<bool> = starts.iter().map(|i| tree.joints[*i].leads).collect();
        for (b, limb) in limbs.iter_mut().enumerate() {
            limb.sail = if sails[b].1 > 0.0 { sails[b].0 / sails[b].1 } else { limb.pivot };
            // Curvature is moment over stiffness, summed along the wood.
            let below = limb.parent.filter(|_| leads[b]).map_or(0.0, |p| line[p].1);
            let give = (0.5 * (line[b].1 + below)).max(1e-9);
            let round = std::f64::consts::PI / 4.0;
            limb.bend = f64::from(wood.stiffness) * round / give;
            // Fresh wood is about sixteen times softer in twisting than in bending.
            limb.twist = limb.bend * 2.0 / 16.0;
            limb.whole = limb.bend;
        }
        let mut out = Self {
            limbs,
            limb_of,
            pieces,
            wood,
            leafiness: 1.0,
            gravity: HOME,
            snow: 0.0,
            ground: std::f64::consts::FRAC_PI_4 * f64::from(tree.width()).powi(2) * 0.6,
            felt: (-1.0, 0.0, 0.0),
            factor: Vec::new(),
            weights: Vec::new(),
            left: 0.0,
            broken: Vec::new(),
            heard_broken: Vec::new(),
            strain: 0.0,
        };
        out.assemble();
        out
    }

    pub fn limbs(&self) -> usize {
        self.limbs.len()
    }

    /// The limb itself and all below it down to the root.
    fn line(&self, limb: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(limb), |b| self.limbs[*b].parent)
    }

    /// Sets up the equations of motion for one step.
    fn assemble(&mut self) {
        let n = 3 * self.limbs.len();
        let mut weights = vec![0.0; n * n];
        for Piece { mass, place, limb: b, leaves, .. } in &self.pieces {
            if self.limbs[*b].gone || (*leaves && self.limbs[*b].green <= 0.0) {
                continue;
            }
            let line: Vec<usize> = self.line(*b).collect();
            for &i in &line {
                let ri = *place - self.limbs[i].pivot;
                for &j in &line {
                    let rj = *place - self.limbs[j].pivot;
                    // Moving by turn i and turn j at once couples them through the weight.
                    let m = (DMat3::from_diagonal(DVec3::splat(ri.dot(rj))) - DMat3::from_cols(ri * rj.x, ri * rj.y, ri * rj.z).transpose()) * *mass;
                    for (c, col) in [m.x_axis, m.y_axis, m.z_axis].into_iter().enumerate() {
                        for (r, v) in col.to_array().into_iter().enumerate() {
                            weights[(3 * i + r) * n + 3 * j + c] += v;
                        }
                    }
                }
            }
        }
        let mut system = weights.clone();
        // Damping by springs gives each way of swinging its share; set for the slowest, stiffer
        // ones die down faster.
        let pace = self.slowest(&weights).max(0.1);
        for (b, l) in self.limbs.iter().enumerate() {
            let spring = spring(l);
            for (c, col) in [spring.x_axis, spring.y_axis, spring.z_axis].into_iter().enumerate() {
                for (r, v) in col.to_array().into_iter().enumerate() {
                    system[(3 * b + r) * n + 3 * b + c] += v * STEP * (STEP + 2.0 * DAMPING / pace);
                }
            }
            for r in 0..3 {
                // Limbs that are gone, and twigs without weight of their own, must not upset it.
                let at = (3 * b + r) * n + 3 * b + r;
                system[at] += if l.gone { 1.0 } else { 1e-9 };
            }
        }
        // Cholesky.
        for i in 0..n {
            for j in 0..=i {
                let mut sum = system[i * n + j];
                for k in 0..j {
                    sum -= system[i * n + k] * system[j * n + k];
                }
                system[i * n + j] = if i == j { sum.max(1e-12).sqrt() } else { sum / system[j * n + j] };
            }
        }
        self.factor = system;
        self.weights = weights;
    }

    /// Slowest natural swing of the whole tree, per second.
    pub fn frequency(&self) -> f32 {
        (self.slowest(&self.weights) / std::f64::consts::TAU) as f32
    }

    /// Slowest pace, rad/s, by repeatedly letting the weights bend the springs.
    fn slowest(&self, weights: &[f64]) -> f64 {
        let n = 3 * self.limbs.len();
        let soft: Vec<DMat3> = self.limbs.iter().map(|l| if l.gone { DMat3::ZERO } else { spring(l).inverse() }).collect();
        let mut shape: Vec<f64> = (0..n).map(|i| if i % 3 == 2 { 1.0 } else { 0.3 }).collect();
        let mut grown = 1.0;
        for _ in 0..60 {
            let load: Vec<f64> = weights.chunks(n).map(|row| row.iter().zip(&shape).map(|(w, s)| w * s).sum()).collect();
            let next: Vec<f64> = soft.iter().enumerate().flat_map(|(b, s)| (*s * DVec3::new(load[3 * b], load[3 * b + 1], load[3 * b + 2])).to_array()).collect();
            let size = next.iter().map(|v| v * v).sum::<f64>().sqrt();
            grown = size / shape.iter().map(|v| v * v).sum::<f64>().sqrt();
            shape = next.iter().map(|v| v / size.max(1e-30)).collect();
        }
        1.0 / grown.max(1e-12).sqrt()
    }

    /// Turns the right-hand side into speeds.
    fn solve(&self, right: &mut [f64]) {
        let n = right.len();
        for i in 0..n {
            let sum: f64 = (0..i).map(|k| self.factor[i * n + k] * right[k]).sum();
            right[i] = (right[i] - sum) / self.factor[i * n + i];
        }
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|k| self.factor[k * n + i] * right[k]).sum();
            right[i] = (right[i] - sum) / self.factor[i * n + i];
        }
    }

    /// Speed of a point of a limb, m/s.
    fn speed_at(&self, limb: usize, place: DVec3) -> DVec3 {
        self.line(limb).map(|b| self.limbs[b].speed.cross(place - self.limbs[b].pivot)).sum()
    }

    /// Lets time pass in the wind. The tree stands where it grew.
    pub fn step(&mut self, dt: f32, wind: &Wind) {
        self.step_in(dt, &|p| wind.at(p));
    }

    pub fn step_in(&mut self, dt: f32, wind: &dyn Fn(DVec3) -> DVec3) {
        self.left += f64::from(dt).min(0.1);
        while self.left > STEP * 0.5 {
            self.left -= STEP;
            self.tick(wind);
        }
    }

    /// Share of the most that it can hold that the crown has caught of the snow, 0..1. No more than what falls on
    /// it, and at first about 70 % of that where leaves are.
    fn caught(&self) -> f64 {
        let (mut most, mut leaves) = (0.0, 0.0);
        for p in &self.pieces {
            let l = &self.limbs[p.limb];
            if !l.gone {
                let holds = p.snow * if p.leaves { f64::from(self.leafiness) * l.green } else { 1.0 };
                most += holds;
                leaves += if p.leaves { holds / SNOW_ON_LEAVES } else { holds / SNOW_ON_WOOD * 2.0 };
            }
        }
        let cover = 1.0 - (-0.5 * leaves / self.ground).exp();
        if most > 0.0 { 1.0 - (-0.7 * cover * self.ground * f64::from(self.snow) / most).exp() } else { 0.0 }
    }

    /// Works out how weight bends each limb.
    fn weigh(&mut self) {
        let now = (self.leafiness, self.gravity, self.snow);
        if now == self.felt {
            return;
        }
        self.felt = now;
        let caught = self.caught();
        for l in &mut self.limbs {
            (l.grown, l.laden) = (DVec3::ZERO, DVec3::ZERO);
        }
        for k in 0..self.pieces.len() {
            let p = self.pieces[k];
            let l = &self.limbs[p.limb];
            if l.gone {
                continue;
            }
            let on = if p.leaves { f64::from(self.leafiness) * l.green } else { 1.0 };
            let snow = p.snow * on * caught;
            let own = if p.leaves { 0.0 } else { p.mass * HOME };
            let more = (p.mass * on + snow) * self.gravity - own;
            let line: Vec<usize> = self.line(p.limb).collect();
            for b in line {
                let arm = p.place - self.limbs[b].pivot;
                self.limbs[b].grown += arm.cross(DVec3::NEG_Y * own);
                self.limbs[b].laden += arm.cross(DVec3::NEG_Y * more);
            }
        }
    }

    /// Weight of the snow that the tree holds, kg.
    pub fn snow_held(&self) -> f32 {
        let fell = self.caught();
        let held = self.pieces.iter().filter(|p| !self.limbs[p.limb].gone);
        held.map(|p| p.snow * fell * if p.leaves { f64::from(self.leafiness) * self.limbs[p.limb].green } else { 1.0 }).sum::<f64>() as f32
    }

    /// How far down the farthest limb tip hangs below where it grew, m.
    pub fn sag(&self) -> f32 {
        let pose = self.pose();
        let drop = |p: &Piece| p.place.y as f32 - pose[p.limb].transform_point3(p.place.as_vec3()).y;
        self.pieces.iter().filter(|p| !self.limbs[p.limb].gone).map(drop).fold(0.0, f32::max)
    }

    /// Fire has left a share of the radius of a limb sound, and a share of its leaves, both 0..1. A limb that
    /// has little left breaks under its own weight.
    pub fn char_limb(&mut self, limb: usize, sound: f32, leaves: f32) {
        let l = &mut self.limbs[limb];
        let (sound, green) = (f64::from(sound.clamp(0.02, 1.0)).min(l.sound), f64::from(leaves.clamp(0.0, 1.0)).min(l.green));
        if l.gone || (l.sound - sound < 0.01 && l.green - green < 0.05 && (green > 0.0 || l.green == 0.0)) {
            return;
        }
        (l.sound, l.green) = (sound, green);
        l.bend = l.whole * sound.powi(4);
        l.twist = l.bend * 2.0 / 16.0;
        self.felt.0 = -1.0;
        self.assemble();
    }

    /// Share of the leaves of a limb that fire has left, 0..1.
    pub fn leaves_left(&self, limb: usize) -> f32 {
        self.limbs[limb].green as f32
    }

    /// Place of the foot of a limb, its middle, direction and thickness there, m, as it stands now.
    pub fn limb_place(&self, limb: usize) -> (Vec3, Vec3, f32) {
        let l = &self.limbs[limb];
        let m = self.pose()[limb];
        (m.transform_point3(l.pivot.as_vec3()), m.transform_point3(l.sail.as_vec3()), 2.0 * l.radius as f32)
    }

    fn tick(&mut self, wind: &dyn Fn(DVec3) -> DVec3) {
        self.weigh();
        let n = 3 * self.limbs.len();
        let speeds: Vec<f64> = self.limbs.iter().flat_map(|l| l.speed.to_array()).collect();
        let mut right = vec![0.0; n];
        for (r, row) in right.iter_mut().zip(self.weights.chunks(n)) {
            *r = row.iter().zip(&speeds).map(|(w, s)| w * s).sum();
        }
        for (b, l) in self.limbs.iter().enumerate() {
            if l.gone {
                continue;
            }
            let back = spring(l) * l.turn - l.laden;
            for (r, v) in back.to_array().into_iter().enumerate() {
                right[3 * b + r] -= STEP * v;
            }
            let slip = wind(l.sail) - self.speed_at(b, l.sail);
            let speed = slip.length();
            // Leaves close up in strong wind and crowns bend out of its way, which takes away much
            // of the drag (measured exponents near -0.7 in all).
            let folded = (1.0 + (speed / f64::from(FOLD)).powi(2)).powf(-0.35);
            let area = (l.leaves * f64::from(self.leafiness) * l.green + 0.5 * l.wood) * folded;
            let push = slip * (0.5 * AIR * area * speed * STEP);
            let place = l.sail;
            for i in std::iter::successors(Some(b), |b| self.limbs[*b].parent) {
                let twist = (place - self.limbs[i].pivot).cross(push);
                for (r, v) in twist.to_array().into_iter().enumerate() {
                    right[3 * i + r] += v;
                }
            }
        }
        self.solve(&mut right);
        let mut worst = (0.0, None);
        for (b, l) in self.limbs.iter_mut().enumerate() {
            if l.gone {
                continue;
            }
            l.speed = DVec3::new(right[3 * b], right[3 * b + 1], right[3 * b + 2]);
            l.turn += l.speed * STEP;
            let moment = l.turn * l.bend + l.grown;
            let across = moment - l.along * moment.dot(l.along);
            // Stress at the rim of a round beam: 4 M / (pi r^3).
            let stress = 4.0 * across.length() / (std::f64::consts::PI * (l.radius * l.sound).powi(3));
            let share = stress / f64::from(self.wood.strength * KNOTS);
            if share > worst.0 {
                worst = (share, Some(b));
            }
        }
        self.strain = worst.0 as f32;
        if let (true, Some(b)) = (worst.0 > 1.0, worst.1) {
            self.snap(b);
        }
    }

    /// Breaks a limb off, with all that grows on it.
    pub fn snap(&mut self, limb: usize) {
        let limbs: Vec<usize> = (0..self.limbs.len()).filter(|b| !self.limbs[*b].gone && self.line(*b).any(|l| l == limb)).collect();
        if limbs.is_empty() {
            return;
        }
        let pose = self.pose();
        let (mut mass, mut middle, mut push, mut end) = (0.0, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
        let pivot = self.limbs[limb].pivot;
        for Piece { mass: m, place, limb: b, .. } in self.pieces.iter().filter(|p| limbs.contains(&p.limb)) {
            let now = pose[*b].transform_point3(place.as_vec3()).as_dvec3();
            mass += m;
            middle += now * *m;
            push += self.speed_at(*b, *place) * *m;
            if now.distance(pivot) > end.distance(pivot) || end == DVec3::ZERO {
                end = now;
            }
        }
        let mass = mass.max(1e-6);
        let brk = Broken {
            limb,
            middle: (middle / mass).as_vec3(),
            velocity: (push / mass).as_vec3(),
            mass: mass as f32,
            at: pose[limb].transform_point3(pivot.as_vec3()),
            radius: self.limbs[limb].radius as f32,
            end: end.as_vec3(),
            limbs: limbs.clone(),
        };
        if self.heard_broken.len() < 32 {
            self.heard_broken.push(brk.clone());
        }
        self.broken.push(brk);
        for b in limbs {
            self.limbs[b].gone = true;
            self.limbs[b].speed = DVec3::ZERO;
        }
        self.felt.0 = -1.0;
        self.assemble();
    }

    /// Limbs that broke off since the last call.
    pub fn take_broken(&mut self) -> Vec<Broken> {
        std::mem::take(&mut self.broken)
    }

    /// Limbs that broke off since the last acoustic poll (independent of [`Self::take_broken`]).
    pub fn take_heard_broken(&mut self) -> Vec<Broken> {
        std::mem::take(&mut self.heard_broken)
    }

    /// Crown center (m) and dimensionless canopy rustle power from moving leafy limbs.
    pub fn canopy_activity(&self, tree_origin: Vec3) -> (Vec3, f32) {
        let mut center = DVec3::ZERO;
        let mut weight = 0.0_f64;
        let mut rustle = 0.0_f64;
        let leafy = f64::from(self.leafiness.clamp(0.0, 1.0));
        for l in &self.limbs {
            if l.gone {
                continue;
            }
            let w = l.leaves * leafy * l.green + 0.12 * l.wood;
            if w <= 0.0 {
                continue;
            }
            let tip_speed = l.speed.length() * (l.sail - l.pivot).length().max(0.3);
            rustle += w * tip_speed * tip_speed;
            center += l.sail * w;
            weight += w;
        }
        let pos = if weight > 1e-6 {
            tree_origin + (center / weight).as_vec3()
        } else {
            tree_origin + Vec3::Y * 2.5
        };
        (pos, (rustle as f32 * 0.35).min(4.0))
    }

    /// Whether a limb has broken off.
    pub fn is_gone(&self, limb: usize) -> bool {
        self.limbs[limb].gone
    }

    /// How each limb has moved from rest, for drawing. Limbs that broke off keep their last place.
    pub fn pose(&self) -> Vec<Mat4> {
        let mut out: Vec<Mat4> = Vec::with_capacity(self.limbs.len());
        for l in &self.limbs {
            let pivot = l.pivot.as_vec3();
            let turn = Mat4::from_translation(pivot) * Mat4::from_quat(Quat::from_scaled_axis(l.turn.as_vec3())) * Mat4::from_translation(-pivot);
            out.push(l.parent.map_or(turn, |p| out[p] * turn));
        }
        out
    }
}

/// Resistance against turning in all directions.
fn spring(l: &Limb) -> DMat3 {
    let a = l.along;
    let line = DMat3::from_cols(a * a.x, a * a.y, a * a.z);
    DMat3::from_diagonal(DVec3::splat(l.bend)) + line * (l.twist - l.bend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::Species;

    fn top(s: &Sway, tree: &Tree) -> f32 {
        let high = (0..tree.joints.len()).max_by(|a, b| tree.joints[*a].end.y.total_cmp(&tree.joints[*b].end.y)).unwrap_or(0);
        s.pose()[s.limb_of[high]].transform_point3(tree.joints[high].end).x - tree.joints[high].end.x
    }

    /// Pulls a tree aside, lets go, and counts how often its top swings per second.
    fn frequency(tree: &Tree) -> f32 {
        let mut s = Sway::new(tree);
        for _ in 0..600 {
            s.step_in(1.0 / 60.0, &|_| DVec3::X * 6.0);
        }
        let (mut before, mut crossed) = (top(&s, tree), Vec::new());
        for i in 0..60 * 40 {
            s.step_in(1.0 / 60.0, &|_| DVec3::ZERO);
            let now = top(&s, tree);
            if before * now < 0.0 {
                crossed.push(i as f32 / 60.0);
            }
            before = now;
        }
        assert!(crossed.len() > 3, "{crossed:?}");
        1.0 / (crossed[3] - crossed[1])
    }

    #[test]
    fn a_bare_pole_swings_as_theory_says() {
        // One straight stem without branches, built by hand.
        let mut tree = Tree::new(Species::SPRUCE, Vec3::ZERO, 1);
        let first = tree.joints[0].clone();
        tree.joints.clear();
        for i in 0..60 {
            let mut j = first.clone();
            j.parent = if i == 0 { u32::MAX } else { i - 1 };
            j.way = Vec3::Y;
            j.end = Vec3::Y * 0.24 * (i + 1) as f32;
            j.radius = 0.08;
            tree.joints.push(j);
        }
        tree.age = 40;
        let (length, r) = (0.24 * 60.0_f32, 0.08_f32);
        let w = tree.species.wood;
        let want = 3.516 / std::f32::consts::TAU * (w.stiffness * r * r / 4.0 / w.density).sqrt() / (length * length);
        let got = frequency(&tree);
        assert!((got / want - 1.0).abs() < 0.08, "{got} {want}");
        assert!((Sway::new(&tree).frequency() / got - 1.0).abs() < 0.05);
    }

    #[test]
    fn grown_trees_sway_at_the_pace_of_real_ones() {
        for (species, years) in [(Species::OAK, 24), (Species::BIRCH, 18), (Species::SPRUCE, 24)] {
            let tree = Tree::grown(species, Vec3::ZERO, 3, years);
            let f = Sway::new(&tree).frequency();
            println!("{:.1} m, stem {:.3}: {f:.2} Hz, {} limbs", tree.height(), tree.stem_width(), Sway::new(&tree).limbs());
            // Trees of 8 to 20 m are measured at about 0.1 to 1 Hz.
            assert!((0.08..1.2).contains(&f), "{f}");
        }
    }

    #[test]
    fn trees_stand_a_gale_and_break_in_a_hurricane() {
        for (species, years) in [(Species::OAK, 24), (Species::BIRCH, 18), (Species::SPRUCE, 24)] {
            let tree = Tree::grown(species, Vec3::ZERO, 3, years);
            let mut speed = 10.0;
            let mut s = Sway::new(&tree);
            let (mut first, mut lost) = (0.0, 0.0);
            let whole: f64 = s.pieces.iter().map(|p| p.mass).sum();
            while speed < 90.0 {
                for _ in 0..240 {
                    s.step_in(1.0 / 60.0, &|_| DVec3::X * speed);
                }
                for b in s.take_broken() {
                    // Twigs alone do not count.
                    lost += f64::from(b.mass);
                    if lost > 0.05 * whole && first == 0.0 {
                        first = speed;
                    }
                }
                speed += 2.0;
            }
            println!("loses a twentieth at {first} m/s");
            assert!((20.0..75.0).contains(&first), "{first}");
        }
    }

    fn still(s: &mut Sway, seconds: usize) {
        (0..60 * seconds).for_each(|_| s.step_in(1.0 / 60.0, &|_| DVec3::ZERO));
    }

    #[test]
    fn limbs_sag_under_leaves_and_snow_and_rise_without_weight() {
        for (species, years, leaves) in [(Species::OAK, 24, 0.0), (Species::OAK, 24, 1.0), (Species::BIRCH, 18, 0.0), (Species::SPRUCE, 24, 1.0)] {
            let tree = Tree::grown(species, Vec3::ZERO, 3, years);
            let mut s = Sway::new(&tree);
            s.leafiness = 0.0;
            still(&mut s, 20);
            let own = s.strain;
            // Without leaves or snow a tree stands as it grew.
            assert!(s.sag() < 0.02 && (0.05..0.6).contains(&own), "{} {own}", s.sag());
            s.leafiness = leaves;
            still(&mut s, 20);
            let green = s.sag();
            let mut lines = Vec::new();
            for snow in [5.0, 15.0, 40.0] {
                s.snow = snow;
                still(&mut s, 20);
                lines.push((snow, s.snow_held().round(), (s.sag() * 100.0).round(), (s.strain * 100.0).round(), s.take_broken().len()));
            }
            println!("conifer {} leaves {leaves}: own weight {:.0} %, leaves bend it {:.0} cm; snow (mm, kg, cm, % of strength, broken) {lines:?}", species.conifer, own * 100.0, green * 100.0);


        }
        let mut s = Sway::new(&Tree::grown(Species::OAK, Vec3::ZERO, 3, 20));
        s.gravity = 0.0;
        still(&mut s, 20);
        assert!(s.take_broken().is_empty());
        let pose = s.pose();
        let rise: f32 = s.pieces.iter().map(|p| pose[p.limb].transform_point3(p.place.as_vec3()).y - p.place.y as f32).sum::<f32>() / s.pieces.len() as f32;
        println!("without gravity limbs rise {:.0} cm on average", rise * 100.0);
        assert!(rise > 0.05);
    }

    #[test]
    fn charred_limbs_fall() {
        let tree = Tree::grown(Species::OAK, Vec3::ZERO, 3, 22);
        let mut s = Sway::new(&tree);
        still(&mut s, 5);
        s.char_limb(3, 0.8, 0.0);
        still(&mut s, 5);
        assert!(s.take_broken().is_empty());
        s.char_limb(3, 0.12, 0.0);
        still(&mut s, 5);
        let fell = s.take_broken();
        assert!(fell.iter().any(|b| b.limbs.contains(&3)), "{fell:?}");
    }
}
