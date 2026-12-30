//! Hill-type muscles with elastic tendons, following real attachment paths.
//!
//! Each [`Muscle`] is a fiber in series with a tendon, running along points on the bones. Fibers
//! pull according to activation, length and speed; tendons stretch; both pull on every joint the
//! path crosses. Muscles that cross two joints, such as the hamstrings, couple them the way they
//! do in people.
//!
//! Sources: muscle parameters and paths from two OpenSim models (credits in `muscle_data.rs`).
//! Fiber and tendon curves from Thelen (2003), *J. Biomech. Eng.* 125, with that model's
//! constants; 10 ms activation and 40 ms deactivation times.
//!
//! The set covers hips, knees, ankles, the lower trunk and the elbows: 104 muscle units. Shoulders,
//! wrists, neck and fingers have none.

use ab_math::{Mat4, Quat, Vec3};

use crate::composition::BodyComposition;
use crate::humanoid::{BodyProfile, HumanBone, Humanoid, Side};
use crate::muscle_data::{Point, Site, KNEE_SLIDE, MUSCLES};
use crate::skeleton::Pose;

/// Fastest shortening, in optimal fiber lengths per second.
pub const MAX_VELOCITY: f32 = 10.0;
/// Tendon stretch at peak isometric force.
pub const TENDON_STRAIN: f32 = 0.033;
/// Resting activation; muscles are never fully off.
pub const MIN_ACTIVATION: f32 = 0.01;
const DAMPING: f32 = 0.1;
/// Muscle volume from peak force and fiber length, N/m^2. Chosen so the hip extensors reach
/// their measured volume (see the test); strength comes from the peak force itself.
const VOLUME_TENSION: f32 = 2.4e5;

/// Force of a fully active fiber held at `length` (1 = optimal).
pub fn force_length(length: f32) -> f32 {
    (-(length - 1.0).powi(2) / 0.5).exp()
}

/// Force of a stretched resting fiber.
pub fn passive_force(length: f32) -> f32 {
    if length <= 1.0 {
        return 0.0;
    }
    ((4.0 * (length - 1.0) / 0.6).exp() - 1.0) / (4.0_f32.exp() - 1.0)
}

/// Force multiplier at `velocity`: -1 is the fastest shortening, positive is lengthening.
pub fn force_velocity(velocity: f32) -> f32 {
    const CURVATURE: f32 = 0.3;
    const LENGTHENING_LIMIT: f32 = 1.8;
    if velocity <= -1.0 {
        0.0
    } else if velocity <= 0.0 {
        (1.0 + velocity) / (1.0 - velocity / CURVATURE)
    } else {
        // Same slope at zero as the shortening side.
        let reach = LENGTHENING_LIMIT - 1.0;
        1.0 + reach * velocity / (velocity + reach / (1.0 + 1.0 / CURVATURE))
    }
}

/// Tendon force at `strain`, relative to peak isometric muscle force.
pub fn tendon_force(strain: f32) -> f32 {
    const TOE_STRAIN: f32 = 0.609 * TENDON_STRAIN;
    const TOE_FORCE: f32 = 0.33;
    if strain <= 0.0 {
        0.0
    } else if strain <= TOE_STRAIN {
        TOE_FORCE * ((3.0 * strain / TOE_STRAIN).exp() - 1.0) / (3.0_f32.exp() - 1.0)
    } else {
        1.712 / TENDON_STRAIN * (strain - TOE_STRAIN) + TOE_FORCE
    }
}

#[derive(Clone, Copy, Debug)]
struct PathPoint {
    bone: usize,
    local: Vec3,
    /// Joint and flexion range in radians in which the path touches this point.
    gate: Option<(usize, [f32; 2])>,
    /// Knee whose sliding moves this point.
    slides: Option<usize>,
    kneecap: Option<&'static [[f32; 3]; 13]>,
}

/// A muscle or one functional part of a large muscle.
#[derive(Clone, Debug)]
pub struct Muscle {
    pub name: &'static str,
    pub side: Side,
    /// Peak isometric force in N.
    pub max_force: f32,
    /// Fiber length of greatest force, m.
    pub optimal_fiber: f32,
    /// Tendon length at which it starts to pull, m.
    pub tendon_slack: f32,
    /// Angle between fibers and tendon at optimal length, radians.
    pub pennation: f32,
    /// Joints the path crosses, from the trunk outward.
    pub joints: Vec<usize>,
    /// Path length standing at rest, m.
    pub rest_length: f32,
    path: Vec<PathPoint>,
}

impl Muscle {
    /// Muscle belly volume in m^3.
    pub fn volume(&self) -> f32 {
        self.max_force * self.optimal_fiber / VOLUME_TENSION
    }

    /// Outline of the muscle when its path is `length` long: maps 0..1 along the path to a radius
    /// in m and to how much of the cross-section is belly rather than tendon.
    ///
    /// The belly takes up at least 60% of a relaxed path (estimate) and all of its change in length.
    /// Muscles too bulky for that get more; a few whose modeled path is much shorter than the real
    /// muscle, such as the vasti, are still drawn slimmer than their volume.
    pub fn outline(&self, length: f32) -> impl Fn(f32) -> (f32, f32) {
        const TENDON: f32 = 0.0035;
        const SLIMMEST: f32 = 0.6;
        const FULLEST: f32 = 0.92;
        const PLUMP: f32 = 0.13;
        let radius = |belly: f32| (self.volume() / (0.556 * std::f32::consts::PI * belly)).sqrt();
        // Solve radius(belly) = PLUMP * belly for the resting belly.
        let wanted = (self.volume() / (0.556 * std::f32::consts::PI * PLUMP * PLUMP)).cbrt();
        let rest_belly = wanted.clamp(SLIMMEST * self.rest_length, FULLEST * self.rest_length);
        let slimming = (PLUMP * 1.15 * rest_belly / radius(rest_belly)).min(1.0);
        let tendons = self.rest_length - rest_belly;
        let belly = (length - tendons).max(0.25 * length);
        // Upper tendons are shorter than lower ones (estimate).
        let start = 0.3 * (length - belly) / length;
        let span = belly / length;
        // Radius sin(pi t)^0.75 encloses 0.556 pi r^2 per unit length.
        let widest = radius(belly) * slimming;
        move |t| {
            let x = ((t - start) / span).clamp(0.0, 1.0);
            let r = widest * (x * std::f32::consts::PI).sin().max(0.0).powf(0.75);
            (r.max(TENDON.min(widest)), (r / widest * 2.5).min(1.0))
        }
    }

    fn cos_pennation(&self, fiber: f32) -> f32 {
        // Fibers rotate as they shorten, keeping the belly's thickness.
        let s = (self.pennation.sin() / fiber).min(0.98);
        (1.0 - s * s).sqrt()
    }

    /// Force along the tendon, relative to peak, for a normalized fiber length.
    fn tendon_pull(&self, fiber: f32, path_length: f32) -> f32 {
        let along = fiber * self.optimal_fiber * self.cos_pennation(fiber);
        tendon_force((path_length - along) / self.tendon_slack - 1.0)
    }

    /// Fiber length at which fiber and tendon pull equally, and that pull. `dt = None` finds the
    /// resting balance; otherwise the fiber moves from `from` within the time step.
    fn balance(&self, activation: f32, path_length: f32, from: f32, dt: Option<f32>) -> (f32, f32) {
        let excess = |l: f32| {
            let (speed, damping) = match dt {
                Some(dt) => {
                    let v = (l - from) / (dt * MAX_VELOCITY);
                    (v / (0.25 + 0.75 * activation), DAMPING * v)
                }
                None => (0.0, 0.0),
            };
            let fiber = activation * force_length(l) * force_velocity(speed) + passive_force(l) + damping;
            self.tendon_pull(l, path_length) - fiber * self.cos_pennation(l)
        };
        const RANGE: [f32; 2] = [0.2, 2.0];
        let step = dt.map_or(1.0, |dt| dt * MAX_VELOCITY);
        let mut lo = (from - 1.2 * step).max(RANGE[0]);
        let mut hi = (from + 2.0 * step).min(RANGE[1]);
        let (mut g_lo, mut g_hi) = (excess(lo), excess(hi));
        if g_lo < 0.0 {
            lo = RANGE[0];
            g_lo = excess(lo);
        }
        if g_hi > 0.0 {
            hi = RANGE[1];
            g_hi = excess(hi);
        }
        // Outside the physical range the nearest end is the answer.
        let mut l = if g_lo <= 0.0 { lo } else { hi };
        if g_lo > 0.0 && g_hi < 0.0 {
            // False position with the Illinois correction.
            let mut last = 0;
            for _ in 0..40 {
                l = (lo * g_hi - hi * g_lo) / (g_hi - g_lo);
                let g = excess(l);
                if g.abs() < 1e-4 || hi - lo < 1e-7 {
                    break;
                }
                if g > 0.0 {
                    (lo, g_lo) = (l, g);
                    if last == 1 {
                        g_hi *= 0.5;
                    }
                    last = 1;
                } else {
                    (hi, g_hi) = (l, g);
                    if last == -1 {
                        g_lo *= 0.5;
                    }
                    last = -1;
                }
            }
        }
        (l, self.tendon_pull(l, path_length))
    }
}

/// What changes in a muscle over time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuscleState {
    /// Fraction of the muscle that is contracting, 0..1.
    pub activation: f32,
    /// Fiber length over optimal fiber length.
    pub fiber_length: f32,
    /// Pull on the bones in N.
    pub force: f32,
}

/// Where a muscle runs in a pose, and how it pulls on the joints it crosses.
#[derive(Clone, Debug, Default)]
pub struct MusclePath {
    /// World positions from origin to insertion.
    pub points: Vec<Vec3>,
    pub length: f32,
    /// Joint, and the world-space torque on the bone below it per newton of force (meters).
    pub levers: Vec<(usize, Vec3)>,
}

/// Torque wanted about one axis of a joint.
#[derive(Clone, Copy, Debug)]
pub struct TorqueRequest {
    pub joint: usize,
    /// World-space unit axis.
    pub axis: Vec3,
    /// N m on the bone below the joint.
    pub torque: f32,
}

/// All muscles of one body.
#[derive(Clone, Debug)]
pub struct Musculature {
    pub muscles: Vec<Muscle>,
    pub states: Vec<MuscleState>,
    /// Current paths, refreshed by [`Musculature::track`].
    pub paths: Vec<MusclePath>,
}

/// Sizes that scale a path. Lengths in meters.
struct Frame {
    scale: f32,
    thigh: f32,
    shin: f32,
    upper_arm: f32,
}

/// The body the source models describe.
const SOURCE: Frame = Frame {
    scale: 1.0,
    thigh: 0.3958,
    shin: 0.43,
    upper_arm: 0.2904,
};
const SOURCE_STATURE: f32 = 1.80;
const SOURCE_MASS: f32 = 75.0;

impl Frame {
    fn of(body: &Humanoid) -> Self {
        let length = |b: HumanBone| body.segments[b as usize].tip.length();
        Self {
            scale: body.stature / SOURCE_STATURE,
            thigh: length(HumanBone::LeftThigh),
            shin: length(HumanBone::LeftShin),
            upper_arm: length(HumanBone::LeftUpperArm),
        }
    }

    /// Position measured from the hip or shoulder of a straight limb, and the part of it that
    /// belongs to joints above the site.
    fn place(&self, site: Site, [forward, up, out]: [f32; 3]) -> (Vec3, f32) {
        let (offset, up) = match site {
            Site::Pelvis | Site::Trunk | Site::Shoulder => (0.0, up * self.scale),
            Site::Thigh => (0.0, up * self.thigh),
            Site::Shin => (-self.thigh, up * self.shin),
            Site::Foot | Site::Toes => (-self.thigh - self.shin, up * self.scale),
            Site::UpperArm => (0.0, up * self.upper_arm),
            Site::Forearm => (-self.upper_arm, up * self.scale),
        };
        (Vec3::new(out * self.scale, up, forward * self.scale), offset)
    }

    /// Path length with every joint straight.
    fn straight_length(&self, path: &[Point]) -> f32 {
        let points: Vec<Vec3> = path
            .iter()
            .filter_map(|point| match *point {
                Point::Fixed(site, p) => Some(self.place(site, p)),
                Point::Knee(site, p, [lo, hi]) | Point::Hip(site, p, [lo, hi]) => {
                    (lo <= 0.0 && hi >= 0.0).then(|| self.place(site, p))
                }
                Point::Kneecap(table) => Some((
                    Vec3::new(table[0][2], table[0][1], table[0][0]) * self.scale,
                    -self.thigh,
                )),
            })
            .map(|(p, offset)| p + Vec3::Y * offset)
            .collect();
        points.windows(2).map(|w| w[0].distance(w[1])).sum()
    }
}

/// Value and slope per radian of a table with a row for every ten degrees.
fn lookup<const N: usize>(table: &[[f32; N]; 13], radians: f32) -> ([f32; N], [f32; N]) {
    let x = (radians.to_degrees() / 10.0).clamp(0.0, 12.0);
    let i = (x as usize).min(11);
    let t = x - i as f32;
    let row = |i: isize, k: usize| table[i.clamp(0, 12) as usize][k];
    let (mut value, mut slope) = ([0.0; N], [0.0; N]);
    for k in 0..N {
        let i = i as isize;
        let (p1, p2) = (row(i, k), row(i + 1, k));
        // Catmull-Rom, with one-sided slopes at the ends.
        let m1 = if i == 0 { p2 - p1 } else { (p2 - row(i - 1, k)) * 0.5 };
        let m2 = if i == 11 { p2 - p1 } else { (row(i + 2, k) - p1) * 0.5 };
        let (t2, t3) = (t * t, t * t * t);
        value[k] = (2.0 * t3 - 3.0 * t2 + 1.0) * p1
            + (t3 - 2.0 * t2 + t) * m1
            + (3.0 * t2 - 2.0 * t3) * p2
            + (t3 - t2) * m2;
        let per_row = (6.0 * t2 - 6.0 * t) * (p1 - p2)
            + (3.0 * t2 - 4.0 * t + 1.0) * m1
            + (3.0 * t2 - 2.0 * t) * m2;
        let inside = radians.to_degrees() == x * 10.0;
        slope[k] = if inside { per_row * 18.0 / std::f32::consts::PI } else { 0.0 };
    }
    (value, slope)
}

fn site_bone(site: Site, side: Side) -> usize {
    use HumanBone::*;
    match site {
        Site::Pelvis => Hips as usize,
        Site::Trunk => Spine as usize,
        Site::Thigh => side.bone(LeftThigh),
        Site::Shin => side.bone(LeftShin),
        Site::Foot => side.bone(LeftFoot),
        Site::Toes => side.bone(LeftToes),
        Site::Shoulder => side.bone(LeftClavicle),
        Site::UpperArm => side.bone(LeftUpperArm),
        Site::Forearm => side.bone(LeftForearm),
    }
}

impl Musculature {
    /// Builds the muscles of `body`. Fibers and tendons scale with its bones; strength follows its
    /// muscle mass.
    pub fn new(body: &Humanoid) -> Self {
        let frame = Frame::of(body);
        let world = body.skeleton.compute_world_matrices(&body.rest_pose());
        let origin = |bone: usize| world[bone].w_axis.truncate();
        // Peak force goes with cross-section: volume over length.
        let source = BodyComposition::estimate(BodyProfile::Male, SOURCE_STATURE, SOURCE_MASS, 30.0);
        let strength = body.composition.muscle_mass / source.muscle_mass / frame.scale;

        let mut muscles = Vec::new();
        for side in Side::BOTH {
            let knee = side.bone(HumanBone::LeftShin);
            let hip = side.bone(HumanBone::LeftThigh);
            for data in &MUSCLES {
                let arm = matches!(
                    data.path[0],
                    Point::Fixed(Site::Shoulder | Site::UpperArm | Site::Forearm, _)
                );
                let root = origin(if arm { side.bone(HumanBone::LeftUpperArm) } else { hip });
                let mut above_knee = false;
                let mut path = Vec::new();
                for point in data.path {
                    let (site, p, gate) = match *point {
                        Point::Fixed(site, p) => (site, p, None),
                        Point::Knee(site, p, range) => (site, p, Some((knee, range))),
                        Point::Hip(site, p, range) => (site, p, Some((hip, range))),
                        Point::Kneecap(_) => (Site::Shin, [0.0; 3], None),
                    };
                    let bone = site_bone(site, side);
                    above_knee |= site <= Site::Thigh;
                    let (local, offset) = frame.place(site, p);
                    let mirror = Vec3::new(side.sign(), 1.0, 1.0);
                    let at = root + local * mirror + Vec3::Y * offset;
                    path.push(PathPoint {
                        bone,
                        local: at - origin(bone),
                        gate: gate.map(|(j, r)| (j, r.map(f32::to_radians))),
                        slides: (site == Site::Shin && above_knee).then_some(knee),
                        kneecap: match point {
                            Point::Kneecap(table) => Some(table),
                            _ => None,
                        },
                    });
                }
                // Walk from the insertion up to the bone of the origin.
                let mut joints = Vec::new();
                let (first, mut bone) = (path[0].bone, path[path.len() - 1].bone);
                while bone != first {
                    joints.insert(0, bone);
                    bone = body.skeleton.joints[bone].parent.unwrap_or(first);
                }
                let stretch = frame.straight_length(data.path) / SOURCE.straight_length(data.path);
                let [force, fiber, tendon, pennation] = data.parameters;
                muscles.push(Muscle {
                    name: data.name,
                    side,
                    max_force: force * strength,
                    optimal_fiber: fiber * stretch,
                    tendon_slack: tendon * stretch,
                    pennation,
                    joints,
                    rest_length: 0.0,
                    path,
                });
            }
        }
        let mut out = Self {
            states: vec![
                MuscleState {
                    activation: MIN_ACTIVATION,
                    fiber_length: 1.0,
                    force: 0.0,
                };
                muscles.len()
            ],
            paths: vec![MusclePath::default(); muscles.len()],
            muscles,
        };
        out.track(body, &world);
        for (m, p) in out.muscles.iter_mut().zip(&out.paths) {
            m.rest_length = p.length;
        }
        out.settle();
        out
    }

    /// Finds muscles by name on both sides.
    pub fn named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = usize> + 'a {
        (0..self.muscles.len()).filter(move |&i| self.muscles[i].name.starts_with(name))
    }

    /// Lays every muscle along the bones for joint matrices from
    /// [`crate::Skeleton::compute_world_matrices`].
    pub fn track(&mut self, body: &Humanoid, world: &[Mat4]) {
        let flexion = |joint: usize| {
            let parent = body.skeleton.joints[joint].parent.unwrap_or(joint);
            let turn = Quat::from_mat4(&(world[parent].inverse() * world[joint]));
            body.limits[joint].angles(turn).flexion
        };
        let bent = Side::BOTH.map(|side| {
            [HumanBone::LeftThigh, HumanBone::LeftShin].map(|b| flexion(side.bone(b)))
        });
        let scale = body.stature / SOURCE_STATURE;
        // Bone and, for points that slide, movement per radian of knee flexion.
        let mut stops: Vec<(usize, Vec3)> = Vec::new();
        for (muscle, path) in self.muscles.iter().zip(&mut self.paths) {
            let [hip, knee] = bent[usize::from(muscle.side == Side::Right)];
            path.points.clear();
            path.levers.clear();
            stops.clear();
            for p in &muscle.path {
                if let Some((joint, [lo, hi])) = p.gate {
                    let angle = if joint == muscle.side.bone(HumanBone::LeftThigh) { hip } else { knee };
                    if !(lo..=hi).contains(&angle) {
                        continue;
                    }
                }
                let (mut local, mut slope) = (p.local, Vec3::ZERO);
                if let Some(table) = p.kneecap {
                    let ([z, y, x], [dz, dy, dx]) = lookup(table, knee);
                    let mirror = Vec3::new(muscle.side.sign(), 1.0, 1.0) * scale;
                    local = Vec3::new(x, y, z) * mirror;
                    slope = Vec3::new(dx, dy, dz) * mirror;
                }
                if p.slides.is_some() {
                    let ([z, y], [dz, dy]) = lookup(&KNEE_SLIDE, knee);
                    local += Vec3::new(0.0, y, z) * scale;
                    slope += Vec3::new(0.0, dy, dz) * scale;
                }
                path.points.push(world[p.bone].transform_point3(local));
                stops.push((p.bone, world[p.bone].transform_vector3(slope)));
            }
            path.length = path.points.windows(2).map(|w| w[0].distance(w[1])).sum();

            for &joint in &muscle.joints {
                // The segment that crosses the joint carries the pull from one side to the other.
                let depth = |bone: usize| muscle.joints.iter().position(|&j| j == bone).map_or(0, |d| d + 1);
                let own = depth(joint);
                let Some(k) = stops.iter().position(|s| depth(s.0) >= own).filter(|&k| k > 0) else {
                    continue;
                };
                let center = world[joint].w_axis.truncate();
                let pull = (path.points[k - 1] - path.points[k]).normalize_or_zero();
                let mut lever = (path.points[k] - center).cross(pull);
                let limits = &body.limits[joint];
                if limits.abduction == [0.0, 0.0] {
                    // Hinges carry torque about one axis; ligaments take the rest.
                    let parent = body.skeleton.joints[joint].parent.unwrap_or(joint);
                    let axis = world[parent].transform_vector3(limits.flexion_axis);
                    let mut about = lever.dot(axis);
                    // Sliding points shorten the path too.
                    for i in 1..path.points.len() {
                        let d = (path.points[i] - path.points[i - 1]).normalize_or_zero();
                        about -= d.dot(stops[i].1 - stops[i - 1].1);
                    }
                    lever = axis * about;
                }
                path.levers.push((joint, lever));
            }
        }
    }

    /// Puts every fiber at rest for the current paths and activations.
    pub fn settle(&mut self) {
        for ((m, s), p) in self.muscles.iter().zip(&mut self.states).zip(&self.paths) {
            let (fiber, pull) = m.balance(s.activation, p.length, 1.0, None);
            s.fiber_length = fiber;
            s.force = pull * m.max_force;
        }
    }

    /// Advances activation, fibers and tendons toward `excitations` (0..1 per muscle).
    pub fn step(&mut self, excitations: &[f32], dt: f32) {
        for (i, (m, s)) in self.muscles.iter().zip(&mut self.states).enumerate() {
            let wanted = excitations.get(i).copied().unwrap_or(0.0).clamp(MIN_ACTIVATION, 1.0);
            let pace = 0.5 + 1.5 * s.activation;
            let time = if wanted > s.activation { 0.010 * pace } else { 0.040 / pace };
            s.activation += (wanted - s.activation) * (1.0 - (-dt / time).exp());
            let (fiber, pull) = m.balance(s.activation, self.paths[i].length, s.fiber_length, Some(dt));
            s.fiber_length = fiber;
            s.force = pull * m.max_force;
        }
    }

    /// World-space torque of all muscles on the bone below `joint`.
    pub fn joint_torque(&self, joint: usize) -> Vec3 {
        self.states
            .iter()
            .zip(&self.paths)
            .flat_map(|(s, p)| p.levers.iter().filter(|l| l.0 == joint).map(|l| l.1 * s.force))
            .sum()
    }

    /// Excitations that produce the requested torques with the least total effort (sum of squared
    /// activations), or come as close as strength allows.
    pub fn excitations_for(&self, requests: &[TorqueRequest], out: &mut Vec<f32>) {
        let n = self.muscles.len();
        out.clear();
        out.resize(n, 0.0);
        // Torque of each muscle at full activation, per request.
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); requests.len()];
        let mut goals: Vec<f32> = requests.iter().map(|r| r.torque).collect();
        for (i, ((m, s), p)) in self.muscles.iter().zip(&self.states).zip(&self.paths).enumerate() {
            let cos = m.cos_pennation(s.fiber_length);
            let active = m.max_force * force_length(s.fiber_length) * cos;
            let passive = m.max_force * passive_force(s.fiber_length) * cos;
            for (joint, lever) in &p.levers {
                for (r, request) in requests.iter().enumerate().filter(|(_, r)| r.joint == *joint) {
                    let arm = lever.dot(request.axis);
                    goals[r] -= arm * passive;
                    if arm.abs() > 5e-4 {
                        rows[r].push((i, arm * active));
                    }
                }
            }
        }
        let weight: Vec<f32> = rows.iter().map(|row| row.iter().map(|x| x.1 * x.1).sum::<f32>() + 1.0).collect();
        let mut raw = vec![0.0_f32; n];
        for _ in 0..24 {
            for (r, row) in rows.iter().enumerate() {
                let have: f32 = row.iter().map(|&(i, t)| t * raw[i].clamp(MIN_ACTIVATION, 1.0)).sum();
                // Once muscles saturate, the error can no longer shrink; keep the multiplier finite.
                let push = ((goals[r] - have) * 1.4 / weight[r]).clamp(-0.05, 0.05);
                for &(i, t) in row {
                    raw[i] = (raw[i] + push * t).clamp(-3.0, 3.0);
                }
            }
        }
        for (e, r) in out.iter_mut().zip(raw) {
            *e = r.clamp(MIN_ACTIVATION, 1.0);
        }
    }

    /// Greatest steady torque about `axis` (world space, on the bone below `joint`) in `pose`:
    /// every muscle that helps is fully active, the others rest. N m.
    pub fn isometric_torque(&self, body: &Humanoid, pose: &Pose, joint: usize, axis: Vec3) -> f32 {
        let mut trial = self.clone();
        trial.track(body, &body.skeleton.compute_world_matrices(pose));
        for (s, p) in trial.states.iter_mut().zip(&trial.paths) {
            let helps = p.levers.iter().any(|(j, lever)| *j == joint && lever.dot(axis) > 0.0);
            s.activation = if helps { 1.0 } else { MIN_ACTIVATION };
        }
        trial.settle();
        trial.joint_torque(joint).dot(axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::JointAngles;

    fn man() -> Humanoid {
        Humanoid::new(BodyProfile::Male, 1.78, 78.0)
    }

    fn woman() -> Humanoid {
        Humanoid::new(BodyProfile::Female, 1.65, 62.0)
    }

    fn posed(body: &Humanoid, angles: &[(HumanBone, f32)]) -> Pose {
        let mut pose = body.rest_pose();
        for &(bone, flexion) in angles {
            for side in Side::BOTH {
                body.set_angles(&mut pose, side.bone(bone), JointAngles::degrees(flexion, 0.0, 0.0));
            }
        }
        pose
    }

    fn strength(body: &Humanoid, muscles: &Musculature, angles: &[(HumanBone, f32)], joint: HumanBone, sign: f32) -> f32 {
        let pose = posed(body, angles);
        let world = body.skeleton.compute_world_matrices(&pose);
        let parent = body.skeleton.joints[joint as usize].parent.unwrap();
        let axis = world[parent].transform_vector3(body.limits[joint as usize].flexion_axis);
        muscles.isometric_torque(body, &pose, joint as usize, axis * sign)
    }

    #[test]
    fn curves_have_their_defining_values() {
        assert_eq!(force_length(1.0), 1.0);
        assert!((passive_force(1.6) - 1.0).abs() < 1e-5);
        assert_eq!(passive_force(0.9), 0.0);
        assert_eq!(force_velocity(-1.0), 0.0);
        assert_eq!(force_velocity(0.0), 1.0);
        assert!(force_velocity(5.0) < 1.8 && force_velocity(5.0) > 1.6);
        assert!((tendon_force(TENDON_STRAIN) - 1.0).abs() < 0.01);
    }

    #[test]
    fn levers_agree_with_path_shortening() {
        // Virtual work: a torque arm equals how fast the path shortens as the joint turns.
        let body = man();
        let mut m = Musculature::new(&body);
        for flex in [5.0_f32, 35.0, 65.0, 95.0] {
            for (bone, joint_flex) in [
                (HumanBone::LeftThigh, flex),
                (HumanBone::LeftShin, flex),
                (HumanBone::LeftFoot, 5.0),
                (HumanBone::LeftForearm, flex),
            ] {
                let joint = bone as usize;
                let at = |d: f32| {
                    let mut pose = body.rest_pose();
                    let a = JointAngles::degrees(joint_flex + d, 0.0, 0.0);
                    pose.local_transforms[joint].rotation = body.limits[joint].rotation(a);
                    body.skeleton.compute_world_matrices(&pose)
                };
                let step = 0.2_f32;
                let mut length = |d| {
                    m.track(&body, &at(d));
                    m.paths.iter().map(|p| (p.length, p.points.len())).collect::<Vec<_>>()
                };
                let (low, high) = (length(-step), length(step));
                m.track(&body, &at(0.0));
                for (i, path) in m.paths.iter().enumerate() {
                    if low[i].1 != high[i].1 {
                        continue;
                    }
                    let slope = (high[i].0 - low[i].0) / (2.0 * step).to_radians();
                    let axis = body.limits[joint].flexion_axis;
                    let lever: f32 = path.levers.iter().filter(|l| l.0 == joint).map(|l| l.1.dot(axis)).sum();
                    assert!((slope + lever).abs() < 1.5e-3, "{} at {bone:?} {flex}: {slope} vs {lever}", m.muscles[i].name);
                }
            }
        }
    }

    #[test]
    fn strength_is_human() {
        for body in [woman(), man()] {
            let m = Musculature::new(&body);
            use HumanBone::*;
            let kg = body.mass();
            let sweep = |fixed: &[(HumanBone, f32)], joint, sign: f32, range: [f32; 3]| {
                range
                    .map(|a| {
                        let mut angles = fixed.to_vec();
                        angles.push((joint, a));
                        strength(&body, &m, &angles, joint, sign)
                    })
                    .into_iter()
                    .fold(0.0, f32::max)
            };
            let knee_ext = sweep(&[(LeftThigh, 85.0)], LeftShin, -1.0, [50.0, 65.0, 80.0]) / kg;
            let knee_flex = sweep(&[(LeftThigh, 85.0)], LeftShin, 1.0, [30.0, 45.0, 60.0]) / kg;
            let ankle = sweep(&[], LeftFoot, -1.0, [0.0, 5.0, 12.0]) / kg;
            let elbow_flex = sweep(&[], LeftForearm, 1.0, [75.0, 90.0, 105.0]);
            let elbow_ext = sweep(&[], LeftForearm, -1.0, [60.0, 75.0, 90.0]);
            // Measured means with one standard deviation: PMC10823066 (knee, Nm/kg), PMC3744457
            // (women's elbow flexion, Nm) and the values quoted in "Isometric elbow flexion and
            // extension joint torque measurements considering biomechanical aspects" (Nm).
            let measured = match body.profile {
                BodyProfile::Female => [(knee_ext, 2.20, 0.51), (elbow_ext, 21.0, 6.1), (elbow_flex, 40.5, 8.3)],
                BodyProfile::Male => [(knee_ext, 2.74, 0.58), (elbow_ext, 42.1, 10.9), (elbow_flex, 72.5, 15.4)],
            };
            for (k, (got, mean, sd)) in measured.into_iter().enumerate() {
                assert!((got - mean).abs() < sd, "{:?} {k}: {got} vs {mean}+-{sd}", body.profile);
            }
            // The source model's knee flexors are stronger than the measured 1.0-1.4 Nm/kg.
            assert!((1.0..2.1).contains(&knee_flex), "{knee_flex}");
            assert!((1.5..4.0).contains(&ankle), "{ankle}");
        }
    }

    #[test]
    fn two_joint_muscles_couple_their_joints() {
        // Straight-leg raise: hamstrings pull the knee into flexion once the hip is far forward.
        let body = woman();
        let mut m = Musculature::new(&body);
        let mut torque = |knee: f32| {
            let pose = posed(&body, &[(HumanBone::LeftThigh, 110.0), (HumanBone::LeftShin, knee)]);
            m.track(&body, &body.skeleton.compute_world_matrices(&pose));
            m.settle();
            m.joint_torque(HumanBone::LeftThigh as usize).x
        };
        // +X torque extends the hip.
        let (straight, bent) = (torque(0.0), torque(90.0));
        assert!(straight > 25.0 && straight > bent + 15.0, "{straight} {bent}");
    }

    #[test]
    fn muscle_volume_is_human() {
        // MRI of 14 men averaging 1.78 m and 77.8 kg: hip extensors 3172 +- 489 cm^3 (PMC6858406).
        let m = Musculature::new(&man());
        let volume: f32 = ["Gluteus maximus", "Adductor magnus", "Biceps femoris (long)", "Semi"]
            .iter()
            .flat_map(|name| m.named(name))
            .filter(|&i| m.muscles[i].side == Side::Left)
            .map(|i| m.muscles[i].volume() * 1e6)
            .sum();
        assert!((volume - 3172.0).abs() < 489.0, "{volume}");
    }
}
