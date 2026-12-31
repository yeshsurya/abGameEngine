//! Physical body: rigid segments, human joint limits, ground contact and muscles that move it.
//!
//! A [`Ragdoll`] turns a [`Humanoid`] into 17 rigid bodies with measured masses. It can hang limp,
//! or try to reach a target [`Pose`] using only the strength of its [`Musculature`]: a controller
//! works out the joint torques it needs, muscles are recruited with the least effort, and their
//! tendons pull the bones. Joints without modeled muscles (upper trunk, neck, shoulders, wrists,
//! forearm rotation) use torque motors with human limits instead.
//!
//! The solver is extended position-based dynamics with substeps, after Mueller, Macklin et al.
//! (2020), "Detailed Rigid Body Simulation with Extended Position Based Dynamics". It runs in
//! double precision, since one substep moves a bone by less than `f32` can resolve far from the
//! origin. Standing balance shifts the point where the feet push, as people do about their ankles
//! and hips; it does not step, so a hard enough push knocks the body over.

use ab_math::{DQuat, DVec3, Gravity, Mat4, Quat, Vec3};

use crate::humanoid::{HumanBone, Humanoid, JointLimits, Side, BODY_JOINTS};
use crate::muscle::{Musculature, TorqueRequest};
use crate::skeleton::Pose;

const SUBSTEP: f64 = 1.0 / 1200.0;
/// Substeps between two decisions of the controller.
const CONTROL_EVERY: usize = 4;
/// Skin on a hard floor (estimate).
const FRICTION: f64 = 0.8;
/// As a fraction of stature (estimate).
const TOE_HALF_WIDTH: f32 = 0.018;

#[derive(Clone, Copy, Debug)]
struct Capsule {
    a: DVec3,
    b: DVec3,
    radius: f64,
}

#[derive(Clone, Debug)]
struct Body {
    /// Joint whose frame this body follows.
    joint: usize,
    /// Joint frame origin relative to the center of mass, in body axes.
    origin: DVec3,
    inv_mass: f64,
    /// Inverse of the principal moments about the body axes.
    inv_inertia: DVec3,
    x: DVec3,
    q: DQuat,
    v: DVec3,
    w: DVec3,
    prev_x: DVec3,
    prev_q: DQuat,
    /// Relative to the center of mass.
    shape: Capsule,
    /// Extra points that touch the ground, relative to the center of mass.
    soles: Vec<DVec3>,
    /// Where each contact point grips the floor: the two shape ends, then the soles.
    grips: [Option<DVec3>; 8],
}

impl Body {
    fn point(&self, local: DVec3) -> DVec3 {
        self.x + self.q * local
    }

    fn joint_origin(&self) -> DVec3 {
        self.point(self.origin)
    }

    /// Angular response to a world-space torque impulse.
    fn turn(&self, impulse: DVec3) -> DVec3 {
        self.q * (self.inv_inertia * (self.q.inverse() * impulse))
    }

    fn weight_at(&self, arm: DVec3, n: DVec3) -> f64 {
        let t = arm.cross(n);
        self.inv_mass + t.dot(self.turn(t))
    }

    fn rotate(&mut self, by: DVec3) {
        let d = DQuat::from_xyzw(by.x, by.y, by.z, 0.0) * self.q;
        let q = self.q;
        self.q = DQuat::from_xyzw(
            q.x + 0.5 * d.x,
            q.y + 0.5 * d.y,
            q.z + 0.5 * d.z,
            q.w + 0.5 * d.w,
        )
        .normalize();
    }

    fn shift(&mut self, impulse: DVec3, arm: DVec3) {
        self.x += impulse * self.inv_mass;
        self.rotate(self.turn(arm.cross(impulse)));
    }

    fn kick(&mut self, impulse: DVec3, arm: DVec3) {
        self.v += impulse * self.inv_mass;
        self.w += self.turn(arm.cross(impulse));
    }

    fn velocity_at(&self, arm: DVec3) -> DVec3 {
        self.v + self.w.cross(arm)
    }
}

/// Joint between two bodies.
#[derive(Clone, Debug)]
struct Link {
    parent: usize,
    child: usize,
    joint: usize,
    /// Joint center relative to each center of mass, in body axes.
    at_parent: DVec3,
    at_child: DVec3,
    limits: JointLimits,
    muscular: bool,
    /// Strongest torque of the motor standing in for missing muscles, N m.
    motor: f64,
}

#[derive(Clone, Copy, Debug)]
struct Contact {
    body: usize,
    /// Contact point relative to the center of mass, in body axes.
    local: DVec3,
    normal_impulse: f64,
}

/// How the body is being moved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drive {
    /// No muscle tone: the body collapses under gravity.
    Limp,
    /// Stand and balance while holding the target pose.
    Balance,
    /// The hips follow the target exactly and muscles move everything else, as if the body were
    /// carried by a harness.
    HeldHips,
}

/// Physical state of one [`Humanoid`].
#[derive(Clone, Debug)]
pub struct Ragdoll {
    pub muscles: Musculature,
    pub drive: Drive,
    /// Even pull on the whole body; take it from the scene with `Gravity::at`. Balance expects it
    /// to point down.
    pub gravity: DVec3,
    bodies: Vec<Body>,
    links: Vec<Link>,
    /// Pairs of bodies that can touch, and the overlap they have when standing at rest.
    pairs: Vec<(usize, usize, f64)>,
    contacts: Vec<Contact>,
    /// Joint matrices of the current state for the body joints.
    world: Vec<Mat4>,
    /// Rest offset from each joint without its own body to the body that carries it.
    carried: Vec<Option<(usize, Vec3)>>,
    excitations: Vec<f32>,
    target: Pose,
    leftover: f64,
    ticks: usize,
    /// Joint rotations and speeds of the previous target.
    before: Option<(Vec<DQuat>, Vec<DVec3>)>,
    /// Set once balance is lost; muscles then let go. Cleared by [`Ragdoll::set_pose`].
    fallen: bool,
    /// Vertical ground force on the left and right foot, N, smoothed.
    foot_load: [f64; 2],
    mass: f64,
}

fn d(v: Vec3) -> DVec3 {
    v.as_dvec3()
}

fn dq(q: Quat) -> DQuat {
    DQuat::from_xyzw(f64::from(q.x), f64::from(q.y), f64::from(q.z), f64::from(q.w)).normalize()
}

fn log(q: DQuat) -> DVec3 {
    let q = if q.w < 0.0 { -q } else { q };
    q.to_scaled_axis()
}

impl Ragdoll {
    /// N.
    pub fn weight(&self) -> f64 {
        self.mass * self.gravity.length()
    }

    /// Builds the body standing in its rest pose.
    pub fn new(body: &Humanoid) -> Self {
        use HumanBone::*;
        let h = body.stature;
        let rest = body.rest_pose();
        let world = body.skeleton.compute_world_matrices(&rest);
        let joint_at = |j: usize| world[j].w_axis.truncate();
        let muscle_scale = f64::from(body.composition.muscle_mass) / 33.0;

        // (joint, motor strength, has muscles). Shoulder: 77 N m measured in men (PMC12821543).
        // The other motor limits are estimates; the lower trunk's only assists its muscles.
        let mut parts: Vec<(usize, f64, bool)> = vec![
            (Hips as usize, 0.0, false),
            (Spine as usize, 120.0, true),
            (Chest as usize, 200.0, false),
            (UpperChest as usize, 200.0, false),
            (Neck as usize, 35.0, false),
        ];
        for side in Side::BOTH {
            for (bone, motor, muscular) in [
                (LeftUpperArm, 77.0, false),
                (LeftForearm, 9.0, true),
                (LeftHand, 14.0, false),
                (LeftThigh, 0.0, true),
                (LeftShin, 0.0, true),
                (LeftFoot, 0.0, true),
            ] {
                parts.push((side.bone(bone), motor, muscular));
            }
        }

        let mut carried = vec![None; BODY_JOINTS];
        let mut bodies: Vec<Body> = Vec::new();
        for &(joint, ..) in &parts {
            // The neck and head move as one body, split again when read back as a pose.
            let source = if joint == Neck as usize { Head as usize } else { joint };
            let s = body.segments[source];
            let com = joint_at(source) - joint_at(joint) + s.center_of_mass;
            let length = s.tip.length();
            let area = s.mass / (crate::composition::density(s.fat_fraction) * std::f32::consts::PI * length);
            let trunk = joint <= UpperChest as usize;
            let foot = [LeftFoot, RightFoot].iter().any(|&b| b as usize == joint);
            let head = joint == Neck as usize;
            let ratio: f32 = if trunk { 1.5 } else { 1.0 };
            let (across, deep) = ((area * ratio).sqrt(), (area / ratio).sqrt());
            let m = s.mass;
            // Elliptical cylinder about its own center.
            let along = length * length / 12.0;
            let inertia = if foot {
                let long = (0.15 * h).powi(2) / 12.0;
                Vec3::new(m * long, m * long, m * (0.03 * h).powi(2) * 0.5)
            } else if head {
                Vec3::splat(0.4 * m * (0.055 * h).powi(2))
            } else {
                Vec3::new(
                    m * (deep * deep * 0.25 + along),
                    m * (across * across + deep * deep) * 0.25,
                    m * (across * across * 0.25 + along),
                )
            };
            let mut soles = Vec::new();
            let shape = if trunk {
                let reach = Vec3::X * (across - deep);
                let mid = s.tip * 0.5 - com;
                Capsule { a: d(mid - reach), b: d(mid + reach), radius: f64::from(deep) }
            } else if head {
                let radius = 0.052 * h;
                let top = joint_at(source) - joint_at(joint) + s.tip - com;
                Capsule {
                    a: d(top - Vec3::Y * (radius + 0.03 * h)),
                    b: d(top - Vec3::Y * radius),
                    radius: f64::from(radius),
                }
            } else if foot {
                let side = usize::from(joint == RightFoot as usize);
                let [heel, ball, toe] = body.sole[side];
                let toes = joint_at(joint + 1) - joint_at(joint);
                // Half widths of heel and ball (estimates from foot breadth, 5.5% of stature).
                for (p, half) in [(heel, 0.016), (ball, 0.027), (toes + toe, TOE_HALF_WIDTH)] {
                    for x in [-half, half] {
                        soles.push(d(p + Vec3::X * x * h - com));
                    }
                }
                let lift = Vec3::Y * 0.018 * h;
                Capsule { a: d(heel + lift - com), b: d(ball + lift - com), radius: f64::from(0.017 * h) }
            } else {
                Capsule { a: d(-com), b: d(s.tip - com), radius: f64::from(across) * 0.9 }
            };
            bodies.push(Body {
                joint,
                origin: d(-com),
                inv_mass: 1.0 / f64::from(m),
                inv_inertia: d(inertia).recip(),
                x: d(joint_at(joint) + com),
                q: DQuat::IDENTITY,
                v: DVec3::ZERO,
                w: DVec3::ZERO,
                prev_x: DVec3::ZERO,
                prev_q: DQuat::IDENTITY,
                shape,
                soles,
                grips: [None; 8],
            });
        }
        let body_of = |joint: usize| bodies.iter().position(|b| b.joint == joint);
        for (joint, slot) in carried.iter_mut().enumerate() {
            let mut j = joint;
            let owner = loop {
                match body_of(j) {
                    Some(b) => break b,
                    None => j = body.skeleton.joints[j].parent.unwrap_or(0),
                }
            };
            *slot = Some((owner, joint_at(joint) - joint_at(bodies[owner].joint)));
        }

        let mut links = Vec::new();
        for (child, &(joint, motor, muscular)) in parts.iter().enumerate().skip(1) {
            let parent = carried[body.skeleton.joints[joint].parent.unwrap_or(0)].map_or(0, |c| c.0);
            let mut limits = body.limits[joint];
            if joint == Neck as usize {
                // Neck and head bend together.
                for r in [&mut limits.flexion, &mut limits.abduction, &mut limits.twist] {
                    *r = r.map(|v| v * 2.0);
                }
            }
            let center = d(joint_at(joint));
            links.push(Link {
                parent,
                child,
                joint,
                at_parent: center - bodies[parent].x,
                at_child: center - bodies[child].x,
                limits,
                muscular,
                motor: motor * muscle_scale,
            });
        }

        let mut pairs = Vec::new();
        for i in 0..bodies.len() {
            for j in i + 1..bodies.len() {
                let linked = links.iter().any(|l| l.child == j && l.parent == i);
                if linked || (i < 5 && j < 5) {
                    continue;
                }
                let (p, q) = closest(&bodies[i], &bodies[j]);
                let gap = p.distance(q) - bodies[i].shape.radius - bodies[j].shape.radius;
                pairs.push((i, j, gap.min(0.0)));
            }
        }

        let muscles = Musculature::new(body);
        let mut out = Self {
            gravity: Gravity::EARTH.even,
            excitations: vec![0.0; muscles.muscles.len()],
            muscles,
            drive: Drive::Balance,
            mass: bodies.iter().map(|b| 1.0 / b.inv_mass).sum(),
            bodies,
            links,
            pairs,
            contacts: Vec::new(),
            world: world[..BODY_JOINTS].to_vec(),
            carried,
            target: rest.clone(),
            leftover: 0.0,
            ticks: 0,
            before: None,
            fallen: false,
            foot_load: [0.0; 2],
        };
        out.set_pose(body, &rest);
        out
    }

    /// Places the body in `pose`, at rest.
    pub fn set_pose(&mut self, body: &Humanoid, pose: &Pose) {
        self.place(body, pose, None);
    }

    /// Places the body in `pose`, moving as it did since `previous`, `dt` seconds earlier. Use it
    /// to hand over from an animation.
    pub fn set_motion(&mut self, body: &Humanoid, previous: &Pose, pose: &Pose, dt: f32) {
        self.place(body, pose, Some((previous, dt)));
    }

    fn place(&mut self, body: &Humanoid, pose: &Pose, motion: Option<(&Pose, f32)>) {
        let world = body.skeleton.compute_world_matrices(pose);
        self.before = None;
        let before = motion.map(|(p, dt)| (body.skeleton.compute_world_matrices(p), f64::from(dt)));
        for b in &mut self.bodies {
            // Neck and head share a body that turns like the head.
            let turning = if b.joint == HumanBone::Neck as usize { HumanBone::Head as usize } else { b.joint };
            let at = |w: &[Mat4]| {
                let q = dq(Quat::from_mat4(&w[turning]));
                (d(w[b.joint].w_axis.truncate()) - q * b.origin, q)
            };
            (b.x, b.q) = at(&world);
            (b.v, b.w) = (DVec3::ZERO, DVec3::ZERO);
            b.grips = [None; 8];
            if let Some((before, dt)) = &before {
                let (x, q) = at(before);
                b.v = (b.x - x) / *dt;
                b.w = log(b.q * q.inverse()) / *dt;
            }
        }
        if let Some((previous, dt)) = motion {
            let turns = |p: &Pose| Goal::new(self, body, p).turns;
            let (old, new) = (turns(previous), turns(pose));
            let rates = rates(&old, &new, f64::from(dt));
            self.before = Some((new, rates));
        }
        self.contacts.clear();
        self.foot_load = [0.0; 2];
        self.leftover = 0.0;
        self.fallen = false;
        self.target = pose.clone();
        self.refresh_world();
        self.muscles.track(body, &self.world);
        for s in &mut self.muscles.states {
            s.activation = crate::muscle::MIN_ACTIVATION;
        }
        self.muscles.settle();
        self.excitations.fill(0.0);
    }

    fn refresh_world(&mut self) {
        for (m, carried) in self.world.iter_mut().zip(&self.carried) {
            let Some((owner, offset)) = *carried else { continue };
            let b = &self.bodies[owner];
            let at = b.joint_origin() + b.q * d(offset);
            *m = Mat4::from_rotation_translation(b.q.as_quat(), at.as_vec3());
        }
    }

    /// Current pose. Fingers, toes and shoulder blades, which have no body of their own, keep the
    /// target's angles.
    pub fn pose(&self, body: &Humanoid) -> Pose {
        let mut pose = self.target.clone();
        let root = &self.bodies[0];
        pose.local_transforms[0].position = root.joint_origin().as_vec3();
        pose.local_transforms[0].rotation = root.q.as_quat();
        for l in &self.links {
            let turn = (self.bodies[l.parent].q.inverse() * self.bodies[l.child].q).as_quat().normalize();
            if l.joint == HumanBone::Neck as usize {
                let half = Quat::IDENTITY.slerp(turn, 0.5);
                pose.local_transforms[HumanBone::Neck as usize].rotation = half;
                pose.local_transforms[HumanBone::Head as usize].rotation = half;
            } else {
                // Shoulder blades sit between chest and arm.
                let parent = body.skeleton.joints[l.joint].parent.unwrap_or(0);
                let blade = if self.bodies[l.parent].joint == parent {
                    Quat::IDENTITY
                } else {
                    pose.local_transforms[parent].rotation
                };
                pose.local_transforms[l.joint].rotation = blade.inverse() * turn;
            }
        }
        pose
    }

    pub fn center_of_mass(&self) -> Vec3 {
        self.balance_point().0.as_vec3()
    }

    fn balance_point(&self) -> (DVec3, DVec3) {
        let (mut x, mut v) = (DVec3::ZERO, DVec3::ZERO);
        for b in &self.bodies {
            x += b.x / b.inv_mass.max(1e-9);
            v += b.v / b.inv_mass.max(1e-9);
        }
        (x / self.mass, v / self.mass)
    }

    /// Whether the body tried to balance and fell.
    pub fn has_fallen(&self) -> bool {
        self.fallen
    }

    /// Vertical ground force under the left and right foot, N.
    pub fn foot_load(&self) -> [f32; 2] {
        self.foot_load.map(|f| f as f32)
    }

    /// Hits a bone with an impulse in N s at a point given in world space.
    pub fn push(&mut self, bone: usize, impulse: Vec3, at: Vec3) {
        if let Some((owner, _)) = self.carried.get(bone).copied().flatten() {
            let b = &mut self.bodies[owner];
            let arm = d(at) - b.x;
            b.kick(d(impulse), arm);
        }
    }

    /// Hits the middle of a bone.
    pub fn push_bone(&mut self, bone: HumanBone, impulse: Vec3) {
        if let Some((owner, _)) = self.carried[bone as usize] {
            let at = self.bodies[owner].x.as_vec3();
            self.push(bone as usize, impulse, at);
        }
    }

    /// Fastest motion of any bone, m/s.
    pub fn top_speed(&self) -> f32 {
        self.bodies.iter().map(|b| b.v.length()).fold(0.0, f64::max) as f32
    }

    /// Largest gap between two bones at a joint, m. Zero for a perfect solver.
    pub fn joint_error(&self) -> f32 {
        self.links
            .iter()
            .map(|l| {
                self.bodies[l.parent]
                    .point(l.at_parent)
                    .distance(self.bodies[l.child].point(l.at_child))
            })
            .fold(0.0, f64::max) as f32
    }

    /// Advances the simulation toward `target` and returns the new pose. The floor is `y = 0`.
    pub fn step(&mut self, body: &Humanoid, target: &Pose, dt: f32) -> Pose {
        // After a long stall, slow down instead of falling further behind.
        self.leftover += f64::from(dt.min(0.05));
        let steps = (self.leftover / SUBSTEP) as usize;
        self.leftover -= steps as f64 * SUBSTEP;
        self.bend_toes(body, target);
        let mut goal = Goal::new(self, body, target);
        self.target = target.clone();
        let root = self.bodies[0].clone();
        // Aim along the way from the previous target to this one.
        let end = goal.turns.clone();
        let start = match self.before.take() {
            Some((old, old_rates)) => {
                goal.rates = rates(&old, &end, f64::from(dt));
                goal.pushes = goal
                    .rates
                    .iter()
                    .zip(&old_rates)
                    .map(|(new, old)| ((*new - *old) / f64::from(dt)).clamp_length_max(120.0))
                    .collect();
                old
            }
            None => end.clone(),
        };
        self.before = Some((end.clone(), goal.rates.clone()));
        for k in 0..steps {
            let t = (k + 1) as f64 / steps as f64;
            for ((turn, a), b) in goal.turns.iter_mut().zip(&start).zip(&end) {
                *turn = a.slerp(*b, t);
            }
            if self.drive == Drive::HeldHips {
                self.hold_hips(&root, &goal, t);
            }
            self.substep(body, &goal);
        }
        self.pose(body)
    }

    /// Toes have no body of their own; the tips of the soles follow the target's toe angle.
    fn bend_toes(&mut self, body: &Humanoid, target: &Pose) {
        for (i, side) in Side::BOTH.into_iter().enumerate() {
            let toes = &target.local_transforms[side.bone(HumanBone::LeftToes)];
            let foot = side.bone(HumanBone::LeftFoot);
            let com = body.segments[foot].center_of_mass;
            let Some(b) = self.bodies.iter_mut().find(|b| b.joint == foot) else { continue };
            for (p, x) in b.soles[4..].iter_mut().zip([-1.0, 1.0]) {
                let tip = body.sole[i][2] + Vec3::X * x * TOE_HALF_WIDTH * body.stature;
                *p = d(toes.position + toes.rotation * tip - com);
            }
        }
    }

    fn hold_hips(&mut self, from: &Body, goal: &Goal, t: f64) {
        let b = &mut self.bodies[0];
        let (x, q) = (from.x.lerp(goal.root.0, t), from.q.slerp(goal.root.1, t));
        b.v = (x - b.x) / SUBSTEP;
        b.w = log(q * b.q.inverse()) / SUBSTEP;
    }

    fn substep(&mut self, body: &Humanoid, goal: &Goal) {
        let h = SUBSTEP;
        let held = self.drive == Drive::HeldHips;
        let mut torques = vec![DVec3::ZERO; self.bodies.len()];
        self.refresh_world();
        self.muscles.track(body, &self.world);
        if self.ticks % CONTROL_EVERY == 0 {
            self.decide(goal);
        }
        self.ticks += 1;
        self.muscles.step(&self.excitations, h as f32);
        for l in self.links.iter().filter(|l| l.muscular) {
            let t = d(self.muscles.joint_torque(l.joint));
            torques[l.child] += t;
            torques[l.parent] -= t;
        }

        // Inverse mass zero makes a body immovable; the held hips keep theirs aside.
        let hips = (self.bodies[0].inv_mass, self.bodies[0].inv_inertia);
        if held {
            (self.bodies[0].inv_mass, self.bodies[0].inv_inertia) = (0.0, DVec3::ZERO);
        }
        for (b, torque) in self.bodies.iter_mut().zip(&torques) {
            (b.prev_x, b.prev_q) = (b.x, b.q);
            if b.inv_mass > 0.0 {
                b.v += self.gravity * h;
                let local = b.q.inverse() * b.w;
                let spin = b.q * (local / b.inv_inertia);
                b.w += b.turn(*torque - b.w.cross(spin)) * h;
            }
            b.x += b.v * h;
            b.rotate(b.w * h);
        }

        self.solve_motors(goal, h);
        for _ in 0..2 {
            self.solve_joints();
        }
        self.solve_pairs();
        self.solve_ground();

        for b in &mut self.bodies {
            b.v = (b.x - b.prev_x) / h;
            b.w = log(b.q * b.prev_q.inverse()) / h;
        }
        self.settle_ground(h);
        self.damp_joints(goal, h);
        if held {
            (self.bodies[0].inv_mass, self.bodies[0].inv_inertia) = hips;
        }

        let mut load = [0.0; 2];
        for c in &self.contacts {
            let joint = self.bodies[c.body].joint;
            for (side, f) in Side::BOTH.into_iter().zip(&mut load) {
                if joint == side.bone(HumanBone::LeftFoot) {
                    *f += c.normal_impulse / (h * h);
                }
            }
        }
        for (smooth, f) in self.foot_load.iter_mut().zip(load) {
            *smooth += (f - *smooth) * 0.05;
        }
    }

    /// Chooses muscle excitations for the coming few milliseconds.
    fn decide(&mut self, goal: &Goal) {
        if self.drive == Drive::Balance && !self.fallen {
            // Past recovery: the pelvis is low or tipped over.
            let up = (self.bodies[0].q * goal.root.1.inverse() * DVec3::Y).y;
            let low = self.balance_point().0.y < goal.height * 0.62;
            self.fallen = low || up < 0.5;
        }
        if self.drive == Drive::Limp || self.fallen {
            self.excitations.fill(0.0);
            return;
        }
        let supported = self.drive == Drive::Balance;
        let grounded = self.foot_load.map(|f| supported && f > 0.05 * self.weight());
        let push = self.ground_push(goal, grounded);

        let mut requests = Vec::new();
        for l in self.links.iter().filter(|l| l.muscular) {
            let center = self.bodies[l.parent].point(l.at_parent);
            let error = self.link_error(l, goal);
            let frame = self.bodies[l.parent].q;
            let speed = self.bodies[l.child].w - self.bodies[l.parent].w - frame * goal.rates[l.child];
            let side = Side::BOTH.iter().position(|s| {
                [HumanBone::LeftThigh, HumanBone::LeftShin, HumanBone::LeftFoot]
                    .iter()
                    .any(|&b| s.bone(b) == l.joint)
            });
            // Everything that hangs from this joint: its weight and how hard it is to swing.
            let (mut hang, mut inertia) = (DVec3::ZERO, 0.0);
            for b in self.below(l.child) {
                let b = &self.bodies[b];
                let (arm, m) = (b.x - center, 1.0 / b.inv_mass);
                hang += arm.cross(self.gravity * m);
                inertia += m * arm.length_squared() + b.inv_inertia.recip().max_element();
            }
            let mut torque = -hang;
            let stance = side.filter(|&s| grounded[s]);
            if let Some((force, point, righting)) = stance.map(|s| push[s]) {
                // Leg presses on the ground: hold up the body through this joint.
                torque -= (point - center).cross(force);
                if l.joint == Side::BOTH[stance.unwrap_or(0)].bone(HumanBone::LeftThigh) {
                    torque -= righting;
                }
                let k = self.mass * 2.2;
                torque += error * k - speed * k * 0.09;
            } else {
                // Light parts still need enough grip to beat their muscles' own drag.
                // Damping is light because active muscles resist fast motion themselves.
                let rate: f64 = 20.0;
                let inertia = inertia.max(self.mass * 0.3 / (rate * rate));
                torque += (error * rate * rate - speed * 0.8 * rate + frame * goal.pushes[l.child]) * inertia;
            }
            let p = &self.bodies[l.parent];
            let axes = [l.limits.flexion_axis, l.limits.abduction_axis, l.limits.twist_axis];
            let hinge = l.limits.abduction == [0.0, 0.0];
            let ranges = [l.limits.flexion, l.limits.abduction, l.limits.twist];
            for (axis, range) in axes.into_iter().zip(ranges).take(if hinge { 1 } else { 3 }) {
                if range != [0.0, 0.0] {
                    let axis = p.q * d(axis);
                    requests.push(TorqueRequest {
                        joint: l.joint,
                        axis: axis.as_vec3(),
                        torque: torque.dot(axis) as f32,
                    });
                }
            }
        }
        self.muscles.excitations_for(&requests, &mut self.excitations);
    }

    /// Bodies carried by `first`, itself included.
    fn below(&self, first: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.bodies.len()).filter(move |&b| {
            let mut at = b;
            loop {
                if at == first {
                    return true;
                }
                match self.links.iter().find(|l| l.child == at) {
                    Some(l) => at = l.parent,
                    None => return false,
                }
            }
        })
    }

    /// World-space rotation that would bring a joint to the target pose.
    fn link_error(&self, l: &Link, goal: &Goal) -> DVec3 {
        let (p, c) = (&self.bodies[l.parent], &self.bodies[l.child]);
        log(p.q * goal.turns[l.child] * c.q.inverse())
    }

    /// For each foot: the ground force that keeps the body over its feet and at the right height,
    /// the point where it should act, and this leg's share of the torque that rights the pelvis.
    fn ground_push(&self, goal: &Goal, grounded: [bool; 2]) -> [(DVec3, DVec3, DVec3); 2] {
        let (com, velocity) = self.balance_point();
        let mut centers = [DVec3::ZERO; 2];
        let mut feet = [None; 2];
        for (i, side) in Side::BOTH.into_iter().enumerate() {
            let k = self.bodies.iter().position(|b| b.joint == side.bone(HumanBone::LeftFoot));
            if let Some(foot) = k.map(|k| &self.bodies[k]) {
                let sum: DVec3 = foot.soles.iter().map(|&p| foot.point(p)).sum();
                centers[i] = sum / foot.soles.len() as f64;
                feet[i] = Some(foot);
            }
        }
        let count = grounded.iter().filter(|g| **g).count();
        if count == 0 {
            return [(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO); 2];
        }
        let base = (0..2).filter(|&i| grounded[i]).map(|i| centers[i]).sum::<DVec3>() / count as f64;
        let wanted = base + goal.lean;
        let height = (com.y - base.y).max(0.3);
        // Accelerations that return the center of mass, then the ground point that causes them.
        let mut pull = (wanted - com) * 14.0 - velocity * 6.0;
        pull.y = 0.0;
        let mut point = com - pull * (height / self.gravity.length().max(0.1));
        point.y = base.y;
        // Loads split by how close the point is to each foot.
        let mut share = [0.0; 2];
        if count == 2 {
            let across = centers[1] - centers[0];
            let t = ((point - centers[0]).dot(across) / across.length_squared().max(1e-6)).clamp(0.0, 1.0);
            share = [1.0 - t, t];
        } else {
            share[usize::from(grounded[1])] = 1.0;
        }
        let lift = ((goal.height - height) * 60.0 - velocity.y * 12.0).clamp(-6.0, 8.0);
        let up = self.mass * (self.gravity.length() + lift);
        let root = &self.bodies[0];
        let righting = log(goal.root.1 * root.q.inverse()) * self.mass * 9.0 - root.w * self.mass * 1.0;
        let mut out = [(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO); 2];
        for i in 0..2 {
            let Some(foot) = feet[i].filter(|_| grounded[i]) else { continue };
            // The foot can only push from under its sole.
            let local = foot.q.inverse() * (point - foot.x);
            let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for &p in &foot.soles {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            // On two feet, side balance comes from shifting load, so each foot pushes flat.
            let across = if count == 2 { 0.0 } else { local.x.clamp(lo.x * 0.6, hi.x * 0.6) };
            let inside = DVec3::new(across, lo.y, local.z.clamp(lo.z * 0.95, hi.z * 0.8));
            let at = foot.point(inside);
            let mut force = (com - point) / height * up;
            force.y = up;
            out[i] = (force * share[i], at, righting * share[i]);
        }
        out
    }

    fn solve_motors(&mut self, goal: &Goal, h: f64) {
        if self.drive == Drive::Limp || self.fallen {
            return;
        }
        for k in 0..self.links.len() {
            let l = &self.links[k];
            if l.motor <= 0.0 {
                continue;
            }
            let mut error = self.link_error(l, goal);
            let hinge = l.muscular && l.limits.abduction == [0.0, 0.0];
            if hinge {
                // Elbow muscles bend; the motor only turns the forearm.
                let along = self.bodies[l.child].q * d(l.limits.twist_axis);
                error = along * error.dot(along);
            }
            let stiffness = l.motor * 6.0;
            self.turn_link(k, error, 1.0 / stiffness, l.motor, h);
        }
    }

    /// Angular constraint: rotates the child by `by` relative to the parent, up to a torque limit.
    fn turn_link(&mut self, k: usize, by: DVec3, compliance: f64, limit: f64, h: f64) {
        let angle = by.length();
        if angle < 1e-9 {
            return;
        }
        let (parent, child) = (self.links[k].parent, self.links[k].child);
        let n = by / angle;
        let (rp, rc) = (self.bodies[parent].turn(n), self.bodies[child].turn(n));
        let w = n.dot(rp) + n.dot(rc);
        if w <= 0.0 {
            return;
        }
        let impulse = (angle / (w + compliance / (h * h))).min(limit * h * h);
        self.bodies[parent].rotate(-rp * impulse);
        self.bodies[child].rotate(rc * impulse);
    }

    fn solve_joints(&mut self) {
        for k in 0..self.links.len() {
            // Directions a joint cannot move in at all are held rigidly.
            let relative = |bodies: &[Body], l: &Link| {
                (bodies[l.parent].q.inverse() * bodies[l.child].q).normalize().as_quat()
            };
            let l = &self.links[k];
            let turn = relative(&self.bodies, l);
            let mut angles = l.limits.angles(turn);
            for (angle, range) in [
                (&mut angles.flexion, l.limits.flexion),
                (&mut angles.abduction, l.limits.abduction),
                (&mut angles.twist, l.limits.twist),
            ] {
                if range == [0.0, 0.0] {
                    *angle = 0.0;
                }
            }
            let rigid = l.limits.rotation(angles);
            let by = self.bodies[l.parent].q * log(dq(rigid) * dq(turn).inverse());
            self.turn_link(k, by, 0.0, f64::INFINITY, SUBSTEP);

            let l = &self.links[k];
            let swung = relative(&self.bodies, l);
            let allowed = l.limits.clamp(swung);
            if allowed != swung {
                let by = self.bodies[l.parent].q * log(dq(allowed) * dq(swung).inverse());
                // Stop motion into the limit, and ease out of anything deeper.
                let moving = self.bodies[l.child].w - self.bodies[l.parent].w;
                let into = -moving.dot(by.normalize_or_zero()) * SUBSTEP;
                let by = by.clamp_length_max((into + 0.003).max(0.0));
                self.turn_link(k, by, 0.0, f64::INFINITY, SUBSTEP);
            }
            let l = &self.links[k];
            let (parent, child) = (l.parent, l.child);
            let arm_p = self.bodies[parent].q * l.at_parent;
            let arm_c = self.bodies[child].q * l.at_child;
            let gap = self.bodies[parent].x + arm_p - self.bodies[child].x - arm_c;
            let c = gap.length();
            if c > 1e-12 {
                let n = gap / c;
                let w = self.bodies[parent].weight_at(arm_p, n) + self.bodies[child].weight_at(arm_c, n);
                let impulse = n * (c / w);
                self.bodies[parent].shift(-impulse, arm_p);
                self.bodies[child].shift(impulse, arm_c);
            }
        }
    }

    /// Keeps limbs out of the trunk and each other.
    fn solve_pairs(&mut self) {
        for &(i, j, overlap) in &self.pairs {
            let (a, b) = (&self.bodies[i], &self.bodies[j]);
            let reach = a.shape.radius + b.shape.radius + overlap;
            let far = a.shape.a.distance(a.shape.b) + b.shape.a.distance(b.shape.b) + reach + 0.4;
            if a.x.distance_squared(b.x) > far * far {
                continue;
            }
            let (p, q) = closest(a, b);
            let between = q - p;
            let gap = between.length();
            if gap >= reach || gap < 1e-6 {
                continue;
            }
            let n = between / gap;
            let (arm_a, arm_b) = (p - a.x, q - b.x);
            let w = a.weight_at(arm_a, n) + b.weight_at(arm_b, n);
            // Flesh gives a little, and overlaps from an animation ease out.
            let closing = (a.velocity_at(arm_a) - b.velocity_at(arm_b)).dot(n);
            let depth = (reach - gap).min(closing * SUBSTEP + 0.0003).max(0.0);
            let impulse = n * (depth / (w + 2e-5 / (SUBSTEP * SUBSTEP)));
            self.bodies[i].shift(-impulse, arm_a);
            self.bodies[j].shift(impulse, arm_b);
        }
    }

    fn friction(&self) -> f64 {
        // A carried body scuffs the floor; full grip would trip it, since the hips cannot yield.
        if self.drive == Drive::HeldHips { 0.25 * FRICTION } else { FRICTION }
    }

    fn solve_ground(&mut self) {
        let friction = self.friction();
        self.contacts.clear();
        for i in 0..self.bodies.len() {
            let shape = self.bodies[i].shape;
            let count = if self.bodies[i].soles.is_empty() { 2 } else { self.bodies[i].soles.len() + 2 };
            for k in 0..count {
                let b = &self.bodies[i];
                let local = match k {
                    0 | 1 => {
                        let end = if k == 0 { shape.a } else { shape.b };
                        end - b.q.inverse() * (DVec3::Y * shape.radius)
                    }
                    _ => b.soles[k - 2],
                };
                let arm = b.q * local;
                let depth = -(b.x.y + arm.y);
                if depth <= 0.0 || b.inv_mass <= 0.0 {
                    if depth < -0.002 {
                        self.bodies[i].grips[k] = None;
                    }
                    continue;
                }
                let normal = depth / b.weight_at(arm, DVec3::Y);
                self.bodies[i].shift(DVec3::Y * normal, arm);
                // Hold the point where it first touched, as long as friction can.
                let b = &self.bodies[i];
                let arm = b.q * local;
                let before = b.prev_x + b.prev_q * local;
                let grip = b.grips[k].unwrap_or(before);
                let mut slip = b.x + arm - grip;
                slip.y = 0.0;
                let length = slip.length();
                if length > 1e-12 {
                    let t = slip / length;
                    let tangent = length / b.weight_at(arm, t);
                    let held = tangent < friction * normal;
                    if held {
                        self.bodies[i].shift(-t * tangent, arm);
                    }
                    self.bodies[i].grips[k] = held.then_some(grip);
                }
                self.contacts.push(Contact {
                    body: i,
                    local,
                    normal_impulse: normal,
                });
            }
        }
    }

    /// Velocity part of ground contact: no bounce, sliding friction.
    fn settle_ground(&mut self, h: f64) {
        let friction = self.friction();
        for c in &self.contacts {
            let b = &mut self.bodies[c.body];
            let arm = b.q * c.local;
            let v = b.velocity_at(arm);
            let w = b.weight_at(arm, DVec3::Y);
            b.kick(DVec3::Y * (-v.y / w), arm);
            let mut slide = b.velocity_at(arm);
            slide.y = 0.0;
            let speed = slide.length();
            if speed > 1e-9 {
                let t = slide / speed;
                let stop = speed / b.weight_at(arm, t);
                b.kick(-t * stop.min(friction * c.normal_impulse / h), arm);
            }
        }
    }

    /// Soft tissue resists fast joint motion; motors resist it more.
    fn damp_joints(&mut self, goal: &Goal, h: f64) {
        for l in &self.links {
            let mut relative = self.bodies[l.child].w - self.bodies[l.parent].w;
            if l.motor > 0.0 && self.drive != Drive::Limp && !self.fallen {
                relative -= self.bodies[l.parent].q * goal.rates[l.child];
            }
            let speed = relative.length();
            if speed < 1e-9 {
                continue;
            }
            let n = relative / speed;
            let (rp, rc) = (self.bodies[l.parent].turn(n), self.bodies[l.child].turn(n));
            let w = n.dot(rp) + n.dot(rc);
            if w <= 0.0 {
                continue;
            }
            // Passive damping (estimate): about 1 N m s/rad at the hip, less at small joints.
            let hinge = l.muscular && l.limits.abduction == [0.0, 0.0];
            let motor = if self.drive == Drive::Limp || self.fallen || hinge { 0.0 } else { l.motor * 0.35 };
            let passive = 0.012 * self.mass * (0.02 / (0.02 + w * 0.2)).max(0.05);
            let damping = passive + motor;
            // Implicit, so it can only slow the joint down.
            let impulse = (speed / (w + 1.0 / (damping * h))).min((l.motor + 5.0) * h);
            self.bodies[l.parent].w += rp * impulse;
            self.bodies[l.child].w -= rc * impulse;
        }
    }
}

/// Target pose in the form the solver needs.
struct Goal {
    /// Hips center of mass and rotation.
    root: (DVec3, DQuat),
    /// Rotation of each body relative to its parent body.
    turns: Vec<DQuat>,
    /// Speed of each of those rotations, rad/s in the parent's axes, and its rate of change.
    rates: Vec<DVec3>,
    pushes: Vec<DVec3>,
    /// Center of mass relative to the middle of the soles, on the ground.
    lean: DVec3,
    height: f64,
}

impl Goal {
    fn new(doll: &Ragdoll, body: &Humanoid, target: &Pose) -> Self {
        let world = body.skeleton.compute_world_matrices(target);
        let placed: Vec<(DVec3, DQuat)> = doll
            .bodies
            .iter()
            .map(|b| {
                let turning = if b.joint == HumanBone::Neck as usize { HumanBone::Head as usize } else { b.joint };
                let q = dq(Quat::from_mat4(&world[turning]));
                (d(world[b.joint].w_axis.truncate()) - q * b.origin, q)
            })
            .collect();
        let mut turns = vec![DQuat::IDENTITY; placed.len()];
        for l in &doll.links {
            turns[l.child] = placed[l.parent].1.inverse() * placed[l.child].1;
        }
        let (mut com, mut sole, mut points) = (DVec3::ZERO, DVec3::ZERO, 0.0);
        for (b, (x, q)) in doll.bodies.iter().zip(&placed) {
            com += *x / b.inv_mass.max(1e-9) / doll.mass;
            for &p in &b.soles {
                sole += *x + *q * p;
                points += 1.0;
            }
        }
        let mut lean = com - sole / f64::max(points, 1.0);
        // People stand with their center of mass a few centimeters in front of the ankles (5 cm
        // for an adult, estimate), which leaves room to sway both ways. Upright targets get that
        // lean at the ankles, and the hips keep the trunk level.
        let ankles: Vec<usize> = (0..placed.len()).filter(|&i| !doll.bodies[i].soles.is_empty()).collect();
        let ankle: DVec3 = ankles
            .iter()
            .map(|&i| placed[i].0 + placed[i].1 * doll.bodies[i].origin)
            .sum::<DVec3>()
            / ankles.len().max(1) as f64;
        let facing = (placed[0].1 * DVec3::Z * DVec3::new(1.0, 0.0, 1.0)).normalize_or(DVec3::Z);
        let ahead = (com - ankle).dot(facing);
        let missing = f64::from(body.stature) * 0.030 - ahead;
        if doll.drive == Drive::Balance && (0.0..0.12).contains(&missing) {
            lean += facing * missing;
            let tilt = DQuat::from_rotation_x((missing / (com.y - ankle.y).max(0.3)).min(0.2));
            for l in &doll.links {
                if ankles.contains(&l.child) {
                    turns[l.child] = tilt.inverse() * turns[l.child];
                } else if Side::BOTH.iter().any(|s| s.bone(HumanBone::LeftThigh) == l.joint) {
                    turns[l.child] = tilt * turns[l.child];
                }
            }
        }
        Self {
            root: placed[0],
            rates: vec![DVec3::ZERO; turns.len()],
            pushes: vec![DVec3::ZERO; turns.len()],
            turns,
            lean: DVec3::new(lean.x, 0.0, lean.z),
            height: lean.y,
        }
    }
}

/// Angular speeds that turn `from` into `to` in `dt` seconds.
fn rates(from: &[DQuat], to: &[DQuat], dt: f64) -> Vec<DVec3> {
    from.iter().zip(to).map(|(a, b)| log(*b * a.inverse()) / dt.max(1e-4)).collect()
}

/// Nearest points on the center lines of two bodies.
fn closest(a: &Body, b: &Body) -> (DVec3, DVec3) {
    let (p1, q1) = (a.point(a.shape.a), a.point(a.shape.b));
    let (p2, q2) = (b.point(b.shape.a), b.point(b.shape.b));
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (e1, e2) = (d1.length_squared().max(1e-12), d2.length_squared().max(1e-12));
    let (f, c, k) = (d2.dot(r), d1.dot(r), d1.dot(d2));
    let denom = e1 * e2 - k * k;
    let s = if denom > 1e-12 { ((k * f - c * e2) / denom).clamp(0.0, 1.0) } else { 0.5 };
    let t = ((k * s + f) / e2).clamp(0.0, 1.0);
    let s = ((k * t - c) / e1).clamp(0.0, 1.0);
    (p1 + d1 * s, p2 + d2 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::{BodyProfile, JointAngles};

    const DT: f32 = 1.0 / 60.0;

    fn woman() -> Humanoid {
        Humanoid::new(BodyProfile::Female, 1.65, 62.0)
    }

    fn man() -> Humanoid {
        Humanoid::new(BodyProfile::Male, 1.78, 78.0)
    }

    fn energy(doll: &Ragdoll) -> f64 {
        doll.bodies
            .iter()
            .map(|b| {
                let w = b.q.inverse() * b.w;
                let spin = (w * w / b.inv_inertia).element_sum();
                (0.5 * b.v.length_squared() + 9.81 * b.x.y) / b.inv_mass + 0.5 * spin
            })
            .sum()
    }

    #[test]
    fn a_limp_body_collapses_and_comes_to_rest() {
        for body in [woman(), man()] {
            for push in [Vec3::ZERO, Vec3::Z * 10.0, Vec3::Z * -60.0, Vec3::X * 60.0] {
                let mut doll = Ragdoll::new(&body);
                doll.drive = Drive::Limp;
                doll.push_bone(HumanBone::Chest, push);
                let start = energy(&doll);
                let (mut fast, mut most, mut gap) = (0.0_f32, start, 0.0_f32);
                for _ in 0..300 {
                    let pose = doll.step(&body, &body.rest_pose(), DT);
                    most = most.max(energy(&doll));
                    fast = fast.max(doll.top_speed());
                    gap = gap.max(doll.joint_error());
                    // Knees and elbows stay hinges within their range, give or take a degree or two.
                    for bone in [HumanBone::LeftShin, HumanBone::RightShin, HumanBone::LeftForearm] {
                        let limits = &body.limits[bone as usize];
                        let a = body.angles(&pose, bone as usize);
                        let give = 6.0_f32.to_radians();
                        assert!(a.flexion > limits.flexion[0] - give && a.flexion < limits.flexion[1] + give, "{bone:?} {a:?}");
                        assert!(a.abduction.abs() < give, "{bone:?} {a:?}");
                    }
                }
                assert!(most < start + 2.0, "gained {} J", most - start);
                // Falling 1.8 m gives 6 m/s.
                assert!(fast < 9.0, "{fast} m/s");
                assert!(gap < 0.006, "gap {gap}");
                assert!(doll.top_speed() < 0.15, "still moving at {}", doll.top_speed());
                assert!(doll.center_of_mass().y < 0.25);
            }
        }
    }

    #[test]
    fn muscles_keep_the_body_standing_until_pushed_too_hard() {
        for body in [woman(), man()] {
            for (dir, shove) in [(Vec3::Z, 10.0), (-Vec3::Z, 10.0), (Vec3::X, 10.0), (Vec3::Z, 90.0)] {
                let mut doll = Ragdoll::new(&body);
                for i in 0..420 {
                    if i == 90 {
                        doll.push_bone(HumanBone::Chest, dir * shove);
                    }
                    doll.step(&body, &body.rest_pose(), DT);
                }
                assert_eq!(doll.has_fallen(), shove > 50.0, "{:?} {dir} {shove}", body.profile);
                if doll.has_fallen() {
                    continue;
                }
                let weight = 9.81 * body.mass();
                let [left, right] = doll.foot_load().map(|f| f / weight);
                assert!((left + right - 1.0).abs() < 0.05 && (left - right).abs() < 0.1, "{left} {right}");
                assert!(doll.top_speed() < 0.05);
                // Quiet standing is light work, and the calves do much of it.
                let work = |name| {
                    let m = &doll.muscles;
                    m.named(name).map(|i| m.states[i].activation).fold(0.0, f32::max)
                };
                let hardest = work("");
                assert!(hardest < 0.35, "{hardest}");
                assert!(work("Gastrocnemius").max(work("Soleus")) > 0.03);
            }
        }
    }

    #[test]
    fn muscles_bend_joints_to_a_target() {
        use HumanBone::*;
        let body = man();
        let mut doll = Ragdoll::new(&body);
        doll.drive = Drive::HeldHips;
        let mut target = body.rest_pose();
        target.local_transforms[0].position.y += 0.4;
        doll.set_pose(&body, &target);
        let goals = [(LeftForearm, 90.0), (LeftThigh, 70.0), (RightShin, 80.0)];
        for (bone, flexion) in goals {
            body.set_angles(&mut target, bone as usize, JointAngles::degrees(flexion, 0.0, 0.0));
        }
        let mut pose = target.clone();
        for _ in 0..90 {
            pose = doll.step(&body, &target, DT);
        }
        for (bone, flexion) in goals {
            let got = body.angles(&pose, bone as usize).flexion.to_degrees();
            assert!((got - flexion).abs() < 4.0, "{bone:?}: {got} of {flexion}");
        }
        // The arm holds itself up with its flexors, not its extensors.
        let work = |name| {
            let m = &doll.muscles;
            let i = m.named(name).find(|&i| m.muscles[i].side == Side::Left);
            i.map_or(0.0, |i| m.states[i].activation)
        };
        assert!(work("Brachialis") > 2.0 * work("Triceps (long)"));
        assert!(work("Iliacus") > 2.0 * work("Gluteus maximus (lower)"));

        // Without muscle the same body cannot do it.
        for m in &mut doll.muscles.muscles {
            m.max_force *= 0.02;
        }
        for _ in 0..90 {
            pose = doll.step(&body, &target, DT);
        }
        assert!(body.angles(&pose, LeftThigh as usize).flexion.to_degrees() < 45.0);
    }

    #[test]
    fn muscles_follow_a_walk_far_from_the_origin() {
        let body = woman();
        let mut walk = crate::WalkCycle { root: Vec3::new(40.0, 0.0, 300.0), ..Default::default() };
        let mut doll = Ragdoll::new(&body);
        doll.drive = Drive::HeldHips;
        let first = walk.advance(&body, DT);
        let mut target = walk.advance(&body, DT);
        doll.set_motion(&body, &first, &target, DT);
        let (mut error, mut count) = (0.0, 0.0);
        let (mut effort, mut muscle_frames) = (0.0, 0.0);
        for i in 0..240 {
            target = walk.advance(&body, DT);
            let pose = doll.step(&body, &target, DT);
            effort += doll.muscles.states.iter().map(|s| s.activation).sum::<f32>();
            muscle_frames += doll.muscles.states.len() as f32;
            if i > 30 {
                for bone in [HumanBone::LeftThigh, HumanBone::LeftShin, HumanBone::RightShin] {
                    let f = |p: &Pose| body.angles(p, bone as usize).flexion.to_degrees();
                    error += (f(&pose) - f(&target)).powi(2);
                    count += 1.0;
                }
            }
            assert!(doll.joint_error() < 0.02 && doll.top_speed() < 9.0, "{i}");
        }
        let rms = (error / count).sqrt();
        assert!(rms < 7.0, "{rms} degrees");
        // An easy walk leaves most muscle in reserve.
        assert!(effort / muscle_frames < 0.15, "{}", effort / muscle_frames);
    }

    #[test]
    #[ignore = "timing, run with --release"]
    fn speed() {
        let body = man();
        let mut doll = Ragdoll::new(&body);
        let start = std::time::Instant::now();
        for _ in 0..300 {
            doll.step(&body, &body.rest_pose(), DT);
        }
        println!("{:.2} ms per frame", start.elapsed().as_secs_f64() * 1000.0 / 300.0);
    }
}
