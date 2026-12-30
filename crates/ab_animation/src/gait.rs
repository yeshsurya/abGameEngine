//! Procedural walking driven by published sagittal joint angles.
//!
//! Hip, knee and ankle curves pass through normal-gait reference values (hip 30 flexion to 10
//! extension, knee peaks near 18 in stance and 60 in swing, ankle 10 dorsiflexion to 20
//! plantarflexion). Forward speed is not prescribed: the body advances by however far the planted
//! foot travels backward, so feet do not slide.

use ab_math::Vec3;

use crate::humanoid::{finger_joint, HumanBone, Humanoid, JointAngles, Side};
use crate::skeleton::Pose;

/// `(fraction of the gait cycle, degrees)`, starting at heel strike; the last key wraps around.
type Curve = [(f32, f32)];

const HIP: &Curve = &[(0.0, 28.0), (0.12, 24.0), (0.30, 6.0), (0.50, -10.0), (0.62, -2.0), (0.75, 20.0), (0.87, 30.0)];
const KNEE: &Curve = &[(0.0, 3.0), (0.14, 18.0), (0.38, 4.0), (0.50, 10.0), (0.62, 40.0), (0.72, 60.0), (0.86, 28.0), (0.96, 2.0)];
const ANKLE: &Curve = &[(0.0, 0.0), (0.08, -7.0), (0.30, 6.0), (0.45, 10.0), (0.62, -20.0), (0.75, -4.0), (0.88, 1.0)];
/// Toes stay flat on the ground while the heel lifts (estimate).
const TOES: &Curve = &[(0.0, 8.0), (0.10, 0.0), (0.42, 0.0), (0.58, 28.0), (0.68, 6.0), (0.90, 8.0)];

/// Periodic Catmull-Rom interpolation through `curve`.
fn sample(curve: &Curve, phase: f32) -> f32 {
    let n = curve.len();
    let p = phase.rem_euclid(1.0);
    let i = curve.iter().rposition(|k| k.0 <= p).unwrap_or(n - 1);
    let key = |k: isize| {
        let wrapped = k.rem_euclid(n as isize) as usize;
        let turns = k.div_euclid(n as isize) as f32;
        (curve[wrapped].0 + turns, curve[wrapped].1)
    };
    let i = i as isize;
    let (k0, k1, k2, k3) = (key(i - 1), key(i), key(i + 1), key(i + 2));
    let h = k2.0 - k1.0;
    let t = (p - k1.0) / h;
    let m1 = (k2.1 - k0.1) / (k2.0 - k0.0) * h;
    let m2 = (k3.1 - k1.1) / (k3.0 - k1.0) * h;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * k1.1
        + (t3 - 2.0 * t2 + t) * m1
        + (3.0 * t2 - 2.0 * t3) * k2.1
        + (t3 - t2) * m2
}

/// Walking state for one [`Humanoid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkCycle {
    /// Position in the gait cycle, `0..1`, where 0 is the left heel strike.
    pub phase: f32,
    /// Steps per minute. A comfortable walk is roughly 80 to 120.
    pub cadence: f32,
    /// Where the body has walked to, on the ground.
    pub root: Vec3,
}

impl Default for WalkCycle {
    fn default() -> Self {
        Self {
            phase: 0.0,
            cadence: 108.0,
            root: Vec3::ZERO,
        }
    }
}

impl WalkCycle {
    /// Joint angles at a point in the cycle, before the body is placed on the ground.
    pub fn angles(body: &Humanoid, phase: f32) -> Pose {
        let mut pose = body.rest_pose();
        let mut set = |joint: usize, f: f32, a: f32, t: f32| {
            body.set_angles(&mut pose, joint, JointAngles::degrees(f, a, t));
        };
        let wave = |offset: f32| (std::f32::consts::TAU * (phase + offset)).cos();

        for side in Side::BOTH {
            let p = phase + if side == Side::Left { 0.0 } else { 0.5 };
            set(side.bone(HumanBone::LeftThigh), sample(HIP, p), -2.0, 0.0);
            set(side.bone(HumanBone::LeftShin), sample(KNEE, p), 0.0, 0.0);
            set(side.bone(HumanBone::LeftFoot), sample(ANKLE, p), 0.0, 0.0);
            set(side.bone(HumanBone::LeftToes), sample(TOES, p), 0.0, 0.0);

            // Arms swing against the leg on the same side (amplitudes are estimates).
            let swing = -(std::f32::consts::TAU * p).cos();
            set(side.bone(HumanBone::LeftUpperArm), 2.0 + 18.0 * swing, 7.0, 0.0);
            set(side.bone(HumanBone::LeftForearm), 20.0 + 10.0 * swing, 0.0, 15.0);
            for finger in 0..5 {
                for segment in 0..3 {
                    let curl = if finger == 0 { 8.0 } else { 14.0 + 3.0 * finger as f32 };
                    set(finger_joint(side, finger, segment), curl, 0.0, 0.0);
                }
            }
        }
        // The pelvis turns 5 degrees with the leading leg and the chest counters it.
        let turn = -5.0 * wave(0.0);
        set(HumanBone::Hips as usize, 0.0, 0.0, turn);
        set(HumanBone::Spine as usize, 2.0, 0.0, -turn * 0.6);
        set(HumanBone::Chest as usize, 1.0, 0.0, -turn);
        set(HumanBone::UpperChest as usize, 0.0, 0.0, 0.0);
        set(HumanBone::Neck as usize, -2.0, 0.0, turn * 0.3);
        set(HumanBone::Head as usize, -1.0, 0.0, turn * 0.3);
        pose
    }

    /// Advances the walk and returns the pose, standing on the ground plane at `root`.
    pub fn advance(&mut self, body: &Humanoid, dt: f32) -> Pose {
        let before = Self::angles(body, self.phase);
        self.phase = (self.phase + dt * self.cadence / 120.0).rem_euclid(1.0);
        let mut pose = Self::angles(body, self.phase);

        // The stance foot's lowest sole point stays put on the ground, so the body moves instead.
        // Weight passes to a new foot shortly after its heel strike.
        let old = body.skeleton.compute_world_matrices(&before);
        let new = body.skeleton.compute_world_matrices(&pose);
        let stance = if (0.06..0.56).contains(&self.phase) {
            Side::Left
        } else {
            Side::Right
        };
        let (mut lowest, mut support, mut slide) = (f32::MAX, f32::MAX, 0.0);
        for side in Side::BOTH {
            for (a, b) in body
                .sole_points(&old, side)
                .into_iter()
                .zip(body.sole_points(&new, side))
            {
                lowest = lowest.min(b.y);
                if side == stance && b.y < support {
                    support = b.y;
                    slide = b.z - a.z;
                }
            }
        }
        self.root.z -= slide;
        let hips = &mut pose.local_transforms[HumanBone::Hips as usize].position;
        *hips += Vec3::new(self.root.x, self.root.y - lowest, self.root.z);
        pose
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::BodyProfile;

    #[test]
    fn curves_pass_through_their_keys_and_wrap() {
        for curve in [HIP, KNEE, ANKLE, TOES] {
            for &(t, v) in curve {
                assert!((sample(curve, t) - v).abs() < 1e-3);
            }
            assert!((sample(curve, 0.9999) - sample(curve, 0.0001)).abs() < 0.3);
        }
    }

    #[test]
    fn walking_speed_and_bounce_emerge_at_human_values() {
        for profile in [BodyProfile::Female, BodyProfile::Male] {
            let body = Humanoid::new(profile, 1.70, 68.0);
            let mut walk = WalkCycle::default();
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            let seconds = 10.0;
            for _ in 0..(seconds * 60.0) as usize {
                let mut pose = walk.advance(&body, 1.0 / 60.0);
                let world = body.skeleton.compute_world_matrices(&pose);
                let com = body.center_of_mass(&world).y;
                low = low.min(com);
                high = high.max(com);
                // Never below the floor, and always inside the joint limits.
                for side in Side::BOTH {
                    assert!(body.sole_points(&world, side).iter().all(|p| p.y > -1e-3));
                }
                let before = pose.clone();
                body.clamp_pose(&mut pose);
                for (a, b) in before.local_transforms.iter().zip(&pose.local_transforms) {
                    assert!(a.rotation.angle_between(b.rotation) < 2e-3);
                }
            }
            let speed = walk.root.z / seconds;
            assert!((0.9..1.6).contains(&speed), "{profile:?} speed {speed} m/s");
            assert!((0.01..0.08).contains(&(high - low)), "bounce {}", high - low);
        }
    }
}
