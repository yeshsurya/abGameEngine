//! Skeletal hierarchy, pose blending, two-bone analytic IK, and physiological look-at solvers.

use ab_math::{Mat4, Quat, Transform, Vec3};

/// WebGL2 / GLES3 uniform-safe maximum joint count for GPU skinning matrices.
pub const MAX_SKIN_JOINTS: usize = 64;

/// A single joint (bone) in a hierarchical skeleton.
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_transform: Transform,
    pub inverse_bind_matrix: Mat4,
}

/// Local-space transforms for every joint in a [`Skeleton`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pose {
    pub local_transforms: Vec<Transform>,
}

impl Pose {
    /// Blends two poses using linear position/scale interpolation and shortest-path `Quat::slerp`.
    pub fn blend(a: &Pose, b: &Pose, alpha: f32) -> Pose {
        let t = alpha.clamp(0.0, 1.0);
        let len = a.local_transforms.len().max(b.local_transforms.len());
        let mut local_transforms = Vec::with_capacity(len);

        for i in 0..len {
            let ta = a
                .local_transforms
                .get(i)
                .copied()
                .unwrap_or(Transform::IDENTITY);
            let tb = b
                .local_transforms
                .get(i)
                .copied()
                .unwrap_or(Transform::IDENTITY);

            let position = ta.position.lerp(tb.position, t);
            let scale = ta.scale.lerp(tb.scale, t);
            let rotation = slerp_shortest(ta.rotation, tb.rotation, t);

            local_transforms.push(Transform {
                position,
                rotation,
                scale,
            });
        }

        Pose { local_transforms }
    }
}

/// Hierarchical skeleton supporting forward kinematics and GPU skinning matrix generation.
#[derive(Debug, Clone, Default)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

impl Skeleton {
    pub fn new(joints: Vec<Joint>) -> Self {
        Self { joints }
    }

    /// Finds the index of the first joint matching `name`.
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Builds a [`Pose`] initialized from each joint's `rest_transform`.
    pub fn rest_pose(&self) -> Pose {
        Pose {
            local_transforms: self.joints.iter().map(|j| j.rest_transform).collect(),
        }
    }

    /// Propagates local transforms from parent to child to compute world-space joint matrices.
    ///
    /// Supports both topologically sorted and arbitrarily ordered parent references safely.
    pub fn compute_world_matrices(&self, pose: &Pose) -> Vec<Mat4> {
        let count = self.joints.len();
        let mut world = vec![Mat4::IDENTITY; count];
        // 0 = unvisited, 1 = visiting (cycle guard), 2 = computed
        let mut state = vec![0u8; count];

        for i in 0..count {
            if state[i] == 0 {
                self.resolve_world_matrix(i, pose, &mut world, &mut state);
            }
        }

        world
    }

    fn resolve_world_matrix(
        &self,
        index: usize,
        pose: &Pose,
        world: &mut [Mat4],
        state: &mut [u8],
    ) {
        if state[index] == 2 {
            return;
        }
        state[index] = 1;

        let local = pose
            .local_transforms
            .get(index)
            .copied()
            .unwrap_or(self.joints[index].rest_transform)
            .to_matrix();

        let mat = match self.joints[index].parent {
            Some(parent_idx) if parent_idx < self.joints.len() && state[parent_idx] != 1 => {
                if state[parent_idx] == 0 {
                    self.resolve_world_matrix(parent_idx, pose, world, state);
                }
                world[parent_idx] * local
            }
            _ => local,
        };

        world[index] = mat;
        state[index] = 2;
    }

    /// Computes skinning matrices (`world[i] * inverse_bind_matrix[i]`), safely clamped and
    /// padded with [`Mat4::IDENTITY`] to [`MAX_SKIN_JOINTS`] for uniform buffer upload.
    pub fn compute_skin_matrices(&self, pose: &Pose) -> Vec<Mat4> {
        let world = self.compute_world_matrices(pose);
        let active_count = self.joints.len().min(MAX_SKIN_JOINTS);
        let mut skin = vec![Mat4::IDENTITY; MAX_SKIN_JOINTS];

        for i in 0..active_count {
            skin[i] = world[i] * self.joints[i].inverse_bind_matrix;
        }

        skin
    }
}

/// Shortest-path normalized spherical linear interpolation between two quaternions.
pub(crate) fn slerp_shortest(a: Quat, b: Quat, alpha: f32) -> Quat {
    let qa = if a.length_squared() > 1e-12 {
        a.normalize()
    } else {
        Quat::IDENTITY
    };
    let mut qb = if b.length_squared() > 1e-12 {
        b.normalize()
    } else {
        Quat::IDENTITY
    };
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    qa.slerp(qb, alpha.clamp(0.0, 1.0)).normalize()
}

/// Computes a safe unit rotation arc from `from` to `to`, using `fallback_axis` when antiparallel.
fn safe_rotation_arc(from: Vec3, to: Vec3, fallback_axis: Vec3) -> Quat {
    let a = from.normalize_or_zero();
    let b = to.normalize_or_zero();
    if a.length_squared() < 1e-12 || b.length_squared() < 1e-12 {
        return Quat::IDENTITY;
    }

    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999_999 {
        let axis = if fallback_axis.length_squared() > 1e-12 {
            let ortho = fallback_axis - a * fallback_axis.dot(a);
            if ortho.length_squared() > 1e-12 {
                ortho.normalize()
            } else {
                any_perpendicular(a)
            }
        } else {
            any_perpendicular(a)
        };
        return Quat::from_axis_angle(axis, core::f32::consts::PI);
    }

    Quat::from_rotation_arc(a, b).normalize()
}

fn any_perpendicular(v: Vec3) -> Vec3 {
    let helper = if v.dot(Vec3::Y).abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    v.cross(helper).normalize()
}

/// Analytic two-bone Inverse Kinematics solver using the Law of Cosines.
///
/// Given joint positions `root_pos` -> `mid_pos` -> `end_pos`, a desired `target` position,
/// and a `pole_dir` indicating the preferred bend direction for the mid joint (elbow / knee),
/// returns `(root_delta, mid_delta)` such that:
///
/// - `new_mid = root_pos + root_delta * (mid_pos - root_pos)`
/// - `new_end = new_mid + (root_delta * mid_delta) * (end_pos - mid_pos)`
///
/// This composition directly matches hierarchical parent-child skeletal rotations.
pub fn solve_two_bone_ik(
    root_pos: Vec3,
    mid_pos: Vec3,
    end_pos: Vec3,
    target: Vec3,
    pole_dir: Vec3,
) -> (Quat, Quat) {
    let upper = mid_pos - root_pos;
    let lower = end_pos - mid_pos;
    let l1 = upper.length();
    let l2 = lower.length();

    if l1 < 1e-6 || l2 < 1e-6 {
        return (Quat::IDENTITY, Quat::IDENTITY);
    }

    let u1 = upper / l1;
    let u2 = lower / l2;

    let to_target = target - root_pos;
    let raw_dist = to_target.length();
    let target_dir = if raw_dist > 1e-6 {
        to_target / raw_dist
    } else {
        u1
    };

    let reach_eps = 1e-5_f32.min(l1.min(l2) * 0.5);
    let min_reach = (l1 - l2).abs() + reach_eps;
    let max_reach = l1 + l2;
    let d = raw_dist.clamp(min_reach, max_reach);

    // Orthonormal bend direction in the plane defined by `target_dir` and `pole_dir`.
    let pole_proj = pole_dir - target_dir * pole_dir.dot(target_dir);
    let bend_dir = if pole_proj.length_squared() > 1e-10 {
        pole_proj.normalize()
    } else {
        let current_proj = upper - target_dir * upper.dot(target_dir);
        if current_proj.length_squared() > 1e-10 {
            current_proj.normalize()
        } else {
            any_perpendicular(target_dir)
        }
    };

    let bend_normal = target_dir.cross(bend_dir).normalize_or_zero();

    // Law of Cosines for angle at root between target_dir and desired upper bone:
    // l2^2 = l1^2 + d^2 - 2 * l1 * d * cos(alpha)
    let cos_alpha = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

    let desired_u1 = (target_dir * cos_alpha + bend_dir * sin_alpha).normalize();
    let desired_mid = root_pos + desired_u1 * l1;
    let desired_end = root_pos + target_dir * d;
    let desired_u2 = (desired_end - desired_mid).normalize_or_zero();

    let root_delta = safe_rotation_arc(u1, desired_u1, bend_normal);
    let desired_u2_in_root_frame = root_delta.inverse() * desired_u2;
    let mid_delta = safe_rotation_arc(u2, desired_u2_in_root_frame, root_delta.inverse() * bend_normal);

    (root_delta, mid_delta)
}

/// Computes a physiologically clamped head/eye look-at rotation from `current_forward` toward
/// `target_dir`, clamping yaw (horizontal) within `[-max_yaw_rad, max_yaw_rad]` and pitch
/// (vertical) within `[-max_pitch_rad, max_pitch_rad]`.
pub fn compute_look_at_rotation(
    current_forward: Vec3,
    target_dir: Vec3,
    max_yaw_rad: f32,
    max_pitch_rad: f32,
) -> Quat {
    let fwd = current_forward.normalize_or_zero();
    let tgt = target_dir.normalize_or_zero();
    if fwd.length_squared() < 1e-12 || tgt.length_squared() < 1e-12 {
        return Quat::IDENTITY;
    }

    let world_up = if fwd.dot(Vec3::Y).abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = fwd.cross(world_up).normalize();
    let up = right.cross(fwd).normalize();

    let local_x = tgt.dot(right);
    let local_y = tgt.dot(up);
    let local_z = tgt.dot(fwd);

    let max_yaw = max_yaw_rad.abs();
    let max_pitch = max_pitch_rad.abs();

    let yaw = (-local_x).atan2(local_z).clamp(-max_yaw, max_yaw);
    let horiz = (local_x * local_x + local_z * local_z).sqrt();
    let pitch = local_y.atan2(horiz).clamp(-max_pitch, max_pitch);

    let q_yaw = Quat::from_axis_angle(up, yaw);
    let q_pitch = Quat::from_axis_angle(right, pitch);
    (q_yaw * q_pitch).normalize()
}
