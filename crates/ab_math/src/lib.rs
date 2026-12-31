//! 3D math primitives, transforms, cameras, rays, and bounding volumes.

pub mod gravity;

pub use gravity::{Gravity, Planet, Zone};
pub use glam::{DMat3, DQuat, DVec3, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

/// 3D spatial transform (translation, rotation, scale).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }

    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self::from_position(Vec3::new(x, y, z))
    }

    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_uniform_scale(mut self, s: f32) -> Self {
        self.scale = Vec3::splat(s);
        self
    }

    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    pub fn from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Quat {
        Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll)
    }

    /// Computes the 4x4 local model matrix (`T * R * S`).
    pub fn to_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// Forward direction in right-handed coordinates (`-Z`).
    pub fn forward(&self) -> Vec3 {
        self.rotation * -Vec3::Z
    }

    /// Right direction in right-handed coordinates (`+X`).
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }

    /// Up direction in right-handed coordinates (`+Y`).
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }
}

/// Perspective 3D camera using right-handed coordinates and wgpu `[0, 1]` depth range.
#[derive(Debug, Clone, Copy)]
pub struct Camera3D {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_radians: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 2.5, 6.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_radians: 45.0_f32.to_radians(),
            aspect: 16.0 / 9.0,
            near: 0.1,
            far: 200.0,
        }
    }
}

impl Camera3D {
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye, self.target, self.up)
    }

    pub fn projection_matrix(&self) -> Mat4 {
        let aspect = if self.aspect.is_finite() && self.aspect > 0.01 {
            self.aspect
        } else {
            1.0
        };
        Mat4::perspective_rh(self.fov_y_radians, aspect, self.near, self.far)
    }

    pub fn view_projection_matrix(&self) -> Mat4 {
        self.projection_matrix() * self.view_matrix()
    }

    /// Positions the camera on an orbit sphere around `target`.
    pub fn set_orbit(&mut self, target: Vec3, distance: f32, yaw: f32, pitch: f32) {
        let clamped_pitch = pitch.clamp(-1.45, 1.45);
        let cos_pitch = clamped_pitch.cos();
        let offset = Vec3::new(
            distance * cos_pitch * yaw.sin(),
            distance * clamped_pitch.sin(),
            distance * cos_pitch * yaw.cos(),
        );
        self.target = target;
        self.eye = target + offset;
    }

    /// Generates a world-space ray from normalized screen coordinates `u, v in [0, 1]`.
    pub fn screen_to_ray(&self, u: f32, v: f32) -> Ray {
        let ndc_x = u * 2.0 - 1.0;
        let ndc_y = 1.0 - v * 2.0;
        let inv_vp = self.view_projection_matrix().inverse();

        let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near_world = near_clip.truncate() / near_clip.w;
        let far_world = far_clip.truncate() / far_clip.w;

        Ray {
            origin: near_world,
            direction: (far_world - near_world).normalize_or_zero(),
        }
    }
}

/// 3D Ray for picking and physics queries.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}

/// Axis-Aligned Bounding Box (AABB).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            min: center - half_extents,
            max: center + half_extents,
        }
    }

    pub fn intersects_aabb(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    /// Slab method ray-AABB intersection; returns closest hit distance `t >= 0`.
    pub fn intersect_ray(&self, ray: &Ray) -> Option<f32> {
        let mut t_min = 0.0_f32;
        let mut t_max = f32::INFINITY;

        for axis in 0..3 {
            let origin = ray.origin[axis];
            let dir = ray.direction[axis];
            if dir.abs() < 1e-6 {
                if origin < self.min[axis] || origin > self.max[axis] {
                    return None;
                }
            } else {
                let inv_d = 1.0 / dir;
                let mut t1 = (self.min[axis] - origin) * inv_d;
                let mut t2 = (self.max[axis] - origin) * inv_d;
                if t1 > t2 {
                    core::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }
        }

        Some(t_min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_matrix_translation() {
        let t = Transform::from_xyz(1.0, 2.0, 3.0);
        let p = t.to_matrix().transform_point3(Vec3::ZERO);
        assert!((p - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    }

    #[test]
    fn aabb_ray_hit_and_miss() {
        let box_aabb = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE);
        let hit_ray = Ray {
            origin: Vec3::new(0.0, 0.0, 5.0),
            direction: -Vec3::Z,
        };
        let miss_ray = Ray {
            origin: Vec3::new(3.0, 0.0, 5.0),
            direction: -Vec3::Z,
        };

        let t = box_aabb.intersect_ray(&hit_ray).expect("ray should hit");
        assert!((t - 4.0).abs() < 1e-4);
        assert!(box_aabb.intersect_ray(&miss_ray).is_none());
    }

    #[test]
    fn camera_orbit_distance() {
        let mut cam = Camera3D::default();
        cam.set_orbit(Vec3::ZERO, 10.0, 0.5, 0.3);
        assert!((cam.eye.length() - 10.0).abs() < 1e-4);
    }
}
