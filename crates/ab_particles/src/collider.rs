//! Environment colliders (Plane, AABB, Sphere, ContainerBox) with bounce & Coulomb friction.

use ab_math::{Aabb, Vec3};

/// Physical obstacle or containment volume that particles collide against.
#[derive(Debug, Clone, Copy)]
pub enum Collider {
    /// Infinite half-space defined by `dot(normal, p) >= offset`.
    Plane {
        normal: Vec3,
        offset: f32,
        restitution: f32,
        friction: f32,
    },
    /// Solid axis-aligned box (particles bounce off the exterior).
    SolidBox {
        aabb: Aabb,
        restitution: f32,
        friction: f32,
    },
    /// Solid sphere obstacle (particles bounce off the exterior).
    SolidSphere {
        center: Vec3,
        radius: f32,
        restitution: f32,
        friction: f32,
    },
    /// Solid capsule: a sphere swept along the segment `a`-`b` (limbs, necks, torsos).
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
        restitution: f32,
        friction: f32,
    },
    /// Hollow bounding box keeping particles contained inside `[min, max]`.
    ContainerBox {
        min: Vec3,
        max: Vec3,
        restitution: f32,
        friction: f32,
    },
}

impl Collider {
    pub fn floor(y: f32, restitution: f32, friction: f32) -> Self {
        Self::Plane {
            normal: Vec3::Y,
            offset: y,
            restitution,
            friction,
        }
    }

    pub fn solid_box(center: Vec3, half_extents: Vec3, restitution: f32, friction: f32) -> Self {
        Self::SolidBox {
            aabb: Aabb::from_center_half_extents(center, half_extents),
            restitution,
            friction,
        }
    }

    pub fn container(min: Vec3, max: Vec3, restitution: f32, friction: f32) -> Self {
        Self::ContainerBox {
            min,
            max,
            restitution,
            friction,
        }
    }
}

/// Applies bounce (normal impulse) and tangential friction after a surface contact.
#[inline]
fn apply_surface_response(vel: &mut Vec3, normal: Vec3, restitution: f32, friction: f32) {
    let vn = vel.dot(normal);
    if vn < 0.0 {
        let v_normal = normal * vn;
        let v_tangent = *vel - v_normal;
        let friction_factor = (1.0 - friction.clamp(0.0, 1.0)).max(0.0);
        *vel = v_tangent * friction_factor - v_normal * restitution.clamp(0.0, 1.0);
    }
}

/// Resolves a spherical particle (`pos`, `vel`, `radius`) against a [`Collider`].
/// Returns `true` if a collision occurred.
pub fn resolve_collider(pos: &mut Vec3, vel: &mut Vec3, radius: f32, collider: &Collider) -> bool {
    match *collider {
        Collider::Plane {
            normal,
            offset,
            restitution,
            friction,
        } => {
            let n = normal.normalize_or_zero();
            let signed_dist = n.dot(*pos) - offset;
            if signed_dist < radius {
                *pos += n * (radius - signed_dist);
                apply_surface_response(vel, n, restitution, friction);
                return true;
            }
            false
        }
        Collider::SolidSphere {
            center,
            radius: sr,
            restitution,
            friction,
        } => {
            let delta = *pos - center;
            let dist_sq = delta.length_squared();
            let min_dist = radius + sr;
            if dist_sq < min_dist * min_dist {
                let dist = dist_sq.sqrt();
                let n = if dist > 1e-5 { delta / dist } else { Vec3::Y };
                *pos = center + n * min_dist;
                apply_surface_response(vel, n, restitution, friction);
                return true;
            }
            false
        }
        Collider::Capsule {
            a,
            b,
            radius: capsule_radius,
            restitution,
            friction,
        } => {
            let axis = b - a;
            let t = if axis.length_squared() > 1e-10 {
                ((*pos - a).dot(axis) / axis.length_squared()).clamp(0.0, 1.0)
            } else {
                0.0
            };
            resolve_collider(
                pos,
                vel,
                radius,
                &Collider::SolidSphere {
                    center: a + axis * t,
                    radius: capsule_radius,
                    restitution,
                    friction,
                },
            )
        }
        Collider::SolidBox {
            aabb,
            restitution,
            friction,
        } => {
            let closest = pos.clamp(aabb.min, aabb.max);
            let delta = *pos - closest;
            let dist_sq = delta.length_squared();

            if dist_sq > radius * radius {
                return false;
            }

            if dist_sq > 1e-10 {
                let dist = dist_sq.sqrt();
                let n = delta / dist;
                *pos = closest + n * radius;
                apply_surface_response(vel, n, restitution, friction);
            } else {
                // Particle center is inside the AABB: push out along nearest face.
                let dx_min = (pos.x - aabb.min.x).abs();
                let dx_max = (aabb.max.x - pos.x).abs();
                let dy_min = (pos.y - aabb.min.y).abs();
                let dy_max = (aabb.max.y - pos.y).abs();
                let dz_min = (pos.z - aabb.min.z).abs();
                let dz_max = (aabb.max.z - pos.z).abs();

                let min_pen = dx_min
                    .min(dx_max)
                    .min(dy_min)
                    .min(dy_max)
                    .min(dz_min)
                    .min(dz_max);

                let n = if (min_pen - dy_max).abs() < 1e-5 {
                    pos.y = aabb.max.y + radius;
                    Vec3::Y
                } else if (min_pen - dy_min).abs() < 1e-5 {
                    pos.y = aabb.min.y - radius;
                    -Vec3::Y
                } else if (min_pen - dx_max).abs() < 1e-5 {
                    pos.x = aabb.max.x + radius;
                    Vec3::X
                } else if (min_pen - dx_min).abs() < 1e-5 {
                    pos.x = aabb.min.x - radius;
                    -Vec3::X
                } else if (min_pen - dz_max).abs() < 1e-5 {
                    pos.z = aabb.max.z + radius;
                    Vec3::Z
                } else {
                    pos.z = aabb.min.z - radius;
                    -Vec3::Z
                };
                apply_surface_response(vel, n, restitution, friction);
            }
            true
        }
        Collider::ContainerBox {
            min,
            max,
            restitution,
            friction,
        } => {
            let mut hit = false;
            let lo = min + Vec3::splat(radius);
            let hi = max - Vec3::splat(radius);

            if pos.x < lo.x {
                pos.x = lo.x;
                apply_surface_response(vel, Vec3::X, restitution, friction);
                hit = true;
            } else if pos.x > hi.x {
                pos.x = hi.x;
                apply_surface_response(vel, -Vec3::X, restitution, friction);
                hit = true;
            }

            if pos.y < lo.y {
                pos.y = lo.y;
                apply_surface_response(vel, Vec3::Y, restitution, friction);
                hit = true;
            } else if pos.y > hi.y {
                pos.y = hi.y;
                apply_surface_response(vel, -Vec3::Y, restitution, friction);
                hit = true;
            }

            if pos.z < lo.z {
                pos.z = lo.z;
                apply_surface_response(vel, Vec3::Z, restitution, friction);
                hit = true;
            } else if pos.z > hi.z {
                pos.z = hi.z;
                apply_surface_response(vel, -Vec3::Z, restitution, friction);
                hit = true;
            }
            hit
        }
    }
}
