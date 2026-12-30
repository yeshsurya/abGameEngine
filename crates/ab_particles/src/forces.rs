//! 3D physical force fields (Wind, Point Attractor/Repulsor, Vortex) shared across all 3 levels.

use ab_math::Vec3;

#[derive(Debug, Clone, Copy)]
pub enum ForceField {
    /// Constant directional wind with subtle spatial turbulence.
    Wind {
        direction: Vec3,
        strength: f32,
        turbulence: f32,
    },
    /// Pulls particles inward (`strength > 0`) or pushes outward (`strength < 0`).
    PointAttractor {
        position: Vec3,
        strength: f32,
        min_radius: f32,
        max_radius: f32,
    },
    /// Swirling tornado/whirlpool around an axis.
    Vortex {
        center: Vec3,
        axis: Vec3,
        tangential_strength: f32,
        inward_strength: f32,
        max_radius: f32,
    },
}

impl ForceField {
    /// Computes acceleration vector applied to a particle at `pos` at simulation `time`.
    pub fn sample_acceleration(&self, pos: Vec3, time: f32) -> Vec3 {
        match *self {
            ForceField::Wind {
                direction,
                strength,
                turbulence,
            } => {
                let dir = direction.normalize_or_zero();
                let gust = if turbulence > 0.0 {
                    let wave = (pos.x * 0.9 + time * 3.1).sin() * (pos.z * 0.7 - time * 2.3).cos();
                    Vec3::new(wave, (pos.y * 1.1 + time * 2.7).sin() * 0.4, -wave) * turbulence
                } else {
                    Vec3::ZERO
                };
                dir * strength + gust
            }
            ForceField::PointAttractor {
                position,
                strength,
                min_radius,
                max_radius,
            } => {
                let delta = position - pos;
                let dist = delta.length();
                if dist > max_radius || dist < 1e-5 {
                    return Vec3::ZERO;
                }
                let eff_dist = dist.max(min_radius.max(0.25));
                let falloff = 1.0 - (dist / max_radius.max(1e-3)).clamp(0.0, 1.0);
                (delta / dist) * (strength * falloff / eff_dist)
            }
            ForceField::Vortex {
                center,
                axis,
                tangential_strength,
                inward_strength,
                max_radius,
            } => {
                let axis = axis.normalize_or_zero();
                let rel = pos - center;
                let radial = rel - axis * rel.dot(axis);
                let dist = radial.length();
                if dist > max_radius || dist < 1e-4 {
                    return Vec3::ZERO;
                }
                let falloff = 1.0 - (dist / max_radius.max(1e-3)).clamp(0.0, 1.0);
                let radial_dir = radial / dist;
                let tangent = axis.cross(radial_dir).normalize_or_zero();
                (tangent * tangential_strength - radial_dir * inward_strength) * falloff
            }
        }
    }
}
