//! Lightweight deterministic PRNG for particle emission (zero external deps, WASM/Android safe).

use ab_math::Vec3;
use std::f32::consts::TAU;

#[derive(Debug, Clone)]
pub struct ParticleRng {
    state: u64,
}

impl Default for ParticleRng {
    fn default() -> Self {
        Self::new(0xA8_6A4E_E176_14E5)
    }
}

impl ParticleRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }

    /// Uniform random direction on the unit sphere.
    pub fn unit_sphere(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let theta = self.range(0.0, TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * theta.cos(), z, r * theta.sin())
    }

    /// Uniform random point inside a sphere of radius `radius`.
    pub fn inside_sphere(&mut self, radius: f32) -> Vec3 {
        let dir = self.unit_sphere();
        let r = self.next_f32().cbrt() * radius;
        dir * r
    }

    /// Random unit direction inside a cone centered around `axis` with `half_angle_rad`.
    pub fn cone_direction(&mut self, axis: Vec3, half_angle_rad: f32) -> Vec3 {
        let up = axis.normalize_or_zero();
        if up.length_squared() < 1e-6 {
            return Vec3::Y;
        }
        let ref_vec = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let tangent = up.cross(ref_vec).normalize();
        let bitangent = up.cross(tangent);

        let cos_max = half_angle_rad.clamp(0.0, std::f32::consts::PI).cos();
        let cos_theta = self.range(cos_max, 1.0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = self.range(0.0, TAU);

        (up * cos_theta + tangent * (sin_theta * phi.cos()) + bitangent * (sin_theta * phi.sin()))
            .normalize()
    }
}
