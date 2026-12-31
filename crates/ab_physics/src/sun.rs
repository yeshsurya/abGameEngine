//! Day and night: where the sun stands, and how much the ground warms or cools the air.

use ab_math::Vec3;

/// Turning of the Earth as air feels it, 1/s: positive north of the equator.
pub fn turning(latitude: f32) -> f32 {
    2.0 * 7.292e-5 * latitude.to_radians().sin()
}

/// Direction toward the sun: `x` is east, `y` up and `z` south. `day` counts from 1 January and
/// `hour` is solar time, so the sun is highest at 12. Right to about a degree.
pub fn toward_sun(latitude: f32, day: f32, hour: f32) -> Vec3 {
    let tilt = -23.44_f32.to_radians() * (std::f32::consts::TAU * (day + 10.0) / 365.25).cos();
    let (lat, turn) = (latitude.to_radians(), ((hour - 12.0) * 15.0).to_radians());
    let north = tilt.sin() * lat.cos() - tilt.cos() * lat.sin() * turn.cos();
    let up = tilt.sin() * lat.sin() + tilt.cos() * lat.cos() * turn.cos();
    Vec3::new(-tilt.cos() * turn.sin(), up, -north).normalize()
}

/// What the ground is like.
#[derive(Clone, Copy, Debug)]
pub struct Ground {
    /// Share of sunlight thrown back: 0.2 grass, 0.35 sand, 0.8 fresh snow.
    pub albedo: f32,
    /// Heat that warms the air against heat that evaporates water: 0.5 damp fields, 5 desert,
    /// 0.1 sea.
    pub dryness: f32,
}

impl Ground {
    pub const GRASS: Self = Self { albedo: 0.2, dryness: 0.6 };
    pub const DESERT: Self = Self { albedo: 0.35, dryness: 5.0 };
    pub const SNOW: Self = Self { albedo: 0.8, dryness: 0.5 };

    /// Heat (K m/s) and vapor (m/s) that go into the air, for [`crate::Sky::heating`] and
    /// [`crate::Sky::moistening`]. `up` is the sun's height as `toward_sun(..).y`, `cover` the share
    /// of cloud. A budget of light in and out, with estimates for clear air and clouds.
    pub fn gives(&self, up: f32, cover: f32) -> (f32, f32) {
        let up = up.max(0.0);
        // Sunlight that gets through clear air, W per square meter.
        let sunshine = 1361.0 * up * 0.75_f32.powf(1.0 / up.max(0.05)).max(0.0);
        let absorbed = sunshine * (1.0 - self.albedo) * (1.0 - 0.7 * cover);
        let glow = 90.0 * (1.0 - 0.8 * cover);
        let net = absorbed - glow;
        // The soil takes a tenth by day and gives back half of the loss at night.
        let left = net * if net > 0.0 { 0.9 } else { 0.5 };
        let heat = left * self.dryness / (1.0 + self.dryness);
        // Little dew forms at night.
        let damp = (left - heat) * if net > 0.0 { 1.0 } else { 0.1 };
        let heat = if net > 0.0 { heat } else { left };
        (heat / (1.2 * 1004.0), damp / (1.2 * 2.5e6))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_stands_where_it_should() {
        let height = |lat, day, hour| toward_sun(lat, day, hour).y.asin().to_degrees();
        // Noon: 90 minus latitude plus tilt.
        assert!((height(52.0, 172.0, 12.0) - 61.4).abs() < 0.5);
        assert!((height(52.0, 355.0, 12.0) - 14.6).abs() < 0.5);
        assert!(height(19.0, 80.0, 6.0).abs() < 1.0);
        let morning = toward_sun(40.0, 172.0, 8.0);
        let noon = toward_sun(40.0, 172.0, 12.0);
        assert!(morning.x > 0.5 && noon.z > 0.2 && noon.x.abs() < 1e-3, "{morning} {noon}");
        assert!(height(80.0, 172.0, 0.0) > 0.0 && height(80.0, 355.0, 12.0) < 0.0);
    }

    #[test]
    fn ground_warms_by_day_and_cools_by_night() {
        let noon = Ground::GRASS.gives(0.9, 0.0);
        // Sunny land: up to about 0.2 K m/s and 1.5e-4 m/s.
        assert!((0.1..0.25).contains(&noon.0) && (0.8e-4..2e-4).contains(&noon.1), "{noon:?}");
        assert!(Ground::DESERT.gives(0.9, 0.0).0 > noon.0 && Ground::SNOW.gives(0.9, 0.0).0 < 0.5 * noon.0);
        let night = Ground::GRASS.gives(-0.5, 0.0);
        assert!((-0.06..-0.02).contains(&night.0), "{night:?}");
        assert!(Ground::GRASS.gives(-0.5, 1.0).0 > 0.4 * night.0);
        assert!((turning(45.0) - 1.03e-4).abs() < 1e-6);
    }
}
