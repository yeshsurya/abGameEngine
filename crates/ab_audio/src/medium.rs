//! Air as a medium for sound: its speed, absorption, ground reflection and diffraction around walls.
//!
//! Sources:
//! - Speed of sound and density of moist air: Cramer (1993), *J. Acoust. Soc. Am.* 93, simplified to
//!   ideal-gas mixture of dry air and water vapor with Bolton (1980) saturation vapor pressure.
//! - Absorption of sound by the air (classical, rotational, and vibrational relaxation of oxygen and
//!   nitrogen): ISO 9613-1:1993 / Bass, Sutherland, Zuckerwar, Blackstock & Hester (1995).
//! - Porous ground impedance and plane-wave reflection: Delany & Bazley (1970), *Applied Acoustics* 3.
//! - Diffraction over and around barriers: Maekawa (1968), *Applied Acoustics* 1.
//!
//! Units are meters, kilograms, seconds, pascals, kelvin and hertz.

use ab_math::Vec3;

/// Reference atmospheric pressure at sea level, Pa.
pub const REFERENCE_PRESSURE: f32 = 101_325.0;
/// Reference air temperature (20 C), K.
pub const REFERENCE_TEMPERATURE: f32 = 293.15;
/// Triple-point temperature of water, K, used by ISO 9613-1 vapor-pressure formula.
const TRIPLE_POINT: f32 = 273.16;

/// Effective air-flow resistivities of ground surfaces, Pa s / m^2 (Delany & Bazley 1970; Embleton et al. 1983).
pub mod ground_resistivity {
    pub const FRESH_SNOW: f32 = 20_000.0;
    pub const FOREST_FLOOR: f32 = 60_000.0;
    pub const GRASS: f32 = 200_000.0;
    pub const SAND: f32 = 350_000.0;
    pub const WET_SOIL: f32 = 2_000_000.0;
    pub const ROCK: f32 = 30_000_000.0;
    pub const WATER_OR_STEEL: f32 = 100_000_000.0;
}

/// Physical state of the air and ground through which sound travels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Medium {
    /// Air temperature, K.
    pub temperature: f32,
    /// Ambient barometric pressure, Pa.
    pub pressure: f32,
    /// Relative humidity, 0..=1.
    pub humidity: f32,
    /// Mean wind velocity at listener/source height, m/s.
    pub wind: Vec3,
    /// Effective porous flow resistivity of the ground, Pa s / m^2; see [`ground_resistivity`].
    pub ground_resistivity: f32,
    /// Height of the ground plane below the scene, m (`None` in open space / free field).
    pub ground_height: Option<f32>,
}

impl Default for Medium {
    fn default() -> Self {
        Self {
            temperature: REFERENCE_TEMPERATURE,
            pressure: REFERENCE_PRESSURE,
            humidity: 0.50,
            wind: Vec3::ZERO,
            ground_resistivity: ground_resistivity::GRASS,
            ground_height: Some(0.0),
        }
    }
}

impl Medium {
    /// Molar concentration of water vapor in percent, ISO 9613-1 eq. (B.1)-(B.2).
    pub fn molar_humidity_percent(&self) -> f32 {
        let t = self.temperature.clamp(210.0, 350.0);
        let rh_pct = (self.humidity.clamp(0.0, 1.0)) * 100.0;
        if rh_pct <= 0.0 {
            return 0.0;
        }
        let p_ratio = (self.pressure.max(1000.0)) / REFERENCE_PRESSURE;
        let c = -6.8346 * (TRIPLE_POINT / t).powf(1.261) + 4.6151;
        let p_sat_over_pref = 10.0_f32.powf(c);
        rh_pct * p_sat_over_pref / p_ratio
    }

    /// Density of moist air, kg/m^3.
    pub fn density(&self) -> f32 {
        let t = self.temperature.clamp(150.0, 2000.0);
        let p = self.pressure.max(100.0);
        let h_mol = (self.molar_humidity_percent() * 0.01).clamp(0.0, 0.2);
        // Dry air R = 287.058 J/(kg K); water vapor is lighter (ratio M_v / M_d = 0.62198).
        let r_moist = 287.058 * (1.0 + 0.6078 * h_mol);
        p / (r_moist * t)
    }

    /// Adiabatic speed of sound in moist air, m/s (Laplace / Cramer 1993).
    pub fn speed_of_sound(&self) -> f32 {
        let t = self.temperature.clamp(150.0, 2000.0);
        let h_mol = (self.molar_humidity_percent() * 0.01).clamp(0.0, 0.2);
        // Moist air raises R/M slightly more than it lowers gamma from 1.400 to ~1.399.
        let gamma = 1.400 - 0.07 * h_mol;
        let r_moist = 287.058 * (1.0 + 0.6078 * h_mol);
        (gamma * r_moist * t).sqrt()
    }

    /// Effective wave propagation speed along a unit direction `dir` (source -> listener), m/s.
    pub fn effective_speed(&self, dir: Vec3) -> f32 {
        (self.speed_of_sound() + self.wind.dot(dir)).max(40.0)
    }

    /// Characteristic specific acoustic impedance `rho * c`, Pa s / m (rayls).
    pub fn impedance(&self) -> f32 {
        self.density() * self.speed_of_sound()
    }

    /// Atmospheric sound attenuation coefficient in dB/m at `freq_hz`, by ISO 9613-1:1993.
    pub fn absorption_db_per_m(&self, freq_hz: f32) -> f32 {
        let f = freq_hz.max(1.0);
        let t = self.temperature.clamp(220.0, 340.0);
        let p_a = self.pressure.max(1000.0) / REFERENCE_PRESSURE;
        let t_rel = t / REFERENCE_TEMPERATURE;
        let h = self.molar_humidity_percent().clamp(0.001, 15.0);

        // Oxygen and nitrogen vibrational relaxation frequencies, Hz (ISO 9613-1 eqs. 3 & 4).
        let f_ro = p_a * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
        let f_rn = p_a
            * t_rel.powf(-0.5)
            * (9.0 + 280.0 * h * (-4.170 * (t_rel.powf(-1.0 / 3.0) - 1.0)).exp());

        let f2 = f * f;
        let classical_rot = 1.84e-11 * (1.0 / p_a) * t_rel.sqrt();
        let vib_o = 0.01275 * (-2239.1 / t).exp() / (f_ro + f2 / f_ro);
        let vib_n = 0.1068 * (-3352.0 / t).exp() / (f_rn + f2 / f_rn);

        8.686 * f2 * (classical_rot + t_rel.powf(-2.5) * (vib_o + vib_n))
    }

    /// Linear pressure amplitude transmittance `0..=1` after traveling `distance_m` through air.
    pub fn air_transmittance(&self, freq_hz: f32, distance_m: f32) -> f32 {
        let db = self.absorption_db_per_m(freq_hz) * distance_m.max(0.0);
        10.0_f32.powf(-db / 20.0)
    }

    /// Magnitude of the spherical/plane-wave reflection coefficient `0..=1` from porous ground
    /// at frequency `freq_hz` and `sin(grazing_angle)`, by Delany & Bazley (1970).
    pub fn ground_reflection_magnitude(&self, freq_hz: f32, sin_grazing: f32) -> f32 {
        let f = freq_hz.max(20.0);
        let sigma = self.ground_resistivity.max(1_000.0);
        let sin_psi = sin_grazing.clamp(0.01, 1.0);
        // Delany-Bazley dimensionless parameter X = rho_0 * f / sigma (SI equivalent of CGS f/sigma_cgs).
        let x = (self.density() * f / sigma).clamp(1e-4, 100.0);
        let zr = 1.0 + 0.0571 * x.powf(-0.754);
        let zi = 0.0870 * x.powf(-0.732);
        // Reflection coefficient R = (Z_n sin(psi) - 1) / (Z_n sin(psi) + 1) where Z_n = zr + i zi.
        let num_r = zr * sin_psi - 1.0;
        let den_r = zr * sin_psi + 1.0;
        let im = zi * sin_psi;
        let num2 = num_r * num_r + im * im;
        let den2 = (den_r * den_r + im * im).max(1e-9);
        (num2 / den2).sqrt().clamp(0.0, 1.0)
    }
}

/// Solid obstacle in the scene that casts an acoustic shadow and diffracts sound around its edges.
#[derive(Clone, Copy, Debug)]
pub enum AcousticObstacle {
    /// Sphere centered at `center` with `radius`, m.
    Sphere { center: Vec3, radius: f32 },
    /// Oriented or axis-aligned box with `center` and half-extents `half`, m.
    Box { center: Vec3, half: Vec3 },
    /// Vertical wall segment from `(from[0], from[1])` to `(to[0], to[1])` on `(x, z)` of height `height`, m.
    Wall { from: [f32; 2], to: [f32; 2], base: f32, height: f32 },
}

impl AcousticObstacle {
    /// Path-length excess `delta = |SA| + |AL| - |SL|` in meters around this obstacle (`0.0` when
    /// the direct line of sight from `source` to `listener` is clear).
    pub fn path_excess(&self, source: Vec3, listener: Vec3) -> f32 {
        let seg = listener - source;
        let direct = seg.length();
        if direct < 1e-4 {
            return 0.0;
        }
        let dir = seg / direct;

        match *self {
            Self::Sphere { center, radius } => {
                if radius <= 0.0 {
                    return 0.0;
                }
                let t = (center - source).dot(dir).clamp(0.0, direct);
                if t <= 1e-4 || t >= direct - 1e-4 {
                    return 0.0;
                }
                let closest = source + dir * t;
                let miss = (center - closest).length();
                if miss >= radius {
                    return 0.0;
                }
                let radial = (closest - center).try_normalize().unwrap_or(Vec3::Y);
                let apex = center + radial * radius;
                ((apex - source).length() + (listener - apex).length() - direct).max(0.0)
            }
            Self::Box { center, half } => {
                let min = center - half;
                let max = center + half;
                let Some((t_enter, t_exit)) = ray_aabb(source, dir, min, max) else {
                    return 0.0;
                };
                if t_exit <= 0.02 || t_enter >= direct - 0.02 {
                    return 0.0;
                }
                let mid = source + dir * (0.5 * (t_enter.max(0.0) + t_exit.min(direct)));
                // Candidate diffraction edges: over the top (+Y) or around the two lateral sides.
                let over_top = Vec3::new(mid.x.clamp(min.x, max.x), max.y, mid.z.clamp(min.z, max.z));
                let side_x_neg = Vec3::new(min.x, mid.y.clamp(min.y, max.y), mid.z.clamp(min.z, max.z));
                let side_x_pos = Vec3::new(max.x, mid.y.clamp(min.y, max.y), mid.z.clamp(min.z, max.z));
                let side_z_neg = Vec3::new(mid.x.clamp(min.x, max.x), mid.y.clamp(min.y, max.y), min.z);
                let side_z_pos = Vec3::new(mid.x.clamp(min.x, max.x), mid.y.clamp(min.y, max.y), max.z);

                [over_top, side_x_neg, side_x_pos, side_z_neg, side_z_pos]
                    .into_iter()
                    .map(|apex| ((apex - source).length() + (listener - apex).length() - direct).max(0.0))
                    .fold(f32::MAX, f32::min)
            }
            Self::Wall { from, to, base, height } => {
                let a = Vec3::new(from[0], 0.0, from[1]);
                let b = Vec3::new(to[0], 0.0, to[1]);
                let s2 = Vec3::new(source.x, 0.0, source.z);
                let l2 = Vec3::new(listener.x, 0.0, listener.z);
                let Some((u, v)) = segment_intersection_2d(s2, l2, a, b) else {
                    return 0.0;
                };
                if u <= 0.01 || u >= 0.99 {
                    return 0.0;
                }
                let ray_y = source.y + (listener.y - source.y) * u;
                let top_y = base + height;
                if ray_y >= top_y || ray_y < base {
                    return 0.0;
                }
                let cross_xz = a.lerp(b, v);
                let over_top = Vec3::new(cross_xz.x, top_y, cross_xz.z);
                let around_a = Vec3::new(a.x, ray_y.clamp(base, top_y), a.z);
                let around_b = Vec3::new(b.x, ray_y.clamp(base, top_y), b.z);
                [over_top, around_a, around_b]
                    .into_iter()
                    .map(|apex| ((apex - source).length() + (listener - apex).length() - direct).max(0.0))
                    .fold(f32::MAX, f32::min)
            }
        }
    }
}

/// Maekawa (1968) barrier diffraction pressure transmittance `0..=1` for path-length excess
/// `delta_m` (`>= 0` in geometric shadow) at `freq_hz` and sound speed `c`.
pub fn maekawa_diffraction_gain(delta_m: f32, freq_hz: f32, speed_of_sound: f32) -> f32 {
    if delta_m <= 0.0 {
        return 1.0;
    }
    let wavelength = (speed_of_sound.max(40.0) / freq_hz.max(20.0)).max(1e-4);
    let fresnel_n = 2.0 * delta_m / wavelength;
    // Maekawa's empirical curve: Delta L = 10 log10(3 + 20 N) dB (5 dB right at shadow line N -> 0+,
    // smoothly blended across the grazing millimeter N in 0..0.05 so moving past an edge never clicks).
    let raw_db = 10.0 * (3.0 + 20.0 * fresnel_n).log10();
    let blend = (fresnel_n / 0.05).clamp(0.0, 1.0);
    let db = raw_db * blend;
    10.0_f32.powf(-db / 20.0)
}

/// Combined excess path across all obstacles between `source` and `listener`.
pub fn total_path_excess(obstacles: &[AcousticObstacle], source: Vec3, listener: Vec3) -> f32 {
    // Deygout / dominant-edge sum: largest single barrier dominates, secondary barriers add attenuated excess.
    let mut best = 0.0_f32;
    let mut rest = 0.0_f32;
    for obs in obstacles {
        let d = obs.path_excess(source, listener);
        if d > best {
            rest += 0.35 * best;
            best = d;
        } else {
            rest += 0.35 * d;
        }
    }
    best + rest
}

fn ray_aabb(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<(f32, f32)> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = min[axis];
        let hi = max[axis];
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let mut t1 = (lo - o) / d;
            let mut t2 = (hi - o) / d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}

fn segment_intersection_2d(p: Vec3, p2: Vec3, q: Vec3, q2: Vec3) -> Option<(f32, f32)> {
    let r = p2 - p;
    let s = q2 - q;
    let cross = |a: Vec3, b: Vec3| a.x * b.z - a.z * b.x;
    let rxs = cross(r, s);
    if rxs.abs() < 1e-8 {
        return None;
    }
    let qp = q - p;
    let t = cross(qp, s) / rxs;
    let u = cross(qp, r) / rxs;
    ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some((t, u))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_of_sound_matches_thermodynamics() {
        let dry_20c = Medium { humidity: 0.0, ..Medium::default() };
        // Standard dry air at 20 C (293.15 K): 343.2 m/s; at 0 C (273.15 K): 331.3 m/s.
        assert!((dry_20c.speed_of_sound() - 343.2).abs() < 0.4);
        let dry_0c = Medium { temperature: 273.15, humidity: 0.0, ..Medium::default() };
        assert!((dry_0c.speed_of_sound() - 331.3).abs() < 0.4);
        // Humid warm air conducts sound slightly faster than dry air because water vapor has lower molar mass.
        let humid_20c = Medium { humidity: 0.90, ..Medium::default() };
        assert!(humid_20c.speed_of_sound() > dry_20c.speed_of_sound());
    }

    #[test]
    fn iso_9613_1_air_absorption_matches_standard_table() {
        // ISO 9613-1 Table 1 at 20 C, 50% RH, 101.325 kPa:
        //   250 Hz -> ~0.0011 dB/m
        //  1000 Hz -> ~0.0050 dB/m
        //  4000 Hz -> ~0.029-0.033 dB/m
        //  8000 Hz -> ~0.104-0.108 dB/m
        let air = Medium::default();
        let a250 = air.absorption_db_per_m(250.0);
        let a1k = air.absorption_db_per_m(1000.0);
        let a4k = air.absorption_db_per_m(4000.0);
        let a8k = air.absorption_db_per_m(8000.0);
        assert!((a250 - 0.0011).abs() < 0.0004, "250 Hz: {a250}");
        assert!((a1k - 0.0050).abs() < 0.0010, "1 kHz: {a1k}");
        assert!((a4k - 0.030).abs() < 0.005, "4 kHz: {a4k}");
        assert!((a8k - 0.105).abs() < 0.015, "8 kHz: {a8k}");
    }

    #[test]
    fn porous_snow_absorbs_far_more_than_rock() {
        let snow = Medium { ground_resistivity: ground_resistivity::FRESH_SNOW, ..Medium::default() };
        let rock = Medium { ground_resistivity: ground_resistivity::ROCK, ..Medium::default() };
        let r_snow = snow.ground_reflection_magnitude(1500.0, 0.25);
        let r_rock = rock.ground_reflection_magnitude(1500.0, 0.25);
        assert!(r_rock > 0.90, "rock reflection = {r_rock}");
        // Fresh snow reflects ~0.50 in amplitude (~25% energy reflected, ~75% absorbed into pores).
        assert!(r_snow < 0.55, "snow reflection = {r_snow}");
    }

    #[test]
    fn maekawa_wall_diffraction_attenuates_highs_more_than_lows() {
        let wall = AcousticObstacle::Wall { from: [0.0, -20.0], to: [0.0, 20.0], base: 0.0, height: 3.0 };
        let src = Vec3::new(-6.0, 1.2, 0.0);
        let ear = Vec3::new(6.0, 1.2, 0.0);
        let delta = wall.path_excess(src, ear);
        assert!(delta > 0.45, "expected positive detour over 3m wall, got {delta}");

        let low = maekawa_diffraction_gain(delta, 100.0, 343.2);
        let high = maekawa_diffraction_gain(delta, 4000.0, 343.2);
        assert!(low > high * 3.5, "100 Hz ({low}) should bend over wall far better than 4 kHz ({high})");
    }
}
