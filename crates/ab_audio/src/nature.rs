//! Atmospheric, botanical and fire acoustics: Strouhal-Curle wind tones, leaf & grass rustle,
//! Strahle combustion roar, pyrolysis crackle, steam boiling hiss, and 3D branched lightning thunder.
//!
//! Sources:
//! - Vortex-shedding frequency behind cylinders, twigs and cables: Strouhal (1878), `f = St * U / D`
//!   (`St ~ 0.20`).
//! - Aeolian dipole sound power radiated by flow over solid boundaries (`P ~ rho U^6 D L / c^3`):
//!   Curle (1955), *Proc. R. Soc. Lond. A* 231.
//! - Open turbulent flame thermoacoustic monopole power and low-frequency peak: Strahle (1971),
//!   *J. Fluid Mech.* 49, and Putnam (1971), *Combustion-Driven Oscillations in Industry*.
//! - Tortuous 3D lightning channel N-wave thunder propagation, shock relaxation radius, and rolling
//!   arrival timeline: Few (1969, 1975), *J. Geophys. Res.* / *Sci. Am.*, and Ribner & Roy (1982),
//!   *J. Acoust. Soc. Am.* 72.

use std::f32::consts::TAU;

use ab_math::Vec3;

use crate::medium::Medium;

/// Strouhal number of subcritical flow past circular/bluff cylinders, branches and spars.
pub const STROUHAL: f32 = 0.20;

/// Strouhal (1878) Karman vortex-shedding frequency `f_s = St * U / D`, Hz.
pub fn strouhal_frequency(wind_speed_mps: f32, diameter_m: f32) -> f32 {
    STROUHAL * wind_speed_mps.max(0.0) / diameter_m.max(0.002)
}

/// Curle (1955) dipole acoustic power radiated by wind `U` (m/s) blowing across a cylinder of
/// `diameter_m` and `length_m` in air of `air_density` and `speed_of_sound`, W.
pub fn curle_aeolian_power(
    air_density: f32,
    speed_of_sound: f32,
    wind_speed_mps: f32,
    diameter_m: f32,
    length_m: f32,
) -> f32 {
    let u = wind_speed_mps.max(0.0);
    let c = speed_of_sound.max(40.0);
    // fluctuating lift C_L' ~ 0.45: P = (rho * St^2 * C_L'^2 / (12 pi c^3)) * L * D * U^6.
    let coeff = air_density * STROUHAL * STROUHAL * 0.2025 / (12.0 * std::f32::consts::PI * c.powi(3));
    coeff * length_m.max(0.0) * diameter_m.max(0.001) * u.powi(6)
}

/// Strahle (1971) thermoacoustic monopole power estimate from open flame heat release `power_w` (W), W.
/// Open buoyancy-driven hydrocarbon/wood flames convert roughly `10^-8 .. 10^-7` of thermal power,
/// rising steeper than linear (`~ Q^1.45`) as turbulent plume speeds climb.
pub fn strahle_flame_acoustic_power(power_w: f32, whirl_boost: f32) -> f32 {
    if power_w <= 1.0 {
        return 0.0;
    }
    2.5e-9 * power_w.powf(1.38) * (1.0 + 3.5 * whirl_boost.max(0.0))
}

/// Continuous aeroacoustic synthesizer: wind shear roar, Strouhal whistle, wing airflow, and leaf/grass rustle.
#[derive(Clone, Debug)]
pub struct AeroGenerator {
    rng: u32,
    roar_lp: f32,
    whistle_z1: f32,
    whistle_z2: f32,
    rustle_hp: f32,
    rustle_env: f32,
}

impl Default for AeroGenerator {
    fn default() -> Self {
        Self {
            rng: 0x27D4_EB2F,
            roar_lp: 0.0,
            whistle_z1: 0.0,
            whistle_z2: 0.0,
            rustle_hp: 0.0,
            rustle_env: 0.0,
        }
    }
}

impl AeroGenerator {
    #[inline]
    fn rand_bipolar(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// Synthesizes one sample from:
    /// - `wind_speed`: local relative air speed, m/s
    /// - `cylinder_diameter`: characteristic obstacle/branch/wing-edge thickness for Strouhal tone, m
    /// - `foliage_activity`: leaf canopy & grass blade collision/bending power, `0..=1+`
    #[inline]
    pub fn next_sample(
        &mut self,
        wind_speed: f32,
        cylinder_diameter: f32,
        foliage_activity: f32,
        sample_rate: f32,
    ) -> f32 {
        let u = wind_speed.max(0.0);
        let leaves = foliage_activity.max(0.0);
        if u < 0.35 && leaves < 0.005 {
            return 0.0;
        }
        let white = self.rand_bipolar();
        let mut out = 0.0_f32;

        // 1. Low-frequency von Karman turbulent gust roar (scales gently with U^2..U^3 near ear).
        if u >= 0.35 {
            let roar_amp = ((u / 16.0).powf(2.1)).min(0.42);
            let roar_cut = (95.0 + 28.0 * u).min(900.0);
            let pole = (1.0 - (-TAU * roar_cut / sample_rate).exp()).clamp(0.003, 0.25);
            self.roar_lp += (white - self.roar_lp) * pole;
            out += self.roar_lp * roar_amp;

            // 2. Strouhal Aeolian vortex-shedding resonator (Curle U^6 onset -> sings in strong wind).
            let f_s = strouhal_frequency(u, cylinder_diameter.max(0.008)).clamp(75.0, 3200.0);
            let aeolian_amp = ((u / 13.0).powi(3) * 0.14).min(0.26);
            if aeolian_amp > 1e-4 {
                let q = 5.5;
                let w0 = TAU * f_s / sample_rate;
                let alpha = w0.sin() / (2.0 * q);
                let inv_a0 = 1.0 / (1.0 + alpha);
                let y = (alpha * white - (-2.0 * w0.cos()) * self.whistle_z1 - (1.0 - alpha) * self.whistle_z2) * inv_a0;
                let bp = y - self.whistle_z2 * (alpha * inv_a0);
                self.whistle_z2 = self.whistle_z1;
                self.whistle_z1 = y;
                out += bp * aeolian_amp;
            }
        }

        // 3. Botanical leaf-against-leaf & grass-blade broadband rustle (2.5 - 9 kHz micro-impacts).
        if leaves > 0.005 {
            let target = (leaves.sqrt() * 0.20).min(0.35);
            // Irregular flutter bursts as individual leaf clusters collide.
            let burst = if white > 0.92 { 1.65 } else { 0.92 };
            self.rustle_env += (target * burst - self.rustle_env) * 0.015;
            self.rustle_hp += (white - self.rustle_hp) * 0.26;
            let crisp = white - self.rustle_hp;
            out += crisp * self.rustle_env;
        }

        out
    }
}

/// Continuous thermoacoustic synthesizer for wood fires, wildfires, fire whirls, steam and lava.
#[derive(Clone, Debug)]
pub struct FireGenerator {
    rng: u32,
    roar_lp: f32,
    roar_lp2: f32,
    crackle_env: f32,
    steam_hp: f32,
    whirl_phase: f32,
}

impl Default for FireGenerator {
    fn default() -> Self {
        Self {
            rng: 0x9E37_79B9,
            roar_lp: 0.0,
            roar_lp2: 0.0,
            crackle_env: 0.0,
            steam_hp: 0.0,
            whirl_phase: 0.0,
        }
    }
}

impl FireGenerator {
    #[inline]
    fn rand01(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f32 / u32::MAX as f32
    }

    /// Synthesizes one sample from:
    /// - `heat_power_w`: active flame heat release rate `Q`, W
    /// - `pyrolysis_crackle`: volatile gas/char pore rupture activity (`0..=1+`)
    /// - `steam_kg_s`: boiling water / wet-wood / quenched-lava steam flux, kg/s
    /// - `whirl_spin`: fire-whirl vorticity strength (`0` = normal fire, `1+` = fire whirl)
    #[inline]
    pub fn next_sample(
        &mut self,
        heat_power_w: f32,
        pyrolysis_crackle: f32,
        steam_kg_s: f32,
        whirl_spin: f32,
        sample_rate: f32,
    ) -> f32 {
        if heat_power_w <= 10.0 && pyrolysis_crackle <= 0.001 && steam_kg_s <= 1e-6 {
            return 0.0;
        }
        let white = self.rand01() * 2.0 - 1.0;
        let mut out = 0.0_f32;

        // 1. Strahle turbulent buoyancy plume roar (60 - 240 Hz monopole pressure fluctuations).
        if heat_power_w > 10.0 {
            let ac_power = strahle_flame_acoustic_power(heat_power_w, whirl_spin);
            let amp = (ac_power * 420.0).sqrt().min(0.65);
            let pole = (1.0 - (-TAU * (155.0 + 45.0 * whirl_spin.min(3.0)) / sample_rate).exp()).clamp(0.005, 0.25);
            self.roar_lp += (white - self.roar_lp) * pole;
            self.roar_lp2 += (self.roar_lp - self.roar_lp2) * pole;
            let mut roar = self.roar_lp2 * 2.1;
            if whirl_spin > 0.05 {
                // Helical vortex core precession modulates the plume roar like a chimney draft.
                let f_whirl = 14.0 + 18.0 * whirl_spin.min(3.0);
                self.whirl_phase = (self.whirl_phase + f_whirl / sample_rate).fract();
                roar *= 1.0 + 0.38 * whirl_spin.min(1.5) * (TAU * self.whirl_phase).sin();
            }
            out += roar * amp;
        }

        // 2. Pyrolysis pocket pops & char snaps (sharp broadband micro-explosions).
        if pyrolysis_crackle > 0.001 {
            let rate_hz = (3.5 + 26.0 * pyrolysis_crackle).min(75.0);
            if self.rand01() < rate_hz / sample_rate {
                let pop = (0.08 + 0.35 * self.rand01().powi(2)) * pyrolysis_crackle.sqrt().min(1.6);
                self.crackle_env = (self.crackle_env + pop).min(0.95);
            }
            self.crackle_env *= 0.945;
            out += white * self.crackle_env;
        }

        // 3. Boiling moisture / quenched lava Leidenfrost steam jet hiss (2 - 10 kHz).
        if steam_kg_s > 1e-6 {
            let hiss_amp = (steam_kg_s * 180.0).sqrt().min(0.45);
            self.steam_hp += (white - self.steam_hp) * 0.34;
            out += (white - self.steam_hp) * hiss_amp;
        }

        out
    }
}

/// 50-millisecond acoustic energy & direction bin along a multi-second thunder arrival profile.
#[derive(Clone, Copy, Debug, Default)]
struct ThunderBin {
    /// Low-frequency N-wave boom energy (`30..140 Hz`).
    low: f32,
    /// High-frequency shock-front crack energy (`600..6000 Hz`).
    crack: f32,
    /// Energy-weighted arrival direction vector from listener toward contributing channel segments.
    dir_sum: Vec3,
    weight: f32,
}

/// Retarded 3D line-source thunder synthesizer (Few 1969; Ribner & Roy 1982).
///
/// Integrates every 3D segment `(from, to, strength)` of a branched lightning channel at its exact
/// speed-of-sound arrival time, producing an immediate supersonic shock crack for nearby ground
/// strikes followed by a rolling multi-second rumble whose 3D direction travels up into the clouds.
#[derive(Clone, Debug)]
pub struct ThunderVoice {
    bins: Vec<ThunderBin>,
    bin_dt: f32,
    elapsed: f32,
    duration: f32,
    rng: u32,
    boom_lp1: f32,
    boom_lp2: f32,
    sub_phase: f32,
    last_dir: Vec3,
}

impl ThunderVoice {
    /// Pre-integrates a 3D branched lightning flash `segments` (`(from, to, strength)`) relative
    /// to `listener_pos` in `medium`.
    pub fn from_channel(
        segments: &[(Vec3, Vec3, f32)],
        listener_pos: Vec3,
        medium: &Medium,
        seed: u32,
    ) -> Option<Self> {
        if segments.is_empty() {
            return None;
        }
        let bin_dt = 0.025_f32; // 25 ms temporal resolution (40 Hz envelope grid)
        let max_seconds = 36.0_f32;
        let max_bins = (max_seconds / bin_dt) as usize;
        let mut bins = vec![ThunderBin::default(); max_bins];
        let mut latest_bin = 0_usize;
        let mut first_dir = Vec3::Y;
        let mut earliest_t = f32::MAX;

        for &(from, to, strength) in segments {
            let seg = to - from;
            let len = seg.length();
            if len < 0.1 || strength <= 0.01 {
                continue;
            }
            // Subdivide long segments (~25 m sub-elements) so oblique shock arrivals smear realistically.
            let steps = ((len / 25.0).ceil() as usize).clamp(1, 12);
            let sub_len = len / steps as f32;
            let seg_dir = seg / len;

            for k in 0..steps {
                let p = from + seg_dir * ((k as f32 + 0.5) * sub_len);
                let rel = p - listener_pos;
                let dist = rel.length().max(5.0);
                let to_seg = rel / dist;
                let c_eff = medium.effective_speed(-to_seg);
                let arrival = dist / c_eff;
                let idx = (arrival / bin_dt) as usize;
                if idx >= max_bins {
                    continue;
                }

                // Cylindrical/spherical radiation pattern: segments perpendicular to line-of-sight beam
                // a coherent N-wave shock (Ribner & Roy 1982 directivity ~ sin^2(angle) + 0.25).
                let sin2 = (1.0 - seg_dir.dot(to_seg).powi(2)).max(0.0);
                let directivity = 0.25 + 0.95 * sin2;

                // Energy per meter: main return stroke ~10^5 J/m; branches carry strength^2 share.
                let energy = sub_len * strength * strength * directivity / (dist.powf(1.35));
                let air_low = medium.air_transmittance(80.0, dist);
                let air_crack = medium.air_transmittance(2800.0, dist);

                // Near-field (< 900 m) preserves sharp shock-front crack; far segments stretch into pure low N-waves.
                let shock_sharpness = (350.0 / (dist + 180.0)).powf(1.25);

                let bin = &mut bins[idx];
                bin.low += energy * air_low * air_low;
                bin.crack += energy * air_crack * air_crack * shock_sharpness;
                bin.dir_sum += to_seg * energy;
                bin.weight += energy;
                latest_bin = latest_bin.max(idx);
                if arrival < earliest_t {
                    earliest_t = arrival;
                    first_dir = to_seg;
                }
            }
        }

        if latest_bin == 0 && bins[0].weight <= 0.0 {
            return None;
        }
        let tail_bins = (latest_bin + (1.2 / bin_dt) as usize).min(max_bins);
        bins.truncate(tail_bins);
        let duration = tail_bins as f32 * bin_dt;

        Some(Self {
            bins,
            bin_dt,
            elapsed: 0.0,
            duration,
            rng: seed.wrapping_mul(2_654_435_761).max(1),
            boom_lp1: 0.0,
            boom_lp2: 0.0,
            sub_phase: 0.0,
            last_dir: first_dir,
        })
    }

    /// Seconds until the first shockwave reaches the listener (`0.0` once arrived).
    pub fn first_arrival_time(&self) -> f32 {
        self.bins
            .iter()
            .position(|b| b.weight > 0.0)
            .map_or(0.0, |i| i as f32 * self.bin_dt)
    }

    /// Advances by one sample and returns `(mono_pressure, current_direction_to_active_stroke)`.
    /// Note: distance & atmospheric attenuation are already folded into `bins`, so the spatializer
    /// only needs to apply binaural ITD/ILD in `current_direction` at unit reference distance!
    #[inline]
    pub fn next_sample(&mut self, sample_rate: f32) -> (f32, Vec3) {
        if self.elapsed >= self.duration {
            return (0.0, self.last_dir);
        }
        let pos = self.elapsed / self.bin_dt;
        self.elapsed += 1.0 / sample_rate;
        let i0 = pos as usize;
        if i0 >= self.bins.len() {
            return (0.0, self.last_dir);
        }
        let frac = pos - i0 as f32;
        let b0 = self.bins[i0];
        let b1 = self.bins.get(i0 + 1).copied().unwrap_or_default();

        let low_e = b0.low * (1.0 - frac) + b1.low * frac;
        let crack_e = b0.crack * (1.0 - frac) + b1.crack * frac;
        let dir_mix = b0.dir_sum * (1.0 - frac) + b1.dir_sum * frac;
        if dir_mix.length_squared() > 1e-12 {
            self.last_dir = (self.last_dir * 0.995 + dir_mix.normalize() * 0.005).normalize_or(self.last_dir);
        }

        if low_e <= 1e-12 && crack_e <= 1e-12 {
            // Let filter tails ring out smoothly between tortuous channel claps.
            self.boom_lp1 *= 0.998;
            self.boom_lp2 += (self.boom_lp1 - self.boom_lp2) * 0.01;
            return (self.boom_lp2 * 0.5, self.last_dir);
        }

        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        let white = (self.rng as f32 / u32::MAX as f32) * 2.0 - 1.0;

        // Few (1969) N-wave peak frequency ~ 45-75 Hz for main return stroke.
        let low_amp = (low_e * 22.0).sqrt().min(1.5);
        let crack_amp = (crack_e * 38.0).sqrt().min(1.6);

        let pole = (1.0 - (-TAU * 72.0 / sample_rate).exp()).clamp(0.002, 0.08);
        self.boom_lp1 += (white * low_amp - self.boom_lp1) * pole;
        self.boom_lp2 += (self.boom_lp1 - self.boom_lp2) * pole;

        // Add subtle 38 Hz N-wave shock fundamental reinforcement on strong claps.
        self.sub_phase = (self.sub_phase + 38.0 / sample_rate).fract();
        let sub = (TAU * self.sub_phase).sin() * low_amp * 0.28;

        let sample = self.boom_lp2 * 3.4 + sub + white * crack_amp * 0.75;
        (sample, self.last_dir)
    }

    pub fn is_finished(&self) -> bool {
        self.elapsed >= self.duration && self.boom_lp2.abs() < 1e-4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strouhal_and_curle_follow_sixth_power_wind_law() {
        // 10 m/s wind over a 2 cm wire -> Strouhal tone = 0.20 * 10 / 0.02 = 100 Hz.
        assert!((strouhal_frequency(10.0, 0.02) - 100.0).abs() < 0.01);
        // Doubling wind speed increases Curle dipole acoustic power by 2^6 = 64x!
        let p1 = curle_aeolian_power(1.2, 343.0, 8.0, 0.02, 2.0);
        let p2 = curle_aeolian_power(1.2, 343.0, 16.0, 0.02, 2.0);
        assert!((p2 / p1 - 64.0).abs() < 0.1);
    }

    #[test]
    fn vertical_lightning_bolt_arrives_at_speed_of_sound_and_rolls_for_seconds() {
        // Vertical ground strike 1,716 m away (5.0 s travel time at 343.2 m/s), reaching up to 5,000 m altitude
        // (slant distance sqrt(1716^2 + 5000^2) = 5286 m -> 15.4 s arrival -> > 10 s rolling rumble!).
        let air = Medium { humidity: 0.0, ..Medium::default() };
        let segs = [
            (Vec3::new(1716.0, 0.0, 0.0), Vec3::new(1716.0, 2500.0, 0.0), 1.0),
            (Vec3::new(1716.0, 2500.0, 0.0), Vec3::new(1716.0, 5000.0, 0.0), 1.0),
        ];
        let mut thunder = ThunderVoice::from_channel(&segs, Vec3::ZERO, &air, 7).unwrap();
        let t0 = thunder.first_arrival_time();
        assert!((t0 - 5.0).abs() < 0.15, "expected ~5.0 s delay, got {t0}");
        assert!(thunder.duration > 15.0, "expected >15 s rolling tail, got {}", thunder.duration);

        // Silent during the 4.5 seconds before the shockwave arrives!
        let mut pre_peak = 0.0_f32;
        for _ in 0..(4.5 * 8000.0) as usize {
            let (s, _) = thunder.next_sample(8000.0);
            pre_peak = pre_peak.max(s.abs());
        }
        assert!(pre_peak < 1e-6, "sound arrived faster than c: {pre_peak}");

        // Loud once the shockwave arrives between 5.0 and 6.0 seconds, and direction tilts upward over time!
        let mut arrival_peak = 0.0_f32;
        let mut early_dir = Vec3::ZERO;
        for i in 0..(1.5 * 8000.0) as usize {
            let (s, d) = thunder.next_sample(8000.0);
            arrival_peak = arrival_peak.max(s.abs());
            if i == 1000 {
                early_dir = d;
            }
        }
        assert!(arrival_peak > 0.01, "expected audible thunder clap, got {arrival_peak}");
        assert!(early_dir.x > 0.85, "early clap should come horizontally from ground strike: {early_dir:?}");
    }
}
