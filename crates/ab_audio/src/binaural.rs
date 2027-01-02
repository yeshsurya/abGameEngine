//! Spherical-head binaural hearing, Doppler shift and propagation path filtering.
//!
//! Sources:
//! - Interaural time difference (ITD) around a rigid sphere of radius `a`: Woodworth & Schlosberg
//!   (1954), *Experimental Psychology* — `tau(theta) = (a / c) (sin(theta) + theta)`.
//! - Spherical-head diffraction interaural level difference (ILD) head-shadow transfer function:
//!   Brown & Duda (1998), *IEEE Trans. Speech Audio Process.* 6(5), eqs. (8)-(11).
//! - Average adult effective acoustic head radius `a = 0.0875 m`: Algazi, Avendano & Duda (2001).

use ab_math::Vec3;

use crate::medium::{maekawa_diffraction_gain, total_path_excess, AcousticObstacle, Medium};

/// Adult anthropometric acoustic head radius, m (Algazi et al. 2001).
pub const HEAD_RADIUS: f32 = 0.0875;
/// Minimum clamped source distance to prevent inverse-distance singularity inside the head, m.
const NEAR_FIELD: f32 = 0.18;

/// 3D pose and velocity of the listener's head.
#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub velocity: Vec3,
    pub head_radius: f32,
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 1.65, 4.0),
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
            velocity: Vec3::ZERO,
            head_radius: HEAD_RADIUS,
        }
    }
}

impl Listener {
    /// Orthonormal `(right, up, forward)` basis of the listener's head.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let fwd = self.forward.try_normalize().unwrap_or(Vec3::NEG_Z);
        let right = fwd.cross(self.up).try_normalize().unwrap_or(Vec3::X);
        let up = right.cross(fwd);
        (right, up, fwd)
    }

    /// Woodworth-Schlosberg signed interaural arrival delay `t_left - t_right`, s.
    /// Positive when the source is to the right (reaches the right ear first).
    pub fn interaural_delay(&self, direction_to_source: Vec3, speed_of_sound: f32) -> f32 {
        let (right, _, _) = self.basis();
        let sin_theta = direction_to_source
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z)
            .dot(right)
            .clamp(-1.0, 1.0);
        let theta = sin_theta.asin();
        (self.head_radius / speed_of_sound.max(40.0)) * (sin_theta + theta)
    }
}

/// Instantaneous physical propagation parameters from a 3D source to the two ears.
#[derive(Clone, Copy, Debug)]
pub struct SpatialCue {
    /// Distance from source to head center, m.
    pub distance: f32,
    /// Retarded wave travel time from source to head center, s.
    pub travel_time: f32,
    /// Signed interaural delay `t_left - t_right`, s.
    pub itd: f32,
    /// Broadband pressure amplitude gain (1/r spreading + low-frequency air/barrier transmittance).
    pub low_gain: f32,
    /// High-frequency (4 kHz) pressure amplitude gain (air relaxation + barrier shadow + ground).
    pub high_gain: f32,
    /// Brown-Duda high-frequency head-shadow shelf multiplier for `[left, right]` ears (`0.1..2.0`).
    pub ear_hf_shelf: [f32; 2],
    /// Low-frequency near-field / broadside ear gain `[left, right]`.
    pub ear_lf_gain: [f32; 2],
    /// Classical + wind-advected Doppler frequency ratio `f_observed / f_emitted`.
    pub doppler: f32,
}

/// Computes the physical propagation & binaural cues from `source_pos` / `source_vel` to `listener`.
pub fn evaluate_spatial_cue(
    listener: &Listener,
    source_pos: Vec3,
    source_vel: Vec3,
    medium: &Medium,
    obstacles: &[AcousticObstacle],
) -> SpatialCue {
    let to_source = source_pos - listener.position;
    let raw_dist = to_source.length();
    let distance = raw_dist.max(NEAR_FIELD);
    let dir_to_source = if raw_dist > 1e-5 {
        to_source / raw_dist
    } else {
        listener.forward
    };
    // Wave travels along -dir_to_source (from source toward listener).
    let wave_dir = -dir_to_source;
    let c = medium.speed_of_sound();
    let c_eff = medium.effective_speed(wave_dir);
    let travel_time = raw_dist / c_eff;

    // Classical moving-medium Doppler ratio: (c_eff + v_L . dir_to_source) / (c_eff + v_S . dir_to_source)
    // Wait: if listener moves toward source, v_L . dir_to_source > 0 -> pitch rises!
    // If source moves toward listener, v_S . wave_dir > 0 => v_S . dir_to_source < 0 -> denominator shrinks -> pitch rises!
    let v_l = listener.velocity.dot(dir_to_source);
    let v_s = source_vel.dot(dir_to_source);
    let num = (c_eff + v_l).max(0.2 * c);
    let den = (c_eff + v_s).max(0.2 * c);
    let doppler = (num / den).clamp(0.35, 2.8);

    // 1/r spherical spreading normalized to 1.0 at reference distance r_ref = 1.0 m, soft-capped in near field.
    let spreading = 1.0 / (1.0 + distance * distance).sqrt().max(NEAR_FIELD);

    // Obstacle diffraction (Maekawa) & atmospheric relaxation (ISO 9613-1) at 250 Hz (low) and 4500 Hz (high).
    let excess = total_path_excess(obstacles, source_pos, listener.position);
    let diff_low = maekawa_diffraction_gain(excess, 250.0, c);
    let diff_high = maekawa_diffraction_gain(excess, 4500.0, c);
    let air_low = medium.air_transmittance(250.0, raw_dist);
    let air_high = medium.air_transmittance(4500.0, raw_dist);

    // Ground reflection energy addition (incoherent/coherent smoothed power sum from image source).
    let mut ground_low = 1.0_f32;
    let mut ground_high = 1.0_f32;
    if let Some(gy) = medium.ground_height {
        let hs = (source_pos.y - gy).max(0.05);
        let hl = (listener.position.y - gy).max(0.05);
        let horiz = Vec3::new(to_source.x, 0.0, to_source.z).length();
        let image_dist = (horiz * horiz + (hs + hl) * (hs + hl)).sqrt().max(NEAR_FIELD);
        let sin_psi = ((hs + hl) / image_dist).clamp(0.01, 1.0);
        let r_low = medium.ground_reflection_magnitude(250.0, sin_psi);
        let r_high = medium.ground_reflection_magnitude(4500.0, sin_psi);
        let ratio = (distance / image_dist).clamp(0.0, 1.0);
        // Energy contribution of ground bounce (up to +3 dB over hard rock, less over absorbing snow/grass).
        ground_low = (1.0 + 0.45 * (r_low * ratio).powi(2)).sqrt();
        ground_high = (1.0 + 0.35 * (r_high * ratio).powi(2)).sqrt();
    }

    let low_gain = spreading * air_low * diff_low * ground_low;
    let high_gain = spreading * air_high * diff_high * ground_high;

    // Binaural ITD and Brown-Duda spherical head-shadow ILD.
    let (right, up, fwd) = listener.basis();
    let itd = listener.interaural_delay(dir_to_source, c);
    // Ear axes at +/- 100 degrees from straight ahead (Algazi / Brown & Duda pinna offset).
    let cos_100 = -0.173_648_18_f32;
    let sin_100 = 0.984_807_75_f32;
    let left_axis = (-right * sin_100 + fwd * cos_100).normalize();
    let right_axis = (right * sin_100 + fwd * cos_100).normalize();

    // Subtle pinna elevation & front-back coloration: sources behind or below lose a little upper sheen.
    let frontness = 0.5 + 0.5 * dir_to_source.dot(fwd);
    let elevation = dir_to_source.dot(up);
    let pinna = (0.86 + 0.14 * frontness) * (0.94 + 0.08 * elevation);

    // Brown & Duda (1998): alpha_min = 0.1 (max contralateral shadow -20 dB), high-freq gain = 1 + 0.95 * cos(theta_ear).
    let alpha_for = |axis: Vec3| -> f32 {
        let cos_inc = dir_to_source.dot(axis).clamp(-1.0, 1.0);
        // Maps cos_inc = +1 -> 1.95 (+5.8 dB bright ipsilateral), 0 -> 1.0, -1 -> 0.12 (-18.4 dB contralateral shadow).
        (1.035 + 0.915 * cos_inc).clamp(0.12, 1.95) * pinna
    };

    // Near-field acoustic proximity ILD + subtle torso/pinna broadside cues (~1.2 dB at distance).
    let left_pos = listener.position - right * listener.head_radius;
    let right_pos = listener.position + right * listener.head_radius;
    let dl = (source_pos - left_pos).length().max(0.10);
    let dr = (source_pos - right_pos).length().max(0.10);
    let side = dir_to_source.dot(right);
    let ear_lf_gain = [
        ((distance / dl) * (1.0 - 0.14 * side)).clamp(0.60, 1.50),
        ((distance / dr) * (1.0 + 0.14 * side)).clamp(0.60, 1.50),
    ];

    SpatialCue {
        distance,
        travel_time,
        itd,
        low_gain,
        high_gain,
        ear_hf_shelf: [alpha_for(left_axis), alpha_for(right_axis)],
        ear_lf_gain,
        doppler,
    }
}

/// Per-source stateful binaural processor: 1-pole path filter, Brown-Duda head-shadow shelf per ear,
/// and fractional ITD delay line.
#[derive(Clone, Debug)]
pub struct BinauralChannel {
    /// Circular buffer for fractional ITD delay (~2 ms max -> 128 samples covers up to 64 kHz).
    ring: [f32; 128],
    write: usize,
    /// Path low-pass state (air + barrier absorption).
    path_lp: f32,
    /// Per-ear Brown-Duda low-pass state `[left, right]` at head-shadow corner `omega_0 = c / a`.
    ear_lp: [f32; 2],
    /// Smoothed gains to avoid clicks across block boundaries.
    low_gain: f32,
    high_gain: f32,
    ear_hf: [f32; 2],
    ear_lf: [f32; 2],
    delay_l: f32,
    delay_r: f32,
    primed: bool,
}

impl Default for BinauralChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl BinauralChannel {
    pub fn new() -> Self {
        Self {
            ring: [0.0; 128],
            write: 0,
            path_lp: 0.0,
            ear_lp: [0.0; 2],
            low_gain: 0.0,
            high_gain: 0.0,
            ear_hf: [1.0; 2],
            ear_lf: [1.0; 2],
            delay_l: 0.0,
            delay_r: 0.0,
            primed: false,
        }
    }

    /// Processes a mono pressure sample into `[left, right]` binaural ear signals.
    #[inline]
    pub fn process(&mut self, mono: f32, cue: &SpatialCue, sample_rate: f32, speed_of_sound: f32, head_radius: f32) -> [f32; 2] {
        let target_dl = (cue.itd.max(0.0) * sample_rate).min(110.0);
        let target_dr = ((-cue.itd).max(0.0) * sample_rate).min(110.0);

        if !self.primed {
            self.low_gain = cue.low_gain;
            self.high_gain = cue.high_gain;
            self.ear_hf = cue.ear_hf_shelf;
            self.ear_lf = cue.ear_lf_gain;
            self.delay_l = target_dl;
            self.delay_r = target_dr;
            self.primed = true;
        } else {
            let s = 0.006;
            self.low_gain += (cue.low_gain - self.low_gain) * s;
            self.high_gain += (cue.high_gain - self.high_gain) * s;
            self.ear_hf[0] += (cue.ear_hf_shelf[0] - self.ear_hf[0]) * s;
            self.ear_hf[1] += (cue.ear_hf_shelf[1] - self.ear_hf[1]) * s;
            self.ear_lf[0] += (cue.ear_lf_gain[0] - self.ear_lf[0]) * s;
            self.ear_lf[1] += (cue.ear_lf_gain[1] - self.ear_lf[1]) * s;
            self.delay_l += (target_dl - self.delay_l) * s;
            self.delay_r += (target_dr - self.delay_r) * s;
        }

        // Split mono into low (< ~1.4 kHz) and high bands for atmospheric & barrier diffraction shelving.
        let path_pole = (1.0 - (-std::f32::consts::TAU * 1400.0 / sample_rate).exp()).clamp(0.01, 0.99);
        self.path_lp += (mono - self.path_lp) * path_pole;
        let path_hp = mono - self.path_lp;
        let arrived = self.path_lp * self.low_gain + path_hp * self.high_gain;

        // Write into ITD fractional delay ring.
        self.ring[self.write] = arrived;
        let read_frac = |delay: f32, ring: &[f32; 128], w: usize| -> f32 {
            let whole = delay as usize;
            let frac = delay - whole as f32;
            let i0 = (w + 128 - whole) & 127;
            let i1 = (w + 127 - whole) & 127;
            ring[i0] * (1.0 - frac) + ring[i1] * frac
        };
        let delayed = [
            read_frac(self.delay_l, &self.ring, self.write),
            read_frac(self.delay_r, &self.ring, self.write),
        ];
        self.write = (self.write + 1) & 127;

        // Brown & Duda (1998) spherical head-shadow corner frequency f_0 = c / (2 pi a) (~624 Hz).
        let f_head = speed_of_sound / (std::f32::consts::TAU * head_radius.max(0.03));
        let head_pole = (1.0 - (-std::f32::consts::TAU * f_head / sample_rate).exp()).clamp(0.005, 0.95);

        let mut out = [0.0_f32; 2];
        for ear in 0..2 {
            self.ear_lp[ear] += (delayed[ear] - self.ear_lp[ear]) * head_pole;
            let hf = delayed[ear] - self.ear_lp[ear];
            out[ear] = (self.ear_lp[ear] + hf * self.ear_hf[ear]) * self.ear_lf[ear];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woodworth_itd_matches_analytical_values() {
        let ear = Listener::default();
        // Straight ahead (-Z): zero ITD.
        assert!(ear.interaural_delay(Vec3::NEG_Z, 343.2).abs() < 1e-7);
        // 90 degrees right (+X): tau = (0.0875 / 343.2) * (1 + pi/2) = 0.655 ms.
        let right_itd = ear.interaural_delay(Vec3::X, 343.2);
        assert!((right_itd - 0.000_655).abs() < 1.5e-5, "got {right_itd}");
        // Symmetric to the left (-X).
        let left_itd = ear.interaural_delay(Vec3::NEG_X, 343.2);
        assert!((left_itd + right_itd).abs() < 1e-7);
    }

    #[test]
    fn head_shadow_boosts_near_ear_and_shadows_far_ear() {
        let ear = Listener::default();
        let air = Medium::default();
        let cue = evaluate_spatial_cue(&ear, ear.position + Vec3::X * 3.0, Vec3::ZERO, &air, &[]);
        assert!(cue.ear_hf_shelf[1] > 1.5, "right ear HF shelf = {}", cue.ear_hf_shelf[1]);
        assert!(cue.ear_hf_shelf[0] < 0.35, "left ear HF shadow = {}", cue.ear_hf_shelf[0]);
    }

    #[test]
    fn doppler_raises_pitch_on_approach_and_drops_on_recede() {
        let ear = Listener::default();
        let air = Medium::default();
        let pos = ear.position + Vec3::NEG_Z * 20.0;
        // Source flying toward listener (+Z) at 34.32 m/s (Mach 0.1) -> f_obs / f_src = 1 / 0.9 = 1.111.
        let approaching = evaluate_spatial_cue(&ear, pos, Vec3::Z * 34.32, &air, &[]);
        let receding = evaluate_spatial_cue(&ear, pos, Vec3::NEG_Z * 34.32, &air, &[]);
        assert!((approaching.doppler - 1.111).abs() < 0.01, "approaching = {}", approaching.doppler);
        assert!((receding.doppler - 0.909).abs() < 0.01, "receding = {}", receding.doppler);
    }
}
