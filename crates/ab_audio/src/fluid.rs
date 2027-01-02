//! Sound of water: Minnaert entrained air bubbles, splashes, streams, rain and breaking sea swells.
//!
//! Nearly all audible sound of liquid water in air comes not from the incompressible water itself,
//! but from the volume pulsation of entrained air cavities and bubbles pinched off at the surface.
//!
//! Sources:
//! - Fundamental pulsation frequency of a spherical gas bubble in water: Minnaert (1933),
//!   *Phil. Mag.* 16 — `f_M = (1 / (2 pi R)) sqrt(3 gamma p_0 / rho_w)` (`~3.26 m Hz / R` at 1 atm).
//! - Radiation, thermal and viscous damping of oscillating bubbles: Devin (1959), *J. Acoust. Soc. Am.* 31.
//! - Upward frequency chirp as a bubble rises within a few radii of the free surface: Strasberg (1953),
//!   Franz (1959), and real-time bubble synthesis of van den Doel (2005), *ICAD*.

use std::f32::consts::{PI, TAU};

/// Density of liquid water at 20 C, kg/m^3.
pub const WATER_DENSITY: f32 = 998.2;
/// Ratio of specific heats for air inside a pulsating bubble.
const GAMMA_AIR: f32 = 1.40;

/// Minnaert (1933) natural pulsation frequency of an air bubble of `radius_m` (m) in liquid of
/// `liquid_density` (kg/m^3) under ambient pressure `pressure_pa` (Pa), in Hz.
pub fn minnaert_frequency(radius_m: f32, pressure_pa: f32, liquid_density: f32) -> f32 {
    let r = radius_m.max(1.5e-4);
    let p = pressure_pa.max(1000.0);
    let rho = liquid_density.max(100.0);
    (3.0 * GAMMA_AIR * p / rho).sqrt() / (TAU * r)
}

/// Devin (1959) total dimensionless damping factor `delta = 1 / Q` of an air bubble in water at `freq_hz`.
/// Combines acoustic radiation (`~0.014`), thermal conduction (`~4.4e-4 sqrt(f)`), and viscosity.
pub fn devin_damping(freq_hz: f32) -> f32 {
    let f = freq_hz.max(20.0);
    0.014 + 4.4e-4 * f.sqrt() + 1.6e-7 * f
}

/// One chirped Minnaert bubble oscillator.
#[derive(Clone, Copy, Debug)]
pub struct BubbleOscillator {
    re: f32,
    im: f32,
    freq: f32,
    decay: f32,
    /// Fractional frequency rise per sample as the bubble approaches the free surface.
    chirp_per_sample: f32,
    active: bool,
}

impl Default for BubbleOscillator {
    fn default() -> Self {
        Self { re: 0.0, im: 0.0, freq: 1000.0, decay: 50.0, chirp_per_sample: 0.0, active: false }
    }
}

impl BubbleOscillator {
    /// Spawns a bubble of `radius_m` (typically `0.4 mm .. 12 mm`) with pressure amplitude `amp`
    /// and surface-proximity rise parameter `rise` (`0..=1`).
    pub fn spawn(radius_m: f32, amp: f32, rise: f32, pressure_pa: f32, sample_rate: f32) -> Self {
        let freq = minnaert_frequency(radius_m, pressure_pa, WATER_DENSITY).clamp(90.0, 0.42 * sample_rate);
        let delta = devin_damping(freq);
        // Amplitude envelope e^{-pi delta f t}; van den Doel (2005) empirical chirp rate xi ~ 0.12 * delta * f.
        let decay = PI * delta * freq;
        let chirp_hz_per_s = freq * (0.05 + 0.15 * rise.clamp(0.0, 1.0)) * delta * freq * 0.12;
        Self {
            re: amp,
            im: 0.0,
            freq,
            decay,
            chirp_per_sample: (chirp_hz_per_s / sample_rate).min(freq * 1.5 / sample_rate),
            active: amp > 1e-5,
        }
    }

    #[inline]
    pub fn next_sample(&mut self, sample_rate: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let r = (-self.decay / sample_rate).exp();
        let (s, c) = (TAU * self.freq / sample_rate).sin_cos();
        let next_re = (self.re * c - self.im * s) * r;
        let next_im = (self.re * s + self.im * c) * r;
        self.re = next_re;
        self.im = next_im;
        self.freq = (self.freq + self.chirp_per_sample).min(0.45 * sample_rate);
        if next_re * next_re + next_im * next_im < 1e-8 {
            self.active = false;
        }
        next_im
    }
}

/// Impulsive splash voice when a body plunges into water or a dam front slams a wall.
#[derive(Clone, Debug)]
pub struct SplashVoice {
    bubbles: [BubbleOscillator; 10],
    spray_left: u32,
    spray_total: u32,
    spray_amp: f32,
    spray_lp: f32,
    rng: u32,
    sample_rate: f32,
    pressure_pa: f32,
}

impl SplashVoice {
    /// Creates a splash burst from impact kinetic energy `energy_j` (J) and cavity scale `cavity_radius_m` (m).
    pub fn plunge(energy_j: f32, cavity_radius_m: f32, pressure_pa: f32, sample_rate: f32, seed: u32) -> Self {
        let mut rng = seed.wrapping_mul(2_654_435_761).max(1);
        let mut rand01 = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng as f32 / u32::MAX as f32
        };

        let amp_base = (energy_j.max(0.01) * 0.035).sqrt().clamp(0.04, 1.3);
        let r_max = cavity_radius_m.clamp(0.002, 0.028);
        let mut bubbles = [BubbleOscillator::default(); 10];
        for b in &mut bubbles {
            // Power-law bubble size distribution (Deane & Stokes 2002: many small bubbles, few large pinch-off cavities).
            let u = rand01();
            let radius = (0.000_6 + r_max * u.powf(2.4)).clamp(0.000_45, 0.032);
            let amp = amp_base * (0.18 + 0.55 * (radius / r_max).sqrt()) * (0.5 + 0.5 * rand01());
            *b = BubbleOscillator::spawn(radius, amp * 0.35, rand01(), pressure_pa, sample_rate);
        }
        let duration = (0.08 + 0.22 * (energy_j * 0.05).sqrt().min(1.5)).min(0.45);
        let spray_total = (duration * sample_rate) as u32;
        Self {
            bubbles,
            spray_left: spray_total,
            spray_total: spray_total.max(1),
            spray_amp: amp_base * 0.42,
            spray_lp: 0.0,
            rng,
            sample_rate,
            pressure_pa,
        }
    }

    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        let mut out = 0.0_f32;
        for b in &mut self.bubbles {
            out += b.next_sample(self.sample_rate);
        }
        if self.spray_left > 0 {
            let env = (self.spray_left as f32 / self.spray_total as f32).powf(1.4);
            self.spray_left -= 1;
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let u = self.rng as f32 / u32::MAX as f32;
            // Secondary droplet re-entry bubbles during the splash crown collapse.
            if u < 0.0035 * env {
                if let Some(slot) = self.bubbles.iter_mut().find(|b| !b.active) {
                    let r = 0.000_5 + 0.0045 * (u * 285.0).fract().powi(2);
                    *slot = BubbleOscillator::spawn(r, self.spray_amp * env * 0.5, 0.8, self.pressure_pa, self.sample_rate);
                }
            }
            let white = (u * 2.0 - 1.0) * self.spray_amp * env;
            self.spray_lp += (white - self.spray_lp) * 0.28;
            out += (white - self.spray_lp * 0.55) * 0.65;
        }
        out
    }

    pub fn is_finished(&self) -> bool {
        self.spray_left == 0 && self.bubbles.iter().all(|b| !b.active)
    }
}

/// Persistent hydrodynamic sound generator for running streams, sloshing tanks, rain and breaking sea.
#[derive(Clone, Debug)]
pub struct FluidGenerator {
    bubbles: [BubbleOscillator; 12],
    rng: u32,
    surf_lp: f32,
    rain_hp: f32,
    swell_phase: f32,
}

impl Default for FluidGenerator {
    fn default() -> Self {
        Self {
            bubbles: [BubbleOscillator::default(); 12],
            rng: 0x517C_C1B7,
            surf_lp: 0.0,
            rain_hp: 0.0,
            swell_phase: 0.0,
        }
    }
}

impl FluidGenerator {
    #[inline]
    fn rand01(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f32 / u32::MAX as f32
    }

    /// Synthesizes one sample from:
    /// - `stream_power_w`: turbulent hydraulic dissipation `rho g Q S` or slosh power, W
    /// - `surf_break`: breaking sea crest intensity, `0..=1`
    /// - `rain_mm_h`: rainfall rate hitting ground/water, mm/h
    #[inline]
    pub fn next_sample(
        &mut self,
        stream_power_w: f32,
        surf_break: f32,
        rain_mm_h: f32,
        pressure_pa: f32,
        sample_rate: f32,
    ) -> f32 {
        if stream_power_w <= 0.01 && surf_break <= 0.002 && rain_mm_h <= 0.05 {
            return 0.0;
        }

        // Poisson bubble birth rate from stream turbulence, raindrop impacts, and breaking foam.
        let stream_level = (stream_power_w * 0.004).sqrt().min(1.0);
        let rain_level = (rain_mm_h / 45.0).sqrt().min(1.2);
        let surf_level = surf_break.clamp(0.0, 1.5);
        let rate_hz = 22.0 * stream_level + 55.0 * rain_level + 18.0 * surf_level;

        if self.rand01() < rate_hz / sample_rate {
            if let Some(idx) = self.bubbles.iter().position(|b| !b.active) {
                let (u, v, rise) = (self.rand01(), self.rand01(), self.rand01());
                // Raindrops entrain tiny 0.5-1.8 mm bubbles (high 1.8-6.5 kHz tinkle); streams & surf make 1-9 mm bubbles.
                let max_r = if rain_level > stream_level { 0.0022 } else { 0.0085 };
                let r = 0.000_5 + max_r * u.powf(2.2);
                let amp = (0.04 * stream_level + 0.028 * rain_level + 0.03 * surf_level) * (0.4 + 0.6 * v);
                self.bubbles[idx] = BubbleOscillator::spawn(r, amp, rise, pressure_pa.max(10_000.0), sample_rate);
            }
        }

        let mut out = 0.0_f32;
        for b in &mut self.bubbles {
            out += b.next_sample(sample_rate);
        }

        let white = self.rand01() * 2.0 - 1.0;

        // Breaking sea surf & waterfall broadband wash, modulated slowly at gravity-wave group period (~0.16 Hz).
        if surf_level > 0.002 || stream_level > 0.02 {
            self.swell_phase = (self.swell_phase + 0.16 / sample_rate).fract();
            let swell = 0.72 + 0.28 * (TAU * self.swell_phase).sin();
            let cutoff = 420.0 + 1100.0 * surf_level.max(stream_level * 0.6);
            let pole = (1.0 - (-TAU * cutoff / sample_rate).exp()).clamp(0.01, 0.55);
            self.surf_lp += (white - self.surf_lp) * pole;
            out += self.surf_lp * (0.20 * surf_level * swell + 0.11 * stream_level);
        }

        // Raindrop impact patter (Marshall-Palmer drop spectrum broadband crispness).
        if rain_level > 0.01 {
            self.rain_hp += (white - self.rain_hp) * 0.14;
            let crisp = white - self.rain_hp;
            out += crisp * 0.09 * rain_level;
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medium::REFERENCE_PRESSURE;

    #[test]
    fn minnaert_bubble_frequency_matches_published_constant() {
        // Minnaert (1933): at 1 atm (101,325 Pa) in 20 C water (998.2 kg/m^3), f * R = 3.26 m * Hz.
        let f_1mm = minnaert_frequency(0.001, REFERENCE_PRESSURE, WATER_DENSITY);
        assert!((f_1mm - 3260.0).abs() < 35.0, "1 mm bubble: {f_1mm} Hz");
        let f_3mm = minnaert_frequency(0.00326, REFERENCE_PRESSURE, WATER_DENSITY);
        assert!((f_3mm - 1000.0).abs() < 15.0, "3.26 mm bubble: {f_3mm} Hz");
    }

    #[test]
    fn rising_bubble_chirps_upward_in_frequency() {
        let mut b = BubbleOscillator::spawn(0.002, 0.5, 1.0, REFERENCE_PRESSURE, 48_000.0);
        let f_start = b.freq;
        for _ in 0..480 {
            let _ = b.next_sample(48_000.0);
        }
        assert!(b.freq > f_start, "expected upward pitch chirp near free surface");
    }
}
