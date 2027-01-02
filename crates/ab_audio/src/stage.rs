//! Spatial sound stage: delayed wavefront queue, polyphonic voice pool, continuous 3D emitters,
//! binaural ear rendering and soft dynamic-range mastering.

use ab_math::Vec3;

use crate::binaural::{evaluate_spatial_cue, BinauralChannel, Listener, SpatialCue};
use crate::fluid::{FluidGenerator, SplashVoice};
use crate::matter::{FrictionGenerator, FractureVoice, HertzImpact, ModalBody, ModalVoice};
use crate::medium::{AcousticObstacle, Medium};
use crate::nature::{AeroGenerator, FireGenerator, ThunderVoice};

/// Maximum simultaneous transient spatial voices (impacts, fractures, splashes).
pub const MAX_VOICES: usize = 48;
/// Maximum simultaneous multi-second 3D thunder channels.
pub const MAX_THUNDER: usize = 6;

/// Stable identifier for a persistent 3D continuous emitter (fire, stream, sea, wind, wheel rub, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmitterId(pub u32);

/// Physical model driving a persistent 3D continuous emitter.
#[derive(Clone, Copy, Debug)]
pub enum ContinuousKind {
    /// Running water, sloshing tank, breaking ocean swells, or rain on a patch.
    Fluid {
        stream_power_w: f32,
        surf_break: f32,
        rain_mm_h: f32,
    },
    /// Campfire, wildfire front, fire whirl, boiling wet timber or lava steam.
    Fire {
        heat_power_w: f32,
        pyrolysis_crackle: f32,
        steam_kg_s: f32,
        whirl_spin: f32,
    },
    /// Wind shear, obstacle/wing Strouhal tone, tree canopy leaf rustle or meadow grass swish.
    Aero {
        wind_speed: f32,
        cylinder_diameter: f32,
        foliage_activity: f32,
    },
    /// Sliding/rolling rigid contact, wheel rutting, granular sand slide or sandstorm abrasion.
    Friction {
        normal_force: f32,
        slide_speed: f32,
        hardness: f32,
    },
}

#[derive(Clone, Debug)]
enum TransientSource {
    Modal(ModalVoice),
    Fracture(FractureVoice),
    Splash(SplashVoice),
}

impl TransientSource {
    #[inline]
    fn next_sample(&mut self) -> f32 {
        match self {
            Self::Modal(v) => v.next_sample(),
            Self::Fracture(v) => v.next_sample(),
            Self::Splash(v) => v.next_sample(),
        }
    }

    fn is_finished(&self) -> bool {
        match self {
            Self::Modal(v) => v.is_finished(),
            Self::Fracture(v) => v.is_finished(),
            Self::Splash(v) => v.is_finished(),
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveVoice {
    position: Vec3,
    velocity: Vec3,
    /// Samples remaining before the acoustic wavefront reaches the listener (`r / c_eff`).
    arrival_countdown: u32,
    priority: f32,
    source: TransientSource,
    binaural: BinauralChannel,
    cue: SpatialCue,
}

#[derive(Clone, Debug)]
enum EmitterSynth {
    Fluid(FluidGenerator),
    Fire(FireGenerator),
    Aero(AeroGenerator),
    Friction(FrictionGenerator),
}

#[derive(Clone, Debug)]
struct ActiveEmitter {
    id: EmitterId,
    position: Vec3,
    velocity: Vec3,
    /// Ambient / surrounding omnidirectional blend (`0.0` = point source, `1.0` = surrounds listener at 1.5 m).
    ambient_spread: f32,
    kind: ContinuousKind,
    synth: EmitterSynth,
    binaural: BinauralChannel,
    cue: SpatialCue,
    /// Frames since last updated; stale emitters fade out automatically.
    stale_samples: u32,
}

#[derive(Clone, Debug)]
struct ActiveThunder {
    voice: ThunderVoice,
    binaural: BinauralChannel,
}

/// Complete real-time 3D physical acoustics stage and stereo binaural mixer.
pub struct SoundStage {
    sample_rate: f32,
    pub listener: Listener,
    pub medium: Medium,
    pub obstacles: Vec<AcousticObstacle>,
    pub master_gain: f32,
    pub muted: bool,
    voices: Vec<ActiveVoice>,
    emitters: Vec<ActiveEmitter>,
    thunders: Vec<ActiveThunder>,
    dc_in: [f32; 2],
    dc_out: [f32; 2],
    rms: f32,
    seed: u32,
}

impl Default for SoundStage {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SoundStage {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8_000.0),
            listener: Listener::default(),
            medium: Medium::default(),
            obstacles: Vec::new(),
            master_gain: 0.85,
            muted: false,
            voices: Vec::with_capacity(MAX_VOICES),
            emitters: Vec::with_capacity(24),
            thunders: Vec::with_capacity(MAX_THUNDER),
            dc_in: [0.0; 2],
            dc_out: [0.0; 2],
            rms: 0.0,
            seed: 0x1234_5678,
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8_000.0);
    }

    /// Smoothed stereo RMS output amplitude (`0..=1`), useful for telemetry and verification tests.
    pub fn rms_level(&self) -> f32 {
        self.rms
    }

    /// Number of currently sounding or in-flight transient voices + thunder channels + emitters.
    pub fn active_count(&self) -> usize {
        self.voices.len() + self.thunders.len() + self.emitters.len()
    }

    pub fn clear(&mut self) {
        self.voices.clear();
        self.emitters.clear();
        self.thunders.clear();
        self.obstacles.clear();
    }

    fn next_seed(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.seed
    }

    /// Emits a Hertzian-excited modal solid impact at `position` moving with `velocity`.
    pub fn emit_impact(
        &mut self,
        position: Vec3,
        velocity: Vec3,
        body: &ModalBody,
        impact: &HertzImpact,
        strike_pos: f32,
    ) {
        if impact.acoustic_energy < 1e-11 {
            return;
        }
        let voice = ModalVoice::strike(body, impact, strike_pos, self.sample_rate);
        let priority = impact.acoustic_energy / (1.0 + position.distance_squared(self.listener.position));
        self.push_voice(position, velocity, priority, TransientSource::Modal(voice));
    }

    /// Emits a brittle or fibrous fracture burst (metal snap, timber break, tree limbwindthrow, lava crust crack).
    pub fn emit_fracture(
        &mut self,
        position: Vec3,
        velocity: Vec3,
        body: &ModalBody,
        strain_energy_j: f32,
    ) {
        if strain_energy_j <= 1e-5 {
            return;
        }
        let seed = self.next_seed();
        let voice = FractureVoice::snap(body, strain_energy_j, self.sample_rate, seed);
        let priority = (strain_energy_j * 0.05) / (1.0 + position.distance_squared(self.listener.position));
        self.push_voice(position, velocity, priority, TransientSource::Fracture(voice));
    }

    /// Emits a hydrodynamic Minnaert bubble & spray splash at `position`.
    pub fn emit_splash(&mut self, position: Vec3, velocity: Vec3, energy_j: f32, cavity_radius_m: f32) {
        if energy_j <= 1e-4 {
            return;
        }
        let seed = self.next_seed();
        let voice = SplashVoice::plunge(
            energy_j,
            cavity_radius_m,
            self.medium.pressure,
            self.sample_rate,
            seed,
        );
        let priority = (energy_j * 0.02) / (1.0 + position.distance_squared(self.listener.position));
        self.push_voice(position, velocity, priority, TransientSource::Splash(voice));
    }

    /// Registers a 3D branched lightning channel (`(from, to, strength)`) for retarded N-wave thunder propagation.
    pub fn emit_thunder(&mut self, segments: &[(Vec3, Vec3, f32)]) {
        let seed = self.next_seed();
        let Some(voice) = ThunderVoice::from_channel(segments, self.listener.position, &self.medium, seed) else {
            return;
        };
        if self.thunders.len() >= MAX_THUNDER {
            self.thunders.remove(0);
        }
        self.thunders.push(ActiveThunder {
            voice,
            binaural: BinauralChannel::new(),
        });
    }

    /// Creates or updates a persistent 3D continuous emitter (`EmitterId`).
    /// Emitters not updated within ~0.35 s fade out and are reclaimed automatically.
    pub fn set_emitter(
        &mut self,
        id: EmitterId,
        position: Vec3,
        velocity: Vec3,
        ambient_spread: f32,
        kind: ContinuousKind,
    ) {
        let cue = self.emitter_cue(position, velocity, ambient_spread);
        if let Some(existing) = self.emitters.iter_mut().find(|e| e.id == id) {
            existing.position = position;
            existing.velocity = velocity;
            existing.ambient_spread = ambient_spread.clamp(0.0, 1.0);
            let same_variant = matches!(
                (&existing.synth, &kind),
                (EmitterSynth::Fluid(_), ContinuousKind::Fluid { .. })
                    | (EmitterSynth::Fire(_), ContinuousKind::Fire { .. })
                    | (EmitterSynth::Aero(_), ContinuousKind::Aero { .. })
                    | (EmitterSynth::Friction(_), ContinuousKind::Friction { .. })
            );
            if !same_variant {
                existing.synth = Self::make_synth(&kind);
            }
            existing.kind = kind;
            existing.cue = cue;
            existing.stale_samples = 0;
            return;
        }
        self.emitters.push(ActiveEmitter {
            id,
            position,
            velocity,
            ambient_spread: ambient_spread.clamp(0.0, 1.0),
            synth: Self::make_synth(&kind),
            kind,
            binaural: BinauralChannel::new(),
            cue,
            stale_samples: 0,
        });
    }

    pub fn remove_emitter(&mut self, id: EmitterId) {
        self.emitters.retain(|e| e.id != id);
    }

    fn make_synth(kind: &ContinuousKind) -> EmitterSynth {
        match kind {
            ContinuousKind::Fluid { .. } => EmitterSynth::Fluid(FluidGenerator::default()),
            ContinuousKind::Fire { .. } => EmitterSynth::Fire(FireGenerator::default()),
            ContinuousKind::Aero { .. } => EmitterSynth::Aero(AeroGenerator::default()),
            ContinuousKind::Friction { .. } => EmitterSynth::Friction(FrictionGenerator::default()),
        }
    }

    fn emitter_cue(&self, position: Vec3, velocity: Vec3, ambient_spread: f32) -> SpatialCue {
        let spread = ambient_spread.clamp(0.0, 1.0);
        let effective_pos = position.lerp(
            self.listener.position + self.listener.forward * 1.4 + Vec3::Y * 0.3,
            spread * 0.85,
        );
        let mut cue = evaluate_spatial_cue(&self.listener, effective_pos, velocity, &self.medium, &self.obstacles);
        if spread > 0.0 {
            cue.ear_hf_shelf = [
                cue.ear_hf_shelf[0] * (1.0 - spread) + spread,
                cue.ear_hf_shelf[1] * (1.0 - spread) + spread,
            ];
            cue.ear_lf_gain = [
                cue.ear_lf_gain[0] * (1.0 - spread) + spread,
                cue.ear_lf_gain[1] * (1.0 - spread) + spread,
            ];
            cue.itd *= 1.0 - spread;
        }
        cue
    }

    fn push_voice(&mut self, position: Vec3, velocity: Vec3, priority: f32, source: TransientSource) {
        let cue = evaluate_spatial_cue(&self.listener, position, velocity, &self.medium, &self.obstacles);
        let arrival_countdown = ((cue.travel_time * self.sample_rate) as u32).min((12.0 * self.sample_rate) as u32);
        if self.voices.len() >= MAX_VOICES {
            // Steal the lowest-priority voice if the incoming one is more salient.
            if let Some((idx, worst)) = self
                .voices
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.priority.total_cmp(&b.1.priority))
            {
                if priority <= worst.priority {
                    return;
                }
                self.voices.swap_remove(idx);
            }
        }
        self.voices.push(ActiveVoice {
            position,
            velocity,
            arrival_countdown,
            priority,
            source,
            binaural: BinauralChannel::new(),
            cue,
        });
    }

    fn refresh_cues(&mut self) {
        for v in &mut self.voices {
            v.cue = evaluate_spatial_cue(&self.listener, v.position, v.velocity, &self.medium, &self.obstacles);
        }
        let listener = self.listener;
        let medium = self.medium;
        let obstacles = &self.obstacles;
        for e in &mut self.emitters {
            let spread = e.ambient_spread;
            let effective_pos = e.position.lerp(
                listener.position + listener.forward * 1.4 + Vec3::Y * 0.3,
                spread * 0.85,
            );
            let mut cue = evaluate_spatial_cue(&listener, effective_pos, e.velocity, &medium, obstacles);
            if spread > 0.0 {
                cue.ear_hf_shelf = [
                    cue.ear_hf_shelf[0] * (1.0 - spread) + spread,
                    cue.ear_hf_shelf[1] * (1.0 - spread) + spread,
                ];
                cue.ear_lf_gain = [
                    cue.ear_lf_gain[0] * (1.0 - spread) + spread,
                    cue.ear_lf_gain[1] * (1.0 - spread) + spread,
                ];
                cue.itd *= 1.0 - spread;
            }
            e.cue = cue;
        }
    }

    /// Synthesizes and mixes interleaved binaural stereo frames (`[L0, R0, L1, R1, ...]`) into `out`.
    pub fn render_stereo(&mut self, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        if self.muted || self.master_gain <= 0.0 {
            out.fill(0.0);
            self.rms = 0.0;
            return;
        }

        let sr = self.sample_rate;
        let c = self.medium.speed_of_sound();
        let head_r = self.listener.head_radius;
        let pressure = self.medium.pressure;
        let stale_limit = (0.35 * sr) as u32;
        let fade_window = (0.08 * sr).max(1.0);

        // Refresh spatial geometry once per sub-block of 128 stereo frames (~2.6 ms at 48 kHz).
        let frames = out.len() / 2;
        let mut energy_acc = 0.0_f32;

        for block_start in (0..frames).step_by(128) {
            self.refresh_cues();
            let block_end = (block_start + 128).min(frames);

            for frame_idx in block_start..block_end {
                let mut left = 0.0_f32;
                let mut right = 0.0_f32;

                // 1. Transient physical voices (with true speed-of-sound arrival countdown).
                for v in &mut self.voices {
                    if v.arrival_countdown > 0 {
                        v.arrival_countdown -= 1;
                        continue;
                    }
                    let mono = v.source.next_sample();
                    let [l, r] = v.binaural.process(mono, &v.cue, sr, c, head_r);
                    left += l;
                    right += r;
                }

                // 2. Persistent continuous 3D emitters.
                for e in &mut self.emitters {
                    e.stale_samples += 1;
                    let fade = ((stale_limit.saturating_sub(e.stale_samples)) as f32 / fade_window).clamp(0.0, 1.0);
                    if fade <= 0.0 {
                        continue;
                    }
                    let mono = match (&mut e.synth, e.kind) {
                        (
                            EmitterSynth::Fluid(g),
                            ContinuousKind::Fluid { stream_power_w, surf_break, rain_mm_h },
                        ) => g.next_sample(stream_power_w, surf_break, rain_mm_h, pressure, sr),
                        (
                            EmitterSynth::Fire(g),
                            ContinuousKind::Fire { heat_power_w, pyrolysis_crackle, steam_kg_s, whirl_spin },
                        ) => g.next_sample(heat_power_w, pyrolysis_crackle, steam_kg_s, whirl_spin, sr),
                        (
                            EmitterSynth::Aero(g),
                            ContinuousKind::Aero { wind_speed, cylinder_diameter, foliage_activity },
                        ) => g.next_sample(wind_speed * e.cue.doppler, cylinder_diameter, foliage_activity, sr),
                        (
                            EmitterSynth::Friction(g),
                            ContinuousKind::Friction { normal_force, slide_speed, hardness },
                        ) => g.next_sample(normal_force, slide_speed * e.cue.doppler, hardness, sr),
                        _ => 0.0,
                    };
                    let [l, r] = e.binaural.process(mono * fade, &e.cue, sr, c, head_r);
                    left += l;
                    right += r;
                }

                // 3. 3D tortuous-channel thunder (direction evolves dynamically along the lightning bolt).
                for t in &mut self.thunders {
                    let (mono, dir_to_stroke) = t.voice.next_sample(sr);
                    if mono.abs() > 1e-8 {
                        let virtual_pos = self.listener.position + dir_to_stroke * 1.0;
                        let mut cue = evaluate_spatial_cue(&self.listener, virtual_pos, Vec3::ZERO, &self.medium, &[]);
                        // Distance & air absorption were already integrated per-segment in ThunderVoice!
                        cue.low_gain = 1.0;
                        cue.high_gain = 1.0;
                        let [l, r] = t.binaural.process(mono, &cue, sr, c, head_r);
                        left += l;
                        right += r;
                    }
                }

                // High-pass DC blocker (~18 Hz) + soft hyperbolic-tangent mastering limiter.
                let dc_r = 1.0 - (std::f32::consts::TAU * 18.0 / sr).min(0.02);
                let mut pair = [left * self.master_gain, right * self.master_gain];
                for ch in 0..2 {
                    let y = pair[ch] - self.dc_in[ch] + dc_r * self.dc_out[ch];
                    self.dc_in[ch] = pair[ch];
                    self.dc_out[ch] = y;
                    pair[ch] = soft_limit(y);
                }

                out[2 * frame_idx] = pair[0];
                out[2 * frame_idx + 1] = pair[1];
                energy_acc += 0.5 * (pair[0] * pair[0] + pair[1] * pair[1]);
            }

            self.voices.retain(|v| v.arrival_countdown > 0 || !v.source.is_finished());
            self.emitters.retain(|e| e.stale_samples < stale_limit);
            self.thunders.retain(|t| !t.voice.is_finished());
        }

        let block_rms = (energy_acc / frames.max(1) as f32).sqrt();
        self.rms = self.rms * 0.65 + block_rms * 0.35;
    }
}

/// Transparent up to +/-0.7, smoothly asymptotically saturating at +/-1.0 without harsh digital clipping.
#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x.abs() <= 0.7 {
        x
    } else {
        x.signum() * (0.7 + 0.3 * ((x.abs() - 0.7) / 0.3).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::{hertz_impact, AcousticMaterial};

    #[test]
    fn distant_impact_arrives_after_speed_of_sound_delay_and_pans_to_near_ear() {
        let mut stage = SoundStage::new(10_000.0);
        stage.listener.position = Vec3::ZERO;
        stage.listener.forward = Vec3::NEG_Z;
        stage.listener.up = Vec3::Y;

        // Steel chime bar (0.30 m, fundamental ~1.15 kHz > head-shadow cutoff 624 Hz) 171.6 m to the RIGHT (+X)
        // -> arrives after 0.50 s (5,000 frames at 10 kHz), much louder in right ear than shadowed left ear!
        let bar = ModalBody::beam(0.30, 0.02, 0.04, false, AcousticMaterial::ALLOY_STEEL);
        let hit = hertz_impact(2.5, 0.04, &AcousticMaterial::ALLOY_STEEL, None, &AcousticMaterial::ALLOY_STEEL, 4.0);
        stage.emit_impact(Vec3::new(171.6, 0.0, 0.0), Vec3::ZERO, &bar, &hit, 0.37);

        let mut early = vec![0.0_f32; 4500 * 2];
        stage.render_stereo(&mut early);
        let early_max = early.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(early_max < 1e-6, "wavefront arrived too early: {early_max}");

        let mut arrival = vec![0.0_f32; 2000 * 2];
        stage.render_stereo(&mut arrival);
        let (mut l_energy, mut r_energy) = (0.0_f32, 0.0_f32);
        for pair in arrival.chunks_exact(2) {
            l_energy += pair[0] * pair[0];
            r_energy += pair[1] * pair[1];
        }
        assert!(r_energy > 1e-6, "expected audible impact after 0.5s");
        assert!(r_energy > l_energy * 2.5, "right ear ({r_energy}) should be much louder than shadowed left ear ({l_energy})");
    }
}
