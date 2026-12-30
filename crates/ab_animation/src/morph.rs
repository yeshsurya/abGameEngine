//! FACS / ARKit-style facial blendshapes (morph targets) and procedural living-character rig.

use ab_math::{Vec2, Vec3};

const BLINK_DURATION: f32 = 0.15;
const BLINK_CLOSE_DURATION: f32 = 0.06;
const BLINK_MIN_INTERVAL: f32 = 3.2;
const BLINK_MAX_INTERVAL: f32 = 4.8;
const SACCADE_MIN_INTERVAL: f32 = 0.8;
const SACCADE_MAX_INTERVAL: f32 = 2.4;
const BREATH_ANGULAR_SPEED: f32 = core::f32::consts::TAU / 4.0;

/// A single additive vertex morph target (blendshape).
#[derive(Debug, Clone, Default)]
pub struct MorphTarget {
    pub name: String,
    pub position_deltas: Vec<Vec3>,
    pub normal_deltas: Vec<Vec3>,
}

/// High-level FACS-inspired facial expression presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FacialExpression {
    #[default]
    Neutral,
    WarmSmile,
    Surprised,
    Focused,
    SpeakAh,
}

/// Procedural facial blendshape rig driving expressions, natural blinking, eye micro-saccades,
/// and subtle chest/head breathing phase.
#[derive(Debug, Clone)]
pub struct FacialRig {
    pub weights: Vec<f32>,
    pub target_names: Vec<String>,
    pub blink_timer: f32,
    pub saccade_timer: f32,
    pub eye_gaze_offset: Vec2,
    pub breath_phase: f32,

    target_weights: Vec<f32>,
    target_gaze_offset: Vec2,
    blink_elapsed: Option<f32>,
    expression_blend_speed: f32,
    rng_state: u32,
}

impl FacialRig {
    /// Creates a new facial rig indexed by `target_names`, all weights initialized to `0.0`.
    pub fn new(target_names: Vec<String>) -> Self {
        let len = target_names.len();
        Self {
            weights: vec![0.0; len],
            target_names,
            blink_timer: 3.6,
            saccade_timer: 1.2,
            eye_gaze_offset: Vec2::ZERO,
            breath_phase: 0.0,
            target_weights: vec![0.0; len],
            target_gaze_offset: Vec2::ZERO,
            blink_elapsed: None,
            expression_blend_speed: 8.0,
            rng_state: 0x5A7A_5C8D,
        }
    }

    /// Immediately sets the current and target weight for a named morph target (clamped to `[0, 1]`).
    pub fn set_weight(&mut self, name: &str, weight: f32) {
        let clamped = weight.clamp(0.0, 1.0);
        if let Some(idx) = self.find_target(name) {
            self.weights[idx] = clamped;
            self.target_weights[idx] = clamped;
        }
    }

    /// Returns the current weight of a named morph target, or `0.0` if not present.
    pub fn get_weight(&self, name: &str) -> f32 {
        self.find_target(name)
            .map(|idx| self.weights[idx])
            .unwrap_or(0.0)
    }

    /// Smoothly transitions target blendshape weights toward the given [`FacialExpression`].
    ///
    /// Call [`Self::update_procedural_life`] each frame to interpolate `weights` toward the preset.
    pub fn set_expression(&mut self, expr: FacialExpression) {
        for (i, name) in self.target_names.iter().enumerate() {
            if is_blink_target(name) {
                continue;
            }
            self.target_weights[i] = expression_weight_for_target(expr, name);
        }
    }

    /// Advances procedural facial life by `dt` seconds:
    /// - Natural blinking every ~3.2–4.8 seconds with a fast 0.15s asymmetric blink curve.
    /// - Subtle eye micro-saccades (`eye_gaze_offset`).
    /// - Smooth exponential interpolation toward active expression targets.
    /// - Gentle breathing phase (`breath_phase` in `[0, TAU)`).
    pub fn update_procedural_life(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        // 1. Breathing phase (~15 breaths/min = 4.0s cycle)
        self.breath_phase = (self.breath_phase + dt * BREATH_ANGULAR_SPEED) % core::f32::consts::TAU;

        // 2. Smooth expression weight interpolation
        let blend_alpha = 1.0 - (-dt * self.expression_blend_speed).exp();
        for i in 0..self.weights.len() {
            self.weights[i] += (self.target_weights[i] - self.weights[i]) * blend_alpha;
        }

        // 3. Natural blinking cycle (every 3.2 - 4.8s, 0.15s blink curve)
        let blink_value = if let Some(mut elapsed) = self.blink_elapsed {
            elapsed += dt;
            if elapsed >= BLINK_DURATION {
                self.blink_elapsed = None;
                let r = self.next_rand_01();
                self.blink_timer = BLINK_MIN_INTERVAL + r * (BLINK_MAX_INTERVAL - BLINK_MIN_INTERVAL);
                0.0
            } else {
                self.blink_elapsed = Some(elapsed);
                evaluate_blink_curve(elapsed)
            }
        } else {
            self.blink_timer -= dt;
            if self.blink_timer <= 0.0 {
                let overshoot = (-self.blink_timer).min(BLINK_DURATION * 0.5);
                self.blink_timer = 0.0;
                self.blink_elapsed = Some(overshoot);
                evaluate_blink_curve(overshoot)
            } else {
                0.0
            }
        };

        for (i, name) in self.target_names.iter().enumerate() {
            if is_blink_target(name) {
                self.weights[i] = self.target_weights[i].max(blink_value).clamp(0.0, 1.0);
            }
        }

        // 4. Subtle eye micro-saccades
        self.saccade_timer -= dt;
        if self.saccade_timer <= 0.0 {
            let rx = self.next_rand_01() * 2.0 - 1.0;
            let ry = self.next_rand_01() * 2.0 - 1.0;
            let rt = self.next_rand_01();
            self.target_gaze_offset = Vec2::new(rx * 0.12, ry * 0.07);
            self.saccade_timer = SACCADE_MIN_INTERVAL + rt * (SACCADE_MAX_INTERVAL - SACCADE_MIN_INTERVAL);
        }
        let saccade_alpha = 1.0 - (-dt * 18.0).exp();
        self.eye_gaze_offset = self
            .eye_gaze_offset
            .lerp(self.target_gaze_offset, saccade_alpha);
    }

    /// Evaluates additive blendshape position and normal deltas and renormalizes output normals.
    pub fn apply_morphs(
        base_positions: &[Vec3],
        base_normals: &[Vec3],
        targets: &[MorphTarget],
        weights: &[f32],
        out_positions: &mut [Vec3],
        out_normals: &mut [Vec3],
    ) {
        apply_morphs(
            base_positions,
            base_normals,
            targets,
            weights,
            out_positions,
            out_normals,
        );
    }

    fn find_target(&self, name: &str) -> Option<usize> {
        self.target_names
            .iter()
            .position(|t| t == name || t.eq_ignore_ascii_case(name))
    }

    /// Deterministic xorshift32 PRNG in `[0.0, 1.0)` (100% WASM/Android compatible, zero deps).
    fn next_rand_01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) / (u32::MAX as f32 + 1.0)
    }
}

/// Fast additive blendshape evaluation with output normal renormalization.
pub fn apply_morphs(
    base_positions: &[Vec3],
    base_normals: &[Vec3],
    targets: &[MorphTarget],
    weights: &[f32],
    out_positions: &mut [Vec3],
    out_normals: &mut [Vec3],
) {
    let pos_count = base_positions.len().min(out_positions.len());
    let norm_count = base_normals.len().min(out_normals.len());

    out_positions[..pos_count].copy_from_slice(&base_positions[..pos_count]);
    out_normals[..norm_count].copy_from_slice(&base_normals[..norm_count]);

    let target_count = targets.len().min(weights.len());
    for i in 0..target_count {
        let w = weights[i];
        if w.abs() <= 1e-6 {
            continue;
        }
        let target = &targets[i];
        let p_len = pos_count.min(target.position_deltas.len());
        for v in 0..p_len {
            out_positions[v] += target.position_deltas[v] * w;
        }
        let n_len = norm_count.min(target.normal_deltas.len());
        for v in 0..n_len {
            out_normals[v] += target.normal_deltas[v] * w;
        }
    }

    for n in &mut out_normals[..norm_count] {
        let len_sq = n.length_squared();
        if len_sq > 1e-12 {
            *n *= len_sq.sqrt().recip();
        }
    }
}

/// Smooth asymmetric human eyelid blink curve over `[0.0, BLINK_DURATION]`.
fn evaluate_blink_curve(elapsed: f32) -> f32 {
    if elapsed <= 0.0 || elapsed >= BLINK_DURATION {
        return 0.0;
    }
    if elapsed < BLINK_CLOSE_DURATION {
        let u = (elapsed / BLINK_CLOSE_DURATION).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    } else {
        let open_duration = BLINK_DURATION - BLINK_CLOSE_DURATION;
        let u = ((elapsed - BLINK_CLOSE_DURATION) / open_duration).clamp(0.0, 1.0);
        1.0 - (u * u * (3.0 - 2.0 * u))
    }
}

fn is_blink_target(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "blink"
            | "blink_l"
            | "blink_r"
            | "eye_blink"
            | "eye_blink_l"
            | "eye_blink_r"
            | "eyeblinkleft"
            | "eyeblinkright"
    )
}

fn expression_weight_for_target(expr: FacialExpression, name: &str) -> f32 {
    let lower = name.to_ascii_lowercase();
    let key = lower.as_str();

    match expr {
        FacialExpression::Neutral => 0.0,
        FacialExpression::WarmSmile => match key {
            "smile" | "mouth_smile" | "mouth_smile_l" | "mouth_smile_r" | "mouthsmileleft"
            | "mouthsmileright" => 0.85,
            "cheek_squint" | "cheek_squint_l" | "cheek_squint_r" | "cheeksquintleft"
            | "cheeksquintright" => 0.55,
            "brow_up" | "browinnerup" | "brow_inner_up" => 0.15,
            _ => 0.0,
        },
        FacialExpression::Surprised => match key {
            "brow_up" | "browinnerup" | "brow_inner_up" | "browouterupleft"
            | "browouterupright" => 0.90,
            "jaw_open" | "jawopen" => 0.65,
            "eye_wide" | "eye_wide_l" | "eye_wide_r" | "eyewideleft" | "eyewideright" => 0.80,
            _ => 0.0,
        },
        FacialExpression::Focused => match key {
            "brow_furrow" | "brow_down" | "brow_down_l" | "brow_down_r" | "browdownleft"
            | "browdownright" => 0.75,
            "cheek_squint" | "cheek_squint_l" | "cheek_squint_r" | "cheeksquintleft"
            | "cheeksquintright" => 0.30,
            "smile" | "mouth_smile" | "mouth_smile_l" | "mouth_smile_r" | "mouthsmileleft"
            | "mouthsmileright" => 0.05,
            _ => 0.0,
        },
        FacialExpression::SpeakAh => match key {
            "jaw_open" | "jawopen" => 0.85,
            "mouth_funnel" | "mouthfunnel" => 0.25,
            "brow_up" | "browinnerup" | "brow_inner_up" => 0.10,
            _ => 0.0,
        },
    }
}
