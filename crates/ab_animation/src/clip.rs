//! Keyframe animation clips, tracks, and playback sampling.

use ab_math::{Quat, Vec3};

use crate::skeleton::{slerp_shortest, Pose};

/// Keyframed local transform channel for a single joint.
#[derive(Debug, Clone, Default)]
pub struct JointTrack {
    pub joint_index: usize,
    pub times: Vec<f32>,
    pub translations: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub scales: Vec<Vec3>,
}

/// Keyframed scalar weight channel for a named morph target (blendshape).
#[derive(Debug, Clone, Default)]
pub struct MorphTrack {
    pub target_name: String,
    pub times: Vec<f32>,
    pub weights: Vec<f32>,
}

/// Complete animation clip combining skeletal joint tracks and facial/mesh morph tracks.
#[derive(Debug, Clone, Default)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub joint_tracks: Vec<JointTrack>,
    pub morph_tracks: Vec<MorphTrack>,
}

/// Stateful playback cursor and sampler for [`AnimationClip`]s.
#[derive(Debug, Clone)]
pub struct AnimationPlayer {
    pub time: f32,
    pub speed: f32,
    pub looping: bool,
    pub playing: bool,
}

impl Default for AnimationPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimationPlayer {
    pub fn new() -> Self {
        Self {
            time: 0.0,
            speed: 1.0,
            looping: true,
            playing: true,
        }
    }

    /// Advances playback time by `dt * speed`, wrapping if `looping` or clamping at `[0, duration]`.
    pub fn advance(&mut self, dt: f32, duration: f32) {
        if !self.playing || dt == 0.0 {
            return;
        }
        if duration <= 0.0 {
            self.time = 0.0;
            return;
        }

        self.time += dt * self.speed;
        if self.looping {
            self.time = self.time.rem_euclid(duration);
        } else if self.time >= duration {
            self.time = duration;
            self.playing = false;
        } else if self.time <= 0.0 {
            self.time = 0.0;
            self.playing = false;
        }
    }

    /// Samples all joint tracks in `clip` at the player's current `time`, overlaying onto `base_pose`.
    pub fn sample_pose(&self, clip: &AnimationClip, base_pose: &Pose) -> Pose {
        let mut pose = base_pose.clone();

        for track in &clip.joint_tracks {
            if track.joint_index >= pose.local_transforms.len() {
                continue;
            }
            let Some((i0, i1, alpha)) = find_keyframe_interval(&track.times, self.time) else {
                continue;
            };

            let dst = &mut pose.local_transforms[track.joint_index];

            if !track.translations.is_empty() {
                let last = track.translations.len() - 1;
                let a = track.translations[i0.min(last)];
                let b = track.translations[i1.min(last)];
                dst.position = a.lerp(b, alpha);
            }

            if !track.rotations.is_empty() {
                let last = track.rotations.len() - 1;
                let qa = track.rotations[i0.min(last)];
                let qb = track.rotations[i1.min(last)];
                dst.rotation = slerp_shortest(qa, qb, alpha);
            }

            if !track.scales.is_empty() {
                let last = track.scales.len() - 1;
                let a = track.scales[i0.min(last)];
                let b = track.scales[i1.min(last)];
                dst.scale = a.lerp(b, alpha);
            }
        }

        pose
    }

    /// Samples all morph target tracks in `clip` at the player's current `time`.
    pub fn sample_morphs(&self, clip: &AnimationClip) -> Vec<(String, f32)> {
        let mut results = Vec::with_capacity(clip.morph_tracks.len());

        for track in &clip.morph_tracks {
            let Some((i0, i1, alpha)) = find_keyframe_interval(&track.times, self.time) else {
                continue;
            };
            if track.weights.is_empty() {
                continue;
            }
            let last = track.weights.len() - 1;
            let w0 = track.weights[i0.min(last)];
            let w1 = track.weights[i1.min(last)];
            let weight = w0 + (w1 - w0) * alpha;
            results.push((track.target_name.clone(), weight));
        }

        results
    }
}

/// Binary-searches a sorted keyframe timestamp slice for the bracketing indices `(i0, i1)`
/// and normalized interpolation factor `alpha` in `[0.0, 1.0]`.
fn find_keyframe_interval(times: &[f32], time: f32) -> Option<(usize, usize, f32)> {
    if times.is_empty() {
        return None;
    }
    if times.len() == 1 || time <= times[0] {
        return Some((0, 0, 0.0));
    }
    let last = times.len() - 1;
    if time >= times[last] {
        return Some((last, last, 0.0));
    }

    let i1 = times.partition_point(|&t| t <= time);
    let i0 = i1 - 1;
    let t0 = times[i0];
    let t1 = times[i1];
    let span = t1 - t0;
    let alpha = if span > 1e-7 {
        ((time - t0) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Some((i0, i1, alpha))
}
