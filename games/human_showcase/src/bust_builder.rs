//! Procedural 3D Human Bust, Eyes, Layered Hair, Pedestal, Skeleton, and FACS Morph Targets.
//!
//! Coordinate convention (right-handed, matching `ab_math` & `ab_render`):
//! - `+Y`: Up
//! - `+Z`: Front (face looks toward `+Z`)
//! - `+X`: Character's anatomical left (viewer's right when facing the bust)
//! - Winding: Counter-Clockwise (CCW) outward-facing triangles.

use std::f32::consts::PI;

use ab_engine::animation::{
    FaceLandmarks, Joint, LandmarkWarp, MorphTarget, ProportionStandard, Skeleton,
};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanMeshData, SkinnedVertex};

use crate::hair_groom::{build_facial_hair, build_hair_strands, build_scalp_cap, HeadSurface};

// --- Skeleton Joint Indices ---
pub const JOINT_CHEST: usize = 0;
pub const JOINT_NECK: usize = 1;
pub const JOINT_HEAD: usize = 2;
pub const JOINT_JAW: usize = 3;
pub const JOINT_LEFT_EYE: usize = 4;
pub const JOINT_RIGHT_EYE: usize = 5;

// --- Shared Anatomical Landmark Coordinates (World Bind Pose) ---
pub const CHEST_POS: Vec3 = Vec3::new(0.0, -0.15, -0.02);
pub const NECK_POS: Vec3 = Vec3::new(0.0, 0.015, -0.015);
pub const HEAD_PIVOT_POS: Vec3 = Vec3::new(0.0, 0.14, 0.0);
pub const JAW_PIVOT_POS: Vec3 = Vec3::new(0.0, 0.245, 0.015);
pub const LEFT_EYE_POS: Vec3 = Vec3::new(0.064, 0.340, 0.1140);
pub const RIGHT_EYE_POS: Vec3 = Vec3::new(-0.064, 0.340, 0.1140);
pub const EYE_RADIUS: f32 = 0.0280;
/// Eyelids are a shell this far outside the eyeball.
const LID_RADIUS: f32 = EYE_RADIUS + 0.0034;
/// Half width of the eye opening.
pub(crate) const LID_HALF_WIDTH: f32 = 0.0285;

pub const PEDESTAL_TOP_Y: f32 = -0.355;
/// Neck height range: from under the jaw down to the notch between the collarbones.
const NECK_TOP_Y: f32 = 0.118;
const SHOULDER_Y: f32 = 0.002;
/// Where the collarbone notch sits in the original sculpt's coordinates.
const SCULPT_SHOULDER_Y: f32 = -0.092;

/// Complete bundle of procedural meshes, morph targets, and skeleton for the human bust.
pub struct HumanBustAssets {
    pub head_bust: HumanMeshData,
    pub morph_targets: Vec<MorphTarget>,
    /// One reshaping blendshape per [`ProportionStandard::ALL`] entry, for the head mesh.
    pub proportion_morphs: Vec<MorphTarget>,
    pub left_eye: HumanMeshData,
    pub right_eye: HumanMeshData,
    /// `[left, right]` eyeball shift for each proportion standard at full weight.
    pub eye_offsets: [[Vec3; 2]; ProportionStandard::ALL.len()],
    /// Strand hair, skinned to the simulated chain palette (see `hair_groom`).
    pub hair: HumanMeshData,
    pub scalp_cap: HumanMeshData,
    /// Eyebrow and eyelash strands, skinned to the body skeleton.
    pub facial_hair: HumanMeshData,
    /// `morph_targets` followed by `proportion_morphs`, sampled at each facial strand's root.
    pub facial_hair_morphs: Vec<MorphTarget>,
    pub pedestal: HumanMeshData,
    pub skeleton: Skeleton,
}

impl HumanBustAssets {
    pub fn build() -> Self {
        let head_bust = build_head_bust_mesh();
        let morph_targets = build_facial_morph_targets(&head_bust);
        let warps = ProportionStandard::ALL.map(proportion_warp);
        let bake = |mesh: &HumanMeshData| -> Vec<MorphTarget> {
            let positions: Vec<Vec3> = mesh.vertices.iter().map(|v| v.position.into()).collect();
            let normals: Vec<Vec3> = mesh.vertices.iter().map(|v| v.normal.into()).collect();
            ProportionStandard::ALL
                .iter()
                .zip(&warps)
                .map(|(standard, warp)| warp.morph_target(standard.label(), &positions, &normals))
                .collect()
        };
        let proportion_morphs = bake(&head_bust);
        let eye_offsets = std::array::from_fn(|i| {
            [LEFT_EYE_POS, RIGHT_EYE_POS].map(|eye| warps[i].displacement(eye))
        });
        let left_eye = build_eye_mesh(true);
        let right_eye = build_eye_mesh(false);
        let surface = HeadSurface::build();
        let hair = build_hair_strands(&surface);
        let scalp_cap = build_scalp_cap(&surface);
        let (facial_hair, roots) = build_facial_hair();
        let mut facial_hair_morphs = build_facial_morph_targets(&roots);
        facial_hair_morphs.extend(bake(&roots));
        let pedestal = build_pedestal_mesh();
        let skeleton = build_human_skeleton();

        Self {
            head_bust,
            morph_targets,
            proportion_morphs,
            eye_offsets,
            left_eye,
            right_eye,
            hair,
            scalp_cap,
            facial_hair,
            facial_hair_morphs,
            pedestal,
            skeleton,
        }
    }
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn gauss(x: f32, sigma: f32) -> f32 {
    let u = x / sigma;
    (-u * u).exp()
}

#[inline]
fn gauss2(dx: f32, sx: f32, dy: f32, sy: f32) -> f32 {
    let ux = dx / sx;
    let uy = dy / sy;
    (-(ux * ux + uy * uy)).exp()
}

/// Polynomial smooth maximum; `k` is the width of the blended region.
#[inline]
fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    a + (b - a) * h + k * h * (1.0 - h)
}

/// Opening of the eyelids at horizontal offset `ex` (positive = toward the temple), as
/// `(lower, upper)` heights relative to the eye center.
fn eyelid_opening(ex: f32) -> (f32, f32) {
    let u = (ex / LID_HALF_WIDTH).clamp(-1.0, 1.0);
    let arch = (1.0 - u * u).max(0.0);
    // The outer corner sits slightly higher; the upper lid peaks toward the nose.
    let cant = 0.09 * ex;
    (
        cant - 0.0092 * arch.powf(0.75) * (1.0 + 0.15 * u),
        cant + 0.0108 * arch.powf(0.60) * (1.0 - 0.12 * u),
    )
}

/// Front surface of the eyelid shell, or `None` outside it.
fn eyelid_shell_z(ex: f32, ey: f32) -> Option<f32> {
    let r2 = LID_RADIUS * LID_RADIUS - ex * ex - ey * ey;
    (r2 > 0.0).then(|| LEFT_EYE_POS.z + r2.sqrt())
}

/// Point of the upper (`t = 1`) or lower (`t = 0`) lid margin on the character's left eye.
pub(crate) fn eyelid_margin(ex: f32, t: f32) -> Vec3 {
    let (lo, hi) = eyelid_opening(ex);
    let ey = lo + (hi - lo) * t;
    let z = eyelid_shell_z(ex, ey).unwrap_or(LEFT_EYE_POS.z);
    Vec3::new(LEFT_EYE_POS.x + ex, LEFT_EYE_POS.y + ey, z)
}

/// Center height of the eyebrow at distance `ax` from the midline.
pub(crate) fn brow_center_y(ax: f32) -> f32 {
    0.3835 + 0.0105 * gauss(ax - 0.080, 0.034) - 0.004 * gauss(ax, 0.030)
        - 0.010 * smoothstep(0.090, 0.120, ax)
}

/// Sculpted surface point on the front of the face above a given `x`, `y`.
pub(crate) fn face_front_point(x: f32, y: f32) -> Vec3 {
    let (mut lo, mut hi) = (0.0, 1.45);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if eval_bust_point(y, mid, false, false).x < x.abs() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p = eval_bust_point(y, lo, false, false);
    Vec3::new(if x < 0.0 { -p.x } else { p.x }, p.y, p.z)
}

/// Neck girth at mid height.
fn neck_circumference() -> f32 {
    let at = |i: usize| eval_bust_point(0.065, i as f32 / 128.0 * 2.0 * PI, false, false);
    (0..128).map(|i| at(i).distance(at(i + 1))).sum()
}

/// Proportion landmarks of the sculpted head.
pub fn face_landmarks() -> FaceLandmarks {
    let pair = |p: Vec3| [p, Vec3::new(-p.x, p.y, p.z)];
    let on_face = |x: f32, y: f32| {
        let p = face_front_point(x, y);
        Vec3::new(p.x, y, p.z)
    };
    // Cheekbones: side of the face just in front of the ears.
    let cheekbone = (0..200)
        .map(|i| eval_bust_point(0.300, i as f32 * 0.0075, false, false))
        .take_while(|p| p.z > 0.035)
        .last()
        .unwrap_or(Vec3::new(0.14, 0.300, 0.035));
    FaceLandmarks {
        vertex: Vec3::new(0.0, 0.558, -0.012),
        hairline: on_face(0.0, 0.468),
        sellion: on_face(0.0, 0.360),
        subnasale: on_face(0.0, 0.246),
        stomion: on_face(0.0, 0.214),
        menton: on_face(0.0, 0.122),
        pupils: pair(LEFT_EYE_POS + Vec3::Z * EYE_RADIUS),
        inner_eye: pair(eyelid_margin(-LID_HALF_WIDTH, 0.5)),
        outer_eye: pair(eyelid_margin(LID_HALF_WIDTH, 0.5)),
        nose_wings: pair(on_face(0.034, 0.2605)),
        mouth_corners: pair(on_face(0.050, 0.210)),
        cheekbones: pair(cheekbone),
        neck_pit: on_face(0.0, SHOULDER_Y),
        neck_circumference: neck_circumference(),
    }
}

/// Warp reshaping the sculpted face to a proportion standard. Eyeballs move with their
/// lids, and lips as a block.
pub fn proportion_warp(standard: ProportionStandard) -> LandmarkWarp {
    let from = face_landmarks();
    let blocks = [
        (LEFT_EYE_POS, LID_RADIUS),
        (RIGHT_EYE_POS, LID_RADIUS),
        // Lips keep their thickness when the mouth moves.
        (from.stomion, 0.015),
    ];
    LandmarkWarp::between(&from, &standard.fit(&from), &blocks, 0.15)
}

/// Local blood-flow tint: lips strongest, then nose tip, cheeks, ears and lid margins.
fn skin_redness(p: Vec3) -> f32 {
    let ax = p.x.abs();
    let front = smoothstep(0.03, 0.10, p.z);
    let mouth_curve = -0.004 * (ax / 0.048).powi(2);
    let ly = p.y - (0.214 + mouth_curve);
    // Upper lip dips at the philtrum; both taper toward the corners.
    let taper = (1.0 - (ax / 0.050).powi(2)).max(0.0).sqrt();
    let top = (0.0135 + 0.0030 * gauss(ax - 0.012, 0.010) - 0.0012 * gauss(ax, 0.006)) * taper;
    let bottom = -0.0190 * taper;
    let lips = smoothstep(top + 0.0016, top - 0.0016, ly)
        * smoothstep(bottom - 0.0022, bottom + 0.0022, ly)
        * smoothstep(0.050, 0.045, ax);
    let cheeks = 0.22 * gauss2(ax - 0.088, 0.034, p.y - 0.285, 0.030);
    let nose = 0.10 * gauss2(ax, 0.030, p.y - 0.268, 0.018);
    let (lo, hi) = eyelid_opening(ax - LEFT_EYE_POS.x);
    let ey = p.y - LEFT_EYE_POS.y;
    let rim = gauss(ey - hi, 0.004).max(gauss(ey - lo, 0.004));
    let lids = 0.30 * rim * smoothstep(0.034, 0.024, (ax - LEFT_EYE_POS.x).abs());
    let ears = 0.25 * smoothstep(0.150, 0.166, ax) * smoothstep(0.24, 0.27, p.y);
    ((lips + cheeks + nose + lids) * front + ears).clamp(0.0, 1.0)
}

/// Builds the 6-joint anatomical human bust skeleton:
/// `0: chest`, `1: neck`, `2: head`, `3: jaw`, `4: left_eye`, `5: right_eye`.
pub fn build_human_skeleton() -> Skeleton {
    let specs: [(&str, Option<usize>, Vec3); 6] = [
        ("chest", None, CHEST_POS),
        ("neck", Some(JOINT_CHEST), NECK_POS),
        ("head", Some(JOINT_NECK), HEAD_PIVOT_POS),
        ("jaw", Some(JOINT_HEAD), JAW_PIVOT_POS),
        ("left_eye", Some(JOINT_HEAD), LEFT_EYE_POS),
        ("right_eye", Some(JOINT_HEAD), RIGHT_EYE_POS),
    ];

    let mut world_positions = [Vec3::ZERO; 6];
    let mut joints = Vec::with_capacity(6);

    for (i, (name, parent, world_pos)) in specs.iter().enumerate() {
        world_positions[i] = *world_pos;
        let local_pos = match parent {
            Some(p) => *world_pos - world_positions[*p],
            None => *world_pos,
        };
        let rest_transform = Transform::from_position(local_pos);
        let inverse_bind_matrix = Mat4::from_translation(-*world_pos);
        joints.push(Joint {
            name: (*name).to_string(),
            parent: *parent,
            rest_transform,
            inverse_bind_matrix,
        });
    }

    Skeleton::new(joints)
}

/// Computes the vertical coordinate `y` for ring index `r` out of `rings`,
/// concentrating extra ring resolution across the face (brows, eyes, nose, lips, chin).
fn bust_ring_y(r: usize, rings: usize) -> f32 {
    let t = r as f32 / rings as f32;
    // Piecewise monotonic curve from crown (+0.558) down to pedestal seat (-0.355).
    if t <= 0.10 {
        // Crown dome: cosine spacing for smooth pole cap
        let u = t / 0.10;
        let angle = u * (PI * 0.5);
        0.558 - (1.0 - angle.cos()) * 0.088
    } else if t <= 0.78 {
        // Face & jaw: high-density linear sweep from y = 0.470 down to y = 0.110
        let u = (t - 0.10) / 0.68;
        0.470 - u * 0.360
    } else if t <= 0.88 {
        // Submental curve & neck: y = 0.110 down to y = -0.075
        let u = (t - 0.78) / 0.10;
        0.110 - u * 0.185
    } else {
        // Clavicles, shoulders, upper chest down to pedestal base y = -0.355
        let u = (t - 0.88) / 0.12;
        -0.075 - u * 0.280
    }
}

/// Evaluates the sculpted 3D surface point of the human head, neck, and shoulders
/// at ring height `y` and azimuth `theta` (`theta = 0` is dead-center front `+Z`).
pub(crate) fn eval_bust_point(y: f32, theta: f32, is_top_pole: bool, is_bottom_pole: bool) -> Vec3 {
    // The sculpt below was authored with a longer neck; map heights so the shoulders sit higher.
    let sculpt_y = if y > NECK_TOP_Y {
        y
    } else if y > SHOULDER_Y {
        // Cubic Hermite segment matching the slopes on both sides, so no crease forms.
        let h = NECK_TOP_Y - SHOULDER_Y;
        let t = (y - SHOULDER_Y) / h;
        let chest_slope = (SCULPT_SHOULDER_Y - PEDESTAL_TOP_Y) / (SHOULDER_Y - PEDESTAL_TOP_Y);
        let u = 1.0 - t;
        SCULPT_SHOULDER_Y * u * u * (1.0 + 2.0 * t)
            + NECK_TOP_Y * t * t * (3.0 - 2.0 * t)
            + h * chest_slope * t * u * u
            - h * t * t * u
    } else {
        let t = (y - PEDESTAL_TOP_Y) / (SHOULDER_Y - PEDESTAL_TOP_Y);
        PEDESTAL_TOP_Y + t * (SCULPT_SHOULDER_Y - PEDESTAL_TOP_Y)
    };
    let p = sculpt_bust_point(sculpt_y, theta, is_top_pole, is_bottom_pole);
    p + Vec3::Y * (y - sculpt_y)
}

fn sculpt_bust_point(y: f32, theta: f32, is_top_pole: bool, is_bottom_pole: bool) -> Vec3 {
    if is_top_pole {
        return Vec3::new(0.0, 0.558, -0.012);
    }
    if is_bottom_pole {
        return Vec3::new(0.0, PEDESTAL_TOP_Y, -0.015);
    }

    let sin_t = theta.sin();
    let cos_t = theta.cos();
    let front_mask = smoothstep(-0.15, 0.35, cos_t);
    let back_mask = smoothstep(0.10, -0.35, cos_t);

    // --- 1. Base Anatomical Silhouette (Head -> Neck -> Shoulders/Chest) ---
    // Head profile: y in [0.110, 0.558]
    let head_h = ((y - 0.315) / 0.243).clamp(-1.0, 1.0);
    // Hold the jaw's radius below the chin; the neck blend takes over from there.
    let profile_h = head_h.max(-0.83);
    let dome = (1.0 - profile_h * profile_h).max(0.0).sqrt();

    // Cranial width widens at parietal eminence (y ~ 0.36), narrows gracefully down to jaw & chin
    let jaw_taper = 1.0 - 0.42 * smoothstep(0.245, 0.105, y);
    let head_rx = (0.156 * dome.powf(0.72) * jaw_taper).max(0.002);

    // Front face depth vs fuller occipital back of skull
    let front_rz = (0.168 * dome.powf(0.68) * (1.0 - 0.18 * smoothstep(0.22, 0.115, y))).max(0.002);
    let back_rz = (0.194 * dome.powf(0.70) * (1.0 - 0.42 * smoothstep(0.26, 0.125, y))).max(0.002);
    let back_rz = smooth_max(back_rz, 0.126 * smoothstep(0.225, 0.140, y), 0.024);
    let head_rz = front_rz * smoothstep(-0.2, 0.2, cos_t) + back_rz * (1.0 - smoothstep(-0.2, 0.2, cos_t));
    let head_zc = -0.010 * smoothstep(0.24, 0.48, y);

    // Neck profile: y in [-0.08, 0.14]
    let neck_flare = 1.0 + 0.42 * smoothstep(0.065, -0.095, y);
    let neck_rx = 0.093 * neck_flare;
    let neck_rz = 0.109 * (1.0 + 0.10 * smoothstep(0.02, -0.085, y));
    let neck_zc = -0.034 + 0.016 * smoothstep(0.08, -0.08, y);

    // Shoulders & upper torso profile: y in [-0.355, -0.075]
    let shoulder_curve = smoothstep(-0.065, -0.175, y);
    let base_taper = 1.0 - 0.42 * smoothstep(-0.215, PEDESTAL_TOP_Y, y);
    let chest_rx = (0.125 + 0.255 * shoulder_curve) * base_taper;
    let chest_rz = (0.122 + 0.056 * shoulder_curve) * (1.0 - 0.18 * smoothstep(-0.22, PEDESTAL_TOP_Y, y));
    let chest_zc = -0.014;

    // Smooth blend weights between Head, Neck, and Chest along Y
    // Notice the front chin overhangs slightly lower than the back occipital base!
    let chin_drop = 0.042 * front_mask * gauss(sin_t, 0.65);
    let w_head = smoothstep(0.062 - chin_drop, 0.158 - chin_drop * 0.5, y);
    let w_chest = smoothstep(-0.045, -0.135, y);
    let w_neck = (1.0 - w_head) * (1.0 - w_chest);
    let w_sum = (w_head + w_neck + w_chest).max(1e-4);

    // The neck continues up behind the jaw, so the silhouette never pinches in below the ears.
    let jaw_overlap = smoothstep(0.235, 0.120, y);
    let head_rx = smooth_max(head_rx, neck_rx * jaw_overlap * 0.97, 0.024);
    let rx = (head_rx * w_head + neck_rx * w_neck + chest_rx * w_chest) / w_sum;
    let rz = (head_rz * w_head + neck_rz * w_neck + chest_rz * w_chest) / w_sum;
    let zc = (head_zc * w_head + neck_zc * w_neck + chest_zc * w_chest) / w_sum;

    // Slight squaring of the shoulder/chest cross-section and jaw plane
    let shoulder_square = w_chest * 0.014 * (sin_t * sin_t) * (cos_t * cos_t);
    let mut x = (rx + shoulder_square) * sin_t;
    let mut z = zc + rz * cos_t;
    let mut py = y;

    let ax = x.abs();

    // --- 2. Anatomical Facial Sculpting (Front & Sides of Head) ---
    if y > 0.09 && y < 0.52 {
        // 2a. Forehead frontal eminence & temporal hollows
        if front_mask > 0.01 {
            let forehead = gauss2(ax, 0.085, y - 0.435, 0.055);
            z += 0.010 * forehead * front_mask;

            // Subtle temporal fossa hollowing above cheekbones
            let temple = gauss2(ax - 0.128, 0.026, y - 0.378, 0.040);
            x -= x.signum() * 0.008 * temple;
            z -= 0.006 * temple * front_mask;

            // 2b. Supraorbital brow ridge (arched eyebrows) & glabella
            let brow_ridge = gauss(y - brow_center_y(ax), 0.019) * smoothstep(0.122, 0.070, ax);
            z += 0.0085 * brow_ridge * front_mask;

            // Glabella slight recess between brows
            let glabella = gauss2(ax, 0.016, y - 0.366, 0.014);
            z -= 0.004 * glabella * front_mask;

            // 2c. Eye sockets and eyelids draped over the eyeball
            let ex = ax - LEFT_EYE_POS.x;
            let ey = y - LEFT_EYE_POS.y;
            let orbit = gauss2(ex, 0.044, ey - 0.002, 0.028);
            z -= 0.019 * orbit * front_mask;

            if front_mask > 0.5 {
                let (lo, hi) = eyelid_opening(ex);
                if let Some(shell) = eyelid_shell_z(ex, ey) {
                    z = smooth_max(z, shell, 0.007);
                }
                // Supratarsal crease above the upper lid, softer fold below the lower one.
                let across = smoothstep(0.039, 0.024, ex.abs());
                z -= 0.0034 * gauss(ey - hi - 0.0085, 0.0030) * across;
                z -= 0.0012 * gauss(ey - lo + 0.0095, 0.0035) * across;

                // The opening drops behind the eyeball, leaving a lid edge with thickness.
                let half = (0.5 * (hi - lo)).max(1e-4);
                let v = (ey - 0.5 * (hi + lo)).abs() - half;
                let open = smoothstep(0.0011, -0.0013, v)
                    * smoothstep(LID_HALF_WIDTH + 0.0006, LID_HALF_WIDTH - 0.0018, ex.abs());
                z -= 0.026 * open;
            }

            // 2d. Nose: nasion, nasal bridge, rounded tip (lobule), nostril wings (alae), nares
            if y > 0.240 && y < 0.375 && ax < 0.055 {
                let nose_t = ((0.358 - y) / 0.090).clamp(0.0, 1.0);
                let bridge_width = 0.0150 + 0.0080 * nose_t;
                let bridge_profile = smoothstep(0.366, 0.340, y) * smoothstep(0.243, 0.272, y);
                let bridge_height = 0.012 + 0.031 * nose_t.powf(1.15);
                z += bridge_height * bridge_profile * gauss(ax, bridge_width) * front_mask;

                // Rounded nasal tip
                let tip = gauss2(ax, 0.0175, y - 0.268, 0.0135);
                z += 0.013 * tip * front_mask;
                py -= 0.004 * tip * front_mask;

                // Nostril wings (alae)
                let alae = gauss2(ax - 0.0245, 0.0105, y - 0.2605, 0.0105);
                z += 0.017 * alae * front_mask;
                x += x.signum() * 0.005 * alae * front_mask;

                // Subtle nostril recesses underneath the wings
                let nostril = gauss2(ax - 0.0125, 0.0060, y - 0.2505, 0.0042);
                z -= 0.011 * nostril * front_mask;
            }

            // 2e. Cheekbones (zygomatic eminence) & soft buccal hollow
            let cheek = gauss2(ax - 0.092, 0.038, y - 0.292, 0.032);
            z += 0.012 * cheek * front_mask;
            x += x.signum() * 0.010 * cheek * front_mask;

            let buccal = gauss2(ax - 0.084, 0.030, y - 0.222, 0.032);
            z -= 0.009 * buccal * front_mask;
            x -= x.signum() * 0.005 * buccal * front_mask;

            // 2f. Philtrum & Sculpted Lips
            let philtrum_groove = gauss2(ax, 0.0065, y - 0.238, 0.014);
            let philtrum_ridge = gauss2(ax - 0.011, 0.006, y - 0.238, 0.013);
            z += (-0.0045 * philtrum_groove + 0.0035 * philtrum_ridge) * front_mask;

            // Mouth envelope (x in [-0.048, +0.048])
            let mouth_w = smoothstep(0.054, 0.036, ax);
            let mouth_curve = -0.004 * (ax / 0.048).powi(2);
            let lip_line_y = 0.214 + mouth_curve;

            // Upper lip with Cupid's bow
            let cupid_bow = 0.0032 * gauss(ax - 0.012, 0.011) - 0.0022 * gauss(ax, 0.007);
            let upper_lip_center = lip_line_y + 0.0085 + cupid_bow - 0.004 * (ax / 0.048).powi(2);
            let upper_lip = gauss(y - upper_lip_center, 0.0085) * mouth_w;
            z += 0.0125 * upper_lip * front_mask;

            // Lip parting crease (oral fissure)
            let lip_crease = gauss(y - lip_line_y, 0.0032) * smoothstep(0.054, 0.040, ax);
            z -= 0.0095 * lip_crease * front_mask;

            // Subtle corner dimples (modiolus)
            let corner_dimple = gauss2(ax - 0.047, 0.009, y - (lip_line_y - 0.001), 0.009);
            z -= 0.006 * corner_dimple * front_mask;

            // Lower lip (fuller center tubercle)
            let lower_lip_center = lip_line_y - 0.0115 + 0.004 * (ax / 0.048).powi(2);
            let lower_lip = gauss(y - lower_lip_center, 0.0095) * smoothstep(0.050, 0.022, ax);
            z += 0.0145 * lower_lip * front_mask;

            // Mentolabial fold (crease beneath lower lip)
            let mentolabial = gauss2(ax, 0.036, y - 0.178, 0.011);
            z -= 0.006 * mentolabial * front_mask;

            // 2g. Chin (mental protuberance) & jawline definition
            let chin = gauss2(ax, 0.036, y - 0.140, 0.024);
            z += 0.021 * chin * front_mask;
            py -= 0.006 * chin * front_mask;
        }

        // 2h. Mandibular jawline & gonial angle (side of jaw)
        let jaw_angle = gauss2(ax - 0.105, 0.032, y - 0.185, 0.030) * gauss(z - 0.025, 0.055);
        x += x.signum() * 0.012 * jaw_angle;

        // 2i. Sculpted Bilateral Ears (Auricles)
        let ear_side = smoothstep(0.70, 0.92, sin_t.abs());
        if ear_side > 0.01 && y > 0.245 && y < 0.390 {
            let ez = z + 0.014;
            let ey = y - 0.318;
            let ear_r = ((ez / 0.026).powi(2) + (ey / 0.046).powi(2)).sqrt();
            // Outer C-shaped helix rim (stronger toward the back of the ear)
            let helix_ring = gauss(ear_r - 0.82, 0.28) * smoothstep(0.025, -0.005, ez);
            // Inner concha bowl depression
            let concha = gauss(ear_r, 0.45);
            // Soft ear lobe at the bottom
            let lobe = gauss2(ez - 0.002, 0.016, ey + 0.036, 0.016);

            let ear_out = (0.017 * helix_ring + 0.010 * lobe - 0.007 * concha) * ear_side;
            x += x.signum() * ear_out;
            z -= 0.007 * helix_ring * ear_side;
        }

        // 2j. Occipital skull curve & subtle nuchal tuck at back of head
        if back_mask > 0.01 {
            let occiput = gauss(y - 0.335, 0.095) * gauss(ax, 0.11);
            z -= 0.012 * occiput * back_mask;
            let nuchal = gauss(y - 0.165, 0.038) * gauss(ax, 0.095);
            z += 0.010 * nuchal * back_mask;
        }
    }

    // --- 3. Neck, Clavicles, Trapezius & Shoulder Anatomy ---
    if y < 0.145 {
        // Sternocleidomastoid (SCM) muscle V-ridges running from behind ears to sternal notch
        let neck_band = smoothstep(0.14, 0.07, y) * smoothstep(-0.11, -0.05, y);
        if neck_band > 0.01 && front_mask > 0.01 {
            let scm_t = ((0.12 - y) / 0.21).clamp(0.0, 1.0);
            let scm_x = 0.088 * (1.0 - scm_t) + 0.022 * scm_t;
            let scm = gauss(ax - scm_x, 0.016) * neck_band * front_mask;
            z += 0.0035 * scm;

            // Subtle anterior throat / larynx curve
            let throat = gauss2(ax, 0.020, y - 0.015, 0.026) * front_mask;
            z += 0.005 * throat;
        }

        // Suprasternal (jugular) hollow between collarbones
        let sternal_notch = gauss2(ax, 0.026, y + 0.092, 0.022) * front_mask;
        z -= 0.012 * sternal_notch;

        // Sculpted clavicles (collarbones) curving outward to shoulders
        if y < -0.03 && y > -0.17 && front_mask > 0.05 {
            let clav_y = -0.104 + 0.024 * smoothstep(0.03, 0.26, ax);
            let clav_span = smoothstep(0.020, 0.055, ax) * smoothstep(0.31, 0.23, ax);
            let clavicle = gauss(y - clav_y, 0.014) * clav_span * front_mask;
            z += 0.013 * clavicle;
            py += 0.004 * clavicle;
        }

        // Upper pectoral fullness & subtle central sternum valley
        let chest_band = smoothstep(-0.10, -0.18, y) * smoothstep(PEDESTAL_TOP_Y, -0.29, y);
        if chest_band > 0.01 && front_mask > 0.05 {
            let pec = gauss(ax - 0.125, 0.075) * chest_band * front_mask;
            let sternum = gauss(ax, 0.028) * chest_band * front_mask;
            z += 0.015 * pec - 0.007 * sternum;
        }

        // Trapezius slope & deltoid shoulder rounding
        let deltoid = gauss2(ax - 0.315, 0.075, y + 0.175, 0.065) * sin_t.abs();
        x += x.signum() * 0.014 * deltoid;
        py += 0.006 * deltoid;

        // Upper spine groove at back of neck/torso
        if back_mask > 0.05 {
            let spine = gauss(ax, 0.026) * smoothstep(0.10, -0.02, y) * back_mask;
            z += 0.009 * spine;
        }
    }

    Vec3::new(x, py, z)
}

/// Computes smooth 4-bone skinning weights (`chest`, `neck`, `head`, `jaw`) for a bust vertex.
fn compute_bust_skin_weights(pos: Vec3) -> ([u32; 4], [f32; 4]) {
    // Primary vertical blend: chest (0) -> neck (1) -> head (2)
    let w_neck_up = smoothstep(-0.030, 0.080, pos.y);
    let w_head_up = smoothstep(0.055, 0.180, pos.y);

    let mut w_chest = 1.0 - w_neck_up;
    let mut w_neck = w_neck_up * (1.0 - w_head_up);
    let mut w_head = w_head_up;

    // Jaw influence (3): chin, lower lip, and lower anterior mandible
    let jaw_y = smoothstep(0.218, 0.198, pos.y) * smoothstep(0.095, 0.132, pos.y);
    let jaw_z = smoothstep(0.025, 0.105, pos.z);
    let jaw_x = smoothstep(0.112, 0.062, pos.x.abs());
    let w_jaw = (jaw_y * jaw_z * jaw_x).clamp(0.0, 0.92) * w_head;
    w_head -= w_jaw;

    // Normalize cleanly
    let sum = (w_chest + w_neck + w_head + w_jaw).max(1e-5);
    w_chest /= sum;
    w_neck /= sum;
    w_head /= sum;
    let w_jaw = w_jaw / sum;

    (
        [
            JOINT_CHEST as u32,
            JOINT_NECK as u32,
            JOINT_HEAD as u32,
            JOINT_JAW as u32,
        ],
        [w_chest, w_neck, w_head, w_jaw],
    )
}

/// Recomputes smooth area-weighted vertex normals and MikkTSpace-style orthonormal tangents
/// (`tangent.w = 1.0`) for any indexed triangle mesh, optionally stitching a vertical UV seam.
fn compute_normals_and_tangents(
    vertices: &mut [SkinnedVertex],
    indices: &[u32],
    grid_dims: Option<(usize, usize)>,
) {
    let n = vertices.len();
    let mut normals = vec![Vec3::ZERO; n];
    let mut tangents = vec![Vec3::ZERO; n];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let p0 = Vec3::from(vertices[i0].position);
        let p1 = Vec3::from(vertices[i1].position);
        let p2 = Vec3::from(vertices[i2].position);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let face_n = e1.cross(e2);

        normals[i0] += face_n;
        normals[i1] += face_n;
        normals[i2] += face_n;

        let uv0 = Vec2::from(vertices[i0].uv);
        let uv1 = Vec2::from(vertices[i1].uv);
        let uv2 = Vec2::from(vertices[i2].uv);
        let d1 = uv1 - uv0;
        let d2 = uv2 - uv0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if det.abs() > 1e-8 {
            let inv_det = 1.0 / det;
            let t = (e1 * d2.y - e2 * d1.y) * inv_det;
            tangents[i0] += t;
            tangents[i1] += t;
            tangents[i2] += t;
        }
    }

    // Stitch back-of-head vertical seam so lighting is seamless across u = 0 / u = 1
    if let Some((segments, rings)) = grid_dims {
        let stride = segments + 1;
        for r in 0..=rings {
            let left = r * stride;
            let right = r * stride + segments;
            let avg_n = normals[left] + normals[right];
            let avg_t = tangents[left] + tangents[right];
            normals[left] = avg_n;
            normals[right] = avg_n;
            tangents[left] = avg_t;
            tangents[right] = avg_t;
        }
        // Clean pole normals at top & bottom rings
        for s in 0..=segments {
            normals[s] = Vec3::Y;
            tangents[s] = Vec3::X;
            let bot = rings * stride + s;
            normals[bot] = -Vec3::Y;
            tangents[bot] = Vec3::X;
        }
    }

    for i in 0..n {
        let nrm = normals[i].normalize_or_zero();
        let nrm = if nrm.length_squared() < 1e-4 {
            Vec3::Y
        } else {
            nrm
        };
        // Gram-Schmidt orthonormalize tangent against normal
        let raw_t = tangents[i];
        let mut tan = (raw_t - nrm * nrm.dot(raw_t)).normalize_or_zero();
        if tan.length_squared() < 1e-4 {
            let up = if nrm.y.abs() < 0.95 { Vec3::Y } else { Vec3::Z };
            tan = up.cross(nrm).normalize_or_zero();
        }
        vertices[i].normal = nrm.to_array();
        vertices[i].tangent = [tan.x, tan.y, tan.z, 1.0];
    }
}

/// Builds the high-resolution sculpted 3D Human Head, Neck, and Shoulders bust mesh.
pub fn build_head_bust_mesh() -> HumanMeshData {
    const SEGMENTS: usize = 160;
    const RINGS: usize = 220;
    let stride = SEGMENTS + 1;

    let mut vertices = Vec::with_capacity((RINGS + 1) * stride);
    let mut indices = Vec::with_capacity(RINGS * SEGMENTS * 6);

    for r in 0..=RINGS {
        let v = r as f32 / RINGS as f32;
        let y = bust_ring_y(r, RINGS);
        let is_top = r == 0;
        let is_bottom = r == RINGS;

        for s in 0..=SEGMENTS {
            // Seam at back (-Z); u = 0.5 -> theta = 0 -> front center (+Z).
            // Columns are ~3x denser across the face, where lids, lips and nostrils need them.
            let x = 2.0 * s as f32 / SEGMENTS as f32 - 1.0;
            let theta = PI * (0.34 * x + 0.66 * x * x * x);
            let u = theta / (2.0 * PI) + 0.5;
            let pos = eval_bust_point(y, theta, is_top, is_bottom);
            let (joints, weights) = compute_bust_skin_weights(pos);

            // uv.y increases upward (+Y) so (T, B, N) is right-handed with tangent.w = 1.0
            vertices.push(SkinnedVertex {
                position: pos.to_array(),
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [u, 1.0 - v],
                joints,
                weights,
            });
        }
    }

    for r in 0..RINGS {
        for s in 0..SEGMENTS {
            let a = (r * stride + s) as u32;
            let b = ((r + 1) * stride + s) as u32;
            let c = ((r + 1) * stride + s + 1) as u32;
            let d = (r * stride + s + 1) as u32;

            // CCW outward-facing winding: (b - a) x (c - a) points outward
            if r == 0 {
                indices.extend_from_slice(&[a, b, c]);
            } else if r + 1 == RINGS {
                indices.extend_from_slice(&[a, b, d]);
            } else {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }

    compute_normals_and_tangents(&mut vertices, &indices, Some((SEGMENTS, RINGS)));
    // The skin shader reads |tangent.w| - 1 as a blood-flow tint.
    for v in &mut vertices {
        v.tangent[3] = 1.0 + skin_redness(Vec3::from(v.position));
    }

    HumanMeshData { vertices, indices }
}

/// Generates 5 matching-vertex-count FACS facial blendshapes directly from the head bust mesh:
/// `"smile"`, `"jaw_open"`, `"blink"`, `"brow_up"`, and `"brow_furrow"`.
pub fn build_facial_morph_targets(head_mesh: &HumanMeshData) -> Vec<MorphTarget> {
    let vert_count = head_mesh.vertices.len();

    let mut smile_pos = vec![Vec3::ZERO; vert_count];
    let mut smile_nrm = vec![Vec3::ZERO; vert_count];

    let mut jaw_pos = vec![Vec3::ZERO; vert_count];
    let mut jaw_nrm = vec![Vec3::ZERO; vert_count];

    let mut blink_pos = vec![Vec3::ZERO; vert_count];
    let mut blink_nrm = vec![Vec3::ZERO; vert_count];

    let mut brow_up_pos = vec![Vec3::ZERO; vert_count];
    let mut brow_up_nrm = vec![Vec3::ZERO; vert_count];

    let mut brow_furrow_pos = vec![Vec3::ZERO; vert_count];
    let mut brow_furrow_nrm = vec![Vec3::ZERO; vert_count];

    for (i, v) in head_mesh.vertices.iter().enumerate() {
        let p = Vec3::from(v.position);
        let ax = p.x.abs();
        let sx = if p.x >= 0.0 { 1.0 } else { -1.0 };
        let front = smoothstep(0.06, 0.14, p.z);
        if front <= 0.001 {
            continue;
        }

        // 1. "smile": lifts lip corners, stretches mouth slightly wider, raises cheeks (Duchenne)
        {
            let corner = gauss2(ax - 0.047, 0.028, p.y - 0.213, 0.026) * front;
            let lip_body = gauss2(ax, 0.044, p.y - 0.214, 0.018) * front;
            let cheek_lift = gauss2(ax - 0.076, 0.038, p.y - 0.278, 0.034) * front;
            let lower_eye_squint =
                gauss2(ax - LEFT_EYE_POS.x, 0.026, p.y - 0.323, 0.011) * front;

            let dx = sx * (0.011 * corner + 0.005 * cheek_lift);
            let dy = 0.016 * corner + 0.004 * lip_body + 0.011 * cheek_lift + 0.005 * lower_eye_squint;
            let dz = -0.008 * corner + 0.009 * cheek_lift + 0.003 * lower_eye_squint;

            smile_pos[i] = Vec3::new(dx, dy, dz);
            smile_nrm[i] = Vec3::new(0.0, 0.08 * cheek_lift, 0.06 * cheek_lift);
        }

        // 2. "jaw_open": opens lower jaw, lower lip, and chin smoothly downward
        {
            let lower_lip = gauss2(ax, 0.046, p.y - 0.200, 0.016) * front;
            let chin_region = smoothstep(0.214, 0.188, p.y)
                * smoothstep(0.095, 0.135, p.y)
                * smoothstep(0.105, 0.045, ax)
                * smoothstep(0.05, 0.13, p.z);
            let cheek_pull = gauss2(ax - 0.058, 0.026, p.y - 0.206, 0.028) * front;

            let dy = -0.026 * lower_lip - 0.024 * chin_region;
            let dz = -0.009 * lower_lip - 0.011 * chin_region;
            let dx = -sx * 0.005 * cheek_pull;

            jaw_pos[i] = Vec3::new(dx, dy, dz);
            jaw_nrm[i] = Vec3::new(0.0, -0.08 * lower_lip, 0.0);
        }

        // 3. "blink": smoothly brings upper eyelids down over the curved cornea
        {
            // Upper lid slides down over the eyeball shell until it meets the lower lid.
            const FOLD: f32 = 0.026;
            let ex = ax - LEFT_EYE_POS.x;
            let ey = p.y - LEFT_EYE_POS.y;
            let (lo, hi) = eyelid_opening(ex);
            if ex.abs() < LID_HALF_WIDTH + 0.004 && ey > lo && ey < hi + FOLD {
                let closed = lo + 0.0012;
                let (target, on_lid) = if ey < hi {
                    let f = (ey - lo) / (hi - lo).max(1e-4);
                    (lo + (closed - lo) * f, f)
                } else {
                    let f = (ey - hi) / FOLD;
                    (closed + (hi + FOLD - closed) * f, 1.0)
                };
                let shell = |y: f32| eyelid_shell_z(ex, y).unwrap_or(LEFT_EYE_POS.z);
                // Fade out where the shell has already merged into the brow.
                let hug = on_lid * smoothstep(1.0, 0.55, ((ey - hi) / FOLD).max(0.0));
                // Morphs move in straight lines; the extra push clears the cornea mid-blink.
                let dz = (shell(target) - shell(ey) + 0.0052) * hug;
                blink_pos[i] = Vec3::new(0.0, target - ey, dz);
                blink_nrm[i] = Vec3::new(0.0, -0.45, 0.10) * hug * (1.0 - (ey - hi).abs() / FOLD);
            }
        }

        // 4. "brow_up": raises brow ridge & lower forehead, gently widens upper eyelids
        {
            let brow = gauss(p.y - 0.390, 0.024) * smoothstep(0.115, 0.040, ax) * front;
            let forehead_follow = gauss(p.y - 0.425, 0.028) * smoothstep(0.115, 0.050, ax) * front;
            let eye_widen =
                gauss2(ax - LEFT_EYE_POS.x, 0.024, p.y - 0.356, 0.009) * front;

            let dy = 0.019 * brow + 0.008 * forehead_follow + 0.006 * eye_widen;
            let dz = 0.004 * brow;

            brow_up_pos[i] = Vec3::new(0.0, dy, dz);
            brow_up_nrm[i] = Vec3::new(0.0, 0.06 * brow, 0.0);
        }

        // 5. "brow_furrow": pulls inner brows inward and downward for focused expression
        {
            let inner_brow = gauss2(ax - 0.032, 0.038, p.y - 0.384, 0.020) * front;
            let outer_brow = gauss2(ax - 0.078, 0.026, p.y - 0.386, 0.018) * front;

            let dx = -sx * 0.011 * inner_brow;
            let dy = -0.014 * inner_brow - 0.006 * outer_brow;
            let dz = 0.007 * inner_brow;

            brow_furrow_pos[i] = Vec3::new(dx, dy, dz);
            brow_furrow_nrm[i] = Vec3::new(-sx * 0.08 * inner_brow, -0.08 * inner_brow, 0.04 * inner_brow);
        }
    }

    vec![
        MorphTarget {
            name: "smile".to_string(),
            position_deltas: smile_pos,
            normal_deltas: smile_nrm,
        },
        MorphTarget {
            name: "jaw_open".to_string(),
            position_deltas: jaw_pos,
            normal_deltas: jaw_nrm,
        },
        MorphTarget {
            name: "blink".to_string(),
            position_deltas: blink_pos,
            normal_deltas: blink_nrm,
        },
        MorphTarget {
            name: "brow_up".to_string(),
            position_deltas: brow_up_pos,
            normal_deltas: brow_up_nrm,
        },
        MorphTarget {
            name: "brow_furrow".to_string(),
            position_deltas: brow_furrow_pos,
            normal_deltas: brow_furrow_nrm,
        },
    ]
}

/// Builds a high-resolution human eyeball sphere with subtle corneal bulge and
/// front-projected iris/pupil UVs centered at `(0.5, 0.5)` so `eye_iris_tex` maps cleanly.
pub fn build_eye_mesh(is_left: bool) -> HumanMeshData {
    const SEGMENTS: usize = 32;
    const RINGS: usize = 24;
    let stride = SEGMENTS + 1;

    let center = if is_left { LEFT_EYE_POS } else { RIGHT_EYE_POS };
    let joint = if is_left {
        JOINT_LEFT_EYE as u32
    } else {
        JOINT_RIGHT_EYE as u32
    };

    let mut vertices = Vec::with_capacity((RINGS + 1) * stride);
    let mut indices = Vec::with_capacity(RINGS * SEGMENTS * 6);

    for r in 0..=RINGS {
        let v = r as f32 / RINGS as f32;
        let phi = v * PI; // 0 (+Y top) to PI (-Y bottom)
        let ny = phi.cos();
        let sin_phi = phi.sin();

        for s in 0..=SEGMENTS {
            let u = s as f32 / SEGMENTS as f32;
            let theta = (u - 0.5) * 2.0 * PI; // 0 -> +Z (front pupil)
            let nx = sin_phi * theta.sin();
            let nz = sin_phi * theta.cos();

            // Subtle anatomical corneal dome protrusion around the front iris/pupil
            let cornea_bulge = 0.0024 * smoothstep(0.82, 1.0, nz);
            let local_pos = Vec3::new(
                nx * EYE_RADIUS,
                ny * EYE_RADIUS,
                nz * EYE_RADIUS + cornea_bulge,
            );
            let world_pos = center + local_pos;

            let normal = Vec3::new(nx, ny, nz + cornea_bulge * 10.0).normalize_or_zero();
            let mut tangent = Vec3::new(theta.cos(), 0.0, -theta.sin());
            tangent = (tangent - normal * normal.dot(tangent)).normalize_or_zero();
            if tangent.length_squared() < 1e-4 {
                tangent = Vec3::X;
            }

            // Front-projected iris/pupil UV centered at (0.5, 0.5) calibrated to iris_r=0.285
            // and right-handed (T=+X, B=+Y) corneal parallax refraction in human_pbr.wgsl.
            let uv = if nz >= 0.0 {
                let u_proj = (0.5 + nx * 0.58).clamp(0.01, 0.99);
                let v_proj = (0.5 + ny * 0.58).clamp(0.01, 0.99);
                [u_proj, v_proj]
            } else {
                let dir2 = Vec2::new(nx, ny).normalize_or_zero();
                let u_proj = (0.5 + dir2.x * 0.49).clamp(0.01, 0.99);
                let v_proj = (0.5 + dir2.y * 0.49).clamp(0.01, 0.99);
                [u_proj, v_proj]
            };

            vertices.push(SkinnedVertex {
                position: world_pos.to_array(),
                normal: normal.to_array(),
                tangent: [tangent.x, tangent.y, tangent.z, 1.0],
                uv,
                joints: [joint, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    for r in 0..RINGS {
        for s in 0..SEGMENTS {
            let a = (r * stride + s) as u32;
            let b = ((r + 1) * stride + s) as u32;
            let c = ((r + 1) * stride + s + 1) as u32;
            let d = (r * stride + s + 1) as u32;
            // CCW outward winding
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    HumanMeshData { vertices, indices }
}

/// Builds a sleek museum bust pedestal + wide shadow-catcher studio plinth.
pub fn build_pedestal_mesh() -> HumanMeshData {
    const SEGMENTS: usize = 48;
    // Lathe profile: (radius, y) from top cap center down to wide studio floor disc
    let profile: &[(f32, f32)] = &[
        (0.0, PEDESTAL_TOP_Y + 0.004),
        (0.228, PEDESTAL_TOP_Y + 0.004),
        (0.246, PEDESTAL_TOP_Y - 0.016),
        (0.232, PEDESTAL_TOP_Y - 0.044),
        (0.184, PEDESTAL_TOP_Y - 0.072),
        (0.162, PEDESTAL_TOP_Y - 0.145),
        (0.172, PEDESTAL_TOP_Y - 0.265),
        (0.205, PEDESTAL_TOP_Y - 0.345),
        (0.280, PEDESTAL_TOP_Y - 0.375),
        (0.320, PEDESTAL_TOP_Y - 0.415),
        (0.365, PEDESTAL_TOP_Y - 0.425),
        (0.385, PEDESTAL_TOP_Y - 0.470),
        (1.850, PEDESTAL_TOP_Y - 0.472),
        (1.850, PEDESTAL_TOP_Y - 0.510),
        (0.0, PEDESTAL_TOP_Y - 0.510),
    ];

    let rings = profile.len() - 1;
    let stride = SEGMENTS + 1;
    let mut vertices = Vec::with_capacity(profile.len() * stride);
    let mut indices = Vec::with_capacity(rings * SEGMENTS * 6);

    for (r, &(radius, y)) in profile.iter().enumerate() {
        let v = r as f32 / rings as f32;
        for s in 0..=SEGMENTS {
            let u = s as f32 / SEGMENTS as f32;
            let theta = (u - 0.5) * 2.0 * PI;
            // Subtle architectural fluting on the pedestal waist
            let flute = if r >= 4 && r <= 7 {
                1.0 + 0.018 * (theta * 16.0).cos()
            } else {
                1.0
            };
            let rad = radius * flute;
            let pos = Vec3::new(rad * theta.sin(), y, -0.015 + rad * theta.cos());

            vertices.push(SkinnedVertex {
                position: pos.to_array(),
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv: [u * 2.0, 1.0 - v],
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    for r in 0..rings {
        for s in 0..SEGMENTS {
            let a = (r * stride + s) as u32;
            let b = ((r + 1) * stride + s) as u32;
            let c = ((r + 1) * stride + s + 1) as u32;
            let d = (r * stride + s + 1) as u32;
            if r == 0 {
                indices.extend_from_slice(&[a, b, c]);
            } else if r + 1 == rings {
                indices.extend_from_slice(&[a, b, d]);
            } else {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }

    compute_normals_and_tangents(&mut vertices, &indices, Some((SEGMENTS, rings)));

    HumanMeshData { vertices, indices }
}

/// Evaluates all active FACS morph target weights onto a base head mesh into `out_verts`,
/// preserving skinning weights, UVs, and orthonormal tangents.
pub fn apply_morph_targets_into(
    base_verts: &[SkinnedVertex],
    morph_targets: &[MorphTarget],
    weights: &[f32],
    out_verts: &mut Vec<SkinnedVertex>,
) {
    out_verts.clear();
    out_verts.extend_from_slice(base_verts);

    for (target, &w) in morph_targets.iter().zip(weights.iter()) {
        if w.abs() < 1e-4 {
            continue;
        }
        let count = out_verts
            .len()
            .min(target.position_deltas.len())
            .min(target.normal_deltas.len());
        for i in 0..count {
            let dp = target.position_deltas[i] * w;
            let dn = target.normal_deltas[i] * w;
            out_verts[i].position[0] += dp.x;
            out_verts[i].position[1] += dp.y;
            out_verts[i].position[2] += dp.z;

            let n = (Vec3::from(out_verts[i].normal) + dn).normalize_or_zero();
            if n.length_squared() > 1e-4 {
                out_verts[i].normal = n.to_array();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eyelids_clear_the_cornea_through_a_blink() {
        let head = build_head_bust_mesh();
        let morphs = build_facial_morph_targets(&head);
        let blink = morphs.iter().find(|m| m.name == "blink").unwrap();
        let (_, hi) = eyelid_opening(0.0);
        let mut checked = 0;
        for (v, d) in head.vertices.iter().zip(&blink.position_deltas) {
            let p = Vec3::from(v.position);
            let ey = p.y - LEFT_EYE_POS.y;
            // Lid skin just above the opening, over the pupil.
            if (p.x - LEFT_EYE_POS.x).abs() > 0.010 || ey < hi + 0.002 || ey > hi + 0.008 || p.z < 0.0 {
                continue;
            }
            for w in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let offset = p + *d * w - LEFT_EYE_POS;
                let r = offset.length();
                let cornea = 0.0024 * smoothstep(0.82, 1.0, offset.z / r);
                assert!(r > EYE_RADIUS + cornea, "lid inside cornea at {p}, weight {w}");
            }
            checked += 1;
        }
        assert!(checked > 10);
    }

    #[test]
    fn bust_assets_have_valid_geometry_and_weights() {
        let assets = HumanBustAssets::build();
        assert!(assets.head_bust.vertices.len() > 2000);
        assert_eq!(assets.morph_targets.len(), 5);
        for mt in &assets.morph_targets {
            assert_eq!(mt.position_deltas.len(), assets.head_bust.vertices.len());
            assert_eq!(mt.normal_deltas.len(), assets.head_bust.vertices.len());
        }
        for v in &assets.head_bust.vertices {
            let w_sum: f32 = v.weights.iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-3);
            let n_len = Vec3::from(v.normal).length();
            assert!((n_len - 1.0).abs() < 1e-2);
            assert!((1.0..=2.0).contains(&v.tangent[3]));
        }
        assert_eq!(assets.skeleton.joints.len(), 6);
        for mt in &assets.facial_hair_morphs {
            assert_eq!(mt.position_deltas.len(), assets.facial_hair.vertices.len());
        }
    }
}
