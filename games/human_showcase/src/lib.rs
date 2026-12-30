//! `human_showcase` — Interactive 3D Photorealistic Human Showcase for `abGameEngine`.
//!
//! Demonstrates real-time Pre-Integrated Subsurface Scattering (SSS) skin shading with micro-pore
//! detail, refractive parallax eyes, Kajiya-Kay anisotropic hair highlights, skeletal skinning,
//! FACS facial blendshapes with procedural blinking & eye micro-saccades, and XPBD dynamic hair.
//!
//! Controls:
//! - `1` / `2` / `3` : Switch lighting rigs (`Studio Portrait`, `Golden Hour`, `Cool Sci-Fi`)
//! - `Tab`           : Cycle lighting rigs
//! - `Space` / Tap   : Cycle facial expressions (`Neutral` -> `WarmSmile` -> `Surprised` -> `Focused` -> `SpeakAh`)
//! - `E`             : Toggle skin shader (`HumanSkin` Pre-Integrated SSS vs `StandardPbr` A/B comparison)
//! - `R`             : Reset camera, lighting rig, and facial expression
//! - Mouse/Touch Drag: Orbit camera smoothly around the bust
//! - Mouse Wheel     : Zoom from portrait view into macro eye & skin-pore close-up

pub mod bust_builder;

use ab_engine::animation::{
    compute_look_at_rotation, FacialExpression, FacialRig, MorphTarget, Pose, Skeleton,
};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{
    HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, ShaderMode, SkinnedVertex,
};

use bust_builder::{
    HumanBustAssets, HEAD_PIVOT_POS, JOINT_CHEST, JOINT_HEAD, JOINT_JAW, JOINT_LEFT_EYE,
    JOINT_NECK, JOINT_RIGHT_EYE, LEFT_EYE_POS, RIGHT_EYE_POS,
};

const DEFAULT_CAMERA_YAW: f32 = 0.24;
const DEFAULT_CAMERA_PITCH: f32 = 0.08;
const DEFAULT_CAMERA_DISTANCE: f32 = 1.48;
const CAMERA_TARGET_BASE: Vec3 = Vec3::new(0.0, 0.24, 0.02);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LightingPreset {
    StudioPortrait,
    GoldenHour,
    CoolScifi,
}

impl LightingPreset {
    fn to_rig(self) -> HumanLightRig {
        match self {
            LightingPreset::StudioPortrait => HumanLightRig::studio_portrait(),
            LightingPreset::GoldenHour => HumanLightRig::golden_hour(),
            LightingPreset::CoolScifi => HumanLightRig::cool_scifi(),
        }
    }

    fn next(self) -> Self {
        match self {
            LightingPreset::StudioPortrait => LightingPreset::GoldenHour,
            LightingPreset::GoldenHour => LightingPreset::CoolScifi,
            LightingPreset::CoolScifi => LightingPreset::StudioPortrait,
        }
    }

    fn label(self) -> &'static str {
        match self {
            LightingPreset::StudioPortrait => "Studio Portrait (3-Point Key/Fill/Rim)",
            LightingPreset::GoldenHour => "Golden Hour (Warm Sunset + Cool Sky Fill)",
            LightingPreset::CoolScifi => "Cool Sci-Fi (Cinematic Cyan/Magenta Rim)",
        }
    }
}

fn next_expression(expr: FacialExpression) -> FacialExpression {
    match expr {
        FacialExpression::Neutral => FacialExpression::WarmSmile,
        FacialExpression::WarmSmile => FacialExpression::Surprised,
        FacialExpression::Surprised => FacialExpression::Focused,
        FacialExpression::Focused => FacialExpression::SpeakAh,
        FacialExpression::SpeakAh => FacialExpression::Neutral,
    }
}

/// Metadata for a dynamic XPBD hair lock anchored to the head joint.
struct DynamicHairStrand {
    particle_indices: Vec<usize>,
    /// Root offset relative to the head joint pivot in bind pose.
    root_local_to_head: Vec3,
    /// Outward hint direction for ribbon orientation.
    side_sign: f32,
    base_width: f32,
    thickness: f32,
}

pub struct HumanShowcaseGame {
    // Registered GPU human mesh handles
    head_mesh_id: Option<usize>,
    left_eye_mesh_id: Option<usize>,
    right_eye_mesh_id: Option<usize>,
    hair_mesh_id: Option<usize>,
    dynamic_hair_mesh_id: Option<usize>,
    pedestal_mesh_id: Option<usize>,

    // CPU-side head mesh data for real-time FACS blendshape evaluation
    base_head_vertices: Vec<SkinnedVertex>,
    base_head_positions: Vec<Vec3>,
    base_head_normals: Vec<Vec3>,
    morphed_positions: Vec<Vec3>,
    morphed_normals: Vec<Vec3>,
    morphed_head_vertices: Vec<SkinnedVertex>,
    morph_targets: Vec<MorphTarget>,

    // Skeletal & facial animation state
    skeleton: Skeleton,
    pose: Pose,
    facial_rig: FacialRig,
    expression: FacialExpression,
    smoothed_head_rot: Quat,
    smoothed_neck_rot: Quat,
    smoothed_left_eye_rot: Quat,
    smoothed_right_eye_rot: Quat,

    // Dynamic XPBD side hair locks driven by studio breeze
    hair_pbd: PbdSystem,
    hair_strands: Vec<DynamicHairStrand>,
    dynamic_hair_vertices: Vec<SkinnedVertex>,

    // Interactive lighting, shader A/B toggle, and portrait orbit camera
    lighting: LightingPreset,
    use_sss_skin: bool,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_distance: f32,
    camera_target_offset: Vec3,
}

impl Default for HumanShowcaseGame {
    fn default() -> Self {
        Self {
            head_mesh_id: None,
            left_eye_mesh_id: None,
            right_eye_mesh_id: None,
            hair_mesh_id: None,
            dynamic_hair_mesh_id: None,
            pedestal_mesh_id: None,
            base_head_vertices: Vec::new(),
            base_head_positions: Vec::new(),
            base_head_normals: Vec::new(),
            morphed_positions: Vec::new(),
            morphed_normals: Vec::new(),
            morphed_head_vertices: Vec::new(),
            morph_targets: Vec::new(),
            skeleton: Skeleton::default(),
            pose: Pose::default(),
            facial_rig: FacialRig::new(Vec::new()),
            expression: FacialExpression::WarmSmile,
            smoothed_head_rot: Quat::IDENTITY,
            smoothed_neck_rot: Quat::IDENTITY,
            smoothed_left_eye_rot: Quat::IDENTITY,
            smoothed_right_eye_rot: Quat::IDENTITY,
            hair_pbd: PbdSystem::new(0.18),
            hair_strands: Vec::new(),
            dynamic_hair_vertices: Vec::new(),
            lighting: LightingPreset::StudioPortrait,
            use_sss_skin: true,
            camera_yaw: DEFAULT_CAMERA_YAW,
            camera_pitch: DEFAULT_CAMERA_PITCH,
            camera_distance: DEFAULT_CAMERA_DISTANCE,
            camera_target_offset: Vec3::ZERO,
        }
    }
}

impl HumanShowcaseGame {
    /// Initializes the XPBD physics simulation for flowing side hair locks and builds
    /// the initial volumetric ribbon mesh topology.
    fn setup_dynamic_hair(&mut self) -> HumanMeshData {
        self.hair_pbd = PbdSystem::new(0.16);
        self.hair_pbd.gravity = Vec3::new(0.0, -4.6, 0.0);
        self.hair_pbd.damping = 1.65;
        self.hair_pbd.substeps = 4;
        self.hair_pbd.constraint_iterations = 5;
        self.hair_pbd.enable_particle_collisions = false;

        // Smooth anatomical proxy colliders so flowing hair drapes cleanly around cheeks & shoulders
        self.hair_pbd.colliders.push(Collider::SolidSphere {
            center: Vec3::new(0.0, 0.31, -0.005),
            radius: 0.166,
            restitution: 0.02,
            friction: 0.30,
        });
        self.hair_pbd.colliders.push(Collider::SolidSphere {
            center: Vec3::new(0.0, 0.04, -0.015),
            radius: 0.112,
            restitution: 0.02,
            friction: 0.30,
        });
        self.hair_pbd.colliders.push(Collider::SolidSphere {
            center: Vec3::new(0.21, -0.17, -0.01),
            radius: 0.145,
            restitution: 0.02,
            friction: 0.30,
        });
        self.hair_pbd.colliders.push(Collider::SolidSphere {
            center: Vec3::new(-0.21, -0.17, -0.01),
            radius: 0.145,
            restitution: 0.02,
            friction: 0.30,
        });

        // Subtle studio air-current breeze to give flowing hair gentle living motion
        self.hair_pbd.force_fields.push(ForceField::Wind {
            direction: Vec3::new(0.82, 0.08, 0.32),
            strength: 0.90,
            turbulence: 1.45,
        });

        self.hair_strands.clear();
        let hair_color = [0.11, 0.08, 0.06, 1.0];

        // 6 flowing side-framing hair locks (3 left, 3 right) anchored near temples/parietals
        let strand_configs: [(f32, f32, f32, f32, f32); 6] = [
            // (side, z_anchor, y_anchor, length, width)
            (1.0, 0.068, 0.455, 0.35, 0.036),
            (1.0, 0.018, 0.465, 0.40, 0.040),
            (1.0, -0.040, 0.455, 0.42, 0.042),
            (-1.0, 0.068, 0.455, 0.35, 0.036),
            (-1.0, 0.018, 0.465, 0.40, 0.040),
            (-1.0, -0.040, 0.455, 0.42, 0.042),
        ];

        const SEGMENTS_PER_STRAND: usize = 6;
        for &(side, z_anchor, y_anchor, length, width) in &strand_configs {
            let root = Vec3::new(side * 0.168, y_anchor, z_anchor);
            let tip = Vec3::new(side * 0.188, y_anchor - length, z_anchor - 0.028);
            let indices = self.hair_pbd.spawn_rope(
                root,
                tip,
                SEGMENTS_PER_STRAND,
                0.014,
                0.00025,
                true,
                hair_color,
            );
            // Add subtle bending resistance between skip-1 neighbors so strands keep silky curvature
            for k in 0..(indices.len().saturating_sub(2)) {
                self.hair_pbd
                    .add_distance_constraint(indices[k], indices[k + 2], 0.004);
            }
            self.hair_strands.push(DynamicHairStrand {
                particle_indices: indices,
                root_local_to_head: root - HEAD_PIVOT_POS,
                side_sign: side,
                base_width: width,
                thickness: 0.014,
            });
        }

        // Build static topology indices and initial vertex buffer for all dynamic hair ribbons
        let mut indices = Vec::new();
        let mut base_vert = 0u32;
        for strand in &self.hair_strands {
            let steps = strand.particle_indices.len();
            for i in 0..(steps - 1) {
                let r0 = base_vert + (i * 4) as u32;
                let r1 = base_vert + ((i + 1) * 4) as u32;
                for k in 0..4u32 {
                    let k_next = (k + 1) % 4;
                    let a = r0 + k;
                    let b = r1 + k;
                    let c = r1 + k_next;
                    let d = r0 + k_next;
                    // CCW outward winding matching bust_builder::append_hair_ribbon
                    indices.extend_from_slice(&[a, c, b, a, d, c]);
                }
            }
            base_vert += (steps * 4) as u32;
        }

        self.rebuild_dynamic_hair_vertices();
        HumanMeshData {
            vertices: self.dynamic_hair_vertices.clone(),
            indices,
        }
    }

    /// Recomputes world-space volumetric ribbon vertices and strand-aligned Kajiya-Kay tangents
    /// from the live XPBD particle positions.
    fn rebuild_dynamic_hair_vertices(&mut self) {
        self.dynamic_hair_vertices.clear();

        for (si, strand) in self.hair_strands.iter().enumerate() {
            let steps = strand.particle_indices.len();
            let up_hint = Vec3::new(strand.side_sign, 0.12, 0.18).normalize_or_zero();
            let u_off = si as f32 * 0.19;

            for i in 0..steps {
                let t = i as f32 / (steps - 1) as f32;
                let p = self.hair_pbd.particles[strand.particle_indices[i]].position;
                let p_prev = if i > 0 {
                    self.hair_pbd.particles[strand.particle_indices[i - 1]].position
                } else {
                    p
                };
                let p_next = if i + 1 < steps {
                    self.hair_pbd.particles[strand.particle_indices[i + 1]].position
                } else {
                    p
                };

                let mut strand_dir = (p_next - p_prev).normalize_or_zero();
                if strand_dir.length_squared() < 1e-4 {
                    strand_dir = -Vec3::Y;
                }

                let mut side = strand_dir.cross(up_hint).normalize_or_zero();
                if side.length_squared() < 1e-4 {
                    side = strand_dir.cross(Vec3::Z).normalize_or_zero();
                }
                let outward = side.cross(strand_dir).normalize_or_zero();

                let taper = (1.0 - t * 0.88).max(0.10);
                let hw = strand.base_width * 0.5 * taper;
                let ht = strand.thickness * 0.5 * taper;

                let ring = [
                    (outward * ht, outward, 0.5),
                    (side * hw, side, 1.0),
                    (-outward * ht, -outward, 0.5),
                    (-side * hw, -side, 0.0),
                ];

                for (off, nrm, u_local) in ring {
                    let vp = p + off;
                    let n = nrm.normalize_or_zero();
                    // Align tangent across strand so bitangent `b = cross(n, t)` follows strand flow
                    let flow = (strand_dir - n * n.dot(strand_dir)).normalize_or_zero();
                    let tan = flow.cross(n).normalize_or_zero();
                    let tan = if tan.length_squared() < 1e-4 {
                        side
                    } else {
                        tan
                    };
                    self.dynamic_hair_vertices.push(SkinnedVertex {
                        position: vp.to_array(),
                        normal: n.to_array(),
                        tangent: [tan.x, tan.y, tan.z, 1.0],
                        uv: [(u_off + u_local * 0.25).fract(), t],
                        joints: [0, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }
    }

    fn apply_lighting(&mut self, ctx: &mut AppContext, preset: LightingPreset) {
        self.lighting = preset;
        ctx.set_human_light_rig(preset.to_rig());
        ab_engine::log::info!("HumanShowcase Lighting -> {}", preset.label());
    }

    fn set_expression(&mut self, expr: FacialExpression) {
        self.expression = expr;
        self.facial_rig.set_expression(expr);
        ab_engine::log::info!("HumanShowcase Expression -> {expr:?}");
    }

    fn reset_view_and_state(&mut self, ctx: &mut AppContext) {
        self.camera_yaw = DEFAULT_CAMERA_YAW;
        self.camera_pitch = DEFAULT_CAMERA_PITCH;
        self.camera_distance = DEFAULT_CAMERA_DISTANCE;
        self.camera_target_offset = Vec3::ZERO;
        self.use_sss_skin = true;
        self.apply_lighting(ctx, LightingPreset::StudioPortrait);
        self.set_expression(FacialExpression::Neutral);
        ab_engine::log::info!("HumanShowcase -> Reset camera, lighting & expression");
    }

    fn update_camera(&mut self, ctx: &mut AppContext, dt: f32) {
        let drag = ctx.input.primary_drag_delta();
        self.camera_yaw -= drag.x * 0.0065;
        self.camera_pitch = (self.camera_pitch + drag.y * 0.0065).clamp(-0.65, 0.95);

        let scroll = ctx.input.scroll_delta();
        if scroll.abs() > 0.0 {
            self.camera_distance = (self.camera_distance - scroll * 0.14).clamp(0.42, 3.2);
        }

        // Gentle WASD portrait framing offset (vertical lift & orbit nudge)
        let move_2d = ctx.input.movement_axis_2d();
        if move_2d.length_squared() > 0.0 {
            self.camera_yaw += move_2d.x * dt * 1.1;
            self.camera_target_offset.y =
                (self.camera_target_offset.y + move_2d.y * dt * 0.35).clamp(-0.22, 0.24);
        }

        ctx.camera.set_orbit(
            CAMERA_TARGET_BASE + self.camera_target_offset,
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );
    }

    /// Drives living procedural animation:
    /// - Breathing motion on chest & neck
    /// - Smooth head & eye look-at tracking the camera/pointer with micro-saccades
    /// - Jaw rotation synchronized with the live `jaw_open` FACS weight
    fn update_skeletal_pose(&mut self, ctx: &AppContext, dt: f32) {
        self.pose = self.skeleton.rest_pose();

        // 1. Subtle physiological breathing (4.0s cycle from FacialRig)
        let breath = self.facial_rig.breath_phase.sin();
        self.pose.local_transforms[JOINT_CHEST].position.y += breath * 0.0045;
        self.pose.local_transforms[JOINT_CHEST].rotation =
            Quat::from_rotation_x(-breath * 0.015);

        // 2. Compute look-at target near camera eye with subtle pointer parallax
        let (vw, vh) = ctx.viewport;
        let ptr = ctx.input.pointer_position();
        let norm_x = ((ptr.x / vw.max(1) as f32) * 2.0 - 1.0).clamp(-1.0, 1.0);
        let norm_y = (1.0 - (ptr.y / vh.max(1) as f32) * 2.0).clamp(-1.0, 1.0);

        let cam_dir_from_head = (ctx.camera.eye - HEAD_PIVOT_POS).normalize_or_zero();
        // When user orbits behind the bust, gently return gaze toward front rather than straining
        let front_facing = cam_dir_from_head.z.max(0.0);
        let desired_world_dir = Vec3::new(
            cam_dir_from_head.x * front_facing + norm_x * 0.14,
            cam_dir_from_head.y * front_facing + norm_y * 0.09,
            cam_dir_from_head.z.max(0.45),
        )
        .normalize_or_zero();

        // Distribute look-at physiologically across neck (35%) and head (65%)
        let target_neck_rot =
            compute_look_at_rotation(Vec3::Z, desired_world_dir, 0.20, 0.12)
                * Quat::from_rotation_x(breath * 0.010);
        let head_residual_dir = (target_neck_rot.inverse() * desired_world_dir).normalize_or_zero();
        let target_head_rot =
            compute_look_at_rotation(Vec3::Z, head_residual_dir, 0.36, 0.24);

        let head_alpha = 1.0 - (-dt * 5.0).exp();
        self.smoothed_neck_rot = self
            .smoothed_neck_rot
            .slerp(target_neck_rot, head_alpha)
            .normalize();
        self.smoothed_head_rot = self
            .smoothed_head_rot
            .slerp(target_head_rot, head_alpha)
            .normalize();

        self.pose.local_transforms[JOINT_NECK].rotation = self.smoothed_neck_rot;
        self.pose.local_transforms[JOINT_HEAD].rotation = self.smoothed_head_rot;

        // 3. Synchronize anatomical jaw rotation with the live FACS `jaw_open` weight
        let jaw_open = self.facial_rig.get_weight("jaw_open");
        self.pose.local_transforms[JOINT_JAW].rotation = Quat::from_rotation_x(jaw_open * 0.16);

        // 4. Independent eye look-at with micro-saccades (in head-local frame to avoid double-rotation)
        let head_world_rot = (self.pose.local_transforms[JOINT_CHEST].rotation
            * self.smoothed_neck_rot
            * self.smoothed_head_rot)
            .normalize();
        let saccade = self.facial_rig.eye_gaze_offset;
        let gaze_point = ctx.camera.eye
            + Vec3::new(
                norm_x * 0.18 + saccade.x * 0.9,
                norm_y * 0.12 + saccade.y * 0.9,
                0.0,
            );

        let left_world_dir = if gaze_point.z > LEFT_EYE_POS.z + 0.05 {
            (gaze_point - LEFT_EYE_POS).normalize_or_zero()
        } else {
            desired_world_dir
        };
        let right_world_dir = if gaze_point.z > RIGHT_EYE_POS.z + 0.05 {
            (gaze_point - RIGHT_EYE_POS).normalize_or_zero()
        } else {
            desired_world_dir
        };

        let left_local_dir = (head_world_rot.inverse() * left_world_dir).normalize_or_zero();
        let right_local_dir = (head_world_rot.inverse() * right_world_dir).normalize_or_zero();

        let target_left_eye = compute_look_at_rotation(Vec3::Z, left_local_dir, 0.42, 0.28);
        let target_right_eye = compute_look_at_rotation(Vec3::Z, right_local_dir, 0.42, 0.28);

        let eye_alpha = 1.0 - (-dt * 16.0).exp();
        self.smoothed_left_eye_rot = self
            .smoothed_left_eye_rot
            .slerp(target_left_eye, eye_alpha)
            .normalize();
        self.smoothed_right_eye_rot = self
            .smoothed_right_eye_rot
            .slerp(target_right_eye, eye_alpha)
            .normalize();

        self.pose.local_transforms[JOINT_LEFT_EYE].rotation = self.smoothed_left_eye_rot;
        self.pose.local_transforms[JOINT_RIGHT_EYE].rotation = self.smoothed_right_eye_rot;
    }

    /// Evaluates active FACS blendshapes onto the head bust vertices and uploads them to the GPU.
    fn update_morphed_head_mesh(&mut self, ctx: &mut AppContext) {
        FacialRig::apply_morphs(
            &self.base_head_positions,
            &self.base_head_normals,
            &self.morph_targets,
            &self.facial_rig.weights,
            &mut self.morphed_positions,
            &mut self.morphed_normals,
        );

        for i in 0..self.morphed_head_vertices.len() {
            let p = self.morphed_positions[i];
            let n = self.morphed_normals[i];
            let base_t = Vec3::new(
                self.base_head_vertices[i].tangent[0],
                self.base_head_vertices[i].tangent[1],
                self.base_head_vertices[i].tangent[2],
            );
            let ortho_t = (base_t - n * n.dot(base_t)).normalize_or_zero();
            let t = if ortho_t.length_squared() > 1e-4 {
                ortho_t
            } else {
                base_t
            };

            let v = &mut self.morphed_head_vertices[i];
            v.position = p.to_array();
            v.normal = n.to_array();
            v.tangent = [t.x, t.y, t.z, 1.0];
        }

        if let Some(head_id) = self.head_mesh_id {
            ctx.update_human_mesh_vertices(head_id, &self.morphed_head_vertices);
        }
    }
}

impl Game for HumanShowcaseGame {
    fn init(&mut self, ctx: &mut AppContext) {
        // Portrait-lens focal length (~36 deg vertical FOV) & close near plane for skin-pore macro zoom
        ctx.camera.fov_y_radians = 36.0_f32.to_radians();
        ctx.camera.near = 0.04;
        ctx.camera.far = 40.0;

        // Build all procedural 3D human bust meshes, FACS morph targets, and 6-joint skeleton
        let assets = HumanBustAssets::build();

        self.base_head_positions = assets
            .head_bust
            .vertices
            .iter()
            .map(|v| Vec3::from(v.position))
            .collect();
        self.base_head_normals = assets
            .head_bust
            .vertices
            .iter()
            .map(|v| Vec3::from(v.normal))
            .collect();
        self.morphed_positions = self.base_head_positions.clone();
        self.morphed_normals = self.base_head_normals.clone();
        self.base_head_vertices = assets.head_bust.vertices.clone();
        self.morphed_head_vertices = assets.head_bust.vertices.clone();

        let target_names = assets
            .morph_targets
            .iter()
            .map(|m| m.name.clone())
            .collect();
        self.morph_targets = assets.morph_targets;
        self.skeleton = assets.skeleton;
        self.pose = self.skeleton.rest_pose();
        self.facial_rig = FacialRig::new(target_names);
        self.facial_rig.set_expression(self.expression);

        // Register all meshes with the PBR Human renderer
        self.head_mesh_id = Some(ctx.register_human_mesh(&assets.head_bust));
        self.left_eye_mesh_id = Some(ctx.register_human_mesh(&assets.left_eye));
        self.right_eye_mesh_id = Some(ctx.register_human_mesh(&assets.right_eye));
        self.hair_mesh_id = Some(ctx.register_human_mesh(&assets.hair));
        self.pedestal_mesh_id = Some(ctx.register_human_mesh(&assets.pedestal));

        let dyn_hair_mesh = self.setup_dynamic_hair();
        self.dynamic_hair_mesh_id = Some(ctx.register_human_mesh(&dyn_hair_mesh));

        // Apply initial 3-point Studio Portrait lighting rig & camera framing
        self.apply_lighting(ctx, LightingPreset::StudioPortrait);
        ctx.camera.set_orbit(
            CAMERA_TARGET_BASE,
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );

        ab_engine::log::info!(
            "HumanShowcase Ready | 1/2/3: Lighting | Space/Tap: Expression | E: SSS vs PBR | R: Reset | Drag/Scroll: Orbit/Zoom"
        );
    }

    fn fixed_update(&mut self, _ctx: &mut AppContext, dt: f32) {
        // Keep XPBD hair roots anchored smoothly to the animated head joint transform
        if !self.skeleton.joints.is_empty() && !self.pose.local_transforms.is_empty() {
            let world_mats = self.skeleton.compute_world_matrices(&self.pose);
            if let Some(&head_world) = world_mats.get(JOINT_HEAD) {
                for strand in &self.hair_strands {
                    if let Some(&root_idx) = strand.particle_indices.first() {
                        let anchored = head_world.transform_point3(strand.root_local_to_head);
                        self.hair_pbd.particles[root_idx].position = anchored;
                        self.hair_pbd.particles[root_idx].prev_position = anchored;
                    }
                }
            }
        }
        self.hair_pbd.step(dt);
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        // --- Interactive Controls ---
        if ctx.input.is_key_just_pressed(KeyCode::Key1) {
            self.apply_lighting(ctx, LightingPreset::StudioPortrait);
        } else if ctx.input.is_key_just_pressed(KeyCode::Key2) {
            self.apply_lighting(ctx, LightingPreset::GoldenHour);
        } else if ctx.input.is_key_just_pressed(KeyCode::Key3) {
            self.apply_lighting(ctx, LightingPreset::CoolScifi);
        } else if ctx.input.is_key_just_pressed(KeyCode::Tab) {
            self.apply_lighting(ctx, self.lighting.next());
        }

        if ctx.input.primary_action_triggered() {
            let next = next_expression(self.expression);
            self.set_expression(next);
        }

        if ctx.input.is_key_just_pressed(KeyCode::E) {
            self.use_sss_skin = !self.use_sss_skin;
            ab_engine::log::info!(
                "HumanShowcase Skin Shader -> {}",
                if self.use_sss_skin {
                    "HumanSkin (Pre-Integrated SSS + Pore Micro-Detail)"
                } else {
                    "StandardPbr (A/B Comparison)"
                }
            );
        }

        if ctx.input.is_key_just_pressed(KeyCode::R) {
            self.reset_view_and_state(ctx);
        }

        self.update_camera(ctx, dt);

        // --- Procedural Facial Life, Morphs, Skeletal Skinning & Dynamic Hair ---
        self.facial_rig.update_procedural_life(dt);
        self.update_skeletal_pose(ctx, dt);
        self.update_morphed_head_mesh(ctx);

        self.rebuild_dynamic_hair_vertices();
        if let Some(dyn_hair_id) = self.dynamic_hair_mesh_id {
            ctx.update_human_mesh_vertices(dyn_hair_id, &self.dynamic_hair_vertices);
        }

        let skin_matrices = self.skeleton.compute_skin_matrices(&self.pose);

        // --- Submit Photorealistic Human PBR Draw Calls ---
        if let Some(head_id) = self.head_mesh_id {
            let mut skin_mat = HumanMaterial::skin();
            if !self.use_sss_skin {
                skin_mat.shader_mode = ShaderMode::StandardPbr;
            }
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: head_id,
                model: Mat4::IDENTITY,
                material: skin_mat,
                bone_matrices: skin_matrices.clone(),
            });
        }

        let eye_mat = HumanMaterial::eye();
        if let Some(left_eye_id) = self.left_eye_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: left_eye_id,
                model: Mat4::IDENTITY,
                material: eye_mat,
                bone_matrices: skin_matrices.clone(),
            });
        }
        if let Some(right_eye_id) = self.right_eye_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: right_eye_id,
                model: Mat4::IDENTITY,
                material: eye_mat,
                bone_matrices: skin_matrices.clone(),
            });
        }

        let hair_mat = HumanMaterial::hair();
        if let Some(hair_id) = self.hair_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: hair_id,
                model: Mat4::IDENTITY,
                material: hair_mat,
                bone_matrices: skin_matrices,
            });
        }

        if let Some(dyn_hair_id) = self.dynamic_hair_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: dyn_hair_id,
                model: Mat4::IDENTITY,
                material: hair_mat,
                bone_matrices: Vec::new(),
            });
        }

        if let Some(pedestal_id) = self.pedestal_mesh_id {
            let mut pedestal_mat = HumanMaterial::standard([0.13, 0.14, 0.17, 1.0]);
            pedestal_mat.roughness = 0.34;
            pedestal_mat.metallic = 0.16;
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: pedestal_id,
                model: Mat4::IDENTITY,
                material: pedestal_mat,
                bone_matrices: Vec::new(),
            });
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Photorealistic Human Showcase (1/2/3: Light | Space: Expression | E: SSS/PBR | R: Reset)"
            .to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.035, 0.04, 0.055, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), HumanShowcaseGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), HumanShowcaseGame::default());
}
