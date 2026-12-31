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
//! - `P`             : Cycle facial proportions (measured average -> golden ratio -> neoclassical canon)
//! - `R`             : Reset camera, lighting rig, and facial expression
//! - Mouse/Touch Drag: Orbit camera smoothly around the bust
//! - Mouse Wheel     : Zoom from portrait view into macro eye & skin-pore close-up

pub mod bust_builder;
pub mod hair_groom;

use ab_engine::animation::{
    compute_look_at_rotation, FacialExpression, FacialRig, MorphTarget, Pose, Skeleton,
};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{
    HumanDrawCall, HumanLightRig, HumanMaterial, ShaderMode, SkinnedVertex,
};

use hair_groom::{chain_rest_point, CHAIN_FREE_POINTS, HAIR_BONES, HAIR_CHAINS};

use bust_builder::{
    HumanBustAssets, HEAD_PIVOT_POS, JOINT_CHEST, JOINT_HEAD, JOINT_JAW, JOINT_LEFT_EYE,
    JOINT_NECK, JOINT_RIGHT_EYE, LEFT_EYE_POS, RIGHT_EYE_POS,
};

const DEFAULT_CAMERA_YAW: f32 = 0.24;
const DEFAULT_CAMERA_PITCH: f32 = 0.08;
const DEFAULT_CAMERA_DISTANCE: f32 = 1.22;
const CAMERA_TARGET_BASE: Vec3 = Vec3::new(0.0, 0.26, 0.02);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingPreset {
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

/// Linear hair fiber color (dark brown).
const HAIR_COLOR: [f32; 3] = [0.085, 0.038, 0.018];
/// Fraction of the way back to its styled shape a chain point moves each tick, root to tip.
const HAIR_SHAPE_STIFFNESS: [f32; CHAIN_FREE_POINTS] = [0.16, 0.09, 0.06, 0.045];

pub struct HumanShowcaseGame {
    // Registered GPU human mesh handles
    head_mesh_id: Option<usize>,
    left_eye_mesh_id: Option<usize>,
    right_eye_mesh_id: Option<usize>,
    hair_mesh_id: Option<usize>,
    scalp_mesh_id: Option<usize>,
    facial_hair_mesh_id: Option<usize>,
    pedestal_mesh_id: Option<usize>,

    // CPU-side head mesh data for real-time FACS blendshape evaluation
    base_head_vertices: Vec<SkinnedVertex>,
    base_head_positions: Vec<Vec3>,
    base_head_normals: Vec<Vec3>,
    morphed_positions: Vec<Vec3>,
    morphed_normals: Vec<Vec3>,
    morphed_head_vertices: Vec<SkinnedVertex>,
    morph_targets: Vec<MorphTarget>,
    /// Live weight of each `ProportionStandard::ALL` morph, easing toward `proportions`.
    /// These morphs follow the facial expression morphs in `morph_targets`.
    proportion_weights: [f32; ProportionStandard::ALL.len()],
    proportions: ProportionStandard,
    eye_offsets: [[Vec3; 2]; ProportionStandard::ALL.len()],
    base_facial_hair: Vec<SkinnedVertex>,
    morphed_facial_hair: Vec<SkinnedVertex>,
    facial_hair_morphs: Vec<MorphTarget>,

    // Skeletal & facial animation state
    skeleton: Skeleton,
    pose: Pose,
    facial_rig: FacialRig,
    expression: FacialExpression,
    smoothed_head_rot: Quat,
    smoothed_neck_rot: Quat,
    smoothed_left_eye_rot: Quat,
    smoothed_right_eye_rot: Quat,

    // XPBD chains that drive every hair strand through the bone palette.
    // Particles are laid out chain by chain, root first.
    hair_pbd: PbdSystem,
    /// Wind at the head, on top of the light studio breeze.
    wind: Wind,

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
            scalp_mesh_id: None,
            facial_hair_mesh_id: None,
            pedestal_mesh_id: None,
            base_head_vertices: Vec::new(),
            base_head_positions: Vec::new(),
            base_head_normals: Vec::new(),
            morphed_positions: Vec::new(),
            morphed_normals: Vec::new(),
            morphed_head_vertices: Vec::new(),
            morph_targets: Vec::new(),
            proportion_weights: [1.0, 0.0, 0.0],
            proportions: ProportionStandard::MeasuredAverage,
            eye_offsets: Default::default(),
            base_facial_hair: Vec::new(),
            morphed_facial_hair: Vec::new(),
            facial_hair_morphs: Vec::new(),
            skeleton: Skeleton::default(),
            pose: Pose::default(),
            facial_rig: FacialRig::new(Vec::new()),
            expression: FacialExpression::WarmSmile,
            smoothed_head_rot: Quat::IDENTITY,
            smoothed_neck_rot: Quat::IDENTITY,
            smoothed_left_eye_rot: Quat::IDENTITY,
            smoothed_right_eye_rot: Quat::IDENTITY,
            hair_pbd: PbdSystem::new(0.18),
            wind: Wind::new(0.0, [0.8, -0.6], 0.03, 3),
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
    /// Starts the showcase from a specific view instead of the default portrait framing.
    /// Used by the headless `capture` example.
    pub fn with_view(
        mut self,
        yaw: f32,
        pitch: f32,
        distance: f32,
        height_offset: f32,
        lighting: LightingPreset,
        expression: FacialExpression,
    ) -> Self {
        self.camera_yaw = yaw;
        self.camera_pitch = pitch;
        self.camera_distance = distance;
        self.camera_target_offset.y = height_offset;
        self.lighting = lighting;
        self.expression = expression;
        self
    }

    /// Builds the XPBD chains that carry the hair, in their styled rest shape.
    fn setup_hair_chains(&mut self) {
        self.hair_pbd = PbdSystem::new(0.16);
        self.hair_pbd.gravity = Vec3::new(0.0, -9.81, 0.0);
        self.hair_pbd.damping = 1.9;
        self.hair_pbd.substeps = 4;
        self.hair_pbd.constraint_iterations = 5;
        self.hair_pbd.enable_particle_collisions = false;

        // Light studio breeze for gentle living motion.
        self.hair_pbd.force_fields.push(ForceField::Wind {
            direction: Vec3::new(0.82, 0.08, 0.32),
            strength: 0.55,
            turbulence: 1.2,
        });

        for chain in 0..HAIR_CHAINS {
            let indices = self.hair_pbd.spawn_rope(
                chain_rest_point(chain, 0),
                chain_rest_point(chain, CHAIN_FREE_POINTS),
                CHAIN_FREE_POINTS,
                0.012,
                0.0001,
                true,
                [0.0; 4],
            );
            // A lock 1 cm wide and 12 g per meter; the chains are far heavier than hair, so they
            // are given as much more width.
            let heavier = 0.5 / (0.012 * self.hair_pbd.constraints.last().map_or(0.07, |c| c.rest_length));
            self.hair_pbd.catch_wind_with_rope(&indices, 0.01 * heavier);
            for pair in indices.windows(3) {
                self.hair_pbd
                    .add_distance_constraint(pair[0], pair[2], 0.004);
            }
        }
    }

    /// Head, neck and shoulder proxies, posed from the current skin matrices.
    fn update_hair_colliders(&mut self, skin: &[Mat4]) {
        let capsule = |joint: usize, a: Vec3, b: Vec3, radius: f32| Collider::Capsule {
            a: skin[joint].transform_point3(a),
            b: skin[joint].transform_point3(b),
            radius,
            restitution: 0.0,
            friction: 0.3,
        };
        self.hair_pbd.colliders = vec![
            capsule(
                JOINT_HEAD,
                Vec3::new(0.0, 0.40, -0.02),
                Vec3::new(0.0, 0.31, -0.02),
                0.150,
            ),
            capsule(
                JOINT_NECK,
                Vec3::new(0.0, 0.14, -0.02),
                Vec3::new(0.0, 0.02, -0.02),
                0.108,
            ),
            capsule(
                JOINT_CHEST,
                Vec3::new(-0.26, -0.125, -0.015),
                Vec3::new(0.26, -0.125, -0.015),
                0.105,
            ),
        ];
    }

    /// Advances the hair chains one fixed tick against the current head pose.
    fn step_hair(&mut self, dt: f32) {
        let skin = self.skeleton.compute_skin_matrices(&self.pose);
        let Some(&head) = skin.get(JOINT_HEAD) else {
            return;
        };
        self.update_hair_colliders(&skin);

        let points = CHAIN_FREE_POINTS + 1;
        for (i, p) in self.hair_pbd.particles.iter_mut().enumerate() {
            let (chain, k) = (i / points, i % points);
            let styled = head.transform_point3(chain_rest_point(chain, k));
            if k == 0 {
                p.position = styled;
                p.prev_position = styled;
            } else {
                p.position = p.position.lerp(styled, HAIR_SHAPE_STIFFNESS[k - 1]);
            }
        }
        self.wind.step(f64::from(dt), &[]);
        // The wind's speed is that at 10 m; the head feels all of it.
        let wind = &self.wind;
        self.hair_pbd.blow(|p| wind.at_point(p + Vec3::Y * 10.0));
        self.hair_pbd.step(dt);
    }

    /// Converts chain positions into the palette expected by `hair_groom::build_hair_strands`.
    fn hair_bone_matrices(&self, head: Mat4) -> Vec<Mat4> {
        let (_, head_rot, _) = head.to_scale_rotation_translation();
        let mut bones = Vec::with_capacity(HAIR_BONES);
        bones.push(head);
        let points = CHAIN_FREE_POINTS + 1;
        for (chain, particles) in self.hair_pbd.particles.chunks_exact(points).enumerate() {
            for k in 1..points {
                let rest = chain_rest_point(chain, k);
                let rest_dir = head_rot * (rest - chain_rest_point(chain, k - 1)).normalize();
                let dir = (particles[k].position - particles[k - 1].position)
                    .try_normalize()
                    .unwrap_or(rest_dir);
                let rotation = Quat::from_rotation_arc(rest_dir, dir) * head_rot;
                bones.push(
                    Mat4::from_rotation_translation(rotation, particles[k].position)
                        * Mat4::from_translation(-rest),
                );
            }
        }
        bones
    }

    /// Starts with the given facial proportions.
    /// Starts with wind of this speed, m/s, in the hair.
    pub fn with_wind(mut self, speed: f64) -> Self {
        self.wind.speed = speed;
        self
    }

    pub fn with_proportions(mut self, standard: ProportionStandard) -> Self {
        self.proportions = standard;
        self.proportion_weights = ProportionStandard::ALL.map(|s| f32::from(u8::from(s == standard)));
        self
    }

    fn cycle_proportions(&mut self) {
        let all = ProportionStandard::ALL;
        let current = all.iter().position(|s| *s == self.proportions).unwrap_or(0);
        self.proportions = all[(current + 1) % all.len()];
        let fitted = self.proportions.fit(&bust_builder::face_landmarks());
        ab_engine::log::info!("HumanShowcase Proportions -> {}", self.proportions.label());
        for ratio in self.proportions.measure(&fitted) {
            ab_engine::log::info!(
                "  {:<36} {:.3} (target {:.3}, {:+.1}%)",
                ratio.name,
                ratio.measured,
                ratio.target,
                ratio.deviation() * 100.0
            );
        }
    }

    /// Weights for `morph_targets`: facial expression first, then proportions.
    fn morph_weights(&self) -> Vec<f32> {
        let mut weights = self.facial_rig.weights.clone();
        weights.extend(self.proportion_weights);
        weights
    }

    fn apply_lighting(&mut self, ctx: &mut AppContext, preset: LightingPreset) {
        self.lighting = preset;
        let mut rig = preset.to_rig();
        // The bust is small: concentrate shadow map resolution on it.
        rig.shadow_focus = Vec3::new(0.0, 0.05, 0.0);
        rig.shadow_extent = 0.95;
        ctx.set_human_light_rig(rig);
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

        // Eyeballs follow the reshaped sockets.
        for (offsets, &weight) in self.eye_offsets.iter().zip(&self.proportion_weights) {
            self.pose.local_transforms[JOINT_LEFT_EYE].position += offsets[0] * weight;
            self.pose.local_transforms[JOINT_RIGHT_EYE].position += offsets[1] * weight;
        }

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
        let weights = self.morph_weights();
        FacialRig::apply_morphs(
            &self.base_head_positions,
            &self.base_head_normals,
            &self.morph_targets,
            &weights,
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
            v.tangent = [t.x, t.y, t.z, v.tangent[3]];
        }

        if let Some(head_id) = self.head_mesh_id {
            ctx.update_human_mesh_vertices(head_id, &self.morphed_head_vertices);
        }

        // Brows and lashes ride on the same shapes. Only positions change.
        self.morphed_facial_hair.clone_from(&self.base_facial_hair);
        for (target, &weight) in self.facial_hair_morphs.iter().zip(&weights) {
            if weight.abs() < 1e-4 {
                continue;
            }
            for (v, delta) in self
                .morphed_facial_hair
                .iter_mut()
                .zip(&target.position_deltas)
            {
                v.position = (Vec3::from(v.position) + *delta * weight).to_array();
            }
        }
        if let Some(id) = self.facial_hair_mesh_id {
            ctx.update_human_mesh_vertices(id, &self.morphed_facial_hair);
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
        self.morph_targets.extend(assets.proportion_morphs);
        self.eye_offsets = assets.eye_offsets;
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

        self.scalp_mesh_id = Some(ctx.register_human_mesh(&assets.scalp_cap));
        self.facial_hair_mesh_id = Some(ctx.register_human_mesh(&assets.facial_hair));
        self.base_facial_hair = assets.facial_hair.vertices;
        self.facial_hair_morphs = assets.facial_hair_morphs;
        self.setup_hair_chains();

        // Apply initial 3-point lighting rig & camera framing
        self.apply_lighting(ctx, self.lighting);
        ctx.camera.set_orbit(
            CAMERA_TARGET_BASE,
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );

        ab_engine::log::info!(
            "HumanShowcase Ready | 1/2/3: Lighting | Space/Tap: Expression | E: SSS vs PBR | P: Proportions | R: Reset | Drag/Scroll: Orbit/Zoom"
        );
    }

    fn fixed_update(&mut self, _ctx: &mut AppContext, dt: f32) {
        self.step_hair(dt);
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

        if ctx.input.is_key_just_pressed(KeyCode::W) {
            self.wind.speed = match self.wind.speed {
                s if s < 1.0 => 4.0,
                s if s < 5.0 => 9.0,
                _ => 0.0,
            };
            ab_engine::log::info!("HumanShowcase wind -> {} m/s", self.wind.speed);
        }

        if ctx.input.is_key_just_pressed(KeyCode::P) {
            self.cycle_proportions();
        }
        let ease = 1.0 - (-dt * 6.0).exp();
        for (weight, standard) in self.proportion_weights.iter_mut().zip(ProportionStandard::ALL) {
            let target = f32::from(u8::from(standard == self.proportions));
            *weight += (target - *weight) * ease;
        }

        if ctx.input.is_key_just_pressed(KeyCode::R) {
            self.reset_view_and_state(ctx);
        }

        self.update_camera(ctx, dt);

        // --- Procedural Facial Life, Morphs, Skeletal Skinning & Dynamic Hair ---
        self.facial_rig.update_procedural_life(dt);
        self.update_skeletal_pose(ctx, dt);
        self.update_morphed_head_mesh(ctx);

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

        if let Some(scalp_id) = self.scalp_mesh_id {
            let mut scalp_mat = HumanMaterial::standard([0.030, 0.017, 0.011, 1.0]);
            scalp_mat.roughness = 0.95;
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: scalp_id,
                model: Mat4::IDENTITY,
                material: scalp_mat,
                bone_matrices: skin_matrices.clone(),
            });
        }

        if let Some(id) = self.facial_hair_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: id,
                model: Mat4::IDENTITY,
                material: HumanMaterial::hair_strands(HAIR_COLOR.map(|c| c * 0.65)),
                bone_matrices: skin_matrices.clone(),
            });
        }

        // Drawn last among the head parts, so skin already in the depth buffer rejects hidden strands.
        if let Some(hair_id) = self.hair_mesh_id {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: hair_id,
                model: Mat4::IDENTITY,
                material: HumanMaterial::hair_strands(HAIR_COLOR),
                bone_matrices: self.hair_bone_matrices(skin_matrices[JOINT_HEAD]),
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
        title: "abGameEngine — Photorealistic Human Showcase (1/2/3: Light | Space: Expression | E: SSS/PBR | P: Proportions | R: Reset)"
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
