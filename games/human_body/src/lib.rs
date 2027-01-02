//! `human_body` — full-body skeleton demo for `abGameEngine`.
//!
//! A mannequin built from published body measurements, on the engine's 52-joint [`Humanoid`].
//!
//! - `Space`: walk -> range of motion (each joint sweeps its human limits) -> stand
//! - `B`    : body with bones -> body -> bones -> muscles
//! - `Tab`  : female / male proportions
//! - `1` `2` `3`: slim / average / heavy build
//! - `P`    : animated -> moved by its own muscles -> limp
//! - `E`    : push the chest (only with physics on)
//! - Drag / scroll: orbit and zoom, `R`: reset the view
//!
//! On desktop, pass a rigged `.glb` to view it with its own skeleton and animation instead:
//! `cargo run -p human_body --release -- path/to/character.glb`

pub mod body_mesh;

use ab_engine::animation::finger_joint;
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{
    HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex,
};

const TILE: f32 = 0.5;
const FLOOR_TILES: i32 = 14;
/// Impulse of one push, N s: a firm shove.
const PUSH: f32 = 45.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    Walk,
    RangeOfMotion,
    Stand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Body,
    BodyAndBones,
    Bones,
    Muscles,
}

/// What moves the mannequin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Physics {
    /// Joint angles straight from the animation.
    Animated,
    /// Muscles pull the bones toward the animation. Standing balances on its own; the other
    /// motions are carried by the hips.
    Muscles,
    /// Nothing holds the body up.
    Limp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Build {
    Slim,
    Average,
    Heavy,
}

impl Build {
    fn body(self, male: bool) -> Humanoid {
        let (profile, stature, average) = if male {
            (BodyProfile::Male, 1.78, 78.0)
        } else {
            (BodyProfile::Female, 1.65, 62.0)
        };
        let mass = match self {
            Self::Slim => 18.5 * stature * stature,
            Self::Average => average,
            Self::Heavy => 33.0 * stature * stature,
        };
        Humanoid::new(profile, stature, mass)
    }
}

/// A loaded character with playback state.
struct LoadedActor {
    character: Character,
    mesh_ids: Vec<usize>,
    player: AnimationPlayer,
    /// Scales the character to human height and stands it on the floor.
    placement: Mat4,
}

struct Mannequin {
    body: Humanoid,
    mesh_id: usize,
    doll: Ragdoll,
}

pub struct HumanBodyGame {
    /// Built the first time each is shown: `[slim, average, heavy]`, female then male.
    mannequins: [Option<Mannequin>; 6],
    actor: Option<LoadedActor>,
    bones_mesh_id: usize,
    muscles_mesh_id: usize,
    floor_ids: [usize; 2],
    male: bool,
    build: Build,
    physics: Physics,
    /// Set when the doll must take over from the current animation frame.
    handover: bool,
    /// Height the held body hangs above the floor.
    lift: f32,
    last_pose: Option<Pose>,
    /// Height the camera looks at.
    focus: f32,
    /// Frames left until a scripted push.
    push_in: Option<u32>,
    motion: Motion,
    view: View,
    walk: WalkCycle,
    time: f32,
    last_step_half: u32,
    ear: PhysicsEar,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Default for HumanBodyGame {
    fn default() -> Self {
        Self {
            mannequins: [const { None }; 6],
            actor: None,
            bones_mesh_id: 0,
            muscles_mesh_id: 0,
            floor_ids: [0; 2],
            male: false,
            build: Build::Average,
            physics: Physics::Animated,
            handover: true,
            lift: 0.0,
            last_pose: None,
            focus: 0.88,
            push_in: None,
            motion: Motion::Walk,
            view: View::BodyAndBones,
            walk: WalkCycle::default(),
            time: 0.0,
            last_step_half: 0,
            ear: PhysicsEar::new(),
            yaw: 0.75,
            pitch: 0.10,
            distance: 3.6,
        }
    }
}

/// Reads and converts a rigged glTF binary.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_character(path: &str) -> Result<Character, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let scene = ab_engine::assets::load_glb_bytes(&bytes).map_err(|e| format!("{e:?}"))?;
    Character::from_gltf(&scene)
}

impl HumanBodyGame {
    /// Shows `character` instead of the mannequin.
    pub fn with_character(mut self, character: Character) -> Self {
        let bounds = character.bounds(&character.skeleton.rest_pose());
        let size = (bounds.max.y - bounds.min.y).max(1e-3);
        let center = (bounds.min + bounds.max) * 0.5;
        let placement = Mat4::from_scale(Vec3::splat(1.70 / size))
            * Mat4::from_translation(-Vec3::new(center.x, bounds.min.y, center.z));
        self.actor = Some(LoadedActor {
            character,
            mesh_ids: Vec::new(),
            player: AnimationPlayer::new(),
            placement,
        });
        self
    }

    /// Starts in a specific state; used by the headless `capture` example.
    pub fn with_state(mut self, male: bool, motion: Motion, view: View, yaw: f32) -> Self {
        self.male = male;
        self.motion = motion;
        self.view = view;
        self.yaw = yaw;
        self
    }

    pub fn with_physics(mut self, physics: Physics, build: Build) -> Self {
        self.physics = physics;
        self.build = build;
        self
    }

    /// Schedules a push; used by the headless `capture` example.
    pub fn with_push_at(mut self, frame: u32) -> Self {
        self.push_in = Some(frame);
        self
    }

    fn slot(&self) -> usize {
        usize::from(self.male) * 3 + self.build as usize
    }

    /// Builds the selected mannequin if this is its first appearance.
    fn prepare_mannequin(&mut self, ctx: &mut AppContext) {
        let slot = self.slot();
        if self.actor.is_some() || self.mannequins[slot].is_some() {
            return;
        }
        let mut body = self.build.body(self.male);
        let mesh = body_mesh::build_body(&body);
        let doll = Ragdoll::new(&body);
        let modeled = body_mesh::modeling_pose(&body);
        body.bind_to(&modeled);
        let mesh_id = ctx.register_human_mesh(&mesh);
        let c = body.composition;
        ab_engine::log::info!(
            "{:?} {:.2} m, {:.0} kg | BMI {:.1} ({:?}) | fat {:.0}% | skeletal muscle {:.0} kg",
            c.profile,
            c.stature,
            c.mass,
            c.bmi(),
            c.class(),
            c.fat_fraction * 100.0,
            c.muscle_mass
        );
        self.mannequins[slot] = Some(Mannequin { body, mesh_id, doll });
    }

    /// Pushes the chest the way the camera looks. Impulse in N s.
    pub fn push(&mut self, impulse: f32) {
        let slot = self.slot();
        if let (Some(m), true) = (&mut self.mannequins[slot], self.physics != Physics::Animated) {
            let away = Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos());
            m.doll.push_bone(HumanBone::Chest, away * impulse);
        }
    }

    fn handle_input(&mut self, ctx: &AppContext) {
        let input = &ctx.input;
        for (key, build) in [
            (KeyCode::Key1, Build::Slim),
            (KeyCode::Key2, Build::Average),
            (KeyCode::Key3, Build::Heavy),
        ] {
            if input.is_key_just_pressed(key) {
                self.build = build;
                self.handover = true;
            }
        }
        if input.is_key_just_pressed(KeyCode::P) {
            self.physics = match self.physics {
                Physics::Animated => Physics::Muscles,
                Physics::Muscles => Physics::Limp,
                Physics::Limp => Physics::Animated,
            };
            // Going limp continues from wherever the muscles left the body.
            self.handover = self.physics != Physics::Limp;
            ab_engine::log::info!("HumanBody physics -> {:?}", self.physics);
        }
        if input.is_key_just_pressed(KeyCode::E) {
            self.push(PUSH);
        }
        if input.is_key_just_pressed(KeyCode::Space) {
            self.motion = match self.motion {
                Motion::Walk => Motion::RangeOfMotion,
                Motion::RangeOfMotion => Motion::Stand,
                Motion::Stand => Motion::Walk,
            };
            self.time = 0.0;
            self.handover |= self.physics == Physics::Muscles;
            ab_engine::log::info!("HumanBody motion -> {:?}", self.motion);
        }
        if input.is_key_just_pressed(KeyCode::B) {
            self.view = match self.view {
                View::BodyAndBones => View::Body,
                View::Body => View::Bones,
                View::Bones if self.actor.is_none() => View::Muscles,
                View::Bones | View::Muscles => View::BodyAndBones,
            };
        }
        if input.is_key_just_pressed(KeyCode::Tab) {
            self.male = !self.male;
            self.handover = true;
        }
        if input.is_key_just_pressed(KeyCode::R) {
            let fresh = Self::default();
            (self.yaw, self.pitch, self.distance) = (fresh.yaw, fresh.pitch, fresh.distance);
        }
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(-0.10, 1.2);
        self.distance = (self.distance - input.scroll_delta() * 0.25).clamp(0.6, 9.0);
    }

    /// World joint matrices for this frame.
    fn animate(&mut self, dt: f32) -> Vec<Mat4> {
        self.time += dt;
        if let Some(actor) = &mut self.actor {
            let skeleton = &actor.character.skeleton;
            let mut pose = skeleton.rest_pose();
            if let Some(clip) = actor.character.clips.first() {
                if self.motion != Motion::Stand {
                    actor.player.advance(dt, clip.duration);
                    pose = actor.player.sample_pose(clip, &pose);
                }
            }
            return skeleton
                .compute_world_matrices(&pose)
                .into_iter()
                .map(|m| actor.placement * m)
                .collect();
        }

        let slot = self.slot();
        let Some(Mannequin { body, doll, .. }) = &mut self.mannequins[slot] else {
            return Vec::new();
        };
        let body = &*body;
        let mut pose = match self.motion {
            Motion::Walk => self.walk.advance(body, dt),
            Motion::RangeOfMotion | Motion::Stand => {
                let mut pose = if self.motion == Motion::Stand {
                    relaxed_pose(body)
                } else {
                    range_of_motion_pose(body, self.time)
                };
                // Keep the feet, or whatever hangs lowest, on the floor.
                let world = body.skeleton.compute_world_matrices(&pose);
                let lowest = Side::BOTH
                    .iter()
                    .flat_map(|s| body.sole_points(&world, *s))
                    .map(|p| p.y)
                    .fold(f32::MAX, f32::min);
                pose.local_transforms[0].position +=
                    Vec3::new(self.walk.root.x, -lowest, self.walk.root.z);
                pose
            }
        };
        if self.physics == Physics::Animated {
            self.lift = 0.0;
        } else {
            // The movement test lifts the feet clear of the floor, so the legs can swing.
            let held = self.physics == Physics::Muscles && self.motion != Motion::Stand;
            let goal = if held && self.motion == Motion::RangeOfMotion { 0.45 } else { 0.0 };
            self.lift = if self.handover { goal } else { self.lift + (goal - self.lift) * (4.0 * dt).min(1.0) };
            pose.local_transforms[0].position.y += self.lift;
            if self.handover {
                match &self.last_pose {
                    Some(before) if self.motion == Motion::Walk => doll.set_motion(body, before, &pose, dt),
                    _ => doll.set_pose(body, &pose),
                }
            }
            doll.drive = match self.physics {
                Physics::Limp => Drive::Limp,
                _ if held => Drive::HeldHips,
                _ => Drive::Balance,
            };
            let target = pose;
            pose = doll.step(body, &target, dt);
            self.last_pose = Some(target);
        }
        self.handover = false;
        let world = body.skeleton.compute_world_matrices(&pose);
        if self.physics == Physics::Animated {
            self.last_pose = Some(pose);
            if self.view == View::Muscles {
                // Nothing drives the muscles here, but they still stretch and shorten.
                doll.muscles.track(body, &world);
                doll.muscles.settle();
            }
        }
        world
    }
}

fn relaxed_pose(body: &Humanoid) -> Pose {
    let mut pose = body.rest_pose();
    for side in Side::BOTH {
        let mut set = |joint: usize, f: f32, a: f32, t: f32| {
            body.set_angles(&mut pose, joint, JointAngles::degrees(f, a, t));
        };
        set(side.bone(HumanBone::LeftUpperArm), 2.0, 9.0, 0.0);
        set(side.bone(HumanBone::LeftForearm), 14.0, 0.0, 20.0);
        set(side.bone(HumanBone::LeftThigh), 0.0, 2.0, 0.0);
        for finger in 0..5 {
            for segment in 0..3 {
                let curl = if finger == 0 { 8.0 } else { 12.0 + 3.0 * finger as f32 };
                set(finger_joint(side, finger, segment), curl, 0.0, 0.0);
            }
        }
    }
    pose
}

/// Seconds spent on each movement of [`range_of_motion_pose`].
const SWEEP_SECONDS: f32 = 2.4;

/// Sweeps one movement at a time from rest to both ends of its range and back.
fn range_of_motion_pose(body: &Humanoid, time: f32) -> Pose {
    #[derive(Clone, Copy)]
    enum Axis {
        Flexion,
        Abduction,
        Twist,
    }
    use Axis::*;
    use HumanBone::*;
    const SWEEPS: [(&[HumanBone], Axis); 14] = [
        (&[Neck, Head], Flexion),
        (&[Neck, Head], Twist),
        (&[Spine, Chest, UpperChest], Flexion),
        (&[Spine, Chest, UpperChest], Abduction),
        (&[Spine, Chest, UpperChest], Twist),
        (&[LeftUpperArm], Flexion),
        (&[LeftUpperArm], Abduction),
        (&[LeftForearm], Flexion),
        (&[LeftForearm], Twist),
        (&[LeftHand], Flexion),
        (&[LeftThigh], Flexion),
        (&[LeftThigh], Abduction),
        (&[LeftShin], Flexion),
        (&[LeftFoot], Flexion),
    ];
    let step = time / SWEEP_SECONDS;
    let (bones, axis) = SWEEPS[step as usize % SWEEPS.len()];
    let wave = (step.fract() * std::f32::consts::TAU).sin();

    let mut pose = relaxed_pose(body);
    for &bone in bones {
        let is_limb = bone as usize >= LeftClavicle as usize;
        // Legs move one at a time, so the mannequin keeps something to stand on.
        let sides: &[Side] = if is_limb && (bone as usize) < LeftThigh as usize {
            &Side::BOTH
        } else {
            &[Side::Left]
        };
        for side in sides {
            let joint = side.bone(bone);
            let l = &body.limits[joint];
            let [min, max] = match axis {
                Flexion => l.flexion,
                Abduction => l.abduction,
                Twist => l.twist,
            };
            let angle = if wave < 0.0 { -wave * min } else { wave * max };
            let mut angles = JointAngles::default();
            match axis {
                Flexion => angles.flexion = angle,
                Abduction => angles.abduction = angle,
                Twist => angles.twist = angle,
            }
            body.set_angles(&mut pose, joint, angles);
        }
    }
    pose
}

/// Checkerboard squares of one color, centered on the origin.
fn floor_tiles(odd: i32) -> HumanMeshData {
    let mut mesh = HumanMeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    for i in -FLOOR_TILES..FLOOR_TILES {
        for j in -FLOOR_TILES..FLOOR_TILES {
            if (i + j).rem_euclid(2) != odd {
                continue;
            }
            let base = mesh.vertices.len() as u32;
            for (x, z) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
                mesh.vertices.push(SkinnedVertex {
                    position: [(i + x) as f32 * TILE, 0.0, (j + z) as f32 * TILE],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [x as f32, z as f32],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            mesh.indices
                .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    mesh
}

impl Game for HumanBodyGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.fov_y_radians = 32.0_f32.to_radians();
        ctx.camera.near = 0.05;
        ctx.camera.far = 40.0;

        self.floor_ids = [0, 1].map(|odd| ctx.register_human_mesh(&floor_tiles(odd)));

        let joints = if let Some(actor) = &mut self.actor {
            actor.mesh_ids = actor
                .character
                .parts
                .iter()
                .map(|part| ctx.register_human_mesh(&part.mesh))
                .collect();
            &actor.character.skeleton
        } else {
            self.prepare_mannequin(ctx);
            let slot = self.slot();
            let Some(m) = &self.mannequins[slot] else { return };
            self.muscles_mesh_id = ctx.register_human_mesh(&muscle_mesh(&m.doll.muscles));
            &m.body.skeleton
        };
        let world = joints.compute_world_matrices(&joints.rest_pose());
        self.bones_mesh_id = ctx.register_human_mesh(&skeleton_debug_mesh(joints, &world, 0.02));
        ab_engine::log::info!(
            "HumanBody ready | Space: motion | P: physics | E: push | B: bones/muscles | 1-3: build | Tab: female/male"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx);
        self.prepare_mannequin(ctx);
        if let Some(frames) = &mut self.push_in {
            if *frames == 0 {
                self.push_in = None;
                self.push(PUSH);
            } else {
                *frames -= 1;
            }
        }
        let world = self.animate(dt);
        if self.actor.is_none() && self.motion == Motion::Walk && self.physics != Physics::Limp {
            let half_steps = (self.walk.phase * 2.0).floor() as u32;
            if half_steps != self.last_step_half {
                self.last_step_half = half_steps;
                let slot = self.slot();
                let mass = self.mannequins[slot].as_ref().map_or(70.0, |m| m.body.composition.mass);
                let foot_pos = Vec3::new(
                    self.walk.root.x + if half_steps % 2 == 0 { -0.11 } else { 0.11 },
                    0.0,
                    self.walk.root.z,
                );
                ctx.audio.with_stage(|stage| {
                    stage.medium.ground_resistivity = ab_engine::audio::ground_resistivity::ROCK;
                    self.ear.emit_footstep(stage, foot_pos, mass, self.walk.cadence * 1.15);
                });
            }
        }
        let root = if self.actor.is_some() {
            Vec3::ZERO
        } else {
            // Follow the body when it falls.
            let hips = world.first().map_or(Vec3::ZERO, |m| m.w_axis.truncate());
            self.focus += (hips.y * 0.95 - self.focus) * (4.0 * dt).min(1.0);
            Vec3::new(hips.x, 0.0, hips.z)
        };
        let slot = self.slot();
        let mannequin = self.mannequins[slot].as_ref();

        ctx.camera.set_orbit(
            root + Vec3::Y * self.focus,
            self.distance,
            self.yaw,
            self.pitch,
        );
        let mut rig = HumanLightRig::studio_portrait();
        rig.shadow_focus = root + Vec3::Y * 0.9;
        rig.shadow_extent = 1.6;
        ctx.set_human_light_rig(rig);

        // The floor repeats every two tiles, so it can jump along with the walker unnoticed.
        let snap = (root / (2.0 * TILE)).floor() * (2.0 * TILE);
        for (id, shade) in self.floor_ids.into_iter().zip([0.10, 0.15]) {
            let mut material = HumanMaterial::standard([shade, shade * 1.05, shade * 1.15, 1.0]);
            material.roughness = 0.7;
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: id,
                model: Mat4::from_translation(Vec3::new(snap.x, 0.0, snap.z)),
                material,
                bone_matrices: Vec::new(),
            });
        }

        if matches!(self.view, View::Body | View::BodyAndBones) {
            if let Some(actor) = &self.actor {
                for (part, &mesh_id) in actor.character.parts.iter().zip(&actor.mesh_ids) {
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id,
                        model: Mat4::IDENTITY,
                        material: part.material,
                        bone_matrices: part.bone_matrices(&world),
                    });
                }
            } else if let Some(m) = mannequin {
                let mut material = HumanMaterial::standard([0.42, 0.44, 0.47, 1.0]);
                material.roughness = 0.5;
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: m.mesh_id,
                    model: Mat4::IDENTITY,
                    material,
                    bone_matrices: world
                        .iter()
                        .zip(&m.body.skeleton.joints)
                        .map(|(w, joint)| *w * joint.inverse_bind_matrix)
                        .collect(),
                });
            }
        }

        if self.view != View::Body {
            let skeleton = match &self.actor {
                Some(actor) => &actor.character.skeleton,
                None => match mannequin {
                    Some(m) => &m.body.skeleton,
                    None => return,
                },
            };
            let mut mesh = skeleton_debug_mesh(skeleton, &world, 0.018);
            if self.view == View::Muscles {
                for v in &mut mesh.vertices {
                    v.tangent = [0.52, 0.49, 0.40, 1.0];
                }
            }
            ctx.update_human_mesh_vertices(self.bones_mesh_id, &mesh.vertices);
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: self.bones_mesh_id,
                model: Mat4::IDENTITY,
                material: if self.view == View::Muscles {
                    HumanMaterial::debug_solid()
                } else {
                    HumanMaterial::debug_overlay()
                },
                bone_matrices: Vec::new(),
            });
        }
        if let (View::Muscles, Some(m)) = (self.view, mannequin) {
            let mesh = muscle_mesh(&m.doll.muscles);
            ctx.update_human_mesh_vertices(self.muscles_mesh_id, &mesh.vertices);
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: self.muscles_mesh_id,
                model: Mat4::IDENTITY,
                material: HumanMaterial::debug_solid(),
                bone_matrices: Vec::new(),
            });
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Human Body (Space: motion | P: physics | E: push | B: bones/muscles | 1-3: build | Tab: female/male)"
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
    run_app(app_config(), HumanBodyGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), HumanBodyGame::default());
}
