//! `metal_lab` — metal that bends, dents, breaks, heats and melts.
//!
//! - `1` `2` `3` `4` `5` or `Tab`: choose the scene
//!   1. five bars, one of each metal, each hit by the same steel roller
//!   2. a steel ball falling on a clamped sheet
//!   3. a pyramid of solid blocks and drums
//!   4. a torch, a press and an anvil
//!   5. a tube frame hitting a wall
//! - `Space`: act (drop, throw, press or launch again)
//! - `Q`    : next metal (scenes 2 to 5)
//! - `E`    : torch on or off (scene 4)
//! - `R`    : start the scene over
//! - Drag / scroll: orbit and zoom

use std::collections::HashMap;

use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::{ALLOY_STEEL, METALS, MILD_STEEL};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = ["five bars", "dented sheet", "pyramid", "forge", "crash"];
/// Thrown and dropped bodies kept at a time.
const MOST_SHOTS: usize = 10;
const MOST_SPARKS: usize = 160;
/// Hottest spot the torch keeps, K.
const TORCH_LIMIT: f64 = 1550.0;

struct Spark {
    position: Vec3,
    velocity: Vec3,
    life: f32,
}

pub struct MetalLabGame {
    scene: usize,
    metal: usize,
    world: MetalWorld,
    /// Mesh of each frame in the world.
    frame_meshes: Vec<usize>,
    /// Meshes by scene, frame and shape, since registered meshes cannot be freed.
    known_frames: HashMap<(usize, usize), usize>,
    known_shapes: HashMap<String, usize>,
    shots: Vec<usize>,
    torch: bool,
    /// Nodes the torch heats.
    torched: Vec<usize>,
    press: Option<usize>,
    /// Seconds into the press stroke.
    stroke: Option<f64>,
    sparks: Vec<Spark>,
    sparks_mesh: usize,
    floor_meshes: [usize; 2],
    frame: u32,
    script: Vec<u32>,
    seed: u32,
    yaw: f32,
    /// View asked for by the `capture` example.
    fixed_yaw: Option<f32>,
    pitch: f32,
    distance: f32,
    ear: PhysicsEar,
}

impl Default for MetalLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            metal: 0,
            world: MetalWorld::default(),
            frame_meshes: Vec::new(),
            known_frames: HashMap::new(),
            known_shapes: HashMap::new(),
            shots: Vec::new(),
            torch: true,
            torched: Vec::new(),
            press: None,
            stroke: None,
            sparks: Vec::new(),
            sparks_mesh: 0,
            floor_meshes: [0; 2],
            frame: 0,
            script: Vec::new(),
            seed: 1,
            yaw: 0.6,
            fixed_yaw: None,
            pitch: 0.32,
            distance: 4.6,
            ear: PhysicsEar::new(),
        }
    }
}

impl MetalLabGame {
    /// Starts in a scene with a metal, acting at the given frames; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, metal: usize, script: Vec<u32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.metal = metal.min(METALS.len() - 1);
        self.script = script;
        self
    }

    pub fn with_yaw(mut self, yaw: f32) -> Self {
        self.fixed_yaw = Some(yaw);
        self
    }

    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1 << 24) as f32
    }

    fn build(&mut self) {
        self.world = MetalWorld::default();
        self.ear = PhysicsEar::new();
        self.shots.clear();
        self.torched.clear();
        (self.press, self.stroke) = (None, None);
        self.sparks.clear();
        // Yaw, pitch and distance that show each scene best.
        (self.yaw, self.pitch, self.distance) =
            [(0.55, 0.26, 4.4), (0.6, 0.42, 3.8), (0.5, 0.22, 5.4), (0.25, 0.2, 3.6), (-0.5, 0.35, 4.6)][self.scene];
        let metal = METALS[self.metal];
        match self.scene {
            0 => self.build_bars(),
            1 => self.build_sheet(metal),
            2 => self.build_pyramid(metal),
            3 => self.build_forge(metal),
            _ => self.build_crash(metal),
        }
        ab_engine::log::info!(
            "Scene {}: {}{}",
            self.scene + 1,
            TITLES[self.scene],
            if self.scene == 0 { String::new() } else { format!(" ({})", metal.name) }
        );
    }

    fn block(&mut self, half: DVec3, metal: Metal, at: DVec3) -> usize {
        self.world.add_body(RigidBody::new(Shape::Cuboid { half }, metal, at, DQuat::IDENTITY))
    }

    fn fixed_block(&mut self, half: DVec3, at: DVec3) -> usize {
        let body = RigidBody::new(Shape::Cuboid { half }, ALLOY_STEEL, at, DQuat::IDENTITY).fixed();
        self.world.add_body(body)
    }

    fn build_bars(&mut self) {
        for (i, metal) in METALS.into_iter().enumerate() {
            let z = (i as f64 - 2.0) * 0.48;
            let mut frame = MetalFrame::new(metal);
            let section = Section::rectangle(0.05, 0.010);
            let nodes = frame.add_bar(DVec3::new(-0.55, 0.62, z), DVec3::new(0.55, 0.62, z), 22, section, DVec3::Y);
            // The ends are clamped between the posts' jaws.
            for n in [0, 1, 21, 22] {
                frame.clamp(nodes[n]);
            }
            self.world.add_frame(frame);
        }
        for i in 0..METALS.len() * 2 {
            let (x, z) = ([-0.55, 0.55][i % 2], (i as f64 / 2.0).floor() * 0.48 - 0.96);
            self.fixed_block(DVec3::new(0.05, 0.307, 0.06), DVec3::new(x, 0.307, z));
            self.fixed_block(DVec3::new(0.05, 0.02, 0.06), DVec3::new(x, 0.646, z));
        }
        self.drop_rollers();
    }

    fn drop_rollers(&mut self) {
        for i in 0..5 {
            let z = (i as f64 - 2.0) * 0.48;
            let shape = Shape::Capsule { half_length: 0.09, radius: 0.07 };
            let lying = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
            self.shoot(RigidBody::new(shape, MILD_STEEL, DVec3::new(0.0, 1.75, z), lying));
        }
    }

    fn build_sheet(&mut self, metal: Metal) {
        let n = 12;
        let mut frame = MetalFrame::new(metal);
        let corner = DVec3::new(-0.6, 0.5, -0.6);
        let nodes = frame.add_sheet(corner, (DVec3::Z * 1.2, DVec3::X * 1.2), (n, n), 0.0015);
        for j in 0..=n {
            for i in 0..=n {
                if i % n == 0 || j % n == 0 {
                    frame.clamp(nodes[i + j * (n + 1)]);
                }
            }
        }
        self.world.add_frame(frame);
        for s in [-1.0, 1.0] {
            self.fixed_block(DVec3::new(0.03, 0.25, 0.66), DVec3::new(s * 0.63, 0.25, 0.0));
            self.fixed_block(DVec3::new(0.60, 0.25, 0.03), DVec3::new(0.0, 0.25, s * 0.63));
        }
        self.drop_ball();
    }

    fn drop_ball(&mut self) {
        let (x, z) = if self.shots.is_empty() {
            (0.0, 0.0)
        } else {
            (f64::from(self.random()) * 0.6 - 0.3, f64::from(self.random()) * 0.6 - 0.3)
        };
        let ball = Shape::Sphere { radius: 0.15 };
        self.shoot(RigidBody::new(ball, ALLOY_STEEL, DVec3::new(x, 2.1, z), DQuat::IDENTITY));
    }

    fn build_pyramid(&mut self, metal: Metal) {
        let half = 0.13;
        for row in 0..6 {
            for i in 0..6 - row {
                let x = (i as f64 - (5 - row) as f64 / 2.0) * (2.0 * half + 0.004);
                self.block(DVec3::splat(half), metal, DVec3::new(x, half + row as f64 * 2.0 * half, 0.0));
            }
        }
        if let Some(drum) = ConvexHull::cylinder(0.12, 0.17, 16) {
            for (x, y) in [(-0.35, 0.17), (0.0, 0.17), (0.35, 0.17), (-0.17, 0.51), (0.18, 0.51)] {
                let at = DVec3::new(x, y, -0.7);
                self.world.add_body(RigidBody::new(Shape::Hull(drum.clone()), METALS[3], at, DQuat::IDENTITY));
            }
        }
    }

    fn throw_ball(&mut self) {
        let from = DVec3::new(f64::from(self.yaw.sin()) * 3.0, 0.9, f64::from(self.yaw.cos()) * 3.0);
        let ball = Shape::Sphere { radius: 0.12 };
        let mut body = RigidBody::new(ball, ALLOY_STEEL, from, DQuat::IDENTITY);
        body.velocity = (DVec3::new(0.0, 0.75, 0.0) - from).normalize() * 11.0;
        self.shoot(body);
    }

    fn build_forge(&mut self, metal: Metal) {
        let mut frame = MetalFrame::new(metal);
        // A torch heats a real bar in minutes; run heat faster than motion.
        frame.heat_speed = 40.0;
        let section = Section::rectangle(0.05, 0.022);
        let nodes = frame.add_bar(DVec3::new(-0.7, 0.533, 0.0), DVec3::new(0.7, 0.533, 0.0), 28, section, DVec3::Y);
        for &n in &nodes[..3] {
            frame.clamp(n);
        }
        self.torched = nodes[14..20].to_vec();
        self.world.add_frame(frame);
        // Vise and anvil, then the press waiting above the free end.
        self.fixed_block(DVec3::new(0.07, 0.26, 0.14), DVec3::new(-0.66, 0.26, 0.0));
        self.fixed_block(DVec3::new(0.07, 0.05, 0.14), DVec3::new(-0.66, 0.596, 0.0));
        self.fixed_block(DVec3::new(0.16, 0.26, 0.14), DVec3::new(-0.04, 0.26, 0.0));
        self.press = Some(self.fixed_block(DVec3::new(0.08, 0.10, 0.12), DVec3::new(0.52, 0.86, 0.0)));
    }

    fn build_crash(&mut self, metal: Metal) {
        let mut f = MetalFrame::new(metal);
        let tube = Section::tube(0.02, 0.0014);
        let (l, h, w) = (1.5, 0.42, 0.62);
        let mut corner = Vec::new();
        for z in [-w / 2.0, w / 2.0] {
            for y in [0.0, h] {
                for x in [0.0, 0.5 * l, l] {
                    corner.push(f.add_node(DVec3::new(x, y + 0.16, z)));
                }
            }
        }
        let c = |side: usize, top: usize, x: usize| corner[side * 6 + top * 3 + x];
        for side in 0..2 {
            for top in 0..2 {
                f.connect(c(side, top, 0), c(side, top, 1), 6, tube, DVec3::Y);
                // The front rails are kinked, so they fold up in a crash, like those of a car.
                let (a, b) = (f.nodes[c(side, top, 1)].position, f.nodes[c(side, top, 2)].position);
                let kink = f.add_node((a + b) / 2.0 + DVec3::new(0.0, 0.02, (side as f64 - 0.5) * 0.12));
                f.connect(c(side, top, 1), kink, 4, tube, DVec3::Y);
                f.connect(kink, c(side, top, 2), 4, tube, DVec3::Y);
            }
            for x in 0..3 {
                f.connect(c(side, 0, x), c(side, 1, x), 3, tube, DVec3::X);
            }
            f.connect(c(side, 0, 0), c(side, 1, 1), 6, tube, DVec3::Y);
        }
        for top in 0..2 {
            for x in 0..3 {
                f.connect(c(0, top, x), c(1, top, x), 4, tube, DVec3::Y);
            }
        }
        self.world.rigid.floor_friction = 0.15;
        for n in &mut f.nodes {
            n.velocity = DVec3::X * 15.0;
            n.position.x -= 2.6;
        }
        // Weight carried on the rear half: engine and load.
        for x in 0..2 {
            for side in 0..2 {
                f.nodes[c(side, 0, x)].mass += 40.0;
            }
        }
        self.world.add_frame(f);
        self.fixed_block(DVec3::new(0.15, 0.6, 1.0), DVec3::new(0.85, 0.6, 0.0));
    }

    fn shoot(&mut self, body: RigidBody) {
        if self.shots.len() < MOST_SHOTS {
            let id = self.world.add_body(body);
            self.shots.push(id);
        } else {
            // Reuse the oldest one.
            let id = self.shots.remove(0);
            self.world.rigid.bodies[id] = body;
            self.shots.push(id);
        }
    }

    fn act(&mut self) {
        match self.scene {
            0 => self.drop_rollers(),
            1 => self.drop_ball(),
            2 => self.throw_ball(),
            3 => self.stroke = Some(0.0),
            _ => self.build(),
        }
    }

    fn handle_input(&mut self, ctx: &AppContext) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        let mut chosen = keys.iter().position(|k| input.is_key_just_pressed(*k));
        if input.is_key_just_pressed(KeyCode::Tab) {
            chosen = Some((self.scene + 1) % SCENES);
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            self.metal = (self.metal + 1) % METALS.len();
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::R) {
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::E) {
            self.torch = !self.torch;
        }
        if input.is_key_just_pressed(KeyCode::Space) || self.script.contains(&self.frame) {
            self.act();
        }
        self.yaw = self.fixed_yaw.unwrap_or(self.yaw);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.02, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.25).clamp(1.2, 9.0);
    }

    fn simulate(&mut self, dt: f64) {
        if self.scene == 3 {
            let frame = &mut self.world.frames[0];
            for &n in &self.torched {
                let node = &mut frame.nodes[n];
                let limit = TORCH_LIMIT.min(0.93 * frame.metal.melting);
                node.heating = if self.torch && node.temperature < limit { 900.0 } else { 0.0 };
            }
            if let (Some(press), Some(t)) = (self.press, self.stroke) {
                // Down for half a second, hold, and back up.
                let speed = match t {
                    t if t < 0.6 => -0.75,
                    t if t < 0.8 => 0.0,
                    t if t < 1.7 => 0.5,
                    _ => 0.0,
                };
                self.world.rigid.bodies[press].velocity = DVec3::Y * speed;
                self.stroke = (t < 1.7).then_some(t + dt);
            }
        }
        self.world.step(dt);

        let mut bursts: Vec<(Vec3, usize)> = Vec::new();
        for hit in self.world.rigid.take_impacts() {
            if hit.speed > 3.0 {
                bursts.push((hit.position.as_vec3(), 5));
            }
        }
        for frame in &mut self.world.frames {
            bursts.extend(frame.take_breaks().iter().map(|b| (b.position.as_vec3(), 8)));
        }
        for (position, count) in bursts {
            for _ in 0..count {
                if self.sparks.len() >= MOST_SPARKS {
                    break;
                }
                let velocity = Vec3::new(self.random() - 0.5, self.random() * 0.9, self.random() - 0.5) * 5.0;
                let life = 0.3 + 0.4 * self.random();
                self.sparks.push(Spark { position, velocity, life });
            }
        }
        for s in &mut self.sparks {
            s.velocity.y -= 9.81 * dt as f32;
            s.position += s.velocity * dt as f32;
            s.life -= dt as f32;
        }
        self.sparks.retain(|s| s.life > 0.0 && s.position.y > 0.0);
    }

    /// Short bright streaks along each spark's path; unused ones collapse to a point.
    fn sparks_mesh(&self) -> HumanMeshData {
        let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
        for i in 0..MOST_SPARKS {
            let (p, tail, w) = self.sparks.get(i).map_or((Vec3::ZERO, Vec3::ZERO, 0.0), |s| {
                (s.position, s.position - s.velocity * 0.02, 0.003)
            });
            let along = (p - tail).normalize_or(Vec3::Y);
            let (u, v) = along.any_orthonormal_pair();
            let base = mesh.vertices.len() as u32;
            for corner in [p, tail + u * w, tail - u * w * 0.5 + v * w, tail - u * w * 0.5 - v * w] {
                mesh.vertices.push(SkinnedVertex {
                    position: corner.to_array(),
                    normal: [0.0, 1.0, 0.0],
                    tangent: [4.0, 2.2, 0.7, 1.0],
                    uv: [0.0; 2],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            mesh.indices.extend([0, 2, 1, 0, 3, 2, 0, 1, 3, 1, 2, 3].map(|k| base + k));
        }
        mesh
    }

    /// Registers meshes the first time each frame and shape appears.
    fn prepare_meshes(&mut self, ctx: &mut AppContext) {
        self.frame_meshes.clear();
        for (i, frame) in self.world.frames.iter().enumerate() {
            let mesh = metal_mesh(frame);
            let id = *self
                .known_frames
                .entry((self.scene, i))
                .or_insert_with(|| ctx.register_human_mesh(&mesh));
            ctx.update_human_mesh_vertices(id, &mesh.vertices);
            self.frame_meshes.push(id);
        }
        for body in &self.world.rigid.bodies {
            self.known_shapes
                .entry(format!("{:?}", body.shape))
                .or_insert_with(|| ctx.register_human_mesh(&shape_mesh(&body.shape)));
        }
    }
}

/// Checkerboard squares of one color.
fn floor_tiles(odd: i32) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    for i in -16..16 {
        for j in -16..16_i32 {
            if (i + j).rem_euclid(2) != odd {
                continue;
            }
            let base = mesh.vertices.len() as u32;
            for (x, z) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
                mesh.vertices.push(SkinnedVertex {
                    position: [(i + x) as f32 * 0.5, 0.0, (j + z) as f32 * 0.5],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            mesh.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    mesh
}

impl Game for MetalLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.fov_y_radians = 32.0_f32.to_radians();
        ctx.camera.near = 0.05;
        ctx.camera.far = 40.0;
        self.floor_meshes = [0, 1].map(|odd| ctx.register_human_mesh(&floor_tiles(odd)));
        self.sparks_mesh = ctx.register_human_mesh(&self.sparks_mesh());
        self.build();
        ab_engine::log::info!(
            "MetalLab ready | 1-5/Tab: scene | Space: act | Q: metal | E: torch | R: restart | Drag/Scroll: view"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx);
        self.frame += 1;
        self.simulate(f64::from(dt));
        let forge_torch = (self.scene == 3 && self.torch).then_some(Vec3::new(0.0, 0.42, 0.0));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
            if let Some(at) = forge_torch {
                stage.set_emitter(
                    EmitterId(901),
                    at,
                    Vec3::ZERO,
                    0.04,
                    ContinuousKind::Fire {
                        heat_power_w: 18_000.0,
                        pyrolysis_crackle: 0.0,
                        steam_kg_s: 0.0004,
                        whirl_spin: 0.8,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(901));
            }
        });
        self.prepare_meshes(ctx);

        let focus = Vec3::new(0.0, 0.5, 0.0);
        ctx.camera.set_orbit(focus, self.distance, self.yaw, self.pitch);
        let mut rig = HumanLightRig::studio_portrait();
        // Bare metal mirrors the lamps, so they are dimmed.
        rig.key_intensity *= 0.55;
        rig.rim_intensity *= 0.6;
        rig.shadow_focus = focus;
        rig.shadow_extent = 2.0;
        ctx.set_human_light_rig(rig);

        let mut draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| {
            ctx.submit_human_draw(HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() });
        };
        for (id, shade) in self.floor_meshes.into_iter().zip([0.09, 0.13]) {
            let mut material = HumanMaterial::standard([shade, shade * 1.03, shade * 1.1, 1.0]);
            material.roughness = 0.75;
            draw(id, Mat4::IDENTITY, material);
        }
        for body in &self.world.rigid.bodies {
            let Some(&id) = self.known_shapes.get(&format!("{:?}", body.shape)) else { continue };
            let model = Mat4::from_rotation_translation(body.rotation.as_quat(), body.position.as_vec3());
            // Fixtures are painted, so the metal under test stands out.
            let material = if body.is_fixed() {
                HumanMaterial::standard([0.05, 0.09, 0.15, 1.0])
            } else {
                HumanMaterial::metal(body.metal.color.map(|c| c * 0.55), 0.34)
            };
            draw(id, model, material);
        }
        for (frame, &id) in self.world.frames.iter().zip(&self.frame_meshes) {
            draw(id, Mat4::IDENTITY, HumanMaterial::metal(frame.metal.color.map(|c| c * 0.55), 0.42));
        }
        if !self.sparks.is_empty() {
            draw(self.sparks_mesh, Mat4::IDENTITY, HumanMaterial::debug_solid());
        }
        if !self.sparks.is_empty() {
            let mesh = self.sparks_mesh();
            ctx.update_human_mesh_vertices(self.sparks_mesh, &mesh.vertices);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Metal Lab (1-5: scene | Space: act | Q: metal | E: torch | R: restart)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.035, 0.04, 0.055, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), MetalLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), MetalLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn started(scene: usize, metal: usize) -> MetalLabGame {
        let mut game = MetalLabGame { scene, metal, ..Default::default() };
        game.build();
        game
    }

    fn broken(frame: &MetalFrame) -> usize {
        frame.elements.iter().filter(|e| e.broken).count()
    }

    #[test]
    fn the_same_blow_leaves_its_mark_by_metal() {
        let mut game = started(0, 0);
        for _ in 0..90 {
            game.simulate(1.0 / 60.0);
        }
        let sag: Vec<f64> = game.world.frames.iter().map(|f| 0.62 - f.bounds().0.y).collect();
        let [mild, tough, aluminum, copper, iron] = &game.world.frames[..] else { panic!() };
        assert_eq!([mild, tough, aluminum, copper].map(broken), [0; 4]);
        assert!(broken(iron) > 0);
        assert!(sag[1] < 0.005 && sag[0] > 0.01 && sag[3] > sag[0], "{sag:?}");
    }

    #[test]
    fn crashes_only_ever_lose_energy() {
        for metal in 0..METALS.len() {
            let mut game = started(4, metal);
            let mut last = game.world.frames[0].energy();
            let first = last;
            for _ in 0..120 {
                game.simulate(1.0 / 60.0);
                let now = game.world.frames[0].energy();
                // Contacts give back a little of what they squeezed, which `energy` leaves out.
                assert!(now < last + 0.01 * first, "{}: {last} J to {now} J", METALS[metal].name);
                last = now;
            }
            // The wall is not passed, and the front gives way.
            let f = &game.world.frames[0];
            assert!(last < 0.1 * first, "{last} of {first}");
            assert!(f.elements.iter().any(|e| e.broken || e.wear.strain > 0.05));
        }
    }

    #[test]
    fn hot_metal_bends_under_the_press_where_cold_metal_resists() {
        let droop = |torch: bool| {
            let mut game = started(3, 0);
            game.torch = torch;
            for i in 0..520 {
                if i == 400 {
                    game.act();
                }
                game.simulate(1.0 / 60.0);
            }
            let f = &game.world.frames[0];
            let hot = f.nodes.iter().map(|n| n.temperature).fold(0.0, f64::max);
            // Permanent strain where the bar passes the anvil's edge.
            (hot, f.elements[15..20].iter().map(|e| e.wear.strain).fold(0.0, f64::max))
        };
        let ((warm, hot_strain), (room, _)) = (droop(true), droop(false));
        assert!(warm > 1100.0 && room < 400.0 && hot_strain > 0.05);
    }
}
