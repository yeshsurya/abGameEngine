//! `water_lab` — water that splashes, carries and floats things.
//!
//! - `1` `2` `3` `4` or `Tab`: choose the scene
//!   1. a dam breaks onto a stack of crates
//!   2. a pool where wood, ice and hollow steel float and solid steel sinks
//!   3. a hose filling a tank
//!   4. open sea with a boat, crates and barrels
//! - `Space`: act (break the dam, drop something, hose on or off)
//! - `W` `S`: more or less wind (scene 4)
//! - `R`    : start the scene over
//! - Drag / scroll: orbit and zoom

use std::collections::HashMap;

use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::physics::roughness;
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};

const SCENES: usize = 4;
const TITLES: [&str; SCENES] = ["breaking dam", "pool", "hose", "open sea"];
/// What the sea throws back of the light on it.
const SEA: Vec3 = Vec3::new(0.02, 0.05, 0.07);
/// Things dropped in at a time.
const MOST_DROPPED: usize = 8;
/// Seconds that pass in the sky for each second of play.
const SKY_SPEED: f64 = 20.0;

/// Typical densities, kg/m^3. Hollow things count their air.
const PINE: f64 = 500.0;
const ICE: f64 = 917.0;
const DRUM: f64 = 260.0;
const BOAT: f64 = 330.0;

#[derive(Clone, Copy)]
struct Look {
    color: [f32; 3],
    roughness: f32,
    metal: bool,
    hidden: bool,
}

const fn paint(color: [f32; 3], roughness: f32) -> Look {
    Look { color, roughness, metal: false, hidden: false }
}

const WOOD: Look = paint([0.42, 0.23, 0.10], 0.7);
const FROST: Look = paint([0.72, 0.84, 0.92], 0.15);
const ORANGE: Look = paint([0.80, 0.20, 0.03], 0.4);
const STONE: Look = paint([0.20, 0.21, 0.23], 0.8);
const STEEL: Look = Look { color: [0.45, 0.45, 0.47], roughness: 0.3, metal: true, hidden: false };
const GLASS: Look = Look { hidden: true, ..STONE };

pub struct WaterLabGame {
    scene: usize,
    world: PhysicsWorld,
    looks: Vec<Look>,
    dropped: Vec<usize>,
    kind: usize,
    hose: bool,
    wind: f64,
    /// Meshes by shape, since registered meshes cannot be freed.
    known_shapes: HashMap<String, usize>,
    water_mesh: usize,
    sea_mesh: usize,
    floor_meshes: [usize; 2],
    sky: Option<LiveSky>,
    /// The `capture` example waits for the sky.
    recording: bool,
    frame: u32,
    time: f32,
    script: Vec<u32>,
    seed: u32,
    yaw: f32,
    /// View asked for by the `capture` example.
    fixed_yaw: Option<f32>,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for WaterLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            looks: Vec::new(),
            dropped: Vec::new(),
            kind: 0,
            hose: true,
            wind: 9.0,
            known_shapes: HashMap::new(),
            water_mesh: 0,
            sea_mesh: 0,
            floor_meshes: [0; 2],
            sky: None,
            recording: false,
            frame: 0,
            time: 0.0,
            script: Vec::new(),
            seed: 1,
            yaw: 0.0,
            fixed_yaw: None,
            pitch: 0.3,
            distance: 5.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

impl WaterLabGame {
    /// Starts in a scene, acting at the given frames; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, script: Vec<u32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.script = script;
        self.recording = true;
        self
    }

    pub fn with_yaw(mut self, yaw: f32) -> Self {
        self.fixed_yaw = Some(yaw);
        self
    }

    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.seed >> 8) / f64::from(1 << 24)
    }

    fn add(&mut self, shape: Shape, density: f64, at: DVec3, turn: DQuat, look: Look) -> usize {
        self.looks.push(look);
        self.world.add_body(RigidBody::new(shape, MILD_STEEL, at, turn).with_density(density))
    }

    fn add_fixed(&mut self, shape: Shape, at: DVec3, turn: DQuat, look: Look) {
        let id = self.add(shape, 2500.0, at, turn, look);
        let body = &mut self.world.rigid.bodies[id];
        *body = body.clone().fixed();
    }

    /// A glass tank standing on the floor, centered.
    fn add_tank(&mut self, size: Vec3, cell: f32) -> (Vec3, Vec3) {
        let corner = Vec3::new(-size.x / 2.0, 0.0, -size.z / 2.0);
        let water = Water::tank(corner, corner + size, cell);
        let bounds = water.bounds();
        for wall in water.walls(0.1, MILD_STEEL) {
            self.world.add_body(wall);
            self.looks.push(GLASS);
        }
        self.world.add_water(water);
        bounds
    }

    fn build(&mut self) {
        self.world = PhysicsWorld::default();
        self.looks.clear();
        self.dropped.clear();
        self.kind = 0;
        self.hose = true;
        // Yaw, pitch and distance that show each scene best.
        (self.yaw, self.pitch, self.distance) = [(0.45, 0.26, 6.6), (0.5, 0.34, 5.2), (0.5, 0.24, 4.8), (0.7, 0.16, 15.0)][self.scene];
        self.focus = [Vec3::Y * 0.5, Vec3::Y * 0.5, Vec3::Y * 0.6, Vec3::Y * 0.6][self.scene];
        match self.scene {
            0 => self.build_dam(),
            1 => self.build_pool(),
            2 => self.build_hose(),
            _ => self.build_sea(),
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn build_dam(&mut self) {
        let (low, high) = self.add_tank(Vec3::new(3.15, 1.61, 1.05), 0.07);
        self.world.waters[0].fill(low, Vec3::new(low.x + 0.85, 1.1, high.z));
        let half = 0.13;
        for (row, count) in [3, 2, 1].into_iter().enumerate() {
            for i in 0..count {
                let z = (i as f64 - (count - 1) as f64 / 2.0) * (2.0 * half + 0.01);
                let at = DVec3::new(0.35, half + row as f64 * 2.0 * half, z);
                self.add(Shape::Cuboid { half: DVec3::splat(half) }, PINE, at, DQuat::IDENTITY, WOOD);
            }
        }
        let post = Shape::Cuboid { half: DVec3::new(0.11, 0.45, 0.11) };
        self.add_fixed(post, DVec3::new(1.05, 0.45, 0.22), DQuat::IDENTITY, STONE);
    }

    fn build_pool(&mut self) {
        let (low, high) = self.add_tank(Vec3::new(2.24, 1.12, 1.54), 0.07);
        self.world.waters[0].fill(low, Vec3::new(high.x, 0.6, high.z));
        let block = |x, y, z| Shape::Cuboid { half: DVec3::new(x, y, z) };
        self.add(block(0.26, 0.09, 0.15), PINE, DVec3::new(-0.6, 0.66, 0.35), DQuat::IDENTITY, WOOD);
        self.add(block(0.17, 0.14, 0.17), ICE, DVec3::new(0.1, 0.62, 0.35), DQuat::from_rotation_y(0.5), FROST);
        self.add(Shape::Sphere { radius: 0.13 }, 7850.0, DVec3::new(0.65, 0.9, 0.2), DQuat::IDENTITY, STEEL);
        self.add(Self::drum(0.15, 0.21), DRUM, DVec3::new(0.55, 0.75, -0.35), DQuat::from_rotation_x(1.5), ORANGE);
    }

    fn drum(radius: f64, half: f64) -> Shape {
        ConvexHull::cylinder(radius, half, 20).map_or(Shape::Sphere { radius }, Shape::Hull)
    }

    fn build_hose(&mut self) {
        self.add_tank(Vec3::new(2.0, 1.5, 1.1), 0.0625);
        let shelf = Shape::Cuboid { half: DVec3::new(0.42, 0.04, 0.36) };
        self.add_fixed(shelf, DVec3::new(0.12, 0.72, 0.0), DQuat::from_rotation_z(-0.22), STONE);
        self.add(Shape::Sphere { radius: 0.15 }, 120.0, DVec3::new(-0.6, 0.15, 0.2), DQuat::IDENTITY, ORANGE);
        self.add(Shape::Cuboid { half: DVec3::splat(0.12) }, PINE, DVec3::new(-0.3, 0.12, -0.25), DQuat::IDENTITY, WOOD);
    }

    /// Decked boat: a pointed bow, a flat stern, and a hull narrower at the bottom.
    fn boat() -> Shape {
        let mut points = Vec::new();
        for (x, width, keel) in [(-1.9, 0.72, -0.42), (-0.6, 0.85, -0.5), (0.8, 0.72, -0.42), (1.6, 0.36, -0.2)] {
            for side in [-1.0, 1.0] {
                points.push(DVec3::new(x, 0.32, side * width));
                points.push(DVec3::new(x, keel, side * width * 0.5));
            }
        }
        points.push(DVec3::new(2.2, 0.42, 0.0));
        ConvexHull::new(&points).map_or(Shape::Sphere { radius: 1.0 }, Shape::Hull)
    }

    /// Fair-weather clouds over the sea, on their own thread.
    fn start_sky(&mut self) {
        let side = if cfg!(target_arch = "wasm32") { 32 } else { 64 };
        let sky = Sky::new(&SkySetup {
            sounding: Sounding::trade_wind(),
            cells: [side, 44, side],
            cell: [7680.0 / side as f32, 62.5],
            heating: 0.012,
            moistening: 6e-5,
            renewal: 7200.0,
            seed: 4,
        });
        let sun = Vec3::new(-0.55, 0.5, -0.65);
        let mut live = LiveSky::new(sky, sun, SKY_SPEED, 3000.0);
        live.wait = self.recording;
        self.sky = Some(live);
    }

    fn build_sea(&mut self) {
        self.world = PhysicsWorld::with_sea(Sea::from_wind(0.0, self.wind, [0.9, 0.44], 28, 11));
        self.world.wind = Some(Wind::new(self.wind, [0.9, 0.44], roughness::OPEN_SEA, 3));
        self.add(Self::boat(), BOAT, DVec3::new(0.0, 0.3, 0.0), DQuat::from_rotation_y(0.4), paint([0.62, 0.05, 0.04], 0.65));
        for i in 0..3 {
            let at = DVec3::new(-2.6 + f64::from(i) * 0.4, 0.8, 2.6 - 1.4 * f64::from(i));
            self.add(Shape::Cuboid { half: DVec3::splat(0.38) }, PINE, at, DQuat::from_rotation_y(f64::from(i)), WOOD);
        }
        for i in 0..2 {
            let at = DVec3::new(2.4 + f64::from(i), 0.8, 2.2 - 3.0 * f64::from(i));
            self.add(Self::drum(0.3, 0.45), DRUM, at, DQuat::from_rotation_z(1.2), ORANGE);
        }
    }

    fn drop_something(&mut self) {
        let sea = self.scene == 3;
        let size = if sea { 2.4 } else { 1.0 };
        let (x, z) = ((self.random() - 0.5) * 1.2 * size, (self.random() - 0.5) * 0.7 * size);
        let at = DVec3::new(x, if sea { 4.0 } else { 1.25 }, z);
        let turn = DQuat::from_rotation_z(self.random()) * DQuat::from_rotation_y(self.random());
        let (shape, density, look) = match self.kind % 4 {
            0 => (Shape::Sphere { radius: 0.15 * size }, 7850.0, STEEL),
            1 => (Shape::Cuboid { half: DVec3::splat(0.13 * size) }, PINE, WOOD),
            2 => (Self::drum(0.13 * size, 0.18 * size), DRUM, ORANGE),
            _ => (Shape::Cuboid { half: DVec3::new(0.15, 0.12, 0.15) * size }, ICE, FROST),
        };
        self.kind += 1;
        if self.dropped.len() < MOST_DROPPED {
            let id = self.add(shape, density, at, turn, look);
            self.dropped.push(id);
        } else {
            // Reuse the oldest one.
            let id = self.dropped.remove(0);
            self.world.rigid.bodies[id] = RigidBody::new(shape, MILD_STEEL, at, turn).with_density(density);
            self.looks[id] = look;
            self.dropped.push(id);
        }
    }

    fn act(&mut self) {
        match self.scene {
            0 => self.build(),
            2 => self.hose = !self.hose,
            _ => self.drop_something(),
        }
    }

    fn blow(&mut self, change: f64) {
        self.wind = (self.wind + change).clamp(0.0, 14.0);
        if let Some(sea) = &mut self.world.sea {
            // Real seas take hours to answer; this one takes seconds.
            sea.change_wind(self.wind, [0.9, 0.44], 28, 12.0, self.frame);
        }
        if let Some(wind) = &mut self.world.wind {
            wind.speed = self.wind;
        }
    }

    fn handle_input(&mut self, ctx: &AppContext) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4];
        let mut chosen = keys.iter().position(|k| input.is_key_just_pressed(*k));
        if input.is_key_just_pressed(KeyCode::Tab) {
            chosen = Some((self.scene + 1) % SCENES);
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::R) {
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::W) {
            self.blow(1.0);
        }
        if input.is_key_just_pressed(KeyCode::S) {
            self.blow(-1.0);
        }
        if input.is_key_just_pressed(KeyCode::Space) || self.script.contains(&self.frame) {
            self.act();
        }
        self.yaw = self.fixed_yaw.unwrap_or(self.yaw);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.05, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(1.5, 40.0);
    }

    fn simulate(&mut self, dt: f64) {
        if self.scene == 2 && self.hose {
            // 45 mm hose at 4 m/s: 25 liters a second.
            self.world.waters[0].pour(Vec3::new(-0.85, 1.3, 0.05), Vec3::new(3.0, 0.5, 0.0), 0.045, dt as f32);
        }
        self.world.step(dt);
        self.time += dt as f32;
        // Drifting things stay in view.
        if self.scene == 3 {
            let boat = self.world.rigid.bodies[0].position.as_vec3();
            self.focus = Vec3::new(boat.x, 0.6, boat.z);
        }
    }

    fn shape_id(&mut self, ctx: &mut AppContext, shape: &Shape) -> usize {
        *self
            .known_shapes
            .entry(format!("{shape:?}"))
            .or_insert_with(|| ctx.register_human_mesh(&shape_mesh(shape)))
    }

    /// Steel edges of a glass tank.
    fn edges(low: Vec3, high: Vec3) -> Vec<(Vec3, Vec3)> {
        let (middle, half) = ((low + high) / 2.0, (high - low) / 2.0);
        let t = 0.012;
        let side = half + t;
        // The lower frame stands on the floor, not in it.
        let up = |a: f32| if a < 0.0 { t * 1.1 - half.y } else { side.y };
        let mut out = Vec::new();
        for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            out.push((middle + Vec3::new(a * side.x, 0.0, b * side.z), Vec3::new(t, half.y, t)));
            out.push((middle + Vec3::new(0.0, up(a), b * side.z), Vec3::new(half.x + 2.0 * t, t, t)));
            out.push((middle + Vec3::new(b * side.x, up(a), 0.0), Vec3::new(t, t, half.z + 2.0 * t)));
        }
        out
    }
}

fn plain(position: [f32; 3], normal: [f32; 3], color: [f32; 3]) -> SkinnedVertex {
    SkinnedVertex {
        position,
        normal,
        tangent: [color[0], color[1], color[2], 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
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
                mesh.vertices.push(plain([(i + x) as f32 * 0.5, 0.0, (j + z) as f32 * 0.5], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]));
            }
            mesh.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    mesh
}

impl Game for WaterLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.fov_y_radians = 32.0_f32.to_radians();
        ctx.camera.near = 0.1;
        ctx.camera.far = 2000.0;
        let empty = HumanMeshData { vertices: vec![plain([0.0; 3], [0.0, 1.0, 0.0], [0.0; 3])], indices: vec![0, 0, 0] };
        self.floor_meshes = [0, 1].map(|odd| ctx.register_human_mesh(&floor_tiles(odd)));
        self.water_mesh = ctx.register_human_mesh(&empty);
        self.sea_mesh = ctx.register_human_mesh(&sea_mesh(&Sea::calm(0.0), Vec3::ZERO));
        self.build();
        ab_engine::log::info!(
            "WaterLab ready | 1-4/Tab: scene | Space: act | W/S: wind | R: restart | Drag/Scroll: view"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx);
        self.frame += 1;
        self.simulate(f64::from(dt));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
        });

        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        let air = Atmosphere { sun: Vec3::new(-0.55, 0.5, -0.65).normalize(), ..Default::default() };
        let mut rig = HumanLightRig::studio_portrait();
        rig.shadow_focus = self.focus;
        if self.world.sea.is_some() {
            if self.sky.is_none() {
                self.start_sky();
            }
            rig = HumanLightRig { shadow_focus: self.focus, shadow_extent: 6.0, ..air.light_rig(SEA) };
            let blend = self.sky.as_mut().and_then(|s| s.update(ctx, dt));
            if blend.is_none() {
                ctx.set_clouds(None);
            }
            ctx.set_sky(Some(sky_settings(air, blend.unwrap_or(0.0), self.time)));
        } else {
            ctx.set_sky(None);
            rig.rim_intensity *= 0.6;
            rig.shadow_extent = 2.6;
        }
        ctx.set_human_light_rig(rig);

        let mut draws = Vec::new();
        let mut draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| {
            draws.push(HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() });
        };
        for i in 0..self.world.rigid.bodies.len() {
            let look = self.looks[i];
            if look.hidden {
                continue;
            }
            let shape = self.world.rigid.bodies[i].shape.clone();
            let id = self.shape_id(ctx, &shape);
            let body = &self.world.rigid.bodies[i];
            let material = if look.metal {
                HumanMaterial::metal(look.color, look.roughness)
            } else {
                let mut m = HumanMaterial::standard([look.color[0], look.color[1], look.color[2], 1.0]);
                m.roughness = look.roughness;
                m
            };
            draw(id, Mat4::from_rotation_translation(body.rotation.as_quat(), body.position.as_vec3()), material);
        }
        if let Some(sea) = &self.world.sea {
            ctx.update_human_mesh_vertices(self.sea_mesh, &sea_mesh(sea, self.focus).vertices);
            // Deep clean sea hides things within several meters.
            let horizon = air.horizon_on_screen(self.focus - ctx.camera.eye, 1.05).to_array();
            let water = HumanMaterial::water([0.010, 0.055, 0.075], 0.35, 0.13, self.time, horizon, 0.0016);
            draw(self.sea_mesh, Mat4::IDENTITY, water);
        } else {
            for (id, shade) in self.floor_meshes.into_iter().zip([0.10, 0.16]) {
                let mut material = HumanMaterial::standard([shade, shade * 1.03, shade * 1.1, 1.0]);
                material.roughness = 0.75;
                draw(id, Mat4::IDENTITY, material);
            }
        }
        for i in 0..self.world.waters.len() {
            let (low, high) = self.world.waters[i].bounds();
            for (at, half) in Self::edges(low, high) {
                let id = self.shape_id(ctx, &Shape::Cuboid { half: half.as_dvec3() });
                draw(id, Mat4::from_translation(at), HumanMaterial::metal([0.30, 0.31, 0.33], 0.4));
            }
            ctx.replace_human_mesh(self.water_mesh, water_mesh(&self.world.waters[i], ctx.camera.eye));
            // Tap water is slightly blue-green over a few meters.
            let water = HumanMaterial::water([0.05, 0.22, 0.26], 0.55, 0.03, self.time, [0.0; 3], 0.0);
            draw(self.water_mesh, Mat4::IDENTITY, water);
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Water Lab (1-4: scene | Space: act | W/S: wind | R: restart)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.045, 0.055, 0.075, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), WaterLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), WaterLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(scene: usize, frames: usize) -> WaterLabGame {
        let mut game = WaterLabGame { scene, ..Default::default() };
        game.build();
        for _ in 0..frames {
            game.simulate(1.0 / 60.0);
        }
        game
    }

    #[test]
    fn the_flood_knocks_the_crates_over() {
        let game = run(0, 50);
        let crates: Vec<DVec3> = game.world.rigid.bodies[5..11].iter().map(|b| b.position).collect();
        assert!(crates.iter().all(|p| p.x > 0.42 && p.x < 1.6), "{crates:?}");
    }

    #[test]
    fn light_things_float_and_steel_sinks() {
        let game = run(1, 420);
        let heights: Vec<f64> = game.world.rigid.bodies[5..].iter().map(|b| b.position.y).collect();
        let [wood, ice, steel, drum] = heights[..] else { panic!() };
        // The water is 0.6 m deep, a little more with things in it.
        assert!((0.55..0.72).contains(&wood) && (0.42..0.58).contains(&ice) && drum > 0.62, "{heights:?}");
        assert!((steel - 0.13).abs() < 0.02, "{steel}");
    }

    #[test]
    fn the_hose_fills_the_tank_and_lifts_the_ball() {
        let game = run(2, 600);
        let water = &game.world.waters[0];
        assert!((0.17..0.22).contains(&water.volume()), "{}", water.volume());
        assert!(water.drops.len() < water.most_drops);
    }

    #[test]
    fn the_boat_stays_upright_at_sea() {
        let game = run(3, 1200);
        let boat = &game.world.rigid.bodies[0];
        assert!((boat.rotation * DVec3::Y).y > 0.6, "{}", boat.rotation * DVec3::Y);
        assert!(boat.position.y.abs() < 2.5);
    }
}
