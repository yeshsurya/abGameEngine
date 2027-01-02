//! `wind_lab` — one wind that moves everything.
//!
//! - `1` `2` `3` `4` or `Tab`: choose the scene
//!   1. things dropped side by side: steel, a beach ball, boards, cards, a balloon
//!   2. flags, a rope and a metal sign
//!   3. a street where buildings block and funnel the wind; streaks show it
//!   4. a boat below a growing storm that makes its own wind and waves
//! - `Space`: drop things again, or throw more into the street
//! - `Up` `Down`: more or less wind (scenes 1 to 3)
//! - `Left` `Right`: turn the wind
//! - `Q`    : gusts on or off
//! - `R`    : start the scene over
//! - Drag / scroll: orbit and zoom

use std::collections::HashMap;

use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::{ALUMINUM, MILD_STEEL};
use ab_engine::physics::metal::Hold;
use ab_engine::physics::roughness;
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};

const SCENES: usize = 4;
const TITLES: [&str; SCENES] = ["falling", "flags", "street", "storm at sea"];
const LAND: Vec3 = Vec3::new(0.125, 0.140, 0.062);
const SEA: Vec3 = Vec3::new(0.02, 0.05, 0.07);
const FINE: bool = cfg!(not(target_arch = "wasm32"));
/// Streaks of air in the street and points along each.
const STREAKS: usize = 420;
const TAIL: usize = 7;
/// Loose things in the street at most.
const MOST_LOOSE: usize = 60;

#[derive(Clone, Copy)]
struct Look {
    color: [f32; 3],
    roughness: f32,
    metal: bool,
}

const fn paint(color: [f32; 3], roughness: f32) -> Look {
    Look { color, roughness, metal: false }
}

const WOOD: Look = paint([0.42, 0.23, 0.10], 0.7);
const CARDBOARD: Look = paint([0.45, 0.31, 0.17], 0.85);
const PAPER: Look = paint([0.75, 0.74, 0.70], 0.8);
const RED: Look = paint([0.70, 0.06, 0.04], 0.4);
const ORANGE: Look = paint([0.80, 0.24, 0.03], 0.45);
const WALL: Look = paint([0.33, 0.30, 0.27], 0.9);
const STEEL: Look = Look { color: [0.45, 0.45, 0.47], roughness: 0.3, metal: true };

struct Flag {
    cloth: Vec<usize>,
    cols: usize,
    mesh: usize,
    color: [f32; 3],
}

struct Streak {
    trail: [Vec3; TAIL],
    age: f32,
}

pub struct WindLabGame {
    scene: usize,
    world: PhysicsWorld,
    looks: Vec<Look>,
    cloth: PbdSystem,
    flags: Vec<Flag>,
    rope: Vec<usize>,
    streaks: Vec<Streak>,
    sky: Option<LiveSky>,
    known_shapes: HashMap<String, usize>,
    /// Flag meshes by size, kept between restarts.
    flag_meshes: HashMap<(usize, usize), usize>,
    streak_mesh: usize,
    frame_mesh: usize,
    sea_mesh: usize,
    speed: f64,
    heading: f64,
    gusts: bool,
    /// Wind that the present waves belong to, and seconds since the sea was told.
    sea_wind: (f64, f64),
    frame: u32,
    time: f32,
    script: Vec<u32>,
    recording: bool,
    chosen_speed: Option<f64>,
    seed: u32,
    yaw: f32,
    fixed_yaw: Option<f32>,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for WindLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            looks: Vec::new(),
            cloth: PbdSystem::default(),
            flags: Vec::new(),
            rope: Vec::new(),
            streaks: Vec::new(),
            sky: None,
            known_shapes: HashMap::new(),
            flag_meshes: HashMap::new(),
            streak_mesh: 0,
            frame_mesh: 0,
            sea_mesh: 0,
            speed: 0.0,
            heading: 0.0,
            gusts: true,
            sea_wind: (0.0, 0.0),
            frame: 0,
            time: 0.0,
            script: Vec::new(),
            recording: false,
            chosen_speed: None,
            seed: 5,
            yaw: 0.0,
            fixed_yaw: None,
            pitch: 0.2,
            distance: 8.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

impl WindLabGame {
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

    pub fn with_speed(mut self, speed: f64) -> Self {
        self.chosen_speed = Some(speed);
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

    fn add_fixed(&mut self, half: DVec3, at: DVec3, look: Look) {
        let id = self.add(Shape::Cuboid { half }, 2500.0, at, DQuat::IDENTITY, look);
        let body = &mut self.world.rigid.bodies[id];
        *body = body.clone().fixed();
    }

    fn build(&mut self) {
        self.looks.clear();
        self.flags.clear();
        self.rope.clear();
        self.streaks.clear();
        self.cloth = PbdSystem::new(0.2);
        self.cloth.enable_particle_collisions = false;
        self.cloth.damping = 0.05;
        self.cloth.substeps = 8;
        self.sky = None;
        self.heading = 0.0;
        let (speed, ground) = [(2.0, roughness::GRASS), (9.0, roughness::GRASS), (9.0, roughness::GRASS), (6.0, roughness::OPEN_SEA)][self.scene];
        self.speed = self.chosen_speed.unwrap_or(speed);
        self.world = PhysicsWorld::with_wind(Wind::new(self.speed, [1.0, 0.0], ground, 7));
        (self.yaw, self.pitch, self.distance, self.focus) = [
            (0.0, 0.08, 19.0, Vec3::new(1.5, 5.0, 0.0)),
            (0.35, 0.05, 12.5, Vec3::new(0.6, 3.1, 0.0)),
            (-0.75, 0.55, 46.0, Vec3::new(0.0, 2.0, 0.0)),
            (3.72, 0.06, 15.0, Vec3::Y * 1.5),
        ][self.scene];
        match self.scene {
            0 => self.drop_things(),
            1 => self.build_flags(),
            2 => self.build_street(),
            _ => self.build_storm(),
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn drop_things(&mut self) {
        self.world.rigid.bodies.clear();
        self.looks.clear();
        let sheet = |x, y, z| Shape::Cuboid { half: DVec3::new(x, y, z) };
        let ball = |radius| Shape::Sphere { radius };
        let tilt = DQuat::from_rotation_z(0.25) * DQuat::from_rotation_x(0.1);
        // Shape, average density, and look; hollow things count their air.
        let things = [
            (ball(0.16), 7850.0, DQuat::IDENTITY, STEEL),
            (ball(0.22), 3.2, DQuat::IDENTITY, RED),
            (sheet(0.35, 0.008, 0.25), 600.0, tilt, WOOD),
            (sheet(0.2, 0.2, 0.2), 45.0, tilt, CARDBOARD),
            (sheet(0.21, 0.002, 0.15), 500.0, tilt, PAPER),
            (sheet(0.21, 0.002, 0.15), 500.0, tilt.inverse(), PAPER),
        ];
        for (i, (shape, density, turn, look)) in things.into_iter().enumerate() {
            self.add(shape, density, DVec3::new(i as f64 * 1.3 - 3.2, 10.0, 0.0), turn, look);
        }
        // Helium in thin rubber.
        self.add(ball(0.2), 0.55, DVec3::new(-4.2, 0.4, 0.0), DQuat::IDENTITY, ORANGE);
    }

    fn build_flags(&mut self) {
        let colors = [[0.62, 0.05, 0.05], [0.75, 0.42, 0.04], [0.04, 0.16, 0.45]];
        for (i, color) in colors.into_iter().enumerate() {
            let (x, z) = (-2.6 + 2.7 * i as f64, 0.9 - 0.9 * i as f64);
            let high = 3.4 + 0.9 * i as f64;
            let pole = ConvexHull::cylinder(0.035, high / 2.0, 12).map_or(Shape::Sphere { radius: 0.1 }, Shape::Hull);
            let id = self.add(pole, 2500.0, DVec3::new(x, high / 2.0, z), DQuat::IDENTITY, STEEL);
            let body = &mut self.world.rigid.bodies[id];
            *body = body.clone().fixed();
            // 1.6 by 1 m of nylon, 0.12 kg per square meter.
            let (cols, rows) = if FINE { (25, 16) } else { (17, 11) };
            let spacing = 1.6 / (cols - 1) as f32;
            let corner = Vec3::new(x as f32 + 0.05, high as f32 - 0.08, z as f32);
            let cloth = self.cloth.spawn_cloth(corner, cols, rows, spacing, 0.01, 1e-7, false, [1.0; 4], [1.0; 4]);
            for (n, id) in cloth.iter().enumerate() {
                self.cloth.particles[*id].inv_mass = if n % cols == 0 { 0.0 } else { 1.0 / (0.12 * spacing * spacing) };
            }
            self.cloth.catch_wind_with_cloth(&cloth, cols);
            self.flags.push(Flag { cloth, cols, mesh: i, color });
        }
        // A thick rope from the last pole.
        let top = Vec3::new(2.8, 2.6, -0.9);
        self.rope = self.cloth.spawn_rope(top, top - Vec3::Y * 1.8, 24, 0.02, 0.0, true, [1.0; 4]);
        for id in &self.rope[1..] {
            self.cloth.particles[*id].inv_mass = 1.0 / 0.02;
        }
        let rope = self.rope.clone();
        self.cloth.catch_wind_with_rope(&rope, 0.03);
        // A sign of 2 mm aluminum that bends for good in a storm.
        let mut sign = MetalFrame::new(ALUMINUM);
        let nodes = sign.add_sheet(DVec3::new(4.4, 0.6, -0.5), (DVec3::Z * 1.0, DVec3::Y * 1.3), (5, 6), 0.002);
        for n in nodes {
            if sign.nodes[n].position.y < 0.65 {
                sign.nodes[n].hold = Hold { position: true, rotation: true };
            }
        }
        self.world.add_frame(sign);
        self.add_fixed(DVec3::new(0.06, 0.3, 0.55), DVec3::new(4.4, 0.3, 0.0), WALL);
    }

    fn build_street(&mut self) {
        // Two rows of houses with a street and a gap between them.
        for (x, z, half) in [
            (-7.0, -5.5, DVec3::new(4.0, 3.0, 2.5)),
            (4.0, -5.5, DVec3::new(4.0, 4.0, 2.5)),
            (-7.0, 5.5, DVec3::new(4.0, 2.5, 2.5)),
            (4.0, 5.5, DVec3::new(4.0, 3.5, 2.5)),
        ] {
            self.add_fixed(half, DVec3::new(x, half.y, z), WALL);
        }
        let cell = if FINE { 1.0 } else { 1.5 };
        let flow = AirFlow::new(Vec3::new(-18.0, 0.0, -14.0), Vec3::new(22.0, 13.0, 14.0), cell);
        if let Some(wind) = &mut self.world.wind {
            wind.flow = Some(flow);
        }
        for _ in 0..24 {
            self.toss();
        }
        for _ in 0..STREAKS {
            let at = self.streak_start();
            let age = self.random() as f32 * 4.0;
            self.streaks.push(Streak { trail: [at; TAIL], age });
        }
    }

    /// Throws one loose thing into the street.
    fn toss(&mut self) {
        let at = DVec3::new(self.random() * 24.0 - 14.0, 0.5 + self.random() * 4.0, self.random() * 5.0 - 2.5);
        let turn = DQuat::from_rotation_z(self.random() * 3.0) * DQuat::from_rotation_y(self.random() * 3.0);
        let (shape, density, look) = match (self.random() * 4.0) as u32 {
            0 => (Shape::Cuboid { half: DVec3::splat(0.22) }, 25.0, CARDBOARD),
            1 => (Shape::Cuboid { half: DVec3::new(0.25, 0.004, 0.18) }, 300.0, PAPER),
            2 => (Shape::Sphere { radius: 0.24 }, 4.0, RED),
            _ => (Shape::Cuboid { half: DVec3::new(0.3, 0.02, 0.2) }, 120.0, WOOD),
        };
        if self.world.rigid.bodies.len() < MOST_LOOSE {
            self.add(shape, density, at, turn, look);
        }
    }

    fn streak_start(&mut self) -> Vec3 {
        let r = [self.random(), self.random(), self.random()].map(|v| v as f32);
        Vec3::new(r[0] * 38.0 - 17.5, 0.3 + 7.0 * r[1] * r[1], r[2] * 27.0 - 13.5)
    }

    fn build_storm(&mut self) {
        let wind = self.world.wind.take();
        self.world = PhysicsWorld::with_sea(Sea::from_wind(0.0, self.speed, [1.0, 0.0], 26, 11));
        self.world.wind = wind;
        self.sea_wind = (self.speed, 0.0);
        let mut hull = Vec::new();
        for (x, width, keel) in [(-1.9, 0.72, -0.42), (-0.6, 0.85, -0.5), (0.8, 0.72, -0.42), (1.6, 0.36, -0.2)] {
            for side in [-1.0, 1.0] {
                hull.push(DVec3::new(x, 0.32, side * width));
                hull.push(DVec3::new(x, keel, side * width * 0.5));
            }
        }
        hull.push(DVec3::new(2.2, 0.42, 0.0));
        let hull = ConvexHull::new(&hull).map_or(Shape::Sphere { radius: 1.0 }, Shape::Hull);
        self.add(hull, 330.0, DVec3::Y * 0.3, DQuat::from_rotation_y(0.5), RED);
        self.add(Shape::Sphere { radius: 0.3 }, 6.0, DVec3::new(-2.0, 0.4, 2.0), DQuat::IDENTITY, ORANGE);
        for i in 0..3 {
            let at = DVec3::new(2.4 + f64::from(i), 0.6, 2.4 - 2.2 * f64::from(i));
            self.add(Shape::Cuboid { half: DVec3::splat(0.32) }, 300.0, at, DQuat::from_rotation_y(f64::from(i)), WOOD);
        }

        // The storm stands still in the sky of its own; its outflow reaches the boat.
        let side = if FINE { 64 } else { 32 };
        let mut setup = SkySetup {
            sounding: Sounding::storm(14.0, 12.0),
            cells: [side, if FINE { 44 } else { 30 }, side],
            cell: [36_000.0 / side as f32, 18_000.0 / if FINE { 44.0 } else { 30.0 }],
            heating: 0.0,
            moistening: 0.0,
            renewal: 0.0,
            seed: 7,
        };
        let drift = Sky::new(&setup).drift;
        for level in &mut setup.sounding.levels {
            level.wind = [level.wind[0] - drift[0], level.wind[1] - drift[1]];
        }
        let mut sky = Sky::new(&setup);
        let e = sky.extent();
        sky.add_bubble(Vec3::new(e.x / 2.0, 1400.0, e.z / 2.0), Vec3::new(7000.0, 1400.0, 7000.0), 2.0, 0.0);
        // The boat lies downwind of the middle.
        sky.offset = [-e.x / 2.0 + 6000.0, -e.z / 2.0 + 9000.0];
        let mut live = LiveSky::new(sky, Self::sun(), 60.0, 780.0);
        live.wait = self.recording;
        self.sky = Some(live);
    }

    fn sun() -> Vec3 {
        Vec3::new(-0.62, 0.42, -0.35).normalize()
    }

    fn act(&mut self) {
        match self.scene {
            0 => self.drop_things(),
            2 => (0..8).for_each(|_| self.toss()),
            _ => {}
        }
    }

    fn handle_input(&mut self, ctx: &AppContext, dt: f32) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4];
        let mut chosen = keys.iter().position(|k| input.is_key_just_pressed(*k));
        if input.is_key_just_pressed(KeyCode::Tab) {
            chosen = Some((self.scene + 1) % SCENES);
        }
        if input.is_key_just_pressed(KeyCode::R) {
            chosen = Some(self.scene);
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            self.gusts = !self.gusts;
        }
        if input.is_key_just_pressed(KeyCode::Space) || self.script.contains(&self.frame) {
            self.act();
        }
        let held = |k| f64::from(u8::from(input.is_key_down(k)));
        if self.scene != 3 {
            let change = held(KeyCode::Up) - held(KeyCode::Down);
            self.speed = (self.speed + change * 8.0 * f64::from(dt)).clamp(0.0, 60.0);
            self.heading += (held(KeyCode::Right) - held(KeyCode::Left)) * 1.2 * f64::from(dt);
        }
        self.yaw = self.fixed_yaw.unwrap_or(self.yaw);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.03, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(2.0, 90.0);
    }

    fn steer_wind(&mut self) {
        let Some(wind) = &mut self.world.wind else { return };
        wind.gustiness = if self.gusts { 1.0 } else { 0.0 };
        if self.scene != 3 {
            wind.speed = self.speed;
            wind.toward = [self.heading.cos(), self.heading.sin()];
            return;
        }
        let boat = self.world.rigid.bodies[0].position;
        let found = self.sky.as_ref().and_then(|s| s.ground_wind(boat.x as f32, boat.z as f32));
        if let Some((v, height)) = found {
            wind.follow(v.as_dvec3(), f64::from(height));
            self.speed = wind.speed;
        }
    }

    fn simulate(&mut self, dt: f64) {
        self.time += dt as f32;
        self.steer_wind();
        // Waves follow the wind, sped up like the sky.
        self.sea_wind.1 += dt;
        if let (Some(sea), Some(wind)) = (&mut self.world.sea, &self.world.wind) {
            if self.sea_wind.1 > 9.0 && (wind.speed - self.sea_wind.0).abs() > 1.0 {
                // The spectrum counts wind at 19.5 m. Long swell would need a wider sea, so stop
                // at a strong breeze.
                let speed = wind.speed_at(19.5).min(13.0);
                sea.change_wind(speed, wind.toward, 26, 8.0, self.frame);
                self.sea_wind = (wind.speed, 0.0);
            }
        }
        self.world.step(dt);
        if let Some(wind) = &self.world.wind {
            if !self.flags.is_empty() {
                self.cloth.blow(|p| wind.at_point(p));
                self.cloth.step(dt as f32);
            }
        }
        self.move_streaks(dt as f32);
        if self.scene == 3 {
            let boat = self.world.rigid.bodies[0].position.as_vec3();
            self.focus = Vec3::new(boat.x, 2.6, boat.z);
        }
    }

    fn move_streaks(&mut self, dt: f32) {
        let mut streaks = std::mem::take(&mut self.streaks);
        for s in &mut streaks {
            let Some(wind) = &self.world.wind else { break };
            let head = s.trail[0];
            let v = wind.at_point(head);
            s.age += dt;
            let gone = s.age > 4.0 || head.abs().max_element() > 24.0 || wind.flow.as_ref().is_some_and(|f| f.blocked(head));
            if gone {
                s.trail = [self.streak_start(); TAIL];
                s.age = self.random() as f32 * 0.8;
                continue;
            }
            s.trail[0] = head + v * dt;
            // The tail follows at an even distance in time.
            for i in 1..TAIL {
                let (ahead, here) = (s.trail[i - 1], s.trail[i]);
                s.trail[i] = here.lerp(ahead, (dt / 0.05).min(1.0));
            }
        }
        self.streaks = streaks;
    }

    fn shape_id(&mut self, ctx: &mut AppContext, shape: &Shape) -> usize {
        *self
            .known_shapes
            .entry(format!("{shape:?}"))
            .or_insert_with(|| ctx.register_human_mesh(&shape_mesh(shape)))
    }

    /// Ribbons facing the eye, blue where the air is slow and red where it is fast.
    fn streak_ribbons(&self, eye: Vec3) -> HumanMeshData {
        let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
        let usual = self.speed.max(0.5) as f32;
        for s in &self.streaks {
            let length = s.trail[0].distance(s.trail[TAIL - 1]);
            if length < 0.02 {
                continue;
            }
            // Trails cover about a third of a second.
            let speed = length / (0.05 * (TAIL - 1) as f32) / usual;
            let slow = Vec3::new(0.05, 0.25, 0.85);
            let even = Vec3::new(0.65, 0.75, 0.80);
            let fast = Vec3::new(0.95, 0.22, 0.04);
            let color = if speed < 0.8 { slow.lerp(even, (speed / 0.8).max(0.0)) } else { even.lerp(fast, ((speed - 0.8) / 0.7).min(1.0)) };
            let base = mesh.vertices.len() as u32;
            for (i, p) in s.trail.iter().enumerate() {
                let along = s.trail[i.saturating_sub(1)] - s.trail[(i + 1).min(TAIL - 1)];
                let toward = (eye - *p).normalize_or(Vec3::Y);
                let width = 0.055 * (1.0 - i as f32 / (TAIL - 1) as f32);
                let side = along.cross(toward).normalize_or(Vec3::Y) * width;
                for q in [*p + side, *p - side] {
                    mesh.vertices.push(colored(q, toward, color));
                }
            }
            for i in 0..TAIL as u32 - 1 {
                let a = base + 2 * i;
                mesh.indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3, a, a + 2, a + 1, a + 2, a + 3, a + 1]);
            }
        }
        if mesh.indices.is_empty() {
            return nothing();
        }
        mesh
    }
}

fn colored(p: Vec3, normal: Vec3, color: Vec3) -> SkinnedVertex {
    SkinnedVertex {
        position: p.to_array(),
        normal: normal.to_array(),
        tangent: [color.x, color.y, color.z, 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

fn nothing() -> HumanMeshData {
    HumanMeshData { vertices: vec![colored(Vec3::ZERO, Vec3::Y, Vec3::ZERO)], indices: vec![0, 0, 0] }
}

fn material(look: Look) -> HumanMaterial {
    if look.metal {
        return HumanMaterial::metal(look.color, look.roughness);
    }
    let mut m = HumanMaterial::standard([look.color[0], look.color[1], look.color[2], 1.0]);
    m.roughness = look.roughness;
    m
}

impl Game for WindLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.fov_y_radians = 36.0_f32.to_radians();
        ctx.camera.near = 0.1;
        ctx.camera.far = 3000.0;
        self.streak_mesh = ctx.register_human_mesh(&nothing());
        self.frame_mesh = ctx.register_human_mesh(&nothing());
        self.sea_mesh = ctx.register_human_mesh(&sea_mesh(&Sea::calm(0.0), Vec3::ZERO));
        self.build();
        ab_engine::log::info!(
            "WindLab ready | 1-4/Tab: scene | Space: act | Up/Down: speed | Left/Right: turn | Q: gusts | R: restart"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.frame += 1;
        self.simulate(f64::from(dt));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
        });
        if self.frame % 240 == 0 {
            ab_engine::log::info!("Wind {:.1} m/s", self.speed);
        }

        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        let at_sea = self.scene == 3;
        let ground = if at_sea { SEA } else { LAND };
        let air = Atmosphere { sun: Self::sun(), haze: 1.2e-5, ..Default::default() };
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = (!at_sea).then_some(LAND);
        settings.repeat = false;
        match &mut self.sky {
            Some(sky) => match sky.update(ctx, dt) {
                Some(blend) => settings.blend = blend,
                None => ctx.set_clouds(None),
            },
            None => ctx.set_clouds(None),
        }
        ctx.set_sky(Some(settings));
        let extent = if self.scene == 2 { 24.0 } else { 7.0 };
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..air.light_rig(ground) });

        let mut draws = Vec::new();
        let mut draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| {
            draws.push(HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() });
        };
        if !at_sea {
            // A slab to catch shadows.
            let slab = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(40.0, 0.05, 40.0) });
            let look = if self.scene == 2 { paint([0.13, 0.13, 0.135], 0.95) } else { paint([0.088, 0.105, 0.042], 0.95) };
            draw(slab, Mat4::from_translation(Vec3::Y * -0.05), material(look));
        }
        for i in 0..self.world.rigid.bodies.len() {
            let shape = self.world.rigid.bodies[i].shape.clone();
            let id = self.shape_id(ctx, &shape);
            let body = &self.world.rigid.bodies[i];
            draw(id, Mat4::from_rotation_translation(body.rotation.as_quat(), body.position.as_vec3()), material(self.looks[i]));
        }
        for flag in &mut self.flags {
            let mesh = cloth_mesh(&self.cloth, &flag.cloth, flag.cols);
            let key = (flag.mesh, flag.cloth.len());
            let id = *self.flag_meshes.entry(key).or_insert_with(|| ctx.register_human_mesh(&mesh));
            ctx.update_human_mesh_vertices(id, &mesh.vertices);
            let mut m = HumanMaterial::standard([flag.color[0], flag.color[1], flag.color[2], 1.0]);
            m.roughness = 0.75;
            draw(id, Mat4::IDENTITY, m);
        }
        if !self.rope.is_empty() {
            let bead = self.shape_id(ctx, &Shape::Capsule { half_length: 0.045, radius: 0.018 });
            for w in self.rope.windows(2) {
                let [a, b] = [w[0], w[1]].map(|i| self.cloth.particles[i].position);
                let turn = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize_or(Vec3::Y));
                draw(bead, Mat4::from_rotation_translation(turn, (a + b) / 2.0), material(WOOD));
            }
        }
        for frame in &self.world.frames {
            ctx.replace_human_mesh(self.frame_mesh, metal_mesh(frame));
            draw(self.frame_mesh, Mat4::IDENTITY, HumanMaterial::metal([0.75, 0.76, 0.78], 0.35));
        }
        if !self.streaks.is_empty() {
            ctx.replace_human_mesh(self.streak_mesh, self.streak_ribbons(ctx.camera.eye));
            draw(self.streak_mesh, Mat4::IDENTITY, HumanMaterial::debug_solid());
        }
        if let Some(sea) = &self.world.sea {
            ctx.update_human_mesh_vertices(self.sea_mesh, &sea_mesh(sea, self.focus).vertices);
            let horizon = air.horizon_on_screen(self.focus - ctx.camera.eye, 1.05).to_array();
            // Ripples grow with the wind.
            let ripples = (0.012 * self.speed as f32).clamp(0.02, 0.2);
            draw(self.sea_mesh, Mat4::IDENTITY, HumanMaterial::water([0.010, 0.055, 0.075], 0.35, ripples, self.time, horizon, 0.0016));
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Wind Lab (1-4: scene | Space: act | arrows: wind | Q: gusts | R: restart)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.30, 0.42, 0.58, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), WindLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), WindLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(scene: usize, speed: f64, frames: usize) -> WindLabGame {
        let mut game = WindLabGame { scene, chosen_speed: Some(speed), ..Default::default() };
        game.build();
        for _ in 0..frames {
            game.simulate(1.0 / 60.0);
        }
        game
    }

    #[test]
    fn heavy_things_land_first() {
        let game = run(0, 0.0, 84);
        let y: Vec<f64> = game.world.rigid.bodies.iter().map(|b| b.position.y).collect();
        // Steel is down after 1.4 s; cards are still in the air and the balloon has gone up.
        assert!(y[0] < 0.7 && y[4] > 2.0 && y[5] > 2.0 && y[1] > 1.0 && y[6] > 1.5, "{y:?}");
    }

    #[test]
    fn flags_fly_in_wind_and_a_storm_bends_the_sign() {
        let reach = |g: &WindLabGame| {
            let f = &g.flags[0];
            let p = |i: usize| g.cloth.particles[f.cloth[i]].position;
            (p(f.cols - 1) - p(0)).x
        };
        let bent = |g: &WindLabGame| g.world.frames[0].elements.iter().map(|e| e.wear.strain).fold(0.0, f64::max);
        let (breeze, storm) = (run(1, 9.0, 240), run(1, 45.0, 240));
        assert!(reach(&breeze) > 1.0 && bent(&breeze) == 0.0, "{} {}", reach(&breeze), bent(&breeze));
        assert!(bent(&storm) > 2e-4, "{}", bent(&storm));
        assert!(storm.cloth.particles.iter().all(|p| p.position.is_finite()));
    }

    #[test]
    fn the_street_has_calm_and_windy_places() {
        let game = run(2, 9.0, 300);
        let wind = game.world.wind.as_ref().unwrap();
        let speed = |x, z| wind.at(DVec3::new(x, 1.5, z)).length();
        // The street runs with the wind; behind the last house it is calm.
        let (street, behind) = (speed(-4.0, 0.0), speed(9.2, 5.5));
        assert!(street > 1.6 * behind, "{street} {behind}");
        assert!(game.world.rigid.bodies.iter().all(|b| b.position.is_finite()));
    }
}
