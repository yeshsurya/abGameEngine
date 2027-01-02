//! `sound_lab` — first-principles physical & binaural spatial acoustics laboratory.
//!
//! Every sound is synthesized live from constitutive laws (no audio sample files):
//! - `1` to `5` or `Tab`: choose the scene
//!   1. constitutive chimes: five alloys & three woods struck in sequence; heat the metals red-hot
//!      to hear thermal softening drop their Euler-Bernoulli eigenfrequencies and damp their ring
//!   2. Maekawa barrier diffraction & Delany-Bazley ground: a bell & fire behind a movable stone
//!      wall over rock, meadow grass, or fresh snow
//!   3. binaural Doppler & Strouhal flyby: a high-speed whistling body whipping past the listener
//!      with Woodworth spherical-head ITD, Brown-Duda head shadow, and wind advection
//!   4. Minnaert bubble hydrodynamics: spheres of different sizes plunging into a tank + water jet
//!   5. 3D tortuous lightning & retarded N-wave thunder: watch the 343 m/s shockfront ring expand
//!      across the ground and hear the supersonic crack or rolling boom the instant it reaches you
//! - `Space`: strike chime arpeggio (1), raise/lower wall (2), launch counter-flyer (3), plunge
//!   spheres (4), close 280 m lightning strike (5)
//! - `E`    : heat bars to 1,350 K / cool to 20 C (1), distant 2.2 km lightning strike (5)
//! - `Q`    : switch ground rock -> grass -> fresh snow (2), water jet on/off (4)
//! - `Up` `Down`: faster/slower flyby & wind (2, 3)
//! - `M`    : mute / unmute spatial audio
//! - `R`    : start the scene over
//! - Drag / scroll: orbit around the listener and zoom

use std::collections::HashMap;

use ab_engine::audio::{ground_resistivity, hertz_impact};
use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::{ALLOY_STEEL, ALUMINUM, CAST_IRON, COPPER, MILD_STEEL};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{
    HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex,
};
use ab_engine::weather::lightning_mesh;

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = [
    "constitutive chimes",
    "wall diffraction & ground",
    "binaural doppler flyby",
    "minnaert water bubbles",
    "3d lightning & thunder",
];

const CHIMES: usize = 0;
const WALL: usize = 1;
const DOPPLER: usize = 2;
const BUBBLES: usize = 3;
const THUNDER: usize = 4;

#[derive(Clone, Copy)]
struct BarSpec {
    name: &'static str,
    length: f32,
    thick: f32,
    material: AcousticMaterial,
    color: [f32; 3],
    metal: bool,
    melting: f64,
}

const BARS: [BarSpec; 8] = [
    BarSpec { name: "4340 steel", length: 1.05, thick: 0.036, material: AcousticMaterial::ALLOY_STEEL, color: [0.44, 0.46, 0.50], metal: true, melting: 1793.0 },
    BarSpec { name: "Mild steel", length: 0.95, thick: 0.036, material: AcousticMaterial::MILD_STEEL, color: [0.56, 0.57, 0.59], metal: true, melting: 1811.0 },
    BarSpec { name: "2024 aluminum", length: 0.90, thick: 0.038, material: AcousticMaterial::ALUMINUM, color: [0.78, 0.80, 0.83], metal: true, melting: 775.0 },
    BarSpec { name: "Copper", length: 0.86, thick: 0.036, material: AcousticMaterial::COPPER, color: [0.90, 0.50, 0.34], metal: true, melting: 1356.0 },
    BarSpec { name: "Gray cast iron", length: 0.82, thick: 0.038, material: AcousticMaterial::CAST_IRON, color: [0.28, 0.29, 0.31], metal: true, melting: 1450.0 },
    BarSpec { name: "Dry oak", length: 0.88, thick: 0.050, material: AcousticMaterial::DRY_OAK, color: [0.46, 0.30, 0.15], metal: false, melting: 600.0 },
    BarSpec { name: "Soaked wood", length: 0.88, thick: 0.050, material: AcousticMaterial::WET_WOOD, color: [0.23, 0.15, 0.08], metal: false, melting: 600.0 },
    BarSpec { name: "Balsa", length: 0.78, thick: 0.055, material: AcousticMaterial::BALSA, color: [0.72, 0.60, 0.42], metal: false, melting: 600.0 },
];

/// Expanding visual 3D acoustic wavefront ring on the ground (`r(t) = c * t`).
#[derive(Clone, Copy)]
struct WaveRing {
    origin: Vec3,
    age: f32,
    max_radius: f32,
    speed: f32,
    color: [f32; 3],
}

pub struct SoundLabGame {
    scene: usize,
    world: PhysicsWorld,
    ear: PhysicsEar,
    heated: bool,
    bar_glow: [f32; 8],
    sweep_next: Option<(usize, f32)>,
    wall_up: bool,
    ground_kind: usize,
    bell_timer: f32,
    flyer_speed: f32,
    flyer_phase: f32,
    counter_phase: Option<f32>,
    jet_on: bool,
    drop_size: usize,
    lightning: Lightning,
    rings: Vec<WaveRing>,
    shapes: HashMap<String, usize>,
    floor_mesh: usize,
    water_mesh: usize,
    ring_mesh: usize,
    bolt_mesh: usize,
    time: f32,
    frame: u32,
    skip: u32,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
}

impl Default for SoundLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            ear: PhysicsEar::new(),
            heated: false,
            bar_glow: [0.0; 8],
            sweep_next: Some((0, 0.15)),
            wall_up: true,
            ground_kind: 1,
            bell_timer: 0.3,
            flyer_speed: 34.0,
            flyer_phase: 0.0,
            counter_phase: None,
            jet_on: true,
            drop_size: 0,
            lightning: Lightning::new(false, 19),
            rings: Vec::new(),
            shapes: HashMap::new(),
            floor_mesh: 0,
            water_mesh: 0,
            ring_mesh: 0,
            bolt_mesh: 0,
            time: 0.0,
            frame: 0,
            skip: 0,
            yaw: 0.0,
            pitch: 0.28,
            distance: 6.2,
            focus: Vec3::new(0.0, 0.9, 0.0),
        }
    }
}

impl SoundLabGame {
    pub fn with_state(mut self, scene: usize, skip: u32) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = skip;
        self
    }

    fn build(&mut self, stage: &mut SoundStage) {
        self.world = PhysicsWorld::default();
        self.ear.reset(stage);
        self.rings.clear();
        self.bar_glow = [0.0; 8];
        self.counter_phase = None;
        self.lightning = Lightning::new(false, 19);

        match self.scene {
            CHIMES => {
                self.focus = Vec3::new(0.0, 0.95, 0.0);
                (self.yaw, self.pitch, self.distance) = (0.18, 0.25, 5.4);
                self.sweep_next = Some((0, 0.12));
            }
            WALL => {
                self.focus = Vec3::new(0.0, 1.3, 0.0);
                (self.yaw, self.pitch, self.distance) = (0.0, 0.24, 9.5);
                self.bell_timer = 0.25;
            }
            DOPPLER => {
                self.focus = Vec3::new(0.0, 1.5, 0.0);
                (self.yaw, self.pitch, self.distance) = (0.0, 0.20, 4.2);
                self.flyer_phase = -1.3;
            }
            BUBBLES => {
                self.focus = Vec3::new(0.0, 0.75, 0.0);
                (self.yaw, self.pitch, self.distance) = (0.42, 0.34, 4.6);
                let mut tank = Water::tank(Vec3::new(-1.1, 0.0, -0.8), Vec3::new(1.1, 1.5, 0.8), 0.075);
                tank.fill(Vec3::new(-1.05, 0.03, -0.75), Vec3::new(1.05, 0.72, 0.75));
                for wall in tank.walls(0.08, MILD_STEEL) {
                    self.world.add_body(wall);
                }
                self.world.add_water(tank);
            }
            _ => {
                self.focus = Vec3::new(0.0, 22.0, 0.0);
                (self.yaw, self.pitch, self.distance) = (0.15, 0.18, 120.0);
                self.trigger_bolt(stage, 320.0);
            }
        }
        ab_engine::log::info!("SoundLab scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn strike_bar(&mut self, idx: usize, stage: &mut SoundStage) {
        let spec = BARS[idx];
        let x = (idx as f32 - 3.5) * 0.46;
        let pos = Vec3::new(x, 1.05, 0.0);
        let mat = if self.heated && spec.metal {
            let hot_t = (spec.melting * 0.74).max(720.0);
            spec.material.at_temperature(hot_t, spec.melting)
        } else {
            spec.material
        };
        let modal = ModalBody::beam(f64::from(spec.length), f64::from(spec.thick), f64::from(spec.thick * 1.4), false, mat);
        ab_engine::log::debug!("SoundLab chime: {} ({:.0} Hz)", spec.name, modal.modes[0].frequency);
        let hit = hertz_impact(0.45, 0.022, &AcousticMaterial::ALLOY_STEEL, Some((modal.mass, modal.radius)), &mat, 3.4);
        stage.emit_impact(pos, Vec3::ZERO, &modal, &hit, 0.31);
        self.bar_glow[idx] = 1.0;
        self.rings.push(WaveRing {
            origin: Vec3::new(x, 0.03, 0.0),
            age: 0.0,
            max_radius: 10.0,
            speed: stage.medium.speed_of_sound(),
            color: spec.color,
        });
    }

    fn trigger_bolt(&mut self, stage: &mut SoundStage, horiz_dist: f32) {
        let rep = SkyReport {
            cover: 0.85,
            base: 900.0,
            top: 9800.0,
            updraft: 24.0,
            downdraft: 9.0,
            densest: 3.2,
            rain_rate: 12.0,
            tower: Vec3::new(horiz_dist * 0.35, 0.0, -horiz_dist),
            freezing: 3400.0,
        };
        self.lightning.strike(&rep, true);
        if let Some(flash) = self.lightning.flashes.last_mut() {
            // Anchor ground strike near requested distance so close vs far delay is reproducible.
            if let Some(ground_pt) = flash.sparks.iter().map(|s| s.to).min_by(|a, b| a.y.total_cmp(&b.y)) {
                let target = Vec3::new(horiz_dist * 0.32, 0.0, -horiz_dist * 0.94);
                let shift = target - Vec3::new(ground_pt.x, 0.0, ground_pt.z);
                for s in &mut flash.sparks {
                    s.from += shift;
                    s.to += shift;
                }
            }
            let segments: Vec<(Vec3, Vec3, f32)> = flash.sparks.iter().map(|s| (s.from, s.to, s.strength)).collect();
            stage.emit_thunder(&segments);
            if let Some(low) = flash.sparks.iter().map(|s| s.to).min_by(|a, b| a.y.total_cmp(&b.y)) {
                self.rings.push(WaveRing {
                    origin: Vec3::new(low.x, 0.4, low.z),
                    age: 0.0,
                    max_radius: 4200.0,
                    speed: stage.medium.speed_of_sound(),
                    color: [0.55, 0.78, 1.0],
                });
            }
        }
    }

    fn handle_input(&mut self, ctx: &mut AppContext, dt: f32) {
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        let mut switch = keys.iter().position(|k| ctx.input.is_key_just_pressed(*k));
        if ctx.input.is_key_just_pressed(KeyCode::Tab) {
            switch = Some((self.scene + 1) % SCENES);
        }
        if ctx.input.is_key_just_pressed(KeyCode::R) {
            switch = Some(self.scene);
        }
        if let Some(next) = switch {
            self.scene = next;
            ctx.audio.with_stage(|s| self.build(s));
        }

        if ctx.input.is_key_just_pressed(KeyCode::Space) {
            match self.scene {
                CHIMES => self.sweep_next = Some((0, 0.0)),
                WALL => self.wall_up = !self.wall_up,
                DOPPLER => self.counter_phase = Some(self.flyer_phase + std::f32::consts::PI),
                BUBBLES => {
                    let radii = [0.045, 0.08, 0.13, 0.19];
                    let r = radii[self.drop_size % radii.len()];
                    let metals = [ALLOY_STEEL, ALUMINUM, COPPER, CAST_IRON];
                    let m = metals[self.drop_size % metals.len()];
                    let x = ((self.drop_size % 5) as f64 - 2.0) * 0.28;
                    self.drop_size += 1;
                    self.world.add_body(RigidBody::new(
                        Shape::Sphere { radius: r },
                        m,
                        DVec3::new(x, 1.38, 0.0),
                        DQuat::IDENTITY,
                    ));
                }
                _ => ctx.audio.with_stage(|s| self.trigger_bolt(s, 280.0)),
            }
        }

        if ctx.input.is_key_just_pressed(KeyCode::E) {
            match self.scene {
                CHIMES => {
                    self.heated = !self.heated;
                    self.sweep_next = Some((0, 0.02));
                }
                THUNDER => ctx.audio.with_stage(|s| self.trigger_bolt(s, 2200.0)),
                _ => {}
            }
        }

        if ctx.input.is_key_just_pressed(KeyCode::Q) {
            match self.scene {
                WALL => self.ground_kind = (self.ground_kind + 1) % 3,
                BUBBLES => self.jet_on = !self.jet_on,
                _ => {}
            }
        }

        let up_down = f32::from(u8::from(ctx.input.is_key_down(KeyCode::Up)))
            - f32::from(u8::from(ctx.input.is_key_down(KeyCode::Down)));
        if up_down != 0.0 {
            self.flyer_speed = (self.flyer_speed + up_down * 24.0 * dt).clamp(8.0, 75.0);
        }

        let drag = ctx.input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.05, 1.42);
        let max_d = if self.scene == THUNDER { 900.0 } else { 35.0 };
        self.distance = (self.distance - ctx.input.scroll_delta() * 0.06 * self.distance).clamp(1.4, max_d);
    }

    pub fn step_scene(&mut self, stage: &mut SoundStage, dt: f32) {
        self.time += dt;
        for g in &mut self.bar_glow {
            *g = (*g - dt * 1.6).max(0.0);
        }
        for f in &mut self.lightning.flashes {
            f.age += dt;
        }
        self.lightning.flashes.retain(|f| f.age < 30.0);
        for r in &mut self.rings {
            r.age += dt;
        }
        self.rings.retain(|r| r.age * r.speed < r.max_radius);

        match self.scene {
            CHIMES => {
                stage.medium.ground_resistivity = ground_resistivity::ROCK;
                stage.obstacles.clear();
                if let Some((idx, wait)) = &mut self.sweep_next {
                    *wait -= dt;
                    if *wait <= 0.0 {
                        let current = *idx;
                        self.strike_bar(current, stage);
                        if current + 1 < BARS.len() {
                            self.sweep_next = Some((current + 1, 0.24));
                        } else {
                            self.sweep_next = None;
                        }
                    }
                }
            }
            WALL => {
                stage.medium.ground_resistivity = [
                    ground_resistivity::ROCK,
                    ground_resistivity::GRASS,
                    ground_resistivity::FRESH_SNOW,
                ][self.ground_kind];
                stage.obstacles.clear();
                if self.wall_up {
                    stage.obstacles.push(AcousticObstacle::Box {
                        center: Vec3::new(0.0, 1.6, 0.0),
                        half: Vec3::new(2.8, 1.6, 0.22),
                    });
                }
                let src = Vec3::new(0.0, 1.1, -3.6);
                stage.set_emitter(
                    EmitterId(801),
                    src + Vec3::X * 0.9,
                    Vec3::ZERO,
                    0.0,
                    ContinuousKind::Fire {
                        heat_power_w: 45_000.0,
                        pyrolysis_crackle: 1.3,
                        steam_kg_s: 0.0005,
                        whirl_spin: 0.0,
                    },
                );
                self.bell_timer -= dt;
                if self.bell_timer <= 0.0 {
                    self.bell_timer = 1.35;
                    let bell = ModalBody::plate(0.32, 0.28, 0.014, AcousticMaterial::COPPER);
                    let hit = hertz_impact(0.35, 0.02, &AcousticMaterial::ALLOY_STEEL, Some((bell.mass, bell.radius)), &AcousticMaterial::COPPER, 3.2);
                    stage.emit_impact(src - Vec3::X * 0.6, Vec3::ZERO, &bell, &hit, 0.29);
                    self.rings.push(WaveRing {
                        origin: Vec3::new(src.x - 0.6, 0.03, src.z),
                        age: 0.0,
                        max_radius: 16.0,
                        speed: stage.medium.speed_of_sound(),
                        color: [0.95, 0.62, 0.30],
                    });
                }
            }
            DOPPLER => {
                stage.obstacles.clear();
                stage.medium.ground_resistivity = ground_resistivity::GRASS;
                let rx = 18.0_f32;
                let rz = 3.2_f32;
                let omega = self.flyer_speed / 12.5;
                self.flyer_phase += omega * dt;
                let pos = Vec3::new(rx * self.flyer_phase.cos(), 1.6, rz * self.flyer_phase.sin());
                let vel = Vec3::new(-rx * omega * self.flyer_phase.sin(), 0.0, rz * omega * self.flyer_phase.cos());
                stage.set_emitter(
                    EmitterId(810),
                    pos,
                    vel,
                    0.0,
                    ContinuousKind::Aero {
                        wind_speed: vel.length().max(4.0),
                        cylinder_diameter: 0.016,
                        foliage_activity: 0.0,
                    },
                );
                if let Some(cp) = &mut self.counter_phase {
                    *cp -= omega * 0.85 * dt;
                    let cpos = Vec3::new(rx * cp.cos(), 2.1, -rz * cp.sin());
                    let cvel = Vec3::new(-rx * omega * 0.85 * cp.sin(), 0.0, -rz * omega * 0.85 * cp.cos());
                    stage.set_emitter(
                        EmitterId(811),
                        cpos,
                        cvel,
                        0.0,
                        ContinuousKind::Aero {
                            wind_speed: cvel.length().max(4.0),
                            cylinder_diameter: 0.024,
                            foliage_activity: 0.0,
                        },
                    );
                }
            }
            BUBBLES => {
                if self.jet_on && !self.world.waters.is_empty() {
                    self.world.waters[0].pour(
                        Vec3::new(-0.88, 1.22, 0.0),
                        Vec3::new(2.4, -0.6, 0.0),
                        0.036,
                        dt,
                    );
                }
                self.world.step(f64::from(dt));
                self.ear.listen_world(stage, &mut self.world, dt);
            }
            _ => {
                stage.obstacles.clear();
                stage.medium.ground_resistivity = ground_resistivity::WET_SOIL;
            }
        }
    }

    fn shape_id(&mut self, ctx: &mut AppContext, shape: &Shape) -> usize {
        *self
            .shapes
            .entry(format!("{shape:?}"))
            .or_insert_with(|| ctx.register_human_mesh(&shape_mesh(shape)))
    }
}

fn plain_vertex(p: [f32; 3], n: [f32; 3], c: [f32; 3]) -> SkinnedVertex {
    SkinnedVertex {
        position: p,
        normal: n,
        tangent: [c[0], c[1], c[2], 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

fn ground_plane(size: f32) -> HumanMeshData {
    let v = [
        plain_vertex([-size, 0.0, -size], [0.0, 1.0, 0.0], [1.0; 3]),
        plain_vertex([-size, 0.0, size], [0.0, 1.0, 0.0], [1.0; 3]),
        plain_vertex([size, 0.0, size], [0.0, 1.0, 0.0], [1.0; 3]),
        plain_vertex([size, 0.0, -size], [0.0, 1.0, 0.0], [1.0; 3]),
    ];
    HumanMeshData { vertices: v.to_vec(), indices: vec![0, 1, 2, 0, 2, 3] }
}

fn rings_mesh(rings: &[WaveRing]) -> HumanMeshData {
    if rings.is_empty() {
        return HumanMeshData {
            vertices: vec![plain_vertex([0.0; 3], [0.0, 1.0, 0.0], [0.0; 3])],
            indices: vec![0, 0, 0],
        };
    }
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let segs = 48_usize;
    for r in rings {
        let radius = r.age * r.speed;
        let fade = (1.0 - radius / r.max_radius).clamp(0.0, 1.0);
        let thick = (0.045 + 0.008 * radius).min(14.0);
        let col = [r.color[0] * fade, r.color[1] * fade, r.color[2] * fade];
        let base = mesh.vertices.len() as u32;
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let dir = Vec3::new(c, 0.0, s);
            let inner = r.origin + dir * (radius - thick * 0.5).max(0.01);
            let outer = r.origin + dir * (radius + thick * 0.5);
            mesh.vertices.push(plain_vertex(inner.to_array(), [0.0, 1.0, 0.0], col));
            mesh.vertices.push(plain_vertex(outer.to_array(), [0.0, 1.0, 0.0], col));
        }
        for i in 0..segs as u32 {
            let k = base + 2 * i;
            mesh.indices.extend([k, k + 1, k + 2, k + 2, k + 1, k + 3]);
        }
    }
    mesh
}

impl Game for SoundLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.08;
        ctx.camera.far = 12_000.0;
        ctx.camera.fov_y_radians = 42.0_f32.to_radians();
        self.floor_mesh = ctx.register_human_mesh(&ground_plane(2500.0));
        let empty = rings_mesh(&[]);
        self.water_mesh = ctx.register_human_mesh(&empty);
        self.ring_mesh = ctx.register_human_mesh(&empty);
        self.bolt_mesh = ctx.register_human_mesh(&empty);

        ctx.audio.with_stage(|s| self.build(s));
        for _ in 0..self.skip {
            ctx.audio.with_stage(|s| self.step_scene(s, 1.0 / 60.0));
        }
        ab_engine::log::info!(
            "SoundLab ready | 1-5/Tab: scene | Space: act | E: heat/far-bolt | Q: ground/jet | Up/Down: speed | M: mute | R: restart"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.frame += 1;
        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        ctx.camera.eye.y = ctx.camera.eye.y.max(0.35);

        ctx.audio.with_stage(|stage| self.step_scene(stage, dt));

        let stormy = self.scene == THUNDER;
        let sun = if stormy {
            Vec3::new(-0.45, 0.12, -0.88).normalize()
        } else {
            Vec3::new(-0.48, 0.62, 0.62).normalize()
        };
        let ground_rgb = match (self.scene, self.ground_kind) {
            (WALL, 0) | (CHIMES, _) | (BUBBLES, _) => Vec3::new(0.14, 0.145, 0.155),
            (WALL, 2) => Vec3::new(0.76, 0.80, 0.86),
            (THUNDER, _) => Vec3::new(0.06, 0.07, 0.05),
            _ => Vec3::new(0.11, 0.145, 0.065),
        };
        let flash_glow = self
            .lightning
            .flashes
            .iter()
            .map(ab_engine::physics::lightning::Flash::light)
            .fold(0.0_f32, f32::max);
        let air = Atmosphere {
            sun,
            haze: if stormy { 4.5e-5 } else { 1.5e-5 },
            intensity: if stormy { 0.85 + 6.0 * flash_glow } else { 4.4 },
        };
        let mut sky = sky_settings(air, 0.0, self.time);
        sky.ground = Some(ground_rgb);
        ctx.set_clouds(None);
        ctx.set_sky(Some(sky));

        let extent = if stormy { 450.0 } else { 12.0 };
        let mut rig = HumanLightRig {
            shadow_focus: self.focus,
            shadow_extent: extent,
            ..air.light_rig(ground_rgb)
        };
        if self.scene == WALL {
            rig = rig.with_flames(Vec3::new(0.9, 1.1, -3.6), 1.4, 0.35, self.time);
        }
        ctx.set_human_light_rig(rig);

        // Ground & expanding wavefront rings
        ctx.submit_human_draw(HumanDrawCall {
            mesh_id: self.floor_mesh,
            model: Mat4::IDENTITY,
            material: HumanMaterial::soil(ground_rgb.to_array(), if self.scene == WALL && self.ground_kind == 2 { 0.55 } else { 0.85 }),
            bone_matrices: Vec::new(),
        });
        ctx.replace_human_mesh(self.ring_mesh, rings_mesh(&self.rings));
        if !self.rings.is_empty() {
            ctx.submit_human_draw(HumanDrawCall {
                mesh_id: self.ring_mesh,
                model: Mat4::IDENTITY,
                material: HumanMaterial::debug_solid(),
                bone_matrices: Vec::new(),
            });
        }

        match self.scene {
            CHIMES => {
                let stand = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(2.1, 0.04, 0.06) });
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: stand,
                    model: Mat4::from_translation(Vec3::new(0.0, 1.72, 0.0)),
                    material: HumanMaterial::standard([0.16, 0.17, 0.20, 1.0]),
                    bone_matrices: Vec::new(),
                });
                for (i, spec) in BARS.iter().enumerate() {
                    let x = (i as f32 - 3.5) * 0.46;
                    let bar_id = self.shape_id(
                        ctx,
                        &Shape::Cuboid {
                            half: DVec3::new(f64::from(spec.thick * 0.7), f64::from(spec.length * 0.5), f64::from(spec.thick * 0.5)),
                        },
                    );
                    let glow = self.bar_glow[i];
                    let material = if spec.metal {
                        let mut m = HumanMaterial::metal(
                            [
                                (spec.color[0] + 0.35 * glow).min(1.0),
                                (spec.color[1] + if self.heated { 0.12 } else { 0.25 } * glow).min(1.0),
                                (spec.color[2] + if self.heated { 0.0 } else { 0.25 } * glow).min(1.0),
                            ],
                            0.30,
                        );
                        if self.heated {
                            m.base_color = [0.95, 0.32, 0.06, 1.0];
                        }
                        m
                    } else {
                        HumanMaterial::standard([
                            (spec.color[0] + 0.2 * glow).min(1.0),
                            (spec.color[1] + 0.18 * glow).min(1.0),
                            (spec.color[2] + 0.12 * glow).min(1.0),
                            1.0,
                        ])
                    };
                    let swing = glow * 0.08 * (self.time * 28.0 + i as f32).sin();
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id: bar_id,
                        model: Mat4::from_translation(Vec3::new(x, 1.05, 0.0)) * Mat4::from_rotation_x(swing),
                        material,
                        bone_matrices: Vec::new(),
                    });
                }
            }
            WALL => {
                if self.wall_up {
                    let wall_id = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(2.8, 1.6, 0.22) });
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id: wall_id,
                        model: Mat4::from_translation(Vec3::new(0.0, 1.6, 0.0)),
                        material: HumanMaterial::standard([0.36, 0.34, 0.31, 1.0]),
                        bone_matrices: Vec::new(),
                    });
                }
                let bell_id = self.shape_id(ctx, &Shape::Sphere { radius: 0.22 });
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: bell_id,
                    model: Mat4::from_translation(Vec3::new(-0.6, 1.1, -3.6)),
                    material: HumanMaterial::metal([0.92, 0.54, 0.32], 0.24),
                    bone_matrices: Vec::new(),
                });
                let brazier_id = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(0.32, 0.45, 0.32) });
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: brazier_id,
                    model: Mat4::from_translation(Vec3::new(0.9, 0.45, -3.6)),
                    material: HumanMaterial::standard([0.95, 0.38, 0.06, 1.0]),
                    bone_matrices: Vec::new(),
                });
            }
            DOPPLER => {
                let rx = 18.0_f32;
                let rz = 3.2_f32;
                let orb_id = self.shape_id(ctx, &Shape::Capsule { half_length: 0.35, radius: 0.16 });
                let pos = Vec3::new(rx * self.flyer_phase.cos(), 1.6, rz * self.flyer_phase.sin());
                let heading = (-rx * self.flyer_phase.sin()).atan2(rz * self.flyer_phase.cos());
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: orb_id,
                    model: Mat4::from_rotation_translation(
                        Quat::from_rotation_y(heading) * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                        pos,
                    ),
                    material: HumanMaterial::metal([0.85, 0.25, 0.12], 0.22),
                    bone_matrices: Vec::new(),
                });
                if let Some(cp) = self.counter_phase {
                    let cpos = Vec3::new(rx * cp.cos(), 2.1, -rz * cp.sin());
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id: orb_id,
                        model: Mat4::from_translation(cpos),
                        material: HumanMaterial::metal([0.22, 0.68, 0.92], 0.22),
                        bone_matrices: Vec::new(),
                    });
                }
            }
            BUBBLES => {
                for idx in 5..self.world.rigid.bodies.len() {
                    let shape = self.world.rigid.bodies[idx].shape.clone();
                    let id = self.shape_id(ctx, &shape);
                    let b = &self.world.rigid.bodies[idx];
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id: id,
                        model: Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3()),
                        material: HumanMaterial::metal(b.metal.color, 0.28),
                        bone_matrices: Vec::new(),
                    });
                }
                if let Some(water) = self.world.waters.first() {
                    ctx.replace_human_mesh(self.water_mesh, water_mesh(water, ctx.camera.eye));
                    let horizon = air.horizon_on_screen(self.focus - ctx.camera.eye, 1.05).to_array();
                    ctx.submit_human_draw(HumanDrawCall {
                        mesh_id: self.water_mesh,
                        model: Mat4::IDENTITY,
                        material: HumanMaterial::water([0.02, 0.08, 0.11], 0.25, 0.08, self.time, horizon, 0.002),
                        bone_matrices: Vec::new(),
                    });
                }
            }
            _ => {
                let bolts = lightning_mesh(ctx.camera.eye, &self.lightning.flashes);
                ctx.replace_human_mesh(self.bolt_mesh, bolts);
                ctx.submit_human_draw(HumanDrawCall {
                    mesh_id: self.bolt_mesh,
                    model: Mat4::IDENTITY,
                    material: HumanMaterial::debug_solid(),
                    bone_matrices: Vec::new(),
                });
            }
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Sound Lab (1-5: scene | Space: act | E: heat/bolt | Q: ground/jet | M: mute)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.03, 0.04, 0.07, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), SoundLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), SoundLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sound_lab_scene_synthesizes_clean_spatial_audio() {
        for scene in 0..SCENES {
            let mut game = SoundLabGame::default().with_state(scene, 0);
            let mut stage = SoundStage::new(24_000.0);
            game.build(&mut stage);
            let mut stereo = vec![0.0_f32; 400 * 2];
            let mut max_rms = 0.0_f32;
            let steps = if scene == THUNDER { 90 } else { 40 };
            for _ in 0..steps {
                game.step_scene(&mut stage, 1.0 / 60.0);
                stage.render_stereo(&mut stereo);
                assert!(stereo.iter().all(|s| s.is_finite()), "scene {scene} produced NaN/Inf");
                max_rms = max_rms.max(stage.rms_level());
            }
            assert!(max_rms > 1e-5, "scene {scene} ({}) was unexpectedly silent: {max_rms}", TITLES[scene]);
        }
    }
}
