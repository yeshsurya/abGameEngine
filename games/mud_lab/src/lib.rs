//! `mud_lab` — soil that soaks, bears, slides, flows and washes away.
//!
//! - `1` to `5` or `Tab`: choose the scene
//!   1. sand, loam, silt and clay side by side in the rain, with the same weights on each
//!   2. a narrow and a wide wheel roll to and fro on wet loam
//!   3. a hillside that soaks until it slides onto crates
//!   4. a stream that cuts its bed and fills a pond with silt
//!   5. three heaps of mud: a little water makes a great difference
//! - `Q`    : rain on or off
//! - `Space`: drop stones (1), press the wheels down harder (2), a cloudburst (3), a flood (4), new heaps (5)
//! - `W` `S`: rain, soaking and drying run faster or slower
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom

use ab_engine::clouds::sky_settings;
use ab_engine::ground::{ground_draw, ground_mesh};
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::ground::{Ground, CLAY, LOAM, SAND, SILT};
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::plants::GrassLook;
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_engine::timber::empty_mesh;
use std::collections::HashMap;

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = ["soils", "ruts", "landslide", "stream", "heaps"];
const SOILS: usize = 0;
const RUTS: usize = 1;
const SLOPE: usize = 2;
const STREAM: usize = 3;
const HEAPS: usize = 4;
const FINE: bool = cfg!(not(target_arch = "wasm32"));
const STONE: [f32; 3] = [0.27, 0.26, 0.245];
const CRATE: [f32; 3] = [0.42, 0.28, 0.15];
const STEEL: [f32; 3] = [0.42, 0.43, 0.45];
/// Solids by volume in the three heaps.
const HEAPED: [f32; 3] = [0.36, 0.43, 0.49];

struct Thing {
    body: usize,
    color: [f32; 3],
    metal: bool,
}

pub struct MudLabGame {
    scene: usize,
    world: PhysicsWorld,
    things: Vec<Thing>,
    /// Way in which each wheel rolls now.
    wheels: Vec<(usize, f64)>,
    raining: bool,
    /// Rain when it rains, mm/h.
    strength: f32,
    /// Water that a spring gives, m^3/s.
    spring: f32,
    flood: f32,
    pressed: f64,
    time: f32,
    frame: u32,
    seed: u32,
    start: Vec<f32>,
    ground: usize,
    plain: usize,
    drops: usize,
    shapes: HashMap<String, usize>,
    sward: Sward,
    skip: u32,
    fixed_look: Option<[f32; 3]>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for MudLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            things: Vec::new(),
            wheels: Vec::new(),
            raining: true,
            strength: 30.0,
            spring: 0.0,
            flood: 0.0,
            pressed: 1.0,
            time: 0.0,
            frame: 0,
            seed: 7,
            start: Vec::new(),
            ground: 0,
            plain: 0,
            drops: 0,
            shapes: HashMap::new(),
            sward: Sward { green: 90.0, straw: 20.0, ..Default::default() },
            skip: 0,
            fixed_look: None,
            yaw: 0.0,
            pitch: 0.5,
            distance: 8.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

/// Gentle bumps, m.
fn bumps(x: f32, z: f32) -> f32 {
    0.5 * (x * 1.7 + 0.6).sin() * (z * 2.1).cos() + 0.3 * (x * 3.9 + z * 2.3).sin() + 0.2 * (z * 5.3 - x * 4.1 + 1.0).cos()
}

impl MudLabGame {
    /// Starts in a scene after some seconds; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, skip: u32, look: Option<[f32; 3]>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = skip;
        self.fixed_look = look;
        self
    }

    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1 << 24) as f32
    }

    fn put(&mut self, shape: Shape, density: f64, at: DVec3, turn: DQuat, color: [f32; 3], metal: bool) -> usize {
        let body = self.world.add_body(RigidBody::new(shape, MILD_STEEL, at, turn).with_density(density));
        self.things.push(Thing { body, color, metal });
        body
    }

    fn block(&mut self, half: DVec3, density: f64, at: DVec3, turn: f64, color: [f32; 3], metal: bool) -> usize {
        self.put(Shape::Cuboid { half }, density, at, DQuat::from_rotation_y(turn), color, metal)
    }

    fn rock(&mut self, size: f64, at: DVec3) {
        let points: Vec<DVec3> = (0..18)
            .map(|_| {
                let v = DVec3::new(f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5).normalize_or(DVec3::Y);
                v * DVec3::new(1.1, 0.85, 1.0) * size * (0.9 + 0.1 * f64::from(self.random()))
            })
            .collect();
        if let Some(hull) = ConvexHull::new(&points) {
            self.put(Shape::Hull(hull), 2600.0, at, DQuat::IDENTITY, STONE, false);
        }
    }

    fn build(&mut self) {
        self.things.clear();
        self.wheels.clear();
        (self.seed, self.spring, self.flood, self.pressed) = (7, 0.0, 0.0, 1.0);
        let coarse = if FINE { 1 } else { 2 };
        let grid = |wide: f32, long: f32, cell: f32| {
            let cell = cell * coarse as f32;
            ([-wide / 2.0, -long / 2.0], cell, [(wide / cell).round() as usize, (long / cell).round() as usize])
        };
        let skip = std::mem::take(&mut self.skip);
        match self.scene {
            SOILS => {
                let (corner, cell, count) = grid(8.0, 4.4, 0.05);
                let mut g = Ground::new(corner, cell, count, SAND, 0.3, |x, z| (0.018 * bumps(x, z), 0.8));
                g.soils = vec![SAND, LOAM, SILT, CLAY];
                g.lay(|x, _| (((x + 4.0) / 2.0) as u8).min(3));
                g.haste = 60.0;
                self.world = PhysicsWorld::with_ground(g);
                for k in 0..4 {
                    let x = f64::from(k) * 2.0 - 3.0;
                    // 14 kPa, as below a horse; 2 kPa, as below a crate.
                    self.block(DVec3::new(0.16, 0.16, 0.16), 4400.0, DVec3::new(x - 0.35, 0.19, 0.5), 0.2, STEEL, true);
                    self.block(DVec3::new(0.25, 0.20, 0.25), 500.0, DVec3::new(x + 0.35, 0.23, -0.6), -0.3, CRATE, false);
                }
                (self.raining, self.strength) = (true, 25.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.25, 0.50, 7.6, Vec3::new(0.0, 0.0, 0.1));
            }
            RUTS => {
                let (corner, cell, count) = grid(9.0, 4.0, 0.05);
                let mut g = Ground::new(corner, cell, count, LOAM, 0.80, |x, z| (0.02 * bumps(x, z), 0.8));
                g.haste = 30.0;
                self.world = PhysicsWorld::with_ground(g);
                for (z, half, r) in [(-0.7, 0.04, 0.42), (0.7, 0.14, 0.36)] {
                    let hull = ConvexHull::cylinder(r, half, 28).expect("a cylinder has a hull");
                    // Both weigh the same.
                    let mass: f64 = 95.0;
                    let density = mass / (std::f64::consts::PI * r * r * 2.0 * half);
                    let b = self.put(Shape::Hull(hull), density, DVec3::new(-3.4, r + 0.03, z), DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2), [0.05, 0.05, 0.052], false);
                    self.wheels.push((b, 1.0));
                }
                (self.raining, self.strength) = (false, 25.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.5, 0.38, 5.6, Vec3::new(0.0, 0.0, 0.0));
            }
            SLOPE => {
                let (corner, cell, count) = grid(16.0, 9.0, 0.1);
                let shape = |x: f32, z: f32| {
                    let up = ((1.0 - x) / 7.0).clamp(0.0, 1.0);
                    // A hollow gathers water in the middle.
                    let hollow = (-(z / 1.8).powi(2)).exp();
                    (3.9 * up * up * (3.0 - 2.0 * up) + 0.05 * bumps(x, z) - 0.35 * hollow * (up * (1.0 - up) * 4.0), 0.55 + 0.35 * hollow)
                };
                let mut g = Ground::new(corner, cell, count, SILT, 0.72, shape);
                g.haste = 240.0;
                g.open = [false, true, true, true];
                self.world = PhysicsWorld::with_ground(g);
                for (x, z, s) in [(2.6, -0.9, 0.3), (2.9, 0.1, 0.34), (2.5, 1.1, 0.28), (3.8, -0.4, 0.3), (3.7, 0.9, 0.32)] {
                    self.block(DVec3::splat(s), 330.0, DVec3::new(x, s + 0.06, z), f64::from(self.seed % 7), CRATE, false);
                }
                self.rock(0.32, DVec3::new(1.9, 0.45, 2.4));
                (self.raining, self.strength) = (true, 22.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.85, 0.34, 13.5, Vec3::new(-0.6, 0.9, 0.0));
            }
            STREAM => {
                let (corner, cell, count) = grid(14.0, 7.0, 0.1);
                let shape = |x: f32, z: f32| {
                    let run = if x < 2.5 { 0.10 * (2.5 - x) } else { -0.30 * ((x - 2.5) / 0.5).min(1.0) };
                    let bend = 0.7 * (x * 0.9).sin();
                    (run + 0.05 * (z - bend).abs().min(2.5) + 0.03 * bumps(x, z) + if x > 6.7 { 0.30 } else { 0.0 }, 1.0)
                };
                let mut g = Ground::new(corner, cell, count, SILT, 0.97, shape);
                g.wear_more = 12.0;
                g.open = [false, true, false, false];
                self.world = PhysicsWorld::with_ground(g);
                self.spring = 0.006;
                for (x, z, s) in [(-3.0, 0.9, 0.22), (-0.6, -0.9, 0.26), (1.2, 1.3, 0.2)] {
                    self.rock(s, DVec3::new(x, 0.1 * (2.5 - x) + s, z));
                }
                (self.raining, self.strength) = (false, 40.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.35, 0.50, 10.5, Vec3::new(0.6, 0.0, 0.0));
            }
            _ => {
                let (corner, cell, count) = grid(9.0, 4.0, 0.05);
                let mut g = Ground::new(corner, cell, count, CLAY, 0.6, |_, _| (0.0, 0.5));
                g.haste = 1.0;
                self.world = PhysicsWorld::with_ground(g);
                self.heap();
                (self.raining, self.strength) = (false, 25.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.0, 0.42, 6.6, Vec3::new(0.0, 0.05, 0.1));
            }
        }
        if let Some(look) = self.fixed_look {
            [self.yaw, self.pitch, self.distance] = look;
        }
        self.start = self.soil().columns.iter().map(|c| c.top).collect();
        for _ in 0..skip * 60 {
            self.simulate(1.0 / 60.0);
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn soil(&self) -> &Ground {
        self.world.ground.as_ref().expect("every scene has ground")
    }

    /// Three buckets of mud, turned over.
    fn heap(&mut self) {
        if let Some(g) = &mut self.world.ground {
            for c in &mut g.columns {
                (c.flow, c.silt) = (0.0, 0.0);
            }
            for (k, share) in HEAPED.into_iter().enumerate() {
                g.pour(k as f32 * 2.8 - 2.8, 0.0, 0.26, 0.42, share);
            }
        }
    }

    fn act(&mut self) {
        match self.scene {
            SOILS if self.things.len() < 32 => {
                for k in 0..4 {
                    let (a, b) = (f64::from(self.random()), f64::from(self.random()));
                    self.rock(0.10, DVec3::new(f64::from(k) * 2.0 - 3.0 + 0.8 * (a - 0.5), 2.5, 1.2 + 0.6 * (b - 0.5)));
                }
            }
            RUTS => self.pressed = if self.pressed > 2.0 { 1.0 } else { self.pressed + 0.75 },
            SLOPE => {
                self.raining = true;
                self.strength = if self.strength < 40.0 { 60.0 } else { 22.0 };
            }
            STREAM => self.flood = 8.0,
            HEAPS => self.heap(),
            _ => {}
        }
    }

    fn handle_input(&mut self, ctx: &AppContext, dt: f32) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5];
        let mut chosen = keys.iter().position(|k| input.is_key_just_pressed(*k));
        if input.is_key_just_pressed(KeyCode::Tab) {
            chosen = Some((self.scene + 1) % SCENES);
        }
        if input.is_key_just_pressed(KeyCode::R) {
            chosen = Some(self.scene);
        }
        if input.is_key_just_pressed(KeyCode::Space) {
            self.act();
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            self.raining = !self.raining;
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        if let Some(g) = &mut self.world.ground {
            g.haste = (g.haste * (1.0 + (held(KeyCode::W) - held(KeyCode::S)) * dt)).clamp(1.0, 600.0);
        }
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.05, 1.45);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(1.0, 40.0);
    }

    fn simulate(&mut self, dt: f64) {
        self.time += dt as f32;
        let Some(g) = &mut self.world.ground else { return };
        (g.rain, g.drying) = if self.raining { (self.strength, 0.0) } else { (0.0, 5.0) };
        if self.spring > 0.0 {
            self.flood = (self.flood - dt as f32).max(0.0);
            let gives = self.spring * if self.flood > 0.0 { 5.0 } else { 1.0 };
            let [n, m] = g.count;
            // The spring rises where the valley is lowest.
            let from: Vec<usize> = (0..m).filter(|k| (g.place(k * n)[1] - 0.7 * (-6.95_f32 * 0.9).sin()).abs() < 0.3).map(|k| k * n).collect();
            let each = gives * dt as f32 / (g.cell * g.cell * from.len() as f32);
            for i in from {
                g.columns[i].flow += each;
            }
        }
        for (b, way) in &mut self.wheels {
            let body = &mut self.world.rigid.bodies[*b];
            if body.position.x * *way > 3.3 {
                *way = -*way;
            }
            body.wake();
            // Someone pulls the axle at a walk, as hard as a pony can, and presses on it. The wheel turns by itself.
            body.spin = DVec3::new(0.0, 0.0, body.spin.z);
            body.velocity.z = 0.0;
            let pull = ((*way * 0.9 - body.velocity.x) * body.mass * 6.0).clamp(-700.0, 700.0);
            let load = (self.pressed - 1.0) * body.mass * 9.81;
            let at = body.position;
            body.push(DVec3::new(pull, -load, 0.0) * dt, at);
        }
        self.world.step(dt);
    }

    /// Everything of note in a line.
    pub fn describe(&self) -> String {
        let g = self.soil();
        let water: f32 = g.columns.iter().map(|c| c.flow).sum::<f32>() * g.cell * g.cell;
        let common = format!("{}{:.0} mm/h of rain, clock x{:.0}, {:.0} l on the ground", if self.raining { "" } else { "no rain; " }, g.rain, g.haste, water * 1000.0);
        let down = |b: usize, half: f64| {
            let p = self.world.rigid.bodies[self.things[b].body].position;
            (half - p.y) * 1000.0
        };
        match self.scene {
            SOILS => {
                let one = |k: usize| {
                    let s = &g.soils[k];
                    let i = g.slot(k as f32 * 2.0 - 3.0, 1.8).unwrap_or(0);
                    let c = &g.columns[i];
                    format!("{}: {:.0} % full, bears {:.0} kPa, steel {:.0} mm down, crate {:.0}", s.name, c.wet * 100.0, s.bears(c.wet, 0.32, 0.0) / 1000.0, down(2 * k, 0.16), down(2 * k + 1, 0.20))
                };
                format!("{common} | {}", (0..4).map(one).collect::<Vec<_>>().join(" | "))
            }
            RUTS => {
                let rut = |z: f32| g.columns.iter().enumerate().filter(|(i, _)| (g.place(*i)[1] - z).abs() < 0.04 && g.place(*i)[0].abs() < 2.0).map(|(i, c)| self.start[i] - c.top).fold(0.0, f32::max);
                format!("{common} | deepest rut: narrow wheel {:.0} mm, wide {:.0} mm", rut(-0.7) * 1000.0, rut(0.7) * 1000.0)
            }
            SLOPE => {
                let slid: f32 = g.columns.iter().zip(&self.start).map(|(c, s)| (s - c.top).max(0.0)).sum::<f32>() * g.cell * g.cell;
                let up: Vec<f32> = g.columns.iter().zip(&self.start).filter(|(_, s)| **s > 0.8).map(|(c, _)| c.wet * (c.reach / (c.top - c.rock).max(0.05)).min(1.0)).collect();
                let quick = (0..g.columns.len()).map(|i| g.speed(i)).map(|[u, v]| u.hypot(v)).fold(0.0, f32::max);
                format!("{common} | {:.0} % of the hill is soaked, {slid:.1} m3 have slid, up to {quick:.1} m/s", 100.0 * up.iter().sum::<f32>() / up.len().max(1) as f32)
            }
            STREAM => {
                let cut = g.columns.iter().zip(&self.start).map(|(c, s)| s - c.top).fold(0.0, f32::max);
                let brown = (0..g.columns.len()).filter(|i| g.columns[*i].flow > 0.01 && (g.place(*i)[0] - 1.5).abs() < 0.2).map(|i| g.columns[i].share()).fold(0.0, f32::max);
                format!("{common} | {:.0} l/s, cut {:.0} mm deep, {:.1} g/l of soil in the stream", self.spring * 1000.0 * if self.flood > 0.0 { 5.0 } else { 1.0 }, cut * 1000.0, brown * 2650.0)
            }
            _ => {
                let one = |k: usize| {
                    let x = k as f32 * 2.8 - 2.8;
                    let here = |i: &usize| (g.place(*i)[0] - x).abs() < 1.4 && g.columns[*i].flow > 0.005;
                    let (mut wide, mut high) = (0.0_f32, 0.0_f32);
                    for i in (0..g.columns.len()).filter(here) {
                        wide = wide.max((g.place(i)[0] - x).hypot(g.place(i)[1]) * 2.0);
                        high = high.max(g.columns[i].flow);
                    }
                    format!("{:.0} % soil: {:.2} m wide, {:.0} mm high", HEAPED[k] * 100.0, wide, high * 1000.0)
                };
                format!("{common} | {}", (0..3).map(one).collect::<Vec<_>>().join(", "))
            }
        }
    }
}

fn quad(corners: [Vec3; 4], color: Vec3, mesh: &mut HumanMeshData) {
    let base = mesh.vertices.len() as u32;
    for p in corners {
        mesh.vertices.push(SkinnedVertex { position: p.to_array(), normal: [0.0, 1.0, 0.0], tangent: [color.x, color.y, color.z, 1.0], uv: [p.x, p.z], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
}

impl Game for MudLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.05;
        ctx.camera.far = 900.0;
        ctx.camera.fov_y_radians = 44_f32.to_radians();
        let nothing = empty_mesh();
        [self.ground, self.drops] = [0; 2].map(|_| ctx.register_human_mesh(&nothing));
        let mut plain = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
        let s = 700.0;
        quad([Vec3::new(-s, 0.0, -s), Vec3::new(-s, 0.0, s), Vec3::new(s, 0.0, s), Vec3::new(s, 0.0, -s)], Vec3::X, &mut plain);
        self.plain = ctx.register_human_mesh(&plain);
        self.build();
        ab_engine::log::info!("MudLab ready | 1-5/Tab: scene | Space: act | Q: rain | W/S: clock | R: restart");
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.simulate(f64::from(dt));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
        });
        self.frame += 1;
        if self.frame % 300 == 0 {
            ab_engine::log::info!("{}", self.describe());
        }
        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        let eye = ctx.camera.eye;
        let sun = if self.scene == SLOPE { Vec3::new(0.62, 0.55, 0.60) } else { Vec3::new(-0.62, 0.50, 0.42) }.normalize();
        let grey = if self.raining { 0.55 } else { 0.0 };
        let air = Atmosphere { sun, haze: 1.6e-5 + 5e-5 * grey, intensity: 4.6 * (1.0 - 0.45 * grey) };
        let look = GrassLook::default();
        let far = look.from_afar(&self.sward);
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = Some(far);
        ctx.set_clouds(None);
        ctx.set_sky(Some(settings));
        let extent = [4.6, 4.2, 8.0, 7.5, 4.6][self.scene];
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..air.light_rig(far) });

        let g = self.world.ground.as_ref().expect("every scene has ground");
        let base = match self.scene {
            SLOPE => -0.06,
            STREAM => -0.02,
            _ => -0.03,
        };
        ctx.replace_human_mesh(self.ground, ground_mesh(g, Some(base - 0.7)));
        let mut draws = vec![ground_draw(self.ground, self.time)];
        // The plain leaves out nothing: soft ground lies on top, except where it is dug out.
        let plain = Mat4::from_translation(Vec3::Y * (base - 0.65));
        draws.push(HumanDrawCall { mesh_id: self.plain, model: plain, material: HumanMaterial::soil((far * 0.9).to_array(), 0.85), bone_matrices: Vec::new() });
        for t in &self.things {
            let b = &self.world.rigid.bodies[t.body];
            let id = *self.shapes.entry(format!("{:?}", b.shape)).or_insert_with(|| ctx.register_human_mesh(&shape_mesh(&b.shape)));
            let material = if t.metal { HumanMaterial::metal(t.color, 0.42) } else { HumanMaterial::soil(t.color, 0.85) };
            draws.push(HumanDrawCall { mesh_id: id, model: Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3()), material, bone_matrices: Vec::new() });
        }
        if self.raining {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let size = (self.distance * 0.9).max(3.0);
            let side = (ctx.camera.target - eye).cross(Vec3::Y).normalize_or(Vec3::X);
            for i in 0..500_u32 {
                let r = |k: u32| {
                    let h = (i * 4 + k).wrapping_mul(374_761_393);
                    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
                };
                let y = (r(3) - self.time * 8.0 / size).rem_euclid(1.0) * size;
                let p = Vec3::new((r(1) - 0.5) * size, y, (r(2) - 0.5) * size) + self.focus.with_y(0.0).lerp(eye.with_y(0.0), 0.4);
                let (a, b) = (side * 0.0007 * (0.4 + self.distance * 0.12), Vec3::Y * 0.10);
                quad([p - a - b, p + a - b, p + a + b, p - a + b], Vec3::splat(0.38), &mut m);
            }
            let toward = (eye - ctx.camera.target).normalize_or(Vec3::Z).to_array();
            m.vertices.iter_mut().for_each(|v| v.normal = toward);
            ctx.replace_human_mesh(self.drops, m);
            draws.push(HumanDrawCall { mesh_id: self.drops, model: Mat4::IDENTITY, material: HumanMaterial::debug_solid(), bone_matrices: Vec::new() });
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Mud Lab (1-5: scene | Space: act | Q: rain | W/S: clock)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.30, 0.42, 0.58, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), MudLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), MudLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(scene: usize, skip: u32) -> MudLabGame {
        let mut g = MudLabGame { scene, skip, ..Default::default() };
        let start = std::time::Instant::now();
        g.build();
        println!("{} | {:.2} ms a frame", g.describe(), start.elapsed().as_secs_f64() * 1000.0 / f64::from(skip.max(1) * 60));
        assert!(g.world.rigid.bodies.iter().all(|b| b.position.is_finite() && b.position.y > -1.0));
        g
    }

    #[test]
    fn weights_sink_into_soaked_silt_but_not_into_sand() {
        let g = game(SOILS, 60);
        let y = |k: usize| g.world.rigid.bodies[g.things[k].body].position.y;
        assert!(y(4) < y(0) - 0.03 && y(4) < y(6) - 0.03);
    }

    #[test]
    fn the_narrow_wheel_cuts_deeper() {
        let g = game(RUTS, 20);
        let rut = |z: f32| (-20..20).map(|i| g.soil().height(i as f32 * 0.1, z)).fold(0.0, f32::min);
        println!("{} {}", rut(-0.7), rut(0.7));
        assert!(rut(-0.7) < 1.3 * rut(0.7) && rut(-0.7) < -0.02);
    }

    #[test]
    fn the_hill_slides_and_moves_the_crates() {
        let g = game(SLOPE, 5);
        let start: Vec<DVec3> = g.things.iter().map(|t| g.world.rigid.bodies[t.body].position).collect();
        let g = game(SLOPE, 150);
        let moved = g.things.iter().zip(&start).map(|(t, s)| g.world.rigid.bodies[t.body].position.distance(*s)).fold(0.0, f64::max);
        println!("a crate moved {moved:.2} m");
        assert!(moved > 0.2);
    }

    #[test]
    fn the_stream_digs_and_dirtier_mud_stands_higher() {
        let g = game(STREAM, 60);
        let cut = g.soil().columns.iter().zip(&g.start).map(|(c, s)| s - c.top).fold(0.0, f32::max);
        assert!(cut > 0.03);
        let g = game(HEAPS, 10);
        let high = |k: usize| {
            let x = k as f32 * 2.8 - 2.8;
            g.soil().columns[g.soil().slot(x, 0.0).unwrap()].flow
        };
        assert!(high(0) < 0.5 * high(1) && high(1) < 0.8 * high(2));
    }
}
