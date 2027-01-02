//! `earth_lab` — stones in mud, sandcastles, dunes, a dust storm, lava and a sandstorm.
//!
//! - `1` to `6` or `Tab`: choose the scene
//!   1. stones sink in thin mud and rest on thick; boulders part a mudflow
//!   2. three sandcastles: dry, damp, and one that the tide reaches
//!   3. dunes that walk in the wind
//!   4. a dust storm rolls in, and rain washes it out
//!   5. lava runs to crates and into a pond
//!   6. a sandstorm buries stones, wears posts and rolls light things away
//! - `Space`: drop stones (1), a ball on each castle (2), new sand (3), send the storm again (4), more lava (5), new light things (6)
//! - `Q`    : rain on or off (all but 2)
//! - `Up` `Down`: more or less wind (3, 6)
//! - `W` `S`: time for dunes, for cooling and for wear runs faster or slower (3, 5, 6)
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom

use ab_engine::clouds::sky_settings;
use ab_engine::ground::{ground_draw, ground_mesh};
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::blast::{starts_at, Blast, Worn, BRICK, GNEISS, GYPSUM};
use ab_engine::physics::ground::{CLAY, LOAM, SAND};
use ab_engine::physics::lava::FRESH;
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::physics::smoke::{Mix, Puff};
use ab_engine::physics::wood::PINE;
use ab_engine::physics::{roughness, Smoke};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_engine::timber::empty_mesh;
use std::collections::HashMap;

const SCENES: usize = 6;
const TITLES: [&str; SCENES] = ["stones", "sandcastles", "dunes", "dust storm", "lava", "sandstorm"];
const STONES: usize = 0;
const CASTLES: usize = 1;
const DUNES: usize = 2;
const STORM: usize = 3;
const LAVA: usize = 4;
const SANDSTORM: usize = 5;
/// Half the size of the posts that sand wears.
const POST: Vec3 = Vec3::new(0.16, 0.65, 0.16);
/// How much faster than real the posts wear.
const WEARS: f32 = 1.5e6;
const FINE: bool = cfg!(not(target_arch = "wasm32"));
const STONE: [f32; 3] = [0.30, 0.285, 0.265];
/// Soil by volume in the two pits and in the mudflow.
const PITS: [f32; 2] = [0.33, 0.51];
const RUNS: f32 = 0.43;
const WETS: [f32; 3] = [0.0, 0.18, 0.18];
const WHERE: [f32; 3] = [-0.95, 0.0, 1.0];
const TIDE: f32 = 0.09;

struct Thing {
    body: usize,
    color: [f32; 3],
}

/// A crate that can burn.
struct Crate {
    body: usize,
    piece: usize,
    drawn: f64,
}

pub struct EarthLabGame {
    scene: usize,
    world: PhysicsWorld,
    things: Vec<Thing>,
    crates: Vec<Crate>,
    fire: Fire,
    smoke: Smoke,
    castles: Vec<Grains>,
    drift: Drift,
    storm: Option<DustStorm>,
    /// Bodies that sand wears.
    posts: Vec<(usize, Worn)>,
    streaks: usize,
    wind: f32,
    raining: bool,
    /// Seconds for which mud or lava still comes, and how much, m^3/s.
    gush: f32,
    spring: f32,
    clock: f32,
    time: f32,
    /// When the scene started.
    began: f32,
    frame: u32,
    seed: u32,
    ground: usize,
    plain: usize,
    drops: usize,
    lava: usize,
    puffs: usize,
    water: usize,
    grains: [usize; 3],
    slots: Vec<usize>,
    shapes: HashMap<String, usize>,
    skip: u32,
    fixed_look: Option<[f32; 3]>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for EarthLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            things: Vec::new(),
            crates: Vec::new(),
            fire: Fire::default(),
            smoke: Smoke::default(),
            castles: Vec::new(),
            drift: Drift::default(),
            storm: None,
            posts: Vec::new(),
            streaks: 0,
            wind: 0.0,
            raining: false,
            gush: 0.0,
            spring: 0.0,
            clock: 1.0,
            time: 0.0,
            began: 0.0,
            frame: 0,
            seed: 7,
            ground: 0,
            plain: 0,
            drops: 0,
            lava: 0,
            puffs: 0,
            water: 0,
            grains: [0; 3],
            slots: Vec::new(),
            shapes: HashMap::new(),
            skip: 0,
            fixed_look: None,
            yaw: 0.0,
            pitch: 0.4,
            distance: 8.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

fn smooth(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A wall with towers, m from its middle.
fn castle(p: Vec3) -> bool {
    let tower = |x: f32, z: f32, r: f32, h: f32| (p.x - x).hypot(p.z - z) < r && p.y < h;
    let wall = p.x.abs() < 0.20 && p.z.abs() < 0.075 && p.y < 0.15;
    wall || tower(-0.20, 0.0, 0.105, 0.27) || tower(0.20, 0.0, 0.105, 0.27) || tower(0.0, 0.0, 0.10, 0.20)
}

impl EarthLabGame {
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

    fn rock(&mut self, size: f64, at: DVec3, fixed: bool) -> usize {
        let points: Vec<DVec3> = (0..20)
            .map(|_| {
                let v = DVec3::new(f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5).normalize_or(DVec3::Y);
                v * DVec3::new(1.05, 0.9, 1.0) * size * (0.92 + 0.08 * f64::from(self.random()))
            })
            .collect();
        let hull = ConvexHull::new(&points).unwrap_or_else(|| ConvexHull::cylinder(size, size, 8).expect("a cylinder has a hull"));
        let mut b = RigidBody::new(Shape::Hull(hull), MILD_STEEL, at, DQuat::IDENTITY).with_density(2650.0);
        if fixed {
            b = b.fixed();
        }
        let body = self.world.add_body(b);
        self.things.push(Thing { body, color: STONE });
        body
    }

    fn build(&mut self) {
        self.things.clear();
        self.crates.clear();
        self.castles.clear();
        self.posts.clear();
        self.fire = Fire::default();
        self.smoke = Smoke::new(if FINE { 9.0 } else { 4.5 }, if FINE { 200 } else { 80 });
        self.began = self.time;
        (self.storm, self.drift) = (None, Drift::default());
        (self.seed, self.raining, self.gush, self.spring, self.clock, self.wind) = (7, false, 0.0, 0.0, 1.0, 2.0);
        let grid = |wide: f32, long: f32, cell: f32| {
            let cell = cell * if FINE { 1.0 } else { 2.0 };
            ([-wide / 2.0, -long / 2.0], cell, [(wide / cell).round() as usize, (long / cell).round() as usize])
        };
        let skip = std::mem::take(&mut self.skip);
        match self.scene {
            STONES => {
                let (corner, cell, count) = grid(10.0, 4.8, 0.06);
                let shape = |x: f32, z: f32| {
                    let pit = |cz: f32| 1.0 - smooth(0.85, 0.95, (x + 3.4).abs().max((z - cz).abs()));
                    let up = smooth(-0.8, -0.2, x) * (0.95 - 0.19 * x.max(0.0));
                    let bank = 0.35 * smooth(0.9, 1.5, z.abs()) * smooth(-0.6, 0.0, x);
                    (up + bank - 0.45 * pit(1.1).max(pit(-1.1)), 1.2)
                };
                let mut g = Ground::new(corner, cell, count, CLAY, 0.75, shape);
                g.open = [false, true, false, false];
                for (k, share) in PITS.into_iter().enumerate() {
                    for i in 0..g.columns.len() {
                        let [x, z] = g.place(i);
                        let c = &mut g.columns[i];
                        if x < -1.5 && c.top < -0.03 && (z > 0.0) == (k == 0) {
                            c.flow = -0.03 - c.top;
                            c.silt = c.flow * share;
                        }
                    }
                }
                self.world = PhysicsWorld::with_ground(g);
                for (x, z, s) in [(1.6, -0.25, 0.26), (2.6, 0.45, 0.22), (3.3, -0.45, 0.24)] {
                    self.rock(s, DVec3::new(x, 0.95 - 0.19 * x + 0.6 * s, z), true);
                }
                (self.gush, self.spring) = (1e9, 0.020);
                (self.yaw, self.pitch, self.distance, self.focus) = (-0.15, 0.55, 8.6, Vec3::new(-0.3, 0.1, 0.0));
                self.act();
            }
            CASTLES => {
                let r = if FINE { 0.0125 } else { 0.02 };
                for wet in WETS {
                    let mut g = Grains::new(r, SAND);
                    g.fill(Vec3::new(-0.32, 0.0, -0.12), Vec3::new(0.32, 0.3, 0.12), wet, castle);
                    self.castles.push(g);
                }
                self.castles[2].haste = 20.0;
                self.world = PhysicsWorld::with_wind(Wind::calm());
                // A tray around the one with the tide.
                for (x, z, a, b) in [(0.0, 0.52, 0.56, 0.012), (0.0, -0.52, 0.56, 0.012), (0.55, 0.0, 0.012, 0.51), (-0.55, 0.0, 0.012, 0.51)] {
                    let body = RigidBody::new(Shape::Cuboid { half: DVec3::new(a, 0.055, b) }, MILD_STEEL, DVec3::new(f64::from(WHERE[2]) + x, 0.055, z), DQuat::IDENTITY).fixed();
                    let body = self.world.add_body(body);
                    self.things.push(Thing { body, color: [0.35, 0.22, 0.12] });
                }
                (self.yaw, self.pitch, self.distance, self.focus) = (0.12, 0.42, 3.0, Vec3::new(0.12, 0.08, 0.0));
            }
            DUNES | STORM => {
                let (corner, cell, count) = grid(48.0, 30.0, 0.3);
                let shape = |x: f32, z: f32| {
                    let ridge = |cx: f32, cz: f32, h: f32, w: f32| h * (-((x - cx) / w).powi(2) - ((z - cz) / (1.5 * w)).powi(2)).exp();
                    let edge = smooth(24.0, 19.0, x.abs()) * smooth(15.0, 11.0, z.abs());
                    let h = 0.35 + edge * (ridge(-14.0, -3.0, 1.9, 4.5) + ridge(-3.0, 6.0, 1.6, 4.0) + ridge(6.0, -7.0, 2.1, 5.0) + ridge(-20.0, 9.0, 1.3, 4.0) + 0.05 * ((x * 1.3 + z).sin() + (z * 1.1 - x * 0.7).cos()));
                    (h, h + 0.02)
                };
                let mut g = Ground::new(corner, cell, count, SAND, 0.02, shape);
                g.haste = 60.0;
                self.world = PhysicsWorld::with_ground(g);
                self.world.wind = Some(Wind::new(9.0, [1.0, 0.12], roughness::GRASS, 5));
                self.wind = 9.0;
                self.drift = Drift::new(6000.0);
                self.drift.comes_in = 0.5;
                for (x, z, s) in [(13.5, 5.5, 0.7), (15.0, 6.5, 0.45), (-7.0, -9.0, 0.6)] {
                    let y = f64::from(self.soil().height(x, z));
                    self.rock(s, DVec3::new(f64::from(x), y + 0.35 * s, f64::from(z)), true);
                }
                if self.scene == STORM {
                    self.drift.haste = 400.0;
                    self.storm = Some(DustStorm::new(700.0, 9.0, DVec3::new(1.0, 0.0, 0.35), -2200.0));
                    (self.yaw, self.pitch, self.distance, self.focus) = (1.35, 0.05, 26.0, Vec3::new(0.0, 4.5, 0.0));
                } else {
                    (self.yaw, self.pitch, self.distance, self.focus) = (0.55, 0.33, 31.0, Vec3::new(0.0, 0.5, 0.0));
                }
            }
            SANDSTORM => {
                let (corner, cell, count) = grid(22.0, 13.0, 0.14);
                let shape = |x: f32, z: f32| {
                    let edge = smooth(11.0, 9.5, x.abs()) * smooth(6.5, 5.3, z.abs());
                    (0.12 + edge * (0.18 + 0.02 * ((x * 0.8 + z * 0.5).sin() + (z * 1.3 - x * 0.3).cos())), 0.32)
                };
                let mut g = Ground::new(corner, cell, count, SAND, 0.02, shape);
                g.haste = 60.0;
                self.world = PhysicsWorld::with_ground(g);
                self.world.wind = Some(Wind::new(17.0, [1.0, 0.10], 0.001, 9));
                self.wind = 17.0;
                self.drift = Drift::new(900.0);
                self.drift.comes_in = 1.0;
                for (x, z, s) in [(-3.4, -2.6, 0.62), (1.8, 2.9, 0.40), (-1.2, 3.9, 0.17), (-4.2, 1.2, 0.15), (0.2, -4.2, 0.19)] {
                    let y = f64::from(self.soil().height(x, z));
                    self.rock(s, DVec3::new(f64::from(x), y + 0.45 * s, f64::from(z)), true);
                }
                let turn = DQuat::from_rotation_y(-(0.10_f64).atan2(1.0));
                // A wall across the wind.
                let wall = RigidBody::new(Shape::Cuboid { half: DVec3::new(0.12, 0.45, 1.3) }, MILD_STEEL, DVec3::new(3.4, 0.62, -2.2), turn).fixed();
                let body = self.world.add_body(wall);
                self.things.push(Thing { body, color: [0.40, 0.33, 0.24] });
                for (k, stuff) in [BRICK, GYPSUM, GNEISS].into_iter().enumerate() {
                    let at = DVec3::new(-1.6, f64::from(POST.y) + 0.22, 0.95 * k as f64 - 0.9);
                    let body = self.world.add_body(RigidBody::new(Shape::Cuboid { half: POST.as_dvec3() }, MILD_STEEL, at, turn).fixed());
                    self.posts.push((body, Worn::new(stuff, 0.22, 2.0 * POST.y, 0.0)));
                }
                (self.yaw, self.pitch, self.distance, self.focus) = (0.30, 0.20, 8.6, Vec3::new(-0.3, 0.55, 0.0));
                self.act();
            }
            _ => {
                let (corner, cell, count) = grid(15.0, 8.4, 0.12);
                let shape = |x: f32, z: f32| {
                    let up = 2.6 * (1.0 - smooth(-7.5, 3.2, x)) + 0.10 * (z.abs() * 0.9).powi(2) * smooth(-7.5, -2.0, -x);
                    let pond = 0.55 * (1.0 - smooth(0.7, 1.6, ((x - 5.2) / 1.3).hypot((z - 0.9) / 1.4)));
                    let rough = 0.04 * ((x * 2.3 + z * 1.1).sin() + (z * 3.1 - x * 1.4).cos());
                    (up - pond + rough, 1.0)
                };
                let mut g = Ground::new(corner, cell, count, LOAM, 0.6, shape);
                for i in 0..g.columns.len() {
                    let [x, _] = g.place(i);
                    let c = &mut g.columns[i];
                    if x > 2.5 && c.top < -0.12 {
                        c.flow = -0.12 - c.top;
                        c.wet = 1.0;
                    }
                }
                g.open = [false, true, true, true];
                let mut l = Lava::on(&g);
                l.haste = 3.0;
                self.world = PhysicsWorld::with_ground(g);
                self.world.lava = Some(l);
                self.world.wind = Some(Wind::new(1.5, [0.3, -1.0], roughness::GRASS, 3));
                for (x, z, turn) in [(2.0, -1.0, 0.3), (2.7, -0.3, 1.0), (1.5, -1.9, 0.7)] {
                    let y = f64::from(self.soil().height(x, z));
                    // A crate is boards around air: here one light block.
                    let t = Timber::plank(PINE, 0.30, 0.30, 0.34, 0.12);
                    let (at, turn) = (DVec3::new(f64::from(x), y + 0.18, f64::from(z)), DQuat::from_rotation_y(turn));
                    let piece = self.fire.add(t.clone(), at, turn);
                    let body = self.world.add_body(t.body(at, turn));
                    self.crates.push(Crate { body, piece, drawn: -1.0 });
                }
                self.rock(0.32, DVec3::new(-1.6, 1.15, 0.5), true);
                (self.gush, self.spring) = (70.0, 0.05);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.42, 0.42, 11.0, Vec3::new(0.3, 0.6, 0.0));
            }
        }
        if let Some(look) = self.fixed_look {
            [self.yaw, self.pitch, self.distance] = look;
        }
        for _ in 0..skip * 60 {
            self.simulate(1.0 / 60.0);
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn soil(&self) -> &Ground {
        self.world.ground.as_ref().expect("the scene has ground")
    }

    fn act(&mut self) {
        match self.scene {
            STONES if self.things.len() < 40 => {
                for side in [1.1, -1.1] {
                    for (k, size) in [0.10, 0.16, 0.13].into_iter().enumerate() {
                        let x = -3.95 + 0.55 * k as f64 + 0.1 * f64::from(self.random());
                        let z = side + 0.7 * (f64::from(self.random()) - 0.5);
                        self.rock(size, DVec3::new(x, 0.9 + 0.3 * k as f64, z), false);
                    }
                }
            }
            CASTLES if self.things.len() < 16 => {
                for x in WHERE {
                    let ball = RigidBody::new(Shape::Sphere { radius: 0.045 }, MILD_STEEL, DVec3::new(f64::from(x), 0.8, 0.0), DQuat::IDENTITY).with_density(3500.0);
                    let body = self.world.add_body(ball);
                    self.things.push(Thing { body, color: [0.10, 0.11, 0.13] });
                }
            }
            DUNES => {
                let wind = self.wind;
                self.build();
                self.wind = wind;
            }
            STORM => self.storm = Some(DustStorm::new(700.0, 9.0, DVec3::new(1.0, 0.0, 0.35), -900.0)),
            LAVA => self.gush = 40.0,
            SANDSTORM if self.things.len() < 30 => {
                // Empty cartons, a ball and a solid block that stays.
                for k in 0..5_usize {
                    let z = -3.6 + 1.9 * k as f64 + 0.4 * f64::from(self.random());
                    let at = DVec3::new(-5.5 - 0.9 * f64::from(self.random()), 0.75, z);
                    let (shape, density, color) = match k {
                        1 => (Shape::Sphere { radius: 0.17 }, 25.0, [0.50, 0.07, 0.05]),
                        3 => (Shape::Cuboid { half: DVec3::splat(0.14) }, 2300.0, [0.25, 0.25, 0.26]),
                        _ => (Shape::Cuboid { half: DVec3::new(0.20, 0.15, 0.17) }, 25.0, [0.42, 0.27, 0.13]),
                    };
                    let turn = DQuat::from_rotation_y(f64::from(self.random()));
                    let body = self.world.add_body(RigidBody::new(shape, MILD_STEEL, at, turn).with_density(density));
                    self.things.push(Thing { body, color });
                }
            }
            _ => {}
        }
    }

    fn handle_input(&mut self, ctx: &AppContext, dt: f32) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3, KeyCode::Key4, KeyCode::Key5, KeyCode::Key6];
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
        if input.is_key_just_pressed(KeyCode::Q) && self.scene != CASTLES {
            self.raining = !self.raining;
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        self.wind = (self.wind + (held(KeyCode::Up) - held(KeyCode::Down)) * 4.0 * dt).clamp(0.0, 28.0);
        self.clock = (self.clock * (1.0 + (held(KeyCode::W) - held(KeyCode::S)) * dt)).clamp(0.1, 20.0);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(0.02, 1.45);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(0.6, 90.0);
    }

    fn simulate(&mut self, dt: f64) {
        let step = dt as f32;
        self.time += step;
        self.gush = (self.gush - step).max(0.0);
        let rain = if self.raining { 30.0 } else { 0.0 };
        if let Some(g) = &mut self.world.ground {
            (g.rain, g.drying) = (rain, if rain > 0.0 { 0.0 } else { 8.0 });
        }
        match self.scene {
            STONES => {
                if let Some(g) = &mut self.world.ground {
                    let from: Vec<usize> = (0..g.columns.len()).filter(|i| { let [x, z] = g.place(*i); (x - 0.3).abs() < 0.15 && z.abs() < 0.5 }).collect();
                    let each = self.spring * step / (g.cell * g.cell * from.len().max(1) as f32);
                    for i in from {
                        g.columns[i].flow += each;
                        g.columns[i].silt += each * RUNS;
                    }
                }
            }
            CASTLES => {
                let since = self.time - self.began;
                // Balls fall in the common world; each castle only knows those near it.
                for b in &mut self.world.rigid.bodies {
                    b.wake();
                }
                let bodies = &mut self.world.rigid.bodies;
                for (k, g) in self.castles.iter_mut().enumerate() {
                    let shift = DVec3::X * f64::from(WHERE[k]);
                    let near = |p: DVec3| (p.x - shift.x).abs() < 0.60 && p.y < 1.0;
                    let mut mine: Vec<(usize, RigidBody)> = bodies.iter().enumerate().filter(|(_, b)| near(b.position)).map(|(i, b)| (i, b.clone())).collect();
                    let (ids, mut own): (Vec<usize>, Vec<RigidBody>) = mine.drain(..).unzip();
                    own.iter_mut().for_each(|b| b.position -= shift);
                    if k == 2 {
                        g.water = (since > 3.0).then(|| ((since - 3.0) * 0.02).min(TIDE));
                    }
                    g.step(step, &mut own);
                    for (i, mut b) in ids.into_iter().zip(own) {
                        b.position += shift;
                        bodies[i] = b;
                    }
                }
            }
            DUNES | STORM => {
                if let Some(s) = &mut self.storm {
                    s.haste = 12.0;
                    s.step(dt, f64::from(rain));
                    let far = s.behind(DVec3::Y * 2.0);
                    let blow = 6.0 + (s.wind() - 6.0) * (far / 150.0 + 0.3).clamp(0.0, 1.0) * (-(far - 1500.0).max(0.0) / 1500.0).exp();
                    self.wind = blow as f32;
                    // Thunderstorms bring their rain a while after the dust.
                    self.raining = self.raining || (far > 1500.0 && far < 1500.0 + s.speed() * dt * 1.5);
                }
                self.drift.haste = if self.scene == STORM { 400.0 } else { 6000.0 * self.clock };
                if let (Some(g), Some(w)) = (&mut self.world.ground, &mut self.world.wind) {
                    w.speed = f64::from(self.wind);
                    // Every fourth frame is enough.
                    if self.frame % 4 == 0 {
                        self.drift.step(g, w, self.wind, 4.0 * step);
                    }
                }
                self.frame = self.frame.wrapping_add(1);
            }
            SANDSTORM => {
                let blast = self.blast();
                self.drift.haste = 900.0 * self.clock;
                if let (Some(g), Some(w)) = (&mut self.world.ground, &mut self.world.wind) {
                    w.speed = f64::from(self.wind);
                    let bodies = &mut self.world.rigid.bodies;
                    if self.frame % 4 == 0 {
                        self.drift.shelter(g, w, self.wind, bodies);
                        self.drift.step(g, w, self.wind, 4.0 * step);
                    }
                    blast.press(dt, &self.drift, g, bodies);
                    for (b, worn) in &mut self.posts {
                        worn.haste = WEARS * self.clock;
                        worn.feel(step, &blast, &self.drift, g, &bodies[*b]);
                    }
                    // What has blown far away is gone.
                    for b in bodies.iter_mut().filter(|b| !b.is_fixed() && b.position.y > -500.0) {
                        if b.position.x.abs() > 10.8 || b.position.z.abs() > 6.3 {
                            *b = b.clone().fixed();
                            b.position = DVec3::new(0.0, -1000.0, 0.0);
                        }
                    }
                }
                self.frame = self.frame.wrapping_add(1);
            }
            _ => self.burn(dt, rain),
        }
        self.world.step(dt);
    }

    /// Sand that streams with the wind of the moment.
    fn blast(&self) -> Blast {
        let way = self.world.wind.as_ref().map_or(Vec3::X, |w| w.direction().as_vec3());
        Blast::new(SAND.grain, self.wind, way)
    }

    fn burn(&mut self, dt: f64, rain: f32) {
        let step = dt as f32;
        let (Some(g), Some(l)) = (&mut self.world.ground, &mut self.world.lava) else { return };
        l.haste = 3.0 * self.clock;
        if self.gush > 0.0 {
            let from: Vec<usize> = (0..g.columns.len()).filter(|i| { let [x, z] = g.place(*i); (x + 6.6).hypot(z) < 0.45 }).collect();
            let each = self.spring * step / (g.cell * g.cell * from.len().max(1) as f32);
            from.into_iter().for_each(|i| l.pour(i, each, FRESH));
        }
        let wind = self.world.wind.clone();
        self.fire.around.rain = f64::from(rain) / 3600.0;
        for c in &self.crates {
            let p = self.fire.pieces[c.piece].position;
            let heat = l.heat_at(p, g);
            if heat > 500.0 {
                self.fire.light(c.piece, heat, dt * 1.5);
            }
        }
        self.fire.step(dt, wind.as_ref());
        for c in &self.crates {
            self.fire.follow(c.piece, &mut self.world.rigid.bodies[c.body]);
        }
        self.fire.take_landed();
        let mut from = self.fire.sources(wind.as_ref());
        from.extend(l.sources(g));
        (self.smoke.temperature, self.smoke.humidity) = (291.0, 0.75);
        self.smoke.feed(&from, dt);
        self.smoke.step(dt, wind.as_ref(), &[]);
    }

    /// Everything of note in a line.
    pub fn describe(&self) -> String {
        match self.scene {
            STONES => {
                let g = self.soil();
                let one = |b: usize| {
                    let p = self.world.rigid.bodies[b].position;
                    let bed = g.height(p.x as f32, p.z as f32);
                    format!("{:.0}", (p.y as f32 - bed) * 100.0)
                };
                let (thin, thick): (Vec<&Thing>, Vec<&Thing>) = self.things.iter().skip(3).partition(|t| self.world.rigid.bodies[t.body].position.z > 0.0);
                let list = |v: Vec<&Thing>| v.iter().map(|t| one(t.body)).collect::<Vec<_>>().join(", ");
                format!("cm above the bed in mud with {:.0} % soil: {} | with {:.0} %: {}", PITS[0] * 100.0, list(thin), PITS[1] * 100.0, list(thick))
            }
            CASTLES => {
                let one = |k: usize| {
                    let (high, wide) = self.castles[k].spread(0.0, 0.0);
                    format!("{}: {:.0} cm high, {:.0} cm out", ["dry", "damp", "tide"][k], high * 100.0, wide * 100.0)
                };
                format!("{} grains | {}", self.castles.iter().map(|c| c.grains.len()).sum::<usize>(), (0..3).map(one).collect::<Vec<_>>().join(" | "))
            }
            DUNES | STORM => {
                let g = self.soil();
                let high = g.columns.iter().map(|c| c.top).fold(0.0, f32::max);
                let hops = self.drift.flux.iter().copied().fold(0.0, f32::max);
                let storm = self.storm.as_ref().map_or(String::new(), |s| {
                    let eye = DVec3::Y * 2.0;
                    format!(" | front {:.0} m past, {:.0} km/h; one sees {:.0} m, {:.0} % of the sun", s.behind(eye), s.speed() * 3.6, s.sight(eye).min(20_000.0), 100.0 * s.light(eye, Vec3::Y))
                });
                format!("wind {:.0} m/s{} | highest {high:.1} m, up to {:.0} g/(m s) of sand hop, time x{:.0}{storm}", self.wind, if self.raining { ", rain" } else { "" }, hops * 1000.0, self.drift.haste)
            }
            SANDSTORM => {
                let g = self.soil();
                let hops = self.drift.at(g, -8.0, 0.0);
                let worn = self.posts.iter().map(|(_, w)| format!("{} {:.0} mm", w.stuff.name, w.waist().0 * 1000.0)).collect::<Vec<_>>().join(", ");
                let high = g.columns.iter().map(|c| c.top).fold(0.0, f32::max);
                format!(
                    "wind {:.0} m/s (sand hops from {:.1}), {:.0} g/(m s), half of it below {:.0} cm | highest sand {:.0} cm, time x{:.0} | worn: {worn}, time x{:.1e}",
                    self.wind,
                    starts_at(SAND.grain),
                    hops * 1000.0,
                    self.blast().deep * std::f32::consts::LN_2 * 100.0,
                    (high - 0.30) * 100.0,
                    self.drift.haste,
                    WEARS * self.clock
                )
            }
            _ => {
                let l = self.world.lava.as_ref().expect("the scene has lava");
                let hot = l.spots.iter().filter(|s| s.deep > 1e-3).map(|s| s.core).fold(0.0, f32::max);
                let steam: f32 = l.steam.iter().map(|s| s.1).sum();
                format!(
                    "{:.2} m3 flow at up to {:.0} C, {:.2} m3 are rock | {:.0} g/s of steam | crates burn with {:.0} kW",
                    l.volume(),
                    (hot - 273.0).max(0.0),
                    l.frozen,
                    steam * 1000.0,
                    self.fire.power() / 1000.0
                )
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

impl Game for EarthLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.05;
        ctx.camera.far = 7000.0;
        ctx.camera.fov_y_radians = 44_f32.to_radians();
        let nothing = empty_mesh();
        [self.ground, self.drops, self.lava, self.puffs, self.water, self.streaks] = [0; 6].map(|_| ctx.register_human_mesh(&nothing));
        self.grains = [0; 3].map(|_| ctx.register_human_mesh(&nothing));
        self.slots = (0..4).map(|_| ctx.register_human_mesh(&nothing)).collect();
        let mut plain = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
        let s = 6000.0;
        quad([Vec3::new(-s, 0.0, -s), Vec3::new(-s, 0.0, s), Vec3::new(s, 0.0, s), Vec3::new(s, 0.0, -s)], Vec3::X, &mut plain);
        self.plain = ctx.register_human_mesh(&plain);
        self.build();
        ab_engine::log::info!("EarthLab ready | 1-6/Tab: scene | Space: act | Q: rain | Up/Down: wind | W/S: clock | R: restart");
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.simulate(f64::from(dt));
        let blast_info = (self.scene == SANDSTORM)
            .then(|| (self.blast(), self.drift.at(self.soil(), -4.0, 0.0), self.focus));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
            self.ear.listen_fire(stage, &self.fire);
            for (idx, castle_grains) in self.castles.iter().enumerate() {
                self.ear.listen_grains(stage, idx as u32, castle_grains);
            }
            if let Some((blast, flux, focus)) = blast_info {
                self.ear.listen_blast(stage, &blast, flux, focus);
            }
        });
        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        let desert = matches!(self.scene, DUNES | STORM | SANDSTORM);
        if desert {
            let e = ctx.camera.eye;
            ctx.camera.eye.y = e.y.max(self.soil().height(e.x, e.z) + if self.scene == SANDSTORM { 0.4 } else { 1.5 });
        }
        let eye = ctx.camera.eye;
        let look = (ctx.camera.target - eye).normalize_or(Vec3::NEG_Z);
        let sun = match self.scene {
            LAVA => Vec3::new(-0.35, 0.42, 0.75),
            DUNES => Vec3::new(0.70, 0.38, 0.45),
            STORM => Vec3::new(0.35, 0.45, 0.80),
            SANDSTORM => Vec3::new(0.45, 0.40, 0.70),
            _ => Vec3::new(-0.55, 0.55, 0.50),
        }
        .normalize();
        let grey = if self.raining { 0.5 } else { 0.0 };
        let dim = if self.scene == LAVA { 0.8 } else { 1.0 };
        let mut air = Atmosphere { sun, haze: 1.6e-5 + 5e-5 * grey, intensity: 4.6 * dim * (1.0 - 0.4 * grey) };
        let far = if desert || self.scene == CASTLES { Vec3::from(SAND.color) * 0.95 } else { Vec3::new(0.085, 0.095, 0.045) };
        let mut rig = air.light_rig(far);
        if let Some(s) = &self.storm {
            rig = dusty_light(rig, s, eye, sun);
            air.intensity *= 0.15 + 0.85 * s.light(eye.as_dvec3(), sun) as f32;
        }
        if self.scene == SANDSTORM {
            // The dust that grains knock loose hangs higher and dims the distance.
            let q = self.drift.at(self.soil(), -8.0, 0.0);
            rig.fog = rig.fog.max(0.05 * q);
        }
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = Some(far);
        ctx.set_clouds(None);
        ctx.set_sky(Some(settings));

        let mut draws = Vec::new();
        let draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() };
        if let Some(g) = &self.world.ground {
            let base = match self.scene {
                STONES => -0.7,
                LAVA => -0.75,
                _ => 0.0,
            };
            let mut mesh = ground_mesh(g, (!desert).then_some(base));
            if desert && self.drift.flux.len() == g.columns.len() {
                let blast = self.blast();
                stream_over(&mut mesh, g, &self.drift, &blast);
            }
            ctx.replace_human_mesh(self.ground, mesh);
            let mut d = ground_draw(self.ground, self.time);
            if desert {
                let way = self.world.wind.as_ref().map_or(Vec3::X, |w| w.direction().as_vec3());
                d.material = HumanMaterial::windy_sand(self.time, [way.x, way.z], 1.0);
            }
            draws.push(d);
            draws.push(draw(self.plain, Mat4::from_translation(Vec3::Y * if self.scene == SANDSTORM { 0.10 } else if desert { 0.34 } else { base + 0.02 }), HumanMaterial::soil((far * if desert { 1.08 } else { 0.9 }).to_array(), 0.85)));
        } else {
            draws.push(draw(self.plain, Mat4::IDENTITY, HumanMaterial::soil([0.24, 0.20, 0.15], 0.9)));
        }
        for t in &self.things {
            let b = &self.world.rigid.bodies[t.body];
            let id = *self.shapes.entry(format!("{:?}", b.shape)).or_insert_with(|| ctx.register_human_mesh(&shape_mesh(&b.shape)));
            draws.push(draw(id, Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3()), HumanMaterial::soil(t.color, 0.85)));
        }
        for (k, (body, worn)) in self.posts.iter().enumerate() {
            let b = &self.world.rigid.bodies[*body];
            ctx.replace_human_mesh(self.slots[k], worn_mesh(POST, worn));
            let mut d = ground_draw(self.slots[k], self.time);
            d.model = Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3());
            draws.push(d);
        }
        for (k, c) in self.crates.iter_mut().enumerate() {
            let t = &self.fire.pieces[c.piece].timber;
            if t.is_gone() {
                continue;
            }
            let state = t.volume() + t.charred();
            if (state / c.drawn - 1.0).abs() > 0.004 {
                c.drawn = state;
                ctx.replace_human_mesh(self.slots[k], timber_mesh(t));
            }
            let b = &self.world.rigid.bodies[c.body];
            draws.push(timber_draw(self.slots[k], t, Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3()), k as f32 * 0.3, self.time));
        }
        for (k, g) in self.castles.iter().enumerate() {
            ctx.replace_human_mesh(self.grains[k], grains_mesh(g));
            let mut d = ground_draw(self.grains[k], self.time);
            d.model = Mat4::from_translation(Vec3::X * WHERE[k]);
            draws.push(d);
        }
        if let (Some(l), Some(g)) = (&self.world.lava, &self.world.ground) {
            ctx.replace_human_mesh(self.lava, lava_mesh(l, g));
            draws.push(lava_draw(self.lava, self.time));
            // One light for all that glows.
            let (mut at, mut sum) = (Vec3::ZERO, 0.0);
            for (i, s) in l.spots.iter().enumerate().filter(|(_, s)| s.deep > 1e-3) {
                let w = (s.skin / 1000.0).powi(4) + 0.3 * (0.05 - s.crust).max(0.0) * 20.0;
                let [x, z] = g.place(i);
                at += Vec3::new(x, g.columns[i].top + s.deep + 0.5, z) * w;
                sum += w;
            }
            if sum > 0.0 {
                let at = at / sum;
                // A wide sheet of lava, not flames: steady, and with very soft shadows.
                rig.fire = [at.x, at.y + 0.3, at.z, (sum * g.cell * g.cell * 0.35).min(3.0)];
                rig.fire_size = 0.9;
            }
        }
        let extent = [5.2, 1.5, 22.0, 22.0, 7.8, 9.0][self.scene];
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..rig });
        if let Some(w) = self.castles.get(2).and_then(|g| g.water).filter(|w| *w > 0.002) {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let (x, a, b) = (WHERE[2], 0.538, 0.508);
            quad([Vec3::new(x - a, w, -b), Vec3::new(x - a, w, b), Vec3::new(x + a, w, b), Vec3::new(x + a, w, -b)], Vec3::X, &mut m);
            m.vertices.iter_mut().for_each(|v| v.uv = [w * 1.3, 0.0]);
            ctx.replace_human_mesh(self.water, m);
            let horizon = air.horizon_on_screen(look, 1.05).to_array();
            draws.push(draw(self.water, Mat4::IDENTITY, HumanMaterial::water([0.10, 0.15, 0.13], 2.5, 0.02, self.time, horizon, 0.0)));
        }
        if self.raining {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let size = (self.distance * 0.9).max(3.0);
            let side = look.cross(Vec3::Y).normalize_or(Vec3::X);
            for i in 0..500_u32 {
                let r = |k: u32| {
                    let h = (i * 4 + k).wrapping_mul(374_761_393);
                    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
                };
                let y = (r(3) - self.time * 8.0 / size).rem_euclid(1.0) * size;
                let p = Vec3::new((r(1) - 0.5) * size, y, (r(2) - 0.5) * size) + self.focus.with_y(0.0).lerp(eye.with_y(0.0), 0.5);
                let (a, b) = (side * 0.0007 * (0.4 + self.distance * 0.12), Vec3::Y * 0.10);
                quad([p - a - b, p + a - b, p + a + b, p - a + b], Vec3::splat(0.35), &mut m);
            }
            m.vertices.iter_mut().for_each(|v| v.normal = (-look).to_array());
            ctx.replace_human_mesh(self.drops, m);
            draws.push(draw(self.drops, Mat4::IDENTITY, HumanMaterial::debug_solid()));
        }
        let tongues = if self.scene == LAVA { self.fire.tongues(self.world.wind.as_ref()) } else { Vec::new() };
        if self.scene == SANDSTORM {
            let (g, blast) = (self.soil(), self.blast());
            ctx.replace_human_mesh(self.streaks, sand_streaks(g, &self.drift, &blast, eye, look, self.time, if FINE { 14000 } else { 3500 }));
            draws.push(draw(self.streaks, Mat4::IDENTITY, HumanMaterial::fire(self.time)));
            // Fine dust that the grains knock loose hangs in the wind, thicker near the ground.
            let much = f64::from(self.drift.at(g, -8.0, 0.0)) / 0.08;
            self.smoke.puffs.clear();
            for i in 0..if FINE { 90_u32 } else { 40 } {
                let r = |k: u32| {
                    let h = (i * 5 + k).wrapping_mul(374_761_393);
                    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                    f64::from((h ^ (h >> 16)) & 0xffff) / 65_536.0
                };
                let up = 2.6 * r(1) * r(1);
                let size = 0.7 + 0.5 * up + 0.8 * r(2);
                let speed = f64::from(blast.wind(up as f32 + 0.3));
                let run = (r(3) + f64::from(self.time) * speed / 40.0).fract();
                let at = blast.toward.as_dvec3() * ((run - 0.5) * 40.0) + DVec3::new(-f64::from(blast.toward.z), 0.0, f64::from(blast.toward.x)) * ((r(4) - 0.5) * 26.0) + DVec3::Y * (0.4 + up);
                let fades = (1.0 - (2.0 * run - 1.0).powi(6)) * much;
                self.smoke.puffs.push(Puff::still(at, size, Mix { dust: 1.1e-3 * size * size * fades, ..Default::default() }, r(0) as f32));
            }
        }
        let all = with_dust(&self.smoke, self.storm.as_ref(), eye, if FINE { 420 } else { 160 });
        if !tongues.is_empty() || !all.puffs.is_empty() {
            ctx.replace_human_mesh(self.puffs, fire_mesh(&tongues, &all, &self.fire.sparks, sun, eye, look));
            draws.push(draw(self.puffs, Mat4::IDENTITY, HumanMaterial::fire(self.time)));
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Earth Lab (1-6: scene | Space: act | Q: rain | arrows: wind | W/S: clock)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.45, 0.42, 0.38, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), EarthLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), EarthLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(scene: usize, skip: u32) -> EarthLabGame {
        let mut g = EarthLabGame { scene, skip, ..Default::default() };
        let start = std::time::Instant::now();
        g.build();
        println!("{} | {:.2} ms a frame", g.describe(), start.elapsed().as_secs_f64() * 1000.0 / f64::from(skip.max(1) * 60));
        assert!(g.world.rigid.bodies.iter().all(|b| b.position.is_finite()));
        g
    }

    #[test]
    fn stones_sink_only_in_the_thin_pit() {
        let g = game(STONES, 12);
        let above: Vec<(f64, f64)> = g.things.iter().skip(3).map(|t| g.world.rigid.bodies[t.body].position).map(|p| (p.z, p.y - f64::from(g.soil().height(p.x as f32, p.z as f32)))).collect();
        assert!(above.iter().all(|(z, y)| if *z > 0.0 { *y < 0.22 } else { *y > 0.25 }), "{above:?}");
    }

    #[test]
    fn only_the_damp_castle_stands() {
        let g = game(CASTLES, 14);
        let high: Vec<f32> = g.castles.iter().map(|c| { let mut y: Vec<f32> = c.grains.iter().map(|g| g.at.y).collect(); y.sort_by(f32::total_cmp); y[y.len() * 98 / 100] }).collect();
        println!("{high:.3?}");
        assert!(high[1] > 0.22 && high[0] < 0.75 * high[1] && high[2] < 0.85 * high[1]);
    }

    #[test]
    fn the_storm_passes_and_rain_stops_the_sand() {
        let g = game(STORM, 60);
        assert!(g.storm.as_ref().unwrap().behind(DVec3::Y) < 0.0);
        let g = game(STORM, 215);
        assert!(g.storm.as_ref().unwrap().sight(DVec3::Y * 2.0) < 300.0);
        game(DUNES, 30);
    }

    #[test]
    fn a_sandstorm_buries_wears_and_blows_away() {
        let mut g = game(SANDSTORM, 0);
        let at = |g: &EarthLabGame, x: f32, z: f32| g.soil().height(x, z);
        let light: Vec<usize> = g.things[6..].iter().map(|t| t.body).collect();
        let start = g.world.rigid.bodies[light[3]].position;
        (0..60 * 60).for_each(|_| g.simulate(1.0 / 60.0));
        println!("{}", g.describe());
        // A tail behind the large stone, higher than open sand.
        println!("tail {:.2} m, open {:.2} m", at(&g, -2.3, -2.5), at(&g, -7.0, 5.0));
        assert!(at(&g, -2.3, -2.5) > at(&g, -7.0, 5.0) + 0.08);
        let gone = light.iter().filter(|b| g.world.rigid.bodies[**b].position.y < -500.0).count();
        assert!(gone >= 3 && (g.world.rigid.bodies[light[3]].position - start).length() < 0.8, "{gone}");
        let cut: Vec<f32> = g.posts.iter().map(|p| p.1.waist().0).collect();
        assert!(cut[0] > cut[1] && cut[1] > 0.02 && cut[2] < 0.002, "{cut:?}");
        g.raining = true;
        (0..60 * 20).for_each(|_| g.simulate(1.0 / 60.0));
        let (dry, wet) = (g.drift.at(g.soil(), 6.0, 0.0), g.soil().columns[g.soil().slot(-7.0, 0.0).unwrap()].wet);
        println!("after rain {:.1} g/(m s) at {wet:.2} wet", dry * 1000.0);
        assert!(dry < 0.03);
    }

    #[test]
    fn lava_lights_a_crate_and_boils_the_pond() {
        let mut steam = 0.0_f32;
        let mut power = 0.0_f64;
        let mut g = game(LAVA, 1);
        for k in 0..60 * 120 {
            g.simulate(1.0 / 60.0);
            steam = steam.max(g.world.lava.as_ref().unwrap().steam.iter().map(|s| s.1).sum());
            power = power.max(g.fire.power());
            if k % 1200 == 0 {
                println!("{}", g.describe());
            }
        }
        assert!(power > 5000.0 && steam > 0.01, "{power} {steam}");
    }
}
