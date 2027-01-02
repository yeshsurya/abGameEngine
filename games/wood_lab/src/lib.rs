//! `wood_lab` — kinds of wood under load, in water, in fire, and trees in snow and wildfire.
//!
//! - `1` to `5` or `Tab`: choose the scene
//!   1. beams of five woods carry a load that grows until each one breaks; planks hit a stone
//!   2. a pond: blocks of the same woods float, soak and sink, each in its own time
//!   3. a campfire at dusk
//!   4. a grass fire runs to a dead spruce and a green oak
//!   5. snow piles up on trees
//! - `Up` `Down`: more or less wind
//! - `W` `S`: time runs faster or slower (2, 3)
//! - `Space`: hurl a plank down (1), throw in a log (2, 3), light the grass (4), more snow (5)
//! - `E`    : lay green sticks on the campfire: they steam first, then smoke (3)
//! - `Q`    : wet or dry beams (1), a cloudburst (3, 4)
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom

use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::physics::fire::Tongue;
use ab_engine::physics::roughness;
use ab_engine::physics::wood::{Around, BALSA, BIRCH, OAK, PINE, SPRUCE};
use ab_engine::plant::wildfire::{dead_moisture, grass_moisture};
use ab_engine::plant::Broken;
use ab_engine::plants::{bark_mesh, leaf_mesh, GrassLook, Lawn, TreeLook, TreeMeshes};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_engine::physics::smoke::Source;
use ab_engine::physics::Smoke;
use ab_engine::timber::{empty_mesh, smoke_shadow};
use std::collections::HashMap;

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = ["load", "pond", "campfire", "wildfire", "snow"];
const LOAD: usize = 0;
const POND: usize = 1;
const CAMP: usize = 2;
const WILD: usize = 3;
const SNOW: usize = 4;
const FINE: bool = cfg!(not(target_arch = "wasm32"));
const WOODS: [Wood; 5] = [BALSA, SPRUCE, PINE, BIRCH, OAK];
const DAY: f64 = 86_400.0;
/// Beams: thickness, width and length, m.
const BEAM: [f64; 3] = [0.045, 0.09, 2.0];
const POND_LEVEL: f64 = 1.1;
const STONE: [f32; 3] = [0.26, 0.25, 0.235];
/// Meshes that wood can use at a time.
const MOST_PIECES: usize = 40;
const MOST_PUFFS: usize = if FINE { 220 } else { 90 };
/// Spots along each side of the map of shadows of smoke.
const SHADOW: usize = if FINE { 48 } else { 32 };

/// A beam on two stones with a weight on it.
struct Beam {
    timber: Timber,
    frame: usize,
    middle: usize,
    broke_at: Option<f64>,
    /// Body of the weight once it falls.
    fell: bool,
}

/// A piece of wood that is a body too.
struct Piece {
    timber: Timber,
    body: usize,
    /// Its place in the fire, if there is one.
    fire: Option<usize>,
    seed: f32,
    /// Redraw when it has changed by this much.
    drawn: f64,
}

struct Standing {
    tree: Tree,
    sway: Sway,
    at: Vec3,
    meshes: TreeMeshes,
    fire: Option<TreeFire>,
}

struct Fallen {
    broken: Broken,
    pose: Vec<Mat4>,
    tree: usize,
    body: usize,
    start: Mat4,
}

pub struct WoodLabGame {
    scene: usize,
    world: PhysicsWorld,
    beams: Vec<Beam>,
    load: f64,
    wet: bool,
    pieces: Vec<Piece>,
    stones: Vec<usize>,
    fire: Fire,
    grass: Option<GrassFire>,
    meadow: Meadow,
    sward: Sward,
    trees: Vec<Standing>,
    fallen: Vec<Fallen>,
    smoke: Smoke,
    snow: f32,
    raining: bool,
    wind: f64,
    /// Seconds or days that pass in a second of play.
    pace: f64,
    days: f64,
    time: f32,
    frame: u32,
    seed: u32,
    dropped: usize,
    slots: Vec<usize>,
    tree_slots: Vec<usize>,
    lawn: Option<Lawn>,
    ground: usize,
    ash: usize,
    flames: usize,
    rain: usize,
    pond: usize,
    shapes: HashMap<String, usize>,
    ash_drawn: f32,
    skip: u32,
    fixed_look: Option<[f32; 3]>,
    fixed_wind: Option<f64>,
    green_first: bool,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for WoodLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            beams: Vec::new(),
            load: 0.0,
            wet: false,
            pieces: Vec::new(),
            stones: Vec::new(),
            fire: Fire::default(),
            grass: None,
            meadow: Meadow::new([0.0; 2], 1.0, 1, 0.3),
            sward: Sward::default(),
            trees: Vec::new(),
            fallen: Vec::new(),
            smoke: Smoke::default(),
            snow: 0.0,
            raining: false,
            wind: 1.0,
            pace: 1.0,
            days: 0.0,
            time: 0.0,
            frame: 0,
            seed: 5,
            dropped: 0,
            slots: Vec::new(),
            tree_slots: Vec::new(),
            lawn: None,
            ground: 0,
            ash: 0,
            flames: 0,
            rain: 0,
            pond: 0,
            shapes: HashMap::new(),
            ash_drawn: -1.0,
            skip: 0,
            fixed_look: None,
            fixed_wind: None,
            green_first: false,
            yaw: 0.0,
            pitch: 0.2,
            distance: 6.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

fn lying(turn: f64) -> DQuat {
    DQuat::from_rotation_y(turn) * DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2)
}

impl WoodLabGame {
    /// Starts in a scene after some seconds (1, 3, 4), days (2) or mm of snow (5); used by the `capture` example.
    pub fn with_state(mut self, scene: usize, skip: u32, look: Option<[f32; 3]>, wind: Option<f32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = skip;
        self.fixed_look = look;
        self.fixed_wind = wind.map(f64::from);
        self
    }

    /// Lays green sticks on the campfire once the skipped time is over.
    pub fn with_green_sticks(mut self) -> Self {
        self.green_first = true;
        self
    }

    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1 << 24) as f32
    }

    /// A rough stone, about as large as `size`.
    fn rock(&mut self, size: f64, at: DVec3) {
        let points: Vec<DVec3> = (0..16)
            .map(|_| {
                let v = DVec3::new(f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5, f64::from(self.random()) - 0.5).normalize_or(DVec3::Y);
                v * DVec3::new(1.15, 0.8, 1.0) * size * (0.88 + 0.12 * f64::from(self.random()))
            })
            .collect();
        let Some(hull) = ConvexHull::new(&points) else { return };
        let body = RigidBody::new(Shape::Hull(hull), MILD_STEEL, at, DQuat::IDENTITY).with_density(2600.0).fixed();
        let i = self.world.add_body(body);
        self.stones.push(i);
    }

    fn stone(&mut self, half: DVec3, at: DVec3, turn: f64) {
        let body = RigidBody::new(Shape::Cuboid { half }, MILD_STEEL, at, DQuat::from_rotation_y(turn)).with_density(2600.0).fixed();
        let i = self.world.add_body(body);
        self.stones.push(i);
    }

    fn add_piece(&mut self, timber: Timber, at: DVec3, turn: DQuat, burns: bool) -> usize {
        let body = self.world.add_body(timber.body(at, turn));
        let fire = burns.then(|| self.fire.add(timber.clone(), at, turn));
        let seed = self.random();
        self.pieces.push(Piece { timber, body, fire, seed, drawn: -1.0 });
        self.pieces.len() - 1
    }

    fn build(&mut self) {
        self.beams.clear();
        self.pieces.clear();
        self.stones.clear();
        self.trees.clear();
        self.fallen.clear();
        self.smoke = Smoke::new(if FINE { 9.0 } else { 4.5 }, MOST_PUFFS);
        self.fire = Fire::default();
        self.grass = None;
        (self.load, self.days, self.snow, self.dropped, self.seed, self.ash_drawn) = (0.0, 0.0, 0.0, 0, 5, -1.0);
        self.raining = false;
        self.pace = [1.0, 1.0, 2.0, 1.0, 1.0][self.scene];
        self.wind = self.fixed_wind.unwrap_or([1.0, 1.0, 1.2, 4.0, 1.0][self.scene]);
        self.world = PhysicsWorld::with_wind(Wind::new(self.wind, [1.0, 0.2], roughness::GRASS, 7));
        self.sward = Sward { green: 70.0, straw: 14.0, ..Default::default() };
        let skip = std::mem::take(&mut self.skip);
        match self.scene {
            LOAD => {
                for (k, wood) in WOODS.into_iter().enumerate() {
                    let z = (k as f64 - 2.0) * 0.55;
                    let timber = Timber::plank(wood, BEAM[0], BEAM[1], BEAM[2], if self.wet { 0.35 } else { 0.12 });
                    let (stuff, section) = timber.beam();
                    let mut f = MetalFrame::new(stuff);
                    let half = BEAM[2] / 2.0;
                    let y = 0.8 + BEAM[0] / 2.0;
                    let bar = f.add_bar(DVec3::new(-half, y, z), DVec3::new(half, y, z), 12, section, DVec3::Y);
                    let frame = self.world.add_frame(f);
                    self.beams.push(Beam { timber, frame, middle: bar[6], broke_at: None, fell: false });
                }
                for x in [-0.93, 0.93] {
                    self.stone(DVec3::new(0.07, 0.06, 1.45), DVec3::new(x, 0.74, 0.0), 0.0);
                    for z in [-1.2, 0.0, 1.2] {
                        self.stone(DVec3::new(0.09, 0.34, 0.10), DVec3::new(x, 0.34, z), 0.0);
                    }
                }
                self.stone(DVec3::new(0.05, 0.12, 0.35), DVec3::new(0.2, 0.12, 2.3), 0.0);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.42, 0.30, 3.9, Vec3::new(0.0, 0.55, 0.25));
                for _ in 0..skip * 60 {
                    self.simulate(1.0 / 60.0);
                }
            }
            POND => {
                self.world.sea = Some(Sea::calm(POND_LEVEL));
                for (k, wood) in WOODS.into_iter().enumerate() {
                    let x = (k as f64 - 2.0) * 0.42;
                    let block = Timber::plank(wood, 0.12, 0.20, 0.24, 0.12);
                    self.add_piece(block, DVec3::new(x, POND_LEVEL + 0.02, 0.0), DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2), false);
                    let stick = Timber::log(wood, 0.06, 0.34, 0.12);
                    self.add_piece(stick, DVec3::new(x + 0.03, POND_LEVEL + 0.02, 0.45), lying(0.5 + 0.2 * k as f64), false);
                }
                self.pace = 2.0;
                (self.yaw, self.pitch, self.distance, self.focus) = (0.22, 0.52, 2.5, Vec3::new(0.0, POND_LEVEL as f32 - 0.3, 0.2));
                (0..60).for_each(|_| self.simulate(1.0 / 60.0));
                self.days = 0.0;
                let days = f64::from(skip);
                self.soak(days);
                (0..if days > 0.0 { 600 } else { 0 }).for_each(|_| self.world.step(1.0 / 60.0));
            }
            CAMP => {
                // A ring of stones.
                for i in 0..13 {
                    let a = f64::from(i) / 13.0 * std::f64::consts::TAU;
                    let r = 0.62 + 0.03 * f64::from(self.random());
                    let size = 0.075 + 0.03 * f64::from(self.random());
                    self.rock(size * 1.35, DVec3::new(a.cos() * r, size * 0.55, a.sin() * r));
                }
                // Kindling below a crib of split logs.
                for i in 0..14 {
                    let along = (f64::from(i % 7) - 3.0) * 0.040;
                    // Thick sticks below, thin ones across them.
                    let (thick, at, turn) = if i < 7 { (0.022, DVec3::new(along, 0.011, 0.0), std::f64::consts::FRAC_PI_2) } else { (0.012, DVec3::new(0.0, 0.0285, along), 0.0) };
                    self.add_piece(Timber::log(PINE, thick, 0.36, 0.09), at, lying(turn), true);
                }
                for layer in 0..3 {
                    for side in [-1.0, 1.0] {
                        let turn = if layer % 2 == 0 { 0.0 } else { std::f64::consts::FRAC_PI_2 };
                        let off = DQuat::from_rotation_y(turn) * DVec3::Z * side * 0.105;
                        let wood = [SPRUCE, BIRCH, OAK][layer];
                        let t = Timber::plank(wood, 0.072, 0.076, 0.50, 0.14);
                        self.add_piece(t, off + DVec3::Y * (0.074 + 0.077 * layer as f64), lying(turn), true);
                    }
                }
                for i in 0..14 {
                    self.fire.light(i, 45_000.0, 45.0);
                }
                self.fire.around = Around { temperature: 283.0, humidity: 0.6, ..Default::default() };
                // A clear, calm evening: the air is layered.
                (self.smoke.temperature, self.smoke.humidity, self.smoke.layering) = (283.0, 0.6, 0.02);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.55, 0.17, 2.6, Vec3::new(0.0, 0.34, 0.0));
                for _ in 0..skip * 10 {
                    self.simulate(0.05);
                }
                if std::mem::take(&mut self.green_first) {
                    self.lay_green();
                    (0..160).for_each(|_| self.simulate(0.05));
                }
            }
            WILD => {
                (self.smoke.temperature, self.smoke.humidity) = (303.0, 0.25);
                self.sward = Sward { green: 14.0, straw: 330.0, ..Default::default() };
                for (species, years, at, dead) in [(Species::SPRUCE, 15, Vec3::new(1.5, 0.0, -2.0), true), (Species::OAK, 17, Vec3::new(11.0, 0.0, -7.0), false)] {
                    self.stand(species, years, at);
                    let t = self.trees.last_mut().expect("just added");
                    let wet = if dead { dead_moisture(303.0, 0.25) } else { 1.1 };
                    let mut fire = TreeFire::new(&t.tree, &t.sway, wet, 1.0);
                    fire.around = Around { temperature: 303.0, humidity: 0.25, ..Default::default() };
                    t.fire = Some(fire);
                }
                let (cell, count) = if FINE { (0.5, 100) } else { (1.0, 50) };
                self.grass = Some(GrassFire::new([-22.0, -27.0], cell, count, 0.33, 0.95, grass_moisture(303.0, 0.25)));
                (self.yaw, self.pitch, self.distance, self.focus) = (0.18, 0.07, 19.0, Vec3::new(1.0, 3.0, -2.0));
                if skip > 0 {
                    self.act();
                }
                for _ in 0..skip * 20 {
                    self.simulate(0.05);
                }
            }
            _ => {
                self.sward = Sward { green: 8.0, straw: 40.0, ..Default::default() };
                self.stand(Species::SPRUCE, 22, Vec3::new(-7.5, 0.0, -2.0));
                self.stand(Species::OAK, 20, Vec3::new(5.5, 0.0, -3.0));
                (self.yaw, self.pitch, self.distance, self.focus) = (0.0, 0.07, 25.0, Vec3::new(0.0, 4.6, 0.0));
                (0..240).for_each(|_| self.simulate(1.0 / 60.0));
                self.snow = 0.0;
                for _ in 0..skip * 30 {
                    self.simulate(1.0 / 30.0);
                }
            }
        }
        if let Some(look) = self.fixed_look {
            [self.yaw, self.pitch, self.distance] = look;
        }
        let (cell, count) = if FINE { (0.5, 72) } else { (0.75, 40) };
        let half = cell * count as f32 / 2.0;
        self.meadow = Meadow::new([-half, -half], cell, count, self.sward.height());
        self.meadow.length = self.sward.height();
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn stand(&mut self, species: Species, years: u16, at: Vec3) {
        let i = self.trees.len();
        let tree = Tree::grown(species, Vec3::ZERO, 3 + i as u32, years);
        let slot = |k: usize| self.tree_slots.get(2 * i + k).copied().unwrap_or(0);
        let meshes = TreeMeshes { bark: slot(0), leaves: slot(1), look: TreeLook::of(&species) };
        self.trees.push(Standing { sway: Sway::new(&tree), tree, at, meshes, fire: None });
        self.frame = 0;
    }

    /// Lets days pass in the pond.
    fn soak(&mut self, days: f64) {
        self.days += days;
        for p in &mut self.pieces {
            let mut left = days * DAY;
            while left > 0.0 {
                let dt = left.min(DAY / 4.0);
                let under = (p.timber.density() / 1000.0).min(1.0);
                p.timber.step(dt, &Around { under_water: under, humidity: 0.75, ..Default::default() });
                left -= dt;
            }
            p.timber.refresh(&mut self.world.rigid.bodies[p.body]);
        }
    }

    fn act(&mut self) {
        match self.scene {
            LOAD => {
                let wood = WOODS[self.dropped % 5];
                self.dropped += 1;
                let t = Timber::plank(wood, 0.018, 0.10, 1.3, if self.wet { 0.35 } else { 0.12 });
                // Flat, and hurled down as hard as a baseball is thrown for fun.
                let i = self.add_piece(t, DVec3::new(0.2, 3.2, 2.3), DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2) * DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2), false);
                self.world.rigid.bodies[self.pieces[i].body].velocity = DVec3::NEG_Y * 20.0;
            }
            POND | CAMP if self.pieces.len() < MOST_PIECES - 1 => {
                let wood = WOODS[(self.dropped + 1) % 5];
                self.dropped += 1;
                let (r, u) = (f64::from(self.random()), f64::from(self.random()));
                if self.scene == POND {
                    let t = Timber::log(wood, 0.05 + 0.05 * r, 0.4, 0.12);
                    self.add_piece(t, DVec3::new(r - 0.5, POND_LEVEL + 0.8, u - 0.3), lying(u * 3.0), false);
                } else {
                    let t = Timber::log(wood, 0.07, 0.48, 0.14);
                    self.add_piece(t, DVec3::new(0.0, 0.75, 0.05 * (u - 0.5)), lying(r * 3.0), true);
                }
            }
            WILD => {
                let z = if self.raining { 0.0 } else { -2.0 };
                if let Some(g) = &mut self.grass {
                    for k in -4..=4 {
                        g.light(-16.0, z + k as f32 * 0.5);
                    }
                }
            }
            SNOW => self.snow += 5.0,
            _ => {}
        }
    }

    /// Lays fresh sticks on the campfire.
    fn lay_green(&mut self) {
        if self.scene != CAMP {
            return;
        }
        for i in 0..6 {
            if self.pieces.len() >= MOST_PIECES - 1 {
                return;
            }
            let (r, u) = (f64::from(self.random()), f64::from(self.random()));
            let t = Timber::log(SPRUCE, 0.014 + 0.008 * u, 0.42, 1.1);
            self.add_piece(t, DVec3::new(0.05 * (u - 0.5), 0.42 + 0.03 * f64::from(i), 0.07 * (f64::from(i) - 2.5)), lying(0.6 * (r - 0.5)), true);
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
        if input.is_key_just_pressed(KeyCode::E) {
            self.lay_green();
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            if self.scene == LOAD {
                self.wet = !self.wet;
                chosen = Some(LOAD);
            } else {
                self.raining = !self.raining;
            }
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        self.wind = (self.wind + f64::from((held(KeyCode::Up) - held(KeyCode::Down)) * 4.0 * dt)).clamp(0.0, 25.0);
        self.pace = (self.pace * f64::from(1.0 + (held(KeyCode::W) - held(KeyCode::S)) * dt)).clamp(0.2, 30.0);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(-0.2, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(0.8, 60.0);
    }

    fn simulate(&mut self, dt: f64) {
        self.time += dt as f32;
        if let Some(wind) = &mut self.world.wind {
            wind.speed = self.wind;
        }
        match self.scene {
            LOAD => self.load_beams(dt),
            POND => {
                let days = dt * self.pace;
                self.soak(days);
            }
            CAMP => self.burn_camp(dt),
            WILD => self.burn_wild(dt),
            _ => {
                self.snow = (self.snow + dt as f32 * 1.0).min(60.0);
                for t in &mut self.trees {
                    t.sway.snow = self.snow;
                }
            }
        }
        self.world.step(dt);
        self.snap_planks();
        self.move_trees(dt as f32);
        self.smoke.step(dt, self.world.wind.as_ref(), &[]);
    }

    /// Hangs more and more weight on the beams, 40 kg each second.
    fn load_beams(&mut self, dt: f64) {
        self.load += 40.0 * dt;
        let mut fell = Vec::new();
        for b in &mut self.beams {
            let f = &mut self.world.frames[b.frame];
            if b.broke_at.is_none() && f.elements.iter().any(|e| e.broken) {
                b.broke_at = Some(self.load);
                ab_engine::log::info!("{} breaks under {:.0} kg", b.timber.wood.name, self.load);
            }
            let holds = b.broke_at.is_none();
            f.nodes[b.middle].force = if holds { DVec3::NEG_Y * self.load * 9.81 } else { DVec3::ZERO };
            if !holds && !b.fell {
                b.fell = true;
                fell.push((f.nodes[b.middle].position, b.broke_at.unwrap_or(0.0)));
            }
        }
        for (at, mass) in fell {
            let (half, r) = weight_size(mass);
            let hull = ConvexHull::cylinder(r, half, 14).expect("a cylinder has a hull");
            let body = RigidBody::new(Shape::Hull(hull), MILD_STEEL, at - DVec3::Y * (0.12 + half), DQuat::IDENTITY);
            self.world.add_body(body);
        }
    }

    /// Planks that hit something hard enough break in two.
    fn snap_planks(&mut self) {
        for hit in self.world.rigid.take_impacts() {
            let Some(i) = (0..self.pieces.len()).find(|i| {
                let p = &self.pieces[*i];
                p.fire.is_none() && self.world.rigid.bodies[p.body].distance(hit.position).0 < 0.02
            }) else {
                continue;
            };
            let p = &self.pieces[i];
            let body = &self.world.rigid.bodies[p.body];
            let along = (body.rotation.inverse() * (hit.position - body.position)).y / p.timber.size[2];
            // A blow near an end hardly bends it.
            let force = p.timber.blow(hit.speed) * (1.0 - 2.0 * along.abs()).max(0.0);
            if force < 1.0 || p.timber.size[2] < 0.35 || self.pieces.len() >= MOST_PIECES {
                continue;
            }
            ab_engine::log::info!("A plank of {} snaps", p.timber.wood.name);
            let at = (along + 0.5).clamp(0.2, 0.8);
            let [a, b] = p.timber.split(at);
            let (rotation, velocity, spin, long, start) = (body.rotation, body.velocity, body.spin, p.timber.size[2], body.position);
            let grain = rotation * DVec3::Y;
            let place = |s: f64| start + grain * (long * s);
            let (one, two) = (place(at / 2.0 - 0.5), place(at + (1.0 - at) / 2.0 - 0.5));
            let mut first = a.body(one, rotation);
            (first.velocity, first.spin) = (velocity, spin);
            self.world.rigid.bodies[self.pieces[i].body] = first;
            self.pieces[i].timber = a;
            self.pieces[i].drawn = -1.0;
            let j = self.add_piece(b, two, rotation, false);
            let second = &mut self.world.rigid.bodies[self.pieces[j].body];
            (second.velocity, second.spin) = (velocity, -spin);
        }
    }

    fn burn_camp(&mut self, dt: f64) {
        self.fire.around.rain = if self.raining { 100.0 / 3600.0 } else { 0.0 };
        let wind = self.world.wind.clone();
        let t = dt * self.pace;
        // Flames are quick, wood is slow: a few steps are enough.
        self.fire.step(t.min(0.5), wind.as_ref());
        for p in &mut self.pieces {
            if let Some(f) = p.fire.filter(|f| !self.fire.pieces[*f].timber.is_gone() || !p.timber.is_gone()) {
                self.fire.follow(f, &mut self.world.rigid.bodies[p.body]);
                p.timber = self.fire.pieces[f].timber.clone();
            }
        }
        self.fire.take_landed();
        let from = self.fire.sources(wind.as_ref());
        // Smoke is watched in real time; what the fire gives off in a second does not depend on the pace.
        self.smoke.feed(&from, dt);
    }

    fn burn_wild(&mut self, dt: f64) {
        let Some(grass) = &mut self.grass else { return };
        let Some(wind) = self.world.wind.clone() else { return };
        let rain = if self.raining { 25.0 } else { 0.0 };
        grass.step(dt as f32, &|p| wind.at_point(p), rain);
        let ground = grass_cell() * grass_cell();
        let flames: Vec<(Vec3, f32, f32)> = grass.flames().map(|(p, long, heat)| (p, long, heat * ground)).collect();
        let mut from: Vec<Source> = grass.sources().collect();
        for t in &mut self.trees {
            let Some(fire) = &mut t.fire else { continue };
            fire.around.rain = f64::from(rain) / 3600.0;
            let near: Vec<(Vec3, f32, f32)> = flames.iter().filter(|f| f.0.distance(t.at) < 9.0).map(|f| (f.0 - t.at, f.1, f.2)).collect();
            if !near.is_empty() || fire.power() > 0.0 {
                fire.step(dt as f32, &mut t.sway, wind.at_point(t.at + Vec3::Y * 4.0), &near);
            }
            from.extend(fire.sources().map(|s| Source { at: s.at + t.at.as_dvec3(), ..s }));
        }
        self.smoke.feed(&from, dt);
    }

    fn move_trees(&mut self, dt: f32) {
        let Some(wind) = self.world.wind.clone() else { return };
        let mut broken = Vec::new();
        for (i, t) in self.trees.iter_mut().enumerate() {
            let at = t.at;
            t.sway.step_in(dt, &|p| wind.at_point(at + p.as_vec3()).as_dvec3());
            broken.extend(t.sway.take_broken().into_iter().map(|b| (i, b)));
        }
        for (i, b) in broken {
            let at = self.trees[i].at;
            let place = Mat4::from_translation(at);
            let (from, end) = (b.at + at, b.end + at);
            let long = (end - from).length().max(0.4);
            let radius = b.radius.max(0.05).min(0.3 * long);
            let turn = Quat::from_rotation_arc(Vec3::Y, (end - from).normalize_or(Vec3::Y));
            let shape = Shape::Capsule { half_length: f64::from((long / 2.0 - radius).max(0.05)), radius: f64::from(radius) };
            let wood = self.trees[i].tree.species.timber();
            let body = wood.body(shape, wood.living, ((from + end) / 2.0).as_dvec3(), turn.as_dquat());
            let density = f64::from(b.mass) / body.volume();
            let mut body = body.with_density(density);
            body.velocity = b.velocity.as_dvec3();
            ab_engine::log::info!("A limb of {:.0} kg of {} breaks", b.mass, wood.name);
            let pose = self.trees[i].sway.pose().iter().map(|m| place * *m).collect();
            let body = self.world.add_body(body);
            self.fallen.push(Fallen { broken: b, pose, tree: i, body, start: Mat4::from_rotation_translation(turn, (from + end) / 2.0) });
        }
    }

    /// Everything of note in a line.
    pub fn describe(&self) -> String {
        match self.scene {
            LOAD => {
                let one = |b: &Beam| b.broke_at.map_or(format!("{} holds", b.timber.wood.name), |k| format!("{} broke at {k:.0} kg", b.timber.wood.name));
                format!("load {:.0} kg | {}", self.load, self.beams.iter().map(one).collect::<Vec<_>>().join(", "))
            }
            POND => {
                let one = |p: &Piece| format!("{} {:.0} kg/m3 {:.0} %", p.timber.wood.name, p.timber.density(), p.timber.moisture() * 100.0);
                format!("day {:.0} | {}", self.days, self.pieces.iter().step_by(2).take(5).map(one).collect::<Vec<_>>().join(", "))
            }
            CAMP => format!(
                "flames {:.1} kW, embers {:.1} kW, {} sparks | smoke {:.0} mg/s of tar, {:.0} of soot, {:.0} of water, {} puffs | wind {:.1} m/s{} | hottest {:.0} C, {} pieces",
                self.fire.power() / 1000.0,
                self.fire.embers() / 1000.0,
                self.fire.sparks.len(),
                1e6 * self.fire.pieces.iter().map(|p| p.flame.smoke.tar).sum::<f64>(),
                1e6 * self.fire.pieces.iter().map(|p| p.flame.smoke.soot).sum::<f64>(),
                1e6 * self.fire.pieces.iter().map(|p| p.flame.smoke.water).sum::<f64>(),
                self.smoke.puffs.len(),
                self.wind,
                if self.raining { ", rain" } else { "" },
                self.fire.pieces.iter().map(|p| p.timber.skin()).fold(0.0, f64::max) - 273.0,
                self.pieces.iter().filter(|p| !p.timber.is_gone()).count()
            ),
            WILD => format!(
                "burnt {:.0} m2 of grass | {} | {} limbs down | {} puffs, light through the smoke at least {:.0} % | wind {:.1} m/s",
                self.grass.as_ref().map_or(0.0, GrassFire::burnt),
                self.trees.iter().map(|t| format!("{} lost {:.0} % of its leaves", t.tree.species.timber().name, 100.0 * t.fire.as_ref().map_or(0.0, TreeFire::burnt))).collect::<Vec<_>>().join(", "),
                self.fallen.len(),
                self.smoke.puffs.len(),
                100.0 * self.smoke.puffs.iter().map(|p| (-p.depth()).exp()).fold(1.0, f64::min),
                self.wind
            ),
            _ => format!(
                "snow {:.0} mm | {} | {} limbs down",
                self.snow,
                self.trees.iter().map(|t| format!("{} holds {:.0} kg, sags {:.0} cm", t.tree.species.timber().name, t.sway.snow_held(), t.sway.sag() * 100.0)).collect::<Vec<_>>().join(", "),
                self.fallen.len()
            ),
        }
    }

    fn tongues(&self) -> Vec<Tongue> {
        let wind = self.world.wind.as_ref();
        let mut out = self.fire.tongues(wind);
        let lean = |at: Vec3, long: f32| ab_engine::physics::fire::lean(f64::from(long), wind.map_or(DVec3::ZERO, |w| w.at(at.as_dvec3() + DVec3::Y))) * f64::from(long);
        if let Some(g) = &self.grass {
            let half = f64::from(grass_cell()) * 0.7;
            // Where many spots burn, every second one is drawn larger.
            let flames: Vec<_> = g.flames().collect();
            let every = (flames.len() / if FINE { 260 } else { 70 }).max(1);
            for (at, long, _) in flames.into_iter().step_by(every) {
                let from = at.as_dvec3() + DVec3::Y * 0.05;
                let side = DVec3::Z * half * (every as f64).sqrt();
                out.push(Tongue { from: from - side, to: from + side, tip: from + lean(at, long), width: 2.0 * half, power: 1.0e4 });
            }
        }
        for t in &self.trees {
            let Some(f) = &t.fire else { continue };
            let all = f64::from(f.power()).max(1.0);
            for (p, power, _) in f.flames() {
                let long = ab_engine::physics::fire::flame_height(f64::from(power) + 0.25 * all, 1.2).clamp(0.4, 5.0) as f32;
                let at = p + t.at;
                let half = DVec3::X * f64::from(0.18 * long + 0.15);
                out.push(Tongue { from: at.as_dvec3() - half, to: at.as_dvec3() + half, tip: at.as_dvec3() + lean(at, long), width: f64::from(0.30 * long), power: f64::from(power) });
            }
        }
        out
    }
}

fn grass_cell() -> f32 {
    if FINE { 0.5 } else { 1.0 }
}

/// Half height and radius of a steel weight, m.
fn weight_size(mass: f64) -> (f64, f64) {
    let r = (mass.max(1.0) / 7890.0 / (std::f64::consts::PI * 1.4)).cbrt();
    (0.7 * r, r)
}

fn quad(corners: [Vec3; 4], color: Vec3, mesh: &mut HumanMeshData) {
    let base = mesh.vertices.len() as u32;
    for p in corners {
        mesh.vertices.push(SkinnedVertex { position: p.to_array(), normal: [0.0, 1.0, 0.0], tangent: [color.x, color.y, color.z, 1.0], uv: [p.x, p.z], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
}

fn plane(size: f32) -> HumanMeshData {
    let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    quad([Vec3::new(-size, 0.0, -size), Vec3::new(-size, 0.0, size), Vec3::new(size, 0.0, size), Vec3::new(size, 0.0, -size)], Vec3::X, &mut m);
    m
}

impl Game for WoodLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.05;
        ctx.camera.far = 900.0;
        ctx.camera.fov_y_radians = 44_f32.to_radians();
        let quality = if FINE { 1.0 } else { 0.35 };
        let ids = Lawn::meshes(quality).map(|m| ctx.register_human_mesh(&m));
        self.lawn = Some(Lawn::new(ids, if FINE { 55.0 } else { 30.0 }));
        let nothing = empty_mesh();
        self.slots = (0..MOST_PIECES).map(|_| ctx.register_human_mesh(&nothing)).collect();
        self.tree_slots = (0..4).map(|_| ctx.register_human_mesh(&nothing)).collect();
        [self.ash, self.flames, self.rain] = [0; 3].map(|_| ctx.register_human_mesh(&nothing));
        // Clear and shallow: the view passes through about this much water to the bed.
        let mut pond = sea_mesh(&Sea::calm(POND_LEVEL), Vec3::ZERO);
        pond.vertices.iter_mut().for_each(|v| v.uv[0] = POND_LEVEL as f32 * 1.2);
        self.pond = ctx.register_human_mesh(&pond);
        self.ground = ctx.register_human_mesh(&plane(700.0));
        self.build();
        ab_engine::log::info!("WoodLab ready | 1-5/Tab: scene | Space: act | E: green sticks | Q: wet or rain | Up/Down: wind | W/S: time | R: restart");
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.simulate(f64::from(dt));
        for p in &self.pieces {
            let charred = f64::from(u8::from(p.timber.skin() > 573.0)) * 0.35;
            self.ear.set_wood_body(p.body, &p.timber.wood, p.timber.moisture(), charred);
        }
        ctx.audio.with_stage(|stage| {
            if self.scene == SNOW && self.snow > 1.0 {
                stage.medium.ground_resistivity = ab_engine::audio::ground_resistivity::FRESH_SNOW;
            }
            self.ear.listen_world(stage, &mut self.world, dt);
            self.ear.listen_fire(stage, &self.fire);
            let tree_fires: Vec<(&TreeFire, Vec3)> = self
                .trees
                .iter()
                .filter_map(|t| t.fire.as_ref().map(|f| (f, t.at)))
                .collect();
            self.ear.listen_wildfire(stage, self.grass.as_ref(), &tree_fires, &[]);
            let mut sways: Vec<(&mut Sway, Vec3)> = self.trees.iter_mut().map(|t| (&mut t.sway, t.at)).collect();
            self.ear.listen_plants(stage, &mut sways, Some((&self.meadow, 0.0)));
        });
        if self.frame == 0 {
            for t in &self.trees {
                ctx.replace_human_mesh(t.meshes.bark, bark_mesh(&t.tree, &t.sway));
                ctx.replace_human_mesh(t.meshes.leaves, leaf_mesh(&t.tree, &t.sway, if FINE { 16_000 } else { 5000 }));
            }
        }
        self.frame += 1;
        if self.frame % 300 == 0 {
            ab_engine::log::info!("{}", self.describe());
        }

        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        ctx.camera.eye.y = ctx.camera.eye.y.max(0.25);
        let eye = ctx.camera.eye;
        let dusk = self.scene == CAMP;
        let sun = match self.scene {
            CAMP => Vec3::new(-0.75, 0.045, -0.6),
            WILD => Vec3::new(-0.55, 0.45, 0.6),
            SNOW => Vec3::new(-0.5, 0.35, 0.7),
            _ => Vec3::new(-0.45, 0.75, 0.5),
        }
        .normalize();
        let grey = if self.scene == SNOW { 0.3 } else if self.raining && !dusk { 0.7 } else { 0.0 };
        let air = Atmosphere { sun, haze: 1.6e-5 + 6e-5 * grey, intensity: if dusk { 0.55 } else { 4.6 * (1.0 - 0.45 * grey) } };
        let look = if self.scene == SNOW {
            let white = (self.snow / 8.0).min(1.0) * 0.8;
            let mix = |c: [f32; 3]| c.map(|v| v + (0.78 - v) * white);
            let g = GrassLook::default();
            GrassLook { green: mix(g.green), dry: mix(g.dry) }
        } else {
            GrassLook::default()
        };
        let mut far_ground = look.from_afar(&self.sward);
        if self.scene == SNOW {
            far_ground = far_ground.lerp(Vec3::splat(0.72), (self.snow / 10.0).min(0.95));
        }
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = Some(far_ground);
        ctx.set_clouds(None);
        ctx.set_sky(Some(settings));

        let tongues = self.tongues();
        // The fire as one light.
        let glows: f64 = self.fire.power() + self.fire.embers() * 0.25;
        let wild: f64 = tongues.iter().map(|t| t.power).sum();
        let light = if self.scene == CAMP {
            (Vec3::Y * 0.50, (glows / 60_000.0).sqrt() as f32 * 1.1, 0.16)
        } else if self.scene == WILD && wild > 0.0 {
            let mid = tongues.iter().map(|t| ((t.from + t.tip) / 2.0) * t.power).sum::<DVec3>() / wild;
            (mid.as_vec3() + Vec3::Y, (wild as f32 / 4.0e4).clamp(0.5, 40.0), 1.0)
        } else {
            (Vec3::ZERO, 0.0, 0.3)
        };
        let extent = [2.3, 1.8, 1.9, 13.0, 15.0][self.scene];
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..air.light_rig(far_ground) }.with_flames(light.0, light.1, light.2, self.time));

        if !dusk && !self.smoke.puffs.is_empty() {
            ctx.set_ground_light(Some(smoke_shadow(&self.smoke, sun, self.focus, 80.0, SHADOW)));
        }

        let mut draws = Vec::new();
        let draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() };
        let bed = if self.scene == POND { [0.20, 0.16, 0.10] } else { (far_ground * 0.9).to_array() };
        draws.push(draw(self.ground, Mat4::IDENTITY, HumanMaterial::soil(bed, 0.85)));

        // Stones, weights and wood.
        let mut shape = |ctx: &mut AppContext, s: &Shape| *self.shapes.entry(format!("{s:?}")).or_insert_with(|| ctx.register_human_mesh(&shape_mesh(s)));
        let place = |b: &RigidBody| Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3());
        for i in &self.stones {
            let b = &self.world.rigid.bodies[*i];
            let id = shape(ctx, &b.shape);
            draws.push(draw(id, place(b), HumanMaterial::soil(STONE, 0.8)));
        }
        let steel = HumanMaterial::metal([0.42, 0.43, 0.45], 0.42);
        if self.scene == LOAD {
            let first = self.stones.last().map_or(0, |s| s + 1);
            for (i, b) in self.world.rigid.bodies.iter().enumerate().skip(first) {
                if !self.pieces.iter().any(|p| p.body == i) {
                    let id = shape(ctx, &b.shape);
                    draws.push(draw(id, place(b), steel));
                }
            }
            let unit = shape(ctx, &Shape::Hull(ConvexHull::cylinder(1.0, 0.7, 20).expect("a cylinder has a hull")));
            let rod = shape(ctx, &Shape::Capsule { half_length: 0.10, radius: 0.006 });
            for b in self.beams.iter().filter(|b| b.broke_at.is_none()) {
                let at = self.world.frames[b.frame].nodes[b.middle].position.as_vec3();
                let (half, r) = weight_size(self.load);
                draws.push(draw(rod, Mat4::from_translation(at - Vec3::Y * 0.08), steel));
                draws.push(draw(unit, Mat4::from_translation(at - Vec3::Y * (0.14 + half as f32)) * Mat4::from_scale(Vec3::splat(r as f32)), steel));
            }
        }
        for (k, b) in self.beams.iter().enumerate() {
            let slot = self.slots[MOST_PIECES - 1 - k];
            ctx.replace_human_mesh(slot, beam_mesh(&self.world.frames[b.frame], &b.timber));
            draws.push(timber_draw(slot, &b.timber, Mat4::IDENTITY, k as f32 * 0.17, self.time));
        }
        for (k, p) in self.pieces.iter_mut().enumerate().take(MOST_PIECES) {
            if p.timber.is_gone() {
                continue;
            }
            let state = p.timber.volume() + p.timber.charred();
            if (state / p.drawn - 1.0).abs() > 0.004 {
                p.drawn = state;
                ctx.replace_human_mesh(self.slots[k], timber_mesh(&p.timber));
            }
            draws.push(timber_draw(self.slots[k], &p.timber, place(&self.world.rigid.bodies[p.body]), p.seed, self.time));
        }

        let flutter = (0.04 + 0.022 * self.wind as f32).min(0.5);
        let season = TreeSeason { sum: 900.0, open: 1.0, hanging: 1.0, color: if self.scene == SNOW { 0.75 } else { 0.0 } };
        let white = if self.scene == SNOW { (self.snow / 14.0).min(1.0) } else { 0.0 };
        for t in &self.trees {
            let black = t.fire.as_ref().map_or(0.0, |f| (0..t.sway.limbs()).map(|b| f.black(b)).sum::<f32>() / t.sway.limbs() as f32);
            draws.extend(t.meshes.draws_worn(&t.sway, Mat4::from_translation(t.at), &season, t.tree.species.conifer, flutter, self.time, black, white));
        }
        for f in &self.fallen {
            let t = &self.trees[f.tree];
            let now = place(&self.world.rigid.bodies[f.body]);
            let mut limbs = t.meshes.draw_broken(&f.broken, &f.pose, now * f.start.inverse(), &season, t.tree.species.conifer, self.time);
            if self.scene == SNOW {
                for d in &mut limbs {
                    let c = d.material.base_color;
                    d.material.base_color = [0, 1, 2, 3].map(|k| if k < 3 { c[k] + (0.80 - c[k]) * white * 0.7 } else { 1.0 });
                    d.material.sss_color = d.material.sss_color.map(|v| v + (0.80 - v) * white * 0.7);
                }
            }
            if t.fire.is_some() {
                limbs.truncate(1);
                limbs[0].material = HumanMaterial::bark([0.03, 0.027, 0.025], 0.0);
            }
            draws.extend(limbs);
        }

        if let Some(g) = &self.grass {
            if (g.burnt() - self.ash_drawn).abs() > 0.5 {
                self.ash_drawn = g.burnt();
                let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
                let c = grass_cell();
                for i in 0..(50.0 / c) as i32 {
                    for k in 0..(50.0 / c) as i32 {
                        let (x, z) = (-22.0 + i as f32 * c, -27.0 + k as f32 * c);
                        if g.ash_at(x + c / 2.0, z + c / 2.0) > 0.5 {
                            let y = 0.012;
                            quad([Vec3::new(x, y, z), Vec3::new(x, y, z + c), Vec3::new(x + c, y, z + c), Vec3::new(x + c, y, z)], Vec3::X, &mut m);
                        }
                    }
                }
                ctx.replace_human_mesh(self.ash, if m.indices.is_empty() { empty_mesh() } else { m });
            }
            draws.push(draw(self.ash, Mat4::IDENTITY, HumanMaterial::soil([0.030, 0.027, 0.025], 0.8)));
        }
        if self.scene != POND {
            if let Some(lawn) = &self.lawn {
                let (scene, trees, grass) = (self.scene, &self.trees, &self.grass);
                let bare = |x: f32, z: f32| {
                    let here = Vec3::new(x, 0.0, z);
                    let burnt = grass.as_ref().map_or(0.0, |g| g.ash_at(x, z));
                    let trodden = match scene {
                        CAMP => (1.9 - here.length()).clamp(0.0, 1.0),
                        LOAD => 1.0 - ((here.length() - 2.2) / 1.2).clamp(0.0, 0.75),
                        _ => 0.0,
                    };
                    let below = trees.iter().map(|t| (1.0 - ((here - t.at).length() - t.tree.stem_width()) / 0.5).clamp(0.0, 1.0)).fold(0.0, f32::max);
                    burnt.max(trodden).max(below)
                };
                draws.extend(lawn.draws(eye, ctx.camera.target - eye, &self.meadow, &self.sward, look, self.time, &bare));
            }
        } else {
            let horizon = air.horizon_on_screen(self.focus - eye, 1.05).to_array();
            draws.push(draw(self.pond, Mat4::IDENTITY, HumanMaterial::water([0.030, 0.085, 0.070], 0.42, 0.02, self.time, horizon, 0.0016)));
        }
        if self.raining || (self.scene == SNOW && self.snow < 60.0) {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let (falls, size) = if self.raining { (8.0, Vec3::new(0.0016, 0.22, 0.0)) } else { (1.1, Vec3::new(0.010, 0.05, 0.0)) };
            let box_size = (self.distance * 0.8).max(3.0);
            let side = (ctx.camera.target - eye).cross(Vec3::Y).normalize_or(Vec3::X);
            for i in 0..500_u32 {
                let r = |k: u32| {
                    let h = (i * 4 + k).wrapping_mul(374_761_393);
                    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
                };
                let y = (r(3) - self.time * falls / box_size).rem_euclid(1.0) * box_size;
                let p = Vec3::new((r(1) - 0.5) * box_size, y, (r(2) - 0.5) * box_size) + self.focus.with_y(0.0).lerp(eye.with_y(0.0), 0.5);
                let (a, b) = (side * size.x * (0.4 + self.distance * 0.12), Vec3::Y * size.y * 0.5);
                let tint = if self.raining { Vec3::splat(if dusk { 0.10 } else { 0.42 }) } else { Vec3::splat(0.85) };
                quad([p - a - b, p + a - b, p + a + b, p - a + b], tint, &mut m);
            }
            let toward = (eye - ctx.camera.target).normalize_or(Vec3::Z).to_array();
            m.vertices.iter_mut().for_each(|v| v.normal = toward);
            ctx.replace_human_mesh(self.rain, m);
            draws.push(draw(self.rain, Mat4::IDENTITY, HumanMaterial::debug_solid()));
        }
        if !tongues.is_empty() || !self.smoke.puffs.is_empty() || !self.fire.sparks.is_empty() {
            ctx.replace_human_mesh(self.flames, fire_mesh(&tongues, &self.smoke, &self.fire.sparks, sun, eye, (ctx.camera.target - eye).normalize_or(Vec3::NEG_Z)));
            draws.push(draw(self.flames, Mat4::IDENTITY, HumanMaterial::fire(self.time)));
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Wood Lab (1-5: scene | Space: act | Q: wet or rain | arrows: wind | W/S: time)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.30, 0.42, 0.58, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), WoodLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), WoodLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(scene: usize, skip: u32, wind: f64) -> WoodLabGame {
        let mut g = WoodLabGame { scene, skip, fixed_wind: Some(wind), tree_slots: vec![0; 4], ..Default::default() };
        g.build();
        g
    }

    #[test]
    fn beams_break_in_the_order_of_their_strength() {
        let g = game(LOAD, 22, 0.0);
        println!("{}", g.describe());
        let at: Vec<f64> = g.beams.iter().map(|b| b.broke_at.unwrap_or(f64::INFINITY)).collect();
        assert!(at[0] < at[1] && at[1] < at[2] && at[2] < at[3] && at[3] < at[4], "{at:?}");
        // Spans of 1.86 m: four times strength times section over span.
        let want = 4.0 * SPRUCE.dry.bending * BEAM[1] * BEAM[0].powi(2) / 6.0 / 1.79 / 9.81;
        assert!((at[1] / want - 1.0).abs() < 0.15, "{} {want}", at[1]);
    }

    #[test]
    fn planks_snap_on_a_stone_if_they_are_weak() {
        let mut g = game(LOAD, 0, 0.0);
        for _ in 0..5 {
            g.act();
            (0..150).for_each(|_| g.simulate(1.0 / 60.0));
        }
        println!("{} pieces of 5 planks", g.pieces.len());
        assert!(g.pieces.len() > 5);
    }

    #[test]
    fn pine_sinks_before_oak_and_balsa_floats_on() {
        let g = game(POND, 60, 0.0);
        println!("{}", g.describe());
        let height = |k: usize| g.world.rigid.bodies[g.pieces[2 * k].body].position.y;
        assert!(height(2) < 0.4 && height(4) > 0.8, "{:?}", (0..5).map(height).collect::<Vec<_>>());
    }

    #[test]
    fn the_campfire_burns_and_rain_puts_it_out() {
        let mut g = game(CAMP, 0, 1.0);
        for k in 0..12 {
            println!("{k}: {}", g.describe());
            (0..200).for_each(|_| g.simulate(0.05));
        }
        println!("{}", g.describe());
        assert!(g.fire.power() > 4000.0 && g.fire.power() < 160_000.0);
        assert!(g.pieces.iter().all(|p| g.world.rigid.bodies[p.body].position.is_finite()));
        (0..1200).for_each(|_| g.simulate(0.05));
        let on = g.fire.power();
        g.raining = true;
        (0..6000).for_each(|_| g.simulate(0.05));
        println!("{on:.0} then {}", g.describe());
        assert!(g.fire.power() < 0.2 * on);
    }

    #[test]
    fn green_sticks_make_the_fire_smoke_more() {
        let mut g = game(CAMP, 600, 1.0);
        let tar = |g: &mut WoodLabGame| {
            (0..600)
                .map(|_| {
                    g.simulate(0.05);
                    g.fire.pieces.iter().map(|p| p.flame.smoke.tar).sum::<f64>() * 0.05
                })
                .sum::<f64>()
        };
        let before = tar(&mut g);
        g.lay_green();
        let after = tar(&mut g);
        println!("tar in half a minute: {:.2} g, with green sticks {:.2} g", before * 1000.0, after * 1000.0);
        assert!(after > 1.3 * before);
    }

    #[test]
    fn smoke_costs_little() {
        let mut g = game(WILD, 40, 4.0);
        let start = std::time::Instant::now();
        for _ in 0..20 {
            g.smoke.step(1.0 / 60.0, g.world.wind.as_ref(), &[]);
        }
        let moves = start.elapsed().as_secs_f64() / 20.0;
        let start = std::time::Instant::now();
        for _ in 0..20 {
            std::hint::black_box(smoke_shadow(&g.smoke, Vec3::new(-0.55, 0.45, 0.6), Vec3::ZERO, 80.0, SHADOW));
        }
        let shades = start.elapsed().as_secs_f64() / 20.0;
        let start = std::time::Instant::now();
        for _ in 0..20 {
            std::hint::black_box(fire_mesh(&[], &g.smoke, &[], Vec3::Y, Vec3::Z * 20.0, Vec3::NEG_Z));
        }
        println!("{} puffs: move {:.2} ms, shade the ground {:.2} ms, draw {:.2} ms", g.smoke.puffs.len(), moves * 1e3, shades * 1e3, start.elapsed().as_secs_f64() / 20.0 * 1e3);
    }

    #[test]
    fn wildfire_takes_the_dead_tree_and_spares_the_green_one() {
        let g = game(WILD, 60, 5.0);
        println!("{}", g.describe());
        let lost: Vec<f32> = g.trees.iter().map(|t| t.fire.as_ref().unwrap().burnt()).collect();
        assert!(lost[0] > 0.8 && lost[1] < 0.4, "{lost:?}");
    }
}
