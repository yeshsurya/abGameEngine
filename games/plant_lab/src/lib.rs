//! `plant_lab` — grass and trees that grow, bend, change with the seasons and break.
//!
//! - `1` to `5` or `Tab`: choose the scene
//!   1. a meadow: gusts run over it, and a ball leaves a trail
//!   2. a tree from seedling to full size, a year every second or so
//!   3. a small wood through the year
//!   4. a storm that breaks limbs off
//!   5. an orchard: buds, blossom, leaves and rest, driven by the sugar that each tree makes
//! - `Up` `Down`: more or less wind; time in scenes 2, 3 and 5 runs faster with `W`, slower with `S`
//! - `Space`: kick the ball (1), plant the next kind of tree (2), leap ahead (3, 5), more
//!   wind at once (4)
//! - `Q`    : mow the grass (1); a drought begins or ends (2, 3, 5)
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom

use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::physics::roughness;
use ab_engine::plant::season::{year_of_growth, Day};
use ab_engine::plant::{Bloom, Broken};
use ab_engine::plants::{bark_mesh, flower_color, flower_draw, flower_mesh, grass_mesh, leaf_mesh, loose_leaves_mesh, GrassLook, Lawn, TreeLook, TreeMeshes};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = ["meadow", "a tree grows", "a year in the wood", "storm", "orchard"];
const MEADOW: usize = 0;
const GROWTH: usize = 1;
const YEAR: usize = 2;
const STORM: usize = 3;
const ORCHARD: usize = 4;
/// Kinds of tree in one scene at most, and meshes for each: bark, leaves and flowers.
const MODELS: usize = 4;
const PARTS: usize = 3;
const FINE: bool = cfg!(not(target_arch = "wasm32"));
const KINDS: [(Species, &str, u16); 3] = [(Species::OAK, "oak", 24), (Species::BIRCH, "birch", 19), (Species::SPRUCE, "spruce", 26)];
const LATITUDE: f32 = 50.0;
/// Loose leaves at most.
const MOST_LOOSE: usize = 2500;

/// A kind of tree with its meshes; many trees of a wood can share one.
struct Model {
    tree: Tree,
    sway: Sway,
    meshes: TreeMeshes,
}

struct Standing {
    model: usize,
    at: Vec3,
    turn: f32,
    size: f32,
    /// Each tree moves by itself.
    sway: Sway,
}

struct Fallen {
    broken: Broken,
    pose: Vec<Mat4>,
    model: usize,
    body: usize,
    /// Where the body was when it broke off.
    start: Mat4,
}

struct Loose {
    petal: bool,
    at: Vec3,
    turn: Quat,
    spin: Vec3,
    size: f32,
    lies: bool,
}

pub struct PlantLabGame {
    scene: usize,
    world: PhysicsWorld,
    meadow: Meadow,
    sward: Sward,
    /// Leaves in scenes where time stands still.
    season: TreeSeason,
    climate: Seasons,
    /// What the trees of each model live through, where time runs.
    lives: Vec<Life>,
    models: Vec<Model>,
    trees: Vec<Standing>,
    fallen: Vec<Fallen>,
    loose: Vec<Loose>,
    kind: usize,
    drought: bool,
    /// Day of the year, with its fraction, and days per second.
    day: f32,
    pace: f32,
    year_left: f32,
    wind: f64,
    time: f32,
    frame: u32,
    seed: u32,
    lawn: Option<Lawn>,
    /// Registered meshes: bark, leaves and flowers for each model, ground, ball, loose leaves and petals.
    slots: Vec<usize>,
    ground: usize,
    ball: usize,
    litter: usize,
    petals: usize,
    skip: u32,
    fixed_look: Option<[f32; 3]>,
    fixed_wind: Option<f64>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    changed: Vec<usize>,
    ear: PhysicsEar,
}

impl Default for PlantLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            meadow: Meadow::new([0.0; 2], 1.0, 1, 0.3),
            sward: Sward::default(),
            season: TreeSeason::default(),
            climate: Seasons::BELGIUM,
            lives: Vec::new(),
            models: Vec::new(),
            trees: Vec::new(),
            fallen: Vec::new(),
            loose: Vec::new(),
            kind: 0,
            drought: false,
            day: 160.0,
            pace: 0.0,
            year_left: 0.0,
            wind: 5.0,
            time: 0.0,
            frame: 0,
            seed: 11,
            lawn: None,
            slots: Vec::new(),
            ground: 0,
            ball: 0,
            litter: 0,
            petals: 0,
            skip: 0,
            fixed_look: None,
            fixed_wind: None,
            yaw: 0.0,
            pitch: 0.2,
            distance: 8.0,
            focus: Vec3::ZERO,
            changed: Vec::new(),
            ear: PhysicsEar::new(),
        }
    }
}

fn full_summer() -> TreeSeason {
    TreeSeason { sum: 900.0, open: 1.0, hanging: 1.0, color: 0.0 }
}

impl PlantLabGame {
    /// Starts in a scene after some years (scene 2) or days (scene 3); used by the `capture` example.
    pub fn with_state(mut self, scene: usize, skip: u32, look: Option<[f32; 3]>, wind: Option<f32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = skip;
        self.fixed_look = look;
        self.fixed_wind = wind.map(f64::from);
        self
    }

    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1 << 24) as f32
    }

    fn add_model(&mut self, tree: Tree) -> usize {
        let i = self.models.len();
        let meshes = TreeMeshes { bark: self.slots[PARTS * i], leaves: self.slots[PARTS * i + 1], look: TreeLook::of(&tree.species) };
        self.models.push(Model { sway: Sway::new(&tree), tree, meshes });
        self.changed.push(i);
        i
    }

    fn plant(&mut self, model: usize, at: Vec3, turn: f32, size: f32) {
        self.trees.push(Standing { model, at, turn, size, sway: self.models[model].sway.clone() });
    }

    /// Leaves of the trees of a model as they are now.
    fn season_of(&self, model: usize) -> TreeSeason {
        self.lives.get(model).map_or(self.season, |l| l.season)
    }

    /// Starts the lives of all models at midwinter and runs them up to a day.
    fn begin_lives(&mut self, until: u32) {
        self.climate = Seasons { latitude: LATITUDE, swing: 8.5, ..Seasons::BELGIUM };
        self.lives = self.models.iter().map(|m| Life::new(&m.tree)).collect();
        self.day = 0.0;
        for _ in 0..until {
            self.pass_day();
        }
    }

    fn build(&mut self) {
        self.lives.clear();
        self.models.clear();
        self.trees.clear();
        self.fallen.clear();
        self.loose.clear();
        self.changed.clear();
        self.seed = 11;
        self.drought = false;
        self.season = full_summer();
        self.sward = Sward { green: 170.0, straw: 30.0, ..Default::default() };
        self.day = 165.0;
        self.wind = self.fixed_wind.unwrap_or([6.0, 3.0, 4.0, 16.0, 3.0][self.scene]);
        self.world = PhysicsWorld::with_wind(Wind::new(self.wind, [1.0, 0.25], roughness::GRASS, 7));
        let (cell, count) = if FINE { (0.5, 72) } else { (0.75, 40) };
        let half = cell * count as f32 / 2.0;
        self.meadow = Meadow::new([-half, -half], cell, count, 0.3);
        self.meadow.recovery = 90.0;
        let years = |k: usize| KINDS[k].2;
        match self.scene {
            MEADOW => {
                for k in 0..3 {
                    self.add_model(Tree::grown(KINDS[k].0, Vec3::ZERO, 3 + k as u32, years(k)));
                }
                for (m, x, z, turn, size) in [(0, -11.0, -24.0, 0.4, 1.0), (1, 12.0, -27.0, 1.9, 0.9), (1, 16.0, -33.0, 4.0, 1.0), (2, -27.0, -38.0, 2.2, 1.1), (2, -33.0, -34.0, 0.7, 0.9), (0, 30.0, -44.0, 3.0, 1.1)] {
                    self.plant(m, Vec3::new(x, 0.0, z), turn, size);
                }
                let mut ball = RigidBody::new(Shape::Sphere { radius: 0.35 }, MILD_STEEL, DVec3::new(-5.0, 0.36, 0.6), DQuat::IDENTITY).with_density(120.0);
                ball.velocity = DVec3::new(4.5, 0.0, -0.4);
                self.world.add_body(ball);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.15, 0.13, 7.0, Vec3::new(0.0, 0.7, 0.0));
            }
            GROWTH => {
                self.add_model(Tree::new(KINDS[self.kind].0, Vec3::ZERO, 3));
                self.plant(0, Vec3::ZERO, 0.0, 1.0);
                self.pace = 1.2;
                self.year_left = 1.0;
                self.sward.green = 80.0;
                (self.yaw, self.pitch, self.distance, self.focus) = (0.5, 0.10, 22.0, Vec3::Y * 5.0);
                for _ in 0..std::mem::take(&mut self.skip) {
                    self.grow_year();
                }
            }
            YEAR => {
                for k in 0..3 {
                    self.add_model(Tree::grown(KINDS[k].0, Vec3::ZERO, 3 + k as u32, years(k) - 3));
                }
                self.sward.green = 40.0;
                self.sward.straw = 45.0;
                self.pace = 5.0;
                // Trees at least a few meters apart, denser to the back.
                let mut places: Vec<Vec3> = Vec::new();
                for _ in 0..400 {
                    let at = Vec3::new(self.random() * 60.0 - 30.0, 0.0, self.random() * -42.0 - 1.0);
                    if places.len() < if FINE { 22 } else { 9 } && at.length() > 7.0 && places.iter().all(|p| p.distance(at) > 7.0) {
                        places.push(at);
                    }
                }
                for (i, at) in places.into_iter().enumerate() {
                    let (turn, size) = (self.random() * std::f32::consts::TAU, 0.75 + 0.35 * self.random());
                    self.plant([0, 1, 1, 2, 0, 1, 2][i % 7], at, turn, size);
                }
                self.begin_lives(60);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.0, 0.03, 9.0, Vec3::Y * 3.0);
                for _ in 0..std::mem::take(&mut self.skip) {
                    self.pass_day();
                }
            }
            ORCHARD => {
                for (k, (species, years)) in [(Species::APPLE, 13), (Species::APPLE, 10), (Species::BIRCH, 17), (Species::OAK, 23)].into_iter().enumerate() {
                    self.add_model(Tree::grown(species, Vec3::ZERO, 5 + k as u32, years));
                }
                self.sward.green = 25.0;
                self.sward.straw = 10.0;
                self.pace = 3.0;
                for (i, (m, x, z)) in [(0, 0.0, 0.0), (1, 5.6, -2.6), (1, -5.4, -4.6), (0, 1.6, -7.8), (0, 9.5, -9.0), (1, -9.6, -10.6), (2, -19.0, -20.0), (2, 13.0, -23.0), (3, -8.5, -31.0), (3, 25.0, -30.0)].into_iter().enumerate() {
                    self.plant(m, Vec3::new(x, 0.0, z), i as f32 * 2.1, 1.0);
                }
                self.begin_lives(60);
                (self.yaw, self.pitch, self.distance, self.focus) = (0.12, 0.04, 6.4, Vec3::new(0.7, 1.75, 0.0));
                for _ in 0..std::mem::take(&mut self.skip) {
                    self.pass_day();
                }
            }
            _ => {
                for k in 0..3 {
                    self.add_model(Tree::grown(KINDS[k].0, Vec3::ZERO, 3 + k as u32, years(k)));
                }
                for (m, x, z, turn) in [(0, -7.0, -4.0, 0.4), (1, 7.0, 0.0, 1.9), (2, 17.0, -9.0, 4.0)] {
                    self.plant(m, Vec3::new(x, 0.0, z), turn, 1.0);
                }
                (self.yaw, self.pitch, self.distance, self.focus) = (0.0, 0.06, 27.0, Vec3::new(3.0, 5.5, 0.0));
            }
        }
        if let Some(look) = self.fixed_look {
            [self.yaw, self.pitch, self.distance] = look;
        }
        self.meadow.length = self.sward.height();
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    /// Weather of a day of the year.
    fn weather(&mut self, day: f32) -> Day {
        let mut out = self.climate.next(day);
        if self.drought {
            out.rain = 0.0;
        }
        out
    }

    fn grow_year(&mut self) {
        let days: Vec<Day> = (0..365).map(|d| self.weather(d as f32)).collect();
        let good = (year_of_growth(days) * 1.15).min(1.0);
        let Some(model) = self.models.first_mut() else { return };
        if model.tree.joints.len() > 9000 {
            return;
        }
        model.tree.grow(good, &|_| 1.0);
        model.sway = Sway::new(&model.tree);
        let (sway, height) = (model.sway.clone(), model.tree.height());
        if let Some(t) = self.trees.first_mut() {
            t.sway = sway;
        }
        self.changed.push(0);
        if self.fixed_look.is_none() {
            self.distance = 5.0 + 1.55 * height;
        }
        self.focus = Vec3::Y * (0.6 + 0.45 * height);
    }

    fn pass_day(&mut self) {
        self.day += 1.0;
        if self.day >= 365.0 {
            self.day -= 365.0;
        }
        let day = self.weather(self.day);
        self.sward.pass(&day);
        // Orchards are kept short.
        if self.scene == ORCHARD && self.sward.height() > 0.11 {
            self.sward.mow(0.05);
        }
        self.meadow.length = self.sward.height();
        for m in 0..self.lives.len() {
            let life = &mut self.lives[m];
            let before = (life.season, life.flowers);
            life.pass(&day, self.wind as f32 * 1.6);
            let (after, year) = ((life.season, life.flowers), life.last);
            if after.0.open == 0.0 && before.0.open > 0.0 || (life.habit.turns == 0.0 && year != Default::default() && after.1.opened == 0.0 && before.1.opened > 0.0) {
                self.new_year(m);
                continue;
            }
            // Leaves and petals that let go fly off.
            if after.0.color > 0.3 {
                self.shed(m, (before.0.leaves() - after.0.leaves()).max(0.0), 700.0, false);
            }
            if self.lives[m].habit.bloom == Bloom::Petals {
                self.shed(m, (after.1.faded - before.1.faded).max(0.0) * after.1.set, 1100.0, true);
            }
        }
        if (20.0..120.0).contains(&self.day) {
            // Last year's leaves rot; petals wither within days.
            let keep = self.loose.len() * 9 / 10;
            self.loose.truncate(keep.max(self.loose.len().min(60)));
        }
        if self.day > 140.0 && self.day < 200.0 {
            self.loose.clear();
        }
    }

    /// In the orchard, trees grow by the wood that their sugar paid for.
    fn new_year(&mut self, m: usize) {
        if self.scene != ORCHARD || self.models[m].tree.joints.len() > 9000 {
            return;
        }
        let good = self.lives[m].good_year();
        let model = &mut self.models[m];
        model.tree.grow(good, &|_| 1.0);
        model.sway = Sway::new(&model.tree);
        self.lives[m].grown(&model.tree);
        for t in self.trees.iter_mut().filter(|t| t.model == m) {
            t.sway = model.sway.clone();
        }
        self.changed.push(m);
    }

    /// A share of the leaves or petals of the trees of a model comes off; `all` of them stand for a full crown.
    fn shed(&mut self, model: usize, share: f32, all: f32, petal: bool) {
        let from: Vec<usize> = (0..self.trees.len()).filter(|t| self.trees[*t].model == model).collect();
        let count = ((share * all) as usize).min(200);
        if from.is_empty() || self.models[model].tree.species.conifer {
            return;
        }
        for _ in 0..count {
            let t = from[(self.random() * from.len() as f32) as usize % from.len()];
            let tree = &self.trees[t];
            let (joints, at, size, turn) = (&self.models[tree.model].tree.joints, tree.at, tree.size, tree.turn);
            let j = joints[(self.seed >> 4) as usize % joints.len()].end;
            let place = at + Quat::from_rotation_y(turn) * j * size;
            let spin = Vec3::new(self.random() - 0.5, self.random() - 0.5, self.random() - 0.5) * 9.0;
            let leaf = Loose { at: place, turn: Quat::from_rotation_y(self.random() * 6.0), spin, size: if petal { 0.022 } else { 0.09 + 0.06 * self.random() }, lies: false, petal };
            if self.loose.len() < MOST_LOOSE {
                self.loose.push(leaf);
            } else {
                let i = (self.random() * MOST_LOOSE as f32) as usize % MOST_LOOSE;
                self.loose[i] = leaf;
            }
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
            match self.scene {
                MEADOW => {
                    let away = (self.focus - ctx.camera.eye).with_y(0.0).normalize_or(Vec3::NEG_Z).as_dvec3();
                    let ball = &mut self.world.rigid.bodies[0];
                    ball.wake();
                    ball.velocity += away * 5.0 + DVec3::Y * 1.5;
                }
                GROWTH => {
                    self.kind = (self.kind + 1) % KINDS.len();
                    chosen = Some(GROWTH);
                }
                YEAR => (0..80).for_each(|_| self.pass_day()),
                ORCHARD => (0..30).for_each(|_| self.pass_day()),
                _ => self.wind += 6.0,
            }
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            if self.scene == MEADOW {
                self.sward.mow(0.06);
                self.meadow.length = self.sward.height();
            } else {
                self.drought = !self.drought;
                ab_engine::log::info!("{}", if self.drought { "It stops raining." } else { "Rain comes back." });
            }
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        self.wind = (self.wind + f64::from((held(KeyCode::Up) - held(KeyCode::Down)) * 6.0 * dt)).clamp(0.0, 60.0);
        self.pace = (self.pace * (1.0 + (held(KeyCode::W) - held(KeyCode::S)) * dt)).clamp(0.05, 30.0);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(-0.4, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(1.5, 60.0);
    }

    fn simulate(&mut self, dt: f32) {
        self.time += dt;
        match self.scene {
            GROWTH => {
                self.year_left -= dt * self.pace;
                if self.year_left <= 0.0 {
                    self.year_left = 1.0;
                    self.grow_year();
                }
            }
            YEAR | ORCHARD => {
                self.year_left -= dt * self.pace;
                while self.year_left <= 0.0 {
                    self.year_left += 1.0;
                    self.pass_day();
                }
            }
            _ => {}
        }
        if let Some(wind) = &mut self.world.wind {
            wind.speed = self.wind;
        }
        self.world.step(f64::from(dt));
        let Some(wind) = self.world.wind.clone() else { return };
        self.meadow.step(dt, &wind, &self.world.rigid.bodies);

        let leafy: Vec<f32> = (0..self.models.len()).map(|m| self.season_of(m).leaves()).collect();
        let mut broken = Vec::new();
        for (i, t) in self.trees.iter_mut().enumerate() {
            let model = &self.models[t.model];
            t.sway.leafiness = if model.tree.species.conifer { 1.0 } else { leafy[t.model] };
            // The tree is worked out where it grew; the wind comes from where it stands.
            let turn = Quat::from_rotation_y(t.turn);
            let (at, size) = (t.at, t.size);
            t.sway.step_in(dt, &|p| {
                let place = at + turn * p.as_vec3() * size;
                (turn.inverse() * wind.at_point(place)).as_dvec3()
            });
            broken.extend(t.sway.take_broken().into_iter().map(|b| (i, b)));
        }
        for (i, b) in broken {
            self.let_fall(i, b);
        }
        self.blow_leaves(dt, &wind);
    }

    /// Turns a limb that broke off into a thing that falls.
    fn let_fall(&mut self, tree: usize, b: Broken) {
        let t = &self.trees[tree];
        let place = Mat4::from_rotation_translation(Quat::from_rotation_y(t.turn), t.at) * Mat4::from_scale(Vec3::splat(t.size));
        let (at, end) = (place.transform_point3(b.at), place.transform_point3(b.end));
        let long = (end - at).length().max(0.4);
        let radius = (b.radius * t.size).max(0.05).min(0.3 * long);
        let turn = Quat::from_rotation_arc(Vec3::Y, (end - at).normalize_or(Vec3::Y));
        let half = (long / 2.0 - radius).max(0.05);
        let shape = Shape::Capsule { half_length: f64::from(half), radius: f64::from(radius) };
        let mut body = RigidBody::new(shape, MILD_STEEL, ((at + end) / 2.0).as_dvec3(), turn.as_dquat());
        let density = f64::from(b.mass) / body.volume();
        body = body.with_density(density);
        body.velocity = (Quat::from_rotation_y(t.turn) * b.velocity).as_dvec3();
        let start = Mat4::from_rotation_translation(turn, (at + end) / 2.0);
        let pose: Vec<Mat4> = t.sway.pose().iter().map(|m| place * *m).collect();
        let model = t.model;
        ab_engine::log::info!("A limb of {:.0} kg breaks in {:.0} m/s of wind", b.mass, self.wind);
        let body = self.world.add_body(body);
        self.fallen.push(Fallen { broken: b, pose, model, body, start });
    }

    fn blow_leaves(&mut self, dt: f32, wind: &Wind) {
        for l in self.loose.iter_mut().filter(|l| !l.lies) {
            let air = wind.at_point(l.at);
            // Leaves sink at about a meter and a half per second and rock as they go.
            let sink = if l.petal { 0.7 } else { 1.4 };
            let rock = Vec3::new((self.time * 3.0 + l.size * 900.0).sin(), 0.0, (self.time * 2.6 + l.size * 700.0).cos()) * 0.7;
            l.at += (air + rock + Vec3::NEG_Y * sink) * dt;
            l.turn = (Quat::from_scaled_axis(l.spin * dt) * l.turn).normalize();
            if l.at.y < 0.05 {
                l.lies = true;
                l.at.y = 0.02 + self.meadow.length * if l.petal { 0.9 } else { 0.5 } * (l.size * 311.0).fract();
                let flat = Quat::from_rotation_arc(l.turn * Vec3::Y, Vec3::Y).slerp(Quat::IDENTITY, 0.12);
                l.turn = flat * l.turn;
            }
        }
        self.loose.retain(|l| l.at.with_y(0.0).length() < 70.0);
    }

    /// Everything of note in a line.
    pub fn describe(&self) -> String {
        match self.scene {
            GROWTH => {
                let t = &self.models[0].tree;
                format!(
                    "{} years | {} | {:.1} m high, {:.1} m wide, stem {:.0} cm | {:.0} m2 of leaves, {:.0} kg of wood | sways {:.2} times a second",
                    t.age,
                    KINDS[self.kind].1,
                    t.height(),
                    t.width(),
                    t.stem_width() * 100.0,
                    t.leaf_area(),
                    t.wood_mass(),
                    self.models[0].sway.frequency()
                )
            }
            STORM => format!(
                "wind {:.0} m/s | stress {:.0} % of the strength | {} limbs broken",
                self.wind,
                100.0 * self.trees.iter().map(|t| t.sway.strain).fold(0.0, f32::max),
                self.fallen.len()
            ),
            ORCHARD => {
                let one = |m: usize, name: &str| {
                    let l = &self.lives[m];
                    format!(" | {name}: {:.0} % in leaf, {:.0} % in bloom, sugar {:.0} % full, {:.1} g/m2 bound today", l.season.leaves() * 100.0, l.flowers.open() * 100.0, l.fullness() * 100.0, l.today.gross)
                };
                format!("day {:.0}{}{}{}", self.day, one(0, "apple"), one(2, "birch"), one(3, "oak"))
            }
            _ => format!(
                "day {:.0} | wind {:.0} m/s | grass {:.0} cm, {:.0} % green, soil water {:.0} mm | oaks {:.0} % in leaf, {:.0} % turned",
                self.day,
                self.wind,
                self.sward.height() * 100.0,
                self.sward.greenness() * 100.0,
                self.sward.soil.water,
                self.season_of(0).leaves() * 100.0,
                self.season_of(0).color * 100.0
            ),
        }
    }

    fn sun(&self) -> Vec3 {
        let mut s = ab_engine::physics::sun::toward_sun(LATITUDE, self.day, [15.8, 14.5, 10.6, 15.0, 10.0][self.scene]);
        if self.scene == YEAR || self.scene == ORCHARD {
            // Keep it on the side of the viewer's left.
            s = Vec3::new(-s.x.abs().max(0.35), s.y.max(0.2), s.z.max(0.2)).normalize();
        }
        s
    }

    /// Crowns keep light from the grass below them.
    fn bare(&self, x: f32, z: f32) -> f32 {
        let below = self.trees.iter().map(|t| {
            let d = (Vec3::new(x, 0.0, z) - t.at).length();
            let stem = self.models[t.model].tree.stem_width() * t.size;
            (1.0 - (d - stem) / 0.5).clamp(0.0, 1.0).max(0.45 * (1.0 - d / 5.0).max(0.0))
        });
        below.fold(0.0, f32::max)
    }
}

fn plane(size: f32) -> HumanMeshData {
    let corner = |x: f32, z: f32| SkinnedVertex {
        position: [x * size, 0.0, z * size],
        normal: [0.0, 1.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [x * size, z * size],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    };
    HumanMeshData { vertices: vec![corner(-1.0, -1.0), corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0)], indices: vec![0, 1, 2, 0, 2, 3] }
}

impl Game for PlantLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.08;
        ctx.camera.far = 900.0;
        ctx.camera.fov_y_radians = 48_f32.to_radians();
        let quality = if FINE { 1.0 } else { 0.35 };
        let ids = Lawn::meshes(quality).map(|m| ctx.register_human_mesh(&m));
        self.lawn = Some(Lawn::new(ids, if FINE { 60.0 } else { 32.0 }));
        let small = grass_mesh(1.0, 1, 1, 0.01, 1);
        self.slots = (0..MODELS * PARTS).map(|_| ctx.register_human_mesh(&small)).collect();
        self.litter = ctx.register_human_mesh(&small);
        self.petals = ctx.register_human_mesh(&small);
        self.ground = ctx.register_human_mesh(&plane(65.0));
        self.ball = ctx.register_human_mesh(&shape_mesh(&Shape::Sphere { radius: 0.35 }));
        self.build();
        ab_engine::log::info!("PlantLab ready | 1-5/Tab: scene | Up/Down: wind | W/S: time | Space: act | Q: mow or drought | R: restart");
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.frame += 1;
        self.simulate(dt);
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
            let mut sways: Vec<(&mut Sway, Vec3)> = if self.scene == GROWTH {
                self.models.iter_mut().map(|m| (&mut m.sway, Vec3::ZERO)).collect()
            } else {
                self.trees.iter_mut().map(|t| (&mut t.sway, t.at)).collect()
            };
            self.ear.listen_plants(stage, &mut sways, Some((&self.meadow, 0.0)));
        });
        if self.frame % 300 == 0 {
            ab_engine::log::info!("{}", self.describe());
        }
        for i in std::mem::take(&mut self.changed) {
            if let Some(m) = self.models.get(i) {
                let most = if FINE { 16_000 } else { 5000 };
                ctx.replace_human_mesh(m.meshes.bark, bark_mesh(&m.tree, &m.sway));
                ctx.replace_human_mesh(m.meshes.leaves, leaf_mesh(&m.tree, &m.sway, most));
                if let Some(l) = self.lives.get(i) {
                    let most = if FINE { 24_000 } else { 5000 };
                    ctx.replace_human_mesh(self.slots[PARTS * i + 2], flower_mesh(&m.tree, &m.sway, l.habit.bloom, most));
                }
            }
        }

        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        ctx.camera.eye.y = ctx.camera.eye.y.max(0.45);
        let eye = ctx.camera.eye;
        let look = GrassLook::default();
        let far_ground = look.from_afar(&self.sward);
        let stormy = ((self.wind - 14.0) / 20.0).clamp(0.0, 1.0) as f32;
        let air = Atmosphere { sun: self.sun(), haze: 1.6e-5 + 6e-5 * stormy, intensity: 4.6 * (1.0 - 0.35 * stormy) };
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = Some(far_ground);
        ctx.set_clouds(None);
        ctx.set_sky(Some(settings));
        let extent = [15.0, (self.distance * 0.95).max(5.0), 26.0, 19.0, 11.0][self.scene];
        let shadow_focus = if self.scene == YEAR { Vec3::new(0.0, 0.0, -14.0) } else { self.focus };
        ctx.set_human_light_rig(HumanLightRig { shadow_focus, shadow_extent: extent, ..air.light_rig(far_ground) });

        let mut draws = vec![HumanDrawCall {
            mesh_id: self.ground,
            model: Mat4::IDENTITY,
            material: HumanMaterial::soil((far_ground * 0.9).to_array(), 0.85),
            bone_matrices: Vec::new(),
        }];
        // Leaves flutter from a light breeze on.
        let flutter = (0.04 + 0.022 * self.wind as f32).min(0.5);
        for t in &self.trees {
            let m = &self.models[t.model];
            let place = Mat4::from_scale_rotation_translation(Vec3::splat(t.size), Quat::from_rotation_y(t.turn), t.at);
            draws.extend(m.meshes.draws(&t.sway, place, &self.season_of(t.model), m.tree.species.conifer, flutter, self.time));
            if let Some(l) = self.lives.get(t.model) {
                draws.extend(flower_draw(self.slots[PARTS * t.model + 2], l.habit.bloom, &l.flowers, &t.sway, place, 0.3 * flutter, self.time));
            }
        }
        for f in &self.fallen {
            let m = &self.models[f.model];
            let b = &self.world.rigid.bodies[f.body];
            let now = Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3());
            draws.extend(m.meshes.draw_broken(&f.broken, &f.pose, now * f.start.inverse(), &self.season_of(f.model), m.tree.species.conifer, self.time));
        }
        if self.scene == MEADOW {
            let b = &self.world.rigid.bodies[0];
            let mut paint = HumanMaterial::standard([0.72, 0.10, 0.05, 1.0]);
            paint.roughness = 0.35;
            draws.push(HumanDrawCall { mesh_id: self.ball, model: Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3()), material: paint, bone_matrices: Vec::new() });
        }
        for petal in [false, true] {
            let flying: Vec<_> = self.loose.iter().filter(|l| l.petal == petal).map(|l| (l.at, l.turn, l.size)).collect();
            if flying.is_empty() {
                continue;
            }
            let mesh = if petal { self.petals } else { self.litter };
            ctx.replace_human_mesh(mesh, loose_leaves_mesh(&flying));
            let material = if petal {
                let white = flower_color(Bloom::Petals, 1.0, 0.0);
                HumanMaterial::leaves(white, white, [1.0, 1.0, 0.0], 0.0, self.time)
            } else {
                HumanMaterial::leaves(TreeLook::of(&Species::OAK).autumn, [0.42, 0.24, 0.03], [1.0, 1.0, 0.7], 0.0, self.time)
            };
            draws.push(HumanDrawCall { mesh_id: mesh, model: Mat4::IDENTITY, material, bone_matrices: Vec::new() });
        }
        if let Some(lawn) = &self.lawn {
            draws.extend(lawn.draws(eye, ctx.camera.target - eye, &self.meadow, &self.sward, look, self.time, &|x, z| self.bare(x, z)));
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Plant Lab (1-5: scene | Up/Down: wind | W/S: time | Space: act | Q: mow or drought)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.30, 0.42, 0.58, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), PlantLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), PlantLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(scene: usize, wind: f64) -> PlantLabGame {
        let mut g = PlantLabGame { scene, fixed_wind: Some(wind), slots: (0..MODELS * PARTS).collect(), ..Default::default() };
        g.build();
        g
    }

    #[test]
    fn a_ball_rolls_a_trail_into_the_meadow() {
        let mut g = game(MEADOW, 3.0);
        (0..120).for_each(|_| g.simulate(1.0 / 60.0));
        let x = g.world.rigid.bodies[0].position.x as f32;
        assert!(x > -2.0, "{x}");
        assert!(g.meadow.at(x - 1.5, 0.4).pressed > 0.4 && g.meadow.at(x + 4.0, 5.0).pressed == 0.0);
    }

    #[test]
    fn the_wood_turns_and_sheds() {
        let mut g = game(YEAR, 4.0);
        let mut most = 0.0_f32;
        while g.day < 350.0 {
            g.pass_day();
            most = most.max(g.season_of(0).leaves());
        }
        let left = g.season_of(0).leaves();
        assert!(most > 0.98 && left < 0.05 && g.loose.len() > 300, "{most} {left} {}", g.loose.len());
    }

    #[test]
    fn the_orchard_blooms_and_grows_on_its_sugar() {
        let mut g = game(ORCHARD, 3.0);
        let before: Vec<usize> = g.models.iter().map(|m| m.tree.joints.len()).collect();
        let (mut birch, mut apple, mut petals) = (0.0, 0.0, 0);
        while g.day < 200.0 {
            g.pass_day();
            if birch == 0.0 && g.lives[2].flowers.open() > 0.3 { birch = g.day; }
            if apple == 0.0 && g.lives[0].flowers.open() > 0.3 { apple = g.day; }
            petals = petals.max(g.loose.iter().filter(|l| l.petal).count());
        }
        assert!(birch > 60.0 && apple > birch && petals > 100, "{birch} {apple} {petals}");
        (0..220).for_each(|_| g.pass_day());
        assert!(g.models.iter().zip(&before).all(|(m, b)| m.tree.joints.len() > *b));
    }

    #[test]
    fn a_hurricane_breaks_limbs_and_a_breeze_does_not() {
        let run = |wind| {
            let mut g = game(STORM, wind);
            (0..420).for_each(|_| g.simulate(1.0 / 60.0));
            g.fallen.len()
        };
        assert_eq!(run(8.0), 0);
        assert!(run(45.0) > 0);
    }
}
