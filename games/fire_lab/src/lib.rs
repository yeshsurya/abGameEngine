//! `fire_lab` — wind drives fire, and fire makes wind.
//!
//! - `1` to `3` or `Tab`: choose the scene
//!   1. a grass fire runs to a break and up a hill; embers may jump the break, and a wall gives shelter
//!   2. a backfire is lit ahead of a grass fire and gets drawn toward it
//!   3. a pan of fuel behind a wall, where the air turns: a fire whirl
//! - `Space`: light the grass again elsewhere (1), light the backfire (2), more or less fuel (3)
//! - `E`    : give the air a twist, so that a whirl forms (all)
//! - `Up` `Down`: more or less wind
//! - `Q`    : rain on or off
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom

use std::sync::Arc;

use ab_engine::clouds::sky_settings;
use ab_engine::ground::ground_draw;
use ab_engine::math::DVec3;
use ab_engine::physics::fire::{flame_height, lean, Tongue};
use ab_engine::physics::firewind::{Break, Plume};
use ab_engine::physics::smoke::{Mix, Source};
use ab_engine::physics::wood::Around;
use ab_engine::physics::roughness;
use ab_engine::plant::wildfire::{dead_moisture, grass_moisture};
use ab_engine::plant::Broken;
use ab_engine::plants::{bark_mesh, leaf_mesh, GrassLook, Lawn, TreeLook, TreeMeshes};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_engine::timber::empty_mesh;

const SCENES: usize = 3;
const TITLES: [&str; SCENES] = ["hillside", "backfire", "whirl"];
const HILL: usize = 0;
const BACKFIRE: usize = 1;
const WHIRL: usize = 2;
const FINE: bool = cfg!(not(target_arch = "wasm32"));
const CELL: f32 = if FINE { 1.0 } else { 1.5 };
/// Half the side of the field, m.
const FIELD: f32 = 66.0;
/// Middle of the bare strip, and half its width, m.
const STRIP: f32 = 4.0;
const HALF_STRIP: f32 = 4.0;
/// Air on a hot, dry day.
const WARM: f32 = 307.0;
const DAMP: f32 = 0.15;
/// The pan of fuel: half its side, m, and heat of its fire, W.
const PAN: f32 = 0.7;
const PAN_POWER: [f32; 2] = [1.6e6, 4.0e6];

struct Standing {
    tree: Tree,
    sway: Sway,
    at: Vec3,
    meshes: TreeMeshes,
    fire: TreeFire,
}

/// A limb on its way down.
struct Fallen {
    broken: Broken,
    pose: Vec<Mat4>,
    tree: usize,
    down: f32,
    speed: f32,
}

pub struct FireLabGame {
    scene: usize,
    wind: Wind,
    land: Arc<Land>,
    grass: Option<GrassFire>,
    embers: Embers,
    smoke: Smoke,
    trees: Vec<Standing>,
    fallen: Vec<Fallen>,
    meadow: Meadow,
    sward: Sward,
    rich: usize,
    backfire: bool,
    raining: bool,
    speed: f32,
    /// Grass fires that embers have lit, and those beyond the strip.
    spots: [usize; 2],
    time: f32,
    steps: u32,
    /// Time that the fires in trees have yet to go through, s.
    owed: f32,
    frame: u32,
    lawn: Option<Lawn>,
    ground: usize,
    plain: usize,
    walls: usize,
    flames: usize,
    rain: usize,
    tree_slots: Vec<usize>,
    drawn: f32,
    skip: u32,
    fixed_look: Option<[f32; 3]>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for FireLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            wind: Wind::calm(),
            land: Arc::new(Land::new([0.0; 2], 1.0, [2, 2], |_, _| 0.0)),
            grass: None,
            embers: Embers::default(),
            smoke: Smoke::default(),
            trees: Vec::new(),
            fallen: Vec::new(),
            meadow: Meadow::new([0.0; 2], 1.0, 1, 0.3),
            sward: Sward::default(),
            rich: 0,
            backfire: false,
            raining: false,
            speed: 5.0,
            spots: [0; 2],
            time: 0.0,
            steps: 0,
            owed: 0.0,
            frame: 0,
            lawn: None,
            ground: 0,
            plain: 0,
            walls: 0,
            flames: 0,
            rain: 0,
            tree_slots: Vec::new(),
            drawn: -1.0,
            skip: 0,
            fixed_look: None,
            yaw: 0.0,
            pitch: 0.2,
            distance: 40.0,
            focus: Vec3::ZERO,
            ear: PhysicsEar::new(),
        }
    }
}

/// Way across the strip: it bends a little.
fn from_strip(x: f32, z: f32) -> f32 {
    x - STRIP - 3.0 * (z * 0.045).sin()
}

impl FireLabGame {
    /// Starts in a scene after some seconds; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, skip: u32, look: Option<[f32; 3]>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = skip;
        self.fixed_look = look;
        self
    }

    fn build(&mut self) {
        self.trees.clear();
        self.fallen.clear();
        self.embers = Embers::default();
        self.embers.most = if FINE { 700 } else { 250 };
        self.smoke = Smoke::new(if FINE { 22.0 } else { 7.0 }, if FINE { 480 } else { 120 });
        (self.smoke.temperature, self.smoke.humidity) = (f64::from(WARM), f64::from(DAMP));
        (self.grass, self.raining, self.backfire, self.spots, self.rich, self.drawn, self.time) = (None, false, false, [0; 2], 0, -1.0, 0.0);
        self.speed = [6.0, 2.5, 7.0][self.scene];
        let hill = self.scene == HILL;
        let shape = |x: f32, z: f32| {
            if !hill {
                return 0.0;
            }
            let edge = |v: f32| ((FIELD + 14.0 - v.abs()) / 26.0).clamp(0.0, 1.0);
            let soft = |t: f32| t * t * (3.0 - 2.0 * t);
            (15.0 * (-((x - 42.0) / 21.0).powi(2) - ((z + 8.0) / 34.0).powi(2)).exp() + 0.35 * (2.0 + (x * 0.11).sin() + (z * 0.13 + x * 0.05).cos())) * soft(edge(x)) * soft(edge(z))
        };
        let cell = 2.0;
        let n = ((2.0 * FIELD + 30.0) / cell) as usize + 1;
        let mut land = Land::new([-FIELD - 15.0; 2], cell, [n, n], shape);
        let toward = [1.0, 0.08];
        land.blow(Vec3::new(1.0, 0.0, 0.08));
        self.land = Arc::new(land);
        self.wind = Wind::new(f64::from(self.speed), toward, roughness::GRASS, 11);
        self.wind.land = Some(self.land.clone());
        self.sward = Sward { green: 12.0, straw: 330.0, ..Default::default() };
        let count = (2.0 * FIELD / CELL) as usize;
        let field = || {
            let mut g = GrassFire::new([-FIELD; 2], CELL, count, 0.34, 0.95, grass_moisture(WARM, DAMP)).on(self.land.clone());
            g.grows = true;
            g
        };
        match self.scene {
            HILL => {
                let mut g = field();
                let mut each = |keep: &dyn Fn(f32, f32) -> bool| {
                    for i in 0..count * count {
                        let (x, z) = (-FIELD + (i % count) as f32 * CELL + CELL / 2.0, -FIELD + (i / count) as f32 * CELL + CELL / 2.0);
                        if !keep(x, z) {
                            g.clear(x, z);
                        }
                    }
                };
                each(&|x, z| from_strip(x, z).abs() > HALF_STRIP);
                for k in -16..=16 {
                    g.light(-52.0, k as f32 * CELL);
                }
                self.grass = Some(g);
                self.wind.breaks = vec![Break { from: [-26.0, 14.0], to: [-26.0, 34.0], tall: 3.0 }];
                for (i, (x, z)) in [(-7.0, -13.0), (-9.5, 2.0)].into_iter().enumerate() {
                    let tree = Tree::grown(Species::SPRUCE, Vec3::ZERO, 3 + i as u32, 13);
                    let slot = |k: usize| self.tree_slots.get(2 * i + k).copied().unwrap_or(0);
                    let meshes = TreeMeshes { bark: slot(0), leaves: slot(1), look: TreeLook::of(&Species::SPRUCE) };
                    let sway = Sway::new(&tree);
                    let mut fire = TreeFire::new(&tree, &sway, dead_moisture(WARM, DAMP), 1.0);
                    fire.around = Around { temperature: f64::from(WARM), humidity: f64::from(DAMP), ..Default::default() };
                    self.trees.push(Standing { tree, sway, at: Vec3::new(x, self.land.height(x, z), z), meshes, fire });
                }
                (self.yaw, self.pitch, self.distance, self.focus) = (-0.78, 0.27, 66.0, Vec3::new(2.0, 4.0, 0.0));
            }
            BACKFIRE => {
                let mut g = field();
                for k in -30..=30 {
                    g.light(-30.0, k as f32 * CELL);
                }
                self.grass = Some(g);
                (self.yaw, self.pitch, self.distance, self.focus) = (-0.95, 0.36, 46.0, Vec3::new(-6.0, 1.0, 0.0));
            }
            _ => {
                self.wind.breaks = vec![Break { from: [-3.0, -10.0], to: [-3.0, 0.0], tall: 4.0 }];
                self.wind.gustiness = 0.4;
                (self.yaw, self.pitch, self.distance, self.focus) = (0.5, 0.10, 21.0, Vec3::new(-0.5, 4.2, -1.0));
            }
        }
        self.frame = 0;
        if let Some(look) = self.fixed_look {
            [self.yaw, self.pitch, self.distance] = look;
        }
        let (cell, count) = if FINE { (0.8, 60) } else { (1.2, 32) };
        let half = cell * count as f32 / 2.0;
        self.meadow = Meadow::new([-half, -half], cell, count, self.sward.height());
        self.meadow.length = self.sward.height();
        for _ in 0..std::mem::take(&mut self.skip) * 30 {
            self.simulate(1.0 / 30.0);
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn act(&mut self) {
        match (self.scene, &mut self.grass) {
            (HILL, Some(g)) => {
                // Behind the wall and beside it.
                for k in 0..18 {
                    g.light(-34.0, 16.0 + k as f32 * CELL);
                }
            }
            (BACKFIRE, Some(g)) if !self.backfire => {
                self.backfire = true;
                for k in -30..=30 {
                    g.light(2.0, k as f32 * CELL);
                }
            }
            (WHIRL, _) => self.rich = 1 - self.rich,
            _ => {}
        }
    }

    fn handle_input(&mut self, ctx: &AppContext, dt: f32) {
        let input = &ctx.input;
        let keys = [KeyCode::Key1, KeyCode::Key2, KeyCode::Key3];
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
            self.twist();
        }
        if input.is_key_just_pressed(KeyCode::Q) {
            self.raining = !self.raining;
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.build();
        }
        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        self.speed = (self.speed + (held(KeyCode::Up) - held(KeyCode::Down)) * 4.0 * dt).clamp(0.0, 20.0);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(-0.1, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(3.0, 130.0);
    }

    /// Turns the air at the tallest flames, as strongly as in a good whirl.
    fn twist(&mut self) {
        let long = self.wind.fires.plumes.iter().map(|p| p.long).fold(0.0, f32::max);
        self.wind.fires.twist(0.45 * (9.81 * long).sqrt(), 14.0);
    }

    fn pan(&self) -> Option<Plume> {
        let power = PAN_POWER[self.rich];
        (self.scene == WHIRL && !self.raining).then(|| Plume { at: DVec3::ZERO, power, long: flame_height(f64::from(power), f64::from(2.0 * PAN)) as f32, wide: 2.0 * PAN, group: 0 })
    }

    fn simulate(&mut self, dt: f64) {
        self.time += dt as f32;
        self.steps = self.steps.wrapping_add(1);
        self.owed += dt as f32;
        self.wind.speed = f64::from(self.speed);
        self.wind.step(dt, &[]);
        let rain = if self.raining { 25.0 } else { 0.0 };
        let mut plumes: Vec<Plume> = self.pan().into_iter().collect();
        let mut from: Vec<Source> = plumes.iter().map(|p| Source { at: p.at + DVec3::Y * f64::from(0.8 * p.long), width: f64::from(p.wide), heat: 0.7 * f64::from(p.power), mix: Mix { soot: f64::from(p.power) * 2.2e-10, ..Default::default() } }).collect();
        let land = self.land.clone();
        if let Some(grass) = &mut self.grass {
            grass.step_in(dt as f32, &|p, fire| self.wind.at_grass_fire(p.as_dvec3(), fire).as_vec3(), rain);
            plumes.extend(grass.plumes(if FINE { 7.0 } else { 11.0 }));
            from.extend(grass.sources());
            let below: Vec<(Vec3, f32, f32)> = if self.trees.is_empty() { Vec::new() } else { grass.flames().map(|(p, long, heat)| (p, long, heat * CELL * CELL)).collect() };
            // Limbs burn slowly: every fourth step will do.
            let owed = if self.steps % 4 == 0 { std::mem::take(&mut self.owed) } else { 0.0 };
            for (i, t) in self.trees.iter_mut().enumerate() {
                t.fire.around.rain = f64::from(rain) / 3600.0;
                let near: Vec<(Vec3, f32, f32)> = below.iter().filter(|f| f.0.distance(t.at) < 9.0).map(|f| (f.0 - t.at, f.1, f.2)).collect();
                if owed > 0.0 && (!near.is_empty() || t.fire.power() > 0.0) {
                    t.fire.step(owed, &mut t.sway, self.wind.at_point(t.at + Vec3::Y * 4.0), &near);
                }
                let power = t.fire.power();
                if power > 5.0e4 {
                    let tall = t.tree.height();
                    plumes.push(Plume { at: t.at.as_dvec3(), power, long: (tall * 0.7).max(flame_height(f64::from(power), 2.0) as f32), wide: 2.0, group: 1_000_000 + i as u32 });
                    // Bark, twigs and cones make far more embers than grass does.
                    for _ in 0..2 {
                        if self.embers.chance(power * 1.0e-6 * dt as f32) {
                            self.embers.throw(t.at.as_dvec3() + DVec3::Y * f64::from(0.6 * tall));
                        }
                    }
                }
                from.extend(t.fire.sources().map(|s| Source { at: s.at + t.at.as_dvec3(), ..s }));
            }
        }
        self.wind.burn(dt, plumes);
        self.embers.step(dt, &self.wind, &|x, z| f64::from(land.height(x as f32, z as f32)));
        for e in self.embers.take_landed() {
            let Some(grass) = &mut self.grass else { continue };
            let p = e.spark.position;
            let blows = self.wind.at(p + DVec3::Y * 0.5).length() as f32;
            if rain == 0.0 && self.embers.chance(Embers::lights(&e, grass.moisture, blows)) && grass.light(p.x as f32, p.z as f32) {
                self.spots[0] += 1;
                self.spots[1] += usize::from(from_strip(p.x as f32, p.z as f32) > HALF_STRIP);
            }
        }
        if !from.is_empty() {
            self.smoke.feed(&from, dt);
        }
        self.smoke.rain = f64::from(rain);
        self.smoke.step(dt, Some(&self.wind), &[]);
        self.move_trees(dt as f32);
    }

    fn move_trees(&mut self, dt: f32) {
        for (i, t) in self.trees.iter_mut().enumerate() {
            let (at, wind) = (t.at, &self.wind);
            // Two heights are enough: the crown is small against most gusts.
            let tall = f64::from(t.tree.height());
            let [low, high] = [0.25, 0.9].map(|s| wind.at(at.as_dvec3() + DVec3::Y * tall * s));
            t.sway.step_in(dt, &|p| low.lerp(high, (p.y / tall).clamp(0.0, 1.0)));
            for broken in t.sway.take_broken() {
                let pose = t.sway.pose().iter().map(|m| Mat4::from_translation(at) * *m).collect();
                self.fallen.push(Fallen { broken, pose, tree: i, down: 0.0, speed: 0.0 });
            }
        }
        for f in &mut self.fallen {
            let most = f.broken.at.y.min(f.broken.end.y).max(0.0);
            f.speed += 9.81 * dt;
            f.down = (f.down + f.speed * dt).min(most);
        }
    }

    /// Everything of note in a line.
    pub fn describe(&self) -> String {
        let f = &self.wind.fires;
        let power: f32 = f.plumes.iter().map(|p| p.power).sum::<f32>() + 0.0;
        let whirl = f.whirls.iter().max_by(|a, b| a.tall.total_cmp(&b.tall)).map_or("no whirl".to_string(), |w| format!("a whirl {:.0} m high in flames that would stand {:.1} m, air turns at {:.0} m/s", w.tall, w.plain, w.speed(w.core).abs()));
        let grass = self.grass.as_ref().map_or(String::new(), |g| format!("burnt {:.0} m2, {} fires, {} lit by embers, {} of them beyond the strip | ", g.burnt(), g.fires(), self.spots[0], self.spots[1]));
        format!("wind {:.1} m/s | {grass}{:.0} MW, {} embers | {whirl}", self.speed, power.max(0.0) / 1e6, self.embers.flying.len())
    }

    fn tongues(&self) -> Vec<Tongue> {
        let mut out = whirl_tongues(&self.wind, self.time);
        if let Some(g) = &self.grass {
            out.extend(grass_tongues(g, &self.wind, CELL, if FINE { 700 } else { 120 }));
        }
        if let Some(p) = self.pan() {
            for k in 0..7 {
                let a = k as f64 * 2.4;
                let from = DVec3::new(a.cos(), 0.0, a.sin()) * f64::from(PAN) * 0.62 * (k as f64 / 6.0).sqrt() + DVec3::Y * 0.12;
                let long = f64::from(p.long) * (1.0 - 0.07 * k as f64);
                let half = DVec3::new(-a.sin(), 0.0, a.cos()) * 0.35;
                out.push(Tongue { from: from - half, to: from + half, tip: from + lean(long, self.wind.at(from + DVec3::Y * 0.5 * long)) * long, width: 0.8, power: 5.0e5 });
            }
        }
        for t in &self.trees {
            let all = f64::from(t.fire.power()).max(1.0);
            for (p, power, _) in t.fire.flames() {
                let long = flame_height(f64::from(power) + 0.25 * all, 1.2).clamp(0.4, 5.0);
                let at = (p + t.at).as_dvec3();
                let half = DVec3::X * (0.18 * long + 0.15);
                out.push(Tongue { from: at - half, to: at + half, tip: at + lean(long, self.wind.at(at)) * long, width: 0.30 * long, power: f64::from(power) });
            }
        }
        out
    }

    /// How bare the ground is at a place, 0..1: ash, the strip, and what lies below things.
    fn bare(&self, x: f32, z: f32) -> f32 {
        let strip = if self.scene == HILL { ((HALF_STRIP + 0.4 - from_strip(x, z).abs()) / 0.8).clamp(0.0, 1.0) } else { 0.0 };
        let pan = if self.scene == WHIRL { ((9.0 - x.hypot(z)) / 2.0).clamp(0.0, 1.0) } else { 0.0 };
        let burnt = self.grass.as_ref().map_or(0.0, |g| g.ash_at(x, z));
        strip.max(pan).max(burnt)
    }
}

fn boxed(mesh: &mut HumanMeshData, low: Vec3, high: Vec3, color: [f32; 3]) {
    for axis in 0..3 {
        for up in [false, true] {
            let mut n = Vec3::ZERO;
            n[axis] = if up { 1.0 } else { -1.0 };
            let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = mesh.vertices.len() as u32;
            for (u, v) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let mut p = if up { high } else { low };
                p[a] = if u == 0 { low[a] } else { high[a] };
                p[b] = if v == 0 { low[b] } else { high[b] };
                mesh.vertices.push(SkinnedVertex { position: p.to_array(), normal: n.to_array(), tangent: [color[0], color[1], color[2], 1.0], uv: [0.0; 2], joints: [0; 4], weights: [0.0; 4] });
            }
            mesh.indices.extend(if up { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] }.map(|i| base + i));
        }
    }
}

impl Game for FireLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.1;
        ctx.camera.far = 1500.0;
        ctx.camera.fov_y_radians = 44_f32.to_radians();
        let ids = Lawn::meshes(if FINE { 1.0 } else { 0.3 }).map(|m| ctx.register_human_mesh(&m));
        self.lawn = Some(Lawn::new(ids, if FINE { 75.0 } else { 36.0 }));
        let nothing = empty_mesh();
        self.tree_slots = (0..4).map(|_| ctx.register_human_mesh(&nothing)).collect();
        [self.ground, self.plain, self.walls, self.flames, self.rain] = [0; 5].map(|_| ctx.register_human_mesh(&nothing));
        self.build();
        ab_engine::log::info!("FireLab ready | 1-3/Tab: scene | Space: act | E: twist the air | Up/Down: wind | Q: rain | R: restart");
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.simulate(f64::from(dt));
        self.meadow.step(dt, &self.wind, &[]);
        ctx.audio.with_stage(|stage| {
            stage.medium.temperature = WARM;
            stage.medium.humidity = DAMP;
            stage.medium.wind = self.wind.at(stage.listener.position.as_dvec3()).as_vec3();
            stage.obstacles.clear();
            for b in &self.wind.breaks {
                let base = self.land.height(0.5 * (b.from[0] + b.to[0]), 0.5 * (b.from[1] + b.to[1]));
                stage.obstacles.push(AcousticObstacle::Wall {
                    from: b.from,
                    to: b.to,
                    base,
                    height: b.tall,
                });
            }
            let tree_fires: Vec<(&TreeFire, Vec3)> = self.trees.iter().map(|t| (&t.fire, t.at)).collect();
            self.ear.listen_wildfire(
                stage,
                self.grass.as_ref(),
                &tree_fires,
                &self.wind.fires.whirls,
            );
            if self.scene == WHIRL && self.wind.fires.whirls.is_empty() {
                stage.set_emitter(
                    EmitterId(902),
                    Vec3::Y * 0.8,
                    Vec3::ZERO,
                    0.05,
                    ContinuousKind::Fire {
                        heat_power_w: PAN_POWER[self.rich],
                        pyrolysis_crackle: 0.15,
                        steam_kg_s: 0.0,
                        whirl_spin: 0.0,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(902));
            }
            let mut sways: Vec<(&mut Sway, Vec3)> = self.trees.iter_mut().map(|t| (&mut t.sway, t.at)).collect();
            self.ear.listen_plants(stage, &mut sways, Some((&self.meadow, 0.0)));
        });
        if self.frame == 0 {
            for t in &self.trees {
                ctx.replace_human_mesh(t.meshes.bark, bark_mesh(&t.tree, &t.sway));
                ctx.replace_human_mesh(t.meshes.leaves, leaf_mesh(&t.tree, &t.sway, if FINE { 12_000 } else { 4000 }));
            }
            let mut walls = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            for b in &self.wind.breaks {
                let y = self.land.height(b.from[0], b.from[1]).min(self.land.height(b.to[0], b.to[1]));
                boxed(&mut walls, Vec3::new(b.from[0] - 0.15, y - 0.5, b.from[1]), Vec3::new(b.to[0] + 0.15, y + b.tall, b.to[1]), [0.36, 0.33, 0.29]);
            }
            if self.scene == WHIRL {
                boxed(&mut walls, Vec3::new(-PAN, 0.0, -PAN), Vec3::new(PAN, 0.12, PAN), [0.05, 0.05, 0.055]);
            }
            ctx.replace_human_mesh(self.walls, if walls.indices.is_empty() { empty_mesh() } else { walls });
        }
        self.frame += 1;
        if self.frame % 300 == 0 {
            ab_engine::log::info!("{}", self.describe());
        }

        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);
        let e = ctx.camera.eye;
        ctx.camera.eye.y = e.y.max(self.land.height(e.x, e.z) + 0.6);
        let eye = ctx.camera.eye;
        let ahead = ctx.camera.target - eye;
        let look = ahead.normalize_or(Vec3::NEG_Z);
        // The whirl stands at dusk, so that one sees what its own light does.
        let dusk = self.scene == WHIRL;
        let sun = if dusk { Vec3::new(-0.70, 0.050, -0.65) } else { Vec3::new(-0.45, 0.42, 0.65) }.normalize();
        let grey = if self.raining { 0.7 } else { 0.0 };
        let air = Atmosphere { sun, haze: 2.0e-5 + 6e-5 * grey, intensity: if dusk { 0.6 } else { 4.4 } * (1.0 - 0.45 * grey) };
        let grass_look = GrassLook::default();
        let far = grass_look.from_afar(&self.sward);
        let mut settings = sky_settings(air, 0.0, self.time);
        settings.ground = Some(far);
        ctx.set_clouds(None);
        ctx.set_sky(Some(settings));

        let tongues = self.tongues();
        // One light for all that burns, at the strongest part of it.
        let mut light = (Vec3::ZERO, 0.0, 0.3);
        if let Some(p) = self.wind.fires.plumes.iter().max_by(|a, b| a.power.total_cmp(&b.power)) {
            let tall = self.wind.fires.whirls.iter().filter(|w| w.at.distance(p.at) < 4.0).map(|w| w.tall).fold(p.long, f32::max);
            light = (p.at.as_vec3() + Vec3::Y * (0.4 * tall + 0.5), (p.power * if self.scene == WHIRL { 2.2e-5 } else { 5.0e-6 }).clamp(0.5, 60.0), (0.5 * p.wide).clamp(0.3, 2.0));
        }
        let extent = [48.0, 34.0, 12.0][self.scene];
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..air.light_rig(far) }.with_flames(light.0, light.1, light.2, self.time));
        if !self.smoke.puffs.is_empty() {
            ctx.set_ground_light(Some(smoke_shadow(&self.smoke, sun, self.focus, 150.0, if FINE { 64 } else { 32 })));
        }

        let burnt = self.grass.as_ref().map_or(0.0, GrassFire::burnt);
        if (burnt - self.drawn).abs() > 4.0 || self.frame % 45 == 1 {
            self.drawn = burnt;
            let color = |x: f32, z: f32| {
                let ash = self.grass.as_ref().map_or(0.0, |g| g.ash_at(x, z).max(g.ash_at(x + 0.7, z)).max(g.ash_at(x, z + 0.7)));
                let bare = self.bare(x, z) * (1.0 - ash);
                let grass = far;
                let soil = Vec3::new(0.25, 0.185, 0.12);
                grass.lerp(soil, bare).lerp(Vec3::new(0.030, 0.027, 0.025), ash).to_array()
            };
            ctx.replace_human_mesh(self.ground, land_mesh(&self.land, &color));
        }
        let mut draws = vec![ground_draw(self.ground, self.time), ground_draw(self.walls, self.time)];
        if self.frame == 1 {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let s = 1400.0;
            boxed(&mut m, Vec3::new(-s, -2.0, -s), Vec3::new(s, -0.02, s), (far * 0.9).to_array());
            ctx.replace_human_mesh(self.plain, m);
        }
        draws.push(HumanDrawCall { mesh_id: self.plain, model: Mat4::from_translation(Vec3::Y * -0.03), material: HumanMaterial::soil((far * 0.9).to_array(), 0.85), bone_matrices: Vec::new() });

        let season = TreeSeason { sum: 900.0, open: 1.0, hanging: 1.0, color: 0.5 };
        let flutter = (0.04 + 0.022 * self.speed).min(0.5);
        for t in &self.trees {
            let black = (0..t.sway.limbs()).map(|b| t.fire.black(b)).sum::<f32>() / t.sway.limbs() as f32;
            draws.extend(t.meshes.draws_worn(&t.sway, Mat4::from_translation(t.at), &season, t.tree.species.conifer, flutter, self.time, black, 0.0));
        }
        for f in &self.fallen {
            let t = &self.trees[f.tree];
            let mut limbs = t.meshes.draw_broken(&f.broken, &f.pose, Mat4::from_translation(Vec3::NEG_Y * f.down), &season, t.tree.species.conifer, self.time);
            limbs.truncate(1);
            limbs[0].material = HumanMaterial::bark([0.03, 0.027, 0.025], 0.0);
            draws.extend(limbs);
        }
        if let Some(lawn) = &self.lawn {
            let land = &self.land;
            draws.extend(lawn.draws_on(eye, ahead, &self.meadow, &self.sward, grass_look, self.time, &|x, z| self.bare(x, z), &|x, z| land.height(x, z)));
        }
        if self.raining {
            let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
            let size = self.distance * 0.9;
            let side = look.cross(Vec3::Y).normalize_or(Vec3::X);
            for i in 0..500_u32 {
                let r = |k: u32| {
                    let h = (i * 4 + k).wrapping_mul(374_761_393);
                    let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
                    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
                };
                let y = (r(3) - self.time * 8.0 / size).rem_euclid(1.0) * size;
                let p = Vec3::new((r(1) - 0.5) * size, y, (r(2) - 0.5) * size) + self.focus.lerp(eye.with_y(0.0), 0.6);
                let (a, b) = (side * 0.0007 * (0.4 + self.distance * 0.12), Vec3::Y * 0.2);
                let base = m.vertices.len() as u32;
                for q in [p - a - b, p + a - b, p + a + b, p - a + b] {
                    m.vertices.push(SkinnedVertex { position: q.to_array(), normal: (-look).to_array(), tangent: [0.42, 0.42, 0.42, 1.0], uv: [0.0; 2], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] });
                }
                m.indices.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
            }
            ctx.replace_human_mesh(self.rain, m);
            draws.push(HumanDrawCall { mesh_id: self.rain, model: Mat4::IDENTITY, material: HumanMaterial::debug_solid(), bone_matrices: Vec::new() });
        }
        let sparks = self.embers.sparks();
        if !tongues.is_empty() || !self.smoke.puffs.is_empty() || !sparks.is_empty() {
            // A puff stands for more smoke than one sees at once: many of them together hide things, not each alone.
            let mut seen = self.smoke.clone();
            for p in &mut seen.puffs {
                p.mix = p.mix * (0.8 / p.depth()).min(1.0);
            }
            ctx.replace_human_mesh(self.flames, fire_mesh(&tongues, &seen, &sparks, sun, eye, look));
            draws.push(HumanDrawCall { mesh_id: self.flames, model: Mat4::IDENTITY, material: HumanMaterial::fire(self.time), bone_matrices: Vec::new() });
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Fire Lab (1-3: scene | Space: act | E: twist the air | arrows: wind | Q: rain)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.42, 0.46, 0.52, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), FireLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), FireLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(scene: usize) -> FireLabGame {
        let mut g = FireLabGame { scene, tree_slots: vec![0; 4], ..Default::default() };
        g.build();
        g
    }

    /// Plays some seconds with prints, and returns how long a frame took, ms.
    fn play(g: &mut FireLabGame, seconds: u32) -> f64 {
        let start = std::time::Instant::now();
        for s in 0..seconds {
            (0..30).for_each(|_| g.simulate(1.0 / 30.0));
            if s % 15 == 14 {
                println!("{:.0} s: {}", g.time, g.describe());
            }
        }
        start.elapsed().as_secs_f64() * 1000.0 / f64::from(seconds * 30)
    }

    /// Burnt spots in a part of the field.
    fn burnt(g: &FireLabGame, part: impl Fn(f32, f32) -> bool) -> usize {
        let n = (2.0 * FIELD) as i32;
        (0..n * n).map(|i| ((i % n) as f32 - FIELD + 0.5, (i / n) as f32 - FIELD + 0.5)).filter(|(x, z)| part(*x, *z) && from_strip(*x, *z).abs() > HALF_STRIP + 1.0 && g.grass.as_ref().unwrap().ash_at(*x, *z) > 0.5).count()
    }

    #[test]
    fn embers_jump_the_strip_more_in_dry_grass() {
        let mut g = game(HILL);
        let ms = play(&mut g, 100);
        println!("{ms:.1} ms a frame");
        assert!(g.spots[1] > 0 && burnt(&g, |x, z| from_strip(x, z) > HALF_STRIP) > 100);
        let jumped = g.spots[1];
        let mut g = game(HILL);
        g.grass.as_mut().unwrap().moisture = 0.12;
        play(&mut g, 100);
        println!("beyond the strip: {jumped} at 6 % of water, {} at 12 %", g.spots[1]);
        assert!(burnt(&g, |x, z| from_strip(x, z) < 0.0) > 1000 && g.spots[1] < jumped / 2);
    }

    #[test]
    fn whirls_stand_behind_the_wall_and_the_twist_makes_one() {
        let mut g = game(WHIRL);
        let mut tall = 1.0_f32;
        for _ in 0..30 {
            play(&mut g, 1);
            tall = g.wind.fires.whirls.iter().map(|w| w.tall / w.plain).fold(tall, f32::max);
        }
        println!("{} | up to {tall:.1} times as tall", g.describe());
        assert!(tall > 1.4, "{tall}");
        let mut g = game(BACKFIRE);
        play(&mut g, 15);
        g.twist();
        play(&mut g, 6);
        assert!(!g.wind.fires.whirls.is_empty());
    }

    #[test]
    fn rain_ends_it() {
        let mut g = game(BACKFIRE);
        play(&mut g, 15);
        g.raining = true;
        // A cloudburst wets the grass in some minutes.
        play(&mut g, 90);
        assert!(g.grass.as_ref().unwrap().is_out() && g.wind.fires.plumes.is_empty());
    }
}
