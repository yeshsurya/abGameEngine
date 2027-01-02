//! `gravity_lab` — falling, weighing and orbiting on other worlds.
//!
//! - `1` `2` `3` `4` or `Tab`: choose the scene
//!   1. one drop in five gravities side by side: Moon, Mars, Earth, Jupiter, none; dots mark even
//!      steps of time
//!   2. a scale that shows the weight on it, in newtons
//!   3. a small planet with things on all sides and moons around it
//!   4. masses that pull each other together
//! - `Space`: drop again, put one more thing on the scale, or launch another moon
//! - `W`    : next world (scene 2)
//! - `R`    : start the scene over
//! - Drag / scroll: orbit and zoom

use std::collections::HashMap;

use ab_engine::clouds::sky_settings;
use ab_engine::math::gravity::world_gravity::{EARTH, JUPITER, MARS, MOON};
use ab_engine::math::{DQuat, DVec3, Gravity, Planet, Zone};
use ab_engine::physics::material::MILD_STEEL;
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial};

const SCENES: usize = 4;
const TITLES: [&str; SCENES] = ["five gravities", "scale", "small planet", "masses that attract"];
const WORLDS: [(&str, f64); 4] = [("Earth", EARTH), ("Moon", MOON), ("Mars", MARS), ("Jupiter", JUPITER)];
/// Pull in each lane of the first scene, from the left.
const LANES: [f64; 5] = [MOON, MARS, EARTH, JUPITER, 0.0];
const LANE_WIDTH: f64 = 2.4;
/// Seconds between two dots.
const DOT_EVERY: f64 = 0.15;
const MOST_DOTS: usize = 40;
const MOST_ON_SCALE: usize = 12;
const PLANET: Planet = Planet { center: DVec3::ZERO, radius: 4.0, surface: 6.0 };
const LAND: Vec3 = Vec3::new(0.125, 0.140, 0.062);

#[derive(Clone, Copy)]
struct Look {
    color: [f32; 3],
    roughness: f32,
    metal: bool,
}

const fn paint(color: [f32; 3], roughness: f32) -> Look {
    Look { color, roughness, metal: false }
}

const RED: Look = paint([0.70, 0.06, 0.04], 0.4);
const ORANGE: Look = paint([0.80, 0.24, 0.03], 0.45);
const BLUE: Look = paint([0.05, 0.18, 0.60], 0.4);
const WOOD: Look = paint([0.42, 0.23, 0.10], 0.7);
const DARK: Look = paint([0.03, 0.03, 0.035], 0.5);
const ROCK: Look = paint([0.22, 0.19, 0.16], 0.95);
const STEEL: Look = Look { color: [0.45, 0.45, 0.47], roughness: 0.3, metal: true };
const LANE_LOOKS: [Look; 5] = [paint([0.55, 0.55, 0.53], 0.6), ORANGE, BLUE, paint([0.55, 0.33, 0.18], 0.6), STEEL];

pub struct GravityLabGame {
    scene: usize,
    world: PhysicsWorld,
    looks: Vec<Look>,
    gravity: usize,
    /// Body that is the plate of the scale.
    plate: usize,
    /// Smoothed reading, N.
    reading: f64,
    dots: Vec<(Vec3, usize)>,
    next_dot: f64,
    known_shapes: HashMap<String, usize>,
    frame: u32,
    time: f64,
    script: Vec<u32>,
    seed: u32,
    yaw: f32,
    fixed_yaw: Option<f32>,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    ear: PhysicsEar,
}

impl Default for GravityLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            world: PhysicsWorld::default(),
            looks: Vec::new(),
            gravity: 0,
            plate: 0,
            reading: 0.0,
            dots: Vec::new(),
            next_dot: 0.0,
            known_shapes: HashMap::new(),
            frame: 0,
            time: 0.0,
            script: Vec::new(),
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

impl GravityLabGame {
    /// Starts in a scene, acting at the given frames; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, script: Vec<u32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.script = script;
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

    fn add(&mut self, shape: Shape, density: f64, at: DVec3, look: Look) -> usize {
        self.looks.push(look);
        self.world.add_body(RigidBody::new(shape, MILD_STEEL, at, DQuat::IDENTITY).with_density(density))
    }

    fn add_fixed(&mut self, shape: Shape, at: DVec3, look: Look) -> usize {
        let id = self.add(shape, 2500.0, at, look);
        let body = &mut self.world.rigid.bodies[id];
        *body = body.clone().fixed();
        id
    }

    fn build(&mut self) {
        self.looks.clear();
        self.dots.clear();
        self.time = 0.0;
        self.next_dot = 0.0;
        self.reading = 0.0;
        self.world = PhysicsWorld::default();
        (self.yaw, self.pitch, self.distance, self.focus) = [
            (0.0, 0.1, 13.5, Vec3::Y * 2.7),
            (0.3, 0.22, 6.0, Vec3::Y * 1.0),
            (0.5, 0.35, 22.0, Vec3::ZERO),
            (0.4, 0.3, 17.0, Vec3::ZERO),
        ][self.scene];
        match self.scene {
            0 => self.build_lanes(),
            1 => self.build_scale(),
            2 => self.build_planet(),
            _ => self.build_cloud(),
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn lane(i: usize) -> f64 {
        (i as f64 - (LANES.len() - 1) as f64 / 2.0) * LANE_WIDTH
    }

    fn build_lanes(&mut self) {
        let mut gravity = Gravity::EARTH;
        for (i, pull) in LANES.into_iter().enumerate() {
            let center = DVec3::new(Self::lane(i), 50.0, 0.0);
            let half = DVec3::new(LANE_WIDTH / 2.0, 60.0, 10.0);
            gravity = gravity.with_zone(Zone::Block { center, half, pull: DVec3::NEG_Y * pull });
            self.add_fixed(Shape::Cuboid { half: DVec3::new(1.0, 0.04, 0.6) }, DVec3::new(Self::lane(i), 0.04, 0.0), LANE_LOOKS[i]);
        }
        self.world.set_gravity(gravity);
        for i in 0..LANES.len() {
            // Thrown up and a little sideways, all alike.
            let id = self.add(Shape::Sphere { radius: 0.16 }, 1000.0, DVec3::new(Self::lane(i) - 0.7, 3.0, 0.0), LANE_LOOKS[i]);
            self.world.rigid.bodies[id].velocity = DVec3::new(0.7, 2.2, 0.0);
        }
    }

    fn build_scale(&mut self) {
        self.world.set_gravity(Gravity::down(WORLDS[self.gravity].1));
        self.plate = self.add_fixed(Shape::Cuboid { half: DVec3::new(0.7, 0.08, 0.7) }, DVec3::Y * 0.08, STEEL);
        self.put_on_scale();
    }

    fn put_on_scale(&mut self) {
        if self.world.rigid.bodies.len() > MOST_ON_SCALE {
            return;
        }
        // Drop from just above the highest thing.
        let top = self.world.rigid.bodies.iter().map(|b| b.bounds().1.y).fold(0.0, f64::max);
        let n = self.world.rigid.bodies.len() - 1;
        let (shape, density, look) = [
            (Shape::Cuboid { half: DVec3::new(0.35, 0.15, 0.35) }, 600.0, WOOD),
            (Shape::Cuboid { half: DVec3::splat(0.14) }, 7850.0, STEEL),
            (Shape::Cuboid { half: DVec3::new(0.3, 0.1, 0.3) }, 1000.0, BLUE),
        ][n % 3].clone();
        let shift = (self.random() - 0.5) * 0.06;
        self.add(shape, density, DVec3::new(shift, top + 0.3, -shift), look);
    }

    fn build_planet(&mut self) {
        self.world.rigid.floor = false;
        self.world.set_gravity(Gravity::NONE.with_planet(PLANET));
        self.add_fixed(Shape::Sphere { radius: PLANET.radius }, DVec3::ZERO, ROCK);
        // Things scattered evenly over the whole ball (golden angle), all falling to its middle.
        for i in 0..26 {
            let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / 26.0;
            let turn = f64::from(i) * 2.399_963;
            let side = (1.0 - y * y).sqrt();
            let up = DVec3::new(side * turn.cos(), y, side * turn.sin());
            let (shape, look) = match i % 3 {
                0 => (Shape::Cuboid { half: DVec3::splat(0.28) }, WOOD),
                1 => (Shape::Cuboid { half: DVec3::new(0.2, 0.45, 0.2) }, BLUE),
                _ => (Shape::Cuboid { half: DVec3::new(0.4, 0.15, 0.3) }, RED),
            };
            let id = self.add(shape, 600.0, up * (PLANET.radius + 1.2), look);
            self.world.rigid.bodies[id].rotation = DQuat::from_rotation_arc(DVec3::Y, up);
        }
        for _ in 0..3 {
            self.launch_moon();
        }
    }

    /// Puts a ball on a round orbit.
    fn launch_moon(&mut self) {
        if self.world.rigid.bodies.len() > 50 {
            return;
        }
        let distance = 6.5 + 3.5 * self.random();
        let turn = self.random() * std::f64::consts::TAU;
        let tilt = DQuat::from_rotation_x((self.random() - 0.5) * 1.2);
        let out = tilt * DVec3::new(turn.cos(), 0.0, turn.sin());
        let along = tilt * DVec3::new(-turn.sin(), 0.0, turn.cos());
        let id = self.add(Shape::Sphere { radius: 0.22 }, 1000.0, out * distance, ORANGE);
        self.world.rigid.bodies[id].velocity = along * PLANET.orbit_speed(distance);
    }

    fn build_cloud(&mut self) {
        self.world.rigid.floor = false;
        self.world.set_gravity(Gravity::NONE);
        // Newton's constant times ten million: things of a few hundred kilograms act like moons.
        self.world.rigid.attraction = 6.674e-4;
        for i in 0..70 {
            let r = [self.random(), self.random(), self.random()].map(|v| 2.0 * v - 1.0);
            let at = DVec3::from_array(r) * DVec3::new(5.0, 2.5, 5.0);
            let radius = 0.18 + 0.3 * self.random() * self.random();
            let id = self.add(Shape::Sphere { radius }, 2500.0, at, [ROCK, STEEL, ORANGE][i % 3]);
            // A slow common turn, which the lump keeps.
            self.world.rigid.bodies[id].velocity = DVec3::Y.cross(at) * 0.1;
        }
    }

    fn act(&mut self) {
        match self.scene {
            1 => self.put_on_scale(),
            2 => self.launch_moon(),
            _ => self.build(),
        }
    }

    fn handle_input(&mut self, ctx: &AppContext) {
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
        if input.is_key_just_pressed(KeyCode::W) && self.scene == 1 {
            self.gravity = (self.gravity + 1) % WORLDS.len();
            self.world.set_gravity(Gravity::down(WORLDS[self.gravity].1));
            ab_engine::log::info!("{}", WORLDS[self.gravity].0);
        }
        if input.is_key_just_pressed(KeyCode::Space) || self.script.contains(&self.frame) {
            self.act();
        }
        self.yaw = self.fixed_yaw.unwrap_or(self.yaw);
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.0065;
        self.pitch = (self.pitch + drag.y * 0.0065).clamp(if self.world.rigid.floor { 0.03 } else { -1.4 }, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(2.0, 60.0);
    }

    fn simulate(&mut self, dt: f64) {
        self.world.step(dt);
        self.time += dt;
        if self.scene == 0 && self.time >= self.next_dot && self.dots.len() < MOST_DOTS * LANES.len() {
            self.next_dot += DOT_EVERY;
            for i in 0..LANES.len() {
                let p = self.world.rigid.bodies[LANES.len() + i].position;
                // Only the first throw; bounces would hide it.
                if self.dots.iter().filter(|d| d.1 == i).all(|d| d.0.y > 0.5) {
                    self.dots.push((p.as_vec3(), i));
                }
            }
        }
        if self.scene == 1 {
            let now = self.world.rigid.load_on(self.plate);
            self.reading += (now - self.reading) * (dt / 0.12).min(1.0);
        }
    }

    fn shape_id(&mut self, ctx: &mut AppContext, shape: &Shape) -> usize {
        *self
            .known_shapes
            .entry(format!("{shape:?}"))
            .or_insert_with(|| ctx.register_human_mesh(&shape_mesh(shape)))
    }
}

/// Which of the seven bars of a digit are lit: top, upper right, lower right, bottom, lower left,
/// upper left, middle.
const DIGITS: [u8; 10] = [0b011_1111, 0b000_0110, 0b101_1011, 0b100_1111, 0b110_0110, 0b110_1101, 0b111_1101, 0b000_0111, 0b111_1111, 0b110_1111];

/// Places of the lit bars of a whole number, right-aligned at the origin, as centers and whether
/// each stands upright. Digits are 0.2 m high.
fn number_bars(mut value: u32) -> Vec<(Vec3, bool)> {
    let (w, h) = (0.05, 0.1);
    let places = [(0.0, h, false), (w, h / 2.0, true), (w, -h / 2.0, true), (0.0, -h, false), (-w, -h / 2.0, true), (-w, h / 2.0, true), (0.0, 0.0, false)];
    let mut out = Vec::new();
    let mut x = 0.0;
    loop {
        let lit = DIGITS[(value % 10) as usize];
        out.extend(places.iter().enumerate().filter(|(i, _)| lit >> i & 1 == 1).map(|(_, p)| (Vec3::new(x + p.0, p.1, 0.0), p.2)));
        value /= 10;
        x -= 0.16;
        if value == 0 {
            return out;
        }
    }
}

fn material(look: Look) -> HumanMaterial {
    if look.metal {
        return HumanMaterial::metal(look.color, look.roughness);
    }
    let mut m = HumanMaterial::standard([look.color[0], look.color[1], look.color[2], 1.0]);
    m.roughness = look.roughness;
    m
}

impl Game for GravityLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.set_clouds(None);
        ctx.camera.fov_y_radians = 45_f32.to_radians();
        self.build();
    }

    fn fixed_update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.simulate(f64::from(dt));
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
        });
    }

    fn update(&mut self, ctx: &mut AppContext, _dt: f32) {
        self.handle_input(ctx);
        self.frame += 1;
        ctx.camera.set_orbit(self.focus, self.distance, self.yaw, self.pitch);

        let on_ground = self.world.rigid.floor;
        let sun = Vec3::new(-0.5, 0.6, 0.62).normalize();
        let air = Atmosphere { sun, haze: 1.2e-5, ..Default::default() };
        if on_ground {
            let mut settings = sky_settings(air, 0.0, self.time as f32);
            settings.ground = Some(LAND);
            settings.repeat = false;
            ctx.set_sky(Some(settings));
        } else {
            ctx.set_sky(None);
        }
        let extent = [8.0, 3.5, 13.0, 9.0][self.scene];
        ctx.set_human_light_rig(HumanLightRig { shadow_focus: self.focus, shadow_extent: extent, ..air.light_rig(LAND) });

        let mut draws = Vec::new();
        let mut draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| {
            draws.push(HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() });
        };
        if on_ground {
            let slab = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(20.0, 0.05, 20.0) });
            draw(slab, Mat4::from_translation(Vec3::Y * -0.05), material(paint([0.16, 0.16, 0.17], 0.95)));
        }
        for i in 0..self.world.rigid.bodies.len() {
            let shape = self.world.rigid.bodies[i].shape.clone();
            let id = self.shape_id(ctx, &shape);
            let body = &self.world.rigid.bodies[i];
            draw(id, Mat4::from_rotation_translation(body.rotation.as_quat(), body.position.as_vec3()), material(self.looks[i]));
        }
        let dot = self.shape_id(ctx, &Shape::Sphere { radius: 0.05 });
        for (at, lane) in &self.dots {
            draw(dot, Mat4::from_translation(*at), material(LANE_LOOKS[*lane]));
        }
        if self.scene == 1 {
            let panel = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(0.52, 0.17, 0.02) });
            let face = Mat4::from_translation(Vec3::new(0.0, 0.22, 0.98)) * Mat4::from_rotation_x(-0.35);
            draw(panel, face, material(DARK));
            let bar = self.shape_id(ctx, &Shape::Cuboid { half: DVec3::new(0.011, 0.04, 0.008) });
            let mut lit = HumanMaterial::debug_solid();
            lit.base_color = [0.25, 1.0, 0.35, 1.0];
            for (at, upright) in number_bars(self.reading.round().clamp(0.0, 999_999.0) as u32) {
                let turn = if upright { 0.0 } else { std::f32::consts::FRAC_PI_2 };
                let local = Mat4::from_translation(at + Vec3::new(0.4, 0.0, 0.03)) * Mat4::from_rotation_z(turn);
                draw(bar, face * local, lit);
            }
        }
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Gravity Lab (1-4: scene | Space: act | W: world on the scale | R: restart)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.004, 0.005, 0.012, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), GravityLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), GravityLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(scene: usize, frames: usize) -> GravityLabGame {
        let mut game = GravityLabGame { scene, ..Default::default() };
        game.build();
        for _ in 0..frames {
            game.simulate(1.0 / 60.0);
        }
        game
    }

    #[test]
    fn heavier_worlds_pull_down_first() {
        let game = run(0, 45);
        let y: Vec<f64> = (0..5).map(|i| game.world.rigid.bodies[5 + i].position.y).collect();
        assert!(y[4] > y[0] && y[0] > y[1] && y[1] > y[2] && y[2] > y[3], "{y:?}");
    }

    #[test]
    fn the_scale_reads_the_weight_of_what_is_on_it() {
        let mut game = run(1, 120);
        for _ in 0..2 {
            game.act();
            for _ in 0..180 {
                game.simulate(1.0 / 60.0);
            }
        }
        let weight: f64 = (1..4).map(|i| game.world.rigid.weight(i)).sum();
        assert!((game.reading / weight - 1.0).abs() < 0.02, "{} {weight}", game.reading);
        assert_eq!(number_bars(18).len(), 2 + 7);
    }

    #[test]
    fn the_cloud_draws_together() {
        let size = |g: &GravityLabGame| {
            let bodies = &g.world.rigid.bodies;
            let mass: f64 = bodies.iter().map(|b| b.mass).sum();
            let middle = bodies.iter().map(|b| b.position * b.mass).sum::<DVec3>() / mass;
            // The median, because a few always get flung away.
            let mut far: Vec<f64> = bodies.iter().map(|b| b.position.distance(middle)).collect();
            far.sort_by(f64::total_cmp);
            far[far.len() / 2]
        };
        let (before, after) = (size(&run(3, 0)), size(&run(3, 1200)));
        assert!(after < 0.6 * before, "{before} {after}");
    }
}
