//! `weather_lab` — weather that changes, from a single day to a whole weather map.
//!
//! - `1` to `5` or `Tab`: choose the scene
//!   1. a summer day: the sun warms the ground, clouds grow, and a glider climbs in rising air
//!   2. a weather map: highs, lows and jet streams that form by themselves
//!   3. one place on that map: rain, snow, fog and wind come and go with the lows
//!   4. a real place from a forecast; until you ask for one, a made-up tropical afternoon
//!   5. a thunderstorm with lightning
//! - `Up` `Down`: time runs faster or slower
//! - `W`    : winter or summer (scenes 2 and 3)
//! - `P`    : next place (scene 4)
//! - `Enter`: get the forecast for that place now (scene 4). This sends its coordinates to
//!   open-meteo.com; nothing is sent before.
//! - `Space`: more lift for the glider (1), a flash (5)
//! - `R`    : start the scene over
//! - Drag / scroll: look around and zoom
//!
//! Forecasts: weather data by Open-Meteo.com, CC BY 4.0; free for non-commercial use only.

use std::collections::HashMap;

use ab_engine::clouds::sky_settings;
use ab_engine::math::{DQuat, DVec3};
use ab_engine::physics::lightning::SOUND;
use ab_engine::physics::sun::{toward_sun, turning, Ground};
use ab_engine::physics::wing::{hold_bank, hold_speed, sailplane};
use ab_engine::physics::{roughness, Aloft, Outlook, Surface};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_engine::weather::{lightning_mesh, precipitation_mesh, Forecast, LiveWeather, Place, SAMPLE};

const SCENES: usize = 5;
const TITLES: [&str; SCENES] = ["a summer day", "weather map", "one place", "forecast", "thunderstorm"];
const GRASS: Vec3 = Vec3::new(0.125, 0.140, 0.062);
const SNOW: Vec3 = Vec3::new(0.80, 0.83, 0.88);
const FINE: bool = cfg!(not(target_arch = "wasm32"));
/// Side of the weather map, m, and of its picture.
const MAP: f64 = 12.0e6;
const BOARD: f32 = 12.0;
/// Points per side of the picture.
const DETAIL: usize = 193;

const DAY: usize = 0;
const CHART: usize = 1;
const SITE: usize = 2;
const LIVE: usize = 3;
const STORM: usize = 4;

pub struct WeatherLabGame {
    scene: usize,
    sky: Option<LiveSky>,
    speed: f64,
    /// Solar time, hours, and day of the year.
    hour: f32,
    day: f32,
    latitude: f32,
    winter: bool,
    region: Region,
    outlook: Outlook,
    forecast: Option<Forecast>,
    live: LiveWeather,
    place: usize,
    world: PhysicsWorld,
    glider: Option<(usize, usize)>,
    /// The glider has not been let go yet.
    waiting: bool,
    /// Smoothed climb, m/s, and seconds of circling left.
    climb: f64,
    circling: f64,
    lightning: Lightning,
    /// Seconds in the sky since it was last told about the sun and the weather outside.
    untold: f64,
    surface: Surface,
    drift: Vec3,
    meshes: HashMap<String, usize>,
    board: usize,
    falling: usize,
    bolts: usize,
    frame: u32,
    time: f32,
    recording: bool,
    skip: f64,
    yaw: f32,
    pitch: f32,
    distance: f32,
    fixed_look: Option<[f32; 2]>,
    ear: PhysicsEar,
}

impl Default for WeatherLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            sky: None,
            speed: 10.0,
            hour: 12.0,
            day: 172.0,
            latitude: 48.0,
            winter: false,
            region: Region::new(16, MAP, 20.0, 1),
            outlook: Outlook::default(),
            forecast: None,
            live: LiveWeather::default(),
            place: 0,
            world: PhysicsWorld::default(),
            glider: None,
            waiting: false,
            climb: 0.0,
            circling: 0.0,
            lightning: Lightning::new(false, 5),
            untold: 0.0,
            surface: Surface::default(),
            drift: Vec3::ZERO,
            meshes: HashMap::new(),
            board: 0,
            falling: 0,
            bolts: 0,
            frame: 0,
            time: 0.0,
            recording: false,
            skip: 0.0,
            yaw: 0.0,
            pitch: 0.2,
            distance: 8.0,
            fixed_look: None,
            ear: PhysicsEar::new(),
        }
    }
}

fn places() -> [Place; 6] {
    [
        Place::new("Mumbai", 19.08, 72.88),
        Place::new("Delhi", 28.61, 77.21),
        Place::new("London", 51.51, -0.13),
        Place::new("New York", 40.71, -74.01),
        Place::new("Tokyo", 35.68, 139.69),
        Place::new("Sydney", -33.87, 151.21),
    ]
}

/// Air of a fine summer morning: cool below, with a lid at 2.4 km.
fn fine_morning() -> Sounding {
    let at = |h, t: f32, r, x| (h, t + 273.15, r, [x, 0.0]);
    Sounding::from_readings(
        101_800.0,
        &[at(0.0, 20.0, 0.62, 2.0), at(300.0, 18.6, 0.58, 3.0), at(1200.0, 10.6, 0.62, 4.0), at(2200.0, 2.4, 0.60, 5.0), at(2500.0, 4.0, 0.25, 5.0), at(6000.0, -18.0, 0.2, 10.0)],
    )
}

impl WeatherLabGame {
    /// Starts in a scene after `hours` of its weather; used by the `capture` example.
    pub fn with_state(mut self, scene: usize, hours: f64, winter: bool, look: Option<[f32; 2]>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = hours;
        self.winter = winter;
        self.recording = true;
        self.fixed_look = look;
        self
    }

    fn climate(&self) -> Climate {
        if self.winter { Climate::WINTER } else { Climate::SUMMER }
    }

    fn grid(sounding: Sounding, wide: f32, high: f32, levels: usize, side: usize) -> SkySetup {
        let side = if FINE { side } else { 32 };
        let levels = if FINE { levels } else { levels * 2 / 3 };
        SkySetup {
            sounding,
            cells: [side, levels, side],
            cell: [wide / side as f32, high / levels as f32],
            heating: 0.0,
            moistening: 0.0,
            renewal: 0.0,
            seed: 7,
        }
    }

    fn sun(&self) -> Vec3 {
        toward_sun(self.latitude, self.day, self.hour)
    }

    /// Makes the weather map and lets it develop until it has storms.
    fn build_region(&mut self) {
        self.region = Region::new(if FINE { 64 } else { 32 }, MAP, if self.winter { 25.0 } else { 17.0 }, 3);
        self.region.advance((24.0 * 24.0 + self.skip) * 3600.0);
    }

    fn site() -> (f64, f64) {
        (0.5 * MAP, 0.5 * MAP)
    }

    fn build(&mut self) {
        self.sky = None;
        self.glider = None;
        self.world = PhysicsWorld::with_wind(Wind::new(3.0, [1.0, 0.0], roughness::GRASS, 7));
        self.lightning = Lightning::new(false, 5);
        self.surface = Surface::default();
        self.drift = Vec3::ZERO;
        self.untold = 0.0;
        self.latitude = 48.0;
        self.day = if self.winter { 20.0 } else { 172.0 };
        let mut settle = (self.skip * 3600.0) as f32;
        match self.scene {
            DAY => {
                self.day = 172.0;
                self.hour = 10.0;
                self.speed = 8.0;
                let mut setup = Self::grid(fine_morning(), 9600.0, 3600.0, 48, 64);
                (setup.heating, setup.moistening) = Ground::GRASS.gives(self.sun().y, 0.2);
                self.start(Sky::new(&setup), 5400.0 + settle);
                self.hour += 1.5 + self.skip as f32;
                let glider = sailplane(&mut self.world, DVec3::new(0.0, 700.0, 0.0), DVec3::X * 22.0, DQuat::IDENTITY);
                self.glider = Some(glider);
                self.waiting = true;
                (self.climb, self.circling) = (0.0, 0.0);
            }
            CHART => {
                self.speed = 3.0 * 3600.0;
                self.build_region();
            }
            SITE => {
                self.speed = 180.0;
                // The map stands still while the first hours of the sky pass.
                let hours = std::mem::take(&mut self.skip);
                self.build_region();
                self.skip = hours;
                self.wait_for_weather();
                self.outlook = self.region.at(Self::site().0, Self::site().1);
                let mut sky = Sky::new(&Self::grid(self.outlook.sounding(self.climate()), 24_000.0, 11_000.0, 40, 32));
                self.tell(&mut sky);
                settle += 2.5 * 3600.0;
                self.hour = 11.5;
                self.start(sky, settle);
            }
            LIVE => {
                self.speed = 60.0;
                self.hour = 13.0;
                if self.forecast.is_none() {
                    self.forecast = Forecast::parse(SAMPLE).ok();
                }
                let place = &places()[self.place];
                self.latitude = place.latitude;
                if let Some(first) = self.forecast.as_ref().and_then(|f| f.hours.first()) {
                    if let Some((day, hour)) = when(&first.time, place.longitude) {
                        (self.day, self.hour) = (day, hour);
                    }
                    let mut setup = Self::grid(first.sounding.clone(), 24_000.0, 14_000.0, 48, 32);
                    (setup.heating, setup.moistening) = Ground::GRASS.gives(self.sun().y, first.cover);
                    let mut sky = Sky::new(&setup);
                    sky.renewal = 3.0 * 3600.0;
                    settle += 3600.0;
                    self.hour += 1.0 + self.skip as f32;
                    self.start(sky, settle);
                }
            }
            _ => {
                self.hour = 17.3;
                self.speed = 30.0;
                let mut setup = Self::grid(Sounding::storm(14.5, 12.0), 36_000.0, 18_000.0, 44, 64);
                let drift = Sky::new(&setup).drift;
                for level in &mut setup.sounding.levels {
                    level.wind = [level.wind[0] - drift[0], level.wind[1] - drift[1]];
                }
                let mut sky = Sky::new(&setup);
                let e = sky.extent();
                sky.add_bubble(Vec3::new(e.x / 2.0, 1400.0, e.z / 2.0), Vec3::new(7000.0, 1400.0, 7000.0), 2.0, 0.0);
                sky.offset = [-e.x / 2.0, -e.z / 2.0 - 13_000.0];
                self.start(sky, 1500.0 + settle);
            }
        }
        [self.yaw, self.pitch, self.distance] = [[2.6, 0.12, 34.0], [0.0, 0.95, 15.0], [0.5, 0.05, 13.0], [0.5, 0.05, 13.0], [0.0, -0.10, 13.0]][self.scene];
        if let Some([yaw, pitch]) = self.fixed_look {
            (self.yaw, self.pitch) = (yaw, pitch);
        }
        ab_engine::log::info!("Scene {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn start(&mut self, sky: Sky, settle: f32) {
        let mut live = LiveSky::new(sky, self.sun().with_y(self.sun().y.max(0.05)), self.speed, settle);
        live.wait = self.recording;
        self.sky = Some(live);
    }

    /// Lets the map run until a low is about to bring rain or snow to the place.
    fn wait_for_weather(&mut self) {
        let (x, z) = Self::site();
        for _ in 0..240 {
            if self.region.at(x, z).lift > 0.03 {
                return;
            }
            self.region.advance(2.0 * 3600.0);
        }
    }

    /// Tells a sky what the map says about its surroundings.
    fn tell(&self, sky: &mut Sky) {
        sky.steer(&self.outlook.sounding(self.climate()), 4.0 * 3600.0);
        sky.lift = self.outlook.lift;
        sky.turning = turning(self.latitude);
        sky.drag = 0.004;
        let ground = if self.surface.snow_cover > 1.0 { Ground::SNOW } else { Ground::GRASS };
        (sky.heating, sky.moistening) = ground.gives(self.sun().y, 0.5);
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
        if input.is_key_just_pressed(KeyCode::W) && matches!(self.scene, CHART | SITE) {
            self.winter = !self.winter;
            chosen = Some(self.scene);
        }
        if input.is_key_just_pressed(KeyCode::P) && self.scene == LIVE {
            self.place = (self.place + 1) % places().len();
            ab_engine::log::info!("{}: press Enter to get its forecast from open-meteo.com", places()[self.place].name);
        }
        if input.is_key_just_pressed(KeyCode::Enter) && self.scene == LIVE {
            ab_engine::log::info!("Asking open-meteo.com about {}", places()[self.place].name);
            self.live.ask(&places()[self.place]);
        }
        if input.is_key_just_pressed(KeyCode::Space) {
            match (self.scene, &mut self.sky) {
                (DAY, Some(sky)) => {
                    let at = self.world.rigid.bodies[0].position.as_vec3();
                    sky.change(move |s| {
                        let place = Vec3::new(at.x - s.offset[0], 400.0, at.z - s.offset[1]);
                        s.add_bubble(place, Vec3::new(600.0, 400.0, 600.0), 1.5, 0.02);
                    });
                }
                (STORM, Some(sky)) => self.lightning.strike(&sky.report(), true),
                _ => {}
            }
        }
        if let Some(scene) = chosen {
            self.scene = scene;
            self.skip = 0.0;
            self.build();
        }
        let held = |k| f64::from(u8::from(input.is_key_down(k)));
        self.speed *= 1.0 + (held(KeyCode::Up) - held(KeyCode::Down)) * f64::from(dt);
        self.speed = if self.scene == CHART { self.speed.clamp(600.0, 86_400.0) } else { self.speed.clamp(1.0, 300.0) };
        let drag = input.primary_drag_delta();
        self.yaw -= drag.x * 0.005;
        self.pitch = (self.pitch + drag.y * 0.005).clamp(-1.2, 1.4);
        self.distance = (self.distance - input.scroll_delta() * 0.05 * self.distance).clamp(4.0, 300.0);
    }

    fn take_forecast(&mut self) {
        match self.live.take() {
            Some(Ok(forecast)) => {
                let h = &forecast.hours[0];
                ab_engine::log::info!(
                    "{} at {} UTC: {:.1} C, {:.0} % cloud, {:.1} mm/h | Weather data by Open-Meteo.com",
                    places()[self.place].name,
                    h.time,
                    h.temperature - 273.15,
                    h.cover * 100.0,
                    h.rain
                );
                self.forecast = Some(forecast);
                if self.scene == LIVE {
                    self.build();
                }
            }
            Some(Err(why)) => ab_engine::log::warn!("No forecast: {why}"),
            None => {}
        }
    }

    /// Passes the sun and the weather outside on to the sky, every few minutes of its time.
    fn guide_sky(&mut self, passed: f64) {
        self.untold += passed;
        if self.untold < 300.0 {
            return;
        }
        self.untold = 0.0;
        let sun = self.sun();
        let cover = self.sky.as_ref().map_or(0.0, |s| s.report().cover);
        let mut change: Option<Box<dyn FnOnce(&mut Sky) + Send>> = None;
        match self.scene {
            DAY => {
                let (heat, damp) = Ground::GRASS.gives(sun.y, cover);
                change = Some(Box::new(move |s| (s.heating, s.moistening) = (heat, damp)));
            }
            SITE => {
                let air = self.outlook.sounding(self.climate());
                let lift = self.outlook.lift;
                let ground = if self.surface.snow_cover > 1.0 { Ground::SNOW } else { Ground::GRASS };
                let (heat, damp) = ground.gives(sun.y, cover);
                change = Some(Box::new(move |s| {
                    s.steer(&air, 4.0 * 3600.0);
                    (s.lift, s.heating, s.moistening) = (lift, heat, damp);
                }));
            }
            LIVE => {
                let hour = self.sky.as_ref().map_or(0.0, |s| s.minutes() / 60.0) as usize;
                let next = self.forecast.as_ref().and_then(|f| f.hours.get(hour.min(f.hours.len() - 1)));
                if let Some(next) = next {
                    let air = next.sounding.clone();
                    let (heat, damp) = Ground::GRASS.gives(sun.y, cover);
                    change = Some(Box::new(move |s| {
                        s.steer(&air, 3.0 * 3600.0);
                        (s.heating, s.moistening) = (heat, damp);
                    }));
                }
            }
            _ => {}
        }
        if let Some(sky) = &mut self.sky {
            sky.set_sun(sun.with_y(sun.y.max(0.05)));
            if let Some(change) = change {
                sky.change(change);
            }
        }
    }

    fn simulate(&mut self, dt: f64) {
        self.time += dt as f32;
        let passed = dt * self.speed;
        if self.scene == CHART {
            self.region.advance(passed);
            return;
        }
        self.hour += (passed / 3600.0) as f32;
        if self.hour >= 24.0 {
            self.hour -= 24.0;
            self.day += 1.0;
        }
        if self.scene == SITE {
            self.region.advance(passed);
            self.outlook = self.region.at(Self::site().0, Self::site().1);
        }
        self.guide_sky(passed);
        let around = self.glider.map_or(DVec3::ZERO, |_| self.world.rigid.bodies[0].position);
        if let Some(sky) = &mut self.sky {
            sky.speed = self.speed;
            if let Some(s) = sky.surface(around.x as f32, around.z as f32) {
                // Weather does not jump.
                let near = (dt * 1.5).min(1.0) as f32;
                let mix = |a: &mut f32, b: f32| *a += (b - *a) * near;
                mix(&mut self.surface.rain, s.rain);
                mix(&mut self.surface.snow, s.snow);
                mix(&mut self.surface.fog, s.fog);
                (self.surface.snow_cover, self.surface.temperature, self.surface.humidity) = (s.snow_cover, s.temperature, s.humidity);
            }
            let air: Option<Aloft> = sky.air();
            if let (Some(air), Some((id, _)), true) = (&air, self.glider, self.waiting) {
                // Begin where the air rises best, as if let go by a tow plane.
                self.waiting = false;
                let spots = (0..64 * 64).map(|i| Vec3::new((i % 64) as f32 * 75.0 - 2400.0, 650.0, (i / 64) as f32 * 75.0 - 2400.0));
                if let Some(best) = spots.max_by(|a, b| air.at(*a).y.total_cmp(&air.at(*b).y)) {
                    self.world.rigid.bodies[id].position = best.as_dvec3();
                }
            }
            if let (Some(air), Some(wind)) = (air, &mut self.world.wind) {
                wind.follow_sky(air, around);
            }
            if self.scene == STORM {
                let near = Vec3::Y * 2.0;
                                self.lightning.step(dt as f32, &sky.report());
                for f in self.lightning.flashes.iter().filter(|f| f.age == 0.0) {
                    let (wait, _) = f.thunder(near);
                    ab_engine::log::info!("Flash {:.1} km away{}; thunder in {wait:.0} s", wait * SOUND / 1000.0, if f.to_ground { " to the ground" } else { "" });
                }
            }
        }
        if let Some(wind) = &self.world.wind {
            self.drift += wind.at_point(Vec3::Y * 4.0).with_y(0.0) * dt as f32;
        }
        self.fly(dt);
        self.world.step(dt);
    }

    /// The pilot circles where the air rises and flies on where it does not.
    fn fly(&mut self, dt: f64) {
        let Some(glider) = self.glider else { return };
        let b = &self.world.rigid.bodies[glider.0];
        // Climb of height and speed together, as a glider's instrument shows it.
        let air = self.world.wind.as_ref().map_or(DVec3::ZERO, |w| w.at(b.position));
        self.climb += (air.y - 0.8 - self.climb) * (dt / 2.0).min(1.0);
        self.circling = if self.climb > 0.4 { 25.0 } else { self.circling - dt };
        let bank = if self.circling > 0.0 { 0.45 } else { 0.0 };
        hold_speed(&mut self.world, glider, 24.0);
        hold_bank(&mut self.world, glider, bank);
    }

    fn mesh(&mut self, ctx: &mut AppContext, half: DVec3) -> usize {
        *self.meshes.entry(format!("{half}")).or_insert_with(|| ctx.register_human_mesh(&shape_mesh(&Shape::Cuboid { half })))
    }

    /// The weather map as a relief: low pressure lies deep, color shows warm and cold air, white
    /// shows where it rains or snows, and lines join places of the same pressure.
    fn draw_board(&self) -> HumanMeshData {
        let mut mesh = HumanMeshData { vertices: Vec::with_capacity(DETAIL * DETAIL), indices: Vec::new() };
        for j in 0..DETAIL {
            for i in 0..DETAIL {
                let (u, v) = (i as f64 / (DETAIL - 1) as f64, j as f64 / (DETAIL - 1) as f64);
                let o = self.region.at(u * MAP, v * MAP);
                let t = (o.warmth / 12.0).clamp(-1.0, 1.0);
                let calm = Vec3::new(0.22, 0.30, 0.20);
                let mut color = if t > 0.0 { calm.lerp(Vec3::new(0.75, 0.16, 0.05), t) } else { calm.lerp(Vec3::new(0.05, 0.16, 0.62), -t) };
                color = color.lerp(Vec3::splat(0.85), ((o.lift - 0.012) / 0.03).clamp(0.0, 0.85));
                // A line every 5 hPa, about as wide everywhere.
                let step = o.pressure / 500.0;
                let slope = 1.2 * 1e-4 * o.low_wind[0].hypot(o.low_wind[1]) / 500.0 * (MAP as f32 / DETAIL as f32);
                let from_line = (step - step.round()).abs() / slope.max(1e-3);
                color *= 0.25 + 0.75 * (from_line - 0.35).clamp(0.0, 1.0);
                mesh.vertices.push(point(Vec3::new((u as f32 - 0.5) * BOARD, (o.pressure - 101_300.0) * 2.0e-4, (v as f32 - 0.5) * BOARD), color));
            }
        }
        for j in 0..DETAIL - 1 {
            for i in 0..DETAIL - 1 {
                let c = (i + j * DETAIL) as u32;
                let d = DETAIL as u32;
                mesh.indices.extend([c, c + d, c + 1, c + 1, c + d, c + d + 1]);
            }
        }
        // Arrows for the high wind: the jet stream stands out.
        for j in 0..24 {
            for i in 0..24 {
                let (u, v) = ((f64::from(i) + 0.5) / 24.0, (f64::from(j) + 0.5) / 24.0);
                let o = self.region.at(u * MAP, v * MAP);
                let wind = Vec3::new(o.high_wind[0], 0.0, o.high_wind[1]);
                let at = Vec3::new((u as f32 - 0.5) * BOARD, (o.pressure - 101_300.0) * 2.0e-4 + 0.22, (v as f32 - 0.5) * BOARD);
                let along = wind * 0.012;
                let side = wind.cross(Vec3::Y).normalize_or_zero() * (0.012 + 0.0006 * wind.length());
                let color = Vec3::new(0.95, 0.92, 0.55) * (wind.length() / 45.0).clamp(0.15, 1.0);
                let base = mesh.vertices.len() as u32;
                mesh.vertices.extend([at - side, at + side, at + along].map(|p| point(p, color)));
                mesh.indices.extend([base, base + 1, base + 2, base, base + 2, base + 1]);
            }
        }
        mesh
    }

    /// The weather now in a line of numbers.
    pub fn describe(&self) -> String {
        if self.scene == CHART {
            let all: Vec<Outlook> = (0..self.region.points().pow(2)).map(|c| self.region.look(c)).collect();
            let low = all.iter().map(|o| o.pressure).fold(f32::MAX, f32::min) / 100.0;
            let high = all.iter().map(|o| o.pressure).fold(0.0, f32::max) / 100.0;
            let jet = all.iter().map(|o| o.high_wind[0].hypot(o.high_wind[1])).fold(0.0, f32::max);
            return format!("Day {:.1} | lowest {low:.0}, highest {high:.0} hPa | jet stream {jet:.0} m/s", self.region.time / 86_400.0);
        }
        let Some(sky) = &self.sky else { return String::new() };
        let (r, s) = (sky.report(), self.surface);
        let mut line = format!(
            "{:02.0}:{:02.0} | {:.1} C, {:.0} % damp | cover {:.0} % | rain {:.1}, snow {:.1} mm/h | see {:.1} km | updraft {:.1} m/s",
            self.hour.floor(),
            (self.hour.fract() * 60.0).floor(),
            s.temperature - 273.15,
            s.humidity * 100.0,
            r.cover * 100.0,
            s.rain,
            s.snow,
            s.visibility() / 1000.0,
            r.updraft
        );
        if let Some((id, _)) = self.glider {
            let b = &self.world.rigid.bodies[id];
            line += &format!(" | glider at {:.0} m, {:.0} km/h, air rising {:.1} m/s", b.position.y, b.velocity.length() * 3.6, self.climb + 0.8);
        }
        line
    }
}

/// Day of the year and solar hour of a time such as `2026-06-10T04:00` in universal time.
fn when(time: &str, longitude: f32) -> Option<(f32, f32)> {
    let number = |a: usize, b: usize| time.get(a..b)?.parse::<f32>().ok();
    let (month, day, hour) = (number(5, 7)?, number(8, 10)?, number(11, 13)?);
    let before = [0.0, 31.0, 59.0, 90.0, 120.0, 151.0, 181.0, 212.0, 243.0, 273.0, 304.0, 334.0];
    let local = hour + longitude / 15.0;
    Some((before.get(month as usize - 1)? + day + (local / 24.0).floor(), local.rem_euclid(24.0)))
}

fn point(p: Vec3, color: Vec3) -> SkinnedVertex {
    SkinnedVertex {
        position: p.to_array(),
        normal: [0.0, 1.0, 0.0],
        tangent: [color.x, color.y, color.z, 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

fn paint(color: Vec3, roughness: f32) -> HumanMaterial {
    let mut m = HumanMaterial::standard([color.x, color.y, color.z, 1.0]);
    m.roughness = roughness;
    m
}

impl Game for WeatherLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.2;
        ctx.camera.far = 60_000.0;
        ctx.camera.fov_y_radians = 55_f32.to_radians();
        let empty = precipitation_mesh(Vec3::ZERO, 0.0, 0.0, Vec3::ZERO, Vec3::ZERO, 0.0, 0.0);
        [self.board, self.falling, self.bolts] = [(); 3].map(|()| ctx.register_human_mesh(&empty));
        self.build();
        ab_engine::log::info!(
            "WeatherLab ready | 1-5/Tab: scene | Up/Down: speed of time | W: winter | P: place, Enter: get its forecast | Space: act | R: restart"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.take_forecast();
        self.frame += 1;
        self.simulate(f64::from(dt));
        let sky_rep = self.sky.as_ref().map(LiveSky::report);
        let surf_temp = (self.surface.temperature > 150.0).then_some(self.surface.temperature);
        ctx.audio.with_stage(|stage| {
            self.ear.listen_world(stage, &mut self.world, dt);
            self.ear.listen_sky(stage, sky_rep.as_ref(), &self.lightning, surf_temp);
        });
        if self.frame % 300 == 0 {
            ab_engine::log::info!("{}", self.describe());
        }
        let blend = self.sky.as_mut().and_then(|s| s.update(ctx, dt));
        if blend.is_none() {
            ctx.set_clouds(None);
        }

        let mut draws = Vec::new();
        let mut draw = |mesh_id: usize, model: Mat4, material: HumanMaterial| {
            draws.push(HumanDrawCall { mesh_id, model, material, bone_matrices: Vec::new() });
        };
        if self.scene == CHART {
            ctx.set_sky(None);
            ctx.set_human_light_rig(HumanLightRig::studio_portrait());
            ctx.camera.set_orbit(Vec3::ZERO, self.distance, self.yaw, self.pitch.max(0.1));
            ctx.replace_human_mesh(self.board, self.draw_board());
            draw(self.board, Mat4::IDENTITY, HumanMaterial::debug_solid());
            for d in draws {
                ctx.submit_human_draw(d);
            }
            return;
        }

        let focus = self.glider.map_or(Vec3::new(0.0, 2.2, 0.0), |g| self.world.rigid.bodies[g.0].position.as_vec3());
        ctx.camera.set_orbit(focus, self.distance, self.yaw, self.pitch);
        if self.glider.is_none() {
            // Stand on the ground and look around, up into the sky if wanted.
            let (sy, cy) = self.yaw.sin_cos();
            ctx.camera.eye = Vec3::new(sy * self.distance, 1.8, cy * self.distance);
            let ahead = Vec3::new(-sy * self.pitch.cos(), -self.pitch.sin(), -cy * self.pitch.cos());
            ctx.camera.target = ctx.camera.eye + ahead;
        }
        let eye = ctx.camera.eye;

        let white = (self.surface.snow_cover / 2.0).clamp(0.0, 1.0);
        let ground = GRASS.lerp(SNOW, white);
        let flash = self.lightning.flashes.iter().map(|f| f.light()).fold(0.0, f32::max);
        let air = Atmosphere { sun: self.sun(), haze: 1.2e-5 + 3.0e-5 * self.surface.humidity.powi(8), ..Default::default() };
        let on_ground = self.glider.is_none();
        let fog = if on_ground { self.surface.haze() } else { 0.0 };
        let mut settings = sky_settings(air, blend.unwrap_or(0.0), self.time);
        settings.ground = Some(ground);
        settings.repeat = self.scene != STORM;
        // Cells of these skies are wide; too much invented detail would tear thin cloud to shreds.
        if matches!(self.scene, SITE | LIVE) {
            settings.detail = 0.35;
        }
        settings.fog = fog;
        settings.fog_depth = if self.surface.rain + self.surface.snow > 0.1 { 900.0 } else { 120.0 };
        // Eyes get used to a gray day.
        let used = if matches!(self.scene, SITE | LIVE) { self.sky.as_ref().map_or(0.0, |s| s.report().cover) } else { 0.0 };
        let exposure = (1.0 + 1.1 * used) * (1.0 + 1.8 * flash);
        settings.exposure *= exposure;
        ctx.set_sky(Some(settings));
        let extent = if on_ground { 14.0 } else { 11.0 };
        let mut rig = HumanLightRig { shadow_focus: focus, shadow_extent: extent, fog, ..air.light_rig(ground) };
        rig.exposure *= exposure;
        // Starlight and the glow of the air.
        rig.ambient_sky += Vec3::new(0.004, 0.005, 0.008);
        ctx.set_human_light_rig(rig);

        if let Some((id, first)) = self.glider {
            let b = &self.world.rigid.bodies[id];
            let place = Mat4::from_rotation_translation(b.rotation.as_quat(), b.position.as_vec3());
            let shell = paint(Vec3::splat(0.82), 0.25);
            let hull = self.mesh(ctx, DVec3::new(1.7, 0.38, 0.30));
            draw(hull, place * Mat4::from_translation(Vec3::new(1.6, 0.0, 0.0)), shell);
            let boom = self.mesh(ctx, DVec3::new(2.4, 0.11, 0.09));
            draw(boom, place * Mat4::from_translation(Vec3::new(-2.4, 0.12, 0.0)), shell);
            for i in 0..4 {
                let w = self.world.wings[first + i];
                let (half, tint) = match i {
                    0 | 1 => (DVec3::new(0.53, 0.05, 4.25), 0.82),
                    2 => (DVec3::new(0.30, 0.03, 1.55), 0.82),
                    _ => (DVec3::new(0.45, 0.65, 0.03), 0.45),
                };
                let mesh = self.mesh(ctx, half);
                let tilt = if i < 3 { Quat::from_rotation_arc(Vec3::Y, w.up.as_vec3()) } else { Quat::IDENTITY };
                let at = w.place.as_vec3() + if i < 2 { Vec3::Z * 0.25 * w.place.z.signum() as f32 } else { Vec3::ZERO };
                let color = if i == 3 { Vec3::new(0.75, 0.10, 0.06) } else { Vec3::splat(tint) };
                draw(mesh, place * Mat4::from_rotation_translation(tilt, at), paint(color, 0.25));
            }
        } else {
            let slab = self.mesh(ctx, DVec3::new(60.0, 0.05, 60.0));
            draw(slab, Mat4::from_translation(Vec3::Y * -0.045), paint(ground * (0.42 + 0.45 * white), 0.95));
            // Houses and posts at growing distances show how far one can see.
            for (i, (x, z)) in [(-9.0, -9.0), (7.0, -24.0), (-16.0, -48.0), (24.0, -90.0), (-45.0, -170.0), (60.0, -330.0), (-150.0, -700.0)].into_iter().enumerate() {
                let turn = Quat::from_rotation_y(0.4 * i as f32);
                let walls = self.mesh(ctx, DVec3::new(3.2, 1.8, 2.4));
                let at = Vec3::new(x, 0.0, z);
                draw(walls, Mat4::from_rotation_translation(turn, at + Vec3::Y * 1.8), paint(Vec3::new(0.42, 0.33, 0.25), 0.9));
                let roof = self.mesh(ctx, DVec3::new(3.5, 0.10, 1.7));
                for side in [-1.0_f32, 1.0] {
                    let lean = Quat::from_rotation_x(0.55 * side);
                    let place = Mat4::from_rotation_translation(turn, at + Vec3::Y * 4.45) * Mat4::from_translation(Vec3::Z * 1.32 * side) * Mat4::from_quat(lean);
                    draw(roof, place, paint(Vec3::new(0.30, 0.10, 0.07).lerp(SNOW * 0.9, white), 0.9));
                }
            }
        }
        let day = (rig.ambient_sky.max_element() * 2.2).clamp(0.02, 1.0);
        let wind = self.world.wind.as_ref().map_or(Vec3::ZERO, |w| w.at_point(eye.with_y(eye.y.max(2.0)))).with_y(0.0);
        let (rain, snow) = if on_ground { (self.surface.rain, self.surface.snow) } else { (0.0, 0.0) };
        ctx.replace_human_mesh(self.falling, precipitation_mesh(eye, rain, snow, wind, self.drift, self.time, day));
        draw(self.falling, Mat4::IDENTITY, HumanMaterial::debug_solid());
        ctx.replace_human_mesh(self.bolts, lightning_mesh(eye, &self.lightning.flashes));
        draw(self.bolts, Mat4::IDENTITY, HumanMaterial::debug_solid());
        for d in draws {
            ctx.submit_human_draw(d);
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Weather Lab (1-5: scene | Up/Down: time | W: winter | P, Enter: forecast | Space: act)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.02, 0.03, 0.05, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), WeatherLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), WeatherLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_become_sun() {
        // 04:00 in universal time is about nine in the morning in Mumbai.
        let (day, hour) = when("2026-06-10T04:00", 72.88).expect("time");
        assert!((day - 161.0).abs() < 0.1 && (hour - 8.86).abs() < 0.01, "{day} {hour}");
        assert!(when("soon", 0.0).is_none());
        // Early in the day there it is still the day before in New York.
        assert_eq!(when("2026-06-10T02:00", -74.0).map(|w| w.0), Some(160.0));
    }

    #[test]
    fn the_pilot_finds_rising_air() {
        let mut game = WeatherLabGame { recording: true, ..Default::default() };
        let mut wind = Wind::calm();
        wind.aloft = Some(Aloft::still(ab_engine::physics::AirMap::even(Vec3::Y * 3.0)));
        game.world = PhysicsWorld::with_wind(wind);
        let glider = sailplane(&mut game.world, DVec3::Y * 500.0, DVec3::X * 22.0, DQuat::IDENTITY);
        game.glider = Some(glider);
        for _ in 0..60 * 60 {
            game.fly(1.0 / 60.0);
            game.world.step(1.0 / 60.0);
        }
        let b = &game.world.rigid.bodies[0];
        assert!(b.position.y > 580.0, "{}", b.position);
        // It circles instead of flying away.
        assert!(b.position.x.hypot(b.position.z) < 500.0, "{}", b.position);
    }
}
