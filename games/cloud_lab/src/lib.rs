//! `cloud_lab` — skies that make their own clouds.
//!
//! - `1` `2` `3` `4` or `Tab`: choose the sky
//!   1. fair-weather cumulus over a warm sea wind
//!   2. a thunderstorm that grows from one bubble of warm air
//!   3. a gray overcast layer
//!   4. a single cloud, from its first puff to its end
//! - `Space`: send up a bubble of warm air ahead of you
//! - `W` `S` `A` `D`: fly, `E` `Q`: up and down
//! - Left / Right arrow: move the sun
//! - Up / Down arrow: time runs faster or slower
//! - `R`    : start the sky over
//! - Drag to look around, scroll to zoom

use ab_engine::clouds::sky_settings;
use ab_engine::prelude::*;

const SCENES: usize = 4;
const TITLES: [&str; SCENES] = ["fair weather", "thunderstorm", "overcast", "one cloud"];
/// Grass and fields.
const LAND: Vec3 = Vec3::new(0.125, 0.140, 0.062);

/// Browsers have one thread for everything, so they get a coarser sky.
const FINE: bool = cfg!(not(target_arch = "wasm32"));

pub struct CloudLabGame {
    scene: usize,
    sky: Option<LiveSky>,
    /// Seconds in the sky per second.
    speed: f64,
    /// Height of the sun, degrees, and where it stands.
    sun: [f32; 2],
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    fov: f32,
    time: f32,
    frame: u32,
    /// Set by the `capture` example: wait for the sky, minutes to skip, and sun height.
    recording: bool,
    skip: f32,
    chosen_sun: Option<f32>,
    said: u32,
}

impl Default for CloudLabGame {
    fn default() -> Self {
        Self {
            scene: 0,
            sky: None,
            speed: 60.0,
            sun: [40.0, 0.0],
            eye: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.2,
            fov: 60.0,
            time: 0.0,
            frame: 0,
            recording: false,
            skip: 0.0,
            chosen_sun: None,
            said: 0,
        }
    }
}

impl CloudLabGame {
    /// Starts in a scene after `minutes` more in the sky than usual; used by the example.
    pub fn with_state(mut self, scene: usize, minutes: f32, sun: Option<f32>) -> Self {
        self.scene = scene.min(SCENES - 1);
        self.skip = minutes * 60.0;
        self.chosen_sun = sun;
        self.recording = true;
        self
    }

    fn sun_direction(&self) -> Vec3 {
        let (sin, cos) = self.sun[0].to_radians().sin_cos();
        let (z, x) = self.sun[1].to_radians().sin_cos();
        Vec3::new(cos * x, sin, cos * z)
    }

    /// Grid and air of a scene, and the seconds it needs before there is something to see.
    fn setup(scene: usize) -> (SkySetup, f32) {
        let side = if FINE { 64 } else { 32 };
        let wide = |meters: f32| meters / side as f32;
        let tall = |cells: usize| if FINE { cells } else { cells * 2 / 3 };
        let make = |sounding, meters: f32, high: f32, cells: usize, heating, moistening, renewal| {
            let up = tall(cells);
            SkySetup {
                sounding,
                cells: [side, up, side],
                cell: [wide(meters), high / up as f32],
                heating,
                moistening,
                renewal,
                seed: 7,
            }
        };
        match scene {
            0 => (make(Sounding::trade_wind(), 7680.0, 3000.0, 48, 0.012, 6e-5, 7200.0), 3000.0),
            1 => (make(Sounding::storm(14.0, 12.0), 40_000.0, 18_000.0, 48, 0.0, 0.0, 0.0), 600.0),
            2 => (make(Sounding::overcast(), 7680.0, 2000.0, 40, 0.01, 1.5e-5, 3600.0), 1500.0),
            _ => (make(Sounding::trade_wind(), 5120.0, 3000.0, 48, 0.0, 0.0, 0.0), 0.0),
        }
    }

    fn build(&mut self) {
        let (mut setup, settle) = Self::setup(self.scene);
        let mut sky = Sky::new(&setup);
        if matches!(self.scene, 1 | 3) {
            // Count the wind from the moving cloud, so that it stays in view.
            let drift = sky.drift;
            for level in &mut setup.sounding.levels {
                level.wind = [level.wind[0] - drift[0], level.wind[1] - drift[1]];
            }
            sky = Sky::new(&setup);
        }
        let e = sky.extent();
        match self.scene {
            1 => sky.add_bubble(Vec3::new(e.x / 2.0, 1400.0, e.z / 2.0), Vec3::new(7000.0, 1400.0, 7000.0), 2.0, 0.0),
            3 => sky.add_bubble(Vec3::new(e.x / 2.0, 350.0, e.z / 2.0), Vec3::new(500.0, 350.0, 500.0), 0.8, 0.04),
            _ => {}
        }
        // Sun height and place, view height and angles, zoom, and speed.
        let (sun, eye, look, fov, speed) = [
            ([38.0, -50.0], Vec3::new(0.0, 60.0, 0.0), [0.0, 0.24], 62.0, 60.0),
            ([24.0, -115.0], Vec3::new(-7_000.0, 500.0, 20_000.0), [std::f32::consts::FRAC_PI_2, 0.24], 56.0, 90.0),
            ([48.0, 30.0], Vec3::new(0.0, 60.0, 0.0), [0.6, 0.2], 65.0, 60.0),
            ([42.0, -140.0], Vec3::new(-900.0, 200.0, 2560.0), [std::f32::consts::FRAC_PI_2, 0.22], 48.0, 20.0),
        ][self.scene];
        self.sun = [self.chosen_sun.unwrap_or(sun[0]), sun[1]];
        self.eye = eye;
        [self.yaw, self.pitch] = look;
        self.fov = fov;
        self.speed = speed;
        self.start(sky, settle + self.skip);
        ab_engine::log::info!("Sky {}: {}", self.scene + 1, TITLES[self.scene]);
    }

    fn start(&mut self, sky: Sky, settle: f32) {
        let mut live = LiveSky::new(sky, self.sun_direction(), self.speed, settle);
        live.wait = self.recording;
        self.sky = Some(live);
    }

    fn ahead(&self) -> Vec3 {
        let (sin, cos) = self.yaw.sin_cos();
        Vec3::new(sin * self.pitch.cos(), self.pitch.sin(), -cos * self.pitch.cos())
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

        let drag = input.primary_drag_delta();
        let turn = 0.0022 * self.fov / 60.0;
        self.yaw -= drag.x * turn;
        self.pitch = (self.pitch + drag.y * turn).clamp(-1.4, 1.4);
        self.fov = (self.fov - input.scroll_delta() * 3.0).clamp(15.0, 90.0);

        let held = |k| f32::from(u8::from(input.is_key_down(k)));
        let ahead = self.ahead().with_y(0.0).normalize_or(Vec3::NEG_Z);
        let right = Vec3::new(-ahead.z, 0.0, ahead.x);
        let way = ahead * (held(KeyCode::W) - held(KeyCode::S))
            + right * (held(KeyCode::D) - held(KeyCode::A))
            + Vec3::Y * (held(KeyCode::E) - held(KeyCode::Q));
        // Faster where the scene is larger, and higher up.
        let pace = if self.scene == 1 { 1500.0 } else { 250.0 } + 0.4 * self.eye.y;
        self.eye += way * pace * dt;
        self.eye.y = self.eye.y.clamp(2.0, 20_000.0);

        let sun = held(KeyCode::Right) - held(KeyCode::Left);
        if sun != 0.0 {
            self.sun[1] += sun * 40.0 * dt;
            // Light is worked out with the clouds, so tell them.
            let direction = self.sun_direction();
            if let Some(sky) = &mut self.sky {
                sky.set_sun(direction);
            }
        }
        let faster = held(KeyCode::Up) - held(KeyCode::Down);
        if let Some(sky) = &mut self.sky {
            sky.speed = (sky.speed * f64::from(1.0 + faster * dt)).clamp(1.0, 240.0);
        }
        if input.is_key_just_pressed(KeyCode::Space) {
            let storm = self.scene == 1;
            let (away, size) = if storm { (15_000.0, 5000.0) } else { (2200.0, 550.0) };
            let at = self.eye + ahead * away;
            if let Some(sky) = &mut self.sky {
                sky.change(move |sky| {
                    let place = Vec3::new(at.x - sky.offset[0], if storm { 1400.0 } else { 350.0 }, at.z - sky.offset[1]);
                    sky.add_bubble(place, Vec3::new(size, if storm { 1400.0 } else { 400.0 }, size), 1.5, 0.05);
                });
            }
        }
    }

    fn describe(&mut self) {
        let Some(sky) = &self.sky else { return };
        let r = sky.report();
        ab_engine::log::info!(
            "{:.0} min | cover {:.0} % | cloud from {:.0} to {:.0} m | rising {:.1}, sinking {:.1} m/s | rain {:.1} mm/h",
            sky.minutes(),
            r.cover * 100.0,
            r.base,
            r.top,
            r.updraft,
            -r.downdraft,
            r.rain_rate
        );
    }
}

impl Game for CloudLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        ctx.camera.near = 0.5;
        ctx.camera.far = 60_000.0;
        self.build();
        ab_engine::log::info!(
            "CloudLab ready | 1-4/Tab: sky | Space: warm bubble | WASD/QE: fly | arrows: sun and speed | R: restart"
        );
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        self.handle_input(ctx, dt);
        self.frame += 1;
        self.time += dt;
        let blend = self.sky.as_mut().and_then(|s| s.update(ctx, dt));
        if blend.is_none() {
            ctx.set_clouds(None);
        }
        // A line of numbers every few seconds.
        if blend.is_some() && self.frame >= self.said {
            self.said = self.frame + 300;
            self.describe();
        }

        let air = Atmosphere { sun: self.sun_direction(), haze: 1.2e-5, ..Default::default() };
        let mut settings = sky_settings(air, blend.unwrap_or(0.0), self.time);
        settings.ground = Some(LAND);
        // One storm, not a row of them.
        settings.repeat = matches!(self.scene, 0 | 2);
        ctx.set_sky(Some(settings));
        ctx.set_human_light_rig(air.light_rig(LAND));
        ctx.camera.eye = self.eye;
        ctx.camera.target = self.eye + self.ahead();
        ctx.camera.fov_y_radians = self.fov.to_radians();
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Cloud Lab (1-4: sky | Space: warm bubble | WASD/QE: fly | arrows: sun, speed)".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.30, 0.42, 0.58, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), CloudLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), CloudLabGame::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_bubble_makes_one_cloud() {
        let (setup, _) = CloudLabGame::setup(3);
        let mut sky = Sky::new(&setup);
        assert_eq!(sky.report().cover, 0.0);
        let e = sky.extent();
        sky.add_bubble(Vec3::new(e.x / 2.0, 350.0, e.z / 2.0), Vec3::new(500.0, 350.0, 500.0), 0.8, 0.04);
        sky.advance(540.0);
        let r = sky.report();
        assert!(r.cover > 0.01 && r.cover < 0.15 && r.base > 400.0 && r.top < 2600.0, "{r:?}");
    }

    #[test]
    fn overcast_covers_the_sky() {
        let (setup, _) = CloudLabGame::setup(2);
        let r = Sky::new(&setup).report();
        assert!(r.cover > 0.95 && r.top < 1200.0, "{r:?}");
    }
}
