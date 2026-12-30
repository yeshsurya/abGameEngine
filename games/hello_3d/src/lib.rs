//! `hello_3d` — Phase 0 cross-platform 3D smoke test for Desktop, Web, and Android.
//!
//! Controls:
//! - Mouse left-drag or single-finger touch drag: Orbit 3D camera
//! - Mouse wheel: Zoom in / out
//! - WASD / Arrow keys: Nudge hero cube
//! - Spacebar or quick screen tap: Trigger spin boost impulse

use ab_engine::prelude::*;
use std::f32::consts::TAU;

pub struct Hello3DGame {
    hero_cube: Option<Entity>,
    orbit_hub: Option<Entity>,
    satellites: Vec<Entity>,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_distance: f32,
    spin_boost: f32,
    hero_pos: Vec3,
}

impl Default for Hello3DGame {
    fn default() -> Self {
        Self {
            hero_cube: None,
            orbit_hub: None,
            satellites: Vec::new(),
            camera_yaw: 0.65,
            camera_pitch: 0.42,
            camera_distance: 7.5,
            spin_boost: 0.0,
            hero_pos: Vec3::new(0.0, 0.9, 0.0),
        }
    }
}

impl Game for Hello3DGame {
    fn init(&mut self, ctx: &mut AppContext) {
        // Stylized tiled floor
        let tile_colors = [
            Material::from_rgb(0.14, 0.18, 0.24),
            Material::from_rgb(0.18, 0.23, 0.31),
        ];
        for gx in -4_i32..=4 {
            for gz in -4_i32..=4 {
                let checker = ((gx + gz).abs() % 2) as usize;
                ctx.scene.spawn_mesh(
                    format!("tile_{gx}_{gz}"),
                    Transform::from_xyz(gx as f32 * 1.5, -0.5, gz as f32 * 1.5)
                        .with_scale(Vec3::new(1.46, 0.15, 1.46)),
                    MeshId::CUBE,
                    tile_colors[checker],
                );
            }
        }

        // Central lit hero cube
        let hero_mat = Material {
            color: [0.22, 0.78, 0.96, 1.0],
            roughness: 0.25,
            metallic: 0.35,
        };
        let hero = ctx.scene.spawn_mesh(
            "hero_cube",
            Transform::from_position(self.hero_pos).with_uniform_scale(1.25),
            MeshId::CUBE,
            hero_mat,
        );
        self.hero_cube = Some(hero);

        // Parent hub that rotates orbiting satellite spheres around the hero
        let hub = ctx
            .scene
            .spawn("orbit_hub", Transform::from_position(self.hero_pos));
        self.orbit_hub = Some(hub);

        let palette = [
            [0.98, 0.38, 0.45, 1.0], // Coral
            [0.98, 0.78, 0.24, 1.0], // Amber
            [0.35, 0.90, 0.56, 1.0], // Mint
            [0.72, 0.48, 0.98, 1.0], // Violet
        ];

        for (i, color) in palette.iter().enumerate() {
            let angle = (i as f32 / palette.len() as f32) * TAU;
            let local_pos = Vec3::new(angle.cos() * 2.4, 0.2, angle.sin() * 2.4);
            let sat = ctx.scene.spawn_mesh(
                format!("satellite_{i}"),
                Transform::from_position(local_pos).with_uniform_scale(0.55),
                MeshId::SPHERE,
                Material {
                    color: *color,
                    roughness: 0.2,
                    metallic: 0.5,
                },
            );
            ctx.scene.set_parent(sat, Some(hub));
            self.satellites.push(sat);
        }

        ctx.camera.set_orbit(
            self.hero_pos,
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );
    }

    fn fixed_update(&mut self, ctx: &mut AppContext, dt: f32) {
        // Move hero cube with WASD / Arrow keys
        let move_axis = ctx.input.movement_axis_2d();
        if move_axis.length_squared() > 0.0 {
            let forward = Vec3::new(-self.camera_yaw.sin(), 0.0, -self.camera_yaw.cos());
            let right = Vec3::new(self.camera_yaw.cos(), 0.0, -self.camera_yaw.sin());
            let delta = (right * move_axis.x + forward * move_axis.y) * 3.5 * dt;
            self.hero_pos.x = (self.hero_pos.x + delta.x).clamp(-5.0, 5.0);
            self.hero_pos.z = (self.hero_pos.z + delta.z).clamp(-5.0, 5.0);
        }

        // Decay spin boost smoothly
        self.spin_boost *= (1.0 - 3.0 * dt).max(0.0);
    }

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {
        // Orbit camera with mouse drag or single-finger touch drag
        let drag = ctx.input.primary_drag_delta();
        self.camera_yaw -= drag.x * 0.007;
        self.camera_pitch = (self.camera_pitch + drag.y * 0.007).clamp(-1.1, 1.35);

        // Zoom camera with scroll wheel
        let scroll = ctx.input.scroll_delta();
        if scroll.abs() > 0.0 {
            self.camera_distance = (self.camera_distance - scroll * 0.6).clamp(3.0, 18.0);
        }

        // Spacebar or screen tap triggers a spin boost
        if ctx.input.primary_action_triggered() {
            self.spin_boost = 7.5;
        }

        let bob_y = self.hero_pos.y + (ctx.elapsed * 2.2).sin() * 0.18;
        let current_center = Vec3::new(self.hero_pos.x, bob_y, self.hero_pos.z);
        let spin_speed = 0.85 + self.spin_boost;

        if let Some(hero) = self.hero_cube {
            if let Some(node) = ctx.scene.get_mut(hero) {
                node.transform.position = current_center;
                node.transform.rotation *=
                    Transform::from_euler_yxz(dt * spin_speed, dt * 0.55 * spin_speed, 0.0);
            }
        }

        if let Some(hub) = self.orbit_hub {
            if let Some(node) = ctx.scene.get_mut(hub) {
                node.transform.position = current_center;
                node.transform.rotation =
                    Quat::from_rotation_y(ctx.elapsed * 0.9 + self.spin_boost * 0.2);
            }
        }

        ctx.camera.set_orbit(
            Vec3::new(self.hero_pos.x, 0.7, self.hero_pos.z),
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — hello_3d".to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.06, 0.08, 0.13, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), Hello3DGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), Hello3DGame::default());
}
