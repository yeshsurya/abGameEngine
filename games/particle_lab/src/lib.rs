//! `particle_lab` — Interactive 3D Particle Physics Showcase for all 3 levels of `ab_particles`.
//!
//! Controls:
//! - `1` : Level 1 — Ballistic fountains, vortex field, AABB/sphere obstacle bounces, spark bursts
//! - `2` : Level 2 — Granular ball pit, squishy 3D soft-body jelly cube, billowing XPBD cloth
//! - `3` : Level 3 — Real-time 3D SPH Water Dam-Break fluid simulation
//! - `Tab` : Cycle modes (1 -> 2 -> 3)
//! - `Space` / Tap : Trigger explosion burst / shockwave impulse / water splash wave
//! - `R` : Reset active simulation
//! - Mouse Drag / Touch Drag : Orbit camera
//! - Mouse Wheel : Zoom camera

use ab_engine::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LabMode {
    Level1Ballistic,
    Level2PbdSoftBody,
    Level3SphFluid,
}

pub struct ParticleLabGame {
    mode: LabMode,
    level1: BallisticSystem,
    level2: PbdSystem,
    level3: SphFluidSystem,
    camera_yaw: f32,
    camera_pitch: f32,
    camera_distance: f32,
    props: Vec<Entity>,
}

impl Default for ParticleLabGame {
    fn default() -> Self {
        Self {
            mode: LabMode::Level1Ballistic,
            level1: BallisticSystem::new(2000),
            level2: PbdSystem::new(0.45),
            level3: SphFluidSystem::new(
                SphConfig::default(),
                Vec3::new(-2.4, 0.0, -1.6),
                Vec3::new(2.4, 4.5, 1.6),
            ),
            camera_yaw: 0.65,
            camera_pitch: 0.42,
            camera_distance: 9.5,
            props: Vec::new(),
        }
    }
}

impl ParticleLabGame {
    fn clear_props(&mut self, scene: &mut Scene) {
        for entity in self.props.drain(..) {
            scene.despawn(entity);
        }
    }

    fn setup_level1(&mut self, scene: &mut Scene) {
        self.clear_props(scene);
        self.level1 = BallisticSystem::new(2200);
        self.level1.gravity = Vec3::new(0.0, -9.81, 0.0);
        self.level1.air_drag = 0.08;

        // Floor + 3D bumper box + sphere collider
        self.level1.colliders.push(Collider::floor(0.0, 0.72, 0.12));
        self.level1
            .colliders
            .push(Collider::solid_box(Vec3::new(0.0, 0.6, 0.0), Vec3::new(1.1, 0.6, 1.1), 0.8, 0.1));
        self.level1.colliders.push(Collider::SolidSphere {
            center: Vec3::new(2.1, 0.9, 0.0),
            radius: 0.9,
            restitution: 0.85,
            friction: 0.05,
        });

        // Visual scene props matching the physics colliders
        self.props.push(scene.spawn_mesh(
            "bumper_box",
            Transform::from_xyz(0.0, 0.6, 0.0).with_scale(Vec3::new(2.2, 1.2, 2.2)),
            MeshId::CUBE,
            Material {
                color: [0.24, 0.30, 0.42, 1.0],
                roughness: 0.35,
                metallic: 0.4,
            },
        ));
        self.props.push(scene.spawn_mesh(
            "bumper_sphere",
            Transform::from_xyz(2.1, 0.9, 0.0).with_uniform_scale(1.8),
            MeshId::SPHERE,
            Material {
                color: [0.30, 0.56, 0.78, 1.0],
                roughness: 0.2,
                metallic: 0.6,
            },
        ));

        // Swirling vortex + dual spark fountains
        self.level1.force_fields.push(ForceField::Vortex {
            center: Vec3::new(0.0, 1.5, 0.0),
            axis: Vec3::Y,
            tangential_strength: 6.5,
            inward_strength: 1.4,
            max_radius: 5.5,
        });

        self.level1.emitters.push(ParticleEmitter {
            position: Vec3::new(-1.8, 0.2, 0.0),
            shape: EmitterShape::Cone {
                direction: Vec3::new(0.35, 1.0, 0.0),
                half_angle_rad: 0.26,
            },
            rate: 140.0,
            speed_min: 6.5,
            speed_max: 9.2,
            lifetime_min: 2.2,
            lifetime_max: 3.4,
            start_size: 0.16,
            end_size: 0.05,
            start_color: [1.0, 0.86, 0.28, 1.0],
            end_color: [0.96, 0.24, 0.12, 1.0],
            mesh: MeshId::CUBE,
            ..Default::default()
        });

        self.level1.emitters.push(ParticleEmitter {
            position: Vec3::new(0.0, 1.3, 0.0),
            shape: EmitterShape::Cone {
                direction: Vec3::Y,
                half_angle_rad: 0.45,
            },
            rate: 90.0,
            speed_min: 4.8,
            speed_max: 7.4,
            lifetime_min: 2.0,
            lifetime_max: 3.2,
            start_size: 0.15,
            end_size: 0.05,
            start_color: [0.26, 0.90, 1.0, 1.0],
            end_color: [0.46, 0.35, 0.98, 1.0],
            mesh: MeshId::SPHERE,
            ..Default::default()
        });

        ab_engine::log::info!("ParticleLab -> Level 1: Ballistic Sparks, Obstacles & Vortex");
    }

    fn setup_level2(&mut self, scene: &mut Scene) {
        self.clear_props(scene);
        self.level2 = PbdSystem::new(0.45);
        self.level2.gravity = Vec3::new(0.0, -9.81, 0.0);
        self.level2.substeps = 4;
        self.level2.constraint_iterations = 4;
        self.level2.enable_particle_collisions = true;
        self.level2.particle_restitution = 0.4;

        // Arena containment box + central bump sphere
        self.level2.colliders.push(Collider::container(
            Vec3::new(-3.2, 0.0, -2.6),
            Vec3::new(3.2, 6.5, 2.6),
            0.35,
            0.12,
        ));
        self.level2.colliders.push(Collider::SolidSphere {
            center: Vec3::new(0.0, 0.55, 0.0),
            radius: 0.75,
            restitution: 0.5,
            friction: 0.1,
        });

        self.props.push(scene.spawn_mesh(
            "center_bump",
            Transform::from_xyz(0.0, 0.55, 0.0).with_uniform_scale(1.5),
            MeshId::SPHERE,
            Material {
                color: [0.28, 0.34, 0.44, 1.0],
                roughness: 0.3,
                metallic: 0.45,
            },
        ));

        // Gentle breeze to billow the cloth banner
        self.level2.force_fields.push(ForceField::Wind {
            direction: Vec3::new(0.0, 0.1, 1.0),
            strength: 2.2,
            turbulence: 2.4,
        });

        // 1) Granular colliding ball pit (4 x 5 x 4 = 80 spheres)
        let palette = [
            [0.98, 0.36, 0.44, 1.0],
            [0.98, 0.78, 0.24, 1.0],
            [0.28, 0.80, 0.98, 1.0],
            [0.74, 0.48, 0.98, 1.0],
        ];
        self.level2
            .spawn_granular_pile(Vec3::new(-1.3, 1.4, 0.0), 4, 5, 4, 0.19, &palette);

        // 2) Squishy 3D Soft-Body Jelly Cube (3 x 3 x 3 = 27 constrained nodes)
        self.level2.spawn_soft_body_cube(
            Vec3::new(1.4, 2.8, 0.0),
            3,
            0.38,
            0.16,
            0.0006,
            [0.32, 0.92, 0.56, 1.0],
        );

        // 3) Hanging XPBD Cloth Banner (7 x 5 = 35 nodes)
        self.level2.spawn_cloth(
            Vec3::new(-1.5, 4.4, -1.6),
            7,
            5,
            0.48,
            0.11,
            0.00015,
            true,
            [0.96, 0.46, 0.30, 1.0],
            [0.98, 0.84, 0.42, 1.0],
        );

        ab_engine::log::info!("ParticleLab -> Level 2: Granular Ball Pit + Soft-Body Cube + Cloth");
    }

    fn setup_level3(&mut self, scene: &mut Scene) {
        self.clear_props(scene);
        let min = Vec3::new(-2.4, 0.0, -1.5);
        let max = Vec3::new(2.4, 4.5, 1.5);

        let config = SphConfig {
            smoothing_radius: 0.56,
            rest_density: 16.0,
            gas_stiffness: 18.0,
            viscosity: 0.42,
            particle_mass: 1.0,
            particle_radius: 0.16,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            max_speed: 16.0,
            substeps: 2,
        };

        self.level3 = SphFluidSystem::new(config, min, max);
        // Classic 3D dam-break block (8 x 8 x 6 = 384 fluid particles)
        self.level3
            .spawn_fluid_block(Vec3::new(-2.2, 0.22, -1.1), 8, 8, 6, 0.31);

        // Low rim framing the fluid basin so the water stays clearly visible
        let rim_mat = Material {
            color: [0.22, 0.28, 0.38, 1.0],
            roughness: 0.4,
            metallic: 0.5,
        };
        let wall_h = 0.25;
        let wall_t = 0.12;
        self.props.push(scene.spawn_mesh(
            "rim_north",
            Transform::from_xyz(0.0, wall_h * 0.5, min.z - wall_t * 0.5)
                .with_scale(Vec3::new(max.x - min.x + wall_t * 2.0, wall_h, wall_t)),
            MeshId::CUBE,
            rim_mat,
        ));
        self.props.push(scene.spawn_mesh(
            "rim_south",
            Transform::from_xyz(0.0, wall_h * 0.5, max.z + wall_t * 0.5)
                .with_scale(Vec3::new(max.x - min.x + wall_t * 2.0, wall_h, wall_t)),
            MeshId::CUBE,
            rim_mat,
        ));
        self.props.push(scene.spawn_mesh(
            "rim_west",
            Transform::from_xyz(min.x - wall_t * 0.5, wall_h * 0.5, 0.0)
                .with_scale(Vec3::new(wall_t, wall_h, max.z - min.z)),
            MeshId::CUBE,
            rim_mat,
        ));
        self.props.push(scene.spawn_mesh(
            "rim_east",
            Transform::from_xyz(max.x + wall_t * 0.5, wall_h * 0.5, 0.0)
                .with_scale(Vec3::new(wall_t, wall_h, max.z - min.z)),
            MeshId::CUBE,
            rim_mat,
        ));

        ab_engine::log::info!("ParticleLab -> Level 3: 3D SPH Water Dam-Break Fluid");
    }

    fn switch_mode(&mut self, mode: LabMode, scene: &mut Scene) {
        self.mode = mode;
        match mode {
            LabMode::Level1Ballistic => self.setup_level1(scene),
            LabMode::Level2PbdSoftBody => self.setup_level2(scene),
            LabMode::Level3SphFluid => self.setup_level3(scene),
        }
    }
}

impl Game for ParticleLabGame {
    fn init(&mut self, ctx: &mut AppContext) {
        // Ground floor
        ctx.scene.spawn_mesh(
            "lab_floor",
            Transform::from_xyz(0.0, -0.08, 0.0).with_scale(Vec3::new(14.0, 0.16, 14.0)),
            MeshId::CUBE,
            Material {
                color: [0.12, 0.15, 0.21, 1.0],
                roughness: 0.7,
                metallic: 0.1,
            },
        );

        self.switch_mode(LabMode::Level1Ballistic, &mut ctx.scene);
        ctx.camera.set_orbit(
            Vec3::new(0.0, 1.4, 0.0),
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );
    }

    fn fixed_update(&mut self, _ctx: &mut AppContext, dt: f32) {
        match self.mode {
            LabMode::Level1Ballistic => self.level1.step(dt),
            LabMode::Level2PbdSoftBody => self.level2.step(dt),
            LabMode::Level3SphFluid => self.level3.step(dt),
        }
    }

    fn update(&mut self, ctx: &mut AppContext, _dt: f32) {
        // Mode switching via 1 / 2 / 3 or Tab
        if ctx.input.is_key_just_pressed(KeyCode::Key1) {
            self.switch_mode(LabMode::Level1Ballistic, &mut ctx.scene);
        } else if ctx.input.is_key_just_pressed(KeyCode::Key2) {
            self.switch_mode(LabMode::Level2PbdSoftBody, &mut ctx.scene);
        } else if ctx.input.is_key_just_pressed(KeyCode::Key3) {
            self.switch_mode(LabMode::Level3SphFluid, &mut ctx.scene);
        } else if ctx.input.is_key_just_pressed(KeyCode::Tab) {
            let next = match self.mode {
                LabMode::Level1Ballistic => LabMode::Level2PbdSoftBody,
                LabMode::Level2PbdSoftBody => LabMode::Level3SphFluid,
                LabMode::Level3SphFluid => LabMode::Level1Ballistic,
            };
            self.switch_mode(next, &mut ctx.scene);
        }

        // Reset current simulation
        if ctx.input.is_key_just_pressed(KeyCode::R) {
            self.switch_mode(self.mode, &mut ctx.scene);
        }

        // Interactive action on Space / quick screen tap
        if ctx.input.primary_action_triggered() {
            match self.mode {
                LabMode::Level1Ballistic => {
                    self.level1.spawn_burst(
                        Vec3::new(0.0, 2.2, 0.0),
                        160,
                        3.5,
                        8.5,
                        [1.0, 0.92, 0.35, 1.0],
                        [0.98, 0.25, 0.45, 1.0],
                        MeshId::CUBE,
                    );
                }
                LabMode::Level2PbdSoftBody => {
                    self.level2.apply_impulse(Vec3::new(0.0, 0.5, 0.0), 4.5, 8.5);
                }
                LabMode::Level3SphFluid => {
                    self.level3
                        .apply_splash_impulse(Vec3::new(0.0, 0.4, 0.0), 2.4, 8.0);
                }
            }
        }

        // Orbit & zoom camera
        let drag = ctx.input.primary_drag_delta();
        self.camera_yaw -= drag.x * 0.007;
        self.camera_pitch = (self.camera_pitch + drag.y * 0.007).clamp(-0.6, 1.35);

        let scroll = ctx.input.scroll_delta();
        if scroll.abs() > 0.0 {
            self.camera_distance = (self.camera_distance - scroll * 0.6).clamp(4.0, 20.0);
        }

        ctx.camera.set_orbit(
            Vec3::new(0.0, 1.4, 0.0),
            self.camera_distance,
            self.camera_yaw,
            self.camera_pitch,
        );

        // Submit thousands of particles directly for single-pass GPU instanced rendering
        match self.mode {
            LabMode::Level1Ballistic => self.level1.append_draw_items(&mut ctx.frame_draw_items),
            LabMode::Level2PbdSoftBody => self.level2.append_draw_items(&mut ctx.frame_draw_items),
            LabMode::Level3SphFluid => self.level3.append_draw_items(&mut ctx.frame_draw_items),
        }
    }
}

pub fn app_config() -> AppConfig {
    AppConfig {
        title: "abGameEngine — Particle Physics Lab (1: Ballistic | 2: XPBD/Cloth/SoftBody | 3: SPH Fluid)"
            .to_string(),
        width: 1280,
        height: 720,
        clear_color: [0.05, 0.07, 0.12, 1.0],
        fixed_hz: 60.0,
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {
    run_app(app_config(), ParticleLabGame::default());
}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    run_android_app(app, app_config(), ParticleLabGame::default());
}
