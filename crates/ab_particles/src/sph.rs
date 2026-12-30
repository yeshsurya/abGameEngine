//! Level 3 Particle Physics: Real-Time 3D SPH Fluid Simulation (Smoothed Particle Hydrodynamics).
//!
//! Implements 3D Poly6 density, Spiky pressure gradient, and Viscosity Laplacian kernels
//! accelerated by [`SpatialHashGrid`], plus velocity-reactive water/foam shading.

use ab_ecs::{DrawItem, Entity, Material, MeshId};
use ab_math::{Mat4, Quat, Vec3};
use std::f32::consts::PI;

use crate::collider::{resolve_collider, Collider};
use crate::forces::ForceField;
use crate::spatial_hash::SpatialHashGrid;

/// Physical tuning parameters for the 3D SPH fluid solver.
#[derive(Debug, Clone, Copy)]
pub struct SphConfig {
    /// Kernel interaction radius `h`.
    pub smoothing_radius: f32,
    /// Target equilibrium density `rho_0`.
    pub rest_density: f32,
    /// Pressure stiffness `k` (higher = more incompressible).
    pub gas_stiffness: f32,
    /// Dynamic viscosity coefficient `mu`.
    pub viscosity: f32,
    /// Mass of each fluid particle.
    pub particle_mass: f32,
    /// Visual & boundary collision radius of each fluid particle.
    pub particle_radius: f32,
    pub gravity: Vec3,
    pub max_speed: f32,
    pub substeps: u32,
}

impl Default for SphConfig {
    fn default() -> Self {
        Self {
            smoothing_radius: 0.55,
            rest_density: 18.0,
            gas_stiffness: 16.0,
            viscosity: 0.45,
            particle_mass: 1.0,
            particle_radius: 0.16,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            max_speed: 18.0,
            substeps: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SphParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub force: Vec3,
    pub density: f32,
    pub pressure: f32,
}

impl SphParticle {
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            force: Vec3::ZERO,
            density: 0.0,
            pressure: 0.0,
        }
    }
}

/// Level 3 real-time 3D SPH water/fluid simulation system.
pub struct SphFluidSystem {
    pub config: SphConfig,
    pub particles: Vec<SphParticle>,
    pub bounds: Collider,
    pub colliders: Vec<Collider>,
    pub force_fields: Vec<ForceField>,
    pub time: f32,
    grid: SpatialHashGrid,
    neighbor_scratch: Vec<usize>,
}

impl SphFluidSystem {
    pub fn new(config: SphConfig, bounds_min: Vec3, bounds_max: Vec3) -> Self {
        Self {
            grid: SpatialHashGrid::new(config.smoothing_radius),
            config,
            particles: Vec::new(),
            bounds: Collider::container(bounds_min, bounds_max, 0.25, 0.04),
            colliders: Vec::new(),
            force_fields: Vec::new(),
            time: 0.0,
            neighbor_scratch: Vec::with_capacity(64),
        }
    }

    pub fn clear(&mut self) {
        self.particles.clear();
    }

    /// Spawns a 3D rectangular block of water particles (ideal for dam-break simulations).
    pub fn spawn_fluid_block(
        &mut self,
        min_corner: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
        spacing: f32,
    ) {
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    // Deterministic tiny stagger prevents perfect grid lock
                    let stagger = ((ix * 7 + iy * 13 + iz * 19) % 11) as f32 * 0.002;
                    let pos = min_corner
                        + Vec3::new(
                            ix as f32 * spacing + stagger,
                            iy as f32 * spacing,
                            iz as f32 * spacing - stagger,
                        );
                    self.particles.push(SphParticle::new(pos));
                }
            }
        }
    }

    /// Triggers an interactive splash wave around `center`.
    pub fn apply_splash_impulse(&mut self, center: Vec3, radius: f32, strength: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            let delta = p.position - center;
            let d2 = delta.length_squared();
            if d2 < r2 {
                let falloff = 1.0 - (d2.sqrt() / radius.max(1e-3));
                let dir = (Vec3::new(delta.x, 1.5, delta.z)).normalize_or_zero();
                p.velocity += dir * (strength * falloff);
            }
        }
    }

    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.033);
        if dt <= 0.0 || self.particles.is_empty() {
            return;
        }

        let cfg = self.config;
        let h = cfg.smoothing_radius.max(0.05);
        let h2 = h * h;
        let poly6_coeff = 315.0 / (64.0 * PI * h.powi(9));
        let spiky_grad_coeff = -45.0 / (PI * h.powi(6));
        let visc_lap_coeff = 45.0 / (PI * h.powi(6));

        self.grid.set_cell_size(h);

        let substeps = cfg.substeps.max(1);
        let sub_dt = dt / substeps as f32;

        for _ in 0..substeps {
            self.time += sub_dt;
            let count = self.particles.len();

            // 1. Rebuild spatial hash
            self.grid.clear();
            for (i, p) in self.particles.iter().enumerate() {
                self.grid.insert(i, p.position);
            }

            // 2. Compute density & pressure (Poly6 kernel)
            for i in 0..count {
                let pos_i = self.particles[i].position;
                self.grid.query_into(pos_i, &mut self.neighbor_scratch);

                let mut density = 0.0_f32;
                for &j in &self.neighbor_scratch {
                    let r2 = (pos_i - self.particles[j].position).length_squared();
                    if r2 < h2 {
                        let diff = h2 - r2;
                        density += cfg.particle_mass * poly6_coeff * diff * diff * diff;
                    }
                }
                let density = density.max(1e-4);
                self.particles[i].density = density;
                // Non-negative pressure prevents tensile clumping instability at free surfaces
                self.particles[i].pressure =
                    (cfg.gas_stiffness * (density - cfg.rest_density)).max(0.0);
            }

            // 3. Compute pressure gradient, viscosity Laplacian, gravity & external force fields
            for i in 0..count {
                let pos_i = self.particles[i].position;
                let vel_i = self.particles[i].velocity;
                let rho_i = self.particles[i].density;
                let p_i = self.particles[i].pressure;

                self.grid.query_into(pos_i, &mut self.neighbor_scratch);

                let mut f_pressure = Vec3::ZERO;
                let mut f_viscosity = Vec3::ZERO;

                for &j in &self.neighbor_scratch {
                    if i == j {
                        continue;
                    }
                    let delta = pos_i - self.particles[j].position;
                    let r2 = delta.length_squared();
                    if r2 < h2 && r2 > 1e-10 {
                        let r = r2.sqrt();
                        let rho_j = self.particles[j].density.max(1e-4);
                        let p_j = self.particles[j].pressure;
                        let h_minus_r = h - r;

                        // Symmetric pressure gradient (Spiky kernel)
                        let dir = delta / r;
                        let pressure_mag = -cfg.particle_mass
                            * (p_i + p_j)
                            / (2.0 * rho_j)
                            * spiky_grad_coeff
                            * h_minus_r
                            * h_minus_r;
                        f_pressure += dir * pressure_mag;

                        // Viscosity force (Viscosity Laplacian kernel)
                        let vel_diff = self.particles[j].velocity - vel_i;
                        f_viscosity += vel_diff
                            * (cfg.viscosity * cfg.particle_mass / rho_j
                                * visc_lap_coeff
                                * h_minus_r);
                    }
                }

                let mut ext_acc = cfg.gravity;
                for field in &self.force_fields {
                    ext_acc += field.sample_acceleration(pos_i, self.time);
                }

                self.particles[i].force = f_pressure + f_viscosity + ext_acc * rho_i;
            }

            // 4. Integrate & resolve basin/obstacle collisions
            let max_speed_sq = cfg.max_speed * cfg.max_speed;
            for p in &mut self.particles {
                let acc = p.force / p.density.max(1e-4);
                p.velocity += acc * sub_dt;

                let speed_sq = p.velocity.length_squared();
                if speed_sq > max_speed_sq {
                    p.velocity *= cfg.max_speed / speed_sq.sqrt();
                }

                p.position += p.velocity * sub_dt;

                resolve_collider(&mut p.position, &mut p.velocity, cfg.particle_radius, &self.bounds);
                for collider in &self.colliders {
                    resolve_collider(&mut p.position, &mut p.velocity, cfg.particle_radius, collider);
                }
            }
        }
    }

    /// Emits instanced water droplets colored smoothly from deep ocean blue to white foam crests.
    pub fn append_draw_items(&self, out: &mut Vec<DrawItem>) {
        let dummy = Entity {
            index: u32::MAX,
            generation: 0,
        };
        let diameter = self.config.particle_radius * 2.15;
        out.reserve(self.particles.len());

        for p in &self.particles {
            let speed = p.velocity.length();
            let foam = (speed / 6.5).clamp(0.0, 1.0);
            let color = [
                0.08 + 0.78 * foam * foam,
                0.42 + 0.52 * foam,
                0.88 + 0.12 * foam,
                0.95,
            ];
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(diameter),
                Quat::IDENTITY,
                p.position,
            );
            out.push(DrawItem {
                entity: dummy,
                mesh: MeshId::SPHERE,
                world_matrix: model,
                material: Material {
                    color,
                    roughness: 0.14 + 0.25 * foam,
                    metallic: 0.15,
                },
            });
        }
    }
}
