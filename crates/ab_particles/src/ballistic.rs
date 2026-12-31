//! Level 1 Particle Physics: Ballistic & Environment-Colliding Particles.
//!
//! Supports gravity, air drag, directional/point/vortex force fields, emitters,
//! lifetime size/color curves, and Plane/Box/Sphere/Container collisions with bounce & friction.

use ab_ecs::{DrawItem, Entity, Material, MeshId};
use ab_math::{Gravity, Mat4, Quat, Vec3};

use crate::collider::{resolve_collider, Collider};
use crate::forces::ForceField;
use crate::rng::ParticleRng;

#[derive(Debug, Clone)]
pub struct BallisticParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub rotation: Quat,
    pub angular_velocity: Vec3,
    pub age: f32,
    pub lifetime: f32,
    pub start_size: f32,
    pub end_size: f32,
    pub start_color: [f32; 4],
    pub end_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub mesh: MeshId,
}

impl BallisticParticle {
    #[inline]
    pub fn normalized_age(&self) -> f32 {
        (self.age / self.lifetime.max(1e-4)).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn current_size(&self) -> f32 {
        let t = self.normalized_age();
        self.start_size + (self.end_size - self.start_size) * t
    }

    #[inline]
    pub fn current_color(&self) -> [f32; 4] {
        let t = self.normalized_age();
        [
            self.start_color[0] + (self.end_color[0] - self.start_color[0]) * t,
            self.start_color[1] + (self.end_color[1] - self.start_color[1]) * t,
            self.start_color[2] + (self.end_color[2] - self.start_color[2]) * t,
            self.start_color[3] + (self.end_color[3] - self.start_color[3]) * t,
        ]
    }
}

#[derive(Debug, Clone, Copy)]
pub enum EmitterShape {
    Point,
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    Cone { direction: Vec3, half_angle_rad: f32 },
}

#[derive(Debug, Clone)]
pub struct ParticleEmitter {
    pub position: Vec3,
    pub shape: EmitterShape,
    pub rate: f32, // particles per second
    pub speed_min: f32,
    pub speed_max: f32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub start_size: f32,
    pub end_size: f32,
    pub start_color: [f32; 4],
    pub end_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub mesh: MeshId,
    pub enabled: bool,
    #[doc(hidden)]
    pub accumulator: f32,
}

impl Default for ParticleEmitter {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            shape: EmitterShape::Cone {
                direction: Vec3::Y,
                half_angle_rad: 0.35,
            },
            rate: 120.0,
            speed_min: 4.5,
            speed_max: 7.5,
            lifetime_min: 2.0,
            lifetime_max: 3.5,
            start_size: 0.16,
            end_size: 0.04,
            start_color: [1.0, 0.78, 0.25, 1.0],
            end_color: [0.95, 0.22, 0.12, 1.0],
            roughness: 0.25,
            metallic: 0.35,
            mesh: MeshId::CUBE,
            enabled: true,
            accumulator: 0.0,
        }
    }
}

/// Level 1 simulation world for ballistic sparks, debris, fountains, and explosions.
pub struct BallisticSystem {
    pub particles: Vec<BallisticParticle>,
    pub emitters: Vec<ParticleEmitter>,
    pub colliders: Vec<Collider>,
    pub force_fields: Vec<ForceField>,
    pub gravity: Vec3,
    /// Gravity that differs from place to place; when set, it replaces `gravity`.
    pub gravity_field: Option<Gravity>,
    pub air_drag: f32,
    pub max_particles: usize,
    pub time: f32,
    rng: ParticleRng,
}

impl Default for BallisticSystem {
    fn default() -> Self {
        Self::new(2500)
    }
}

impl BallisticSystem {
    pub fn new(max_particles: usize) -> Self {
        Self {
            particles: Vec::with_capacity(max_particles.min(4096)),
            emitters: Vec::new(),
            colliders: Vec::new(),
            force_fields: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            gravity_field: None,
            air_drag: 0.15,
            max_particles,
            time: 0.0,
            rng: ParticleRng::default(),
        }
    }

    pub fn clear_particles(&mut self) {
        self.particles.clear();
    }

    pub fn spawn_particle(&mut self, particle: BallisticParticle) {
        if self.particles.len() < self.max_particles {
            self.particles.push(particle);
        }
    }

    /// Emits an instant radial burst (explosion, impact sparks, coin pop).
    pub fn spawn_burst(
        &mut self,
        origin: Vec3,
        count: usize,
        speed_min: f32,
        speed_max: f32,
        start_color: [f32; 4],
        end_color: [f32; 4],
        mesh: MeshId,
    ) {
        for _ in 0..count {
            if self.particles.len() >= self.max_particles {
                break;
            }
            let dir = self.rng.unit_sphere();
            let speed = self.rng.range(speed_min, speed_max);
            let lifetime = self.rng.range(1.4, 2.8);
            let ang = self.rng.unit_sphere() * self.rng.range(2.0, 9.0);
            self.particles.push(BallisticParticle {
                position: origin + dir * 0.05,
                velocity: dir * speed + Vec3::new(0.0, 1.8, 0.0),
                rotation: Quat::IDENTITY,
                angular_velocity: ang,
                age: 0.0,
                lifetime,
                start_size: self.rng.range(0.14, 0.24),
                end_size: 0.04,
                start_color,
                end_color,
                roughness: 0.22,
                metallic: 0.45,
                mesh,
            });
        }
    }

    fn emit_from(&mut self, emitter_idx: usize) {
        if self.particles.len() >= self.max_particles {
            return;
        }
        let em = &self.emitters[emitter_idx];
        let (offset, dir) = match em.shape {
            EmitterShape::Point => (Vec3::ZERO, self.rng.unit_sphere()),
            EmitterShape::Sphere { radius } => {
                let off = self.rng.inside_sphere(radius);
                let dir = if off.length_squared() > 1e-6 {
                    off.normalize()
                } else {
                    self.rng.unit_sphere()
                };
                (off, dir)
            }
            EmitterShape::Box { half_extents } => {
                let off = Vec3::new(
                    self.rng.range(-half_extents.x, half_extents.x),
                    self.rng.range(-half_extents.y, half_extents.y),
                    self.rng.range(-half_extents.z, half_extents.z),
                );
                (off, Vec3::Y)
            }
            EmitterShape::Cone {
                direction,
                half_angle_rad,
            } => (Vec3::ZERO, self.rng.cone_direction(direction, half_angle_rad)),
        };

        let speed = self.rng.range(em.speed_min, em.speed_max);
        let lifetime = self.rng.range(em.lifetime_min, em.lifetime_max);
        let ang = self.rng.unit_sphere() * self.rng.range(1.5, 7.0);

        let particle = BallisticParticle {
            position: em.position + offset,
            velocity: dir * speed,
            rotation: Quat::IDENTITY,
            angular_velocity: ang,
            age: 0.0,
            lifetime,
            start_size: em.start_size,
            end_size: em.end_size,
            start_color: em.start_color,
            end_color: em.end_color,
            roughness: em.roughness,
            metallic: em.metallic,
            mesh: em.mesh,
        };
        self.particles.push(particle);
    }

    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        self.time += dt;

        // 1. Emit new particles
        for i in 0..self.emitters.len() {
            if !self.emitters[i].enabled || self.emitters[i].rate <= 0.0 {
                continue;
            }
            self.emitters[i].accumulator += self.emitters[i].rate * dt;
            let count = self.emitters[i].accumulator.floor() as usize;
            self.emitters[i].accumulator -= count as f32;
            for _ in 0..count {
                self.emit_from(i);
            }
        }

        // 2. Integrate velocity, force fields, drag, and resolve environment collisions
        let drag_factor = (1.0 - self.air_drag * dt).clamp(0.0, 1.0);
        let gravity = self.gravity;
        let varied = self.gravity_field.as_ref();
        let time = self.time;
        let colliders = &self.colliders;
        let fields = &self.force_fields;

        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.age += dt;
            if p.age >= p.lifetime {
                self.particles.swap_remove(i);
                continue;
            }

            let mut acc = varied.map_or(gravity, |g| g.at(p.position.as_dvec3()).as_vec3());
            for field in fields {
                acc += field.sample_acceleration(p.position, time);
            }

            p.velocity += acc * dt;
            p.velocity *= drag_factor;
            p.position += p.velocity * dt;

            let ang_speed = p.angular_velocity.length();
            if ang_speed > 1e-4 {
                let dq = Quat::from_axis_angle(p.angular_velocity / ang_speed, ang_speed * dt);
                p.rotation = (dq * p.rotation).normalize();
            }

            let radius = p.current_size() * 0.5;
            for collider in colliders {
                if resolve_collider(&mut p.position, &mut p.velocity, radius, collider) {
                    p.angular_velocity *= 0.85;
                }
            }

            i += 1;
        }
    }

    pub fn append_draw_items(&self, out: &mut Vec<DrawItem>) {
        let dummy = Entity {
            index: u32::MAX,
            generation: 0,
        };
        out.reserve(self.particles.len());
        for p in &self.particles {
            let size = p.current_size();
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(size),
                p.rotation,
                p.position,
            );
            out.push(DrawItem {
                entity: dummy,
                mesh: p.mesh,
                world_matrix: model,
                material: Material {
                    color: p.current_color(),
                    roughness: p.roughness,
                    metallic: p.metallic,
                },
            });
        }
    }
}
