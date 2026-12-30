//! Level 2 Particle Physics: Particle-to-Particle Collisions & XPBD Constraints.
//!
//! Uses a 3D Spatial Hash Grid for O(n) sphere-sphere particle collisions (granular ball pits)
//! and Extended Position Based Dynamics (XPBD) distance constraints for ropes, cloth, and
//! squishy 3D soft-bodies.

use ab_ecs::{DrawItem, Entity, Material, MeshId};
use ab_math::{Mat4, Vec3};

use crate::collider::{resolve_collider, Collider};
use crate::forces::ForceField;
use crate::rng::ParticleRng;
use crate::spatial_hash::SpatialHashGrid;

#[derive(Debug, Clone)]
pub struct PbdParticle {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub velocity: Vec3,
    /// `0.0` pins the particle statically in space.
    pub inv_mass: f32,
    pub radius: f32,
    pub color: [f32; 4],
    pub mesh: MeshId,
}

impl PbdParticle {
    pub fn new(position: Vec3, radius: f32, mass: f32, color: [f32; 4]) -> Self {
        Self {
            position,
            prev_position: position,
            velocity: Vec3::ZERO,
            inv_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
            radius,
            color,
            mesh: MeshId::SPHERE,
        }
    }

    pub fn pinned(position: Vec3, radius: f32, color: [f32; 4]) -> Self {
        Self::new(position, radius, 0.0, color)
    }

    #[inline]
    pub fn is_pinned(&self) -> bool {
        self.inv_mass <= 0.0
    }
}

/// XPBD distance constraint connecting two particles `a` and `b`.
#[derive(Debug, Clone, Copy)]
pub struct DistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    /// XPBD inverse stiffness (`0.0` = infinitely rigid, `0.0005` = firm rubber, `0.01` = soft jelly).
    pub compliance: f32,
}

/// Level 2 simulation world supporting granular piles, cloth, ropes, and 3D soft-bodies.
pub struct PbdSystem {
    pub particles: Vec<PbdParticle>,
    pub constraints: Vec<DistanceConstraint>,
    pub colliders: Vec<Collider>,
    pub force_fields: Vec<ForceField>,
    pub gravity: Vec3,
    pub damping: f32,
    pub substeps: u32,
    pub constraint_iterations: u32,
    pub enable_particle_collisions: bool,
    pub particle_restitution: f32,
    pub time: f32,
    grid: SpatialHashGrid,
    neighbor_scratch: Vec<usize>,
    rng: ParticleRng,
}

impl Default for PbdSystem {
    fn default() -> Self {
        Self::new(0.45)
    }
}

impl PbdSystem {
    pub fn new(grid_cell_size: f32) -> Self {
        Self {
            particles: Vec::new(),
            constraints: Vec::new(),
            colliders: Vec::new(),
            force_fields: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.12,
            substeps: 4,
            constraint_iterations: 4,
            enable_particle_collisions: true,
            particle_restitution: 0.35,
            time: 0.0,
            grid: SpatialHashGrid::new(grid_cell_size),
            neighbor_scratch: Vec::with_capacity(64),
            rng: ParticleRng::default(),
        }
    }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.constraints.clear();
    }

    pub fn add_particle(&mut self, p: PbdParticle) -> usize {
        let idx = self.particles.len();
        self.particles.push(p);
        idx
    }

    pub fn add_distance_constraint(&mut self, a: usize, b: usize, compliance: f32) {
        if a == b || a >= self.particles.len() || b >= self.particles.len() {
            return;
        }
        let rest_length = (self.particles[a].position - self.particles[b].position).length();
        self.constraints.push(DistanceConstraint {
            a,
            b,
            rest_length,
            compliance: compliance.max(0.0),
        });
    }

    /// Spawns a pile of colliding granular spheres (ball pit / pebbles).
    pub fn spawn_granular_pile(
        &mut self,
        center: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
        radius: f32,
        palette: &[[f32; 4]],
    ) {
        let spacing = radius * 2.12;
        let offset = Vec3::new(
            (nx as f32 - 1.0) * 0.5 * spacing,
            0.0,
            (nz as f32 - 1.0) * 0.5 * spacing,
        );
        let mut count = 0;
        for iy in 0..ny {
            for ix in 0..nx {
                for iz in 0..nz {
                    let jitter = Vec3::new(
                        self.rng.range(-0.02, 0.02),
                        self.rng.range(-0.01, 0.01),
                        self.rng.range(-0.02, 0.02),
                    );
                    let pos = center
                        + Vec3::new(ix as f32 * spacing, iy as f32 * spacing, iz as f32 * spacing)
                        - offset
                        + jitter;
                    let color = palette[count % palette.len().max(1)];
                    self.add_particle(PbdParticle::new(pos, radius, 1.0, color));
                    count += 1;
                }
            }
        }
    }

    /// Spawns a hanging or free rope made of distance-constrained particles.
    pub fn spawn_rope(
        &mut self,
        start: Vec3,
        end: Vec3,
        segments: usize,
        radius: f32,
        compliance: f32,
        pin_start: bool,
        color: [f32; 4],
    ) -> Vec<usize> {
        let segments = segments.max(1);
        let mut indices = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = i as f32 / segments as f32;
            let pos = start.lerp(end, t);
            let p = if i == 0 && pin_start {
                PbdParticle::pinned(pos, radius, [0.95, 0.95, 0.98, 1.0])
            } else {
                PbdParticle::new(pos, radius, 0.5, color)
            };
            indices.push(self.add_particle(p));
            if i > 0 {
                self.add_distance_constraint(indices[i - 1], indices[i], compliance);
            }
        }
        indices
    }

    /// Spawns a 3D cloth sheet with structural, shear, and bending constraints.
    pub fn spawn_cloth(
        &mut self,
        top_left: Vec3,
        cols: usize,
        rows: usize,
        spacing: f32,
        radius: f32,
        compliance: f32,
        pin_top_corners: bool,
        color_a: [f32; 4],
        color_b: [f32; 4],
    ) -> Vec<usize> {
        let cols = cols.max(2);
        let rows = rows.max(2);
        let mut grid_idx = Vec::with_capacity(cols * rows);

        for r in 0..rows {
            for c in 0..cols {
                let pos = top_left + Vec3::new(c as f32 * spacing, -(r as f32 * spacing), 0.0);
                let is_pin = pin_top_corners && r == 0 && (c == 0 || c == cols - 1 || c == cols / 2);
                let checker = (r + c) % 2 == 0;
                let color = if is_pin {
                    [0.95, 0.92, 0.78, 1.0]
                } else if checker {
                    color_a
                } else {
                    color_b
                };
                let p = if is_pin {
                    PbdParticle::pinned(pos, radius, color)
                } else {
                    PbdParticle::new(pos, radius, 0.4, color)
                };
                grid_idx.push(self.add_particle(p));
            }
        }

        let at = |r: usize, c: usize| grid_idx[r * cols + c];
        for r in 0..rows {
            for c in 0..cols {
                // Structural constraints
                if c + 1 < cols {
                    self.add_distance_constraint(at(r, c), at(r, c + 1), compliance);
                }
                if r + 1 < rows {
                    self.add_distance_constraint(at(r, c), at(r + 1, c), compliance);
                }
                // Shear constraints
                if r + 1 < rows && c + 1 < cols {
                    self.add_distance_constraint(at(r, c), at(r + 1, c + 1), compliance * 1.5);
                    self.add_distance_constraint(at(r + 1, c), at(r, c + 1), compliance * 1.5);
                }
                // Bending constraints
                if c + 2 < cols {
                    self.add_distance_constraint(at(r, c), at(r, c + 2), compliance * 4.0);
                }
                if r + 2 < rows {
                    self.add_distance_constraint(at(r, c), at(r + 2, c), compliance * 4.0);
                }
            }
        }

        grid_idx
    }

    /// Spawns a squishy, bouncing 3D soft-body lattice cube (structural + face/body diagonals).
    pub fn spawn_soft_body_cube(
        &mut self,
        center: Vec3,
        divisions: usize,
        spacing: f32,
        radius: f32,
        compliance: f32,
        color: [f32; 4],
    ) -> Vec<usize> {
        let n = divisions.max(2);
        let half = (n as f32 - 1.0) * 0.5 * spacing;
        let mut idx = Vec::with_capacity(n * n * n);

        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let pos = center
                        + Vec3::new(
                            ix as f32 * spacing - half,
                            iy as f32 * spacing - half,
                            iz as f32 * spacing - half,
                        );
                    let mut p = PbdParticle::new(pos, radius, 0.8, color);
                    p.mesh = MeshId::CUBE;
                    idx.push(self.add_particle(p));
                }
            }
        }

        let at = |x: usize, y: usize, z: usize| idx[(x * n + y) * n + z];
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let a = at(x, y, z);
                    // Structural edges
                    if x + 1 < n {
                        self.add_distance_constraint(a, at(x + 1, y, z), compliance);
                    }
                    if y + 1 < n {
                        self.add_distance_constraint(a, at(x, y + 1, z), compliance);
                    }
                    if z + 1 < n {
                        self.add_distance_constraint(a, at(x, y, z + 1), compliance);
                    }
                    // Face diagonals
                    if x + 1 < n && y + 1 < n {
                        self.add_distance_constraint(a, at(x + 1, y + 1, z), compliance * 1.4);
                        self.add_distance_constraint(
                            at(x + 1, y, z),
                            at(x, y + 1, z),
                            compliance * 1.4,
                        );
                    }
                    if y + 1 < n && z + 1 < n {
                        self.add_distance_constraint(a, at(x, y + 1, z + 1), compliance * 1.4);
                        self.add_distance_constraint(
                            at(x, y + 1, z),
                            at(x, y, z + 1),
                            compliance * 1.4,
                        );
                    }
                    if x + 1 < n && z + 1 < n {
                        self.add_distance_constraint(a, at(x + 1, y, z + 1), compliance * 1.4);
                        self.add_distance_constraint(
                            at(x + 1, y, z),
                            at(x, y, z + 1),
                            compliance * 1.4,
                        );
                    }
                    // Body diagonals for volume preservation
                    if x + 1 < n && y + 1 < n && z + 1 < n {
                        self.add_distance_constraint(a, at(x + 1, y + 1, z + 1), compliance * 2.0);
                        self.add_distance_constraint(
                            at(x + 1, y, z),
                            at(x, y + 1, z + 1),
                            compliance * 2.0,
                        );
                    }
                }
            }
        }

        idx
    }

    /// Applies an upward/outward impulse to all unpinned particles within `radius` of `center`.
    pub fn apply_impulse(&mut self, center: Vec3, radius: f32, strength: f32) {
        let r2 = radius * radius;
        for p in &mut self.particles {
            if p.is_pinned() {
                continue;
            }
            let delta = p.position - center;
            let d2 = delta.length_squared();
            if d2 < r2 {
                let falloff = 1.0 - (d2.sqrt() / radius.max(1e-3));
                let dir = (delta + Vec3::new(0.0, 1.2, 0.0)).normalize_or_zero();
                p.velocity += dir * (strength * falloff);
            }
        }
    }

    pub fn step(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 || self.particles.is_empty() {
            return;
        }

        let substeps = self.substeps.max(1);
        let sub_dt = dt / substeps as f32;
        let damping_factor = (1.0 - self.damping * sub_dt).clamp(0.0, 1.0);

        // Keep spatial hash cell size >= max particle diameter
        let max_radius = self
            .particles
            .iter()
            .map(|p| p.radius)
            .fold(0.1_f32, f32::max);
        self.grid.set_cell_size((max_radius * 2.2).max(0.2));

        for _ in 0..substeps {
            self.time += sub_dt;

            // 1. Predict positions via symplectic Euler
            for p in &mut self.particles {
                p.prev_position = p.position;
                if p.is_pinned() {
                    p.velocity = Vec3::ZERO;
                    continue;
                }
                let mut acc = self.gravity;
                for field in &self.force_fields {
                    acc += field.sample_acceleration(p.position, self.time);
                }
                p.velocity += acc * sub_dt;
                p.velocity *= damping_factor;
                p.position += p.velocity * sub_dt;
            }

            // 2. Rebuild spatial hash grid for particle-particle collisions
            if self.enable_particle_collisions {
                self.grid.clear();
                for (i, p) in self.particles.iter().enumerate() {
                    self.grid.insert(i, p.position);
                }
            }

            // 3. Iterative constraint + collision projection
            let inv_dt2 = 1.0 / (sub_dt * sub_dt).max(1e-8);
            for _ in 0..self.constraint_iterations.max(1) {
                // 3a. XPBD Distance Constraints
                for c in &self.constraints {
                    let wa = self.particles[c.a].inv_mass;
                    let wb = self.particles[c.b].inv_mass;
                    let w_sum = wa + wb;
                    if w_sum <= 0.0 {
                        continue;
                    }
                    let delta = self.particles[c.a].position - self.particles[c.b].position;
                    let dist = delta.length();
                    if dist < 1e-6 {
                        continue;
                    }
                    let err = dist - c.rest_length;
                    let alpha_tilde = c.compliance * inv_dt2;
                    let lambda = -err / (w_sum + alpha_tilde);
                    let corr = (delta / dist) * lambda;

                    if wa > 0.0 {
                        self.particles[c.a].position += corr * wa;
                    }
                    if wb > 0.0 {
                        self.particles[c.b].position -= corr * wb;
                    }
                }

                // 3b. Particle-to-Particle Sphere Collisions via Spatial Hash
                if self.enable_particle_collisions {
                    for i in 0..self.particles.len() {
                        let pos_i = self.particles[i].position;
                        self.grid.query_into(pos_i, &mut self.neighbor_scratch);

                        for k in 0..self.neighbor_scratch.len() {
                            let j = self.neighbor_scratch[k];
                            if j <= i {
                                continue;
                            }
                            let wi = self.particles[i].inv_mass;
                            let wj = self.particles[j].inv_mass;
                            let w_sum = wi + wj;
                            if w_sum <= 0.0 {
                                continue;
                            }

                            let min_dist = self.particles[i].radius + self.particles[j].radius;
                            let delta = self.particles[j].position - self.particles[i].position;
                            let dist_sq = delta.length_squared();
                            if dist_sq < min_dist * min_dist {
                                let dist = dist_sq.sqrt();
                                let n = if dist > 1e-5 { delta / dist } else { Vec3::Y };
                                let pen = min_dist - dist;
                                let push = n * (pen / w_sum);
                                if wi > 0.0 {
                                    self.particles[i].position -= push * wi;
                                }
                                if wj > 0.0 {
                                    self.particles[j].position += push * wj;
                                }
                            }
                        }
                    }
                }

                // 3c. Environment Colliders
                for p in &mut self.particles {
                    if p.is_pinned() {
                        continue;
                    }
                    for collider in &self.colliders {
                        let mut dummy_vel = (p.position - p.prev_position) / sub_dt;
                        if resolve_collider(&mut p.position, &mut dummy_vel, p.radius, collider) {
                            // Adjust prev_position to reflect bounced/friction velocity smoothly
                            p.prev_position = p.position - dummy_vel * sub_dt;
                        }
                    }
                }
            }

            // 4. Derive velocities from position deltas + apply pairwise restitution impulse
            for p in &mut self.particles {
                if !p.is_pinned() {
                    p.velocity = (p.position - p.prev_position) / sub_dt;
                }
            }

            if self.enable_particle_collisions && self.particle_restitution > 0.0 {
                let e = self.particle_restitution.clamp(0.0, 0.95);
                for i in 0..self.particles.len() {
                    let pos_i = self.particles[i].position;
                    self.grid.query_into(pos_i, &mut self.neighbor_scratch);
                    for k in 0..self.neighbor_scratch.len() {
                        let j = self.neighbor_scratch[k];
                        if j <= i {
                            continue;
                        }
                        let wi = self.particles[i].inv_mass;
                        let wj = self.particles[j].inv_mass;
                        let w_sum = wi + wj;
                        if w_sum <= 0.0 {
                            continue;
                        }
                        let min_dist = self.particles[i].radius + self.particles[j].radius;
                        let delta = self.particles[j].position - self.particles[i].position;
                        let dist_sq = delta.length_squared();
                        if dist_sq <= (min_dist * 1.03) * (min_dist * 1.03) && dist_sq > 1e-8 {
                            let n = delta / dist_sq.sqrt();
                            let rel_vel = self.particles[j].velocity - self.particles[i].velocity;
                            let vn = rel_vel.dot(n);
                            if vn < -0.25 {
                                let j_imp = -(1.0 + e) * vn / w_sum;
                                let impulse = n * j_imp;
                                self.particles[i].velocity -= impulse * wi;
                                self.particles[j].velocity += impulse * wj;
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn append_draw_items(&self, out: &mut Vec<DrawItem>) {
        let dummy = Entity {
            index: u32::MAX,
            generation: 0,
        };
        out.reserve(self.particles.len());
        for p in &self.particles {
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(p.radius * 2.0),
                ab_math::Quat::IDENTITY,
                p.position,
            );
            out.push(DrawItem {
                entity: dummy,
                mesh: p.mesh,
                world_matrix: model,
                material: Material {
                    color: p.color,
                    roughness: 0.3,
                    metallic: 0.15,
                },
            });
        }
    }
}
