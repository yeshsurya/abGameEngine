//! Level 2 Particle Physics: Particle-to-Particle Collisions & XPBD Constraints.
//!
//! Uses a 3D Spatial Hash Grid for O(n) sphere-sphere particle collisions (granular ball pits)
//! and Extended Position Based Dynamics (XPBD) distance constraints for ropes, cloth, and
//! squishy 3D soft-bodies.

use ab_ecs::{DrawItem, Entity, Material, MeshId};
use ab_math::{Gravity, Mat4, Vec3};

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

/// Air density, kg/m^3.
const AIR: f32 = 1.225;

/// Things that catch the wind: triangles of cloth and pieces of rope or hair.
#[derive(Debug, Clone, Default)]
pub struct Sail {
    pub triangles: Vec<[usize; 3]>,
    /// Two particles and the thickness between them, m.
    pub strands: Vec<(usize, usize, f32)>,
    /// Air velocity at each particle, m/s; still air where missing.
    air: Vec<Vec3>,
}

/// Level 2 simulation world supporting granular piles, cloth, ropes, and 3D soft-bodies.
pub struct PbdSystem {
    pub particles: Vec<PbdParticle>,
    pub constraints: Vec<DistanceConstraint>,
    pub colliders: Vec<Collider>,
    pub force_fields: Vec<ForceField>,
    pub gravity: Vec3,
    /// Gravity that differs from place to place; when set, it replaces `gravity`.
    pub gravity_field: Option<Gravity>,
    pub damping: f32,
    pub substeps: u32,
    pub constraint_iterations: u32,
    pub enable_particle_collisions: bool,
    pub particle_restitution: f32,
    pub time: f32,
    /// What catches the wind set by [`Self::blow`].
    pub sail: Sail,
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
            gravity_field: None,
            damping: 0.12,
            substeps: 4,
            constraint_iterations: 4,
            enable_particle_collisions: true,
            particle_restitution: 0.35,
            time: 0.0,
            sail: Sail::default(),
            grid: SpatialHashGrid::new(grid_cell_size),
            neighbor_scratch: Vec::with_capacity(64),
            rng: ParticleRng::default(),
        }
    }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.constraints.clear();
        self.sail = Sail::default();
    }

    /// Makes the cloth from [`Self::spawn_cloth`] catch the wind.
    pub fn catch_wind_with_cloth(&mut self, cloth: &[usize], cols: usize) {
        for r in 0..(cloth.len() / cols).saturating_sub(1) {
            for c in 0..cols - 1 {
                let [a, b, d, e] = [r * cols + c, r * cols + c + 1, (r + 1) * cols + c, (r + 1) * cols + c + 1].map(|i| cloth[i]);
                // Alternate the diagonal, or the cloth would favor one direction.
                if (r + c) % 2 == 0 {
                    self.sail.triangles.extend([[a, d, b], [b, d, e]]);
                } else {
                    self.sail.triangles.extend([[a, d, e], [a, e, b]]);
                }
            }
        }
    }

    /// Makes a rope or lock of hair catch the wind as if it were `thickness` meters wide.
    pub fn catch_wind_with_rope(&mut self, rope: &[usize], thickness: f32) {
        self.sail.strands.extend(rope.windows(2).map(|w| (w[0], w[1], thickness)));
    }

    /// Sets the wind, m/s, by place. Call once per frame before [`Self::step`]; the forces follow
    /// the cloth in between. Slack cloth trails and shakes in gusts; it has no flutter of its own
    /// in perfectly even wind.
    pub fn blow(&mut self, wind: impl Fn(Vec3) -> Vec3) {
        self.sail.air.clear();
        self.sail.air.extend(self.particles.iter().map(|p| wind(p.position)));
    }

    /// Velocity that the wind adds to each particle in a step.
    fn catch_wind(&mut self, dt: f32) {
        let sail = &self.sail;
        if sail.triangles.is_empty() && sail.strands.is_empty() {
            return;
        }
        let air = |i: usize| sail.air.get(i).copied().unwrap_or(Vec3::ZERO);
        let mut push = vec![Vec3::ZERO; self.particles.len()];
        // How fast each particle would come to rest in the air, kg/s.
        let mut grip = vec![0.0_f32; self.particles.len()];
        for t in &sail.triangles {
            let [a, b, c] = t.map(|i| &self.particles[i]);
            let v = (air(t[0]) - a.velocity + air(t[1]) - b.velocity + air(t[2]) - c.velocity) / 3.0;
            let double = (b.position - a.position).cross(c.position - a.position);
            let (size, speed) = (double.length(), v.length());
            if size < 1e-9 || speed < 1e-4 {
                continue;
            }
            let n = double / size;
            let area = 0.5 * size;
            let across = v.dot(n);
            let sine = 1.9 * across.abs() / speed;
            // As a flat plate: 1.17 square to the wind, reached early; and a little rubbing.
            let press = 1.17 * sine / (1.0 + sine.powi(4)).powf(0.25);
            let strength = 0.5 * AIR * speed * area;
            let f = n * (across.signum() * press * strength * speed) + (v - n * across) * (0.02 * strength);
            for i in t {
                push[*i] += f / 3.0;
                grip[*i] += 2.0 * strength / 3.0;
            }
        }
        for &(i, j, thickness) in &sail.strands {
            let (a, b) = (&self.particles[i], &self.particles[j]);
            let along = b.position - a.position;
            let length = along.length();
            let v = (air(i) - a.velocity + air(j) - b.velocity) * 0.5;
            let across = v - along * (v.dot(along) / (length * length).max(1e-9));
            // 1.2: a long round rod.
            let strength = 0.5 * AIR * 1.2 * thickness * length * across.length();
            for i in [i, j] {
                push[i] += across * strength * 0.5;
                grip[i] += strength;
            }
        }
        for ((p, f), g) in self.particles.iter_mut().zip(push).zip(grip) {
            // Air can stop light cloth within a step, but not throw it back.
            p.velocity += f * (p.inv_mass * dt / (1.0 + g * p.inv_mass * dt));
        }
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

            self.catch_wind(sub_dt);

            // 1. Predict positions via symplectic Euler
            for p in &mut self.particles {
                p.prev_position = p.position;
                if p.is_pinned() {
                    p.velocity = Vec3::ZERO;
                    continue;
                }
                let mut acc = self.gravity_field.as_ref().map_or(self.gravity, |g| g.at(p.position.as_dvec3()).as_vec3());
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag of 1.5 by 0.9 m and 0.2 kg/m^2, held along its short side.
    fn flag(wind: f32) -> PbdSystem {
        let mut s = PbdSystem::new(0.2);
        s.enable_particle_collisions = false;
        let (cols, rows, spacing) = (16, 10, 0.1);
        let cloth = s.spawn_cloth(Vec3::Y * 5.0, cols, rows, spacing, 0.01, 1e-7, false, [1.0; 4], [1.0; 4]);
        for (i, id) in cloth.iter().enumerate() {
            s.particles[*id].inv_mass = if i % cols == 0 { 0.0 } else { 1.0 / (0.2 * spacing * spacing) };
        }
        s.catch_wind_with_cloth(&cloth, cols);
        for i in 0..360 {
            // A light sway stands for gusts.
            let sway = (i as f32 * 0.11).sin() * (0.3 + 0.12 * wind);
            s.blow(|_| Vec3::new(wind, 0.0, sway));
            s.step(1.0 / 60.0);
        }
        s
    }

    #[test]
    fn a_flag_hangs_in_calm_air_and_flies_in_wind() {
        // The free corner: straight below the pole side when it hangs, out when it flies.
        let corner = |s: &PbdSystem| s.particles[15].position - s.particles[0].position;
        let (calm, windy) = (corner(&flag(0.0)), corner(&flag(12.0)));
        assert!(calm.x < 0.6 && calm.y < -0.9, "{calm}");
        assert!(windy.x > 1.2 && windy.y > -0.8, "{windy}");
        // Cloth does not stretch much.
        assert!(windy.length() < 1.6, "{windy}");
    }

    #[test]
    fn a_rope_leans_with_the_wind() {
        // Drag against weight sets the angle.
        let mut s = PbdSystem::new(0.2);
        s.enable_particle_collisions = false;
        let rope = s.spawn_rope(Vec3::Y * 3.0, Vec3::Y, 10, 0.01, 0.0, true, [1.0; 4]);
        for id in &rope[1..] {
            s.particles[*id].inv_mass = 1.0 / 0.02;
        }
        s.catch_wind_with_rope(&rope, 0.01);
        for _ in 0..900 {
            s.blow(|_| Vec3::X * 6.0);
            s.step(1.0 / 60.0);
        }
        let end = s.particles[rope[10]].position - Vec3::Y * 3.0;
        // Per meter: weight 0.98 N, drag 0.265 N times the square of the cosine of the angle.
        let angle = (end.x / -end.y).atan();
        assert!((angle - 0.25).abs() < 0.05, "{angle}");
    }
}
