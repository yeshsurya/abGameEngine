//! `ab_particles` — Multi-level real-time 3D Particle Physics for `abGameEngine`.
//!
//! - **Level 1 (`ballistic`)**: Gravity, drag, wind/attractor/vortex force fields, emitters,
//!   lifetime color/size curves, and environment collisions (Plane, AABB, Sphere, Container).
//! - **Level 2 (`pbd`)**: 3D Spatial Hash particle-to-particle collisions (granular ball pits)
//!   and XPBD distance constraints (ropes, cloth sheets, squishy 3D soft-bodies).
//! - **Level 3 (`sph`)**: Real-time 3D Smoothed Particle Hydrodynamics (SPH) fluid simulation
//!   (Poly6 density, Spiky pressure gradient, Viscosity Laplacian).

pub mod ballistic;
pub mod collider;
pub mod forces;
pub mod pbd;
pub mod rng;
pub mod spatial_hash;
pub mod sph;

pub use ballistic::{BallisticParticle, BallisticSystem, EmitterShape, ParticleEmitter};
pub use collider::Collider;
pub use forces::ForceField;
pub use pbd::{DistanceConstraint, PbdParticle, PbdSystem};
pub use rng::ParticleRng;
pub use spatial_hash::SpatialHashGrid;
pub use sph::{SphConfig, SphFluidSystem, SphParticle};

#[cfg(test)]
mod tests {
    use super::*;
    use ab_ecs::MeshId;
    use ab_math::{Quat, Vec3};

    #[test]
    fn spatial_hash_finds_nearby_particles() {
        let mut grid = SpatialHashGrid::new(0.5);
        grid.insert(0, Vec3::new(0.0, 0.0, 0.0));
        grid.insert(1, Vec3::new(0.4, 0.1, 0.0));
        grid.insert(2, Vec3::new(5.0, 5.0, 5.0));

        let mut neighbors = Vec::new();
        grid.query_into(Vec3::new(0.1, 0.0, 0.0), &mut neighbors);
        assert!(neighbors.contains(&0));
        assert!(neighbors.contains(&1));
        assert!(!neighbors.contains(&2));
    }

    #[test]
    fn capsule_pushes_particles_out_along_its_axis_and_caps() {
        let capsule = Collider::Capsule {
            a: Vec3::ZERO,
            b: Vec3::Y,
            radius: 0.2,
            restitution: 0.0,
            friction: 0.0,
        };
        // Side of the shaft, beyond the cap, and clear of the shape.
        for (start, expected) in [
            (Vec3::new(0.1, 0.5, 0.0), Some(Vec3::new(0.25, 0.5, 0.0))),
            (Vec3::new(0.0, 1.1, 0.0), Some(Vec3::new(0.0, 1.25, 0.0))),
            (Vec3::new(0.3, 0.5, 0.0), None),
        ] {
            let mut pos = start;
            let mut vel = Vec3::new(-1.0, -1.0, 0.0);
            let hit = collider::resolve_collider(&mut pos, &mut vel, 0.05, &capsule);
            assert_eq!(hit, expected.is_some());
            assert!((pos - expected.unwrap_or(start)).length() < 1e-5);
        }
    }

    #[test]
    fn level1_ballistic_gravity_and_floor_bounce() {
        let mut sys = BallisticSystem::new(64);
        sys.colliders.push(Collider::floor(0.0, 0.8, 0.1));
        sys.spawn_particle(BallisticParticle {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            age: 0.0,
            lifetime: 5.0,
            start_size: 0.2,
            end_size: 0.2,
            start_color: [1.0; 4],
            end_color: [1.0; 4],
            roughness: 0.3,
            metallic: 0.1,
            mesh: MeshId::SPHERE,
        });

        let mut bounced = false;
        for _ in 0..90 {
            sys.step(1.0 / 60.0);
            let p = &sys.particles[0];
            assert!(p.position.y >= 0.099, "particle fell through floor: {}", p.position.y);
            if p.velocity.y > 0.5 {
                bounced = true;
            }
        }
        assert!(bounced, "ballistic particle should bounce off the floor");
    }

    #[test]
    fn level1_solid_box_collision() {
        let mut sys = BallisticSystem::new(16);
        sys.gravity = Vec3::ZERO;
        sys.air_drag = 0.0;
        sys.colliders
            .push(Collider::solid_box(Vec3::ZERO, Vec3::ONE, 0.9, 0.0));
        sys.spawn_particle(BallisticParticle {
            position: Vec3::new(0.0, 2.0, 0.0),
            velocity: Vec3::new(0.0, -5.0, 0.0),
            rotation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            age: 0.0,
            lifetime: 5.0,
            start_size: 0.2,
            end_size: 0.2,
            start_color: [1.0; 4],
            end_color: [1.0; 4],
            roughness: 0.3,
            metallic: 0.1,
            mesh: MeshId::SPHERE,
        });

        for _ in 0..30 {
            sys.step(1.0 / 60.0);
        }
        assert!(sys.particles[0].velocity.y > 0.0, "particle should rebound off AABB");
    }

    #[test]
    fn level2_particle_to_particle_collision_separates_spheres() {
        let mut pbd = PbdSystem::new(0.6);
        pbd.gravity = Vec3::ZERO;
        pbd.add_particle(PbdParticle::new(Vec3::new(-0.08, 0.0, 0.0), 0.2, 1.0, [1.0; 4]));
        pbd.add_particle(PbdParticle::new(Vec3::new(0.08, 0.0, 0.0), 0.2, 1.0, [1.0; 4]));

        pbd.step(1.0 / 60.0);
        let dist = (pbd.particles[1].position - pbd.particles[0].position).length();
        assert!(
            dist >= 0.38,
            "overlapping spheres should separate to ~0.40, got {dist}"
        );
    }

    #[test]
    fn level2_xpbd_rope_preserves_length_and_pin() {
        let mut pbd = PbdSystem::new(0.5);
        pbd.enable_particle_collisions = false;
        let rope = pbd.spawn_rope(
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::new(2.0, 4.0, 0.0),
            4,
            0.1,
            0.0,
            true,
            [1.0; 4],
        );

        for _ in 0..60 {
            pbd.step(1.0 / 60.0);
        }

        // First particle remains pinned
        assert!((pbd.particles[rope[0]].position - Vec3::new(0.0, 4.0, 0.0)).length() < 1e-5);
        // Segment length stays close to 0.5
        let seg_len = (pbd.particles[rope[1]].position - pbd.particles[rope[0]].position).length();
        assert!((seg_len - 0.5).abs() < 0.05, "rope stretched excessively: {seg_len}");
        // Tail drooped under gravity
        assert!(pbd.particles[*rope.last().unwrap()].position.y < 3.5);
    }

    #[test]
    fn level2_soft_body_cube_remains_stable_on_floor() {
        let mut pbd = PbdSystem::new(0.5);
        pbd.colliders.push(Collider::floor(0.0, 0.4, 0.2));
        pbd.spawn_soft_body_cube(Vec3::new(0.0, 2.0, 0.0), 3, 0.35, 0.14, 0.0005, [0.3, 0.9, 0.5, 1.0]);

        for _ in 0..90 {
            pbd.step(1.0 / 60.0);
        }
        for p in &pbd.particles {
            assert!(p.position.is_finite(), "soft-body produced NaN");
            assert!(p.position.y >= 0.12, "soft-body penetrated floor: {}", p.position.y);
        }
    }

    #[test]
    fn level3_sph_fluid_dam_break_stable_and_contained() {
        let min = Vec3::new(-2.0, 0.0, -1.5);
        let max = Vec3::new(2.0, 4.0, 1.5);
        let mut sph = SphFluidSystem::new(SphConfig::default(), min, max);
        sph.spawn_fluid_block(Vec3::new(-1.6, 0.4, -0.8), 4, 4, 4, 0.32);

        for _ in 0..90 {
            sph.step(1.0 / 60.0);
        }

        let mut max_density = 0.0_f32;
        let mut spread_x = f32::NEG_INFINITY;
        for p in &sph.particles {
            assert!(p.position.is_finite() && p.velocity.is_finite(), "SPH diverged");
            assert!(p.position.x >= min.x && p.position.x <= max.x);
            assert!(p.position.y >= min.y && p.position.y <= max.y);
            assert!(p.position.z >= min.z && p.position.z <= max.z);
            max_density = max_density.max(p.density);
            spread_x = spread_x.max(p.position.x);
        }
        assert!(max_density > 1.0, "SPH density should be positive: {max_density}");
        assert!(spread_x > -0.3, "SPH dam-break should flow outward along +X, got {spread_x}");
    }
}
