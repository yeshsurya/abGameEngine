//! One gravity for everything: falling, weighing, orbits, floating and bending on other worlds.

use ab_math::gravity::world_gravity::{EARTH, JUPITER, MARS, MOON};
use ab_math::{DQuat, DVec3, Gravity, Planet, Vec3, Zone};
use ab_physics::material::MILD_STEEL;
use ab_physics::metal::Hold;
use ab_physics::{MetalFrame, PhysicsWorld, RigidBody, Sea, Shape, Water};

fn cube(half: f64, at: DVec3) -> RigidBody {
    RigidBody::new(Shape::Cuboid { half: DVec3::splat(half) }, MILD_STEEL, at, DQuat::IDENTITY)
}

fn ball(radius: f64, at: DVec3) -> RigidBody {
    RigidBody::new(Shape::Sphere { radius }, MILD_STEEL, at, DQuat::IDENTITY)
}

fn run(world: &mut PhysicsWorld, seconds: f64) {
    for _ in 0..(seconds * 60.0).round() as usize {
        world.step(1.0 / 60.0);
    }
}

#[test]
fn falls_take_as_long_as_they_should() {
    for g in [EARTH, MOON, MARS, JUPITER] {
        let mut world = PhysicsWorld::default();
        world.set_gravity(Gravity::down(g));
        world.add_body(ball(0.1, DVec3::Y * 5.1));
        let mut time = 0.0;
        while world.rigid.bodies[0].position.y > 0.11 {
            world.step(1.0 / 480.0);
            time += 1.0 / 480.0;
        }
        let want = (2.0 * 5.0 / g).sqrt();
        assert!((time / want - 1.0).abs() < 0.01, "{g}: {time} {want}");
    }
}

#[test]
fn a_scale_shows_weight() {
    for g in [EARTH, MOON] {
        let mut world = PhysicsWorld::default();
        world.set_gravity(Gravity::down(g));
        let scale = world.add_body(cube(0.5, DVec3::Y * 0.5).fixed());
        let mut weight = 0.0;
        let mut ids = Vec::new();
        for i in 0..3 {
            let id = world.add_body(cube(0.1, DVec3::Y * (1.1 + 0.2 * f64::from(i))));
            weight += world.rigid.weight(id);
            ids.push(id);
        }
        assert!((world.rigid.weight(ids[0]) - MILD_STEEL.density * 0.008 * g).abs() < 1.0);
        world.step(1.0 / 60.0);
        run(&mut world, 3.0);
        assert!(world.rigid.bodies[ids[0]].is_asleep());
        let load = world.rigid.load_on(scale);
        assert!((load / weight - 1.0).abs() < 0.02, "{load} {weight}");
        // The lowest cube carries the other two and holds itself up as well.
        let load = world.rigid.load_on(ids[0]);
        assert!((load / weight - 2.0 / 3.0).abs() < 0.02, "{load} {weight}");
        let felt = world.rigid.felt_weight(ids[2]);
        assert!((felt / weight - 1.0 / 3.0).abs() < 0.02, "{felt}");
    }
    // Falling things feel nothing.
    let mut world = PhysicsWorld::default();
    let id = world.add_body(cube(0.1, DVec3::Y * 50.0));
    run(&mut world, 0.5);
    assert_eq!(world.rigid.felt_weight(id), 0.0);
}

#[test]
fn sleepers_notice_new_gravity_and_zones_differ() {
    let mut world = PhysicsWorld::default();
    let id = world.add_body(cube(0.2, DVec3::Y * 0.2));
    run(&mut world, 2.0);
    assert!(world.rigid.bodies[id].is_asleep());
    world.set_gravity(DVec3::Y * 1.0);
    run(&mut world, 1.0);
    let height = world.rigid.bodies[id].position.y;
    assert!((height - 0.7).abs() < 0.02, "{height}");

    let still = Zone::Ball { center: DVec3::new(5.0, 5.0, 0.0), radius: 1.0, pull: DVec3::ZERO };
    world.set_gravity(Gravity::EARTH.with_zone(still));
    let inside = world.add_body(ball(0.1, DVec3::new(5.0, 5.0, 0.0)));
    let outside = world.add_body(ball(0.1, DVec3::new(8.0, 5.0, 0.0)));
    run(&mut world, 2.0);
    assert!((world.rigid.bodies[inside].position.y - 5.0).abs() < 1e-9);
    assert!(world.rigid.bodies[outside].position.y < 0.2);
}

#[test]
fn a_small_moon_goes_around() {
    let planet = Planet { center: DVec3::ZERO, radius: 5.0, surface: 6.0 };
    let mut world = PhysicsWorld::default();
    world.rigid.floor = false;
    world.set_gravity(Gravity::NONE.with_planet(planet));
    let mut moon = ball(0.2, DVec3::X * 10.0);
    let speed = planet.orbit_speed(10.0);
    moon.velocity = DVec3::Z * speed;
    world.add_body(moon);
    // Something dropped lands on the planet's own ground, and stays on its far side.
    world.add_body(ball(5.0, DVec3::ZERO).fixed());
    let stone = world.add_body(cube(0.2, DVec3::Y * -7.0));
    let round = std::f64::consts::TAU * 10.0 / speed;
    let (mut near, mut far) = (f64::MAX, 0.0_f64);
    for _ in 0..(round * 3.0 * 60.0).round() as usize {
        world.step(1.0 / 60.0);
        let r = world.rigid.bodies[0].position.length();
        (near, far) = (near.min(r), far.max(r));
    }
    assert!(near > 9.9 && far < 10.1, "{near} {far}");
    let back = world.rigid.bodies[0].position.distance(DVec3::X * 10.0);
    assert!(back < 0.5, "{back}");
    let stone = world.rigid.bodies[stone].position;
    assert!((stone.length() - 5.2).abs() < 0.02 && stone.y < -5.0, "{stone}");
}

#[test]
fn masses_pull_each_other() {
    let mut world = PhysicsWorld::default();
    world.rigid.floor = false;
    world.set_gravity(Gravity::NONE);
    world.rigid.attraction = 1e-3;
    let a = world.add_body(ball(0.2, DVec3::X * -2.0));
    let b = world.add_body(ball(0.1, DVec3::X * 2.0));
    let [ma, mb] = [a, b].map(|i| world.rigid.bodies[i].mass);
    run(&mut world, 1.0);
    let [va, vb] = [a, b].map(|i| world.rigid.bodies[i].velocity);
    assert!((va * ma + vb * mb).length() < 1e-9 * vb.length() * mb);
    let want = 1e-3 * ma / 16.0;
    assert!((-vb.x / want - 1.0).abs() < 0.03, "{} {want}", vb.x);
}

#[test]
fn ships_float_as_deep_on_any_world_but_waves_change() {
    let depth = |g: f64| {
        let mut world = PhysicsWorld::with_sea(Sea::calm(0.0));
        world.set_gravity(Gravity::down(g));
        let id = world.add_body(cube(0.5, DVec3::ZERO).with_density(600.0));
        run(&mut world, 30.0);
        world.rigid.bodies[id].position.y
    };
    let (earth, moon) = (depth(EARTH), depth(MOON));
    assert!((earth - moon).abs() < 0.03, "{earth} {moon}");
    let height = |g| Sea::with_gravity(g, 0.0, 10.0, [1.0, 0.0], 64, 3).significant_height();
    assert!((height(MARS) / height(EARTH) - EARTH / MARS).abs() < 0.01);
}

#[test]
fn metal_and_tanks_follow_the_scene() {
    let sag = |g: f64| {
        let mut world = PhysicsWorld::default();
        world.set_gravity(Gravity::down(g));
        let mut frame = MetalFrame::new(MILD_STEEL);
        let nodes = frame.add_sheet(DVec3::Y * 3.0, (DVec3::X * 1.0, DVec3::Z * 0.2), (8, 2), 0.004);
        for n in &nodes {
            if frame.nodes[*n].position.x < 1e-6 {
                frame.nodes[*n].hold = Hold { position: true, rotation: true };
            }
        }
        world.add_frame(frame);
        run(&mut world, 4.0);
        3.0 - world.frames[0].nodes.iter().map(|n| n.position.y).fold(f64::MAX, f64::min)
    };
    let share = sag(MOON) / sag(EARTH);
    assert!((share - MOON / EARTH).abs() < 0.03, "{share}");

    let mut world = PhysicsWorld::default();
    world.add_water(Water::tank(Vec3::ZERO, Vec3::ONE, 0.25));
    world.set_gravity(Gravity::MARS);
    assert_eq!(world.waters[0].gravity, Vec3::NEG_Y * MARS as f32);
}
