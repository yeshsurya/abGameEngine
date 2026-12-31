//! What moving air does to bodies: drag, lift, tumbling, the curve of a spinning ball, and the
//! lift of a balloon.
//!
//! Boxes and hulls are worked out face by face: air presses on the faces it meets and sucks at
//! those it leaves, and on a flat thing it presses hardest near the leading edge. That alone makes
//! sheets glide, flip and flutter while balls and stones fall straight.
//!
//! Sources:
//! - Drag coefficients: 1.05 for a cube, 1.17 for a square plate, 0.47 for a ball (Hoerner's
//!   collection); the ball's falls at high speed (0.07 to 0.5, NASA).
//! - Lift of a spinning ball: 1.5 S below a spin number S of 0.1, then 0.09 + 0.6 S (Sawicki,
//!   Hubbard & Stronge).
//!
//! Estimates: how fast turning sheets keep turning, how pressure and its center change with angle, chosen to follow the general shape of
//! measurements on square plates; round bodies made of many faces; and the air that light things
//! drag along.

use ab_math::DVec3;

use crate::rigid::{RigidBody, Shape};
use crate::wind::Wind;

/// Air at 15 degrees Celsius: density, kg/m^3, and how easily momentum spreads in it, m^2/s.
pub const DENSITY: f64 = 1.225;
pub const VISCOSITY: f64 = 1.5e-5;

/// Pressure on a face square to the wind and suction on the far side, of the wind's own pressure.
const PRESS: f64 = 0.73;
const SUCK: f64 = 0.32;
/// Extra suction behind thin things.
const SUCK_THIN: f64 = 0.12;

/// Flat piece of a body's surface, in body axes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Panel {
    center: DVec3,
    normal: DVec3,
    area: f64,
}

/// A flat face with the half lengths of its sides, for the shift of pressure to its leading edge.
#[derive(Clone, Copy, Debug)]
struct Side {
    normal: DVec3,
    area: f64,
    halves: [DVec3; 2],
}

/// The surface of a body as the air sees it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Skin {
    panels: Vec<Panel>,
    sides: Vec<Side>,
    /// 1 for sharp edges, less for round bodies made of many faces.
    sharp: f64,
    /// 0 for a cube, 1 for a sheet.
    thin: f64,
}

/// Growth of pressure with the sine of the angle to the wind: steep at first, then even.
pub fn by_angle(sine: f64) -> f64 {
    let x = 1.9 * sine;
    x / (1.0 + x.powi(4)).powf(0.25)
}

/// Drag coefficient of a ball by its Reynolds number.
pub fn ball_drag(reynolds: f64) -> f64 {
    let r = reynolds.max(1e-3);
    let slow = 24.0 / r * (1.0 + 0.15 * r.min(1000.0).powf(0.687));
    // Flow around the ball turns turbulent and closes sooner behind it.
    let fast = ((r - 1.5e5) / 2.5e5).clamp(0.0, 1.0);
    let fast = fast * fast * (3.0 - 2.0 * fast);
    if r < 1000.0 { slow } else { 0.47 - 0.27 * fast }
}

impl Skin {
    pub(crate) fn new(shape: &Shape) -> Self {
        match shape {
            Shape::Sphere { .. } | Shape::Capsule { .. } => Self { sharp: 1.0, ..Self::default() },
            Shape::Cuboid { half } => {
                let axes = [DVec3::X * half.x, DVec3::Y * half.y, DVec3::Z * half.z];
                let mut out = Self { sharp: 1.0, ..Self::default() };
                for a in 0..3 {
                    let (u, v) = (axes[(a + 1) % 3], axes[(a + 2) % 3]);
                    let area = 4.0 * u.length() * v.length();
                    for sign in [1.0, -1.0] {
                        let normal = axes[a].normalize() * sign;
                        out.sides.push(Side { normal, area, halves: [u, v] });
                        // Four pieces, so that turning meets resistance.
                        for (x, y) in [(0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)] {
                            out.panels.push(Panel { center: axes[a] * sign + u * x + v * y, normal, area: area / 4.0 });
                        }
                    }
                }
                let (short, long) = (half.min_element(), half.max_element());
                out.thin = (1.0 - 4.0 * short / long).clamp(0.0, 1.0);
                out
            }
            Shape::Hull(hull) => {
                let panels: Vec<Panel> = hull
                    .faces
                    .iter()
                    .map(|face| {
                        let at = |i: usize| hull.points[face[i]];
                        let (mut area, mut center) = (DVec3::ZERO, DVec3::ZERO);
                        for i in 1..face.len() - 1 {
                            let part = (at(i) - at(0)).cross(at(i + 1) - at(0)) * 0.5;
                            area += part;
                            center += (at(0) + at(i) + at(i + 1)) / 3.0 * part.length();
                        }
                        let size = area.length();
                        Panel { center: center / size, normal: area / size, area: size }
                    })
                    .collect();
                // Air follows a round body part of the way around its back.
                let sharp = if panels.len() > 10 { 0.75 } else { 1.0 };
                Self { panels, sides: Vec::new(), sharp, thin: 0.0 }
            }
        }
    }
}

/// Force and twist of the air on a body, N and N m, without its own weight. `wind` is the air
/// around it and `surface` the height of water there, below which there is no wind.
pub fn push_of_air(body: &RigidBody, wind: DVec3, surface: f64) -> (DVec3, DVec3) {
    let (mut force, mut twist) = (DVec3::ZERO, DVec3::ZERO);
    let slip = wind - body.velocity;
    let speed = slip.length();
    let pressure = |v: f64| 0.5 * DENSITY * v * v;
    match &body.shape {
        Shape::Sphere { radius } => {
            if body.position.y < surface || speed < 1e-6 {
                return (force, twist);
            }
            let area = std::f64::consts::PI * radius * radius;
            force += slip * (0.5 * DENSITY * speed * area * ball_drag(2.0 * radius * speed / VISCOSITY));
            // A spinning ball throws air to one side and is pushed to the other.
            let around = body.spin.cross(-slip);
            let turn = around.length();
            if turn > 1e-9 {
                let s = radius * turn / (speed * speed);
                let lift = if s < 0.1 { 1.5 * s } else { (0.09 + 0.6 * s).min(1.0) };
                force += around / turn * (pressure(speed) * area * lift);
            }
            twist -= body.spin * (0.01 * DENSITY * radius.powi(4) * (speed + body.spin.length() * radius));
        }
        Shape::Capsule { half_length, radius } => {
            let along = body.rotation * DVec3::Y;
            for i in -1..=1 {
                let arm = along * (f64::from(i) * half_length * 2.0 / 3.0);
                if body.position.y + arm.y < surface {
                    continue;
                }
                let v = wind - body.velocity_at(body.position + arm);
                let across = v - along * v.dot(along);
                // 0.8: a rod about ten times as long as wide.
                let f = across * (0.5 * DENSITY * across.length() * 0.8 * 2.0 * radius * (2.0 * half_length + 2.0 * radius) / 3.0);
                force += f;
                twist += arm.cross(f);
            }
            let ahead = slip.dot(along);
            force += along * (0.5 * DENSITY * ahead * ahead.abs() * 0.4 * std::f64::consts::PI * radius * radius);
        }
        _ => {
            let skin = body.skin();
            for p in &skin.panels {
                let arm = body.rotation * p.center;
                if body.position.y + arm.y < surface {
                    continue;
                }
                // A sheet's own turning is dealt with below.
                let turning = body.spin.cross(arm) * (1.0 - skin.thin);
                let v = slip - turning;
                let size = v.length();
                if size < 1e-6 {
                    continue;
                }
                let normal = body.rotation * p.normal;
                let sine = v.dot(normal) / size;
                let share = if sine < 0.0 { PRESS } else { SUCK + SUCK_THIN * skin.thin };
                let mut f = normal * (pressure(size) * p.area * share * skin.sharp * by_angle(sine.abs()) * sine.signum());
                // Air rubs along the face.
                f += (v - normal * v.dot(normal)) * (0.5 * DENSITY * size * 0.005 * p.area);
                force += f;
                twist += arm.cross(f);
            }
            // On a slanted face the pressure gathers toward the edge that meets the wind.
            if speed > 1e-6 && body.position.y > surface {
                for s in &skin.sides {
                    let normal = body.rotation * s.normal;
                    let sine = slip.dot(normal) / speed;
                    let share = if sine < 0.0 { PRESS } else { SUCK + SUCK_THIN * skin.thin };
                    let f = normal * (pressure(speed) * s.area * share * by_angle(sine.abs()) * sine.signum());
                    let flat = (slip - normal * slip.dot(normal)).normalize_or_zero();
                    let half: f64 = s.halves.iter().map(|h| (body.rotation * *h).dot(flat).abs()).sum();
                    let shift = flat * (-0.5 * (1.0 - sine.abs().min(1.0).asin() / std::f64::consts::FRAC_PI_2) * half);
                    twist += shift.cross(f);
                    // A turning sheet drags air around with it, which lifts it like a spinning
                    // ball (Andersen, Pesavento & Wang 2005). Each side has half of the effect.
                    let turning = body.spin - normal * body.spin.dot(normal);
                    let edge = turning.normalize_or_zero().cross(normal);
                    let width: f64 = 2.0 * s.halves.iter().map(|h| (body.rotation * *h).dot(edge).abs()).sum::<f64>();
                    force += turning.cross(-slip) * (0.25 * DENSITY * s.area * width * skin.thin);
                    // Its wake lags behind, which keeps it turning at up to about one turn's edge
                    // speed for the speed of the air, and slows it beyond that.
                    let ratio = turning.length() * width / (speed + 0.2);
                    let keep = (0.25 * ratio * (1.0 - ratio)).max(-2.0);
                    twist += turning.normalize_or_zero() * (pressure(speed + 0.2) * s.area * width * keep * skin.thin);
                }
            }
        }
    }
    (force, twist)
}

/// Blows on one body for `h` seconds.
pub(crate) fn blow(body: &mut RigidBody, wind: DVec3, surface: f64, gravity: DVec3, h: f64) {
    if body.is_fixed() {
        return;
    }
    let (force, twist) = push_of_air(body, wind, surface);
    if body.is_asleep() {
        // Friction holds things that lie still until the wind is strong enough.
        if force.length() < 0.25 * body.mass * gravity.length() {
            return;
        }
        body.wake();
    }
    let slip = (wind - body.velocity).length();
    let size = body.reach();
    // Light things carry some air along, a sheet about a ball of its own width; this also keeps
    // them from being thrown back and forth within one step.
    let still = body.position.y > surface;
    let along = body.skin().sides.iter().map(|s| s.area).fold(0.0, f64::max);
    let carried = if still { DENSITY * (0.5 * body.volume() + 0.3 * along.powf(1.5) * body.skin().thin) } else { 0.0 };
    let slow = body.mass / (body.mass + carried);
    // Drag may stop a body relative to the air within a step, but not throw it back.
    let grip = 2.0 * force.length() / slip.max(0.05);
    let slow_force = slow / (1.0 + grip * slow * h / body.mass);
    let turned = body.response(DVec3::ZERO, twist * h).1;
    let spin_grip = 2.0 * grip * size * size * h;
    let ease = 1.0 / (1.0 + body.response(DVec3::ZERO, body.spin.normalize_or(DVec3::X) * spin_grip).1.length());
    let float = gravity * (-DENSITY * body.volume() * h);
    let weight = gravity * (body.mass * h);
    let (v, _) = body.response((force * h) * slow_force + (float + weight) * slow - weight, DVec3::ZERO);
    body.velocity += v;
    body.spin += turned * slow * ease;
}

/// Height far below everything, for scenes without water.
pub(crate) const DRY: f64 = f64::NEG_INFINITY;

/// Where the wind meets each body, looked up now and then and kept in between.
#[derive(Clone, Debug, Default)]
pub(crate) struct Gusts {
    pub at: Vec<DVec3>,
}

impl Gusts {
    pub fn look(&mut self, wind: &Wind, bodies: &[RigidBody]) {
        self.at.clear();
        self.at.extend(bodies.iter().map(|b| if b.is_fixed() { DVec3::ZERO } else { wind.at(b.position) }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::{roughness, PhysicsWorld};
    use ab_math::DQuat;

    fn body(shape: Shape, density: f64) -> RigidBody {
        RigidBody::new(shape, MILD_STEEL, DVec3::Y * 1000.0, DQuat::IDENTITY).with_density(density)
    }

    /// Drag coefficient of a body in a 10 m/s wind along `way`.
    fn drag(shape: Shape, way: DVec3, front: f64) -> f64 {
        let (f, _) = push_of_air(&body(shape, 100.0), way * 10.0, DRY);
        f.dot(way) / (0.5 * DENSITY * 100.0 * front)
    }

    #[test]
    fn drag_matches_the_tables() {
        let cube = drag(Shape::Cuboid { half: DVec3::splat(0.5) }, DVec3::X, 1.0);
        assert!((cube - 1.05).abs() < 0.04, "{cube}");
        let plate = drag(Shape::Cuboid { half: DVec3::new(0.005, 0.5, 0.5) }, DVec3::X, 1.0);
        assert!((plate - 1.17).abs() < 0.04, "{plate}");
        let ball = drag(Shape::Sphere { radius: 0.05 }, DVec3::X, std::f64::consts::PI * 0.0025);
        assert!((ball - 0.47).abs() < 0.01, "{ball}");
        // Edge on, a plate hardly feels the wind.
        assert!(drag(Shape::Cuboid { half: DVec3::new(0.005, 0.5, 0.5) }, DVec3::Y, 1.0) < 0.05);
        // Slanted, it is lifted.
        let mut wing = body(Shape::Cuboid { half: DVec3::new(0.5, 0.005, 0.5) }, 100.0);
        wing.rotation = DQuat::from_rotation_z(-0.35);
        let (f, _) = push_of_air(&wing, DVec3::X * 10.0, DRY);
        assert!(f.y > 2.0 * f.x && f.x > 0.0, "{f}");
    }

    #[test]
    fn balls_fall_as_fast_as_measured() {
        // Width, mass and measured top speed: table tennis, tennis, football and basketball. Small
        // rough balls such as golf balls are left out; they fall faster than smooth ones.
        for (width, mass, measured) in [(0.04, 0.0025, 10.0), (0.065, 0.055, 22.0), (0.21, 0.45, 30.0), (0.24, 0.65, 31.0)] {
            let radius = width / 2.0;
            let shape = Shape::Sphere { radius };
            let volume = 4.0 / 3.0 * std::f64::consts::PI * f64::powi(radius, 3);
            let mut world = PhysicsWorld::with_wind(Wind::calm());
            world.rigid.floor = false;
            world.add_body(body(shape, mass / volume));
            for _ in 0..1200 {
                world.step(1.0 / 60.0);
            }
            let speed = -world.rigid.bodies[0].velocity.y;
            assert!((speed / measured - 1.0).abs() < 0.2, "{speed} vs {measured}");
        }
    }

    #[test]
    fn sheets_tumble_and_drift_while_balls_drop() {
        let mut world = PhysicsWorld::with_wind(Wind::calm());
        let mut card = body(Shape::Cuboid { half: DVec3::new(0.15, 0.002, 0.1) }, 700.0);
        card.rotation = DQuat::from_rotation_z(0.3);
        world.add_body(card);
        let mut ball = body(Shape::Sphere { radius: 0.05 }, 7850.0);
        ball.position.x = 50.0;
        world.add_body(ball);
        let (mut flips, mut before, mut drift) = (0, 1.0, 0.0_f64);
        for _ in 0..240 {
            world.step(1.0 / 60.0);
            let card = &world.rigid.bodies[0];
            let up = (card.rotation * DVec3::Y).y;
            flips += usize::from(up * before < 0.0);
            before = up;
            drift = drift.max(card.position.x.hypot(card.position.z));
            assert!(card.velocity.length() < 25.0 && card.spin.length() < 120.0, "{} {}", card.velocity, card.spin);
        }
        let [card, ball] = &world.rigid.bodies[..] else { panic!() };
        assert!(ball.velocity.y < -33.0 && card.velocity.y > -9.0, "{} {}", ball.velocity, card.velocity);
        assert!(flips > 0 || drift > 1.0, "{flips} {drift}");
        assert!((ball.position.x - 50.0).abs() < 1e-6);
    }

    #[test]
    fn spin_curves_a_ball() {
        let mut ball = body(Shape::Sphere { radius: 0.0366 }, 700.0);
        ball.velocity = DVec3::X * 40.0;
        // Backspin lifts.
        ball.spin = DVec3::Z * 200.0;
        let (f, _) = push_of_air(&ball, DVec3::ZERO, DRY);
        let area = std::f64::consts::PI * 0.0366 * 0.0366;
        let lift = f.y / (0.5 * DENSITY * 1600.0 * area);
        assert!((lift - (0.09 + 0.6 * 0.183)).abs() < 0.01 && f.x < 0.0, "{lift}");
    }

    #[test]
    fn storms_move_what_a_breeze_does_not() {
        for (speed, moves) in [(5.0, false), (35.0, true)] {
            let mut wind = Wind::new(speed, [1.0, 0.0], roughness::GRASS, 2);
            wind.gustiness = 0.0;
            let mut world = PhysicsWorld::with_wind(wind);
            // An empty box of 4 kg.
            let half = DVec3::splat(0.25);
            world.add_body(RigidBody::new(Shape::Cuboid { half }, MILD_STEEL, half, DQuat::IDENTITY).with_density(32.0));
            for _ in 0..240 {
                world.step(1.0 / 60.0);
            }
            let x = world.rigid.bodies[0].position.x - 0.25;
            assert_eq!(x > 1.0, moves, "{speed}: {x}");
            assert!(moves || x.abs() < 0.01, "{speed}: {x}");
        }
    }

    #[test]
    fn a_balloon_rises_and_drifts() {
        let mut wind = Wind::new(4.0, [0.0, 1.0], roughness::GRASS, 2);
        wind.gustiness = 0.0;
        let mut world = PhysicsWorld::with_wind(wind);
        // Helium and rubber: 0.6 kg per cubic meter.
        let mut b = body(Shape::Sphere { radius: 0.15 }, 0.6);
        b.position = DVec3::Y * 2.0;
        world.add_body(b);
        for _ in 0..300 {
            world.step(1.0 / 60.0);
        }
        let b = &world.rigid.bodies[0];
        // Lift against drag: v^2 = 8/3 r g (air - balloon) / (air Cd).
        let want = (8.0 / 3.0 * 0.15 * 9.81 * (DENSITY - 0.6) / (DENSITY * 0.47)).sqrt();
        assert!((b.velocity.y / want - 1.0).abs() < 0.1, "{} vs {want}", b.velocity);
        assert!(b.velocity.z > 3.5 && b.position.z > 10.0);
    }
}
