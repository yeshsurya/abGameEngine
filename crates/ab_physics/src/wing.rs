//! Wings: thin surfaces that lift far more than they drag, for gliders, aircraft and birds.
//!
//! Lift grows with the angle to the air as thin-airfoil theory says, corrected for the span
//! (Prandtl), until the flow tears off; from there on the wing acts as a flat plate. Drag is that of
//! the profile plus the share that lift costs.

use ab_math::DVec3;

use crate::material::ALUMINUM;
use crate::rigid::{RigidBody, Shape};
use crate::PhysicsWorld;

/// Air at the ground, kg/m^3.
const DENSITY: f64 = 1.225;
/// How close real wings come to the ideal spread of lift (estimate).
const SPREAD: f64 = 0.92;

/// One surface, fixed to a body. All directions are in the body's own axes.
#[derive(Clone, Copy, Debug)]
pub struct Wing {
    /// Number of the body it belongs to.
    pub body: usize,
    /// Where its lift acts.
    pub place: DVec3,
    /// Along the chord toward the front edge, and out of the upper side; unit vectors.
    pub ahead: DVec3,
    pub up: DVec3,
    /// m^2.
    pub area: f64,
    /// Span squared over area, of the whole wing if this is one half.
    pub slenderness: f64,
    /// Drag coefficient without lift: 0.01 for smooth wings. Add that of the fuselage here.
    pub profile_drag: f64,
    /// Angle, rad, added by a control: rudder, elevator, ailerons.
    pub control: f64,
    /// Lift coefficient at which the flow tears off.
    pub most_lift: f64,
}

impl Wing {
    pub fn new(body: usize, place: DVec3, ahead: DVec3, up: DVec3, area: f64, slenderness: f64) -> Self {
        Self { body, place, ahead, up, area, slenderness, profile_drag: 0.01, control: 0.0, most_lift: 1.4 }
    }

    /// Lift and drag coefficients at an angle to the air, rad.
    pub fn coefficients(&self, angle: f64) -> (f64, f64) {
        let slope = std::f64::consts::TAU * self.slenderness / (self.slenderness + 2.0);
        let smooth = slope * angle.sin();
        let plate = (1.1 * (2.0 * angle).sin(), 2.0 * angle.sin().powi(2));
        // The flow tears off over a few degrees.
        let torn = ((smooth.abs() - self.most_lift) / 0.35).clamp(0.0, 1.0);
        let costs = smooth * smooth / (std::f64::consts::PI * SPREAD * self.slenderness);
        (smooth + (plate.0 - smooth) * torn, self.profile_drag + costs + (plate.1 - costs).max(0.0) * torn)
    }

    /// Force of the air, N, and its twist about the body's center, for a wind at the wing.
    pub fn force(&self, body: &RigidBody, wind: DVec3) -> (DVec3, DVec3) {
        let arm = body.rotation * self.place;
        let slip = wind - body.velocity_at(body.position + arm);
        let (ahead, up) = (body.rotation * self.ahead, body.rotation * self.up);
        // Air along the span does nothing.
        let span = ahead.cross(up);
        let slip = slip - span * slip.dot(span);
        let speed = slip.length();
        if speed < 0.05 {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        let flow = slip / speed;
        let angle = flow.dot(up).atan2(-flow.dot(ahead)) + self.control;
        let (lift, drag) = self.coefficients(angle);
        let push = 0.5 * DENSITY * speed * speed * self.area;
        let force = (flow.cross(span) * lift + flow * drag) * push;
        (force, arm.cross(force))
    }
}

/// Parts of a [`sailplane`] in the order of its wings.
pub const LEFT: usize = 0;
pub const RIGHT: usize = 1;
pub const TAIL: usize = 2;
pub const FIN: usize = 3;

/// Adds a two-seat training glider of 470 kg with 17 m of span (the size of an ASK 21), nose along
/// its own `+X`. Returns its body and the number of its first wing; add [`TAIL`] and so on to that.
/// The tail's `control` sets the speed: -0.13 is slow, -0.05 fast.
pub fn sailplane(world: &mut PhysicsWorld, at: DVec3, velocity: DVec3, turn: ab_math::DQuat) -> (usize, usize) {
    let half = DVec3::new(3.9, 0.4, 0.32);
    let mut body = RigidBody::new(Shape::Cuboid { half }, ALUMINUM, at, turn).with_density(470.0 / (8.0 * half.x * half.y * half.z));
    // Of the whole glider, wings included (estimates).
    body = body.with_inertia(DVec3::new(2200.0, 3100.0, 1000.0));
    body.velocity = velocity;
    let id = world.add_body(body);
    let first = world.wings.len();
    // Wings bent up a little keep it level.
    let (sin, cos) = 0.055_f64.sin_cos();
    for side in [-1.0, 1.0] {
        let mut wing = Wing::new(id, DVec3::new(0.05, 0.3, 4.0 * side), DVec3::X, DVec3::new(0.0, cos, -side * sin), 8.98, 16.0);
        // Fuselage and joints included.
        wing.profile_drag = 0.0125;
        world.wings.push(wing);
    }
    let mut tail = Wing::new(id, DVec3::new(-4.6, 0.9, 0.0), DVec3::X, DVec3::Y, 1.9, 5.0);
    tail.control = -0.10;
    world.wings.push(tail);
    world.wings.push(Wing::new(id, DVec3::new(-4.6, 0.4, 0.0), DVec3::X, DVec3::Z, 1.4, 2.0));
    (id, first)
}

/// Moves the ailerons of a [`sailplane`] to hold a bank, rad, positive to the right. A glider left
/// alone slowly winds itself into a spiral, as real ones do.
pub fn hold_bank(world: &mut PhysicsWorld, (id, first): (usize, usize), bank: f64) {
    let b = &world.rigid.bodies[id];
    let now = (-(b.rotation * DVec3::Z).y).atan2((b.rotation * DVec3::Y).y);
    let rate = b.spin.dot(b.rotation * DVec3::X);
    let move_by = (0.35 * (bank - now) - 0.3 * rate).clamp(-0.12, 0.12);
    world.wings[first + LEFT].control = move_by;
    world.wings[first + RIGHT].control = -move_by;
}

/// Moves the elevator of a [`sailplane`] to hold a speed, m/s, and to calm the slow rise and fall that
/// a glider falls into by itself.
pub fn hold_speed(world: &mut PhysicsWorld, (id, first): (usize, usize), speed: f64) {
    let b = &world.rigid.bodies[id];
    let wind = world.wind.as_ref().map_or(DVec3::ZERO, |w| w.at(b.position));
    let now = (b.velocity - wind).length();
    let ahead = b.rotation * DVec3::X;
    let rate = b.spin.dot(ahead.cross(b.rotation * DVec3::Y));
    // At 25 m/s the tail sits at -0.095; lift and so the angle fall with the square of the speed.
    // Turns need more lift.
    let level = (b.rotation * DVec3::Y).y.clamp(0.5, 1.0);
    let usual = -0.095 * (25.0 / speed).powi(2) / level;
    world.wings[first + TAIL].control = (usual - 0.02 * (now - speed) + 0.25 * ahead.y + 0.25 * rate).clamp(-0.22, 0.06);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sky::AirMap;
    use crate::{Aloft, Wind};
    use ab_math::Vec3;
    use ab_math::DQuat;

    #[test]
    fn long_wings_lift_more_and_all_stall() {
        let wing = |slenderness| Wing::new(0, DVec3::ZERO, DVec3::X, DVec3::Y, 1.0, slenderness);
        let (long, _) = wing(20.0).coefficients(0.1);
        let (short, _) = wing(4.0).coefficients(0.1);
        // 2 pi / (1 + 2 / slenderness) per radian.
        assert!((long - 0.57).abs() < 0.01 && (short - 0.418).abs() < 0.01, "{long} {short}");
        let (peak, _) = wing(16.0).coefficients(0.25);
        let (torn, drag) = wing(16.0).coefficients(0.45);
        assert!(peak > 1.2 && torn < peak && drag > 0.3, "{peak} {torn} {drag}");
        // Straight across the wind it is a plate.
        assert!((wing(16.0).coefficients(std::f64::consts::FRAC_PI_2).1 - 2.0).abs() < 0.05);
    }

    #[test]
    fn a_pilot_holds_speed_and_bank() {
        let mut world = PhysicsWorld::with_wind(Wind::calm());
        world.rigid.floor = false;
        let glider = sailplane(&mut world, DVec3::Y * 1000.0, DVec3::X * 32.0, DQuat::IDENTITY);
        let mut turned = 0.0;
        for i in 0..60 * 60 {
            hold_bank(&mut world, glider, 0.45);
            hold_speed(&mut world, glider, 24.0);
            world.step(1.0 / 60.0);
            if i >= 60 * 30 {
                let b = &world.rigid.bodies[0];
                assert!((b.velocity.length() - 24.0).abs() < 3.0, "{} at {i}", b.velocity.length());
                turned += b.spin.y / 60.0;
            }
        }
        // Turning to the right (clockwise from above) at g tan(bank) / speed.
        let want = 9.81 * 0.45_f64.tan() / 24.0;
        assert!((-turned / 30.0 / want - 1.0).abs() < 0.2, "{} {want}", turned / 30.0);
        let sunk = 1000.0 - world.rigid.bodies[0].position.y;
        assert!(sunk < 100.0, "{sunk}");
    }

    #[test]
    fn a_glider_glides_as_far_as_a_real_one() {
        // ASK 21: 17 m span, 17.95 m^2, at 470 kg. Published: 34 to 1 at 90 km/h, sinking 0.65 m/s
        // at its slowest.
        let fly = |lift: f32, trim: f64| {
            let mut wind = Wind::calm();
            wind.aloft = Some(Aloft::still(AirMap::even(Vec3::Y * lift)));
            let mut world = PhysicsWorld::with_wind(wind);
            world.rigid.floor = false;
            let glider = sailplane(&mut world, DVec3::Y * 1000.0, DVec3::X * 24.0, DQuat::IDENTITY);
            world.wings[2].control = trim;
            // Height that its speed could be turned into counts too, so slow waves of the path do
            // not matter.
            let state = |w: &PhysicsWorld| {
                let b = &w.rigid.bodies[0];
                b.position + DVec3::Y * b.velocity.length_squared() / (2.0 * 9.81)
            };
            let mut from = DVec3::ZERO;
            for i in 0..60 * 110 {
                if i == 60 * 50 {
                    from = state(&world);
                }
                hold_bank(&mut world, glider, 0.0);
                world.step(1.0 / 60.0);
            }
            let gone = state(&world) - from;
            (gone.x / 60.0, -gone.y / 60.0)
        };
        let mut best = (0.0, 0.0);
        let mut least = f64::MAX;
        for i in 0..8 {
            let (speed, sink) = fly(0.0, -0.18 + 0.02 * f64::from(i));
            println!("{speed:.1} m/s sinks {sink:.2} ratio {:.1}", speed / sink);
            if speed / sink > best.0 {
                best = (speed / sink, speed);
            }
            least = least.min(sink);
        }
        assert!((28.0..40.0).contains(&best.0) && (20.0..32.0).contains(&best.1), "{best:?}");
        assert!((0.5..0.9).contains(&least), "{least}");
        // Rising air of 2 m/s carries it up.
        assert!(fly(2.0, -0.12).1 < -1.0);
    }
}
