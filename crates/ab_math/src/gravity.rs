//! One gravity for a whole scene: which way things fall and how hard, anywhere in it.
//!
//! Surface values are those of NASA's planetary fact sheet.

use crate::DVec3;

/// Pull at the surface of worlds, m/s^2, and the strength between masses.
pub mod world_gravity {
    pub const MERCURY: f64 = 3.7;
    pub const VENUS: f64 = 8.9;
    /// Standard value used by the whole engine; NASA's table rounds it to 9.8.
    pub const EARTH: f64 = 9.81;
    pub const MOON: f64 = 1.6;
    pub const MARS: f64 = 3.7;
    pub const JUPITER: f64 = 23.1;
    pub const SATURN: f64 = 9.0;
    pub const URANUS: f64 = 8.7;
    pub const NEPTUNE: f64 = 11.0;
    pub const PLUTO: f64 = 0.7;
    /// Newton's constant, m^3/(kg s^2).
    pub const NEWTON: f64 = 6.674e-11;
}

/// Region with a gravity of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Zone {
    /// Upright box with half its size.
    Block { center: DVec3, half: DVec3, pull: DVec3 },
    Ball { center: DVec3, radius: f64, pull: DVec3 },
}

impl Zone {
    fn pull_at(&self, p: DVec3) -> Option<DVec3> {
        match *self {
            Self::Block { center, half, pull } => ((p - center).abs().cmple(half).all()).then_some(pull),
            Self::Ball { center, radius, pull } => (p.distance(center) <= radius).then_some(pull),
        }
    }
}

/// Round world that pulls toward its center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planet {
    pub center: DVec3,
    /// m.
    pub radius: f64,
    /// Pull at the surface, m/s^2.
    pub surface: f64,
}

impl Planet {
    /// Weakens with the square of the distance outside, and evenly toward the center inside.
    pub fn pull_at(&self, p: DVec3) -> DVec3 {
        let arm = self.center - p;
        let r = arm.length();
        if r < self.radius {
            arm * (self.surface / self.radius)
        } else {
            arm * (self.surface * self.radius * self.radius / (r * r * r))
        }
    }

    /// Speed of a round orbit at a distance from the center, m/s.
    pub fn orbit_speed(&self, distance: f64) -> f64 {
        (self.surface * self.radius * self.radius / distance).sqrt()
    }
}

/// How things fall. A zone replaces everything else inside it, the last one winning; elsewhere the
/// even pull and all planets add up.
#[derive(Clone, Debug, PartialEq)]
pub struct Gravity {
    pub even: DVec3,
    pub planets: Vec<Planet>,
    pub zones: Vec<Zone>,
}

impl Default for Gravity {
    fn default() -> Self {
        Self::EARTH
    }
}

impl From<DVec3> for Gravity {
    fn from(even: DVec3) -> Self {
        Self { even, ..Self::NONE }
    }
}

impl Gravity {
    pub const NONE: Self = Self { even: DVec3::ZERO, planets: Vec::new(), zones: Vec::new() };
    pub const EARTH: Self = Self::down(world_gravity::EARTH);
    pub const MOON: Self = Self::down(world_gravity::MOON);
    pub const MARS: Self = Self::down(world_gravity::MARS);
    pub const JUPITER: Self = Self::down(world_gravity::JUPITER);

    /// The same pull toward `-Y` everywhere, m/s^2.
    pub const fn down(strength: f64) -> Self {
        Self { even: DVec3::new(0.0, -strength, 0.0), planets: Vec::new(), zones: Vec::new() }
    }

    pub fn with_planet(mut self, planet: Planet) -> Self {
        self.planets.push(planet);
        self
    }

    pub fn with_zone(mut self, zone: Zone) -> Self {
        self.zones.push(zone);
        self
    }

    /// Acceleration of a falling thing at a point, m/s^2.
    pub fn at(&self, p: DVec3) -> DVec3 {
        if let Some(pull) = self.zones.iter().rev().find_map(|z| z.pull_at(p)) {
            return pull;
        }
        self.planets.iter().fold(self.even, |sum, planet| sum + planet.pull_at(p))
    }

    /// Whether the pull is the same everywhere.
    pub fn is_even(&self) -> bool {
        self.planets.is_empty() && self.zones.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planets_and_zones() {
        let world = Planet { center: DVec3::ZERO, radius: 10.0, surface: 4.0 };
        let g = Gravity::NONE.with_planet(world);
        assert!((g.at(DVec3::X * 10.0) + DVec3::X * 4.0).length() < 1e-12);
        assert!((g.at(DVec3::Y * 20.0).y + 1.0).abs() < 1e-12);
        assert!((g.at(DVec3::Z * 5.0).z + 2.0).abs() < 1e-12);
        // A round orbit needs v^2 / r = pull.
        let v = world.orbit_speed(20.0);
        assert!((v * v / 20.0 - 1.0).abs() < 1e-12);

        let up = Zone::Block { center: DVec3::ZERO, half: DVec3::ONE, pull: DVec3::Y };
        let g = Gravity::EARTH.with_zone(up);
        assert_eq!(g.at(DVec3::splat(0.9)), DVec3::Y);
        assert_eq!(g.at(DVec3::splat(1.1)), Gravity::EARTH.even);
    }
}
