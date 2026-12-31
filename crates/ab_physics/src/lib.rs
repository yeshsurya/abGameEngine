//! `ab_physics` — rigid bodies and metal that bends, dents, breaks, heats and melts.
//!
//! - [`material`]: measured properties of real metals.
//! - [`rigid`]: boxes, spheres, capsules and convex hulls that collide, stack, slide and roll.
//! - [`metal`]: bars, tubes, frames and sheets that flex, stay bent and break.
//! - [`water`]: tanks and pools of real water that splash, slosh and push things around.
//! - [`sea`]: open sea with wind waves that things float on.
//! - [`sky`]: air that rises, cools and makes clouds and rain.
//! - [`wind`]: one wind for all, with gusts; [`tunnel`]: how it goes around walls.
//! - [`air`]: what it does to bodies.
//! - [`PhysicsWorld`]: all of it together.
//!
//! Units are meters, kilograms, seconds, newtons and kelvin. `+Y` is up.
//!
//! This is a real-time model for games. It reproduces textbook beam results (see the tests), but
//! it is no substitute for engineering analysis.

pub mod air;
pub mod material;
pub mod metal;
pub mod rigid;
pub mod sea;
pub mod sky;
pub mod tunnel;
pub mod water;
pub mod wind;
pub mod world;

pub use material::{Metal, ROOM_TEMPERATURE};
pub use metal::{MetalFrame, Section};
pub use rigid::{ConvexHull, RigidBody, RigidWorld, Shape};
pub use sea::Sea;
pub use sky::{Sky, SkyReport, SkySetup, Sounding};
pub use tunnel::AirFlow;
pub use water::Water;
pub use wind::{roughness, Wind};
pub use world::{MetalWorld, PhysicsWorld};
