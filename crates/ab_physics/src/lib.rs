//! `ab_physics` — rigid bodies and metal that bends, dents, breaks, heats and melts.
//!
//! - [`material`]: measured properties of real metals.
//! - [`rigid`]: boxes, spheres, capsules and convex hulls that collide, stack, slide and roll.
//! - [`metal`]: bars, tubes, frames and sheets that flex, stay bent and break.
//! - [`MetalWorld`]: all of it together, with contact between the two.
//!
//! Units are meters, kilograms, seconds, newtons and kelvin. `+Y` is up.
//!
//! This is a real-time model for games. It reproduces textbook beam results (see the tests), but
//! it is no substitute for engineering analysis.

pub mod material;
pub mod metal;
pub mod rigid;
pub mod world;

pub use material::{Metal, ROOM_TEMPERATURE};
pub use metal::{MetalFrame, Section};
pub use rigid::{ConvexHull, RigidBody, RigidWorld, Shape};
pub use world::MetalWorld;
