//! `ab_physics` — rigid bodies and metal that bends, dents, breaks, heats and melts.
//!
//! - [`material`]: measured properties of real metals.
//! - [`wood`]: kinds of wood, and pieces that bend, snap, soak, dry and char.
//! - [`fire`]: flames, embers and sparks on wood.
//! - [`firewind`]: air that fires draw in, fire whirls and flying embers; hills and walls in the wind.
//! - [`smoke`]: soot, tar and steam that rise, bend, mix and dim the light.
//! - [`ground`]: soil that soaks, bears, slides, flows as mud and washes away.
//! - [`dunes`]: wind that moves sand and raises dust; [`grains`]: loose sand, dry, damp and flooded.
//! - [`blast`]: sand that streams low over the ground, pushes and wears what it hits.
//! - [`lava`]: lava that flows, crusts over, glows and sets.
//! - [`rigid`]: boxes, spheres, capsules and convex hulls that collide, stack, slide and roll.
//! - [`metal`]: bars, tubes, frames and sheets that flex, stay bent and break.
//! - [`water`]: tanks and pools of real water that splash, slosh and push things around.
//! - [`sea`]: open sea with wind waves that things float on.
//! - [`sky`]: air that rises, cools and makes clouds and rain.
//! - [`region`]: a weather map whose highs and lows feed the sky; [`sun`]: day and night;
//!   [`lightning`]: flashes and thunder.
//! - [`wing`]: wings that let things glide.
//! - [`wind`]: one wind for all, with gusts; [`tunnel`]: how it goes around walls.
//! - [`air`]: what it does to bodies.
//! - [`PhysicsWorld`]: all of it together.
//!
//! Units are meters, kilograms, seconds, newtons and kelvin. `+Y` is up.
//!
//! This is a real-time model for games. It reproduces textbook beam results (see the tests), but
//! it is no substitute for engineering analysis.

pub mod air;
pub mod blast;
pub mod dunes;
pub mod fire;
pub mod firewind;
pub mod grains;
pub mod ground;
pub mod lava;
pub mod lightning;
pub mod material;
pub mod metal;
pub mod region;
pub mod rigid;
pub mod sea;
pub mod sky;
pub mod smoke;
pub mod sun;
pub mod tunnel;
pub mod water;
pub mod wind;
pub mod wing;
pub mod wood;
pub mod world;

pub use blast::{Blast, Worn};
pub use dunes::{Drift, DustStorm};
pub use fire::Fire;
pub use firewind::{Break, Embers, FireAir, Land, Plume, Whirl};
pub use grains::Grains;
pub use ground::Ground;
pub use lava::Lava;
pub use lightning::Lightning;
pub use material::{Metal, ROOM_TEMPERATURE};
pub use metal::{MetalFrame, Section};
pub use region::{Climate, Outlook, Region};
pub use rigid::{ConvexHull, RigidBody, RigidWorld, Shape};
pub use sea::Sea;
pub use smoke::Smoke;
pub use sky::{AirMap, Sky, SkyReport, SkySetup, Sounding, Surface};
pub use tunnel::AirFlow;
pub use water::Water;
pub use wind::{roughness, Aloft, Wind};
pub use wing::Wing;
pub use wood::{Timber, Wood};
pub use world::{MetalWorld, PhysicsWorld};
