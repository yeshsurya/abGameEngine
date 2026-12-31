//! `ab_plants` — grass and trees that grow, bend, sway and break.
//!
//! - [`tree`]: trees that grow year by year as their buds compete for light, and die back in shade.
//! - [`sway`]: how a grown tree moves in the wind, and where it breaks.
//! - [`grass`]: a meadow whose blades bend in gusts and under things that roll over them.
//! - [`wildfire`]: fire that runs through grass and up into trees.
//! - [`leaf`]: how leaves turn light, air and water into sugar.
//! - [`life`]: what a tree does with its sugar, and when its buds and flowers open.
//! - [`season`]: what sun, warmth, rain and drought do to leaves and growth through the year.
//!
//! Units are meters, kilograms, seconds and newtons. `+Y` is up, `x` east and `z` south.

pub mod grass;
pub mod leaf;
pub mod life;
pub mod season;
pub mod sway;
pub mod tree;
pub mod wildfire;

pub use grass::{Blade, Meadow};
pub use life::{Bloom, Life};
pub use season::{Seasons, Day, Sward, TreeSeason};
pub use sway::{Broken, Sway};
pub use tree::{Species, Tree};
pub use wildfire::{GrassFire, TreeFire};
