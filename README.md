# abGameEngine

A lightweight, cross-platform **3D code-first game engine** written in Rust (`wgpu` + `winit`), built to compile a single game codebase to:

- **Windows Desktop** (native DX12/Vulkan for fast iteration)
- **Web** (WebAssembly + WebGL2/WebGPU)
- **Android** (NDK `.so` + `GameActivity` Gradle project for Android Studio)

## Workspace Layout

- `crates/ab_math` — 3D transforms, cameras, rays, AABBs (`glam`)
- `crates/ab_ecs` — Lightweight entities, scene graph, and transform hierarchy
- `crates/ab_input` — Unified keyboard, mouse, touch drag, and virtual pad input
- `crates/ab_assets` — Unified `AssetSource`, PNG/JPEG texture decoding, and glTF 2.0 (`.glb`) loader with tangent generation, skinning weights, skeletons, animations, and morph targets
- `crates/ab_animation` — 64-bone GPU skinning palette, animation clips & SLERP pose blending, analytic Two-Bone IK, physiological look-at, FACS facial blendshape rig with procedural blinking/breathing/saccades, a 52-joint anatomical `Humanoid` (published segment lengths, masses and joint limits) with a grounded `WalkCycle`, body composition, muscles and an active ragdoll (below), and facial proportion tools (`ProportionStandard`, `LandmarkWarp`) that measure a face against measured averages, the golden ratio or neoclassical canons and reshape any mesh to match
  - `BodyComposition` — BMI and WHO class, body fat, lean and skeletal muscle mass from height, weight, age and sex; `Humanoid::with_composition` puts the fat where people store it
  - `Musculature` — 104 Hill-type muscle units with elastic tendons on real attachment paths (hips, knees, ankles, lower trunk, elbows): force depends on activation, fiber length and speed, and two-joint muscles couple the joints they cross
  - `Ragdoll` — 17 rigid bodies with human masses and joint limits, ground friction and self-contact. `Drive::Balance` stands on muscle power until pushed too hard, `Drive::HeldHips` follows any animation with muscles, `Drive::Limp` collapses
- `crates/ab_particles` — Multi-level 3D particle physics:
  - **Level 1 (`BallisticSystem`)**: Gravity, drag, wind/attractor/vortex fields, emitters, lifetime curves, and Plane/AABB/Sphere collisions with bounce & friction
  - **Level 2 (`PbdSystem`)**: 3D Spatial Hash particle-to-particle collisions (granular ball pits) + XPBD constraints (ropes, cloth, squishy 3D soft-bodies); `blow` lets cloth, ropes and hair catch the wind
  - **Level 3 (`SphFluidSystem`)**: Real-time 3D SPH fluid simulation (Poly6 density, Spiky pressure gradient, Viscosity Laplacian)
- `Gravity` (in `ab_math`) — one gravity for a scene: presets for real worlds, planets that pull toward their center, and zones with a pull of their own. `PhysicsWorld::set_gravity` passes it to bodies, metal, tanks and the sea; particles, cloth and ragdolls take it through `gravity_field` and `gravity`. `RigidWorld::weight`, `load_on` and `felt_weight` read weights in newtons. `Sky` stays on Earth, and walking does not adapt to other worlds
- `crates/ab_physics` — Rigid bodies, deformable metal, water, wind and weather:
  - `RigidWorld` — boxes, spheres, capsules and convex hulls with real densities that stack, slide, roll and bounce
  - `MetalFrame` — bars, tubes, I-beams, welded frames and sheets that flex, stay bent past the yield strength, harden, tear or shatter, conduct heat, expand, soften, glow and melt
  - `material` — measured data for mild steel, 4340 alloy steel, 2024 aluminum, copper and gray cast iron (Johnson-Cook strength and fracture)
  - `Water` — incompressible water in tanks (APIC particles on a grid): it splashes, sloshes and keeps its volume, and its pressure is solved together with rigid bodies, so they float, sink, tip and get swept away by their real weight
  - `Sea` — open sea with waves set by wind speed (Pierson-Moskowitz spectrum) and floating bodies; bodies leave no wake
  - `Sky` — a box of moving air in which clouds form by themselves: anelastic flow with an exact pressure solve, condensation and its heat, Kessler rain with evaporation and downdrafts, ground heating and wind. `Sounding` holds real skies: trade-wind cumulus (BOMEX) and thunderstorm air (Weisman & Klemp). What falls through freezing air is snow; damp air that cools at night makes fog; land beside water makes a sea breeze. `steer`, `lift` and `turning` bring in the weather outside. No hail, tornadoes or mountains
  - `Wind` — one wind for a whole scene: slower near rough ground, with gusts of all sizes. `PhysicsWorld::wind` gives bodies drag, lift, tumbling, the curve of spinning balls and the lift of balloons, and bends metal bars and sheets; without it they move as in a vacuum. It can follow the wind of a `Sky`, and `Sea::change_wind` lets waves follow it
  - `AirFlow` — a box of simulated air inside a `Wind` that goes around fixed bodies: shelter behind walls, faster in gaps, swirling wakes. Moving bodies do not disturb it
  - `Region` — a weather map of the middle latitudes on which highs, lows and jet streams form by themselves (Phillips' two-layer model). `Region::sounding` gives a `Sky` the air of any place on it. Fronts are broad bands, not sharp lines
  - `sun` — where the sun stands by latitude, day and hour, and how much the ground warms or cools the air
  - `Lightning` — flashes as often as the height of a storm's cloud allows, with branches, flicker and late thunder (times and loudness; no sound is played)
  - `Wing` — lift, drag and stall for gliders and aircraft; `wing::sailplane` is a ready-made training glider. `Wind::follow_sky` lets things ride the rising air of a `Sky`
  - `PhysicsWorld` (also `MetalWorld`) — all of it together. Metal frames do not feel water yet
- `crates/ab_plants` — Plants that live:
  - `leaf` — photosynthesis: Rubisco or light sets the pace, pores trade water for carbon, layers of sun and shade through the day
  - `life` — what a tree does with its sugar (breathing, leaves, roots, flowers, wood, store), rest of buds, bloom, frost and hunger
  - `Tree` — grows year by year as its buds compete for light (after Palubicki et al.); oak, birch and spruce take their shapes without any outline being given, lean toward light, and remember dry years in their rings
  - `Sway` — a grown tree as up to 60 limbs of real wood that swing together; limbs break where stress passes the strength of the wood. Trees are not uprooted
  - `Meadow` — grass that bends as thin beams, so gusts run over it as waves; what rolls over it leaves a trail
  - `season` — light, warmth, rain and soil water make grass grow, dry out and recover, and trees leaf out, turn and shed
- `crates/ab_render` — `wgpu` 3D renderer with instanced lit pipeline + **Human PBR Pipeline** (Cook-Torrance GGX, 4-bone GPU skinning, 2048x2048 PCF soft shadows, Pre-Integrated Skin SSS LUT, procedural pore micro-normals, parallax wet-cornea eye shader, strand hair with Marschner R/TT/TRT fiber scattering and volumetric self-shadowing, 4x MSAA with alpha-to-coverage, studio IBL, and ACES tone mapping)
  - `sky` — `Atmosphere` (sky and sun color from air and haze scattering, and matching lights), volumetric clouds with self-shadowing, rain shafts and cloud shadows on meshes, and an endless ground. Clouds are always behind meshes
- `crates/ab_platform` — Cross-platform app lifecycle and fixed-timestep game loop
- `crates/ab_engine` — Public SDK facade (`use ab_engine::prelude::*;`)
  - `metal_mesh` and `shape_mesh` draw metal frames and rigid shapes; `HumanMaterial::metal` makes them glow by temperature
  - `LiveSky` runs a `Sky` on its own thread, faster than life, and feeds it to the renderer; `cloud_volume` packs one by hand
  - `weather` — reads forecasts of Open-Meteo into the air over a place (`Forecast`), asks for them if the feature `live-weather` is on and the game calls `LiveWeather::ask`, and draws rain, snow and lightning. Weather data by [Open-Meteo.com](https://open-meteo.com), CC BY 4.0; their free service is for non-commercial use only
  - `plants` — meshes of trees and `Lawn`, which draws a meadow in three levels of detail around the eye
  - `water_mesh` and `sea_mesh` draw water surfaces with `HumanMaterial::water` (Fresnel reflection, tint by depth, foam); submit them last
  - `Character::from_gltf` turns a rigged `.glb` of any joint count into a playable skeleton, clips and render parts; `skeleton_debug_mesh` draws the bones and `muscle_mesh` the muscles, colored by activation and bulging as they shorten
- `crates/ab_cli` — Developer CLI (`ab doctor`, `ab new`, `ab run desktop`, `ab dev web`, `ab build android`)
- `games/hello_3d` — Playable 3D starter demo
- `games/particle_lab` — Interactive 3D sandbox demonstrating all 3 particle physics levels (`1`: Ballistic, `2`: XPBD/Granular/Soft-Body/Cloth, `3`: SPH Water)
- `games/human_showcase` — Interactive 3D digital human bust demonstrating Skin SSS, multi-layer eyes, 15,000-strand hair driven by XPBD chains, strand brows and lashes, GPU skinning, FACS facial expressions, and 3 studio lighting rigs
- `games/human_body` — Full-body mannequin on the anatomical skeleton: walking, joint range-of-motion sweeps, three builds, bone and muscle views, muscle-driven and limp physics, and a viewer for your own rigged `.glb`
- `games/metal_lab` — Five metal scenes: bars hit by rollers, a dented sheet, a pyramid of blocks, a forge with torch and press, and a crash frame hitting a wall
- `games/water_lab` — Four water scenes: a dam breaking onto crates, a pool of floating and sinking things, a hose filling a tank, and a boat at sea under simulated clouds
- `games/cloud_lab` — Four skies that make their own clouds: fair-weather cumulus, a thunderstorm, an overcast layer, and one cloud from start to end
- `games/wind_lab` — Four windy scenes: things falling side by side, flags with a rope and a metal sign, a street that blocks and funnels the wind, and a boat below a storm that makes its own wind and waves
- `games/gravity_lab` — Four scenes: one throw in five gravities, a scale that reads newtons, a small planet with moons, and masses that pull each other together
- `games/weather_lab` — Five scenes: a summer day with a glider in rising air, a weather map, one place on that map with its rain and snow, a forecast for a real place, and a thunderstorm
- `games/plant_lab` — Five scenes: a meadow with a rolling ball, a tree from seedling to full size, a wood through the year, a storm that breaks limbs, and an orchard that blooms, leafs and grows on the sugar it makes
- `templates/web` — Responsive WebAssembly HTML/CSS shell
- `templates/android` — Android Studio Gradle template

## Quickstart

```powershell
# Check installed toolchains (Rust, WebAssembly, Android SDK/NDK)
cargo run -p ab_cli -- doctor

# Run the 3D starter demo natively on Windows
cargo run -p ab_cli -- run --game hello_3d

# Run the 3-level 3D Particle Physics Lab (press 1/2/3 or Tab to switch levels, Space to burst/splash)
cargo run -p ab_cli -- run --game particle_lab --release

# Run the Photorealistic Digital Human Showcase (1/2/3 lighting, Space expressions, E skin SSS A/B toggle, P facial proportions, W wind in the hair)
cargo run -p ab_cli -- run --game human_showcase --release

# Run the full-body skeleton demo (Space motion, P physics, E push, B bones/muscles, 1/2/3 build, Tab female/male), or view your own rigged character
cargo run -p ab_cli -- run --game human_body --release
cargo run -p human_body --release -- path/to/character.glb

# Run the metal physics lab (1-5 scene, Space act, Q metal, E torch, R restart)
cargo run -p ab_cli -- run --game metal_lab --release

# Run the water physics lab (1-4 scene, Space act, W/S wind at sea, R restart)
cargo run -p ab_cli -- run --game water_lab --release

# Run the cloud lab (1-4 sky, Space warm bubble, WASD/QE fly, arrows sun and speed, R restart)
cargo run -p ab_cli -- run --game cloud_lab --release

# Run the wind lab (1-4 scene, Space act, arrows wind speed and direction, Q gusts, R restart)
cargo run -p ab_cli -- run --game wind_lab --release

# Run the gravity lab (1-4 scene, Space act, W world on the scale, R restart)
cargo run -p ab_cli -- run --game gravity_lab --release

# Run the weather lab (1-5 scene, Up/Down time, W winter, P place, Enter get its forecast, Space act, R restart)
cargo run -p ab_cli -- run --game weather_lab --release

# Run the plant lab (1-5 scene, Up/Down wind, W/S time, Space act, Q mow or drought, R restart)
cargo run -p ab_cli -- run --game plant_lab --release

# Render the showcase to a PNG without opening a window (args: file yaw pitch distance lighting)
cargo run --release -p human_showcase --example capture -- shot.png 0.6 0.1 1.2 golden

# Build WebAssembly bundle (requires wasm-pack or wasm-bindgen-cli)
cargo run -p ab_cli -- build web --game hello_3d

# Build Android native libraries + APK (requires Android NDK & cargo-ndk)
cargo run -p ab_cli -- build android --game hello_3d
```

## Data sources

Measurements come from published studies, named at the top of each source file (`humanoid.rs`, `composition.rs`, `muscle.rs`, `ragdoll.rs`, `proportions.rs`, `material.rs`); values without one are marked as estimates there.

Muscle parameters and attachment paths in `crates/ab_animation/src/muscle_data.rs` are adapted from two [OpenSim](https://github.com/opensim-org/opensim-models) models, *Gait2392* (Delp, Loan, Hoy, Zajac, Topp, Rosen, Thelen, Anderson, Seth) and *Arm26* (Reinbolt, Seth, Habib, Hamner, after Holzbaur, Murray & Delp), both licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Keep this credit when you ship a game that uses them.
- Water at 20 °C (998.2 kg/m³) and sea waves: Pierson & Moskowitz (1964) spectrum for a fully developed sea
- Water solver: Jiang et al. (2015) affine particle-in-cell; Batty, Bertails & Bridson (2007) for coupling with solids. Tests compare it with Martin & Moyce's (1952) dam-break measurements (within 13 %), hydrostatic pressure, and the theoretical period of sloshing
- Estimates, not measurements: drag and wave damping of bodies at sea, the color and murkiness of water, and the densities of the demo's objects
- Clouds: rain from Kessler (1969) as coded for DCMIP 2016; saturation from Bolton (1980); cloud base from Lawrence (2005); air scattering from Bruneton & Neyret (2008). Tests compare with the rising bubbles of Bryan & Fritsch (2002), dry and cloudy, and with cloud cover, base and top of the BOMEX comparison (Siebesma et al. 2003)
- Estimates in the sky: the overcast sounding, raindrop and snowflake sizes for drawing, light scattered many times, and detail finer than the grid, which is added only for looks
- Gravity: surface values from NASA's planetary fact sheet. Tests compare falling times, a round orbit and floating depth with the formulas
- Wind: roughness of land after Davenport and Wieringa; gust shares of IEC 61400-1 with von Karman's spectrum; drag coefficients from Hoerner and NASA; lift of spinning balls from Sawicki, Hubbard & Stronge. Tests compare with falling speeds of sports balls (Clanet 2015), the sheltered length behind a cube (Hearst et al. 2016) and the rhythm of swirls behind a square post
- Weather: map after Phillips (1954); snow in the manner of Dudhia (1989); flash rates from Price & Rind (1992, 1993) and Michalon et al. (1999); fog and visibility from Kunkel (1984); glider sized like the ASK 21. Tests compare with the growth rate of theory, usual ranges of pressure, jets and sea breezes, and the glider's published glide
- Plants: bud competition after Palubicki et al. (2009) and Borchert & Honda; photosynthesis after Farquhar et al. (1980), Bernacchi et al. (2001), Medlyn et al. (2002, 2011) and Lin et al. (2015); leaf ageing after Wilson et al. (2001); sugar stores after Furze et al. (2019); cold and warmth for buds after Fu et al. (2012) and a review of apple cultivars (Frontiers in Horticulture 2023); water use of grass after Priestley & Taylor (1972). Tests compare with yields of Irish pastures (Teagasc), sway frequencies of real trees (Moore & Maguire 2004), the swing of a beam, and storms that break trees (Virot et al. 2016)
- Not checked against their papers: Rubisco rates of leaves (Kattge et al. 2009), nitrogen breathing (Sitch et al. 2003) and the frost limits of apple flowers. The store of a model forest falls by over half in spring, more than the quarter measured in large trees
- Estimates in the plants: angles, shoot lengths and shade of the species, drag and weight of leaves, how much knots weaken wood, stiffness of grass, and timing of leaves. Wood values of oak and birch were not checked against the Wood Handbook
- Estimates in the weather: snow's fall speed and growth, melting, heat of the ground, how storms use up the contrast that feeds them, shape and flicker of lightning, the glider's inertia and drag. `weather_sample.json` is made up, not measured
- Estimates in the wind: how pressure on slanted plates and the turning of tumbling sheets depend on angle and spin, and drag of many-sided round bodies
