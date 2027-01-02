<div align="center">

<img src="docs/assets/hero-banner.jpg" alt="abGameEngine — Physics-First 3D Simulation Engine in Rust" width="100%" />

<br />

# abGameEngine

### **A Physics-First, Cross-Platform 3D Game & World Simulation Engine in Rust**

*One Rust codebase. Real biomechanics, deformable metallurgy, coupled hydrodynamics, living atmospheres, and photosynthesizing forests — compiled natively to Desktop, WebAssembly, and Android.*

<p>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2021-orange?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 2021" /></a>
  <a href="https://wgpu.rs/"><img src="https://img.shields.io/badge/wgpu-24.0-5C4EE5?style=for-the-badge&logo=webgpu&logoColor=white" alt="wgpu 24" /></a>
  <img src="https://img.shields.io/badge/Targets-Windows%20%7C%20WASM%20%7C%20Android-0ea5e9?style=for-the-badge" alt="Cross-Platform Targets" />
  <img src="https://img.shields.io/badge/Labs-16%20Interactive%20Demos-10b981?style=for-the-badge" alt="16 Interactive Demos" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-slate?style=for-the-badge" alt="MIT OR Apache-2.0 License" />
</p>

<p>
  <a href="#simulation-pillars">Simulation Pillars</a> •
  <a href="#interactive-labs">Interactive Labs</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#scientific-grounding--data-sources">Scientific Grounding</a>
</p>

</div>

---

## Why abGameEngine?

Most engines approximate nature with canned animations and disconnected tricks. **abGameEngine** models the world from **first principles** — grounded in published biomechanics, metallurgy, fluid dynamics, atmospheric physics, and plant physiology — packaged into a lightweight, modular, code-first Rust workspace (`wgpu` + `winit`) that deploys a single game codebase to:

| Platform | Graphics Backend | Packaging |
| :--- | :--- | :--- |
| **Windows Desktop** | Native DX12 / Vulkan | Instant native iteration via `ab_cli` |
| **Web** | WebAssembly + WebGL2 / WebGPU | Responsive HTML/CSS shell (`templates/web`) |
| **Android** | NDK `.so` + `GameActivity` | Ready-to-open Android Studio Gradle project (`templates/android`) |

---

<a id="simulation-pillars"></a>

## Simulation Pillars

### 1. Anatomical Digital Humans & Biomechanics

<img src="docs/assets/digital-human.jpg" alt="Photorealistic Digital Human PBR and Anatomical Musculature Cutaway" width="100%" />

Built across `ab_animation` and `ab_render`, digital humans in `abGameEngine` are driven by real anatomy rather than hollow meshes:

- **52-Joint Anatomical `Humanoid`** — Constructed from published anthropometric segment lengths, masses, and physiological joint limits, paired with a grounded `WalkCycle`, analytic Two-Bone IK, and physiological look-at.
- **104 Hill-Type `Musculature` Units** — Elastic muscle-tendon units adapted from OpenSim (*Gait2392* & *Arm26*) spanning hips, knees, ankles, lower trunk, and elbows. Force depends on activation, fiber length, and contraction velocity, with biarticular muscles coupling the joints they cross.
- **Active 17-Body `Ragdoll` & `BodyComposition`** — Realistic mass distribution from height, weight, age, and sex (`BMI` / WHO class). `Drive::Balance` stands on pure muscle power until pushed too hard; `Drive::HeldHips` tracks animations via muscles; `Drive::Limp` collapses naturally.
- **Human PBR Pipeline** — Cook-Torrance GGX, 64-bone GPU skinning palette, layered soft shadows, Pre-Integrated Skin Subsurface Scattering (SSS) LUT, procedural pore micro-normals, parallax wet-cornea eyes, FACS facial blendshapes with procedural blinking/breathing/saccades, facial proportion warping (`ProportionStandard`, `LandmarkWarp`), and **15,000-strand hair** with Marschner `R/TT/TRT` fiber scattering, volumetric self-shadowing, and XPBD wind dynamics.
- **Shadows** — Three layers for the sun, fine before the eye and five times wider than the scene far out; six more around a fire, whose shadows sway with its flames; edges as wide as the light and the distance make them; blades of grass, clouds, and smoke shade the ground; things that touch shade each other from the sky. Browsers and phones get fewer, smaller, and harder ones.

> **Try it:** `cargo run -p ab_cli -- run --game human_showcase --release` or `--game human_body --release`

---

### 2. Deformable Metallurgy & Rigid Body Physics

<img src="docs/assets/metal-physics.jpg" alt="Deformable Steel I-Beam Yielding, Fracturing, and Melting under Thermal Load" width="100%" />

`ab_physics` couples multi-shape rigid dynamics with constitutive material science:

- **Elasto-Plastic `MetalFrame`** — Structural bars, tubes, I-beams, welded frames, and sheets that flex elastically, permanently bend past yield strength, work-harden, and tear or shatter under overload.
- **Thermomechanics & Incandescence** — Real heat conduction, thermal expansion, thermal softening, blackbody glow (`HumanMaterial::metal`), and melting under a forge torch.
- **Measured Alloy Library (`material`)** — Johnson-Cook strength and fracture parameters for **mild steel**, **4340 alloy steel**, **2024 aluminum**, **copper**, and **gray cast iron**.
- **Coupled `RigidWorld`** — Boxes, spheres, capsules, and convex hulls with real material densities that stack, slide, roll, collide, and deform metal frames on impact.
- **`Wood` & `Timber`** — Oak, birch, spruce, pine, balsa, and apple with their strength along and across the grain. Pieces are modeled in layers that soak, dry, swell, weaken, sink, char, and glow; beams bend and snap.
- **`Fire`** — Flames, embers, and sparks on wood: pieces heat each other, a lone log goes out while a stack burns on, wind feeds embers and leans flames, and water puts them out.
- **`Smoke`** — Soot, tar, and steam followed by weight: damp or smouldering wood smokes white and thick, good flames hardly at all. Plumes take in air, cool, bend in wind, level off in layered air, dim the sun on the ground, and cut how far you see.
- **`Ground`** — Sand, loam, silt, and clay that soak up rain at measured speeds, soften, and bear or swallow what stands on them. Wheels leave ruts, puddles fill hollows, streams cut their beds and turn brown, soaked slopes slide, and mud flows or stands by how much soil is in it.
- **Stones & mud** — Boulders dam and part streams; stones sink in thin mud and rest on mud that is stiff enough, by the measured limit.
- **`Grains`** — Loose sand: dry heaps run, damp sandcastles stand, and a tide brings them down.
- **`Drift` & `DustStorm`** — Wind makes sand hop, dunes walk with slip faces at their angle of rest, and rain stops them; dust walls roll in ahead of thunderstorms, dim the sun, blind the view, and are washed out by rain.
- **`Blast` & `Worn`** — Sandstorms: sand streams low over the ground, piles up before and behind things and buries them, pushes loose ones, and cuts a waist into posts of brick or gypsum but hardly into gneiss.
- **`Lava`** — Runs, stiffens as it cools, grows a crust that tears and glows, lights wood, boils water, and turns to rock.

> **Try it:** `cargo run -p ab_cli -- run --game metal_lab --release` or `--game wood_lab --release`

---

### 3. Coupled Hydrodynamics, Open Sea & Multi-Level Particles

<img src="docs/assets/hydrodynamics-water.jpg" alt="Coupled APIC Water Hydrodynamics and Open-Sea Waves with Floating Boat and Crates" width="100%" />

From splashing fluid tanks to storm-driven swells and soft bodies, `ab_physics` and `ab_particles` simulate water and matter across multiple fidelity tiers:

- **Incompressible Tank `Water` (APIC)** — Affine Particle-In-Cell fluid on a grid with pressure solved **jointly** with rigid bodies. Water splashes, sloshes, conserves volume, and realistically buoys, tips, sinks, or sweeps away solids according to their true weight.
- **Wind-Driven Open `Sea`** — Pierson-Moskowitz fully developed ocean wave spectrum driven dynamically by scene wind speed (`Sea::change_wind`), rendered with Fresnel reflections, depth-tinted absorption, and foam (`HumanMaterial::water`).
- **3-Level Particle Physics (`ab_particles`)**:
  - **Level 1 (`BallisticSystem`)** — Gravity, drag, wind/attractor/vortex fields, emitters, lifetime curves, and Plane/AABB/Sphere collisions.
  - **Level 2 (`PbdSystem`)** — 3D Spatial Hash granular collisions + XPBD constraints for wind-catching cloth, ropes, hair, and squishy 3D soft bodies.
  - **Level 3 (`SphFluidSystem`)** — Real-time 3D Smoothed Particle Hydrodynamics (Poly6 density, Spiky pressure gradient, Viscosity Laplacian).

> **Try it:** `cargo run -p ab_cli -- run --game water_lab --release` or `--game particle_lab --release`

---

### 4. Living Atmosphere, Weather, Wind & Unified Gravity

<img src="docs/assets/atmosphere-weather.jpg" alt="Volumetric Cumulonimbus Clouds, Rain Shafts, Lightning, and Thermal Sailplane Gliding" width="100%" />

An interconnected planetary physics layer spanning `ab_physics`, `ab_math`, `ab_render::sky`, and `ab_engine`:

- **Self-Forming `Sky` & Volumetric Clouds** — Anelastic atmospheric flow with an exact pressure solve, condensation latent heat, Kessler rain/snow with evaporative downdrafts, night fog, sea breezes, real meteorological soundings (BOMEX trade-wind cumulus & Weisman-Klemp thunderstorms), Bruneton-Neyret atmospheric scattering, and volumetric self-shadowing clouds with rain shafts and ground cloud shadows.
- **Synoptic `Region`, `Lightning` & Thermal `Wing`** — Phillips two-layer mid-latitude weather map generating highs, lows, and jet streams; branching lightning flashes with delayed thunder timing; and an **ASK 21 sailplane** (`wing::sailplane`) with lift, drag, and stall riding rising thermals.
- **Live Real-World Forecasts (`LiveWeather`)** — Optional `live-weather` feature ingests live atmospheric forecasts from Open-Meteo directly into the simulated sky.
- **Shared `Wind` & `AirFlow`** — Roughness-aware boundary layers, IEC 61400-1 von Karman gusts, aerodynamic drag/lift, Magnus curve on spinning balls, and 3D flow around obstacles (sheltered wakes, Venturi speedups in street canyons).
- **Unified `Gravity`** — Planetary presets, spherical planetoids with orbiting moons, and localized gravity zones reading true weight in newtons across rigid bodies, metal, water, cloth, particles, and ragdolls.

> **Try it:** `cargo run -p ab_cli -- run --game weather_lab --release`, `cloud_lab`, `wind_lab`, or `gravity_lab`

---

### 5. Living Plants, Photosynthesis & Seasonal Ecosystems

<img src="docs/assets/living-plants.jpg" alt="Sunlit Oak and Blossoming Apple Orchard with Wind-Rippling Meadow Grass" width="100%" />

`ab_plants` simulates botany from cellular carbon assimilation up to storm-snapping forest canopies:

- **Photosynthesis (`leaf`) & Sugar Economy (`life`)** — Farquhar-von Caemmerer-Berry Rubisco/light-limited assimilation, stomatal water-carbon trade-offs, sun/shade canopy layers, internal sugar storage, respiration, bud dormancy, spring blooming, frost damage, and starvation.
- **Emergent `Tree` Growth** — Year-by-year branching where buds compete for light (after Palubicki et al.). **Oak**, **birch**, and **spruce** emerge organically with no hand-authored silhouettes, lean toward sunlight, and record dry years in their growth rings.
- **Dynamic `Sway` & Fracture** — Up to 60 coupled wooden limbs flexing together in wind gusts and snapping cleanly where bending stress exceeds wood strength. Leaves, snow, and gravity weigh limbs down.
- **Fire & wind (`FireAir`, `Embers`, `Land`, `Break`)** — Fires draw air in and pull each other closer, wind up fire whirls where the air turns, and throw embers that light new fires beyond roads; fire runs faster uphill and slower behind walls, and wide fronts outrun narrow ones.
- **Wildfire (`GrassFire`, `TreeFire`)** — Fire runs through dry grass at measured speeds and climbs dry crowns, while green ones mostly resist; limbs char and fall.
- **Beam-Bending `Meadow` & `season`** — Grass blades deflect as thin elastic beams so gusts sweep across meadows in visible waves and rolling objects leave pressed trails; light, warmth, rain, and soil moisture drive growth, drought, recovery, autumn color, and leaf fall.

> **Try it:** `cargo run -p ab_cli -- run --game plant_lab --release`

---

### 6. First-Principles Physical & Binaural Spatial Acoustics

`ab_audio` and `ab_engine::sound::PhysicsEar` synthesize all sound live from physical equations and live constitutive parameters — zero canned sample files — across Desktop (`cpal`), WebAssembly (WebAudio), and Android (`AAudio`):

- **Atmospheric Medium & Obstacles (`medium`)** — Thermodynamic speed of sound in moist air, **ISO 9613-1** oxygen/nitrogen vibrational relaxation absorption, **Delany-Bazley** porous ground reflection (rock, wet soil, sand, grass, fresh snow), and **Maekawa** Fresnel knife-edge barrier diffraction behind walls and structures.
- **Spherical-Head Binaural Spatializer (`binaural`)** — **Woodworth-Schlosberg** interaural time difference (ITD), **Brown-Duda** spherical-head diffraction shadow (ILD), retarded wavefront propagation delay (`r / c_eff`), and wind-advected classical Doppler pitch shift.
- **Modal Matter, Fracture & Friction (`matter`)** — **Hertzian** elastic contact duration and half-sine force spectrum exciting **Euler-Bernoulli beam**, **Kirchhoff plate**, and **Lamb spheroid** eigenmodes sensitive to alloy, wood species, moisture, and red-hot thermal softening, plus brittle/fibrous fracture avalanches and stick-slip friction.
- **Hydrodynamic, Aero, Fire & 3D Thunder Acoustics (`fluid`, `nature`)** — **Minnaert / Devin** chirped entrained air bubbles for plunges, streams, rain, and breaking swells; **Strouhal / Curle** `U^6` vortex-shedding wind tones and canopy leaf/grass rustle; **Strahle** combustion plume roar, pyrolysis crackle, and boiling steam hiss; and **Few / Ribner-Roy** retarded N-wave thunder integrated across all 3D lightning segments.

> **Try it:** `cargo run -p ab_cli -- run --game sound_lab --release` (or press `M` to toggle audio in any physics lab)

---

<a id="interactive-labs"></a>

## Interactive Labs

Explore all **16 playable sandboxes** included in the workspace:

| Lab | Showcase Highlights | Key Controls | Launch Command |
| :--- | :--- | :--- | :--- |
| **`sound_lab`** | Modal alloy/wood chimes & thermal pitch drop, Maekawa wall diffraction, binaural Doppler flyby, Minnaert bubbles, 3D retarded thunder | `1`–`5` scene · `Space` act · `E` heat/far bolt · `Q` ground/jet · `Up`/`Down` speed · `M` mute | `cargo run -p ab_cli -- run --game sound_lab --release` |
| **`human_showcase`** | Skin SSS, wet-cornea eyes, 15K-strand XPBD hair, FACS expressions, facial proportions | `1`–`3` lighting · `Space` expressions · `E` SSS A/B · `P` proportions · `W` wind | `cargo run -p ab_cli -- run --game human_showcase --release` |
| **`human_body`** | 52-joint anatomical mannequin, walking, 104 muscles, active ragdoll, custom `.glb` viewer | `Space` motion · `P` physics · `E` push · `B` bones/muscles · `1`–`3` build · `Tab` sex | `cargo run -p ab_cli -- run --game human_body --release` |
| **`metal_lab`** | Roller impacts, dented sheet, pyramid stack, thermal forge & press, crash frame | `1`–`5` scene · `Space` act · `Q` alloy · `E` torch · `R` restart | `cargo run -p ab_cli -- run --game metal_lab --release` |
| **`water_lab`** | Dam break onto crates, floating/sinking pool, hose-filled tank, boat at sea under clouds | `1`–`4` scene · `Space` act · `W`/`S` sea wind · `R` restart | `cargo run -p ab_cli -- run --game water_lab --release` |
| **`cloud_lab`** | Fair-weather cumulus, thunderstorm, overcast layer, full cloud lifecycle | `1`–`4` sky · `Space` warm bubble · `WASD`/`QE` fly · Arrows sun/speed | `cargo run -p ab_cli -- run --game cloud_lab --release` |
| **`weather_lab`** | Thermal glider, synoptic weather map, rain & snow, live forecast, thunderstorm | `1`–`5` scene · `Up`/`Down` time · `W` winter · `P` place · `Enter` forecast | `cargo run -p ab_cli -- run --game weather_lab --release` |
| **`wind_lab`** | Side-by-side drag fall, flags & metal sign, street canyon airflow, storm-driven boat | `1`–`4` scene · `Space` act · Arrows wind · `Q` gusts · `R` restart | `cargo run -p ab_cli -- run --game wind_lab --release` |
| **`gravity_lab`** | One throw in 5 worlds, newton scale, small planet with moons, N-body attraction | `1`–`4` scene · `Space` act · `W` switch world · `R` restart | `cargo run -p ab_cli -- run --game gravity_lab --release` |
| **`plant_lab`** | Rolling-ball meadow, seedling-to-tree growth, 4-season wood, limb-breaking storm, blooming orchard | `1`–`5` scene · `Up`/`Down` wind · `W`/`S` time · `Space` act · `Q` mow/drought | `cargo run -p ab_cli -- run --game plant_lab --release` |
| **`wood_lab`** | Five woods loaded until they break, soaking & sinking pond, campfire, grass fire reaching two trees, snow-laden limbs | `1`–`5` scene · `Space` act · `Q` wet/rain · `E` green sticks · `Up`/`Down` wind · `W`/`S` time · `R` restart | `cargo run -p ab_cli -- run --game wood_lab --release` |
| **`mud_lab`** | Four soils in the rain, wheels & ruts, a hillside that slides onto crates, a stream that digs its bed, heaps of thin & thick mud | `1`–`5` scene · `Space` act · `Q` rain · `W`/`S` clock · `R` restart | `cargo run -p ab_cli -- run --game mud_lab --release` |
| **`earth_lab`** | Stones in thin & thick mud, three sandcastles, walking dunes, a dust storm with rain, lava onto crates & into a pond, a sandstorm with stones, posts, a wall & cartons | `1`–`6` scene · `Space` act · `Q` rain · `Up`/`Down` wind · `W`/`S` clock · `R` restart | `cargo run -p ab_cli -- run --game earth_lab --release` |
| **`fire_lab`** | Grass fire that meets a bare strip, a hill & a wall; a backfire drawn to the main fire; a fire whirl behind a wall | `1`–`3` scene · `Space` act · `E` twist the air · `Q` rain · `Up`/`Down` wind · `R` restart | `cargo run -p ab_cli -- run --game fire_lab --release` |
| **`particle_lab`** | 3-level sandbox: Ballistic emitters, XPBD cloth/soft-body/granular, SPH fluid | `1`–`3` or `Tab` level · `Space` burst/splash | `cargo run -p ab_cli -- run --game particle_lab --release` |
| **`hello_3d`** | Cross-platform 3D starter scene (orbit camera, scene hierarchy, lit meshes) | Drag orbit · Scroll zoom · `WASD` nudge · `Space` spin | `cargo run -p ab_cli -- run --game hello_3d` |

> **Tip — View your own rigged glTF character** or **render headless screenshots** without opening a window:
> ```powershell
> # Inspect any rigged .glb on the anatomical viewer
> cargo run -p human_body --release -- path/to/character.glb
>
> # Headless PNG capture (args: file yaw pitch distance lighting)
> cargo run --release -p human_showcase --example capture -- shot.png 0.6 0.1 1.2 golden
> ```

---

<a id="architecture"></a>

## Architecture

`abGameEngine` is organized as a clean, layered Rust workspace where every domain crate can be used independently or through the unified `ab_engine::prelude::*` facade.

```mermaid
flowchart TB
    subgraph Games["Interactive Labs & User Games"]
        G["hello_3d • human_showcase • human_body • metal_lab • water_lab • weather_lab • plant_lab • ..."]
    end

    subgraph Facade["Public SDK & Tooling"]
        ENG["ab_engine (Unified Facade & LiveSky / Character / Meshes)"]
        CLI["ab_cli (doctor • new • run • build web / android)"]
    end

    subgraph Sim["Simulation & Rendering Crates"]
        ANIM["ab_animation<br/>Skeleton • 104 Muscles • Ragdoll • FACS"]
        PHYS["ab_physics<br/>Rigid • Metal • APIC Water • Sea • Sky • Wind • Weather"]
        PLNT["ab_plants<br/>Photosynthesis • Tree Growth • Sway • Meadow"]
        PART["ab_particles<br/>Ballistic • XPBD • SPH Fluid"]
        AUD["ab_audio<br/>Binaural • Modal • Minnaert • Thunder"]
        REND["ab_render<br/>wgpu PBR • Skin SSS • Marschner Hair • Volumetric Sky"]
    end

    subgraph Core["Foundation Layer"]
        MATH["ab_math (glam + Gravity)"]
        ECS["ab_ecs (Scene Graph)"]
        ASSETS["ab_assets (glTF 2.0 + Textures)"]
        INPUT["ab_input (KB / Mouse / Touch)"]
        PLAT["ab_platform (Desktop / WASM / Android Loop)"]
    end

    Games --> ENG
    CLI -.-> Games
    ENG --> ANIM & PHYS & PLNT & PART & AUD & REND & PLAT
    ANIM & PHYS & PLNT & PART & AUD & REND --> MATH & ECS & ASSETS
    PLAT --> INPUT & AUD & REND
```

<details>
<summary><strong>Workspace Crate Reference (13 Crates)</strong></summary>

| Crate | Responsibility |
| :--- | :--- |
| `crates/ab_math` | 3D transforms, cameras, rays, AABBs (`glam`), and unified scene `Gravity` (planetary presets, planetoids, zones) |
| `crates/ab_ecs` | Lightweight entities, scene graph, materials, and transform hierarchy |
| `crates/ab_input` | Unified keyboard, mouse, touch drag, and virtual pad input |
| `crates/ab_assets` | Unified `AssetSource`, PNG/JPEG decoding, and glTF 2.0 (`.glb`) loader with tangents, skinning weights, skeletons, animations, and morph targets |
| `crates/ab_audio` | First-principles physical & binaural spatial acoustics: ISO 9613-1 air, Delany-Bazley ground, Maekawa diffraction, Woodworth/Brown-Duda binaural ear, Hertz/Euler-Bernoulli modal impacts, Minnaert bubbles, Strouhal/Curle wind, Strahle fire, and 3D retarded thunder |
| `crates/ab_animation` | 64-bone GPU skinning palette, SLERP clip blending, Two-Bone IK, look-at, FACS rig, 52-joint `Humanoid`, `WalkCycle`, `BodyComposition`, 104-unit `Musculature`, 17-body `Ragdoll`, and facial proportion tools |
| `crates/ab_particles` | Multi-level 3D particles: `BallisticSystem`, `PbdSystem` (3D spatial hash granular + XPBD cloth/ropes/soft-bodies), and `SphFluidSystem` |
| `crates/ab_physics` | `RigidWorld`, `MetalFrame`, alloy `material` library, `Wood`/`Timber`, `Fire`, `FireAir`, `Embers`, `Smoke`, `Ground`, `Grains`, `Drift`, `DustStorm`, `Blast`, `Lava`, APIC `Water`, `Sea`, `Sky`, `Wind`, `AirFlow`, `Region`, `sun`, `Lightning`, `Wing`, and unified `PhysicsWorld` |
| `crates/ab_plants` | `leaf` photosynthesis, `life` sugar economy, `Tree` growth, `Sway` limb mechanics, `Meadow` grass beams, `season` phenology, and `wildfire` |
| `crates/ab_render` | `wgpu` 3D renderer: instanced lit pipeline, Human PBR (GGX, SSS LUT, pore normals, wet cornea, Marschner strand hair, 4× MSAA), and volumetric `sky` + clouds |
| `crates/ab_platform` | Cross-platform window/app lifecycle and fixed-timestep game loop |
| `crates/ab_engine` | Public SDK facade (`use ab_engine::prelude::*;`), `Character::from_gltf`, `LiveSky`, `LiveWeather`, `Lawn`, and procedural physics meshes |
| `crates/ab_cli` | Developer CLI (`ab doctor`, `ab new`, `ab run`, `ab dev web`, `ab build web/android`) |

</details>

### Code-First Ergonomics

```rust
use ab_engine::prelude::*;

#[derive(Default)]
struct MyWorld {
    hero: Option<Entity>,
}

impl Game for MyWorld {
    fn init(&mut self, ctx: &mut AppContext) {
        let hero = ctx.scene.spawn_mesh(
            "hero_cube",
            Transform::from_xyz(0.0, 1.0, 0.0),
            MeshId::CUBE,
            Material { color: [0.22, 0.78, 0.96, 1.0], roughness: 0.25, metallic: 0.35 },
        );
        self.hero = Some(hero);
    }

    fn fixed_update(&mut self, _ctx: &mut AppContext, _dt: f32) {
        // Step PhysicsWorld, LiveSky, Tree/Meadow, Ragdoll, or PbdSystem here
    }
}
```

---

<a id="quickstart"></a>

## Quickstart

### 1. Check Your Toolchains

```powershell
# Verify Rust, WebAssembly, and Android SDK/NDK toolchains
cargo run -p ab_cli -- doctor
```

### 2. Run Natively on Desktop

```powershell
# 3D starter demo
cargo run -p ab_cli -- run --game hello_3d

# Any physics / biomechanics / botanical lab (recommended with --release)
cargo run -p ab_cli -- run --game human_showcase --release
cargo run -p ab_cli -- run --game metal_lab --release
cargo run -p ab_cli -- run --game water_lab --release
cargo run -p ab_cli -- run --game weather_lab --release
cargo run -p ab_cli -- run --game plant_lab --release
cargo run -p ab_cli -- run --game wood_lab --release
cargo run -p ab_cli -- run --game mud_lab --release
cargo run -p ab_cli -- run --game earth_lab --release
cargo run -p ab_cli -- run --game fire_lab --release
```

### 3. Build for WebAssembly & Android

```powershell
# WebAssembly bundle (requires wasm-pack or wasm-bindgen-cli)
cargo run -p ab_cli -- build web --game hello_3d

# Android native libraries + APK (requires Android NDK & cargo-ndk)
cargo run -p ab_cli -- build android --game hello_3d
```

---

<a id="scientific-grounding--data-sources"></a>

## Scientific Grounding & Data Sources

Every simulation module is built against published literature and verified with unit/integration benchmarks against analytical solutions and experimental datasets. Where parameters are estimated rather than measured, they are explicitly documented in the source files.

<details>
<summary><strong>Published Models, Validation Benchmarks & Attributions</strong></summary>

- **Human Anatomy, Muscles & Proportions** (`humanoid.rs`, `composition.rs`, `muscle.rs`, `ragdoll.rs`, `proportions.rs`) — Measurements cite published studies at the top of each file. Muscle parameters and attachment paths in `crates/ab_animation/src/muscle_data.rs` are adapted from two [OpenSim](https://github.com/opensim-org/opensim-models) models, *Gait2392* (Delp, Loan, Hoy, Zajac, Topp, Rosen, Thelen, Anderson, Seth) and *Arm26* (Reinbolt, Seth, Habib, Hamner, after Holzbaur, Murray & Delp), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). *Retain this attribution when shipping games using these muscle definitions.*
- **Metallurgy** (`material.rs`) — Measured Johnson-Cook strength and fracture data for mild steel, 4340 alloy steel, 2024 aluminum, copper, and gray cast iron.
- **Wood & Fire** (`wood.rs`, `fire.rs`, `wildfire.rs`) — Strength, shrinkage, air-dry moisture, and conductivity from the *Wood Handbook* (US Forest Service); charring and ignition from Bartlett, Hadden & Bisby (2019) and Eurocode 5; flame height after Heskestad (1983) and lean after Putnam (1965); grass fire after Cheney, Gould & Catchpole (1998). Tested against standard beam loads and deflections, Mikkola's charring rates, and board drying times.
- **Fire & Wind** (`firewind.rs`, `wildfire.rs`) — Inflow after Heskestad; slope after McArthur and CSIRO's Kataburn; width of the front after Cheney & Gould (1995), numbers from memory; embers that light litter after CSIRO's spotfire tests; whirls after the wind and flame-height findings of Kuwana et al. (2008) and Lei et al. (2011, 2012). Each is tested.
- **Smoke** (`smoke.rs`) — Light lost to soot after Mulholland & Croarkin (2000), to tar after Ou & Seader (1978), and what tar absorbs after Radney et al. (2017); soot from NIST TN 2314; smoke of whole fires from Andreae (2019); rise after Briggs (1969, 1984); sight after Jin. Tested against Briggs' rise and levelling height, Heskestad's plume warmth, and Andreae's smoke for each kg of wood.
- **Ground & Mud** (`ground.rs`) — Soaking after Green & Ampt with soil values of Rawls et al. (1983); strength of wet fine soil after Wroth & Wood (1978); bearing after Terzaghi and Meyerhof; mud stiffness after O'Brien & Julien (1988); flow after Bates et al. (2010) and O'Brien et al. (1993); settling after Ferguson & Church (2004). Tested against a textbook soaking example, Manning's formula, and the resting shape and slope of yield-stress mud.
- **Sand, Dust & Lava** (`grains.rs`, `dunes.rs`, `lava.rs`) — Column runout of Lube et al. (2004); hopping sand after Bagnold (1941) and Kok et al. (2012); storm fronts as density currents; dust brightness from Ryder et al. (2013); height of streaming sand after Martin & Kok (2017), wear after Sharp (1964), piles around things after Poppema et al. (2021); stones in mud after Beris et al. (1985); lava stiffness from Kilauea 2018 and Mauna Loa 2022 measurements, crust growth of Hon et al. (1994), speed after Jeffreys (1925). Each is tested.
- **Hydrodynamics & Sea** — Water at 20 °C (`998.2 kg/m³`) and Pierson & Moskowitz (1964) wave spectrum; APIC solver after Jiang et al. (2015) with solid coupling after Batty, Bertails & Bridson (2007). Tests validate against Martin & Moyce (1952) dam-break measurements (within 13%), hydrostatic pressure, and theoretical sloshing periods.
- **Atmosphere & Clouds** — Kessler (1969) microphysics (DCMIP 2016 formulation), Bolton (1980) saturation, Lawrence (2005) cloud base, and Bruneton & Neyret (2008) atmospheric scattering. Tests compare against Bryan & Fritsch (2002) dry/moist rising bubbles and BOMEX cumulus cloud cover/base/top (Siebesma et al. 2003).
- **Weather & Live Forecasts** — Phillips (1954) two-layer baroclinic model, Dudhia (1989) snow, Price & Rind (1992, 1993) and Michalon et al. (1999) lightning flash rates, Kunkel (1984) fog visibility, and ASK 21 glider sizing. Optional live forecasts use [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0; free tier is non-commercial).
- **Wind & Aerodynamics** — Davenport & Wieringa surface roughness, IEC 61400-1 von Karman gust spectra, Hoerner & NASA drag coefficients, and Sawicki, Hubbard & Stronge Magnus lift. Validated against sports ball terminal velocities (Clanet 2015), cube wake shelter length (Hearst et al. 2016), and vortex shedding behind a square post.
- **Gravity** — Surface gravities from NASA's Planetary Fact Sheet; tested against analytical free-fall times, circular orbits, and Archimedes floating depth.
- **Botany & Photosynthesis** — Bud competition after Palubicki et al. (2009) & Borchert & Honda; photosynthesis after Farquhar et al. (1980), Bernacchi et al. (2001), Medlyn et al. (2002, 2011), and Lin et al. (2015); leaf ageing after Wilson et al. (2001); sugar stores after Furze et al. (2019); bud chill/heat after Fu et al. (2012) & *Frontiers in Horticulture* (2023); grass evapotranspiration after Priestley & Taylor (1972). Validated against Irish pasture yields (Teagasc), tree sway frequencies (Moore & Maguire 2004), cantilever beam oscillation, and windthrow breaking thresholds (Virot et al. 2016).
- **Physical & Spatial Acoustics** (`crates/ab_audio`) — Moist-air sound speed after Cramer (1993); atmospheric absorption after ISO 9613-1:1993 / Bass et al. (1995); porous ground reflection after Delany & Bazley (1970); barrier diffraction after Maekawa (1968); spherical-head ITD after Woodworth & Schlosberg (1954) and head-shadow ILD after Brown & Duda (1998) with head radius from Algazi et al. (2001); elastic impact pulses after Hertz (1882), Chaigne & Doutaut (1997), and van den Doel, Kry & Pai (2001); beam/plate/sphere eigenmodes after Euler-Bernoulli, Kirchhoff, and Lamb (1882); bubble acoustics after Minnaert (1933), Devin (1959), and van den Doel (2005); Aeolian vortex tones after Strouhal (1878) and Curle (1955); flame acoustics after Strahle (1971); and 3D tortuous-channel thunder after Few (1969, 1975) and Ribner & Roy (1982). Validated against ISO 9613-1 tables, analytical beam fundamentals, Hertz contact scaling, Minnaert's `3.26 m Hz` relation, Curle's `U^6` law, Woodworth ITD, and speed-of-sound thunder arrival timelines.

</details>

<details>
<summary><strong>Known Simplifications & Estimated Parameters</strong></summary>

- **Hydrodynamics** — Bodies at sea leave no wake; metal frames do not yet couple with water; wave drag/damping, water color/turbidity, and demo object densities are estimates.
- **Atmosphere & Weather** — `Sky` stays on Earth; clouds render behind meshes; no hail, tornadoes, or orographic terrain; fronts are broad bands; overcast sounding, sub-grid visual cloud detail, snow fall/growth/melt, lightning branch shape/flicker, glider inertia, and `weather_sample.json` are estimates.
- **Wind** — Moving bodies do not disturb `AirFlow`; slanted-plate pressure, tumbling-sheet torque, and polyhedral sphere drag are estimates.
- **Gravity & Locomotion** — Walking gait does not yet adapt to non-Earth gravities.
- **Shadows** — One fire at a time throws shadows, from one middle point with the size of its flames; water throws none; grass only near the eye, and not from firelight; shade where things touch knows only what is on the screen, and is left out on browsers and phones; soft edges show a fine grain.
- **Wood & Fire** — Boards do not cup, split, or rot; dry pine ignites faster than in most tests; apple wood, green balsa, soaking speeds, flame feedback, draft between logs, sparks, and how leaves take up heat are estimates.
- **Fire & Wind** — Turning that a whirl needs, how fast it winds up and how much taller its flames get, embers thrown per MJ and how long they burn, calm behind walls, and wind over hills are estimates; whirls do not make fuel burn faster; inflow is a formula, not simulated air; ember tests were made on leaf litter, not grass.
- **Smoke** — Puffs do not push each other, so rooms do not fill layer by layer; tar does not age; soot brightness, blueness of tar, droplet size, and smoke of glowing char are estimates.
- **Ground & Mud** — Flow has no momentum of its own, so fast mud does not run up slopes as far as it should; soil has no layers, roots, swelling, or cracks; dry soil does not pack under load; molding limits, cohesion, and wear of the four soils are typical values, not one measured soil.
- **Sand, Dust & Lava** — Grains are balls that do not roll, each standing for a clump, with friction fitted to column tests; damp shapes start at rest if soil strength says they stand; wind over dunes is a simple speed-up with still air behind crests; lava has no gas, fountains, or tubes, and does not melt the ground; storm dust load, crust tearing, speed of flying grains, wear per joule, and length of sand tails are estimates; wear only shows on `Worn` posts, whose shape for collisions stays; streaks stand for far more and smaller grains.
- **Plants** — Trees do not uproot; Rubisco rates (Kattge et al. 2009), nitrogen respiration (Sitch et al. 2003), and apple blossom frost thresholds are not yet cross-checked against source tables; spring sugar drawdown in modeled forests exceeds measurements in mature trees; species shoot angles/lengths, leaf drag, knot weakening, and grass stiffness are estimates.

</details>

---

<div align="center">
  <sub>Licensed under <strong>MIT OR Apache-2.0</strong> • Built with Rust & <code>wgpu</code></sub>
</div>
