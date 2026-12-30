# abGameEngine

A lightweight, cross-platform **3D code-first game engine** written in Rust (`wgpu` + `winit`), built to compile a single game codebase to:

- **Windows Desktop** (native DX12/Vulkan for fast iteration)
- **Web** (WebAssembly + WebGL2/WebGPU)
- **Android** (NDK `.so` + `GameActivity` Gradle project for Android Studio)

## Workspace Layout

- `crates/ab_math` — 3D transforms, cameras, rays, AABBs (`glam`)
- `crates/ab_ecs` — Lightweight entities, scene graph, and transform hierarchy
- `crates/ab_input` — Unified keyboard, mouse, touch drag, and virtual pad input
- `crates/ab_render` — `wgpu` 3D renderer with lit WGSL shaders, depth testing, and built-in meshes
- `crates/ab_platform` — Cross-platform app lifecycle and fixed-timestep game loop
- `crates/ab_engine` — Public SDK facade (`use ab_engine::prelude::*;`)
- `crates/ab_cli` — Developer CLI (`ab doctor`, `ab new`, `ab run desktop`, `ab dev web`, `ab build android`)
- `games/hello_3d` — Playable 3D starter demo
- `templates/web` — Responsive WebAssembly HTML/CSS shell
- `templates/android` — Android Studio Gradle template

## Quickstart

```powershell
# Check installed toolchains (Rust, WebAssembly, Android SDK/NDK)
cargo run -p ab_cli -- doctor

# Run the 3D starter demo natively on Windows
cargo run -p ab_cli -- run --game hello_3d

# Build WebAssembly bundle (requires wasm-pack or wasm-bindgen-cli)
cargo run -p ab_cli -- build web --game hello_3d

# Build Android native libraries + APK (requires Android NDK & cargo-ndk)
cargo run -p ab_cli -- build android --game hello_3d
```
