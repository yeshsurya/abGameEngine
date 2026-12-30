//! `ab` — Developer CLI for abGameEngine (doctor, new, run, dev, build).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "ab", version, about = "abGameEngine CLI for Desktop, Web, and Android 3D games")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check installed toolchains (Rust, WebAssembly, Android SDK/NDK)
    Doctor,
    /// Scaffold a new 3D game crate inside games/<name>
    New {
        /// Snake-case name of the new game (e.g. cube_dash)
        name: String,
    },
    /// Run a game natively on Desktop
    Run {
        #[arg(long, default_value = "hello_3d")]
        game: String,
        #[arg(long)]
        release: bool,
    },
    /// Build a game for Web (WebAssembly) or Android (NDK .so + Gradle)
    Build {
        #[command(subcommand)]
        target: BuildTarget,
    },
    /// Build for Web and serve locally via Python HTTP server
    DevWeb {
        #[arg(long, default_value = "hello_3d")]
        game: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
}

#[derive(Subcommand)]
enum BuildTarget {
    /// Compile WebAssembly bundle into dist/web/<game>
    Web {
        #[arg(long, default_value = "hello_3d")]
        game: String,
        #[arg(long)]
        release: bool,
    },
    /// Compile Android native libraries (.so) via cargo-ndk into templates/android
    Android {
        #[arg(long, default_value = "hello_3d")]
        game: String,
        #[arg(long)]
        release: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Doctor => cmd_doctor(),
        Commands::New { name } => cmd_new(&name),
        Commands::Run { game, release } => cmd_run_desktop(&game, release),
        Commands::Build { target } => match target {
            BuildTarget::Web { game, release } => cmd_build_web(&game, release),
            BuildTarget::Android { game, release } => cmd_build_android(&game, release),
        },
        Commands::DevWeb { game, port } => cmd_dev_web(&game, port),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn workspace_root() -> PathBuf {
    // Walk up from current dir until we find Cargo.toml containing [workspace]
    let mut dir = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for _ in 0..8 {
        let candidate = dir.join("Cargo.toml");
        if candidate.exists() {
            if let Ok(text) = fs::read_to_string(&candidate) {
                if text.contains("[workspace]") {
                    return dir;
                }
            }
        }
        if !dir.pop() {
            break;
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn check_cmd(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if out.status.success() {
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Some(if stdout.is_empty() { stderr } else { stdout })
    } else {
        None
    }
}

fn detect_android_sdk() -> Option<PathBuf> {
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(val) = env::var(var) {
            let p = PathBuf::from(val);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Ok(local) = env::var("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("Android").join("Sdk");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn detect_android_ndk(sdk: &Path) -> Option<PathBuf> {
    if let Ok(val) = env::var("ANDROID_NDK_HOME") {
        let p = PathBuf::from(val);
        if p.exists() {
            return Some(p);
        }
    }
    let ndk_dir = sdk.join("ndk");
    if let Ok(entries) = fs::read_dir(&ndk_dir) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        return versions.pop();
    }
    None
}

fn cmd_doctor() -> Result<(), String> {
    println!("=== abGameEngine Doctor ===");
    println!("Workspace: {}", workspace_root().display());

    match check_cmd("rustc", &["--version"]) {
        Some(v) => println!("[OK] rustc: {v}"),
        None => println!("[MISSING] rustc — install via https://rustup.rs"),
    }

    match check_cmd("rustup", &["target", "list", "--installed"]) {
        Some(list) => {
            for target in ["wasm32-unknown-unknown", "aarch64-linux-android", "x86_64-linux-android"] {
                if list.lines().any(|l| l.trim() == target) {
                    println!("[OK] Rust target: {target}");
                } else {
                    println!("[MISSING] Rust target: {target} (run: rustup target add {target})");
                }
            }
        }
        None => println!("[MISSING] rustup"),
    }

    match check_cmd("wasm-bindgen", &["--version"]) {
        Some(v) => println!("[OK] wasm-bindgen: {v}"),
        None => println!("[OPTIONAL/WEB] wasm-bindgen-cli not found (install: cargo install wasm-bindgen-cli)"),
    }

    match check_cmd("cargo-ndk", &["--version"]) {
        Some(v) => println!("[OK] cargo-ndk: {v}"),
        None => println!("[OPTIONAL/ANDROID] cargo-ndk not found (install: cargo install cargo-ndk)"),
    }

    match detect_android_sdk() {
        Some(sdk) => {
            println!("[OK] Android SDK: {}", sdk.display());
            match detect_android_ndk(&sdk) {
                Some(ndk) => println!("[OK] Android NDK: {}", ndk.display()),
                None => println!(
                    "[MISSING/ANDROID] Android NDK not found under {}\\ndk — install 'NDK (Side by side)' in Android Studio SDK Manager",
                    sdk.display()
                ),
            }
        }
        None => println!("[MISSING/ANDROID] Android SDK not found (set ANDROID_HOME)"),
    }

    Ok(())
}

fn cmd_new(name: &str) -> Result<(), String> {
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        return Err("Game name must be lowercase snake_case (a-z, 0-9, _).".into());
    }

    let root = workspace_root();
    let game_dir = root.join("games").join(name);
    if game_dir.exists() {
        return Err(format!("Game directory already exists: {}", game_dir.display()));
    }

    fs::create_dir_all(game_dir.join("src")).map_err(|e| e.to_string())?;

    let cargo_toml = format!(
        r#"[package]
name = "{name}"
version.workspace = true
edition.workspace = true
license.workspace = true

[lib]
crate-type = ["cdylib", "rlib"]

[[bin]]
name = "{name}_desktop"
path = "src/main.rs"

[dependencies]
ab_engine.workspace = true

[target.'cfg(target_arch = "wasm32")'.dependencies]
wasm-bindgen.workspace = true
"#
    );

    let lib_rs = format!(
        r#"use ab_engine::prelude::*;

pub struct StarterGame {{
    cube: Option<Entity>,
    yaw: f32,
    pitch: f32,
}}

impl Default for StarterGame {{
    fn default() -> Self {{
        Self {{
            cube: None,
            yaw: 0.6,
            pitch: 0.4,
        }}
    }}
}}

impl Game for StarterGame {{
    fn init(&mut self, ctx: &mut AppContext) {{
        ctx.scene.spawn_mesh(
            "ground",
            Transform::from_xyz(0.0, -1.0, 0.0).with_scale(Vec3::new(12.0, 1.0, 12.0)),
            MeshId::PLANE,
            Material::from_rgb(0.18, 0.22, 0.28),
        );

        let cube = ctx.scene.spawn_mesh(
            "hero_cube",
            Transform::from_xyz(0.0, 0.5, 0.0),
            MeshId::CUBE,
            Material::from_rgb(0.25, 0.75, 0.95),
        );
        self.cube = Some(cube);
        ctx.camera.set_orbit(Vec3::new(0.0, 0.3, 0.0), 6.5, self.yaw, self.pitch);
    }}

    fn update(&mut self, ctx: &mut AppContext, dt: f32) {{
        let drag = ctx.input.primary_drag_delta();
        self.yaw -= drag.x * 0.008;
        self.pitch = (self.pitch + drag.y * 0.008).clamp(-1.2, 1.2);
        ctx.camera.set_orbit(Vec3::new(0.0, 0.3, 0.0), 6.5, self.yaw, self.pitch);

        if let Some(cube) = self.cube {{
            if let Some(node) = ctx.scene.get_mut(cube) {{
                node.transform.rotation *= Quat::from_rotation_y(dt * 1.2);
            }}
        }}
    }}
}}

pub fn app_config() -> AppConfig {{
    AppConfig {{
        title: "{name} — abGameEngine".to_string(),
        ..Default::default()
    }}
}}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn wasm_main() {{
    run_app(app_config(), StarterGame::default());
}}

#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: AndroidApp) {{
    run_android_app(app, app_config(), StarterGame::default());
}}
"#
    );

    let main_rs = format!(
        r#"#[cfg(not(target_os = "android"))]
fn main() {{
    ab_engine::prelude::run_app({name}::app_config(), {name}::StarterGame::default());
}}
"#
    );

    fs::write(game_dir.join("Cargo.toml"), cargo_toml).map_err(|e| e.to_string())?;
    fs::write(game_dir.join("src").join("lib.rs"), lib_rs).map_err(|e| e.to_string())?;
    fs::write(game_dir.join("src").join("main.rs"), main_rs).map_err(|e| e.to_string())?;

    // Register in workspace Cargo.toml if not already listed
    let ws_toml_path = root.join("Cargo.toml");
    if let Ok(ws) = fs::read_to_string(&ws_toml_path) {
        let member_entry = format!("    \"games/{name}\",");
        if !ws.contains(&member_entry) {
            if let Some(pos) = ws.find("\n]\n") {
                let mut updated = ws.clone();
                updated.insert_str(pos, &format!("\n{member_entry}"));
                let _ = fs::write(&ws_toml_path, updated);
            }
        }
    }

    println!("Created new 3D game at {}", game_dir.display());
    println!("Run on desktop: cargo run -p {name} --bin {name}_desktop");
    Ok(())
}

fn cmd_run_desktop(game: &str, release: bool) -> Result<(), String> {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(workspace_root())
        .args(["run", "-p", game, "--bin", &format!("{game}_desktop")]);
    if release {
        cmd.arg("--release");
    }
    let status = cmd.status().map_err(|e| format!("Failed to run cargo: {e}"))?;
    if !status.success() {
        return Err("Desktop run failed".into());
    }
    Ok(())
}

fn cmd_build_web(game: &str, release: bool) -> Result<(), String> {
    let root = workspace_root();
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root)
        .args(["build", "-p", game, "--lib", "--target", "wasm32-unknown-unknown"]);
    if release {
        cmd.arg("--release");
    }
    let status = cmd.status().map_err(|e| format!("Failed to run cargo: {e}"))?;
    if !status.success() {
        return Err("WASM cargo build failed".into());
    }

    let profile = if release { "release" } else { "debug" };
    let wasm_path = root
        .join("target")
        .join("wasm32-unknown-unknown")
        .join(profile)
        .join(format!("{game}.wasm"));

    let out_dir = root.join("dist").join("web").join(game);
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    // Copy web template shell
    let tpl_dir = root.join("templates").join("web");
    for file in ["index.html", "style.css"] {
        let src = tpl_dir.join(file);
        if src.exists() {
            let content = fs::read_to_string(&src)
                .map_err(|e| e.to_string())?
                .replace("{{GAME_NAME}}", game);
            fs::write(out_dir.join(file), content).map_err(|e| e.to_string())?;
        }
    }

    let pkg_dir = out_dir.join("pkg");
    fs::create_dir_all(&pkg_dir).map_err(|e| e.to_string())?;

    let status = Command::new("wasm-bindgen")
        .args([
            "--target",
            "web",
            "--no-typescript",
            "--out-dir",
            pkg_dir.to_str().unwrap(),
            wasm_path.to_str().unwrap(),
        ])
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("Web bundle ready at: {}", out_dir.display());
            Ok(())
        }
        Ok(_) => Err("wasm-bindgen failed".into()),
        Err(_) => Err(
            "wasm-bindgen CLI not installed. Install with: cargo install wasm-bindgen-cli".into(),
        ),
    }
}

fn cmd_dev_web(game: &str, port: u16) -> Result<(), String> {
    cmd_build_web(game, false)?;
    let out_dir = workspace_root().join("dist").join("web").join(game);
    println!("Serving {} at http://localhost:{port}", out_dir.display());
    let status = Command::new("python")
        .current_dir(&out_dir)
        .args(["-m", "http.server", &port.to_string()])
        .status()
        .map_err(|e| format!("Failed to start python http.server: {e}"))?;
    if !status.success() {
        return Err("Dev web server exited with error".into());
    }
    Ok(())
}

fn cmd_build_android(game: &str, release: bool) -> Result<(), String> {
    let root = workspace_root();
    let sdk = detect_android_sdk().ok_or("Android SDK not found. Set ANDROID_HOME.")?;
    let ndk = detect_android_ndk(&sdk).ok_or(
        "Android NDK not found. Install 'NDK (Side by side)' via Android Studio SDK Manager.",
    )?;

    let jni_libs = root
        .join("templates")
        .join("android")
        .join("app")
        .join("src")
        .join("main")
        .join("jniLibs");
    fs::create_dir_all(&jni_libs).map_err(|e| e.to_string())?;

    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root)
        .env("ANDROID_HOME", &sdk)
        .env("ANDROID_NDK_HOME", &ndk)
        .args([
            "ndk",
            "-t",
            "arm64-v8a",
            "-t",
            "x86_64",
            "-o",
            jni_libs.to_str().unwrap(),
            "build",
            "-p",
            game,
            "--lib",
        ]);
    if release {
        cmd.arg("--release");
    }

    let status = cmd
        .status()
        .map_err(|_| "cargo-ndk not installed. Install with: cargo install cargo-ndk".to_string())?;
    if !status.success() {
        return Err("Android cargo-ndk build failed".into());
    }

    println!(
        "Android native libraries (.so) built into: {}",
        jni_libs.display()
    );
    println!(
        "Open {} in Android Studio to run or build APK/AAB.",
        root.join("templates").join("android").display()
    );
    Ok(())
}
