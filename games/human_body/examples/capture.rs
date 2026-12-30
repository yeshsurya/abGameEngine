//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p human_body --example capture_body -- out.png [walk|rom|stand]
//!  [female|male] [both|body|bones|muscles] [yaw] [frames] [character.glb]`
//!
//! These words may appear anywhere: `powered` or `limp` turns on physics, `slim` or `heavy`
//! changes the build, `push` hits the chest one second before the picture.

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use human_body::{app_config, load_character, Build, HumanBodyGame, Motion, Physics, View};

    const FLAGS: [&str; 5] = ["powered", "limp", "slim", "heavy", "push"];
    let (flags, args): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| FLAGS.contains(&a.as_str()));
    let flag = |name: &str| flags.iter().any(|f| f == name);
    let physics = match (flag("powered"), flag("limp")) {
        (_, true) => Physics::Limp,
        (true, _) => Physics::Muscles,
        _ => Physics::Animated,
    };
    let build = match (flag("slim"), flag("heavy")) {
        (true, _) => Build::Slim,
        (_, true) => Build::Heavy,
        _ => Build::Average,
    };
    let word = |i: usize| args.get(i).map_or("", String::as_str);
    let motion = match word(1) {
        "rom" => Motion::RangeOfMotion,
        "stand" => Motion::Stand,
        _ => Motion::Walk,
    };
    let view = match word(3) {
        "body" => View::Body,
        "bones" => View::Bones,
        "muscles" => View::Muscles,
        _ => View::BodyAndBones,
    };
    let yaw = word(4).parse().unwrap_or(0.75);
    let frames: u32 = word(5).parse().unwrap_or(60);
    let mut game = HumanBodyGame::default().with_state(word(2) == "male", motion, view, yaw);
    game = game.with_physics(physics, build);
    if flag("push") {
        game = game.with_push_at(frames.saturating_sub(60));
    }
    if let Some(path) = args.get(6) {
        game = game.with_character(load_character(path).expect("failed to load character"));
    }

    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, frames)
        .expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}");
}
