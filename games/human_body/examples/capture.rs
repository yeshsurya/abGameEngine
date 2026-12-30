//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p human_body --example capture -- out.png [walk|rom|stand]
//!  [female|male] [both|body|bones] [yaw] [frames] [character.glb]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use human_body::{app_config, load_character, HumanBodyGame, Motion, View};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let word = |i: usize| args.get(i).map_or("", String::as_str);
    let motion = match word(1) {
        "rom" => Motion::RangeOfMotion,
        "stand" => Motion::Stand,
        _ => Motion::Walk,
    };
    let view = match word(3) {
        "body" => View::Body,
        "bones" => View::Bones,
        _ => View::BodyAndBones,
    };
    let yaw = word(4).parse().unwrap_or(0.75);
    let frames = word(5).parse().unwrap_or(60);
    let mut game = HumanBodyGame::default().with_state(word(2) == "male", motion, view, yaw);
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
