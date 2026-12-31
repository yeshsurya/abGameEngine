//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p gravity_lab --example capture_gravity -- out.png [scene 1-4] [frames]
//!  [frames at which to act, comma separated] [yaw]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use gravity_lab::{app_config, GravityLabGame};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let actions = args.get(3).map_or(Vec::new(), |a| a.split(',').filter_map(|f| f.parse().ok()).collect());
    let mut game = GravityLabGame::default().with_state(number(1, 1).max(1) - 1, actions);
    if let Some(yaw) = args.get(4).and_then(|a| a.parse().ok()) {
        game = game.with_yaw(yaw);
    }

    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, number(2, 90) as u32)
        .expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}");
}
