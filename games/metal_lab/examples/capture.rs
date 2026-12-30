//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p metal_lab --example capture_metal -- out.png [scene 1-5] [metal 1-5]
//!  [frames] [frames at which to act, comma separated] [yaw]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use metal_lab::{app_config, MetalLabGame};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let actions = args.get(4).map_or(Vec::new(), |a| a.split(',').filter_map(|f| f.parse().ok()).collect());
    let mut game = MetalLabGame::default().with_state(number(1, 1) - 1, number(2, 1) - 1, actions);
    if let Some(yaw) = args.get(5).and_then(|a| a.parse().ok()) {
        game = game.with_yaw(yaw);
    }

    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, number(3, 120) as u32)
        .expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}");
}
