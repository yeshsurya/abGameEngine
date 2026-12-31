//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p wood_lab --example capture_wood -- out.png [scene 1-5] [frames]
//!  [seconds, days or snow to skip] [yaw] [pitch] [distance] [wind] [green]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use wood_lab::{app_config, WoodLabGame};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let real = |i: usize| args.get(i).and_then(|a| a.parse::<f32>().ok());
    let scene = real(1).unwrap_or(1.0).max(1.0) as usize - 1;
    let look = real(4).zip(real(5)).zip(real(6)).map(|((yaw, pitch), distance)| [yaw, pitch, distance]);
    let mut game = WoodLabGame::default().with_state(scene, real(3).unwrap_or(0.0) as u32, look, real(7));
    if args.iter().any(|a| a == "green") {
        game = game.with_green_sticks();
    }

    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, real(2).unwrap_or(90.0) as u32)
        .expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}: {}", game.describe());
}
