//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p cloud_lab --example capture_cloud -- out.png [sky 1-4]
//!  [minutes to skip] [height of the sun in degrees]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use cloud_lab::{app_config, CloudLabGame};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args.get(i).and_then(|a| a.parse::<f32>().ok());
    let scene = number(1).map_or(0, |n| n.max(1.0) as usize - 1);
    let mut game = CloudLabGame::default().with_state(scene, number(2).unwrap_or(0.0), number(3));

    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, 3).expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}");
}
