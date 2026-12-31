//! Renders the demo offscreen to a PNG.
//!
//! `cargo run --release -p weather_lab --example capture_weather -- out.png [scene 1-5] [frames]
//!  [hours to skip] [winter or summer] [yaw] [pitch]`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use weather_lab::{app_config, WeatherLabGame};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let real = |i: usize| args.get(i).and_then(|a| a.parse::<f32>().ok());
    let look = real(5).zip(real(6)).map(|(yaw, pitch)| [yaw, pitch]);
    let winter = args.get(4).is_some_and(|a| a == "winter");
    let mut game = WeatherLabGame::default().with_state(number(1, 1).max(1) - 1, f64::from(real(3).unwrap_or(0.0)), winter, look);
    let path = args.first().map_or("capture.png", String::as_str);
    let config = app_config();
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, number(2, 90) as u32)
        .expect("headless render failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path}: {}", game.describe());
}
