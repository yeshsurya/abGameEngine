//! Headless PNG capture for `sound_lab`: `cargo run --release -p sound_lab --example capture -- out.png 1 30`

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().map_or("sound_lab.png", String::as_str);
    let scene = args
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .saturating_sub(1);
    let frames = args
        .get(2)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(30);

    let config = sound_lab::app_config();
    let mut game = sound_lab::SoundLabGame::default().with_state(scene, 0);
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, frames).expect("headless capture failed");
    image::save_buffer(path, &rgba, config.width, config.height, image::ColorType::Rgba8)
        .expect("failed to write PNG");
    println!("wrote {path} (scene {})", scene + 1);
}
