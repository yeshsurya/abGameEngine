//! Renders the showcase offscreen to a PNG (no window needed).
//!
//! `cargo run --release -p human_showcase --example capture -- out.png [yaw] [pitch] [distance]
//!  [studio|golden|scifi] [frames] [height_offset] [neutral|smile]
//!  [average|golden|canon] [wind in m/s]`
//!
//! Also prints how the chosen proportions measure up.

#[cfg(any(target_arch = "wasm32", target_os = "android"))]
fn main() {}

#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
fn main() {
    use ab_engine::animation::{FacialExpression, ProportionStandard};
    use human_showcase::{app_config, bust_builder::face_landmarks, HumanShowcaseGame, LightingPreset};

    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, default: f32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let path = args.first().map_or("capture.png", String::as_str);
    let lighting = match args.get(4).map(String::as_str) {
        Some("golden") => LightingPreset::GoldenHour,
        Some("scifi") => LightingPreset::CoolScifi,
        _ => LightingPreset::StudioPortrait,
    };
    let expression = match args.get(7).map(String::as_str) {
        Some("smile") => FacialExpression::WarmSmile,
        _ => FacialExpression::Neutral,
    };

    let proportions = match args.get(8).map(String::as_str) {
        Some("golden") => ProportionStandard::GoldenRatio,
        Some("canon") => ProportionStandard::NeoclassicalCanon,
        _ => ProportionStandard::MeasuredAverage,
    };
    let sculpt = face_landmarks();
    let fitted = proportions.fit(&sculpt);
    println!("{:<36} sculpt fitted target", proportions.label());
    for (before, after) in proportions
        .measure(&sculpt)
        .iter()
        .zip(proportions.measure(&fitted))
    {
        println!(
            "  {:<34} {:.3}  {:.3}  {:.3}",
            after.name, before.measured, after.measured, after.target
        );
    }

    let config = app_config();
    let mut game = HumanShowcaseGame::default().with_view(
        num(1, 0.24),
        num(2, 0.08),
        num(3, 1.22),
        num(6, 0.0),
        lighting,
        expression,
    )
    .with_proportions(proportions)
    .with_wind(f64::from(num(9, 0.0)));
    let rgba = ab_engine::platform::capture_frame(&config, &mut game, num(5, 90.0) as u32)
        .expect("headless render failed");
    image::save_buffer(
        path,
        &rgba,
        config.width,
        config.height,
        image::ColorType::Rgba8,
    )
    .expect("failed to write PNG");
    println!("wrote {path}");
}
