#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(weather_lab::app_config(), weather_lab::WeatherLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
