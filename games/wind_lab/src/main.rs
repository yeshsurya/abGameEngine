#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(wind_lab::app_config(), wind_lab::WindLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
