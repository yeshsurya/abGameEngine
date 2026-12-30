#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(water_lab::app_config(), water_lab::WaterLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
