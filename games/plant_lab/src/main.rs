#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(plant_lab::app_config(), plant_lab::PlantLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
