#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(earth_lab::app_config(), earth_lab::EarthLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
