#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(fire_lab::app_config(), fire_lab::FireLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
