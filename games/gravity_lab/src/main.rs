#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(gravity_lab::app_config(), gravity_lab::GravityLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
