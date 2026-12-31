#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(wood_lab::app_config(), wood_lab::WoodLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
