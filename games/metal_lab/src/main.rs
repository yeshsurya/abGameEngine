#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(metal_lab::app_config(), metal_lab::MetalLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
