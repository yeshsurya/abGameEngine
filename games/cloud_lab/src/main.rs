#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(cloud_lab::app_config(), cloud_lab::CloudLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
