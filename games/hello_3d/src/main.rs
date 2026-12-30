#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(hello_3d::app_config(), hello_3d::Hello3DGame::default());
}
