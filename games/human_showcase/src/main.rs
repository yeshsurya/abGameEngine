#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(
        human_showcase::app_config(),
        human_showcase::HumanShowcaseGame::default(),
    );
}
