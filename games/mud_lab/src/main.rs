#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(mud_lab::app_config(), mud_lab::MudLabGame::default());
}

#[cfg(target_os = "android")]
fn main() {}
