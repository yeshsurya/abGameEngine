#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(sound_lab::app_config(), sound_lab::SoundLabGame::default());
}
