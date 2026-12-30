//! `human_body_desktop [character.glb]`

#[cfg(not(target_os = "android"))]
fn main() {
    #[allow(unused_mut)]
    let mut game = human_body::HumanBodyGame::default();
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = std::env::args().nth(1) {
        match human_body::load_character(&path) {
            Ok(character) => game = game.with_character(character),
            Err(e) => eprintln!("Could not load {path}: {e}"),
        }
    }
    ab_engine::prelude::run_app(human_body::app_config(), game);
}
