#[cfg(not(target_os = "android"))]
fn main() {
    ab_engine::prelude::run_app(
        particle_lab::app_config(),
        particle_lab::ParticleLabGame::default(),
    );
}
