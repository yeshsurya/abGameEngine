//! `ab_audio` — First-principles physical and binaural spatial acoustics for `abGameEngine`.
//!
//! Every sound is synthesized directly from physical equations and real constitutive parameters —
//! no pre-recorded sample files:
//! - [`medium`]: thermodynamic speed of sound, ISO 9613-1 atmospheric relaxation absorption,
//!   Delany-Bazley porous ground reflection, and Maekawa barrier diffraction.
//! - [`binaural`]: Woodworth-Schlosberg spherical-head ITD, Brown-Duda head-shadow ILD, and
//!   wind-advected physical Doppler shift.
//! - [`matter`]: Hertzian elastic contact pulses, Euler-Bernoulli / Kirchhoff / Lamb modal
//!   resonators (sensitive to alloy, wood species, moisture, and thermal softening), brittle &
//!   fibrous fracture avalanches, and frictional stick-slip rubbing.
//! - [`fluid`]: Minnaert (1933) / Devin (1959) chirped entrained air bubbles, splashes, streams,
//!   rain, and breaking ocean swells.
//! - [`nature`]: Strouhal-Curle Aeolian vortex-shedding tones, canopy leaf & grass rustle, Strahle
//!   combustion plume roar, pyrolysis crackle, steam hiss, and 3D tortuous-channel N-wave thunder.
//! - [`stage`] & [`device`]: polyphonic retarded-wavefront spatial mixer and cross-platform output
//!   (Desktop `cpal`, WebAssembly WebAudio, Android `libaaudio.so`, and deterministic headless render).

pub mod binaural;
pub mod device;
pub mod fluid;
pub mod matter;
pub mod medium;
pub mod nature;
pub mod stage;

pub use binaural::{evaluate_spatial_cue, BinauralChannel, Listener, SpatialCue, HEAD_RADIUS};
pub use device::AudioEngine;
pub use fluid::{devin_damping, minnaert_frequency, BubbleOscillator, FluidGenerator, SplashVoice};
pub use matter::{
    hertz_impact, AcousticMaterial, FrictionGenerator, FractureVoice, HertzImpact, ModalBody,
    ModalVoice, Mode, MAX_MODES,
};
pub use medium::{
    ground_resistivity, maekawa_diffraction_gain, total_path_excess, AcousticObstacle, Medium,
    REFERENCE_PRESSURE, REFERENCE_TEMPERATURE,
};
pub use nature::{
    curle_aeolian_power, strahle_flame_acoustic_power, strouhal_frequency, AeroGenerator,
    FireGenerator, ThunderVoice, STROUHAL,
};
pub use stage::{ContinuousKind, EmitterId, SoundStage, MAX_THUNDER, MAX_VOICES};
