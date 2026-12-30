//! `ab_engine` — Unified public SDK for abGameEngine (Android + Web + Desktop).

pub use ab_animation as animation;
pub use ab_assets as assets;
pub use ab_ecs as ecs;
pub use ab_input as input;
pub use ab_math as math;
pub use ab_particles as particles;
pub use ab_platform as platform;
pub use ab_render as render;
pub use log;

pub mod prelude {
    pub use ab_animation::{
        AnimationClip, AnimationPlayer, FacialExpression, FacialRig, FaceLandmarks, Joint,
        LandmarkWarp, MorphTarget, Pose, ProportionStandard, Skeleton,
    };
    pub use ab_assets::{AssetError, AssetSource, LoadedGltfScene, MemoryAssetSource};
    pub use ab_ecs::{Entity, Material, MeshId, Node, Scene};
    pub use ab_input::{InputState, KeyCode, PointerButton, TouchPoint};
    pub use ab_math::{Aabb, Camera3D, Mat4, Quat, Ray, Transform, Vec2, Vec3, Vec4};
    pub use ab_particles::{
        BallisticParticle, BallisticSystem, Collider, DistanceConstraint, EmitterShape, ForceField,
        ParticleEmitter, PbdParticle, PbdSystem, SpatialHashGrid, SphConfig, SphFluidSystem,
        SphParticle,
    };
    pub use ab_platform::{AppConfig, AppContext, Game};

    #[cfg(not(target_os = "android"))]
    pub use ab_platform::run_app;

    #[cfg(target_os = "android")]
    pub use ab_platform::{run_android_app, AndroidApp};
}
