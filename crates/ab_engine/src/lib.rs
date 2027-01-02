//! `ab_engine` — Unified public SDK for abGameEngine (Android + Web + Desktop).

pub use ab_animation as animation;
pub use ab_assets as assets;
pub use ab_audio as audio;
pub use ab_ecs as ecs;
pub use ab_input as input;
pub use ab_math as math;
pub use ab_particles as particles;
pub use ab_physics as physics;
pub use ab_plants as plant;
pub use ab_platform as platform;
pub use ab_render as render;
pub use log;

pub mod character;
pub mod clouds;
pub mod cloth;
pub mod earth;
pub mod ground;
pub mod metal;
pub mod plants;
pub mod sound;
pub mod timber;
pub mod water;
pub mod weather;
pub mod wildfire;

pub mod prelude {
    pub use crate::character::{muscle_mesh, skeleton_debug_mesh, Character};
    pub use crate::cloth::cloth_mesh;
    pub use crate::clouds::{cloud_volume, LiveSky};
    pub use crate::earth::{dusty_light, grains_mesh, lava_draw, lava_mesh, sand_streaks, stream_over, with_dust, worn_mesh};
    pub use crate::ground::{ground_draw, ground_mesh};
    pub use crate::metal::{metal_mesh, shape_mesh};
    pub use crate::sound::PhysicsEar;
    pub use crate::timber::{beam_mesh, fire_mesh, smoke_shadow, timber_draw, timber_look, timber_mesh};
    pub use crate::water::{sea_mesh, water_mesh};
    pub use crate::wildfire::{grass_tongues, land_mesh, whirl_tongues};
    pub use ab_animation::{
        AnimationClip, AnimationPlayer, BmiClass, BodyComposition, BodyProfile, Drive, FacialExpression, FacialRig, FaceLandmarks, HumanBone,
        Humanoid, Joint, JointAngles, JointLimits,
        LandmarkWarp, MorphTarget, Musculature, Pose, ProportionStandard, Ragdoll, Side, Skeleton,
        WalkCycle,
    };
    pub use ab_assets::{AssetError, AssetSource, LoadedGltfScene, MemoryAssetSource};
    pub use ab_audio::{
        AcousticMaterial, AcousticObstacle, AudioEngine, ContinuousKind, EmitterId, Listener,
        Medium, ModalBody, SoundStage,
    };
    pub use ab_ecs::{Entity, Material, MeshId, Node, Scene};
    pub use ab_input::{InputState, KeyCode, PointerButton, TouchPoint};
    pub use ab_math::{Aabb, Camera3D, Mat4, Quat, Ray, Transform, Vec2, Vec3, Vec4};
    pub use ab_particles::{
        BallisticParticle, BallisticSystem, Collider, DistanceConstraint, EmitterShape, ForceField,
        ParticleEmitter, PbdParticle, PbdSystem, SpatialHashGrid, SphConfig, SphFluidSystem,
        SphParticle,
    };
    pub use ab_physics::{
        ConvexHull, Metal, MetalFrame, MetalWorld, PhysicsWorld, RigidBody, RigidWorld, Sea, Section, Shape, Sky,
        SkyReport, SkySetup, Sounding, Water, AirFlow, Wind, Region, Climate, Lightning, Fire, Ground, Grains, Lava, Drift, DustStorm, Smoke, Timber, Wood, Embers, Land,
    };
    pub use ab_plants::{Life, Meadow, Seasons, Species, Sward, Sway, Tree, TreeSeason, GrassFire, TreeFire};
    pub use ab_platform::{AppConfig, AppContext, Game};
    pub use ab_render::sky::{Atmosphere, CloudVolume, SkySettings};

    #[cfg(not(target_os = "android"))]
    pub use ab_platform::run_app;

    #[cfg(target_os = "android")]
    pub use ab_platform::{run_android_app, AndroidApp};
}
