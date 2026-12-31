//! Photorealistic Human PBR Rendering Pipeline (GPU Skinning, PCF Soft Shadows, Pre-Integrated Skin SSS,
//! Wet Cornea Eye Shader, and Kajiya-Kay Anisotropic Hair).
//!
//! 100% compatible with WebGL2, OpenGL ES 3.0, WebGPU, Vulkan, and DX12:
//! - Uniform-buffer-only 64-bone skinning palette (4,224 bytes <= 16 KB WebGL2 uniform block limit)
//! - Hardware PCF soft shadow pass (`Depth32Float` + `sampler_comparison`)
//! - Procedural Pre-Integrated Skin SSS LUT, seamless pore normal map, and radial iris eyeball texture

use ab_math::{Camera3D, Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::ibl::{
    generate_iris_eye_texture, generate_pore_detail_normal, generate_skin_sss_lut,
    ProceduralTexture2D,
};

/// Maximum number of skinning bones per skinned mesh draw call (fits WebGL2 16 KB UBO limit).
pub const MAX_BONES: usize = 64;

const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SSS_LUT_SIZE: u32 = 128;
const PORE_TEX_SIZE: u32 = 256;
const IRIS_TEX_SIZE: u32 = 256;

/// Skinned PBR vertex layout shared by both the shadow depth pass and main human PBR pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// XYZ = tangent direction, W = bitangent handedness sign (`+1.0` or `-1.0`).
    /// The skin shader reads `|W| - 1` as an optional `0..=1` redness tint (lips, cheeks).
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

impl SkinnedVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x4,
        3 => Float32x2,
        4 => Uint32x4,
        5 => Float32x4,
    ];

    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Real-time PBR shading model selected per draw call inside `human_pbr.wgsl`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShaderMode {
    StandardPbr = 0,
    HumanSkin = 1,
    HumanEye = 2,
    HumanHair = 3,
    /// Camera-facing strand geometry built with [`crate::hair::append_strand`].
    HairStrands = 4,
    /// Shaded by view angle and drawn over everything, for skeletons and other debug shapes.
    /// `tangent.xyz` is the vertex color.
    DebugOverlay = 5,
    /// Same coloring, but hidden behind nearer surfaces like any solid object.
    DebugSolid = 6,
    /// Standard surface that glows by temperature: `uv.x` is thousands of kelvin.
    HotMetal = 7,
    /// Clear water, drawn over what lies behind it, so submit it last. `uv.x` is how far the view
    /// passes through the water, m, and `uv.y` the share of foam.
    Water = 8,
    /// Blades of grass, both sides seen. The 64 matrices hold how they stand; see `plants.wgsl`.
    Grass = 9,
    /// Leaves of a tree, both sides seen, skinned by two limbs.
    Leaves = 10,
    /// Bark or soil: rough and without shine.
    Matte = 11,
    /// Wood with its grain, which gets wet, chars and glows; see `fire.wgsl`.
    Wood = 12,
    /// Flames, smoke and sparks. Light is added, so submit them last; they cast no shadows.
    Fire = 13,
    /// Soil, puddles and mud, with the state of each spot in the mesh; see `mud.wgsl`.
    Ground = 14,
    /// Lava with its crust; see `lava.wgsl`.
    Lava = 15,
}

/// Physically-based material parameters for human skin, eyes, hair, and standard props/clothing.
#[derive(Copy, Clone, Debug)]
pub struct HumanMaterial {
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub sss_strength: f32,
    pub sss_color: [f32; 3],
    pub shader_mode: ShaderMode,
    pub pore_detail_scale: f32,
    pub ao_strength: f32,
    pub curvature_scale: f32,
}

impl Default for HumanMaterial {
    fn default() -> Self {
        Self::standard([0.8, 0.8, 0.8, 1.0])
    }
}

impl HumanMaterial {
    /// Natural photorealistic human skin preset with Pre-Integrated SSS and pore micro-detail.
    pub fn skin() -> Self {
        Self {
            base_color: [0.56, 0.325, 0.225, 1.0],
            roughness: 0.44,
            metallic: 0.0,
            sss_strength: 0.60,
            sss_color: [0.85, 0.36, 0.25],
            shader_mode: ShaderMode::HumanSkin,
            pore_detail_scale: 14.0,
            ao_strength: 0.45,
            curvature_scale: 1.0,
        }
    }

    /// Wet cornea eyeball preset using procedural iris, parallax refraction, and studio catchlights.
    pub fn eye() -> Self {
        Self {
            base_color: [0.74, 0.72, 0.70, 1.0],
            roughness: 0.04,
            metallic: 0.0,
            sss_strength: 0.35,
            sss_color: [0.95, 0.42, 0.36],
            shader_mode: ShaderMode::HumanEye,
            pore_detail_scale: 1.0,
            ao_strength: 0.25,
            curvature_scale: 0.6,
        }
    }

    /// Anisotropic Kajiya-Kay / Marschner-lite human hair preset with dual-shifted sheen.
    pub fn hair() -> Self {
        Self {
            base_color: [0.16, 0.10, 0.07, 1.0],
            roughness: 0.36,
            metallic: 0.0,
            sss_strength: 0.0,
            sss_color: [0.25, 0.15, 0.10],
            shader_mode: ShaderMode::HumanHair,
            pore_detail_scale: 1.0,
            ao_strength: 0.55,
            curvature_scale: 1.0,
        }
    }

    /// Strand hair preset (Marschner R/TT/TRT fiber scattering). `base_color` is the fiber color.
    pub fn hair_strands(color: [f32; 3]) -> Self {
        Self {
            base_color: [color[0], color[1], color[2], 1.0],
            roughness: 0.34,
            shader_mode: ShaderMode::HairStrands,
            ..Self::hair()
        }
    }

    /// See [`ShaderMode::DebugOverlay`]. The color comes from the vertices.
    pub fn debug_overlay() -> Self {
        Self {
            shader_mode: ShaderMode::DebugOverlay,
            ..Self::standard([1.0; 4])
        }
    }

    /// See [`ShaderMode::DebugSolid`]. The color comes from the vertices.
    pub fn debug_solid() -> Self {
        Self {
            shader_mode: ShaderMode::DebugSolid,
            ..Self::standard([1.0; 4])
        }
    }

    /// Bare metal. Vertices carry their temperature, see [`ShaderMode::HotMetal`].
    pub fn metal(color: [f32; 3], roughness: f32) -> Self {
        Self {
            roughness,
            metallic: 1.0,
            shader_mode: ShaderMode::HotMetal,
            ..Self::standard([color[0], color[1], color[2], 1.0])
        }
    }

    /// Water, see [`ShaderMode::Water`]. `color` is what deep water looks like and `murk` how fast
    /// it hides what is behind it, per meter. `ripples` adds waves too small for the mesh, moving
    /// with `time`. Far water fades into the color `horizon` by `haze` per meter.
    pub fn water(color: [f32; 3], murk: f32, ripples: f32, time: f32, horizon: [f32; 3], haze: f32) -> Self {
        Self {
            roughness: 0.06,
            shader_mode: ShaderMode::Water,
            sss_color: horizon,
            pore_detail_scale: haze,
            // Repeats before the numbers get too large for smooth motion.
            ao_strength: time % 1000.0,
            curvature_scale: ripples,
            ..Self::standard([color[0], color[1], color[2], murk])
        }
    }

    /// Grass, see [`ShaderMode::Grass`]: colors of living and dry blades, share that lives, leaf area
    /// over ground area, side of the patch, m, and time, s.
    pub fn grass(green: [f32; 3], dry: [f32; 3], alive: f32, leaves: f32, size: f32, time: f32) -> Self {
        Self {
            shader_mode: ShaderMode::Grass,
            roughness: 0.42,
            metallic: alive,
            sss_strength: leaves,
            sss_color: dry,
            ao_strength: time,
            curvature_scale: size,
            ..Self::standard([green[0], green[1], green[2], 1.0])
        }
    }

    /// Leaves, see [`ShaderMode::Leaves`]: colors in summer and autumn, how far they have opened, how
    /// many still hang and how far they have turned, 0..1 each, then how strongly they flutter, and
    /// time, s.
    pub fn leaves(green: [f32; 3], autumn: [f32; 3], [open, hanging, turned]: [f32; 3], flutter: f32, time: f32) -> Self {
        Self {
            shader_mode: ShaderMode::Leaves,
            roughness: 0.42,
            metallic: open,
            sss_strength: hanging,
            sss_color: autumn,
            pore_detail_scale: flutter,
            ao_strength: time,
            curvature_scale: turned,
            ..Self::standard([green[0], green[1], green[2], 1.0])
        }
    }

    /// Bark; `marks` is how many dark cross marks it has, as birches do.
    pub fn bark(color: [f32; 3], marks: f32) -> Self {
        Self { shader_mode: ShaderMode::Matte, sss_strength: marks, ao_strength: 0.75, ..Self::standard([color[0], color[1], color[2], 1.0]) }
    }

    /// Bare or grown-over ground. `open` is the share of the sky it sees.
    pub fn soil(color: [f32; 3], open: f32) -> Self {
        Self { shader_mode: ShaderMode::Matte, metallic: 1.0, ao_strength: open, ..Self::standard([color[0], color[1], color[2], 1.0]) }
    }

    /// Wood: how charred and how wet it is, 0..1 each, temperature of its surface, K, a number that makes its grain
    /// differ from that of others, and time, s.
    pub fn wood(color: [f32; 3], charred: f32, wet: f32, temperature: f32, seed: f32, time: f32) -> Self {
        Self {
            shader_mode: ShaderMode::Wood,
            roughness: 0.62,
            metallic: charred,
            sss_strength: wet,
            sss_color: [temperature / 1000.0, seed, 0.0],
            ao_strength: 0.9,
            curvature_scale: time % 1000.0,
            ..Self::standard([color[0], color[1], color[2], 1.0])
        }
    }

    /// Lava. Its state comes with the mesh.
    pub fn lava(time: f32) -> Self {
        Self { shader_mode: ShaderMode::Lava, ..Self::ground(time) }
    }

    /// Dry sand in wind, with ripples `strength` (0..1) strong across `toward`.
    pub fn windy_sand(time: f32, toward: [f32; 2], strength: f32) -> Self {
        Self { sss_color: [toward[0], toward[1], strength], ..Self::ground(time) }
    }

    /// Soil, puddles and mud. Colors and state come with the mesh.
    pub fn ground(time: f32) -> Self {
        Self { shader_mode: ShaderMode::Ground, sss_color: [0.0; 3], ao_strength: 1.0, curvature_scale: time % 1000.0, ..Self::standard([1.0; 4]) }
    }

    /// Flames, smoke and sparks. Their colors come with the mesh.
    pub fn fire(time: f32) -> Self {
        Self { shader_mode: ShaderMode::Fire, ao_strength: time % 1000.0, ..Self::standard([1.0; 4]) }
    }

    /// Standard Cook-Torrance GGX PBR material preset (clothing, props, studio floor).
    pub fn standard(color: [f32; 4]) -> Self {
        Self {
            base_color: color,
            roughness: 0.55,
            metallic: 0.0,
            sss_strength: 0.0,
            sss_color: [0.0, 0.0, 0.0],
            shader_mode: ShaderMode::StandardPbr,
            pore_detail_scale: 1.0,
            ao_strength: 0.35,
            curvature_scale: 1.0,
        }
    }
}

/// Three-point studio lighting rig + hemisphere ambient + ACES exposure.
///
/// Light directions (`key_dir`, `fill_dir`, `rim_dir`) point in the direction light rays travel
/// (from the light source toward the subject, matching `Renderer::sun_direction`).
#[derive(Copy, Clone, Debug)]
pub struct HumanLightRig {
    pub key_dir: Vec3,
    pub key_color: Vec3,
    pub key_intensity: f32,
    pub fill_dir: Vec3,
    pub fill_color: Vec3,
    pub fill_intensity: f32,
    pub rim_dir: Vec3,
    pub rim_color: Vec3,
    pub rim_intensity: f32,
    pub ambient_sky: Vec3,
    pub ambient_ground: Vec3,
    pub exposure: f32,
    /// World-space point the key light's shadow map is centered on.
    pub shadow_focus: Vec3,
    /// Half size of the square region covered by the shadow map. Smaller is sharper.
    pub shadow_extent: f32,
    /// Light lost to fog per meter, for solid meshes and skin; 0 for clear air. Give the sky the same
    /// with `SkySettings::fog`. Water and hair strands do not fade.
    pub fog: f32,
    /// Place of a fire that lights things around it, and how strongly: 1 lights a white wall one meter away about
    /// a third as brightly as the sun does. 0 for none. It casts no shadows.
    pub fire: [f32; 4],
}

const DEFAULT_SHADOW_FOCUS: Vec3 = Vec3::new(0.0, 0.95, 0.0);
const DEFAULT_SHADOW_EXTENT: f32 = 2.8;

impl Default for HumanLightRig {
    fn default() -> Self {
        Self::studio_portrait()
    }
}

impl HumanLightRig {
    /// Balanced warm key, cool sky fill, and crisp hair/shoulder rim portrait studio lighting.
    pub fn studio_portrait() -> Self {
        Self {
            key_dir: Vec3::new(-0.45, -0.52, -0.72).normalize(),
            key_color: Vec3::new(1.0, 0.96, 0.91),
            key_intensity: 2.6,
            fill_dir: Vec3::new(0.72, -0.25, -0.64).normalize(),
            fill_color: Vec3::new(0.72, 0.84, 1.0),
            fill_intensity: 0.85,
            rim_dir: Vec3::new(0.45, -0.45, 0.77).normalize(),
            rim_color: Vec3::new(1.0, 0.95, 0.88),
            rim_intensity: 1.65,
            ambient_sky: Vec3::new(0.24, 0.28, 0.36),
            ambient_ground: Vec3::new(0.14, 0.11, 0.10),
            exposure: 1.05,
            shadow_focus: DEFAULT_SHADOW_FOCUS,
            shadow_extent: DEFAULT_SHADOW_EXTENT,
            fog: 0.0,
            fire: [0.0; 4],
        }
    }

    /// Low warm sunset key light with deep blue twilight sky fill and golden backlight rim.
    pub fn golden_hour() -> Self {
        Self {
            key_dir: Vec3::new(-0.76, -0.28, -0.58).normalize(),
            key_color: Vec3::new(1.0, 0.74, 0.44),
            key_intensity: 3.1,
            fill_dir: Vec3::new(0.68, -0.55, -0.48).normalize(),
            fill_color: Vec3::new(0.42, 0.58, 0.92),
            fill_intensity: 0.95,
            rim_dir: Vec3::new(0.35, -0.22, 0.91).normalize(),
            rim_color: Vec3::new(1.0, 0.80, 0.48),
            rim_intensity: 2.2,
            ambient_sky: Vec3::new(0.22, 0.26, 0.40),
            ambient_ground: Vec3::new(0.20, 0.13, 0.08),
            exposure: 1.05,
            shadow_focus: DEFAULT_SHADOW_FOCUS,
            shadow_extent: DEFAULT_SHADOW_EXTENT,
            fog: 0.0,
            fire: [0.0; 4],
        }
    }

    /// Crisp cyan-white clinical key with violet-blue fill and electric magenta rim kicker.
    pub fn cool_scifi() -> Self {
        Self {
            key_dir: Vec3::new(0.48, -0.62, -0.62).normalize(),
            key_color: Vec3::new(0.76, 0.92, 1.0),
            key_intensity: 2.7,
            fill_dir: Vec3::new(-0.74, -0.20, -0.64).normalize(),
            fill_color: Vec3::new(0.45, 0.52, 0.95),
            fill_intensity: 0.90,
            rim_dir: Vec3::new(-0.52, -0.35, 0.78).normalize(),
            rim_color: Vec3::new(1.0, 0.42, 0.68),
            rim_intensity: 2.1,
            ambient_sky: Vec3::new(0.14, 0.22, 0.34),
            ambient_ground: Vec3::new(0.08, 0.07, 0.14),
            exposure: 1.10,
            shadow_focus: DEFAULT_SHADOW_FOCUS,
            shadow_extent: DEFAULT_SHADOW_EXTENT,
            fog: 0.0,
            fire: [0.0; 4],
        }
    }

    /// Computes the orthographic view-projection matrix for the key light's shadow map.
    pub fn light_view_projection(&self) -> Mat4 {
        let dir = self.key_dir.normalize_or_zero();
        let dir = if dir.length_squared() < 1e-6 {
            Vec3::new(-0.45, -0.52, -0.72).normalize()
        } else {
            dir
        };

        let focus = self.shadow_focus;
        let e = self.shadow_extent.max(0.05);
        // Deep enough for tall things in wide scenes.
        let back = (1.5 * e).max(8.0);
        let light_pos = focus - dir * back;
        let up = if dir.y.abs() > 0.98 {
            Vec3::Z
        } else {
            Vec3::Y
        };

        let view = Mat4::look_at_rh(light_pos, focus, up);
        let proj = Mat4::orthographic_rh(-e, e, -e, e, 0.5, 2.0 * back + 2.0);
        proj * view
    }
}

/// CPU-side indexed skinned mesh ready for upload to `HumanPbrPipeline`.
#[derive(Clone, Debug)]
pub struct HumanMeshData {
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
}

/// Single skinned or rigid draw submission for `HumanPbrPipeline`.
#[derive(Clone, Debug)]
pub struct HumanDrawCall {
    pub mesh_id: usize,
    pub model: Mat4,
    pub material: HumanMaterial,
    pub bone_matrices: Vec<Mat4>,
}

// --- GPU Uniform Buffers (16-byte aligned, matching WGSL byte-for-byte) ---

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SceneUniform {
    view_proj: [[f32; 4]; 4],
    light_vp: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    key_dir: [f32; 4],
    key_color: [f32; 4],
    fill_dir: [f32; 4],
    fill_color: [f32; 4],
    rim_dir: [f32; 4],
    rim_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    cloud_shadow: [f32; 4],
    fire: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    base_color: [f32; 4],
    pbr_params: [f32; 4],
    sss_and_detail: [f32; 4],
    extra_params: [f32; 4],
    bones: [[[f32; 4]; 4]; MAX_BONES],
}

impl ObjectUniform {
    fn from_draw(draw: &HumanDrawCall) -> Self {
        let identity = Mat4::IDENTITY.to_cols_array_2d();
        let mut bones = [identity; MAX_BONES];
        let count = draw.bone_matrices.len().min(MAX_BONES);
        for (dst, src) in bones.iter_mut().zip(draw.bone_matrices.iter().take(count)) {
            *dst = src.to_cols_array_2d();
        }

        let m = draw.material;
        let use_skinning = if draw.bone_matrices.is_empty() {
            0.0
        } else {
            1.0
        };

        Self {
            model: draw.model.to_cols_array_2d(),
            base_color: m.base_color,
            pbr_params: [
                m.roughness,
                m.metallic,
                m.sss_strength,
                (m.shader_mode as u32) as f32,
            ],
            sss_and_detail: [
                m.sss_color[0],
                m.sss_color[1],
                m.sss_color[2],
                m.pore_detail_scale,
            ],
            extra_params: [m.ao_strength, m.curvature_scale, use_skinning, 0.0],
            bones,
        }
    }
}

struct GpuHumanMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    num_vertices: usize,
    num_indices: u32,
}

struct ObjectUniformSlot {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Complete photorealistic human PBR rendering pipeline (shadow pass + 4-mode PBR scene pass).
pub struct HumanPbrPipeline {
    shadow_pipeline: wgpu::RenderPipeline,
    scene_pipeline: wgpu::RenderPipeline,
    hair_shadow_pipeline: wgpu::RenderPipeline,
    hair_scene_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    solid_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    leaf_shadow_pipeline: wgpu::RenderPipeline,
    ground_pipeline: wgpu::RenderPipeline,
    lava_pipeline: wgpu::RenderPipeline,
    wood_pipeline: wgpu::RenderPipeline,
    fire_pipeline: wgpu::RenderPipeline,
    grass_pipeline: wgpu::RenderPipeline,
    leaf_pipeline: wgpu::RenderPipeline,
    matte_pipeline: wgpu::RenderPipeline,

    _shadow_texture: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_light_vp_buffer: wgpu::Buffer,
    shadow_light_bind_group: wgpu::BindGroup,

    scene_uniform_buffer: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    scene_parts: SceneParts,
    /// Texture, and corner and inverse size in meters; zero without clouds.
    cloud_shadow: (wgpu::Texture, [f32; 4]),

    _sss_lut_texture: wgpu::Texture,
    _pore_normal_texture: wgpu::Texture,
    _eye_iris_texture: wgpu::Texture,

    object_bind_group_layout: wgpu::BindGroupLayout,
    object_slots: Vec<ObjectUniformSlot>,

    meshes: Vec<GpuHumanMesh>,
}

/// What the scene bind group is made of, to build it again when cloud shadows change size.
struct SceneParts {
    layout: wgpu::BindGroupLayout,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    sss_lut_view: wgpu::TextureView,
    pore_normal_view: wgpu::TextureView,
    eye_iris_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
}

impl SceneParts {
    fn group(&self, device: &wgpu::Device, uniform: &wgpu::Buffer, clouds: &wgpu::Texture) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("human_scene_bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.sss_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.pore_normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.eye_iris_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&clouds.create_view(&wgpu::TextureViewDescriptor::default())),
                },
            ],
        })
    }
}

fn shadow_texture_for_clouds(device: &wgpu::Device, queue: &wgpu::Queue, size: [u32; 2], light: &[u8]) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud_shadow_texture"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_cloud_shadow(queue, &texture, light);
    texture
}

fn write_cloud_shadow(queue: &wgpu::Queue, texture: &wgpu::Texture, light: &[u8]) {
    queue.write_texture(
        texture.as_image_copy(),
        light,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(texture.width()),
            rows_per_image: Some(texture.height()),
        },
        texture.size(),
    );
}

/// Share of sunlight that reaches the ground on a square map, such as under smoke.
#[derive(Clone, Debug)]
pub struct GroundLight {
    /// Spots along each side.
    pub count: u32,
    /// Lowest x and z, and width, m.
    pub corner: [f32; 2],
    pub size: f32,
    /// 0 to 255 for each spot, x first.
    pub light: Vec<u8>,
}

impl HumanPbrPipeline {
    /// Sets where clouds dim the key light: share of light by x and z, the size of that grid, and
    /// its corner and the inverse of its extent in meters. `None` for a clear sky.
    pub fn set_cloud_shadow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shadow: Option<([u32; 2], Vec<u8>, [f32; 4])>,
    ) {
        let Some((size, light, place)) = shadow else {
            self.cloud_shadow.1 = [0.0; 4];
            return;
        };
        let texture = &self.cloud_shadow.0;
        if [texture.width(), texture.height()] == size {
            write_cloud_shadow(queue, texture, &light);
        } else {
            let texture = shadow_texture_for_clouds(device, queue, size, &light);
            self.scene_bind_group = self.scene_parts.group(device, &self.scene_uniform_buffer, &texture);
            self.cloud_shadow.0 = texture;
        }
        self.cloud_shadow.1 = place;
    }

    /// Creates the shadow map, procedural skin/pore/iris textures, bind groups, and both render pipelines.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> Self {
        // 1. Shadow depth texture (2048x2048 Depth32Float, WebGL2 downlevel compliant).
        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("human_shadow_map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("human_shadow_comparison_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // 2. Generate & upload procedural skin SSS LUT, pore detail normal map, and iris eye texture.
        let sss_lut_data = generate_skin_sss_lut(SSS_LUT_SIZE);
        let pore_data = generate_pore_detail_normal(PORE_TEX_SIZE);
        let iris_data = generate_iris_eye_texture(IRIS_TEX_SIZE);

        let sss_lut_texture = upload_procedural_texture(
            device,
            queue,
            "human_sss_lut",
            &sss_lut_data,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let pore_normal_texture = upload_procedural_texture(
            device,
            queue,
            "human_pore_normal_tex",
            &pore_data,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let eye_iris_texture = upload_procedural_texture(
            device,
            queue,
            "human_eye_iris_tex",
            &iris_data,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );

        let sss_lut_view = sss_lut_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let pore_normal_view =
            pore_normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let eye_iris_view = eye_iris_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Repeat addressing allows seamless tiling for pore_normal_tex; LUT & eye UVs are clamped in WGSL.
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("human_linear_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // 3. Uniform buffers & Bind Group Layouts.
        let default_light_vp = HumanLightRig::studio_portrait()
            .light_view_projection()
            .to_cols_array_2d();
        let shadow_light_vp_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("human_shadow_light_vp_buffer"),
                contents: bytemuck::bytes_of(&default_light_vp),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let shadow_light_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("human_shadow_light_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let shadow_light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("human_shadow_light_bg"),
            layout: &shadow_light_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: shadow_light_vp_buffer.as_entire_binding(),
            }],
        });

        let initial_scene = SceneUniform::zeroed();
        let scene_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("human_scene_uniform_buffer"),
            contents: bytemuck::bytes_of(&initial_scene),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("human_scene_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let cloud_shadow = shadow_texture_for_clouds(device, queue, [1, 1], &[255]);
        let scene_parts = SceneParts {
            layout: scene_bgl.clone(),
            shadow_view: shadow_view.clone(),
            shadow_sampler: shadow_sampler.clone(),
            sss_lut_view: sss_lut_view.clone(),
            pore_normal_view: pore_normal_view.clone(),
            eye_iris_view: eye_iris_view.clone(),
            linear_sampler: linear_sampler.clone(),
        };
        let scene_bind_group = scene_parts.group(device, &scene_uniform_buffer, &cloud_shadow);

        let object_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("human_object_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        // 4. Compile WGSL shaders & create shadow + PBR pipelines.
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("human_shadow_depth_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shadow_depth.wgsl").into()),
        });

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("human_shadow_pipeline_layout"),
                bind_group_layouts: &[&shadow_light_bgl, &object_bind_group_layout],
                push_constant_ranges: &[],
            });

        let make_shadow_pipeline = |label, entry_point, cull_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some(entry_point),
                buffers: &[SkinnedVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
        };
        let shadow_pipeline =
            make_shadow_pipeline("human_shadow_pipeline", "vs_shadow", Some(wgpu::Face::Back));
        // Strand ribbons have no meaningful back side.
        let hair_shadow_pipeline =
            make_shadow_pipeline("hair_shadow_pipeline", "vs_shadow_hair", None);

        let leaf_shadow_pipeline = make_shadow_pipeline("leaf_shadow_pipeline", "vs_shadow_leaf", None);

        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("human_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/human_pbr.wgsl"),
                    include_str!("shaders/hair_strands.wgsl"),
                    include_str!("shaders/debug_overlay.wgsl"),
                    include_str!("shaders/water.wgsl"),
                    include_str!("shaders/plants.wgsl"),
                    include_str!("shaders/fire.wgsl"),
                    "\n",
                    include_str!("shaders/mud.wgsl"),
                    include_str!("shaders/lava.wgsl")
                )
                .into(),
            ),
        });

        let scene_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("human_pbr_pipeline_layout"),
                bind_group_layouts: &[&scene_bgl, &object_bind_group_layout],
                push_constant_ranges: &[],
            });

        let make_scene_pipeline = |label, vs, fs, cull_mode, blend, alpha_to_coverage_enabled, depth_compare| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_shader,
                entry_point: Some(vs),
                buffers: &[SkinnedVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some(fs),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                // Flames hide nothing.
                depth_write_enabled: vs != "vs_fire",
                depth_compare,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled,
            },
            multiview: None,
            cache: None,
        })
        };
        let scene_pipeline = make_scene_pipeline(
            "human_pbr_pipeline",
            "vs_main",
            "fs_main",
            Some(wgpu::Face::Back),
            Some(wgpu::BlendState::ALPHA_BLENDING),
            false,
            wgpu::CompareFunction::Less,
        );
        // Alpha-to-coverage gives order-independent soft strands without sorting.
        let hair_scene_pipeline = make_scene_pipeline(
            "hair_strand_pipeline",
            "vs_hair",
            "fs_hair",
            None,
            None,
            sample_count > 1,
            wgpu::CompareFunction::Less,
        );
        let overlay_pipeline = make_scene_pipeline(
            "debug_overlay_pipeline",
            "vs_overlay",
            "fs_overlay",
            Some(wgpu::Face::Back),
            None,
            false,
            wgpu::CompareFunction::Always,
        );
        let solid_pipeline = make_scene_pipeline(
            "debug_solid_pipeline",
            "vs_overlay",
            "fs_overlay",
            Some(wgpu::Face::Back),
            None,
            false,
            wgpu::CompareFunction::Less,
        );

        let water_pipeline = make_scene_pipeline(
            "water_pipeline",
            "vs_main",
            "fs_water",
            Some(wgpu::Face::Back),
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            false,
            wgpu::CompareFunction::Less,
        );

        let plant_pipeline = |label, vs, fs, cull| make_scene_pipeline(label, vs, fs, cull, None, false, wgpu::CompareFunction::Less);
        let grass_pipeline = plant_pipeline("grass_pipeline", "vs_grass", "fs_leaf", None);
        let leaf_pipeline = plant_pipeline("leaf_pipeline", "vs_leaf", "fs_leaf", None);
        let matte_pipeline = plant_pipeline("matte_pipeline", "vs_main", "fs_matte", Some(wgpu::Face::Back));

        let wood_pipeline = plant_pipeline("wood_pipeline", "vs_main", "fs_wood", Some(wgpu::Face::Back));
        let ground_pipeline = plant_pipeline("ground_pipeline", "vs_ground", "fs_ground", Some(wgpu::Face::Back));
        let lava_pipeline = plant_pipeline("lava_pipeline", "vs_ground", "fs_lava", Some(wgpu::Face::Back));
        let fire_pipeline = make_scene_pipeline(
            "fire_pipeline",
            "vs_fire",
            "fs_fire",
            None,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            false,
            wgpu::CompareFunction::Less,
        );

        Self {
            wood_pipeline,
            ground_pipeline,
            lava_pipeline,
            fire_pipeline,
            leaf_shadow_pipeline,
            grass_pipeline,
            leaf_pipeline,
            matte_pipeline,
            shadow_pipeline,
            scene_pipeline,
            hair_shadow_pipeline,
            hair_scene_pipeline,
            overlay_pipeline,
            solid_pipeline,
            water_pipeline,
            _shadow_texture: shadow_texture,
            shadow_view,
            shadow_light_vp_buffer,
            shadow_light_bind_group,
            scene_uniform_buffer,
            scene_bind_group,
            scene_parts,
            cloud_shadow: (cloud_shadow, [0.0; 4]),
            _sss_lut_texture: sss_lut_texture,
            _pore_normal_texture: pore_normal_texture,
            _eye_iris_texture: eye_iris_texture,
            object_bind_group_layout,
            object_slots: Vec::new(),
            meshes: Vec::new(),
        }
    }

    /// Uploads a skinned mesh to the GPU and returns its `mesh_id` handle.
    pub fn upload_mesh(&mut self, device: &wgpu::Device, data: &HumanMeshData) -> usize {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("human_mesh_vertex_buffer"),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("human_mesh_index_buffer"),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });

        let id = self.meshes.len();
        self.meshes.push(GpuHumanMesh {
            vertex_buffer,
            index_buffer,
            num_vertices: data.vertices.len(),
            num_indices: data.indices.len() as u32,
        });
        id
    }

    /// Swaps a mesh for another of any size, for surfaces that split and join, such as water.
    pub fn replace_mesh(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mesh_id: usize, data: &HumanMeshData) {
        let Some(mesh) = self.meshes.get_mut(mesh_id) else {
            log::warn!("HumanPbrPipeline::replace_mesh: invalid mesh_id {mesh_id}");
            return;
        };
        mesh.num_vertices = data.vertices.len();
        mesh.num_indices = data.indices.len() as u32;
        let fill = |buffer: &mut wgpu::Buffer, bytes: &[u8], usage: wgpu::BufferUsages| {
            if bytes.len() as u64 > buffer.size() {
                // Room to grow, so that this stays rare.
                *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("human_mesh_dynamic_buffer"),
                    size: (bytes.len() as u64 * 3 / 2).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if !bytes.is_empty() {
                queue.write_buffer(buffer, 0, bytes);
            }
        };
        fill(&mut mesh.vertex_buffer, bytemuck::cast_slice(&data.vertices), wgpu::BufferUsages::VERTEX);
        fill(&mut mesh.index_buffer, bytemuck::cast_slice(&data.indices), wgpu::BufferUsages::INDEX);
    }

    /// Streams updated vertex positions/normals/tangents (e.g. facial blendshapes) into an existing mesh.
    pub fn update_mesh_vertices(
        &mut self,
        queue: &wgpu::Queue,
        mesh_id: usize,
        vertices: &[SkinnedVertex],
    ) {
        let Some(mesh) = self.meshes.get(mesh_id) else {
            log::warn!("HumanPbrPipeline::update_mesh_vertices: invalid mesh_id {mesh_id}");
            return;
        };
        if vertices.is_empty() {
            return;
        }
        let count = vertices.len().min(mesh.num_vertices);
        queue.write_buffer(
            &mesh.vertex_buffer,
            0,
            bytemuck::cast_slice(&vertices[..count]),
        );
    }

    /// Uploads scene lighting, camera, shadow matrix, and per-draw object/bone uniforms before recording passes.
    ///
    /// Call once per frame before [`Self::record_shadow_pass`] and [`Self::record_scene_pass`]
    /// so `RenderPass<'a>` borrows remain strictly immutable and borrow-checker clean.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera3D,
        light_rig: &HumanLightRig,
        draws: &[HumanDrawCall],
        viewport_height: u32,
    ) {
        let light_vp = light_rig.light_view_projection();
        let light_vp_cols = light_vp.to_cols_array_2d();
        queue.write_buffer(
            &self.shadow_light_vp_buffer,
            0,
            bytemuck::bytes_of(&light_vp_cols),
        );

        let key_dir = light_rig.key_dir.normalize_or_zero();
        let fill_dir = light_rig.fill_dir.normalize_or_zero();
        let rim_dir = light_rig.rim_dir.normalize_or_zero();

        // World-space height of one pixel at unit distance: lets the hair vertex shader keep
        // strands from shrinking below what MSAA can resolve.
        let pixel_scale =
            2.0 * (camera.fov_y_radians * 0.5).tan() / viewport_height.max(1) as f32;

        let scene_uniform = SceneUniform {
            view_proj: camera.view_projection_matrix().to_cols_array_2d(),
            light_vp: light_vp_cols,
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            key_dir: [key_dir.x, key_dir.y, key_dir.z, 0.0],
            key_color: [
                light_rig.key_color.x,
                light_rig.key_color.y,
                light_rig.key_color.z,
                light_rig.key_intensity,
            ],
            fill_dir: [fill_dir.x, fill_dir.y, fill_dir.z, 0.0],
            fill_color: [
                light_rig.fill_color.x,
                light_rig.fill_color.y,
                light_rig.fill_color.z,
                light_rig.fill_intensity,
            ],
            rim_dir: [rim_dir.x, rim_dir.y, rim_dir.z, light_rig.fog],
            rim_color: [
                light_rig.rim_color.x,
                light_rig.rim_color.y,
                light_rig.rim_color.z,
                light_rig.rim_intensity,
            ],
            ambient_sky: [
                light_rig.ambient_sky.x,
                light_rig.ambient_sky.y,
                light_rig.ambient_sky.z,
                light_rig.exposure,
            ],
            ambient_ground: [
                light_rig.ambient_ground.x,
                light_rig.ambient_ground.y,
                light_rig.ambient_ground.z,
                pixel_scale,
            ],
            cloud_shadow: self.cloud_shadow.1,
            fire: light_rig.fire,
        };
        queue.write_buffer(
            &self.scene_uniform_buffer,
            0,
            bytemuck::bytes_of(&scene_uniform),
        );

        self.ensure_and_write_object_slots(device, queue, draws);
    }

    /// Records the depth-only shadow pass into `encoder` using uniforms prepared by [`Self::prepare`].
    pub fn record_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        draws: &[HumanDrawCall],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("human_shadow_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_bind_group(0, &self.shadow_light_bind_group, &[]);

        for (slot_idx, draw) in draws.iter().enumerate() {
            let Some(mesh) = self.meshes.get(draw.mesh_id) else {
                continue;
            };
            let Some(slot) = self.object_slots.get(slot_idx) else {
                continue;
            };
            if mesh.num_indices == 0 {
                continue;
            }
            // Strands are stored in random order, so half of them is an even subset. They are
            // drawn at double width, which keeps the volume's density for half the cost.
            let (pipeline, num_indices) = match draw.material.shader_mode {
                ShaderMode::DebugOverlay | ShaderMode::Water | ShaderMode::Grass | ShaderMode::Fire => continue,
                ShaderMode::Leaves => (&self.leaf_shadow_pipeline, mesh.num_indices),
                ShaderMode::HairStrands => (
                    &self.hair_shadow_pipeline,
                    (mesh.num_indices / 2).next_multiple_of(6),
                ),
                _ => (&self.shadow_pipeline, mesh.num_indices),
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &slot.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..num_indices, 0, 0..1);
        }
    }

    /// Records the main 4-mode photorealistic human PBR pass using uniforms prepared by [`Self::prepare`].
    pub fn record_scene_pass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        draws: &[HumanDrawCall],
    ) {
        pass.set_bind_group(0, &self.scene_bind_group, &[]);

        for (slot_idx, draw) in draws.iter().enumerate() {
            let Some(mesh) = self.meshes.get(draw.mesh_id) else {
                continue;
            };
            let Some(slot) = self.object_slots.get(slot_idx) else {
                continue;
            };
            if mesh.num_indices == 0 {
                continue;
            }
            pass.set_pipeline(match draw.material.shader_mode {
                ShaderMode::HairStrands => &self.hair_scene_pipeline,
                ShaderMode::DebugOverlay => &self.overlay_pipeline,
                ShaderMode::DebugSolid => &self.solid_pipeline,
                ShaderMode::Water => &self.water_pipeline,
                ShaderMode::Grass => &self.grass_pipeline,
                ShaderMode::Leaves => &self.leaf_pipeline,
                ShaderMode::Matte => &self.matte_pipeline,
                ShaderMode::Wood => &self.wood_pipeline,
                ShaderMode::Fire => &self.fire_pipeline,
                ShaderMode::Ground => &self.ground_pipeline,
                ShaderMode::Lava => &self.lava_pipeline,
                _ => &self.scene_pipeline,
            });
            pass.set_bind_group(1, &slot.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
        }
    }

    /// Convenience method: uploads light/object uniforms and executes the depth-only shadow pass.
    pub fn render_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        light_rig: &HumanLightRig,
        draws: &[HumanDrawCall],
    ) {
        let light_vp_cols = light_rig.light_view_projection().to_cols_array_2d();
        queue.write_buffer(
            &self.shadow_light_vp_buffer,
            0,
            bytemuck::bytes_of(&light_vp_cols),
        );
        self.ensure_and_write_object_slots(device, queue, draws);
        self.record_shadow_pass(encoder, draws);
    }

    /// Convenience method: uploads scene/object uniforms and records the main PBR pass.
    pub fn render_scene<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'a>,
        camera: &Camera3D,
        light_rig: &HumanLightRig,
        draws: &[HumanDrawCall],
        viewport_height: u32,
    ) {
        self.prepare(device, queue, camera, light_rig, draws, viewport_height);
        let this: &'a Self = &*self;
        this.record_scene_pass(pass, draws);
    }

    fn ensure_and_write_object_slots(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draws: &[HumanDrawCall],
    ) {
        while self.object_slots.len() < draws.len() {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("human_object_uniform_buffer"),
                size: std::mem::size_of::<ObjectUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("human_object_bg"),
                layout: &self.object_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            self.object_slots.push(ObjectUniformSlot { buffer, bind_group });
        }

        for (slot, draw) in self.object_slots.iter().zip(draws.iter()) {
            let uniform = ObjectUniform::from_draw(draw);
            queue.write_buffer(&slot.buffer, 0, bytemuck::bytes_of(&uniform));
        }
    }
}

fn upload_procedural_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    tex: &ProceduralTexture2D,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: tex.width.max(1),
                height: tex.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &tex.rgba8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_vertex_layouts_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<SkinnedVertex>(), 80);
        assert_eq!(std::mem::size_of::<SceneUniform>(), 304);
        assert_eq!(std::mem::size_of::<ObjectUniform>(), 128 + MAX_BONES * 64);
        assert!(std::mem::size_of::<ObjectUniform>() <= 16_384);
    }

    #[test]
    fn material_and_light_presets_are_valid() {
        assert_eq!(HumanMaterial::skin().shader_mode, ShaderMode::HumanSkin);
        assert_eq!(HumanMaterial::eye().shader_mode, ShaderMode::HumanEye);
        assert_eq!(HumanMaterial::hair().shader_mode, ShaderMode::HumanHair);
        assert_eq!(
            HumanMaterial::standard([1.0; 4]).shader_mode,
            ShaderMode::StandardPbr
        );

        for rig in [
            HumanLightRig::studio_portrait(),
            HumanLightRig::golden_hour(),
            HumanLightRig::cool_scifi(),
        ] {
            let vp = rig.light_view_projection();
            assert!(vp.is_finite());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn human_pbr_wgsl_shaders_and_pipeline_validate_on_gpu() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }));
        let Some(adapter) = adapter else {
            return; // Skip gracefully on headless CI without GPU adapter
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("wgsl_validation_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create validation GPU device");

        let _pipeline = HumanPbrPipeline::new(
            &device,
            &queue,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Depth32Float,
            4,
        );
    }
}
