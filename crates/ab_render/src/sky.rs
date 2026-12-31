//! Sky, sun and volumetric clouds.
//!
//! [`Atmosphere`] works out the color of the sky and of sunlight from how air and haze scatter
//! light. [`SkyPipeline`] draws it behind everything, with clouds from a 3D grid of droplets
//! ([`CloudVolume`]) that light fades through, and an endless ground if wanted.
//!
//! Scattering by air (5.8, 13.5 and 33.1 per 1000 km for red, green and blue, fading over 8 km of
//! height) and haze (over 1.2 km) follows Bruneton & Neyret (2008). Light that is scattered many
//! times, in the sky and inside clouds, is approximated.
//!
//! Clouds are always behind meshes: a mesh cannot be inside or beyond one.

use ab_math::{Camera3D, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::pbr_human::HumanLightRig;

const EARTH: f32 = 6.36e6;
const AIR: Vec3 = Vec3::new(5.8e-6, 13.5e-6, 33.1e-6);
const AIR_HEIGHT: f32 = 8000.0;
const HAZE_HEIGHT: f32 = 1200.0;
/// How strongly haze scatters forward.
const HAZE_FORWARD: f32 = 0.76;
const PI: f32 = std::f32::consts::PI;

/// Clear air lit by the sun.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    /// Toward the sun.
    pub sun: Vec3,
    /// Sunlight above the air. The studio lights of the engine are 1 to 3.
    pub intensity: f32,
    /// Scattering by haze at the ground, 1/m. Clear air: 1e-5; hazy: 1e-4.
    pub haze: f32,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self { sun: Vec3::new(0.4, 0.6, 0.5).normalize(), intensity: 4.6, haze: 2e-5 }
    }
}

impl Atmosphere {
    /// Air and haze above a point, along a direction, as if all were at ground density.
    fn amounts(height: f32, up: f32) -> (f32, f32) {
        const STEPS: usize = 8;
        let radius = EARTH + height.max(0.0);
        let half = radius * up;
        let top = EARTH + 60_000.0;
        let length = (half * half + top * top - radius * radius).max(0.0).sqrt() - half;
        let (mut air, mut haze, mut before) = (0.0, 0.0, 0.0);
        for i in 0..STEPS {
            // Short steps first, where the air is thick.
            let end = length * ((i + 1) as f32 / STEPS as f32).powi(2);
            let t = 0.5 * (before + end);
            let high = (radius * radius + t * t + 2.0 * half * t).sqrt() - EARTH;
            air += (-high / AIR_HEIGHT).exp() * (end - before);
            haze += (-high / HAZE_HEIGHT).exp() * (end - before);
            before = end;
        }
        (air, haze)
    }

    fn passed(&self, (air, haze): (f32, f32)) -> Vec3 {
        // Haze also swallows a tenth of the light.
        let depth = AIR * air + Vec3::splat(self.haze * 1.1 * haze);
        Vec3::new((-depth.x).exp(), (-depth.y).exp(), (-depth.z).exp())
    }

    /// Direct sunlight at a height, m.
    pub fn sunlight(&self, height: f32) -> Vec3 {
        let up = self.sun.y;
        // The sun sets.
        let visible = ((up + 0.02) / 0.03).clamp(0.0, 1.0);
        self.passed(Self::amounts(height, up.max(0.0))) * self.intensity * visible
    }

    /// Light from the sky toward the ground: the part from air, and that from haze before its
    /// strong forward peak is applied.
    fn scattered(&self, dir: Vec3) -> (Vec3, Vec3) {
        const STEPS: usize = 20;
        let up = dir.y.max(0.0);
        let half = EARTH * up;
        let top = EARTH + 60_000.0;
        let length = (half * half + top * top - EARTH * EARTH).sqrt() - half;
        let cos = dir.dot(self.sun);
        let phase = 3.0 / (16.0 * PI) * (1.0 + cos * cos);
        let (mut air_light, mut haze_light) = (Vec3::ZERO, Vec3::ZERO);
        let (mut air, mut haze, mut before) = (0.0, 0.0, 0.0);
        for i in 0..STEPS {
            let end = length * ((i + 1) as f32 / STEPS as f32).powi(2);
            let (t, step) = (0.5 * (before + end), end - before);
            before = end;
            let high = (EARTH * EARTH + t * t + 2.0 * half * t).sqrt() - EARTH;
            let (a, h) = ((-high / AIR_HEIGHT).exp() * step, (-high / HAZE_HEIGHT).exp() * step);
            let seen = self.passed((air + 0.5 * a, haze + 0.5 * h));
            air += a;
            haze += h;
            let lit = self.sunlight(high) * seen;
            // Light scattered more than once, taken to be even in all directions (estimate).
            let again = lit * 0.45 / (4.0 * PI) + self.sunlight(6000.0) * seen * 0.012;
            air_light += AIR * a * (lit * phase + again);
            haze_light += lit * self.haze * h;
            air_light += again * self.haze * h;
        }
        (air_light, haze_light)
    }

    /// Color of the clear sky in a direction. Below the horizon it stays that of the horizon.
    pub fn sky(&self, dir: Vec3) -> Vec3 {
        let dir = dir.with_y(dir.y.max(0.0)).normalize_or(Vec3::Y);
        let (air, haze) = self.scattered(dir);
        let g = HAZE_FORWARD;
        let cos = dir.dot(self.sun);
        let forward = (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * cos).powf(1.5));
        air + haze * forward
    }

    /// Average light from the upper half of the sky.
    pub fn ambient(&self) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut weight = 0.0;
        for i in 0..4 {
            let up = (i as f32 + 0.5) / 4.0;
            for j in 0..8 {
                let (sin, cos) = (j as f32 / 8.0 * 2.0 * PI).sin_cos();
                let side = (1.0 - up * up).sqrt();
                sum += self.sky(Vec3::new(side * cos, up, side * sin)) * up;
                weight += up;
            }
        }
        sum / weight
    }

    /// Lights for meshes that stand in this air. `ground` is the color of the land or sea.
    pub fn light_rig(&self, ground: Vec3) -> HumanLightRig {
        let sun = self.sunlight(0.0);
        let sky = self.ambient();
        let strength = sun.max_element().max(1e-4);
        HumanLightRig {
            key_dir: -self.sun,
            key_color: sun / strength,
            key_intensity: strength,
            fill_intensity: 0.0,
            rim_intensity: 0.0,
            key_spread: 0.00465,
            ambient_sky: sky,
            ambient_ground: ground * (sky + sun * self.sun.y.max(0.0) / PI),
            ..HumanLightRig::studio_portrait()
        }
    }

    /// Color of the horizon as it ends up on the screen, for hazing far things into it.
    pub fn horizon_on_screen(&self, dir: Vec3, exposure: f32) -> Vec3 {
        let c = self.sky(dir.with_y(0.0)) * exposure;
        let one = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
        Vec3::new(one(c.x), one(c.y), one(c.z))
    }
}

/// Droplets and rain on a grid, ready to draw. Repeats sideways.
#[derive(Clone, Debug)]
pub struct CloudVolume {
    /// Cells along x, along z, and up.
    pub size: [u32; 3],
    /// Meters along x, up, and along z.
    pub extent: Vec3,
    /// Position of the grid's corner, m; moves with the wind.
    pub offset: [f32; 2],
    /// Heights between which there is anything to see, m.
    pub heights: [f32; 2],
    /// By x, then z, then height: droplets and rain (see [`Self::texel`]), then how much lies
    /// between here and the sun, and between here and the open sky.
    pub texels: Vec<[u8; 4]>,
}

impl CloudVolume {
    /// Light lost per meter that the droplet and rain channels can show at most.
    pub const MOST_CLOUD: f32 = 0.2;
    pub const MOST_RAIN: f32 = 0.02;

    /// Packs one cell: light lost per meter to droplets and rain, and optical depth to sun and sky.
    pub fn texel(cloud: f32, rain: f32, to_sun: f32, to_sky: f32) -> [u8; 4] {
        // Square roots and fractions keep detail in thin parts.
        let thin = |v: f32, most: f32| ((v / most).clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8;
        let deep = |v: f32| (v / (v + 8.0) * 255.0 + 0.5) as u8;
        [thin(cloud, Self::MOST_CLOUD), thin(rain, Self::MOST_RAIN), deep(to_sun), deep(to_sky)]
    }

    fn sunlight_on_ground(&self) -> impl Iterator<Item = f32> + '_ {
        let layer = (self.size[0] * self.size[1]) as usize;
        self.texels[..layer].iter().map(|t| {
            let b = f32::from(t[2]) / 255.0;
            // Light bounced through droplets counts too; see `ground_light` in the shader.
            1.0 / (1.0 + 0.1125 * 8.0 * b / (1.0 - b).max(1e-3))
        })
    }
}

/// What to draw as sky.
#[derive(Clone, Copy, Debug)]
pub struct SkySettings {
    pub air: Atmosphere,
    pub exposure: f32,
    /// Color of an endless plain at height zero, if one should be drawn.
    pub ground: Option<Vec3>,
    /// Where between the last two cloud volumes the clouds are, 0..1.
    pub blend: f32,
    /// Seconds, for the slow boil of small detail.
    pub time: f32,
    /// How much finer detail than the grid is added to cloud edges, 0..1.
    pub detail: f32,
    /// Whether clouds go on beyond the grid by repeating, or the sky is clear there.
    pub repeat: bool,
    /// Light lost to fog per meter near the ground, and how deep the fog is, m.
    pub fog: f32,
    pub fog_depth: f32,
    /// Most samples along a view ray. More is smoother and slower.
    pub steps: u32,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            air: Atmosphere::default(),
            exposure: 1.05,
            ground: None,
            blend: 1.0,
            time: 0.0,
            detail: 0.75,
            repeat: true,
            fog: 0.0,
            fog_depth: 150.0,
            steps: 160,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyUniform {
    /// Camera axes, scaled to the edges of the view; `eye.w` is the exposure.
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sunlight: [f32; 4],
    ambient: [f32; 4],
    /// Color, and whether to draw it.
    ground: [f32; 4],
    /// Size of the volume; `w` is the blend.
    extent: [f32; 4],
    /// Offset of the volume, then the heights with clouds.
    place: [f32; 4],
    /// Size of a cell, detail, steps, time.
    detail: [f32; 4],
    /// Fading by air per meter at the ground; `w` is that of haze alone.
    fade: [f32; 4],
}

const TABLE: u32 = 64;
const NOISE: u32 = 64;

/// Draws the sky at half size, then lays it behind the scene.
pub struct SkyPipeline {
    march: wgpu::RenderPipeline,
    lay: wgpu::RenderPipeline,
    march_layout: wgpu::BindGroupLayout,
    lay_layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    table: wgpu::Texture,
    table_for: Option<Atmosphere>,
    noise: wgpu::TextureView,
    smooth: wgpu::Sampler,
    repeat: wgpu::Sampler,
    volumes: [wgpu::TextureView; 2],
    /// Latest volumes: extent, offset and heights.
    data: Option<[CloudVolume; 2]>,
    march_group: Option<wgpu::BindGroup>,
    target: Option<(wgpu::TextureView, wgpu::BindGroup, (u32, u32))>,
}

fn half(v: f32) -> u16 {
    // Positive, in range, and never tiny enough to matter below the smallest normal number.
    let bits = v.clamp(0.0, 60_000.0).to_bits();
    let exponent = (bits >> 23) as i32 - 112;
    if exponent <= 0 {
        0
    } else {
        ((exponent as u32) << 10 | (bits >> 13 & 0x3ff)) as u16
    }
}

/// Billowy noise that repeats: soft lumps, then cells at three sizes.
fn cloud_noise() -> Vec<[u8; 4]> {
    let hash = |x: u32, y: u32, z: u32, salt: u32| {
        let mut h = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263) ^ z.wrapping_mul(2_147_483_647) ^ salt.wrapping_mul(1_274_126_177);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        h ^= h >> 16;
        (h & 0xffff) as f32 / 65535.0
    };
    // One feature point in each of `n` cells per side.
    let points = |n: u32| -> Vec<Vec3> {
        (0..n * n * n)
            .map(|i| {
                let (x, y, z) = (i % n, i / n % n, i / (n * n));
                Vec3::new(hash(x, y, z, n), hash(x, y, z, n + 77), hash(x, y, z, n + 154))
            })
            .collect()
    };
    let sizes = [4_u32, 8, 16];
    let grids = sizes.map(points);
    let near = |g: usize, p: Vec3| {
        let n = sizes[g] as i32;
        let q = p * n as f32;
        let c = q.floor();
        let mut best = 1.0_f32;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let cell = c + Vec3::new(dx as f32, dy as f32, dz as f32);
                    let wrap = |v: f32| (v as i32).rem_euclid(n);
                    let at = wrap(cell.x) + n * (wrap(cell.y) + n * wrap(cell.z));
                    best = best.min((cell + grids[g][at as usize] - q).length_squared());
                }
            }
        }
        1.0 - best.sqrt()
    };
    let lumps = |p: Vec3, n: u32| {
        let q = p * n as f32;
        let c = q.floor();
        let t = q - c;
        let t = t * t * (3.0 - 2.0 * t);
        let (x, y, z) = (c.x as u32, c.y as u32, c.z as u32);
        let v = |i: u32, j: u32, k: u32| hash((x + i) % n, (y + j) % n, (z + k) % n, n + 500);
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let row = |j, k| mix(v(0, j, k), v(1, j, k), t.x);
        mix(mix(row(0, 0), row(1, 0), t.y), mix(row(0, 1), row(1, 1), t.y), t.z)
    };
    let mut out = Vec::with_capacity((NOISE * NOISE * NOISE) as usize);
    for i in 0..NOISE * NOISE * NOISE {
        let p = Vec3::new((i % NOISE) as f32, (i / NOISE % NOISE) as f32, (i / (NOISE * NOISE)) as f32) / NOISE as f32;
        let soft = 0.55 * lumps(p, 4) + 0.3 * lumps(p, 8) + 0.15 * lumps(p, 16);
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
        out.push([byte(soft), byte(near(0, p)), byte(near(1, p)), byte(near(2, p))]);
    }
    out
}

impl SkyPipeline {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
        samples: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sky.wgsl").into()),
        });
        let texture = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let (flat, solid) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D3);
        let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_march_layout"),
            entries: &[
                uniform_entry,
                texture(1, flat),
                texture(2, solid),
                texture(3, solid),
                texture(4, solid),
                sampler(5),
                sampler(6),
            ],
        });
        let lay_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky_lay_layout"),
            entries: &[uniform_entry, texture(1, flat), sampler(5)],
        });
        let pipeline = |label, entry, layout: &wgpu::BindGroupLayout, format, behind: bool| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_sky"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: behind.then(|| wgpu::DepthStencilState {
                    format: depth,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState { count: if behind { samples } else { 1 }, ..Default::default() },
                multiview: None,
                cache: None,
            })
        };
        let march = pipeline("sky_march", "fs_march", &march_layout, wgpu::TextureFormat::Rgba8UnormSrgb, false);
        let lay = pipeline("sky_lay", "fs_lay", &lay_layout, color, true);

        let table = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky_table"),
            size: wgpu::Extent3d { width: TABLE, height: TABLE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let sampler = |mode, up| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("sky_sampler"),
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: up,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let (clamp, wrap) = (wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::Repeat);
        Self {
            march,
            lay,
            march_layout,
            lay_layout,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky_uniform"),
                size: std::mem::size_of::<SkyUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            table,
            table_for: None,
            noise: Self::upload(device, queue, [NOISE; 3], &cloud_noise()),
            smooth: sampler(clamp, clamp),
            repeat: sampler(wrap, wrap),
            volumes: std::array::from_fn(|_| Self::upload(device, queue, [1; 3], &[[0; 4]])),
            data: None,
            march_group: None,
            target: None,
        }
    }

    fn upload(device: &wgpu::Device, queue: &wgpu::Queue, size: [u32; 3], texels: &[[u8; 4]]) -> wgpu::TextureView {
        let size = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky_volume"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * size.width),
                rows_per_image: Some(size.height),
            },
            size,
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Sets the two cloud volumes to blend between; both must have the same size.
    pub fn set_clouds(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, old: &CloudVolume, new: &CloudVolume) {
        let fits = |v: &CloudVolume| v.texels.len() == v.size.iter().product::<u32>() as usize && v.size == new.size;
        if !fits(old) || !fits(new) {
            log::warn!("cloud volumes of different or wrong size ignored");
            return;
        }
        self.volumes = [old, new].map(|v| Self::upload(device, queue, v.size, &v.texels));
        self.data = Some([old.clone(), new.clone()]);
        self.march_group = None;
    }

    pub fn clear_clouds(&mut self) {
        self.data = None;
    }

    /// Where cloud shadows fall now: share of sunlight by x and z, with the size of that grid, and
    /// its corner and the inverse of its extent.
    pub(crate) fn shadows(&self, blend: f32) -> Option<([u32; 2], Vec<u8>, [f32; 4])> {
        let [a, b] = self.data.as_ref()?;
        let light = a.sunlight_on_ground().zip(b.sunlight_on_ground());
        let bytes = light.map(|(a, b)| ((a + (b - a) * blend) * 255.0) as u8).collect();
        let mix = |i: usize| a.offset[i] + (b.offset[i] - a.offset[i]) * blend;
        Some(([a.size[0], a.size[1]], bytes, [mix(0), mix(1), 1.0 / b.extent.x, 1.0 / b.extent.z]))
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera3D,
        sky: &SkySettings,
        screen: (u32, u32),
    ) {
        let air = &sky.air;
        if self.table_for != Some(*air) {
            self.table_for = Some(*air);
            self.fill_table(queue, air);
        }
        let ahead = (camera.target - camera.eye).normalize_or(Vec3::NEG_Z);
        let right = ahead.cross(camera.up).normalize_or(Vec3::X);
        let up = right.cross(ahead);
        let tan = (camera.fov_y_radians * 0.5).tan();
        let four = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let blend = sky.blend.clamp(0.0, 1.0);
        let (extent, place, cell) = self.data.as_ref().map_or(([1.0, 1.0, 1.0, 0.0], [0.0; 4], 100.0), |[a, b]| {
            let mix = |a: f32, b: f32| a + (b - a) * blend;
            let place = [
                mix(a.offset[0], b.offset[0]),
                mix(a.offset[1], b.offset[1]),
                a.heights[0].min(b.heights[0]),
                a.heights[1].max(b.heights[1]),
            ];
            (four(b.extent, blend), place, b.extent.x / b.size[0] as f32)
        });
        let uniform = SkyUniform {
            right: four(right * tan * camera.aspect, f32::from(u8::from(sky.repeat))),
            up: four(up * tan, sky.fog),
            ahead: four(ahead, sky.fog_depth),
            eye: four(camera.eye, sky.exposure),
            sun: four(air.sun.normalize_or(Vec3::Y), HAZE_FORWARD),
            sunlight: four(air.sunlight(1500.0), 0.0),
            ambient: four(air.ambient(), 0.0),
            ground: four(sky.ground.unwrap_or(Vec3::ZERO), f32::from(u8::from(sky.ground.is_some()))),
            extent,
            place,
            detail: [cell, sky.detail, sky.steps.clamp(16, 400) as f32, sky.time % 100_000.0],
            fade: four(AIR + Vec3::splat(air.haze * 1.1), air.haze),
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));

        if self.march_group.is_none() {
            let table = self.table.create_view(&wgpu::TextureViewDescriptor::default());
            let view = wgpu::BindingResource::TextureView;
            self.march_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky_march_group"),
                layout: &self.march_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: view(&table) },
                    wgpu::BindGroupEntry { binding: 2, resource: view(&self.volumes[0]) },
                    wgpu::BindGroupEntry { binding: 3, resource: view(&self.volumes[1]) },
                    wgpu::BindGroupEntry { binding: 4, resource: view(&self.noise) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.smooth) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.repeat) },
                ],
            }));
        }
        let size = (screen.0.div_ceil(2).max(1), screen.1.div_ceil(2).max(1));
        if self.target.as_ref().map(|t| t.2) != Some(size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("sky_half"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky_lay_group"),
                layout: &self.lay_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.smooth) },
                ],
            });
            self.target = Some((view, group, size));
        }
    }

    /// Sky colors by angle from the sun's azimuth and by height; haze goes in the last channel.
    fn fill_table(&self, queue: &wgpu::Queue, air: &Atmosphere) {
        let side = Vec3::new(air.sun.x, 0.0, air.sun.z).normalize_or(Vec3::X);
        let across = Vec3::new(-side.z, 0.0, side.x);
        let sun = air.sunlight(0.0).max_element().max(1e-3);
        let mut texels = Vec::with_capacity((TABLE * TABLE) as usize);
        for row in 0..TABLE {
            let up = (row as f32 / (TABLE - 1) as f32).powi(2);
            for i in 0..TABLE {
                let (sin, cos) = (i as f32 / (TABLE - 1) as f32 * PI).sin_cos();
                let flat = (1.0 - up * up).max(0.0).sqrt();
                let (light, haze) = air.scattered((side * cos + across * sin) * flat + Vec3::Y * up);
                texels.push([light.x, light.y, light.z, haze.max_element() / sun].map(half));
            }
        }
        queue.write_texture(
            self.table.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * TABLE), rows_per_image: Some(TABLE) },
            wgpu::Extent3d { width: TABLE, height: TABLE, depth_or_array_layers: 1 },
        );
    }

    /// Draws the sky into its own small image. Call after [`Self::prepare`].
    pub fn record_march(&self, encoder: &mut wgpu::CommandEncoder) {
        let (Some((view, ..)), Some(group)) = (&self.target, &self.march_group) else { return };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sky_march_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.march);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Lays the sky into the scene. Draw it before anything else.
    pub fn record_lay(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some((_, group, _)) = &self.target else { return };
        pass.set_pipeline(&self.lay);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(degrees: f32) -> Atmosphere {
        let (sin, cos) = degrees.to_radians().sin_cos();
        Atmosphere { sun: Vec3::new(cos, sin, 0.0), ..Default::default() }
    }

    #[test]
    fn the_sky_has_the_right_colors() {
        let noon = at(60.0);
        let zenith = noon.sky(Vec3::new(-0.2, 1.0, 0.1).normalize());
        assert!(zenith.z > 2.0 * zenith.x, "blue above: {zenith}");
        let horizon = noon.sky(Vec3::NEG_X);
        assert!(horizon.x / horizon.z > 1.5 * zenith.x / zenith.z, "paler below: {horizon}");
        assert!(horizon.y > zenith.y);
        // A low sun is red, a high one nearly white.
        let (low, high) = (at(2.0).sunlight(0.0), noon.sunlight(0.0));
        assert!(low.x > 3.0 * low.z && high.x < 1.5 * high.z, "{low} {high}");
        assert!(at(-5.0).sunlight(0.0) == Vec3::ZERO);
        // Direct sun outshines the sky.
        assert!(noon.ambient().element_sum() * PI < noon.sunlight(0.0).element_sum());
    }

    #[test]
    fn numbers_survive_packing() {
        for (v, bits) in [(1.0, 0x3c00), (0.5, 0x3800), (2.0, 0x4000), (0.0, 0)] {
            assert_eq!(half(v), bits);
        }
        let t = CloudVolume::texel(0.05, 0.005, 8.0, 0.0);
        assert_eq!(t, [128, 128, 128, 0]);
        let noise = cloud_noise();
        let mean = noise.iter().map(|t| f32::from(t[1])).sum::<f32>() / noise.len() as f32 / 255.0;
        assert!((0.35..0.65).contains(&mean), "{mean}");
    }
}
