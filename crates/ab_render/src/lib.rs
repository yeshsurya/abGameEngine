//! Cross-platform 3D wgpu renderer (Desktop DX12/Vulkan, Web WebGL2/WebGPU, Android Vulkan/GLES3).

pub mod hair;
pub mod ibl;
pub mod mesh;
pub mod pbr_human;
pub mod shadows;
pub mod sky;

use std::collections::HashMap;

use ab_ecs::{DrawItem, MeshId};
use ab_math::{Camera3D, Vec3};
use bytemuck::{Pod, Zeroable};
use mesh::{MeshData, Vertex};
use pbr_human::{HumanDrawCall, HumanLightRig, HumanMeshData, HumanPbrPipeline, SkinnedVertex};
use wgpu::util::DeviceExt;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Preferred MSAA level. 4x is guaranteed by WebGPU and near-universal on WebGL2 / GLES3;
/// [`Renderer`] falls back to 1x when the adapter reports no support.
const PREFERRED_SAMPLE_COUNT: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    color: [f32; 4],
    mat_params: [f32; 4],
}

impl InstanceRaw {
    const ATTRIBS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        3 => Float32x4,
        4 => Float32x4,
        5 => Float32x4,
        6 => Float32x4,
        7 => Float32x4,
        8 => Float32x4,
    ];

    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    num_indices: u32,
}

pub struct Renderer {
    /// `None` for headless (offscreen) renderers.
    surface: Option<wgpu::Surface<'static>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
    /// Multisampled color target resolved into the output view (`None` when `sample_count == 1`).
    msaa_view: Option<wgpu::TextureView>,
    sample_count: u32,
    pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    meshes: Vec<GpuMesh>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    human_pbr: HumanPbrPipeline,
    /// Built when first used.
    sky_pipeline: Option<sky::SkyPipeline>,
    sky: Option<sky::SkySettings>,
    ground_light: Option<pbr_human::GroundLight>,
    pub clear_color: [f64; 4],
    pub sun_direction: Vec3,
    pub sun_color: Vec3,
}

impl Renderer {
    pub async fn new(
        window: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        clear_color: [f64; 4],
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            #[cfg(target_arch = "wasm32")]
            backends: wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
            #[cfg(not(target_arch = "wasm32"))]
            backends: wgpu::Backends::PRIMARY | wgpu::Backends::GL,
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("Failed to create wgpu surface: {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No suitable GPU adapter found".to_string())?;

        let (device, queue) = Self::request_device(&adapter).await?;

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let width = width.clamp(1, max_dim);
        let height = height.clamp(1, max_dim);

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        Ok(Self::from_parts(
            &adapter,
            device,
            queue,
            Some(surface),
            config,
            clear_color,
        ))
    }

    /// Creates a windowless renderer for offscreen capture and visual regression tests.
    /// Use [`Self::render_to_rgba`] to read frames back.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn new_headless(
        width: u32,
        height: u32,
        clear_color: [f64; 4],
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No suitable GPU adapter found".to_string())?;
        let (device, queue) = Self::request_device(&adapter).await?;

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            width: width.clamp(1, max_dim),
            height: height.clamp(1, max_dim),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        Ok(Self::from_parts(
            &adapter,
            device,
            queue,
            None,
            config,
            clear_color,
        ))
    }

    async fn request_device(
        adapter: &wgpu::Adapter,
    ) -> Result<(wgpu::Device, wgpu::Queue), String> {
        log::info!("ab_render adapter: {:?}", adapter.get_info());

        #[cfg(target_arch = "wasm32")]
        let required_limits =
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
        #[cfg(not(target_arch = "wasm32"))]
        let required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());

        adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("ab_render_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to request GPU device: {e}"))
    }

    fn from_parts(
        adapter: &wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface: Option<wgpu::Surface<'static>>,
        config: wgpu::SurfaceConfiguration,
        clear_color: [f64; 4],
    ) -> Self {
        let msaa_supported = [config.format, DEPTH_FORMAT].iter().all(|f| {
            adapter
                .get_texture_format_features(*f)
                .flags
                .sample_count_supported(PREFERRED_SAMPLE_COUNT)
        });
        let sample_count = if msaa_supported {
            PREFERRED_SAMPLE_COUNT
        } else {
            1
        };

        let depth_view =
            Self::create_depth_view(&device, config.width, config.height, sample_count);
        let msaa_view = Self::create_msaa_view(&device, &config, sample_count);


        let camera_uniform = CameraUniform {
            view_proj: ab_math::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, 2.5, 6.0, 1.0],
            sun_dir: [-0.45, -0.8, -0.4, 0.0],
            sun_color: [1.0, 0.96, 0.88, 1.0],
        };

        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniform_buffer"),
            contents: bytemuck::bytes_of(&camera_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("camera_bind_group_layout"),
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

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bind_group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lit_3d_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lit_3d.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lit_3d_pipeline_layout"),
            bind_group_layouts: &[&camera_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lit_3d_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Vertex::desc(), InstanceRaw::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
            cache: None,
        });

        let initial_capacity = 256;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance_buffer"),
            size: (initial_capacity * std::mem::size_of::<InstanceRaw>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let human_pbr = HumanPbrPipeline::new(
            &device,
            &queue,
            config.format,
            DEPTH_FORMAT,
            sample_count,
        );

        let mut renderer = Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            msaa_view,
            sample_count,
            pipeline,
            camera_buffer,
            camera_bind_group,
            meshes: Vec::new(),
            instance_buffer,
            instance_capacity: initial_capacity,
            human_pbr,
            sky_pipeline: None,
            sky: None,
            ground_light: None,
            clear_color,
            sun_direction: Vec3::new(-0.45, -0.8, -0.4).normalize(),
            sun_color: Vec3::new(1.0, 0.96, 0.88),
        };

        // Register built-in meshes matching MeshId constants (0 = CUBE, 1 = PLANE, 2 = SPHERE).
        renderer.upload_mesh(&MeshData::cube());
        renderer.upload_mesh(&MeshData::plane());
        renderer.upload_mesh(&MeshData::uv_sphere(24, 16));

        renderer
    }

    pub fn upload_mesh(&mut self, data: &MeshData) -> MeshId {
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh_vertex_buffer"),
                contents: bytemuck::cast_slice(&data.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh_index_buffer"),
                contents: bytemuck::cast_slice(&data.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        let id = MeshId(self.meshes.len());
        self.meshes.push(GpuMesh {
            vertex_buffer,
            index_buffer,
            num_indices: data.indices.len() as u32,
        });
        id
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let max_dim = self.device.limits().max_texture_dimension_2d.max(1);
        let width = width.min(max_dim);
        let height = height.min(max_dim);
        self.config.width = width;
        self.config.height = height;
        if let Some(surface) = &self.surface {
            surface.configure(&self.device, &self.config);
        }
        self.depth_view = Self::create_depth_view(&self.device, width, height, self.sample_count);
        self.msaa_view = Self::create_msaa_view(&self.device, &self.config, self.sample_count);
    }

    fn create_msaa_view(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        sample_count: u32,
    ) -> Option<wgpu::TextureView> {
        if sample_count <= 1 {
            return None;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa_color_texture"),
            size: wgpu::Extent3d {
                width: config.width.max(1),
                height: config.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        Some(texture.create_view(&wgpu::TextureViewDescriptor::default()))
    }

    fn create_depth_view(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth_texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub fn upload_human_mesh(&mut self, data: &HumanMeshData) -> usize {
        self.human_pbr.upload_mesh(&self.device, data)
    }

    fn sky_pipeline(&mut self) -> &mut sky::SkyPipeline {
        self.sky_pipeline.get_or_insert_with(|| {
            sky::SkyPipeline::new(&self.device, &self.queue, self.config.format, DEPTH_FORMAT, self.sample_count)
        })
    }

    /// Draws this sky behind the scene from now on, or the plain clear color again.
    pub fn set_sky(&mut self, sky: Option<sky::SkySettings>) {
        self.sky = sky;
    }

    /// Dims the sun over a part of the ground, as smoke does. Simulated clouds, if there are any, are used instead.
    pub fn set_ground_light(&mut self, light: Option<pbr_human::GroundLight>) {
        self.ground_light = light;
    }

    /// Sets the clouds of the sky as two states to blend between, or removes them.
    pub fn set_clouds(&mut self, clouds: Option<(&sky::CloudVolume, &sky::CloudVolume)>) {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        match clouds {
            Some((old, new)) => self.sky_pipeline().set_clouds(&device, &queue, old, new),
            None => {
                if let Some(p) = &mut self.sky_pipeline {
                    p.clear_clouds();
                }
            }
        }
    }

    pub fn replace_human_mesh(&mut self, mesh_id: usize, data: &HumanMeshData) {
        self.human_pbr.replace_mesh(&self.device, &self.queue, mesh_id, data);
    }

    pub fn update_human_mesh_vertices(&mut self, mesh_id: usize, vertices: &[SkinnedVertex]) {
        self.human_pbr
            .update_mesh_vertices(&self.queue, mesh_id, vertices);
    }

    /// Renders one frame to the window surface and presents it.
    pub fn render(
        &mut self,
        camera: &Camera3D,
        items: &[DrawItem],
        human_light_rig: &HumanLightRig,
        human_draws: &[HumanDrawCall],
    ) -> Result<(), wgpu::SurfaceError> {
        let Some(surface) = &self.surface else {
            return Ok(());
        };
        let frame = surface.get_current_texture()?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let encoder = self.encode_frame(&view, camera, items, human_light_rig, human_draws);
        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }

    /// Renders one frame offscreen and returns tightly packed 8-bit RGBA (or BGRA, matching the
    /// renderer's color format; headless renderers always use RGBA) rows, top to bottom.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_to_rgba(
        &mut self,
        camera: &Camera3D,
        items: &[DrawItem],
        human_light_rig: &HumanLightRig,
        human_draws: &[HumanDrawCall],
    ) -> Vec<u8> {
        let (width, height) = self.size();
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless_target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.encode_frame(&view, camera, items, human_light_rig, human_draws);

        let row = width * 4;
        let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless_readback"),
            size: u64::from(padded_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| {
            result.expect("headless readback buffer mapping failed");
        });
        self.device.poll(wgpu::Maintain::Wait);
        let data = slice.get_mapped_range();
        data.chunks_exact(padded_row as usize)
            .flat_map(|r| &r[..row as usize])
            .copied()
            .collect()
    }

    fn encode_frame(
        &mut self,
        output: &wgpu::TextureView,
        camera: &Camera3D,
        items: &[DrawItem],
        human_light_rig: &HumanLightRig,
        human_draws: &[HumanDrawCall],
    ) -> wgpu::CommandEncoder {
        let camera_uniform = CameraUniform {
            view_proj: camera.view_projection_matrix().to_cols_array_2d(),
            camera_pos: [camera.eye.x, camera.eye.y, camera.eye.z, 1.0],
            sun_dir: [
                self.sun_direction.x,
                self.sun_direction.y,
                self.sun_direction.z,
                0.0,
            ],
            sun_color: [self.sun_color.x, self.sun_color.y, self.sun_color.z, 1.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

        // Group draw items by mesh for instanced rendering.
        let mut grouped: HashMap<usize, Vec<InstanceRaw>> = HashMap::new();
        for item in items {
            if item.mesh.0 < self.meshes.len() {
                grouped.entry(item.mesh.0).or_default().push(InstanceRaw {
                    model: item.world_matrix.to_cols_array_2d(),
                    color: item.material.color,
                    mat_params: [item.material.roughness, item.material.metallic, 0.0, 0.0],
                });
            }
        }

        let mut packed_instances = Vec::with_capacity(items.len());
        let mut batches: Vec<(usize, u32, u32)> = Vec::with_capacity(grouped.len());
        for (mesh_idx, instances) in grouped {
            let start = packed_instances.len() as u32;
            let count = instances.len() as u32;
            packed_instances.extend(instances);
            batches.push((mesh_idx, start, start + count));
        }

        if packed_instances.len() > self.instance_capacity {
            self.instance_capacity = packed_instances.len().next_power_of_two();
            self.instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance_buffer_resized"),
                size: (self.instance_capacity * std::mem::size_of::<InstanceRaw>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !packed_instances.is_empty() {
            self.queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&packed_instances),
            );
        }

        // Negative sizes: the map does not repeat.
        let smoke = self.ground_light.take().map(|g| ([g.count; 2], g.light, [g.corner[0], g.corner[1], -1.0 / g.size, -1.0 / g.size]));
        if let Some(sky) = self.sky {
            let (device, queue, size) = (self.device.clone(), self.queue.clone(), self.size());
            let pipeline = self.sky_pipeline();
            pipeline.prepare(&device, &queue, camera, &sky, size);
            let shadows = pipeline.shadows(sky.blend.clamp(0.0, 1.0));
            self.human_pbr.set_cloud_shadow(&device, &queue, shadows, smoke);
        } else {
            self.human_pbr.set_cloud_shadow(&self.device, &self.queue, None, smoke);
        }

        if !human_draws.is_empty() {
            self.human_pbr.prepare(
                &self.device,
                &self.queue,
                camera,
                human_light_rig,
                human_draws,
                self.config.height,
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ab_render_encoder"),
            });

        let sky = self.sky.and(self.sky_pipeline.as_ref());
        if let Some(sky) = sky {
            sky.record_march(&mut encoder);
        }
        if !human_draws.is_empty() {
            self.human_pbr.record_shadow_pass(&mut encoder, human_draws);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lit_3d_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: self.msaa_view.as_ref().unwrap_or(output),
                    resolve_target: self.msaa_view.as_ref().map(|_| output),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: self.clear_color[0],
                            g: self.clear_color[1],
                            b: self.clear_color[2],
                            a: self.clear_color[3],
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if let Some(sky) = sky {
                sky.record_lay(&mut pass);
            }
            if !batches.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_vertex_buffer(1, self.instance_buffer.slice(..));

                for (mesh_idx, start, end) in batches {
                    let mesh = &self.meshes[mesh_idx];
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..mesh.num_indices, 0, start..end);
                }
            }

            if !human_draws.is_empty() {
                self.human_pbr.record_scene_pass(&mut pass, human_draws);
            }
        }

        encoder
    }
}
