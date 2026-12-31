//! Which parts of a scene the maps of shadows cover, and shade where things touch.
//!
//! The sun has up to three maps of the same number of spots: a small one before the eye, one around the middle of the
//! scene and a wide one, so that shadows are fine close by and still there far out. A fire has six, one for each side
//! of a cube around it. The edge of a shadow is as wide as the light is large: 0.53 degrees for the sun.
//!
//! Shade where things touch is found on the screen, from the depth of what the eye sees; so it knows nothing of what is
//! hidden. After McGuire, Osman et al., "The Alchemy screen-space ambient obscurance algorithm" (2011), from memory.

use ab_math::{Camera3D, Mat4, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::pbr_human::HumanLightRig;

/// Desktops get more and finer maps than browsers and phones.
pub(crate) const FINE: bool = cfg!(not(any(target_arch = "wasm32", target_os = "android")));
/// Spots along each side of a map of the sun and of the fire.
pub(crate) const SUN_SPOTS: u32 = 2048;
pub(crate) const FIRE_SPOTS: u32 = if FINE { 1024 } else { 512 };
/// Layers: near the eye, around the middle of the scene, and far out.
pub(crate) const NEAR: usize = 0;
pub(crate) const LAYERS: usize = 3;
pub(crate) const FIRE_SIDES: usize = 6;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADE: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// One map of the sun. A `half` of zero means that it is not in use.
#[derive(Clone, Copy, Debug)]
pub struct SunLayer {
    pub view_proj: Mat4,
    /// Half its width and how deep it reaches, m.
    pub half: f32,
    pub range: f32,
}

impl SunLayer {
    const NONE: Self = Self { view_proj: Mat4::IDENTITY, half: 0.0, range: 1.0 };

    fn around(focus: Vec3, half: f32, back: f32, dir: Vec3, still: bool) -> Self {
        let up = if dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        let range = 2.0 * back + 2.0;
        let mut focus = focus;
        if still {
            // It moves in steps of whole spots, or edges would crawl as the eye moves.
            let side = dir.cross(up).normalize();
            let high = side.cross(dir);
            let spot = 2.0 * half / SUN_SPOTS as f32;
            let step = |v: f32| (v / spot).round() * spot;
            focus = side * step(focus.dot(side)) + high * step(focus.dot(high)) + dir * focus.dot(dir);
        }
        let view = Mat4::look_at_rh(focus - dir * back, focus, up);
        Self { view_proj: Mat4::orthographic_rh(-half, half, -half, half, 0.5, range) * view, half, range: range - 0.5 }
    }
}

/// Maps for the key light of a scene.
pub fn sun_layers(rig: &HumanLightRig, camera: &Camera3D) -> [SunLayer; LAYERS] {
    let dir = rig.key_dir.normalize_or(Vec3::new(-0.45, -0.52, -0.72).normalize());
    let e = rig.shadow_extent.max(0.05);
    let middle = SunLayer::around(rig.shadow_focus, e, (1.5 * e).max(8.0), dir, false);
    let look = camera.target - camera.eye;
    let away = look.length().clamp(0.0, 3.0 * e);
    let near = (0.35 * away).clamp(0.12 * e, 0.45 * e);
    let first = if FINE && e > 6.0 {
        SunLayer::around(camera.eye + look.normalize_or(Vec3::NEG_Z) * away * 0.85, near, 1.5 * e, dir, true)
    } else {
        SunLayer::NONE
    };
    // Portraits need nothing beyond.
    let wide = (5.0 * e).min(600.0);
    let last = if e > 4.0 && wide > 1.3 * e { SunLayer::around(rig.shadow_focus, wide, 1.5 * wide, dir, false) } else { SunLayer::NONE };
    [first, middle, last]
}

/// Views from a fire to its six sides, a little wider than a quarter turn, so that soft edges can cross from one to the other.
pub fn fire_views(at: Vec3, near: f32, far: f32) -> [Mat4; FIRE_SIDES] {
    let proj = Mat4::perspective_rh(2.0 * 1.04_f32.atan(), 1.0, near, far);
    [(Vec3::X, Vec3::Y), (Vec3::NEG_X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::NEG_Y, Vec3::Z), (Vec3::Z, Vec3::Y), (Vec3::NEG_Z, Vec3::Y)].map(|(to, up)| proj * Mat4::look_to_rh(at, to, up))
}

/// Nearest and farthest depth in the maps of a fire.
pub fn fire_reach(rig: &HumanLightRig) -> (f32, f32) {
    let near = (0.35 * rig.fire_size).clamp(0.03, 1.0);
    // Beyond, its light is too weak to see.
    (near, (rig.fire[3].max(0.0) * 400.0).sqrt().clamp(near * 4.0, 160.0))
}

/// Whether a ball could be seen in a view.
pub fn sees(view_proj: &Mat4, middle: Vec3, radius: f32) -> bool {
    let m = view_proj.transpose();
    let (x, y, z, w) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
    [w + x, w - x, w + y, w - y, z, w - z].iter().all(|p| {
        let n = p.truncate();
        n.dot(middle) + p.w >= -radius * n.length()
    })
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ContactUniform {
    view: [f32; 4],
    how: [f32; 4],
}

/// Maps that depend on the size of the screen.
struct Screen {
    size: [u32; 2],
    depth: wgpu::TextureView,
    shade: wgpu::TextureView,
    even: wgpu::TextureView,
    groups: [wgpu::BindGroup; 2],
}

/// Finds shade where things touch.
pub(crate) struct Contacts {
    layout: wgpu::BindGroupLayout,
    shade: wgpu::RenderPipeline,
    even: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    screen: Option<Screen>,
}

impl Contacts {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("contact_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                texture(1),
                texture(2),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("contact_shader"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/contact.wgsl").into()) });
        let pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("contact_layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let pipeline = |entry| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipelines),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_all"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(entry), targets: &[Some(SHADE.into())], compilation_options: Default::default() }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("contact_uniform"), size: std::mem::size_of::<ContactUniform>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self { shade: pipeline("fs_shade"), even: pipeline("fs_even"), layout, uniform, screen: None }
    }

    /// Prepares maps of half the size of the screen. Returns the finished map if it is a new one.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &Camera3D, screen: [u32; 2], reach: f32) -> Option<wgpu::TextureView> {
        let size = screen.map(|v| (v / 2).max(1));
        let up = (camera.fov_y_radians * 0.5).tan();
        let uniform = ContactUniform { view: [up * camera.aspect, up, camera.near, camera.far], how: [reach, 5.5, size[0] as f32, size[1] as f32] };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        if self.screen.as_ref().is_some_and(|s| s.size == size) {
            return None;
        }
        let make = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (depth, shade, even) = (make("contact_depth", DEPTH), make("contact_shade", SHADE), make("contact_even", SHADE));
        // A map cannot be read while it is written, so the first pass gets the finished one of the last frame, which it leaves alone.
        let group = |other: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("contact_bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(other) },
                ],
            })
        };
        let groups = [group(&even), group(&shade)];
        let done = even.clone();
        self.screen = Some(Screen { size, depth, shade, even, groups });
        Some(done)
    }

    /// Where the depth of what is seen has to be drawn first.
    pub fn depth(&self) -> Option<&wgpu::TextureView> {
        self.screen.as_ref().map(|s| &s.depth)
    }

    pub fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(s) = &self.screen else { return };
        for (pipeline, group, to) in [(&self.shade, &s.groups[0], &s.shade), (&self.even, &s.groups[1], &s.even)] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("contact_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: to, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_cover_what_they_should() {
        let rig = HumanLightRig { shadow_focus: Vec3::new(3.0, 0.0, -2.0), shadow_extent: 20.0, ..Default::default() };
        let camera = Camera3D { eye: Vec3::new(10.0, 6.0, 30.0), target: Vec3::new(3.0, 1.0, -2.0), ..Default::default() };
        let [near, middle, far] = sun_layers(&rig, &camera);
        println!("half widths {:.1} {:.1} {:.1} m; spots of {:.1} {:.1} {:.1} cm", near.half, middle.half, far.half, near.half / 10.24, middle.half / 10.24, far.half / 10.24);
        assert!(near.half < 0.5 * middle.half && far.half > 4.0 * middle.half);
        let inside = |l: &SunLayer, p: Vec3| {
            let q = l.view_proj.project_point3(p);
            q.x.abs() < 1.0 && q.y.abs() < 1.0 && (0.0..1.0).contains(&q.z)
        };
        assert!(inside(&middle, rig.shadow_focus) && !inside(&middle, Vec3::X * 60.0) && inside(&far, Vec3::X * 60.0) && inside(&near, camera.target));
        // Depth in meters.
        let dir = rig.key_dir.normalize();
        let depth = |l: &SunLayer, p: Vec3| l.view_proj.project_point3(p).z * l.range;
        assert!((depth(&middle, dir * 5.0) - depth(&middle, Vec3::ZERO) - 5.0).abs() < 0.01);
        // A step of the eye moves the near map by whole spots.
        let moved = Camera3D { eye: camera.eye + Vec3::X * 0.123, target: camera.target + Vec3::X * 0.123, ..camera };
        let shift = (sun_layers(&rig, &moved)[NEAR].view_proj.project_point3(Vec3::ZERO) - near.view_proj.project_point3(Vec3::ZERO)) * SUN_SPOTS as f32 / 2.0;
        assert!((shift.x - shift.x.round()).abs() < 0.03 && (shift.y - shift.y.round()).abs() < 0.03, "{shift}");
        // A portrait keeps its one map.
        let [a, _, c] = sun_layers(&HumanLightRig::studio_portrait(), &camera);
        assert!(a.half == 0.0 && c.half == 0.0);
    }

    #[test]
    fn a_fire_sees_all_around_and_culling_keeps_what_shows() {
        let at = Vec3::new(1.0, 2.0, 3.0);
        let views = fire_views(at, 0.1, 50.0);
        for i in 0..200 {
            let a = i as f32 * 2.4;
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 200.0;
            let way = Vec3::new(a.cos() * (1.0 - y * y).sqrt(), y, a.sin() * (1.0 - y * y).sqrt());
            let p = at + way * 7.0;
            // As the shader picks its side.
            let b = way.abs();
            let side = if b.x >= b.y && b.x >= b.z { usize::from(way.x <= 0.0) } else if b.y >= b.z { 2 + usize::from(way.y <= 0.0) } else { 4 + usize::from(way.z <= 0.0) };
            let q = views[side].project_point3(p);
            assert!(q.x.abs() <= 1.0 && q.y.abs() <= 1.0 && (0.0..1.0).contains(&q.z), "{way} {q}");
            let stands = 0.1 * 50.0 / (50.0 - q.z * 49.9);
            assert!((stands - 7.0 * b.max_element()).abs() < 0.02);
            assert!(sees(&views[side], p, 0.0) && !sees(&views[side ^ 1], p, 0.5));
        }
        assert!(sees(&views[0], at, 1.0));
    }
}
