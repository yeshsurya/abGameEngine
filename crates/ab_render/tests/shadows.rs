//! Draws small scenes and measures their shadows. Skipped where there is no graphics adapter.
#![cfg(not(target_arch = "wasm32"))]

use ab_math::{Camera3D, Mat4, Vec3};
use ab_render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};
use ab_render::Renderer;

const SIZE: u32 = 512;

fn cuboid(half: Vec3) -> HumanMeshData {
    let mut m = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    for axis in 0..3 {
        for sign in [1.0, -1.0] {
            let mut n = Vec3::ZERO;
            n[axis] = sign;
            let u = Vec3::from_array(std::array::from_fn(|i| if i == (axis + 1) % 3 { 1.0 } else { 0.0 }));
            let v = n.cross(u);
            let base = m.vertices.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                m.vertices.push(SkinnedVertex { position: ((n + u * a + v * b) * half).to_array(), normal: n.to_array(), tangent: [u.x, u.y, u.z, 1.0], uv: [0.0; 2], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] });
            }
            m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        }
    }
    m
}

struct Stage {
    renderer: Renderer,
    camera: Camera3D,
    /// Half the width of what one sees at ground level, m.
    half: f32,
}

impl Stage {
    /// Looks straight down on ground around the origin, or at another place.
    fn new(at: Vec3, half: f32) -> Option<Self> {
        let renderer = pollster::block_on(Renderer::new_headless(SIZE, SIZE, [0.0; 4])).ok()?;
        let high = 40.0_f32.max(8.0 * half);
        let camera = Camera3D { eye: at + Vec3::Y * high, target: at, up: Vec3::NEG_Z, fov_y_radians: 2.0 * (half / high).atan(), aspect: 1.0, near: 1.0, far: high + 20.0 };
        Some(Self { renderer, camera, half })
    }

    /// Draws ground and boxes, given by middle and half size. Returns light by row and column, 0..1.
    fn light(&mut self, rig: &HumanLightRig, boxes: &[(Vec3, Vec3)]) -> Vec<f32> {
        let ground = [(Vec3::NEG_Y * 0.5, Vec3::new(300.0, 0.5, 300.0))];
        let draws: Vec<HumanDrawCall> = ground
            .iter()
            .chain(boxes)
            .map(|(at, half)| {
                let mesh_id = self.renderer.upload_human_mesh(&cuboid(*half));
                HumanDrawCall { mesh_id, model: Mat4::from_translation(*at), material: HumanMaterial { roughness: 1.0, ..HumanMaterial::standard([0.4, 0.4, 0.4, 1.0]) }, bone_matrices: Vec::new() }
            })
            .collect();
        let rgba = self.renderer.render_to_rgba(&self.camera, &[], rig, &draws);
        rgba.chunks(4).map(|p| (f32::from(p[1]) / 255.0).powf(2.2)).collect()
    }

    /// Mean of a patch around a place, given from the middle of the view.
    fn at(&self, light: &[f32], x: f32, z: f32) -> f32 {
        let spot = |v: f32| ((v / self.half * 0.5 + 0.5) * SIZE as f32) as i32;
        let (i, k) = (spot(x), spot(z));
        let (mut sum, mut n) = (0.0, 0.0);
        for dk in -4..=4 {
            for di in -4..=4 {
                let (a, b) = ((i + di).clamp(0, SIZE as i32 - 1), (k + dk).clamp(0, SIZE as i32 - 1));
                sum += light[(a + b * SIZE as i32) as usize];
                n += 1.0;
            }
        }
        sum / n
    }
}

fn dark() -> HumanLightRig {
    HumanLightRig { key_intensity: 0.0, fill_intensity: 0.0, rim_intensity: 0.0, ambient_sky: Vec3::splat(0.02), ambient_ground: Vec3::splat(0.02), shadow_focus: Vec3::ZERO, shadow_extent: 8.0, contact: 0.0, ..HumanLightRig::studio_portrait() }
}

#[test]
fn edges_widen_with_distance() {
    let Some(mut stage) = Stage::new(Vec3::ZERO, 1.2) else { return };
    let spread = 0.03;
    let rig = HumanLightRig { key_dir: Vec3::new(0.0, -1.0, -0.001).normalize(), key_intensity: 2.0, key_spread: spread, ..dark() };
    let mut widths = Vec::new();
    for high in [1.0, 6.0] {
        // The edge of a wide slab lies over the middle; the slab hides only the left half from the eye.
        let light = stage.light(&rig, &[(Vec3::new(-10.0, high, 0.0), Vec3::new(10.0, 0.02, 20.0))]);
        // Lit part of the ground: the profile across, averaged along the edge.
        let row = |i: usize| (156..356).map(|k| light[i + k * SIZE as usize]).sum::<f32>() / 200.0;
        let profile: Vec<f32> = (0..SIZE as usize).map(row).collect();
        let full = profile[SIZE as usize - 20];
        // From the point below the edge to where nine tenths of the light come: 0.69 of half the width for a round light.
        let start = SIZE as usize / 2;
        let end = (start..SIZE as usize).find(|i| profile[*i] > 0.9 * full).unwrap_or(SIZE as usize);
        widths.push((end - start) as f32 / SIZE as f32 * 2.0 * stage.half);
    }
    println!("nine tenths of the light {:.3} m past the edge of a slab 1 m up, {:.3} m past one 6 m up; the light is {:.3} m and {:.3} m wide there", widths[0], widths[1], spread, 6.0 * spread);
    assert!(widths[1] > 3.0 * widths[0] && (0.4..1.2).contains(&(widths[1] / (6.0 * spread))), "{widths:?}");
}

#[test]
fn fire_light_stops_at_walls() {
    let Some(mut stage) = Stage::new(Vec3::ZERO, 4.0) else { return };
    let wall = [(Vec3::new(1.0, 0.5, 0.0), Vec3::new(0.1, 0.5, 0.7))];
    let with = |size| HumanLightRig { fire: [0.0, 0.7, 0.0, 6.0], fire_size: size, ..dark() };
    let light = stage.light(&with(0.15), &wall);
    let (behind, open) = (stage.at(&light, 1.8, 0.0), stage.at(&light, -1.8, 0.0));
    let old = stage.light(&with(0.0), &wall);
    println!("ground behind the wall {behind:.3}, as far on the open side {open:.3}; without shadows {:.3}", stage.at(&old, 1.8, 0.0));
    assert!(behind < 0.25 * open && stage.at(&old, 1.8, 0.0) > 0.8 * open);
    // On all sides of the fire it is as bright.
    let bare = stage.light(&with(0.15), &[]);
    let ring: Vec<f32> = (0..24).map(|i| (i as f32 * 0.2618).sin_cos()).map(|(s, c)| stage.at(&bare, 2.0 * c, 2.0 * s)).collect();
    let (low, high) = ring.iter().fold((f32::MAX, 0.0_f32), |(a, b), v| (a.min(*v), b.max(*v)));
    assert!(low > 0.93 * high, "{low} {high}");
}

#[test]
fn far_things_throw_shadows_too() {
    let far = Vec3::X * 30.0;
    let Some(mut stage) = Stage::new(far, 6.0) else { return };
    let rig = HumanLightRig { key_dir: Vec3::new(1.0, -1.0, 0.0).normalize(), key_intensity: 2.0, key_spread: 0.0047, ..dark() };
    let light = stage.light(&rig, &[(far + Vec3::Y * 1.5, Vec3::new(0.5, 1.5, 1.5))]);
    let (shade, open) = (stage.at(&light, 1.8, 0.0), stage.at(&light, -3.0, 0.0));
    println!("30 m out in a scene of 8 m: shade {shade:.3}, open {open:.3}");
    assert!(shade < 0.3 * open);
}

#[test]
fn things_shade_each_other_where_they_touch() {
    let Some(mut stage) = Stage::new(Vec3::ZERO, 2.0) else { return };
    let day = |contact| HumanLightRig { ambient_sky: Vec3::splat(0.4), ambient_ground: Vec3::splat(0.4), contact, ..dark() };
    // Lower than the reach: only what is seen counts, and from above that is its top.
    let thing = [(Vec3::Y * 0.1, Vec3::new(0.5, 0.1, 0.5))];
    let (without, with) = (stage.light(&day(0.0), &thing), stage.light(&day(0.5), &thing));
    let share = |x| stage.at(&with, x, 0.0) / stage.at(&without, x, 0.0);
    // A long wall of a height takes this share of the sky from ground beside it.
    let want = |away: f32| 1.0 - 0.5 * (1.0 - away / away.hypot(0.2));
    println!("light of the sky left 6 cm from a box {:.2}, beside a long wall {:.2}; 25 cm {:.2}, {:.2}; 1 m {:.2}, {:.2}", share(0.56), want(0.06), share(0.75), want(0.25), share(1.5), want(1.0));
    assert!((share(0.56) - want(0.06)).abs() < 0.12 && (share(0.75) - want(0.25)).abs() < 0.12 && share(1.5) > 0.97);
}
