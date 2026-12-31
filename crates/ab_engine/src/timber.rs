//! Meshes for wood, flames, smoke and sparks.

use ab_math::{Mat4, Quat, Vec3};
use ab_physics::fire::{Spark, Tongue};
use ab_physics::smoke::Puff;
use ab_physics::{MetalFrame, Smoke, Timber};
use ab_render::pbr_human::{GroundLight, HumanDrawCall, HumanMaterial, HumanMeshData, SkinnedVertex};

fn vertex(position: Vec3, normal: Vec3, tangent: [f32; 4], uv: [f32; 2]) -> SkinnedVertex {
    SkinnedVertex { position: position.to_array(), normal: normal.to_array(), tangent, uv, joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] }
}

/// A mesh that shows nothing, to register before there is anything to draw.
pub fn empty_mesh() -> HumanMeshData {
    HumanMeshData { vertices: vec![vertex(Vec3::ZERO, Vec3::Y, [0.0; 4], [0.0; 2]); 3], indices: vec![0, 1, 2] }
}

fn random(i: u32) -> f32 {
    let mut h = i.wrapping_mul(374_761_393) ^ 668_265_263;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
}

/// Outline of a cross-section: points with their direction out, and how far around they are, m.
fn outline(round: bool, thick: f32, wide: f32) -> Vec<(f32, f32, [f32; 2], f32)> {
    if round {
        let r = thick / 2.0;
        let sides = 18;
        return (0..=sides)
            .map(|i| {
                let a = i as f32 / sides as f32 * std::f32::consts::TAU;
                (a.sin() * r, a.cos() * r, [a.sin(), a.cos()], a * r)
            })
            .collect();
    }
    // Width along `x` and thickness along `z`; every corner twice, for sharp edges.
    let (w, t) = (wide / 2.0, thick / 2.0);
    let mut out = Vec::new();
    let mut far = 0.0;
    for (a, b, n) in [([-w, t], [w, t], [0.0, 1.0]), ([w, t], [w, -t], [1.0, 0.0]), ([w, -t], [-w, -t], [0.0, -1.0]), ([-w, -t], [-w, t], [-1.0, 0.0])] {
        let long = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        out.push((a[0], a[1], n, far));
        out.push((b[0], b[1], n, far + long));
        far += long;
    }
    out
}

/// Sweeps a cross-section along points. `frames` are place, side (`x` of the section) and front (`z`).
fn sweep(mesh: &mut HumanMeshData, section: &[(f32, f32, [f32; 2], f32)], frames: &[(Vec3, Vec3, Vec3, f32)], rough: f32) {
    let base = mesh.vertices.len() as u32;
    let n = section.len() as u32;
    for (k, (at, side, front, far)) in frames.iter().enumerate() {
        let along = front.cross(*side);
        for (i, (x, z, out, around)) in section.iter().enumerate() {
            // Char eats into the surface unevenly; the seam must fit.
            let dent = 1.0 - rough * random((i as u32 % (n - 1)).wrapping_mul(31) ^ (k as u32).wrapping_mul(7919));
            let normal = *side * out[0] + *front * out[1];
            mesh.vertices.push(vertex(*at + (*side * *x + *front * *z) * dent, normal, [along.x, along.y, along.z, 1.0], [*around, *far]));
        }
    }
    for k in 0..frames.len() as u32 - 1 {
        for i in 0..n - 1 {
            let (a, b) = (base + k * n + i, base + (k + 1) * n + i);
            mesh.indices.extend([a, b + 1, b, a, a + 1, b + 1]);
        }
    }
    // Cut ends.
    for (end, sign) in [(0, -1.0_f32), (frames.len() - 1, 1.0)] {
        let (at, side, front, _) = frames[end];
        let along = front.cross(side) * -sign;
        let first = mesh.vertices.len() as u32;
        mesh.vertices.push(vertex(at, -along, [side.x, side.y, side.z, -1.0], [0.0, 0.0]));
        for (i, (x, z, _, _)) in section.iter().enumerate() {
            let dent = 1.0 - rough * random((i as u32 % (n - 1)).wrapping_mul(31) ^ (end as u32).wrapping_mul(7919));
            mesh.vertices.push(vertex(at + (side * *x + front * *z) * dent, -along, [side.x, side.y, side.z, -1.0], [*x, *z]));
        }
        for i in 1..n {
            mesh.indices.extend(if sign > 0.0 { [first, first + i, first + i + 1] } else { [first, first + i + 1, first + i] });
        }
    }
}

/// A piece of wood as it is now: grain along `y`, width along `x`, thickness along `z`, middle at the origin.
pub fn timber_mesh(timber: &Timber) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let [a, b, long] = timber.extent().map(|v| v as f32);
    let rough = (timber.charred() as f32 / 0.01).min(1.0) * 0.16;
    let pieces = if rough > 0.0 { (long / 0.03).ceil().clamp(2.0, 40.0) as usize } else { 1 };
    let frames: Vec<_> = (0..=pieces)
        .map(|k| {
            let y = long * (k as f32 / pieces as f32 - 0.5);
            (Vec3::Y * y, Vec3::X, Vec3::Z, y + long / 2.0)
        })
        .collect();
    sweep(&mut mesh, &outline(timber.round, a, b), &frames, rough);
    mesh
}

/// A beam that bends and breaks as `frame` does; `timber` gives its cross-section. Thickness is along the up of the frame.
pub fn beam_mesh(frame: &MetalFrame, timber: &Timber) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let [a, b, _] = timber.extent().map(|v| v as f32);
    let section = outline(timber.round, a, b);
    let mut run: Vec<(Vec3, Vec3, Vec3, f32)> = Vec::new();
    let mut far = 0.0;
    let place = |e: usize, end: usize, far: f32| {
        let node = &frame.nodes[frame.elements[e].nodes[end]];
        let up = frame.up(e, end).as_vec3();
        let along = frame.along(e, end).as_vec3();
        (node.position.as_vec3(), along.cross(up).normalize_or(Vec3::X), up, far)
    };
    for e in 0..frame.elements.len() {
        if frame.elements[e].broken {
            if run.len() > 1 {
                sweep(&mut mesh, &section, &run, 0.0);
            }
            run.clear();
        } else {
            if run.is_empty() {
                run.push(place(e, 0, far));
            }
            run.push(place(e, 1, far + frame.elements[e].length as f32));
        }
        far += frame.elements[e].length as f32;
    }
    if run.len() > 1 {
        sweep(&mut mesh, &section, &run, 0.0);
    }
    if mesh.indices.is_empty() { empty_mesh() } else { mesh }
}

/// Look of a piece of wood now.
pub fn timber_look(timber: &Timber, seed: f32, time: f32) -> HumanMaterial {
    let skin = &timber.layers[timber.layers.iter().position(|l| l.char * l.ash < 0.999).unwrap_or(0)];
    let charred = (timber.charred() / 0.0015).min(1.0) as f32;
    let wet = ((skin.moisture - 0.15) / 0.5).clamp(0.0, 1.0) as f32;
    HumanMaterial::wood(timber.wood.color, charred, wet, timber.skin() as f32, seed, time)
}

/// Draws a piece whose mesh is registered as `mesh`.
pub fn timber_draw(mesh: usize, timber: &Timber, place: Mat4, seed: f32, time: f32) -> HumanDrawCall {
    HumanDrawCall { mesh_id: mesh, model: place, material: timber_look(timber, seed, time), bone_matrices: Vec::new() }
}

/// Sunlight on a map of the ground under smoke, for `AppContext::set_ground_light`.
pub fn smoke_shadow(smoke: &Smoke, sun: Vec3, middle: Vec3, size: f32, count: usize) -> GroundLight {
    let corner = [middle.x - size / 2.0, middle.z - size / 2.0];
    let light = smoke.ground_light(sun, corner, size, count);
    GroundLight { count: count as u32, corner, size, light: light.into_iter().map(|v| (v * 255.0) as u8).collect() }
}

/// How much sun gets to each puff through the others.
fn sun_on(smoke: &Smoke, sun: Vec3) -> Vec<f32> {
    let sun = sun.as_dvec3().normalize_or(ab_math::DVec3::Y);
    let depth: Vec<f64> = smoke.puffs.iter().map(|p| p.depth()).collect();
    smoke
        .puffs
        .iter()
        .map(|p| {
            let lost: f64 = smoke
                .puffs
                .iter()
                .zip(&depth)
                .map(|(q, d)| {
                    let to = q.position - p.position;
                    let along = to.dot(sun);
                    let off = (to - sun * along).length_squared() / (q.radius * q.radius);
                    if along < -q.radius || off > 6.0 { 0.0 } else { d * (-off).exp() * (0.5 + 0.5 * (along / q.radius).min(1.0)) }
                })
                .sum();
            // Light that is only bent a little goes on.
            (-0.4 * lost).exp() as f32
        })
        .collect()
}

/// Adds a flat sheet and returns its corners.
fn sheet(mesh: &mut HumanMeshData, corners: [Vec3; 4], kind: [f32; 3], size: [f32; 2]) -> &mut [SkinnedVertex] {
    let base = mesh.vertices.len();
    for (p, uv) in corners.into_iter().zip([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) {
        mesh.vertices.push(vertex(p, Vec3::from(kind), [size[0], size[1], 0.0, 1.0], uv));
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base as u32 + i));
    &mut mesh.vertices[base..]
}

fn smoke_sheet(mesh: &mut HumanMeshData, p: &Puff, stays: f32, sun: f32, eye: Vec3, look: Vec3) {
    let (at, size) = (p.position.as_vec3(), 2.0 * p.radius as f32);
    // Whoever stands in a puff has about half of it before the eyes.
    let near = (at.distance(eye) / size.max(0.05)).min(1.0);
    let at = at.lerp(eye + look * size * 0.5, 1.0 - near);
    let thick = p.depth() as f32 * stays * (0.5 + 0.5 * near);
    if thick < 0.003 {
        return;
    }
    let toward = (eye - at).normalize_or(Vec3::Z);
    let turn = Quat::from_axis_angle(toward, (p.seed - 0.5) * 1.2);
    let side = turn * Vec3::Y.cross(toward).normalize_or(Vec3::X) * size;
    let up = toward.cross(side);
    let (all, _) = p.mix.shade(p.droplets);
    let [r, g, b] = p.mix.whiteness(p.droplets);
    for v in sheet(mesh, [at - side - up, at + side - up, at + side + up, at - side + up], [1.0, thick, p.seed], [size, size]) {
        (v.tangent[2], v.tangent[3], v.weights) = ((all[0] / all[1]) as f32, (all[2] / all[1]) as f32, [r, g, b, sun]);
    }
}

fn flame_sheets(mesh: &mut HumanMeshData, t: &Tongue, number: u32, eye: Vec3) {
    let (from, to, tip) = (t.from.as_vec3(), t.to.as_vec3(), t.tip.as_vec3());
    let foot = (from + to) / 2.0;
    let rise = tip - foot;
    let toward = (eye - foot).normalize_or(Vec3::Z);
    let across = rise.cross(toward).normalize_or(Vec3::X);
    // As wide as the piece looks from here, and the flame itself.
    let half = ((to - from).dot(across).abs() / 2.0 + t.width as f32 * 0.8).max(0.25 * rise.length().min(0.5));
    // Several sheets one behind the other give it depth.
    for k in 0..3 {
        let seed = random(number * 3 + k + 1);
        let back = toward * (k as f32 - 1.0) * (t.width as f32 * 0.5 + (to - from).dot(toward).abs() * 0.3);
        let shift = across * (seed - 0.5) * half * 0.4;
        let tall = rise * (1.25 + 0.35 * seed);
        let low = foot + back + shift - rise * 0.05;
        sheet(mesh, [low - across * half, low + across * half, low + across * half + tall, low - across * half + tall], [0.0, 0.8, seed], [half * 2.0, tall.length()]);
    }
}

/// Flames, smoke and sparks as seen from `eye`, for [`HumanMaterial::fire`]. `sun` points to the sun, and `look` is
/// where the eye looks.
pub fn fire_mesh(tongues: &[Tongue], smoke: &Smoke, sparks: &[Spark], sun: Vec3, eye: Vec3, look: Vec3) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let bright = sun_on(smoke, sun);
    // Flames and smoke hide each other, so all are drawn from the farthest on.
    let mut order: Vec<(f32, usize, bool)> = Vec::with_capacity(tongues.len() + smoke.puffs.len());
    order.extend(smoke.puffs.iter().enumerate().map(|(i, p)| (p.position.as_vec3().distance(eye), i, true)));
    order.extend(tongues.iter().enumerate().map(|(i, t)| (((t.from + t.to) / 2.0).as_vec3().distance(eye), i, false)));
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i, is_smoke) in order {
        if is_smoke {
            smoke_sheet(&mut mesh, &smoke.puffs[i], smoke.stays(i), bright[i], eye, look);
        } else {
            flame_sheets(&mut mesh, &tongues[i], i as u32, eye);
        }
    }
    for s in sparks {
        let at = s.position.as_vec3();
        let toward = (eye - at).normalize_or(Vec3::Z);
        // A streak as long as it moves in a sixtieth of a second, and never thinner than can be seen.
        let v = s.velocity.as_vec3() / 60.0;
        let long = (v - toward * v.dot(toward)).clamp_length_max(0.15);
        let size = (s.size as f32 * 0.8).max(eye.distance(at) * 0.0009);
        let along = long * 0.5 + long.normalize_or(Vec3::Y) * size;
        let side = along.cross(toward).normalize_or(Vec3::X) * size;
        sheet(&mut mesh, [at - side - along, at + side - along, at + side + along, at - side + along], [2.0, 1.15 + 0.25 * (s.left as f32).min(1.0), 0.0], [size, along.length()]);
    }
    if mesh.indices.is_empty() { empty_mesh() } else { mesh }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_math::DVec3;
    use ab_physics::wood::{OAK, SPRUCE};

    /// Volume inside a closed mesh, by its faces.
    fn volume(m: &HumanMeshData) -> f32 {
        let p = |i: u32| Vec3::from(m.vertices[i as usize].position);
        m.indices.chunks(3).map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0).sum()
    }

    #[test]
    fn meshes_are_as_large_as_the_wood_and_face_outward() {
        let plank = Timber::plank(OAK, 0.04, 0.12, 0.8, 0.12);
        let log = Timber::log(SPRUCE, 0.10, 0.5, 0.12);
        for t in [&plank, &log] {
            let m = timber_mesh(t);
            assert!((volume(&m) / t.volume() as f32 - 1.0).abs() < 0.03, "{} {}", volume(&m), t.volume());
            for v in &m.vertices {
                assert!(Vec3::from(v.position).dot(Vec3::from(v.normal)) >= 0.0);
            }
        }
        let (stuff, section) = plank.beam();
        let mut f = MetalFrame::new(stuff);
        f.add_bar(DVec3::ZERO, DVec3::X * 0.8, 6, section, DVec3::Y);
        let m = beam_mesh(&f, &plank);
        assert!((volume(&m) / plank.volume() as f32 - 1.0).abs() < 0.03, "{}", volume(&m));
        // Upper faces look up.
        let top = m.vertices.iter().filter(|v| v.position[1] > 0.019 && v.normal[1].abs() > 0.5 && v.tangent[3] > 0.0);
        assert!(top.clone().count() > 5 && top.clone().all(|v| v.normal[1] > 0.0));
        f.elements[3].broken = true;
        assert!((volume(&beam_mesh(&f, &plank)) / volume(&m) - 5.0 / 6.0).abs() < 0.02);
    }

    #[test]
    fn fire_meshes_hold_all_parts() {
        let t = Tongue { from: DVec3::X * -0.2, to: DVec3::X * 0.2, tip: DVec3::Y * 0.5, width: 0.1, power: 9000.0 };
        let s = Spark { position: DVec3::Y, velocity: DVec3::Y, size: 0.002, left: 1.0 };
        let mut smoke = Smoke::new(1.0, 10);
        let mix = ab_physics::smoke::Mix { soot: 0.001, tar: 0.01, water: 0.0, dust: 0.0 };
        smoke.feed(&[ab_physics::smoke::Source { at: DVec3::Y, width: 0.1, heat: 1000.0, mix }], 1.0);
        let m = fire_mesh(&[t], &smoke, &[s], Vec3::Y, Vec3::Z * 3.0, Vec3::NEG_Z);
        assert_eq!(m.vertices.len(), 4 * (3 + 1 + 1));
        assert!(m.vertices.iter().all(|v| v.position.iter().all(|p| p.is_finite())));
        assert!(!fire_mesh(&[], &Smoke::default(), &[], Vec3::Y, Vec3::Z, Vec3::NEG_Z).vertices.is_empty());
    }
}
