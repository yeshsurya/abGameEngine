//! Meshes for lava, loose grains and streaming sand, and light in dust storms.

use ab_math::{Mat4, Quat, Vec3};
use ab_physics::smoke::Puff;
use ab_physics::{Blast, Drift, DustStorm, Grains, Ground, Lava, Smoke, Worn};
use ab_render::pbr_human::{HumanDrawCall, HumanLightRig, HumanMaterial, HumanMeshData, SkinnedVertex};

use crate::timber::empty_mesh;

/// Lava, and rock that still glows.
pub fn lava_mesh(lava: &Lava, ground: &Ground) -> HumanMeshData {
    let [n, m] = lava.count;
    let seen = |i: usize| lava.spots[i].deep > 1.0e-3 || lava.spots[i].ember > 0.0;
    let level = |i: usize| {
        let s = &lava.spots[i];
        // Edges dive below the ground, so that they end in a rounded lobe.
        let own = ground.columns[i].top;
        if s.deep > 1.0e-3 {
            return own + s.deep;
        }
        if s.ember > 0.0 {
            return own + 0.006;
        }
        // As far below as the lava beside it stands above, so that edges run midway between columns.
        let (x, z) = (i % n, i / n);
        let (mut sum, mut count) = (0.0, 0.0);
        for q in z.saturating_sub(1)..=(z + 1).min(m - 1) {
            for p in x.saturating_sub(1)..=(x + 1).min(n - 1) {
                let o = &lava.spots[p + q * n];
                if o.deep > 1.0e-3 {
                    sum += ground.columns[p + q * n].top + o.deep - own;
                    count += 1.0;
                }
            }
        }
        own - (sum / f32::max(count, 1.0)).clamp(0.01, 0.4)
    };
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let mut slot = vec![u32::MAX; n * m];
    let mut vertex = |i: usize, mesh: &mut HumanMeshData| -> u32 {
        if slot[i] == u32::MAX {
            slot[i] = mesh.vertices.len() as u32;
            let (x, z) = (i % n, i / n);
            let (a, b, p, q) = (x.saturating_sub(1), (x + 1).min(n - 1), z.saturating_sub(1), (z + 1).min(m - 1));
            let dx = (level(b + z * n) - level(a + z * n)) / ((b - a).max(1) as f32 * lava.cell);
            let dz = (level(x + q * n) - level(x + p * n)) / ((q - p).max(1) as f32 * lava.cell);
            let [px, pz] = ground.place(i);
            let s = &lava.spots[i];
            let skin = if seen(i) { s.skin } else { 700.0 };
            mesh.vertices.push(SkinnedVertex {
                position: [px, level(i), pz],
                normal: Vec3::new(-dx, 1.0, -dz).normalize().to_array(),
                tangent: [0.03, 0.03, 0.03, 1.0],
                uv: lava.speed(i),
                joints: [0; 4],
                weights: [skin / 1000.0, s.core / 1000.0, if s.deep > 1.0e-3 { s.crust } else { s.ember.max(0.1) }, s.deep],
            });
        }
        slot[i]
    };
    for z in 0..m - 1 {
        for x in 0..n - 1 {
            let i = x + z * n;
            let four = [i, i + 1, i + n + 1, i + n];
            if four.iter().any(|i| seen(*i)) {
                let [a, b, c, d] = four.map(|i| vertex(i, &mut mesh));
                mesh.indices.extend([a, c, b, a, d, c]);
            }
        }
    }
    if mesh.indices.is_empty() { empty_mesh() } else { mesh }
}

/// Draws lava whose mesh is registered as `mesh`.
pub fn lava_draw(mesh: usize, time: f32) -> HumanDrawCall {
    HumanDrawCall { mesh_id: mesh, model: Mat4::IDENTITY, material: HumanMaterial::lava(time), bone_matrices: Vec::new() }
}

/// Loose grains as small rounded stones. Draw it with [`crate::ground::ground_draw`].
pub fn grains_mesh(grains: &Grains) -> HumanMeshData {
    const AXES: [Vec3; 6] = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
    const FACES: [[u32; 3]; 8] = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(6 * grains.grains.len()), indices: Vec::with_capacity(24 * grains.grains.len()) };
    // Eight flat sides leave gaps between balls, so they are drawn a little larger.
    let size = grains.radius * 1.35;
    for (i, g) in grains.grains.iter().enumerate() {
        let base = mesh.vertices.len() as u32;
        let h = (i as u32).wrapping_mul(2_654_435_761);
        let tone = 0.82 + 0.36 * ((h >> 8) & 255) as f32 / 255.0;
        let turn = Quat::from_rotation_x((h & 255) as f32 * 0.025) * Quat::from_rotation_y(((h >> 16) & 255) as f32 * 0.025);
        let c = grains.soil.color.map(|c| c * tone);
        for a in AXES {
            let n = turn * a;
            mesh.vertices.push(SkinnedVertex { position: (g.at + n * size).to_array(), normal: n.to_array(), tangent: [c[0], c[1], c[2], 1.0], uv: [0.0; 2], joints: [0; 4], weights: [g.wet, 0.0, 0.0, 0.0] });
        }
        mesh.indices.extend(FACES.iter().flatten().map(|k| base + k));
    }
    if mesh.indices.is_empty() { empty_mesh() } else { mesh }
}

/// Veils a mesh of [`crate::ground::ground_mesh`] with the sand that streams over it.
pub fn stream_over(mesh: &mut HumanMeshData, ground: &Ground, drift: &Drift, blast: &Blast) {
    let each = blast.shade(1.0);
    for (i, (v, flux)) in mesh.vertices.iter_mut().zip(&drift.flux).enumerate() {
        if ground.columns[i].flow < 1.0e-3 {
            v.tangent[3] = 1.0 + (flux * each).min(4.0);
        }
    }
}

/// Grains that fly past `eye`, as streaks as long as they move in a sixtieth of a second. Real ones are far more and
/// smaller; `count` of them stand for all. Draw it with [`HumanMaterial::fire`].
pub fn sand_streaks(ground: &Ground, drift: &Drift, blast: &Blast, eye: Vec3, look: Vec3, time: f32, count: usize) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let full = drift.flux.iter().copied().fold(0.0, f32::max);
    if full <= 0.0 {
        return empty_mesh();
    }
    let random = |i: usize, k: u32| {
        let h = (i as u32 * 8 + k).wrapping_mul(374_761_393);
        let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
    };
    let (way, side) = (blast.toward, Vec3::new(-blast.toward.z, 0.0, blast.toward.x));
    // As many as the wind can carry at its best near 20 m/s.
    let share = (blast.shade(full) / 0.07).min(1.5);
    let color = Vec3::from(ground.soils[0].color) * 1.35;
    let flat = look.with_y(0.0).normalize_or(Vec3::NEG_Z);
    for i in 0..count {
        // More of them near the eye.
        let span = 3.0 + 13.0 * random(i, 0);
        let up = -blast.deep * (1.0 - random(i, 1)).max(1.0e-4).ln();
        let speed = blast.speed(up);
        // They come in snakes that the gusts draw.
        let snake = (random(i, 2) * 24.0).floor();
        let across = ((snake + 0.5) / 24.0 - 0.5 + 0.02 * (time * 0.9 + snake * 2.4).sin() + 0.025 * (random(i, 3) - 0.5)) * 2.0 * span;
        let run = ((random(i, 4) + time * speed / (2.0 * span)).fract() - 0.5) * 2.0 * span;
        let middle = eye + flat * span;
        // Fixed to the world, not to the eye.
        let near = |v: f32, mid: f32| mid + (v - mid + span).rem_euclid(2.0 * span) - span;
        let p = way * near(run, middle.dot(way)) + side * near(across, middle.dot(side));
        let flux = drift.at(ground, p.x, p.z);
        if random(i, 5) > share * flux / full {
            continue;
        }
        let at = p.with_y(ground.height(p.x, p.z) + up + 0.003);
        let far = at.distance(eye);
        let toward = (eye - at) / far.max(1.0e-3);
        let along = way * speed / 120.0;
        let thin = (0.0009 + 0.0009 * random(i, 6)).max(far * 0.0006);
        let wide = along.cross(toward).normalize_or(Vec3::Y) * thin;
        let base = mesh.vertices.len() as u32;
        let tone = color * (0.75 + 0.5 * random(i, 7));
        for (q, uv) in [(at - along - wide, [0.0, 0.0]), (at - along + wide, [1.0, 0.0]), (at + along + wide, [1.0, 1.0]), (at + along - wide, [0.0, 1.0])] {
            mesh.vertices.push(SkinnedVertex { position: q.to_array(), normal: [3.0, 0.55, 0.0], tangent: [thin, speed / 60.0, 1.0, 1.0], uv, joints: [0; 4], weights: [tone.x, tone.y, tone.z, 1.0] });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
    }
    if mesh.indices.is_empty() { empty_mesh() } else { mesh }
}

/// An upright post around its middle, `half` as large each way, whose side toward `-X` is worn by sand. Draw it with
/// [`crate::ground::ground_draw`].
pub fn worn_mesh(half: Vec3, worn: &Worn) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let c = worn.stuff.color;
    let mut quad = |p: [Vec3; 4], n: [Vec3; 4]| {
        let base = mesh.vertices.len() as u32;
        for (p, n) in p.into_iter().zip(n) {
            mesh.vertices.push(SkinnedVertex { position: p.to_array(), normal: n.normalize_or(Vec3::Y).to_array(), tangent: [c[0], c[1], c[2], 1.0], uv: [0.0; 2], joints: [0; 4], weights: [0.0; 4] });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|k| base + k));
    };
    let bands = worn.cut.len();
    let cut = |i: usize| (worn.cut[i.saturating_sub(1)] + worn.cut[i.min(bands - 1)]) / 2.0;
    let y = |i: usize| -half.y + 2.0 * half.y * i as f32 / bands as f32;
    let slant = |i: usize| {
        let (a, b) = (i.saturating_sub(1), (i + 1).min(bands));
        Vec3::new(-1.0, (cut(b) - cut(a)) / (y(b) - y(a)), 0.0)
    };
    // The middle of the face stands out a little, as its edges are hit from two ways.
    const ACROSS: [f32; 5] = [-1.0, -0.6, 0.0, 0.6, 1.0];
    let x = |i: usize, s: f32| -half.x + cut(i) * (1.0 + 0.25 * s * s);
    for i in 0..bands {
        for w in ACROSS.windows(2) {
            let p = |i: usize, s: f32| Vec3::new(x(i, s), y(i), s * half.z);
            let n = |i: usize, s: f32| slant(i) + Vec3::Z * (0.5 * s * cut(i) / half.z);
            quad([p(i, w[0]), p(i, w[1]), p(i + 1, w[1]), p(i + 1, w[0])], [n(i, w[0]), n(i, w[1]), n(i + 1, w[1]), n(i + 1, w[0])]);
        }
        let (a, b, low, high) = (x(i, 1.0), x(i + 1, 1.0), y(i), y(i + 1));
        quad([Vec3::new(a, low, half.z), Vec3::new(half.x, low, half.z), Vec3::new(half.x, high, half.z), Vec3::new(b, high, half.z)], [Vec3::Z; 4]);
        quad([Vec3::new(half.x, low, -half.z), Vec3::new(a, low, -half.z), Vec3::new(b, high, -half.z), Vec3::new(half.x, high, -half.z)], [Vec3::NEG_Z; 4]);
    }
    quad([Vec3::new(half.x, -half.y, half.z), Vec3::new(half.x, -half.y, -half.z), Vec3::new(half.x, half.y, -half.z), Vec3::new(half.x, half.y, half.z)], [Vec3::X; 4]);
    let a = x(bands, 0.0);
    quad([Vec3::new(a, half.y, half.z), Vec3::new(half.x, half.y, half.z), Vec3::new(half.x, half.y, -half.z), Vec3::new(a, half.y, -half.z)], [Vec3::Y; 4]);
    mesh
}

/// Dims and colors light for an eye in or near a dust storm. `sun` points to the sun.
pub fn dusty_light(mut rig: HumanLightRig, storm: &DustStorm, eye: Vec3, sun: Vec3) -> HumanLightRig {
    let at = eye.as_dvec3();
    let light = storm.light(at, sun) as f32;
    let inside = (storm.density(at) / storm.dust.max(1e-9)).min(1.0) as f32;
    let straight = (-0.3 * storm.depth(at, sun)).exp() as f32;
    rig.key_intensity *= straight;
    rig.key_color = rig.key_color.lerp(Vec3::new(1.0, 0.62, 0.32), 1.0 - straight);
    // What the sun loses comes back as brown light from all around.
    let glow = Vec3::new(0.62, 0.36, 0.16) * ((rig.ambient_sky.max_element() + rig.key_color.max_element()) * 1.6 * light.sqrt());
    rig.ambient_sky = rig.ambient_sky.lerp(glow, inside);
    rig.ambient_ground = rig.ambient_ground.lerp(glow * 0.6, inside);
    rig.fog = rig.fog.max((600.0 * storm.density(at) * 0.5) as f32);
    rig
}

/// Smoke and dust together, to draw with [`crate::timber::fire_mesh`].
pub fn with_dust(smoke: &Smoke, storm: Option<&DustStorm>, eye: Vec3, most: usize) -> Smoke {
    let mut all = Smoke::new(1.0, 1);
    all.puffs = storm.map_or(Vec::<Puff>::new(), |s| s.puffs(eye.as_dvec3(), most));
    all.puffs.extend(smoke.puffs.iter().copied());
    all.most = all.puffs.len() * 2 + 1;
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_physics::ground::{LOAM, SAND};

    #[test]
    fn streaming_sand_shows_only_where_it_blows() {
        let mut g = Ground::new([-10.0; 2], 0.5, [40, 40], SAND, 0.02, |_, _| (0.0, 1.0));
        let wind = ab_physics::Wind::new(18.0, [1.0, 0.0], 0.001, 1);
        let mut d = Drift::new(1.0);
        d.comes_in = 1.0;
        let b = Blast::new(SAND.grain, 18.0, Vec3::X);
        let see = |g: &Ground, d: &Drift| sand_streaks(g, d, &b, Vec3::new(0.0, 1.0, 5.0), Vec3::NEG_Z, 1.0, 2000).vertices.len() / 4;
        assert_eq!(see(&g, &d), empty_mesh().vertices.len() / 4);
        d.step(&mut g, &wind, 18.0, 0.02);
        let many = see(&g, &d);
        let mut m = crate::ground::ground_mesh(&g, None);
        stream_over(&mut m, &g, &d, &b);
        println!("{many} streaks, veil {:.3}", m.vertices[820].tangent[3] - 1.0);
        assert!(many > 300 && m.vertices[820].tangent[3] > 1.02);
    }

    #[test]
    fn meshes_face_outward() {
        let g = Ground::new([0.0; 2], 0.5, [8, 8], LOAM, 0.5, |_, _| (0.0, 1.0));
        let mut l = Lava::on(&g);
        l.pour(27, 0.3, 1400.0);
        let lava = lava_mesh(&l, &g);
        assert_eq!(lava.vertices.len(), 9);
        let mut s = Grains::new(0.1, SAND);
        s.fill(Vec3::ZERO, Vec3::splat(0.5), 0.2, |_| true);
        let sand = grains_mesh(&s);
        assert_eq!(sand.vertices.len(), 6 * s.grains.len());
        let mut post = Worn::new(ab_physics::blast::GYPSUM, 0.0, 1.0, 1.0);
        post.cut.iter_mut().enumerate().for_each(|(i, c)| *c = 0.05 * (-(i as f32 - 8.0).powi(2) / 20.0).exp());
        let post = worn_mesh(Vec3::new(0.15, 0.5, 0.15), &post);
        for m in [&lava, &sand, &post] {
            for t in m.indices.chunks(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(m.vertices[i as usize].position));
                let n: Vec3 = t.iter().map(|i| Vec3::from(m.vertices[*i as usize].normal)).sum();
                assert!((b - a).cross(c - a).dot(n) > 0.0);
            }
        }
    }
}
