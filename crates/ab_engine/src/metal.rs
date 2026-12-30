//! Meshes for [`ab_physics`] bodies and metal frames.
//!
//! Topology never changes, even when metal breaks, so register a mesh once and stream its vertices
//! with `update_human_mesh_vertices`. Vertices carry their temperature for
//! [`ab_render::pbr_human::HumanMaterial::metal`].

use std::collections::HashMap;

use ab_math::DVec3;
use ab_physics::metal::{MetalFrame, Profile};
use ab_physics::{ConvexHull, Shape, ROOM_TEMPERATURE};
use ab_render::pbr_human::{HumanMeshData, SkinnedVertex};

fn vertex(p: DVec3, n: DVec3, temperature: f64) -> SkinnedVertex {
    SkinnedVertex {
        position: p.as_vec3().to_array(),
        normal: n.as_vec3().to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [(temperature / 1000.0) as f32, 0.0],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

/// Outline points and normals across a bar, as `(y, z)`: two entries per side.
fn outline(profile: Profile) -> Vec<([f64; 2], [f64; 2])> {
    let polygon = |corners: &[[f64; 2]]| {
        let n = corners.len();
        (0..n)
            .flat_map(|i| {
                let (p, q) = (corners[i], corners[(i + 1) % n]);
                let (dy, dz) = (q[0] - p[0], q[1] - p[1]);
                let l = dy.hypot(dz);
                let normal = [dz / l, -dy / l];
                [(p, normal), (q, normal)]
            })
            .collect::<Vec<_>>()
    };
    match profile {
        Profile::Rectangle { width, height } => {
            let (y, z) = (height / 2.0, width / 2.0);
            polygon(&[[-y, -z], [y, -z], [y, z], [-y, z]].map(|[a, b]| [a, -b]))
        }
        Profile::Round { radius } => {
            const SIDES: usize = 12;
            let at = |i: usize| {
                let a = -(i as f64) / SIDES as f64 * std::f64::consts::TAU;
                ([a.cos() * radius, a.sin() * radius], [a.cos(), a.sin()])
            };
            (0..SIDES).flat_map(|i| [at(i), at(i + 1)]).collect()
        }
        Profile::IBeam { width, height, web, flange } => {
            let (y, z, w, f) = (height / 2.0, width / 2.0, web / 2.0, height / 2.0 - flange);
            polygon(&[
                [-y, z], [-f, z], [-f, w], [f, w], [f, z], [y, z],
                [y, -z], [f, -z], [f, -w], [-f, -w], [-f, -z], [-y, -z],
            ])
        }
        Profile::Strip { .. } => Vec::new(),
    }
}

/// Sections along each element, ends included.
const RINGS: usize = 5;

/// Bars and sheets in their current shape. Broken bars end in stubs and torn panels disappear.
pub fn metal_mesh(frame: &MetalFrame) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let mut thickness = 0.0;
    let mut links: HashMap<(usize, usize), bool> = HashMap::new();
    for (index, e) in frame.elements.iter().enumerate() {
        if let Profile::Strip { thickness: t } = e.section.profile {
            thickness = t;
            links.insert((e.nodes[0].min(e.nodes[1]), e.nodes[0].max(e.nodes[1])), e.broken);
            continue;
        }
        let [a, b] = e.nodes.map(|n| frame.nodes[n]);
        let ups = [frame.up(index, 0), frame.up(index, 1)];
        let tangents = [frame.along(index, 0), frame.along(index, 1)];
        let shape = outline(e.section.profile);
        // Where each ring sits; the middle one is doubled so that broken bars can part there.
        let rings: Vec<(DVec3, DVec3, DVec3, f64)> = (0..=RINGS)
            .map(|k| {
                let half = usize::from(k > RINGS / 2);
                let t = (k - half) as f64 / (RINGS - 1) as f64;
                let warm = a.temperature + (b.temperature - a.temperature) * t;
                if e.broken {
                    // Each half stays with its own node and stops short of the middle.
                    let (node, out) = ([a, b][half], [t, t - 1.0][half] * 0.92);
                    let p = node.position + tangents[half] * (out * e.length);
                    return (p, tangents[half], ups[half], node.temperature);
                }
                let chord = a.position.distance(b.position);
                let (t2, t3) = (t * t, t * t * t);
                let p = a.position * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + tangents[0] * chord * (t3 - 2.0 * t2 + t)
                    + b.position * (3.0 * t2 - 2.0 * t3)
                    + tangents[1] * chord * (t3 - t2);
                let d = (b.position - a.position) * (6.0 * t - 6.0 * t2)
                    + tangents[0] * chord * (3.0 * t2 - 4.0 * t + 1.0)
                    + tangents[1] * chord * (3.0 * t2 - 2.0 * t);
                (p, d.normalize_or(tangents[0]), ups[0].lerp(ups[1], t), warm)
            })
            .collect();
        let base = mesh.vertices.len() as u32;
        let side = shape.len() as u32;
        let mut edges = Vec::new();
        for &(p, x, up, warm) in &rings {
            let y = up.reject_from_normalized(x).normalize_or(x.any_orthonormal_vector());
            let z = x.cross(y);
            for (at, n) in &shape {
                mesh.vertices.push(vertex(p + y * at[0] + z * at[1], y * n[0] + z * n[1], warm));
            }
            edges.push((p, x));
        }
        let middle = (RINGS / 2) as u32;
        for ring in (0..RINGS as u32).filter(|&r| r != middle) {
            for k in (0..side).step_by(2) {
                let (i, j) = (base + ring * side + k, base + ring * side + k + 1);
                mesh.indices.extend([i, i + side, j + side, i, j + side, j]);
            }
        }
        // Caps at both ends and at both sides of the break.
        for (ring, sign) in [(0, -1.0), (middle, 1.0), (middle + 1, -1.0), (RINGS as u32, 1.0)] {
            let (p, x) = edges[ring as usize];
            let warm = rings[ring as usize].3;
            let center = mesh.vertices.len() as u32;
            mesh.vertices.push(vertex(p, x * sign, warm));
            for k in 0..side {
                let mut v = mesh.vertices[(base + ring * side + k) as usize];
                v.normal = (x * sign).as_vec3().to_array();
                mesh.vertices.push(v);
            }
            for k in (1..=side).step_by(2) {
                let (i, j) = (center + k, center + k + 1);
                mesh.indices.extend(if sign > 0.0 { [center, j, i] } else { [center, i, j] });
            }
        }
    }

    // Sheets: smooth normals from the panels around each node.
    let mut normals = vec![DVec3::ZERO; frame.nodes.len()];
    let at = |n: usize| frame.nodes[n].position;
    for &[a, b, c, d] in &frame.panels {
        let n = (at(c) - at(a)).cross(at(d) - at(b)).normalize_or_zero();
        for k in [a, b, c, d] {
            normals[k] += n;
        }
    }
    for panel in &frame.panels {
        let torn = (0..4)
            .filter(|&i| {
                let (p, q) = (panel[i], panel[(i + 1) % 4]);
                links.get(&(p.min(q), p.max(q))).copied().unwrap_or(false)
            })
            .count();
        let base = mesh.vertices.len() as u32;
        let hidden = torn >= 2;
        let point = |n: usize, side: f64| {
            if hidden { at(panel[0]) } else { at(n) + normals[n].normalize_or_zero() * (side * thickness / 2.0) }
        };
        for side in [1.0, -1.0] {
            for &n in panel {
                let normal = normals[n].normalize_or(DVec3::Y) * side;
                mesh.vertices.push(vertex(point(n, side), normal, frame.nodes[n].temperature));
            }
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6].map(|i| base + i));
        // Edges, seen at the rim and around holes.
        for i in 0..4 {
            let (p, q) = (panel[i], panel[(i + 1) % 4]);
            let up = normals[p].normalize_or(DVec3::Y);
            let out = (at(q) - at(p)).cross(up).normalize_or_zero();
            let first = mesh.vertices.len() as u32;
            for (n, side) in [(p, -1.0), (q, -1.0), (q, 1.0), (p, 1.0)] {
                mesh.vertices.push(vertex(point(n, side), out, frame.nodes[n].temperature));
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
    }
    mesh
}

/// Mesh of a rigid shape in its own space; place it with the body's position and rotation.
pub fn shape_mesh(shape: &Shape) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let mut round = |radius: f64, half_length: f64| {
        const AROUND: u32 = 28;
        const RINGS: u32 = 16;
        for i in 0..RINGS {
            // Two rings at the equator, one for each half.
            let half = if i < RINGS / 2 { 1.0 } else { -1.0 };
            let step = if i < RINGS / 2 { i } else { i - 1 };
            let a = step as f64 / (RINGS - 2) as f64 * std::f64::consts::PI;
            for j in 0..=AROUND {
                let b = j as f64 / AROUND as f64 * std::f64::consts::TAU;
                let n = DVec3::new(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
                mesh.vertices.push(vertex(n * radius + DVec3::Y * (half * half_length), n, ROOM_TEMPERATURE));
            }
        }
        for i in 0..RINGS - 1 {
            for j in 0..AROUND {
                let (p, q) = (i * (AROUND + 1) + j, (i + 1) * (AROUND + 1) + j);
                mesh.indices.extend([p, p + 1, q + 1, p, q + 1, q]);
            }
        }
    };
    match shape {
        Shape::Sphere { radius } => round(*radius, 0.0),
        Shape::Capsule { half_length, radius } => round(*radius, *half_length),
        Shape::Cuboid { half } => {
            let corners: Vec<DVec3> = (0..8)
                .map(|i| *half * DVec3::new([-1.0, 1.0][i & 1], [-1.0, 1.0][i >> 1 & 1], [-1.0, 1.0][i >> 2]))
                .collect();
            if let Some(hull) = ConvexHull::new(&corners) {
                add_hull(&mut mesh, &hull);
            }
        }
        Shape::Hull(hull) => add_hull(&mut mesh, hull),
    }
    mesh
}

fn add_hull(mesh: &mut HumanMeshData, hull: &ConvexHull) {
    for face in &hull.faces {
        let base = mesh.vertices.len() as u32;
        let [a, b, c] = [face[0], face[1], face[2]].map(|i| hull.points[i]);
        let n = (b - a).cross(c - a).normalize_or_zero();
        mesh.vertices.extend(face.iter().map(|&i| vertex(hull.points[i], n, ROOM_TEMPERATURE)));
        for i in 1..face.len() as u32 - 1 {
            mesh.indices.extend([base, base + i, base + i + 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_math::{DQuat, Vec3};
    use ab_physics::material::MILD_STEEL;
    use ab_physics::{RigidBody, Section};

    /// Volume enclosed by a mesh; positive when faces point outward.
    fn volume(mesh: &HumanMeshData) -> f64 {
        let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position).as_dvec3();
        mesh.indices.chunks(3).map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0).sum()
    }

    #[test]
    fn meshes_hold_as_much_metal_as_the_physics() {
        for shape in [
            Shape::Sphere { radius: 0.2 },
            Shape::Capsule { half_length: 0.3, radius: 0.1 },
            Shape::Cuboid { half: DVec3::new(0.1, 0.2, 0.3) },
        ] {
            let body = RigidBody::new(shape.clone(), MILD_STEEL, DVec3::ZERO, DQuat::IDENTITY);
            let ratio = volume(&shape_mesh(&shape)) / (body.mass / MILD_STEEL.density);
            assert!((0.95..1.001).contains(&ratio), "{shape:?} {ratio}");
        }
        for section in [Section::rectangle(0.05, 0.02), Section::round(0.02), Section::i_beam(0.1, 0.12, 0.01, 0.01)] {
            let mut f = MetalFrame::new(MILD_STEEL);
            f.add_bar(DVec3::ZERO, DVec3::new(1.0, 0.5, 0.2), 5, section, DVec3::Y);
            let whole = metal_mesh(&f);
            let ratio = volume(&whole) / (f.mass() / MILD_STEEL.density);
            assert!((0.94..1.001).contains(&ratio), "{:?} {ratio}", section.profile);
            f.elements[2].broken = true;
            let broken = metal_mesh(&f);
            assert_eq!(broken.vertices.len(), whole.vertices.len());
            assert!(volume(&broken) > 0.95 * volume(&whole) && volume(&broken) < 0.99 * volume(&whole));
        }
        let mut f = MetalFrame::new(MILD_STEEL);
        f.add_sheet(DVec3::ZERO, (DVec3::X, DVec3::Z), (6, 6), 0.004);
        let ratio = volume(&metal_mesh(&f)) / (f.mass() / MILD_STEEL.density);
        assert!((ratio - 1.0).abs() < 0.01, "sheet {ratio}");
    }
}
