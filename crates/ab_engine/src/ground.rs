//! Meshes for soft ground, puddles and mud.

use ab_math::{Mat4, Vec3};
use ab_physics::Ground;
use ab_render::pbr_human::{HumanDrawCall, HumanMaterial, HumanMeshData, SkinnedVertex};

/// The surface that is seen: firm soil, or the water or mud on top of it. `skirt` closes the sides down to a height.
pub fn ground_mesh(ground: &Ground, skirt: Option<f32>) -> HumanMeshData {
    let [n, m] = ground.count;
    // Water ends where the soil comes through, not in a step.
    let level = |i: usize| {
        let c = &ground.columns[i];
        c.top + c.flow
    };
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(n * m), indices: Vec::with_capacity(6 * n * m) };
    for k in 0..m {
        for i in 0..n {
            let at = i + k * n;
            let c = &ground.columns[at];
            let [x, z] = ground.place(at);
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            let (p, q) = (k.saturating_sub(1), (k + 1).min(m - 1));
            let dx = (level(b + k * n) - level(a + k * n)) / ((b - a).max(1) as f32 * ground.cell);
            let dz = (level(i + q * n) - level(i + p * n)) / ((q - p).max(1) as f32 * ground.cell);
            let color = ground.soil_at(at).color;
            mesh.vertices.push(SkinnedVertex {
                position: [x, level(at), z],
                normal: Vec3::new(-dx, 1.0, -dz).normalize().to_array(),
                tangent: [color[0], color[1], color[2], 1.0],
                uv: ground.speed(at),
                joints: [0; 4],
                weights: [c.wet, c.flow, c.share(), c.worked],
            });
        }
    }
    let at = |i: usize, k: usize| (i + k * n) as u32;
    for k in 0..m - 1 {
        for i in 0..n - 1 {
            let (a, b, c, d) = (at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1));
            // Along the flatter diagonal, so ridges and ruts stay smooth.
            if (level(a as usize) - level(c as usize)).abs() < (level(b as usize) - level(d as usize)).abs() {
                mesh.indices.extend([a, c, b, a, d, c]);
            } else {
                mesh.indices.extend([a, d, b, b, d, c]);
            }
        }
    }
    if let Some(low) = skirt {
        let mut side = |edge: Vec<u32>, out: Vec3| {
            let base = mesh.vertices.len() as u32;
            for i in &edge {
                let mut v = mesh.vertices[*i as usize];
                v.normal = out.to_array();
                // The cut face shows soil, not water.
                v.weights[1] = 0.0;
                mesh.vertices.push(v);
                v.position[1] = low;
                mesh.vertices.push(v);
            }
            for j in 0..edge.len() as u32 - 1 {
                let (a, b) = (base + 2 * j, base + 2 * j + 2);
                mesh.indices.extend([a, b + 1, b, a, a + 1, b + 1]);
            }
        };
        side((0..n).rev().map(|i| at(i, 0)).collect(), Vec3::NEG_Z);
        side((0..n).map(|i| at(i, m - 1)).collect(), Vec3::Z);
        side((0..m).map(|k| at(0, k)).collect(), Vec3::NEG_X);
        side((0..m).rev().map(|k| at(n - 1, k)).collect(), Vec3::X);
    }
    mesh
}

/// Draws ground whose mesh is registered as `mesh`.
pub fn ground_draw(mesh: usize, time: f32) -> HumanDrawCall {
    HumanDrawCall { mesh_id: mesh, model: Mat4::IDENTITY, material: HumanMaterial::ground(time), bone_matrices: Vec::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_physics::ground::LOAM;

    #[test]
    fn ground_meshes_face_outward() {
        let mut g = Ground::new([0.0; 2], 0.5, [8, 6], LOAM, 0.5, |x, _| (0.1 * x, 1.0));
        g.pour(2.0, 1.5, 0.8, 0.1, 0.2);
        let m = ground_mesh(&g, Some(-1.0));
        for t in m.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(m.vertices[i as usize].position));
            let n = Vec3::from(m.vertices[t[0] as usize].normal);
            assert!((b - a).cross(c - a).dot(n) > 0.0, "{a} {b} {c} {n}");
        }
        assert_eq!(m.vertices.len(), 8 * 6 + 2 * 2 * (8 + 6));
        assert!(m.vertices.iter().any(|v| v.weights[1] > 0.09 && v.weights[2] > 0.19));
    }
}
