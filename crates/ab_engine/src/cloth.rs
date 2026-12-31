//! Meshes for cloth from [`ab_particles::PbdSystem`].

use ab_math::Vec3;
use ab_particles::PbdSystem;
use ab_render::pbr_human::{HumanMeshData, SkinnedVertex};

/// Mesh of a cloth from `spawn_cloth`, `cols` particles wide, with both faces. Its size stays the
/// same, so register it once and stream the vertices.
pub fn cloth_mesh(system: &PbdSystem, cloth: &[usize], cols: usize) -> HumanMeshData {
    let rows = cloth.len() / cols;
    let at = |r: usize, c: usize| system.particles[cloth[r * cols + c]].position;
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(cloth.len() * 2), indices: Vec::new() };
    for side in [1.0, -1.0] {
        let base = mesh.vertices.len() as u32;
        for r in 0..rows {
            for c in 0..cols {
                let across = at(r, (c + 1).min(cols - 1)) - at(r, c.saturating_sub(1));
                let down = at((r + 1).min(rows - 1), c) - at(r.saturating_sub(1), c);
                let normal = down.cross(across).normalize_or(Vec3::Z) * side;
                let along = across.normalize_or(Vec3::X);
                mesh.vertices.push(SkinnedVertex {
                    // A little apart, so that the faces do not fight.
                    position: (at(r, c) + normal * 0.002).to_array(),
                    normal: normal.to_array(),
                    tangent: [along.x, along.y, along.z, 1.0],
                    uv: [c as f32 / (cols - 1) as f32, r as f32 / (rows - 1) as f32],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        for r in 0..rows as u32 - 1 {
            for c in 0..cols as u32 - 1 {
                let i = base + r * cols as u32 + c;
                let [a, b, d, e] = [i, i + 1, i + cols as u32, i + cols as u32 + 1];
                if side > 0.0 {
                    mesh.indices.extend([a, d, b, b, d, e]);
                } else {
                    mesh.indices.extend([a, b, d, b, e, d]);
                }
            }
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_point_the_way_their_normals_do() {
        let mut s = PbdSystem::new(0.2);
        let cloth = s.spawn_cloth(Vec3::Y, 5, 4, 0.1, 0.01, 0.0, true, [1.0; 4], [1.0; 4]);
        let mesh = cloth_mesh(&s, &cloth, 5);
        assert_eq!((mesh.vertices.len(), mesh.indices.len()), (40, 2 * 6 * 12));
        for t in mesh.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(mesh.vertices[i as usize].position));
            let n = Vec3::from(mesh.vertices[t[0] as usize].normal);
            assert!((b - a).cross(c - a).dot(n) > 0.0);
        }
    }
}
