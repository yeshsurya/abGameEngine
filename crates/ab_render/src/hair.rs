//! Strand-based hair geometry for [`ShaderMode::HairStrands`](crate::pbr_human::ShaderMode).
//!
//! Each strand is a polyline stored as pairs of vertices sharing one centerline position. The
//! vertex shader pushes the pair apart so the ribbon always faces the camera (or the light, in the
//! shadow pass). Buffers are therefore static, and animation comes from the regular bone palette.
//!
//! `SkinnedVertex` fields are reused as follows:
//! - `position`  : strand centerline
//! - `normal`    : outward normal of the *hair volume*, not of the ribbon
//! - `tangent`   : xyz = root-to-tip direction, w = signed half width
//! - `uv.x`      : `floor(occlusion * 255) + strand_seed`, `uv.y` = 0 at the root, 1 at the tip

use ab_math::Vec3;

use crate::pbr_human::{HumanMeshData, SkinnedVertex};

/// One control point along a hair strand, ordered root to tip.
#[derive(Copy, Clone, Debug)]
pub struct HairPoint {
    pub position: Vec3,
    /// Outward direction of the surrounding hair volume.
    pub normal: Vec3,
    pub half_width: f32,
    /// Ambient exposure: `0.0` = buried against the scalp, `1.0` = outermost layer.
    pub occlusion: f32,
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

/// Appends one strand to `mesh`. `seed` in `[0, 1)` drives per-strand color and highlight variation.
///
/// Strands with fewer than two points are ignored.
pub fn append_strand(mesh: &mut HumanMeshData, points: &[HairPoint], seed: f32) {
    if points.len() < 2 {
        return;
    }
    let base = mesh.vertices.len() as u32;
    let last = points.len() - 1;
    let seed = seed.clamp(0.0, 0.996);

    for (i, p) in points.iter().enumerate() {
        let ahead = points[(i + 1).min(last)].position;
        let behind = points[i.saturating_sub(1)].position;
        let mut dir = (ahead - behind).normalize_or_zero();
        if dir == Vec3::ZERO {
            dir = -Vec3::Y;
        }
        let packed = (p.occlusion.clamp(0.0, 1.0) * 255.0).floor() + seed;
        for side in [-1.0, 1.0] {
            mesh.vertices.push(SkinnedVertex {
                position: p.position.to_array(),
                normal: p.normal.to_array(),
                tangent: [dir.x, dir.y, dir.z, side * p.half_width],
                uv: [packed, i as f32 / last as f32],
                joints: p.joints,
                weights: p.weights,
            });
        }
    }
    for i in 0..last as u32 {
        let a = base + i * 2;
        mesh.indices
            .extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strand_packs_sides_seed_and_occlusion() {
        let mut mesh = HumanMeshData {
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        let pts: Vec<HairPoint> = (0..4)
            .map(|i| HairPoint {
                position: Vec3::new(0.0, -(i as f32), 0.0),
                normal: Vec3::Z,
                half_width: 0.01,
                occlusion: 0.5,
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            })
            .collect();
        append_strand(&mut mesh, &pts, 0.25);
        append_strand(&mut mesh, &pts[..1], 0.25); // too short: ignored

        assert_eq!(mesh.vertices.len(), 8);
        assert_eq!(mesh.indices.len(), 18);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < 8));
        assert_eq!(mesh.vertices[0].tangent, [0.0, -1.0, 0.0, -0.01]);
        assert_eq!(mesh.vertices[1].tangent[3], 0.01);
        assert_eq!(mesh.vertices[0].uv, [127.25, 0.0]);
        assert_eq!(mesh.vertices[7].uv[1], 1.0);
    }
}
