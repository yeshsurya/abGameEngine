//! Hills, flames on them, and fire whirls, to look at.

use ab_math::{DVec3, Mat4, Vec3};
use ab_physics::fire::{lean, Tongue};
use ab_physics::{Land, Wind};
use ab_plants::GrassFire;
use ab_render::pbr_human::{HumanMeshData, SkinnedVertex};

/// The ground of a hill. `color` tells how a place looks. Draw it with [`crate::ground::ground_draw`].
pub fn land_mesh(land: &Land, color: &dyn Fn(f32, f32) -> [f32; 3]) -> HumanMeshData {
    let [n, m] = land.count;
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(n * m), indices: Vec::with_capacity(6 * n * m) };
    for k in 0..m {
        for i in 0..n {
            let (x, z) = (land.corner[0] + i as f32 * land.cell, land.corner[1] + k as f32 * land.cell);
            let [a, b] = land.slope(x, z);
            let c = color(x, z);
            mesh.vertices.push(SkinnedVertex {
                position: [x, land.heights[i + k * n], z],
                normal: Vec3::new(-a, 1.0, -b).normalize().to_array(),
                tangent: [c[0], c[1], c[2], 1.0],
                uv: [0.0; 2],
                joints: [0; 4],
                weights: [0.05, 0.0, 0.0, 0.0],
            });
        }
    }
    for k in 0..m - 1 {
        for i in 0..n - 1 {
            let [a, b, c, d] = [i + k * n, i + 1 + k * n, i + 1 + (k + 1) * n, i + (k + 1) * n].map(|v| v as u32);
            mesh.indices.extend([a, c, b, a, d, c]);
        }
    }
    mesh
}

/// Flames of a grass fire, at most about `most` of them, that lean with the wind and into whirls. For [`crate::timber::fire_mesh`].
pub fn grass_tongues(grass: &GrassFire, wind: &Wind, cell: f32, most: usize) -> Vec<Tongue> {
    let flames: Vec<_> = grass.flames().collect();
    // Where many spots burn, only some are drawn, larger.
    let every = flames.len().div_ceil(most.max(1)).max(1);
    let half = f64::from(cell) * (every as f64).sqrt();
    let across = DVec3::Y.cross(wind.direction());
    flames
        .into_iter()
        .step_by(every)
        .map(|(at, long, _)| {
            let from = at.as_dvec3() + DVec3::Y * 0.05;
            let way = lean(f64::from(long), wind.at(from + DVec3::Y * f64::from(0.5 * long)));
            Tongue { from: from - across * half, to: from + across * half, tip: from + way * f64::from(long), width: 1.2 * half, power: 1.0e4 }
        })
        .collect()
}

/// Flames that wind up in fire whirls.
pub fn whirl_tongues(wind: &Wind, time: f32) -> Vec<Tongue> {
    let mut out = Vec::new();
    for w in &wind.fires.whirls {
        // Only what spin adds is drawn as a column.
        let share = ((w.tall / w.plain.max(0.1) - 1.0) / 0.5).clamp(0.0, 1.0);
        if share < 0.1 {
            continue;
        }
        const ARMS: usize = 3;
        const PARTS: usize = 11;
        let turns = (w.speed(w.core) / w.core).clamp(-9.0, 9.0);
        for arm in 0..ARMS {
            for i in 0..PARTS {
                // Each arm starts at another height, so that no rings show.
                let up = (i as f32 + (arm as f32 + 0.5 * (i as f32 * 2.4).sin().abs()) / ARMS as f32) / PARTS as f32;
                let angle = |up: f32| arm as f32 / ARMS as f32 * std::f32::consts::TAU + time * turns + up * 5.0 * turns.signum();
                // Narrow at the waist, wider at the foot and top.
                let r = |up: f32| w.core * (0.55 + 0.9 * (up - 0.3).powi(2) + 0.5 * (1.0 - up).powi(6));
                let sway = Vec3::new((time * 1.3 + up * 2.0).sin(), 0.0, (time * 1.1 + up * 2.6).cos()) * 0.35 * w.core * up;
                let at = |up: f32| w.at + (Vec3::new(angle(up).cos() * r(up), up * w.tall, angle(up).sin() * r(up)) + sway).as_dvec3();
                let half = f64::from((0.45 + 0.25 * (i as f32 * 1.9 + arm as f32).cos()) * r(up)) * DVec3::new(-f64::from(angle(up).sin()), 0.0, f64::from(angle(up).cos()));
                let foot = at(up);
                let tip = at(up + (3.6 - 1.2 * up + 0.8 * (i as f32 * 3.1 + arm as f32 * 1.7).sin()) / PARTS as f32);
                out.push(Tongue { from: foot - half, to: foot + half, tip, width: f64::from(1.1 * r(up)) * f64::from(share), power: 2.0e5 });
            }
        }
    }
    out
}

/// Moves flat squares of grass onto a hill: the matrix keeps `x` and `z` and lifts the corners.
pub(crate) fn laid_on(corner: Vec3, size: f32, height: &dyn Fn(f32, f32) -> f32) -> Mat4 {
    let h = |a: f32, b: f32| height(corner.x + a * size, corner.z + b * size);
    let (a, b, c, d) = (h(0.0, 0.0), h(1.0, 0.0), h(0.0, 1.0), h(1.0, 1.0));
    let (u, v) = ((b - a + d - c) / 2.0 / size, (c - a + d - b) / 2.0 / size);
    let y = (a + b + c + d) / 4.0 - (u + v) * size / 2.0;
    Mat4::from_cols(Vec3::new(1.0, u, 0.0).extend(0.0), Vec3::Y.extend(0.0), Vec3::new(0.0, v, 1.0).extend(0.0), Vec3::new(corner.x, y, corner.z).extend(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grass_lies_on_hills_and_hills_face_up() {
        let l = Land::new([0.0; 2], 2.0, [20, 20], |x, z| 0.2 * x - 0.1 * z + 1.0);
        let m = land_mesh(&l, &|_, _| [0.1; 3]);
        for t in m.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(m.vertices[i as usize].position));
            assert!((b - a).cross(c - a).y > 0.0);
        }
        let place = laid_on(Vec3::new(6.0, 0.0, 12.0), 6.0, &|x, z| l.height(x, z));
        let p = place.transform_point3(Vec3::new(3.0, 0.0, 4.0));
        assert!((p.y - l.height(9.0, 16.0)).abs() < 1e-4 && p.x == 9.0);
    }
}
