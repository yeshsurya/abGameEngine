//! Surface meshes for [`ab_physics`] water, to draw with
//! [`ab_render::pbr_human::HumanMaterial::water`].

use ab_math::Vec3;
use ab_physics::water::threads;
use ab_physics::{Sea, Water};
use ab_render::pbr_human::{HumanMeshData, SkinnedVertex};

fn vertex(p: Vec3, n: Vec3, depth: f32, foam: f32) -> SkinnedVertex {
    SkinnedVertex {
        position: p.to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [depth, foam],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

/// Signed distance to the water around its particles, on a grid; negative inside.
struct Field {
    min: Vec3,
    step: f32,
    size: [usize; 3],
    distance: Vec<f32>,
    foam: Vec<f32>,
}

impl Field {
    /// The surface follows the average position of nearby particles (Zhu & Bridson 2005), which is
    /// much smoother than the particles.
    fn new(water: &Water) -> Self {
        let cell = water.cell();
        let (low, high) = water.bounds();
        let step = 0.8 * cell;
        let reach = 1.2 * cell;
        let min = low - 2.0 * step;
        let size = ((high - min) / step).ceil();
        let size = [size.x as usize + 3, size.y as usize + 3, size.z as usize + 3];
        let count = size[0] * size[1] * size[2];
        let mut sums = vec![[0.0_f32; 5]; count];
        // Far below the surface nothing needs measuring.
        let (still, hidden) = (water.deep_cells(1), water.deep_cells(3));
        let seen: Vec<_> = water.drops.iter().filter(|d| !hidden[water.cell_at(d.position)]).collect();
        let layer = size[0] * size[1];
        let share = size[2].div_ceil(threads());
        let add = |first: usize, part: &mut [[f32; 5]]| {
            let last_layer = first + part.len() / layer - 1;
            let r = reach / step;
            for d in &seen {
                let g = (d.position - min) / step;
                let from = (g - r).ceil().max(Vec3::ZERO);
                let to = g + r;
                let last = |v: f32, n: usize| (v as usize).min(n);
                for k in (from.z as usize).max(first)..=last(to.z, last_layer) {
                    for j in from.y as usize..=last(to.y, size[1] - 1) {
                        for i in from.x as usize..=last(to.x, size[0] - 1) {
                            let away = (Vec3::new(i as f32, j as f32, k as f32) - g) / r;
                            let near = 1.0 - away.length_squared();
                            if near <= 0.0 {
                                continue;
                            }
                            let w = near * near * near;
                            let s = &mut part[i + size[0] * j + layer * (k - first)];
                            // Sums of the offset from the node, for precision.
                            s[0] += w;
                            s[1] -= w * away.x;
                            s[2] -= w * away.y;
                            s[3] -= w * away.z;
                            s[4] += w * d.foam;
                        }
                    }
                }
            }
        };
        if share < size[2] {
            let add = &add;
            std::thread::scope(|s| {
                for (n, part) in sums.chunks_mut(share * layer).enumerate() {
                    s.spawn(move || add(n * share, part));
                }
            });
        } else {
            add(0, &mut sums);
        }
        let radius = 0.5 * cell;
        let mut distance = Vec::with_capacity(count);
        let mut foam = Vec::with_capacity(count);
        for (n, [w, x, y, z, f]) in sums.into_iter().enumerate() {
            let at = min + Vec3::new((n % size[0]) as f32, (n / size[0] % size[1]) as f32, (n / layer) as f32) * step;
            if still[water.cell_at(at)] {
                distance.push(-radius);
                foam.push(0.0);
            } else if w > 0.0 {
                distance.push(Vec3::new(x, y, z).length() / w * reach - radius);
                foam.push(f / w);
            } else {
                distance.push(reach - radius);
                foam.push(0.0);
            }
        }
        let mut out = Self { min, step, size, distance, foam };
        out.soften();
        out
    }

    /// One pass of blur along each axis.
    fn soften(&mut self) {
        for stride in [1, self.size[0], self.size[0] * self.size[1]] {
            let old = self.distance.clone();
            for i in stride..old.len() - stride {
                self.distance[i] = 0.5 * old[i] + 0.25 * (old[i - stride] + old[i + stride]);
            }
        }
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.size[0] * (j + self.size[1] * k)
    }

    /// Smooth value between nodes.
    fn at(&self, p: Vec3) -> f32 {
        let g = ((p - self.min) / self.step).max(Vec3::ZERO);
        let (i, j, k) = (
            (g.x as usize).min(self.size[0] - 2),
            (g.y as usize).min(self.size[1] - 2),
            (g.z as usize).min(self.size[2] - 2),
        );
        let t = (g - Vec3::new(i as f32, j as f32, k as f32)).min(Vec3::ONE);
        let c = self.index(i, j, k);
        let (y, z) = (self.size[0], self.size[0] * self.size[1]);
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let row = |c: usize| mix(self.distance[c], self.distance[c + 1], t.x);
        mix(mix(row(c), row(c + y), t.y), mix(row(c + z), row(c + y + z), t.y), t.z)
    }

    /// How far the view from `eye` goes through water behind a point of the surface.
    fn depth(&self, p: Vec3, n: Vec3, eye: Vec3) -> f32 {
        let view = (p - eye).normalize_or_zero();
        let ahead = view.refract(n, 1.0 / 1.333);
        if n.dot(view) >= 0.0 || ahead == Vec3::ZERO {
            return 0.0;
        }
        let step = 1.5 * self.step;
        let high = self.min + Vec3::new(self.size[0] as f32, self.size[1] as f32, self.size[2] as f32) * self.step;
        let mut q = p + ahead * step * 0.5;
        let mut length = 0.0;
        while length < 6.0 && q.cmpgt(self.min).all() && q.cmplt(high).all() && self.at(q) < 0.0 {
            length += step;
            q += ahead * step;
        }
        length
    }
}

/// Mesh of the water in a tank as seen from `eye`. Its size changes from frame to frame, so give it
/// to `replace_human_mesh`.
pub fn water_mesh(water: &Water, eye: Vec3) -> HumanMeshData {
    const NONE: u32 = u32::MAX;
    let field = Field::new(water);
    let (low, high) = water.bounds();
    let [nx, ny, nz] = field.size;
    let stride = [1, nx, nx * ny];
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    // One vertex in each grid cell that the surface passes through.
    let mut cells = vec![NONE; field.distance.len()];
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let c = field.index(i, j, k);
                let corner = |b: usize| Vec3::new((b & 1) as f32, (b >> 1 & 1) as f32, (b >> 2) as f32);
                let value: [f32; 8] = std::array::from_fn(|b| {
                    field.distance[c + (b & 1) + (b >> 1 & 1) * stride[1] + (b >> 2) * stride[2]]
                });
                let inside = value.iter().filter(|v| **v < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for a in 0..8 {
                    for bit in [1, 2, 4] {
                        let b = a | bit;
                        if a != b && (value[a] < 0.0) != (value[b] < 0.0) {
                            sum += corner(a).lerp(corner(b), value[a] / (value[a] - value[b]));
                            count += 1.0;
                        }
                    }
                }
                let p = field.min + (Vec3::new(i as f32, j as f32, k as f32) + sum / count) * field.step;
                let e = field.step;
                let slope = |axis: Vec3| field.at(p + axis * e) - field.at(p - axis * e);
                let mut n = Vec3::new(slope(Vec3::X), slope(Vec3::Y), slope(Vec3::Z)).normalize_or(Vec3::Y);
                // Water is flat against the walls.
                let q = p.clamp(low, high);
                let out = p - q;
                let most = out.abs().max_element();
                if most > 0.0 {
                    // Edges belong to one side, or they would shine.
                    n = Vec3::select(out.abs().cmpge(Vec3::splat(most)), out.signum(), Vec3::ZERO).normalize();
                }
                cells[c] = mesh.vertices.len() as u32;
                mesh.vertices.push(vertex(q, n, field.depth(q, n, eye), field.foam[c]));
            }
        }
    }
    // One quad across each grid edge that the surface cuts.
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let c = field.index(i, j, k);
                for axis in 0..3 {
                    let (a, b) = (field.distance[c] < 0.0, field.distance[c + stride[axis]] < 0.0);
                    if a == b {
                        continue;
                    }
                    let (u, v) = (stride[(axis + 1) % 3], stride[(axis + 2) % 3]);
                    let [q0, q1, q2, q3] = [c - u - v, c - v, c, c - u].map(|c| cells[c]);
                    if a {
                        mesh.indices.extend([q0, q1, q2, q0, q2, q3]);
                    } else {
                        mesh.indices.extend([q0, q2, q1, q0, q3, q2]);
                    }
                }
            }
        }
    }
    mesh
}

const RINGS: usize = 84;
const SECTORS: usize = 120;

/// Mesh of open sea around `center`, reaching past a kilometer and finest in the middle. Its size
/// stays the same, so register it once and stream the vertices.
pub fn sea_mesh(sea: &Sea, center: Vec3) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(RINGS * SECTORS), indices: Vec::new() };
    let growth: f64 = 1.11;
    let ring = |ring: usize| {
        let radius = 0.25 * growth.powi(ring as i32) - 0.25;
        // Points of a ring stand this far apart, or as far as the next ring.
        let spacing = ((radius + 0.25) * (growth - 1.0)).max(radius * std::f64::consts::TAU / SECTORS as f64);
        (0..SECTORS).map(move |sector| {
            let (sin, cos) = (sector as f64 / SECTORS as f64 * std::f64::consts::TAU).sin_cos();
            let (x, z) = (f64::from(center.x) + radius * cos, f64::from(center.z) + radius * sin);
            let (p, spot) = sea.surface_at_scale(x, z, spacing);
            let foam = ((spot.squeeze - 0.55) * 2.2).clamp(0.0, 1.0);
            vertex(p.as_vec3(), spot.normal.as_vec3(), 30.0, foam as f32)
        })
    };
    let share = RINGS.div_ceil(threads());
    if share < RINGS {
        let ring = &ring;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..RINGS)
                .step_by(share)
                .map(|from| s.spawn(move || (from..RINGS.min(from + share)).flat_map(ring).collect::<Vec<_>>()))
                .collect();
            for part in parts {
                mesh.vertices.extend(part.join().unwrap_or_default());
            }
        });
    } else {
        mesh.vertices.extend((0..RINGS).flat_map(ring));
    }
    for ring in 0..RINGS as u32 - 1 {
        for sector in 0..SECTORS as u32 {
            let next = (sector + 1) % SECTORS as u32;
            let at = |r: u32, s: u32| r * SECTORS as u32 + s;
            let (a, b, c, d) = (at(ring, sector), at(ring, next), at(ring + 1, next), at(ring + 1, sector));
            mesh.indices.extend([a, b, c, a, c, d]);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(mesh: &HumanMeshData) -> f32 {
        let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
        mesh.indices.chunks(3).map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0).sum()
    }

    #[test]
    fn the_surface_encloses_the_water() {
        let mut water = Water::tank(Vec3::new(-0.5, 0.0, 1.0), Vec3::new(0.5, 1.0, 1.6), 0.05);
        water.fill(Vec3::new(-0.5, 0.0, 1.0), Vec3::new(0.5, 0.4, 1.6));
        let mesh = water_mesh(&water, Vec3::new(0.0, 3.0, 1.3));
        let ratio = volume(&mesh) / water.volume();
        assert!((0.93..1.07).contains(&ratio), "{ratio}");
        // Looking straight down, the view goes through all of the water.
        let top = mesh.vertices.iter().find(|v| v.position[1] > 0.35 && v.position[0].abs() < 0.1 && (v.position[2] - 1.3).abs() < 0.1);
        let depth = top.unwrap().uv[0];
        assert!((depth - 0.4).abs() < 0.12, "{depth}");
        let empty = Water::tank(Vec3::ZERO, Vec3::ONE, 0.1);
        assert!(water_mesh(&empty, Vec3::ZERO).vertices.is_empty());
    }

    #[test]
    fn the_sea_faces_up() {
        let mesh = sea_mesh(&Sea::from_wind(0.0, 8.0, [1.0, 0.0], 20, 1), Vec3::ZERO);
        assert_eq!(mesh.vertices.len(), RINGS * SECTORS);
        let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
        let up = mesh.indices.chunks(3).filter(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).y >= 0.0).count();
        assert!(up * 100 > mesh.indices.len() / 3 * 99);
        assert!(mesh.vertices.iter().map(|v| v.position[0]).fold(0.0, f32::max) > 1000.0);
    }
}
