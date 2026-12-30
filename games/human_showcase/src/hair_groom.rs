//! Procedural strand groom: side-parted, shoulder-grazing hair combed over the sculpted head.
//!
//! 1. [`HeadSurface`] turns the parametric bust into a fast signed-distance query.
//! 2. A few hundred *guide* strands are traced over the scalp, blending comb direction and gravity.
//! 3. Thousands of render strands interpolate their nearest guides, then clump toward one of them.
//! 4. Points below the ears are weighted to [`HAIR_CHAINS`] simulated chains, so XPBD motion
//!    reaches every strand through the bone palette without touching the vertex buffer.

use std::f32::consts::{PI, TAU};

use ab_engine::prelude::*;
use ab_engine::render::hair::{append_strand, HairPoint};
use ab_engine::render::pbr_human::{HumanMeshData, SkinnedVertex};

use crate::bust_builder::{
    brow_center_y, eval_bust_point, eyelid_margin, face_front_point, smoothstep, JOINT_HEAD,
    LID_HALF_WIDTH,
};

/// Render strand count. Mobile and web get fewer, wider strands.
#[cfg(not(any(target_arch = "wasm32", target_os = "android")))]
const STRAND_COUNT: usize = 15_000;
#[cfg(any(target_arch = "wasm32", target_os = "android"))]
const STRAND_COUNT: usize = 7_000;

const GUIDE_COUNT: usize = 620;
const POINTS_PER_STRAND: usize = 16;
/// Total ribbon width summed over all strands stays constant when the count changes.
const STRAND_HALF_WIDTH: f32 = 0.00052 * 15_000.0 / STRAND_COUNT as f32;

// --- Simulated chains ---
pub const HAIR_CHAINS: usize = 12;
/// Free (simulated) particles per chain; the pinned root follows the head joint.
pub const CHAIN_FREE_POINTS: usize = 4;
/// Hair palette: bone 0 is the head, followed by every chain's free points.
pub const HAIR_BONES: usize = 1 + HAIR_CHAINS * CHAIN_FREE_POINTS;
const CHAIN_TOP_Y: f32 = 0.30;
const CHAIN_STEP_Y: f32 = 0.065;
const CHAIN_RADIUS: f32 = 0.176;
/// Chains cover the sides and back; the face opening is left free.
const CHAIN_FRONT_GAP: f32 = 0.95;

const SCALP_CENTER: Vec3 = Vec3::new(0.0, 0.33, -0.012);

/// Bind-pose position of point `k` (0 = pinned root) on simulated chain `chain`.
pub fn chain_rest_point(chain: usize, k: usize) -> Vec3 {
    let span = TAU - 2.0 * CHAIN_FRONT_GAP;
    let phi = CHAIN_FRONT_GAP + span * chain as f32 / (HAIR_CHAINS - 1) as f32;
    Vec3::new(
        CHAIN_RADIUS * phi.sin(),
        CHAIN_TOP_Y - CHAIN_STEP_Y * k as f32,
        SCALP_CENTER.z + CHAIN_RADIUS * phi.cos(),
    )
}

fn chain_weights(p: Vec3, along: f32) -> ([u32; 4], [f32; 4]) {
    let depth = (CHAIN_TOP_Y - p.y) / CHAIN_STEP_Y * smoothstep(0.05, 0.35, along);
    let depth = depth.clamp(0.0, CHAIN_FREE_POINTS as f32);
    let k = (depth as usize).min(CHAIN_FREE_POINTS - 1);
    let fk = depth - k as f32;

    let phi = p.x.atan2(p.z - SCALP_CENTER.z).rem_euclid(TAU);
    let span = TAU - 2.0 * CHAIN_FRONT_GAP;
    let c = ((phi - CHAIN_FRONT_GAP) / span * (HAIR_CHAINS - 1) as f32)
        .clamp(0.0, (HAIR_CHAINS - 1) as f32);
    let c0 = (c as usize).min(HAIR_CHAINS - 2);
    let fc = c - c0 as f32;

    let bone = |chain: usize, k: usize| match k {
        0 => 0,
        _ => (1 + chain * CHAIN_FREE_POINTS + k - 1) as u32,
    };
    (
        [
            bone(c0, k),
            bone(c0, k + 1),
            bone(c0 + 1, k),
            bone(c0 + 1, k + 1),
        ],
        [
            (1.0 - fc) * (1.0 - fk),
            (1.0 - fc) * fk,
            fc * (1.0 - fk),
            fc * fk,
        ],
    )
}

/// Small deterministic generator, so the groom is identical on every platform.
struct Rng(u32);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// Approximate signed distance to the bust, precomputed as radius tables.
///
/// The neck and shoulders are star-shaped around the vertical axis; the cranium is star-shaped
/// around [`SCALP_CENTER`], which stays well behaved at the crown where the first table does not.
pub struct HeadSurface {
    cylinder: Vec<f32>,
    sphere: Vec<f32>,
}

impl HeadSurface {
    const PHI: usize = 192;
    const ROWS: usize = 160;
    const ELEV: usize = 96;
    const Y_MIN: f32 = -0.35;
    const Y_MAX: f32 = 0.5575;

    pub fn build() -> Self {
        let mut cylinder = vec![0.0; Self::PHI * Self::ROWS];
        const SAMPLES: usize = 768;
        for row in 0..Self::ROWS {
            let y =
                Self::Y_MIN + (Self::Y_MAX - Self::Y_MIN) * row as f32 / (Self::ROWS - 1) as f32;
            let polar = |i: usize| {
                let p = eval_bust_point(y, i as f32 / SAMPLES as f32 * TAU, false, false);
                let z = p.z - SCALP_CENTER.z;
                (p.x.atan2(z).rem_euclid(TAU), p.x.hypot(z))
            };
            let mut prev = polar(0);
            for i in 1..=SAMPLES {
                let next = polar(i % SAMPLES);
                let mut delta = next.0 - prev.0;
                if delta < -PI {
                    delta += TAU;
                }
                if delta > 0.0 && delta < 1.0 {
                    let to_bin = Self::PHI as f32 / TAU;
                    let first = (prev.0 * to_bin).ceil() as usize;
                    let last = ((prev.0 + delta) * to_bin).floor() as usize;
                    for bin in first..=last {
                        let f = (bin as f32 / to_bin - prev.0) / delta;
                        cylinder[row * Self::PHI + bin % Self::PHI] =
                            prev.1 + (next.1 - prev.1) * f;
                    }
                }
                prev = next;
            }
        }
        let mut surface = Self {
            cylinder,
            sphere: Vec::new(),
        };

        let mut sphere = Vec::with_capacity(Self::PHI * Self::ELEV);
        for e in 0..Self::ELEV {
            let elev = -PI * 0.5 + PI * e as f32 / (Self::ELEV - 1) as f32;
            for a in 0..Self::PHI {
                let az = a as f32 / Self::PHI as f32 * TAU;
                let dir = Vec3::new(elev.cos() * az.sin(), elev.sin(), elev.cos() * az.cos());
                let (mut lo, mut hi) = (0.0, 0.5);
                for _ in 0..18 {
                    let mid = 0.5 * (lo + hi);
                    if surface.contains(SCALP_CENTER + dir * mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                sphere.push(lo);
            }
        }
        surface.sphere = sphere;
        surface
    }

    /// Bilinear lookup, wrapping in azimuth and clamping in the other axis.
    fn lookup(table: &[f32], rows: usize, phi: f32, row: f32) -> f32 {
        let a = phi.rem_euclid(TAU) / TAU * Self::PHI as f32;
        let r = row.clamp(0.0, (rows - 1) as f32);
        let (a0, r0) = (a as usize % Self::PHI, (r as usize).min(rows - 2));
        let (fa, fr) = (a.fract(), r - r0 as f32);
        let at = |r: usize, a: usize| table[r * Self::PHI + a % Self::PHI];
        let near = at(r0, a0) * (1.0 - fa) + at(r0, a0 + 1) * fa;
        let far = at(r0 + 1, a0) * (1.0 - fa) + at(r0 + 1, a0 + 1) * fa;
        near * (1.0 - fr) + far * fr
    }

    fn cylinder_radius(&self, p: Vec3) -> f32 {
        let row = (p.y - Self::Y_MIN) / (Self::Y_MAX - Self::Y_MIN) * (Self::ROWS - 1) as f32;
        let phi = p.x.atan2(p.z - SCALP_CENTER.z);
        Self::lookup(&self.cylinder, Self::ROWS, phi, row)
    }

    fn contains(&self, p: Vec3) -> bool {
        p.y < Self::Y_MAX && p.x.hypot(p.z - SCALP_CENTER.z) < self.cylinder_radius(p)
    }

    fn sphere_radius(&self, dir: Vec3) -> f32 {
        let elev = dir.y.clamp(-1.0, 1.0).asin();
        let row = (elev / PI + 0.5) * (Self::ELEV - 1) as f32;
        Self::lookup(&self.sphere, Self::ELEV, dir.x.atan2(dir.z), row)
    }

    /// Scalp point hit by a ray leaving the skull center along `dir`.
    pub fn scalp_point(&self, dir: Vec3) -> Vec3 {
        SCALP_CENTER + dir * self.sphere_radius(dir)
    }

    pub fn distance(&self, p: Vec3) -> f32 {
        let blend = smoothstep(0.22, 0.32, p.y);
        let mut d = 0.0;
        if blend > 0.0 {
            let v = p - SCALP_CENTER;
            let len = v.length().max(1e-5);
            d += blend * (len - self.sphere_radius(v / len));
        }
        if blend < 1.0 {
            let r = p.x.hypot(p.z - SCALP_CENTER.z);
            d += (1.0 - blend) * (r - self.cylinder_radius(p));
        }
        d
    }

    pub fn normal(&self, p: Vec3) -> Vec3 {
        const E: f32 = 0.004;
        let axis = |o: Vec3| self.distance(p + o) - self.distance(p - o);
        Vec3::new(axis(Vec3::X * E), axis(Vec3::Y * E), axis(Vec3::Z * E))
            .try_normalize()
            .unwrap_or(Vec3::Y)
    }
}

/// Height of the hairline at azimuth `phi` (0 = forehead, +-PI = nape).
fn hairline_y(phi: f32) -> f32 {
    const CURVE: [(f32, f32); 9] = [
        (0.0, 0.468),
        (0.35, 0.474),
        (0.62, 0.462),
        (0.85, 0.425),
        (1.10, 0.392),
        (1.35, 0.335),
        (1.75, 0.300),
        (2.30, 0.225),
        (PI, 0.185),
    ];
    let a = phi.abs().min(PI);
    let i = CURVE
        .iter()
        .rposition(|c| c.0 <= a)
        .unwrap_or(0)
        .min(CURVE.len() - 2);
    let (a0, y0) = CURVE[i];
    let (a1, y1) = CURVE[i + 1];
    y0 + (y1 - y0) * smoothstep(a0, a1, a)
}

fn azimuth(p: Vec3) -> f32 {
    p.x.atan2(p.z - SCALP_CENTER.z)
}

/// Side part over the character's left eye, dissolving into the crown.
fn part_x(z: f32) -> f32 {
    0.046 * smoothstep(-0.09, -0.01, z) + 0.003 * (z * 90.0).sin()
}

/// Comb direction across the head, from `-1.0` to `1.0`. Splits sharply at the side part and
/// fans out smoothly behind the crown.
fn comb_side(root: Vec3) -> f32 {
    let front = if root.x > part_x(root.z) { 1.0 } else { -1.0 };
    let fan = (root.x / 0.11).clamp(-1.0, 1.0);
    fan + (front - fan) * smoothstep(-0.10, -0.045, root.z)
}

struct Guide {
    root: Vec3,
    side: f32,
    points: [Vec3; POINTS_PER_STRAND],
    clump: f32,
    wave_phase: f32,
}

/// Distributes `count` roots evenly over the hair-bearing scalp, in random order.
fn scatter_roots(surface: &HeadSurface, count: usize, rng: &mut Rng) -> Vec<Vec3> {
    let mut roots = Vec::with_capacity(count);
    // Rejection sampling: about half of the sphere carries hair.
    for _ in 0..count * 20 {
        let y = rng.unit() * 1.75 - 0.75;
        let phi = rng.unit() * TAU;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let p = surface.scalp_point(Vec3::new(r * phi.sin(), y, r * phi.cos()));
        // Density ramps up over a narrow band, avoiding a drawn-on hairline.
        // Hairline and part are where the scalp would show, so they get twice the strands.
        let from_edge = p.y - hairline_y(azimuth(p));
        let from_part = (p.x - part_x(p.z)).abs() + (-0.10 - p.z).max(0.0);
        let exposed = smoothstep(0.050, 0.015, from_edge).max(smoothstep(0.030, 0.008, from_part));
        let density = smoothstep(-0.004, 0.016, from_edge) * (0.45 + 0.55 * exposed);
        if rng.unit() < density {
            roots.push(p);
            if roots.len() == count {
                break;
            }
        }
    }
    roots
}

fn trace_guide(surface: &HeadSurface, root: Vec3, rng: &mut Rng) -> Guide {
    const STEP: f32 = 0.009;
    let side = comb_side(root);
    let back = smoothstep(0.03, -0.07, root.z);
    let frontness = smoothstep(0.02, 0.12, root.z);
    // Roots higher on the head lie over the ones below them.
    let layer = smoothstep(0.20, 0.55, root.y);
    let lift = 0.004 + 0.019 * layer + 0.006 * rng.unit();
    let tip_y = 0.050 + 0.030 * frontness + 0.022 * rng.signed();

    let mut path = vec![root];
    let mut p = root;
    // Leave the scalp at a low angle, already combed away from the part.
    let mut dir = (surface.normal(root) * 0.22 + Vec3::new(side, 0.1, -0.7)).normalize();
    let mut travelled = 0.0;
    while p.y > tip_y && path.len() < 130 {
        let normal = surface.normal(p);
        let top = smoothstep(0.44, 0.545, p.y);
        let across = Vec3::new(side, 0.0, -0.80).lerp(Vec3::new(side * 0.55, 0.0, -1.0), back);
        // Keep the face clear: anything in front of it is swept outward and back.
        let on_face = smoothstep(0.0, 0.05, p.z) * smoothstep(0.172, 0.135, p.x.abs());
        // Nape hair hugs the neck and the crown layer falls outside it; ends turn in slightly.
        let curl = smoothstep(0.26, 0.12, p.y) * 0.55 * (1.0 - layer)
            + smoothstep(0.14, 0.05, p.y) * 0.24;
        let inward = Vec3::new(-p.x, 0.0, SCALP_CENTER.z - p.z).normalize_or_zero();
        let mut want = across * (1.1 * top) - Vec3::Y * (1.0 - 0.72 * top)
            + Vec3::new(side * 1.3, 0.0, -0.5) * on_face
            + inward * curl;

        let target_lift = lift * smoothstep(0.0, 0.075, travelled);
        let d = surface.distance(p);
        if d < target_lift + 0.012 {
            want -= normal * want.dot(normal);
        }
        // Hair has weight: over the skull it settles back onto the layer below.
        let settle = smoothstep(0.30, 0.40, p.y) * ((d - target_lift) / 0.012).clamp(0.0, 1.5);
        want = want.normalize_or_zero() - normal * settle;
        dir = (dir * 0.62 + want.normalize_or_zero() * 0.38).normalize_or_zero();
        p += dir * STEP;
        travelled += STEP;
        let d = surface.distance(p);
        if d < target_lift {
            p += surface.normal(p) * (target_lift - d);
        }
        path.push(p);
    }

    let mut points = [root; POINTS_PER_STRAND];
    for (i, out) in points.iter_mut().enumerate() {
        // Slightly denser near the root, where strands bend the most.
        let t = (i as f32 / (POINTS_PER_STRAND - 1) as f32).powf(1.25) * (path.len() - 1) as f32;
        let k = (t as usize).min(path.len() - 1);
        *out = path[k].lerp(path[(k + 1).min(path.len() - 1)], t - k as f32);
    }
    Guide {
        root,
        side,
        points,
        clump: 0.45 + 0.45 * rng.unit(),
        wave_phase: rng.unit() * TAU,
    }
}

/// Builds the full head of hair. Uses the [`HAIR_BONES`] palette, not the body skeleton.
pub fn build_hair_strands(surface: &HeadSurface) -> HumanMeshData {
    let mut rng = Rng(0x9E37_79B9);
    let guides: Vec<Guide> = scatter_roots(surface, GUIDE_COUNT, &mut rng)
        .into_iter()
        .map(|root| trace_guide(surface, root, &mut rng))
        .collect();

    let mut mesh = HumanMeshData {
        vertices: Vec::with_capacity(STRAND_COUNT * POINTS_PER_STRAND * 2),
        indices: Vec::with_capacity(STRAND_COUNT * (POINTS_PER_STRAND - 1) * 6),
    };

    for root in scatter_roots(surface, STRAND_COUNT, &mut rng) {
        // Jitter the part so strands from both sides interleave across it.
        let side = comb_side(root + Vec3::X * (0.0035 * rng.signed()));
        // Three nearest guides on the same side of the part.
        let mut nearest = [(f32::MAX, 0usize); 3];
        for (i, g) in guides.iter().enumerate() {
            // Never blend guides across the part.
            let penalty = if (g.side - side).abs() < 0.7 {
                0.0
            } else {
                1.0
            };
            let d = g.root.distance_squared(root) + penalty;
            if d < nearest[2].0 {
                nearest[2] = (d, i);
                nearest.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
        let weights = nearest.map(|(d, _)| 1.0 / (d + 1e-5));
        let weight_sum: f32 = weights.iter().sum();
        let lead = &guides[nearest[0].1];

        let flyaway = rng.unit() < 0.035;
        let clump = if flyaway { 0.1 } else { lead.clump };
        let wave = if flyaway { 0.010 } else { 0.0035 };
        let phase = lead.wave_phase + rng.signed() * if flyaway { PI } else { 0.5 };
        let cut = 1.0 - 0.16 * rng.unit().powi(2);
        let puff = rng.unit();
        let scatter = Vec3::new(rng.signed(), rng.signed() * 0.4, rng.signed());
        let width = STRAND_HALF_WIDTH * (0.75 + 0.5 * rng.unit()) * if flyaway { 0.7 } else { 1.0 };
        let seed = rng.unit();
        let layer = smoothstep(0.20, 0.52, root.y);
        // Fine, shorter baby hairs along the hairline.
        let edge = smoothstep(0.0, 0.030, root.y - hairline_y(azimuth(root)));
        let width = width * (0.45 + 0.55 * edge);
        let cut = cut * (1.0 - (1.0 - edge) * 0.75 * rng.unit());

        let mut points = Vec::with_capacity(POINTS_PER_STRAND);
        for i in 0..POINTS_PER_STRAND {
            let t = i as f32 / (POINTS_PER_STRAND - 1) as f32 * cut;
            let at = |g: &Guide| {
                let f = t * (POINTS_PER_STRAND - 1) as f32;
                let k = (f as usize).min(POINTS_PER_STRAND - 2);
                g.points[k].lerp(g.points[k + 1], f - k as f32)
            };
            let mut p = root;
            for (w, (_, gi)) in weights.iter().zip(nearest) {
                p += (at(&guides[gi]) - guides[gi].root) * (w / weight_sum);
            }
            let lead_p = at(lead) + scatter * 0.0045;
            p = p.lerp(lead_p, clump * smoothstep(0.08, 0.9, t));

            let volume = Vec3::new(p.x, (p.y - SCALP_CENTER.y).max(0.0), p.z - SCALP_CENTER.z)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let tangent = volume.cross(Vec3::Y).normalize_or_zero();
            let s = smoothstep(0.10, 0.9, t);
            p += tangent * ((phase + t * 11.0).sin() * wave * s);
            p += volume * ((phase * 1.7 + t * 9.0).cos() * wave * s + puff * 0.007 * s.sqrt());

            // Roots start on the skin; everything else stays above the scalp layer.
            let clearance = if i == 0 {
                0.0004
            } else {
                0.0034 + 0.002 * puff
            };
            let d = surface.distance(p);
            if d < clearance {
                p += surface.normal(p) * (clearance - d);
            }

            let exposure = 0.42 + 0.58 * (0.55 * layer + 0.45 * puff);
            let (joints, weights) = chain_weights(p, t);
            points.push(HairPoint {
                position: p,
                normal: volume,
                half_width: width
                    * (0.55 + 0.45 * smoothstep(0.0, 0.10, t))
                    * (1.0 - 0.60 * smoothstep(0.72, 1.0, t / cut)),
                occlusion: exposure * (0.45 + 0.55 * smoothstep(0.0, 0.16, t)),
                joints,
                weights,
            });
        }
        append_strand(&mut mesh, &points, seed);
    }
    mesh
}

/// Builds eyebrows and eyelashes. The second mesh repeats every vertex at its strand's root, so
/// morph targets evaluated on it move whole strands with the skin they grow from.
pub fn build_facial_hair() -> (HumanMeshData, HumanMeshData) {
    let mut rng = Rng(0x51F1_5EED);
    let mut mesh = HumanMeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let mut roots = Vec::new();

    let mut grow = |root: Vec3, mid: Vec3, tip: Vec3, half_width: f32, seed: f32| {
        const N: usize = 5;
        let points: Vec<HairPoint> = (0..N)
            .map(|i| {
                let t = i as f32 / (N - 1) as f32;
                HairPoint {
                    position: root.lerp(mid, t).lerp(mid.lerp(tip, t), t),
                    normal: Vec3::Z,
                    half_width: half_width * (1.0 - 0.8 * t),
                    occlusion: 0.75,
                    joints: [JOINT_HEAD as u32, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                }
            })
            .collect();
        append_strand(&mut mesh, &points, seed);
        roots.extend(std::iter::repeat_n(root, N * 2));
    };

    for side in [-1.0_f32, 1.0] {
        let mirror = |p: Vec3| Vec3::new(p.x * side, p.y, p.z);

        // Brows: full near the nose, tapering to a thin tail.
        for _ in 0..340 {
            let u = rng.unit();
            let ax = 0.026 + 0.082 * u;
            let thickness = 0.0068 * smoothstep(-0.08, 0.16, u) * (1.0 - 0.72 * u * u);
            let v = rng.signed();
            let y = brow_center_y(ax) + v * thickness;
            let root = face_front_point(ax, y) + Vec3::Z * 0.0002;
            // Inner hairs stand up, outer ones lie along the brow; edges converge.
            let up = 0.95 * (1.0 - smoothstep(0.0, 0.40, u)) - 0.28 * u - 0.30 * v;
            let len = (0.013 + 0.005 * rng.unit()) * (1.0 - 0.25 * u);
            let dir =
                Vec3::new(0.80 + 0.15 * rng.signed(), up + 0.12 * rng.signed(), 0.0).normalize();
            let on_skin = |d: f32, lift: f32| {
                let q = root + dir * d;
                face_front_point(q.x, q.y) + Vec3::Z * lift
            };
            let (mid, tip) = (on_skin(len * 0.5, 0.0022), on_skin(len, 0.0008));
            grow(mirror(root), mirror(mid), mirror(tip), 0.00042, rng.unit());
        }

        // Upper and lower lashes, fanning outward along the lid margin.
        for (count, t, length, lift) in [(85, 1.0, 0.0105, 0.50), (45, 0.0, 0.0045, -0.45)] {
            for i in 0..count {
                let u = (i as f32 + rng.unit()) / count as f32 * 2.0 - 1.0;
                let ex = u * 0.95 * LID_HALF_WIDTH;
                // The lower margin is seen from above, so its lashes grow from the outer edge.
                let root = eyelid_margin(ex, t) - Vec3::new(0.0, 0.0024, 0.0014) * (1.0 - t);
                let len = length
                    * (0.72 + 0.28 * (0.4 - u).cos())
                    * (0.8 + 0.4 * rng.unit())
                    * smoothstep(1.02, 0.80, u.abs()).max(0.35);
                let fan = 0.10 + 0.55 * u + 0.10 * rng.signed();
                let mid = root + Vec3::new(fan * 0.5, lift * 0.05, 0.95).normalize() * len * 0.55;
                let tip = root + Vec3::new(fan, lift, 0.80).normalize() * len;
                grow(mirror(root), mirror(mid), mirror(tip), 0.00040, rng.unit());
            }
        }
    }

    let root_vertices = roots
        .iter()
        .zip(&mesh.vertices)
        .map(|(root, v)| SkinnedVertex {
            position: root.to_array(),
            ..*v
        })
        .collect();
    let roots = HumanMeshData {
        vertices: root_vertices,
        indices: Vec::new(),
    };
    (mesh, roots)
}

/// Dark scalp layer under the strands, so partings show shaded roots rather than bright skin.
/// Skinned to the body skeleton's head joint.
pub fn build_scalp_cap(surface: &HeadSurface) -> HumanMeshData {
    const SEGS: usize = 64;
    const RINGS: usize = 20;
    let mut vertices = Vec::with_capacity((SEGS + 1) * (RINGS + 1));
    let mut indices = Vec::with_capacity(SEGS * RINGS * 6);
    for r in 0..=RINGS {
        let v = r as f32 / RINGS as f32;
        for s in 0..=SEGS {
            let u = s as f32 / SEGS as f32;
            let phi = (u - 0.5) * TAU;
            // Stop short of the hairline so the edge is made of strands only.
            let rim = hairline_y(phi) + 0.013;
            let rim_elev = ((rim - SCALP_CENTER.y) / 0.19).clamp(-0.98, 0.98).asin();
            let elev = PI * 0.5 + (rim_elev - PI * 0.5) * v;
            let dir = Vec3::new(elev.cos() * phi.sin(), elev.sin(), elev.cos() * phi.cos());
            let base = surface.scalp_point(dir);
            let n = surface.normal(base);
            let tangent = n.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
            // Sinks below the skin at the rim, hiding the cut edge.
            let p = base + n * (0.0012 - 0.005 * smoothstep(0.88, 1.0, v));
            vertices.push(SkinnedVertex {
                position: p.to_array(),
                normal: n.to_array(),
                tangent: [tangent.x, tangent.y, tangent.z, 1.0],
                uv: [u, v],
                joints: [JOINT_HEAD as u32, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let stride = SEGS as u32 + 1;
    for r in 0..RINGS as u32 {
        for s in 0..SEGS as u32 {
            let (a, b) = (r * stride + s, (r + 1) * stride + s);
            indices.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
        }
    }
    HumanMeshData { vertices, indices }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_distance_matches_the_sculpt() {
        let surface = HeadSurface::build();
        for (y, theta) in [
            (0.45, 0.3),
            (0.40, 2.6),
            (0.35, -2.9),
            (0.06, 1.0),
            (0.52, 1.5),
        ] {
            let p = eval_bust_point(y, theta, false, false);
            assert!(
                surface.distance(p).abs() < 0.008,
                "y={y} theta={theta}: {}",
                surface.distance(p)
            );
        }
        assert!(surface.distance(SCALP_CENTER) < -0.1);
        assert!(surface.distance(Vec3::new(0.0, 0.7, 0.0)) > 0.1);
    }

    #[test]
    fn strands_are_valid_and_leave_the_face_clear() {
        let surface = HeadSurface::build();
        let mesh = build_hair_strands(&surface);
        assert_eq!(mesh.vertices.len(), STRAND_COUNT * POINTS_PER_STRAND * 2);
        assert_eq!(
            mesh.indices.len(),
            STRAND_COUNT * (POINTS_PER_STRAND - 1) * 6
        );

        let mut over_face = 0;
        for v in &mesh.vertices {
            let p = Vec3::from(v.position);
            assert!(p.is_finite() && Vec3::from(v.normal).is_finite());
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(v.joints.iter().all(|&j| (j as usize) < HAIR_BONES));
            assert!(surface.distance(p) > -0.006, "strand inside head at {p}");
            if p.x.abs() < 0.10 && (0.14..0.42).contains(&p.y) && p.z > 0.05 {
                over_face += 1;
            }
        }
        assert!(
            over_face * 200 < mesh.vertices.len(),
            "{over_face} points cover the face"
        );
    }

    #[test]
    fn chain_palette_fits_the_bone_limit() {
        const { assert!(HAIR_BONES <= ab_engine::render::pbr_human::MAX_BONES) };
        // A strand point sitting on a chain point is driven by that bone alone.
        let (joints, weights) = chain_weights(chain_rest_point(3, 2), 1.0);
        let bone = (1 + 3 * CHAIN_FREE_POINTS + 1) as u32;
        let w: f32 = joints
            .iter()
            .zip(weights)
            .filter(|(j, _)| **j == bone)
            .map(|(_, w)| w)
            .sum();
        assert!(w > 0.99, "{joints:?} {weights:?}");
    }
}
