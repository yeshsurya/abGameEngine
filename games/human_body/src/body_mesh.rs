//! Mannequin mesh grown around a [`Humanoid`] skeleton.
//!
//! Limb thickness follows from the published segment masses: a segment of known mass, length and
//! density has a known average cross-section, and density follows from its fat content. Shapes are blended as a signed distance field and
//! meshed with surface nets, then skinned by distance to nearby bones.

use std::f32::consts::PI;

use ab_engine::animation::{composition::density, finger_joint, Segment};
use ab_engine::prelude::*;
use ab_engine::render::pbr_human::{HumanMeshData, SkinnedVertex};


#[derive(Clone, Copy)]
enum Shape {
    /// Sphere-swept segment with a different radius at each end.
    Cone { a: Vec3, b: Vec3, ra: f32, rb: f32 },
    /// Segment whose radius follows a smooth curve through evenly spaced values.
    Tapered { a: Vec3, b: Vec3, radii: [f32; 5] },
    /// Ellipsoid in the frame of a joint.
    Ellipsoid { to_local: Mat4, radii: Vec3 },
}

struct Part {
    shape: Shape,
    bone: usize,
}

impl Part {
    fn distance(&self, p: Vec3) -> f32 {
        match self.shape {
            Shape::Cone { a, b, ra, rb } => {
                let axis = b - a;
                let t = ((p - a).dot(axis) / axis.length_squared()).clamp(0.0, 1.0);
                (p - a - axis * t).length() - (ra + (rb - ra) * t)
            }
            Shape::Tapered { a, b, radii } => {
                let axis = b - a;
                let t = ((p - a).dot(axis) / axis.length_squared()).clamp(0.0, 1.0);
                let x = t * 4.0;
                let i = (x as usize).min(3);
                let f = x - i as f32;
                let key = |k: isize| radii[k.clamp(0, 4) as usize];
                let i = i as isize;
                let (r0, r1, r2, r3) = (key(i - 1), key(i), key(i + 1), key(i + 2));
                let (m1, m2) = ((r2 - r0) * 0.5, (r3 - r1) * 0.5);
                let (f2, f3) = (f * f, f * f * f);
                let r = (2.0 * f3 - 3.0 * f2 + 1.0) * r1
                    + (f3 - 2.0 * f2 + f) * m1
                    + (3.0 * f2 - 2.0 * f3) * r2
                    + (f3 - f2) * m2;
                (p - a - axis * t).length() - r
            }
            Shape::Ellipsoid { to_local, radii } => {
                let q = to_local.transform_point3(p);
                let k0 = (q / radii).length();
                let k1 = (q / (radii * radii)).length();
                if k1 > 1e-6 {
                    k0 * (k0 - 1.0) / k1
                } else {
                    -radii.min_element()
                }
            }
        }
    }
}

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-5 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Parts that blend freely among themselves, joined to the trunk only around `root`.
struct Limb {
    parts: Vec<Part>,
    blend: f32,
    root: Vec3,
    root_radius: f32,
    /// Sole plane of a foot, as `(point, normal)`; geometry behind it is cut away.
    sole: Option<(Vec3, Vec3)>,
}

impl Limb {
    fn distance(&self, p: Vec3) -> f32 {
        let d = self
            .parts
            .iter()
            .map(|part| part.distance(p))
            .reduce(|a, b| smooth_min(a, b, self.blend))
            .unwrap_or(f32::MAX);
        match self.sole {
            Some((point, normal)) => d.max((point - p).dot(normal)),
            None => d,
        }
    }
}

struct Body {
    trunk: Limb,
    limbs: Vec<Limb>,
}

impl Body {
    fn distance(&self, p: Vec3) -> f32 {
        let trunk = self.trunk.distance(p);
        self.limbs
            .iter()
            .map(|limb| {
                let near = p.distance(limb.root);
                let k = 0.045 * smoothstep(limb.root_radius * 1.9, limb.root_radius * 0.8, near);
                smooth_min(trunk, limb.distance(p), k)
            })
            .fold(trunk, f32::min)
    }

    fn nearest_bone(&self, p: Vec3) -> usize {
        self.limbs
            .iter()
            .chain([&self.trunk])
            .flat_map(|l| &l.parts)
            .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
            .map_or(0, |part| part.bone)
    }
}

/// Pose the mesh is modeled in: limbs held away from the body, so surfaces do not fuse.
pub fn modeling_pose(body: &Humanoid) -> Pose {
    let mut pose = body.rest_pose();
    for side in Side::BOTH {
        let arm = JointAngles::degrees(0.0, 42.0, 0.0);
        body.set_angles(&mut pose, side.bone(HumanBone::LeftUpperArm), arm);
        let leg = JointAngles::degrees(0.0, 15.0, 0.0);
        body.set_angles(&mut pose, side.bone(HumanBone::LeftThigh), leg);
        for finger in 1..5 {
            let spread = [0.0, 7.0, 1.0, -5.0, -11.0][finger];
            // Finger abduction is toward the thumb.
            let angles = JointAngles::degrees(6.0, spread, 0.0);
            body.set_angles(&mut pose, finger_joint(side, finger, 0), angles);
        }
    }
    pose
}

/// Builds the body and hand meshes for `body`, which must be bound to [`modeling_pose`].
pub fn build_body(body: &Humanoid) -> HumanMeshData {
    let pose = modeling_pose(body);
    let world = body.skeleton.compute_world_matrices(&pose);
    let h = body.stature;
    let male = body.profile == BodyProfile::Male;

    let at = |joint: usize, local: Vec3| world[joint].transform_point3(local);
    let start = |joint: usize| world[joint].w_axis.truncate();
    let tip = |joint: usize| body.segments[joint].tip;
    // Mean radius of a round segment, and mean cross-section area of a trunk part.
    let radius = |joint: usize| {
        let s = &body.segments[joint];
        (s.mass / (density(s.fat_fraction) * PI * s.tip.length())).sqrt()
    };
    let cone = |joint: usize, a: Vec3, b: Vec3, ra: f32, rb: f32| Part {
        shape: Shape::Cone {
            a: at(joint, a),
            b: at(joint, b),
            ra,
            rb,
        },
        bone: joint,
    };
    let tapered = |joint: usize, a: Vec3, b: Vec3, scale: f32, profile: [f32; 5]| Part {
        shape: Shape::Tapered {
            a: at(joint, a),
            b: at(joint, b),
            radii: profile.map(|r| r * scale),
        },
        bone: joint,
    };
    let ellipsoid = |joint: usize, center: Vec3, radii: Vec3| Part {
        shape: Shape::Ellipsoid {
            to_local: (world[joint] * Mat4::from_translation(center)).inverse(),
            radii,
        },
        bone: joint,
    };

    // --- Trunk. Ellipse half axes `(across, deep)` from area and a width-to-depth ratio.
    use HumanBone::*;
    let section = |s: Segment, length: f32, ratio: f32| {
        let product = s.mass / (density(s.fat_fraction) * PI * length);
        ((product * ratio).sqrt(), (product / ratio).sqrt())
    };
    let seg = |b: HumanBone| body.segments[b as usize];
    let [hips, spine, chest, upper_chest, neck, head] =
        [Hips, Spine, Chest, UpperChest, Neck, Head].map(|b| b as usize);
    let lower = seg(Hips).tip.y;
    let middle = seg(Spine).tip.y;
    let upper = seg(Chest).tip.y * 2.0;
    let (px, pz) = section(seg(Hips), lower, if male { 1.45 } else { 1.60 });
    // Belly fat rounds the waist and sits in front (shape is an estimate, amount is not).
    let paunch = smoothstep(0.28, 0.52, seg(Spine).fat_fraction);
    let (wx, wz) = section(seg(Spine), middle, 1.40 - 0.38 * paunch);
    let belly = Vec3::Z * 0.030 * h * paunch;
    let (cx, cz) = section(seg(Chest), upper * 0.5, if male { 1.65 } else { 1.50 });
    let waist = if male { 0.94 } else { 0.84 };
    let waist = waist + (1.02 - waist) * paunch;

    let mut trunk = vec![
        ellipsoid(hips, Vec3::new(0.0, lower * 0.12, -0.006 * h), Vec3::new(px * 1.12, lower * 0.72, pz * 1.02)),
        ellipsoid(spine, belly + Vec3::new(0.0, -lower * 0.05, 0.004 * h), Vec3::new(wx * 0.98, middle * 0.62, wz)),
        ellipsoid(spine, belly * 0.7 + Vec3::new(0.0, middle * 0.42, 0.006 * h), Vec3::new(wx * waist, middle * 0.70, wz * 0.92)),
        ellipsoid(chest, Vec3::new(0.0, upper * 0.10, 0.008 * h), Vec3::new(cx * 1.02, upper * 0.72, cz * 1.10)),
        ellipsoid(upper_chest, Vec3::new(0.0, upper * 0.02, 0.006 * h), Vec3::new(cx * 1.10, upper * 0.42, cz * 0.95)),
        // Neck: girth from the face proportions, 329 mm at 1735 mm of stature.
        cone(neck, Vec3::new(0.0, -0.012 * h, 0.004 * h), tip(neck) + Vec3::Y * 0.01 * h, 0.034 * h, 0.030 * h),
    ];
    for s in [-1.0, 1.0] {
        // Trapezius, chest, buttocks.
        trunk.push(cone(
            upper_chest,
            Vec3::new(0.0, upper * 0.62, -0.008 * h),
            Vec3::new(s * 0.088 * h, upper * 0.14, -0.006 * h),
            0.024 * h,
            0.026 * h,
        ));
        let bust = if male {
            (Vec3::new(s * 0.046 * h, upper * 0.24, cz * 0.62), Vec3::new(0.050, 0.030, 0.024) * h)
        } else {
            (Vec3::new(s * 0.043 * h, upper * 0.12, cz * 0.80), Vec3::new(0.036, 0.034, 0.032) * h)
        };
        trunk.push(ellipsoid(chest, bust.0, bust.1));
        trunk.push(ellipsoid(
            hips,
            Vec3::new(s * px * 0.46, -lower * 0.16, -pz * 0.62),
            Vec3::new(px * 0.56, lower * 0.44, pz * 0.62),
        ));
    }
    // Head: breadth 0.096 and length 0.110 of stature (measured female head breadth and length).
    let crown = tip(head).y;
    let skull = Vec3::new(0.047 * h, crown * 0.58, 0.055 * h);
    trunk.push(ellipsoid(head, Vec3::new(0.0, crown - skull.y, 0.002 * h), skull));
    trunk.push(ellipsoid(
        head,
        Vec3::new(0.0, -crown * 0.10, 0.020 * h),
        Vec3::new(0.033 * h, crown * 0.36, 0.034 * h),
    ));

    // --- Limbs.
    let mut limbs = Vec::new();
    for side in Side::BOTH {
        let s = side.sign();
        let bone = |b| side.bone(b);

        let (upper_arm, forearm) = (bone(LeftUpperArm), bone(LeftForearm));
        let (ru, rf) = (radius(upper_arm), radius(forearm));
        let (tu, tf) = (tip(upper_arm), tip(forearm));
        let deltoid = Vec3::new(s * 0.004, 0.0, 0.0) * h;
        limbs.push(Limb {
            parts: vec![
                tapered(upper_arm, deltoid, tu, ru, [1.20, 1.12, 1.04, 0.94, 0.84]),
                tapered(forearm, Vec3::ZERO, tf, rf, [1.10, 1.24, 1.08, 0.84, 0.72]),
            ],
            blend: 0.008,
            root: start(upper_arm),
            root_radius: 0.055 * h,
            sole: None,
        });

        let (thigh, shin) = (bone(LeftThigh), bone(LeftShin));
        let (foot, toes) = (bone(LeftFoot), bone(LeftToes));
        let (rt, rs) = (radius(thigh), radius(shin));
        let (tt, ts) = (tip(thigh), tip(shin));
        let ankle = -body.sole[0][0].y;
        let ball = body.sole[0][1];
        let heel = body.sole[0][0];
        let toe = body.sole[0][2];
        limbs.push(Limb {
            parts: vec![
                tapered(thigh, tt * 0.03, tt, rt, [1.10, 1.12, 1.00, 0.80, 0.64]),
                tapered(shin, Vec3::ZERO, ts, rs, [1.18, 1.12, 1.02, 0.76, 0.66]),
                // Calf muscle.
                tapered(
                    shin,
                    ts * 0.06 - Vec3::Z * 0.006 * h,
                    ts * 0.58 - Vec3::Z * 0.007 * h,
                    rs,
                    [0.84, 1.04, 1.12, 0.98, 0.70],
                ),
                cone(foot, heel + Vec3::new(0.0, 0.017 * h, 0.016 * h), Vec3::new(0.0, 0.0, 0.004 * h), 0.019 * h, 0.020 * h),
                cone(foot, Vec3::new(0.0, -ankle * 0.20, 0.010 * h), ball + Vec3::Y * 0.012 * h, 0.020 * h, 0.017 * h),
                cone(foot, heel + Vec3::new(0.0, 0.012 * h, 0.030 * h), ball + Vec3::new(s * 0.008 * h, 0.010 * h, 0.0), 0.016 * h, 0.018 * h),
                cone(toes, Vec3::ZERO, toe + Vec3::new(-s * 0.004 * h, 0.008 * h, -0.010 * h), 0.018 * h, 0.011 * h),
                cone(toes, Vec3::X * s * 0.012 * h, toe + Vec3::new(s * 0.014 * h, 0.007 * h, -0.020 * h), 0.014 * h, 0.009 * h),
            ],
            blend: 0.012,
            root: start(thigh),
            root_radius: 0.075 * h,
            sole: Some((at(foot, heel), world[foot].transform_vector3(Vec3::Y))),
        });
    }
    let shape = Body {
        trunk: Limb {
            parts: trunk,
            blend: 0.045,
            root: Vec3::ZERO,
            root_radius: 1.0,
            sole: None,
        },
        limbs,
    };

    let mut mesh = HumanMeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let skin = Skinner::new(body, &world);
    let reach = start(Side::Left.bone(LeftHand)).x + 0.04 * h;
    surface_nets(
        Vec3::new(-reach, -0.02, -0.13 * h),
        Vec3::new(reach, h + 0.02, 0.18 * h),
        0.0062 * h,
        |p| shape.distance(p),
        |p, n| skin.vertex(p, n, shape.nearest_bone(p)),
        &mut mesh,
    );

    // --- Hands get their own finer grid and tuck into the wrist.
    for side in Side::BOTH {
        let hand = side.bone(LeftHand);
        let forearm = side.bone(LeftForearm);
        let wrist = radius(forearm) * 0.72;
        let mut parts = vec![cone(forearm, tip(forearm) * 0.93, tip(forearm), wrist * 0.95, wrist * 0.92)];
        let thumb = finger_joint(side, 0, 0);
        for finger in 1..5 {
            let knuckle = finger_joint(side, finger, 0);
            let local = world[hand].inverse().transform_point3(start(knuckle));
            let r = [0.0, 0.0072, 0.0074, 0.0070, 0.0062][finger] * h;
            let wrist_side = Vec3::new(0.0, -0.004 * h, local.z * 0.55);
            parts.push(cone(hand, wrist_side, local, r * 1.35, r * 1.15));
        }
        parts.push(cone(hand, Vec3::new(0.0, -0.010 * h, 0.004 * h), world[hand].inverse().transform_point3(start(finger_joint(side, 0, 1))), 0.0095 * h, 0.0085 * h));
        for finger in 0..5 {
            let base = [0.0074, 0.0052, 0.0054, 0.0051, 0.0045][finger] * h;
            for k in 0..3 {
                let j = finger_joint(side, finger, k);
                if j == thumb {
                    continue;
                }
                let taper = [1.0, 0.92, 0.84, 0.74];
                // The last bone's table length includes the fingertip pad.
                let end = if k == 2 { tip(j) * (1.0 - base * 0.74 / tip(j).length()) } else { tip(j) };
                parts.push(cone(j, Vec3::ZERO, end, base * taper[k], base * taper[k + 1]));
            }
        }
        let limb = Limb {
            parts,
            blend: 0.0032 * h,
            root: start(hand),
            root_radius: 1.0,
            sole: None,
        };
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for part in &limb.parts {
            if let Shape::Cone { a, b, .. } = part.shape {
                min = min.min(a).min(b);
                max = max.max(a).max(b);
            }
        }
        let pad = Vec3::splat(0.018 * h);
        surface_nets(
            min - pad,
            max + pad,
            0.0017 * h,
            |p| limb.distance(p),
            |p, n| {
                let nearest = limb
                    .parts
                    .iter()
                    .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
                    .map_or(hand, |part| part.bone);
                skin.vertex(p, n, nearest)
            },
            &mut mesh,
        );
    }
    mesh
}

/// Computes skin weights from distances to the bones around a vertex.
struct Skinner {
    /// World-space start and end of every bone in the modeling pose.
    bones: Vec<(Vec3, Vec3)>,
    /// Joints within two steps of each joint in the hierarchy, never on the opposite side.
    near: Vec<Vec<usize>>,
    /// `+1` / `-1` for joints of the left / right leg, otherwise 0.
    legs: Vec<f32>,
}

impl Skinner {
    fn new(body: &Humanoid, world: &[Mat4]) -> Self {
        let joints = &body.skeleton.joints;
        let bones = world
            .iter()
            .zip(&body.segments)
            .map(|(m, s)| (m.w_axis.truncate(), m.transform_point3(s.tip)))
            .collect();
        let touches = |a: usize, b: usize| joints[a].parent == Some(b) || joints[b].parent == Some(a);
        let opposite = |a: usize, b: usize| {
            let side = |j: usize| (joints[j].name.starts_with("left"), joints[j].name.starts_with("right"));
            let (a, b) = (side(a), side(b));
            (a.0 && b.1) || (a.1 && b.0)
        };
        let n = joints.len();
        let near = (0..n)
            .map(|a| {
                (0..n)
                    .filter(|&b| {
                        !opposite(a, b)
                            && (a == b
                                || touches(a, b)
                                || (0..n).any(|m| touches(a, m) && touches(m, b)))
                    })
                    .collect()
            })
            .collect();
        let mut legs = vec![0.0; n];
        for side in Side::BOTH {
            for bone in [
                HumanBone::LeftThigh,
                HumanBone::LeftShin,
                HumanBone::LeftFoot,
                HumanBone::LeftToes,
            ] {
                legs[side.bone(bone)] = side.sign();
            }
        }
        Self { bones, near, legs }
    }

    fn vertex(&self, p: Vec3, n: Vec3, primary: usize) -> SkinnedVertex {
        let mut best: Vec<(f32, usize)> = self.near[primary]
            .iter()
            .map(|&j| {
                let (a, b) = self.bones[j];
                let axis = b - a;
                let t = ((p - a).dot(axis) / axis.length_squared().max(1e-8)).clamp(0.0, 1.0);
                let d = p.distance(a + axis * t).max(1e-4);
                // Between the legs, skin belongs to the pelvis rather than to either thigh.
                let clear = match self.legs[j] {
                    0.0 => 1.0,
                    side => smoothstep(0.0, 0.035, p.x * side),
                };
                (d.powi(-5) * clear, j)
            })
            .collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        best.truncate(4);
        let sum: f32 = best.iter().map(|w| w.0).sum();
        let (mut joints, mut weights) = ([0; 4], [0.0; 4]);
        for (k, (w, j)) in best.into_iter().enumerate() {
            joints[k] = j as u32;
            weights[k] = w / sum;
        }
        let tangent = n.any_orthonormal_vector();
        SkinnedVertex {
            position: p.to_array(),
            normal: n.to_array(),
            tangent: [tangent.x, tangent.y, tangent.z, 1.0],
            uv: [p.x + p.z, p.y],
            joints,
            weights,
        }
    }
}

/// Meshes the zero level of `field` inside a box: one vertex per crossed cell, one quad per
/// crossed grid edge.
fn surface_nets(
    min: Vec3,
    max: Vec3,
    cell: f32,
    field: impl Fn(Vec3) -> f32,
    vertex: impl Fn(Vec3, Vec3) -> SkinnedVertex,
    mesh: &mut HumanMeshData,
) {
    let size = ((max - min) / cell).ceil();
    let (nx, ny, nz) = (size.x as usize + 1, size.y as usize + 1, size.z as usize + 1);
    let index = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let point = |x: usize, y: usize, z: usize| min + Vec3::new(x as f32, y as f32, z as f32) * cell;

    let mut values = vec![0.0; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            // The field changes no faster than distance, so far samples can skip ahead.
            let mut x = 0;
            while x < nx {
                let d = field(point(x, y, z));
                let steps = ((d.abs() / cell * 0.6) as usize).max(1).min(nx - x);
                for v in &mut values[index(x, y, z)..index(x, y, z) + steps] {
                    *v = d;
                }
                x += steps;
            }
        }
    }

    const NONE: u32 = u32::MAX;
    let mut cells = vec![NONE; nx * ny * nz];
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let corner = |c: usize| (c & 1, c >> 1 & 1, c >> 2 & 1);
                let value = |c: usize| {
                    let (i, j, k) = corner(c);
                    values[index(x + i, y + j, z + k)]
                };
                let inside = (0..8).filter(|&c| value(c) < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for a in 0..8 {
                    for bit in [1, 2, 4] {
                        let b = a | bit;
                        if a == b || (value(a) < 0.0) == (value(b) < 0.0) {
                            continue;
                        }
                        let t = value(a) / (value(a) - value(b));
                        let at = |c: usize| {
                            let (i, j, k) = corner(c);
                            Vec3::new(i as f32, j as f32, k as f32)
                        };
                        sum += at(a).lerp(at(b), t);
                        count += 1.0;
                    }
                }
                let mut p = point(x, y, z) + sum / count * cell;
                let e = cell * 0.5;
                let slope = |axis: Vec3| field(p + axis * e) - field(p - axis * e);
                let n = Vec3::new(slope(Vec3::X), slope(Vec3::Y), slope(Vec3::Z))
                    .try_normalize()
                    .unwrap_or(Vec3::Y);
                // One step onto the true surface removes grid stair-stepping.
                p -= n * field(p).clamp(-e, e);
                cells[index(x, y, z)] = mesh.vertices.len() as u32;
                mesh.vertices.push(vertex(p, n));
            }
        }
    }

    let stride = [1, nx, nx * ny];
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let i = index(x, y, z);
                for axis in 0..3 {
                    let (a, b) = (values[i] < 0.0, values[i + stride[axis]] < 0.0);
                    if a == b {
                        continue;
                    }
                    let (u, v) = (stride[(axis + 1) % 3], stride[(axis + 2) % 3]);
                    let quad = [i - u - v, i - v, i, i - u].map(|c| cells[c]);
                    if quad.contains(&NONE) {
                        continue;
                    }
                    let [q0, q1, q2, q3] = quad;
                    if a {
                        mesh.indices.extend([q0, q1, q2, q0, q2, q3]);
                    } else {
                        mesh.indices.extend([q0, q2, q1, q0, q3, q2]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mannequins_have_human_volume_and_clean_skinning() {
        for (profile, stature, mass) in [(BodyProfile::Female, 1.65, 62.0), (BodyProfile::Male, 1.78, 78.0)] {
            let body = Humanoid::new(profile, stature, mass);
            let mesh = build_body(&body);
            assert!(mesh.vertices.len() > 10_000);
            let (mut volume, mut top) = (0.0, 0.0_f32);
            for t in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(mesh.vertices[i as usize].position));
                volume += a.dot(b.cross(c)) / 6.0;
                top = top.max(a.y);
            }
            // Outward winding gives positive volume; mass and density say what it should be.
            let expected: f32 = body.segments.iter().map(|s| s.mass / density(s.fat_fraction)).sum();
            let ratio = volume / expected;
            assert!((0.88..1.12).contains(&ratio), "{profile:?} volume ratio {ratio}");
            assert!((top - stature).abs() < 0.02, "top {top}");
            for v in &mesh.vertices {
                assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                let names = v.joints.iter().zip(v.weights).filter(|(_, w)| *w > 0.0);
                let names: Vec<_> = names.map(|(j, _)| &body.skeleton.joints[*j as usize].name).collect();
                let mixed = names.iter().any(|n| n.starts_with("left")) && names.iter().any(|n| n.starts_with("right"));
                assert!(!mixed || v.position[0].abs() < 0.35 * stature * 0.5, "{names:?}");
            }
        }
    }
}
