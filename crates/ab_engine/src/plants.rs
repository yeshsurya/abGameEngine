//! Meshes for the plants of [`ab_plants`]: trees that sway, and grass by the hundred thousand blades.

use ab_math::{Mat4, Quat, Vec3, Vec4};
use ab_plants::life::{Bloom, Flowers};
use ab_plants::{Broken, Meadow, Species, Sward, Sway, Tree, TreeSeason};
use ab_render::pbr_human::{HumanDrawCall, HumanMaterial, HumanMeshData, SkinnedVertex};

/// Colors of a kind of tree.
#[derive(Clone, Copy, Debug)]
pub struct TreeLook {
    pub bark: [f32; 3],
    /// Dark marks across the bark, 0..1.
    pub marks: f32,
    /// Share of red, green and blue light that a leaf throws back.
    pub leaf: [f32; 3],
    pub autumn: [f32; 3],
}

impl TreeLook {
    /// Green leaves throw back about a tenth of green light and half of that of red and blue, and
    /// let about as much through.
    pub fn of(species: &Species) -> Self {
        if species.conifer {
            Self { bark: [0.13, 0.085, 0.06], marks: 0.0, leaf: [0.028, 0.070, 0.030], autumn: [0.028, 0.070, 0.030] }
        } else if *species == Species::BIRCH {
            Self { bark: [0.62, 0.60, 0.55], marks: 1.0, leaf: [0.075, 0.150, 0.025], autumn: [0.52, 0.33, 0.02] }
        } else if *species == Species::APPLE {
            Self { bark: [0.20, 0.165, 0.13], marks: 0.0, leaf: [0.060, 0.130, 0.026], autumn: [0.42, 0.27, 0.03] }
        } else {
            Self { bark: [0.16, 0.125, 0.09], marks: 0.0, leaf: [0.050, 0.115, 0.022], autumn: [0.36, 0.13, 0.025] }
        }
    }
}

/// Repeatable numbers from 0 to 1.
fn random(i: u32, salt: u32) -> f32 {
    let mut h = i.wrapping_mul(374_761_393) ^ salt.wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
}

/// Wood of a tree, skinned to the limbs of its [`Sway`].
pub fn bark_mesh(tree: &Tree, sway: &Sway) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let n = tree.joints.len();
    // Limb that goes on where this one ends.
    let mut next: Vec<usize> = sway.limb_of.clone();
    let mut along = vec![0.0_f32; n];
    for i in 1..n {
        let j = &tree.joints[i];
        let p = j.parent as usize;
        if j.leads {
            next[p] = sway.limb_of[i];
        }
        along[i] = along[p] + tree.start(i).distance(j.end);
    }
    for i in 0..n {
        let j = &tree.joints[i];
        let own = sway.limb_of[i];
        let (start, end) = (tree.start(i), j.end);
        let below = (i > 0).then(|| &tree.joints[j.parent as usize]);
        let (r0, way0) = match below {
            Some(p) if j.leads => (p.radius, (p.way + j.way).normalize_or(j.way)),
            Some(p) => (j.radius.min(p.radius) * 1.15, j.way),
            // Roots widen the foot of the stem.
            None => (j.radius * 1.45, j.way),
        };
        let sides = if j.radius > 0.05 { 12 } else if j.radius > 0.015 { 7 } else { 3 };
        let below_limb = below.map_or(own, |_| sway.limb_of[j.parent as usize]);
        let at_start = if j.leads { [below_limb, own] } else { [own, own] };
        let base = mesh.vertices.len() as u32;
        // The same axis for all rings keeps them from twisting.
        let axis = Vec3::X;
        for (center, way, r, limbs, far) in [
            (start, way0, r0, at_start, along[i] - start.distance(end)),
            (end, j.way, j.radius, [own, next[i]], along[i]),
        ] {
            let a = (axis - way * axis.dot(way)).normalize_or(Vec3::Z);
            let b = way.cross(a);
            for s in 0..=sides {
                let turn = s as f32 / sides as f32 * std::f32::consts::TAU;
                let out = a * turn.cos() + b * turn.sin();
                mesh.vertices.push(SkinnedVertex {
                    position: (center + out * r).to_array(),
                    normal: out.to_array(),
                    tangent: [way.x, way.y, way.z, 1.0],
                    uv: [turn / std::f32::consts::TAU * (r * std::f32::consts::TAU).max(0.05), far],
                    joints: [limbs[0] as u32, limbs[1] as u32, 0, 0],
                    weights: [0.5, 0.5, 0.0, 0.0],
                });
            }
        }
        for s in 0..sides {
            let (p, q) = (base + s, base + s + sides + 1);
            mesh.indices.extend([p, p + 1, q, q, p + 1, q + 1]);
        }
    }
    mesh
}

/// One thin leaf from `foot` along `long`, `wide` across, facing `up`.
#[allow(clippy::too_many_arguments)]
fn push_leaf(mesh: &mut HumanMeshData, foot: Vec3, long: Vec3, wide: Vec3, up: Vec3, open: f32, limb: usize, id: u32) {
    let base = mesh.vertices.len() as u32;
    let order = random(id, 31);
    let look = random(id, 32);
    // Folded a little along the middle.
    for (along, across, lift) in [(0.0, 0.0, 0.0), (0.45, 1.0, 0.16), (1.0, 0.0, -0.05), (0.45, -1.0, 0.16)] {
        let arm = long * along + wide * across + up * (lift * wide.length());
        let normal = (up - wide.normalize_or_zero() * across * 0.3).normalize_or(Vec3::Y);
        mesh.vertices.push(SkinnedVertex {
            position: (foot + arm).to_array(),
            normal: normal.to_array(),
            tangent: [-arm.x, -arm.y, -arm.z, order],
            uv: [open, look],
            joints: [limb as u32, limb as u32, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
}

/// Leaves or needles of a tree. At most about `most` are drawn; each then stands for several, and
/// is larger so that the area stays the same.
pub fn leaf_mesh(tree: &Tree, sway: &Sway, most: usize) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    // Broad leaves also stand on short side shoots of wood a few years old, too small to be grown one by
    // one; the leaf area is shared out over both.
    let bears = |i: usize| {
        let j = &tree.joints[i];
        tree.has_leaves(i) || (!tree.species.conifer && tree.age.saturating_sub(j.born) < 4 && j.radius < 3.0 * tree.species.twig)
    };
    let real = (0..tree.joints.len()).filter(|i| tree.has_leaves(*i)).count();
    let leafy: Vec<usize> = (0..tree.joints.len()).filter(|i| bears(*i)).collect();
    if leafy.is_empty() {
        return HumanMeshData { vertices: vec![bytemuck_zero(); 3], indices: vec![0, 1, 2] };
    }
    let center = leafy.iter().map(|i| tree.joints[*i].end).sum::<Vec3>() / leafy.len() as f32;
    let conifer = tree.species.conifer;
    let each = (most / leafy.len()).clamp(2, if conifer { 9 } else { 12 });
    // A kite covers half of its box.
    let area = tree.species.leaf_area * real as f32 / leafy.len() as f32 / each as f32;
    let (length, half) = if conifer {
        let l = (area * 0.5 / 0.10).sqrt().min(0.17);
        (l, l * 0.10)
    } else {
        let l = (area / 0.62).sqrt().min(0.30);
        (l, l * 0.31)
    };
    let mut id = 0;
    for i in leafy {
        let j = &tree.joints[i];
        let (start, end) = (tree.start(i), j.end);
        let side = j.way.any_orthonormal_vector();
        let open = j.light.clamp(0.12, 1.0);
        for k in 0..each {
            id += 1;
            let r = |salt| random(id, salt) - 0.5;
            let t = (k as f32 + 0.5 + 0.6 * r(1)) / each as f32;
            let foot = start.lerp(end, t);
            let turn = id as f32 * 2.399_963;
            let out = Quat::from_axis_angle(j.way, turn) * side;
            let long = if conifer {
                // Needles point forward all around the twig, more to the sides than below.
                (j.way * 0.75 + out + Vec3::Y * 0.1).normalize_or(Vec3::Y)
            } else {
                (j.way * 0.35 + out + Vec3::NEG_Y * (0.25 + 0.3 * r(2)) + Vec3::new(r(3), r(4), r(5)) * 0.5).normalize_or(Vec3::Y)
            };
            // Leaves turn their upper side to the light, more or less.
            let up = (Vec3::Y * 0.8 + (foot - center).normalize_or_zero() * 0.7 + Vec3::new(r(6), r(7), r(8)) * 1.1).normalize_or(Vec3::Y);
            let wide = long.cross(up).normalize_or(Vec3::X);
            let up = wide.cross(long);
            let size = 0.8 + 0.4 * random(id, 9);
            push_leaf(&mut mesh, foot, long * length * size, wide * half * size, up, open, sway.limb_of[i], id);
        }
    }
    mesh
}

fn bytemuck_zero() -> SkinnedVertex {
    SkinnedVertex { position: [0.0; 3], normal: [0.0, 1.0, 0.0], tangent: [0.0; 4], uv: [0.0; 2], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] }
}

/// Leaves that lie or fly loose: place, turn and size of each.
pub fn loose_leaves_mesh(leaves: &[(Vec3, Quat, f32)]) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(leaves.len() * 4 + 3), indices: Vec::with_capacity(leaves.len() * 6 + 3) };
    for (i, (at, turn, size)) in leaves.iter().enumerate() {
        let [long, up, wide] = [Vec3::X, Vec3::Y, Vec3::Z].map(|v| *turn * v);
        push_leaf(&mut mesh, *at - long * *size * 0.5, long * *size, wide * *size * 0.32, up, 1.0, 0, i as u32);
    }
    if mesh.indices.is_empty() {
        mesh.vertices.extend([bytemuck_zero(); 3]);
        mesh.indices.extend([0, 1, 2]);
    }
    mesh
}

/// Flowers of a tree in full bloom; at most about `most` petals, strings or cones.
pub fn flower_mesh(tree: &Tree, sway: &Sway, bloom: Bloom, most: usize) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    // Flowers stand on wood of the year before or older, cones on the ends of the upper branches.
    let high = tree.root().y + 0.55 * tree.height();
    let sites: Vec<usize> = (0..tree.joints.len())
        .filter(|i| {
            let j = &tree.joints[*i];
            match bloom {
                Bloom::Petals => j.born < tree.age && j.radius < 3.5 * tree.species.twig,
                Bloom::Catkins => tree.has_leaves(*i),
                Bloom::Cones => tree.has_leaves(*i) && j.end.y > high && j.order > 0 && j.radius < 1.2 * tree.species.twig,
            }
        })
        .collect();
    // A cluster of apple flowers has five or six, each with five petals.
    let each = match bloom {
        Bloom::Petals => 25,
        Bloom::Catkins => 6,
        Bloom::Cones => 3,
    };
    let clusters = match bloom {
        Bloom::Petals => 2,
        _ => 1,
    };
    let wanted = sites.len() * each * clusters;
    let mut id = 0;
    for (n, i) in sites.into_iter().enumerate() {
        let j = &tree.joints[i];
        for c in 0..clusters {
            let r = |salt| random((n * clusters + c) as u32, salt) - 0.5;
            if (r(70) + 0.5) * wanted as f32 > most as f32 {
                continue;
            }
            let at = tree.start(i).lerp(j.end, 0.75 - 0.5 * c as f32 + 0.3 * r(71));
            let limb = sway.limb_of[i];
            let light = j.light.clamp(0.3, 1.0);
            match bloom {
                Bloom::Petals => {
                    let side = Quat::from_axis_angle(j.way, (n + c) as f32 * 2.399_963) * j.way.any_orthonormal_vector();
                    let spur = (side + Vec3::Y * 0.7).normalize_or(Vec3::Y);
                    let heart = at + spur * 0.035;
                    for f in 0..5 {
                        // One in the middle and the others around it.
                        let turn = f as f32 * std::f32::consts::FRAC_PI_2 + r(72) * 6.0;
                        let (a, b) = spur.any_orthonormal_pair();
                        let lean = if f == 0 { Vec3::ZERO } else { a * turn.cos() + b * turn.sin() };
                        let face = (spur + lean * 0.75 + Vec3::new(r(73 + f), r(80 + f), r(90 + f)) * 0.3).normalize_or(Vec3::Y);
                        let middle = heart + lean * 0.030 + face * 0.012;
                        let (u, v) = face.any_orthonormal_pair();
                        for p in 0..5 {
                            id += 1;
                            let turn = p as f32 * std::f32::consts::TAU / 5.0 + r(100 + f) * 3.0;
                            let out = u * turn.cos() + v * turn.sin();
                            let long = (out + face * 0.35).normalize() * 0.021;
                            let wide = face.cross(out).normalize_or(Vec3::X) * 0.0098;
                            push_leaf(&mut mesh, middle + out * 0.002, long, wide, face, light, limb, id);
                        }
                    }
                }
                Bloom::Catkins => {
                    for k in 0..3 {
                        let hang = (Vec3::NEG_Y + Vec3::new(r(60 + k), 0.0, r(64 + k)) * 0.35).normalize();
                        let long = hang * (0.055 + 0.03 * r(67 + k));
                        let foot = at + Vec3::new(r(50 + k), 0.0, r(54 + k)) * 0.03;
                        for wide in [Vec3::X, Vec3::Z] {
                            id += 1;
                            push_leaf(&mut mesh, foot, long, wide * 0.0042, wide.cross(hang), light, limb, id);
                        }
                    }
                }
                Bloom::Cones => {
                    for k in 0..3 {
                        id += 1;
                        let turn = k as f32 * std::f32::consts::FRAC_PI_3;
                        let wide = Vec3::new(turn.cos(), 0.0, turn.sin());
                        push_leaf(&mut mesh, j.end, Vec3::Y * 0.045, wide * 0.010, wide.cross(Vec3::Y), light, limb, id);
                    }
                }
            }
        }
    }
    if mesh.indices.is_empty() {
        return HumanMeshData { vertices: vec![bytemuck_zero(); 3], indices: vec![0, 1, 2] };
    }
    mesh
}

/// Color of petals, strings or cones that are `opened` 0..1 and `frozen` 0..1.
pub fn flower_color(bloom: Bloom, opened: f32, frozen: f32) -> [f32; 3] {
    let (bud, open) = match bloom {
        // Apple buds are pink and open to white.
        Bloom::Petals => (Vec3::new(0.62, 0.17, 0.24), Vec3::new(0.80, 0.70, 0.71)),
        Bloom::Catkins => (Vec3::new(0.16, 0.17, 0.05), Vec3::new(0.38, 0.33, 0.07)),
        Bloom::Cones => (Vec3::new(0.30, 0.03, 0.05), Vec3::new(0.40, 0.05, 0.07)),
    };
    bud.lerp(open, opened.clamp(0.0, 1.0)).lerp(Vec3::new(0.16, 0.09, 0.04), 0.8 * frozen).to_array()
}

/// Draws the flowers of a tree, registered as `mesh` from a [`flower_mesh`], where the tree stands. Nothing if
/// it has none now.
pub fn flower_draw(mesh: usize, bloom: Bloom, flowers: &Flowers, sway: &Sway, model: Mat4, flutter: f32, time: f32) -> Option<HumanDrawCall> {
    if flowers.open() < 0.005 {
        return None;
    }
    let bones = sway.pose().into_iter().enumerate().map(|(i, m)| if sway.is_gone(i) { Mat4::ZERO } else { m }).collect();
    let color = flower_color(bloom, flowers.opened * 1.4 - 0.2, flowers.frozen);
    // Buds swell to flowers; petals fall one by one.
    let state = [0.35 + 0.65 * flowers.opened, flowers.set * (1.0 - flowers.faded), 0.0];
    Some(HumanDrawCall { mesh_id: mesh, model, material: HumanMaterial::leaves(color, color, state, flutter, time), bone_matrices: bones })
}

/// A tree ready to draw: two registered meshes and its motion.
#[derive(Clone, Copy, Debug)]
pub struct TreeMeshes {
    pub bark: usize,
    pub leaves: usize,
    pub look: TreeLook,
}

impl TreeMeshes {
    /// Draws the tree where it stands. `flutter` is how strongly leaves shake, 0..1.
    pub fn draws(&self, sway: &Sway, model: Mat4, season: &TreeSeason, evergreen: bool, flutter: f32, time: f32) -> Vec<HumanDrawCall> {
        // Broken limbs shrink to nothing.
        let bones: Vec<Mat4> = sway.pose().into_iter().enumerate().map(|(i, m)| if sway.is_gone(i) { Mat4::ZERO } else { m }).collect();
        self.with_bones(bones, model, season, evergreen, flutter, time)
    }

    /// Draws a tree that burns, has burned or carries snow:
    /// `black` how charred the bark is and `white` how much snow lies on all, 0..1 each.
    #[allow(clippy::too_many_arguments)]
    pub fn draws_worn(&self, sway: &Sway, model: Mat4, season: &TreeSeason, evergreen: bool, flutter: f32, time: f32, black: f32, white: f32) -> Vec<HumanDrawCall> {
        let mut out = self.draws(sway, model, season, evergreen, flutter, time);
        let mix = |c: [f32; 3], to: f32, k: f32| c.map(|v| v + (to - v) * k);
        for (i, d) in out.iter_mut().enumerate() {
            let c = d.material.base_color;
            let c = mix(mix([c[0], c[1], c[2]], 0.02, if i == 0 { black } else { 0.0 }), 0.80, white * if i == 0 { 0.45 } else { 0.85 });
            d.material.base_color = [c[0], c[1], c[2], 1.0];
            if i == 0 && black > 0.5 {
                d.material.sss_strength = 0.0;
            }
            if i == 1 {
                d.material.sss_color = mix(d.material.sss_color, 0.80, white * 0.85);
                // Leaves are gone limb by limb.
                for (b, m) in d.bone_matrices.iter_mut().enumerate() {
                    if sway.leaves_left(b) < 0.15 + 0.6 * random(b as u32, 77) {
                        *m = Mat4::ZERO;
                    }
                }
            }
        }
        out
    }

    /// Draws a limb that broke off. `moved` takes it from where it broke to where it is now.
    pub fn draw_broken(&self, broken: &Broken, pose: &[Mat4], moved: Mat4, season: &TreeSeason, evergreen: bool, time: f32) -> Vec<HumanDrawCall> {
        let bones = pose.iter().enumerate().map(|(i, m)| if broken.limbs.contains(&i) { moved * *m } else { Mat4::ZERO }).collect();
        self.with_bones(bones, Mat4::IDENTITY, season, evergreen, 0.1, time)
    }

    fn with_bones(&self, bones: Vec<Mat4>, model: Mat4, season: &TreeSeason, evergreen: bool, flutter: f32, time: f32) -> Vec<HumanDrawCall> {
        let state = if evergreen { [1.0, 1.0, 0.0] } else { [season.open, season.hanging, season.color] };
        let mut out = vec![HumanDrawCall {
            mesh_id: self.bark,
            model,
            material: HumanMaterial::bark(self.look.bark, self.look.marks),
            bone_matrices: bones.clone(),
        }];
        if state[0] * state[1] > 0.0 {
            out.push(HumanDrawCall {
                mesh_id: self.leaves,
                model,
                material: HumanMaterial::leaves(self.look.leaf, self.look.autumn, state, flutter, time),
                bone_matrices: bones,
            });
        }
        out
    }
}

/// A square of grass with its corner at the origin, to be drawn many times. More `pieces` bend more
/// smoothly. Blades of the same patch differ in length, color and lean.
pub fn grass_mesh(size: f32, blades: usize, pieces: usize, width: f32, seed: u32) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::with_capacity(blades * (2 * pieces + 1)), indices: Vec::with_capacity(blades * pieces * 6) };
    let per_side = (blades as f32).sqrt().ceil().max(1.0) as usize;
    for b in 0..blades {
        let r = |salt| random(b as u32 ^ seed.wrapping_mul(7919), salt);
        // One in each cell of a grid, anywhere in it: even, but without rows.
        let (x, z) = ((b % per_side) as f32 + r(1), (b / per_side) as f32 + r(2));
        let root = Vec3::new(x, 0.0, z) * (size / per_side as f32);
        let turn = r(3) * std::f32::consts::TAU;
        let (sin, cos) = turn.sin_cos();
        let base = mesh.vertices.len() as u32;
        let vertex = |up: f32, side: f32| SkinnedVertex {
            position: [root.x, up, root.z],
            normal: [cos, 0.15 + 0.45 * r(4), sin],
            tangent: [r(5), r(6) * std::f32::consts::TAU, 0.5 * width * (0.7 + 0.6 * r(7)), side],
            uv: [r(8), 0.55 + 0.75 * r(9) * r(10) + 0.2 * r(9)],
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        for p in 0..pieces {
            let up = p as f32 / pieces as f32;
            mesh.vertices.push(vertex(up, -1.0));
            mesh.vertices.push(vertex(up, 1.0));
        }
        mesh.vertices.push(vertex(1.0, 0.0));
        for p in 0..pieces as u32 {
            let c = base + 2 * p;
            if p + 1 < pieces as u32 {
                mesh.indices.extend([c, c + 1, c + 2, c + 2, c + 1, c + 3]);
            } else {
                mesh.indices.extend([c, c + 1, c + 2]);
            }
        }
    }
    mesh
}

/// Grass around the eye: dense near by, thinner and wider farther out, and nothing beyond.
#[derive(Clone, Copy, Debug)]
pub struct Lawn {
    near: usize,
    middle: usize,
    far: usize,
    /// How far out grass is drawn, m.
    pub reach: f32,
}

/// Sides of the squares, m.
const TILES: [f32; 3] = [3.0, 6.0, 12.0];

impl Lawn {
    /// Meshes to register, from near to far; give their numbers to [`Lawn::new`]. `quality` 1 is meant
    /// for desktops, a third of it for browsers and phones.
    pub fn meshes(quality: f32) -> [HumanMeshData; 3] {
        let count = |per_square_meter: f32, side: f32| (per_square_meter * side * side * quality) as usize;
        [
            grass_mesh(TILES[0], count(1300.0, TILES[0]), 4, 0.0055, 1),
            grass_mesh(TILES[1], count(300.0, TILES[1]), 2, 0.014, 2),
            grass_mesh(TILES[2], count(50.0, TILES[2]), 1, 0.042, 3),
        ]
    }

    pub fn new(ids: [usize; 3], reach: f32) -> Self {
        Self { near: ids[0], middle: ids[1], far: ids[2], reach }
    }

    /// Draws the grass that the eye can see. `ahead` is where it looks. `bare` tells how much shorter grass
    /// is at a place, 0..1, for paths and below trees.
    #[allow(clippy::too_many_arguments)]
    pub fn draws(&self, eye: Vec3, ahead: Vec3, meadow: &Meadow, sward: &Sward, look: GrassLook, time: f32, bare: &dyn Fn(f32, f32) -> f32) -> Vec<HumanDrawCall> {
        self.draws_on(eye, ahead, meadow, sward, look, time, bare, &|_, _| 0.0)
    }

    /// [`Self::draws`] on hills whose height at a place is `ground`.
    #[allow(clippy::too_many_arguments)]
    pub fn draws_on(&self, eye: Vec3, ahead: Vec3, meadow: &Meadow, sward: &Sward, look: GrassLook, time: f32, bare: &dyn Fn(f32, f32) -> f32, ground: &dyn Fn(f32, f32) -> f32) -> Vec<HumanDrawCall> {
        // How far the eye is above the ground decides how fine grass has to be.
        let eye = eye - Vec3::Y * ground(eye.x, eye.z);
        let mut out = Vec::new();
        let ahead = ahead.with_y(0.0).normalize_or_zero();
        let height = meadow.length;
        let step = TILES[2];
        let cells = (self.reach / step).ceil() as i32;
        let (cx, cz) = ((eye.x / step).floor() as i32, (eye.z / step).floor() as i32);
        let mut tile = |corner: Vec3, size: f32, mesh: usize| {
            let mid = corner + Vec3::new(size / 2.0, 0.0, size / 2.0);
            let to = (mid - eye).with_y(0.0);
            // Behind the eye.
            if to.dot(ahead) < -size && ahead != Vec3::ZERO {
                return;
            }
            // Wide blades hide the shade between them; darker ones make up for it.
            let shade = if mesh == self.near { 0.66 + 0.34 * sward.greenness() } else if mesh == self.middle { 0.92 } else { 0.86 };
            let tint = |c: [f32; 3]| c.map(|v| v * shade);
            let mut grid = [Mat4::ZERO; 64];
            for k in 0..16 {
                for i in 0..16 {
                    let (x, z) = (corner.x + size * i as f32 / 15.0, corner.z + size * k as f32 / 15.0);
                    let s = meadow.at_or_like(x, z);
                    // Grass gets lower toward the end of its reach instead of stopping.
                    let away = Vec3::new(x, 0.0, z).distance(eye) / self.reach;
                    let tall = height * (1.0 - bare(x, z)).max(0.0) * ((1.0 - away) / 0.35).clamp(0.0, 1.0);
                    let c = i + 16 * k;
                    *grid[c / 4].col_mut(c % 4) = Vec4::new(s.lean[0], s.lean[1], s.pressed, tall);
                }
            }
            out.push(HumanDrawCall {
                mesh_id: mesh,
                model: crate::wildfire::laid_on(corner, size, ground),
                material: HumanMaterial::grass(tint(look.green), tint(look.dry), sward.greenness(), sward.leaves(), size, time),
                bone_matrices: grid.to_vec(),
            });
        };
        // Large squares split into smaller ones toward the eye.
        for dz in -cells..=cells {
            for dx in -cells..=cells {
                let corner = Vec3::new((cx + dx) as f32 * step, 0.0, (cz + dz) as f32 * step);
                let far = |c: Vec3, size: f32| {
                    let near = eye.with_y(0.0).clamp(c, c + Vec3::new(size, 0.0, size));
                    near.distance(eye)
                };
                let d = far(corner, step);
                if d > self.reach {
                    continue;
                }
                if d > 20.0 {
                    tile(corner, step, self.far);
                    continue;
                }
                let quarters = |c: Vec3, size: f32| [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(a, b)| c + Vec3::new(a, 0.0, b) * size);
                for c in quarters(corner, TILES[1]) {
                    if far(c, TILES[1]) > 7.0 {
                        tile(c, TILES[1], self.middle);
                    } else {
                        quarters(c, TILES[0]).into_iter().for_each(|c| tile(c, TILES[0], self.near));
                    }
                }
            }
        }
        out
    }
}

/// Colors of grass: share of red, green and blue light thrown back.
#[derive(Clone, Copy, Debug)]
pub struct GrassLook {
    pub green: [f32; 3],
    pub dry: [f32; 3],
}

impl Default for GrassLook {
    fn default() -> Self {
        Self { green: [0.095, 0.185, 0.034], dry: [0.34, 0.27, 0.13] }
    }
}

impl GrassLook {
    /// Color of the whole stand from afar, for the ground beyond the drawn grass.
    pub fn from_afar(&self, sward: &Sward) -> Vec3 {
        let alive = sward.greenness();
        let blades = Vec3::from(self.dry).lerp(Vec3::from(self.green), alive);
        let covered = 1.0 - (-1.3 * (sward.leaves() + 0.01 * sward.straw)).exp();
        // Shade between the blades darkens a stand.
        Vec3::new(0.085, 0.062, 0.042).lerp(blades * 0.40, covered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshes_fit_the_tree() {
        let tree = Tree::grown(Species::OAK, Vec3::ZERO, 3, 12);
        let sway = Sway::new(&tree);
        let (bark, leaves) = (bark_mesh(&tree, &sway), leaf_mesh(&tree, &sway, 8000));
        for m in [&bark, &leaves] {
            assert!(m.indices.iter().all(|i| (*i as usize) < m.vertices.len()));
            assert!(m.vertices.iter().all(|v| v.joints[0] < 64 && v.joints[1] < 64 && v.position.iter().all(|p| p.is_finite())));
        }
        // The drawn area is that of the leaves.
        let area: f32 = leaves
            .indices
            .chunks(3)
            .map(|t| {
                let p = |i: u32| Vec3::from(leaves.vertices[i as usize].position);
                0.5 * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()
            })
            .sum();
        assert!((0.5..1.3).contains(&(area / tree.leaf_area())), "{area} {}", tree.leaf_area());
    }

    #[test]
    fn trees_bloom_in_their_own_way() {
        for (species, bloom) in [(Species::APPLE, Bloom::Petals), (Species::BIRCH, Bloom::Catkins), (Species::SPRUCE, Bloom::Cones)] {
            let tree = Tree::grown(species, Vec3::ZERO, 3, 11);
            let sway = Sway::new(&tree);
            let full = flower_mesh(&tree, &sway, bloom, usize::MAX);
            let few = flower_mesh(&tree, &sway, bloom, 300);
            assert!(full.indices.iter().all(|i| (*i as usize) < full.vertices.len()));
            assert!(full.vertices.iter().all(|v| v.joints[0] < 64 && v.position.iter().all(|p| p.is_finite())));
            println!("{bloom:?}: {} of {}", few.indices.len() / 6, full.indices.len() / 6);
            assert!(few.indices.len() / 6 < 450 && full.indices.len() > 60);
            let now = Flowers { set: 0.8, opened: 1.0, ..Default::default() };
            assert!(flower_draw(0, bloom, &now, &sway, Mat4::IDENTITY, 0.1, 0.0).is_some());
            assert!(flower_draw(0, bloom, &Flowers { faded: 1.0, ..now }, &sway, Mat4::IDENTITY, 0.1, 0.0).is_none());
        }
    }

    #[test]
    fn a_lawn_covers_the_ground_once() {
        let lawn = Lawn::new([0, 1, 2], 45.0);
        let meadow = Meadow::new([-16.0; 2], 0.5, 64, 0.3);
        let draws = lawn.draws(Vec3::new(3.3, 1.7, -2.1), Vec3::ZERO, &meadow, &Sward::default(), GrassLook::default(), 0.0, &|_, _| 0.0);
        let cover = |x: f32, z: f32| {
            draws.iter().filter(|d| {
                let c = d.model.w_axis;
                let size = TILES[d.mesh_id];
                x >= c.x && x < c.x + size && z >= c.z && z < c.z + size
            }).count()
        };
        for (x, z) in [(0.1, 0.1), (3.0, -2.0), (14.0, 9.0), (-20.0, 30.0), (22.6, -7.4)] {
            assert_eq!(cover(x, z), 1, "{x} {z}");
        }
        assert!(draws.len() < 160, "{}", draws.len());
        assert!(grass_mesh(3.0, 500, 4, 0.005, 1).indices.len() == 500 * 21);
    }
}
