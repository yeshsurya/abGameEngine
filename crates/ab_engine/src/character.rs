//! Bridges loaded glTF scenes, the animation runtime and the human renderer.
//!
//! [`Character::from_gltf`] turns a [`LoadedGltfScene`] into one [`Skeleton`], playable
//! [`AnimationClip`]s and render-ready parts. Rigs of any size work: a mesh that touches more bones
//! than one draw call can hold is split into parts with their own bone palettes.

use std::collections::HashMap;

use ab_animation::{AnimationClip, Joint, JointTrack, Musculature, Pose, Skeleton};
use ab_assets::gltf_loader::{LoadedGltfScene, LoadedMesh};
use ab_math::{Aabb, Mat4, Vec3};
use ab_render::pbr_human::{HumanMaterial, HumanMeshData, SkinnedVertex, MAX_BONES};

/// One draw call's worth of a character.
#[derive(Clone, Debug)]
pub struct CharacterPart {
    pub name: String,
    pub mesh: HumanMeshData,
    pub material: HumanMaterial,
    /// Skeleton joint and inverse bind matrix behind each bone slot used by `mesh`.
    pub palette: Vec<(usize, Mat4)>,
}

impl CharacterPart {
    /// Bone matrices for a draw call, from [`Skeleton::compute_world_matrices`].
    pub fn bone_matrices(&self, world: &[Mat4]) -> Vec<Mat4> {
        self.palette
            .iter()
            .map(|&(joint, inverse_bind)| world[joint] * inverse_bind)
            .collect()
    }
}

/// Animated, skinned character.
#[derive(Clone, Debug)]
pub struct Character {
    pub skeleton: Skeleton,
    pub clips: Vec<AnimationClip>,
    pub parts: Vec<CharacterPart>,
    /// Meshes left out because no skin is applied to them.
    pub skipped_meshes: Vec<String>,
}

impl Character {
    /// Fails if the scene has no skinned mesh.
    ///
    /// Base color, roughness and metalness carry over; textures and morph targets do not yet.
    pub fn from_gltf(scene: &LoadedGltfScene) -> Result<Self, String> {
        // Files may split one rig over several skins, so joints are merged by node.
        let mut joint_of_node: HashMap<usize, usize> = HashMap::new();
        for joint in scene.skeletons.iter().flat_map(|s| &s.joints) {
            let next = joint_of_node.len();
            joint_of_node.entry(joint.node).or_insert(next);
        }
        let mut joints: Vec<Option<Joint>> = vec![None; joint_of_node.len()];
        for skeleton in &scene.skeletons {
            for joint in &skeleton.joints {
                let slot = &mut joints[joint_of_node[&joint.node]];
                slot.get_or_insert_with(|| Joint {
                    name: joint.name.clone(),
                    parent: joint
                        .parent
                        .map(|p| joint_of_node[&skeleton.joints[p].node]),
                    rest_transform: joint.rest_transform,
                    inverse_bind_matrix: joint.inverse_bind_matrix,
                });
            }
        }
        let skeleton = Skeleton::new(joints.into_iter().flatten().collect());

        let clips = scene
            .animations
            .iter()
            .map(|a| AnimationClip {
                name: a.name.clone(),
                duration: a.duration,
                joint_tracks: a
                    .tracks
                    .iter()
                    .filter_map(|t| {
                        Some(JointTrack {
                            joint_index: *joint_of_node.get(&t.target_node)?,
                            times: t.times.clone(),
                            translations: t.translations.clone().unwrap_or_default(),
                            rotations: t.rotations.clone().unwrap_or_default(),
                            scales: t.scales.clone().unwrap_or_default(),
                        })
                    })
                    .collect(),
                morph_tracks: Vec::new(),
            })
            .collect();

        let mut parts = Vec::new();
        let mut skipped_meshes = Vec::new();
        for mesh in &scene.meshes {
            let Some(skin) = mesh.skin.and_then(|s| scene.skeletons.get(s)) else {
                skipped_meshes.push(mesh.name.clone());
                continue;
            };
            let binds: Vec<(usize, Mat4)> = skin.joints[..skin.skin_joint_count]
                .iter()
                .map(|j| (joint_of_node[&j.node], j.inverse_bind_matrix))
                .collect();
            let mut material = HumanMaterial::standard([0.8, 0.8, 0.8, 1.0]);
            if let Some(m) = mesh.material_index.and_then(|i| scene.materials.get(i)) {
                material.base_color = m.base_color;
                material.roughness = m.roughness;
                material.metallic = m.metallic;
            }
            split_by_palette(mesh, &binds, material, &mut parts);
        }
        if parts.is_empty() {
            return Err("the glTF scene has no skinned mesh".to_string());
        }
        Ok(Self {
            skeleton,
            clips,
            parts,
            skipped_meshes,
        })
    }

    /// Bounds of the skinned meshes in a given pose, for framing or scaling a character.
    pub fn bounds(&self, pose: &Pose) -> Aabb {
        let world = self.skeleton.compute_world_matrices(pose);
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for part in &self.parts {
            let bones = part.bone_matrices(&world);
            for v in &part.mesh.vertices {
                let p: Vec3 = v
                    .joints
                    .iter()
                    .zip(v.weights)
                    .map(|(&j, w)| bones[j as usize].transform_point3(v.position.into()) * w)
                    .sum();
                min = min.min(p);
                max = max.max(p);
            }
        }
        Aabb { min, max }
    }
}

/// Appends `mesh` as one or more parts, none using more than [`MAX_BONES`] joints.
fn split_by_palette(
    mesh: &LoadedMesh,
    binds: &[(usize, Mat4)],
    material: HumanMaterial,
    out: &mut Vec<CharacterPart>,
) {
    let new_part = || CharacterPart {
        name: mesh.name.clone(),
        mesh: HumanMeshData {
            vertices: Vec::new(),
            indices: Vec::new(),
        },
        material,
        palette: Vec::new(),
    };
    let mut part = new_part();
    let mut slots: HashMap<u32, u32> = HashMap::new();
    let mut remap: HashMap<u32, u32> = HashMap::new();

    for triangle in mesh.indices.chunks_exact(3) {
        let mut needed: Vec<u32> = Vec::with_capacity(12);
        for &i in triangle {
            let v = &mesh.vertices[i as usize];
            for (&joint, &weight) in v.joints.iter().zip(&v.weights) {
                if weight > 0.0 && !slots.contains_key(&joint) && !needed.contains(&joint) {
                    needed.push(joint);
                }
            }
        }
        if slots.len() + needed.len() > MAX_BONES {
            out.push(std::mem::replace(&mut part, new_part()));
            slots.clear();
            remap.clear();
            // Collect again: joints from the finished part are gone from the palette.
            needed.clear();
            for &i in triangle {
                let v = &mesh.vertices[i as usize];
                for (&joint, &weight) in v.joints.iter().zip(&v.weights) {
                    if weight > 0.0 && !needed.contains(&joint) {
                        needed.push(joint);
                    }
                }
            }
        }
        for joint in needed {
            slots.insert(joint, part.palette.len() as u32);
            let bind = binds.get(joint as usize).copied();
            part.palette.push(bind.unwrap_or((0, Mat4::IDENTITY)));
        }
        for &i in triangle {
            let index = *remap.entry(i).or_insert_with(|| {
                let v = &mesh.vertices[i as usize];
                let slot = |k: usize| slots.get(&v.joints[k]).copied().unwrap_or(0);
                part.mesh.vertices.push(SkinnedVertex {
                    position: v.position,
                    normal: v.normal,
                    tangent: v.tangent,
                    uv: v.uv,
                    joints: [slot(0), slot(1), slot(2), slot(3)],
                    weights: v.weights,
                });
                part.mesh.vertices.len() as u32 - 1
            });
            part.mesh.indices.push(index);
        }
    }
    if !part.mesh.indices.is_empty() {
        out.push(part);
    }
}

/// Builds a mesh showing a skeleton: a tapered bone from each joint to its children and a small
/// diamond at each joint. Left limbs are drawn blue and right limbs red, judged by joint names.
///
/// Topology depends only on the skeleton, so call this every frame and stream the vertices.
/// Draw it with [`HumanMaterial::debug_overlay`] and no bone matrices.
pub fn skeleton_debug_mesh(
    skeleton: &Skeleton,
    world: &[Mat4],
    bone_width: f32,
) -> HumanMeshData {
    let mut mesh = HumanMeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let at = |j: usize| world[j].w_axis.truncate();
    for (i, joint) in skeleton.joints.iter().enumerate() {
        let color = side_color(&joint.name);
        let r = bone_width * 0.45;
        let p = at(i);
        push_bone(&mut mesh, p - Vec3::Y * r, p + Vec3::Y * r, 0.5, r, [1.0, 0.85, 0.35]);
        if let Some(parent) = joint.parent {
            let a = at(parent);
            let width = bone_width.min(a.distance(p) * 0.16);
            push_bone(&mut mesh, a, p, 0.18, width, color);
        }
    }
    mesh
}

/// Rings and sides of each muscle in [`muscle_mesh`].
const MUSCLE_RINGS: usize = 13;
const MUSCLE_SIDES: usize = 8;

/// Builds a mesh of every muscle along its current path: a belly that keeps its volume, so it
/// thickens as it shortens, between two pale tendons. Color runs from dark to bright red with
/// activation.
///
/// Call it after [`Musculature::track`] or a ragdoll step. Topology never changes, so stream the
/// vertices each frame. Draw with [`HumanMaterial::debug_solid`] and no bone matrices.
pub fn muscle_mesh(musculature: &Musculature) -> HumanMeshData {
    let mut mesh = HumanMeshData {
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    for ((muscle, state), path) in musculature
        .muscles
        .iter()
        .zip(&musculature.states)
        .zip(&musculature.paths)
    {
        let base = mesh.vertices.len() as u32;
        let radii = muscle.outline(path.length);
        // Walk along the path, placing rings at even distances.
        let (mut segment, mut passed) = (0, 0.0);
        let mut side = Vec3::ZERO;
        for ring in 0..MUSCLE_RINGS {
            let t = ring as f32 / (MUSCLE_RINGS - 1) as f32;
            let along = t * path.length;
            let last = path.points.len() - 2;
            while segment < last
                && along > passed + path.points[segment].distance(path.points[segment + 1])
            {
                passed += path.points[segment].distance(path.points[segment + 1]);
                segment += 1;
            }
            let (a, b) = (path.points[segment], path.points[segment + 1]);
            let axis = (b - a).try_normalize().unwrap_or(Vec3::Y);
            let center = a + axis * (along - passed).clamp(0.0, a.distance(b));
            // Carry one side direction along, so the tube does not twist.
            side = side.reject_from_normalized(axis).try_normalize().unwrap_or(axis.any_orthonormal_vector());
            let up = axis.cross(side);
            let (radius, belly) = radii(t);
            let red = Vec3::new(0.15, 0.018, 0.016).lerp(Vec3::new(1.0, 0.13, 0.03), state.activation.sqrt());
            let color = Vec3::new(0.62, 0.57, 0.46).lerp(red, belly);
            for k in 0..MUSCLE_SIDES {
                let angle = k as f32 / MUSCLE_SIDES as f32 * std::f32::consts::TAU;
                let normal = side * angle.cos() + up * angle.sin();
                mesh.vertices.push(SkinnedVertex {
                    position: (center + normal * radius).to_array(),
                    normal: normal.to_array(),
                    tangent: [color.x, color.y, color.z, 1.0],
                    uv: [0.0, 0.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
        let n = MUSCLE_SIDES as u32;
        for ring in 0..MUSCLE_RINGS as u32 - 1 {
            for k in 0..n {
                let (a, b) = (base + ring * n + k, base + ring * n + (k + 1) % n);
                mesh.indices.extend([a, b, b + n, a, b + n, a + n]);
            }
        }
    }
    mesh
}

fn side_color(name: &str) -> [f32; 3] {
    let lower = name.to_lowercase();
    let has = |word: &str, letter: &str| {
        lower.contains(word)
            || lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|token| token == letter)
    };
    if has("left", "l") {
        [0.25, 0.60, 1.0]
    } else if has("right", "r") {
        [1.0, 0.35, 0.30]
    } else {
        [0.92, 0.92, 0.88]
    }
}

/// Eight-sided bone from `a` to `b`, widest at `waist` of its length. Always adds 24 vertices.
fn push_bone(mesh: &mut HumanMeshData, a: Vec3, b: Vec3, waist: f32, width: f32, color: [f32; 3]) {
    let axis = (b - a).try_normalize().unwrap_or(Vec3::Y);
    let (u, v) = axis.any_orthonormal_pair();
    let mid = a.lerp(b, waist);
    let ring = [u, v, -u, -v].map(|d| mid + d * width);
    for k in 0..4 {
        let (p, q) = (ring[k], ring[(k + 1) % 4]);
        for tri in [[a, q, p], [b, p, q]] {
            let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
            for corner in tri {
                mesh.indices.push(mesh.vertices.len() as u32);
                mesh.vertices.push(SkinnedVertex {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    tangent: [color[0], color[1], color[2], 1.0],
                    uv: [0.0, 0.0],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_animation::{AnimationPlayer, BodyProfile, Humanoid};
    use ab_assets::gltf_loader::{
        KeyframeTrackData, LoadedAnimation, LoadedJoint, LoadedSkeleton, MeshVertex,
    };
    use ab_math::{Quat, Transform};

    /// A strip of `bones` triangles, each bound to its own joint in a chain, under a root node
    /// that converts Z-up to Y-up.
    fn chain_scene(bones: usize) -> LoadedGltfScene {
        let turn = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let mut joints: Vec<LoadedJoint> = (0..bones)
            .map(|i| LoadedJoint {
                name: format!("bone_{i}"),
                parent: Some(if i == 0 { bones } else { i - 1 }),
                inverse_bind_matrix: Mat4::from_translation(-Vec3::Z * i as f32),
                rest_transform: Transform::from_position(if i == 0 { Vec3::ZERO } else { Vec3::Z }),
                node: i + 10,
            })
            .collect();
        joints.push(LoadedJoint {
            name: "z_up".to_string(),
            parent: None,
            inverse_bind_matrix: Mat4::IDENTITY,
            rest_transform: Transform::IDENTITY.with_rotation(turn),
            node: 3,
        });
        let vertices = (0..bones)
            .flat_map(|i| {
                [Vec3::ZERO, Vec3::X, Vec3::Z * 0.5].map(|p| MeshVertex {
                    position: (p + Vec3::Z * i as f32).to_array(),
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    joints: [i as u32, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                })
            })
            .collect();
        LoadedGltfScene {
            meshes: vec![LoadedMesh {
                name: "strip".to_string(),
                vertices,
                indices: (0..bones as u32 * 3).collect(),
                morph_targets: Vec::new(),
                material_index: None,
                skin: Some(0),
                bounds: Aabb {
                    min: Vec3::ZERO,
                    max: Vec3::ONE,
                },
            }],
            materials: Vec::new(),
            textures: Vec::new(),
            skeletons: vec![LoadedSkeleton {
                name: "chain".to_string(),
                skin_joint_count: bones,
                joints,
            }],
            animations: vec![LoadedAnimation {
                name: "bend".to_string(),
                duration: 1.0,
                tracks: vec![KeyframeTrackData {
                    target_joint: 1,
                    target_node: 11,
                    times: vec![0.0, 1.0],
                    translations: None,
                    rotations: Some(vec![Quat::IDENTITY, Quat::from_rotation_y(1.0)]),
                    scales: None,
                }],
            }],
        }
    }

    #[test]
    fn big_rigs_split_into_palettes_and_stand_upright() {
        let character = Character::from_gltf(&chain_scene(150)).unwrap();
        assert_eq!(character.skeleton.joints.len(), 151);
        assert_eq!(character.parts.len(), 3);
        assert!(character.parts.iter().all(|p| p.palette.len() <= MAX_BONES));
        let triangles: usize = character.parts.iter().map(|p| p.mesh.indices.len() / 3).sum();
        assert_eq!(triangles, 150);

        // The Z-up chain ends up along +Y, every triangle on its own bone.
        let b = character.bounds(&character.skeleton.rest_pose());
        assert!((b.max.y - 149.5).abs() < 1e-3, "{b:?}");
        assert!(b.min.y.abs() < 1e-3 && b.max.z.abs() < 1e-3);
    }

    #[test]
    fn clips_drive_the_merged_skeleton() {
        let character = Character::from_gltf(&chain_scene(4)).unwrap();
        let mut player = AnimationPlayer::new();
        player.looping = false;
        player.advance(1.0, character.clips[0].duration);
        let rest = character.skeleton.rest_pose();
        let pose = player.sample_pose(&character.clips[0], &rest);
        let bent = character.bounds(&pose);
        assert!(bent.max.y < character.bounds(&rest).max.y - 0.5);
    }

    #[test]
    fn unskinned_scenes_are_rejected() {
        let mut scene = chain_scene(2);
        scene.meshes[0].skin = None;
        assert!(Character::from_gltf(&scene).is_err());
    }

    #[test]
    fn debug_mesh_has_stable_topology_and_outward_faces() {
        let body = Humanoid::new(BodyProfile::Female, 1.65, 60.0);
        let world = body.skeleton.compute_world_matrices(&body.rest_pose());
        let mesh = skeleton_debug_mesh(&body.skeleton, &world, 0.02);
        let n = body.skeleton.joints.len();
        assert_eq!(mesh.vertices.len(), (n + n - 1) * 24);
        for bone in mesh.vertices.chunks_exact(24) {
            let center = bone.iter().map(|v| Vec3::from(v.position)).sum::<Vec3>() / 24.0;
            for v in bone {
                let outward = (Vec3::from(v.position) - center).dot(v.normal.into());
                assert!(outward > -1e-4, "face points inward");
            }
        }
        assert_eq!(side_color("mixamorig:LeftArm"), side_color("arm_joint_L_1"));
        assert_ne!(side_color("arm_joint_L_1"), side_color("leg_joint_R_1"));
    }

    /// Set `AB_TEST_GLB` to one or more `;`-separated rigged files to check them too.
    #[test]
    fn external_rigs_convert() {
        let Ok(paths) = std::env::var("AB_TEST_GLB") else {
            return;
        };
        for path in paths.split(';') {
            let scene = ab_assets::load_glb_bytes(&std::fs::read(path).unwrap()).unwrap();
            let c = Character::from_gltf(&scene).unwrap();
            let b = c.bounds(&c.skeleton.rest_pose());
            let size = b.max - b.min;
            println!("{path}: {} joints, {} clips, size {size}", c.skeleton.joints.len(), c.clips.len());
            assert!(size.y > size.x.max(size.z), "a person should be tallest along Y");
        }
    }

    #[test]
    fn muscle_mesh_faces_outward_and_bulges_when_shortened() {
        use ab_animation::{HumanBone, JointAngles, Musculature};
        let body = Humanoid::new(BodyProfile::Male, 1.78, 78.0);
        let mut muscles = Musculature::new(&body);
        let i = muscles.named("Brachialis").next().unwrap();
        let ring = MUSCLE_RINGS * MUSCLE_SIDES;
        let mut measure = |elbow: f32| {
            let mut pose = body.rest_pose();
            let bend = JointAngles::degrees(elbow, 0.0, 0.0);
            body.set_angles(&mut pose, HumanBone::LeftForearm as usize, bend);
            muscles.track(&body, &body.skeleton.compute_world_matrices(&pose));
            let mesh = muscle_mesh(&muscles);
            assert_eq!(mesh.vertices.len(), ring * muscles.muscles.len());
            let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
            let first = (i * ring) as u32;
            let own = mesh.indices.chunks(3).filter(|t| t[0] >= first && t[0] < first + ring as u32);
            let volume: f32 = own.map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0).sum();
            let middle = &mesh.vertices[i * ring..(i + 1) * ring];
            let widest = middle
                .chunks(MUSCLE_SIDES)
                .map(|r| Vec3::from(r[0].position).distance(Vec3::from(r[MUSCLE_SIDES / 2].position)))
                .fold(0.0, f32::max);
            (volume, widest)
        };
        let ((straight_volume, straight), (bent_volume, bent)) = (measure(0.0), measure(110.0));
        assert!(straight_volume > 0.0 && bent_volume > 0.0);
        assert!(bent > straight * 1.08, "{straight} {bent}");
        assert!((bent_volume / straight_volume - 1.0).abs() < 0.12);
    }
}
