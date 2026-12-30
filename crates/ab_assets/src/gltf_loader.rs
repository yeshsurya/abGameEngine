//! glTF 2.0 / GLB binary loader for meshes, materials, textures, skeletons, morph targets, and animations.

use std::collections::{HashMap, HashSet};

use ab_math::{Aabb, Mat4, Quat, Transform, Vec3};
use gltf::animation::util::ReadOutputs;

use crate::io::AssetError;
use crate::texture::TextureData;

/// Interleaved CPU-side vertex format supporting PBR normal mapping and GPU skinning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

/// Per-vertex morph target displacement deltas.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTargetDelta {
    pub name: String,
    pub position_deltas: Vec<[f32; 3]>,
    pub normal_deltas: Vec<[f32; 3]>,
}

/// Loaded mesh primitive with vertices, triangle indices, morph targets, material link, and AABB.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedMesh {
    pub name: String,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub morph_targets: Vec<MorphTargetDelta>,
    pub material_index: Option<usize>,
    /// Index into [`LoadedGltfScene::skeletons`] when a node applies a skin to this mesh.
    pub skin: Option<usize>,
    pub bounds: Aabb,
}

/// Loaded PBR metallic-roughness material parameters and texture indices.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub albedo_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub metallic_roughness_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
}

/// Single joint in a skeletal hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub inverse_bind_matrix: Mat4,
    pub rest_transform: Transform,
    /// glTF node index, shared by every skeleton that uses the same bone.
    pub node: usize,
}

/// Loaded skeleton containing a flat list of joints with parent indices.
///
/// The first `skin_joint_count` joints are the ones vertices refer to. They are followed by the
/// plain nodes above or between them (armature roots, axis conversions), whose transforms are
/// needed to place the skin correctly.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedSkeleton {
    pub name: String,
    pub skin_joint_count: usize,
    pub joints: Vec<LoadedJoint>,
}

/// Keyframe channel data targeting a single skeleton joint (or node).
#[derive(Debug, Clone, PartialEq)]
pub struct KeyframeTrackData {
    pub target_joint: usize,
    /// glTF node index of the target; unambiguous when a file has several skeletons.
    pub target_node: usize,
    pub times: Vec<f32>,
    pub translations: Option<Vec<Vec3>>,
    pub rotations: Option<Vec<Quat>>,
    pub scales: Option<Vec<Vec3>>,
}

/// Loaded animation clip with duration and per-joint keyframe tracks.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedAnimation {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<KeyframeTrackData>,
}

/// Complete scene bundle decoded from a glTF / GLB binary asset.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedGltfScene {
    pub meshes: Vec<LoadedMesh>,
    pub materials: Vec<LoadedMaterial>,
    pub textures: Vec<TextureData>,
    pub skeletons: Vec<LoadedSkeleton>,
    pub animations: Vec<LoadedAnimation>,
}

/// Parses an in-memory GLB (or self-contained glTF) byte slice into a [`LoadedGltfScene`].
pub fn load_glb_bytes(bytes: &[u8]) -> Result<LoadedGltfScene, AssetError> {
    let (document, buffers, images) = gltf::import_slice(bytes)
        .map_err(|err| AssetError::Decode(format!("failed to import glTF/GLB: {err}")))?;

    let mut srgb_image_indices = HashSet::new();
    let mut materials = Vec::new();

    for (mat_idx, material) in document.materials().enumerate() {
        let pbr = material.pbr_metallic_roughness();
        let albedo_texture = pbr
            .base_color_texture()
            .map(|info| info.texture().source().index());
        if let Some(img_idx) = albedo_texture {
            srgb_image_indices.insert(img_idx);
        }
        if let Some(info) = material.emissive_texture() {
            srgb_image_indices.insert(info.texture().source().index());
        }

        let normal_texture = material
            .normal_texture()
            .map(|info| info.texture().source().index());
        let metallic_roughness_texture = pbr
            .metallic_roughness_texture()
            .map(|info| info.texture().source().index());
        let occlusion_texture = material
            .occlusion_texture()
            .map(|info| info.texture().source().index());

        let name = material
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("material_{mat_idx}"));

        materials.push(LoadedMaterial {
            name,
            base_color: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: material.emissive_factor(),
            albedo_texture,
            normal_texture,
            metallic_roughness_texture,
            occlusion_texture,
        });
    }

    let textures: Vec<TextureData> = images
        .iter()
        .enumerate()
        .map(|(idx, img)| gltf_image_to_texture_data(img, srgb_image_indices.contains(&idx)))
        .collect();

    let mut mesh_skins = HashMap::new();
    for node in document.nodes() {
        if let (Some(mesh), Some(skin)) = (node.mesh(), node.skin()) {
            mesh_skins.entry(mesh.index()).or_insert(skin.index());
        }
    }

    let mut meshes = Vec::new();
    for (mesh_idx, mesh) in document.meshes().enumerate() {
        let primitives: Vec<_> = mesh.primitives().collect();
        let base_name = mesh
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("mesh_{mesh_idx}"));

        for (prim_idx, primitive) in primitives.iter().enumerate() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }

            let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(|b| &b.0[..]));

            let Some(positions_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = positions_iter.collect();
            let vertex_count = positions.len();
            if vertex_count == 0 {
                continue;
            }

            let indices: Vec<u32> = match reader.read_indices() {
                Some(read_indices) => read_indices.into_u32().collect(),
                None => (0..vertex_count as u32).collect(),
            };

            let mut has_normals = false;
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(iter) => {
                    has_normals = true;
                    iter.collect()
                }
                None => vec![[0.0, 1.0, 0.0]; vertex_count],
            };

            let mut has_tangents = false;
            let tangents: Vec<[f32; 4]> = match reader.read_tangents() {
                Some(iter) => {
                    has_tangents = true;
                    iter.collect()
                }
                None => vec![[1.0, 0.0, 0.0, 1.0]; vertex_count],
            };

            let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(iter) => iter.into_f32().collect(),
                None => vec![[0.0, 0.0]; vertex_count],
            };

            let raw_joints: Option<Vec<[u32; 4]>> = reader.read_joints(0).map(|iter| {
                iter.into_u16()
                    .map(|[a, b, c, d]| [a as u32, b as u32, c as u32, d as u32])
                    .collect()
            });
            let raw_weights: Option<Vec<[f32; 4]>> = reader
                .read_weights(0)
                .map(|iter| iter.into_f32().collect());

            let mut vertices = Vec::with_capacity(vertex_count);
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);

            for i in 0..vertex_count {
                let pos = positions[i];
                let pos_vec = Vec3::from_array(pos);
                min = min.min(pos_vec);
                max = max.max(pos_vec);

                let normal = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let tangent = tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]);
                let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);

                let (joints, weights) = match (&raw_joints, &raw_weights) {
                    (Some(j_vec), Some(w_vec)) => {
                        let j = j_vec.get(i).copied().unwrap_or([0, 0, 0, 0]);
                        let w = w_vec.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                        normalize_skin_weights(j, w)
                    }
                    _ => ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
                };

                vertices.push(MeshVertex {
                    position: pos,
                    normal,
                    tangent,
                    uv,
                    joints,
                    weights,
                });
            }

            if !has_normals {
                compute_vertex_normals(&mut vertices, &indices);
            }
            if !has_tangents {
                compute_tangents(&mut vertices, &indices);
            }

            let mut morph_targets = Vec::new();
            for (target_idx, (pos_deltas, norm_deltas, _tan_deltas)) in
                reader.read_morph_targets().enumerate()
            {
                let position_deltas = pos_deltas
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0, 0.0]; vertex_count]);
                let normal_deltas = norm_deltas
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0, 0.0]; vertex_count]);

                morph_targets.push(MorphTargetDelta {
                    name: format!("target_{target_idx}"),
                    position_deltas,
                    normal_deltas,
                });
            }

            let name = if primitives.len() == 1 {
                base_name.clone()
            } else {
                format!("{base_name}_prim_{prim_idx}")
            };

            meshes.push(LoadedMesh {
                name,
                vertices,
                indices,
                morph_targets,
                material_index: primitive.material().index(),
                skin: mesh_skins.get(&mesh_idx).copied(),
                bounds: Aabb { min, max },
            });
        }
    }

    let mut node_parent = HashMap::new();
    for node in document.nodes() {
        for child in node.children() {
            node_parent.insert(child.index(), node.index());
        }
    }

    let mut node_to_joint = HashMap::new();
    let mut skeletons = Vec::new();
    for (skin_idx, skin) in document.skins().enumerate() {
        let mut joint_nodes: Vec<_> = skin.joints().collect();
        let skin_joint_count = joint_nodes.len();
        // Append every ancestor that is not a joint itself.
        let mut known: HashSet<usize> = joint_nodes.iter().map(|n| n.index()).collect();
        for i in 0..skin_joint_count {
            let mut cursor = joint_nodes[i].index();
            while let Some(&parent) = node_parent.get(&cursor) {
                if known.insert(parent) {
                    joint_nodes.extend(document.nodes().nth(parent));
                }
                cursor = parent;
            }
        }
        let mut skin_node_to_joint = HashMap::with_capacity(joint_nodes.len());
        for (joint_idx, node) in joint_nodes.iter().enumerate() {
            skin_node_to_joint.insert(node.index(), joint_idx);
            node_to_joint.entry(node.index()).or_insert(joint_idx);
        }

        let inv_bind_matrices: Vec<Mat4> = skin
            .reader(|buffer| buffers.get(buffer.index()).map(|b| &b.0[..]))
            .read_inverse_bind_matrices()
            .map(|iter| iter.map(|m| Mat4::from_cols_array_2d(&m)).collect())
            .unwrap_or_default();

        let mut joints = Vec::with_capacity(joint_nodes.len());
        for (joint_idx, node) in joint_nodes.iter().enumerate() {
            let parent = node_parent
                .get(&node.index())
                .and_then(|p| skin_node_to_joint.get(p))
                .copied();

            let (t, r, s) = node.transform().decomposed();
            let rest_transform = Transform {
                position: Vec3::from_array(t),
                rotation: Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
                scale: Vec3::from_array(s),
            };

            let inverse_bind_matrix = inv_bind_matrices
                .get(joint_idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY);

            let name = node
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("joint_{joint_idx}"));

            joints.push(LoadedJoint {
                name,
                parent,
                inverse_bind_matrix,
                rest_transform,
                node: node.index(),
            });
        }

        let name = skin
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("skeleton_{skin_idx}"));
        skeletons.push(LoadedSkeleton {
            name,
            skin_joint_count,
            joints,
        });
    }

    let mut animations = Vec::new();
    for (anim_idx, animation) in document.animations().enumerate() {
        let mut duration = 0.0_f32;
        let mut tracks: Vec<KeyframeTrackData> = Vec::new();

        for channel in animation.channels() {
            let target_node_idx = channel.target().node().index();
            let target_joint = node_to_joint
                .get(&target_node_idx)
                .copied()
                .unwrap_or(target_node_idx);

            let reader = channel.reader(|buffer| buffers.get(buffer.index()).map(|b| &b.0[..]));
            let Some(inputs) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = inputs.collect();
            for &t in &times {
                if t > duration {
                    duration = t;
                }
            }

            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            // Cubic splines store (in-tangent, value, out-tangent) per key; keep the values.
            let (skip, step) = match channel.sampler().interpolation() {
                gltf::animation::Interpolation::CubicSpline => (1, 3),
                _ => (0, 1),
            };

            match outputs {
                ReadOutputs::Translations(iter) => {
                    let values: Vec<Vec3> = iter.skip(skip).step_by(step).map(Vec3::from_array).collect();
                    if let Some(existing) = tracks.iter_mut().find(|track| {
                        track.target_node == target_node_idx
                            && track.translations.is_none()
                            && track.times == times
                    }) {
                        existing.translations = Some(values);
                    } else {
                        tracks.push(KeyframeTrackData {
                            target_joint,
                            target_node: target_node_idx,
                            times,
                            translations: Some(values),
                            rotations: None,
                            scales: None,
                        });
                    }
                }
                ReadOutputs::Rotations(rotations) => {
                    let values: Vec<Quat> = rotations
                        .into_f32()
                        .skip(skip)
                        .step_by(step)
                        .map(|[x, y, z, w]| Quat::from_xyzw(x, y, z, w).normalize())
                        .collect();
                    if let Some(existing) = tracks.iter_mut().find(|track| {
                        track.target_node == target_node_idx
                            && track.rotations.is_none()
                            && track.times == times
                    }) {
                        existing.rotations = Some(values);
                    } else {
                        tracks.push(KeyframeTrackData {
                            target_joint,
                            target_node: target_node_idx,
                            times,
                            translations: None,
                            rotations: Some(values),
                            scales: None,
                        });
                    }
                }
                ReadOutputs::Scales(iter) => {
                    let values: Vec<Vec3> = iter.skip(skip).step_by(step).map(Vec3::from_array).collect();
                    if let Some(existing) = tracks.iter_mut().find(|track| {
                        track.target_node == target_node_idx
                            && track.scales.is_none()
                            && track.times == times
                    }) {
                        existing.scales = Some(values);
                    } else {
                        tracks.push(KeyframeTrackData {
                            target_joint,
                            target_node: target_node_idx,
                            times,
                            translations: None,
                            rotations: None,
                            scales: Some(values),
                        });
                    }
                }
                ReadOutputs::MorphTargetWeights(_) => {}
            }
        }

        let name = animation
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("animation_{anim_idx}"));

        animations.push(LoadedAnimation {
            name,
            duration,
            tracks,
        });
    }

    Ok(LoadedGltfScene {
        meshes,
        materials,
        textures,
        skeletons,
        animations,
    })
}

/// Computes Lengyel/MikkTSpace-style per-vertex tangents with handedness `w = ±1.0`.
///
/// For triangles with degenerate UVs or missing gradients, falls back to an arbitrary
/// tangent vector orthonormal to the vertex normal.
pub fn compute_tangents(vertices: &mut [MeshVertex], indices: &[u32]) {
    let count = vertices.len();
    if count == 0 {
        return;
    }

    let mut tan1 = vec![Vec3::ZERO; count];
    let mut tan2 = vec![Vec3::ZERO; count];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }

        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);

        let uv0 = vertices[i0].uv;
        let uv1 = vertices[i1].uv;
        let uv2 = vertices[i2].uv;

        let e1 = p1 - p0;
        let e2 = p2 - p0;

        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-8 {
            continue;
        }

        let inv_det = 1.0 / det;
        let sdir = (e1 * dv2 - e2 * dv1) * inv_det;
        let tdir = (e2 * du1 - e1 * du2) * inv_det;

        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;

        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }

    for i in 0..count {
        let n_raw = Vec3::from_array(vertices[i].normal);
        let n = if n_raw.length_squared() > 1e-8 {
            n_raw.normalize()
        } else {
            Vec3::Y
        };

        let t = tan1[i];
        let ortho = t - n * n.dot(t);

        let (tangent, handedness) = if ortho.length_squared() > 1e-8 {
            let tangent = ortho.normalize();
            let w = if n.cross(t).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            (tangent, w)
        } else {
            let ref_axis = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
            let tangent = n.cross(ref_axis).normalize();
            (tangent, 1.0)
        };

        vertices[i].tangent = [tangent.x, tangent.y, tangent.z, handedness];
    }
}

fn compute_vertex_normals(vertices: &mut [MeshVertex], indices: &[u32]) {
    let count = vertices.len();
    let mut accum = vec![Vec3::ZERO; count];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= count || i1 >= count || i2 >= count {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);
        let face_normal = (p1 - p0).cross(p2 - p0);
        accum[i0] += face_normal;
        accum[i1] += face_normal;
        accum[i2] += face_normal;
    }

    for (v, n) in vertices.iter_mut().zip(accum) {
        let unit = if n.length_squared() > 1e-8 {
            n.normalize()
        } else {
            Vec3::Y
        };
        v.normal = unit.to_array();
    }
}

fn normalize_skin_weights(joints: [u32; 4], weights: [f32; 4]) -> ([u32; 4], [f32; 4]) {
    let clamped = [
        weights[0].max(0.0),
        weights[1].max(0.0),
        weights[2].max(0.0),
        weights[3].max(0.0),
    ];
    let sum = clamped[0] + clamped[1] + clamped[2] + clamped[3];
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        (
            joints,
            [
                clamped[0] * inv,
                clamped[1] * inv,
                clamped[2] * inv,
                clamped[3] * inv,
            ],
        )
    } else {
        ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
    }
}

fn gltf_image_to_texture_data(img: &gltf::image::Data, srgb: bool) -> TextureData {
    let pixel_count = (img.width as usize) * (img.height as usize);
    let rgba8 = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[1], 0, 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &r in &img.pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
            out
        }
        gltf::image::Format::R16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(2) {
                let r = (u16::from_ne_bytes([chunk[0], chunk[1]]) >> 8) as u8;
                out.extend_from_slice(&[r, r, r, 255]);
            }
            out
        }
        gltf::image::Format::R16G16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(4) {
                let r = (u16::from_ne_bytes([chunk[0], chunk[1]]) >> 8) as u8;
                let g = (u16::from_ne_bytes([chunk[2], chunk[3]]) >> 8) as u8;
                out.extend_from_slice(&[r, g, 0, 255]);
            }
            out
        }
        gltf::image::Format::R16G16B16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(6) {
                let r = (u16::from_ne_bytes([chunk[0], chunk[1]]) >> 8) as u8;
                let g = (u16::from_ne_bytes([chunk[2], chunk[3]]) >> 8) as u8;
                let b = (u16::from_ne_bytes([chunk[4], chunk[5]]) >> 8) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        gltf::image::Format::R16G16B16A16 => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(8) {
                let r = (u16::from_ne_bytes([chunk[0], chunk[1]]) >> 8) as u8;
                let g = (u16::from_ne_bytes([chunk[2], chunk[3]]) >> 8) as u8;
                let b = (u16::from_ne_bytes([chunk[4], chunk[5]]) >> 8) as u8;
                let a = (u16::from_ne_bytes([chunk[6], chunk[7]]) >> 8) as u8;
                out.extend_from_slice(&[r, g, b, a]);
            }
            out
        }
        gltf::image::Format::R32G32B32FLOAT => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(12) {
                let r = f32_to_u8(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                let g = f32_to_u8(f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
                let b = f32_to_u8(f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]));
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        gltf::image::Format::R32G32B32A32FLOAT => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for chunk in img.pixels.chunks_exact(16) {
                let r = f32_to_u8(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                let g = f32_to_u8(f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
                let b = f32_to_u8(f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]));
                let a = f32_to_u8(f32::from_ne_bytes([
                    chunk[12], chunk[13], chunk[14], chunk[15],
                ]));
                out.extend_from_slice(&[r, g, b, a]);
            }
            out
        }
    };

    TextureData {
        width: img.width,
        height: img.height,
        rgba8,
        srgb,
    }
}

fn f32_to_u8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}
