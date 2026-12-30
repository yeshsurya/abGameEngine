//! Cross-platform asset loading, image decoding, and glTF 2.0 / GLB scene importing.

pub mod gltf_loader;
pub mod io;
pub mod texture;

pub use gltf_loader::{
    compute_tangents, load_glb_bytes, KeyframeTrackData, LoadedAnimation, LoadedGltfScene,
    LoadedJoint, LoadedMaterial, LoadedMesh, LoadedSkeleton, MeshVertex, MorphTargetDelta,
};
pub use io::{AssetError, AssetSource, FileSystemSource, MemoryAssetSource};
pub use texture::{decode_image_bytes, solid_rgba_texture, TextureData};

#[cfg(test)]
mod tests {
    use ab_math::Vec3;

    use super::*;

    #[test]
    fn memory_asset_source_loads_and_errors() {
        let mut source = MemoryAssetSource::new();
        assert!(source.is_empty());

        source.insert("models/hero.glb", vec![1, 2, 3, 4]);
        assert_eq!(source.len(), 1);
        assert!(source.contains("models/hero.glb"));

        let bytes = source
            .load_bytes("models/hero.glb")
            .expect("existing asset should load");
        assert_eq!(bytes, vec![1, 2, 3, 4]);

        let err = source
            .load_bytes("models/missing.glb")
            .expect_err("missing asset should fail");
        assert_eq!(err, AssetError::NotFound);
    }

    #[test]
    fn compute_tangents_generates_orthonormal_basis() {
        let mut vertices = vec![
            MeshVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [0.0, 0.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            MeshVertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [1.0, 0.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            MeshVertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0; 4],
                uv: [0.0, 1.0],
                joints: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
        ];
        let indices = [0u32, 1, 2];

        compute_tangents(&mut vertices, &indices);

        for v in &vertices {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let w = v.tangent[3];

            assert!((t.length() - 1.0).abs() < 1e-5, "tangent must be unit length");
            assert!(n.dot(t).abs() < 1e-5, "tangent must be orthogonal to normal");
            assert!((w.abs() - 1.0).abs() < 1e-5, "handedness must be +/-1");

            let b = n.cross(t) * w;
            assert!((b.length() - 1.0).abs() < 1e-5, "bitangent must be unit length");
            assert!((t - Vec3::X).length() < 1e-5);
            assert!((b - Vec3::Y).length() < 1e-5);
        }
    }

    #[test]
    fn minimal_glb_binary_parses_mesh_and_bounds() {
        let mut bin = Vec::new();
        // Positions: 3 * VEC3 f32 (36 bytes, offset 0)
        for p in [[0.0_f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // Normals: 3 * VEC3 f32 (36 bytes, offset 36)
        for n in [[0.0_f32, 0.0, 1.0]; 3] {
            for c in n {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // UVs: 3 * VEC2 f32 (24 bytes, offset 72)
        for uv in [[0.0_f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // Indices: 3 * u16 (6 bytes, offset 96)
        for idx in [0u16, 1, 2] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = format!(
            concat!(
                r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"#,
                r#""nodes":[{{"mesh":0}}],"#,
                r#""meshes":[{{"name":"test_triangle","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}],"#,
                r#""buffers":[{{"byteLength":{}}}],"#,
                r#""bufferViews":["#,
                r#"{{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":36,"byteLength":36,"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":72,"byteLength":24,"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":96,"byteLength":6,"target":34963}}"#,
                r#"],"#,
                r#""accessors":["#,
                r#"{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0.0,0.0,0.0],"max":[2.0,3.0,0.0]}},"#,
                r#"{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},"#,
                r#"{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},"#,
                r#"{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}"#,
                r#"]}}"#
            ),
            bin.len()
        );
        let mut json_bytes = json.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_length = (12 + 8 + json_bytes.len() + 8 + bin.len()) as u32;
        let mut glb = Vec::with_capacity(total_length as usize);
        // GLB header: magic ("glTF"), version (2), total length
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&total_length.to_le_bytes());
        // JSON chunk
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        // BIN chunk
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let scene = load_glb_bytes(&glb).expect("minimal GLB should parse");
        assert_eq!(scene.meshes.len(), 1);

        let mesh = &scene.meshes[0];
        assert_eq!(mesh.name, "test_triangle");
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert!((mesh.bounds.min - Vec3::new(0.0, 0.0, 0.0)).length() < 1e-5);
        assert!((mesh.bounds.max - Vec3::new(2.0, 3.0, 0.0)).length() < 1e-5);

        for v in &mesh.vertices {
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t - Vec3::X).length() < 1e-5);
            assert!((v.tangent[3] - 1.0).abs() < 1e-5);
            assert_eq!(v.joints, [0, 0, 0, 0]);
            assert_eq!(v.weights, [1.0, 0.0, 0.0, 0.0]);
        }
    }
}
