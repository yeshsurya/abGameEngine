// Depth-only shadow map pass with 4-bone GPU skinning.
// WebGL2 / OpenGL ES 3.0 / WebGPU / Vulkan / DX12 compatible (uniform buffers only).

struct ObjectUniform {
    model: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,     // x=roughness, y=metallic, z=sss_strength, w=shader_mode
    sss_and_detail: vec4<f32>, // xyz=sss_color, w=pore_detail_scale
    extra_params: vec4<f32>,   // x=ao_strength, y=curvature_scale, z=use_skinning, w=0.0
    bones: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0)
var<uniform> light_vp: mat4x4<f32>;

@group(1) @binding(0)
var<uniform> obj: ObjectUniform;

struct SkinnedVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

@vertex
fn vs_shadow(v: SkinnedVertexInput) -> @builtin(position) vec4<f32> {
    var local_pos = vec4<f32>(v.position, 1.0);

    if (obj.extra_params.z > 0.5) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        if (w_sum > 1e-4) {
            let w = v.weights / w_sum;
            let j0 = min(v.joints.x, 63u);
            let j1 = min(v.joints.y, 63u);
            let j2 = min(v.joints.z, 63u);
            let j3 = min(v.joints.w, 63u);
            let skin_mat =
                obj.bones[j0] * w.x +
                obj.bones[j1] * w.y +
                obj.bones[j2] * w.z +
                obj.bones[j3] * w.w;
            local_pos = skin_mat * local_pos;
        }
    }

    let world_pos = obj.model * local_pos;
    return light_vp * world_pos;
}

// Strand hair: expands each centerline into a ribbon facing the light (see `hair.rs`).
@vertex
fn vs_shadow_hair(v: SkinnedVertexInput) -> @builtin(position) vec4<f32> {
    var local_pos = vec4<f32>(v.position, 1.0);
    var local_dir = vec4<f32>(v.tangent.xyz, 0.0);

    if (obj.extra_params.z > 0.5) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        let w = v.weights / max(w_sum, 1e-4);
        let skin_mat =
            obj.bones[min(v.joints.x, 63u)] * w.x +
            obj.bones[min(v.joints.y, 63u)] * w.y +
            obj.bones[min(v.joints.z, 63u)] * w.z +
            obj.bones[min(v.joints.w, 63u)] * w.w;
        local_pos = skin_mat * local_pos;
        local_dir = skin_mat * local_dir;
    }

    let center = (obj.model * local_pos).xyz;
    let dir = (obj.model * local_dir).xyz;
    let light_axis = vec3<f32>(light_vp[0].z, light_vp[1].z, light_vp[2].z);
    let across = cross(dir, light_axis);
    let across_len = length(across);
    let side = select(vec3<f32>(1.0, 0.0, 0.0), across / across_len, across_len > 1e-6);
    // Only half the strands are drawn into the shadow map, so each one casts double width.
    return light_vp * vec4<f32>(center + side * v.tangent.w * 2.0, 1.0);
}

// Leaves of trees; must fold and drop as in `plants.wgsl`.
@vertex
fn vs_shadow_leaf(v: SkinnedVertexInput) -> @builtin(position) vec4<f32> {
    let grown = step(v.tangent.w, obj.pbr_params.z) * obj.pbr_params.y;
    let local = vec4<f32>(v.position + v.tangent.xyz * (1.0 - grown), 1.0);
    if (obj.extra_params.z < 0.5) {
        return light_vp * obj.model * local;
    }
    let m = obj.bones[min(v.joints.x, 63u)] * v.weights.x + obj.bones[min(v.joints.y, 63u)] * v.weights.y;
    return light_vp * obj.model * m * local;
}
