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
