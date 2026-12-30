
// Debug shapes drawn without depth testing (appended to human_pbr.wgsl).

struct OverlayVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_overlay(v: SkinnedVertexInput) -> OverlayVertexOutput {
    let world = obj.model * vec4<f32>(v.position, 1.0);
    var out: OverlayVertexOutput;
    out.clip_position = scene.view_proj * world;
    out.world_pos = world.xyz;
    out.normal = (obj.model * vec4<f32>(v.normal, 0.0)).xyz;
    out.color = v.tangent.xyz;
    return out;
}

@fragment
fn fs_overlay(in: OverlayVertexOutput) -> @location(0) vec4<f32> {
    let view = normalize(scene.camera_pos.xyz - in.world_pos);
    let facing = clamp(dot(normalize(in.normal), view), 0.0, 1.0);
    return vec4<f32>(in.color * (0.30 + 0.70 * facing), 1.0);
}
