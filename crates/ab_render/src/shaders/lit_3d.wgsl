// Lit 3D PBR-lite shader (WebGL2, WebGPU, Vulkan, DX12, OpenGL ES 3.0 compatible)

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct InstanceInput {
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
    @location(7) color: vec4<f32>,
    @location(8) mat_params: vec4<f32>, // x = roughness, y = metallic
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) mat_params: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(v.position, 1.0);

    // Transform normal using upper-left 3x3 (valid for uniform scale / rigid transforms)
    let normal_mat = mat3x3<f32>(inst.model_0.xyz, inst.model_1.xyz, inst.model_2.xyz);
    let world_normal = normalize(normal_mat * v.normal);

    var out: VertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_normal;
    out.color = inst.color;
    out.mat_params = inst.mat_params;
    out.uv = v.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(-camera.sun_dir.xyz);
    let v = normalize(camera.camera_pos.xyz - in.world_pos);
    let h = normalize(l + v);

    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);

    // Hemisphere ambient (sky blue above, warm ground bounce below)
    let sky_color = vec3<f32>(0.24, 0.30, 0.42);
    let ground_color = vec3<f32>(0.12, 0.11, 0.14);
    let hemi = mix(ground_color, sky_color, n.y * 0.5 + 0.5);

    let roughness = clamp(in.mat_params.x, 0.08, 1.0);
    let metallic = clamp(in.mat_params.y, 0.0, 1.0);
    let shininess = mix(96.0, 8.0, roughness);

    let diffuse = in.color.rgb * camera.sun_color.rgb * ndotl;
    let spec_strength = mix(0.25, 0.85, metallic) * (1.0 - roughness * 0.7);
    let spec_tint = mix(vec3<f32>(1.0), in.color.rgb, metallic);
    let specular = spec_tint * camera.sun_color.rgb * pow(ndoth, shininess) * spec_strength * step(0.0, ndotl);

    // Subtle rim light for crisp 3D silhouette readability on mobile screens
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.18 * sky_color;

    var lit = in.color.rgb * hemi + diffuse + specular + rim;

    // Gentle distance fog for spatial depth
    let dist = length(camera.camera_pos.xyz - in.world_pos);
    let fog = clamp((dist - 18.0) / 55.0, 0.0, 1.0);
    let fog_color = vec3<f32>(0.06, 0.08, 0.13);
    lit = mix(lit, fog_color, fog * 0.75);

    return vec4<f32>(lit, in.color.a);
}
