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

struct Light {
    vp: mat4x4<f32>,
    // Size of a spot of the map, m.
    more: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> light: Light;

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
    return light.vp * world_pos;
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
    let light_axis = vec3<f32>(light.vp[0].z, light.vp[1].z, light.vp[2].z);
    let across = cross(dir, light_axis);
    let across_len = length(across);
    let side = select(vec3<f32>(1.0, 0.0, 0.0), across / across_len, across_len > 1e-6);
    // Only half the strands are drawn into the shadow map, so each one casts double width.
    return light.vp * vec4<f32>(center + side * v.tangent.w * 2.0, 1.0);
}

// Leaves of trees; must fold and drop as in `plants.wgsl`.
@vertex
fn vs_shadow_leaf(v: SkinnedVertexInput) -> @builtin(position) vec4<f32> {
    let grown = step(v.tangent.w, obj.pbr_params.z) * obj.pbr_params.y;
    let local = vec4<f32>(v.position + v.tangent.xyz * (1.0 - grown), 1.0);
    if (obj.extra_params.z < 0.5) {
        return light.vp * obj.model * local;
    }
    let m = obj.bones[min(v.joints.x, 63u)] * v.weights.x + obj.bones[min(v.joints.y, 63u)] * v.weights.y;
    return light.vp * obj.model * m * local;
}

fn stand(i: i32, k: i32) -> vec4<f32> {
    let c = clamp(i, 0, 15) + clamp(k, 0, 15) * 16;
    let m = obj.bones[c / 4];
    let r = c % 4;
    if (r == 0) { return m[0]; }
    if (r == 1) { return m[1]; }
    if (r == 2) { return m[2]; }
    return m[3];
}

// Blades of grass; must bend as in `plants.wgsl`.
@vertex
fn vs_shadow_grass(v: SkinnedVertexInput) -> @builtin(position) vec4<f32> {
    let size = max(obj.extra_params.y, 0.01);
    let g = vec2<f32>(v.position.x, v.position.z) / size * 15.0;
    let c = vec2<i32>(floor(g));
    let t = g - floor(g);
    let s = mix(mix(stand(c.x, c.y), stand(c.x + 1, c.y), t.x), mix(stand(c.x, c.y + 1), stand(c.x + 1, c.y + 1), t.x), t.y);
    let up = v.position.y;
    let time = obj.extra_params.x;
    let long = s.w * v.uv.y;
    let facing = vec2<f32>(v.normal.x, v.normal.z);
    let tremble = sin(time * (5.0 + 3.0 * v.tangent.x) + v.tangent.y) * 0.10 * min(length(s.xy), 1.0);
    let lean = s.xy * (0.75 + 0.5 * v.tangent.x) + facing * (v.normal.y * (1.0 - 0.6 * s.z) + tremble);
    let angle = clamp(length(lean) * 1.45, 0.001, 2.3);
    let toward = lean / max(length(lean), 1e-5);
    let along = long / angle * (1.0 - cos(angle * up));
    let high = long / angle * sin(angle * up);
    let root = (obj.model * vec4<f32>(v.position.x, 0.0, v.position.z, 1.0)).xyz;
    var p = root + vec3<f32>(toward.x * along, max(high, 0.01 * up), toward.y * along);
    let rise = vec3<f32>(toward.x * sin(angle * up), cos(angle * up), toward.y * sin(angle * up));
    let to_light = normalize(vec3<f32>(light.vp[0].z, light.vp[1].z, light.vp[2].z));
    let side = normalize(cross(rise, to_light) + vec3<f32>(1e-4, 0.0, 0.0));
    // Blades thinner than a spot of the map would flicker: fewer and wider ones shade as much.
    let drawn = max(v.tangent.z, 0.55 * light.more.x);
    // Stubs of trodden grass shade nothing.
    if (long < 0.05 || fract(v.tangent.y * 7.31) > v.tangent.z / drawn) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    p += side * v.tangent.w * drawn * (1.0 - up * up * 0.92);
    return light.vp * vec4<f32>(p, 1.0);
}
