// Photorealistic Human PBR Shader (Standard PBR, Pre-Integrated Skin SSS, Wet Cornea Eye, Kajiya-Kay Hair)
// 100% compatible with WebGL2 / OpenGL ES 3.0 / WebGPU / Vulkan / DX12 (no storage buffers in vertex shaders, no push constants).

const PI: f32 = 3.14159265359;

struct SceneUniform {
    view_proj: mat4x4<f32>,
    light_vp: array<mat4x4<f32>, 3>, // near the eye, around the middle of the scene, far
    camera_pos: vec4<f32>,
    key_dir: vec4<f32>,
    key_color: vec4<f32>,      // xyz = color, w = intensity
    fill_dir: vec4<f32>,
    fill_color: vec4<f32>,     // xyz = color, w = intensity
    rim_dir: vec4<f32>,        // w = light lost to fog per meter
    rim_color: vec4<f32>,      // xyz = color, w = intensity
    ambient_sky: vec4<f32>,    // xyz = sky color, w = exposure
    ambient_ground: vec4<f32>, // xyz = ground color, w = pixel size for hair
    cloud_shadow: vec4<f32>,   // corner x and z, 1 / size in x and z; zero size = no clouds, negative = does not repeat
    fire: vec4<f32>,           // place of a fire and its strength, 0 = none
    smoke_shadow: vec4<f32>,   // as cloud_shadow, for smoke
    shadow_half: vec4<f32>,    // half the width of each layer of shadows, m, 0 = not in use
    shadow_range: vec4<f32>,   // depth of each layer, m
    shadow_more: vec4<f32>,    // soft or not, spread of the sun, grass throws shadows, unused
    fire_vp: array<mat4x4<f32>, 6>,
    fire_more: vec4<f32>,      // size of the flames, nearest and farthest depth, m, and whether they throw shadows
    screen: vec4<f32>,         // whether things shade each other where they touch, unused, 1 / size of the screen
};

struct ObjectUniform {
    model: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,     // x = roughness, y = metallic, z = sss_strength, w = shader_mode
    sss_and_detail: vec4<f32>, // xyz = sss_color, w = pore_detail_scale
    extra_params: vec4<f32>,   // x = ao_strength, y = curvature_scale, z = use_skinning, w = 0.0
    bones: array<mat4x4<f32>, 64>,
};

// Bind Group 0: Scene, 3-point lights, Shadow map, Pre-integrated LUT & detail textures
@group(0) @binding(0) var<uniform> scene: SceneUniform;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var sss_lut: texture_2d<f32>;
@group(0) @binding(4) var pore_normal_tex: texture_2d<f32>;
@group(0) @binding(5) var eye_iris_tex: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var cloud_shadow_map: texture_2d<f32>;
@group(0) @binding(8) var smoke_shadow_map: texture_2d<f32>;
// The same maps again, to read depths from.
@group(0) @binding(9) var shadow_depth: texture_2d_array<f32>;
@group(0) @binding(10) var fire_map: texture_depth_2d_array;
@group(0) @binding(11) var fire_depth: texture_2d_array<f32>;
@group(0) @binding(12) var contact_map: texture_2d<f32>;

// Bind Group 1: Per-object model, material, and 64-bone skinning palette
@group(1) @binding(0) var<uniform> obj: ObjectUniform;

struct SkinnedVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_main(v: SkinnedVertexInput) -> VertexOutput {
    var local_pos = vec4<f32>(v.position, 1.0);
    var local_norm = v.normal;
    var local_tan = v.tangent.xyz;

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
            let skin_mat3 = mat3x3<f32>(
                skin_mat[0].xyz,
                skin_mat[1].xyz,
                skin_mat[2].xyz,
            );
            local_pos = skin_mat * local_pos;
            local_norm = skin_mat3 * local_norm;
            local_tan = skin_mat3 * local_tan;
        }
    }

    let world_pos = obj.model * local_pos;
    let model_mat3 = mat3x3<f32>(
        obj.model[0].xyz,
        obj.model[1].xyz,
        obj.model[2].xyz,
    );
    let world_normal = normalize(model_mat3 * local_norm);
    let raw_tan = model_mat3 * local_tan;
    let tan_len = length(raw_tan);
    let world_tan = select(vec3<f32>(1.0, 0.0, 0.0), raw_tan / tan_len, tan_len > 1e-5);

    var out: VertexOutput;
    out.clip_position = scene.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_normal;
    out.world_tangent = vec4<f32>(world_tan, v.tangent.w);
    out.uv = v.uv;
    return out;
}

// Light of the fire on a surface, before its color. Flames are as large as a person, so they light around
// corners a little. A zero normal takes light from all sides.
fn fire_light(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let open = fire_light_open(world, n);
    // Too weak to see, or facing away.
    if (open.x < 0.002) {
        return open;
    }
    return open * fire_past_shadows(world, n);
}

// The same without shadows.
fn fire_light_open(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let to = scene.fire.xyz - world;
    let d2 = dot(to, to);
    let facing = select((dot(n, to) / sqrt(max(d2, 1e-6)) + 0.25) / 1.25, 0.5, dot(n, n) < 0.01);
    return vec3<f32>(1.0, 0.42, 0.13) * (scene.fire.w * max(facing, 0.0) / (d2 + 0.12));
}

// Glow of a hot surface; `t` is thousands of kelvin. Color follows Planck's law at 610, 550 and
// 465 nm. Brightness spans far more than a screen can show, so it is compressed, keeping the
// first dull red near 800 K where people first see it.
fn incandescence(t: f32) -> vec3<f32> {
    if (t < 0.75) {
        return vec3<f32>(0.0);
    }
    let red = exp(-23.587 * (1.0 / t - 1.0 / 1.5) * 0.36);
    let green = 1.678 * exp(-2.573 / t);
    let blue = 3.886 * exp(-7.355 / t);
    return vec3<f32>(1.0, green, blue) * red * 5.0 * smoothstep(0.75, 0.95, t);
}

// --- Cook-Torrance GGX Microfacet Helpers ---

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom + 1e-6);
}

fn geometry_schlick_ggx(ndotx: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndotx / (ndotx * (1.0 - k) + k + 1e-6);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let factor = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * factor;
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let factor = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * factor;
}

fn cook_torrance_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 0.001);
    let h = normalize(l + v);
    let ndoth = max(dot(n, h), 0.0);
    let hdotv = max(dot(h, v), 0.0);

    let d = distribution_ggx(ndoth, roughness);
    let g = geometry_smith(ndotv, ndotl, roughness);
    let f = fresnel_schlick(hdotv, f0);
    return (d * g * f) / (4.0 * ndotv * ndotl + 1e-4);
}

fn eval_standard_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 0.001);
    let h = normalize(l + v);
    let ndoth = max(dot(n, h), 0.0);
    let hdotv = max(dot(h, v), 0.0);

    let d = distribution_ggx(ndoth, roughness);
    let g = geometry_smith(ndotv, ndotl, roughness);
    let f = fresnel_schlick(hdotv, f0);

    let spec = (d * g * f) / (4.0 * ndotv * ndotl + 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;
    return (diffuse + spec) * radiance * ndotl;
}

// --- Procedural Studio IBL Environment (Softboxes + Hemisphere Dome) ---

fn sample_studio_ibl(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let d = normalize(dir);
    let hemi_t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    var env = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, hemi_t);

    // Key-aligned studio softbox panel (crisp at low roughness, smooth ambient wrap at high roughness).
    let l_key = normalize(-scene.key_dir.xyz);
    let key_align = max(dot(d, l_key), 0.0);
    let key_exp = mix(42.0, 3.0, roughness);
    let key_box = pow(key_align, key_exp) * mix(1.35, 0.25, roughness);
    env += scene.key_color.rgb * scene.key_color.w * key_box * 0.42;

    // Overhead rectangular softbox strip for realistic portrait/cornea catchlights.
    let top_dir = normalize(vec3<f32>(0.15, 0.85, 0.50));
    let top_align = max(dot(d, top_dir), 0.0);
    let top_exp = mix(90.0, 4.0, roughness);
    let top_box = pow(top_align, top_exp) * mix(1.6, 0.22, roughness);
    env += vec3<f32>(1.0, 0.98, 0.95) * top_box * 0.55;

    // Fill bounce card & rim kicker reflection.
    let l_fill = normalize(-scene.fill_dir.xyz);
    let fill_align = max(dot(d, l_fill), 0.0);
    env += scene.fill_color.rgb * scene.fill_color.w * pow(fill_align, mix(18.0, 2.5, roughness)) * 0.22;

    let l_rim = normalize(-scene.rim_dir.xyz);
    let rim_align = max(dot(d, l_rim), 0.0);
    env += scene.rim_color.rgb * scene.rim_color.w * pow(rim_align, mix(28.0, 3.5, roughness)) * 0.28;

    return env;
}

// --- Pre-Integrated Skin Light Evaluation (SSS LUT + Dual-Lobe Specular) ---

fn eval_skin_light(
    n_geom: vec3<f32>,
    n_detail: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    skin_rough: f32,
    curvature: f32,
    sss_strength: f32,
    sss_color: vec3<f32>,
    shadow_factor: f32,
) -> vec3<f32> {
    let ndotl_geom = dot(n_geom, l);
    let ndotl_detail = max(dot(n_detail, l), 0.0);

    // Sample pre-integrated skin scattering curve (X = NdotL*0.5+0.5, Y = curvature).
    let lut_u = clamp(ndotl_geom * 0.5 + 0.5, 0.005, 0.995);
    let lut_v = clamp(curvature, 0.005, 0.995);
    let sss_irrad = textureSampleLevel(sss_lut, linear_sampler, vec2<f32>(lut_u, lut_v), 0.0).rgb;

    // Tint the subsurface scatter wrap subtly with per-material sss_color while keeping lit areas true.
    let wrap_mask = clamp(1.0 - max(ndotl_geom, 0.0), 0.0, 1.0);
    let sss_tinted = sss_irrad * mix(vec3<f32>(1.0), sss_color * 1.45, wrap_mask * sss_strength * 0.55);

    // Blend between crisp micro-normal Lambertian and smooth Pre-Integrated SSS.
    let diffuse_irrad = mix(vec3<f32>(ndotl_detail), sss_tinted, sss_strength);

    // Soften shadows slightly inside translucent skin so shadows keep warm dermal bounce.
    let skin_shadow = mix(shadow_factor, clamp(shadow_factor + 0.14 * sss_strength, 0.0, 1.0), 0.25);

    // Subtle back-lit translucency for ears/nose/rim light.
    let trans_dir = normalize(l + n_geom * 0.45);
    let back_scatter = pow(clamp(dot(v, -trans_dir), 0.0, 1.0), 3.0) * sss_strength * 0.22;
    let diffuse = (albedo / PI) * (diffuse_irrad * skin_shadow + sss_color * back_scatter * (0.35 + 0.65 * shadow_factor));

    // Dual-Lobe Skin Specular (F0 = 0.028 for human epidermis IOR ~1.40):
    // Lobe 1: broad dry skin specular; Lobe 2: sharper oily sebum sheen.
    let f0_skin = vec3<f32>(0.028);
    let rough_lobe1 = clamp(skin_rough, 0.24, 0.88);
    let rough_lobe2 = clamp(skin_rough * 0.58, 0.16, 0.50);
    let spec1 = cook_torrance_spec(n_detail, v, l, rough_lobe1, f0_skin);
    let spec2 = cook_torrance_spec(n_detail, v, l, rough_lobe2, f0_skin);
    let spec = (spec1 * 0.80 + spec2 * 0.20) * ndotl_detail * shadow_factor;

    return (diffuse + spec) * radiance;
}

// --- Kajiya-Kay / Marschner-Lite Anisotropic Hair Helpers ---

fn shift_tangent(t: vec3<f32>, n: vec3<f32>, shift: f32) -> vec3<f32> {
    return normalize(t + n * shift);
}

fn kajiya_kay_spec(t_shifted: vec3<f32>, v: vec3<f32>, l: vec3<f32>, exponent: f32) -> f32 {
    let h = normalize(l + v);
    let tdoth = dot(t_shifted, h);
    let sin_th = sqrt(max(0.0, 1.0 - tdoth * tdoth));
    let dir_atten = smoothstep(-1.0, 0.0, tdoth);
    return dir_atten * pow(sin_th, exponent);
}

fn eval_hair_light(
    n: vec3<f32>,
    t1: vec3<f32>,
    t2: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    shadow_factor: f32,
) -> vec3<f32> {
    // Wrapped Marschner-lite multi-scatter diffuse so hair retains richness in shadow.
    let ndotl_wrap = clamp((dot(n, l) + 0.45) / 1.45, 0.0, 1.0);
    let diffuse = (albedo / PI) * pow(ndotl_wrap, 1.15) * (0.25 + 0.75 * shadow_factor);

    let ndotl_vis = smoothstep(-0.15, 0.35, dot(n, l)) * shadow_factor;
    let exp1 = mix(220.0, 42.0, roughness);
    let exp2 = mix(85.0, 16.0, roughness);

    // Primary cuticle highlight (neutral cool-white) + secondary internal transmitted sheen (hair-tinted).
    let spec_primary = kajiya_kay_spec(t1, v, l, exp1) * 0.32 * vec3<f32>(0.96, 0.96, 1.0);
    let spec_secondary = kajiya_kay_spec(t2, v, l, exp2) * 0.42 * mix(albedo, vec3<f32>(1.0), 0.25);

    return (diffuse + (spec_primary + spec_secondary) * ndotl_vis) * radiance;
}

// --- ACES Filmic Tone Mapping (Narkowicz 2015) ---

// Share of sunlight that clouds let through. Samples in every case, as WebGL2 likes it.
fn cloud_light(p: vec3<f32>) -> f32 {
    let uv = (p.xz - scene.cloud_shadow.xy) * abs(scene.cloud_shadow.zw);
    let light = textureSampleLevel(cloud_shadow_map, linear_sampler, uv, 0.0).r;
    // The map of a sky repeats; that of smoke (negative) ends at its edge.
    let away = abs(uv - vec2<f32>(0.5));
    let past = scene.cloud_shadow.z < 0.0 && max(away.x, away.y) > 0.49;
    return select(light, 1.0, past || scene.cloud_shadow.z == 0.0) * smoke_light(p);
}

// The same for smoke.
fn smoke_light(p: vec3<f32>) -> f32 {
    let uv = (p.xz - scene.smoke_shadow.xy) * abs(scene.smoke_shadow.zw);
    let light = textureSampleLevel(smoke_shadow_map, linear_sampler, uv, 0.0).r;
    let away = abs(uv - vec2<f32>(0.5));
    return select(light, 1.0, max(away.x, away.y) > 0.49 || scene.smoke_shadow.z == 0.0);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    pixel = in.clip_position.xy;
    // 1. Reconstruct orthonormal TBN frame (safe fallback for degenerate tangents).
    let n_geom = normalize(in.world_normal);
    let t_raw = in.world_tangent.xyz - n_geom * dot(in.world_tangent.xyz, n_geom);
    let t_len = length(t_raw);
    var t_vec: vec3<f32>;
    if (t_len > 1e-4) {
        t_vec = t_raw / t_len;
    } else {
        let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n_geom.y) < 0.99);
        t_vec = normalize(cross(up_ref, n_geom));
    }
    let handedness = select(-1.0, 1.0, in.world_tangent.w >= 0.0);
    let b_vec = normalize(cross(n_geom, t_vec)) * handedness;

    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let l_key = normalize(-scene.key_dir.xyz);
    let l_fill = normalize(-scene.fill_dir.xyz);
    let l_rim = normalize(-scene.rim_dir.xyz);

    let key_rad = scene.key_color.rgb * scene.key_color.w;
    let fill_rad = scene.fill_color.rgb * scene.fill_color.w;
    let rim_rad = scene.rim_color.rgb * scene.rim_color.w;

    // Screen-space derivatives computed in uniform control flow for skin curvature estimation.
    let dn_len = length(fwidth(n_geom));
    let dp_len = max(length(fwidth(in.world_pos)), 1e-4);
    // The pore map has no mips: fade it out once a texel is smaller than a pixel.
    let pore_texels = length(fwidth(in.uv)) * max(obj.sss_and_detail.w, 0.01) * 256.0;
    let pore_fade = clamp(1.6 / max(pore_texels, 1e-3), 0.0, 1.0);

    // 2. Sunlight past things, clouds and smoke.
    let key_shadow = sun_past_shadows(n_geom, in.world_pos);

    // Unpack material parameters.
    let albedo = obj.base_color.rgb;
    let alpha = obj.base_color.a;
    let roughness = clamp(obj.pbr_params.x, 0.04, 1.0);
    let metallic = clamp(obj.pbr_params.y, 0.0, 1.0);
    let sss_strength = clamp(obj.pbr_params.z, 0.0, 1.0);
    let shader_mode = u32(obj.pbr_params.w + 0.5);

    let sss_color = obj.sss_and_detail.rgb;
    let pore_detail_scale = max(obj.sss_and_detail.w, 0.01);
    let ao_strength = clamp(obj.extra_params.x, 0.0, 1.0);
    let curvature_scale = max(obj.extra_params.y, 0.01);

    // Soft hemisphere cavity AO approximation.
    let hemi_ao = mix(1.0, clamp(0.65 + 0.35 * (n_geom.y * 0.5 + 0.5), 0.55, 1.0), ao_strength) * contact();

    var lit = vec3<f32>(0.0);

    if (shader_mode == 1u) {
        // =====================================================================
        // MODE 1: HUMAN SKIN (Pre-Integrated SSS + Pore Normals + Dual-Lobe Spec)
        // =====================================================================
        // |tangent.w| - 1 carries an optional blood-flow tint (lips, cheeks, nose).
        let redness = clamp(abs(in.world_tangent.w) - 1.0, 0.0, 1.0);
        let albedo = mix(obj.base_color.rgb, obj.base_color.rgb * vec3<f32>(0.80, 0.52, 0.55), redness);
        let roughness = mix(roughness, roughness * 0.80, redness);
        let pore_uv = in.uv * pore_detail_scale;
        let pore_sample = textureSampleLevel(pore_normal_tex, linear_sampler, pore_uv, 0.0);
        var tn = pore_sample.xyz * 2.0 - 1.0;
        tn = normalize(vec3<f32>(tn.xy * 0.45 * pore_fade * pore_fade, max(tn.z, 0.2)));
        let n_detail = normalize(t_vec * tn.x + b_vec * tn.y + n_geom * tn.z);

        // Lost pore normals are folded into roughness, or distant skin turns to plastic.
        let skin_rough = clamp(roughness + 0.12 * (1.0 - pore_fade) + (pore_sample.a - 0.5) * 0.18 * pore_fade, 0.16, 0.90);
        let curvature = clamp((dn_len / dp_len) * 0.065 * curvature_scale, 0.08, 0.96);

        // Key (shadowed), Fill, and Rim lights with Pre-Integrated SSS + Dual-Lobe Specular.
        lit += eval_skin_light(
            n_geom, n_detail, v, l_key, key_rad, albedo, skin_rough, curvature, sss_strength, sss_color, key_shadow
        );
        lit += eval_skin_light(
            n_geom, n_detail, v, l_fill, fill_rad, albedo, skin_rough, curvature, sss_strength, sss_color, 1.0
        );
        lit += eval_skin_light(
            n_geom, n_detail, v, l_rim, rim_rad, albedo, skin_rough, curvature, sss_strength, sss_color, 1.0
        );

        // Pore-valley cavity AO + warm dermal IBL bounce + studio specular reflection.
        let pore_ao = mix(1.0, 0.80 + 0.20 * pore_sample.a, ao_strength);
        let skin_ao = hemi_ao * pore_ao;
        let irr = sample_studio_ibl(n_geom, 0.88);
        let refl = sample_studio_ibl(reflect(-v, n_detail), skin_rough);
        let ndotv = max(dot(n_detail, v), 0.001);
        let f_env = fresnel_schlick_roughness(ndotv, vec3<f32>(0.028), skin_rough);
        let dermal_ambient = albedo * irr * mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.98, 0.95), sss_strength * 0.5);
        lit += (dermal_ambient * (vec3<f32>(1.0) - f_env) + refl * f_env * 0.85) * skin_ao;
    } else if (shader_mode == 2u) {
        // =====================================================================
        // MODE 2: HUMAN EYE (Cornea Parallax Refraction + Wet Clearcoat + Catchlights)
        // =====================================================================
        let uv_c = in.uv - vec2<f32>(0.5);
        let dist_c = length(uv_c);
        let iris_mask = 1.0 - smoothstep(0.26, 0.30, dist_c);

        // Cornea dome parallax refraction in tangent space (IOR ~ 1.376).
        let v_ts = vec3<f32>(dot(v, t_vec), dot(v, b_vec), max(dot(v, n_geom), 0.15));
        let norm_r = min(dist_c / 0.295, 1.0);
        let dome_height = sqrt(max(0.0, 1.0 - norm_r * norm_r)) * 0.055;
        let refracted_uv = clamp(
            in.uv - (v_ts.xy / (v_ts.z + 0.35)) * dome_height * iris_mask,
            vec2<f32>(0.005),
            vec2<f32>(0.995),
        );
        let eye_tex = textureSampleLevel(eye_iris_tex, linear_sampler, refracted_uv, 0.0).rgb;
        let eye_albedo = eye_tex * albedo;

        // Subtle concave iris bowl caustic illumination + warm sclera SSS.
        let sclera_mask = 1.0 - iris_mask;
        let iris_caustic = 1.0 + 0.22 * iris_mask * max(dot(normalize(-vec3<f32>(uv_c, 0.25)), vec3<f32>(dot(l_key, t_vec), dot(l_key, b_vec), dot(l_key, n_geom))), 0.0);

        let ndotl_k = dot(n_geom, l_key);
        let sclera_sss_k = textureSampleLevel(
            sss_lut, linear_sampler, vec2<f32>(clamp(ndotl_k * 0.5 + 0.5, 0.005, 0.995), 0.35), 0.0
        ).rgb;
        let diff_k = mix(vec3<f32>(max(ndotl_k, 0.0)) * iris_caustic, sclera_sss_k * mix(vec3<f32>(1.0), sss_color * 1.25, 0.20), sclera_mask);

        let ndotl_f = max(dot(n_geom, l_fill), 0.0);
        let ndotl_r = max(dot(n_geom, l_rim), 0.0);

        let eye_diffuse = (eye_albedo / PI) * (
            diff_k * key_rad * (0.25 + 0.75 * key_shadow) +
            vec3<f32>(ndotl_f) * fill_rad +
            vec3<f32>(ndotl_r) * rim_rad * 0.6
        );

        // Crisp wet cornea clearcoat specular (roughness = 0.04) across all lights.
        let f0_cornea = vec3<f32>(0.032);
        let cornea_rough = mix(0.08, 0.04, iris_mask);
        let spec_k = cook_torrance_spec(n_geom, v, l_key, cornea_rough, f0_cornea) * max(ndotl_k, 0.0) * key_shadow * key_rad;
        let spec_f = cook_torrance_spec(n_geom, v, l_fill, cornea_rough, f0_cornea) * ndotl_f * fill_rad;
        let spec_r = cook_torrance_spec(n_geom, v, l_rim, cornea_rough, f0_cornea) * ndotl_r * rim_rad;

        // Studio softbox catchlights reflected in the wet cornea.
        let r_dir = reflect(-v, n_geom);
        let ndotv = max(dot(n_geom, v), 0.001);
        let f_cornea = fresnel_schlick(ndotv, f0_cornea);
        let catchlight = sample_studio_ibl(r_dir, 0.035) * (f_cornea * 1.45 + vec3<f32>(0.04) * iris_mask);
        let ambient_eye = eye_albedo * sample_studio_ibl(n_geom, 0.90) * hemi_ao;
        // Shade cast by the upper lid and lashes.
        let lid_ao = mix(0.38, 1.0, smoothstep(0.24, 0.03, uv_c.y));

        lit = (eye_diffuse + ambient_eye) * lid_ao + spec_k + spec_f + spec_r + catchlight;
    } else if (shader_mode == 3u) {
        // =====================================================================
        // MODE 3: HUMAN HAIR (Anisotropic Kajiya-Kay / Marschner-Lite Dual-Shift)
        // =====================================================================
        // High-frequency procedural strand jitter breaks up specular ribbon into individual fibers.
        let strand_noise = sin(in.uv.x * 190.0 + sin(in.uv.y * 32.0) * 1.4) * 0.5
                         + sin(in.uv.x * 410.0 - in.uv.y * 14.0) * 0.3;
        let strand_dir = normalize(b_vec);
        let t1 = shift_tangent(strand_dir, n_geom, -0.08 + strand_noise * 0.055);
        let t2 = shift_tangent(strand_dir, n_geom,  0.14 + strand_noise * 0.085);

        lit += eval_hair_light(n_geom, t1, t2, v, l_key, key_rad, albedo, roughness, key_shadow);
        lit += eval_hair_light(n_geom, t1, t2, v, l_fill, fill_rad, albedo, roughness, 1.0);
        lit += eval_hair_light(n_geom, t1, t2, v, l_rim, rim_rad, albedo, roughness, 1.0);

        // Soft ambient + Fresnel grazing hair sheen.
        let ndotv = max(dot(n_geom, v), 0.0);
        let grazing = pow(1.0 - ndotv, 4.0) * 0.22;
        let irr = sample_studio_ibl(n_geom, 0.85);
        lit += (albedo * irr + (albedo * 0.5 + vec3<f32>(0.5)) * scene.rim_color.rgb * grazing) * hemi_ao;
    } else {
        // =====================================================================
        // MODE 0: STANDARD PBR (Cook-Torrance GGX + Procedural Studio IBL)
        // =====================================================================
        let f0 = mix(vec3<f32>(0.04), albedo, metallic);

        lit += eval_standard_light(n_geom, v, l_key, key_rad * key_shadow, albedo, roughness, metallic, f0);
        lit += eval_standard_light(n_geom, v, l_fill, fill_rad, albedo, roughness, metallic, f0);
        lit += eval_standard_light(n_geom, v, l_rim, rim_rad, albedo, roughness, metallic, f0);

        let ndotv = max(dot(n_geom, v), 0.001);
        let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
        let irr = sample_studio_ibl(n_geom, 0.92);
        let refl = sample_studio_ibl(reflect(-v, n_geom), roughness);
        lit += (kd_ibl * albedo * irr + refl * f_ibl) * hemi_ao;
        if (shader_mode == 7u) {
            lit += incandescence(in.uv.x);
        }
    }

    // 3. ACES Filmic Tone Mapping (linear output to sRGB swapchain).
    let exposure = max(scene.ambient_sky.w, 0.05);
    lit += albedo * fire_light(in.world_pos, n_geom);
    // Fog glows with the light of the sky and some of the sun.
    let seen = exp(-scene.rim_dir.w * length(scene.camera_pos.xyz - in.world_pos));
    let fog = (scene.ambient_sky.rgb + scene.key_color.rgb * (scene.key_color.w * 0.08)) * (0.3 + 0.7 * cloud_light(scene.camera_pos.xyz));
    let mapped = aces_filmic(mix(fog, max(lit, vec3<f32>(0.0)), seen) * exposure);
    return vec4<f32>(mapped, alpha);
}
