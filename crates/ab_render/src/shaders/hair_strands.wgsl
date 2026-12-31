// Strand hair (appended to human_pbr.wgsl, sharing its uniforms, studio IBL and tone mapping).
//
// Fiber scattering follows the real-time approximation of the Marschner model in
// B. Karis, "Physically Based Hair Shading in Unreal" (SIGGRAPH 2016): R, TT and TRT lobes plus a
// cheap multiple-scattering term.

struct HairVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) volume_normal: vec3<f32>,
    @location(2) strand_dir: vec3<f32>,
    @location(3) shadow_pos: vec3<f32>,
    // x = seed, y = occlusion, z = root-to-tip, w = coverage
    @location(4) params: vec4<f32>,
};

@vertex
fn vs_hair(v: SkinnedVertexInput) -> HairVertexOutput {
    var local_pos = vec4<f32>(v.position, 1.0);
    var local_norm = v.normal;
    var local_dir = v.tangent.xyz;

    if (obj.extra_params.z > 0.5) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        let w = v.weights / max(w_sum, 1e-4);
        let skin_mat =
            obj.bones[min(v.joints.x, 63u)] * w.x +
            obj.bones[min(v.joints.y, 63u)] * w.y +
            obj.bones[min(v.joints.z, 63u)] * w.z +
            obj.bones[min(v.joints.w, 63u)] * w.w;
        local_pos = skin_mat * local_pos;
        local_norm = (skin_mat * vec4<f32>(local_norm, 0.0)).xyz;
        local_dir = (skin_mat * vec4<f32>(local_dir, 0.0)).xyz;
    }

    var center = (obj.model * local_pos).xyz;
    let normal = normalize((obj.model * vec4<f32>(local_norm, 0.0)).xyz);
    let dir = normalize((obj.model * vec4<f32>(local_dir, 0.0)).xyz);

    let to_eye = scene.camera_pos.xyz - center;
    let dist = length(to_eye);
    let across = cross(dir, to_eye);
    let across_len = length(across);
    let side = select(vec3<f32>(1.0, 0.0, 0.0), across / across_len, across_len > 1e-5);

    // Never let a strand get thinner than MSAA can resolve: hold the width and fade coverage.
    let half_width = abs(v.tangent.w);
    let min_half_width = 0.36 * dist * scene.ambient_ground.w;
    let drawn = max(half_width, min_half_width);
    center += side * drawn * sign(v.tangent.w);

    let occlusion = floor(v.uv.x) / 255.0;
    var out: HairVertexOutput;
    out.clip_position = scene.view_proj * vec4<f32>(center, 1.0);
    out.world_pos = center;
    out.volume_normal = normal;
    out.strand_dir = dir;
    out.shadow_pos = (scene.light_vp[1] * vec4<f32>(center + normal * 0.002, 1.0)).xyz;
    out.params = vec4<f32>(fract(v.uv.x), occlusion, v.uv.y, clamp(half_width / drawn, 0.0, 1.0));
    return out;
}

fn hair_gauss(b: f32, theta: f32) -> f32 {
    return exp(-0.5 * theta * theta / (b * b)) / (2.50662827 * b);
}

fn hair_fresnel(cos_theta: f32) -> f32 {
    // Keratin, IOR 1.55.
    return 0.0465 + 0.9535 * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Returns scattering already multiplied by the cosine term. `shadow` is hair-volume transmittance.
fn hair_scatter(
    t: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    base: vec3<f32>,
    roughness: f32,
    tilt: f32,
    shadow: f32,
) -> vec3<f32> {
    let vol = dot(v, l);
    let sin_l = clamp(dot(t, l), -1.0, 1.0);
    let sin_v = clamp(dot(t, v), -1.0, 1.0);
    let cos_d = max(cos(0.5 * abs(asin(sin_v) - asin(sin_l))), 0.05);

    let lp = l - sin_l * t;
    let vp = v - sin_v * t;
    let cos_phi = dot(lp, vp) / sqrt(dot(lp, lp) * dot(vp, vp) + 1e-4);
    let cos_half_phi = sqrt(clamp(0.5 + 0.5 * cos_phi, 0.0, 1.0));

    // Cuticle scales tilt the primary highlight toward the root and the secondary toward the tip.
    let shift = 0.035 + tilt;
    let b = max(roughness * roughness, 0.02);
    let sin_sum = sin_l + sin_v;

    // R: reflection off the cuticle, light colored.
    let shift_r = -4.0 * shift * cos_half_phi;
    let m_r = hair_gauss(b * 1.41421 * max(cos_half_phi, 0.15), sin_sum - shift_r);
    let r = m_r * 0.25 * cos_half_phi * hair_fresnel(sqrt(clamp(0.5 + 0.5 * vol, 0.0, 1.0)));

    // TT: transmission, the glow of back-lit hair.
    let n_prime = 1.19 / cos_d + 0.36 * cos_d;
    let a = 1.0 / n_prime;
    let h = cos_half_phi * (1.0 + a * (0.6 - 0.8 * cos_phi));
    let f_tt = hair_fresnel(cos_d * sqrt(clamp(1.0 - h * h, 0.0, 1.0)));
    let path = sqrt(clamp(1.0 - h * h * a * a, 0.0, 1.0));
    let tint_tt = pow(base, vec3<f32>(0.5 * path / cos_d));
    let tt = hair_gauss(b * 0.5 + 0.02, sin_sum - shift)
        * exp(-3.65 * cos_phi - 3.98) * (1.0 - f_tt) * (1.0 - f_tt) * tint_tt;

    // TRT: internal reflection, the colored secondary highlight.
    let f_trt = hair_fresnel(cos_d * 0.5);
    let trt = hair_gauss(b * 2.0, sin_sum - shift * 4.0)
        * exp(17.0 * cos_phi - 16.78) * (1.0 - f_trt) * (1.0 - f_trt) * f_trt
        * pow(base, vec3<f32>(0.8 / cos_d));

    // Multiple scattering between fibers.
    let fake_n = normalize(v - t * sin_v + vec3<f32>(1e-5));
    let wrapped = (dot(fake_n, l) + 1.0) * 0.25;
    let luma = max(dot(base, vec3<f32>(0.3, 0.59, 0.11)), 1e-3);
    let scatter_tint = pow(base / luma, vec3<f32>(1.0 - shadow));
    let multi = sqrt(base) * wrapped / PI * scatter_tint * 0.42;

    return (vec3<f32>(r) + tt + trt + multi) * shadow;
}

// Light transmitted through the hair volume. Comparing at several depths behind the stored
// occluder estimates how much hair the light crossed, without reading raw depth values
// (sampling a depth texture without comparison is not portable to WebGL2).
fn hair_transmittance(shadow_pos: vec3<f32>, seed: f32) -> f32 {
    let uv = vec2<f32>(shadow_pos.x * 0.5 + 0.5, 0.5 - shadow_pos.y * 0.5);
    let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(shadow_map));
    // World distance to light-clip depth.
    let depth_scale = length(vec3<f32>(scene.light_vp[1][0].z, scene.light_vp[1][1].z, scene.light_vp[1][2].z));

    var lit = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let fi = f32(i);
        let thickness = 0.004 + 0.0045 * fi * fi + 0.003 * seed;
        let depth = clamp(shadow_pos.z - thickness * depth_scale, 0.0, 1.0);
        for (var j = 0; j < 3; j = j + 1) {
            let angle = 6.2831853 * (seed + f32(j) / 3.0) + fi * 1.3;
            let offset = vec2<f32>(cos(angle), sin(angle)) * texel * (1.5 + 1.5 * fi);
            lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + offset, 1, depth);
        }
    }
    let inside = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) && shadow_pos.z <= 1.0;
    let t = select(1.0, lit / 12.0, inside);
    return t * t * 0.9 + t * 0.1;
}

@fragment
fn fs_hair(in: HairVertexOutput) -> @location(0) vec4<f32> {
    let seed = in.params.x;
    let occlusion = in.params.y;
    let along = in.params.z;
    let seed2 = fract(seed * 61.7);

    let t = normalize(in.strand_dir);
    let n = normalize(in.volume_normal);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);

    // Natural variation: strands differ in melanin, roots are darker, ends are sun-bleached.
    let melanin = mix(0.72, 1.35, seed2) * mix(0.80, 1.25, along);
    let base = clamp(obj.base_color.rgb * melanin, vec3<f32>(0.002), vec3<f32>(0.95));
    let roughness = clamp(obj.pbr_params.x + (seed - 0.5) * 0.10, 0.12, 0.9);
    let tilt = (seed2 - 0.5) * 0.05;

    let l_key = normalize(-scene.key_dir.xyz);
    let l_fill = normalize(-scene.fill_dir.xyz);
    let l_rim = normalize(-scene.rim_dir.xyz);

    // Only the key light has a shadow map; the others use the volume normal and baked occlusion.
    let depth_fade = mix(0.12, 1.0, occlusion * occlusion);
    let vis_key = hair_transmittance(in.shadow_pos, seed) * mix(0.35, 1.0, occlusion);
    let vis_fill = smoothstep(-0.35, 0.55, dot(n, l_fill)) * depth_fade;
    let vis_rim = smoothstep(-0.25, 0.65, dot(n, l_rim)) * depth_fade;

    var lit = hair_scatter(t, v, l_key, base, roughness, tilt, vis_key)
        * scene.key_color.rgb * scene.key_color.w;
    lit += hair_scatter(t, v, l_fill, base, roughness, tilt, vis_fill)
        * scene.fill_color.rgb * scene.fill_color.w;
    lit += hair_scatter(t, v, l_rim, base, roughness, tilt, vis_rim)
        * scene.rim_color.rgb * scene.rim_color.w;

    // Ambient bounce through the volume.
    let ambient_n = normalize(n + (v - t * dot(v, t)) * 0.35);
    let ambient = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, clamp(ambient_n.y * 0.5 + 0.5, 0.0, 1.0));
    lit += ambient * sqrt(base) * 0.20 * depth_fade;

    let exposure = max(scene.ambient_sky.w, 0.05);
    let mapped = aces_filmic(max(lit, vec3<f32>(0.0)) * exposure);
    // Offset coverage per strand so overlapping strands do not all drop the same MSAA samples.
    let alpha = clamp(in.params.w + (seed - 0.5) * 0.3 * (1.0 - in.params.w), 0.0, 1.0);
    return vec4<f32>(mapped, alpha);
}
