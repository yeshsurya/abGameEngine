
// Water surface (appended to human_pbr.wgsl). Output is premultiplied: light added by the water,
// and how much it hides of what is behind.

// Slope of small ripples too fine for the mesh: a few wave trains that move at deep-water speed.
// Ripples smaller than a pixel, `dist` away, are left out.
fn ripple_slope(p: vec2<f32>, time: f32, dist: f32) -> vec2<f32> {
    var slope = vec2<f32>(0.0);
    var dir = vec2<f32>(0.82, 0.57);
    var k = 7.0;
    for (var i = 0; i < 6; i = i + 1) {
        let phase = dot(dir, p) * k - sqrt(9.81 * k) * time + f32(i) * 1.7;
        slope += dir * cos(phase + 1.6 * sin(dot(p, dir.yx) * k * 0.23 + f32(i))) / (1.0 + pow(dist * k * 0.008, 2.0));
        // Turn by an angle that never repeats, and shorten.
        dir = vec2<f32>(-0.737 * dir.x - 0.676 * dir.y, 0.676 * dir.x - 0.737 * dir.y);
        k = k * 1.43;
    }
    return slope * 0.4;
}

@fragment
fn fs_water(in: VertexOutput) -> @location(0) vec4<f32> {
    pixel = in.clip_position.xy;
    let to_eye = scene.camera_pos.xyz - in.world_pos;
    let dist = length(to_eye);
    let v = to_eye / dist;
    let ripples = obj.extra_params.y * smoothstep(0.3, 0.9, in.world_normal.y);
    let slope = ripple_slope(in.world_pos.xz, obj.extra_params.x, dist) * ripples;
    let n = normalize(normalize(in.world_normal) - vec3<f32>(slope.x, 0.0, slope.y));
    let ndotv = max(dot(n, v), 0.02);

    // Reflection by Schlick's formula for refractive index 1.333.
    let f0 = vec3<f32>(0.0204);
    let fresnel = fresnel_schlick(ndotv, f0).x;
    var r = reflect(-v, n);
    // Light that bounces down hits water again and mostly comes from the sky after all.
    r.y = mix(r.y, abs(r.y), step(0.5, in.world_normal.y));
    var gloss = vec3<f32>(0.0);
    let l_key = normalize(-scene.key_dir.xyz);
    let rough = obj.pbr_params.x;
    let key = scene.key_color.rgb * scene.key_color.w * sun_past_shadows(normalize(in.world_normal), in.world_pos);
    let fill = scene.fill_color.rgb * scene.fill_color.w;
    gloss += cook_torrance_spec(n, v, l_key, rough, f0) * key * max(dot(n, l_key), 0.0);
    let l_rim = normalize(-scene.rim_dir.xyz);
    gloss += cook_torrance_spec(n, v, l_rim, rough, f0) * scene.rim_color.rgb * scene.rim_color.w * max(dot(n, l_rim), 0.0);
    let mirror = sample_studio_ibl(r, 0.08) * fresnel + min(gloss, vec3<f32>(6.0));

    // Beer's law along the path through the water.
    let seen = exp(-obj.base_color.a * max(in.uv.x, 0.0));
    let light = scene.ambient_sky.rgb + key * (0.12 + 0.2 * max(l_key.y, 0.0));
    let body = obj.base_color.rgb * light * (1.0 - seen) * (1.0 - fresnel);

    // Foam is a diffuse white layer with holes in it.
    let wobble = ripple_slope(in.world_pos.xz * 1.7 + in.world_pos.yy, obj.extra_params.x * 0.3, dist);
    let foam = smoothstep(0.25, 1.0, in.uv.y + 0.12 * (wobble.x + wobble.y)) * 0.85;
    let white = (scene.ambient_sky.rgb + fill * 0.15 + key * max(dot(n, l_key), 0.0) / PI) * 0.75;

    let color = mix(body + mirror, white, foam);
    let alpha = mix(1.0 - seen * (1.0 - fresnel), 1.0, foam);
    let mapped = aces_filmic(color * scene.ambient_sky.w);
    let haze = 1.0 - exp(-obj.sss_and_detail.w * dist);
    return vec4<f32>(mix(mapped, obj.sss_and_detail.rgb * alpha, haze), alpha);
}
