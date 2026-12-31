
// Soil, puddles and mud (appended to human_pbr.wgsl). See `ground.rs` in ab_engine.

struct GroundOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Dry color of the soil, and shade of sand that streams over it.
    @location(2) color: vec4<f32>,
    // Filling of the pores 0..1, layer on top, m, share of soil in it, and how much the surface is worked.
    @location(3) state: vec4<f32>,
    @location(4) shadow_coord: vec4<f32>,
    // Speed of the flow, m/s.
    @location(5) flow: vec2<f32>,
};

@vertex
fn vs_ground(v: SkinnedVertexInput) -> GroundOutput {
    var out: GroundOutput;
    let world = obj.model * vec4<f32>(v.position, 1.0);
    out.world_pos = world.xyz;
    out.clip_position = scene.view_proj * world;
    out.normal = v.normal;
    out.color = vec4<f32>(v.tangent.xyz, max(v.tangent.w - 1.0, 0.0));
    out.state = v.weights;
    out.shadow_coord = scene.light_vp * vec4<f32>(world.xyz + v.normal * 0.02, 1.0);
    out.flow = v.uv;
    return out;
}

fn lumps(p: vec2<f32>) -> f32 {
    return patches(p * 9.0) * 0.45 + patches(p * 23.0 + 3.1) * 0.30 + patches(p * 61.0 + 7.7) * 0.25;
}

@fragment
fn fs_ground(in: GroundOutput) -> @location(0) vec4<f32> {
    let to_eye = scene.camera_pos.xyz - in.world_pos;
    let dist = length3(to_eye);
    let v = to_eye / dist;
    let l = normalize(-scene.key_dir.xyz);
    let base = normalize(in.normal);
    let near = 1.0 / (1.0 + dist * 0.10);
    let time = obj.extra_params.y;
    let wet = clamp(in.state.x, 0.0, 1.0);
    let share = clamp(in.state.z, 0.0, 0.6);
    // Crumbs of dry soil; wheels, feet and mud smear them.
    // On cut sides across and down.
    let steep = abs(base.y) < 0.55;
    let p = select(in.world_pos.xz, vec2<f32>(in.world_pos.x + in.world_pos.z, in.world_pos.y * 1.6), steep);
    let e = 0.006 + dist * 0.0012;
    let here = lumps(p);
    let slope = vec2<f32>(lumps(p + vec2<f32>(e, 0.0)) - here, lumps(p + vec2<f32>(0.0, e)) - here) / e;
    let smear = clamp(max(in.state.w * 0.7, smoothstep(0.80, 1.0, wet) * 0.6), 0.0, 1.0);
    // Hollows between crumbs fill first.
    let deep = max(in.state.y - (here - 0.35) * 0.006, 0.0);
    // Thick mud is a dull skin; water is smooth.
    let thick = smoothstep(0.18, 0.42, share);
    let covered = smoothstep(0.0004, 0.0030, deep);
    let rough_bed = mix(1.0, 0.35, smear) * 0.022 * near;
    // Wind draws ripples across its way in dry sand, a hand apart, gentle on the windy side.
    let blows = obj.sss_and_detail.xyz;
    let along = dot(in.world_pos.xz, blows.xy) + (patches(in.world_pos.xz * 1.1) + 0.4 * patches(in.world_pos.xz * 3.7)) * 0.22;
    let wave = fract(along / 0.13);
    let ripple_rise = select(-0.75, 0.25, wave < 0.75) * smoothstep(0.0, 0.12, abs(wave - 0.75)) * smoothstep(0.0, 0.08, min(wave, 1.0 - wave));
    let ripples = blows.z * (1.0 - smoothstep(0.10, 0.30, wet)) * smoothstep(0.80, 0.97, base.y) / (1.0 + dist * dist * 0.012);
    let ground_n = normalize(base - vec3<f32>(slope.x, 0.0, slope.y) * rough_bed - vec3<f32>(blows.x, 0.0, blows.y) * ripple_rise * ripples * 0.8);

    // Soil darkens as it gets wet: light enters the water film and is caught.
    var soil = in.color.rgb * (0.72 + 0.56 * here);
    soil *= mix(1.0, 0.40, smoothstep(0.25, 0.95, wet));

    let shade = sun_past_shadows(in.shadow_coord, in.world_pos, 0.0022);
    let sun = scene.key_color.rgb * scene.key_color.w * shade;
    let sky_at = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, ground_n.y * 0.5 + 0.5);
    let day = sun * max(dot(ground_n, l), 0.0) / PI + sky_at * 0.9 + fire_light(in.world_pos, ground_n);
    var lit = soil * day;
    // A wet surface shines, in small broken spots.
    let gloss = smoothstep(0.75, 1.0, wet) * (0.35 + 0.65 * smear);
    let half_view = max(dot(ground_n, v), 0.30);
    lit += (min(cook_torrance_spec(ground_n, v, l, 0.38, vec3<f32>(0.03)), vec3<f32>(0.35)) * sun * max(dot(ground_n, l), 0.0)
        + scene.ambient_sky.rgb * fresnel_schlick(half_view, vec3<f32>(0.03)).x * 0.8) * gloss;

    if (covered > 0.001) {
        // Water or mud on top. Ripples ride on the flow.
        let speed = length2(in.flow);
        let q = p - in.flow * (fract(time * 0.5) * 2.0 - 1.0);
        let r0 = patches(q * 14.0 + time * 0.3) + 0.5 * patches(q * 31.0 - time * 0.4);
        let r1 = patches((q + vec2<f32>(0.02, 0.0)) * 14.0 + time * 0.3) + 0.5 * patches((q + vec2<f32>(0.02, 0.0)) * 31.0 - time * 0.4);
        let r2 = patches((q + vec2<f32>(0.0, 0.02)) * 14.0 + time * 0.3) + 0.5 * patches((q + vec2<f32>(0.0, 0.02)) * 31.0 - time * 0.4);
        let ripple = vec2<f32>(r1 - r0, r2 - r0) * (0.05 + 0.5 * min(speed, 1.2)) * near * (1.0 - thick);
        let clods = -slope * 0.014 * near * thick;
        let n = normalize(base - vec3<f32>(ripple.x - clods.x, 0.0, ripple.y - clods.y));
        let ndotv = max(dot(n, v), 0.02);
        let fresnel = fresnel_schlick(ndotv, vec3<f32>(0.0204)).x;
        // Fine soil throws light back and hides the bed: a few grams in a liter turn a hand of water brown.
        let hides = 1.0 - exp(-deep * (0.6 + 9000.0 * share) / ndotv);
        let brown = mix(in.color.rgb * 0.80, in.color.rgb * 0.46, thick) * (0.9 + 0.2 * here * thick);
        let body = brown * (sun * max(dot(n, l), 0.0) / PI + scene.ambient_sky.rgb * 0.8 + fire_light(in.world_pos, n));
        let through = mix(lit * 0.80, body, hides);
        var up = reflect(-v, n);
        up.y = abs(up.y);
        let rough = mix(0.10, 0.42, thick);
        let mirror = mix(sample_studio_ibl(up, 0.1), scene.ambient_sky.rgb, 0.6 + 0.4 * thick) * fresnel
            + min(cook_torrance_spec(n, v, l, rough, vec3<f32>(0.0204)), vec3<f32>(4.0)) * sun * max(dot(n, l), 0.0);
        lit = mix(lit, through * (1.0 - fresnel) + mirror, covered);
    }
    if (in.color.w > 0.0005) {
        // Sand runs low over the ground in snakes, a hand or two wide and some meters long, that sway and merge. Seen
        // flat it hides the ground, from above hardly.
        let ahead = dot(in.world_pos.xz, blows.xy) - time * 3.6;
        let aside = dot(in.world_pos.xz, vec2<f32>(-blows.y, blows.x));
        let sway = (patches(vec2<f32>(ahead * 0.30, aside * 0.5)) - 0.5) * 0.9;
        let snakes = patches(vec2<f32>(ahead * 0.45, (aside + sway) * 3.1)) * 0.65 + patches(vec2<f32>(ahead * 1.3 + 7.0, (aside + sway) * 8.0)) * 0.35;
        let load = in.color.w * (0.3 + 7.0 * pow(smoothstep(0.35, 0.75, snakes), 2.0));
        let hides = 1.0 - exp(-load / (max(dot(base, v), 0.0) + 0.05));
        let veil = in.color.rgb * 1.55 * (sun * max(l.y, 0.0) / PI + scene.ambient_sky.rgb * 0.95);
        lit = mix(lit, veil, hides);
    }
    return finish(lit, in.world_pos);
}
