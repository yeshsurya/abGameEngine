
// Wood, flames, smoke and sparks (appended to human_pbr.wgsl). See `fire.rs` and `wood.rs` in ab_engine.

// Sawn wood, bark-less logs and char. uv: around and along the grain, m; on cut ends (tangent.w < 0) place
// on the face, m.
@fragment
fn fs_wood(in: VertexOutput) -> @location(0) vec4<f32> {
    pixel = in.clip_position.xy;
    let l = normalize(-scene.key_dir.xyz);
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let n = normalize(in.world_normal);
    let char_share = obj.pbr_params.y;
    let wet = obj.pbr_params.z;
    let heat = obj.sss_and_detail.x;
    let seed = obj.sss_and_detail.y;
    var rings = 0.0;
    var fiber = 0.0;
    if (in.world_tangent.w < 0.0) {
        // Rings around the heart of the tree, a little out of the middle.
        let p = in.uv + vec2<f32>(0.013, 0.021) * (1.0 + seed);
        let r = length2(p) * (1.0 + 0.05 * patches(p * 40.0)) / 0.0045;
        rings = smoothstep(0.35, 1.0, fract(r));
        fiber = patches(p * 700.0);
    } else {
        let q = vec2<f32>(in.uv.x, in.uv.y * 0.045) + vec2<f32>(seed * 3.7, seed * 1.3);
        let bend = patches(vec2<f32>(q.x * 14.0, q.y * 22.0));
        rings = smoothstep(0.30, 1.0, fract(q.x / 0.011 + bend * 2.2));
        fiber = patches(vec2<f32>(q.x * 900.0, q.y * 260.0));
    }
    var color = obj.base_color.rgb * mix(1.12, 0.60, rings * 0.8) * (0.84 + 0.32 * fiber);
    // Water in the pores darkens wood.
    color *= mix(1.0, 0.42, wet);
    // Char cracks into scales, deeper across the grain.
    let c = in.uv * vec2<f32>(52.0, 34.0) + vec2<f32>(patches(in.uv * 40.0), patches(in.uv * 33.0 + 7.0)) * 0.9;
    let cell = abs(fract(c) - 0.5) * 2.0;
    let crack = smoothstep(0.80, 0.98, max(cell.x, cell.y));
    let burnt = smoothstep(0.0, 1.0, char_share * 1.5 - 0.5 * patches(in.uv * 24.0 + seed));
    let ash = smoothstep(0.55, 0.9, patches(in.uv * 60.0 + 3.0)) * burnt * 0.20 * smoothstep(0.75, 1.0, char_share);
    color = mix(color, vec3<f32>(0.018, 0.017, 0.016) * (1.0 - 0.6 * crack) + ash, burnt);

    let sun = scene.key_color.rgb * scene.key_color.w * sun_past_shadows(n, in.world_pos);
    let sky = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, n.y * 0.5 + 0.5);
    var lit = color * (sun * max(dot(n, l), 0.0) / PI + sky * obj.extra_params.x * contact() + fire_light(in.world_pos, n));
    let rough = mix(obj.pbr_params.x, 0.22, wet * 0.8);
    lit += min(cook_torrance_spec(n, v, l, rough, vec3<f32>(0.04)), vec3<f32>(2.0)) * sun * max(dot(n, l), 0.0);
    lit += scene.ambient_sky.rgb * fresnel_schlick(max(dot(n, v), 0.0), vec3<f32>(0.04)) * (0.10 + 0.5 * wet);
    // Glow comes out of the cracks and wanders with the air.
    let wander = patches(in.uv * 17.0 + vec2<f32>(obj.extra_params.y * 0.35, seed * 9.0));
    let hot = heat * (0.80 + 0.17 * wander + 0.12 * crack);
    lit += incandescence(hot) * burnt * (0.25 + 0.75 * max(crack, wander * wander)) * 0.8 / max(scene.ambient_sky.w, 0.05);
    return finish(lit, in.world_pos);
}

struct FireOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    // Kind (0 flame, 1 smoke, 2 spark), strength, random number.
    @location(1) kind: vec3<f32>,
    // Size of the sheet, m.
    @location(2) size: vec2<f32>,
    @location(3) uv: vec2<f32>,
    // Smoke: color of thick smoke, and light that reaches it.
    @location(4) smoke: vec4<f32>,
    // Smoke: shade in red and in blue for that in green.
    @location(5) tint: vec2<f32>,
};

@vertex
fn vs_fire(v: SkinnedVertexInput) -> FireOutput {
    var out: FireOutput;
    let world = obj.model * vec4<f32>(v.position, 1.0);
    out.world_pos = world.xyz;
    out.clip_position = scene.view_proj * world;
    out.kind = v.normal;
    out.size = v.tangent.xy;
    out.uv = v.uv;
    out.smoke = v.weights;
    out.tint = v.tangent.zw;
    return out;
}

fn billows(p: vec2<f32>) -> f32 {
    return patches(p) * 0.52 + patches(p * 2.1 + 5.3) * 0.28 + patches(p * 4.3 + 11.7) * 0.14 + patches(p * 8.9 + 2.9) * 0.06;
}

// Light that is added, and in alpha how much is hidden of what lies behind.
@fragment
fn fs_fire(in: FireOutput) -> @location(0) vec4<f32> {
    let time = obj.extra_params.x;
    let seed = in.kind.z * 37.0;
    let x = (in.uv.x - 0.5) * 2.0;
    let y = in.uv.y;
    if (in.kind.x > 2.5) {
        // A grain of sand, drawn out along its way.
        let soft = (1.0 - x * x) * smoothstep(0.0, 0.3, y) * (1.0 - smoothstep(0.7, 1.0, y)) * in.kind.y;
        let day = (scene.ambient_sky.rgb + scene.ambient_ground.rgb) * 0.5 + scene.key_color.rgb * scene.key_color.w * 0.30;
        return vec4<f32>(aces_filmic(day * in.smoke.rgb * max(scene.ambient_sky.w, 0.05)) * soft, soft);
    }
    if (in.kind.x > 1.5) {
        // Spark.
        let soft = max(1.0 - x * x - (y * 2.0 - 1.0) * (y * 2.0 - 1.0), 0.0);
        let light = incandescence(in.kind.y) * soft * 2.0;
        return vec4<f32>(aces_filmic(light), 0.0);
    }
    if (in.kind.x > 0.5) {
        // Smoke.
        // Large puffs hold more curls than small ones.
        let p = in.uv * (3.2 + 1.3 * min(sqrt(in.size.x), 3.2)) + vec2<f32>(seed, seed * 0.7 - time * 0.10);
        let r = x * x + (y * 2.0 - 1.0) * (y * 2.0 - 1.0);
        // The sheet is twice as wide as the puff, whose shade falls off as a bell curve. Curls move smoke about but add none.
        let curls = billows(p + vec2<f32>(billows(p * 0.9 + 4.0), billows(p * 0.9 + 9.0)) * 1.3);
        let bell = exp(-4.0 * r * 0.9) * (1.0 - smoothstep(0.65, 1.0, r));
        let depth = in.kind.y * bell * 2.1 * smoothstep(0.30, 0.72, curls);
        let lost = vec3<f32>(1.0) - exp(-depth * vec3<f32>(in.tint.x, 1.0, in.tint.y));
        // Smoke throws most sunlight on ahead, so it is bright around the sun.
        let ahead = dot(normalize(in.world_pos - scene.camera_pos.xyz), normalize(-scene.key_dir.xyz));
        let phase = 0.55 + 1.9 * pow(max(ahead, 0.0), 6.0);
        let day = (scene.ambient_sky.rgb + scene.ambient_ground.rgb) * 0.5 * (0.45 + 0.55 * in.smoke.w)
            + scene.key_color.rgb * scene.key_color.w * phase * 0.50 * in.smoke.w
            + fire_light_open(in.world_pos, vec3<f32>(0.0)) * 0.6;
        let shade = aces_filmic(day * in.smoke.rgb * max(scene.ambient_sky.w, 0.05));
        return vec4<f32>(shade * lost, lost.g);
    }
    // Flames rise about as fast as things fall: sqrt(g h).
    let rise = sqrt(9.8 * max(in.size.y, 0.03)) * 0.55;
    let meters = vec2<f32>(x * 0.5 * in.size.x, y * in.size.y);
    let fine = 1.0 / clamp(0.15 * sqrt(in.size.y), 0.02, 0.40);
    let up = time * rise;
    // Sideways sway grows with height.
    let sway = (billows(vec2<f32>(seed, (meters.y - up) * fine * 0.35)) - 0.5) * 1.1 * y;
    let q = vec2<f32>((meters.x + sway * in.size.x * 0.35) * fine * 1.5 + seed, (meters.y - up) * fine * 0.72);
    let curl = billows(q + vec2<f32>(billows(q * 1.7 + 3.0), 0.0) * 0.9);
    // Broad at the foot, tongues at the top, thin at the edges.
    let side = 1.0 - pow(min(abs(x + sway * 0.7), 1.0), 2.2) * (1.02 + 0.9 * y);
    let body = side * (1.10 - 1.0 * y) - (1.0 - curl) * (0.80 + 0.95 * y);
    let edge = smoothstep(0.0, 0.10, y) * (1.0 - smoothstep(0.80, 1.0, abs(x)));
    let thick = smoothstep(0.0, 0.55, body) * edge * in.kind.y;
    // Soot glows at 1300 to 1900 K, brightest where the flame is thick; seen through more of it, it turns from
    // deep orange to yellow. Near the wood the gas is still blue and thin.
    let deep = smoothstep(0.05, 0.75, body) * (1.0 - 0.45 * y);
    var light = mix(vec3<f32>(0.70, 0.075, 0.003), vec3<f32>(1.0, 0.36, 0.022), deep);
    light = mix(light, vec3<f32>(1.0, 0.70, 0.17), smoothstep(0.50, 1.0, deep) * 0.9);
    light = light * thick + vec3<f32>(0.006, 0.014, 0.05) * edge * side * (1.0 - smoothstep(0.06, 0.18, y)) * in.kind.y;
    // Flames shine through each other, but do not add up without end.
    return vec4<f32>(light, thick * 0.62);
}
