
// Grass, leaves, bark and soil (appended to human_pbr.wgsl). See `plants.rs`.
//
// Leaves and blades are thin: light that falls on one side shines through to the other, yellower
// than what is thrown back.

struct PlantOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // Share of the sun and of the sky that gets here past other leaves, and shine.
    @location(3) open: vec3<f32>,
    @location(4) shadow_coord: vec4<f32>,
    @location(5) uv: vec2<f32>,
};

// Lean toward x and z, how far pressed down, and height, at a point of the patch. The 64 matrices of
// the object hold a grid of 16 by 16 points.
fn stand(i: i32, k: i32) -> vec4<f32> {
    let c = clamp(i, 0, 15) + clamp(k, 0, 15) * 16;
    let m = obj.bones[c / 4];
    let r = c % 4;
    if (r == 0) { return m[0]; }
    if (r == 1) { return m[1]; }
    if (r == 2) { return m[2]; }
    return m[3];
}

// position: root in the patch and share of the way up; normal: facing (x, z) and own lean;
// tangent: random number, phase, half width, side; uv: random numbers for color and length.
@vertex
fn vs_grass(v: SkinnedVertexInput) -> PlantOutput {
    let size = max(obj.extra_params.y, 0.01);
    let g = vec2<f32>(v.position.x, v.position.z) / size * 15.0;
    let c = vec2<i32>(floor(g));
    let t = g - floor(g);
    let s = mix(mix(stand(c.x, c.y), stand(c.x + 1, c.y), t.x), mix(stand(c.x, c.y + 1), stand(c.x + 1, c.y + 1), t.x), t.y);

    let up = v.position.y;
    let time = obj.extra_params.x;
    let length = s.w * v.uv.y;
    let facing = vec2<f32>(v.normal.x, v.normal.z);
    // Each blade leans its own way, and trembles a little more in stronger wind.
    let tremble = sin(time * (5.0 + 3.0 * v.tangent.x) + v.tangent.y) * 0.10 * min(length2(s.xy), 1.0);
    let lean = s.xy * (0.75 + 0.5 * v.tangent.x) + facing * (v.normal.y * (1.0 - 0.6 * s.z) + tremble);
    let angle = clamp(length2(lean) * 1.45, 0.001, 2.3);
    let toward = lean / max(length2(lean), 1e-5);
    // An even bend keeps the blade at its length.
    let along = length / angle * (1.0 - cos(angle * up));
    let high = length / angle * sin(angle * up);

    let root = (obj.model * vec4<f32>(v.position.x, 0.0, v.position.z, 1.0)).xyz;
    var p = root + vec3<f32>(toward.x * along, max(high, 0.01 * up), toward.y * along);
    let rise = vec3<f32>(toward.x * sin(angle * up), cos(angle * up), toward.y * sin(angle * up));
    let side = normalize(cross(rise, vec3<f32>(facing.x, 0.12, facing.y)));
    let dist = length3(scene.camera_pos.xyz - p);
    // Far blades are drawn no thinner than most of a pixel.
    let half = max(v.tangent.z, 0.42 * dist * scene.ambient_ground.w) * (1.0 - up * up * 0.92);
    p += side * v.tangent.w * half;

    var out: PlantOutput;
    out.world_pos = p;
    out.clip_position = scene.view_proj * vec4<f32>(p, 1.0);
    // Blades are folded along the middle, so the two halves face apart.
    out.normal = normalize(cross(side, rise) + side * v.tangent.w * 0.35);
    let dry = step(obj.pbr_params.y, v.uv.x);
    let green = obj.base_color.rgb * mix(vec3<f32>(0.80, 0.86, 0.75), vec3<f32>(1.25, 1.12, 1.05), v.tangent.x);
    // Tips are lighter than the base.
    out.color = mix(green, obj.sss_and_detail.rgb * (0.75 + 0.5 * v.tangent.x), dry) * (0.65 + 0.45 * up);
    // Leaves above take light away by Beer's law; pressed grass lies open.
    let cover = obj.pbr_params.z * (1.0 - up) * (1.0 - s.z * 0.7);
    out.open = vec3<f32>(exp(-0.45 * cover), exp(-0.55 * cover), 1.0);
    out.shadow_coord = scene.light_vp * vec4<f32>(p, 1.0);
    out.uv = vec2<f32>(0.0, up);
    return out;
}

fn length2(v: vec2<f32>) -> f32 { return sqrt(dot(v, v)); }
fn length3(v: vec3<f32>) -> f32 { return sqrt(dot(v, v)); }

fn limb_matrix(joints: vec4<u32>, weights: vec4<f32>) -> mat4x4<f32> {
    if (obj.extra_params.z < 0.5) {
        return mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    }
    return obj.bones[min(joints.x, 63u)] * weights.x + obj.bones[min(joints.y, 63u)] * weights.y;
}

// tangent.xyz: from the corner to where the leaf is held; w: random number; uv: light that gets
// through the crown to this leaf, and a second random number.
@vertex
fn vs_leaf(v: SkinnedVertexInput) -> PlantOutput {
    // Leaves drop in random order; young ones are small.
    let hangs = step(v.tangent.w, obj.pbr_params.z);
    let grown = hangs * obj.pbr_params.y;
    let time = obj.extra_params.x;
    let flutter = obj.sss_and_detail.w;
    let phase = v.uv.y * 40.0;
    let shake = sin(time * (7.0 + 5.0 * v.uv.y) + phase) * flutter;
    let arm = -v.tangent.xyz;
    var local = v.position - arm * (1.0 - grown);
    local += v.normal * length3(arm) * shake * 0.6 * grown;
    let m = obj.model * limb_matrix(v.joints, v.weights);
    let world = m * vec4<f32>(local, 1.0);
    let n = (m * vec4<f32>(v.normal + arm * shake * 4.0, 0.0)).xyz;

    var out: PlantOutput;
    out.world_pos = world.xyz;
    out.clip_position = scene.view_proj * world;
    out.normal = n / max(length3(n), 1e-6);
    let turned = clamp(obj.extra_params.y * 1.6 - 0.6 * v.uv.y, 0.0, 1.0);
    // Autumn leaves differ from each other more than green ones.
    let autumn = obj.sss_and_detail.rgb * mix(vec3<f32>(0.75, 0.55, 0.6), vec3<f32>(1.2, 1.35, 1.0), fract(v.uv.y * 7.0));
    out.color = mix(obj.base_color.rgb * (0.78 + 0.44 * fract(v.uv.y * 13.0)), autumn, turned);
    // A thin crown lets more light through.
    let shut = 1.0 - (1.0 - v.uv.x) * grown;
    out.open = vec3<f32>(mix(1.0, shut, 0.35), shut, 1.0);
    out.shadow_coord = scene.light_vp * vec4<f32>(world.xyz + out.normal * 0.02, 1.0);
    out.uv = v.uv;
    return out;
}

// Share of the sun that reaches a point past other things.
fn sun_past_shadows(coord: vec4<f32>, world: vec3<f32>, bias: f32) -> f32 {
    let p = coord.xyz / max(coord.w, 1e-5);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let texel = vec2<f32>(1.2) / vec2<f32>(textureDimensions(shadow_map));
    let z = clamp(p.z - bias, 0.0, 1.0);
    var sum = textureSampleCompareLevel(shadow_map, shadow_sampler, uv + texel * vec2<f32>(0.4, 1.0), z);
    sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + texel * vec2<f32>(-1.0, 0.4), z);
    sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + texel * vec2<f32>(-0.4, -1.0), z);
    sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + texel * vec2<f32>(1.0, -0.4), z);
    // Fades out toward the edge of the map.
    let edge = max(abs(p.x), abs(p.y));
    let inside = (1.0 - smoothstep(0.9, 0.99, edge)) * step(0.0, p.z) * step(p.z, 1.0);
    return mix(1.0, sum * 0.25, inside) * cloud_light(world);
}

fn finish(lit: vec3<f32>, world: vec3<f32>) -> vec4<f32> {
    let seen = exp(-scene.rim_dir.w * length3(scene.camera_pos.xyz - world));
    let fog = (scene.ambient_sky.rgb + scene.key_color.rgb * (scene.key_color.w * 0.08)) * (0.3 + 0.7 * cloud_light(scene.camera_pos.xyz));
    let mapped = aces_filmic(mix(fog, max(lit, vec3<f32>(0.0)), seen) * max(scene.ambient_sky.w, 0.05));
    return vec4<f32>(mapped, 1.0);
}

@fragment
fn fs_leaf(in: PlantOutput) -> @location(0) vec4<f32> {
    let v = normalize(scene.camera_pos.xyz - in.world_pos);
    let l = normalize(-scene.key_dir.xyz);
    var n = normalize(in.normal);
    n = n * select(-1.0, 1.0, dot(n, v) >= 0.0);
    let sun = scene.key_color.rgb * scene.key_color.w * sun_past_shadows(in.shadow_coord, in.world_pos, 0.0012) * in.open.x;
    let facing = dot(n, l);
    // What shines through has passed the leaf's green twice.
    // White petals have no green to pass.
    let through = in.color * mix(vec3<f32>(0.95, 1.05, 0.45), vec3<f32>(0.85), smoothstep(0.25, 0.5, in.color.b));
    var lit = (in.color * max(facing, 0.0) + through * max(-facing, 0.0)) * sun / PI;
    let sky = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, n.y * 0.5 + 0.5);
    let below = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, -n.y * 0.5 + 0.5);
    lit += (in.color * sky + through * below * 0.8) * in.open.y;
    lit += in.color * (fire_light(in.world_pos, n) + 0.5 * fire_light(in.world_pos, -n));
    // Wax on the leaf mirrors the sun and the sky.
    let shine = cook_torrance_spec(n, v, l, clamp(obj.pbr_params.x, 0.2, 1.0), vec3<f32>(0.04));
    lit += min(shine, vec3<f32>(1.5)) * sun * max(facing, 0.0) * 0.6;
    lit += scene.ambient_sky.rgb * fresnel_schlick(max(dot(n, v), 0.0), vec3<f32>(0.04)) * 0.25 * in.open.y;
    return finish(lit, in.world_pos);
}

fn speck(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.547);
}

fn patches(p: vec2<f32>) -> f32 {
    let c = floor(p);
    let t = p - c;
    let s = t * t * (3.0 - 2.0 * t);
    return mix(mix(speck(c), speck(c + vec2<f32>(1.0, 0.0)), s.x), mix(speck(c + vec2<f32>(0.0, 1.0)), speck(c + vec2<f32>(1.0, 1.0)), s.x), s.y);
}

// Bark (uv: way around, m, and along, m) and soil (metallic = 1).
@fragment
fn fs_matte(in: VertexOutput) -> @location(0) vec4<f32> {
    let l = normalize(-scene.key_dir.xyz);
    var n = normalize(in.world_normal);
    var color = obj.base_color.rgb;
    if (obj.pbr_params.y > 0.5) {
        let far = 1.0 / (1.0 + length3(scene.camera_pos.xyz - in.world_pos) * 0.03);
        color *= 0.78 + 0.44 * mix(0.5, patches(in.world_pos.xz * 3.1) * 0.6 + patches(in.world_pos.xz * 11.0) * 0.4, far);
    } else {
        // Ridges run along the stem.
        let q = in.uv * vec2<f32>(38.0, 6.0);
        let r = patches(q + vec2<f32>(0.0, patches(q * 0.5) * 2.0));
        let marks = smoothstep(0.62, 0.72, patches(in.uv * vec2<f32>(7.0, 26.0))) * obj.pbr_params.z;
        color = mix(color * (0.55 + 0.75 * r), vec3<f32>(0.03, 0.028, 0.026), marks);
    }
    let sun = scene.key_color.rgb * scene.key_color.w * sun_past_shadows(in.shadow_coord, in.world_pos, 0.0016);
    let sky = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, n.y * 0.5 + 0.5);
    return finish(color * (sun * max(dot(n, l), 0.0) / PI + sky * obj.extra_params.x + fire_light(in.world_pos, n)), in.world_pos);
}
