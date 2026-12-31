
// Shadows of the sun and of a fire, and shade where things touch (appended to human_pbr.wgsl). See `shadows.rs`.
//
// The farther a thing is from what it shades, the wider the edge of its shadow, by the size of the light. A few looks
// at the map tell how far away what stands in the way is; more looks, spread as wide as that edge, make it soft.

// Where on the screen we are; each fragment shader sets it first.
var<private> pixel: vec2<f32>;

const GOLDEN: f32 = 2.39996323;

// Another turn for each pixel, spread evenly over small squares.
fn turn_of_pixel() -> f32 {
    return 6.2831853 * fract(52.9829189 * fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715))));
}

// Point `i` of `count` spread evenly over a disk.
fn on_disk(i: i32, count: i32, turn: f32) -> vec2<f32> {
    let r = sqrt((f32(i) + 0.5) / f32(count));
    let a = f32(i) * GOLDEN + turn;
    return vec2<f32>(cos(a), sin(a)) * r;
}

// Sunlight in one layer, and how surely the place lies in it.
fn sun_in_layer(layer: i32, world: vec3<f32>, n: vec3<f32>, l: vec3<f32>) -> vec2<f32> {
    let half_size = scene.shadow_half[layer];
    if (half_size <= 0.0) {
        return vec2<f32>(1.0, 0.0);
    }
    let count = f32(textureDimensions(shadow_map).x);
    let texel = 2.0 * half_size / count;
    let range = scene.shadow_range[layer];
    let p = (scene.light_vp[layer] * vec4<f32>(world + n * texel * 1.4 + l * texel * 1.2, 1.0)).xyz;
    let edge = max(abs(p.x), abs(p.y));
    if (edge >= 0.97 || p.z <= 0.0 || p.z >= 1.0) {
        return vec2<f32>(1.0, 0.0);
    }
    let inside = 1.0 - smoothstep(0.87, 0.97, edge);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let turn = turn_of_pixel();
    // On ground that the sun grazes, points beside this one lie higher or lower.
    let across = clamp(dot(n, l), 0.0, 1.0);
    let steep = select(1.0, min(sqrt(1.0 - across * across) / max(across, 0.1), 4.0), dot(n, n) > 0.01);
    // Leaves and blades are too small to show how soft an edge is.
    if (scene.shadow_more.x < 0.5 || dot(n, n) < 0.01) {
        var sum = 0.0;
        for (var i = 0; i < 4; i = i + 1) {
            let off = on_disk(i, 4, 0.6) * 1.5 / count;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, layer, p.z - texel * (0.4 + steep) / range);
        }
        return vec2<f32>(sum * 0.25, inside);
    }
    let spread = scene.shadow_more.y;
    // Look for what stands in the way, as far aside as a thing 25 m away could matter.
    let search = clamp(spread * min(0.5 * range, 25.0), 2.0 * texel, 0.12 * half_size);
    var found = 0.0;
    var away = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let off = on_disk(i, 9, turn) * search;
        let spot = clamp(uv + off / (2.0 * half_size), vec2<f32>(0.0), vec2<f32>(0.9999));
        let seen = textureLoad(shadow_depth, vec2<i32>(spot * count), layer, 0).r;
        let gap = (p.z - seen) * range - length(off) * steep - texel;
        if (gap > 0.0) {
            found += 1.0;
            away += (p.z - seen) * range;
        }
    }
    if (found < 0.5) {
        return vec2<f32>(1.0, inside);
    }
    let wide = clamp(spread * away / found, 1.1 * texel, search);
    var sum = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let off = on_disk(i, 14, turn) * wide;
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off / (2.0 * half_size), layer, p.z - (length(off) * steep + 0.4 * texel) / range);
    }
    return vec2<f32>(sum / 14.0, inside);
}

// Share of the sun that reaches a place past things, clouds and smoke. `n` may be zero.
fn sun_past_shadows(n: vec3<f32>, world: vec3<f32>) -> f32 {
    let l = normalize(-scene.key_dir.xyz);
    var left = 1.0;
    var sum = 0.0;
    // Faces turned away get no sun anyway.
    if (dot(n, l) < -0.3) {
        return 0.0;
    }
    for (var i = 0; i < 3; i = i + 1) {
        let s = sun_in_layer(i, world, n, l);
        sum += left * s.y * s.x;
        left *= 1.0 - s.y;
        if (left < 0.02) {
            break;
        }
    }
    return (sum + left) * cloud_light(world);
}

// 1 where blades of grass throw shadows of their own.
fn blades_shade(world: vec3<f32>) -> f32 {
    if (scene.shadow_half[0] <= 0.0 || scene.shadow_more.z < 0.5) {
        return 0.0;
    }
    let p = (scene.light_vp[0] * vec4<f32>(world, 1.0)).xyz;
    return 1.0 - smoothstep(0.87, 0.97, max(abs(p.x), abs(p.y)));
}

fn fire_side(to: vec3<f32>) -> i32 {
    let a = abs(to);
    if (a.x >= a.y && a.x >= a.z) { return select(1, 0, to.x > 0.0); }
    if (a.y >= a.z) { return select(3, 2, to.y > 0.0); }
    return select(5, 4, to.z > 0.0);
}

// Place in the map of the fire for a point: across, down, and depth.
fn fire_spot(side: i32, world: vec3<f32>) -> vec3<f32> {
    let p = scene.fire_vp[side] * vec4<f32>(world, 1.0);
    let q = p.xyz / max(p.w, 1e-4);
    return vec3<f32>(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5, q.z);
}

// Share of the light of the fire that gets to a place.
fn fire_past_shadows(world: vec3<f32>, n: vec3<f32>) -> f32 {
    let near = scene.fire_more.y;
    let far = scene.fire_more.z;
    if (scene.fire_more.w < 0.5) {
        return 1.0;
    }
    let ray = world - scene.fire.xyz;
    let d = sqrt(dot(ray, ray));
    if (d <= near * 1.5 || d >= far * 0.98) {
        return 1.0;
    }
    let way = ray / d;
    let count = f32(textureDimensions(fire_map).x);
    let texel = 2.0 * d / count;
    let at = world + n * texel * 1.5 - way * texel * 1.5;
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(way.y) > 0.9);
    let u = normalize(cross(up, way));
    let w = cross(way, u);
    let turn = turn_of_pixel();
    let size = scene.fire_more.x;
    let across = clamp(-dot(n, way), 0.0, 1.0);
    let steep = select(1.0, min(sqrt(1.0 - across * across) / max(across, 0.1), 4.0), dot(n, n) > 0.01);
    let soft = scene.shadow_more.x > 0.5 && dot(n, n) > 0.01;
    let looks = select(4, 9, soft);
    var found = 0.0;
    var sum_near = 0.0;
    let search = min(size, 0.35 * d);
    for (var i = 0; i < looks; i = i + 1) {
        let o = on_disk(i, looks, turn) * search;
        let q = at + u * o.x + w * o.y;
        let to = q - scene.fire.xyz;
        let side = fire_side(to);
        let s = fire_spot(side, q);
        let seen = textureLoad(fire_depth, vec2<i32>(clamp(s.xy, vec2<f32>(0.0), vec2<f32>(0.9999)) * count), side, 0).r;
        // Back from the depth in the map to meters along the axis of that side.
        let stands = near * far / max(far - seen * (far - near), 1e-4);
        let own = max(max(abs(to.x), abs(to.y)), abs(to.z));
        if (stands < own - length(o) * steep - 2.0 * texel) {
            found += 1.0;
            sum_near += stands / own;
        }
    }
    if (found < 0.5) {
        return 1.0;
    }
    let ratio = clamp(sum_near / found, 0.05, 0.99);
    let wide = clamp(size * (1.0 - ratio) / ratio, 1.2 * texel, search);
    let taps = select(4, 12, soft);
    var sum = 0.0;
    for (var i = 0; i < taps; i = i + 1) {
        let o = on_disk(i, taps, turn) * wide;
        let q = at + u * o.x + w * o.y;
        let side = fire_side(q - scene.fire.xyz);
        let own = q - normalize(q - scene.fire.xyz) * (length(o) * steep + texel);
        let s = fire_spot(side, own);
        sum += textureSampleCompareLevel(fire_map, shadow_sampler, s.xy, side, s.z);
    }
    return sum / f32(taps);
}

// Share of the light of the sky that gets into the gap between things that touch, here on the screen.
fn contact() -> f32 {
    let uv = clamp(pixel * scene.screen.zw, vec2<f32>(0.002), vec2<f32>(0.998));
    return mix(1.0, textureSampleLevel(contact_map, linear_sampler, uv, 0.0).r, scene.screen.x);
}
