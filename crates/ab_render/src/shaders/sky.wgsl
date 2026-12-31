// Sky, volumetric clouds and endless ground. First drawn small (`fs_march`), then laid behind the
// scene (`fs_lay`). Works on WebGL2.

const PI: f32 = 3.14159265359;
const EARTH: f32 = 6360000.0;

struct Sky {
    right: vec4<f32>,    // w = clouds repeat sideways or not
    up: vec4<f32>,       // w = light lost per meter to fog
    ahead: vec4<f32>,    // w = depth of the fog, m
    eye: vec4<f32>,      // w = exposure
    sun: vec4<f32>,      // toward it; w = forward scattering of haze
    sunlight: vec4<f32>,
    ambient: vec4<f32>,
    ground: vec4<f32>,   // w = drawn or not
    extent: vec4<f32>,   // x, up, z; w = blend between the volumes
    place: vec4<f32>,    // offset x and z, lowest and highest cloud
    detail: vec4<f32>,   // cell size, detail, steps, time
    fade: vec4<f32>,     // by air per meter; w = haze alone
};

@group(0) @binding(0) var<uniform> sky: Sky;
@group(0) @binding(1) var flat_map: texture_2d<f32>; // sky colors, or the small image
@group(0) @binding(2) var old_clouds: texture_3d<f32>;
@group(0) @binding(3) var new_clouds: texture_3d<f32>;
@group(0) @binding(4) var noise_map: texture_3d<f32>;
@group(0) @binding(5) var smooth_sampler: sampler;
@group(0) @binding(6) var repeat_sampler: sampler;

struct Corner {
    @builtin(position) position: vec4<f32>,
    @location(0) screen: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) index: u32) -> Corner {
    // One triangle over the whole screen.
    let p = vec2<f32>(f32(i32(index & 1u) * 4 - 1), f32(i32(index >> 1u) * 4 - 1));
    var out: Corner;
    out.position = vec4<f32>(p, 1.0, 1.0);
    out.screen = p;
    return out;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn grain(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Henyey-Greenstein: how much light turns by an angle, for forward scattering g.
fn turned(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

fn clear_sky(dir: vec3<f32>) -> vec3<f32> {
    let flat_dir = normalize(dir.xz + vec2<f32>(1e-6, 0.0));
    let flat_sun = normalize(sky.sun.xz + vec2<f32>(1e-6, 0.0));
    let around = acos(clamp(dot(flat_dir, flat_sun), -1.0, 1.0)) / PI;
    // Centers of the first and last texel are the ends of the table.
    let uv = (vec2<f32>(around, sqrt(max(dir.y, 0.0))) * 63.0 + 0.5) / 64.0;
    let t = textureSampleLevel(flat_map, smooth_sampler, uv, 0.0);
    let low_sun = sky.sunlight.rgb / max(max(sky.sunlight.r, sky.sunlight.g), 1e-3);
    let light = t.w * low_sun * max(sky.sunlight.r, 1e-3);
    return t.rgb + light * turned(dot(dir, sky.sun.xyz), sky.sun.w);
}

struct Clouds {
    cloud: f32,  // light lost per meter
    rain: f32,
    to_sun: f32, // optical depth
    to_sky: f32,
};

// Droplets on the grid: x, square root of thickness; then rain and depths, still packed.
fn grid(p: vec3<f32>) -> vec4<f32> {
    let uv = vec3<f32>((p.xz - sky.place.xy) / sky.extent.xz, p.y / sky.extent.y);
    let clamped = vec3<f32>(uv.xy, clamp(uv.z, 0.002, 0.998));
    let a = textureSampleLevel(old_clouds, repeat_sampler, clamped, 0.0);
    let b = textureSampleLevel(new_clouds, repeat_sampler, clamped, 0.0);
    // Without repeats the sky is clear outside the box; fade over its last cells.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let inside = max(sky.right.w, clamp(edge * 14.0, 0.0, 1.0));
    return mix(a, b, sky.extent.w) * inside;
}

fn unpack_depth(v: f32) -> f32 {
    return 8.0 * v / max(1.0 - v, 0.004);
}

// Clouds with detail finer than the grid. `fine` is 1 up close and 0 far away.
fn detailed(p: vec3<f32>, fine: f32) -> vec4<f32> {
    let cell = sky.detail.x;
    // Detail drifts with the clouds and slowly boils upward.
    let q = (p - vec3<f32>(sky.place.x, sky.detail.w * 0.6, sky.place.y)) / (cell * 9.0);
    let n = textureSampleLevel(noise_map, repeat_sampler, q, 0.0);
    // Clouds begin at an even height, so their undersides stay flatter than their tops.
    let above = mix(0.3, 1.0, clamp((p.y - sky.place.z) / (cell * 3.5), 0.0, 1.0));
    // Bend the grid's straight edges into billows.
    let bend = (vec3<f32>(n.x, n.y, n.z) - vec3<f32>(0.5, 0.5, 0.45)) * vec3<f32>(1.5, 1.1 * above, 1.5) * cell * sky.detail.y;
    var g = grid(p + bend);
    if (g.x < 0.004) {
        g.x = 0.0;
        return g;
    }
    var lumps = n.y * 0.55 + n.z * 0.30 + n.w * 0.15;
    if (fine > 0.01) {
        let m = textureSampleLevel(noise_map, repeat_sampler, q * 4.3 + n.xyz * 0.15, 0.0);
        lumps += ((m.y * 0.45 + m.z * 0.35 + m.w * 0.2) - 0.5) * 0.75 * fine;
    }
    // Eat into thin parts and leave the core alone.
    let bite = clamp(1.0 - lumps, 0.0, 1.0) * above * sky.detail.y * 0.75 * (1.0 - smoothstep(0.25, 0.75, g.x));
    g.x = clamp((g.x - bite) / max(1.0 - bite, 0.05), 0.0, 1.0);
    return g;
}

fn thickness(v: f32) -> f32 {
    return 0.2 * v * v;
}

// Rain hangs in streaks.
fn streaks(p: vec3<f32>) -> f32 {
    let q = vec3<f32>(p.x - sky.place.x, p.y * 0.06, p.z - sky.place.y) / (sky.detail.x * 7.0);
    let n = textureSampleLevel(noise_map, repeat_sampler, q, 0.0);
    return smoothstep(0.35, 0.85, n.y * 0.6 + n.z * 0.4) * 1.5;
}

// Share of sunlight that reaches the ground at a point, directly or bounced through the cloud:
// 1 / (1 + 3/4 depth (1 - g)) for droplets that scatter forward by g = 0.85.
fn ground_light(p: vec2<f32>) -> f32 {
    return 1.0 / (1.0 + 0.1125 * unpack_depth(grid(vec3<f32>(p.x, 0.0, p.y)).z));
}

fn plain(p: vec2<f32>, dist: f32) -> vec3<f32> {
    // Fields and woods: a few sizes of patches, blurred where they get smaller than a pixel.
    let a = textureSampleLevel(noise_map, repeat_sampler, vec3<f32>(p / 5200.0, 0.31), 0.0);
    let b = textureSampleLevel(noise_map, repeat_sampler, vec3<f32>(p / 900.0, 0.77), 0.0);
    let c = textureSampleLevel(noise_map, repeat_sampler, vec3<f32>(p / 60.0, 0.13), 0.0);
    let near = 1.0 / (1.0 + dist / 900.0);
    let mid = 1.0 / (1.0 + dist / 9000.0);
    var shade = 1.0 + (a.y - 0.5) * 1.1 + (b.z - 0.5) * 0.8 * mid + (c.x - 0.5) * 0.9 * near;
    let woods = smoothstep(0.52, 0.60, a.x + (b.x - 0.5) * 0.35);
    let color = mix(sky.ground.rgb, sky.ground.rgb * vec3<f32>(0.42, 0.55, 0.45), woods);
    return color * max(shade, 0.3);
}

@fragment
fn fs_march(in: Corner) -> @location(0) vec4<f32> {
    let dir = normalize(sky.ahead.xyz + sky.right.xyz * in.screen.x + sky.up.xyz * in.screen.y);
    let eye = sky.eye.xyz;
    let toward = dot(dir, sky.sun.xyz);
    let behind = clear_sky(dir);
    let horizon = clear_sky(normalize(vec3<f32>(dir.x, 0.004, dir.z)));
    var back = behind;

    // Clouds repeat for ever, but haze hides them in the end.
    var far = 60000.0;
    if (sky.ground.w > 0.5 && dir.y < -0.0005) {
        let t = max(eye.y, 0.5) / -dir.y;
        let p = eye.xz + dir.xz * t;
        let up = max(sky.sun.y, 0.0);
        let light = sky.sunlight.rgb * (up / PI) * ground_light(p) + sky.ambient.rgb;
        let clear = exp(-sky.fade.rgb * t);
        back = mix(horizon, plain(p, t) * light, clear);
        far = min(far, t);
    } else if (dir.y < 0.0) {
        back = horizon;
    }

    // The part of the ray between the lowest and highest cloud, on a round Earth.
    let low = sky.place.z;
    let high = sky.place.w;
    var start = 0.0;
    var end = 0.0;
    if (high > low) {
        let rise = select(min(dir.y, -1e-4), max(dir.y, 1e-4), dir.y >= 0.0);
        let a = (low - eye.y) / rise;
        let b = (high - eye.y) / rise;
        start = max(min(a, b), 0.0);
        end = min(max(a, b), far);
        // Curvature brings low clouds up from below the horizon.
        if (dir.y > -0.02 && eye.y < low) {
            let r = EARTH + eye.y;
            let s = r * dir.y;
            let reach_low = sqrt(max(s * s + (low - eye.y) * (2.0 * r), 0.0)) - s;
            let reach_high = sqrt(max(s * s + (high - eye.y) * (2.0 * r), 0.0)) - s;
            start = reach_low;
            end = min(reach_high, far);
        }
    }

    var through = 1.0;
    var light = vec3<f32>(0.0);
    var depth_sum = 0.0;
    var depth_weight = 1e-5;
    if (end > start) {
        let cell = sky.detail.x;
        let steps = i32(sky.detail.z);
        // Three rounds of scattering, each weaker, more even and less dimmed than the last.
        let p0 = mix(turned(toward, 0.8), turned(toward, -0.25), 0.35);
        let p1 = mix(turned(toward, 0.4), turned(toward, -0.12), 0.35);
        let p2 = 1.0 / (4.0 * PI);
        let sun = sky.sunlight.rgb * PI;
        let jitter = grain(in.position.xy);
        var t = start + jitter * max(cell * 0.3, start * 0.012);
        var strode = 0.0;
        for (var i = 0; i < steps; i = i + 1) {
            if (t >= end || through < 0.01) {
                break;
            }
            // Finer where it counts: near, and in the first skin of a cloud.
            let step = max(cell * 0.3, t * 0.012) * mix(1.6, 0.8, through);
            var p = eye + dir * t;
            p.y += dot(p.xz - eye.xz, p.xz - eye.xz) / (2.0 * EARTH);
            let rough = grid(p);
            // Empty air is crossed in long strides. The margin allows for bent edges.
            let around = max(rough.x, grid(p + vec3<f32>(0.0, cell * 0.8, 0.0)).x);
            if (strode >= 0.0 && around < 0.004 && rough.y < 0.03) {
                strode = step * 2.6;
                t += strode;
                continue;
            }
            if (strode > 0.0) {
                // Go back to where the cloud may have begun.
                t -= strode * (0.55 + 0.4 * jitter);
                strode = -1.0;
                continue;
            }
            strode = min(strode + 0.34, 0.0);
            let fine = 1.0 - smoothstep(cell * 25.0, cell * 80.0, t);
            let g = detailed(p, fine);
            let rain = 0.02 * g.y * g.y * streaks(p);
            let cloud = thickness(g.x);
            let loss = cloud + rain;
            if (loss > 1e-6) {
                // Nearby detail casts its own shadow; the grid knows about the rest.
                let s = sky.sun.xyz;
                let a = thickness(detailed(p + s * cell * 0.22, fine).x);
                let b = thickness(detailed(p + s * cell * 0.75, 0.0).x);
                let beyond = unpack_depth(grid(p + s * cell * 1.25).z);
                let to_sun = (a * 0.45 + b * 0.8) * cell + beyond;
                let glow = p0 * exp(-to_sun) + p1 * 0.55 * exp(-to_sun * 0.35) + p2 * 0.62 * exp(-to_sun * 0.075);
                let open = exp(-unpack_depth(g.w) * 0.11);
                let level = clamp((p.y - low) / max(high - low, 1.0), 0.0, 1.0);
                let from_sky = sky.ambient.rgb * (0.22 + 0.78 * open) * (0.75 + 0.25 * level);
                let bounce = (sky.ground.rgb + 0.04) * (sky.sunlight.rgb * max(s.y, 0.0) / PI + sky.ambient.rgb) * 0.35 * (1.0 - level);
                // Drops of rain hardly light each other.
                let source = (sun * glow + from_sky + bounce) * mix(1.0, 0.45, rain / loss);
                let kept = exp(-loss * step);
                let seen = through * (1.0 - kept);
                light += source * seen;
                depth_sum += t * seen;
                depth_weight += seen;
                through *= kept;
            }
            t += step;
        }
    }
    let covered = 1.0 - through;
    if (covered > 0.0) {
        // Air in front of the clouds fades them into the sky. It thins with height.
        let dist = depth_sum / depth_weight;
        let thin = 1.0 / (1.0 + max(dir.y, 0.0) * dist / 9000.0);
        let clear = exp(-sky.fade.rgb * dist * thin);
        light = light * clear + mix(horizon, behind, 0.5) * (1.0 - clear) * covered;
    }
    // Fog on the ground hides everything beyond it.
    var fog_path = min(max(sky.ahead.w - eye.y, 0.0) / max(dir.y, 1e-4), 60000.0);
    if (dir.y < 0.0) {
        fog_path = min(eye.y / max(-dir.y, 1e-4), 60000.0);
    }
    let unfogged = exp(-sky.up.w * fog_path);
    let fog = (sky.ambient.rgb + sky.sunlight.rgb * 0.08) * (0.3 + 0.7 * ground_light(eye.xz));
    let color = aces(mix(fog, back * through + light, unfogged) * sky.eye.w);
    let dither = (grain(in.position.yx + 17.0) - 0.5) / 255.0;
    // Below the ground there is no sun to be seen.
    let sun_seen = select(through * unfogged, 0.0, sky.ground.w > 0.5 && dir.y < 0.0);
    return vec4<f32>(color + dither, sun_seen);
}

@fragment
fn fs_lay(in: Corner) -> @location(0) vec4<f32> {
    let uv = vec2<f32>(in.screen.x, -in.screen.y) * 0.5 + 0.5;
    let texel = 0.65 / vec2<f32>(textureDimensions(flat_map));
    // Four blended samples smooth the grain of the small image.
    var c = textureSampleLevel(flat_map, smooth_sampler, uv + texel * vec2<f32>(1.0, 0.4), 0.0);
    c += textureSampleLevel(flat_map, smooth_sampler, uv + texel * vec2<f32>(-0.4, 1.0), 0.0);
    c += textureSampleLevel(flat_map, smooth_sampler, uv + texel * vec2<f32>(-1.0, -0.4), 0.0);
    c += textureSampleLevel(flat_map, smooth_sampler, uv + texel * vec2<f32>(0.4, -1.0), 0.0);
    c = c * 0.25;
    let dir = normalize(sky.ahead.xyz + sky.right.xyz * in.screen.x + sky.up.xyz * in.screen.y);
    let toward = dot(dir, sky.sun.xyz);
    // The sun is half a degree wide.
    let disc = smoothstep(0.999986, 0.999993, toward) * pow(c.a, 4.0);
    let bright = clamp(sky.sunlight.rgb * 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let dither = (grain(in.position.xy) - 0.5) / 255.0;
    return vec4<f32>(min(c.rgb + bright * disc + dither, vec3<f32>(1.0)), 1.0);
}
