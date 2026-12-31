// Shade where things touch. From the depth of what is seen, at half size: how much of the sky each point loses to what
// stands within a hand or a step of it. See `shadows.rs`.

struct Contact {
    // Half the view at one meter across and up, nearest and farthest depth, m.
    view: vec4<f32>,
    // Reach, m, strength, and size of the map.
    how: vec4<f32>,
};

@group(0) @binding(0) var<uniform> c: Contact;
@group(0) @binding(1) var depth_map: texture_2d<f32>;
@group(0) @binding(2) var shade_map: texture_2d<f32>;

@vertex
fn vs_all(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn far_at(p: vec2<i32>) -> f32 {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(c.how.zw) - vec2<i32>(1));
    let z = textureLoad(depth_map, q, 0).r;
    return c.view.z * c.view.w / max(c.view.w - z * (c.view.w - c.view.z), 1e-6);
}

// Place before the eye: right, up, ahead.
fn place(p: vec2<i32>) -> vec3<f32> {
    let d = far_at(p);
    let s = (vec2<f32>(p) + 0.5) / c.how.zw * 2.0 - 1.0;
    return vec3<f32>(s.x * c.view.x * d, -s.y * c.view.y * d, d);
}

@fragment
fn fs_shade(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(at.xy);
    let here = place(p);
    let reach = c.how.x;
    // Pixels that the reach covers here.
    let pixels = min(reach / (here.z * c.view.y) * 0.5 * c.how.w, 48.0);
    if (here.z > 0.98 * c.view.w || pixels < 1.5) {
        return vec4<f32>(1.0);
    }
    // The flatter neighbor on each axis belongs to the same face.
    let r = place(p + vec2<i32>(1, 0)) - here;
    let l = here - place(p - vec2<i32>(1, 0));
    let d = place(p + vec2<i32>(0, 1)) - here;
    let u = here - place(p - vec2<i32>(0, 1));
    let dx = select(l, r, abs(r.z) < abs(l.z));
    let dy = select(u, d, abs(d.z) < abs(u.z));
    var n = normalize(cross(dx, dy));
    n = n * select(-1.0, 1.0, dot(n, here) < 0.0);

    let turn = f32((p.x & 3) * 4 + (p.y & 3)) / 16.0 * 6.2831853;
    var shut = 0.0;
    let count = 11;
    for (var i = 0; i < count; i = i + 1) {
        let s = (f32(i) + 0.5) / f32(count);
        let a = f32(i) * 2.39996 + turn;
        let q = p + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * max(s * pixels, 1.0)));
        let to = place(q) - here;
        let long2 = dot(to, to);
        let long = sqrt(long2);
        let high = dot(to, n) / max(long, 1e-5);
        // Things farther away than the reach stand behind or before, not beside.
        let near = clamp(1.0 - long2 / (reach * reach), 0.0, 1.0);
        shut += max(high - 0.12 - 0.002 * here.z / max(long, 1e-4), 0.0) * near;
    }
    return vec4<f32>(clamp(1.0 - c.how.y * shut / f32(count), 0.0, 1.0));
}

// Evens out the pattern of 4 by 4 without crossing edges.
@fragment
fn fs_even(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(at.xy);
    let here = far_at(p);
    var sum = 0.0;
    var all = 0.0;
    for (var y = -2; y < 2; y = y + 1) {
        for (var x = -2; x < 2; x = x + 1) {
            let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(c.how.zw) - vec2<i32>(1));
            let w = max(1.0 - abs(far_at(q) - here) / (0.3 * c.how.x + 0.02 * here), 0.0) + 1e-4;
            sum += textureLoad(shade_map, q, 0).r * w;
            all += w;
        }
    }
    return vec4<f32>(sum / all);
}
