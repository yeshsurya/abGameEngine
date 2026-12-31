
// Lava (appended to human_pbr.wgsl). See `lava.rs` in ab_physics. It comes in as ground does; its state is the temperature
// of the skin and of the core, thousands of K, thickness of the crust and of all of it, m.

@fragment
fn fs_lava(in: GroundOutput) -> @location(0) vec4<f32> {
    pixel = in.clip_position.xy;
    let to_eye = scene.camera_pos.xyz - in.world_pos;
    let dist = length3(to_eye);
    let v = to_eye / dist;
    let l = normalize(-scene.key_dir.xyz);
    let base = normalize(in.normal);
    let time = obj.extra_params.y;
    let speed = length2(in.flow);
    // Plates of crust ride on the flow; the pattern is started anew now and then, one copy fading into the other.
    let turn = time * 0.05;
    let a = fract(turn);
    let b = fract(turn + 0.5);
    let blend = abs(a - 0.5) * 2.0;
    let steep = abs(base.y) < 0.45;
    let at = select(in.world_pos.xz, vec2<f32>(in.world_pos.x + in.world_pos.z, in.world_pos.y * 1.5), steep);
    let p = at - in.flow * (a - 0.5) * 20.0;
    let q = at - in.flow * (b - 0.5) * 20.0 + vec2<f32>(3.7, 1.9);
    let plates_a = abs(patches(p * 3.2 + patches(p * 1.3) * 2.0) - 0.5) + 0.35 * abs(patches(p * 9.0) - 0.5);
    let plates_b = abs(patches(q * 3.2 + patches(q * 1.3) * 2.0) - 0.5) + 0.35 * abs(patches(q * 9.0) - 0.5);
    let plates = mix(plates_a, plates_b, blend);
    let fine = lumps(at * 1.7);
    // Moving lava tears its crust; a thick one that rests closes up.
    let crust = max(in.state.z, 0.0);
    let torn = clamp(0.05 + 0.9 * speed / (speed + 0.12) - 1.6 * crust, 0.0, 0.8);
    let open = 1.0 - smoothstep(torn * 0.55, torn * 0.55 + 0.05, plates);
    let alive = smoothstep(1.30, 1.36, in.state.y) * smoothstep(0.001, 0.01, in.state.w);
    let crack = open * alive;
    let hot = mix(in.state.x * (0.96 + 0.08 * fine), in.state.y - 0.04 * (1.0 - alive), crack);

    let e = 0.006 + dist * 0.0012;
    let slope = vec2<f32>(lumps((at + vec2<f32>(e, 0.0)) * 1.7) - fine, lumps((at + vec2<f32>(0.0, e)) * 1.7) - fine) / e;
    let n = normalize(base - vec3<f32>(slope.x, 0.0, slope.y) * 0.05 / (1.0 + dist * 0.1) * (1.0 - crack));
    let rock = vec3<f32>(0.030, 0.028, 0.029) * (0.6 + 0.9 * fine);
    let shade = sun_past_shadows(base, in.world_pos);
    let sun = scene.key_color.rgb * scene.key_color.w * shade;
    let sky = mix(scene.ambient_ground.rgb, scene.ambient_sky.rgb, n.y * 0.5 + 0.5);
    var lit = rock * (sun * max(dot(n, l), 0.0) / PI + sky * 0.9);
    // Fresh skin is glass and shines.
    lit += (min(cook_torrance_spec(n, v, l, 0.35, vec3<f32>(0.04)), vec3<f32>(1.2)) * sun * max(dot(n, l), 0.0)
        + scene.ambient_sky.rgb * fresnel_schlick(max(dot(n, v), 0.15), vec3<f32>(0.04)).x * 0.5) * (1.0 - crack);
    lit += incandescence(hot) * mix(0.45, 1.1, crack) / max(scene.ambient_sky.w, 0.05);
    return finish(lit, in.world_pos);
}
