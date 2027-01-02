//! Bridges every physical simulation domain in `abGameEngine` to [`ab_audio::SoundStage`].
//!
//! [`PhysicsEar`] inspects live simulation state and transient events without stealing game-facing
//! queues (`take_impacts`, `take_breaks`, `take_broken`) and drives first-principles sound:
//! - [`PhysicsWorld`]: rigid-body Hertzian modal impacts, continuous frictional sliding/rolling,
//!   thermally-softened deformable [`MetalFrame`] chimes and fractures, APIC [`Water`] plunges and
//!   sloshing Minnaert bubbles, breaking [`Sea`] swells, [`Ground`] streams/rain/mudslides,
//!   crust-cracking [`Lava`], [`Wind`] turbulence & [`Wing`] airframe slipstream, and automatic
//!   Maekawa diffraction obstacles from walls and fixed structures.
//! - [`Fire`], [`GrassFire`], [`TreeFire`] & [`Whirl`]: Strahle combustion roar, wood pyrolysis
//!   pore crackle, wet-timber boiling steam hiss, and helical fire-whirl draft.
//! - [`SkyReport`] & [`Lightning`]: 3D tortuous-channel retarded N-wave thunder and raindrop patter.
//! - [`Sway`] & [`Meadow`]: storm-snapping tree limbs, canopy leaf rustle, and grass blade swish.
//! - [`Grains`] & [`Blast`]: collapsing sandcastle avalanches and sandstorm saltation abrasion.

use std::collections::HashMap;

use ab_audio::{
    ground_resistivity, hertz_impact, AcousticMaterial, AcousticObstacle, ContinuousKind,
    EmitterId, ModalBody, SoundStage,
};
use ab_math::Vec3;
use ab_physics::firewind::Whirl;
use ab_physics::material::{Metal, MetalKind};
use ab_physics::metal::Profile;
use ab_physics::{
    Blast, Fire, Grains, Lightning, MetalFrame, PhysicsWorld, RigidBody, Shape, SkyReport, Wood,
};
use ab_plants::{GrassFire, Meadow, Sway, TreeFire};

// Reserved persistent EmitterId ranges so independent domains never collide.
const EMIT_RUB_BASE: u32 = 100;
const EMIT_WATER_BASE: u32 = 200;
const EMIT_SEA: u32 = 240;
const EMIT_GROUND_STREAM: u32 = 250;
const EMIT_GROUND_MUD: u32 = 251;
const EMIT_GROUND_RAIN: u32 = 252;
const EMIT_LAVA: u32 = 260;
const EMIT_WIND_AMBIENT: u32 = 300;
const EMIT_WING_BASE: u32 = 310;
const EMIT_CAMPFIRE: u32 = 400;
const EMIT_WILDFIRE: u32 = 410;
const EMIT_WHIRL_BASE: u32 = 420;
const EMIT_SKY_RAIN: u32 = 500;
const EMIT_CANOPY_BASE: u32 = 600;
const EMIT_MEADOW: u32 = 650;
const EMIT_GRAINS_BASE: u32 = 700;
const EMIT_BLAST: u32 = 750;

/// Optional per-body acoustic override (e.g. a [`ab_physics::Timber`] log whose moisture and char
/// evolve over time while represented as a [`RigidBody`]).
#[derive(Clone, Copy, Debug)]
pub struct BodyAcousticOverride {
    pub material: AcousticMaterial,
}

/// Stateful acoustic observer coupling physics worlds and nature simulations to [`SoundStage`].
#[derive(Clone, Debug, Default)]
pub struct PhysicsEar {
    overrides: HashMap<usize, BodyAcousticOverride>,
    /// Previous water buoyancy push per body (N), used to detect sudden plunge entry splashes.
    prev_water_push: Vec<f32>,
    /// Previous ages of active lightning flashes so each flash triggers thunder exactly once.
    seen_flash_ages: Vec<f32>,
    lava_clink_timer: f32,
}

impl PhysicsEar {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears cached per-scene state when a game resets or switches scenes.
    pub fn reset(&mut self, stage: &mut SoundStage) {
        self.overrides.clear();
        self.prev_water_push.clear();
        self.seen_flash_ages.clear();
        self.lava_clink_timer = 0.0;
        stage.clear();
    }

    /// Tags a rigid body with exact wood species, moisture (`kg/kg`), and char share (`0..=1`).
    pub fn set_wood_body(&mut self, body_index: usize, wood: &Wood, moisture: f64, char_share: f64) {
        let mat = wood_acoustic_material(wood, moisture, char_share);
        self.overrides.insert(body_index, BodyAcousticOverride { material: mat });
    }

    /// Tags a rigid body with an explicit [`AcousticMaterial`] (e.g. stone, ice, glass, soil).
    pub fn set_body_material(&mut self, body_index: usize, material: AcousticMaterial) {
        self.overrides.insert(body_index, BodyAcousticOverride { material });
    }

    /// Observes a [`PhysicsWorld`] after stepping by `dt` seconds and emits all resulting spatial sounds.
    pub fn listen_world(&mut self, stage: &mut SoundStage, world: &mut PhysicsWorld, dt: f32) {
        let ear_pos = stage.listener.position;

        // 1. Sync atmospheric wind, ground porous resistivity, and Maekawa diffraction barriers.
        if let Some(wind) = &world.wind {
            let local_wind = wind.at(ear_pos.as_dvec3()).as_vec3();
            stage.medium.wind = local_wind;
            let u = local_wind.length();
            if u > 0.4 {
                // Obstacles / windbreaks nearby set characteristic vortex-shedding scale.
                let cyl_d = if wind.flow.is_some() || !wind.breaks.is_empty() { 0.14 } else { 0.06 };
                stage.set_emitter(
                    EmitterId(EMIT_WIND_AMBIENT),
                    ear_pos + stage.listener.forward * 1.6,
                    Vec3::ZERO,
                    0.82,
                    ContinuousKind::Aero {
                        wind_speed: u,
                        cylinder_diameter: cyl_d,
                        foliage_activity: 0.0,
                    },
                );
            }
        } else {
            stage.medium.wind = Vec3::ZERO;
        }

        if let Some(sea) = &world.sea {
            stage.medium.ground_height = Some(sea.level as f32);
            stage.medium.ground_resistivity = ground_resistivity::WATER_OR_STEEL;
        } else if let Some(ground) = &world.ground {
            let h = ground.height(ear_pos.x, ear_pos.z);
            stage.medium.ground_height = Some(h);
            if let Some(slot) = ground.slot(ear_pos.x, ear_pos.z) {
                let col = &ground.columns[slot];
                let soil = ground.soil_at(slot);
                stage.medium.ground_resistivity = if col.flow > 0.01 || col.wet > 0.85 {
                    ground_resistivity::WET_SOIL
                } else if soil.fine < 0.2 {
                    ground_resistivity::SAND
                } else {
                    ground_resistivity::GRASS
                };
            }
        } else if world.rigid.floor {
            stage.medium.ground_height = Some(0.0);
            stage.medium.ground_resistivity = ground_resistivity::ROCK;
        } else {
            stage.medium.ground_height = None;
        }

        // Gather Maekawa diffraction barriers from windbreak walls and large fixed rigid bodies.
        stage.obstacles.clear();
        if let Some(wind) = &world.wind {
            for brk in &wind.breaks {
                let base = wind
                    .land
                    .as_ref()
                    .map_or(0.0, |l| l.height(0.5 * (brk.from[0] + brk.to[0]), 0.5 * (brk.from[1] + brk.to[1])));
                stage.obstacles.push(AcousticObstacle::Wall {
                    from: brk.from,
                    to: brk.to,
                    base,
                    height: brk.tall,
                });
            }
        }
        for b in &world.rigid.bodies {
            if !b.is_fixed() || b.reach() < 0.35 || stage.obstacles.len() >= 20 {
                continue;
            }
            match &b.shape {
                Shape::Cuboid { half } => {
                    // Skip flat ground floor slabs; keep upright walls, blocks and buildings.
                    if half.y > 0.25 && (b.position.y + half.y) > 0.35 {
                        stage.obstacles.push(AcousticObstacle::Box {
                            center: b.position.as_vec3(),
                            half: half.as_vec3(),
                        });
                    }
                }
                Shape::Sphere { radius } if *radius > 0.35 => {
                    stage.obstacles.push(AcousticObstacle::Sphere {
                        center: b.position.as_vec3(),
                        radius: *radius as f32,
                    });
                }
                _ => {}
            }
        }

        // 2. Rigid-body Hertzian modal impacts.
        let floor_mat = if let Some(ground) = &world.ground {
            ground_surface_material(ground, ear_pos.x, ear_pos.z)
        } else {
            AcousticMaterial::STONE
        };

        for blow in world.rigid.take_blows() {
            let Some(body_a) = world.rigid.bodies.get(blow.a) else { continue };
            let mat_a = self.material_of_body(blow.a, body_a);
            let modal_a = modal_of_rigid(body_a, mat_a);

            let (mat_b, second_modal) = match blow.b.and_then(|idx| world.rigid.bodies.get(idx).map(|b| (idx, b))) {
                Some((idx_b, body_b)) => {
                    let mb = self.material_of_body(idx_b, body_b);
                    let mod_b = (!body_b.is_fixed()).then(|| (modal_of_rigid(body_b, mb), body_b.velocity.as_vec3()));
                    (mb, mod_b)
                }
                None => {
                    let fm = world
                        .ground
                        .as_ref()
                        .map_or(floor_mat, |g| ground_surface_material(g, blow.position.x as f32, blow.position.z as f32));
                    (fm, None)
                }
            };

            let mass_b = second_modal.as_ref().map(|(m, _)| (m.mass, m.radius));
            let hit = hertz_impact(modal_a.mass, modal_a.radius, &mat_a, mass_b, &mat_b, blow.speed);
            let pos = blow.position.as_vec3();

            if !body_a.is_fixed() {
                stage.emit_impact(pos, body_a.velocity.as_vec3(), &modal_a, &hit, 0.37);
            }
            if let Some((modal_b, vel_b)) = second_modal {
                stage.emit_impact(pos, vel_b, &modal_b, &hit, 0.43);
            }
        }

        // 3. Top-4 frictional sliding / rolling contacts.
        let mut rubs = world.rigid.rubs();
        rubs.sort_by(|a, b| {
            (b.normal_force * b.slide_speed)
                .total_cmp(&(a.normal_force * a.slide_speed))
        });
        for slot in 0..4 {
            let id = EmitterId(EMIT_RUB_BASE + slot as u32);
            if let Some(rub) = rubs.get(slot) {
                let mat_a = self.material_of_body(rub.a, &world.rigid.bodies[rub.a]);
                let hardness = ((mat_a.stiffness.log10() - 6.5) / 4.8).clamp(0.0, 1.0) as f32;
                let vel = world.rigid.bodies[rub.a].velocity.as_vec3();
                stage.set_emitter(
                    id,
                    rub.position.as_vec3(),
                    vel,
                    0.0,
                    ContinuousKind::Friction {
                        normal_force: rub.normal_force as f32,
                        slide_speed: rub.slide_speed as f32,
                        hardness,
                    },
                );
            } else {
                stage.remove_emitter(id);
            }
        }

        // 4. Deformable MetalFrame impacts & fractures (thermally softened!).
        for frame in &mut world.frames {
            let base_mat = metal_acoustic_material(&frame.metal);
            for hit in frame.take_frame_blows() {
                let temp = frame.nodes.get(hit.node).map_or(293.15, |n| n.temperature);
                let mat = base_mat.at_temperature(temp, frame.metal.melting);
                let modal = modal_of_frame(frame, mat);
                let striker = hit
                    .body
                    .and_then(|b| world.rigid.bodies.get(b).map(|rb| (b, rb)));
                let (striker_mass, striker_mat) = match striker {
                    Some((idx, rb)) => {
                        let sm = self.material_of_body(idx, rb);
                        (Some((rb.mass.max(0.05), rb.reach().max(0.01))), sm)
                    }
                    None => (None, floor_mat),
                };
                let hertz = hertz_impact(modal.mass, modal.radius, &mat, striker_mass, &striker_mat, hit.speed);
                let vel = frame.nodes.get(hit.node).map_or(Vec3::ZERO, |n| n.velocity.as_vec3());
                stage.emit_impact(hit.position.as_vec3(), vel, &modal, &hertz, 0.39);
            }

            for brk in frame.take_heard_breaks() {
                let Some(elem) = frame.elements.get(brk.element) else { continue };
                let [na, nb] = elem.nodes;
                let temp = 0.5 * (frame.nodes[na].temperature + frame.nodes[nb].temperature);
                let mat = base_mat.at_temperature(temp, frame.metal.melting);
                let modal = ModalBody::beam(
                    (elem.length * 1.5).max(0.08),
                    2.0 * elem.section.reach[0],
                    2.0 * elem.section.reach[1],
                    false,
                    mat,
                );
                let volume = elem.section.area * elem.length;
                let strain_energy = if brk.molten {
                    2.0
                } else {
                    ((frame.metal.yield_stress * frame.metal.yield_stress) * volume / (2.0 * mat.stiffness.max(1e6))) as f32
                };
                let vel = 0.5 * (frame.nodes[na].velocity + frame.nodes[nb].velocity);
                stage.emit_fracture(brk.position.as_vec3(), vel.as_vec3(), &modal, strain_energy.max(1.5));
            }
        }

        // 5. Tank Water: rigid-body plunges & turbulent slosh/hose Minnaert bubbles.
        self.prev_water_push.resize(world.rigid.bodies.len(), 0.0);
        if !world.waters.is_empty() {
            for (i, b) in world.rigid.bodies.iter().enumerate() {
                if b.is_fixed() {
                    continue;
                }
                let push_now = world.push_on(i).length() as f32;
                let prev = self.prev_water_push[i];
                self.prev_water_push[i] = push_now;
                let weight = (b.mass * 9.81) as f32;
                // Sudden buoyancy onset while moving fast = plunge cavity pinch-off splash!
                if prev < 0.12 * weight && push_now > 0.35 * weight && b.velocity.length() > 0.65 {
                    let ke = 0.5 * b.mass as f32 * (b.velocity.length_squared() as f32);
                    stage.emit_splash(
                        b.position.as_vec3(),
                        b.velocity.as_vec3(),
                        ke,
                        (b.reach() as f32 * 0.06).clamp(0.003, 0.025),
                    );
                }
            }

            for (w_idx, water) in world.waters.iter().enumerate().take(4) {
                let stride = (water.drops.len() / 240).max(1);
                let mut sum_pos = Vec3::ZERO;
                let mut sum_w = 0.0_f32;
                let mut fast_power = 0.0_f32;
                let drop_mass = (water.cell().powi(3) / 8.0) * 998.2;
                for d in water.drops.iter().step_by(stride) {
                    let v2 = d.velocity.length_squared();
                    if v2 > 0.35 || d.foam > 0.08 {
                        let w = v2 * (0.4 + 2.2 * d.foam);
                        sum_pos += d.position * w;
                        sum_w += w;
                        fast_power += 0.5 * drop_mass * w * stride as f32;
                    }
                }
                let id = EmitterId(EMIT_WATER_BASE + w_idx as u32);
                if fast_power > 0.2 && sum_w > 1e-4 {
                    stage.set_emitter(
                        id,
                        sum_pos / sum_w,
                        Vec3::ZERO,
                        0.15,
                        ContinuousKind::Fluid {
                            stream_power_w: fast_power * 1.8,
                            surf_break: (fast_power * 0.0015).min(0.8),
                            rain_mm_h: 0.0,
                        },
                    );
                } else {
                    stage.remove_emitter(id);
                }
            }
        }

        // 6. Open Sea swells & breaking whitecaps.
        if let Some(sea) = &world.sea {
            let energy: f64 = sea.waves.iter().map(|w| w.amplitude * w.amplitude).sum();
            let hs = 4.0 * (energy * 0.5).sqrt() as f32; // significant wave height, m
            if hs > 0.08 {
                let surf_pos = Vec3::new(ear_pos.x, sea.level as f32, ear_pos.z)
                    + Vec3::new(stage.listener.forward.x, 0.0, stage.listener.forward.z).normalize_or(Vec3::NEG_Z) * 4.0;
                stage.set_emitter(
                    EmitterId(EMIT_SEA),
                    surf_pos,
                    Vec3::ZERO,
                    0.75,
                    ContinuousKind::Fluid {
                        stream_power_w: hs * hs * 18.0,
                        surf_break: ((hs - 0.15) / 2.2).clamp(0.05, 1.3),
                        rain_mm_h: 0.0,
                    },
                );
            }
        }

        // 7. Ground streams, rain & mudflows.
        if let Some(ground) = &world.ground {
            let (flow_center, water_w, mud_w) = ground.acoustic_flow();
            if water_w > 0.15 {
                stage.set_emitter(
                    EmitterId(EMIT_GROUND_STREAM),
                    flow_center.as_vec3(),
                    Vec3::ZERO,
                    0.25,
                    ContinuousKind::Fluid {
                        stream_power_w: water_w,
                        surf_break: (water_w * 0.0005).min(0.5),
                        rain_mm_h: 0.0,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(EMIT_GROUND_STREAM));
            }

            if mud_w > 0.5 {
                stage.set_emitter(
                    EmitterId(EMIT_GROUND_MUD),
                    flow_center.as_vec3(),
                    Vec3::ZERO,
                    0.2,
                    ContinuousKind::Friction {
                        normal_force: (mud_w * 2.5).min(8000.0),
                        slide_speed: (mud_w * 0.01).sqrt().clamp(0.2, 4.0),
                        hardness: 0.12,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(EMIT_GROUND_MUD));
            }

            if ground.rain > 0.2 {
                let gy = ground.height(ear_pos.x, ear_pos.z);
                stage.set_emitter(
                    EmitterId(EMIT_GROUND_RAIN),
                    Vec3::new(ear_pos.x, gy + 0.5, ear_pos.z),
                    Vec3::ZERO,
                    0.88,
                    ContinuousKind::Fluid {
                        stream_power_w: 0.0,
                        surf_break: 0.0,
                        rain_mm_h: ground.rain,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(EMIT_GROUND_RAIN));
            }
        }

        // 8. Lava crust tearing, viscous glow & boiling water steam.
        if let (Some(lava), Some(ground)) = (&world.lava, &world.ground) {
            let mut center = Vec3::ZERO;
            let mut weight = 0.0_f32;
            let mut hot_area = 0.0_f32;
            let mut steam: f32 = lava.steam.iter().map(|s| s.1).sum();
            let mut crusted_spots = 0_usize;
            let cell_area = lava.cell * lava.cell;
            for (idx, s) in lava.spots.iter().enumerate() {
                if s.deep <= 0.005 {
                    continue;
                }
                let [x, z] = ground.place(idx);
                let y = ground.columns[idx].top + s.deep;
                let glow = ((s.core - 1250.0) / 180.0).clamp(0.05, 1.0);
                center += Vec3::new(x, y, z) * glow;
                weight += glow;
                hot_area += cell_area * glow;
                if s.crust > 0.004 && s.core > 1345.0 {
                    crusted_spots += 1;
                }
                let wet_water = ground.columns[idx].flow + ground.columns[idx].wet * 0.02;
                if wet_water > 0.015 && s.core > 900.0 {
                    steam += cell_area * wet_water.min(0.2) * 0.08;
                }
            }
            if weight > 0.01 {
                let pos = center / weight;
                stage.set_emitter(
                    EmitterId(EMIT_LAVA),
                    pos,
                    Vec3::ZERO,
                    0.2,
                    ContinuousKind::Fire {
                        heat_power_w: hot_area * 18_000.0,
                        pyrolysis_crackle: (crusted_spots as f32 * 0.015).min(0.8),
                        steam_kg_s: steam,
                        whirl_spin: 0.0,
                    },
                );
                self.lava_clink_timer += dt * (crusted_spots as f32 * 0.04).min(3.5);
                if self.lava_clink_timer >= 1.0 {
                    self.lava_clink_timer = 0.0;
                    let shard = ModalBody::plate(0.18, 0.14, 0.012, AcousticMaterial::BASALT_CRUST);
                    stage.emit_fracture(pos, Vec3::ZERO, &shard, 0.45);
                }
            } else {
                stage.remove_emitter(EmitterId(EMIT_LAVA));
            }
        }

        // 9. Winged bodies (gliders / aircraft airframe slipstream with live Doppler).
        for (idx, wing) in world.wings.iter().enumerate().take(4) {
            if let Some(body) = world.rigid.bodies.get(wing.body) {
                let wind_v = world.wind.as_ref().map_or(ab_math::DVec3::ZERO, |w| w.at(body.position));
                let airspeed = (body.velocity - wind_v).length() as f32;
                if airspeed > 1.0 {
                    stage.set_emitter(
                        EmitterId(EMIT_WING_BASE + idx as u32),
                        body.position.as_vec3(),
                        body.velocity.as_vec3(),
                        0.0,
                        ContinuousKind::Aero {
                            wind_speed: airspeed * 0.85,
                            cylinder_diameter: 0.035,
                            foliage_activity: 0.0,
                        },
                    );
                }
            }
        }
    }

    /// Observes a wood [`Fire`] (campfire, burning planks/crates) for roar, crackle and wet-wood steam.
    pub fn listen_fire(&mut self, stage: &mut SoundStage, fire: &Fire) {
        let mut center = ab_math::DVec3::ZERO;
        let mut weight = 0.0_f64;
        let mut total_power = 0.0_f64;
        let mut crackle = 0.0_f64;
        let mut steam = 0.0_f64;

        for b in &fire.pieces {
            let p = b.flame.power + b.timber.fumes.glow;
            let s = b.timber.fumes.steam + b.timber.fumes.rain;
            let w = p + s * 2.0e5;
            if w > 1.0 {
                center += b.position * w;
                weight += w;
                total_power += p;
                crackle += b.timber.fumes.gas * 450.0 + (b.timber.fumes.glow / 40_000.0);
                steam += s;
            }
        }
        if weight > 1.0 {
            stage.set_emitter(
                EmitterId(EMIT_CAMPFIRE),
                (center / weight).as_vec3(),
                Vec3::ZERO,
                0.08,
                ContinuousKind::Fire {
                    heat_power_w: total_power as f32,
                    pyrolysis_crackle: (crackle as f32).min(2.5),
                    steam_kg_s: steam as f32,
                    whirl_spin: 0.0,
                },
            );
        } else {
            stage.remove_emitter(EmitterId(EMIT_CAMPFIRE));
        }
    }

    /// Observes grass wildfire fronts, burning tree crowns, and helical fire whirls.
    pub fn listen_wildfire(
        &mut self,
        stage: &mut SoundStage,
        grass: Option<&GrassFire>,
        tree_fires: &[(&TreeFire, Vec3)],
        whirls: &[Whirl],
    ) {
        let mut center = Vec3::ZERO;
        let mut total_power = 0.0_f32;
        let mut crackle = 0.0_f32;

        if let Some(gf) = grass {
            for p in gf.plumes(8.0) {
                center += p.at.as_vec3() * p.power;
                total_power += p.power;
                crackle += p.power * 2.5e-6;
            }
        }
        for (tf, at) in tree_fires {
            let p = tf.power();
            if p > 10.0 {
                center += (*at + Vec3::Y * 3.0) * p;
                total_power += p;
                crackle += p * 6.0e-6;
            }
        }

        if total_power > 50.0 {
            stage.set_emitter(
                EmitterId(EMIT_WILDFIRE),
                center / total_power,
                Vec3::ZERO,
                0.22,
                ContinuousKind::Fire {
                    heat_power_w: total_power,
                    pyrolysis_crackle: crackle.min(3.0),
                    steam_kg_s: 0.0,
                    whirl_spin: 0.0,
                },
            );
        } else {
            stage.remove_emitter(EmitterId(EMIT_WILDFIRE));
        }

        for slot in 0..3 {
            let id = EmitterId(EMIT_WHIRL_BASE + slot as u32);
            if let Some(w) = whirls.get(slot) {
                // Heskestad inverse estimate: power ~ (tall / 0.235)^2.5 kW.
                let est_power = ((w.tall.max(0.8) / 0.235).powf(2.5) * 1000.0).clamp(1.5e5, 8.0e6);
                stage.set_emitter(
                    id,
                    w.at.as_vec3() + Vec3::Y * (0.4 * w.tall),
                    Vec3::ZERO,
                    0.05,
                    ContinuousKind::Fire {
                        heat_power_w: est_power,
                        pyrolysis_crackle: 0.6,
                        steam_kg_s: 0.0,
                        whirl_spin: (w.spin.abs() * 0.15).clamp(0.4, 3.0),
                    },
                );
            } else {
                stage.remove_emitter(id);
            }
        }
    }

    /// Observes a simulated [`SkyReport`] and [`Lightning`] for rain patter and 3D branched thunder.
    pub fn listen_sky(
        &mut self,
        stage: &mut SoundStage,
        sky: Option<&SkyReport>,
        lightning: &Lightning,
        surface_temperature_k: Option<f32>,
    ) {
        if let Some(t) = surface_temperature_k {
            stage.medium.temperature = t.clamp(220.0, 335.0);
        }
        if let Some(rep) = sky {
            if rep.rain_rate > 0.15 {
                let ear = stage.listener.position;
                stage.set_emitter(
                    EmitterId(EMIT_SKY_RAIN),
                    ear + Vec3::Y * 0.4,
                    Vec3::ZERO,
                    0.92,
                    ContinuousKind::Fluid {
                        stream_power_w: 0.0,
                        surf_break: 0.0,
                        rain_mm_h: rep.rain_rate,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(EMIT_SKY_RAIN));
            }
        }

        // Detect newly struck flashes: any flash younger than our previously recorded ages (or newly appended).
        let mut next_ages = Vec::with_capacity(lightning.flashes.len());
        for (i, flash) in lightning.flashes.iter().enumerate() {
            let is_new = match self.seen_flash_ages.get(i) {
                Some(&prev_age) => flash.age < prev_age,
                None => flash.age < 1.5,
            };
            if is_new && !flash.sparks.is_empty() {
                let segments: Vec<(Vec3, Vec3, f32)> = flash
                    .sparks
                    .iter()
                    .map(|s| (s.from, s.to, s.strength))
                    .collect();
                stage.emit_thunder(&segments);
            }
            next_ages.push(flash.age);
        }
        self.seen_flash_ages = next_ages;
    }

    /// Observes swaying trees (snapping branches + canopy leaf rustle) and bending meadow grass.
    pub fn listen_plants(
        &mut self,
        stage: &mut SoundStage,
        trees: &mut [(&mut Sway, Vec3)],
        meadow: Option<(&Meadow, f32)>,
    ) {
        let mut crowns: Vec<(Vec3, f32)> = Vec::with_capacity(trees.len());
        for (sway, origin) in trees.iter_mut() {
            for brk in sway.take_heard_broken() {
                let len = f64::from((brk.end - brk.at).length().max(0.4));
                let d = f64::from(2.0 * brk.radius.max(0.015));
                let branch = ModalBody::beam(len, d, d, false, AcousticMaterial::PINE);
                // Elastic bending energy released at rupture ~ sigma^2 * V / (6 E).
                let energy = (brk.mass * 28.0 + brk.radius * 900.0).max(2.0);
                stage.emit_fracture(*origin + brk.at, brk.velocity, &branch, energy);
            }
            let (crown_pos, rustle) = sway.canopy_activity(*origin);
            if rustle > 0.01 {
                crowns.push((crown_pos, rustle));
            }
        }

        let ear = stage.listener.position;
        crowns.sort_by(|a, b| {
            let sa = a.1 / (1.0 + a.0.distance_squared(ear));
            let sb = b.1 / (1.0 + b.0.distance_squared(ear));
            sb.total_cmp(&sa)
        });
        for slot in 0..3 {
            let id = EmitterId(EMIT_CANOPY_BASE + slot as u32);
            if let Some(&(pos, rustle)) = crowns.get(slot) {
                stage.set_emitter(
                    id,
                    pos,
                    Vec3::ZERO,
                    0.18,
                    ContinuousKind::Aero {
                        wind_speed: stage.medium.wind.length() * 0.4,
                        cylinder_diameter: 0.025,
                        foliage_activity: rustle,
                    },
                );
            } else {
                stage.remove_emitter(id);
            }
        }

        if let Some((m, ground_y)) = meadow {
            let (pos, swish) = m.swish_activity(ground_y);
            if swish > 0.015 {
                stage.set_emitter(
                    EmitterId(EMIT_MEADOW),
                    pos,
                    Vec3::ZERO,
                    0.55,
                    ContinuousKind::Aero {
                        wind_speed: 0.0,
                        cylinder_diameter: 0.01,
                        foliage_activity: swish,
                    },
                );
            } else {
                stage.remove_emitter(EmitterId(EMIT_MEADOW));
            }
        }
    }

    /// Observes loose sand [`Grains`] (collapsing sandcastles, pouring heaps).
    pub fn listen_grains(&mut self, stage: &mut SoundStage, slot: u32, grains: &Grains) {
        let stride = (grains.grains.len() / 200).max(1);
        let mut center = Vec3::ZERO;
        let mut moving = 0.0_f32;
        let mut speed_sum = 0.0_f32;
        for g in grains.grains.iter().step_by(stride) {
            let v = g.velocity.length();
            if v > 0.06 {
                center += g.at * v;
                speed_sum += v * v;
                moving += v;
            }
        }
        let id = EmitterId(EMIT_GRAINS_BASE + (slot & 7));
        if moving > 0.15 {
            let avg_v = (speed_sum / moving).clamp(0.05, 6.0);
            let active_mass = moving * stride as f32 * grains.radius.powi(3) * 8500.0;
            stage.set_emitter(
                id,
                center / moving,
                Vec3::ZERO,
                0.05,
                ContinuousKind::Friction {
                    normal_force: (active_mass * 9.81).max(0.5),
                    slide_speed: avg_v,
                    hardness: 0.35,
                },
            );
        } else {
            stage.remove_emitter(id);
        }
    }

    /// Observes a streaming sandstorm [`Blast`] abrading objects near `focus`.
    pub fn listen_blast(&mut self, stage: &mut SoundStage, blast: &Blast, flux: f32, focus: Vec3) {
        let power = blast.energy(flux, 0.15);
        if power > 0.02 {
            stage.set_emitter(
                EmitterId(EMIT_BLAST),
                focus + Vec3::Y * 0.25,
                Vec3::ZERO,
                0.65,
                ContinuousKind::Friction {
                    normal_force: (power * 35.0).min(400.0),
                    slide_speed: blast.speed(0.15).min(18.0),
                    hardness: 0.72,
                },
            );
        } else {
            stage.remove_emitter(EmitterId(EMIT_BLAST));
        }
    }

    /// Emits a biomechanical footfall impact for a walking [`ab_animation::Humanoid`] or [`ab_animation::Ragdoll`].
    pub fn emit_footstep(&self, stage: &mut SoundStage, position: Vec3, body_mass_kg: f32, step_speed_mps: f32) {
        let ground_mat = match stage.medium.ground_resistivity {
            r if r >= ground_resistivity::ROCK => AcousticMaterial::STONE,
            r if r >= ground_resistivity::WET_SOIL => AcousticMaterial::SOFT_MUD,
            _ => AcousticMaterial::FIRM_SOIL,
        };
        let foot_mass = (f64::from(body_mass_kg) * 0.06).clamp(1.2, 9.0);
        let modal = ModalBody::block(0.12, 0.04, 0.05, ground_mat);
        let hit = hertz_impact(
            foot_mass,
            0.05,
            &AcousticMaterial::FIRM_SOIL,
            None,
            &ground_mat,
            f64::from(step_speed_mps.clamp(0.3, 4.5)),
        );
        stage.emit_impact(position, Vec3::ZERO, &modal, &hit, 0.5);
    }

    fn material_of_body(&self, idx: usize, body: &RigidBody) -> AcousticMaterial {
        if let Some(ov) = self.overrides.get(&idx) {
            return ov.material;
        }
        let eff_density = body.mass / body.volume().max(1e-6);
        // Detect non-metal materials created via `RigidBody::with_density(...)` in labs (wood, ice, stone, drums).
        if (eff_density - body.metal.density).abs() > 120.0 {
            return match eff_density {
                d if d < 240.0 => AcousticMaterial::BALSA,
                d if d < 400.0 => {
                    // Thin-walled hollow steel drum / boat shell!
                    let mut drum = AcousticMaterial::MILD_STEEL;
                    drum.density = d;
                    drum.stiffness = 18.0e9;
                    drum.loss = 9.0e-4;
                    drum
                }
                d if d < 780.0 => AcousticMaterial::PINE,
                d if (880.0..=960.0).contains(&d) => AcousticMaterial::ICE,
                d if (2100.0..=3200.0).contains(&d) => AcousticMaterial::STONE,
                _ => metal_acoustic_material(&body.metal),
            };
        }
        metal_acoustic_material(&body.metal)
    }
}

/// Converts a physics [`Metal`] into its constitutive [`AcousticMaterial`].
pub fn metal_acoustic_material(metal: &Metal) -> AcousticMaterial {
    let (loss, hf_loss, fibrous) = match metal.kind {
        MetalKind::AlloySteel => (1.6e-4, 1.2e-7, 0.04),
        MetalKind::Aluminum => (1.8e-4, 1.5e-7, 0.06),
        MetalKind::MildSteel => (3.0e-4, 2.0e-7, 0.08),
        MetalKind::Copper => (5.5e-4, 3.5e-7, 0.12),
        MetalKind::CastIron => (2.2e-3, 9.0e-7, 0.0),
        MetalKind::Wood => (0.015, 4.5e-6, 0.90),
    };
    AcousticMaterial {
        name: metal.name,
        stiffness: metal.stiffness,
        density: metal.density,
        poisson: metal.poisson,
        loss,
        hf_loss,
        fibrous,
    }
}

/// Converts a [`Wood`] species at `moisture` (`kg/kg`) and `char_share` (`0..=1`) into [`AcousticMaterial`].
pub fn wood_acoustic_material(wood: &Wood, moisture: f64, char_share: f64) -> AcousticMaterial {
    let wall_sat = (moisture / ab_physics::wood::WALLS_FULL).clamp(0.0, 1.0);
    let e_wood = wood.dry.stiffness * (1.0 - wall_sat) + wood.green.stiffness * wall_sat;
    let sound = (1.0 - char_share.clamp(0.0, 0.95)).powi(2);
    let stiffness = (e_wood * sound).max(2.0e8);
    let density = (wood.gravity * 1000.0 * (1.0 + moisture) * (1.0 - 0.8 * char_share)).max(110.0);
    let loss = (0.013 + 0.038 * (moisture as f32).min(1.0) + 0.05 * char_share as f32).min(0.22);
    AcousticMaterial {
        name: wood.name,
        stiffness,
        density,
        poisson: 0.35,
        loss,
        hf_loss: 4.5e-6 + 1.0e-5 * (moisture as f32).min(1.0),
        fibrous: (0.90 - 0.65 * char_share as f32).clamp(0.15, 0.95),
    }
}

fn ground_surface_material(ground: &ab_physics::Ground, x: f32, z: f32) -> AcousticMaterial {
    let Some(slot) = ground.slot(x, z) else {
        return AcousticMaterial::FIRM_SOIL;
    };
    let col = &ground.columns[slot];
    if col.flow > 0.03 || col.wet > 0.85 {
        return AcousticMaterial::SOFT_MUD;
    }
    let soil = ground.soil_at(slot);
    if soil.cohesion > 1.0e6 {
        return AcousticMaterial::STONE;
    }
    let mut mat = AcousticMaterial::FIRM_SOIL;
    mat.stiffness = f64::from(soil.stiffness(col.wet).max(15_000.0)) * 250.0;
    mat.density = f64::from(soil.density(col.wet));
    mat
}

fn modal_of_rigid(body: &RigidBody, mat: AcousticMaterial) -> ModalBody {
    match &body.shape {
        Shape::Sphere { radius } => ModalBody::sphere(*radius, mat),
        Shape::Cuboid { half } => ModalBody::block(half.x, half.y, half.z, mat),
        Shape::Capsule { half_length, radius } => {
            ModalBody::beam(2.0 * (half_length + radius), 2.0 * radius, 2.0 * radius, false, mat)
        }
        Shape::Hull(_) => {
            let (lo, hi) = body.bounds();
            let h = (hi - lo) * 0.5;
            ModalBody::block(h.x, h.y, h.z, mat)
        }
    }
}

fn modal_of_frame(frame: &MetalFrame, mat: AcousticMaterial) -> ModalBody {
    let (mut lo, mut hi) = (ab_math::DVec3::INFINITY, ab_math::DVec3::NEG_INFINITY);
    let mut clamped = false;
    for n in &frame.nodes {
        lo = lo.min(n.position);
        hi = hi.max(n.position);
        clamped |= n.hold.position;
    }
    let span = (hi - lo).max(ab_math::DVec3::splat(0.05));
    if !frame.panels.is_empty() {
        let thick = frame
            .elements
            .first()
            .map_or(0.004, |e| match e.section.profile {
                Profile::Strip { thickness } => thickness,
                _ => 2.0 * e.section.reach[0].min(e.section.reach[1]),
            });
        let mut dims = [span.x, span.y, span.z];
        dims.sort_by(|a, b| a.total_cmp(b));
        return ModalBody::plate(dims[2], dims[1], thick, mat);
    }
    let (t1, t2) = frame
        .elements
        .first()
        .map_or((0.02, 0.02), |e| (2.0 * e.section.reach[0], 2.0 * e.section.reach[1]));
    let length = span.max_element().max(0.1);
    ModalBody::beam(length, t1, t2, clamped, mat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_math::{DQuat, DVec3};
    use ab_physics::material::ALLOY_STEEL;

    #[test]
    fn physics_ear_turns_falling_steel_sphere_collision_into_audible_ring() {
        let mut world = PhysicsWorld::default();
        world.add_body(RigidBody::new(
            Shape::Sphere { radius: 0.08 },
            ALLOY_STEEL,
            DVec3::new(0.0, 0.45, 0.0),
            DQuat::IDENTITY,
        ));

        let mut stage = SoundStage::new(24_000.0);
        stage.listener.position = Vec3::new(0.0, 1.0, 2.0);
        let mut ear = PhysicsEar::new();

        let mut peak_rms = 0.0_f32;
        let mut buf = vec![0.0_f32; 400 * 2];
        for _ in 0..35 {
            world.step(1.0 / 60.0);
            ear.listen_world(&mut stage, &mut world, 1.0 / 60.0);
            stage.render_stereo(&mut buf);
            peak_rms = peak_rms.max(stage.rms_level());
        }
        assert!(peak_rms > 1e-4, "expected audible modal impact ring, got rms {peak_rms}");
    }
}

