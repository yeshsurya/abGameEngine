//! Fire on wood: flames, glowing char, sparks, and what wind and rain do to them.
//!
//! Pieces of wood ([`Timber`]) heat each other. Hot wood gives off gas; once there is enough of it and a flame or
//! great heat lights it, it burns above the piece and heats it further. A single thick log loses
//! more heat than its own flame returns and goes out; logs that face each other keep each other going. None of this
//! is scripted. When the gas is spent, the char glows as fast as air reaches it, so wind makes embers brighter.
//!
//! Sources:
//! - Gas flow at which flames start and stop, 2.5 g/m^2 and second, and heat of wood, 17.5 MJ/kg: review by
//!   Bartlett, Hadden & Bisby (2019).
//! - Height of flames: Heskestad (1983). Lean in wind: Putnam (1965). Warmth of the rising
//!   air: Heskestad's plume. Its speed: McCaffrey (1979), from memory.
//! - Heat that a flame gives back to its log, the draft between logs, the share of radiation, how flames of neighbors merge, and all about
//!   sparks are estimates.

use ab_math::{DQuat, DVec3};

use crate::rigid::RigidBody;
use crate::smoke::{Mix, Source};
use crate::wind::Wind;
use crate::wood::{Around, Timber, CHAR_HEAT};

/// Gas below which flames cannot live, kg per m^2 and second.
pub const LEAST_GAS: f64 = 0.0025;
/// Heat of the gas, J/kg: that of wood less what its char holds back.
pub const GAS_HEAT: f64 = 13.9e6;
/// Share of the heat of a wood flame that shines away.
const SHINES: f64 = 0.3;
const STEFAN_BOLTZMANN: f64 = 5.67e-8;

/// Height of flames above a fire that gives off `power`, W, and is `across` m wide, in still air, m.
pub fn flame_height(power: f64, across: f64) -> f64 {
    (0.235 * (power / 1000.0).max(0.0).powf(0.4) - 1.02 * across).max(0.0)
}

/// Direction in which flames of a length lean in wind.
pub fn lean(length: f64, wind: DVec3) -> DVec3 {
    let along = DVec3::new(wind.x, 0.0, wind.z);
    let upright = (1.0 + 4.0 * along.length_squared() / (9.81 * length.max(0.05))).powf(-0.5);
    DVec3::Y * upright + along.normalize_or_zero() * (1.0 - upright * upright).max(0.0).sqrt()
}

/// How much warmer than the air it is at a height above a fire, K.
pub fn plume_warmth(power: f64, above: f64) -> f64 {
    (25.0 * (0.7 * power / 1000.0).max(0.0).powf(2.0 / 3.0) * above.max(0.05).powf(-5.0 / 3.0)).min(900.0)
}

/// Speed of the air that rises there, m/s.
pub fn plume_speed(power: f64, above: f64) -> f64 {
    let q = (power / 1000.0).max(1e-3);
    let z = above.max(0.05);
    (6.84 * z.sqrt()).min(1.93 * q.powf(0.2)).min(1.12 * q.powf(1.0 / 3.0) * z.powf(-1.0 / 3.0) * 1.6)
}

/// Whether a piece has flames, and how strong they are.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flame {
    pub on: bool,
    /// Gas from the wood, smoothed over a few seconds, kg per m^2 and second.
    pub gas: f64,
    /// Heat of the flames, W.
    pub power: f64,
    /// Smoke, kg/s.
    pub smoke: Mix,
}

impl Flame {
    /// Heat that the flames of a piece give back to its surface, W/m^2: thin ones are bathed in them.
    pub fn back(&self, thick: f64, skin: f64) -> f64 {
        if !self.on {
            return 0.0;
        }
        let touch = 12.0 * (0.05 / thick.max(0.003)).powf(0.4) * (1200.0 - skin).max(0.0);
        let strong = (self.gas / 0.005).clamp(0.5, 1.0);
        (16_000.0 + touch) * strong
    }

    /// Looks at what the wood gave off. `lit` tells whether another flame reaches the piece.
    pub fn follow(&mut self, timber: &Timber, lit: bool, wind: f64, dt: f64) {
        let area = timber.surface().max(1e-6);
        let now = timber.fumes.gas / area;
        self.gas += (now - self.gas) * (dt / 5.0).min(1.0);
        // Steam thins the gas, and wind tears small flames off.
        let steam = timber.fumes.steam / area;
        let needs = LEAST_GAS * (1.0 + (wind / 7.0).powi(2)) * (1.0 + 0.5 * steam / 0.004);
        let burns = self.gas > needs && (self.on || lit || timber.skin() > 873.0);
        self.on = burns;
        self.power = if burns { timber.fumes.gas * GAS_HEAT } else { 0.0 };
        // Gas of a piece that lies in the flames of another mostly burns there, unless steam smothers it.
        let smothers = (1.5 - 0.5 * timber.fumes.steam / timber.fumes.gas.max(1e-12)).clamp(0.0, 1.0);
        let share = if burns { 1.0 } else if lit { 0.95 * smothers } else { 0.0 };
        self.smoke = Mix::of_wood(timber.fumes.gas, timber.fumes.steam + timber.fumes.rain, timber.fumes.glow / CHAR_HEAT, timber.skin(), share);
    }
}

/// A piece of wood in a fire.
#[derive(Clone, Debug)]
pub struct Burning {
    pub timber: Timber,
    /// Middle, and turn from grain along `y`.
    pub position: DVec3,
    pub rotation: DQuat,
    pub flame: Flame,
    /// Heat that reached it in the last step from all but its own flame, W/m^2.
    pub received: f64,
    /// Outside heat, W/m^2, as of a burner or a match, and seconds that it still lasts.
    pub torch: (f64, f64),
    pub under_water: f64,
}

impl Burning {
    fn ends(&self) -> [DVec3; 2] {
        let half = self.rotation * DVec3::Y * (self.timber.size[2] / 2.0);
        [self.position - half, self.position + half]
    }

    /// Thickness now, m.
    fn thick(&self) -> f64 {
        let [a, b, _] = self.timber.extent();
        (a * b).sqrt()
    }

    /// Temperature at which it glows, K.
    pub fn glow(&self) -> f64 {
        self.timber.skin()
    }
}

/// Flames as they stand now, for light, heat and drawing.
#[derive(Clone, Copy, Debug)]
pub struct Tongue {
    pub from: DVec3,
    pub to: DVec3,
    /// Tip above the middle.
    pub tip: DVec3,
    pub width: f64,
    pub power: f64,
}

/// A bit of glowing char in the air.
#[derive(Clone, Copy, Debug)]
pub struct Spark {
    pub position: DVec3,
    pub velocity: DVec3,
    /// Thickness, m.
    pub size: f64,
    /// Seconds that it still glows.
    pub left: f64,
}

/// Everything that burns in one place.
#[derive(Clone, Debug)]
pub struct Fire {
    pub pieces: Vec<Burning>,
    pub sparks: Vec<Spark>,
    /// Weather around it; heat and water in it are not used.
    pub around: Around,
    /// Ground on which sparks land.
    pub ground: f64,
    landed: Vec<Spark>,
    seed: u32,
    due: f64,
}

impl Default for Fire {
    fn default() -> Self {
        Self { pieces: Vec::new(), sparks: Vec::new(), around: Around::default(), ground: 0.0, landed: Vec::new(), seed: 9, due: 0.0 }
    }
}

const MOST_SPARKS: usize = 600;

impl Fire {
    /// Adds a piece with its middle at a place; the grain lies along `y` before turning.
    pub fn add(&mut self, timber: Timber, position: DVec3, rotation: DQuat) -> usize {
        self.pieces.push(Burning { timber, position, rotation, flame: Flame::default(), received: 0.0, torch: (0.0, 0.0), under_water: 0.0 });
        self.pieces.len() - 1
    }

    /// Holds a burner to a piece: a match gives about 20 kW/m^2, a torch 50.
    pub fn light(&mut self, piece: usize, heat: f64, seconds: f64) {
        self.pieces[piece].torch = (heat, seconds);
    }

    /// Moves pieces with their bodies, which get lighter and thinner as they burn.
    pub fn follow(&mut self, piece: usize, body: &mut RigidBody) {
        let p = &mut self.pieces[piece];
        (p.position, p.rotation) = (body.position, body.rotation);
        p.timber.refresh(body);
    }

    /// Heat of all flames, W.
    pub fn power(&self) -> f64 {
        self.pieces.iter().map(|p| p.flame.power).sum()
    }

    /// Heat of all glowing char, W.
    pub fn embers(&self) -> f64 {
        self.pieces.iter().map(|p| p.timber.fumes.glow).sum()
    }

    pub fn is_out(&self) -> bool {
        self.pieces.iter().all(|p| !p.flame.on && p.timber.fumes.glow <= 0.0 && p.torch.1 <= 0.0)
    }

    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.seed >> 8) / f64::from(1 << 24)
    }

    fn wind_at(&self, wind: Option<&Wind>, p: DVec3) -> DVec3 {
        wind.map_or(DVec3::ZERO, |w| w.at(p))
    }

    /// Flames of all pieces. Those close together join and stand higher.
    pub fn tongues(&self, wind: Option<&Wind>) -> Vec<Tongue> {
        let on: Vec<&Burning> = self.pieces.iter().filter(|p| p.flame.on).collect();
        on.iter()
            .map(|p| {
                let (mut power, mut foot) = (0.0, 0.0);
                for q in &on {
                    let d = p.position.distance(q.position);
                    let near = (1.0 - (d - 0.25) / 0.5).clamp(0.0, 1.0);
                    power += q.flame.power * near;
                    foot += q.thick() * q.timber.size[2] * near;
                }
                // Flames of long sources are fed from the sides: a disk as large as half their area.
                let across = (foot * 0.5 * 4.0 / std::f64::consts::PI).sqrt();
                let thick = p.thick();
                let length = flame_height(power, across).max(1.2 * thick).max(0.03);
                let [from, to] = p.ends();
                let base = p.position + DVec3::Y * thick * 0.3;
                let way = lean(length, self.wind_at(wind, base + DVec3::Y * 0.5 * length));
                Tongue { from, to, tip: base + way * length, width: thick * 1.3, power: p.flame.power }
            })
            .collect()
    }

    /// Heat from the flames on a surface at a place, W/m^2, and whether they touch it.
    fn heat_from(tongues: &[Tongue], at: DVec3, own: Option<DVec3>) -> (f64, bool) {
        let (mut heat, mut bathed, mut lit) = (0.0_f64, 0.0_f64, false);
        for t in tongues {
            let middle = (t.from + t.to) / 2.0;
            if own.is_some_and(|o| o.distance(middle) < 1e-6) {
                continue;
            }
            // Nearest point of the sheet of flame that stands on the piece.
            let along = t.to - t.from;
            let u = ((at - t.from).dot(along) / along.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let foot = t.from + along * u;
            let rise = t.tip - middle;
            let v = ((at - foot).dot(rise) / rise.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let gap = at.distance(foot + rise * v);
            let inside = (1.0 - (gap - 0.5 * t.width) / (0.6 * t.width + 0.02)).clamp(0.0, 1.0);
            if inside > 0.0 {
                // Bathed in flame; thick flames are hotter to stand in.
                bathed = bathed.max(inside * (20_000.0 + 18_000.0 * (t.power / 40_000.0).min(1.0)) * (1.0 - 0.4 * v));
                lit = true;
            }
            let far = gap.max(0.05);
            heat += (SHINES * t.power / (4.0 * std::f64::consts::PI * far * far)).min(25_000.0) * (1.0 - inside) * 0.5;
        }
        ((heat.min(60_000.0) * 0.5 + bathed).min(45_000.0), lit)
    }

    /// Where smoke leaves the fire, for [`crate::Smoke::feed`].
    pub fn sources(&self, wind: Option<&Wind>) -> Vec<Source> {
        let tongues = self.tongues(wind);
        let mut flames = tongues.iter();
        self.pieces
            .iter()
            .filter_map(|p| {
                let tip = if p.flame.on { flames.next().map(|t| t.tip) } else { None };
                let (fumes, mix) = (&p.timber.fumes, p.flame.smoke);
                // Gas and steam leave about as hot as the wood that they come from.
                let warm = 1500.0 * (fumes.gas + fumes.steam + fumes.rain) * (p.timber.skin().min(700.0) - self.around.temperature).max(0.0);
                let heat = (1.0 - SHINES) * p.flame.power + 0.4 * fumes.glow + warm;
                (mix.dry() + mix.water > 1e-9).then(|| Source { at: tip.unwrap_or(p.position + DVec3::Y * p.thick()), width: p.timber.size[2] * 0.6, heat, mix })
            })
            .collect()
    }

    /// Heat of the fire on a surface at any place, W/m^2.
    pub fn heat_at(&self, at: DVec3, wind: Option<&Wind>) -> f64 {
        Self::heat_from(&self.tongues(wind), at, None).0
    }

    /// Lets time pass; 0.1 to 1 s are good steps.
    pub fn step(&mut self, dt: f64, wind: Option<&Wind>) {
        let tongues = self.tongues(wind);
        let spots: Vec<([DVec3; 2], f64, f64)> = self.pieces.iter().map(|p| (p.ends(), p.thick(), p.timber.skin())).collect();
        for i in 0..self.pieces.len() {
            if self.pieces[i].timber.is_gone() {
                self.pieces[i].flame = Flame::default();
                continue;
            }
            let p = &self.pieces[i];
            let [a, b] = p.ends();
            let thick = spots[i].1;
            let (mut heat, mut lit) = (0.0, false);
            let mut covered = 0.0_f64;
            let mut faces = 0.0;
            for k in 0..3 {
                let at = a.lerp(b, (f64::from(k) + 0.5) / 3.0);
                let (h, l) = Self::heat_from(&tongues, at, Some(p.position));
                heat += h / 3.0;
                lit |= l;
                // Hot faces of the pieces beside it.
                for (j, ([c, d], other, skin)) in spots.iter().enumerate() {
                    if j == i || self.pieces[j].timber.is_gone() {
                        continue;
                    }
                    let along = *d - *c;
                    let near = *c + along * ((at - *c).dot(along) / along.length_squared().max(1e-9)).clamp(0.0, 1.0);
                    let away = at.distance(near).max(0.5 * (thick + other));
                    // Of all that a round piece sees, one beside it takes up this share.
                    let sees = 0.5 * other / (std::f64::consts::PI * away) * 2.0_f64.min(1.0 + 0.6 * thick / away);
                    faces += sees * 0.9 * STEFAN_BOLTZMANN * (skin.powi(4) - self.around.temperature.powi(4)) / 3.0;
                    covered += sees / 3.0;
                }
            }
            // It cannot see more than all around.
            heat += faces / covered.max(0.8) * 0.8;
            // Hot air that rises from the fire draws fresh air through the gaps between pieces.
            let near: f64 = self.pieces.iter().map(|q| (q.flame.power + q.timber.fumes.glow) * (1.0 - (q.position.distance(p.position) - 0.3) / 0.5).clamp(0.0, 1.0)).sum();
            let draft = if near > 0.0 { 0.4 * covered.min(1.0) * plume_speed(near, 0.2) } else { 0.0 };
            let blows = self.wind_at(wind, p.position + DVec3::Y * 0.1).length().max(self.around.wind);
            let p = &mut self.pieces[i];
            if p.torch.1 > 0.0 {
                heat += p.torch.0;
                lit = true;
                p.torch.1 -= dt;
            }
            p.received = heat;
            let around = Around {
                heat: heat + p.flame.back(thick, p.timber.skin()),
                wind: blows.max(draft),
                under_water: p.under_water,
                // Flames keep some air from the char, and so do pieces that crowd around it.
                air: if p.flame.on { 0.5 } else { 1.0 } * (1.0 - 0.4 * covered.min(1.0) - (covered - 0.5).clamp(0.0, 0.4)),
                ..self.around
            };
            p.timber.step(dt, &around);
            p.flame.follow(&p.timber, lit, blows, dt);
            if p.under_water > 0.5 {
                p.flame = Flame { smoke: p.flame.smoke, ..Flame::default() };
            }
        }
        self.fly(dt, wind, &tongues);
    }

    /// Sparks rise with the hot air, drift with the wind and land.
    fn fly(&mut self, dt: f64, wind: Option<&Wind>, tongues: &[Tongue]) {
        let blows = self.pieces.first().map_or(0.0, |p| self.wind_at(wind, p.position + DVec3::Y).length());
        // More from large fires, in wind, and from pieces with loose char.
        self.due += dt * (self.power() + 2.0 * self.embers()) / 40_000.0 * (1.0 + 0.5 * blows) * 6.0;
        let hot: Vec<usize> = (0..self.pieces.len()).filter(|i| self.pieces[*i].timber.skin() > 750.0).collect();
        while self.due >= 1.0 {
            self.due -= 1.0;
            if hot.is_empty() || self.sparks.len() >= MOST_SPARKS {
                continue;
            }
            let i = hot[(self.random() * hot.len() as f64) as usize % hot.len()];
            let (u, r, s, l) = (self.random(), self.random(), self.random(), self.random());
            let [a, b] = self.pieces[i].ends();
            let size = 0.0008 + 0.0035 * s * s * s;
            // Bits of char last seconds, larger ones longer.
            self.sparks.push(Spark { position: a.lerp(b, u) + DVec3::Y * 0.05, velocity: DVec3::new(r - 0.5, 1.0 + r, l - 0.5) * 0.8, size, left: (0.6 + 0.8 * l) * size * 2500.0 });
        }
        let power = self.power().max(self.embers());
        let mut sparks = std::mem::take(&mut self.sparks);
        for s in &mut sparks {
            let mut air = self.wind_at(wind, s.position);
            if let Some(t) = tongues.iter().min_by(|a, b| s.position.distance(a.from).total_cmp(&s.position.distance(b.from))) {
                let base = (t.from + t.to) / 2.0;
                let above = (s.position.y - base.y).max(0.05);
                let way = (t.tip - base).normalize_or(DVec3::Y);
                let off = (s.position - (base + way * above / way.y.max(0.2))).length();
                let wide = 0.15 + 0.12 * above;
                air += DVec3::Y * plume_speed(power, above) * (-(off / wide).powi(2)).exp();
            }
            // Char flakes of 200 kg/m^3 fall at this speed.
            let falls = (2.0 * 200.0 * 9.81 * s.size / (1.2 * 1.2)).sqrt();
            let slip = air - s.velocity;
            s.velocity += (slip * (9.81 / falls) * (slip.length() / falls).max(0.3) - DVec3::Y * 9.81) * dt.min(0.05);
            s.velocity = s.velocity.clamp_length_max(air.length() + 2.0 * falls + 2.0);
            s.position += s.velocity * dt;
            s.left -= dt;
        }
        let ground = self.ground;
        let (down, up): (Vec<Spark>, Vec<Spark>) = sparks.into_iter().filter(|s| s.left > 0.0).partition(|s| s.position.y <= ground);
        self.landed.extend(down);
        self.sparks = up;
    }

    /// Sparks that reached the ground still glowing since the last call.
    pub fn take_landed(&mut self) -> Vec<Spark> {
        std::mem::take(&mut self.landed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wood::{Wood, BALSA, OAK, PINE, SPRUCE};

    fn flat() -> DQuat {
        DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2)
    }

    /// Burns pieces of a kind for some minutes; `torch` seconds of 50 kW/m^2. Returns the fire and minutes with flames.
    fn burn(timbers: &[(Timber, DVec3)], torch: f64, minutes: usize, around: Around) -> (Fire, f64) {
        let mut f = Fire { around, ..Default::default() };
        for (t, at) in timbers {
            let i = f.add(t.clone(), *at, flat());
            f.light(i, 50_000.0, torch);
        }
        let mut flames = 0.0;
        for s in 0..minutes * 120 {
            f.step(0.5, None);
            if f.power() > 0.0 && s as f64 * 0.5 > torch {
                flames += 0.5 / 60.0;
            }
        }
        (f, flames)
    }

    #[test]
    fn flames_stand_as_high_as_measured() {
        // Heskestad: a fire of 100 kW and 30 cm stands 1.18 m high.
        assert!((flame_height(100_000.0, 0.3) - 1.177).abs() < 0.01);
        assert!(lean(1.0, DVec3::ZERO).y == 1.0);
        let l = lean(1.0, DVec3::X * 3.0);
        assert!((l.length() - 1.0).abs() < 1e-9 && (0.40..0.50).contains(&l.y), "{l}");
        assert!((plume_warmth(100_000.0, 2.0) - 133.0).abs() < 5.0);
    }

    #[test]
    fn one_log_goes_out_and_logs_together_burn_on() {
        let log = Timber::log(SPRUCE, 0.10, 0.5, 0.12);
        let (one, alone) = burn(&[(log.clone(), DVec3::ZERO)], 240.0, 40, Around::default());
        let three: Vec<_> = [(-0.055, 0.0), (0.055, 0.0), (0.0, 0.095)].iter().map(|(z, y)| (log.clone(), DVec3::new(0.0, *y, *z))).collect();
        let (stack, together) = burn(&three, 240.0, 40, Around::default());
        println!("one log flames for {alone:.1} min and chars {:.0} mm; three for {together:.1} min, {:.0} mm", one.pieces[0].timber.charred() * 1000.0, stack.pieces[0].timber.charred() * 1000.0);
        assert!(alone < 0.5 * together && together > 8.0);
    }

    #[test]
    fn twigs_burn_away_and_beams_keep_their_core() {
        let after = |t: Timber, torch: f64, minutes| burn(&[(t, DVec3::ZERO)], torch, minutes, Around::default()).0.pieces[0].timber.clone();
        let twig = after(Timber::log(SPRUCE, 0.006, 0.3, 0.10), 10.0, 5);
        let beam = Timber::plank(SPRUCE, 0.20, 0.20, 3.0, 0.12);
        let strong = beam.bending().1;
        // Half an hour in a fire that wraps it all around.
        let burned = after(beam, 1800.0, 30);
        println!("twig charred {:.1} of 3 mm; beam {:.0} mm deep, core {:.0} C, {:.0} % of its strength", twig.charred() * 1000.0, burned.charred() * 1000.0, burned.layers.last().unwrap().temperature - 273.0, 100.0 * burned.bending().1 / strong);
        assert!(twig.charred() > 0.0025);
        assert!((0.015..0.045).contains(&burned.charred()) && burned.layers.last().unwrap().temperature < 330.0);
        assert!((0.15..0.60).contains(&(burned.bending().1 / strong)));
    }

    /// Seconds until a stick lights at a heat, W/m^2.
    fn lights_after(wood: Wood, moisture: f64, heat: f64) -> f64 {
        let mut f = Fire::default();
        f.add(Timber::plank(wood, 0.04, 0.10, 0.10, moisture), DVec3::ZERO, flat());
        f.light(0, heat, 3600.0);
        for s in 0..7200 {
            f.step(0.25, None);
            if f.pieces[0].flame.on {
                return f64::from(s) * 0.25;
            }
        }
        f64::INFINITY
    }

    #[test]
    fn wood_lights_by_heat_kind_and_dryness() {
        let dry: Vec<f64> = [8.0, 20.0, 30.0, 50.0].map(|q| lights_after(PINE, 0.10, q * 1000.0)).to_vec();
        let (wet, green, oak, balsa) = (lights_after(PINE, 0.25, 30_000.0), lights_after(PINE, 0.80, 30_000.0), lights_after(OAK, 0.10, 30_000.0), lights_after(BALSA, 0.10, 30_000.0));
        println!("pine at 8, 20, 30, 50 kW/m2: {dry:?} s; at 30: 25 % wet {wet}, green {green}, oak {oak}, balsa {balsa}");
        // Measured: no flame below some 12 kW/m^2; at 50 within half a minute or so.
        assert!(dry[0].is_infinite() && dry[1] < 1200.0 && dry[2] < dry[1] && dry[3] < 60.0 && dry[3] > 5.0);
        assert!(wet > 1.2 * dry[2] && green > 1.5 * wet && oak > dry[2] && balsa < dry[2]);
    }

    #[test]
    fn rain_and_water_put_fire_out_and_wind_feeds_embers() {
        let log = Timber::log(SPRUCE, 0.07, 0.5, 0.12);
        let stack: Vec<_> = [(-0.04, 0.0), (0.04, 0.0), (0.0, 0.07)].iter().map(|(z, y)| (log.clone(), DVec3::new(0.0, *y, *z))).collect();
        let (f, _) = burn(&stack, 180.0, 6, Around::default());
        assert!(f.power() > 3000.0, "{}", f.power());
        let on = |around: Around, minutes: usize, under: f64| {
            let mut f = f.clone();
            f.around = around;
            f.pieces.iter_mut().for_each(|p| p.under_water = under);
            (0..minutes * 120).for_each(|_| f.step(0.5, None));
            (f.power(), f.embers(), f.pieces[0].timber.skin() - 273.0)
        };
        let dry = on(Around::default(), 2, 0.0);
        let drizzle = on(Around { rain: 2.0 / 3600.0, ..Default::default() }, 2, 0.0);
        // Water from a bucket or hose: 10 g on each square meter and second.
        let hose = on(Around { rain: 0.03, ..Default::default() }, 2, 0.0);
        let pond = on(Around::default(), 1, 1.0);
        println!("dry {dry:.0?} drizzle {drizzle:.0?} hose {hose:.0?} pond {pond:.0?}");
        assert!(drizzle.0 > 0.6 * dry.0 && hose.0 == 0.0 && pond.0 == 0.0 && pond.2 < 120.0);
        // Coals: glow by what the wind brings.
        let mut coals = f.clone();
        let mut quiet = 0;
        while quiet < 40 {
            coals.step(0.5, None);
            quiet = if coals.power() == 0.0 { quiet + 1 } else { 0 };
        }
        let glow = |wind: f64| {
            let mut c = coals.clone();
            c.around.wind = wind;
            (0..40).for_each(|_| c.step(0.5, None));
            (c.embers(), c.pieces[0].timber.skin() - 273.0)
        };
        let (calm, windy) = (glow(0.0), glow(3.0));
        println!("coals: calm {calm:.0?} windy {windy:.0?}, flames {:.0}", coals.power());
        assert!(windy.0 > 1.3 * calm.0);
    }

    #[test]
    fn smoke_is_heavy_at_first_and_thin_over_good_flames() {
        let run = |moisture: f64, seconds: usize| {
            let log = Timber::log(SPRUCE, 0.05, 0.5, moisture);
            let mut f = Fire::default();
            for (z, y) in [(-0.03, 0.03), (0.03, 0.03), (0.0, 0.08)] {
                let i = f.add(log.clone(), DVec3::new(0.0, y, z), flat());
                f.light(i, 45_000.0, 150.0);
            }
            let mass = |f: &Fire| f.pieces.iter().map(|p| p.timber.mass()).sum::<f64>();
            let dry = mass(&f) / (1.0 + moisture);
            let (mut smoke, mut quiet, mut good) = (Mix::default(), 0.0_f64, 0.0_f64);
            for _ in 0..seconds * 2 {
                f.step(0.5, None);
                let now: Mix = f.pieces.iter().map(|p| p.flame.smoke).sum();
                let gas: f64 = f.pieces.iter().map(|p| p.timber.fumes.gas).sum();
                smoke = smoke + now * 0.5;
                if gas > 1e-5 {
                    let each = now.dry() / gas;
                    if f.pieces.iter().all(|p| !p.flame.on) { quiet = quiet.max(each) } else if f.pieces.iter().all(|p| p.flame.on) { good = good.max(each) }
                }
            }
            println!("moisture {moisture}: {:.1} g of tar and {:.2} g of soot for each kg burned; {:.0} g/kg of gas without flames, {:.0} with", 1000.0 * smoke.tar / (dry - mass(&f)), 1000.0 * smoke.soot / (dry - mass(&f)), 1000.0 * quiet, 1000.0 * good);
            (1000.0 * smoke.dry() / (dry - mass(&f)), quiet, good)
        };
        let (dry, damp) = (run(0.10, 900), run(0.30, 900));
        // Andreae: 6.8 g/kg from wood fires, give or take 4.4.
        assert!((2.4..11.2).contains(&dry.0), "{}", dry.0);
        assert!(damp.0 > dry.0 && dry.1 > 10.0 * dry.2);
    }

    #[test]
    fn sparks_fly_downwind() {
        let log = Timber::log(PINE, 0.08, 0.6, 0.10);
        let mut f = Fire::default();
        for (z, y) in [(-0.05, 0.05), (0.05, 0.05), (0.0, 0.13)] {
            let i = f.add(log.clone(), DVec3::new(0.0, y, z), flat());
            f.light(i, 60_000.0, 200.0);
        }
        let wind = Wind::new(6.0, [1.0, 0.0], 0.03, 3);
        let mut landed = Vec::new();
        for _ in 0..60 * 240 {
            f.step(1.0 / 30.0, Some(&wind));
            landed.extend(f.take_landed());
        }
        let far = landed.iter().map(|s| s.position.x).fold(0.0, f64::max);
        println!("{} sparks landed, the farthest {far:.1} m out", landed.len());
        assert!(landed.len() > 10 && (2.0..80.0).contains(&far));
    }
}
