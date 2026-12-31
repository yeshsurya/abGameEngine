//! Smoke: what it is made of, what it does to light, and how it rises, bends, mixes and levels off.
//!
//! Smoke is three things, each followed by weight ([`Mix`]):
//! - **soot** from flames, black: it takes up most of the light that meets it;
//! - **tar**, droplets that condense from gas that did not burn: they throw light back, blue more than red. Thin tar
//!   smoke is bluish before a dark ground and brownish before the sky; thick, it is white to cream;
//! - **water**, from damp wood and from burning. It shows only where the air cannot hold it, so more on cold damp days.
//!
//! [`Smoke`] follows puffs, pieces of a rising plume. Each takes in air as it moves, so it
//! grows, cools and slows down, bends over in wind, and stops where the air is as warm as it is. The weight of soot and tar
//! in a puff never changes, so thickness follows from size alone.
//!
//! Sources:
//! - Soot, 8.7 m^2 of shade for each gram: Mulholland & Croarkin (2000). Tar, 4.4 m^2/g: Ou & Seader (1978).
//! - What tar takes up: 0.014 to 0.079 m^2/g at 550 nm, rising steeply toward blue: Radney et al. (2017).
//! - Tar from hot wood, a fifth to a third of its weight at 400 to 500 C and a tenth at 600 C: fine particles that
//!   Bond's group measured from birch and pine (ACP 2021).
//! - Soot of plants that burn freely, 1.1 to 4.6 g/kg, 2.4 for Douglas fir: NIST TN 2314. Handbooks give 15 g/kg for small
//!   samples of oak; the lower values fit measurements of fires outdoors better.
//! - Smoke of fires outdoors: Andreae (2019): 6.7 g of fine particles for each kg of grass, 18.5 for temperate forest.
//! - Rise: Briggs (1969, 1984), taking in air at 0.08 of the speed along the plume and 0.6 of that across it.
//! - How far one sees, 3 / shade for things that do not shine and 8 for lamps: Jin.
//!
//! - Dust: 0.6 m^2 of shade for each gram (typical, from memory); it throws back 0.77 to 0.95 of green light, Ryder et al. (2013).
//! - Rain washes dust out at 8.4e-5 R^0.79 per second, with R in mm/h (from memory).
//!
//! Estimates: how much light soot throws back (a fifth), how blue tar is, tar that slips through flames and that burning neighbors use
//! up, smoke of glowing char, the size of water droplets, and how thick smoke looks from its make-up (a two-stream formula).
//!
//! Limits: puffs do not push each other or the air, so smoke does not fill rooms layer by layer; they slide around bodies
//! as balls; tar does not dry up or grow with age.

use ab_math::{DVec3, Vec3};

use crate::rigid::RigidBody;
use crate::sky::saturation;
use crate::wind::Wind;

/// Heat that warms a kg of air by one K, J.
const AIR_HEAT: f64 = 1005.0;
const GRAVITY: f64 = 9.81;
/// Air taken in, as a share of the speed along the plume and across it.
const ALONG: f64 = 0.08;
const ACROSS: f64 = 0.6;
/// How much warmer than the air a plume is at the tips of the flames, K.
const TIP_WARMTH: f64 = 500.0;
/// Wavelengths of red, green and blue, nm.
const COLORS: [f64; 3] = [610.0, 550.0, 465.0];
/// Radius of water droplets, m.
const DROPLET: f64 = 4.0e-6;

/// Weights of what smoke is made of, kg, or kg/s for what a fire gives off.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mix {
    pub soot: f64,
    pub tar: f64,
    pub water: f64,
    /// Mineral dust, as from a desert.
    pub dust: f64,
}

impl std::ops::Add for Mix {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self { soot: self.soot + o.soot, tar: self.tar + o.tar, water: self.water + o.water, dust: self.dust + o.dust }
    }
}

impl std::ops::Mul<f64> for Mix {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        Self { soot: self.soot * k, tar: self.tar * k, water: self.water * k, dust: self.dust * k }
    }
}

impl std::iter::Sum for Mix {
    fn sum<I: Iterator<Item = Self>>(all: I) -> Self {
        all.fold(Self::default(), |a, b| a + b)
    }
}

/// Share of the gas of hot wood that turns to tar smoke when it does not burn, by the temperature of its skin, K.
pub fn tar_share(skin: f64) -> f64 {
    // Tar breaks up into plain gas above 500 C.
    let hot = ((skin - 773.0) / 100.0).clamp(0.0, 1.0);
    0.30 * (1.0 - hot) + 0.13 * hot
}

impl Mix {
    /// Smoke of wood that gives off `gas` and `steam`, kg/s, and loses `glowing` kg/s of char. `burns` is the share of the gas that burns.
    pub fn of_wood(gas: f64, steam: f64, glowing: f64, skin: f64, burns: f64) -> Self {
        let left = gas * (1.0 - burns);
        Self {
            soot: 0.003 * gas * burns,
            // Even good flames let a little through.
            tar: tar_share(skin) * left + 0.002 * gas * burns + 0.002 * glowing,
            water: steam + 0.55 * gas * burns,
            dust: 0.0,
        }
    }

    /// Smoke of `burned` kg of dry leaves or grass that hold `moisture`, 0..1 and more: damp ones smoulder more.
    pub fn of_leaves(burned: f64, moisture: f64) -> Self {
        let damp = ((moisture - 0.06) / 1.04).clamp(0.0, 1.0);
        let all = 0.0067 + (0.0185 - 0.0067) * damp;
        Self { soot: 0.00053 * burned, tar: (all - 0.00053) * burned, water: (0.55 + moisture) * burned, dust: 0.0 }
    }

    /// All but water.
    pub fn dry(&self) -> f64 {
        self.soot + self.tar + self.dust
    }

    /// Shade that it casts, m^2, in red, green and blue, and how much of that is light thrown back, m^2. `droplets` is the
    /// part of the water that has condensed, kg.
    pub fn shade(&self, droplets: f64) -> ([f64; 3], [f64; 3]) {
        let mut all = [0.0; 3];
        let mut back = [0.0; 3];
        let water = 1.5 * droplets / (1000.0 * DROPLET);
        for (k, nm) in COLORS.into_iter().enumerate() {
            let soot = 8700.0 * self.soot * (633.0 / nm);
            let tar_back = 4360.0 * self.tar * (550.0 / nm).powf(1.4);
            let tar_takes = 40.0 * self.tar * (550.0 / nm).powf(4.5);
            // Dust grains are larger than light waves: all colors alike are stopped, but iron in them takes blue.
            let dust = 600.0 * self.dust;
            all[k] = soot + tar_back + tar_takes + water + dust;
            back[k] = 0.2 * soot + tar_back + water + dust * [0.97, 0.91, 0.80][k];
        }
        (all, back)
    }

    /// Light that a thick cloud of it throws back, 0..1 in red, green and blue: near 0 for soot, white for water.
    pub fn whiteness(&self, droplets: f64) -> [f32; 3] {
        let (all, back) = self.shade(droplets);
        [0, 1, 2].map(|k| {
            let share = back[k] / all[k].max(1e-30);
            // Most light goes on nearly straight, which counts as not having met anything.
            let ahead = 0.6;
            let even = share * (1.0 - ahead) / (1.0 - share * ahead);
            let g = (1.0 - even).max(0.0).sqrt();
            ((1.0 - g) / (1.0 + g)) as f32
        })
    }
}

/// Share of dust that rain, mm/h, takes out of the air in a second.
pub fn washout(rain: f64) -> f64 {
    8.4e-5 * rain.max(0.0).powf(0.79)
}

/// How far one sees things that do not shine, m, in smoke that takes this share of light per meter. Lamps are seen
/// 8/3 times as far.
pub fn sight(shade: f64) -> f64 {
    3.0 / shade.max(1e-6)
}

/// Something that smokes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Source {
    /// Tip of the flames, or the place itself if there are none.
    pub at: DVec3,
    /// How wide it is, m.
    pub width: f64,
    /// Heat that goes up with the smoke, W.
    pub heat: f64,
    /// kg/s.
    pub mix: Mix,
}

/// A piece of a plume.
#[derive(Clone, Copy, Debug)]
pub struct Puff {
    pub position: DVec3,
    pub velocity: DVec3,
    /// Its length along the plume is what passes in this time, s.
    lasts: f64,
    /// Air that flows by, kg/s.
    flow: f64,
    /// How much warmer than the air around, K.
    pub warmth: f64,
    /// Smoke in it, kg.
    pub mix: Mix,
    /// Part of the water that shows, kg.
    pub droplets: f64,
    pub radius: f64,
    pub age: f64,
    /// A random number, 0..1.
    pub seed: f32,
}

impl Puff {
    /// A puff that something else moves.
    pub fn still(position: DVec3, radius: f64, mix: Mix, seed: f32) -> Self {
        Self { position, velocity: DVec3::ZERO, lasts: 1.0, flow: 1.0, warmth: 0.0, mix, droplets: 0.0, radius, age: 1e6, seed }
    }

    /// Shade for each meter of the way through its middle, in green.
    fn thickness(&self) -> f64 {
        self.mix.shade(self.droplets).0[1] / (std::f64::consts::PI.powf(1.5) * self.radius.powi(3))
    }

    /// Shade along the whole way through its middle.
    pub fn depth(&self) -> f64 {
        self.mix.shade(self.droplets).0[1] / (std::f64::consts::PI * self.radius.powi(2))
    }
}

/// All smoke in one place.
#[derive(Clone, Debug)]
pub struct Smoke {
    pub puffs: Vec<Puff>,
    /// Puffs made in a second, and the most there can be. The oldest go first.
    pub rate: f64,
    pub most: usize,
    /// Air: temperature at the ground, K, and humidity, 0..1.
    pub temperature: f64,
    pub humidity: f64,
    /// How much warmer the air gets, counting out what thinner air loses, K/m: 0 by day, 0.01 to 0.05 on calm nights. Smoke levels off
    /// sooner in such air.
    pub layering: f64,
    /// Rain, mm/h, which washes the air, and how many times faster than real it does.
    pub rain: f64,
    pub haste: f64,
    due: f64,
    waiting: Mix,
    seed: u32,
}

impl Default for Smoke {
    fn default() -> Self {
        Self { puffs: Vec::new(), rate: 8.0, most: 200, temperature: 288.0, humidity: 0.6, layering: 0.0, rain: 0.0, haste: 1.0, due: 0.0, waiting: Mix::default(), seed: 77 }
    }
}

impl Smoke {
    /// Smoke of at most `most` puffs, `rate` new ones a second.
    pub fn new(rate: f64, most: usize) -> Self {
        Self { rate, most, ..Default::default() }
    }

    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.seed >> 8) / f64::from(1 << 24)
    }

    /// Air density, kg/m^3.
    fn air(&self) -> f64 {
        101_325.0 / (287.0 * self.temperature)
    }

    /// Takes in what fires gave off in the last `dt` s. No smoke is lost between puffs. Sources near each other rise together.
    pub fn feed(&mut self, sources: &[Source], dt: f64) {
        let total: Mix = sources.iter().map(|s| s.mix).sum();
        self.waiting = self.waiting + total * dt;
        self.due += self.rate * dt;
        if self.due < 1.0 {
            return;
        }
        let n = self.due.floor();
        self.due -= n;
        let share = |m: &Mix| m.shade(0.0).0[1] + 30.0 * m.water;
        let all: f64 = sources.iter().map(|s| share(&s.mix)).sum();
        let mix = std::mem::take(&mut self.waiting) * (1.0 / n);
        if all <= 0.0 || mix.dry() + 1e-3 * mix.water < 1e-9 {
            return;
        }
        for _ in 0..n as usize {
            let mut pick = self.random() * all;
            let s = sources
                .iter()
                .find(|s| {
                    pick -= share(&s.mix);
                    pick <= 0.0
                })
                .unwrap_or(&sources[0]);
            // Fires that stand close make one plume.
            let (mut heat, mut spread) = (0.0, s.width * 0.5);
            let (mut middle, mut weight) = (DVec3::ZERO, 0.0);
            for q in sources {
                let d = q.at.distance(s.at);
                let near = (1.5 - d / (0.6 + s.width)).clamp(0.0, 1.0);
                heat += q.heat * near;
                middle += q.at * near * (q.heat + 1.0);
                weight += near * (q.heat + 1.0);
                spread = f64::max(spread, d * near);
            }
            let at = middle / weight.max(1e-9);
            let heat = heat.max(20.0);
            // Air that holds this heat at the warmth of flame tips, or cooler if it comes out of a wide spot.
            let speed = 1.93 * (heat / 1000.0).powf(0.2);
            let narrow = heat / (AIR_HEAT * TIP_WARMTH);
            let wide = self.air() * std::f64::consts::PI * spread * spread * speed * 0.35;
            let flow = narrow.max(wide).min(heat / (AIR_HEAT * 15.0));
            let (a, b, c, seed) = (self.random() - 0.5, self.random() - 0.5, self.random() - 0.5, self.random() as f32);
            if self.puffs.len() >= self.most {
                self.puffs.remove(0);
            }
            let mut p = Puff {
                position: at,
                velocity: DVec3::Y * speed,
                lasts: 1.0 / self.rate,
                flow,
                warmth: heat / (AIR_HEAT * flow),
                mix,
                droplets: 0.0,
                radius: 0.05,
                age: 0.0,
                seed,
            };
            p.radius = self.radius(&p);
            p.position += DVec3::new(a, b, c) * p.radius * 0.7;
            self.puffs.push(p);
        }
    }

    fn radius(&self, p: &Puff) -> f64 {
        let density = self.air() * self.temperature / (self.temperature + p.warmth).max(150.0);
        (p.flow / (std::f64::consts::PI * density * p.velocity.length().max(0.25))).sqrt()
    }

    /// Lets time pass. Smoke slides around `bodies`; leave out those that burn.
    pub fn step(&mut self, dt: f64, wind: Option<&Wind>, bodies: &[RigidBody]) {
        // Quick near the fire.
        let n = (dt / 0.05).ceil().clamp(1.0, 20.0);
        let h = dt / n;
        let stirs = wind.map_or(0.0, |w| 0.12 * w.gust_strength());
        let damp = f64::from(saturation(self.temperature as f32, 101_325.0));
        let washed = (-washout(self.rain) * self.haste * dt).exp();
        let mut puffs = std::mem::take(&mut self.puffs);
        for p in &mut puffs {
            (p.mix.dust, p.mix.soot, p.mix.tar) = (p.mix.dust * washed, p.mix.soot * washed, p.mix.tar * washed);
            for _ in 0..n as usize {
                let blows = wind.map_or(DVec3::ZERO, |w| w.at(p.position));
                let speed = p.velocity.length().max(0.05);
                let way = p.velocity / speed;
                let slip = p.velocity - blows;
                let along = slip.dot(way);
                let across = (slip - way * along).length();
                let radius = self.radius(p);
                // Gusts tear at it too, once they are stronger than its own motion.
                let takes = (ALONG * along.abs() + ACROSS * across).max(stirs).max(0.01);
                let gets = std::f64::consts::TAU * radius * speed.max(0.25) * self.air() * takes * h;
                let keeps = p.flow / (p.flow + gets);
                p.flow += gets;
                p.velocity = blows + (p.velocity - blows) * keeps;
                p.velocity.y += GRAVITY * p.warmth / self.temperature * h;
                p.warmth = p.warmth * keeps - self.layering * p.velocity.y * h;
                p.position += p.velocity * h;
                p.radius = radius;
                go_around(p, bodies);
            }
            p.age += dt;
            // Vapor of the smoke and of the air it took in, for each kg of that air.
            let vapor = damp * self.humidity.min(1.0) + p.mix.water / (p.flow * p.lasts).max(1e-9);
            let holds = f64::from(saturation((self.temperature + p.warmth) as f32, 101_325.0));
            p.droplets = ((vapor - holds).max(0.0) * p.flow * p.lasts).min(p.mix.water);
        }
        // Too thin to see.
        puffs.retain(|p| p.age < 2.0 || p.depth() > 0.002);
        self.puffs = puffs;
    }

    /// How much of a puff should still be drawn, 0..1: the oldest fade before they make room for new ones.
    pub fn stays(&self, puff: usize) -> f32 {
        let left = (puff + self.most).saturating_sub(self.puffs.len()) as f32;
        (left / (0.2 * self.most as f32)).min(1.0)
    }

    /// Share of green light lost per meter at a place.
    pub fn shade_at(&self, at: DVec3) -> f64 {
        self.puffs.iter().map(|p| p.thickness() * (-(at.distance(p.position) / p.radius).powi(2)).exp()).sum()
    }

    /// How far one sees at a place, m.
    pub fn sight_at(&self, at: DVec3) -> f64 {
        sight(self.shade_at(at))
    }

    /// Share of light that gets from one place to another.
    pub fn light_between(&self, from: DVec3, to: DVec3) -> f64 {
        let long = from.distance(to).max(1e-6);
        let way = (to - from) / long;
        let lost: f64 = self
            .puffs
            .iter()
            .map(|p| {
                let along = (p.position - from).dot(way);
                let off = (p.position - from - way * along).length() / p.radius;
                if off > 3.0 {
                    return 0.0;
                }
                // Part of the ball that lies between the two.
                let part = |x: f64| 0.5 * (1.0 + (1.2 * x).tanh());
                p.depth() * (-off * off).exp() * (part((long - along) / p.radius) - part(-along / p.radius))
            })
            .sum();
        (-lost).exp()
    }

    /// Sunlight that reaches the ground on a square map of `count` by `count` spots, 0..1 each. `sun` points to the sun. `corner`
    /// is the lowest x and z, `size` the width in m.
    pub fn ground_light(&self, sun: Vec3, corner: [f32; 2], size: f32, count: usize) -> Vec<f32> {
        let sun = sun.as_dvec3().normalize_or(DVec3::Y);
        let mut lost = vec![0.0_f64; count * count];
        if sun.y < 0.05 {
            return vec![1.0; count * count];
        }
        let cell = f64::from(size) / count as f64;
        for p in &self.puffs {
            let foot = p.position - sun * (p.position.y / sun.y);
            let depth = p.depth();
            // Shadows are longer along the sun.
            let reach = 2.2 * p.radius / sun.y;
            let range = |v: f64, c: f32| {
                let at = |x: f64| ((x - f64::from(c)) / cell).clamp(0.0, count as f64) as usize;
                at(v - reach)..at(v + reach)
            };
            for k in range(foot.z, corner[1]) {
                for i in range(foot.x, corner[0]) {
                    let q = DVec3::new(f64::from(corner[0]) + (i as f64 + 0.5) * cell, 0.0, f64::from(corner[1]) + (k as f64 + 0.5) * cell);
                    let to = p.position - q;
                    let off = (to - sun * to.dot(sun)).length() / p.radius;
                    lost[i + k * count] += depth * (-off * off).exp();
                }
            }
        }
        // Light that is only bent a little still arrives.
        lost.into_iter().map(|d| (-0.6 * d).exp() as f32).collect()
    }
}

/// Keeps a puff out of the ground and of bodies that are larger than it is.
fn go_around(p: &mut Puff, bodies: &[RigidBody]) {
    let near = 0.6 * p.radius;
    let push = |p: &mut Puff, gap: f64, out: DVec3| {
        if gap < near {
            p.position += out * (near - gap);
            let into = p.velocity.dot(out);
            if into < 0.0 {
                p.velocity -= out * into;
            }
        }
    };
    push(p, p.position.y, DVec3::Y);
    for b in bodies {
        if b.reach() < 0.5 * p.radius || b.position.distance(p.position) > b.reach() + near {
            continue;
        }
        let (gap, out) = b.distance(p.position);
        push(p, gap, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::rigid::Shape;
    use ab_math::DQuat;

    fn source(heat: f64) -> Source {
        Source { at: DVec3::Y * 0.5, width: 0.0, heat, mix: Mix { tar: 0.1, ..Default::default() } }
    }

    fn steady(speed: f64) -> Wind {
        let mut w = Wind::new(speed, [1.0, 0.0], 1e-9, 1);
        w.gustiness = 0.0;
        w
    }

    fn run(s: &mut Smoke, from: &Source, wind: Option<&Wind>, seconds: f64, bodies: &[RigidBody]) {
        for _ in 0..(seconds / 0.05) as usize {
            s.feed(&[*from], 0.05);
            s.step(0.05, wind, bodies);
        }
    }

    #[test]
    fn bent_smoke_rises_as_briggs_measured() {
        let mut s = Smoke { most: 4000, ..Default::default() };
        let (heat, w) = (2.0e6, steady(5.0));
        run(&mut s, &source(heat), Some(&w), 80.0, &[]);
        let force = 8.8e-6 * heat;
        for x in [60.0, 120.0, 240.0] {
            let p = s.puffs.iter().min_by(|a, b| (a.position.x - x).abs().total_cmp(&(b.position.x - x).abs())).unwrap();
            let blows = w.speed_at(p.position.y);
            let want = 1.6 * force.cbrt() * x.powf(2.0 / 3.0) / blows;
            println!("{x} m out: {:.1} m up, Briggs {want:.1}; {:.1} m thick, {:.2} K", p.position.y - 0.5, 2.0 * p.radius, p.warmth);
            assert!(((p.position.y - 0.5) / want - 1.0).abs() < 0.25);
        }
    }

    #[test]
    fn it_levels_off_in_layered_air() {
        let mut s = Smoke { most: 6000, layering: 0.02, ..Default::default() };
        let (heat, w) = (2.0e6, steady(4.0));
        run(&mut s, &source(heat), Some(&w), 400.0, &[]);
        let old: Vec<f64> = s.puffs.iter().filter(|p| p.age > 250.0).map(|p| p.position.y).collect();
        let up = old.iter().sum::<f64>() / old.len() as f64;
        let pull = GRAVITY / s.temperature * s.layering;
        let want = 2.6 * (8.8e-6 * heat / (w.speed_at(up) * pull)).cbrt();
        println!("levels off at {up:.0} m, Briggs {want:.0}");
        assert!((up / want - 1.0).abs() < 0.25);
        // No smoke is lost on the way.
        let all: f64 = s.puffs.iter().map(|p| p.mix.tar).sum();
        assert!((all / (0.1 * 400.0) - 1.0).abs() < 0.01, "{all}");
    }

    #[test]
    fn still_air_plume_is_as_warm_as_measured() {
        let mut s = Smoke { most: 4000, ..Default::default() };
        run(&mut s, &source(35_000.0), None, 20.0, &[]);
        let up = 4.0;
        let p = s.puffs.iter().min_by(|a, b| (a.position.y - up).abs().total_cmp(&(b.position.y - up).abs())).unwrap();
        // Heskestad gives the middle; an even plume is about half as warm.
        let want = 25.0 * 35.0_f64.powf(2.0 / 3.0) * (up - 0.5).powf(-5.0 / 3.0);
        println!("{:.0} K at {up} m, middle by Heskestad {want:.0} K, {:.1} m/s", p.warmth, p.velocity.y);
        assert!((0.3..1.0).contains(&(p.warmth / want)));
    }

    #[test]
    fn colors_are_those_of_real_smoke() {
        let kg = |soot, tar, water| Mix { soot, tar, water, dust: 0.0 };
        let black = kg(1.0, 0.0, 0.0).whiteness(0.0);
        let tar = kg(0.0, 1.0, 0.0);
        let cream = tar.whiteness(0.0);
        let white = kg(0.0, 0.0, 1.0).whiteness(1.0);
        println!("soot {black:.2?} tar {cream:.2?} water {white:.2?}");
        assert!(black[1] < 0.06 && cream[1] > 0.6 && cream[0] > cream[2] + 0.05 && white[2] > 0.95);
        // Thin tar smoke takes more blue than red out of light that shines through, and throws more blue back.
        let (all, back) = tar.shade(0.0);
        assert!(all[2] > 1.3 * all[0] && back[2] > 1.3 * back[0]);
        // Weight to sight: 0.1 g/m^3 of soot, 3.4 m.
        let see = sight(8700.0 * 1e-4 * 633.0 / 550.0);
        assert!((2.9..3.5).contains(&see), "{see}");
    }

    #[test]
    fn breath_of_wet_wood_shows_in_the_cold() {
        let droplets = |temperature: f64, humidity: f64| {
            let mut s = Smoke { temperature, humidity, ..Default::default() };
            let from = Source { mix: Mix { water: 2e-3, ..Default::default() }, ..source(3000.0) };
            run(&mut s, &from, None, 4.0, &[]);
            s.puffs.iter().map(|p| p.droplets).sum::<f64>() / s.puffs.iter().map(|p| p.mix.water).sum::<f64>()
        };
        let (cold, warm) = (droplets(268.0, 0.9), droplets(303.0, 0.3));
        println!("shows: cold and damp {:.0} %, hot and dry {:.0} %", cold * 100.0, warm * 100.0);
        assert!(cold > 0.3 && warm < 0.2 * cold);
    }

    #[test]
    fn smoke_flows_around_a_roof_and_shades_the_ground() {
        let roof = RigidBody::new(Shape::Cuboid { half: DVec3::new(2.0, 0.1, 2.0) }, MILD_STEEL, DVec3::Y * 3.0, DQuat::IDENTITY).fixed();
        let mut s = Smoke { most: 4000, ..Default::default() };
        run(&mut s, &source(20_000.0), Some(&steady(0.4)), 25.0, std::slice::from_ref(&roof));
        let inside = s.puffs.iter().filter(|p| p.position.x.abs() < 1.9 && p.position.z.abs() < 1.9 && p.position.y > 2.9).filter(|p| p.position.y < 3.1).count();
        let past = s.puffs.iter().filter(|p| p.position.y > 3.5).count();
        println!("{inside} puffs in the roof, {past} went around it");
        assert!(inside == 0 && past > 5);

        let mut s = Smoke::default();
        let thin = Source { mix: Mix { tar: 1e-3, ..Default::default() }, ..source(20_000.0) };
        run(&mut s, &thin, Some(&steady(2.0)), 20.0, &[]);
        let map = s.ground_light(Vec3::Y, [-10.0, -20.0], 40.0, 64);
        let dark = map.iter().copied().fold(1.0, f32::min);
        let p = s.puffs[s.puffs.len() / 2].position;
        let (through, beside) = (s.light_between(p - DVec3::Z * 5.0, p + DVec3::Z * 5.0), s.light_between(p - DVec3::Z * 5.0, p - DVec3::new(5.0, 0.0, 30.0)));
        println!("darkest ground {dark:.2}, light through the plume {through:.2}, past it {beside:.2}; one sees {:.1} m in it", s.sight_at(p));
        assert!(dark < 0.8 && map[0] == 1.0 && through < 0.7 && beside > 0.95);
    }
}
