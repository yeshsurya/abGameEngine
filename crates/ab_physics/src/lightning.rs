//! Lightning and thunder from the storms of a [`crate::Sky`].
//!
//! How often it flashes follows from the height of the cloud (Price & Rind 1992 over land, Michalon
//! et al. 1999 over sea), how many flashes reach the ground from how much of the cloud is freezing
//! (Price & Rind 1993). Charge itself is not simulated. The shape of the channel and the timing of
//! its strokes are estimates.

use ab_math::Vec3;

use crate::sky::SkyReport;

/// Speed of sound in warm air, m/s.
pub const SOUND: f32 = 343.0;

/// Flashes per minute of a storm whose cloud reaches `top` km.
pub fn flash_rate(top: f32, over_sea: bool) -> f32 {
    let scale = if over_sea { 6.57e-6 } else { 3.44e-5 };
    scale * top.max(0.0).powf(4.9)
}

/// Share of flashes that reach the ground when `cold` km of cloud lie above the freezing level.
pub fn ground_share(cold: f32) -> f32 {
    // The fit was made between about 5.5 and 14 km.
    let d = cold.clamp(5.5, 14.0);
    let ratio = 0.021 * d.powi(4) - 0.648 * d.powi(3) + 7.49 * d * d - 36.54 * d + 63.09;
    1.0 / (1.0 + ratio.max(0.0))
}

/// Piece of a channel.
#[derive(Clone, Copy, Debug)]
pub struct Spark {
    pub from: Vec3,
    pub to: Vec3,
    /// 1 for the main channel, less for branches.
    pub strength: f32,
}

#[derive(Clone, Debug)]
pub struct Flash {
    pub sparks: Vec<Spark>,
    pub to_ground: bool,
    /// Seconds since it began.
    pub age: f32,
    /// When each stroke comes, s.
    strokes: Vec<f32>,
}

impl Flash {
    /// Brightness now, 0..1. Several strokes flicker through the same channel.
    pub fn light(&self) -> f32 {
        self.strokes.iter().filter(|s| self.age >= **s).map(|s| (-(self.age - s) / 0.045).exp()).fold(0.0, f32::max)
    }

    /// Seconds after the flash at which thunder reaches a listener, and how loud it is, 1 at 1 km.
    pub fn thunder(&self, ear: Vec3) -> (f32, f32) {
        let near = self.sparks.iter().map(|s| s.from.distance(ear).min(s.to.distance(ear))).fold(f32::MAX, f32::min);
        (near / SOUND, (1000.0 / near.max(50.0)).min(20.0))
    }
}

/// Makes flashes for the strongest storm of a sky.
#[derive(Clone, Debug)]
pub struct Lightning {
    pub over_sea: bool,
    /// Flashes that still glow or whose thunder is still on its way.
    pub flashes: Vec<Flash>,
    seed: u32,
    /// Flashes due; one happens when this passes one.
    due: f32,
}

impl Lightning {
    pub fn new(over_sea: bool, seed: u32) -> Self {
        // Mixed well, since small seeds give small first numbers.
        let seed = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9E37_79B9).max(1);
        let mut out = Self { over_sea, flashes: Vec::new(), seed, due: 0.0 };
        out.due = out.random().max(1e-6).ln();
        out
    }

    fn random(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32
    }

    /// Lets `dt` seconds pass below a sky. Returns how many flashes began.
    pub fn step(&mut self, dt: f32, sky: &SkyReport) -> usize {
        for f in &mut self.flashes {
            f.age += dt;
        }
        // Thunder is not heard beyond 25 km.
        self.flashes.retain(|f| f.age < 75.0);
        let cold = (sky.top - sky.freezing) / 1000.0;
        // Charge needs strong updrafts in freezing cloud.
        if cold < 2.0 || sky.updraft < 5.0 {
            return 0;
        }
        // Waiting times vary like those of chance events.
        self.due += dt * flash_rate(sky.top / 1000.0, self.over_sea) / 60.0;
        let mut count = 0;
        while self.due > 0.0 {
            self.due += self.random().max(1e-6).ln();
            let to_ground = self.random() < ground_share(cold);
            self.strike(sky, to_ground);
            count += 1;
        }
        count
    }

    /// Makes one flash near the storm's core.
    pub fn strike(&mut self, sky: &SkyReport, to_ground: bool) {
        let spread = |r: f32| (r - 0.5) * 6000.0;
        let middle = Vec3::new(sky.tower.x, 0.0, sky.tower.z);
        let from = middle + Vec3::new(spread(self.random()), sky.freezing + 1500.0 * self.random(), spread(self.random()));
        let aside = Vec3::new(spread(self.random()), 0.0, spread(self.random()));
        let to = if to_ground {
            (from + aside * 0.5).with_y(0.0)
        } else {
            from + aside * 1.2 + Vec3::Y * (sky.top - sky.freezing) * (0.2 + 0.4 * self.random())
        };
        let mut sparks = Vec::new();
        self.channel(from, to, 1.0, &mut sparks);
        let mut strokes = vec![0.0];
        while strokes.len() < 8 && self.random() < 0.7 {
            let last = strokes.last().copied().unwrap_or(0.0);
            strokes.push(last + 0.03 + 0.06 * self.random());
        }
        self.flashes.push(Flash { sparks, to_ground, age: 0.0, strokes });
    }

    /// A jagged line: its middle is shifted aside again and again.
    fn channel(&mut self, from: Vec3, to: Vec3, strength: f32, out: &mut Vec<Spark>) {
        let mut path = vec![from, to];
        let mut sway = 0.16;
        while path.windows(2).any(|w| w[0].distance(w[1]) > 90.0) && path.len() < 200 {
            let mut finer = vec![path[0]];
            for w in path.windows(2) {
                let long = w[0].distance(w[1]);
                let aside = Vec3::new(self.random() - 0.5, self.random() - 0.5, self.random() - 0.5) * 2.0 * sway * long;
                finer.push((w[0] + w[1]) / 2.0 + aside.with_y(aside.y * 0.5));
                finer.push(w[1]);
            }
            path = finer;
            sway *= 0.97;
        }
        for (i, w) in path.windows(2).enumerate() {
            out.push(Spark { from: w[0], to: w[1], strength });
            let left = 1.0 - i as f32 / path.len() as f32;
            if strength > 0.3 && self.random() < 0.07 && left > 0.15 {
                let on = (w[1] - w[0]).normalize_or(Vec3::NEG_Y);
                let aside = Vec3::new(self.random() - 0.5, -0.25 * self.random(), self.random() - 0.5) * 1.6;
                let long = from.distance(to) * left * (0.15 + 0.25 * self.random());
                let end = w[1] + (on + aside).normalize_or(Vec3::NEG_Y) * long;
                self.channel(w[1], end.with_y(end.y.max(60.0)), strength * 0.4, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn storm(top: f32) -> SkyReport {
        SkyReport { top, freezing: 4200.0, updraft: 20.0, ..Default::default() }
    }

    #[test]
    fn tall_storms_flash_as_often_as_the_formula_says() {
        // 12 km over land: 6.7 a minute; over sea about a fifth.
        assert!((flash_rate(12.0, false) - 6.67).abs() < 0.1);
        for top in [8000.0, 12_000.0] {
            let mut l = Lightning::new(false, 9);
            let count: usize = (0..6000).map(|_| l.step(0.5, &storm(top))).sum();
            let want = flash_rate(top / 1000.0, false) * 50.0;
            assert!((count as f32 - want).abs() < 4.0 * want.sqrt(), "{count} {want}");
        }
        assert_eq!(Lightning::new(false, 1).step(100.0, &storm(3000.0)), 0);
    }

    #[test]
    fn flashes_flicker_and_thunder_comes_late() {
        let mut l = Lightning::new(false, 4);
        l.strike(&storm(11_000.0), true);
        let f = &mut l.flashes[0];
        assert!(f.sparks.len() > 60 && f.sparks.iter().any(|s| s.to.y < 1.0) && f.light() == 1.0);
        for w in f.sparks.windows(2).filter(|w| w[0].strength == 1.0 && w[1].strength == 1.0) {
            assert!(w[0].from.distance(w[1].from) < 200.0);
        }
        f.age = 5.0;
        assert!(f.light() < 1e-3);
        let (wait, loud) = f.thunder(Vec3::new(20_000.0, 0.0, 0.0));
        assert!((40.0..65.0).contains(&wait) && loud < 0.1, "{wait} {loud}");
    }
}
