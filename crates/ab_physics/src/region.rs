//! Weather map: highs, lows and jet streams that grow by themselves and send their weather to a
//! [`Sky`].
//!
//! The atmosphere of the middle latitudes in two layers, upper and lower, that turn with the Earth
//! (the quasi-geostrophic model of Phillips). Warm air in the south and cold air in the north make a
//! west wind that is faster above. That flow is unstable: small waves in it grow within days into
//! lows and highs, with warm air streaming poleward ahead of each low and cold air behind it.
//!
//! The map repeats sideways. Because the wind is always near balance, fronts are bands of strong
//! change rather than sharp lines, and there are no tropical storms, seas or mountains.
//!
//! Sources: Phillips (1954, 1956); the layer equations as in Pedlosky's and Vallis's textbooks;
//! Jacobian of Arakawa (1966).

use crate::sky::Sounding;

/// Turning of the Earth at 45 degrees, 1/s, and its change northward, 1/(m s).
const TURNING: f64 = 1.0e-4;
const BETA: f64 = 1.6e-11;
/// Gas constant of dry air, J/(kg K).
const R_DRY: f64 = 287.0;
/// Depth of the weather layer, m.
const DEPTH: f64 = 10_000.0;
/// `ln(p_low / p_high)` between the middles of the layers, 750 and 250 hPa.
const LAYERS: f64 = 1.098_6;

/// Typical speed of swirls aloft at which half of the contrast is used up, m/s.
const STORMY: f64 = 22.0;

type Complex = [f64; 2];

/// Air of a season and place, before highs and lows change it.
#[derive(Clone, Copy, Debug)]
pub struct Climate {
    /// Average temperature at the ground, K.
    pub temperature: f32,
    /// Relative humidity near the ground, 0..1.
    pub humidity: f32,
    /// Degrees; negative is south.
    pub latitude: f32,
}

impl Climate {
    pub const WINTER: Self = Self { temperature: 271.0, humidity: 0.82, latitude: 48.0 };
    pub const SUMMER: Self = Self { temperature: 292.0, humidity: 0.70, latitude: 48.0 };
}

/// Weather that the map shows at one place.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outlook {
    /// Pressure at sea level, Pa.
    pub pressure: f32,
    /// Warmer or colder than usual, K.
    pub warmth: f32,
    /// Wind near 2.5 km and 10.5 km toward `(x, z)`, with `x` east and `z` south, m/s.
    pub low_wind: [f32; 2],
    pub high_wind: [f32; 2],
    /// Slow rise of the air, m/s, for [`crate::Sky::lift`].
    pub lift: f32,
}

/// A square of the middle latitudes. Places are meters east (`x`) and south (`z`) of its corner.
#[derive(Clone, Debug)]
pub struct Region {
    n: usize,
    cell: f64,
    /// Average west wind, m/s: upper, lower.
    wind: [f64; 2],
    /// How much faster the upper wind is while there are no storms, m/s.
    shear: f64,
    /// Inverse square of the size at which layers feel each other, 1/m^2.
    coupling: f64,
    /// Rate at which ground friction stops the lower swirls, 1/s.
    pub friction: f64,
    /// Swirl of each layer, without the average.
    swirl: [Vec<f64>; 2],
    /// Stream function: wind blows along its lines.
    stream: [Vec<f64>; 2],
    lift: Vec<f64>,
    turns: Vec<Complex>,
    pub time: f64,
}

impl Region {
    /// `n` by `n` points (a power of two) over `size` meters. `shear` is how much faster the upper
    /// west wind is, m/s: about 25 in winter and 15 in summer.
    pub fn new(n: usize, size: f64, shear: f64, seed: u32) -> Self {
        assert!(n.is_power_of_two() && n >= 16, "bad weather map size {n}");
        // Stability of the air: 0.012 per second is usual.
        let reach = 0.012 * DEPTH / TURNING;
        let turns = (0..n / 2).map(|i| (-std::f64::consts::TAU * i as f64 / n as f64).sin_cos()).map(|(s, c)| [c, s]).collect();
        let mut out = Self {
            n,
            cell: size / n as f64,
            wind: [5.0 + shear, 5.0],
            shear,
            coupling: 8.0 / (reach * reach),
            friction: 1.0 / (3.0 * 86_400.0),
            swirl: [vec![0.0; n * n], vec![0.0; n * n]],
            stream: [vec![0.0; n * n], vec![0.0; n * n]],
            lift: vec![0.0; n * n],
            turns,
            time: 0.0,
        };
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        for layer in 0..2 {
            for (mx, my) in (1..6).flat_map(|x| (-5..6).map(move |y| (x, y))) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let phase = f64::from(state) / f64::from(u32::MAX) * std::f64::consts::TAU;
                for (c, q) in out.swirl[layer].iter_mut().enumerate() {
                    let (i, j) = ((c % n) as f64, (c / n) as f64);
                    let turn = std::f64::consts::TAU / n as f64 * (f64::from(mx) * i + f64::from(my) * j) + phase;
                    *q += 1.2e-6 * turn.cos();
                }
            }
        }
        out.stream = out.invert(&out.swirl);
        out
    }

    /// Lets weather develop. Steps are half an hour or less.
    pub fn advance(&mut self, seconds: f64) {
        let mut left = seconds;
        while left > 1e-6 {
            let mut fastest = 30.0_f64;
            let mut sum = 0.0;
            for c in 0..self.n * self.n {
                let [u, v] = self.look(c).high_wind;
                fastest = fastest.max(f64::from(u.abs() + v.abs()));
                sum += (f64::from(u) - self.wind[0]).powi(2) + f64::from(v).powi(2);
            }
            // Storms mix warm and cold air and so use up the contrast that feeds them (estimate).
            let eddies = sum / (self.n * self.n) as f64 / (STORMY * STORMY);
            self.wind[0] = self.wind[1] + self.shear / (1.0 + eddies);
            let dt = (0.6 * self.cell / fastest).min(1800.0).min(left);
            self.step(dt);
            left -= dt;
        }
    }

    fn step(&mut self, dt: f64) {
        // Three evaluations of rising order (Shu & Osher 1988).
        let old = self.swirl.clone();
        for (keep, take) in [(0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0)] {
            self.stream = self.invert(&self.swirl);
            let change = [self.tendency(0), self.tendency(1)];
            for layer in 0..2 {
                for (c, q) in self.swirl[layer].iter_mut().enumerate() {
                    *q = keep * old[layer][c] + take * (*q + dt * change[layer][c]);
                }
            }
        }
        self.smooth();
        self.stream = self.invert(&self.swirl);
        self.find_lift();
        self.time += dt;
    }

    /// Change of swirl by the flow and friction. North is toward lower rows.
    fn tendency(&self, layer: usize) -> Vec<f64> {
        let (n, d) = (self.n, self.cell);
        let half = 0.5 * self.coupling * (self.wind[0] - self.wind[1]);
        let gradient = BETA + if layer == 0 { half } else { -half };
        let (q, s) = (&self.swirl[layer], &self.stream[layer]);
        let carried = self.jacobian(s, q);
        let mut out = vec![0.0; n * n];
        for (c, o) in out.iter_mut().enumerate() {
            let [w, e, north, south] = self.around(c);
            let east = (q[e] - q[w]) / (2.0 * d);
            let northward = (s[e] - s[w]) / (2.0 * d);
            *o = -carried[c] - self.wind[layer] * east - northward * gradient;
            if layer == 1 {
                let spin = (s[w] + s[e] + s[north] + s[south] - 4.0 * s[c]) / (d * d);
                *o -= self.friction * spin;
            }
        }
        out
    }

    /// Neighbors to the west, east, north and south.
    fn around(&self, c: usize) -> [usize; 4] {
        let n = self.n;
        let (i, j) = (c % n, c / n);
        [(i + n - 1) % n + j * n, (i + 1) % n + j * n, i + (j + n - 1) % n * n, i + (j + 1) % n * n]
    }

    /// Flow along `s` carrying `q`, in the form that keeps energy and swirl.
    fn jacobian(&self, s: &[f64], q: &[f64]) -> Vec<f64> {
        let n = self.n;
        let scale = 1.0 / (12.0 * self.cell * self.cell);
        (0..n * n)
            .map(|c| {
                let [w, e, no, so] = self.around(c);
                let [nw, ne, ..] = self.around(no);
                let [sw, se, ..] = self.around(so);
                let one = (s[e] - s[w]) * (q[no] - q[so]) - (s[no] - s[so]) * (q[e] - q[w]);
                let two = s[e] * (q[ne] - q[se]) - s[w] * (q[nw] - q[sw]) - s[no] * (q[ne] - q[nw]) + s[so] * (q[se] - q[sw]);
                let three = q[no] * (s[ne] - s[nw]) - q[so] * (s[se] - s[sw]) - q[e] * (s[ne] - s[se]) + q[w] * (s[nw] - s[sw]);
                (one + two + three) * scale
            })
            .collect()
    }

    /// Stream functions that belong to the swirls.
    fn invert(&self, swirl: &[Vec<f64>; 2]) -> [Vec<f64>; 2] {
        // Both real fields fit into one complex transform.
        let mut waves: Vec<Complex> = swirl[0].iter().zip(&swirl[1]).map(|(a, b)| [a + b, a - b]).collect();
        self.transform(&mut waves, false);
        let n = self.n;
        let source = waves.clone();
        for (c, w) in waves.iter_mut().enumerate() {
            let k2 = self.wave_number(c);
            let m = (n - c % n) % n + (n - c / n) % n * n;
            let (a, b) = (source[c], source[m]);
            // Take the two fields apart: sum and difference of the layers.
            let sum = [0.5 * (a[0] + b[0]), 0.5 * (a[1] - b[1])];
            let gap = [0.5 * (a[1] + b[1]), 0.5 * (b[0] - a[0])];
            let (by_sum, by_gap) = (if k2 > 0.0 { -1.0 / k2 } else { 0.0 }, -1.0 / (k2 + self.coupling));
            let (sum, gap) = ([sum[0] * by_sum, sum[1] * by_sum], [gap[0] * by_gap, gap[1] * by_gap]);
            *w = [sum[0] - gap[1], sum[1] + gap[0]];
        }
        self.transform(&mut waves, true);
        let scale = 0.5 / (n * n) as f64;
        [waves.iter().map(|w| (w[0] + w[1]) * scale).collect(), waves.iter().map(|w| (w[0] - w[1]) * scale).collect()]
    }

    /// Square of the wave number of an entry of the transform, as the grid's differences see it.
    fn wave_number(&self, c: usize) -> f64 {
        let one = |i: usize| 2.0 - 2.0 * (std::f64::consts::TAU * i as f64 / self.n as f64).cos();
        (one(c % self.n) + one(c / self.n)) / (self.cell * self.cell)
    }

    /// Takes out what is too small for the grid.
    fn smooth(&mut self) {
        let n = self.n;
        let mut waves: Vec<Complex> = self.swirl[0].iter().zip(&self.swirl[1]).map(|(a, b)| [*a, *b]).collect();
        self.transform(&mut waves, false);
        for (c, w) in waves.iter_mut().enumerate() {
            let far = |i: usize| i.min(n - i) as f64 / (n / 2) as f64;
            let r = far(c % n).hypot(far(c / n));
            let keep = if c == 0 { 0.0 } else { (-1.5 * r.powi(8)).exp() };
            *w = [w[0] * keep, w[1] * keep];
        }
        self.transform(&mut waves, true);
        let scale = 1.0 / (n * n) as f64;
        for (c, w) in waves.iter().enumerate() {
            (self.swirl[0][c], self.swirl[1][c]) = (w[0] * scale, w[1] * scale);
        }
    }

    fn transform(&self, data: &mut [Complex], back: bool) {
        let n = self.n;
        for row in data.chunks_mut(n) {
            fft(row, &self.turns, back);
        }
        let mut column = vec![[0.0; 2]; n];
        for i in 0..n {
            for j in 0..n {
                column[j] = data[i + j * n];
            }
            fft(&mut column, &self.turns, back);
            for j in 0..n {
                data[i + j * n] = column[j];
            }
        }
    }

    /// Air rises where the layers warm less, or cool more, than the flow alone would make them.
    fn find_lift(&mut self) {
        let change = self.invert(&[self.tendency(0), self.tendency(1)]);
        let [up, low] = &self.stream;
        let thick: Vec<f64> = up.iter().zip(low).map(|(a, b)| a - b).collect();
        let middle: Vec<f64> = up.iter().zip(low).map(|(a, b)| 0.5 * (a + b)).collect();
        let carried = self.jacobian(&middle, &thick);
        let mean = 0.5 * (self.wind[0] + self.wind[1]);
        let shear = self.wind[0] - self.wind[1];
        let lift = (0..thick.len())
            .map(|c| {
                let [w, e, ..] = self.around(c);
                let east = |f: &[f64]| (f[e] - f[w]) / (2.0 * self.cell);
                let follows = change[0][c] - change[1][c] + carried[c] + mean * east(&thick) - shear * east(&middle);
                -follows * DEPTH * self.coupling / (4.0 * TURNING)
            })
            .collect();
        self.lift = lift;
    }

    pub fn points(&self) -> usize {
        self.n
    }

    /// Side of the map, m.
    pub fn size(&self) -> f64 {
        self.cell * self.n as f64
    }

    /// Weather at a point of the grid, counted east, then south.
    pub fn look(&self, c: usize) -> Outlook {
        let [w, e, north, south] = self.around(c);
        let flow = |s: &[f64], mean: f64| {
            let d = 2.0 * self.cell;
            [(mean - (s[north] - s[south]) / d) as f32, (-(s[e] - s[w]) / d) as f32]
        };
        let [up, low] = &self.stream;
        // Pressure at the ground follows from the layers above by carrying on their trend.
        let ground = low[c] - 0.5 * (up[c] - low[c]);
        Outlook {
            pressure: (101_300.0 + 1.2 * TURNING * ground) as f32,
            warmth: (TURNING * (up[c] - low[c]) / (R_DRY * LAYERS)) as f32,
            low_wind: flow(low, self.wind[1]),
            high_wind: flow(up, self.wind[0]),
            lift: self.lift[c] as f32,
        }
    }

    /// Weather at a place, m east and south of the corner.
    pub fn at(&self, x: f64, z: f64) -> Outlook {
        let (i, j) = ((x / self.cell).floor(), (z / self.cell).floor());
        let (tx, tz) = ((x / self.cell - i) as f32, (z / self.cell - j) as f32);
        let wrap = |v: f64| v.rem_euclid(self.n as f64) as usize % self.n;
        let corner = |a: f64, b: f64| self.look(wrap(i + a) + wrap(j + b) * self.n);
        let mix = |a: Outlook, b: Outlook, t: f32| {
            let one = |a: f32, b: f32| a + (b - a) * t;
            Outlook {
                pressure: one(a.pressure, b.pressure),
                warmth: one(a.warmth, b.warmth),
                low_wind: [one(a.low_wind[0], b.low_wind[0]), one(a.low_wind[1], b.low_wind[1])],
                high_wind: [one(a.high_wind[0], b.high_wind[0]), one(a.high_wind[1], b.high_wind[1])],
                lift: one(a.lift, b.lift),
            }
        };
        mix(mix(corner(0.0, 0.0), corner(1.0, 0.0), tx), mix(corner(0.0, 1.0), corner(1.0, 1.0), tx), tz)
    }

    /// Air over a place, for a [`crate::Sky`] there. Rising air is damp and sinking air dry.
    pub fn sounding(&self, x: f64, z: f64, climate: Climate) -> Sounding {
        self.at(x, z).sounding(climate)
    }
}

impl Outlook {
    /// See [`Region::sounding`].
    pub fn sounding(&self, climate: Climate) -> Sounding {
        let ground = climate.temperature + self.warmth;
        let damp = (self.lift / 0.015).clamp(-1.0, 1.0) * 0.5;
        let readings: Vec<_> = (0..=36)
            .map(|i| {
                let h = i as f32 * 500.0;
                let low = (h / 11_000.0).min(1.0);
                let humidity = climate.humidity + (0.45 - climate.humidity) * low + damp * (h / 1500.0).min(1.0);
                let up = ((h - 2500.0) / 8000.0).clamp(0.0, 1.0);
                let wind = [0, 1].map(|a| self.low_wind[a] + (self.high_wind[a] - self.low_wind[a]) * up);
                let dry = if h > 11_000.0 { 0.1 } else { 1.0 };
                (h, ground - 6.5e-3 * h.min(11_000.0), humidity.clamp(0.08, 0.99) * dry, wind)
            })
            .collect();
        Sounding::from_readings(self.pressure, &readings)
    }
}

fn fft(data: &mut [Complex], turns: &[Complex], back: bool) {
    let n = data.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let stride = n / (2 * half);
        for block in data.chunks_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (i, (a, b)) in low.iter_mut().zip(high).enumerate() {
                let [c, s] = turns[i * stride];
                let s = if back { -s } else { s };
                let t = [b[0] * c - b[1] * s, b[0] * s + b[1] * c];
                *b = [a[0] - t[0], a[1] - t[1]];
                *a = [a[0] + t[0], a[1] + t[1]];
            }
        }
        half *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: f64 = 12.0e6;

    #[test]
    fn small_waves_grow_at_the_rate_of_theory() {
        // One wave of 6000 km, no friction and no change of the Earth's turning.
        let mut map = Region::new(64, SIZE, 20.0, 1);
        map.friction = 0.0;
        for layer in 0..2 {
            for (c, q) in map.swirl[layer].iter_mut().enumerate() {
                let x = (c % 64) as f64 / 64.0 * std::f64::consts::TAU;
                *q = 1e-9 * (2.0 * x + layer as f64).cos();
            }
        }
        let strength = |m: &Region| m.stream[0].iter().map(|s| s * s).sum::<f64>().sqrt();
        map.advance(6.0 * 86_400.0);
        let one = strength(&map);
        map.advance(2.0 * 86_400.0);
        let rate = (strength(&map) / one).ln() / (2.0 * 86_400.0);
        // Phillips: with half the shear U and wave number k, on a plane where turning changes by
        // beta, the rate is k times the imaginary part of the wave speed.
        let (k, kd2, u) = (2.0 * std::f64::consts::TAU / SIZE, map.coupling, 10.0);
        let k2 = k * k;
        let inside = BETA * BETA * kd2 * kd2 / (4.0 * k2 * k2) / (k2 + kd2).powi(2) - u * u * (kd2 - k2) / (kd2 + k2);
        let want = k * (-inside).max(0.0).sqrt();
        assert!((rate / want - 1.0).abs() < 0.08, "{rate:e} {want:e}");
    }

    #[test]
    fn highs_lows_and_a_jet_form_by_themselves() {
        let mut map = Region::new(64, SIZE, 22.0, 3);
        map.advance(30.0 * 86_400.0);
        let (mut low, mut high, mut jet, mut warm) = (f32::MAX, 0.0_f32, 0.0_f32, 0.0_f32);
        let mut lifts = Vec::new();
        for _ in 0..10 {
            map.advance(86_400.0);
            for c in 0..64 * 64 {
                let o = map.look(c);
                low = low.min(o.pressure);
                high = high.max(o.pressure);
                jet = jet.max(o.high_wind[0].hypot(o.high_wind[1]));
                warm = warm.max(o.warmth.abs());
                lifts.push(o.lift);
            }
        }
        lifts.sort_by(f32::total_cmp);
        let rise = lifts[lifts.len() * 98 / 100];
        println!("low {low} high {high} jet {jet} warm {warm} lift {rise}");
        // Usual on real maps: 960 to 1045 hPa, jets of 40 to 100 m/s, 5 to 20 K, some cm/s.
        assert!((93_000.0..100_000.0).contains(&low) && (102_500.0..107_000.0).contains(&high), "{low} {high}");
        assert!((35.0..120.0).contains(&jet) && (4.0..30.0).contains(&warm), "{jet} {warm}");
        assert!((0.01..0.1).contains(&rise), "{rise}");
    }

    #[test]
    fn wind_blows_the_right_way_around_and_lows_bring_rain_ahead() {
        let mut map = Region::new(64, SIZE, 22.0, 3);
        map.advance(35.0 * 86_400.0);
        let n = 64;
        let low = (0..n * n).min_by(|a, b| map.look(*a).pressure.total_cmp(&map.look(*b).pressure)).unwrap_or(0);
        let place = |dx: usize| map.look((low % n + dx) % n + low / n * n);
        // Around a low in the north: from the south (toward -z) on its east side, from the north on
        // its west side.
        let (east, west) = (place(3), place(n - 3));
        assert!(east.low_wind[1] < -2.0 && west.low_wind[1] > 2.0, "{east:?} {west:?}");
        // Air from the south rises, air from the north sinks, over the whole map.
        let sum: f32 = (0..n * n).map(|c| map.look(c)).map(|o| -o.low_wind[1] * o.lift).sum();
        assert!(sum > 0.0, "{sum}");
        // Warm air comes from the south as well.
        let sum: f32 = (0..n * n).map(|c| map.look(c)).map(|o| -o.low_wind[1] * o.warmth).sum();
        assert!(sum > 0.0, "{sum}");
        let air = map.sounding(1e6, 2e6, Climate::WINTER);
        assert!(air.levels.len() > 30 && air.ground_dew_point() <= air.ground_temperature() + 0.1);
    }
}
