//! A box of simulated air: wind that goes around walls, speeds up in gaps and swirls behind them.
//!
//! Air is kept from piling up on a grid of cubes; bodies that cannot move are solid cubes in it.
//! The wind of [`crate::Wind`] blows in on the sides it comes from and leaves on the others. Moving
//! bodies are carried by the air but do not disturb it.
//!
//! Air is thin enough here that only the grid's own blur slows small swirls, as in most game
//! solvers. The tests compare with measurements behind a cube and a square post. Things thinner
//! than a cell do not count, and an obstacle should be at least four cells wide for a good wake.

use ab_math::Vec3;

use crate::rigid::RigidBody;
use crate::water::threads;

/// Overshoot of the pressure solver; between 1 and 2.
const PUSH: f32 = 1.75;
/// Share of the speed along a wall that is lost each second, times speed over cell size.
const WALL_DRAG: f32 = 0.06;

/// The wind around the box, looked up on every fourth grid point and blended in between: it has no
/// finer detail worth its cost.
struct Outside {
    size: [usize; 3],
    values: Vec<Vec3>,
}

/// Cells between the points of [`Outside`].
const APART: usize = 4;

impl Outside {
    fn new(flow: &AirFlow, wind: &dyn Fn(Vec3) -> Vec3) -> Self {
        let size = flow.size.map(|n| n.div_ceil(APART) + 1);
        let count = size[0] * size[1] * size[2];
        let values = (0..count)
            .map(|c| {
                let at = Vec3::new((c % size[0]) as f32, (c / size[0] % size[1]) as f32, (c / (size[0] * size[1])) as f32);
                // Half a cell up, where the lowest air is.
                wind(flow.min + (at * APART as f32).max(Vec3::new(0.0, 0.5, 0.0)) * flow.cell)
            })
            .collect();
        Self { size, values }
    }

    /// Speed along an axis, at a point in cells from the corner.
    fn at(&self, g: [f32; 3], axis: usize) -> f32 {
        let mut index = [0; 3];
        let mut t = [0.0; 3];
        for a in 0..3 {
            let v = g[a] / APART as f32;
            index[a] = (v as usize).min(self.size[a] - 2);
            t[a] = v - index[a] as f32;
        }
        let f = std::array::from_fn(|c| {
            let [i, j, k] = [0, 1, 2].map(|a: usize| index[a] + (c >> a & 1));
            self.values[i + self.size[0] * (j + self.size[1] * k)][axis]
        });
        AirFlow::blend(f, t)
    }
}

#[derive(Clone, Debug)]
pub struct AirFlow {
    min: Vec3,
    cell: f32,
    size: [usize; 3],
    /// Flow through the low side of each cell, by axis.
    speed: [Vec<f32>; 3],
    pressure: Vec<f32>,
    /// Sides through which the wind blows into the box, by axis.
    inlet: [Vec<bool>; 3],
    /// Cells taken up by bodies that cannot move.
    solid: Vec<bool>,
    /// What the solids were built from.
    built: Vec<(ab_math::DVec3, ab_math::DQuat, f64)>,
    started: bool,
    /// Pressure rounds per step.
    pub rounds: usize,
    /// Longest step, in cells of travel.
    pub reach: f32,
}

impl AirFlow {
    /// Box from `min` to about `max` with cubes of side `cell`. It should reach several obstacle
    /// heights past the obstacles, most of all downwind.
    pub fn new(min: Vec3, max: Vec3, cell: f32) -> Self {
        let size = ((max - min) / cell).round().max(Vec3::new(4.0, 3.0, 1.0));
        let size = [size.x as usize, size.y as usize, size.z as usize];
        let count = (size[0] + 1) * (size[1] + 1) * (size[2] + 1);
        Self {
            min,
            cell,
            size,
            speed: std::array::from_fn(|_| vec![0.0; count]),
            pressure: vec![0.0; count],
            inlet: std::array::from_fn(|_| vec![false; count]),
            solid: vec![false; count],
            built: Vec::new(),
            started: false,
            rounds: 24,
            reach: 2.0,
        }
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.min, self.min + Vec3::from_array(self.size.map(|n| n as f32)) * self.cell)
    }

    pub fn cell(&self) -> f32 {
        self.cell
    }

    fn strides(&self) -> [usize; 3] {
        let x = self.size[0] + 1;
        [1, x, x * (self.size[1] + 1)]
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        let s = self.strides();
        i + s[1] * j + s[2] * k
    }

    /// Whether a point lies in a solid cell.
    pub fn blocked(&self, p: Vec3) -> bool {
        let g = (p - self.min) / self.cell;
        let at = g.to_array();
        (0..3).all(|a| at[a] >= 0.0 && at[a] < self.size[a] as f32)
            && self.solid[self.index(g.x as usize, g.y as usize, g.z as usize)]
    }

    /// The eight grid values around a point, for the velocity along one axis, and where the point
    /// lies between them. The point is in cells from the corner.
    #[inline]
    fn around(&self, field: &[f32], g: [f32; 3], axis: usize) -> ([f32; 8], [f32; 3]) {
        let s = self.strides();
        let mut index = 0;
        let mut t = [0.0_f32; 3];
        let mut step = s;
        for a in 0..3 {
            let (shift, most) = if a == axis { (0.0, self.size[a]) } else { (0.5, self.size[a] - 1) };
            let v = (g[a] - shift).clamp(0.0, most as f32);
            let i = (v as usize).min(most.saturating_sub(1));
            index += i * s[a];
            t[a] = v - i as f32;
            if most == 0 {
                step[a] = 0;
            }
        }
        let f = &field[index..=index + step[0] + step[1] + step[2]];
        let [x, y, z] = step;
        ([f[0], f[x], f[y], f[x + y], f[z], f[x + z], f[y + z], f[x + y + z]], t)
    }

    #[inline]
    fn blend(f: [f32; 8], t: [f32; 3]) -> f32 {
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let (a, b) = (mix(f[0], f[1], t[0]), mix(f[2], f[3], t[0]));
        let (c, d) = (mix(f[4], f[5], t[0]), mix(f[6], f[7], t[0]));
        mix(mix(a, b, t[1]), mix(c, d, t[1]), t[2])
    }

    /// Velocity along one axis at a point.
    #[inline]
    fn part(&self, field: &[f32], g: [f32; 3], axis: usize) -> f32 {
        let (f, t) = self.around(field, g, axis);
        Self::blend(f, t)
    }

    fn sample(&self, g: [f32; 3]) -> Vec3 {
        Vec3::new(self.part(&self.speed[0], g, 0), self.part(&self.speed[1], g, 1), self.part(&self.speed[2], g, 2))
    }

    /// Air velocity at a point, and how much of it to use, falling to zero at the open sides of the
    /// box. `None` outside.
    pub fn at(&self, p: Vec3) -> Option<(Vec3, f32)> {
        if !self.started {
            return None;
        }
        let g = ((p - self.min) / self.cell).to_array();
        let mut share = 1.0_f32;
        for a in 0..3 {
            let n = self.size[a] as f32;
            if g[a] < 0.0 && a != 1 || g[a] > n {
                return None;
            }
            let edge = if a == 1 { n - g[a] } else { g[a].min(n - g[a]) };
            share = share.min(edge * 0.5);
        }
        Some((self.sample(g), share))
    }

    /// Marks cells inside fixed bodies, when those changed.
    fn build(&mut self, bodies: &[RigidBody]) {
        let (low, high) = self.bounds();
        let inside = |b: &&RigidBody| {
            let (l, h) = b.bounds();
            b.is_fixed() && h.as_vec3().cmpgt(low).all() && l.as_vec3().cmplt(high).all()
        };
        let now: Vec<_> = bodies.iter().filter(inside).map(|b| (b.position, b.rotation, b.volume())).collect();
        if self.started && now == self.built {
            return;
        }
        self.built = now;
        self.solid.fill(false);
        for b in bodies.iter().filter(inside) {
            let (l, h) = b.bounds();
            let cell_of = |p: Vec3| {
                let g = ((p - self.min) / self.cell).to_array();
                [0, 1, 2].map(|a: usize| (g[a].max(0.0) as usize).min(self.size[a] - 1))
            };
            let (l, h) = (cell_of(l.as_vec3()), cell_of(h.as_vec3()));
            for k in l[2]..=h[2] {
                for j in l[1]..=h[1] {
                    for i in l[0]..=h[0] {
                        let p = self.min + (Vec3::new(i as f32, j as f32, k as f32) + 0.5) * self.cell;
                        if b.distance(p.as_dvec3()).0 < 0.0 {
                            let c = self.index(i, j, k);
                            self.solid[c] = true;
                        }
                    }
                }
            }
        }
    }

    /// Advances by `dt` seconds with `wind` around the box.
    pub fn step(&mut self, dt: f32, bodies: &[RigidBody], wind: &dyn Fn(Vec3) -> Vec3) {
        self.build(bodies);
        let wind = &Outside::new(self, wind);
        if !self.started {
            self.started = true;
            for axis in 0..3 {
                for k in 0..=self.size[2] {
                    for j in 0..=self.size[1] {
                        for i in 0..=self.size[0] {
                            let c = self.index(i, j, k);
                            self.speed[axis][c] = wind.at(Self::side(axis, [i, j, k]), axis);
                        }
                    }
                }
            }
            self.border(wind, 0.0);
            for _ in 0..8 {
                self.balance();
            }
        }
        let fastest = self.speed.iter().flatten().fold(0.0_f32, |m, v| m.max(v.abs()));
        let parts = (fastest * dt / (self.reach * self.cell)).ceil().clamp(1.0, 4.0);
        for _ in 0..parts as usize {
            self.carry(dt / parts);
            self.border(wind, dt / parts);
            self.balance();
        }
    }

    /// Middle of the low side of a cell, in cells from the corner.
    fn side(axis: usize, at: [usize; 3]) -> [f32; 3] {
        let mut g = [at[0] as f32 + 0.5, at[1] as f32 + 0.5, at[2] as f32 + 0.5];
        g[axis] -= 0.5;
        g
    }

    /// Moves the flow with itself, twice for sharpness (MacCormack's scheme).
    fn carry(&mut self, dt: f32) {
        let old = &*self;
        let [nx, ny, nz] = old.size;
        let pace = dt / old.cell;
        // Does something for each side along an axis, sharing the layers between threads.
        fn run<T: Copy + Send>(size: [usize; 3], axis: usize, empty: T, work: &(dyn Fn([usize; 3], usize) -> T + Sync)) -> Vec<T> {
            let [nx, ny, nz] = size;
            let layer = (nx + 1) * (ny + 1);
            let mut out = vec![empty; layer * (nz + 1)];
            let rows = |first: usize, part: &mut [T]| {
                for (l, part) in part.chunks_mut(layer).enumerate() {
                    let k = first + l;
                    if k >= nz + usize::from(axis == 2) {
                        continue;
                    }
                    for j in 0..ny + usize::from(axis == 1) {
                        for i in 0..nx + usize::from(axis == 0) {
                            let c = i + j * (nx + 1);
                            part[c] = work([i, j, k], c + k * layer);
                        }
                    }
                }
            };
            let share = (nz + 1).div_ceil(threads());
            if share > nz || layer * nz < 8000 {
                rows(0, &mut out);
            } else {
                std::thread::scope(|s| {
                    for (n, part) in out.chunks_mut(share * layer).enumerate() {
                        let rows = &rows;
                        s.spawn(move || rows(n * share, part));
                    }
                });
            }
            out
        }
        // Where the air at each side came from, and what it brings: how far, the value there, and
        // the range of the values around that place.
        type Origin = ([f32; 3], f32, f32, f32);
        let came: [Vec<Origin>; 3] = std::array::from_fn(|a| {
            run(old.size, a, ([0.0; 3], 0.0, 0.0, 0.0), &|at, _| {
                let g = Self::side(a, at);
                let half = old.sample(g) * (0.5 * pace);
                let way = (old.sample([g[0] - half.x, g[1] - half.y, g[2] - half.z]) * pace).to_array();
                let (f, t) = old.around(&old.speed[a], [g[0] - way[0], g[1] - way[1], g[2] - way[2]], a);
                let (low, high) = f.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
                (way, Self::blend(f, t), low, high)
            })
        });
        let next: [Vec<f32>; 3] = std::array::from_fn(|a| {
            let first: Vec<f32> = came[a].iter().map(|c| c.1).collect();
            let came = &came[a];
            run(old.size, a, 0.0, &|at, c| {
                let g = Self::side(a, at);
                let (way, value, low, high) = came[c];
                let back = old.part(&first, [g[0] + way[0], g[1] + way[1], g[2] + way[2]], a);
                // Not beyond what was there, or it would ring.
                (value + 0.5 * (old.speed[a][c] - back)).max(low).min(high)
            })
        });
        self.speed = next;

        // Walls and the ground hold the air next to them back.
        let s = self.strides();
        for axis in 0..3 {
            for k in 0..nz + usize::from(axis == 2) {
                for j in 0..ny + usize::from(axis == 1) {
                    for i in 0..nx + usize::from(axis == 0) {
                        let c = i + s[1] * j + s[2] * k;
                        let at = [i, j, k];
                        let touches = (0..3).filter(|&b| b != axis).any(|b| {
                            at[b] > 0 && self.solid[c - s[b]] || at[b] + 1 < self.size[b] && self.solid[c + s[b]]
                        });
                        if touches || j == 0 && axis != 1 {
                            let v = &mut self.speed[axis][c];
                            *v /= 1.0 + WALL_DRAG * v.abs() * pace;
                        }
                    }
                }
            }
        }
    }

    /// Lets the wind in where it blows into the box, and stops flow into solids and the ground.
    fn border(&mut self, wind: &Outside, dt: f32) {
        let s = self.strides();
        let n = self.size;
        for axis in 0..3 {
            for k in 0..n[2] + usize::from(axis == 2) {
                for j in 0..n[1] + usize::from(axis == 1) {
                    for i in 0..n[0] + usize::from(axis == 0) {
                        let at = [i, j, k];
                        let c = i + s[1] * j + s[2] * k;
                        let (first, last) = (at[axis] == 0, at[axis] == n[axis]);
                        if axis == 1 && first || n[axis] == 1 {
                            self.speed[axis][c] = 0.0;
                        } else if first || last {
                            let v = wind.at(Self::side(axis, at), axis);
                            let inlet = first && v > 0.0 || last && v < 0.0;
                            self.inlet[axis][c] = inlet;
                            if inlet {
                                self.speed[axis][c] = v;
                            }
                        }
                        // Near the open sides the air gives in to the wind outside, or eddies that
                        // leave would be reflected and grow.
                        let edge = (0..3)
                            .filter(|&a| n[a] > 1)
                            .map(|a| if a == 1 { n[a] - at[a].min(n[a]) } else { at[a].min(n[a] - at[a].min(n[a])) })
                            .min()
                            .unwrap_or(9);
                        if edge < 3 && !(axis == 1 && first) {
                            let v = wind.at(Self::side(axis, at), axis);
                            let now = &mut self.speed[axis][c];
                            *now += (v - *now) * (dt * 3.0 * (3 - edge) as f32).min(1.0);
                        }
                        let shut = !last && self.solid[c] || !first && self.solid[c - s[axis]];
                        if shut {
                            self.speed[axis][c] = 0.0;
                        }
                    }
                }
            }
        }
    }

    /// Finds the pressure that keeps air from piling up, and applies it.
    fn balance(&mut self) {
        let s = self.strides();
        let [nx, ny, nz] = self.size;
        let n = self.size;
        // Whether pressure can move the air through the low side of a cell. Air leaves the box
        // freely, against zero pressure.
        let free = |c: usize, at: [usize; 3], axis: usize| -> bool {
            let (first, last) = (at[axis] == 0, at[axis] == n[axis]);
            if n[axis] == 1 || axis == 1 && first {
                return false;
            }
            if first {
                return !self.solid[c] && !self.inlet[axis][c];
            }
            if last {
                return !self.solid[c - s[axis]] && !self.inlet[axis][c];
            }
            !self.solid[c] && !self.solid[c - s[axis]]
        };
        let mut open: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0; self.pressure.len()]);
        for (axis, open) in open.iter_mut().enumerate() {
            for k in 0..nz + usize::from(axis == 2) {
                for j in 0..ny + usize::from(axis == 1) {
                    for i in 0..nx + usize::from(axis == 0) {
                        let c = i + s[1] * j + s[2] * k;
                        open[c] = f32::from(u8::from(free(c, [i, j, k], axis)));
                    }
                }
            }
        }
        // Red cells, then black ones, each from their fresh neighbors.
        let mut pressure = std::mem::take(&mut self.pressure);
        let mut gain = vec![0.0_f32; pressure.len()];
        let mut weight = vec![0.0_f32; pressure.len()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = i + s[1] * j + s[2] * k;
                    if self.solid[c] {
                        continue;
                    }
                    let sum: f32 = (0..3).map(|a| open[a][c] + open[a][c + s[a]]).sum();
                    if sum > 0.0 {
                        weight[c] = 1.0 / sum;
                        gain[c] = (0..3).map(|a| self.speed[a][c + s[a]] - self.speed[a][c]).sum();
                    }
                }
            }
        }
        for round in 0..self.rounds * 2 {
            let color = round & 1;
            for k in 0..nz {
                for j in 0..ny {
                    let start = (j + k + color) & 1;
                    let row = s[1] * j + s[2] * k;
                    for i in (start..nx).step_by(2) {
                        let c = row + i;
                        if weight[c] == 0.0 {
                            continue;
                        }
                        // Sides of the box have zero pressure beyond them; spare cells hold zero.
                        let low = |a: usize, at: usize| if at == 0 { 0.0 } else { pressure[c - s[a]] };
                        let sum = open[0][c] * low(0, i)
                            + open[0][c + 1] * pressure[c + 1]
                            + open[1][c] * low(1, j)
                            + open[1][c + s[1]] * pressure[c + s[1]]
                            + open[2][c] * low(2, k)
                            + open[2][c + s[2]] * pressure[c + s[2]];
                        let now = (sum - gain[c]) * weight[c];
                        pressure[c] += PUSH * (now - pressure[c]);
                    }
                }
            }
        }
        for axis in 0..3 {
            for k in 0..nz + usize::from(axis == 2) {
                for j in 0..ny + usize::from(axis == 1) {
                    for i in 0..nx + usize::from(axis == 0) {
                        let c = i + s[1] * j + s[2] * k;
                        if open[axis][c] > 0.0 {
                            let at = [i, j, k][axis];
                            let here = if at == n[axis] { 0.0 } else { pressure[c] };
                            let below = if at == 0 { 0.0 } else { pressure[c - s[axis]] };
                            self.speed[axis][c] -= here - below;
                        }
                    }
                }
            }
        }
        self.pressure = pressure;
    }

    /// Largest leftover gain of air in any cell, 1/s.
    pub fn leak(&self) -> f32 {
        let s = self.strides();
        let mut worst = 0.0_f32;
        for k in 0..self.size[2] {
            for j in 0..self.size[1] {
                for i in 0..self.size[0] {
                    let c = self.index(i, j, k);
                    if !self.solid[c] {
                        let gain: f32 = (0..3).map(|a| self.speed[a][c + s[a]] - self.speed[a][c]).sum();
                        worst = worst.max(gain.abs() / self.cell);
                    }
                }
            }
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::Shape;
    use ab_math::{DQuat, DVec3};

    fn block(half: DVec3, at: DVec3) -> RigidBody {
        RigidBody::new(Shape::Cuboid { half }, MILD_STEEL, at, DQuat::IDENTITY).fixed()
    }

    #[test]
    fn a_cube_shelters_the_ground_behind_it() {
        let cell = 1.0 / 6.0;
        let mut flow = AirFlow::new(Vec3::new(-3.0, 0.0, -3.0), Vec3::new(7.0, 3.5, 3.0), cell);
        let cube = [block(DVec3::splat(0.5), DVec3::new(0.0, 0.5, 0.0))];
        let mut wind = crate::Wind::new(6.0, [1.0, 0.0], 0.01, 3);
        let (mut ground, mut behind, mut free) = (vec![0.0; 24], 0.0, 0.0);
        const COUNT: usize = 600;
        for i in 0..200 + COUNT {
            wind.step(0.03, &[]);
            flow.step(0.03, &cube, &|p| wind.open(p.as_dvec3()).as_vec3());
            if i < 200 {
                continue;
            }
            let speed = |x: f32, y: f32, z: f32| flow.at(Vec3::new(x, y, z)).unwrap().0.x / COUNT as f32;
            for (i, m) in ground.iter_mut().enumerate() {
                *m += speed(0.5 + 0.15 * (i as f32 + 0.5), 0.06, 0.0) + speed(0.5 + 0.15 * (i as f32 + 0.5), 0.06, 0.12);
            }
            behind += speed(1.2, 0.5, 0.0);
            free += speed(1.2, 0.5, 2.0);
        }
        assert!(flow.leak() < 0.2, "{}", flow.leak());
        // Air near the ground runs back toward the cube and turns forward again; measured, 1.4
        // heights behind it.
        let turn = 0.15 * ground.iter().rposition(|v| *v < 0.0).map_or(0.0, |i| i as f32 + 1.0);
        assert!((0.4..2.2).contains(&turn), "{turn} {ground:.1?}");
        assert!(behind < 0.35 * free, "{behind} {free}");
        assert!(flow.blocked(Vec3::Y * 0.5) && !flow.blocked(Vec3::Y * 1.5));
    }

    #[test]
    fn a_gap_speeds_the_wind_up() {
        let mut flow = AirFlow::new(Vec3::new(-6.0, 0.0, -6.0), Vec3::new(10.0, 6.0, 6.0), 0.5);
        let walls = [
            block(DVec3::new(0.5, 2.0, 1.5), DVec3::new(0.0, 2.0, 2.5)),
            block(DVec3::new(0.5, 2.0, 1.5), DVec3::new(0.0, 2.0, -2.5)),
        ];
        for _ in 0..200 {
            flow.step(0.05, &walls, &|_| Vec3::X * 6.0);
        }
        let through = flow.at(Vec3::new(0.0, 1.5, 0.0)).unwrap().0.x;
        assert!((6.6..12.0).contains(&through), "{through}");
    }

    #[test]
    fn a_post_sheds_swirls_at_the_measured_rhythm() {
        let cell = 1.0 / 6.0;
        let mut flow = AirFlow::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::new(14.0, 12.0, cell), cell);
        flow.rounds = 40;
        let post = [block(DVec3::new(0.5, 0.5, 1.0), DVec3::new(0.0, 6.0, 0.0))];
        let (mut crossings, mut before) = (Vec::new(), 0.0);
        for i in 0..1400 {
            flow.step(0.08, &post, &|p| Vec3::new(1.0, if p.x < 0.0 { 0.05 } else { 0.0 }, 0.0));
            let v = flow.at(Vec3::new(2.5, 6.0, 0.5 * cell)).unwrap().0.y;
            if before < 0.0 && v >= 0.0 && i > 600 {
                crossings.push(i as f32 * 0.08);
            }
            before = v;
        }
        let rhythm = (crossings.len() - 1) as f32 / (crossings[crossings.len() - 1] - crossings[0]);
        // Strouhal number of a square post: 0.13.
        assert!((rhythm - 0.13).abs() < 0.02, "{rhythm}");
    }
}
