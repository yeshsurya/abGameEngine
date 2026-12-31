//! Water in tanks and pools: it splashes, sloshes, keeps its volume and carries things.
//!
//! Particles carry the water and its motion; a grid keeps it incompressible. Each step moves the
//! particles' velocities to the grid, finds the pressure that stops water from piling up or passing
//! through solids, and moves the result back (affine particle-in-cell, Jiang et al. 2015).
//!
//! Pressure and the motion of rigid bodies are solved together (Batty, Bertails & Bridson 2007), so
//! floating is not a special rule: bodies rise, sink, tip and get swept along because the water
//! pushes on every side of them, and they push back.
//!
//! Water is taken at 20 degrees Celsius: 998.2 kg/m^3. At game sizes its viscosity (1.0 mPa s) and
//! surface tension (73 mN/m) are far weaker than the grid can show, so both are left out. Bodies
//! should be at least two cells thick; thinner ones leak.

use ab_math::{DQuat, DVec3, Vec3};

use crate::material::Metal;
use crate::rigid::{RigidBody, Shape};

/// kg/m^3 at 20 degrees Celsius.
pub const DENSITY: f64 = 998.2;
/// Particles in a full cell: two along each side.
const PER_CELL: f32 = 8.0;
/// Water moves at most this many cells per step.
const REACH: f32 = 1.5;
/// Openness of the thin gap between a body and the wall it lies against, so water gets under it.
const GAP: f32 = 0.15;
const GAIN: f32 = 0.05;
const SLACK: f32 = 0.1;
const MOST_STEPS: usize = 4;
const NONE: u32 = u32::MAX;

/// A parcel of water.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub position: Vec3,
    pub velocity: Vec3,
    /// How velocity changes around the parcel: gradient of each component.
    spin: [Vec3; 3],
    /// Air mixed in, 0..1; whitens the surface.
    pub foam: f32,
}

/// One pressure unknown and its links to the six cells around it.
#[derive(Clone, Copy)]
struct Row {
    cell: usize,
    diagonal: f32,
    links: [(u32, f32); 6],
}

/// What a body does to the cells it cuts: pressure there pushes and turns it.
struct Coupling {
    body: usize,
    cells: Vec<(u32, Vec3, Vec3)>,
}

/// How water and everything else push a body.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Push {
    pub force: DVec3,
    pub twist: DVec3,
    /// Change of speed and spin per second by all but water: gravity, floors, other bodies.
    pub other: (DVec3, DVec3),
}

impl Push {
    /// Velocity and spin after `dt` if other pushes go on as they are.
    fn expect(&self, b: &RigidBody, dt: f64) -> (DVec3, DVec3) {
        if b.is_fixed() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        (b.velocity + self.other.0 * dt, b.spin + self.other.1 * dt)
    }
}

/// Water in a box with closed walls.
#[derive(Clone, Debug)]
pub struct Water {
    min: Vec3,
    cell: f32,
    /// Cells along each axis.
    size: [usize; 3],
    pub drops: Vec<Drop>,
    pub gravity: Vec3,
    /// No more water is added beyond this many particles.
    pub most_drops: usize,
    /// Velocity through the low side of each cell, per axis.
    speed: [Vec<f32>; 3],
    /// Open share of each cell side.
    open: [Vec<f32>; 3],
    pressure: Vec<f32>,
    /// Particles in each cell over a full cell's.
    filled: Vec<f32>,
    /// Share of each cell not taken up by bodies.
    space: Vec<f32>,
    /// How full the space around each wet cell is; 1 is right.
    crowd: Vec<f32>,
    strides: [usize; 3],
    /// Steps taken.
    count: u32,
    /// Solver rounds in the last step.
    pub rounds: usize,
    poured: f32,
    seed: u32,
}

impl Water {
    /// Empty tank from `min` to about `max`; the size is rounded to whole cells of side `cell`.
    pub fn tank(min: Vec3, max: Vec3, cell: f32) -> Self {
        let size = ((max - min) / cell).round().max(Vec3::splat(2.0));
        let size = [size.x as usize, size.y as usize, size.z as usize];
        let count = (size[0] + 1) * (size[1] + 1) * (size[2] + 1);
        Self {
            min,
            cell,
            size,
            drops: Vec::new(),
            gravity: Vec3::NEG_Y * 9.81,
            most_drops: 150_000,
            speed: std::array::from_fn(|_| vec![0.0; count]),
            open: std::array::from_fn(|_| vec![0.0; count]),
            pressure: vec![0.0; count],
            filled: vec![0.0; count],
            space: vec![1.0; count],
            crowd: vec![0.0; count],
            strides: [1, size[0] + 1, (size[0] + 1) * (size[1] + 1)],
            count: 0,
            rounds: 0,
            poured: 0.0,
            seed: 1,
        }
    }

    pub(crate) fn middle(&self) -> DVec3 {
        let (low, high) = self.bounds();
        ((low + high) / 2.0).as_dvec3()
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.min, self.min + Vec3::from_array(self.size.map(|n| n as f32)) * self.cell)
    }

    pub fn cell(&self) -> f32 {
        self.cell
    }

    /// Four solid sides and a bottom that keep bodies in, to add to the same world. The water itself
    /// never leaves the tank.
    pub fn walls(&self, thickness: f32, metal: Metal) -> [RigidBody; 5] {
        let (low, high) = self.bounds();
        let (middle, half) = ((low + high) / 2.0, (high - low) / 2.0);
        let t = thickness / 2.0;
        [(Vec3::NEG_X, Vec3::new(t, half.y, half.z + thickness)), (Vec3::X, Vec3::new(t, half.y, half.z + thickness)),
         (Vec3::NEG_Z, Vec3::new(half.x, half.y, t)), (Vec3::Z, Vec3::new(half.x, half.y, t)),
         (Vec3::NEG_Y, Vec3::new(half.x + thickness, t, half.z + thickness))]
        .map(|(side, size)| {
            let at = middle + side * (half + t);
            let shape = Shape::Cuboid { half: size.as_dvec3() };
            RigidBody::new(shape, metal, at.as_dvec3(), DQuat::IDENTITY).fixed()
        })
    }

    /// Volume of water in the tank, m^3.
    pub fn volume(&self) -> f32 {
        self.drops.len() as f32 * self.cell.powi(3) / PER_CELL
    }

    fn random(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32
    }

    fn add(&mut self, position: Vec3, velocity: Vec3) {
        let (low, high) = self.bounds();
        if self.drops.len() < self.most_drops && position.cmpge(low).all() && position.cmple(high).all() {
            self.drops.push(Drop { position, velocity, spin: [Vec3::ZERO; 3], foam: 0.0 });
        }
    }

    /// Fills a box with still water.
    pub fn fill(&mut self, low: Vec3, high: Vec3) {
        let step = self.cell / 2.0;
        let count = ((high - low) / step).round().max(Vec3::ZERO);
        for k in 0..count.z as usize {
            for j in 0..count.y as usize {
                for i in 0..count.x as usize {
                    // A little disorder keeps particles from moving in rows.
                    let jitter = Vec3::new(self.random(), self.random(), self.random()) * 0.5 + 0.25;
                    self.add(low + (Vec3::new(i as f32, j as f32, k as f32) + jitter) * step, Vec3::ZERO);
                }
            }
        }
    }

    /// Lets water in through a round opening of `radius` for `dt` seconds.
    pub fn pour(&mut self, from: Vec3, velocity: Vec3, radius: f32, dt: f32) {
        let speed = velocity.length();
        if speed <= 0.0 {
            return;
        }
        let ahead = velocity / speed;
        let (u, v) = ahead.any_orthonormal_pair();
        let each = self.cell.powi(3) / PER_CELL;
        self.poured += std::f32::consts::PI * radius * radius * speed * dt / each;
        while self.poured >= 1.0 {
            self.poured -= 1.0;
            let (r, a) = (radius * self.random().sqrt(), self.random() * std::f32::consts::TAU);
            let along = self.random() * speed * dt;
            self.add(from + u * (r * a.cos()) + v * (r * a.sin()) + ahead * along, velocity);
        }
    }

    /// Speeds up water within `radius` of a point, like a paddle.
    pub fn stir(&mut self, center: Vec3, radius: f32, change: Vec3) {
        for d in &mut self.drops {
            let near = 1.0 - d.position.distance(center) / radius;
            if near > 0.0 {
                d.velocity += change * near.min(1.0);
            }
        }
    }

    /// Height the water above a point would reach if it lay flat on the tank's floor.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let at = |v: f32, n: usize| ((v / self.cell) as usize).min(n - 1);
        let (i, k) = (at((x - self.min.x).max(0.0), self.size[0]), at((z - self.min.z).max(0.0), self.size[2]));
        let column: f32 = (0..self.size[1]).map(|j| self.filled[self.index(i, j, k)]).sum();
        self.min.y + column * self.cell
    }

    /// Average height of the surface, for a point above or in the tank.
    pub(crate) fn surface_near(&self, p: DVec3) -> Option<f64> {
        let (low, high) = self.bounds();
        let p = p.as_vec3();
        let inside = p.x > low.x && p.x < high.x && p.z > low.z && p.z < high.z && p.y > low.y;
        inside.then(|| f64::from(low.y + self.volume() / ((high.x - low.x) * (high.z - low.z))))
    }

    /// Cells far enough under water that no surface is near, by index as in [`Self::cell_at`].
    /// `layers` is how many full cells must lie on every side.
    pub fn deep_cells(&self, layers: usize) -> Vec<bool> {
        let mut deep: Vec<bool> = self.filled.iter().map(|f| *f >= 0.5).collect();
        for _ in 0..layers {
            for (axis, step) in self.strides.into_iter().enumerate() {
                let old = deep.clone();
                for c in 0..old.len() {
                    let at = [c % self.strides[1], c / self.strides[1] % (self.size[1] + 1), c / self.strides[2]][axis];
                    deep[c] = old[c] && at > 0 && at + 1 < self.size[axis] && old[c - step] && old[c + step];
                }
            }
        }
        deep
    }

    /// Index of the cell at a point, or of the nearest one.
    pub fn cell_at(&self, p: Vec3) -> usize {
        self.cell_index(p)
    }

    /// Pressure in Pa at a point, above that of the air.
    pub fn pressure(&self, at: Vec3) -> f32 {
        let c = self.cell_of(at);
        self.pressure[self.index(c[0], c[1], c[2])]
    }

    fn cell_of(&self, p: Vec3) -> [usize; 3] {
        let g = ((p - self.min) / self.cell).max(Vec3::ZERO);
        [
            (g.x as usize).min(self.size[0] - 1),
            (g.y as usize).min(self.size[1] - 1),
            (g.z as usize).min(self.size[2] - 1),
        ]
    }

    /// Steps to the eight corners of a cell.
    fn corners(&self) -> [usize; 8] {
        let s = self.strides;
        std::array::from_fn(|c| (c & 1) * s[0] + (c >> 1 & 1) * s[1] + (c >> 2) * s[2])
    }

    fn cell_index(&self, p: Vec3) -> usize {
        let c = self.cell_of(p);
        self.index(c[0], c[1], c[2])
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        let s = self.strides;
        i + s[1] * j + s[2] * k
    }

    pub(crate) fn steps_for(&self, dt: f64) -> usize {
        let fastest = self.drops.iter().map(|d| d.velocity.length_squared()).fold(0.0, f32::max).sqrt();
        let fastest = fastest + self.gravity.length() * dt as f32;
        ((fastest * dt as f32 / (self.cell * REACH)).ceil() as usize).clamp(1, MOST_STEPS)
    }

    /// Advances on its own. Use [`crate::PhysicsWorld`] to include bodies.
    pub fn step(&mut self, dt: f32) {
        let n = self.steps_for(f64::from(dt));
        for _ in 0..n {
            self.press_on(dt / n as f32, &[], &mut []);
            self.flow(dt / n as f32, &[]);
        }
    }

    /// Bodies in or near the tank.
    fn near(&self, bodies: &[RigidBody]) -> Vec<usize> {
        let (low, high) = self.bounds();
        (0..bodies.len())
            .filter(|&i| {
                let (l, h) = bodies[i].bounds();
                h.as_vec3().cmpgt(low + 1e-4).all() && l.as_vec3().cmplt(high - 1e-4).all()
            })
            .collect()
    }

    /// First half of a step: finds the new flow and adds how it pushes each body.
    pub(crate) fn press_on(&mut self, dt: f32, bodies: &[RigidBody], pushes: &mut [Push]) {
        if self.drops.is_empty() {
            return;
        }
        self.gather(dt);
        let touching = self.block(&self.near(bodies), bodies);
        self.press(dt, touching, bodies, pushes);
        self.extend();
    }

    /// Second half: moves the water, once the bodies have moved.
    pub(crate) fn flow(&mut self, dt: f32, bodies: &[RigidBody]) {
        if !self.drops.is_empty() {
            self.travel(dt, &self.near(bodies), bodies);
        }
    }

    /// Where a point lies between the grid's faces.
    #[inline]
    fn place(&self, p: Vec3) -> Place {
        let g = ((p - self.min) / self.cell).to_array();
        let mut out = Place::default();
        for a in 0..3 {
            // Along its own axis a face lies on whole numbers, across it on halves.
            for (kind, shift, most) in [(0, 0.5, self.size[a] - 2), (1, 0.0, self.size[a] - 1)] {
                let v = g[a] - shift;
                let i = (v.max(0.0) as usize).min(most);
                out.index[kind][a] = i * self.strides[a];
                out.t[kind][a] = (v - i as f32).clamp(0.0, 1.0);
            }
        }
        out
    }

    /// Orders particles by cell, which keeps memory access quick.
    fn sort(&mut self) {
        let mut start = vec![0_u32; self.filled.len() + 1];
        let cells: Vec<usize> = self.drops.iter().map(|d| self.cell_index(d.position)).collect();
        for c in &cells {
            start[c + 1] += 1;
        }
        for i in 1..start.len() {
            start[i] += start[i - 1];
        }
        let mut out = self.drops.clone();
        for (d, c) in self.drops.iter().zip(cells) {
            out[start[c] as usize] = *d;
            start[c] += 1;
        }
        self.drops = out;
    }

    /// Particles to grid, with gravity.
    fn gather(&mut self, dt: f32) {
        if self.count % 32 == 0 {
            self.sort();
        }
        self.count = self.count.wrapping_add(1);
        self.filled.fill(0.0);
        for d in &self.drops {
            let c = self.cell_index(d.position);
            self.filled[c] += 1.0 / PER_CELL;
        }
        let mut speed = std::mem::take(&mut self.speed);
        let water = &*self;
        let one = |axis: usize, momentum: &mut Vec<f32>| {
            momentum.fill(0.0);
            let mut weight = vec![0.0_f32; momentum.len()];
            let near = water.corners();
            for d in &water.drops {
                let (first, t) = water.place(d.position).face(axis);
                let spin = (d.spin[axis] * water.cell).to_array();
                let v = d.velocity[axis] - spin[0] * t[0] - spin[1] * t[1] - spin[2] * t[2];
                let w = weights(t);
                let (weight, momentum) = (&mut weight[first..=first + near[7]], &mut momentum[first..=first + near[7]]);
                for corner in 0..8 {
                    let mut v = v;
                    for (a, spin) in spin.iter().enumerate() {
                        if corner >> a & 1 == 1 {
                            v += spin;
                        }
                    }
                    weight[near[corner]] += w[corner];
                    momentum[near[corner]] += w[corner] * v;
                }
            }
            let fall = water.gravity[axis] * dt;
            for (m, w) in momentum.iter_mut().zip(&weight) {
                *m = if *w > 1e-6 { *m / w + fall } else { fall };
            }
        };
        let [x, y, z] = &mut speed;
        if threads() > 1 && self.drops.len() > FEW {
            std::thread::scope(|s| {
                s.spawn(|| one(0, x));
                s.spawn(|| one(1, y));
                one(2, z);
            });
        } else {
            one(0, x);
            one(1, y);
            one(2, z);
        }
        self.speed = speed;
    }

    /// Finds how much of each cell side is open, and which cells push on which body.
    fn block(&mut self, near: &[usize], bodies: &[RigidBody]) -> Vec<Coupling> {
        let s = self.strides;
        let n = self.size;
        for axis in 0..3 {
            for k in 0..=n[2] {
                for j in 0..=n[1] {
                    for i in 0..=n[0] {
                        let at = [i, j, k];
                        let inside = (0..3).all(|a| at[a] < n[a]);
                        let open = inside && at[axis] > 0;
                        self.open[axis][i + s[1] * j + s[2] * k] = f32::from(u8::from(open));
                    }
                }
            }
        }
        self.space.fill(1.0);
        let mut out = Vec::new();
        for &b in near {
            let body = &bodies[b];
            let p = body.position.as_vec3();
            let (low, high) = body.bounds();
            let low = self.cell_of(low.as_vec3() - self.cell);
            let high = self.cell_of(high.as_vec3() + self.cell);
            // Closed share of the low side of every cell nearby, one extra layer included.
            let m: [usize; 3] = std::array::from_fn(|a| high[a] - low[a] + 2);
            let mut closed = vec![[0.0_f32; 3]; m[0] * m[1] * m[2]];
            let local = |i: usize, j: usize, k: usize| i + m[0] * (j + m[1] * k);
            for k in 0..m[2] {
                for j in 0..m[1] {
                    for i in 0..m[0] {
                        let at = [low[0] + i, low[1] + j, low[2] + k];
                        let base = Vec3::new(at[0] as f32, at[1] as f32, at[2] as f32);
                        let gap = |p: Vec3| body.distance((self.min + p * self.cell).as_dvec3()).0 as f32 / self.cell;
                        let middle = gap(base + 0.5);
                        if middle > 1.0 {
                            continue;
                        }
                        let cell = at[0] + s[1] * at[1] + s[2] * at[2];
                        if (0..3).all(|a| at[a] < n[a]) {
                            let share = &mut self.space[cell];
                            *share = share.min((0.5 + middle).clamp(0.0, 1.0));
                        }
                        // Water seeps between a body and the wall it touches.
                        let wall: [bool; 3] = std::array::from_fn(|a| at[a] == 0 || at[a] + 1 == n[a]);
                        for axis in 0..3 {
                            if at[axis] == 0 || at[axis] >= n[axis] {
                                continue;
                            }
                            let mut c = base + 0.5;
                            c[axis] -= 0.5;
                            let mut shut = (0.5 - gap(c)).clamp(0.0, 1.0);
                            if (0..3).any(|a| a != axis && wall[a]) {
                                shut = shut.min(1.0 - GAP);
                            }
                            closed[local(i, j, k)][axis] = shut;
                            if shut > 0.0 {
                                let open = &mut self.open[axis][cell];
                                *open = open.min(1.0 - shut);
                            }
                        }
                    }
                }
            }
            let mut cells = Vec::new();
            let area = self.cell * self.cell;
            for k in 0..m[2] - 1 {
                for j in 0..m[1] - 1 {
                    for i in 0..m[0] - 1 {
                        let here = closed[local(i, j, k)];
                        let push = Vec3::new(
                            closed[local(i + 1, j, k)][0] - here[0],
                            closed[local(i, j + 1, k)][1] - here[1],
                            closed[local(i, j, k + 1)][2] - here[2],
                        ) * area;
                        if push != Vec3::ZERO {
                            let at = [low[0] + i, low[1] + j, low[2] + k];
                            let center = self.min + (Vec3::new(at[0] as f32, at[1] as f32, at[2] as f32) + 0.5) * self.cell;
                            let cell = at[0] + s[1] * at[1] + s[2] * at[2];
                            cells.push((cell as u32, push, (center - p).cross(push)));
                        }
                    }
                }
            }
            if !cells.is_empty() {
                out.push(Coupling { body: b, cells });
            }
        }
        out
    }

    /// Solves for pressure and applies it to the water and to the bodies in it.
    fn press(&mut self, dt: f32, mut touching: Vec<Coupling>, bodies: &[RigidBody], pushes: &mut [Push]) {
        let s = self.strides;
        let n = self.size;
        let mut number = vec![NONE; self.filled.len()];
        let mut cells: Vec<usize> = Vec::new();
        let mut cut = vec![false; self.filled.len()];
        for c in &touching {
            for &(cell, ..) in &c.cells {
                cut[cell as usize] = true;
            }
        }
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let c = i + s[1] * j + s[2] * k;
                    // Cells mostly inside a body are part of the water they touch, and a cell that
                    // lost its particles by chance under water is not a bubble.
                    let wet = self.filled[c] > 0.0 || {
                        let at = [i, j, k];
                        let (mut full, mut shut) = (0, 0);
                        for a in 0..3 {
                            for (face, inside, m) in
                                [(c, at[a] > 0, c.wrapping_sub(s[a])), (c + s[a], at[a] + 1 < n[a], c + s[a])]
                            {
                                if inside && self.filled[m] >= 0.5 {
                                    full += 1;
                                } else if self.open[a][face] < 0.5 {
                                    shut += 1;
                                }
                            }
                        }
                        full > 0 && (cut[c] && self.space[c] < 0.3 || full + shut >= 5)
                    };
                    let any_open = (0..3).any(|a| self.open[a][c] > 0.0 || self.open[a][c + s[a]] > 0.0);
                    if wet && any_open {
                        number[c] = cells.len() as u32;
                        cells.push(c);
                    }
                }
            }
        }
        let unknowns = cells.len();
        if unknowns == 0 {
            return;
        }
        // Distance from a wet cell's center to the surface in the dry cell next to it, in cells.
        self.crowd.fill(1.0);
        let share = |c: usize| (self.filled[c] / self.space[c].max(0.2)).min(1.0);
        let to_surface = |wet: usize, dry: usize| (share(wet) + share(dry) - 0.5).clamp(0.25, 1.0);

        let density = DENSITY as f32;
        let unit = self.cell * dt / density;
        let area = self.cell * self.cell;
        let mut rows = Vec::with_capacity(unknowns);
        let mut residual = vec![0.0_f32; unknowns];
        for (row, &c) in cells.iter().enumerate() {
            let mut links = [(NONE, 0.0_f32); 6];
            let (mut diagonal, mut outflow, mut surrounded) = (0.0, 0.0, true);
            for a in 0..3 {
                for (side, face, other) in [(0, c, c.wrapping_sub(s[a])), (1, c + s[a], c + s[a])] {
                    let open = self.open[a][face];
                    if open <= 0.0 {
                        continue;
                    }
                    outflow += self.speed[a][face] * open * area * if side == 0 { -1.0 } else { 1.0 };
                    if number[other] == NONE {
                        diagonal += open * unit / to_surface(c, other);
                        surrounded = false;
                    } else {
                        diagonal += open * unit;
                        links[2 * a + side] = (number[other], open * unit);
                    }
                }
            }
            // Particles slowly bunch up or thin out; a small extra flow evens them again.
            self.crowd[c] = self.crowding(c);
            let excess = self.crowd[c] - 1.0;
            let excess = if surrounded { excess } else { excess.max(0.0) };
            let spread = GAIN * (excess - excess.clamp(-SLACK, SLACK)).clamp(-0.5, 0.8) * self.space[c] * self.cell.powi(3) / dt;
            residual[row] = spread - outflow;
            rows.push(Row { cell: c, diagonal: diagonal.max(unit * 1e-3), links });
        }

        // Keep the parts of bodies that touch wet cells, with unknowns for indices.
        for t in &mut touching {
            t.cells.retain_mut(|(cell, ..)| {
                *cell = number[*cell as usize];
                *cell != NONE
            });
            let (v, w) = pushes[t.body].expect(&bodies[t.body], f64::from(dt));
            let (v, w) = (v.as_vec3(), w.as_vec3());
            for &(row, push, turn) in &t.cells {
                // A body moving into a cell pushes water out of it. `push` points into the body.
                residual[row as usize] -= push.dot(v) + turn.dot(w);
            }
        }
        let apply = |x: &[f32], out: &mut [f32]| {
            for (o, r) in out.iter_mut().zip(&rows) {
                let mut sum = 0.0;
                for (other, k) in r.links {
                    if other != NONE {
                        sum += k * x[other as usize];
                    }
                }
                *o = sum;
            }
            for ((o, r), x) in out.iter_mut().zip(&rows).zip(x) {
                *o = r.diagonal * x - *o;
            }
            for t in &touching {
                let (force, twist) = total(&t.cells, x);
                let (v, w) = bodies[t.body].response(force, twist);
                let (v, w) = (v.as_vec3() * dt, w.as_vec3() * dt);
                for &(row, push, turn) in &t.cells {
                    out[row as usize] += push.dot(v) + turn.dot(w);
                }
            }
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>();

        // Conjugate gradients, starting from the last pressure.
        let mut x: Vec<f32> = cells.iter().map(|&c| self.pressure[c]).collect();
        let size = dot(&residual, &residual);
        let mut product = vec![0.0; unknowns];
        apply(&x, &mut product);
        for (r, p) in residual.iter_mut().zip(&product) {
            *r -= p;
        }
        let mut z: Vec<f32> = residual.iter().zip(&rows).map(|(r, row)| r / row.diagonal).collect();
        let mut direction = z.clone();
        let mut rz = dot(&residual, &z);
        // A thousandth of the flow, but never finer than a tenth of a percent of a cell per step.
        let fine = (1e-4 * self.cell.powi(3) / dt).powi(2) as f64 * unknowns as f64;
        let goal = (size * 1e-6).max(fine);
        self.rounds = 0;
        while self.rounds < 250 && dot(&residual, &residual) > goal {
            apply(&direction, &mut product);
            let along = dot(&direction, &product);
            if along <= 0.0 {
                break;
            }
            let step = (rz / along) as f32;
            for i in 0..unknowns {
                x[i] += step * direction[i];
                residual[i] -= step * product[i];
                z[i] = residual[i] / rows[i].diagonal;
            }
            let next = dot(&residual, &z);
            let keep = (next / rz) as f32;
            rz = next;
            for (d, z) in direction.iter_mut().zip(&z) {
                *d = z + *d * keep;
            }
            self.rounds += 1;
        }

        self.pressure.fill(0.0);
        for (r, x) in rows.iter().zip(&x) {
            self.pressure[r.cell] = *x;
        }
        for t in &touching {
            let (force, twist) = total(&t.cells, &x);
            pushes[t.body].force += force;
            pushes[t.body].twist += twist;
        }
        // Water speeds up from high to low pressure. Sides without water are marked for `extend`.
        let push = dt / (density * self.cell);
        for a in 0..3 {
            for c in 0..number.len() {
                if self.open[a][c] <= 0.0 {
                    continue;
                }
                let below = c - s[a];
                let (here, there) = (number[c] != NONE, number[below] != NONE);
                if !here && !there {
                    self.speed[a][c] = f32::NAN;
                    continue;
                }
                let gap = match (here, there) {
                    (true, true) => 1.0,
                    (true, false) => to_surface(c, below),
                    _ => to_surface(below, c),
                };
                self.speed[a][c] -= push / gap * (self.pressure[c] - self.pressure[below]);
            }
        }
        // Closed sides move with whatever closes them.
        let moving: Vec<(&RigidBody, DVec3, DVec3)> = touching
            .iter()
            .map(|t| {
                let (body, push) = (&bodies[t.body], &pushes[t.body]);
                let (v, w) = push.expect(body, f64::from(dt));
                let (dv, dw) = body.response(push.force * f64::from(dt), push.twist * f64::from(dt));
                (body, v + dv, w + dw)
            })
            .collect();
        for a in 0..3 {
            for k in 0..=n[2] {
                for j in 0..=n[1] {
                    for i in 0..=n[0] {
                        let c = i + s[1] * j + s[2] * k;
                        if self.open[a][c] > 0.0 {
                            continue;
                        }
                        self.speed[a][c] = 0.0;
                        if [i, j, k][a] == 0 || [i, j, k][a] == n[a] || moving.is_empty() {
                            continue;
                        }
                        let mut at = Vec3::new(i as f32, j as f32, k as f32) + 0.5;
                        at[a] -= 0.5;
                        let p = (self.min + at * self.cell).as_dvec3();
                        if let Some(b) = moving.iter().find(|m| m.0.distance(p).0 < 0.0) {
                            self.speed[a][c] = (b.1 + b.2.cross(p - b.0.position))[a] as f32;
                        }
                    }
                }
            }
        }
    }

    /// How full the space around a cell is, smoothed with its neighbors; 1 is right.
    fn crowding(&self, c: usize) -> f32 {
        let s = self.strides;
        let (mut sum, mut weight) = (2.0 * self.filled[c], 2.0 * self.space[c].max(0.1));
        for a in 0..3 {
            for (face, other) in [(c, c.wrapping_sub(s[a])), (c + s[a], c + s[a])] {
                if self.open[a][face] > 0.5 {
                    sum += self.filled[other];
                    weight += self.space[other];
                }
            }
        }
        sum / weight
    }

    /// Carries velocity a few cells into the air, so particles near the surface can read it.
    fn extend(&mut self) {
        let s = self.strides;
        let n = self.size;
        for a in 0..3 {
            let speed = &mut self.speed[a];
            let mut unknown: Vec<usize> = (0..speed.len()).filter(|&c| speed[c].is_nan()).collect();
            for _ in 0..3 {
                let mut found = Vec::new();
                unknown.retain(|&c| {
                    let at = [c % s[1], c / s[1] % (n[1] + 1), c / s[2]];
                    let (mut sum, mut count) = (0.0, 0.0);
                    for b in 0..3 {
                        if at[b] > 0 && !speed[c - s[b]].is_nan() {
                            sum += speed[c - s[b]];
                            count += 1.0;
                        }
                        if at[b] < n[b] && !speed[c + s[b]].is_nan() {
                            sum += speed[c + s[b]];
                            count += 1.0;
                        }
                    }
                    if count > 0.0 {
                        found.push((c, sum / count));
                    }
                    count == 0.0
                });
                for (c, v) in found {
                    speed[c] = v;
                }
            }
            for c in unknown {
                speed[c] = 0.0;
            }
        }
    }

    /// Water velocity at a point.
    #[inline]
    fn speed_at(&self, p: Vec3, near: &[usize; 8]) -> Vec3 {
        let place = self.place(p);
        Vec3::from_array(std::array::from_fn(|axis| {
            let (first, t) = place.face(axis);
            let v = &self.speed[axis][first..=first + near[7]];
            weights(t).iter().zip(near).map(|(w, i)| w * v[*i]).sum()
        }))
    }

    /// Water velocity at a point and its gradient.
    #[inline]
    fn flow_at(&self, p: Vec3, near: &[usize; 8]) -> (Vec3, [Vec3; 3]) {
        let place = self.place(p);
        let mut velocity = Vec3::ZERO;
        let mut spin = [Vec3::ZERO; 3];
        for axis in 0..3 {
            let (first, [x, y, z]) = place.face(axis);
            let v = &self.speed[axis][first..=first + near[7]];
            let v: [f32; 8] = std::array::from_fn(|c| v[near[c]]);
            let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
            // Blend along x, then y, then z, keeping the differences.
            let along: [f32; 4] = std::array::from_fn(|c| mix(v[2 * c], v[2 * c + 1], x));
            let step: [f32; 4] = std::array::from_fn(|c| v[2 * c + 1] - v[2 * c]);
            let (low, high) = (mix(along[0], along[1], y), mix(along[2], along[3], y));
            velocity[axis] = mix(low, high, z);
            spin[axis] = Vec3::new(
                mix(mix(step[0], step[1], y), mix(step[2], step[3], y), z),
                mix(along[1] - along[0], along[3] - along[2], z),
                high - low,
            ) / self.cell;
        }
        (velocity, spin)
    }

    /// Grid to particles, then moves them.
    fn travel(&mut self, dt: f32, near: &[usize], bodies: &[RigidBody]) {
        let mut drops = std::mem::take(&mut self.drops);
        let water = &*self;
        let solids: Vec<(&RigidBody, Vec3, Vec3)> = near
            .iter()
            .map(|&b| {
                let (low, high) = bodies[b].bounds();
                (&bodies[b], low.as_vec3() - self.cell, high.as_vec3() + self.cell)
            })
            .collect();
        let n = if drops.len() > FEW { threads() } else { 1 };
        if n > 1 {
            let size = drops.len().div_ceil(n);
            std::thread::scope(|s| {
                for part in drops.chunks_mut(size) {
                    s.spawn(|| water.carry(part, dt, &solids));
                }
            });
        } else {
            water.carry(&mut drops, dt, &solids);
        }
        self.drops = drops;
    }

    fn carry(&self, drops: &mut [Drop], dt: f32, solids: &[(&RigidBody, Vec3, Vec3)]) {
        let (low, high) = self.bounds();
        let skin = 0.05 * self.cell;
        let (low, high) = (low + skin, high - skin);
        let near = self.corners();
        for d in drops {
            let c = self.cell_index(d.position);
            let crowd = self.crowd[c];
            let spraying = crowd < 0.35 && d.velocity.length_squared() > 2.0;
            d.foam = (d.foam + if spraying { 2.2 * dt } else { -0.9 * dt }).clamp(0.0, 1.0);
            if crowd < 0.13 && self.filled[c] <= 1.0 / PER_CELL {
                // A lone drop flies freely.
                d.velocity += self.gravity * dt;
                d.spin = [Vec3::ZERO; 3];
                d.position += d.velocity * dt;
            } else {
                (d.velocity, d.spin) = self.flow_at(d.position, &near);
                let middle = (d.position + d.velocity * (dt * 0.5)).clamp(low, high);
                d.position += self.speed_at(middle, &near) * dt;
            }
            let inside = d.position.clamp(low, high);
            if inside != d.position {
                d.velocity = Vec3::select(inside.cmpeq(d.position), d.velocity, Vec3::ZERO);
                d.position = inside;
            }
            for (b, from, to) in solids {
                if d.position.cmplt(*from).any() || d.position.cmpgt(*to).any() {
                    continue;
                }
                let p = d.position.as_dvec3();
                let (gap, normal) = b.distance(p);
                if gap < f64::from(skin) {
                    d.position += (normal * (f64::from(skin) - gap)).as_vec3();
                    let into = (d.velocity.as_dvec3() - b.velocity_at(p)).dot(normal);
                    if into < 0.0 {
                        d.velocity -= (normal * into).as_vec3();
                    }
                    d.position = d.position.clamp(low, high);
                }
            }
        }
    }
}

/// Position of a point among cell centers (0) and faces (1), per axis.
#[derive(Clone, Copy, Default)]
struct Place {
    index: [[usize; 3]; 2],
    t: [[f32; 3]; 2],
}

impl Place {
    /// First of the eight faces around the point that look along `axis`, and the place between.
    #[inline]
    fn face(&self, axis: usize) -> (usize, [f32; 3]) {
        let mut t = self.t[0];
        t[axis] = self.t[1][axis];
        let own = self.index[1][axis] + self.index[0].iter().sum::<usize>() - self.index[0][axis];
        (own, t)
    }
}

/// Share of each of eight corners; bit 0 is x, bit 1 is y, bit 2 is z.
#[inline]
fn weights([x, y, z]: [f32; 3]) -> [f32; 8] {
    let (a, b, c, d) = ((1.0 - y) * (1.0 - z), y * (1.0 - z), (1.0 - y) * z, y * z);
    let w = 1.0 - x;
    [w * a, x * a, w * b, x * b, w * c, x * c, w * d, x * d]
}

/// Below this many particles, one thread is quicker.
const FEW: usize = 4000;

/// How many threads to share work between. Browsers get one.
pub fn threads() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| {
        if cfg!(target_arch = "wasm32") {
            return 1;
        }
        std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
    })
}

/// Force and twist on a body for a pressure in each cell.
fn total(cells: &[(u32, Vec3, Vec3)], x: &[f32]) -> (DVec3, DVec3) {
    cells.iter().fold((DVec3::ZERO, DVec3::ZERO), |(f, t), &(row, push, turn)| {
        let p = f64::from(x[row as usize]);
        (f + push.as_dvec3() * p, t + turn.as_dvec3() * p)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MILD_STEEL;
    use crate::PhysicsWorld;

    const DT: f32 = 1.0 / 60.0;

    /// Tank 1.2 by 1 m with water half a meter deep, and a block dropped into it.
    fn pool(density: f64) -> PhysicsWorld {
        let mut world = PhysicsWorld::default();
        let mut water = Water::tank(Vec3::ZERO, Vec3::new(1.2, 1.0, 1.0), 0.05);
        water.fill(Vec3::ZERO, Vec3::new(1.2, 0.5, 1.0));
        let shape = Shape::Cuboid { half: BLOCK };
        let at = DVec3::new(0.6, 0.65, 0.5);
        world.add_body(RigidBody::new(shape, MILD_STEEL, at, DQuat::IDENTITY).with_density(density));
        for wall in water.walls(0.1, MILD_STEEL) {
            world.add_body(wall);
        }
        world.add_water(water);
        world
    }

    const BLOCK: DVec3 = DVec3::new(0.2, 0.12, 0.16);

    #[test]
    fn still_water_stays_still_and_presses_by_depth() {
        let mut w = Water::tank(Vec3::ZERO, Vec3::new(1.0, 1.0, 0.5), 0.05);
        w.fill(Vec3::ZERO, Vec3::new(1.0, 0.6, 0.5));
        assert!((w.volume() - 0.3).abs() < 1e-4);
        for _ in 0..240 {
            w.step(DT);
        }
        for depth in [0.1, 0.3, 0.55] {
            // Pressure belongs to cell centers.
            let y = ((0.6 - depth) / 0.05_f32).floor() * 0.05 + 0.025;
            let want = DENSITY as f32 * 9.81 * (0.6 - y);
            let p = w.pressure(Vec3::new(0.52, y, 0.27));
            assert!((p / want - 1.0).abs() < 0.01, "{depth}: {p} vs {want}");
        }
        assert!(w.drops.iter().all(|d| d.velocity.length() < 0.02));
        assert!((w.height(0.5, 0.25) - 0.6).abs() < 0.01);
    }

    /// Martin & Moyce (1952): a column of width a and height 2a is let go; its front passes these
    /// distances (in a) at these times (in the root of a / 2g).
    #[test]
    fn a_breaking_dam_runs_as_fast_as_in_the_laboratory() {
        let a = 0.4;
        let mut w = Water::tank(Vec3::ZERO, Vec3::new(2.0, 1.2, 0.2), 0.04);
        w.fill(Vec3::ZERO, Vec3::new(a, 2.0 * a, 0.2));
        let count = w.drops.len();
        let mut time = 0.0;
        for (distance, measured) in [(2.11, 1.83), (3.0, 2.51), (3.89, 3.11)] {
            while time < 3.0 {
                let ahead = w.drops.iter().filter(|d| d.position.x > distance * a).count();
                if ahead > count / 500 {
                    break;
                }
                w.step(0.005);
                time += 0.005;
            }
            let passed = time * (2.0 * 9.81 / a).sqrt();
            assert!((passed / measured - 1.0).abs() < 0.13, "{distance}: {passed} vs {measured}");
        }
    }

    /// Waves in a tank swing at w^2 = g k tanh(k depth), with half a wave in the tank.
    #[test]
    fn water_sloshes_at_the_right_pace() {
        for (length, depth) in [(1.0_f32, 0.3_f32), (1.0, 0.6)] {
            let mut w = Water::tank(Vec3::ZERO, Vec3::new(length, 1.0, 0.2), 0.04);
            w.fill(Vec3::ZERO, Vec3::new(length, depth, 0.2));
            // Start with a gentle push along the slope of the wave.
            let k = std::f32::consts::PI / length;
            for d in &mut w.drops {
                let p = d.position * k;
                let speed = 0.4 / (k * depth).cosh();
                d.velocity = Vec3::new(p.x.sin() * p.y.cosh(), -p.x.cos() * p.y.sinh(), 0.0) * speed;
            }
            let center = |w: &Water| w.drops.iter().map(|d| d.position.x).sum::<f32>() / w.drops.len() as f32;
            let start = center(&w);
            let (mut crossings, mut before) = (Vec::new(), 0.0);
            for i in 0..400 {
                w.step(0.01);
                let now = center(&w) - start;
                if i > 5 && now * before < 0.0 {
                    crossings.push(i as f32 * 0.01);
                }
                before = now;
            }
            let last = crossings.len() - 1;
            let found = std::f32::consts::PI * last as f32 / (crossings[last] - crossings[0]);
            let want = (9.81 * k * (k * depth).tanh()).sqrt();
            assert!((found / want - 1.0).abs() < 0.05, "{found} vs {want}");
        }
    }

    #[test]
    fn blocks_float_as_deep_as_their_density_says() {
        for density in [300.0, 800.0] {
            let mut world = pool(density);
            let mut height = 0.0;
            for i in 0..720 {
                world.step(1.0 / 60.0);
                if i >= 600 {
                    height += world.rigid.bodies[0].position.y / 120.0;
                }
            }
            let under = density / DENSITY;
            // The block also lifts the water around it.
            let level = 0.5 + 8.0 * BLOCK.element_product() * under / 1.2;
            let want = level + BLOCK.y - 2.0 * BLOCK.y * under;
            assert!((height - want).abs() < 0.015, "{density}: {height} vs {want}");
        }
    }

    #[test]
    fn heavy_blocks_sink_and_are_lifted_by_the_water_they_displace() {
        let mut world = pool(2000.0);
        let mut air = 0.0;
        for i in 0..240 {
            world.step(1.0 / 60.0);
            if i == 11 {
                air = -world.rigid.bodies[0].velocity.y;
            }
        }
        // Slower than a fall through air, which reaches 2 m/s by then.
        assert!(air > 0.1 && air < 1.5, "{air}");
        let block = &world.rigid.bodies[0];
        assert!((block.position.y - BLOCK.y).abs() < 0.01, "{}", block.position);
        let lift = world.push_on(0).y / (DENSITY * 9.81 * block.volume());
        // Under a body on the bottom, pressure is only known to half a cell.
        assert!((lift - 0.9).abs() < 0.12, "{lift}");
    }

    #[test]
    fn a_flood_carries_things_away_and_keeps_its_volume() {
        let mut world = PhysicsWorld::default();
        let mut water = Water::tank(Vec3::ZERO, Vec3::new(2.4, 1.0, 0.6), 0.05);
        water.fill(Vec3::ZERO, Vec3::new(0.6, 0.8, 0.6));
        let full = water.volume();
        for wall in water.walls(0.1, MILD_STEEL) {
            world.add_body(wall);
        }
        world.add_water(water);
        let shape = Shape::Cuboid { half: DVec3::splat(0.1) };
        let crate_ = world.add_body(RigidBody::new(shape, MILD_STEEL, DVec3::new(1.1, 0.1, 0.3), DQuat::IDENTITY).with_density(400.0));
        let mut farthest: f64 = 0.0;
        for _ in 0..480 {
            world.step(1.0 / 60.0);
            let b = &world.rigid.bodies[crate_];
            farthest = farthest.max(b.position.x);
            assert!(b.position.is_finite() && b.position.x < 2.32 && b.position.y > 0.05 && b.velocity.length() < 5.0);
        }
        assert!(farthest > 1.8, "{farthest}");
        let water = &world.waters[0];
        assert_eq!(water.volume(), full);
        // Spread evenly the water is 0.2 m deep.
        let deep = water.drops.iter().filter(|d| d.position.y > 0.32).count();
        assert!(deep < water.drops.len() / 50, "{deep}");
    }

    #[test]
    fn pouring_adds_what_comes_out_of_the_pipe() {
        let mut w = Water::tank(Vec3::ZERO, Vec3::splat(1.0), 0.05);
        for _ in 0..120 {
            w.pour(Vec3::new(0.2, 0.9, 0.5), Vec3::X * 2.0, 0.05, DT);
            w.step(DT);
        }
        let want = std::f32::consts::PI * 0.05 * 0.05 * 2.0 * 2.0;
        assert!((w.volume() / want - 1.0).abs() < 0.01, "{} vs {want}", w.volume());
        // The jet falls on the far side: x = v sqrt(2h/g).
        assert!(w.drops.iter().any(|d| d.position.x > 0.8));
    }
}
