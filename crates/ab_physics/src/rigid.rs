//! Rigid bodies: convex shapes that collide, stack, slide, roll and bounce.
//!
//! Contacts are found with the separating-axis test and solved with soft, warm-started impulses
//! over small substeps, following Erin Catto's "Solver2D" (soft step). Everything is `f64`.

use crate::air::Skin;
use ab_math::{Gravity, DMat3, DQuat, DVec3};

use crate::material::Metal;

/// Contacts are prepared this far ahead of touching.
const MARGIN: f64 = 0.01;
/// Slower impacts do not bounce, m/s.
const BOUNCE_SPEED: f64 = 0.5;

/// Solid convex polyhedron.
#[derive(Clone, Debug)]
pub struct ConvexHull {
    pub points: Vec<DVec3>,
    /// Corner indices of each face, counterclockwise from outside.
    pub faces: Vec<Vec<usize>>,
    normals: Vec<DVec3>,
    /// One direction for each set of parallel edges.
    edges: Vec<DVec3>,
}

impl ConvexHull {
    /// Hull of a small point cloud (up to about 40 points). Points inside it are dropped.
    /// `None` if the points are flat or fewer than four.
    pub fn new(points: &[DVec3]) -> Option<Self> {
        let size = points.iter().map(|p| p.abs().max_element()).fold(0.0, f64::max);
        let eps = size * 1e-7;
        let mut planes: Vec<(DVec3, f64)> = Vec::new();
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                for k in j + 1..points.len() {
                    let cross = (points[j] - points[i]).cross(points[k] - points[i]);
                    if cross.length() < size * size * 1e-9 {
                        continue;
                    }
                    let n = cross.normalize();
                    for n in [n, -n] {
                        let d = n.dot(points[i]);
                        let outside = points.iter().any(|p| n.dot(*p) > d + eps);
                        let known = planes.iter().any(|(m, e)| m.dot(n) > 1.0 - 1e-9 && (e - d).abs() < eps * 4.0);
                        if !outside && !known {
                            planes.push((n, d));
                        }
                    }
                }
            }
        }
        if planes.len() < 4 {
            return None;
        }
        let mut hull = Self { points: Vec::new(), faces: Vec::new(), normals: Vec::new(), edges: Vec::new() };
        for (n, d) in planes {
            let on: Vec<DVec3> = points.iter().copied().filter(|p| (n.dot(*p) - d).abs() < eps * 4.0).collect();
            let center = on.iter().sum::<DVec3>() / on.len() as f64;
            let u = n.any_orthonormal_vector();
            let v = n.cross(u);
            let mut around: Vec<(f64, DVec3)> = on
                .iter()
                .map(|p| ((*p - center).dot(v).atan2((*p - center).dot(u)), *p))
                .collect();
            around.sort_by(|a, b| a.0.total_cmp(&b.0));
            around.dedup_by(|a, b| a.1.distance(b.1) < eps * 4.0);
            // Drop points in the middle of an edge.
            let count = around.len();
            let corners: Vec<DVec3> = (0..count)
                .filter(|&i| {
                    let (a, p, b) = (around[(i + count - 1) % count].1, around[i].1, around[(i + 1) % count].1);
                    (p - a).normalize_or_zero().cross((b - p).normalize_or_zero()).length() > 1e-6
                })
                .map(|i| around[i].1)
                .collect();
            let face: Vec<usize> = corners.into_iter().map(|p| hull.corner(p, eps * 4.0)).collect();
            for i in 0..face.len() {
                let e = (hull.points[face[(i + 1) % face.len()]] - hull.points[face[i]]).normalize();
                if !hull.edges.iter().any(|f| f.dot(e).abs() > 1.0 - 1e-9) {
                    hull.edges.push(e);
                }
            }
            hull.faces.push(face);
            hull.normals.push(n);
        }
        Some(hull)
    }

    fn corner(&mut self, p: DVec3, eps: f64) -> usize {
        self.points.iter().position(|q| q.distance(p) < eps).unwrap_or_else(|| {
            self.points.push(p);
            self.points.len() - 1
        })
    }

    fn cuboid(half: DVec3) -> Self {
        let at = |i: usize| {
            let sign = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
            half * DVec3::new(sign(0), sign(1), sign(2))
        };
        Self {
            points: (0..8).map(at).collect(),
            faces: vec![
                vec![1, 3, 7, 5],
                vec![0, 4, 6, 2],
                vec![2, 6, 7, 3],
                vec![0, 1, 5, 4],
                vec![4, 5, 7, 6],
                vec![0, 2, 3, 1],
            ],
            normals: vec![DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y, DVec3::Z, -DVec3::Z],
            edges: vec![DVec3::X, DVec3::Y, DVec3::Z],
        }
    }

    /// Prism with a regular polygon base, standing along `+Y`: a cylinder with flat sides.
    pub fn cylinder(radius: f64, half_height: f64, sides: usize) -> Option<Self> {
        let points: Vec<DVec3> = (0..sides * 2)
            .map(|i| {
                let a = (i / 2) as f64 / sides as f64 * std::f64::consts::TAU;
                let y = if i % 2 == 0 { half_height } else { -half_height };
                DVec3::new(a.cos() * radius, y, a.sin() * radius)
            })
            .collect();
        Self::new(&points)
    }

    /// Volume, center of mass and inertia tensor about it for unit density.
    fn mass_properties(&self) -> (f64, DVec3, DMat3) {
        let (mut volume, mut moment) = (0.0, DVec3::ZERO);
        let mut second = DMat3::ZERO;
        let outer = |a: DVec3, b: DVec3| DMat3::from_cols(a * b.x, a * b.y, a * b.z);
        for face in &self.faces {
            for i in 1..face.len() - 1 {
                let [a, b, c] = [face[0], face[i], face[i + 1]].map(|k| self.points[k]);
                let v = a.dot(b.cross(c)) / 6.0;
                volume += v;
                moment += (a + b + c) * (v / 4.0);
                let s = a + b + c;
                second += (outer(a, a) + outer(b, b) + outer(c, c) + outer(s, s)) * (v / 20.0);
            }
        }
        let center = moment / volume;
        let second = second - outer(center, center) * volume;
        let trace = second.x_axis.x + second.y_axis.y + second.z_axis.z;
        (volume, center, DMat3::IDENTITY * trace - second)
    }

    /// Moves every point; used to put the center of mass at the origin.
    fn shift(&mut self, by: DVec3) {
        for p in &mut self.points {
            *p += by;
        }
    }
}

#[derive(Clone, Debug)]
pub enum Shape {
    Sphere { radius: f64 },
    Cuboid { half: DVec3 },
    /// Cylinder with round ends along `+Y`; `half_length` leaves out the ends.
    Capsule { half_length: f64, radius: f64 },
    Hull(ConvexHull),
}

/// Collision form of every shape: a hull, segment or point, inflated by a radius.
#[derive(Clone, Debug)]
struct Core {
    hull: ConvexHull,
    radius: f64,
}

#[derive(Clone, Debug)]
pub struct RigidBody {
    pub shape: Shape,
    pub metal: Metal,
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub spin: DVec3,
    /// kg; infinite for fixed and driven bodies.
    pub mass: f64,
    inv_mass: f64,
    inv_inertia: DMat3,
    core: Core,
    /// Farthest point from the center.
    reach: f64,
    /// Volume of the outer shape, m^3.
    volume: f64,
    /// Points spread evenly through the shape, in body axes; used for floating.
    samples: Vec<DVec3>,
    /// Its surface as the air sees it.
    skin: Skin,
    resting: f64,
    asleep: bool,
}

impl RigidBody {
    /// Solid body of the given metal. For a hull, `position` is where its own origin goes.
    pub fn new(mut shape: Shape, metal: Metal, position: DVec3, rotation: DQuat) -> Self {
        let empty = |points: Vec<DVec3>| ConvexHull { points, faces: Vec::new(), normals: Vec::new(), edges: Vec::new() };
        let diagonal = |d: DVec3| DMat3::from_diagonal(d);
        let mut offset = DVec3::ZERO;
        let (core, volume, inertia) = match &mut shape {
            Shape::Sphere { radius } => {
                let v = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
                let i = 0.4 * v * *radius * *radius;
                (Core { hull: empty(vec![DVec3::ZERO]), radius: *radius }, v, diagonal(DVec3::splat(i)))
            }
            Shape::Cuboid { half } => {
                let v = 8.0 * half.x * half.y * half.z;
                let s = *half * *half;
                let i = DVec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (v / 3.0);
                (Core { hull: ConvexHull::cuboid(*half), radius: 0.0 }, v, diagonal(i))
            }
            Shape::Capsule { half_length, radius } => {
                let (l, r) = (*half_length, *radius);
                let tube = std::f64::consts::PI * r * r * 2.0 * l;
                let ends = 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
                let axial = tube * r * r * 0.5 + ends * 0.4 * r * r;
                let across = tube * (r * r / 4.0 + l * l / 3.0)
                    + ends * (0.4 * r * r + l * l + 0.75 * l * r);
                let hull = empty(vec![-DVec3::Y * l, DVec3::Y * l]);
                (Core { hull, radius: r }, tube + ends, diagonal(DVec3::new(across, axial, across)))
            }
            Shape::Hull(hull) => {
                let (v, center, inertia) = hull.mass_properties();
                hull.shift(-center);
                offset = center;
                (Core { hull: hull.clone(), radius: 0.0 }, v, inertia)
            }
        };
        let mass = volume * metal.density;
        let samples = spread(&core);
        Self {
            reach: core.hull.points.iter().map(|p| p.length()).fold(0.0, f64::max) + core.radius,
            volume,
            samples,
            skin: Skin::new(&shape),
            shape,
            metal,
            position: position + rotation * offset,
            rotation: rotation.normalize(),
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
            mass,
            inv_mass: 1.0 / mass,
            inv_inertia: (inertia * metal.density).inverse(),
            core,
            resting: 0.0,
            asleep: false,
        }
    }

    /// Changes the average density, kg/m^3: for wood, ice, or hollow things such as barrels and
    /// hulls. Friction and bounce stay those of the metal.
    pub fn with_density(mut self, density: f64) -> Self {
        let change = density * self.volume / self.mass;
        self.mass *= change;
        self.inv_mass /= change;
        self.inv_inertia = self.inv_inertia * (1.0 / change);
        self
    }

    /// Sets how hard the body is to turn about its own axes, kg m^2, when its shape alone does not
    /// tell, as with wings.
    pub fn with_inertia(mut self, inertia: DVec3) -> Self {
        self.inv_inertia = DMat3::from_diagonal(1.0 / inertia);
        self
    }

    /// Mass that pulls others, kg; fixed bodies pull as if they were free.
    fn pulling(&self) -> f64 {
        if self.is_fixed() { self.volume * self.metal.density } else { self.mass }
    }

    /// Volume of the outer shape, m^3.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Smallest upright box around the body.
    pub fn bounds(&self) -> (DVec3, DVec3) {
        let r = DVec3::splat(self.core.radius);
        self.core.hull.points.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(low, high), p| {
            let p = self.position + self.rotation * *p;
            (low.min(p - r), high.max(p + r))
        })
    }

    pub(crate) fn skin(&self) -> &Skin {
        &self.skin
    }

    pub(crate) fn samples(&self) -> &[DVec3] {
        &self.samples
    }

    /// Change of velocity and spin caused by an impulse and a twist about the center.
    pub(crate) fn response(&self, impulse: DVec3, twist: DVec3) -> (DVec3, DVec3) {
        (impulse * self.inv_mass, self.turn(twist))
    }

    /// Makes the body immovable. Give it a velocity to drive it, like a press.
    pub fn fixed(mut self) -> Self {
        self.mass = f64::INFINITY;
        self.inv_mass = 0.0;
        self.inv_inertia = DMat3::ZERO;
        self
    }

    pub fn is_fixed(&self) -> bool {
        self.inv_mass == 0.0
    }

    pub fn is_asleep(&self) -> bool {
        self.asleep
    }

    /// Bodies at rest fall asleep; this makes one move again.
    pub fn wake(&mut self) {
        self.asleep = false;
        self.resting = 0.0;
    }

    /// Greatest distance from the center of mass to any point on the surface, m.
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// Changes motion by an impulse in N s at a world-space point.
    pub fn push(&mut self, impulse: DVec3, at: DVec3) {
        self.wake();
        self.kick(impulse, at - self.position);
    }

    fn kick(&mut self, impulse: DVec3, arm: DVec3) {
        self.velocity += impulse * self.inv_mass;
        self.spin += self.turn(arm.cross(impulse));
    }

    fn turn(&self, torque: DVec3) -> DVec3 {
        self.rotation * (self.inv_inertia * (self.rotation.inverse() * torque))
    }

    pub fn velocity_at(&self, point: DVec3) -> DVec3 {
        self.velocity + self.spin.cross(point - self.position)
    }

    /// Kinetic energy, J.
    pub fn energy(&self) -> f64 {
        if self.is_fixed() {
            return 0.0;
        }
        let w = self.rotation.inverse() * self.spin;
        0.5 * self.mass * self.velocity.length_squared() + 0.5 * w.dot(self.inv_inertia.inverse() * w)
    }

    /// Distance from a world-space point to the surface (negative inside) and the outward normal.
    pub fn distance(&self, point: DVec3) -> (f64, DVec3) {
        let local = self.rotation.inverse() * (point - self.position);
        let (d, n) = distance_to_core(&self.core.hull, local);
        (d - self.core.radius, self.rotation * n)
    }

    /// Least and greatest place of the body along a unit vector, m.
    pub fn span(&self, way: DVec3) -> (f64, f64) {
        let local = self.rotation.inverse() * way;
        let middle = self.position.dot(way);
        let (low, high) = self.core.hull.points.iter().map(|p| p.dot(local)).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        (middle + low - self.core.radius, middle + high + self.core.radius)
    }

    fn placed(&self) -> Placed {
        let at = |p: &DVec3| self.position + self.rotation * *p;
        Placed {
            points: self.core.hull.points.iter().map(at).collect(),
            normals: self.core.hull.normals.iter().map(|n| self.rotation * *n).collect(),
            edges: self.core.hull.edges.iter().map(|n| self.rotation * *n).collect(),
            center: self.position,
        }
    }
}

/// Even grid of points inside a shape, at least one.
fn spread(core: &Core) -> Vec<DVec3> {
    const ACROSS: i32 = 6;
    let r = DVec3::splat(core.radius);
    let (low, high) = core
        .hull
        .points
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), p| (l.min(*p - r), h.max(*p + r)));
    let step = (high - low) / f64::from(ACROSS);
    let mut out = Vec::new();
    for i in 0..ACROSS * ACROSS * ACROSS {
        let at = DVec3::new(f64::from(i % ACROSS), f64::from(i / ACROSS % ACROSS), f64::from(i / (ACROSS * ACROSS)));
        let p = low + (at + 0.5) * step;
        if distance_to_core(&core.hull, p).0 < core.radius {
            out.push(p);
        }
    }
    if out.is_empty() {
        out.push(DVec3::ZERO);
    }
    out
}

struct Placed {
    points: Vec<DVec3>,
    normals: Vec<DVec3>,
    edges: Vec<DVec3>,
    center: DVec3,
}

impl Placed {
    /// Farthest extent along a direction.
    fn support(&self, n: DVec3) -> f64 {
        self.points.iter().map(|p| p.dot(n)).fold(f64::MIN, f64::max)
    }
}

fn closest_on_segment(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.length_squared().max(1e-18)).clamp(0.0, 1.0)
}

fn closest_segments(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (e1, e2) = (d1.length_squared().max(1e-18), d2.length_squared().max(1e-18));
    let (f, c, k) = (d2.dot(r), d1.dot(r), d1.dot(d2));
    let denom = e1 * e2 - k * k;
    let s = if denom > 1e-9 * e1 * e2 { ((k * f - c * e2) / denom).clamp(0.0, 1.0) } else { 0.5 };
    let t = ((k * s + f) / e2).clamp(0.0, 1.0);
    let s = ((k * t - c) / e1).clamp(0.0, 1.0);
    (p1 + d1 * s, p2 + d2 * t)
}

/// Signed distance and outward normal from a hull, segment or point, in its own space.
fn distance_to_core(hull: &ConvexHull, p: DVec3) -> (f64, DVec3) {
    let away = |q: DVec3| {
        let d = p - q;
        let l = d.length();
        (l, if l > 1e-12 { d / l } else { DVec3::Y })
    };
    match hull.points.len() {
        1 => return away(hull.points[0]),
        2 => return away(closest_on_segment(p, hull.points[0], hull.points[1])),
        _ => {}
    }
    let (mut deepest, mut normal) = (f64::MIN, DVec3::Y);
    for (face, n) in hull.faces.iter().zip(&hull.normals) {
        let d = n.dot(p - hull.points[face[0]]);
        if d > deepest {
            (deepest, normal) = (d, *n);
        }
    }
    if deepest <= 0.0 {
        return (deepest, normal);
    }
    let mut best = (f64::MAX, DVec3::Y);
    for (face, n) in hull.faces.iter().zip(&hull.normals) {
        let d = n.dot(p - hull.points[face[0]]);
        if d <= 0.0 {
            continue;
        }
        let on = p - *n * d;
        let mut inside = true;
        for i in 0..face.len() {
            let (a, b) = (hull.points[face[i]], hull.points[face[(i + 1) % face.len()]]);
            if n.cross(b - a).dot(on - a) < 0.0 {
                inside = false;
                let found = away(closest_on_segment(p, a, b));
                if found.0 < best.0 {
                    best = found;
                }
            }
        }
        if inside && d < best.0 {
            best = (d, *n);
        }
    }
    best
}

/// Velocity state used while solving; the entry after the last body is the floor.
#[derive(Clone, Copy)]
struct Motion {
    v: DVec3,
    w: DVec3,
    inv_mass: f64,
    inv_inertia: DMat3,
}

impl Motion {
    const STILL: Self = Self {
        v: DVec3::ZERO,
        w: DVec3::ZERO,
        inv_mass: 0.0,
        inv_inertia: DMat3::ZERO,
    };

    fn at(&self, arm: DVec3) -> DVec3 {
        self.v + self.w.cross(arm)
    }

    fn kick(&mut self, impulse: DVec3, arm: DVec3) {
        self.v += impulse * self.inv_mass;
        self.w += self.inv_inertia * arm.cross(impulse);
    }

    fn softness(&self, arm: DVec3, n: DVec3) -> f64 {
        let t = arm.cross(n);
        self.inv_mass + t.dot(self.inv_inertia * t)
    }
}

#[derive(Clone, Copy, Debug)]
struct Point {
    /// Relative to each body's center, in body axes.
    on_a: DVec3,
    on_b: DVec3,
    normal_impulse: f64,
    friction_impulse: DVec3,
    /// Approach speed when first found, for the bounce. Zero once bounced.
    approach: f64,
    /// Closing speed before first contact impulse, used once for acoustic impact emission.
    unheard_speed: f64,
}

/// Contact between bodies `a` and `b`; `b` is the number of bodies for the floor.
#[derive(Clone, Debug)]
struct Manifold {
    a: usize,
    b: usize,
    /// From `b` toward `a`.
    normal: DVec3,
    points: Vec<Point>,
    friction: f64,
    bounce: f64,
}

/// A blow between two bodies, for sound and sparks.
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    pub position: DVec3,
    pub normal: DVec3,
    /// m/s.
    pub speed: f64,
}

/// Acoustic collision event preserving both colliding body handles and delivered normal impulse,
/// recorded down to gentle thuds (`0.08 m/s`) without draining [`Impact`]s.
#[derive(Clone, Copy, Debug)]
pub struct Blow {
    pub position: DVec3,
    pub normal: DVec3,
    /// Normal closing speed at contact onset, m/s.
    pub speed: f64,
    /// Initial normal impulse, N s.
    pub impulse: f64,
    pub a: usize,
    /// `None` when `a` struck the floor.
    pub b: Option<usize>,
}

/// Active sliding contact between two bodies (or a body and the floor), for frictional sound.
#[derive(Clone, Copy, Debug)]
pub struct Rub {
    pub position: DVec3,
    pub normal_force: f64,
    pub slide_speed: f64,
    pub a: usize,
    pub b: Option<usize>,
}

/// Rigid bodies on an optional floor at `y = 0`.
#[derive(Clone, Debug)]
pub struct RigidWorld {
    pub bodies: Vec<RigidBody>,
    pub floor: bool,
    /// Friction against the floor (estimate for steel on concrete).
    pub floor_friction: f64,
    /// The one gravity of the scene; [`crate::PhysicsWorld`] passes it on to metal and water.
    pub gravity: Gravity,
    /// Pull between bodies: Newton's constant is `world_gravity::NEWTON`, but only far larger
    /// numbers do anything between things of everyday size. 0 is off.
    pub attraction: f64,
    /// Gravity that sleeping bodies fell asleep in.
    felt: Gravity,
    /// Length of the last step, s.
    last: f64,
    impacts: Vec<Impact>,
    blows: Vec<Blow>,
    manifolds: Vec<Manifold>,
    age: usize,
}

impl Default for RigidWorld {
    fn default() -> Self {
        Self {
            bodies: Vec::new(),
            floor: true,
            floor_friction: 0.5,
            gravity: Gravity::EARTH,
            attraction: 0.0,
            felt: Gravity::EARTH,
            last: 0.0,
            impacts: Vec::new(),
            blows: Vec::new(),
            manifolds: Vec::new(),
            age: 0,
        }
    }
}

/// Contacts are searched for once every this many substeps.
const SEARCH_EVERY: usize = 4;
/// Speed below which a body may fall asleep, m/s.
const REST_SPEED: f64 = 0.03;

impl RigidWorld {
    pub fn add(&mut self, body: RigidBody) -> usize {
        // Contacts name the floor by the number of bodies, so they must be found again.
        self.manifolds.clear();
        self.age = 0;
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    /// Blows since the last call.
    pub fn take_impacts(&mut self) -> Vec<Impact> {
        std::mem::take(&mut self.impacts)
    }

    /// Acoustic blows since the last call (independent of [`Self::take_impacts`]).
    pub fn take_blows(&mut self) -> Vec<Blow> {
        std::mem::take(&mut self.blows)
    }

    /// Active sliding contacts with non-trivial normal load and tangential slip speed.
    pub fn rubs(&self) -> Vec<Rub> {
        if self.last <= 0.0 {
            return Vec::new();
        }
        let n = self.bodies.len();
        let rate = 1.0 / self.last;
        let mut out = Vec::new();
        for m in &self.manifolds {
            let mut force = 0.0_f64;
            let mut pos = DVec3::ZERO;
            let mut max_slide = 0.0_f64;
            let mut count = 0_usize;
            for p in &m.points {
                if p.normal_impulse <= 0.0 {
                    continue;
                }
                let (ra, rb) = self.arms(m, p);
                let world_p = self.bodies[m.a].position + ra;
                let va = self.bodies[m.a].velocity_at(world_p);
                let vb = self.bodies.get(m.b).map_or(DVec3::ZERO, |b| b.velocity_at(b.position + rb));
                let rel = va - vb;
                let slide = (rel - m.normal * rel.dot(m.normal)).length();
                if slide > 0.03 {
                    force += p.normal_impulse * rate;
                    pos += world_p;
                    max_slide = max_slide.max(slide);
                    count += 1;
                }
            }
            if count > 0 && force > 0.05 {
                out.push(Rub {
                    position: pos / count as f64,
                    normal_force: force,
                    slide_speed: max_slide,
                    a: m.a,
                    b: (m.b < n).then_some(m.b),
                });
            }
        }
        out
    }

    /// Advances by `dt` seconds in steps of at most 1/480 s.
    pub fn step(&mut self, dt: f64) {
        let n = (dt * 480.0 - 1e-9).ceil().max(1.0) as usize;
        for _ in 0..n {
            self.substep(dt / n as f64);
        }
    }

    /// Weight of a body where it is, N. Zero for fixed bodies, which nothing pulls.
    pub fn weight(&self, body: usize) -> f64 {
        let b = &self.bodies[body];
        if b.is_fixed() { 0.0 } else { b.mass * self.gravity.at(b.position).length() }
    }

    /// Everything that touches a body, as the push it gets from each, N.
    fn pushes(&self, body: usize) -> impl Iterator<Item = DVec3> + '_ {
        let rate = if self.last > 0.0 { 1.0 / self.last } else { 0.0 };
        self.manifolds.iter().filter(move |m| m.a == body || m.b == body).map(move |m| {
            let sum = m.points.iter().fold(DVec3::ZERO, |s, p| s + m.normal * p.normal_impulse + p.friction_impulse);
            sum * if m.a == body { rate } else { -rate }
        })
    }

    /// What rests on a body, N: the reading of a scale. Only the push along gravity counts, and
    /// only from bodies that press it down. A blow shows for a moment as a far higher number.
    pub fn load_on(&self, body: usize) -> f64 {
        let down = self.gravity.at(self.bodies[body].position).normalize_or_zero();
        self.pushes(body).map(|f| f.dot(down).max(0.0)).sum()
    }

    /// How heavy a body feels to itself, N: what holds it up against gravity. Zero in free fall.
    pub fn felt_weight(&self, body: usize) -> f64 {
        let down = self.gravity.at(self.bodies[body].position).normalize_or_zero();
        -self.pushes(body).map(|f| f.dot(down).min(0.0)).sum::<f64>()
    }

    /// Wakes everything when gravity changed.
    fn feel_gravity(&mut self) {
        if self.gravity != self.felt {
            self.felt = self.gravity.clone();
            self.bodies.iter_mut().for_each(RigidBody::wake);
        }
    }

    /// Bodies pull each other with a force that falls with the square of the distance.
    fn attract(&mut self, h: f64) {
        for i in 0..self.bodies.len() {
            for j in 0..i {
                let arm = self.bodies[j].position - self.bodies[i].position;
                // Inside each other the pull must not grow without end.
                let r = arm.length().max(0.5 * (self.bodies[i].reach + self.bodies[j].reach));
                let pull = arm * (self.attraction * h / (r * r * r));
                let (a, b) = (self.bodies[i].pulling(), self.bodies[j].pulling());
                if !self.bodies[i].is_fixed() {
                    self.bodies[i].velocity += pull * b;
                }
                if !self.bodies[j].is_fixed() {
                    self.bodies[j].velocity -= pull * a;
                }
            }
        }
    }

    pub(crate) fn substep(&mut self, h: f64) {
        self.last = h;
        self.feel_gravity();
        if self.attraction > 0.0 {
            self.attract(h);
        }
        let gravity = &self.gravity;
        for b in &mut self.bodies {
            if b.is_fixed() || b.asleep {
                continue;
            }
            b.velocity += gravity.at(b.position) * h;
            // Gyroscopic torque; it may turn a spin but never speed it up.
            let w = b.rotation.inverse() * b.spin;
            let momentum = b.inv_inertia.inverse() * w;
            let turned = (w - b.inv_inertia * w.cross(momentum) * h).clamp_length_max(w.length());
            b.spin = b.rotation * turned;
        }
        if self.age % SEARCH_EVERY == 0 {
            self.search();
        }
        self.age += 1;

        let mut motions: Vec<Motion> = self
            .bodies
            .iter()
            .map(|b| {
                if b.asleep {
                    return Motion::STILL;
                }
                let r = DMat3::from_quat(b.rotation);
                Motion {
                    v: b.velocity,
                    w: b.spin,
                    inv_mass: b.inv_mass,
                    inv_inertia: r * b.inv_inertia * r.transpose(),
                }
            })
            .collect();
        motions.push(Motion::STILL);

        for m in &self.manifolds {
            for p in &m.points {
                let (ra, rb) = self.arms(m, p);
                let impulse = m.normal * p.normal_impulse + p.friction_impulse;
                motions[m.a].kick(impulse, ra);
                motions[m.b].kick(-impulse, rb);
            }
        }
        self.solve(&mut motions, h, true);
        for (b, m) in self.bodies.iter_mut().zip(&motions) {
            if b.asleep {
                continue;
            }
            b.position += m.v * h;
            b.rotation = (DQuat::from_scaled_axis(m.w * h) * b.rotation).normalize();
        }
        self.solve(&mut motions, h, false);
        self.bounce(&mut motions);
        // Where gravity differs from place to place, only things that lie on something may sleep.
        let floats = self.attraction > 0.0 || !self.gravity.planets.is_empty();
        let mut held = vec![!floats; self.bodies.len() + 1];
        if floats {
            for m in self.manifolds.iter().filter(|m| m.points.iter().any(|p| p.normal_impulse > 0.0)) {
                (held[m.a], held[m.b]) = (true, true);
            }
        }
        for ((b, m), held) in self.bodies.iter_mut().zip(&motions).zip(held) {
            if b.asleep {
                continue;
            }
            (b.velocity, b.spin) = (m.v, m.w);
            if b.is_fixed() {
                continue;
            }
            let slow = held && m.v.length() < REST_SPEED && m.w.length() * b.reach < REST_SPEED;
            b.resting = if slow { b.resting + h } else { 0.0 };
            if b.resting > 0.5 {
                b.asleep = true;
                (b.velocity, b.spin) = (DVec3::ZERO, DVec3::ZERO);
            }
        }
    }

    /// World-space arms from each center to the contact point.
    fn arms(&self, m: &Manifold, p: &Point) -> (DVec3, DVec3) {
        let a = self.bodies[m.a].rotation * p.on_a;
        let b = self.bodies.get(m.b).map_or(p.on_b, |b| b.rotation * p.on_b);
        (a, b)
    }

    /// One pass over all contacts. `push` also removes overlap; without it, only the motion that
    /// causes overlap is stopped.
    fn solve(&mut self, motions: &mut [Motion], h: f64, push: bool) {
        // Soft contact: a heavily damped spring as stiff as the step allows.
        let omega = std::f64::consts::TAU * (0.25 / h).min(120.0);
        let zeta = 10.0;
        let c = h * omega * (2.0 * zeta + h * omega);
        let soft = (omega / (2.0 * zeta + h * omega), c / (1.0 + c), 1.0 / (1.0 + c));
        let mut manifolds = std::mem::take(&mut self.manifolds);
        for m in &mut manifolds {
            for k in 0..m.points.len() {
                let p = m.points[k];
                let (ra, rb) = self.arms(m, &p);
                let at_b = self.bodies.get(m.b).map_or(DVec3::ZERO, |b| b.position);
                let gap = (self.bodies[m.a].position + ra - at_b - rb).dot(m.normal);
                let v = motions[m.a].at(ra) - motions[m.b].at(rb);
                let (bias, strength, give) = if gap > 0.0 {
                    (gap / h, 1.0, 0.0)
                } else if push {
                    ((gap * soft.0).max(-3.0), soft.1, soft.2)
                } else {
                    (0.0, 1.0, 0.0)
                };
                let w = motions[m.a].softness(ra, m.normal) + motions[m.b].softness(rb, m.normal);
                if w <= 0.0 {
                    continue;
                }
                let change = -(v.dot(m.normal) + bias) * strength / w - give * p.normal_impulse;
                let total = (p.normal_impulse + change).max(0.0);
                let impulse = m.normal * (total - p.normal_impulse);
                m.points[k].normal_impulse = total;
                if push && p.unheard_speed > 0.08 && total > 0.0 {
                    m.points[k].unheard_speed = 0.0;
                    if self.blows.len() < 96 {
                        self.blows.push(Blow {
                            position: self.bodies[m.a].position + ra,
                            normal: m.normal,
                            speed: p.unheard_speed,
                            impulse: total,
                            a: m.a,
                            b: (m.b < self.bodies.len()).then_some(m.b),
                        });
                    }
                }
                motions[m.a].kick(impulse, ra);
                motions[m.b].kick(-impulse, rb);

                let v = motions[m.a].at(ra) - motions[m.b].at(rb);
                let slide = v - m.normal * v.dot(m.normal);
                let speed = slide.length();
                if speed < 1e-12 {
                    continue;
                }
                let t = slide / speed;
                let w = motions[m.a].softness(ra, t) + motions[m.b].softness(rb, t);
                let wanted = p.friction_impulse - slide / w;
                let total = wanted.clamp_length_max(m.friction * total);
                let impulse = total - p.friction_impulse;
                m.points[k].friction_impulse = total;
                motions[m.a].kick(impulse, ra);
                motions[m.b].kick(-impulse, rb);
            }
        }
        self.manifolds = manifolds;
    }

    fn bounce(&mut self, motions: &mut [Motion]) {
        let mut manifolds = std::mem::take(&mut self.manifolds);
        for m in &mut manifolds {
            for k in 0..m.points.len() {
                let p = m.points[k];
                if p.approach > -BOUNCE_SPEED || p.normal_impulse <= 0.0 {
                    continue;
                }
                let (ra, rb) = self.arms(m, &p);
                let v = (motions[m.a].at(ra) - motions[m.b].at(rb)).dot(m.normal);
                let w = motions[m.a].softness(ra, m.normal) + motions[m.b].softness(rb, m.normal);
                let total = (p.normal_impulse - (v + m.bounce * p.approach) / w).max(0.0);
                let impulse = m.normal * (total - p.normal_impulse);
                m.points[k].normal_impulse = total;
                m.points[k].approach = 0.0;
                motions[m.a].kick(impulse, ra);
                motions[m.b].kick(-impulse, rb);
                self.impacts.push(Impact {
                    position: self.bodies[m.a].position + ra,
                    normal: m.normal,
                    speed: -p.approach,
                });
            }
        }
        self.manifolds = manifolds;
    }

    fn search(&mut self) {
        let n = self.bodies.len();
        let mut old: Vec<Manifold> = std::mem::take(&mut self.manifolds);
        let mut order: Vec<usize> = (0..n).collect();
        let low = |b: &RigidBody| b.position.x - b.reach;
        order.sort_by(|&a, &b| low(&self.bodies[a]).total_cmp(&low(&self.bodies[b])));
        let mut pairs = Vec::new();
        for (i, &a) in order.iter().enumerate() {
            let end = self.bodies[a].position.x + self.bodies[a].reach + MARGIN;
            if self.floor && !self.bodies[a].is_fixed() && self.bodies[a].position.y < self.bodies[a].reach + MARGIN {
                pairs.push((a, n));
            }
            for &b in &order[i + 1..] {
                if low(&self.bodies[b]) > end {
                    break;
                }
                let (p, q) = (&self.bodies[a], &self.bodies[b]);
                let near = p.position.distance(q.position) < p.reach + q.reach + MARGIN;
                if near && !(p.is_fixed() && q.is_fixed()) {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
        let placed: Vec<Placed> = self.bodies.iter().map(RigidBody::placed).collect();
        let mut wake = Vec::new();
        for (a, b) in pairs {
            let previous = old.iter().position(|m| m.a == a && m.b == b).map(|i| old.swap_remove(i));
            let quiet = |i: usize| i == n || self.bodies[i].asleep || (self.bodies[i].is_fixed() && self.bodies[i].velocity == DVec3::ZERO);
            if quiet(a) && quiet(b) {
                self.manifolds.extend(previous);
                continue;
            }
            let found = if b == n {
                touch_floor(&placed[a], self.bodies[a].core.radius)
            } else {
                touch(&placed[a], &self.bodies[a].core, &placed[b], &self.bodies[b].core)
            };
            let Some((normal, points)) = found else {
                if previous.is_some() {
                    wake.extend([a, b]);
                }
                continue;
            };
            // A moving body wakes the sleeper it touches.
            for (one, other) in [(a, b), (b, a)] {
                if one < n && other < n && self.bodies[one].asleep && !self.bodies[other].asleep {
                    let m = &self.bodies[other];
                    if m.velocity.length() + m.spin.length() * m.reach > 4.0 * REST_SPEED {
                        wake.push(one);
                    }
                }
            }
            let (metal_a, body_b) = (&self.bodies[a].metal, self.bodies.get(b));
            let mut manifold = Manifold {
                a,
                b,
                normal,
                points: Vec::with_capacity(points.len()),
                friction: body_b.map_or(self.floor_friction, |b| metal_a.friction(&b.metal)),
                bounce: body_b.map_or(metal_a.bounce, |b| metal_a.bounce.min(b.metal.bounce)),
            };
            let still = (DVec3::ZERO, DQuat::IDENTITY);
            let (pa, qa) = (self.bodies[a].position, self.bodies[a].rotation);
            let (pb, qb) = body_b.map_or(still, |b| (b.position, b.rotation));
            let near = 0.1 * self.bodies[a].reach.min(body_b.map_or(f64::MAX, |b| b.reach));
            for (on_a, on_b) in points {
                let approach = {
                    let vb = body_b.map_or(DVec3::ZERO, |b| b.velocity_at(on_b));
                    (self.bodies[a].velocity_at(on_a) - vb).dot(normal).min(0.0)
                };
                let mut p = Point {
                    on_a: qa.inverse() * (on_a - pa),
                    on_b: qb.inverse() * (on_b - pb),
                    normal_impulse: 0.0,
                    friction_impulse: DVec3::ZERO,
                    approach,
                    unheard_speed: -approach,
                };
                let same = previous.iter().flat_map(|m| &m.points).find(|o| o.on_a.distance(p.on_a) < near);
                if let Some(o) = same {
                    p.normal_impulse = o.normal_impulse;
                    p.friction_impulse = o.friction_impulse;
                    if o.normal_impulse > 0.0 {
                        p.approach = 0.0;
                        p.unheard_speed = 0.0;
                    } else if o.unheard_speed == 0.0 {
                        p.unheard_speed = 0.0;
                    }
                }
                manifold.points.push(p);
            }
            self.manifolds.push(manifold);
        }
        for m in &old {
            wake.extend([m.a, m.b]);
        }
        for i in wake {
            if let Some(b) = self.bodies.get_mut(i) {
                b.wake();
            }
        }
        // Lower contacts first settles stacks faster.
        let height = |m: &Manifold| self.bodies[m.a].position.y.min(self.bodies.get(m.b).map_or(-1.0, |b| b.position.y));
        let mut sorted = std::mem::take(&mut self.manifolds);
        sorted.sort_by(|a, b| height(a).total_cmp(&height(b)));
        self.manifolds = sorted;
    }
}

/// Contact normal and pairs of points on the first and second body.
type Touch = Option<(DVec3, Vec<(DVec3, DVec3)>)>;

fn touch_floor(a: &Placed, radius: f64) -> Touch {
    let points: Vec<_> = a
        .points
        .iter()
        .filter(|p| p.y - radius < MARGIN)
        .map(|p| (*p - DVec3::Y * radius, DVec3::new(p.x, 0.0, p.z)))
        .collect();
    (!points.is_empty()).then_some((DVec3::Y, points))
}

fn touch(a: &Placed, core_a: &Core, b: &Placed, core_b: &Core) -> Touch {
    match (a.points.len() > 2, b.points.len() > 2) {
        (true, true) => touch_hulls(a, &core_a.hull, b, &core_b.hull),
        (false, true) => touch_round(a, core_a.radius, b, &core_b.hull),
        (true, false) => touch_round(b, core_b.radius, a, &core_a.hull)
            .map(|(n, points)| (-n, points.into_iter().map(|(p, q)| (q, p)).collect())),
        (false, false) => {
            let ends = |s: &Placed| (s.points[0], *s.points.last().unwrap_or(&s.points[0]));
            let ((p1, q1), (p2, q2)) = (ends(a), ends(b));
            let (p, q) = closest_segments(p1, q1, p2, q2);
            let gap = p.distance(q);
            if gap - core_a.radius - core_b.radius > MARGIN {
                return None;
            }
            let n = (p - q).try_normalize().unwrap_or(DVec3::Y);
            let mut points = vec![(p, q)];
            // Capsules lying side by side touch along a line.
            let (d1, d2) = (q1 - p1, q2 - p2);
            if d1.length() > 1e-9 && d2.length() > 1e-9 && d1.normalize().cross(d2.normalize()).length() < 0.05 {
                points = [p1, q1]
                    .map(|p| (closest_on_segment(closest_on_segment(p, p2, q2), p1, q1), closest_on_segment(p, p2, q2)))
                    .to_vec();
            }
            Some((n, points.into_iter().map(|(p, q)| (p - n * core_a.radius, q + n * core_b.radius)).collect()))
        }
    }
}

/// Sphere or capsule `a` against hull `b`.
fn touch_round(a: &Placed, radius: f64, b: &Placed, hull: &ConvexHull) -> Touch {
    let world = ConvexHull {
        points: b.points.clone(),
        faces: hull.faces.clone(),
        normals: b.normals.clone(),
        edges: Vec::new(),
    };
    let mut tries: Vec<DVec3> = a.points.clone();
    if let [p, q] = a.points[..] {
        // The middle of a capsule can rest on an edge.
        for face in &world.faces {
            for i in 0..face.len() {
                let (e, f) = (world.points[face[i]], world.points[face[(i + 1) % face.len()]]);
                tries.push(closest_segments(p, q, e, f).0);
            }
        }
    }
    let found: Vec<(f64, DVec3, DVec3)> = tries
        .iter()
        .map(|&p| {
            let (d, n) = distance_to_core(&world, p);
            (d - radius, n, p)
        })
        .collect();
    let deepest = found.iter().copied().min_by(|a, b| a.0.total_cmp(&b.0))?;
    if deepest.0 > MARGIN {
        return None;
    }
    let n = deepest.1;
    let mut points = vec![(deepest.2 - n * radius, deepest.2 - n * (radius + deepest.0))];
    for &(d, m, p) in &found[..a.points.len()] {
        if d < MARGIN && m.dot(n) > 0.98 && p.distance(deepest.2) > 0.2 * radius {
            points.push((p - n * radius, p - n * (radius + d)));
        }
    }
    Some((n, points))
}

fn touch_hulls(a: &Placed, hull_a: &ConvexHull, b: &Placed, hull_b: &ConvexHull) -> Touch {
    // Greatest separation over all face directions.
    let faces = |one: &Placed, hull: &ConvexHull, other: &Placed| {
        let mut best = (f64::MIN, 0);
        for (i, n) in one.normals.iter().enumerate() {
            let gap = -other.support(-*n) - one.points[hull.faces[i][0]].dot(*n);
            if gap > best.0 {
                best = (gap, i);
            }
        }
        best
    };
    let on_a = faces(a, hull_a, b);
    let on_b = faces(b, hull_b, a);
    if on_a.0 > MARGIN || on_b.0 > MARGIN {
        return None;
    }
    let mut crossed: Option<(f64, DVec3, DVec3, DVec3)> = None;
    for e in &a.edges {
        for f in &b.edges {
            let n = e.cross(*f);
            if n.length() < 1e-6 {
                continue;
            }
            // From a toward b.
            let n = n.normalize();
            let n = if n.dot(b.center - a.center) < 0.0 { -n } else { n };
            let gap = -b.support(-n) - a.support(n);
            if gap > MARGIN {
                return None;
            }
            if crossed.is_none_or(|c| gap > c.0) {
                crossed = Some((gap, n, *e, *f));
            }
        }
    }
    let face_gap = on_a.0.max(on_b.0);
    if let Some((_, n, e, f)) = crossed.filter(|c| c.0 > face_gap * 0.9 + 1e-4) {
        // Two edges cross: one contact where they come closest.
        let edge = |s: &Placed, hull: &ConvexHull, along: DVec3, n: DVec3| {
            let mut best: (f64, DVec3, DVec3) = (f64::MIN, DVec3::ZERO, DVec3::ZERO);
            for face in &hull.faces {
                for i in 0..face.len() {
                    let (p, q) = (s.points[face[i]], s.points[face[(i + 1) % face.len()]]);
                    let height = (p + q).dot(n) * 0.5;
                    if (q - p).normalize_or_zero().dot(along).abs() > 1.0 - 1e-6 && height > best.0 {
                        best = (height, p, q);
                    }
                }
            }
            (best.1, best.2)
        };
        let ((p1, q1), (p2, q2)) = (edge(a, hull_a, e, n), edge(b, hull_b, f, -n));
        return Some((-n, vec![closest_segments(p1, q1, p2, q2)]));
    }
    // One face is the reference; the other body's facing side is cut to its outline.
    let first = on_a.0 >= on_b.0 - 1e-4;
    let (one, hull, index, other, other_hull) =
        if first { (a, hull_a, on_a.1, b, hull_b) } else { (b, hull_b, on_b.1, a, hull_a) };
    let n = one.normals[index];
    let facing = (0..other.normals.len()).min_by(|&i, &j| other.normals[i].dot(n).total_cmp(&other.normals[j].dot(n)))?;
    let mut polygon: Vec<DVec3> = other_hull.faces[facing].iter().map(|&i| other.points[i]).collect();
    let face = &hull.faces[index];
    for i in 0..face.len() {
        let (p, q) = (one.points[face[i]], one.points[face[(i + 1) % face.len()]]);
        let out = (q - p).cross(n);
        let mut cut = Vec::with_capacity(polygon.len() + 1);
        for k in 0..polygon.len() {
            let (s, e) = (polygon[k], polygon[(k + 1) % polygon.len()]);
            let (ds, de) = ((s - p).dot(out), (e - p).dot(out));
            if ds <= 0.0 {
                cut.push(s);
            }
            if (ds < 0.0 && de > 0.0) || (ds > 0.0 && de < 0.0) {
                cut.push(s.lerp(e, ds / (ds - de)));
            }
        }
        polygon = cut;
    }
    let level = one.points[face[0]].dot(n);
    let points: Vec<(DVec3, DVec3)> = polygon
        .into_iter()
        .filter_map(|p| {
            let gap = p.dot(n) - level;
            (gap < MARGIN).then(|| if first { (p - n * gap, p) } else { (p, p - n * gap) })
        })
        .collect();
    (!points.is_empty()).then_some((if first { -n } else { n }, points))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{ALUMINUM, CAST_IRON, MILD_STEEL};

    fn cube(half: f64, at: DVec3) -> RigidBody {
        RigidBody::new(Shape::Cuboid { half: DVec3::splat(half) }, MILD_STEEL, at, DQuat::IDENTITY)
    }

    fn run(world: &mut RigidWorld, seconds: f64) {
        for _ in 0..(seconds * 60.0) as usize {
            world.step(1.0 / 60.0);
        }
    }

    #[test]
    fn hulls_and_masses_are_right() {
        // A 10 cm steel cube weighs 7.89 kg; a hull of its corners must agree in every way.
        let c = cube(0.05, DVec3::ZERO);
        assert!((c.mass - 7.89).abs() < 1e-9);
        let corners: Vec<DVec3> = ConvexHull::cuboid(DVec3::splat(0.05)).points.iter().map(|p| *p + DVec3::X).collect();
        let hull = ConvexHull::new(&corners).unwrap();
        assert_eq!((hull.faces.len(), hull.points.len(), hull.edges.len()), (6, 8, 3));
        let h = RigidBody::new(Shape::Hull(hull), MILD_STEEL, DVec3::ZERO, DQuat::IDENTITY);
        assert!((h.mass - c.mass).abs() < 1e-9 && h.position.distance(DVec3::X) < 1e-9);
        assert!((h.inv_inertia.x_axis.x / c.inv_inertia.x_axis.x - 1.0).abs() < 1e-9);
        // Many-sided prism approaches a cylinder: m r^2 / 2 about its axis.
        let drum = ConvexHull::cylinder(0.1, 0.2, 16).unwrap();
        assert_eq!(drum.faces.len(), 18);
        let drum = RigidBody::new(Shape::Hull(drum), MILD_STEEL, DVec3::ZERO, DQuat::IDENTITY);
        let axial = 1.0 / drum.inv_inertia.y_axis.y;
        assert!((axial / (drum.mass * 0.005) - 1.0).abs() < 0.06, "{axial}");
        assert!(ConvexHull::new(&[DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::ONE * 0.0]).is_none());
    }

    #[test]
    fn a_tower_of_ten_crates_stands_and_sleeps() {
        let mut world = RigidWorld::default();
        for i in 0..10 {
            world.add(cube(0.1, DVec3::new(0.0, 0.1 + 0.2 * i as f64, 0.0)));
        }
        run(&mut world, 4.0);
        for (i, b) in world.bodies.iter().enumerate() {
            assert!((b.position.y - 0.1 - 0.2 * i as f64).abs() < 0.004, "{i}: {}", b.position);
            assert!(b.position.x.hypot(b.position.z) < 0.004 && b.is_asleep());
        }
        // Taking the bottom one away wakes the rest.
        world.bodies[0].push(DVec3::X * 4000.0, DVec3::new(0.0, 0.1, 0.0));
        run(&mut world, 1.0);
        assert!(world.bodies[9].position.y < 1.8);
    }

    #[test]
    fn crates_slide_on_a_slope_only_past_the_friction_angle() {
        // Steel on aluminum: 0.47, or 25.2 degrees.
        for (degrees, slides) in [(20.0_f64, false), (30.0, true)] {
            let tilt = DQuat::from_rotation_z(degrees.to_radians());
            let mut world = RigidWorld { floor: false, ..Default::default() };
            let ramp = Shape::Cuboid { half: DVec3::new(5.0, 0.1, 1.0) };
            world.add(RigidBody::new(ramp, ALUMINUM, DVec3::ZERO, tilt).fixed());
            let start = tilt * DVec3::new(2.0, 0.2, 0.0);
            let shape = Shape::Cuboid { half: DVec3::splat(0.1) };
            world.add(RigidBody::new(shape, MILD_STEEL, start, tilt));
            run(&mut world, 1.0);
            let moved = world.bodies[1].position.distance(start);
            let a = degrees.to_radians();
            let expected = if slides { 0.5 * 9.81 * (a.sin() - 0.47 * a.cos()) } else { 0.0 };
            assert!((moved - expected).abs() < 0.02 + 0.03 * expected, "{degrees}: {moved} vs {expected}");
        }
    }

    #[test]
    fn a_dropped_ball_bounces_as_high_as_it_should() {
        let mut world = RigidWorld::default();
        let ball = Shape::Sphere { radius: 0.05 };
        world.add(RigidBody::new(ball, CAST_IRON, DVec3::new(0.0, 1.05, 0.0), DQuat::IDENTITY));
        let mut top = 0.0_f64;
        let mut hit = false;
        for _ in 0..90 {
            world.step(1.0 / 60.0);
            hit |= !world.take_impacts().is_empty();
            if hit {
                top = top.max(world.bodies[0].position.y - 0.05);
            }
        }
        // Rebound height is the square of the bounciness.
        assert!((top - 0.09).abs() < 0.015, "{top}");
    }

    #[test]
    fn every_pair_of_shapes_rests_without_sinking_or_flying_off() {
        let shapes = || {
            vec![
                Shape::Sphere { radius: 0.1 },
                Shape::Cuboid { half: DVec3::new(0.12, 0.08, 0.1) },
                Shape::Capsule { half_length: 0.1, radius: 0.07 },
                ConvexHull::cylinder(0.09, 0.1, 10).map(Shape::Hull).unwrap(),
            ]
        };
        for below in shapes() {
            for above in shapes() {
                let mut world = RigidWorld::default();
                let tilt = DQuat::from_scaled_axis(DVec3::new(0.3, 0.2, 0.5));
                world.add(RigidBody::new(below.clone(), MILD_STEEL, DVec3::Y * 0.3, tilt));
                world.add(RigidBody::new(above, ALUMINUM, DVec3::new(0.02, 0.7, 0.01), tilt.inverse()));
                let start: f64 = world.bodies.iter().map(|b| b.mass * 9.81 * b.position.y).sum();
                for _ in 0..240 {
                    world.step(1.0 / 60.0);
                    let total: f64 = world.bodies.iter().map(|b| b.energy() + b.mass * 9.81 * b.position.y).sum();
                    assert!(total < start * 1.01, "energy rose from {start} to {total}");
                }
                for b in &world.bodies {
                    let lowest = b.placed().points.iter().map(|p| p.y).fold(f64::MAX, f64::min) - b.core.radius;
                    assert!(lowest > -0.004, "{:?} sank to {lowest}", b.shape);
                }
                let (p, q) = (&world.bodies[0], &world.bodies[1]);
                if let Some((n, points)) = touch(&p.placed(), &p.core, &q.placed(), &q.core) {
                    for (on_p, on_q) in points {
                        assert!((on_p - on_q).dot(n) > -0.004, "overlap");
                    }
                }
            }
        }
    }
}
