//! Deformable metal: bars, tubes, frames and sheets.
//!
//! A [`MetalFrame`] is a net of nodes joined by beam elements. Each element carries tension,
//! bending and twisting like a real bar, by Euler-Bernoulli beam theory in a frame that turns with
//! it, so large bends work. Sheets are a grid of crossed strips (the "gridwork" or grillage method
//! of structural engineering).
//!
//! Past the yield strength an element deforms for good: plastic hinges form at its ends, the metal
//! hardens as it is worked, warms up, and finally tears. Brittle metals snap instead. Heat flows
//! along the net, expands it, softens it and in the end melts it.
//!
//! Each step is implicit (linearized backward Euler, solved by preconditioned conjugate
//! gradients), so real steel stiffness stays stable at game time steps.
//!
//! Limits: a hinge switches from elastic to fully plastic at once, without the gradual yield of a
//! real cross-section; shear deformation is left out, so elements should be longer than they are
//! thick; and two frames do not collide with each other.

use ab_math::{DMat3, DQuat, DVec3, Gravity};

use crate::wind::Wind;
use crate::material::{Failure, Metal, ROOM_TEMPERATURE, WORK_TO_HEAT};
use crate::rigid::RigidBody;

const STEFAN_BOLTZMANN: f64 = 5.67e-8;
/// Still air, W/(m^2 K), and an oxidized surface (estimates).
const CONVECTION: f64 = 12.0;
const EMISSIVITY: f64 = 0.8;
/// Internal friction, s: stiffness-proportional damping (estimate).
const DAMPING: f64 = 5.0e-5;
/// Losses to air and supports, 1/s: mass-proportional damping (estimate).
const AIR_DRAG: f64 = 0.6;
/// Solver rounds per step; quiet steps need one or two.
const MOST_ROUNDS: usize = 8;

/// Outline of a bar, for drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Profile {
    Rectangle { width: f64, height: f64 },
    Round { radius: f64 },
    IBeam { width: f64, height: f64, web: f64, flange: f64 },
    /// One strip of a sheet.
    Strip { thickness: f64 },
}

/// Cross-section of an element. `y` is the side ("up") direction, `z` the other one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Section {
    pub profile: Profile,
    /// m^2.
    pub area: f64,
    /// Second moments of area for bending toward `y` and toward `z`, m^4.
    pub bend: [f64; 2],
    /// Torsion constant, m^4.
    pub twist: f64,
    /// Plastic section moduli for the same two directions and for torsion, m^3.
    pub plastic: [f64; 3],
    /// Distance from the center line to the surface toward `y` and `z`, m.
    pub reach: [f64; 2],
    /// Length of the outline, for heat loss, m.
    pub outline: f64,
    /// Mass per length over density times area; below one where strips overlap.
    pub share: f64,
}

impl Section {
    /// Solid bar, `width` along `z` and `height` along `y`.
    pub fn rectangle(width: f64, height: f64) -> Self {
        let (long, short) = (width.max(height), width.min(height));
        let ratio = short / long;
        Self {
            profile: Profile::Rectangle { width, height },
            area: width * height,
            bend: [width * height.powi(3) / 12.0, height * width.powi(3) / 12.0],
            twist: long * short.powi(3) * (1.0 / 3.0 - 0.21 * ratio * (1.0 - ratio.powi(4) / 12.0)),
            plastic: [width * height * height / 4.0, height * width * width / 4.0, short * short * (3.0 * long - short) / 6.0],
            reach: [height / 2.0, width / 2.0],
            outline: 2.0 * (width + height),
            share: 1.0,
        }
    }

    pub fn round(radius: f64) -> Self {
        Self::tube(radius, radius)
    }

    pub fn tube(radius: f64, wall: f64) -> Self {
        let pi = std::f64::consts::PI;
        let inner = (radius - wall).max(0.0);
        let i = pi * (radius.powi(4) - inner.powi(4)) / 4.0;
        let z = 4.0 * (radius.powi(3) - inner.powi(3)) / 3.0;
        Self {
            profile: Profile::Round { radius },
            area: pi * (radius * radius - inner * inner),
            bend: [i, i],
            twist: 2.0 * i,
            plastic: [z, z, z * pi / 2.0],
            reach: [radius, radius],
            outline: 2.0 * pi * radius,
            share: 1.0,
        }
    }

    /// I-beam standing upright along `y`.
    pub fn i_beam(width: f64, height: f64, web: f64, flange: f64) -> Self {
        let clear = height - 2.0 * flange;
        let strong = (width * height.powi(3) - (width - web) * clear.powi(3)) / 12.0;
        let weak = (2.0 * flange * width.powi(3) + clear * web.powi(3)) / 12.0;
        let twist = (2.0 * width * flange.powi(3) + clear * web.powi(3)) / 3.0;
        Self {
            profile: Profile::IBeam { width, height, web, flange },
            area: 2.0 * width * flange + clear * web,
            bend: [strong, weak],
            twist,
            plastic: [
                width * flange * (height - flange) + web * clear * clear / 4.0,
                flange * width * width / 2.0 + clear * web * web / 4.0,
                (2.0 * width * flange * flange + clear * web * web) / 2.0,
            ],
            reach: [height / 2.0, width / 2.0],
            outline: 4.0 * width + 2.0 * height,
            share: 1.0,
        }
    }

    /// Strip of a sheet: `y` is through the thickness. Its twisting stiffness is that of a plate,
    /// shared by the two directions.
    pub fn strip(spacing: f64, thickness: f64) -> Self {
        let flat = Self::rectangle(spacing, thickness);
        Self {
            profile: Profile::Strip { thickness },
            // Neighbors keep a strip from curling sideways, which stiffens it by 1/(1 - v^2);
            // 0.3 is close for every metal here.
            bend: [flat.bend[0] / (1.0 - 0.3 * 0.3), flat.bend[1]],
            twist: spacing * thickness.powi(3) / 6.0,
            // The strips running the other way carry the same metal.
            share: 0.5,
            outline: spacing,
            ..flat
        }
    }
}

/// Which movements of a node are held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hold {
    pub position: bool,
    pub rotation: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub position: DVec3,
    /// Turn since the frame was built.
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub spin: DVec3,
    pub mass: f64,
    /// Rotational inertia, kg m^2.
    pub inertia: f64,
    pub hold: Hold,
    /// Steady outside force, N.
    pub force: DVec3,
    /// Steady heat input, W.
    pub heating: f64,
    /// K.
    pub temperature: f64,
    /// Distance at which other bodies touch it, m.
    pub radius: f64,
    /// Push of the wind, N.
    wind: DVec3,
}

/// Permanent changes and damage of one element.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wear {
    /// Permanent stretch, m.
    pub stretch: f64,
    /// Permanent twist, radians.
    pub twist: f64,
    /// Permanent bend at each end about local `y` and `z`, radians.
    pub bend: [[f64; 2]; 2],
    /// Plastic strain so far, averaged over the section; sets hardening.
    pub strain: f64,
    /// 0 when new, 1 at fracture.
    pub damage: f64,
    /// Plastic strain rate of the last step, 1/s.
    rate: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Element {
    pub nodes: [usize; 2],
    pub section: Section,
    pub length: f64,
    /// Orientation at rest: columns are along the bar, up (`y`) and across (`z`).
    frame: DMat3,
    pub wear: Wear,
    pub broken: bool,
}

/// Internal forces of an element, in its own axes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Load {
    /// N, positive in tension.
    pub tension: f64,
    /// N m.
    pub torque: f64,
    /// At each end, about local `y` and `z`, N m.
    pub bending: [[f64; 2]; 2],
}

/// Current pose of an element.
#[derive(Clone, Copy)]
struct Placed {
    axes: DMat3,
    length: f64,
    /// Total deformation.
    stretch: f64,
    twist: f64,
    bend: [[f64; 2]; 2],
}

/// An element tearing, for sound and sparks.
#[derive(Clone, Copy, Debug)]
pub struct Break {
    pub position: DVec3,
    pub element: usize,
    pub molten: bool,
}

/// Impact of a rigid body or floor against a [`MetalFrame`], recorded for modal acoustics.
#[derive(Clone, Copy, Debug)]
pub struct FrameBlow {
    pub position: DVec3,
    pub speed: f64,
    pub node: usize,
    pub body: Option<usize>,
}

/// Steady contact of a node or element middle with a rigid body or the floor.
#[derive(Clone, Copy)]
struct Contact {
    /// Nodes sharing the contact and their weights.
    nodes: [(usize, f64); 2],
    body: Option<usize>,
    at: DVec3,
    normal: DVec3,
    /// Contact spring, N/m, and its force at the start of the step.
    stiffness: f64,
    push: f64,
    /// Losses in the contact, N s/m.
    damp: f64,
    /// Friction as a drag, N s/m.
    drag: f64,
    surface: DVec3,
}

#[derive(Clone, Debug)]
pub struct MetalFrame {
    pub metal: Metal,
    pub nodes: Vec<Node>,
    pub elements: Vec<Element>,
    /// Corners of sheet panels, for drawing.
    pub panels: Vec<[usize; 4]>,
    /// Follows the gravity of the scene unless it is set to something else.
    pub gravity: Gravity,
    /// Runs heating and cooling faster than motion, so a bar need not take minutes to warm up.
    pub heat_speed: f64,
    breaks: Vec<Break>,
    heard_breaks: Vec<Break>,
    frame_blows: Vec<FrameBlow>,
    blow_cooldown: f64,
    calm: f64,
    asleep: bool,
    /// Sum of outside forces last step; a change wakes the frame.
    loads: DVec3,
}

/// Six numbers per node: linear, then angular.
#[derive(Clone, Copy, Debug, Default)]
struct Six(DVec3, DVec3);

impl Six {
    fn dot(self, o: Self) -> f64 {
        self.0.dot(o.0) + self.1.dot(o.1)
    }
}

/// Element stiffnesses for this step.
#[derive(Clone, Copy)]
struct Stiffness {
    axes: DMat3,
    length: f64,
    stretch: f64,
    twist: f64,
    /// `EI/L` toward `y` and `z`.
    bend: [f64; 2],
    /// Sideways stiffness of a bar in tension.
    taut: f64,
}

impl MetalFrame {
    pub fn new(metal: Metal) -> Self {
        Self {
            metal,
            nodes: Vec::new(),
            elements: Vec::new(),
            panels: Vec::new(),
            gravity: Gravity::EARTH,
            heat_speed: 1.0,
            breaks: Vec::new(),
            heard_breaks: Vec::new(),
            frame_blows: Vec::new(),
            blow_cooldown: 0.0,
            calm: 0.0,
            asleep: false,
            loads: DVec3::ZERO,
        }
    }

    pub fn add_node(&mut self, position: DVec3) -> usize {
        self.nodes.push(Node {
            position,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
            mass: 0.0,
            inertia: 0.0,
            hold: Hold::default(),
            force: DVec3::ZERO,
            heating: 0.0,
            temperature: ROOM_TEMPERATURE,
            radius: 0.0,
            wind: DVec3::ZERO,
        });
        self.nodes.len() - 1
    }

    /// Joins two nodes rigidly with a bar. `up` fixes the direction of the section's `y`.
    pub fn add_element(&mut self, a: usize, b: usize, section: Section, up: DVec3) -> usize {
        let along = self.nodes[b].position - self.nodes[a].position;
        let length = along.length();
        let x = along / length;
        let y = up.reject_from_normalized(x).try_normalize().unwrap_or(x.any_orthonormal_vector());
        let mass = self.metal.density * section.area * section.share * length;
        for n in [a, b] {
            let node = &mut self.nodes[n];
            node.mass += mass / 2.0;
            node.inertia += mass * length * length / 24.0;
            node.radius = node.radius.max(section.reach[0].min(section.reach[1]));
        }
        self.elements.push(Element {
            nodes: [a, b],
            section,
            length,
            frame: DMat3::from_cols(x, y, x.cross(y)),
            wear: Wear::default(),
            broken: false,
        });
        self.elements.len() - 1
    }

    /// Straight bar of `pieces` elements. Returns its nodes.
    pub fn add_bar(&mut self, from: DVec3, to: DVec3, pieces: usize, section: Section, up: DVec3) -> Vec<usize> {
        let nodes: Vec<usize> =
            (0..=pieces).map(|i| self.add_node(from.lerp(to, i as f64 / pieces as f64))).collect();
        for w in nodes.windows(2) {
            self.add_element(w[0], w[1], section, up);
        }
        nodes
    }

    /// Joins existing nodes with a bar of `pieces` elements.
    pub fn connect(&mut self, a: usize, b: usize, pieces: usize, section: Section, up: DVec3) {
        let (from, to) = (self.nodes[a].position, self.nodes[b].position);
        let mut last = a;
        for i in 1..=pieces {
            let next = if i == pieces { b } else { self.add_node(from.lerp(to, i as f64 / pieces as f64)) };
            self.add_element(last, next, section, up);
            last = next;
        }
    }

    /// Flat sheet from `corner` along two perpendicular edges, `cells` strips in each direction.
    /// Returns nodes row by row: index `i + j * (cells.0 + 1)`.
    pub fn add_sheet(&mut self, corner: DVec3, edges: (DVec3, DVec3), cells: (usize, usize), thickness: f64) -> Vec<usize> {
        let (nx, ny) = cells;
        let first = self.nodes.len();
        let at = |i: usize, j: usize| first + i + j * (nx + 1);
        for j in 0..=ny {
            for i in 0..=nx {
                let p = corner + edges.0 * (i as f64 / nx as f64) + edges.1 * (j as f64 / ny as f64);
                self.add_node(p);
            }
        }
        let normal = edges.0.cross(edges.1).normalize();
        let (sx, sy) = (edges.0.length() / nx as f64, edges.1.length() / ny as f64);
        for j in 0..=ny {
            for i in 0..=nx {
                // Strips along the border are half as wide.
                let width = |s: f64, k: usize, n: usize| if k == 0 || k == n { s / 2.0 } else { s };
                if i < nx {
                    self.add_element(at(i, j), at(i + 1, j), Section::strip(width(sy, j, ny), thickness), normal);
                }
                if j < ny {
                    self.add_element(at(i, j), at(i, j + 1), Section::strip(width(sx, i, nx), thickness), normal);
                }
                if i < nx && j < ny {
                    self.panels.push([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
                }
            }
        }
        for n in &mut self.nodes[first..] {
            n.radius = thickness / 2.0;
        }
        (first..self.nodes.len()).collect()
    }

    /// Changes the stuff and outline of all bars, and with them the weight of the nodes; used for wood
    /// that soaks or burns.
    pub fn reshape(&mut self, stuff: Metal, section: Section) {
        self.metal = stuff;
        for n in &mut self.nodes {
            (n.mass, n.inertia, n.radius) = (0.0, 0.0, section.reach[0].min(section.reach[1]));
        }
        for e in &mut self.elements {
            e.section = section;
            let mass = stuff.density * section.area * section.share * e.length;
            for i in e.nodes {
                self.nodes[i].mass += mass / 2.0;
                self.nodes[i].inertia += mass * e.length * e.length / 24.0;
            }
        }
        self.wake();
    }

    /// Clamps a node: it can neither move nor turn.
    pub fn clamp(&mut self, node: usize) {
        self.nodes[node].hold = Hold { position: true, rotation: true };
    }

    /// Holds a node in place but lets it turn.
    pub fn pin(&mut self, node: usize) {
        self.nodes[node].hold = Hold { position: true, rotation: false };
    }

    pub fn wake(&mut self) {
        self.asleep = false;
        self.calm = 0.0;
    }

    pub fn is_asleep(&self) -> bool {
        self.asleep
    }

    /// Elements that broke since the last call.
    pub fn take_breaks(&mut self) -> Vec<Break> {
        std::mem::take(&mut self.breaks)
    }

    /// Elements that broke since the last acoustic poll (independent of [`Self::take_breaks`]).
    pub fn take_heard_breaks(&mut self) -> Vec<Break> {
        std::mem::take(&mut self.heard_breaks)
    }

    /// Impacts on this frame since the last acoustic poll.
    pub fn take_frame_blows(&mut self) -> Vec<FrameBlow> {
        std::mem::take(&mut self.frame_blows)
    }

    pub fn mass(&self) -> f64 {
        self.nodes.iter().map(|n| n.mass).sum()
    }

    /// Weight where it is, N.
    pub fn weight(&self) -> f64 {
        self.nodes.iter().map(|n| n.mass * self.gravity.at(n.position).length()).sum()
    }

    /// Kinetic, elastic and height energy, J. Height counts in even gravity only.
    pub fn energy(&self) -> f64 {
        let moving: f64 = self
            .nodes
            .iter()
            .map(|n| {
                0.5 * n.mass * n.velocity.length_squared() + 0.5 * n.inertia * n.spin.length_squared()
                    - n.mass * self.gravity.even.dot(n.position)
            })
            .sum();
        let stored: f64 = self
            .elements
            .iter()
            .filter(|e| !e.broken)
            .map(|e| {
                let c = self.constants(e);
                let load = self.elastic_load(e, &self.placed(e), c);
                // Bending energy from the end moments: (m1^2 - m1 m2 + m2^2) / (6 EI/L).
                let bend: f64 = (0..2)
                    .map(|axis| {
                        let (m, n) = (load.bending[0][axis], load.bending[1][axis]);
                        (m * m - m * n + n * n) / (6.0 * c.2[axis])
                    })
                    .sum();
                load.tension.powi(2) / (2.0 * c.0) + load.torque.powi(2) / (2.0 * c.1) + bend
            })
            .sum();
        moving + stored
    }

    /// Smallest box around the frame.
    pub fn bounds(&self) -> (DVec3, DVec3) {
        self.nodes.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), n| {
            (lo.min(n.position), hi.max(n.position))
        })
    }

    /// Direction of the section's `y` at one end of an element, following the node there.
    pub fn up(&self, element: usize, end: usize) -> DVec3 {
        let e = &self.elements[element];
        self.nodes[e.nodes[end]].rotation * e.frame.y_axis
    }

    /// Direction of the bar at one end of an element, following the node there.
    pub fn along(&self, element: usize, end: usize) -> DVec3 {
        let e = &self.elements[element];
        self.nodes[e.nodes[end]].rotation * e.frame.x_axis
    }

    fn placed(&self, e: &Element) -> Placed {
        let [a, b] = e.nodes.map(|n| &self.nodes[n]);
        let along = b.position - a.position;
        let length = along.length().max(1e-9);
        let x = along / length;
        let up = a.rotation * e.frame.y_axis + b.rotation * e.frame.y_axis;
        let y = up.reject_from_normalized(x).try_normalize().unwrap_or(x.any_orthonormal_vector());
        let axes = DMat3::from_cols(x, y, x.cross(y));
        // Turn of each end relative to the element's own frame.
        let turn = |q: DQuat| {
            let r = DQuat::from_mat3(&(axes.transpose() * DMat3::from_quat(q) * e.frame));
            (if r.w < 0.0 { -r } else { r }).to_scaled_axis()
        };
        let (p, q) = (turn(a.rotation), turn(b.rotation));
        Placed {
            axes,
            length,
            stretch: length - e.length,
            twist: q.x - p.x,
            bend: [[p.y, p.z], [q.y, q.z]],
        }
    }

    fn temperature(&self, e: &Element) -> f64 {
        0.5 * (self.nodes[e.nodes[0]].temperature + self.nodes[e.nodes[1]].temperature)
    }

    /// Elastic constants `(EA/L, GJ/L, [EI/L; 2])` at the current temperature. Bending toward `y`
    /// turns about local `z` and the other way round, so the order here is by axis of turning.
    fn constants(&self, e: &Element) -> (f64, f64, [f64; 2]) {
        let left = self.metal.stiffness_left(self.temperature(e));
        let (young, shear) = (self.metal.stiffness * left, self.metal.shear_stiffness() * left);
        let s = &e.section;
        (
            young * s.area / e.length,
            shear * s.twist / e.length,
            [young * s.bend[1] / e.length, young * s.bend[0] / e.length],
        )
    }

    fn elastic_load(&self, e: &Element, p: &Placed, c: (f64, f64, [f64; 2])) -> Load {
        let w = &e.wear;
        let warm = self.metal.expansion * (self.temperature(e) - ROOM_TEMPERATURE) * e.length;
        let mut bending = [[0.0; 2]; 2];
        for (axis, k) in c.2.into_iter().enumerate() {
            let t = [p.bend[0][axis] - w.bend[0][axis], p.bend[1][axis] - w.bend[1][axis]];
            bending[0][axis] = k * (4.0 * t[0] + 2.0 * t[1]);
            bending[1][axis] = k * (2.0 * t[0] + 4.0 * t[1]);
        }
        Load {
            tension: c.0 * (p.stretch - w.stretch - warm),
            torque: c.1 * (p.twist - w.twist),
            bending,
        }
    }

    /// Forces inside an element right now.
    pub fn load(&self, element: usize) -> Load {
        let e = &self.elements[element];
        if e.broken {
            return Load::default();
        }
        self.elastic_load(e, &self.placed(e), self.constants(e))
    }

    /// Fraction of the current strength in use, 0..1.
    pub fn effort(&self, element: usize) -> f64 {
        let e = &self.elements[element];
        let load = self.load(element);
        let flow = self.metal.flow_stress(e.wear.strain, 0.0, self.temperature(e));
        (0..2).map(|end| Limits::of(&e.section, flow).use_of(&load, end)).fold(0.0, f64::max).min(1.0)
    }

    /// Lets an element yield, harden, warm up and break. Returns the load it still carries and the
    /// heat released, J, and the share of the elastic load that is left.
    fn yield_element(&self, e: &mut Element, p: &Placed, c: (f64, f64, [f64; 2]), h: f64) -> (Load, f64, f64) {
        let temperature = self.temperature(e);
        let metal = &self.metal;
        let mut load = self.elastic_load(e, p, c);
        let s = e.section;
        if temperature >= metal.melting {
            e.broken = true;
            return (Load::default(), 0.0, 0.0);
        }
        if let Failure::Brittle { .. } = metal.failure {
            // Cracks are decided in `crack`, where neighbors can be compared.
            return (load, 0.0, 1.0);
        }

        let flow = metal.flow_stress(e.wear.strain, e.wear.rate, temperature);
        let limits = Limits::of(&s, flow);
        let (mut mean, mut outer, mut work) = (0.0, 0.0, 0.0);
        // The two ends share the load, so relaxing one changes the other; a few rounds settle it.
        let mut left = 1.0;
        for _ in 0..4 {
            let mut done = true;
            let mut least = 1.0_f64;
            for end in 0..2 {
                let keep = limits.keep(&load, end);
                if keep > 1.0 - 1e-9 {
                    continue;
                }
                done = false;
                least = least.min(keep);
                let hinge = e.length / 2.0;
                let mut strain = DVec3::ZERO;
                for axis in 0..2 {
                    let excess = load.bending[end][axis] * (1.0 - keep);
                    let turn = excess / (4.0 * c.2[axis]);
                    e.wear.bend[end][axis] += turn;
                    load.bending[end][axis] -= excess;
                    load.bending[1 - end][axis] -= excess / 2.0;
                    work += turn * load.bending[end][axis];
                    strain[axis] = turn / hinge * s.reach[1 - axis];
                }
                let excess = load.torque * (1.0 - keep);
                let turn = excess / c.1;
                e.wear.twist += turn;
                load.torque -= excess;
                work += turn * load.torque;
                // Shear strain counts for 1/sqrt(3).
                strain.z = turn / e.length * s.reach[0].min(s.reach[1]) * 0.577;
                let excess = load.tension * (1.0 - keep);
                let longer = excess / c.0;
                e.wear.stretch += longer;
                load.tension -= excess;
                work += longer * load.tension;
                let stretch = longer.abs() / e.length;
                // Over the section, bending strain averages half its surface value.
                mean += stretch + 0.5 * strain.length();
                outer += stretch + strain.length();
            }
            left *= least;
            if done {
                break;
            }
        }
        if mean > 0.0 {
            e.wear.strain += mean;
            let rate = mean / h;
            // Bending pulls one face as hard as plain tension; only crushing closes cracks.
            let direct = load.tension / (flow * s.area).max(1e-9);
            let triaxiality = if direct < -0.5 { -1.0 / 3.0 } else { 1.0 / 3.0 };
            let local = metal.fracture_strain(triaxiality, rate, temperature);
            // A neck is about as long as the bar is thick, so only that part of a longer element
            // reaches the local strain; the rest stops at the necking strain.
            let even = metal.necking_strain().min(local);
            let neck = (2.0 * s.reach[0].min(s.reach[1]) / e.length).min(1.0);
            e.wear.damage += outer / (even + (local - even) * neck);
        }
        // Smoothed, because strength depends on it.
        e.wear.rate += (mean / h - e.wear.rate) * 0.2;
        (load, work.max(0.0) * WORK_TO_HEAT, left)
    }

    /// Stress over strength of a brittle element; it cracks above 1.
    fn overload(&self, e: &Element, tension: f64, compression: f64) -> f64 {
        let s = e.section;
        let load = self.elastic_load(e, &self.placed(e), self.constants(e));
        let left = self.metal.flow_stress(0.0, 1.0, self.temperature(e)) / self.metal.yield_stress;
        let direct = load.tension / s.area;
        // Twisting pulls along the diagonal as hard as it shears.
        let shear = load.torque.abs() * s.reach[0].max(s.reach[1]) / s.twist;
        let worst = load.bending.map(|end| {
            let bend = end[1].abs() * s.reach[0] / s.bend[0] + end[0].abs() * s.reach[1] / s.bend[1];
            let pull = 0.5 * (direct + bend) + (0.25 * (direct + bend).powi(2) + shear * shear).sqrt();
            (pull / tension).max((bend - direct) / compression)
        });
        worst[0].max(worst[1]) / left
    }

    /// Breaks overloaded brittle elements. A crack relieves the metal around it, so of several
    /// overloaded neighbors only the worst goes at a time.
    /// Returns whether anything broke.
    fn crack(&mut self) -> bool {
        let Failure::Brittle { tension, compression } = self.metal.failure else { return false };
        let overloads: Vec<f64> = self
            .elements
            .iter()
            .map(|e| if e.broken { 0.0 } else { self.overload(e, tension, compression) })
            .collect();
        if overloads.iter().all(|o| *o <= 1.0) {
            return false;
        }
        let mut worst = vec![0.0_f64; self.nodes.len()];
        for (e, o) in self.elements.iter().zip(&overloads) {
            for n in e.nodes {
                worst[n] = worst[n].max(*o);
            }
        }
        for (i, o) in overloads.into_iter().enumerate() {
            let e = &mut self.elements[i];
            if o > 1.0 && e.nodes.iter().all(|&n| o >= worst[n]) {
                e.broken = true;
            }
        }
        true
    }

    /// Advances on its own, with an optional floor. Use [`crate::MetalWorld`] to include rigid
    /// bodies.
    pub fn step(&mut self, dt: f64, floor: Option<f64>) {
        let n = (dt * 480.0 - 1e-9).ceil().max(1.0) as usize;
        for _ in 0..n {
            self.substep(dt / n as f64, &mut [], floor);
        }
    }

    /// `floor` is the friction of a floor at `y = 0`.
    pub(crate) fn substep(&mut self, h: f64, bodies: &mut [RigidBody], floor: Option<f64>) {
        self.conduct(h);
        self.advance(h, bodies, floor, 0);
    }

    /// Works out how the wind pushes on bars and sheets, until the next call.
    pub(crate) fn feel(&mut self, wind: &Wind) {
        let mut push = vec![DVec3::ZERO; self.nodes.len()];
        let half = 0.5 * crate::air::DENSITY;
        for p in &self.panels {
            let [a, b, c, d] = p.map(|i| self.nodes[i]);
            let middle = (a.position + b.position + c.position + d.position) / 4.0;
            let v = wind.at(middle) - (a.velocity + b.velocity + c.velocity + d.velocity) / 4.0;
            let area = (c.position - a.position).cross(d.position - b.position) * 0.5;
            let (size, speed) = (area.length(), v.length());
            if size > 0.0 && speed > 0.0 {
                let n = area / size;
                let sine = v.dot(n) / speed;
                // 1.17: a square plate.
                let f = n * (half * 1.17 * size * speed * speed * crate::air::by_angle(sine.abs()) * sine.signum());
                for i in p {
                    push[*i] += f / 4.0;
                }
            }
        }
        for e in &self.elements {
            if e.broken || matches!(e.section.profile, Profile::Strip { .. }) {
                continue;
            }
            let [a, b] = e.nodes.map(|i| self.nodes[i]);
            let along = (b.position - a.position).normalize_or_zero();
            let v = wind.at((a.position + b.position) / 2.0) - (a.velocity + b.velocity) / 2.0;
            let across = v - along * v.dot(along);
            // Long bars: about 1.2 round, 2 with sharp edges.
            let drag = if matches!(e.section.profile, Profile::Round { .. }) { 1.2 } else { 2.0 };
            let width = 2.0 * e.section.reach[0].max(e.section.reach[1]);
            let f = across * (half * drag * width * e.length * across.length());
            for i in e.nodes {
                push[i] += f / 2.0;
            }
        }
        // A breeze that a frame does not notice should not keep it awake.
        let weight = self.weight();
        let total: f64 = push.iter().map(|f| f.length()).sum();
        let felt = total > 0.02 * weight;
        for (n, f) in self.nodes.iter_mut().zip(push) {
            n.wind = if felt { f } else { DVec3::ZERO };
        }
    }

    /// One step, split in two up to three times over when a blow is too violent to solve at once.
    fn advance(&mut self, h: f64, bodies: &mut [RigidBody], floor: Option<f64>, splits: u32) {
        self.blow_cooldown = (self.blow_cooldown - h).max(0.0);
        let contacts = self.contacts(h, bodies, floor);
        if splits == 0 && self.blow_cooldown <= 0.0 {
            let mut best: Option<FrameBlow> = None;
            for c in &contacts {
                // `push < 0.0` means the body is entering the contact margin during this substep.
                if c.push < 0.0 {
                    let v_frame: DVec3 = c.nodes.iter().map(|&(n, w)| self.nodes[n].velocity * w).sum();
                    let closing = (c.surface - v_frame).dot(c.normal);
                    if closing > 0.18 && best.is_none_or(|b| closing > b.speed) {
                        best = Some(FrameBlow {
                            position: c.at,
                            speed: closing,
                            node: c.nodes[0].0,
                            body: c.body,
                        });
                    }
                }
            }
            if let Some(hit) = best {
                if self.frame_blows.len() < 48 {
                    self.frame_blows.push(hit);
                }
                self.blow_cooldown = 0.025;
            }
        }
        let moved = contacts.iter().any(|c| {
            c.body.is_some_and(|b| {
                let b = &bodies[b];
                !b.is_asleep() && b.velocity_at(c.at).length() > 0.02
            })
        });
        let loads: DVec3 = self.nodes.iter().map(|n| n.force + n.wind).sum();
        if moved || loads != self.loads || self.nodes.iter().any(|n| n.heating > 0.0) {
            self.wake();
            self.loads = loads;
        }
        if self.asleep {
            // Keep holding up whatever rests here.
            for c in &contacts {
                if let Some(b) = c.body.map(|b| &mut bodies[b]).filter(|b| !b.is_asleep() && !b.is_fixed()) {
                    b.push(-c.normal * c.push * h, c.at);
                }
            }
            return;
        }

        // Backward Euler: find the velocity v for which M (v - v0) = h F(x0 + h v), with yielding
        // counted inside the step. Otherwise a hard blow would meet more force than the metal has.
        let start: Vec<(DVec3, DQuat)> = self.nodes.iter().map(|n| (n.position, n.rotation)).collect();
        let first: Vec<Six> = self.nodes.iter().map(|n| Six(n.velocity, n.spin)).collect();
        let mut v = first.clone();
        for (v, n) in v.iter_mut().zip(&self.nodes) {
            if n.hold.position {
                v.0 = DVec3::ZERO;
            }
            if n.hold.rotation {
                v.1 = DVec3::ZERO;
            }
        }
        let mut goal = 0.0;
        let mut heats = vec![0.0; self.elements.len()];
        let before: Vec<Element> = self.elements.clone();
        let mut cracks = 0;
        let mut round = 0;
        let mut best = (f64::MAX, v.clone());
        let mut halvings = 0;
        loop {
            for ((n, s), v) in self.nodes.iter_mut().zip(&start).zip(&v) {
                n.position = s.0 + v.0 * h;
                n.rotation = (DQuat::from_scaled_axis(v.1 * h) * s.1).normalize();
            }
            // Brittle metal cracks inside the step too, a few times at most.
            if round > 0 && cracks < 4 && self.crack() {
                cracks += 1;
            }
            let stiffness = self.evaluate(&before, &mut heats, h);
            let mut residual = self.residual(&stiffness, &contacts, &first, &v, h);
            let scale = h * (h + DAMPING);
            let blocks = self.blocks(&stiffness, &contacts, scale, h);
            let size: f64 = residual.iter().zip(&blocks).map(|(r, b)| r.dot(b.solve(*r))).sum();
            if round == 0 {
                goal = (size * 1e-3).max(1e-12);
            }
            if size > best.0 * 1.5 && halvings < 4 {
                // Went too far: try halfway back.
                for (v, b) in v.iter_mut().zip(&best.1) {
                    *v = Six((v.0 + b.0) * 0.5, (v.1 + b.1) * 0.5);
                }
                halvings += 1;
                continue;
            }
            halvings = 0;
            best = (size, v.clone());
            if round == MOST_ROUNDS && splits < 3 && size > goal * 30.0 {
                for ((n, s), v) in self.nodes.iter_mut().zip(&start).zip(&first) {
                    (n.position, n.rotation) = *s;
                    (n.velocity, n.spin) = (v.0, v.1);
                }
                self.elements = before;
                self.advance(h / 2.0, bodies, floor, splits + 1);
                self.advance(h / 2.0, bodies, floor, splits + 1);
                return;
            }
            if round == MOST_ROUNDS || (round > 0 && size <= goal) {
                break;
            }
            let change = self.solve(&stiffness, &contacts, &blocks, &mut residual, scale, h);
            for (v, c) in v.iter_mut().zip(&change) {
                if c.0.is_finite() && c.1.is_finite() {
                    v.0 += c.0;
                    v.1 += c.1;
                }
            }
            round += 1;
        }
        for (i, (e, old)) in self.elements.iter_mut().zip(&before).enumerate() {
            // Metal tears at the end of a step, so the solver never sees a sudden gap.
            if e.wear.damage >= 1.0 {
                e.wear.damage = 1.0;
                e.broken = true;
            }
            let [a, b] = e.nodes;
            if heats[i] > 0.0 {
                for n in [a, b] {
                    let node = &mut self.nodes[n];
                    node.temperature += heats[i] / 2.0 / (node.mass * self.metal.specific_heat);
                }
            }
            if e.broken && !old.broken {
                let [a, b] = [&self.nodes[a], &self.nodes[b]];
                let brk = Break {
                    position: (a.position + b.position) / 2.0,
                    element: i,
                    molten: (a.temperature + b.temperature) / 2.0 >= self.metal.melting,
                };
                self.breaks.push(brk);
                if self.heard_breaks.len() < 64 {
                    self.heard_breaks.push(brk);
                }
            }
        }

        let mut fastest = 0.0_f64;
        for (n, v) in self.nodes.iter_mut().zip(&v) {
            (n.velocity, n.spin) = (v.0, v.1);
            fastest = fastest.max(v.0.length());
        }
        // Rigid bodies feel exactly what the metal felt.
        for c in &contacts {
            let Some(b) = c.body.map(|b| &mut bodies[b]).filter(|b| !b.is_fixed()) else { continue };
            // Whatever rests on moving metal must stay awake with it.
            b.wake();
            let v: DVec3 = c.nodes.iter().map(|&(n, w)| self.nodes[n].velocity * w).sum();
            let normal = (c.push - (c.stiffness * h + c.damp) * v.dot(c.normal)).max(0.0);
            let slide = (v - c.surface).reject_from_normalized(c.normal);
            let impulse = (c.normal * -normal + slide * c.drag) * h;
            b.push(impulse, c.at);
        }
        self.calm = if fastest < 0.004 { self.calm + h } else { 0.0 };
        if self.calm > 1.0 && !moved {
            self.asleep = true;
            for n in &mut self.nodes {
                (n.velocity, n.spin) = (DVec3::ZERO, DVec3::ZERO);
            }
        }
    }

    /// Lets every element yield from its state in `before` to the current positions, and returns
    /// their stiffnesses, softened where the metal is flowing.
    fn evaluate(&mut self, before: &[Element], heats: &mut [f64], h: f64) -> Vec<Option<(Stiffness, Load)>> {
        let mut elements = std::mem::take(&mut self.elements);
        let brittle = matches!(self.metal.failure, Failure::Brittle { .. });
        let out = elements
            .iter_mut()
            .zip(before)
            .zip(heats)
            .map(|((e, old), heat)| {
                // Cracks found this step stay; melting is decided afresh every round.
                let broken = if brittle { e.broken } else { old.broken };
                *e = *old;
                e.broken = broken;
                *heat = 0.0;
                if e.broken {
                    return None;
                }
                let p = self.placed(e);
                let c = self.constants(e);
                let (load, warmth, left) = self.yield_element(e, &p, c, h);
                *heat = warmth;
                if e.broken {
                    return None;
                }
                // The secant: slower to converge than the exact tangent, but it cannot overshoot.
                let left = left.max(0.01);
                let k = Stiffness {
                    axes: p.axes,
                    length: p.length,
                    stretch: c.0 * left,
                    twist: c.1 * left,
                    bend: c.2.map(|k| k * left),
                    taut: load.tension.max(0.0) / p.length,
                };
                Some((k, load))
            })
            .collect();
        self.elements = elements;
        out
    }

    /// Impulse still missing from the equation of motion: `h F - M (v - v0)`.
    fn residual(&self, stiffness: &[Option<(Stiffness, Load)>], contacts: &[Contact], first: &[Six], v: &[Six], h: f64) -> Vec<Six> {
        let mut out: Vec<Six> = self
            .nodes
            .iter()
            .zip(first.iter().zip(v))
            .map(|(n, (v0, v))| {
                Six(
                    (self.gravity.at(n.position) * n.mass + n.force + n.wind - v.0 * (n.mass * AIR_DRAG)) * h - (v.0 - v0.0) * n.mass,
                    v.1 * (-n.inertia * AIR_DRAG * h) - (v.1 - v0.1) * n.inertia,
                )
            })
            .collect();
        for (e, k) in self.elements.iter().zip(stiffness) {
            let Some((k, load)) = k else { continue };
            let [a, b] = e.nodes;
            let (fa, ta, fb, tb) = k.nodal(load);
            let (ga, ua, gb, ub) = k.apply(v[a], v[b]);
            out[a].0 -= (fa + ga * DAMPING) * h;
            out[a].1 -= (ta + ua * DAMPING) * h;
            out[b].0 -= (fb + gb * DAMPING) * h;
            out[b].1 -= (tb + ub * DAMPING) * h;
        }
        for c in contacts {
            for (n, w) in c.nodes {
                let u = v[n].0;
                let normal = c.push - (c.stiffness * h + c.damp) * u.dot(c.normal);
                let slide = (u - c.surface).reject_from_normalized(c.normal);
                out[n].0 += (c.normal * normal - slide * c.drag) * (w * h);
            }
        }
        self.mask(&mut out);
        out
    }

    /// Clears the parts of `v` that belong to held nodes.
    fn mask(&self, v: &mut [Six]) {
        for (v, n) in v.iter_mut().zip(&self.nodes) {
            if n.hold.position {
                v.0 = DVec3::ZERO;
            }
            if n.hold.rotation {
                v.1 = DVec3::ZERO;
            }
        }
    }

    /// Conjugate gradients: the change in velocity that cancels `residual`.
    fn solve(&self, stiffness: &[Option<(Stiffness, Load)>], contacts: &[Contact], blocks: &[Block], residual: &mut [Six], scale: f64, h: f64) -> Vec<Six> {
        let mut change = vec![Six::default(); residual.len()];
        let precondition = |r: &[Six]| -> Vec<Six> {
            let mut z: Vec<Six> = blocks.iter().zip(r).map(|(b, r)| b.solve(*r)).collect();
            self.mask(&mut z);
            z
        };
        let dot = |a: &[Six], b: &[Six]| -> f64 { a.iter().zip(b).map(|(a, b)| a.dot(*b)).sum() };
        let mut z = precondition(residual);
        let mut direction = z.clone();
        let mut rz = dot(residual, &z);
        let goal = rz * 1e-3;
        for _ in 0..400 {
            if rz <= goal || rz < 1e-24 {
                break;
            }
            let mut push = self.multiply(stiffness, contacts, &direction, scale, h);
            self.mask(&mut push);
            let along = dot(&direction, &push);
            if along <= 0.0 {
                break;
            }
            let step = rz / along;
            for i in 0..change.len() {
                change[i].0 += direction[i].0 * step;
                change[i].1 += direction[i].1 * step;
                residual[i].0 -= push[i].0 * step;
                residual[i].1 -= push[i].1 * step;
            }
            z = precondition(residual);
            let next = dot(residual, &z);
            let keep = next / rz;
            rz = next;
            for (d, z) in direction.iter_mut().zip(&z) {
                *d = Six(z.0 + d.0 * keep, z.1 + d.1 * keep);
            }
        }
        change
    }

    /// Heat flow along elements and loss to the air.
    fn conduct(&mut self, h: f64) {
        let quiet = |n: &Node| n.heating == 0.0 && (n.temperature - ROOM_TEMPERATURE).abs() < 0.01;
        if self.nodes.iter().all(quiet) {
            return;
        }
        let h = h * self.heat_speed;
        let mut gain: Vec<f64> = self.nodes.iter().map(|n| n.heating * h).collect();
        let mut capacity = vec![0.0; self.nodes.len()];
        for (n, c) in self.nodes.iter().zip(&mut capacity) {
            *c = (n.mass * self.metal.specific_heat).max(1e-9);
        }
        for e in &self.elements {
            let [a, b] = e.nodes;
            let (ta, tb) = (self.nodes[a].temperature, self.nodes[b].temperature);
            if !e.broken {
                let share = self.metal.conductivity * e.section.area / e.length * h;
                // Never pass so much that the two swap.
                let most = 0.2 * capacity[a].min(capacity[b]);
                let flow = share.min(most) * (tb - ta);
                gain[a] += flow;
                gain[b] -= flow;
            }
            let surface = e.section.outline * e.length / 2.0;
            for (n, t) in [(a, ta), (b, tb)] {
                let radiated = EMISSIVITY * STEFAN_BOLTZMANN * (t.powi(4) - ROOM_TEMPERATURE.powi(4));
                let loss = (CONVECTION * (t - ROOM_TEMPERATURE) + radiated) * surface * h;
                gain[n] -= loss.clamp(-0.1 * capacity[n] * 50.0, 0.1 * capacity[n] * 50.0);
            }
        }
        for ((n, gain), capacity) in self.nodes.iter_mut().zip(gain).zip(capacity) {
            // Molten metal stops here: drops are not modeled.
            n.temperature = (n.temperature + gain / capacity).clamp(ROOM_TEMPERATURE, self.metal.melting * 1.05);
        }
    }

    fn contacts(&self, h: f64, bodies: &[RigidBody], floor: Option<f64>) -> Vec<Contact> {
        let mut out: Vec<Contact> = Vec::new();
        if bodies.is_empty() && floor.is_none() {
            return out;
        }
        let (low, high) = self.bounds();
        let pad = 0.05;
        let near: Vec<usize> = (0..bodies.len())
            .filter(|&b| {
                let r = DVec3::splat(bodies[b].reach() + pad);
                let p = bodies[b].position;
                (p + r).cmpge(low).all() && (p - r).cmple(high).all()
            })
            .collect();
        let floor = floor.filter(|_| low.y < pad);
        if near.is_empty() && floor.is_none() {
            return out;
        }
        let mut probe = |nodes: [(usize, f64); 2], radius: f64| {
            let sum = |f: fn(&Node) -> DVec3| -> DVec3 { nodes.iter().map(|&(n, w)| f(&self.nodes[n]) * w).sum() };
            let (p, v) = (sum(|n| n.position), sum(|n| n.velocity));
            let mut touch = |gap: f64, normal: DVec3, body: Option<usize>, surface: DVec3, friction: f64| {
                // Start pushing just before contact, so a fast body cannot skip through.
                let closing = (surface - v).dot(normal).max(0.0);
                if gap > closing * h {
                    return;
                }
                out.push(Contact {
                    nodes,
                    body,
                    at: p - normal * radius,
                    normal,
                    stiffness: 0.0,
                    push: -gap,
                    damp: 0.0,
                    drag: friction,
                    surface,
                });
            };
            if let Some(friction) = floor {
                touch(p.y - radius, DVec3::Y, None, DVec3::ZERO, friction);
            }
            for &b in &near {
                let body = &bodies[b];
                if body.position.distance(p) > body.reach() + radius + pad {
                    continue;
                }
                let (d, n) = body.distance(p);
                let surface = body.velocity_at(p - n * d);
                touch(d - radius, n, Some(b), surface, self.metal.friction(&body.metal));
            }
        };
        for (i, n) in self.nodes.iter().enumerate() {
            probe([(i, 1.0), (i, 0.0)], n.radius);
        }
        for e in self.elements.iter().filter(|e| !e.broken) {
            let [a, b] = e.nodes;
            probe([(a, 0.5), (b, 0.5)], self.nodes[a].radius.min(self.nodes[b].radius));
        }
        // Spring stiffness: as firm as the lighter side allows. It stays the same while contacts come
        // and go, since a spring that stiffens under load would add energy.
        let mut share = vec![0.0_f64; bodies.len()];
        for c in &out {
            if let Some(b) = c.body {
                share[b] += 1.0;
            }
        }
        for c in &mut out {
            const FIRMEST: f64 = 2.0e7;
            let (k, grip) = match c.body {
                Some(b) if !bodies[b].is_fixed() => {
                    let part = bodies[b].mass / share[b].max(8.0);
                    (FIRMEST.min(0.25 * part / (h * h)), 0.1 * part / h)
                }
                _ => (FIRMEST, f64::MAX),
            };
            // The surface keeps moving during the step.
            let approach = c.surface.dot(c.normal) * h;
            let friction = c.drag;
            c.stiffness = k;
            // Touching surfaces lose energy, so nothing hops forever.
            c.damp = if c.push > 0.0 { 0.35 * k * h } else { 0.0 };
            c.push = k * (c.push + approach) + c.damp * c.surface.dot(c.normal);
            let v: DVec3 = c.nodes.iter().map(|&(n, w)| self.nodes[n].velocity * w).sum();
            let slide = (v - c.surface).reject_from_normalized(c.normal).length();
            c.drag = (friction * c.push.max(0.0) / slide.max(0.01)).min(grip);
        }
        out
    }

    /// The system matrix times `v`: mass, `scale` times stiffness, and contacts.
    fn multiply(&self, stiffness: &[Option<(Stiffness, Load)>], contacts: &[Contact], v: &[Six], scale: f64, h: f64) -> Vec<Six> {
        let mut out: Vec<Six> = self.nodes.iter().zip(v).map(|(n, v)| Six(v.0 * n.mass, v.1 * n.inertia)).collect();
        for (e, k) in self.elements.iter().zip(stiffness) {
            let Some((k, _)) = k else { continue };
            let [a, b] = e.nodes;
            let (fa, ta, fb, tb) = k.apply(v[a], v[b]);
            out[a].0 += fa * scale;
            out[a].1 += ta * scale;
            out[b].0 += fb * scale;
            out[b].1 += tb * scale;
        }
        for c in contacts {
            for (n, w) in c.nodes {
                let u = v[n].0;
                out[n].0 += (c.normal * ((c.stiffness * h + c.damp) * u.dot(c.normal))
                    + u.reject_from_normalized(c.normal) * c.drag)
                    * (w * h);
            }
        }
        out
    }

    /// Diagonal blocks of the system, inverted.
    fn blocks(&self, stiffness: &[Option<(Stiffness, Load)>], contacts: &[Contact], scale: f64, h: f64) -> Vec<Block> {
        let mut out: Vec<[DMat3; 3]> = self
            .nodes
            .iter()
            .map(|n| [DMat3::from_diagonal(DVec3::splat(n.mass)), DMat3::ZERO, DMat3::from_diagonal(DVec3::splat(n.inertia))])
            .collect();
        for (e, k) in self.elements.iter().zip(stiffness) {
            let Some((k, _)) = k else { continue };
            for (n, sign) in e.nodes.into_iter().zip([1.0, -1.0]) {
                let [linear, mixed, angular] = k.diagonal(sign);
                out[n][0] += linear * scale;
                out[n][1] += mixed * scale;
                out[n][2] += angular * scale;
            }
        }
        for c in contacts {
            let nn = DMat3::from_cols(c.normal * c.normal.x, c.normal * c.normal.y, c.normal * c.normal.z);
            for (n, w) in c.nodes {
                out[n][0] += nn * ((c.stiffness * h + c.damp) * h * w) + (DMat3::IDENTITY - nn) * (c.drag * h * w);
            }
        }
        out.into_iter().map(Block::invert).collect()
    }
}

/// Strength of a section at one flow stress.
struct Limits {
    tension: f64,
    torque: f64,
    /// By axis of turning.
    bending: [f64; 2],
}

impl Limits {
    fn of(s: &Section, flow: f64) -> Self {
        Self {
            tension: flow * s.area,
            // Metals shear at 1/sqrt(3) of their tensile strength (von Mises).
            torque: flow * 0.577 * s.plastic[2],
            bending: [flow * s.plastic[1], flow * s.plastic[0]],
        }
    }

    fn parts(&self, load: &Load, end: usize) -> (f64, f64) {
        let [y, z] = load.bending[end];
        let bend = DVec3::new(y / self.bending[0], z / self.bending[1], load.torque / self.torque).length();
        (bend, load.tension.abs() / self.tension)
    }

    /// Bending plus the square of tension: exact for a rectangle.
    fn use_of(&self, load: &Load, end: usize) -> f64 {
        let (m, n) = self.parts(load, end);
        m + n * n
    }

    /// Factor that brings the load back to the limit; 1 if it is below.
    fn keep(&self, load: &Load, end: usize) -> f64 {
        let (m, n) = self.parts(load, end);
        if m + n * n <= 1.0 {
            1.0
        } else {
            2.0 / (m + (m * m + 4.0 * n * n).sqrt())
        }
    }
}

impl Stiffness {
    /// World-space forces and torques at both ends that go with a load.
    fn nodal(&self, load: &Load) -> (DVec3, DVec3, DVec3, DVec3) {
        let [[y1, z1], [y2, z2]] = load.bending;
        let force = self.axes * DVec3::new(-load.tension, (z1 + z2) / self.length, -(y1 + y2) / self.length);
        let first = self.axes * DVec3::new(-load.torque, y1, z1);
        let second = self.axes * DVec3::new(load.torque, y2, z2);
        (force, first, -force, second)
    }

    /// Stiffness times a movement of both ends.
    fn apply(&self, a: Six, b: Six) -> (DVec3, DVec3, DVec3, DVec3) {
        let t = self.axes.transpose();
        let (d, wa, wb) = (t * (b.0 - a.0), t * a.1, t * b.1);
        let chord = (-d.z / self.length, d.y / self.length);
        let turns = [[wa.y - chord.0, wa.z - chord.1], [wb.y - chord.0, wb.z - chord.1]];
        let mut bending = [[0.0; 2]; 2];
        for (axis, k) in self.bend.into_iter().enumerate() {
            bending[0][axis] = k * (4.0 * turns[0][axis] + 2.0 * turns[1][axis]);
            bending[1][axis] = k * (2.0 * turns[0][axis] + 4.0 * turns[1][axis]);
        }
        let load = Load { tension: self.stretch * d.x, torque: self.twist * (wb.x - wa.x), bending };
        let (fa, ta, fb, tb) = self.nodal(&load);
        let side = self.axes * DVec3::new(0.0, d.y, d.z) * self.taut;
        (fa - side, ta, fb + side, tb)
    }

    /// Diagonal block for one end: linear, linear-to-angular, angular. `sign` is 1 for the first
    /// end and -1 for the second.
    fn diagonal(&self, sign: f64) -> [DMat3; 3] {
        let l = self.length;
        let [by, bz] = self.bend;
        let r = self.axes;
        let turned = |d: DVec3| r * DMat3::from_diagonal(d) * r.transpose();
        let linear = turned(DVec3::new(
            self.stretch,
            12.0 * bz / (l * l) + self.taut,
            12.0 * by / (l * l) + self.taut,
        ));
        // Force along y per turn about z, and along z per turn about y.
        let mixed = DMat3::from_cols(
            DVec3::ZERO,
            DVec3::new(0.0, 0.0, -6.0 * by / l * sign),
            DVec3::new(0.0, 6.0 * bz / l * sign, 0.0),
        );
        [linear, r * mixed * r.transpose(), turned(DVec3::new(self.twist, 4.0 * by, 4.0 * bz))]
    }
}

/// Inverse of a symmetric 6 by 6 block, kept as its factors.
struct Block {
    linear_inverse: DMat3,
    mixed: DMat3,
    schur_inverse: DMat3,
}

impl Block {
    fn invert([linear, mixed, angular]: [DMat3; 3]) -> Self {
        let linear_inverse = linear.inverse();
        let schur = angular - mixed.transpose() * linear_inverse * mixed;
        Self { linear_inverse, mixed, schur_inverse: schur.inverse() }
    }

    fn solve(&self, r: Six) -> Six {
        let x = self.linear_inverse * r.0;
        let turn = self.schur_inverse * (r.1 - self.mixed.transpose() * x);
        Six(x - self.linear_inverse * (self.mixed * turn), turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{ALUMINUM, CAST_IRON, COPPER, METALS, MILD_STEEL};
    use crate::rigid::Shape;
    use crate::MetalWorld;

    /// Horizontal bar 1 m long, clamped at the left, without weight.
    fn cantilever(metal: Metal, section: Section) -> (MetalFrame, usize) {
        let mut f = MetalFrame::new(metal);
        let nodes = f.add_bar(DVec3::ZERO, DVec3::X, 16, section, DVec3::Y);
        f.clamp(nodes[0]);
        f.gravity = Gravity::NONE;
        (f, nodes[16])
    }

    /// Raises the load over a second, then waits.
    fn settle(f: &mut MetalFrame, node: usize, force: DVec3, seconds: f64) {
        for i in 0..(seconds * 60.0) as usize {
            f.nodes[node].force = force * (i as f64 / 60.0).min(1.0);
            f.step(1.0 / 60.0, None);
            // Extra damping, so oscillation does not blur the static answer.
            for n in &mut f.nodes {
                n.velocity *= 0.9;
                n.spin *= 0.9;
            }
        }
    }

    #[test]
    fn bars_flex_as_beam_theory_says() {
        // Tip deflection F L^3 / (3 E I).
        for metal in METALS {
            let s = Section::rectangle(0.03, 0.02);
            let (mut f, tip) = cantilever(metal, s);
            settle(&mut f, tip, DVec3::Y * -40.0, 3.0);
            let want = 40.0 / (3.0 * metal.stiffness * s.bend[0]);
            let got = -f.nodes[tip].position.y;
            assert!((got / want - 1.0).abs() < 0.01, "{}: {got} vs {want}", metal.name);
        }
        // An I-beam on its side is far softer.
        let deflect = |up: DVec3| {
            let mut f = MetalFrame::new(MILD_STEEL);
            let nodes = f.add_bar(DVec3::ZERO, DVec3::X, 8, Section::i_beam(0.05, 0.1, 0.004, 0.006), up);
            f.clamp(nodes[0]);
            f.gravity = Gravity::NONE;
            settle(&mut f, nodes[8], DVec3::Y * -500.0, 3.0);
            -f.nodes[nodes[8]].position.y
        };
        assert!(deflect(DVec3::Z) > 8.0 * deflect(DVec3::Y));
    }

    #[test]
    fn overloaded_bars_stay_bent_and_harden() {
        // The clamp yields when F L reaches the plastic moment: yield stress times b h^2 / 4.
        let s = Section::rectangle(0.03, 0.02);
        let plastic = MILD_STEEL.yield_stress * s.plastic[0];
        let bend = |ratio: f64| {
            let (mut f, tip) = cantilever(MILD_STEEL, s);
            settle(&mut f, tip, DVec3::Y * -plastic * ratio, 3.0);
            let loaded = -f.nodes[tip].position.y;
            settle(&mut f, tip, DVec3::ZERO, 2.5);
            (loaded, -f.nodes[tip].position.y, f.elements[0].wear)
        };
        let (loaded, left, wear) = bend(0.9);
        assert!(loaded > 0.07 && left.abs() < 1e-3 && wear.strain == 0.0, "{loaded} {left}");
        let (loaded, left, wear) = bend(1.3);
        assert!(left > 0.1 && loaded > left + 0.05, "{loaded} {left}");
        assert!(wear.strain > 0.005 && wear.damage < 0.6);
        // Worked metal is stronger.
        assert!(MILD_STEEL.flow_stress(wear.strain, 1.0, ROOM_TEMPERATURE) > 1.1 * MILD_STEEL.yield_stress);
    }

    #[test]
    fn cast_iron_snaps_where_steel_bends() {
        // Cracks when M / Z = F L / (b h^2 / 6) reaches the tensile strength.
        let s = Section::rectangle(0.03, 0.02);
        let limit = 214.0e6 * 0.03 * 0.02 * 0.02 / 6.0;
        let broken = |metal: Metal, force: f64| {
            let (mut f, tip) = cantilever(metal, s);
            settle(&mut f, tip, DVec3::Y * -force, 3.0);
            f.elements.iter().filter(|e| e.broken).count()
        };
        assert_eq!(broken(CAST_IRON, limit * 0.95), 0);
        assert!(broken(CAST_IRON, limit * 1.08) >= 1);
        assert_eq!(broken(MILD_STEEL, limit * 1.08), 0);
    }

    #[test]
    fn slender_columns_buckle_at_the_euler_load() {
        // Clamped at the foot, free at the top: pi^2 E I / (4 L^2).
        let s = Section::rectangle(0.02, 0.01);
        let critical = std::f64::consts::PI.powi(2) * MILD_STEEL.stiffness * s.bend[0] / 4.0;
        let lean = |ratio: f64| {
            let mut f = MetalFrame::new(MILD_STEEL);
            let nodes = f.add_bar(DVec3::ZERO, DVec3::Y, 12, s, DVec3::X);
            f.clamp(nodes[0]);
            f.gravity = Gravity::NONE;
            // A slight sideways push starts it off.
            for i in 0..1200 {
                let load = ratio * (i as f64 / 400.0).min(1.0);
                f.nodes[nodes[12]].force = DVec3::new(critical * 0.001, -critical * load, 0.0);
                f.step(1.0 / 60.0, None);
                for n in &mut f.nodes {
                    n.velocity *= 0.98;
                }
                if f.nodes[nodes[12]].position.x.abs() > 0.4 {
                    break;
                }
            }
            f.nodes[nodes[12]].position.x
        };
        // Below it the push is only amplified: 0.082% of the length by about 1 / (1 - 0.85).
        assert!((0.004..0.0065).contains(&lean(0.85)), "{}", lean(0.85));
        assert!(lean(1.15) > 0.4, "{}", lean(1.15));
    }

    #[test]
    fn a_gale_bends_a_sign_that_a_breeze_does_not() {
        // A sheet of aluminum, 1 mm thick and 0.8 m high, clamped along its lower edge.
        for (speed, bends) in [(8.0, false), (50.0, true)] {
            let mut f = MetalFrame::new(ALUMINUM);
            let nodes = f.add_sheet(DVec3::Y, (DVec3::X * 0.6, DVec3::Y * 0.8), (3, 4), 0.001);
            for n in nodes {
                if f.nodes[n].position.y < 1.01 {
                    f.nodes[n].hold = Hold { position: true, rotation: true };
                }
            }
            let mut wind = Wind::new(speed, [0.0, 1.0], crate::roughness::GRASS, 1);
            wind.gustiness = 0.0;
            for _ in 0..90 {
                f.feel(&wind);
                for _ in 0..8 {
                    f.substep(1.0 / 480.0, &mut [], None);
                }
            }
            let bent = f.elements.iter().map(|e| e.wear.strain).fold(0.0, f64::max);
            assert_eq!(bent > 1e-3, bends, "{speed}: {bent}");
            assert!(f.nodes.iter().all(|n| n.position.z > -0.01));
        }
    }

    #[test]
    fn a_clamped_sheet_flexes_like_a_plate() {
        // Square plate, clamped edges, load in the middle: 0.0056 F a^2 / D.
        let t = 0.004;
        let mut f = MetalFrame::new(ALUMINUM);
        let n = 12;
        let nodes = f.add_sheet(DVec3::ZERO, (DVec3::X, DVec3::Z), (n, n), t);
        for j in 0..=n {
            for i in 0..=n {
                if i % n == 0 || j % n == 0 {
                    f.clamp(nodes[i + j * (n + 1)]);
                }
            }
        }
        f.gravity = Gravity::NONE;
        let middle = nodes[n / 2 * (n + 2)];
        settle(&mut f, middle, DVec3::Y * -20.0, 3.0);
        let d = ALUMINUM.stiffness * t.powi(3) / (12.0 * (1.0 - ALUMINUM.poisson.powi(2)));
        let want = 0.0056 * 20.0 / d;
        let got = -f.nodes[middle].position.y;
        // The gridwork method leaves out part of the sideways coupling.
        assert!((got / want - 1.0).abs() < 0.12, "{got} vs {want}");
        assert!((f.mass() - ALUMINUM.density * t).abs() < 1e-9);
    }

    #[test]
    fn stretched_bars_yield_and_tear() {
        let stretch = |metal: Metal, stress: f64| {
            let s = Section::round(0.005);
            let (mut f, tip) = cantilever(metal, s);
            settle(&mut f, tip, DVec3::X * stress * s.area, 3.0);
            (f.nodes[tip].position.x - 1.0, f.elements.iter().any(|e| e.broken))
        };
        let (longer, torn) = stretch(COPPER, 60.0e6);
        assert!((longer / (60.0e6 / COPPER.stiffness) - 1.0).abs() < 0.02 && !torn, "{longer}");
        let (longer, torn) = stretch(COPPER, 150.0e6);
        // 90 + 292 e^0.31 = 150 MPa at 0.6% strain; the elastic part adds 0.1%.
        assert!((0.005..0.009).contains(&longer) && !torn, "{longer}");
        assert!(stretch(COPPER, 600.0e6).1 && stretch(ALUMINUM, 900.0e6).1);
    }

    #[test]
    fn heat_spreads_expands_and_weakens() {
        // Ends 200 K apart: the middle settles near halfway, a little lower for what it loses to
        // the air (fin theory gives 91 K above the cold end).
        let mut f = MetalFrame::new(COPPER);
        let nodes = f.add_bar(DVec3::ZERO, DVec3::X * 0.4, 8, Section::round(0.02), DVec3::Y);
        f.clamp(nodes[0]);
        f.gravity = Gravity::NONE;
        f.heat_speed = 100.0;
        for i in 0..900 {
            // Slowly enough that the metal is not shocked into yielding.
            f.nodes[nodes[0]].temperature = 293.15 + 200.0 * (i as f64 / 300.0).min(1.0);
            f.nodes[nodes[8]].temperature = 293.15;
            f.wake();
            f.step(1.0 / 60.0, None);
        }
        let middle = f.nodes[nodes[4]].temperature;
        assert!((middle - 384.0).abs() < 6.0, "{middle}");
        let longer = f.nodes[nodes[8]].position.x - 0.4;
        let warm: f64 = f.nodes.windows(2).map(|w| (w[0].temperature + w[1].temperature) / 2.0 - 293.15).sum::<f64>() / 8.0;
        assert!((longer / (17.0e-6 * warm * 0.4) - 1.0).abs() < 0.03, "{longer}");

        // A bar that carries a weight cold gives way at forging heat, and parts when it melts.
        let s = Section::rectangle(0.03, 0.02);
        let sag = |temperature: f64| {
            let (mut f, tip) = cantilever(MILD_STEEL, s);
            for n in &mut f.nodes {
                n.temperature = temperature;
            }
            f.nodes[tip].force = DVec3::Y * -250.0;
            for _ in 0..90 {
                f.step(1.0 / 60.0, None);
            }
            (-f.nodes[tip].position.y, f.elements.iter().any(|e| e.broken))
        };
        assert!(sag(293.15).0 < 0.05);
        assert!(sag(1650.0).0 > 0.3);
        assert!(sag(1890.0).1);
    }

    #[test]
    fn a_falling_ball_dents_each_metal_differently() {
        let dent = |metal: Metal| {
            let mut w = MetalWorld::default();
            let mut f = MetalFrame::new(metal);
            let n = 12;
            let nodes = f.add_sheet(DVec3::new(-0.5, 0.5, -0.5), (DVec3::X, DVec3::Z), (n, n), 0.002);
            for j in 0..=n {
                for i in 0..=n {
                    if i % n == 0 || j % n == 0 {
                        f.clamp(nodes[i + j * (n + 1)]);
                    }
                }
            }
            w.add_frame(f);
            // 57 kg from 1 m: 560 J.
            let ball = Shape::Sphere { radius: 0.12 };
            w.add_body(RigidBody::new(ball, MILD_STEEL, DVec3::new(0.0, 1.62, 0.0), DQuat::IDENTITY));
            for _ in 0..150 {
                w.step(1.0 / 60.0);
                assert!(w.rigid.bodies[0].velocity.length() < 6.0);
            }
            // Take the ball away and let the sheet spring back.
            w.rigid.bodies[0].position.x += 5.0;
            for _ in 0..90 {
                w.step(1.0 / 60.0);
            }
            let f = &w.frames[0];
            let low = f.nodes.iter().map(|n| n.position.y).fold(f64::MAX, f64::min);
            (0.5 - low, f.elements.iter().filter(|e| e.broken).count())
        };
        let (steel, tough, copper) = (dent(MILD_STEEL), dent(crate::material::ALLOY_STEEL), dent(COPPER));
        assert!(copper.0 > 2.0 * steel.0 && steel.0 > tough.0, "{steel:?} {tough:?} {copper:?}");
        assert_eq!(steel.1 + tough.1 + copper.1, 0);
        assert!(dent(CAST_IRON).1 > 10);
    }

    #[test]
    fn metal_carries_the_weight_of_what_rests_on_it() {
        let mut w = MetalWorld::default();
        let mut f = MetalFrame::new(MILD_STEEL);
        let nodes = f.add_bar(DVec3::new(-1.0, 0.5, 0.0), DVec3::new(1.0, 0.5, 0.0), 16, Section::rectangle(0.06, 0.03), DVec3::Y);
        f.clamp(nodes[0]);
        f.clamp(nodes[16]);
        w.add_frame(f);
        let shape = Shape::Cuboid { half: DVec3::splat(0.1) };
        let id = w.add_body(RigidBody::new(shape, MILD_STEEL, DVec3::new(0.0, 0.62, 0.0), DQuat::IDENTITY));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        let b = &w.rigid.bodies[id];
        assert!((b.position.y - 0.61).abs() < 0.01 && b.velocity.length() < 0.05, "{} {}", b.position, b.velocity);
        // Shear next to each clamp is half of the total weight.
        let f = &w.frames[0];
        let p = f.placed(&f.elements[0]);
        let load = f.load(0);
        let shear = (load.bending[0][1] + load.bending[1][1]).abs() / p.length;
        let weight = (b.mass + f.mass() * 15.0 / 16.0) * 9.81;
        assert!((2.0 * shear / weight - 1.0).abs() < 0.05, "{shear} {weight}");
    }
}
