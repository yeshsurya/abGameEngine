//! Rigid bodies, deformable metal and water in one scene.

use ab_math::gravity::world_gravity::EARTH;
use ab_math::{DVec3, Gravity};

use crate::ground::Ground;
use crate::lava::Lava;
use crate::metal::MetalFrame;
use crate::rigid::{RigidBody, RigidWorld};
use crate::sea::Sea;
use crate::water::{Push, Water};
use crate::wind::Wind;
use crate::wing::Wing;
use crate::air::{blow, Gusts, DRY};

/// Everything that moves, collides, bends and flows.
#[derive(Clone, Debug, Default)]
pub struct PhysicsWorld {
    pub rigid: RigidWorld,
    pub frames: Vec<MetalFrame>,
    /// Tanks and pools. Rigid bodies float in them; metal frames do not feel water yet.
    pub waters: Vec<Water>,
    pub sea: Option<Sea>,
    /// Soil that bodies sink into. Turn the floor of `rigid` off, or place it below.
    pub ground: Option<Ground>,
    /// Lava on the ground.
    pub lava: Option<Lava>,
    /// Air that moves and slows things. Without it they move as in a vacuum.
    pub wind: Option<Wind>,
    /// Wings of bodies. The air then acts on a winged body through its wings alone.
    pub wings: Vec<Wing>,
    /// Gravity that was last passed on.
    shared: Gravity,
    gusts: Gusts,
    pushes: Vec<Push>,
}

/// Name from before the engine had water.
pub type MetalWorld = PhysicsWorld;

/// Steps per second. Fast enough that a blow is spread over several steps.
const RATE: f64 = 480.0;

impl PhysicsWorld {
    /// Empty scene on open sea, without a floor.
    pub fn with_sea(sea: Sea) -> Self {
        let mut world = Self { sea: Some(sea), ..Default::default() };
        world.rigid.floor = false;
        world
    }

    /// Scene on flat ground with this wind.
    pub fn with_wind(wind: Wind) -> Self {
        Self { wind: Some(wind), ..Default::default() }
    }

    /// Scene on soft ground.
    pub fn with_ground(ground: Ground) -> Self {
        let mut world = Self { ground: Some(ground), ..Default::default() };
        world.rigid.floor = false;
        world
    }

    pub fn add_body(&mut self, body: RigidBody) -> usize {
        self.rigid.add(body)
    }

    pub fn add_frame(&mut self, frame: MetalFrame) -> usize {
        self.frames.push(frame);
        self.frames.len() - 1
    }

    pub fn add_water(&mut self, water: Water) -> usize {
        self.waters.push(water);
        self.waters.len() - 1
    }

    /// Force of water in tanks on a body in the last step, N.
    pub fn push_on(&self, body: usize) -> DVec3 {
        self.pushes.get(body).map_or(DVec3::ZERO, |p| p.force)
    }

    /// Sets the gravity of everything: bodies, metal, tanks and the sea.
    pub fn set_gravity(&mut self, gravity: impl Into<Gravity>) {
        self.rigid.gravity = gravity.into();
        self.share_gravity();
    }

    /// Passes gravity on to what still has that of the Earth or the one shared before.
    fn share_gravity(&mut self) {
        let now = &self.rigid.gravity;
        if *now == Gravity::EARTH && self.shared == Gravity::EARTH {
            return;
        }
        for frame in &mut self.frames {
            if frame.gravity != *now && (frame.gravity == self.shared || frame.gravity == Gravity::EARTH) {
                frame.gravity = now.clone();
                frame.wake();
            }
        }
        let old = self.shared.clone();
        for water in &mut self.waters {
            // Water in a tank falls one way; the middle of the tank decides.
            let middle = water.middle();
            let [here, before] = [now, &old].map(|g| g.at(middle).as_vec3());
            if water.gravity == before || water.gravity == Gravity::EARTH.even.as_vec3() {
                water.gravity = here;
            }
        }
        if let Some(sea) = &mut self.sea {
            sea.set_gravity(-now.at(DVec3::Y * sea.level).y);
        }
        if self.shared != *now {
            self.shared = now.clone();
        }
    }

    /// Advances by `dt` seconds. Long frames slow the scene down instead of overloading it.
    pub fn step(&mut self, dt: f64) {
        let dt = dt.min(1.0 / 30.0);
        self.share_gravity();
        let gravity = self.rigid.gravity.clone();
        // Water moves in fewer, larger steps than solids.
        let parts = self.waters.iter().map(|w| w.steps_for(dt)).max().unwrap_or(1);
        let n = ((dt * RATE / parts as f64 - 1e-9).ceil().max(1.0)) as usize;
        let h = dt / (n * parts) as f64;
        let floor = self.rigid.floor.then_some(self.rigid.floor_friction);
        let part = dt / parts as f64;
        if !self.waters.is_empty() {
            let falling = Push { other: (self.rigid.gravity.even, DVec3::ZERO), ..Default::default() };
            self.pushes.resize(self.rigid.bodies.len(), falling);
        }
        if let Some(wind) = &mut self.wind {
            wind.step(dt, &self.rigid.bodies);
            for frame in &mut self.frames {
                frame.feel(wind);
            }
        }
        let pull = gravity.at(DVec3::ZERO).length();
        if let Some(ground) = &mut self.ground {
            ground.step(dt as f32);
            if let Some(lava) = &mut self.lava {
                lava.step(dt as f32, ground);
            }
            ground.meet(&mut self.rigid.bodies);
        }
        for _ in 0..parts {
            let before = self.press(part);
            for k in 0..n {
                for (b, push) in self.rigid.bodies.iter_mut().zip(&self.pushes) {
                    if !b.is_asleep() && !b.is_fixed() {
                        let (v, w) = b.response(push.force * h, push.twist * h);
                        b.velocity += v;
                        b.spin += w;
                    }
                }
                for frame in &mut self.frames {
                    frame.substep(h, &mut self.rigid.bodies, floor);
                }
                if let Some(sea) = &mut self.sea {
                    sea.carry(h, k % 4 == 0, &mut self.rigid.bodies);
                }
                if let Some(ground) = &mut self.ground {
                    if let Some(lava) = &self.lava {
                        lava.carry(h, pull, ground, &mut self.rigid.bodies);
                    }
                    ground.carry(h, pull, &mut self.rigid.bodies);
                }
                if let Some(wind) = &self.wind {
                    if k % 4 == 0 || self.gusts.at.len() != self.rigid.bodies.len() {
                        self.gusts.look(wind, &self.rigid.bodies);
                    }
                    for w in &self.wings {
                        let b = &mut self.rigid.bodies[w.body];
                        let (force, twist) = w.force(b, self.gusts.at[w.body]);
                        let (v, spin) = b.response(force * h, twist * h);
                        b.wake();
                        b.velocity += v;
                        b.spin += spin;
                    }
                    for (i, b) in self.rigid.bodies.iter_mut().enumerate() {
                        if self.wings.iter().any(|w| w.body == i) {
                            continue;
                        }
                        let surface = self.sea.as_ref().and_then(|s| s.surface_near(i)).unwrap_or(DRY);
                        let surface = self.waters.iter().filter_map(|w| w.surface_near(b.position)).fold(surface, f64::max);
                        blow(b, self.gusts.at[i], surface, gravity.at(b.position), h);
                    }
                }
                self.rigid.substep(h);
            }
            for water in &mut self.waters {
                water.flow(part as f32, &self.rigid.bodies);
            }
            // What other things did to each body in this step is the best guess for the next. A blow
            // is over by then, so only gravity counts after one.
            let most = 3.0 * EARTH;
            for ((b, push), (v, w)) in self.rigid.bodies.iter().zip(&mut self.pushes).zip(before) {
                let (dv, dw) = b.response(push.force, push.twist);
                let other = ((b.velocity - v) / part - dv, (b.spin - w) / part - dw);
                let steady = other.0.length() < most && other.1.length() * b.reach() < most;
                push.other = if steady { other } else { (gravity.at(b.position), DVec3::ZERO) };
            }
        }
    }

    /// Finds how water pushes each body for the next `dt` seconds. Returns their speed and spin.
    fn press(&mut self, dt: f64) -> Vec<(DVec3, DVec3)> {
        let old: Vec<DVec3> = self.pushes.iter().map(|p| p.force).collect();
        for p in &mut self.pushes {
            (p.force, p.twist) = (DVec3::ZERO, DVec3::ZERO);
        }
        for water in &mut self.waters {
            water.press_on(dt as f32, &self.rigid.bodies, &mut self.pushes);
        }
        for ((b, p), old) in self.rigid.bodies.iter_mut().zip(&self.pushes).zip(old) {
            if b.is_asleep() && (p.force - old).length() > 0.05 * b.mass * self.rigid.gravity.at(b.position).length() {
                b.wake();
            }
        }
        self.rigid.bodies.iter().map(|b| (b.velocity, b.spin)).collect()
    }
}
