//! Rigid bodies and deformable metal in one scene.

use crate::metal::MetalFrame;
use crate::rigid::{RigidBody, RigidWorld};

/// Everything that moves, collides and bends.
#[derive(Clone, Debug, Default)]
pub struct MetalWorld {
    pub rigid: RigidWorld,
    pub frames: Vec<MetalFrame>,
}

/// Steps per second. Fast enough that a blow is spread over several steps.
const RATE: f64 = 480.0;

impl MetalWorld {
    pub fn add_body(&mut self, body: RigidBody) -> usize {
        self.rigid.add(body)
    }

    pub fn add_frame(&mut self, frame: MetalFrame) -> usize {
        self.frames.push(frame);
        self.frames.len() - 1
    }

    /// Advances by `dt` seconds. Long frames slow the scene down instead of overloading it.
    pub fn step(&mut self, dt: f64) {
        let dt = dt.min(1.0 / 30.0);
        let n = (dt * RATE - 1e-9).ceil().max(1.0) as usize;
        let h = dt / n as f64;
        let floor = self.rigid.floor.then_some(self.rigid.floor_friction);
        for _ in 0..n {
            for frame in &mut self.frames {
                frame.substep(h, &mut self.rigid.bodies, floor);
            }
            self.rigid.substep(h);
        }
    }
}
