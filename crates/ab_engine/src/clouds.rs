//! Clouds from [`ab_physics::Sky`], ready to draw, and a sky that lives on its own thread.

use std::sync::Arc;

use ab_math::Vec3;
use ab_physics::{AirMap, Aloft, Sky, SkyReport, Surface};
use ab_platform::AppContext;
use ab_render::sky::{Atmosphere, CloudVolume, SkySettings};

/// Size of cloud droplets as light sees them, m. Measured: 5.6 (small cumulus) to 11 (stratus)
/// millionths.
pub const DROPLET: f32 = 10e-6;
/// The same for raindrops (estimate).
pub const RAINDROP: f32 = 1e-3;

/// The same for the snow at the top of storms (estimate).
pub const SNOWFLAKE: f32 = 1.2e-4;

/// Light lost per meter to water of `density` kg/m^3 in drops of a radius: each drop blocks twice
/// its cross-section.
pub fn light_lost(density: f32, radius: f32) -> f32 {
    1.5 * density / (1000.0 * radius)
}

/// Packs the droplets and rain of a sky for drawing, with sunlight from the direction `sun`.
pub fn cloud_volume(sky: &Sky, sun: Vec3) -> CloudVolume {
    let [nx, ny, nz] = sky.cells();
    let extent = sky.extent();
    let layer = nx * nz;
    let (dx, dy) = (extent.x / nx as f32, extent.y / ny as f32);
    let sun = sun.normalize_or(Vec3::Y);
    // Sunlight comes in at a slant: from one level to the next it moves this many cells. A sun
    // near the horizon would need rays around the world.
    let up = sun.y.max(0.12);
    let shift = [sun.x / up * dy / dx, sun.z / up * dy / dx];
    let path = dy * (1.0 + (sun.x * sun.x + sun.z * sun.z) / (up * up)).sqrt();

    let mut texels = vec![[0; 4]; layer * ny];
    let mut to_sun = vec![0.0_f32; layer];
    let mut to_sky = vec![0.0_f32; layer];
    let mut above = vec![0.0_f32; layer];
    let mut heights = [f32::INFINITY, 0.0_f32];
    for j in (0..ny).rev() {
        let density = sky.density(j);
        // The model knows only rain. Where it is cold enough, what falls is drawn as snow, which
        // makes the soft white anvil of a storm.
        let snowy = ((263.0 - sky.temperature(j)) / 20.0).clamp(0.0, 1.0);
        let mut lost = vec![0.0; layer];
        let mut seen = false;
        // Light that arrives here left the level above a little toward the sun.
        let (fx, fz) = (shift[0].floor(), shift[1].floor());
        let (tx, tz) = (shift[0] - fx, shift[1] - fz);
        let old = to_sun.clone();
        let wrap = |v: isize, n: usize| v.rem_euclid(n as isize) as usize;
        for k in 0..nz {
            for i in 0..nx {
                let c = i + nx * k;
                let falling = sky.rain()[c + j * layer] * density;
                let snow = light_lost(falling * snowy, SNOWFLAKE);
                let cloud = light_lost(sky.cloud()[c + j * layer] * density, DROPLET) + snow;
                let rain = light_lost(falling * (1.0 - snowy), RAINDROP);
                lost[c] = cloud + rain;
                seen |= cloud > 1e-4 || rain > 1e-5;
                let (x0, z0) = (wrap(i as isize + fx as isize, nx), wrap(k as isize + fz as isize, nz));
                let (x1, z1) = ((x0 + 1) % nx, (z0 + 1) % nz);
                let from = |f: &[f32]| {
                    let row = |z: usize| f[x0 + nx * z] * (1.0 - tx) + f[x1 + nx * z] * tx;
                    row(z0) * (1.0 - tz) + row(z1) * tz
                };
                // Half of the way lies in the level above, half in this one.
                to_sun[c] = from(&old) + 0.5 * path * (from(&above) + lost[c]);
                to_sky[c] += 0.5 * dy * (above[c] + lost[c]);
                texels[c + j * layer] = CloudVolume::texel(cloud, rain, to_sun[c], to_sky[c]);
            }
        }
        if seen {
            heights[0] = heights[0].min((j as f32 - 0.5) * dy);
            heights[1] = heights[1].max((j as f32 + 1.7) * dy);
        }
        above = lost;
    }
    if heights[1] == 0.0 {
        heights = [0.0; 2];
    }
    CloudVolume {
        size: [nx as u32, nz as u32, ny as u32],
        extent,
        offset: sky.offset,
        heights: [heights[0].max(0.0), heights[1].min(extent.y)],
        texels,
    }
}

/// A change to a sky, applied before its next step.
type Change = Box<dyn FnOnce(&mut Worker) + Send>;

/// One moment of a sky.
struct Moment {
    time: f64,
    volume: Arc<CloudVolume>,
    report: SkyReport,
    /// Wind along the ground and its height.
    wind: (Vec<[f32; 2]>, f32),
    air: Arc<AirMap>,
    ground: Vec<Surface>,
}

/// Works out moments one after another.
struct Worker {
    sky: Sky,
    sun: Vec3,
    /// Seconds in the sky between moments.
    stride: f32,
}

impl Worker {
    fn next(&mut self, changes: impl Iterator<Item = Change>) -> Moment {
        for change in changes {
            change(self);
        }
        self.sky.advance(self.stride);
        Moment {
            time: self.sky.time,
            volume: Arc::new(cloud_volume(&self.sky, self.sun)),
            report: self.sky.report(),
            wind: self.sky.ground_wind(),
            air: Arc::new(self.sky.air_map()),
            ground: (0..self.sky.cells()[0] * self.sky.cells()[2]).map(|c| self.sky.surface_of(c)).collect(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct Source {
    moments: std::sync::mpsc::Receiver<Moment>,
    changes: std::sync::mpsc::Sender<Change>,
}

#[cfg(target_arch = "wasm32")]
struct Source {
    worker: Worker,
    changes: Vec<Change>,
}

/// A sky that runs faster than life. On desktop and Android it is computed on its own thread and
/// never holds up the game; if it cannot keep up, clouds slow down. Browsers have one thread, so
/// use a small grid there.
pub struct LiveSky {
    source: Source,
    past: Option<Moment>,
    next: Option<Moment>,
    /// Time in the sky that is on screen now.
    clock: f64,
    /// Seconds in the sky per second.
    pub speed: f64,
    /// Wait for the sky instead of slowing it down, for recordings.
    pub wait: bool,
}

impl LiveSky {
    /// Takes over a sky, lets `settle` seconds pass in it, and runs it at `speed` times life.
    pub fn new(sky: Sky, sun: Vec3, speed: f64, settle: f32) -> Self {
        // About five moments a second.
        let stride = (speed as f32 * 0.2).clamp(1.0, 60.0);
        let mut worker = Worker { sky, sun, stride };
        #[cfg(not(target_arch = "wasm32"))]
        let source = {
            let (send, moments) = std::sync::mpsc::sync_channel(1);
            let (changes, inbox) = std::sync::mpsc::channel::<Change>();
            std::thread::spawn(move || {
                // In short pieces, to stop soon after nobody listens any more.
                let mut left = settle;
                while left > 0.0 {
                    let part = left.min(60.0);
                    worker.sky.advance(part);
                    left -= part;
                    if let Err(std::sync::mpsc::TryRecvError::Disconnected) = inbox.try_recv().map(|c| c(&mut worker)) {
                        return;
                    }
                }
                // The channel holds one moment and then blocks until it is taken.
                while send.send(worker.next(inbox.try_iter())).is_ok() {}
            });
            Source { moments, changes }
        };
        #[cfg(target_arch = "wasm32")]
        let source = {
            worker.sky.advance(settle);
            Source { worker, changes: Vec::new() }
        };
        Self { source, past: None, next: None, clock: 0.0, speed, wait: false }
    }

    fn send(&mut self, change: Change) {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.source.changes.send(change);
        #[cfg(target_arch = "wasm32")]
        self.source.changes.push(change);
    }

    /// Changes the sky, for example its heating, or a bubble of warm air.
    pub fn change(&mut self, change: impl FnOnce(&mut Sky) + Send + 'static) {
        self.send(Box::new(move |w| change(&mut w.sky)));
    }

    /// Moves the sun; clouds follow with their next moment.
    pub fn set_sun(&mut self, sun: Vec3) {
        self.send(Box::new(move |w| w.sun = sun));
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fetch(&mut self) -> Option<Moment> {
        if self.wait {
            self.source.moments.recv().ok()
        } else {
            self.source.moments.try_recv().ok()
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn fetch(&mut self) -> Option<Moment> {
        let changes = std::mem::take(&mut self.source.changes);
        Some(self.source.worker.next(changes.into_iter()))
    }

    /// Lets `dt` seconds of the game pass and puts the clouds on screen. Returns where between the
    /// two latest moments they are, for `SkySettings::blend`, or `None` while the sky settles.
    pub fn update(&mut self, ctx: &mut AppContext, dt: f32) -> Option<f32> {
        self.clock += f64::from(dt) * self.speed;
        let mut changed = false;
        while self.next.as_ref().is_none_or(|n| self.clock >= n.time) || self.past.is_none() {
            let Some(moment) = self.fetch() else {
                if let Some(n) = &self.next {
                    self.clock = self.clock.min(n.time);
                }
                break;
            };
            if self.next.is_none() {
                self.clock = moment.time;
            }
            self.past = self.next.replace(moment);
            changed = true;
        }
        let (Some(past), Some(next)) = (&self.past, &self.next) else { return None };
        if changed {
            ctx.set_clouds(Some([past.volume.clone(), next.volume.clone()]));
        }
        Some((((self.clock - past.time) / (next.time - past.time).max(1e-6)) as f32).clamp(0.0, 1.0))
    }

    /// Wind near the ground below the clouds at a place, m/s, and its height, m; for
    /// [`ab_physics::Wind::follow`]. `None` while the sky settles.
    pub fn ground_wind(&self, x: f32, z: f32) -> Option<(Vec3, f32)> {
        let (a, b) = (self.past.as_ref()?, self.next.as_ref()?);
        let blend = (((self.clock - a.time) / (b.time - a.time).max(1e-6)) as f32).clamp(0.0, 1.0);
        let v = &b.volume;
        let [nx, nz] = [v.size[0] as usize, v.size[1] as usize];
        let offset = |i: usize| a.volume.offset[i] + (v.offset[i] - a.volume.offset[i]) * blend;
        let gx = (x - offset(0)) / v.extent.x * nx as f32 - 0.5;
        let gz = (z - offset(1)) / v.extent.z * nz as f32 - 0.5;
        let (fx, fz) = (gx.floor(), gz.floor());
        let at = |i: i32, k: i32| {
            let c = (fx as i32 + i).rem_euclid(nx as i32) as usize + nx * (fz as i32 + k).rem_euclid(nz as i32) as usize;
            let (p, q) = (a.wind.0[c], b.wind.0[c]);
            Vec3::new(p[0] + (q[0] - p[0]) * blend, 0.0, p[1] + (q[1] - p[1]) * blend)
        };
        let row = |k: i32| at(0, k).lerp(at(1, k), gx - fx);
        Some((row(0).lerp(row(1), gz - fz), b.wind.1))
    }

    /// All the air of the sky now, for [`ab_physics::Wind::follow_sky`]. `None` while it settles.
    pub fn air(&self) -> Option<Aloft> {
        let (a, b) = (self.past.as_ref()?, self.next.as_ref()?);
        let blend = (((self.clock - a.time) / (b.time - a.time).max(1e-6)) as f32).clamp(0.0, 1.0);
        Some(Aloft { past: a.air.clone(), next: b.air.clone(), blend })
    }

    /// Temperature, rain, snow and fog on the ground at a place, m. `None` while the sky settles.
    pub fn surface(&self, x: f32, z: f32) -> Option<Surface> {
        let m = self.next.as_ref()?;
        let v = &m.volume;
        let [nx, nz] = [v.size[0] as usize, v.size[1] as usize];
        let cell = |x: f32, offset: f32, extent: f32, n: usize| ((x - offset) / extent * n as f32).floor().rem_euclid(n as f32) as usize % n;
        m.ground.get(cell(x, v.offset[0], v.extent.x, nx) + nx * cell(z, v.offset[1], v.extent.z, nz)).copied()
    }

    /// Minutes that have passed in the sky.
    pub fn minutes(&self) -> f64 {
        self.clock / 60.0
    }

    pub fn report(&self) -> SkyReport {
        self.next.as_ref().map(|n| n.report).unwrap_or_default()
    }
}

/// Sky settings for the light of `air`.
pub fn sky_settings(air: Atmosphere, blend: f32, time: f32) -> SkySettings {
    SkySettings { air, blend, time, ..SkySettings::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ab_physics::{SkySetup, Sounding};

    fn overcast() -> Sky {
        Sky::new(&SkySetup {
            sounding: Sounding::overcast(),
            cells: [16, 32, 16],
            cell: [150.0, 62.5],
            heating: 0.0,
            moistening: 0.0,
            renewal: 0.0,
            seed: 3,
        })
    }

    #[test]
    fn clouds_dim_the_ground_below_them() {
        let sky = overcast();
        let volume = cloud_volume(&sky, Vec3::Y);
        assert_eq!(volume.texels.len(), 16 * 16 * 32);
        let report = sky.report();
        assert!(volume.heights[0] <= report.base && volume.heights[1] >= report.top, "{:?} {report:?}", volume.heights);
        let (ground, top) = (volume.texels[0], volume.texels[31 * 256]);
        assert!(ground[2] > 128 && ground[2] == ground[3] && top[2] == 0, "{ground:?} {top:?}");
        // The packed depth is the sum over the column.
        let depth: f32 = (0..32).map(|j| light_lost(sky.cloud()[j * 256] * sky.density(j), DROPLET) * 62.5).sum();
        let packed = f32::from(ground[2]) / 255.0;
        let packed = 8.0 * packed / (1.0 - packed);
        assert!((packed / depth - 1.0).abs() < 0.1, "{packed} vs {depth}");
        // A slanting sun shines through more of an even layer.
        let slant = cloud_volume(&sky, Vec3::new(1.0, 1.0, 0.0));
        assert!(slant.texels[0][2] > ground[2]);
    }

    #[test]
    fn a_living_sky_delivers_moments_in_order() {
        let mut worker = Worker { sky: overcast(), sun: Vec3::Y, stride: 10.0 };
        let first = worker.next(std::iter::empty());
        let warm: Change = Box::new(|w: &mut Worker| w.sky.add_bubble(Vec3::new(1000.0, 300.0, 1000.0), Vec3::splat(400.0), 2.0, 0.0));
        let second = worker.next(std::iter::once(warm));
        assert!((second.time - first.time - 10.0).abs() < 0.01);
        assert!(second.report.updraft > first.report.updraft);
    }
}
