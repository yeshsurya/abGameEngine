//! Weather for a place on Earth from a forecast, and rain, snow and lightning to look at.
//!
//! [`Forecast`] turns the answer of Open-Meteo (<https://open-meteo.com>) into the air over a place,
//! from which [`ab_physics::Sky`] grows its clouds. The data are licensed CC BY 4.0, so name the
//! source where you show them. The free service is for non-commercial use only and allows fewer than
//! 10,000 calls a day; games that earn money need a paid plan.
//!
//! Nothing is sent anywhere unless [`LiveWeather::ask`] is called, and that needs the feature
//! `live-weather`.

use std::sync::{Arc, Mutex};

use ab_math::Vec3;
use ab_physics::lightning::Flash;
use ab_physics::Sounding;
use ab_render::pbr_human::{HumanMeshData, SkinnedVertex};
use serde_json::Value;

/// Levels to ask for, hPa.
const LEVELS: [u32; 14] = [1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 200, 150];

#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub name: String,
    /// Degrees north and east.
    pub latitude: f32,
    pub longitude: f32,
}

impl Place {
    pub fn new(name: &str, latitude: f32, longitude: f32) -> Self {
        Self { name: name.to_string(), latitude, longitude }
    }

    /// Address of the forecast for the next `hours`. Only the coordinates are sent, rounded to about
    /// a kilometer.
    pub fn address(&self, hours: u32) -> String {
        let mut wanted: Vec<String> = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m", "cloud_cover", "precipitation"]
            .map(String::from)
            .to_vec();
        for l in LEVELS {
            for what in ["temperature", "relative_humidity", "geopotential_height", "wind_speed", "wind_direction"] {
                wanted.push(format!("{what}_{l}hPa"));
            }
        }
        format!(
            "https://api.open-meteo.com/v1/forecast?latitude={:.2}&longitude={:.2}&forecast_hours={hours}&wind_speed_unit=ms&hourly={}",
            self.latitude,
            self.longitude,
            wanted.join(",")
        )
    }
}

/// One hour of a forecast.
#[derive(Clone, Debug)]
pub struct Hour {
    /// As the service writes it, in universal time.
    pub time: String,
    pub sounding: Sounding,
    /// Air near the ground, K.
    pub temperature: f32,
    /// Share of the sky covered, 0..1, and mm of water per hour, as forecast. The simulated sky finds
    /// its own.
    pub cover: f32,
    pub rain: f32,
}

#[derive(Clone, Debug)]
pub struct Forecast {
    pub hours: Vec<Hour>,
}

/// Wind toward `(x, z)`, east and south, from the direction it comes from in degrees.
fn blows(speed: f32, from: f32) -> [f32; 2] {
    let (sin, cos) = from.to_radians().sin_cos();
    [-speed * sin, speed * cos]
}

impl Forecast {
    /// Reads the answer to [`Place::address`].
    pub fn parse(text: &str) -> Result<Self, String> {
        let all: Value = serde_json::from_str(text).map_err(|e| format!("not a forecast: {e}"))?;
        if all["error"].as_bool() == Some(true) {
            return Err(format!("the service said: {}", all["reason"].as_str().unwrap_or("no reason")));
        }
        let hourly = &all["hourly"];
        let ground = all["elevation"].as_f64().unwrap_or(0.0) as f32;
        let times = hourly["time"].as_array().ok_or("the forecast has no hours")?;
        let mut hours = Vec::new();
        for (i, time) in times.iter().enumerate() {
            let get = |name: &str| hourly[name][i].as_f64().map(|v| v as f32);
            let near = (get("temperature_2m"), get("relative_humidity_2m"), get("surface_pressure"), get("wind_speed_10m"), get("wind_direction_10m"));
            let (Some(t), Some(damp), Some(pressure), Some(speed), Some(from)) = near else { continue };
            let mut readings = vec![(0.0, t + 273.15, damp / 100.0, blows(speed, from))];
            for l in LEVELS {
                let level = |what: &str| get(&format!("{what}_{l}hPa"));
                let row = (level("geopotential_height"), level("temperature"), level("relative_humidity"), level("wind_speed"), level("wind_direction"));
                if let (Some(h), Some(t), Some(damp), Some(speed), Some(from)) = row {
                    // Heights count from the sea; levels below the ground are made up.
                    if h - ground > readings[readings.len() - 1].0 + 30.0 {
                        readings.push((h - ground, t + 273.15, damp / 100.0, blows(speed, from)));
                    }
                }
            }
            if readings.len() < 5 {
                continue;
            }
            hours.push(Hour {
                time: time.as_str().unwrap_or_default().to_string(),
                sounding: Sounding::from_readings(pressure * 100.0, &readings),
                temperature: t + 273.15,
                cover: get("cloud_cover").unwrap_or(0.0) / 100.0,
                rain: get("precipitation").unwrap_or(0.0),
            });
        }
        if hours.is_empty() {
            return Err("the forecast has no complete hour".into());
        }
        Ok(Self { hours })
    }
}

type Answer = Arc<Mutex<Option<Result<Forecast, String>>>>;

/// Asks for forecasts without holding up the game.
#[derive(Default)]
pub struct LiveWeather {
    waiting: Option<Answer>,
}

impl LiveWeather {
    pub fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// Sends the coordinates of a place to Open-Meteo; [`Self::take`] gives the answer once it is
    /// there. Does nothing while an answer is on its way.
    pub fn ask(&mut self, place: &Place) {
        if self.is_waiting() {
            return;
        }
        let answer = Answer::default();
        self.waiting = Some(answer.clone());
        send(place.address(24), answer);
    }

    pub fn take(&mut self) -> Option<Result<Forecast, String>> {
        let found = self.waiting.as_ref()?.lock().ok()?.take()?;
        self.waiting = None;
        Some(found)
    }
}

fn reply(answer: &Answer, found: Result<String, String>) {
    if let Ok(mut slot) = answer.lock() {
        *slot = Some(found.and_then(|text| Forecast::parse(&text)));
    }
}

#[cfg(all(feature = "live-weather", not(target_arch = "wasm32")))]
fn send(address: String, answer: Answer) {
    std::thread::spawn(move || {
        let call = ureq::get(&address).timeout(std::time::Duration::from_secs(20)).call();
        let text = match call {
            Ok(r) | Err(ureq::Error::Status(_, r)) => r.into_string().map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        reply(&answer, text);
    });
}

#[cfg(all(feature = "live-weather", target_arch = "wasm32"))]
fn send(address: String, answer: Answer) {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    async fn load(address: &str) -> Option<String> {
        let window = web_sys::window()?;
        let response = JsFuture::from(window.fetch_with_str(address)).await.ok()?;
        let response: web_sys::Response = response.dyn_into().ok()?;
        JsFuture::from(response.text().ok()?).await.ok()?.as_string()
    }
    wasm_bindgen_futures::spawn_local(async move {
        let text = load(&address).await.ok_or_else(|| "the weather service did not answer".to_string());
        reply(&answer, text);
    });
}

#[cfg(not(feature = "live-weather"))]
fn send(_address: String, answer: Answer) {
    reply(&answer, Err("built without the feature `live-weather`".into()));
}

fn corner(p: Vec3, color: Vec3, normal: Vec3) -> SkinnedVertex {
    SkinnedVertex {
        position: p.to_array(),
        normal: normal.to_array(),
        tangent: [color.x, color.y, color.z, 1.0],
        uv: [0.0; 2],
        joints: [0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

/// Flat strip from `a` to `b` that faces the eye.
fn strip(mesh: &mut HumanMeshData, eye: Vec3, a: Vec3, b: Vec3, width: f32, color: Vec3) {
    let normal = (eye - a).normalize_or(Vec3::Y);
    let side = (b - a).cross(eye - a).normalize_or(Vec3::X) * width * 0.5;
    let base = mesh.vertices.len() as u32;
    mesh.vertices.extend([a - side, a + side, b + side, b - side].map(|p| corner(p, color, normal)));
    mesh.indices.extend([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2].map(|i| base + i));
}

fn never_empty(mut mesh: HumanMeshData) -> HumanMeshData {
    if mesh.indices.is_empty() {
        mesh.vertices.push(corner(Vec3::ZERO, Vec3::ZERO, Vec3::Y));
        mesh.indices.extend([0, 0, 0]);
    }
    mesh
}

/// Rain and snow near the eye, for `HumanMaterial::debug_solid`. `rain` and `snow` are mm of water
/// per hour, `light` is the brightness of the day. `drift` is how far the wind has carried the air
/// and `wind` its speed. Nothing falls through the ground at height zero.
pub fn precipitation_mesh(eye: Vec3, rain: f32, snow: f32, wind: Vec3, drift: Vec3, time: f32, light: f32) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    let random = |i: u32, salt: u32| {
        let mut h = i.wrapping_mul(374_761_393) ^ salt.wrapping_mul(668_265_263);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) & 0xffff) as f32 / 65_536.0
    };
    for (amount, size, speed, flakes) in [(rain, 16.0, 7.0, false), (snow, 14.0, 1.2, true)] {
        // Real air holds ten times as many; these are what one notices.
        let count = if amount < 0.02 { 0 } else { (if flakes { 7000.0 } else { 2200.0 } * amount.sqrt()).min(8000.0) as u32 };
        for i in 0..count {
            let place = Vec3::new(random(i, 1), random(i, 2), random(i, 3)) * size;
            let sway = if flakes { Vec3::new((time * 1.3 + i as f32).sin(), 0.0, (time * 1.1 + 2.0 * i as f32).cos()) * 0.15 } else { Vec3::ZERO };
            let moved = place + drift + Vec3::NEG_Y * speed * (0.8 + 0.4 * random(i, 4)) * time + sway;
            // The box of drops goes along with the eye; each drop wraps around in it.
            let p = eye + (moved - eye + size / 2.0).rem_euclid(Vec3::splat(size)) - size / 2.0;
            if p.y < 0.0 || p.distance_squared(eye) < 0.35 {
                continue;
            }
            if flakes {
                let r = 0.006 + 0.008 * random(i, 5);
                // Eight corners look round at this size.
                let normal = (eye - p).normalize_or(Vec3::Z);
                let side = normal.cross(Vec3::Y).normalize_or(Vec3::X) * r;
                let up = side.cross(normal);
                let base = mesh.vertices.len() as u32;
                let color = Vec3::new(0.93, 0.95, 1.0) * light;
                for n in 0..8 {
                    let (sin, cos) = (n as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                    mesh.vertices.push(corner(p + side * cos + up * sin, color, normal));
                }
                for n in 1..7 {
                    mesh.indices.extend([base, base + n, base + n + 1, base, base + n + 1, base + n]);
                }
            } else {
                // As long as a drop moves while a shutter is open.
                let v = Vec3::NEG_Y * speed + wind;
                strip(&mut mesh, eye, p, p + v * 0.03, 0.004, Vec3::new(0.50, 0.55, 0.60) * light);
            }
        }
    }
    never_empty(mesh)
}

/// Channels of flashes that glow now, for `HumanMaterial::debug_solid`.
pub fn lightning_mesh(eye: Vec3, flashes: &[Flash]) -> HumanMeshData {
    let mut mesh = HumanMeshData { vertices: Vec::new(), indices: Vec::new() };
    for f in flashes {
        let light = f.light();
        if light < 0.03 {
            continue;
        }
        for s in &f.sparks {
            // The glare makes a finger-thick channel look meters wide.
            let far = s.from.distance(eye);
            let width = (0.0016 * far * s.strength.sqrt()).max(3.0 * s.strength);
            strip(&mut mesh, eye, s.from, s.to, width, Vec3::new(0.80, 0.86, 1.0) * (light * s.strength.sqrt()).sqrt());
        }
    }
    never_empty(mesh)
}

/// A summer afternoon by the sea in the tropics, in the form in which the service answers. Made up,
/// not measured, for use without a network.
pub const SAMPLE: &str = include_str!("weather_sample.json");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forecast_becomes_air() {
        let f = Forecast::parse(SAMPLE).expect("sample");
        assert!(f.hours.len() >= 4);
        let s = &f.hours[0].sounding;
        assert!((s.ground_temperature() - f.hours[0].temperature).abs() < 0.1);
        // Heights that follow from temperature and weight agree with those in the data.
        let top = s.levels.last().map_or(0.0, |l| l.height);
        assert!((12_000.0..15_000.0).contains(&top), "{top}");
        assert!(s.levels.windows(2).all(|w| w[1].height > w[0].height && w[1].theta >= w[0].theta - 0.6));
        // Wind from the west blows toward the east.
        assert!(blows(5.0, 270.0)[0] > 4.99 && blows(5.0, 0.0)[1] > 4.99);
    }

    #[test]
    fn refusals_are_passed_on() {
        let no = r#"{"reason":"Daily API request limit exceeded. Please try again tomorrow.","error":true}"#;
        assert!(Forecast::parse(no).is_err_and(|e| e.contains("limit")));
        assert!(Forecast::parse("<html>").is_err());
        assert!(Forecast::parse(r#"{"hourly":{"time":[]}}"#).is_err());
        let address = Place::new("Mumbai", 19.076, 72.878).address(24);
        assert!(address.contains("latitude=19.08&longitude=72.88") && address.contains("wind_speed_500hPa"));
    }

    #[test]
    fn rain_and_snow_fall_around_the_eye() {
        let eye = Vec3::new(100.0, 2.0, -50.0);
        let mesh = precipitation_mesh(eye, 5.0, 0.0, Vec3::X, Vec3::X * 30.0, 12.0, 1.0);
        assert!(mesh.vertices.len() > 4000);
        assert!(mesh.vertices.iter().all(|v| Vec3::from(v.position).distance(eye) < 16.0));
        assert_eq!(precipitation_mesh(eye, 0.0, 0.0, Vec3::X, Vec3::ZERO, 1.0, 1.0).indices.len(), 3);
    }
}
