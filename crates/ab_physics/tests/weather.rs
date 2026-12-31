//! What the weather outside does to a sky: snow, fog, sea breeze and changing air.

use ab_physics::sun::{turning, Ground};
use ab_physics::{Climate, Outlook, Sky, SkySetup, Sounding};

fn setup(sounding: Sounding, cells: [usize; 3], cell: [f32; 2]) -> SkySetup {
    SkySetup { sounding, cells, cell, heating: 0.0, moistening: 0.0, renewal: 0.0, seed: 7 }
}

fn mean(sky: &Sky, what: impl Fn(ab_physics::Surface) -> f32) -> f32 {
    let [nx, _, nz] = sky.cells();
    (0..nx * nz).map(|c| what(sky.surface_of(c))).sum::<f32>() / (nx * nz) as f32
}

/// Twelve hours below a low that lifts the air by 5 cm/s.
fn below_a_low(ground: f32) -> Sky {
    let climate = Climate { temperature: ground, humidity: 0.9, latitude: 50.0 };
    let air = Outlook { pressure: 99_500.0, lift: 0.05, ..Default::default() };
    let mut sky = Sky::new(&setup(air.sounding(climate), [16, 40, 16], [1000.0, 300.0]));
    sky.lift = air.lift;
    sky.advance(12.0 * 3600.0);
    sky
}

#[test]
fn lows_bring_snow_in_winter_and_rain_in_summer() {
    let cold = below_a_low(268.0);
    let (snow, all) = (cold.snow.iter().sum::<f32>() / 256.0, cold.puddles.iter().sum::<f32>() / 256.0);
    println!("cold: {all} mm, {snow} as snow");
    // A few mm of water, which is a few cm of fresh snow.
    assert!((1.0..25.0).contains(&snow) && snow > 0.98 * all, "{snow} {all}");
    let warm = below_a_low(290.0);
    let (snow, all) = (warm.snow.iter().sum::<f32>() / 256.0, warm.puddles.iter().sum::<f32>() / 256.0);
    println!("warm: {all} mm, {snow} as snow");
    assert!((3.0..60.0).contains(&all) && snow < 0.01, "{snow} {all}");
}

#[test]
fn fog_forms_in_a_clear_damp_night_and_the_sun_clears_it() {
    let calm = |h, t, r| (h, t, r, [0.5, 0.0]);
    let air = Sounding::from_readings(101_500.0, &[calm(0.0, 283.0, 0.93), calm(150.0, 282.5, 0.85), calm(600.0, 281.0, 0.5), calm(2000.0, 274.0, 0.3)]);
    let mut sky = Sky::new(&setup(air, [16, 30, 16], [60.0, 20.0]));
    let see = |sky: &Sky| mean(sky, |s| s.visibility().min(40_000.0));
    assert!(see(&sky) > 10_000.0);
    (sky.heating, sky.moistening) = Ground::GRASS.gives(-0.4, 0.0);
    sky.advance(5.0 * 3600.0);
    let foggy = see(&sky);
    println!("night: {foggy} m");
    // Fog is what one cannot see a kilometer through.
    assert!(foggy < 1000.0, "{foggy}");
    (sky.heating, sky.moistening) = Ground::GRASS.gives(0.4, 0.3);
    sky.advance(3.0 * 3600.0);
    println!("morning: {} m", see(&sky));
    assert!(see(&sky) > 5000.0);
}

#[test]
fn land_beside_water_makes_a_sea_breeze() {
    let even = |h: f32| (h, 293.0 - 6.0e-3 * h, 0.4, [0.0, 0.0]);
    let air = Sounding::from_readings(101_300.0, &[even(0.0), even(1500.0), even(6000.0)]);
    let mut sky = Sky::new(&setup(air, [128, 40, 1], [500.0, 100.0]));
    // Land in the middle half.
    sky.shape_ground(|x, _| if (16_000.0..48_000.0).contains(&x) { 1.0 } else { 0.0 });
    sky.heating = 0.18;
    sky.advance(4.0 * 3600.0);
    let (wind, _) = sky.ground_wind();
    let near = |i: usize| (i - 6..i + 6).map(|i| wind[i][0]).sum::<f32>() / 12.0;
    let (west, east) = (near(34), near(94));
    println!("west coast {west}, east coast {east} m/s");
    // Real ones blow at 2 to 8 m/s.
    assert!((1.5..9.0).contains(&west) && (-9.0..-1.5).contains(&east), "{west} {east}");
}

#[test]
fn other_air_moves_in_and_the_earth_turns_the_wind() {
    let mut sky = Sky::new(&setup(Sounding::overcast(), [8, 24, 8], [200.0, 100.0]));
    let next = Climate { temperature: 275.0, humidity: 0.5, latitude: 50.0 };
    let air = Outlook { pressure: 101_500.0, low_wind: [9.0, 0.0], high_wind: [9.0, 0.0], ..Default::default() }.sounding(next);
    sky.steer(&air, 3600.0);
    sky.advance(5.0 * 3600.0);
    let t = mean(&sky, |s| s.temperature);
    assert!((t - 275.0).abs() < 1.5, "{t}");
    let (wind, _) = sky.ground_wind();
    assert!((wind[0][0] - 9.0).abs() < 0.5, "{:?}", wind[0]);

    // Wind that pressure does not balance goes around once in 2 pi / turning, to the right.
    let still = Outlook { pressure: 101_500.0, ..Default::default() }.sounding(next);
    sky.steer(&still, 1e9);
    sky.turning = turning(50.0);
    sky.advance(std::f32::consts::FRAC_PI_2 / sky.turning);
    let (wind, _) = sky.ground_wind();
    // From toward the east to toward the south.
    assert!((wind[0][1] - 9.0).abs() < 0.9 && wind[0][0].abs() < 0.9, "{:?}", wind[0]);
}
