//! How leaves turn light, air and water into sugar.
//!
//! A leaf works as fast as the slower of two things allows: the enzyme that binds carbon dioxide
//! (Rubisco), or the light that drives it (Farquhar, von Caemmerer & Berry 1980). Its pores open as
//! far as pays for the water they lose (Medlyn et al. 2011). A crown is worked out in layers, each with
//! leaves in the sun and leaves in the shade (after de Pury & Farquhar 1997), through the hours of a day.
//!
//! Sources of the numbers:
//! - Rubisco's constants at 25 C and how they change with warmth: Bernacchi et al. (2001).
//! - Electron transport is 1.67 times Rubisco's rate; warmth speeds them up by 50 and 65 kJ/mol, and they are
//!   fastest at 33 and 40 C: averages of Medlyn et al. (2002).
//! - How freely pores open (`thirst`): 5.25 for grass, 4.45 for broad leaves that fall, 2.35 for
//!   needles, from Lin et al. (2015).
//! - `rubisco` of each kind of plant follows Kattge et al. (2009), from memory.
//! - Layering, and what drought does to pores and enzymes, use common values and estimates.
//!
//! A leaf is taken to be as warm as the air.

use crate::season::Day;

/// Gas constant, J/(mol K).
const R: f32 = 8.314;
const ROOM: f32 = 298.15;
/// Micromoles of usable light in a joule of it.
const PHOTONS: f32 = 4.57;
/// Share of sunlight that plants can use.
const USABLE: f32 = 0.48;
/// Oxygen in air, mmol/mol.
const OXYGEN: f32 = 209.0;
/// Grams of carbon in a micromole of it.
const CARBON: f32 = 12.011e-6;

/// What a kind of leaf can do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaf {
    /// Most carbon dioxide that Rubisco binds at 25 C, umol per m^2 and second, in leaves at the top.
    pub rubisco: f32,
    /// How freely the pores spend water for carbon, kPa^0.5.
    pub thirst: f32,
    /// Needles stand in clumps that let light past: share of leaves that count, 0..1.
    pub clump: f32,
}

impl Leaf {
    pub const GRASS: Self = Self { rubisco: 78.2, thirst: 5.25, clump: 1.0 };
    pub const BROAD: Self = Self { rubisco: 57.7, thirst: 4.45, clump: 0.9 };
    pub const NEEDLE: Self = Self { rubisco: 62.5, thirst: 2.35, clump: 0.6 };
}

/// Air and light at a leaf.
#[derive(Clone, Copy, Debug)]
pub struct Around {
    /// K.
    pub temperature: f32,
    /// Usable light that the leaf takes in, umol per m^2 and second.
    pub light: f32,
    /// Vapor that the air could still take up, kPa.
    pub dryness: f32,
    /// Carbon dioxide, parts per million.
    pub carbon: f32,
}

/// What passes through a square meter of leaf in a second.
#[derive(Clone, Copy, Debug, Default)]
pub struct Exchange {
    /// Carbon dioxide bound, umol.
    pub gross: f32,
    /// Breathed out again, umol.
    pub breath: f32,
    /// Water lost, mmol.
    pub water: f32,
    /// Carbon dioxide inside the leaf, parts per million.
    pub inside: f32,
}

impl Exchange {
    pub fn net(&self) -> f32 {
        self.gross - self.breath
    }
}

/// Speed-up by warmth, 1 at 25 C, for `energy` in kJ/mol.
fn faster(energy: f32, t: f32) -> f32 {
    (energy * 1000.0 * (t - ROOM) / (ROOM * R * t)).exp()
}

/// The same for things that heat breaks, with the temperature where they are fastest.
fn peaked(energy: f32, best: f32, t: f32) -> f32 {
    const BREAK: f32 = 200.0;
    let f = |t: f32| {
        let x = 1000.0 * (t - best) / (R * t * best);
        BREAK * (energy * x).exp() / (BREAK - energy * (1.0 - (BREAK * x).exp()))
    };
    f(t) / f(ROOM)
}

/// Vapor that air can hold, kPa.
pub fn vapor_room(temperature: f32) -> f32 {
    let c = temperature - 273.15;
    0.6108 * (17.27 * c / (c + 237.3)).exp()
}

impl Leaf {
    /// Carbon and water of a leaf. `ease` is how freely roots drink, 0..1.
    pub fn exchange(&self, around: &Around, ease: f32) -> Exchange {
        let t = around.temperature;
        // Thirst shuts the pores and slows the enzyme.
        let ease = ease.clamp(0.02, 1.0);
        let thirst = self.thirst * ease;
        let rubisco = self.rubisco * (0.25 + 0.75 * ease);
        let bind = rubisco * peaked(65.0, 313.15, t);
        let carry = 1.67 * rubisco * peaked(50.0, 306.15, t);
        let breath = 0.015 * rubisco * faster(43.39, t);
        let kc = 404.9 * faster(79.43, t);
        let ko = 278.4 * faster(36.38, t);
        // Where the light just makes up for what oxygen undoes.
        let even = 42.75 * faster(37.83, t);

        let dry = around.dryness.max(0.05).sqrt();
        let inside = around.carbon * thirst / (thirst + dry);
        // Light drives electrons, less and less well the more there is.
        let (i, bend) = (0.3 * around.light, 0.9);
        let sum = i + carry;
        let flow = (sum - (sum * sum - 4.0 * bend * i * carry).max(0.0).sqrt()) / (2.0 * bend);
        let by_rubisco = bind * (inside - even) / (inside + kc * (1.0 + OXYGEN / ko));
        let by_light = 0.25 * flow * (inside - even) / (inside + 2.0 * even);
        let gross = by_rubisco.min(by_light).max(0.0);
        // Pores as open as this flow of carbon needs, in mol per m^2 and second.
        let open = 1.6 * (1.0 + thirst / dry) * (gross - breath).max(0.0) / around.carbon;
        Exchange { gross, breath, water: open * around.dryness / 101.3 * 1000.0, inside }
    }
}

/// What a stand of leaves makes of a day, for a square meter of ground.
#[derive(Clone, Copy, Debug, Default)]
pub struct Harvest {
    /// Carbon bound, g.
    pub gross: f32,
    /// Carbon that the leaves breathed out, day and night, g.
    pub breath: f32,
    /// Water lost through pores, mm.
    pub water: f32,
}

/// Points and weights to add up over the depth of a crown.
const DEPTHS: [(f32, f32); 5] = [(0.0469, 0.1185), (0.2308, 0.2393), (0.5, 0.2844), (0.7692, 0.2393), (0.9531, 0.1185)];
const HOURS: usize = 10;
/// Today's air.
pub const CARBON_DIOXIDE: f32 = 420.0;

/// Leaves of `area` m^2 over each square meter of ground through a day. `ease` is how freely roots drink
/// and `fit` how ready the leaves are after cold, both 0..1.
pub fn day_of_leaves(leaf: &Leaf, area: f32, day: &Day, ease: f32, fit: f32) -> Harvest {
    let mut out = Harvest::default();
    if area <= 1e-3 {
        return out;
    }
    let leaf = Leaf { rubisco: leaf.rubisco * fit, ..*leaf };
    let coldest = day.coldest();
    let vapor = vapor_room(coldest);
    let swing = day.temperature - coldest;
    let seconds = day.length * 3600.0 / HOURS as f32;
    // How much of the leaves' power sits at a depth: more at the top, where the light is.
    let power = |x: f32| (-0.7 * x).exp();
    let total: f32 = DEPTHS.iter().map(|(x, w)| w * power(*x)).sum();
    for h in 0..HOURS {
        if day.length <= 0.0 || day.sunlight <= 0.0 {
            break;
        }
        let part = (h as f32 + 0.5) / HOURS as f32;
        let arc = (std::f32::consts::PI * part).sin();
        let up = (day.noon * arc).max(0.03);
        // Sunlight follows the height of the sun, W/m^2.
        let sun = day.sunlight * 1e6 * arc * std::f32::consts::FRAC_PI_2 / (day.length * 3600.0);
        // Warmest in the afternoon.
        let t = day.temperature + swing * (std::f32::consts::PI * (part * 0.85 - 0.15)).sin();
        let dryness = (vapor_room(t) - vapor).max(0.05);
        let usable = sun * USABLE * PHOTONS;
        let hazy = scattered(sun / (1361.0 * up));
        let (beam, sky) = (usable * (1.0 - hazy), usable * hazy);
        // Leaves that point every way, 15 % of light thrown on by each.
        let kb = (0.5 / up).min(6.0) * leaf.clump;
        let (kb2, kd2) = (kb * 0.85_f32.sqrt(), 0.72 * leaf.clump * 0.85_f32.sqrt());
        for (x, w) in DEPTHS {
            let above = x * area;
            let lit = (-kb * above).exp();
            let shade = sky * 0.96 * kd2 * (-kd2 * above).exp()
                + (beam * (0.96 * kb2 * (-kb2 * above).exp() - 0.85 * kb * lit)).max(0.0);
            let here = Leaf { rubisco: leaf.rubisco * power(x), ..leaf };
            let air = Around { temperature: t, light: 0.0, dryness, carbon: CARBON_DIOXIDE };
            for (share, light) in [(lit, shade + beam * 0.85 * kb), (1.0 - lit, shade)] {
                let e = here.exchange(&Around { light, ..air }, ease);
                let m = share * w * area * seconds;
                out.gross += e.gross * m * CARBON;
                out.breath += e.breath * m * CARBON;
                out.water += e.water * m * 18.0e-6;
            }
        }
    }
    // By night leaves only breathe.
    let night = (24.0 - day.length).max(0.0) * 3600.0;
    let ease = ease.clamp(0.02, 1.0);
    out.breath += 0.015 * leaf.rubisco * (0.25 + 0.75 * ease) * faster(43.39, day.temperature - 0.6 * swing) * total * area * night * CARBON;
    out
}

/// Share of light that comes from the whole sky and not from the sun, by how clear the air is
/// (Erbs, Klein & Duffie 1982).
fn scattered(clear: f32) -> f32 {
    let k = clear.clamp(0.0, 1.0);
    if k <= 0.22 {
        1.0 - 0.09 * k
    } else if k <= 0.80 {
        0.9511 - 0.1604 * k + 4.388 * k * k - 16.638 * k.powi(3) + 12.336 * k.powi(4)
    } else {
        0.165
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINE: Around = Around { temperature: 298.15, light: 1500.0, dryness: 1.0, carbon: 420.0 };

    #[test]
    fn a_leaf_in_the_sun_works_like_measured_ones() {
        let e = Leaf::BROAD.exchange(&FINE, 1.0);
        println!("{e:?}");
        // Sunlit leaves of temperate trees bind some 8 to 20 umol; the air inside holds 0.7 to 0.85 of
        // the carbon dioxide outside.
        assert!((8.0..20.0).contains(&e.net()) && (0.7..0.87).contains(&(e.inside / 420.0)));
        // Needles spend less water on each bit of carbon.
        let n = Leaf::NEEDLE.exchange(&FINE, 1.0);
        assert!(n.net() / n.water > 1.3 * e.net() / e.water);
        // In the dark it only breathes.
        let night = Leaf::BROAD.exchange(&Around { light: 0.0, ..FINE }, 1.0);
        assert!(night.net() < 0.0 && night.water == 0.0);
    }

    #[test]
    fn light_carbon_warmth_and_drought_act_as_they_should() {
        let net = |a: Around, ease| Leaf::BROAD.exchange(&a, ease).net();
        // Twice the light brings little more once there is plenty.
        assert!(net(Around { light: 200.0, ..FINE }, 1.0) > 1.5 * net(Around { light: 100.0, ..FINE }, 1.0));
        assert!(net(Around { light: 3000.0, ..FINE }, 1.0) < 1.05 * net(FINE, 1.0));
        // More carbon dioxide feeds the leaf and saves its water.
        let (now, rich) = (Leaf::BROAD.exchange(&FINE, 1.0), Leaf::BROAD.exchange(&Around { carbon: 700.0, ..FINE }, 1.0));
        assert!(rich.net() > 1.15 * now.net() && rich.water < now.water);
        // Best between 18 and 32 C, and poor near freezing and in great heat.
        let at = |c: f32| net(Around { temperature: 273.15 + c, ..FINE }, 1.0);
        let best = (0..45).max_by(|a, b| at(*a as f32).total_cmp(&at(*b as f32))).unwrap();
        println!("best at {best} C");
        assert!((18..=32).contains(&best) && at(2.0) < 0.6 * at(best as f32) && at(44.0) < 0.5 * at(best as f32));
        let dry = Leaf::BROAD.exchange(&FINE, 0.2);
        assert!(dry.net() < 0.7 * now.net() && dry.water < 0.4 * now.water);
    }
}
