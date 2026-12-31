//! Properties of five metals.
//!
//! Sources:
//! - Flow stress (`A`, `B`, `n`, `C`, `m`), density, specific heat and melting temperature: Johnson
//!   & Cook (1983), "A Constitutive Model and Data for Metals Subjected to Large Strains, High
//!   Strain Rates and High Temperatures".
//! - Fracture strain (`D1`..`D5`) of 4340 steel and copper: Johnson & Cook (1985), *Eng. Fract.
//!   Mech.* 21; the 2024 aluminum set is the one commonly quoted with that model.
//! - Gray iron, ASTM class 30: MatWeb data sheet.
//! - Sliding friction: handbook values for clean, dry surfaces.
//!
//! Values marked "estimate" have no source above: conductivity and expansion are typical handbook
//! figures, and the mild steel fracture strain and all bounciness values are judgment.

/// Kelvin; 20 degrees Celsius.
pub const ROOM_TEMPERATURE: f64 = 293.15;
/// Most solids start to glow visibly at 525 degrees Celsius (Draper point).
pub const GLOW_TEMPERATURE: f64 = 798.0;
/// Share of plastic work that turns into heat (Taylor-Quinney coefficient).
pub const WORK_TO_HEAT: f64 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalKind {
    MildSteel,
    AlloySteel,
    Aluminum,
    Copper,
    CastIron,
    /// See [`crate::wood`].
    Wood,
}

/// How a metal gives way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    /// Stretches first: Johnson-Cook fracture constants `D1..D5`.
    Ductile([f64; 5]),
    /// Snaps at a stress, Pa.
    Brittle { tension: f64, compression: f64 },
}

/// SI units throughout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metal {
    pub kind: MetalKind,
    pub name: &'static str,
    /// kg/m^3.
    pub density: f64,
    /// Young's modulus, Pa.
    pub stiffness: f64,
    pub poisson: f64,
    /// Yield stress at room temperature, Pa.
    pub yield_stress: f64,
    /// Hardening factor, Pa, and exponent.
    pub hardening: (f64, f64),
    /// Strengthening with strain rate.
    pub rate: f64,
    /// Thermal softening exponent.
    pub softening: f64,
    /// J/(kg K).
    pub specific_heat: f64,
    /// W/(m K).
    pub conductivity: f64,
    /// 1/K.
    pub expansion: f64,
    /// K.
    pub melting: f64,
    pub failure: Failure,
    pub bounce: f64,
    /// Linear reflectance for rendering.
    pub color: [f32; 3],
}

const MPA: f64 = 1.0e6;
const GPA: f64 = 1.0e9;

/// 1006 low-carbon steel.
pub const MILD_STEEL: Metal = Metal {
    kind: MetalKind::MildSteel,
    name: "Mild steel",
    density: 7890.0,
    stiffness: 200.0 * GPA,
    poisson: 0.29,
    yield_stress: 350.0 * MPA,
    hardening: (275.0 * MPA, 0.36),
    rate: 0.022,
    softening: 1.0,
    specific_heat: 452.0,
    conductivity: 65.0,
    expansion: 12.0e-6,
    melting: 1811.0,
    failure: Failure::Ductile([1.0, 0.0, 0.0, 0.0, 0.6]),
    bounce: 0.35,
    color: [0.56, 0.57, 0.58],
};

/// 4340 chromium-nickel steel, hardened: axles, landing gear, armor.
pub const ALLOY_STEEL: Metal = Metal {
    kind: MetalKind::AlloySteel,
    name: "4340 alloy steel",
    density: 7830.0,
    stiffness: 200.0 * GPA,
    poisson: 0.29,
    yield_stress: 792.0 * MPA,
    hardening: (510.0 * MPA, 0.26),
    rate: 0.014,
    softening: 1.03,
    specific_heat: 477.0,
    conductivity: 44.0,
    expansion: 12.3e-6,
    melting: 1793.0,
    failure: Failure::Ductile([0.05, 3.44, -2.12, 0.002, 0.61]),
    bounce: 0.5,
    color: [0.40, 0.41, 0.43],
};

/// 2024-T351 aircraft aluminum.
pub const ALUMINUM: Metal = Metal {
    kind: MetalKind::Aluminum,
    name: "2024 aluminum",
    density: 2780.0,
    stiffness: 73.1 * GPA,
    poisson: 0.33,
    yield_stress: 265.0 * MPA,
    hardening: (426.0 * MPA, 0.34),
    rate: 0.015,
    softening: 1.0,
    specific_heat: 875.0,
    conductivity: 121.0,
    expansion: 22.9e-6,
    melting: 775.0,
    failure: Failure::Ductile([0.13, 0.13, -1.5, 0.011, 0.0]),
    bounce: 0.35,
    color: [0.80, 0.81, 0.82],
};

/// Oxygen-free copper.
pub const COPPER: Metal = Metal {
    kind: MetalKind::Copper,
    name: "Copper",
    density: 8960.0,
    stiffness: 129.8 * GPA,
    poisson: 0.34,
    yield_stress: 90.0 * MPA,
    hardening: (292.0 * MPA, 0.31),
    rate: 0.025,
    softening: 1.09,
    specific_heat: 383.0,
    conductivity: 390.0,
    expansion: 17.0e-6,
    melting: 1356.0,
    failure: Failure::Ductile([0.54, 4.89, -3.03, 0.014, 1.12]),
    bounce: 0.25,
    color: [0.93, 0.54, 0.38],
};

/// Gray iron, ASTM class 30: machine beds, pans, old columns.
pub const CAST_IRON: Metal = Metal {
    kind: MetalKind::CastIron,
    name: "Gray cast iron",
    density: 7150.0,
    // Middle of the data sheet's 90 to 113 GPa.
    stiffness: 101.0 * GPA,
    poisson: 0.29,
    // It breaks before it yields; this only limits crushing.
    yield_stress: 752.0 * MPA,
    hardening: (0.0, 1.0),
    rate: 0.0,
    softening: 1.0,
    specific_heat: 460.0,
    conductivity: 50.0,
    expansion: 11.0e-6,
    melting: 1450.0,
    failure: Failure::Brittle {
        tension: 214.0 * MPA,
        compression: 752.0 * MPA,
    },
    bounce: 0.3,
    color: [0.23, 0.23, 0.24],
};

pub const METALS: [Metal; 5] = [MILD_STEEL, ALLOY_STEEL, ALUMINUM, COPPER, CAST_IRON];

impl Metal {
    pub fn shear_stiffness(&self) -> f64 {
        self.stiffness / (2.0 * (1.0 + self.poisson))
    }

    /// 0 at room temperature, 1 when molten.
    pub fn heat_fraction(&self, temperature: f64) -> f64 {
        ((temperature - ROOM_TEMPERATURE) / (self.melting - ROOM_TEMPERATURE)).clamp(0.0, 1.0)
    }

    /// Stress at which the metal keeps deforming, Pa. `strain` is the plastic strain so far and
    /// `strain_rate` is in 1/s.
    pub fn flow_stress(&self, strain: f64, strain_rate: f64, temperature: f64) -> f64 {
        let (b, n) = self.hardening;
        let hard = if strain > 0.0 { b * strain.powf(n) } else { 0.0 };
        let fast = 1.0 + self.rate * strain_rate.max(1.0).ln();
        let soft = 1.0 - self.heat_fraction(temperature).powf(self.softening);
        (self.yield_stress + hard) * fast * soft.max(0.005)
    }

    /// Fraction of cold stiffness left (estimate: falls evenly to 40% at the melting point).
    pub fn stiffness_left(&self, temperature: f64) -> f64 {
        1.0 - 0.6 * self.heat_fraction(temperature)
    }

    /// Plastic strain at which a stretched bar starts to neck: where hardening can no longer make
    /// up for thinning (Considere's criterion).
    pub fn necking_strain(&self) -> f64 {
        let (b, n) = self.hardening;
        if b <= 0.0 {
            return 0.0;
        }
        let (mut low, mut high) = (1e-6_f64, 1.0_f64);
        for _ in 0..50 {
            let e = 0.5 * (low + high);
            if b * n * e.powf(n - 1.0) > self.yield_stress + b * e.powf(n) {
                low = e;
            } else {
                high = e;
            }
        }
        low
    }

    /// Local plastic strain at fracture. `triaxiality` is mean stress over flow stress: 1/3 in
    /// plain tension, -1/3 in plain compression.
    pub fn fracture_strain(&self, triaxiality: f64, strain_rate: f64, temperature: f64) -> f64 {
        match self.failure {
            Failure::Ductile([d1, d2, d3, d4, d5]) => {
                (d1 + d2 * (d3 * triaxiality).exp())
                    * (1.0 + d4 * strain_rate.max(1.0).ln())
                    * (1.0 + d5 * self.heat_fraction(temperature))
            }
            Failure::Brittle { .. } => 0.0,
        }
    }

    /// Sliding friction between two clean, dry metals.
    pub fn friction(&self, other: &Metal) -> f64 {
        use MetalKind::*;
        let steel = |k| matches!(k, MildSteel | AlloySteel);
        match (self.kind, other.kind) {
            (a, b) if steel(a) && steel(b) => 0.57,
            (CastIron, CastIron) => 0.15,
            (Aluminum, b) | (b, Aluminum) if steel(b) => 0.47,
            (Copper, b) | (b, Copper) if steel(b) => 0.36,
            (CastIron, b) | (b, CastIron) if steel(b) => 0.23,
            (Copper, CastIron) | (CastIron, Copper) => 0.29,
            // Dry, sawn wood; tables give 0.3 to 0.5 for both.
            (Wood, Wood) => 0.45,
            (Wood, _) | (_, Wood) => 0.40,
            // Clean pairs of soft metals seize; tables disagree (estimate).
            _ => 0.8,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strength_follows_the_johnson_cook_model() {
        let s = ALLOY_STEEL;
        assert_eq!(s.flow_stress(0.0, 1.0, ROOM_TEMPERATURE), 792.0e6);
        // 792 + 510 * 0.1^0.26 MPa.
        assert!((s.flow_stress(0.1, 1.0, ROOM_TEMPERATURE) / 1.0722e9 - 1.0).abs() < 0.002);
        assert!(s.flow_stress(0.1, 1000.0, ROOM_TEMPERATURE) > 1.09 * s.flow_stress(0.1, 1.0, ROOM_TEMPERATURE));
        assert!(s.flow_stress(0.0, 1.0, 1043.0) < 0.52 * 792.0e6);
        assert!(s.flow_stress(0.0, 1.0, s.melting) < 0.01 * 792.0e6);
    }

    #[test]
    fn copper_stretches_far_more_than_aluminum() {
        let local = |m: Metal| m.fracture_strain(1.0 / 3.0, 1.0, ROOM_TEMPERATURE);
        assert!((local(ALUMINUM) - 0.209).abs() < 0.002);
        assert!(local(COPPER) > 2.0 && local(ALLOY_STEEL) > 1.5);
        assert!((0.05..0.30).contains(&COPPER.necking_strain()));
        for a in METALS {
            for b in METALS {
                assert_eq!(a.friction(&b), b.friction(&a));
            }
        }
    }
}
