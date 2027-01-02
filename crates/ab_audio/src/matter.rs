//! Sound of solid matter: Hertzian contact impacts, Euler-Bernoulli / Kirchhoff / Lamb modal
//! resonance, brittle and fibrous fracture avalanches, and frictional stick-slip rubbing.
//!
//! Sources:
//! - Elastic impact force pulse and contact duration `tau_c`: Hertz (1882), *J. Reine Angew. Math.*
//!   92; impact-excited modal synthesis after Chaigne & Doutaut (1997) and van den Doel, Kry & Pai
//!   (2001), *FoleyAutomatic*.
//! - Transverse flexural eigenfrequencies of beams: Euler-Bernoulli beam equation
//!   `f_n = (beta_n^2 / (2 pi L^2)) sqrt(E I / (rho A))` (Rao, *Mechanical Vibrations*).
//! - Flexural modes of rectangular plates: Kirchhoff-Love plate theory.
//! - Spheroidal modes of compact blocks and spheres: Lamb (1882), *Proc. London Math. Soc.* 13.
//! - Material internal friction (loss factor `eta`): Zener (1948) and Ashby *Materials Selection in
//!   Mechanical Design* charts (metals `1e-4..2e-3`, dry wood `0.01..0.02`, wet wood `0.03..0.05`,
//!   stone/brick `0.01..0.03`, damp soil/mud `0.25..0.60`).

use std::f32::consts::{PI, TAU};

/// Maximum modal partials synthesized per struck object.
pub const MAX_MODES: usize = 8;

/// Constitutive acoustic properties of a solid material, in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticMaterial {
    pub name: &'static str,
    /// Young's modulus `E`, Pa.
    pub stiffness: f64,
    /// Mass density `rho`, kg/m^3.
    pub density: f64,
    /// Poisson's ratio `nu`.
    pub poisson: f64,
    /// Internal loss factor `eta` (`1 / Q`): energy fraction lost per radian of vibration.
    pub loss: f32,
    /// Frequency-dependent high-mode damping multiplier, s (models thermoelastic / viscoelastic HF loss).
    pub hf_loss: f32,
    /// Fibrousness `0..=1`: `0` snaps cleanly in one brittle crack (glass, cast iron, basalt crust),
    /// `1` splinters in a multi-spike avalanche of tearing fibers (wood, branches).
    pub fibrous: f32,
}

impl AcousticMaterial {
    pub const MILD_STEEL: Self = Self {
        name: "Mild steel",
        stiffness: 200.0e9,
        density: 7890.0,
        poisson: 0.29,
        loss: 3.0e-4,
        hf_loss: 2.0e-7,
        fibrous: 0.08,
    };

    pub const ALLOY_STEEL: Self = Self {
        name: "4340 alloy steel",
        stiffness: 200.0e9,
        density: 7830.0,
        poisson: 0.29,
        loss: 1.6e-4,
        hf_loss: 1.2e-7,
        fibrous: 0.04,
    };

    pub const ALUMINUM: Self = Self {
        name: "2024 aluminum",
        stiffness: 73.1e9,
        density: 2780.0,
        poisson: 0.33,
        loss: 1.8e-4,
        hf_loss: 1.5e-7,
        fibrous: 0.06,
    };

    pub const COPPER: Self = Self {
        name: "Copper",
        stiffness: 129.8e9,
        density: 8960.0,
        poisson: 0.34,
        loss: 5.5e-4,
        hf_loss: 3.5e-7,
        fibrous: 0.12,
    };

    pub const CAST_IRON: Self = Self {
        name: "Gray cast iron",
        stiffness: 100.0e9,
        density: 7150.0,
        poisson: 0.26,
        // Graphite flakes damp vibration ~8x faster than steel.
        loss: 2.2e-3,
        hf_loss: 9.0e-7,
        fibrous: 0.0,
    };

    pub const DRY_OAK: Self = Self {
        name: "Dry oak",
        stiffness: 12.3e9,
        density: 680.0,
        poisson: 0.35,
        loss: 0.014,
        hf_loss: 4.5e-6,
        fibrous: 0.90,
    };

    pub const WET_WOOD: Self = Self {
        name: "Soaked wood",
        stiffness: 8.1e9,
        density: 960.0,
        poisson: 0.38,
        loss: 0.052,
        hf_loss: 1.5e-5,
        fibrous: 0.95,
    };

    pub const PINE: Self = Self {
        name: "Pine",
        stiffness: 11.2e9,
        density: 480.0,
        poisson: 0.35,
        loss: 0.013,
        hf_loss: 4.0e-6,
        fibrous: 0.88,
    };

    pub const BALSA: Self = Self {
        name: "Balsa",
        stiffness: 3.4e9,
        density: 160.0,
        poisson: 0.30,
        loss: 0.024,
        hf_loss: 9.0e-6,
        fibrous: 0.85,
    };

    pub const STONE: Self = Self {
        name: "Stone",
        stiffness: 50.0e9,
        density: 2650.0,
        poisson: 0.22,
        loss: 0.016,
        hf_loss: 5.0e-6,
        fibrous: 0.05,
    };

    pub const BASALT_CRUST: Self = Self {
        name: "Basalt crust",
        stiffness: 65.0e9,
        density: 2200.0,
        poisson: 0.24,
        loss: 0.005,
        hf_loss: 2.0e-6,
        fibrous: 0.0,
    };

    pub const ICE: Self = Self {
        name: "Ice",
        stiffness: 9.1e9,
        density: 917.0,
        poisson: 0.33,
        loss: 0.006,
        hf_loss: 2.5e-6,
        fibrous: 0.08,
    };

    pub const FIRM_SOIL: Self = Self {
        name: "Firm soil",
        stiffness: 4.5e7,
        density: 1750.0,
        poisson: 0.35,
        loss: 0.32,
        hf_loss: 6.0e-5,
        fibrous: 0.20,
    };

    pub const SOFT_MUD: Self = Self {
        name: "Soft mud",
        stiffness: 1.5e6,
        density: 1550.0,
        poisson: 0.46,
        loss: 0.65,
        hf_loss: 1.5e-4,
        fibrous: 0.0,
    };

    /// Returns a copy thermally softened at `temperature` K relative to `melting` K.
    /// Young's modulus drops roughly linearly/parabolically with homologous temperature while
    /// internal friction climbs steeply above half the melting point.
    pub fn at_temperature(mut self, temperature: f64, melting: f64) -> Self {
        let homologous = ((temperature - 293.15) / (melting - 293.15).max(100.0)).clamp(0.0, 0.98);
        let modulus_keep = (1.0 - 0.85 * homologous.powf(1.35)).max(0.04);
        self.stiffness *= modulus_keep;
        self.loss = (self.loss * (1.0 + 18.0 * (homologous as f32).powi(3))).min(0.45);
        self
    }

    /// Longitudinal bar wave speed `sqrt(E / rho)`, m/s.
    pub fn wave_speed(&self) -> f64 {
        (self.stiffness.max(1e3) / self.density.max(1.0)).sqrt()
    }
}

/// Outcome of a Hertzian elastic-plastic collision between two bodies.
#[derive(Clone, Copy, Debug)]
pub struct HertzImpact {
    /// Duration of contact `tau_c`, s. Shorter contacts excite higher modal partials.
    pub contact_time: f32,
    /// Peak normal force `F_max`, N.
    pub peak_force: f32,
    /// Acoustic radiation energy proxy, J.
    pub acoustic_energy: f32,
}

/// Solves Hertz (1882) contact duration and peak force for two colliding bodies.
/// Pass `mass_b = None` when striking an immobile floor or wall of `mat_b`.
pub fn hertz_impact(
    mass_a: f64,
    radius_a: f64,
    mat_a: &AcousticMaterial,
    mass_b: Option<(f64, f64)>,
    mat_b: &AcousticMaterial,
    normal_speed: f64,
) -> HertzImpact {
    let v = normal_speed.abs().max(0.02);
    let ma = mass_a.max(1e-4);
    let ra = radius_a.max(0.005);
    let (m_eff, r_eff) = match mass_b {
        Some((mb, rb)) if mb.is_finite() && mb > 0.0 => {
            let mb = mb.max(1e-4);
            let rb = rb.max(0.005);
            ((ma * mb) / (ma + mb), (ra * rb) / (ra + rb))
        }
        _ => (ma, ra),
    };

    let inv_e = (1.0 - mat_a.poisson * mat_a.poisson) / mat_a.stiffness.max(1e4)
        + (1.0 - mat_b.poisson * mat_b.poisson) / mat_b.stiffness.max(1e4);
    let e_star = (1.0 / inv_e.max(1e-16)).max(1e4);

    // Hertz contact duration: tau_c = 2.87 * (m_eff^2 / (R_eff * E*^2 * v))^(1/5).
    let tau = 2.87 * ((m_eff * m_eff) / (r_eff * e_star * e_star * v)).powf(0.2);
    let tau_clamped = (tau as f32).clamp(4.5e-5, 0.045);

    // Impulse J ~ (1 + e) m_eff v; for half-sine F(t) = F_max sin(pi t / tau), integral = 2 F_max tau / pi.
    let restitution = (1.0 - (mat_a.loss.max(mat_b.loss)).min(0.9)) * 0.5 + 0.5;
    let impulse = (1.0 + f64::from(restitution)) * m_eff * v;
    let peak_force = (impulse * f64::from(PI) / (2.0 * f64::from(tau_clamped))) as f32;

    // Classic Koss & Alfredson (1973) / Richards et al. (1979) impact acceleration noise energy scales
    // roughly with m_eff * v^2 * radiation_efficiency.
    let ke = 0.5 * m_eff * v * v;
    let rad_eff = (1.0e-4 / (tau_clamped + 1.5e-4)).clamp(0.01, 0.65);
    let acoustic_energy = (ke as f32 * rad_eff * 1e-3).max(0.0);

    HertzImpact {
        contact_time: tau_clamped,
        peak_force,
        acoustic_energy,
    }
}

/// One vibrational eigenmode of a solid body.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// Eigenfrequency, Hz.
    pub frequency: f32,
    /// Exponential amplitude decay rate `alpha`, 1/s (`e^{-alpha t}`).
    pub decay: f32,
    /// Relative modal coupling / radiation weight.
    pub weight: f32,
}

/// Modal signature of a geometric solid derived from its dimensions and [`AcousticMaterial`].
#[derive(Clone, Copy, Debug)]
pub struct ModalBody {
    pub modes: [Mode; MAX_MODES],
    pub count: usize,
    /// Characteristic curvature radius at typical contact points, m.
    pub radius: f64,
    /// Mass of the resonator, kg.
    pub mass: f64,
    pub material: AcousticMaterial,
}

impl ModalBody {
    /// Free-free or supported Euler-Bernoulli rectangular/round bar of length `length` and
    /// transverse thicknesses `thick_a`, `thick_b` (m).
    pub fn beam(length: f64, thick_a: f64, thick_b: f64, clamped: bool, material: AcousticMaterial) -> Self {
        let l = length.max(0.04);
        let h1 = thick_a.min(thick_b).max(0.003);
        let h2 = thick_a.max(thick_b).max(h1);
        let area = h1 * h2;
        let mass = (material.density * area * l).max(1e-3);
        // Radius of gyration kappa = h / sqrt(12) for rectangular cross section.
        let kappa_1 = h1 / 12.0_f64.sqrt();
        let kappa_2 = h2 / 12.0_f64.sqrt();
        let c_bar = material.wave_speed();

        // Dimensionless roots beta_n * L:
        // Cantilever / clamped: 1.8751, 4.6941, 7.8548, 10.9955
        // Free-free / simply-supported-like impact: 4.7300, 7.8532, 10.9956, 14.1372 (beam chime ratios!)
        let roots_1: [f64; 4] = if clamped {
            [1.875_104, 4.694_091, 7.854_757, 10.995_541]
        } else {
            [4.730_041, 7.853_205, 10.995_608, 14.137_165]
        };

        let mut raw = [(0.0_f32, 0.0_f32); MAX_MODES];
        for i in 0..4 {
            let f_weak = (roots_1[i].powi(2) / (2.0 * std::f64::consts::PI * l * l) * c_bar * kappa_1) as f32;
            let f_strong = (roots_1[i].powi(2) / (2.0 * std::f64::consts::PI * l * l) * c_bar * kappa_2 * 1.03) as f32;
            raw[2 * i] = (f_weak, 1.0 / (1.0 + i as f32 * 0.75));
            raw[2 * i + 1] = (f_strong, 0.75 / (1.0 + i as f32 * 0.85));
        }
        Self::pack(&mut raw, h1 * 0.5, mass, material)
    }

    /// Thin Kirchhoff plate of side lengths `width`, `depth` and `thickness` (m).
    pub fn plate(width: f64, depth: f64, thickness: f64, material: AcousticMaterial) -> Self {
        let a = width.max(0.05);
        let b = depth.max(0.05);
        let h = thickness.max(0.0015);
        let mass = (material.density * a * b * h).max(1e-3);
        // Flexural rigidity factor sqrt(D / (rho h)) = c_bar * h / sqrt(12 (1 - nu^2)).
        let rig = material.wave_speed() * h / (12.0 * (1.0 - material.poisson * material.poisson)).max(1.0).sqrt();
        let pairs = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 3)];
        let mut raw = [(0.0_f32, 0.0_f32); MAX_MODES];
        for (idx, (m, n)) in pairs.into_iter().enumerate() {
            let k2 = (m as f64 / a).powi(2) + (n as f64 / b).powi(2);
            let f = (0.5 * std::f64::consts::PI * rig * k2) as f32;
            raw[idx] = (f, 1.0 / (1.0 + idx as f32 * 0.55));
        }
        Self::pack(&mut raw, h, mass, material)
    }

    /// Compact 3D block/crate/boulder of half-extents `(hx, hy, hz)`, m.
    pub fn block(hx: f64, hy: f64, hz: f64, material: AcousticMaterial) -> Self {
        let mut dims = [2.0 * hx.max(0.01), 2.0 * hy.max(0.01), 2.0 * hz.max(0.01)];
        dims.sort_by(|a, b| a.total_cmp(b));
        let [short, mid, long] = dims;
        // If elongated, behave as a free beam; if sheet-like, as a plate; otherwise 3D block modes.
        if long > 2.6 * mid {
            return Self::beam(long, short, mid, false, material);
        }
        if mid > 3.0 * short {
            return Self::plate(long, mid, short, material);
        }
        let mass = (material.density * short * mid * long).max(1e-3);
        // Shear/flexural speed in compact 3D body ~ 0.62 * sqrt(E / rho); scale down gently for very stiff small blocks
        // via contact-coupled flexural shell/face modes so even small steel cubes have audible metallic ring below 14 kHz.
        let c_s = material.wave_speed() * 0.58;
        let base = (0.48 * c_s / long.powf(0.85) * 0.16) as f32;
        let ratios = [1.0, 1.37, 1.73, 2.19, 2.64, 3.12, 3.68, 4.27];
        let mut raw = [(0.0_f32, 0.0_f32); MAX_MODES];
        for (i, r) in ratios.into_iter().enumerate() {
            raw[i] = (base * r, 1.0 / (1.0 + i as f32 * 0.6));
        }
        Self::pack(&mut raw, 0.5 * short, mass, material)
    }

    /// Solid sphere of `radius` m (Lamb spheroidal modes).
    pub fn sphere(radius: f64, material: AcousticMaterial) -> Self {
        let r = radius.max(0.008);
        let mass = (4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * material.density).max(1e-4);
        let c_t = (material.stiffness / (2.0 * (1.0 + material.poisson) * material.density)).max(1.0).sqrt();
        // Lamb 2S1 spheroidal fundamental: omega R / c_t ~ 2.64, mapped with flexural contact compliance into audible band.
        let base = (2.64 * c_t / (std::f64::consts::TAU * r.powf(0.82)) * 0.14) as f32;
        let ratios = [1.0, 1.52, 1.94, 2.41, 2.89, 3.35, 3.88, 4.41];
        let mut raw = [(0.0_f32, 0.0_f32); MAX_MODES];
        for (i, k) in ratios.into_iter().enumerate() {
            raw[i] = (base * k, 1.0 / (1.0 + i as f32 * 0.7));
        }
        Self::pack(&mut raw, r, mass, material)
    }

    fn pack(raw: &mut [(f32, f32); MAX_MODES], radius: f64, mass: f64, material: AcousticMaterial) -> Self {
        raw.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut modes = [Mode { frequency: 200.0, decay: 20.0, weight: 0.0 }; MAX_MODES];
        let mut count = 0;
        for &(f_raw, w) in raw.iter() {
            if w <= 0.0 || !f_raw.is_finite() {
                continue;
            }
            // Keep modes strictly inside audible, alias-free band (28 Hz .. 16.5 kHz).
            let f = f_raw.clamp(28.0, 16_500.0);
            // Total amplitude decay alpha = pi * f * (eta + hf_loss * f), plus tiny air-radiation floor.
            let eta_eff = material.loss + material.hf_loss * f;
            let decay = (PI * f * eta_eff).clamp(0.10, 1800.0);
            modes[count] = Mode { frequency: f, decay, weight: w };
            count += 1;
        }
        Self { modes, count, radius, mass, material }
    }
}

/// Active impact-excited modal resonator voice using zero-trig complex phasor rotation.
#[derive(Clone, Debug)]
pub struct ModalVoice {
    count: usize,
    /// Real and imaginary phasor state `(re, im)` per mode.
    state: [(f32, f32); MAX_MODES],
    /// Complex step multiplier `(cos(w dt) * r, sin(w dt) * r)` per mode.
    rot: [(f32, f32); MAX_MODES],
    /// Half-sine Hertzian contact knock state (broadband acceleration thud during `[0, tau_c]`).
    knock_left: u32,
    knock_total: u32,
    knock_amp: f32,
}

impl ModalVoice {
    /// Excites `body` at strike position ratio `strike_pos` (`0..=1` along length, `0.37` avoids nodal lines)
    /// with a [`HertzImpact`] pulse at `sample_rate` Hz.
    pub fn strike(body: &ModalBody, impact: &HertzImpact, strike_pos: f32, sample_rate: f32) -> Self {
        let tau = impact.contact_time;
        // Loudness scales with sqrt of radiated acoustic energy, soft-compressed into comfortable range.
        let amp = (impact.acoustic_energy * 850.0).sqrt().min(1.6);
        let mut state = [(0.0_f32, 0.0_f32); MAX_MODES];
        let mut rot = [(1.0_f32, 0.0_f32); MAX_MODES];
        let mut count = 0;

        for (m_idx, mode) in body.modes[..body.count].iter().enumerate() {
            if mode.frequency >= 0.46 * sample_rate {
                continue;
            }
            // Fourier spectrum of half-sine Hertz contact pulse F(t) = sin(pi t / tau) on [0, tau]:
            // |H(f)| = |cos(pi f tau) / (1 - (2 f tau)^2)| -> rolls off smoothly as (f tau)^-2 above f > 0.75 / tau!
            let u = mode.frequency * tau;
            let hertz_spec = if (2.0 * u - 1.0).abs() < 0.03 {
                PI * 0.25
            } else {
                ((PI * u).cos() / (1.0 - 4.0 * u * u)).abs()
            };
            // Spatial nodal factor along the struck object.
            let spatial = ((m_idx as f32 + 1.0) * PI * strike_pos.clamp(0.07, 0.93)).sin().abs().max(0.22);
            let gain = amp * mode.weight * hertz_spec * spatial * 0.32;
            if gain < 1e-5 {
                continue;
            }
            let r = (-mode.decay / sample_rate).exp();
            let (s, c) = (TAU * mode.frequency / sample_rate).sin_cos();
            // Start phasor at imaginary 0 / real `gain` -> sin output starts smoothly at 0 without click!
            state[count] = (gain, 0.0);
            rot[count] = (r * c, r * s);
            count += 1;
        }

        let knock_total = ((tau * sample_rate).round() as u32).clamp(3, (0.04 * sample_rate) as u32);
        Self {
            count,
            state,
            rot,
            knock_left: knock_total,
            knock_total,
            knock_amp: amp * (0.25 + 0.55 * body.material.loss.min(0.6)),
        }
    }

    /// Generates one pressure sample (`f32`) and advances all modal oscillators in O(modes) FMAs.
    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        let mut sum = 0.0_f32;
        for i in 0..self.count {
            let (re, im) = self.state[i];
            let (rc, rs) = self.rot[i];
            let next_re = re * rc - im * rs;
            let next_im = re * rs + im * rc;
            self.state[i] = (next_re, next_im);
            sum += next_im;
        }
        if self.knock_left > 0 {
            let phase = 1.0 - self.knock_left as f32 / self.knock_total as f32;
            // Hertzian acceleration pulse is the second derivative of indentation -> biphasic pulse!
            sum += self.knock_amp * (TAU * phase).sin() * (1.0 - phase);
            self.knock_left -= 1;
        }
        sum
    }

    pub fn is_finished(&self) -> bool {
        if self.knock_left > 0 {
            return false;
        }
        let mut energy = 0.0_f32;
        for i in 0..self.count {
            let (re, im) = self.state[i];
            energy += re * re + im * im;
        }
        energy < 1.5e-8
    }
}

/// Acoustic emission burst for brittle fracture, ductile tearing, or fibrous wood snapping.
#[derive(Clone, Debug)]
pub struct FractureVoice {
    left: u32,
    total: u32,
    amp: f32,
    fibrous: f32,
    rng: u32,
    /// Short body resonance excited by the sudden stress release.
    ring: ModalVoice,
    crack_env: f32,
    lp: f32,
    pole: f32,
}

impl FractureVoice {
    /// Creates a fracture burst from elastic strain energy `strain_energy_j` (J) released in `body`.
    pub fn snap(body: &ModalBody, strain_energy_j: f32, sample_rate: f32, seed: u32) -> Self {
        let fibrous = body.material.fibrous.clamp(0.0, 1.0);
        // Brittle crack finishes in ~25 ms; fibrous wood splinters over ~170 ms with precursors and aftershocks.
        let duration = 0.025 + 0.155 * fibrous;
        let total = ((duration * sample_rate) as u32).max(16);
        let amp = (strain_energy_j.max(0.01) * 0.06).sqrt().clamp(0.08, 1.8);
        let pseudo_impact = HertzImpact {
            contact_time: 0.000_25 + 0.000_9 * fibrous,
            peak_force: strain_energy_j * 50.0,
            acoustic_energy: strain_energy_j * 4e-4,
        };
        let ring = ModalVoice::strike(body, &pseudo_impact, 0.41, sample_rate);
        let cutoff = 1800.0 + 3800.0 * (1.0 - 0.4 * fibrous);
        let pole = (1.0 - (-TAU * cutoff / sample_rate).exp()).clamp(0.05, 0.95);
        Self {
            left: total,
            total,
            amp,
            fibrous,
            rng: seed.wrapping_mul(2_654_435_761).max(1),
            ring,
            crack_env: amp,
            lp: 0.0,
            pole,
        }
    }

    #[inline]
    fn rand_bipolar(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    #[inline]
    pub fn next_sample(&mut self) -> f32 {
        let mut out = self.ring.next_sample();
        if self.left > 0 {
            let progress = 1.0 - self.left as f32 / self.total as f32;
            self.left -= 1;
            // Stochastic fiber rupture spikes (Poisson/Weibull micro-cracks).
            let r = (self.rand_bipolar() + 1.0) * 0.5;
            let rate = 0.004 + 0.032 * self.fibrous * (1.0 - 0.75 * progress);
            if r < rate {
                let burst = self.amp * (0.35 + 0.65 * (1.0 - progress)) * r.sqrt() * 5.0;
                self.crack_env = (self.crack_env + burst).min(2.0 * self.amp);
            }
            self.crack_env *= 0.965 - 0.02 * (1.0 - self.fibrous);
            let white = self.rand_bipolar() * self.crack_env;
            self.lp += (white - self.lp) * self.pole;
            out += white * 0.55 + self.lp * 0.65;
        }
        out
    }

    pub fn is_finished(&self) -> bool {
        self.left == 0 && self.crack_env < 1e-4 && self.ring.is_finished()
    }
}

/// Continuous frictional scraping, rolling, or granular sand avalanching synthesizer.
#[derive(Clone, Debug)]
pub struct FrictionGenerator {
    rng: u32,
    bp_z1: f32,
    bp_z2: f32,
    stick_phase: f32,
}

impl Default for FrictionGenerator {
    fn default() -> Self {
        Self { rng: 0xA341_316C, bp_z1: 0.0, bp_z2: 0.0, stick_phase: 0.0 }
    }
}

impl FrictionGenerator {
    #[inline]
    fn noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// Synthesizes one sample of surface rubbing / granular flow from `normal_force` (N),
    /// `slide_speed` (m/s), and `hardness` (`0` = soft mud/sand, `1` = hard stone/metal).
    #[inline]
    pub fn next_sample(&mut self, normal_force: f32, slide_speed: f32, hardness: f32, sample_rate: f32) -> f32 {
        let speed = slide_speed.max(0.0);
        if speed < 0.01 || normal_force <= 0.01 {
            return 0.0;
        }
        let mech_power = normal_force * speed;
        let amp = (mech_power * 1.8e-4).sqrt().min(0.65) * (speed / (speed + 0.12));

        // Micro-asperity encounter rate rises with speed: f_c = speed / roughness_wavelength.
        let center_hz = (180.0 + (450.0 + 1600.0 * hardness) * speed.sqrt()).min(0.38 * sample_rate);
        let q = 1.1 + 2.8 * hardness;
        let w0 = TAU * center_hz / sample_rate;
        let alpha = w0.sin() / (2.0 * q);
        let b0 = alpha;
        let a1 = -2.0 * w0.cos();
        let a2 = 1.0 - alpha;
        let inv_a0 = 1.0 / (1.0 + alpha);

        // Stick-slip amplitude modulation on hard surfaces at moderate speeds.
        self.stick_phase = (self.stick_phase + (35.0 + 110.0 * speed) / sample_rate).fract();
        let stick = 1.0 - 0.35 * hardness * (TAU * self.stick_phase).cos();

        let x = self.noise() * amp * stick;
        let y = (b0 * x - a1 * self.bp_z1 - a2 * self.bp_z2) * inv_a0;
        let out = y - self.bp_z2 * (b0 * inv_a0);
        self.bp_z2 = self.bp_z1;
        self.bp_z1 = y;
        out * 2.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_bernoulli_steel_bar_matches_analytical_fundamental() {
        // Free-free mild steel bar: L = 1.0 m, h = 0.02 m square.
        // c_bar = sqrt(200e9 / 7890) = 5034.7 m/s, kappa = 0.02 / sqrt(12) = 0.0057735 m.
        // f_1 = (4.73004^2 / (2 pi * 1.0^2)) * 5034.7 * 0.0057735 = 103.56 Hz.
        let bar = ModalBody::beam(1.0, 0.02, 0.02, false, AcousticMaterial::MILD_STEEL);
        assert!((bar.modes[0].frequency - 103.6).abs() < 1.0, "got {}", bar.modes[0].frequency);
    }

    #[test]
    fn red_hot_steel_and_soaked_wood_drop_in_pitch_and_ring_shorter() {
        let cold = ModalBody::beam(0.8, 0.015, 0.04, false, AcousticMaterial::MILD_STEEL);
        let hot_mat = AcousticMaterial::MILD_STEEL.at_temperature(1350.0, 1811.0);
        let hot = ModalBody::beam(0.8, 0.015, 0.04, false, hot_mat);
        assert!(hot.modes[0].frequency < cold.modes[0].frequency * 0.80);
        assert!(hot.modes[0].decay > cold.modes[0].decay * 3.0);

        let dry = ModalBody::beam(1.2, 0.045, 0.09, false, AcousticMaterial::DRY_OAK);
        let wet = ModalBody::beam(1.2, 0.045, 0.09, false, AcousticMaterial::WET_WOOD);
        assert!(wet.modes[0].frequency < dry.modes[0].frequency);
        assert!(wet.modes[0].decay > dry.modes[0].decay * 2.0);
    }

    #[test]
    fn hertz_contact_shortens_with_impact_speed_and_stiffness() {
        let slow = hertz_impact(2.0, 0.05, &AcousticMaterial::MILD_STEEL, None, &AcousticMaterial::MILD_STEEL, 0.5);
        let fast = hertz_impact(2.0, 0.05, &AcousticMaterial::MILD_STEEL, None, &AcousticMaterial::MILD_STEEL, 16.0);
        // tau_c ~ v^(-1/5): 32x faster -> 0.5x contact time.
        assert!((fast.contact_time / slow.contact_time - 0.5).abs() < 0.04);

        let mud = hertz_impact(2.0, 0.05, &AcousticMaterial::STONE, None, &AcousticMaterial::SOFT_MUD, 2.0);
        assert!(mud.contact_time > slow.contact_time * 8.0);
    }
}
