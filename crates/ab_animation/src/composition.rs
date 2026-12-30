//! Body composition: BMI, fat, lean tissue and skeletal muscle of an adult.
//!
//! Sources:
//! - Body fat from BMI, age and sex: Deurenberg et al. (1991), *Br. J. Nutr.* 65 (standard error
//!   4.1% body fat; reads slightly high in obesity).
//! - Skeletal muscle mass: Lee et al. (2000), *Am. J. Clin. Nutr.* 72 (standard error 2.8 kg, fitted
//!   on adults with a BMI below 30). The equation's ethnicity term is left at zero.
//! - Fat in trunk, legs and arms: UK Biobank means, Rask-Andersen et al. (2017), bioRxiv 207498.
//! - Tissue densities of the two-compartment model: Siri; Behnke.
//! - BMI classes: WHO international classification.
//!
//! These are population averages. They say what a typical body of this size looks like, not what a
//! particular person's body contains.

use crate::humanoid::BodyProfile;

/// Density of body fat, kg/m^3.
pub const FAT_DENSITY: f32 = 900.0;
/// Density of everything that is not fat, kg/m^3.
pub const LEAN_DENSITY: f32 = 1100.0;

/// WHO classes for adults.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BmiClass {
    Underweight,
    Normal,
    Overweight,
    ObeseI,
    ObeseII,
    ObeseIII,
}

impl BmiClass {
    pub fn of(bmi: f32) -> Self {
        match bmi {
            b if b < 18.5 => Self::Underweight,
            b if b < 25.0 => Self::Normal,
            b if b < 30.0 => Self::Overweight,
            b if b < 35.0 => Self::ObeseI,
            b if b < 40.0 => Self::ObeseII,
            _ => Self::ObeseIII,
        }
    }
}

/// What an adult body of a given size is made of. Masses are in kg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyComposition {
    pub profile: BodyProfile,
    /// Height in meters.
    pub stature: f32,
    pub mass: f32,
    /// Years.
    pub age: f32,
    /// Fat as a fraction of body mass.
    pub fat_fraction: f32,
    /// Skeletal muscle.
    pub muscle_mass: f32,
}

impl BodyComposition {
    /// Average composition for this height, weight and age.
    pub fn estimate(profile: BodyProfile, stature: f32, mass: f32, age: f32) -> Self {
        let male = f32::from(u8::from(profile == BodyProfile::Male));
        let bmi = mass / (stature * stature);
        let fat = (1.20 * bmi + 0.23 * age - 10.8 * male - 5.4) / 100.0;
        // Essential fat sets the floor: about 3% in men and 12% in women.
        let fat_fraction = fat.clamp(0.12 - 0.09 * male, 0.65);
        let muscle = 0.244 * mass + 7.80 * stature + 6.6 * male - 0.098 * age - 3.3;
        let lean = mass * (1.0 - fat_fraction);
        Self {
            profile,
            stature,
            mass,
            age,
            fat_fraction,
            muscle_mass: muscle.clamp(0.25 * lean, 0.65 * lean),
        }
    }

    /// Same height and weight with a measured body fat fraction, such as an athlete's. Muscle
    /// changes in proportion to lean mass (estimate).
    pub fn with_fat_fraction(mut self, fraction: f32) -> Self {
        let lean = self.lean_mass();
        self.fat_fraction = fraction.clamp(0.03, 0.65);
        self.muscle_mass *= self.lean_mass() / lean;
        self
    }

    pub fn bmi(&self) -> f32 {
        self.mass / (self.stature * self.stature)
    }

    pub fn class(&self) -> BmiClass {
        BmiClass::of(self.bmi())
    }

    pub fn fat_mass(&self) -> f32 {
        self.mass * self.fat_fraction
    }

    pub fn lean_mass(&self) -> f32 {
        self.mass - self.fat_mass()
    }

    /// Average density in kg/m^3.
    pub fn density(&self) -> f32 {
        density(self.fat_fraction)
    }
}

/// Density in kg/m^3 of tissue with the given fat fraction by mass.
pub fn density(fat_fraction: f32) -> f32 {
    1.0 / (fat_fraction / FAT_DENSITY + (1.0 - fat_fraction) / LEAN_DENSITY)
}

/// Fractions of total fat in the trunk, both legs and both arms.
pub(crate) fn regional_fat(profile: BodyProfile) -> [f32; 3] {
    let [trunk, legs] = match profile {
        BodyProfile::Female => [0.503, 0.397],
        BodyProfile::Male => [0.622, 0.281],
    };
    [trunk, legs, 1.0 - trunk - legs]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::humanoid::{HumanBone, Humanoid, Side};

    #[test]
    fn estimates_match_the_published_equations() {
        let woman = BodyComposition::estimate(BodyProfile::Female, 1.65, 62.0, 30.0);
        assert!((woman.bmi() - 22.77).abs() < 0.01);
        assert_eq!(woman.class(), BmiClass::Normal);
        assert!((woman.fat_fraction - 0.2883).abs() < 1e-3);
        assert!((woman.muscle_mass - 21.76).abs() < 0.02);
        // Whole-body density of a woman near 29% fat is about 1.03 g/cm^3.
        assert!((woman.density() - 1034.0).abs() < 3.0, "{}", woman.density());

        let man = BodyComposition::estimate(BodyProfile::Male, 1.78, 78.0, 30.0);
        assert!((man.fat_fraction - 0.2024).abs() < 1e-3);
        assert!(man.muscle_mass > woman.muscle_mass * 1.4);

        let athlete = man.with_fat_fraction(0.10);
        assert!(athlete.muscle_mass > man.muscle_mass && athlete.mass == man.mass);
    }

    #[test]
    fn extra_weight_is_mostly_fat_and_sits_where_it_does_on_people() {
        for (profile, stature) in [(BodyProfile::Female, 1.65), (BodyProfile::Male, 1.78)] {
            let body = |bmi: f32| Humanoid::new(profile, stature, bmi * stature * stature);
            let (slim, heavy) = (body(20.0), body(34.0));
            let gain = |bone: HumanBone| {
                let b = Side::Left.bone(bone);
                heavy.segments[b].mass - slim.segments[b].mass
            };
            let total = heavy.mass() - slim.mass();
            let trunk = gain(HumanBone::Hips)
                + gain(HumanBone::Spine)
                + gain(HumanBone::Chest)
                + gain(HumanBone::UpperChest);
            assert!((0.45..0.65).contains(&(trunk / total)), "{}", trunk / total);
            assert!(gain(HumanBone::Head) < 0.04 * total);
            for s in heavy.segments.iter().chain(&slim.segments) {
                assert!(s.mass >= 0.0 && (0.0..0.7).contains(&s.fat_fraction));
            }
            let fat: f32 = heavy.segments.iter().map(|s| s.mass * s.fat_fraction).sum();
            assert!((fat / heavy.composition.fat_mass() - 1.0).abs() < 0.01);
        }
        // Women carry relatively more of it on the legs.
        let share = |profile| {
            let h = Humanoid::new(profile, 1.7, 90.0);
            h.segments[HumanBone::LeftThigh as usize].fat_fraction
                / h.segments[HumanBone::Spine as usize].fat_fraction
        };
        assert!(share(BodyProfile::Female) > share(BodyProfile::Male) * 1.2);
    }
}
