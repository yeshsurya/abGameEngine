//! Facial proportion analysis and landmark-driven face reshaping.
//!
//! 1. Describe a head with [`FaceLandmarks`].
//! 2. [`ProportionStandard::measure`] reports how its ratios compare with a published standard.
//! 3. [`ProportionStandard::fit`] moves the landmarks to satisfy that standard.
//! 4. [`LandmarkWarp`] turns the difference into a smooth deformation, usable directly or as a
//!    [`MorphTarget`] on any mesh, procedural or loaded from glTF.
//!
//! The standards describe conventions and averages, not a scale of attractiveness. Studies
//! comparing 1.618 with real faces mostly find a poor match, so
//! [`ProportionStandard::MeasuredAverage`] is the default.

use ab_math::Vec3;

use crate::morph::MorphTarget;

/// The golden ratio. (The standard library's constant needs a very recent compiler.)
#[allow(clippy::approx_constant)]
pub const PHI: f32 = 1.618_034;

/// Anatomical points of a head in its rest pose (`+Y` up, `+Z` out of the face).
/// Paired points are `[left, right]`, mirrored in X.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceLandmarks {
    /// Top of the skull, without hair.
    pub vertex: Vec3,
    /// Hairline on the midline (trichion).
    pub hairline: Vec3,
    /// Deepest point of the nose bridge.
    pub sellion: Vec3,
    /// Where the nose meets the upper lip.
    pub subnasale: Vec3,
    /// Point between the closed lips.
    pub stomion: Vec3,
    /// Bottom of the chin.
    pub menton: Vec3,
    pub pupils: [Vec3; 2],
    pub inner_eye: [Vec3; 2],
    pub outer_eye: [Vec3; 2],
    /// Widest points of the nostrils.
    pub nose_wings: [Vec3; 2],
    pub mouth_corners: [Vec3; 2],
    /// Widest points of the cheekbones.
    pub cheekbones: [Vec3; 2],
    /// Pit of the neck, between the collarbones.
    pub neck_pit: Vec3,
    /// Girth at mid neck, in the same units as the points.
    pub neck_circumference: f32,
}

fn span(pair: [Vec3; 2]) -> f32 {
    pair[0].distance(pair[1])
}

fn set_span(pair: &mut [Vec3; 2], width: f32) {
    let center = (pair[0] + pair[1]) * 0.5;
    let half = (pair[0] - center).normalize_or_zero() * (width * 0.5);
    *pair = [center + half, center - half];
}

impl FaceLandmarks {
    pub fn face_width(&self) -> f32 {
        span(self.cheekbones)
    }

    /// Hairline to chin.
    pub fn face_length(&self) -> f32 {
        self.hairline.y - self.menton.y
    }

    fn eye_y(&self) -> f32 {
        (self.pupils[0].y + self.pupils[1].y) * 0.5
    }

    fn move_eyes_to_pupil_span(&mut self, width: f32) {
        let old = self.pupils;
        set_span(&mut self.pupils, width);
        for ((new, old), (inner, outer)) in self
            .pupils
            .iter()
            .zip(old)
            .zip(self.inner_eye.iter_mut().zip(self.outer_eye.iter_mut()))
        {
            *inner += *new - old;
            *outer += *new - old;
        }
    }

    fn move_mouth_to(&mut self, y: f32) {
        let offset = Vec3::Y * (y - self.stomion.y);
        self.stomion += offset;
        for corner in &mut self.mouth_corners {
            *corner += offset;
        }
    }

    fn move_nose_base_to(&mut self, y: f32) {
        let offset = Vec3::Y * (y - self.subnasale.y);
        self.subnasale += offset;
        for wing in &mut self.nose_wings {
            *wing += offset;
        }
    }

    /// All points as a flat list, in a fixed order.
    fn points(&self) -> Vec<Vec3> {
        let mut out = vec![
            self.vertex,
            self.hairline,
            self.sellion,
            self.subnasale,
            self.stomion,
            self.menton,
        ];
        for pair in [
            self.pupils,
            self.inner_eye,
            self.outer_eye,
            self.nose_wings,
            self.mouth_corners,
            self.cheekbones,
        ] {
            out.extend(pair);
        }
        out
    }
}

/// One ratio of a face next to the value a standard expects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RatioCheck {
    pub name: &'static str,
    pub measured: f32,
    pub target: f32,
}

impl RatioCheck {
    /// Signed relative deviation: `0.05` means 5% above the target.
    pub fn deviation(&self) -> f32 {
        self.measured / self.target - 1.0
    }
}

/// Published set of facial proportions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProportionStandard {
    /// Averages of real women: eye spacing and eye-mouth distance from Pallett, Link & Lee (2010),
    /// widths from the NIOSH head-and-face survey, neck girth from ANSUR II.
    #[default]
    MeasuredAverage,
    /// Divisions by 1.618, following the landmark list of the Meisner Beauty Guide.
    GoldenRatio,
    /// Renaissance canons as formulated by Farkas: equal thirds and fifths.
    NeoclassicalCanon,
}

impl ProportionStandard {
    pub const ALL: [Self; 3] = [
        Self::MeasuredAverage,
        Self::GoldenRatio,
        Self::NeoclassicalCanon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MeasuredAverage => "Measured average",
            Self::GoldenRatio => "Golden ratio",
            Self::NeoclassicalCanon => "Neoclassical canon",
        }
    }

    /// Compares a face with this standard.
    pub fn measure(self, f: &FaceLandmarks) -> Vec<RatioCheck> {
        let width = f.face_width();
        let nose = span(f.nose_wings);
        let mouth = span(f.mouth_corners);
        let inner = span(f.inner_eye);
        let eye = (f.outer_eye[0].x - f.inner_eye[0].x).abs();
        let eye_y = f.eye_y();
        let eye_chin = eye_y - f.menton.y;
        let midface = f.sellion.y - f.subnasale.y;

        let row = |name, measured, target| RatioCheck {
            name,
            measured,
            target,
        };
        match self {
            // NIOSH means for women, in mm: face width 135.1, sellion-menton 113.4, lip length
            // 48.0, nose breadth 33.2. ANSUR II median female neck circumference: 329.
            Self::MeasuredAverage => vec![
                row(
                    "eye-mouth / face length",
                    (eye_y - f.stomion.y) / f.face_length(),
                    0.36,
                ),
                row("pupil distance / face width", span(f.pupils) / width, 0.46),
                row(
                    "sellion-chin / face width",
                    (f.sellion.y - f.menton.y) / width,
                    113.4 / 135.1,
                ),
                row("mouth width / face width", mouth / width, 48.0 / 135.1),
                row("nose width / face width", nose / width, 33.2 / 135.1),
                row(
                    "neck girth / face width",
                    f.neck_circumference / width,
                    329.0 / 135.1,
                ),
            ],
            Self::GoldenRatio => vec![
                row(
                    "head height / face width",
                    (f.vertex.y - f.menton.y) / width,
                    PHI,
                ),
                row(
                    "eye-chin / eye-mouth",
                    eye_chin / (eye_y - f.stomion.y),
                    PHI,
                ),
                row(
                    "eye-chin / nostril-chin",
                    eye_chin / (f.nose_wings[0].y - f.menton.y),
                    PHI,
                ),
                row("mouth width / nose width", mouth / nose, PHI),
                row(
                    "face width / side to far inner eye",
                    width / (0.5 * (width + inner)),
                    PHI,
                ),
                row(
                    "face width / outer eye span",
                    width / span(f.outer_eye),
                    PHI,
                ),
            ],
            Self::NeoclassicalCanon => vec![
                row(
                    "forehead / nose length",
                    (f.hairline.y - f.sellion.y) / midface,
                    1.0,
                ),
                row(
                    "lower face / nose length",
                    (f.subnasale.y - f.menton.y) / midface,
                    1.0,
                ),
                row("eye gap / eye width", inner / eye, 1.0),
                row("eye gap / nose width", inner / nose, 1.0),
                row("mouth width / nose width", mouth / nose, 1.5),
                row("nose width / face width", nose / width, 0.25),
                // Life-drawing rule for the neck, listed here with the other artists' canons.
                row(
                    "chin-neck pit / face length",
                    (f.menton.y - f.neck_pit.y) / f.face_length(),
                    1.0 / 3.0,
                ),
            ],
        }
    }

    /// Moves the inner features so the face follows this standard.
    ///
    /// The skull, hairline, cheekbones, eye height and eye size stay put, so hair and rig remain
    /// valid. Ratios that depend only on those, and the neck, are reported but not changed, and
    /// where a standard over-constrains the eyes the best compromise is used.
    pub fn fit(self, face: &FaceLandmarks) -> FaceLandmarks {
        let mut f = *face;
        let width = f.face_width();
        let eye = (f.outer_eye[0].x - f.inner_eye[0].x).abs();
        let eye_y = f.eye_y();
        match self {
            Self::MeasuredAverage => {
                f.menton.y = f.sellion.y - width * 113.4 / 135.1;
                let mouth_y = eye_y - 0.36 * f.face_length();
                // The nose base keeps its relative place between bridge and mouth.
                let place = (face.sellion.y - face.subnasale.y) / (face.sellion.y - face.stomion.y);
                f.move_nose_base_to(f.sellion.y - place * (f.sellion.y - mouth_y));
                f.move_mouth_to(mouth_y);
                f.move_eyes_to_pupil_span(0.46 * width);
                set_span(&mut f.mouth_corners, width * 48.0 / 135.1);
                set_span(&mut f.nose_wings, width * 33.2 / 135.1);
            }
            Self::GoldenRatio => {
                let eye_chin = eye_y - f.menton.y;
                f.move_mouth_to(eye_y - eye_chin / PHI);
                let nostril_shift = f.menton.y + eye_chin / PHI - f.nose_wings[0].y;
                f.move_nose_base_to(f.subnasale.y + nostril_shift);
                // Inner corners at 0.236 and outer corners at 0.618 of the width: center the eye
                // between the two.
                let inner = width * (2.0 / PHI - 1.0);
                let outer = width / PHI;
                f.move_eyes_to_pupil_span(0.5 * (inner + outer));
                set_span(&mut f.mouth_corners, span(f.nose_wings) * PHI);
            }
            Self::NeoclassicalCanon => {
                let nose = 0.25 * width;
                let nose_y = 0.5 * (f.sellion.y + f.menton.y);
                let place = (face.subnasale.y - face.stomion.y) / (face.subnasale.y - face.menton.y);
                f.move_nose_base_to(nose_y);
                f.move_mouth_to(nose_y - place * (nose_y - f.menton.y));
                set_span(&mut f.nose_wings, nose);
                set_span(&mut f.mouth_corners, 1.5 * nose);
                f.move_eyes_to_pupil_span(nose + eye);
            }
        }
        f
    }
}

/// Smooth deformation that carries a set of control points exactly onto new positions and fades
/// to nothing beyond `radius` (compactly supported Wendland C2 radial basis functions).
#[derive(Clone, Debug)]
pub struct LandmarkWarp {
    centers: Vec<Vec3>,
    weights: Vec<Vec3>,
    radius: f32,
}

impl LandmarkWarp {
    /// `pairs` holds `(from, to)` points; a pair with equal points is an anchor. Near-duplicate
    /// `from` points are ignored after the first.
    pub fn new(pairs: &[(Vec3, Vec3)], radius: f32) -> Self {
        let radius = radius.max(1e-5);
        let mut centers: Vec<Vec3> = Vec::with_capacity(pairs.len());
        let mut rhs: Vec<Vec3> = Vec::with_capacity(pairs.len());
        for &(from, to) in pairs {
            if centers.iter().all(|c| c.distance(from) > radius * 1e-3) {
                centers.push(from);
                rhs.push(to - from);
            }
        }

        // Solve K * weights = displacements. K is symmetric positive definite.
        let n = centers.len();
        let mut k: Vec<Vec<f32>> = centers
            .iter()
            .map(|a| centers.iter().map(|b| kernel(a.distance(*b) / radius)).collect())
            .collect();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&a, &b| k[a][col].abs().total_cmp(&k[b][col].abs()))
                .unwrap_or(col);
            k.swap(col, pivot);
            rhs.swap(col, pivot);
            let (done, rest) = k.split_at_mut(col + 1);
            let pivot_row = &done[col];
            for (i, row) in rest.iter_mut().enumerate() {
                let factor = row[col] / pivot_row[col];
                for (x, p) in row[col..].iter_mut().zip(&pivot_row[col..]) {
                    *x -= factor * p;
                }
                let step = rhs[col] * factor;
                rhs[col + 1 + i] -= step;
            }
        }
        for row in (0..n).rev() {
            let known: Vec3 = (row + 1..n).map(|c| rhs[c] * k[row][c]).sum();
            rhs[row] = (rhs[row] - known) / k[row][row];
        }

        Self {
            centers,
            weights: rhs,
            radius,
        }
    }

    /// Warp taking face `from` to face `to`. `rigid` lists spheres `(center, radius)` that move as
    /// a block with their center, such as eyeballs with their lids.
    pub fn between(
        from: &FaceLandmarks,
        to: &FaceLandmarks,
        rigid: &[(Vec3, f32)],
        radius: f32,
    ) -> Self {
        let pairs: Vec<(Vec3, Vec3)> = from.points().into_iter().zip(to.points()).collect();
        let coarse = Self::new(&pairs, radius);
        let mut all = Vec::with_capacity(pairs.len() + rigid.len() * 7);
        for &(center, r) in rigid {
            // Follow the nearest landmark, normally the pupil in front of the eyeball.
            let shift = pairs
                .iter()
                .min_by(|a, b| a.0.distance(center).total_cmp(&b.0.distance(center)))
                .map_or_else(|| coarse.displacement(center), |(a, b)| *b - *a);
            all.push((center, center + shift));
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                for p in [center + axis * r, center - axis * r] {
                    all.push((p, p + shift));
                }
            }
        }
        all.extend(pairs);
        Self::new(&all, radius)
    }

    pub fn displacement(&self, p: Vec3) -> Vec3 {
        self.centers
            .iter()
            .zip(&self.weights)
            .map(|(c, w)| *w * kernel(c.distance(p) / self.radius))
            .sum()
    }

    /// Bakes the warp into a blendshape. `normals` must match `positions`.
    pub fn morph_target(&self, name: &str, positions: &[Vec3], normals: &[Vec3]) -> MorphTarget {
        let e = self.radius * 0.01;
        MorphTarget {
            name: name.to_string(),
            position_deltas: positions.iter().map(|p| self.displacement(*p)).collect(),
            normal_deltas: positions
                .iter()
                .zip(normals)
                .map(|(p, n)| {
                    // Normals follow the inverse transpose of the warp's Jacobian; to first order
                    // that is n - grad(d . n).
                    let slope = |axis: Vec3| {
                        (self.displacement(*p + axis * e) - self.displacement(*p - axis * e))
                            .dot(*n)
                            / (2.0 * e)
                    };
                    let bent = *n - Vec3::new(slope(Vec3::X), slope(Vec3::Y), slope(Vec3::Z));
                    bent.try_normalize().map_or(Vec3::ZERO, |b| b - *n)
                })
                .collect(),
        }
    }
}

fn kernel(r: f32) -> f32 {
    let t = (1.0 - r).max(0.0);
    t * t * t * t * (4.0 * r + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(x: f32, y: f32, z: f32) -> [Vec3; 2] {
        [Vec3::new(x, y, z), Vec3::new(-x, y, z)]
    }

    fn sample_face() -> FaceLandmarks {
        FaceLandmarks {
            vertex: Vec3::new(0.0, 0.220, 0.0),
            hairline: Vec3::new(0.0, 0.180, 0.070),
            sellion: Vec3::new(0.0, 0.118, 0.090),
            subnasale: Vec3::new(0.0, 0.065, 0.100),
            stomion: Vec3::new(0.0, 0.045, 0.100),
            menton: Vec3::new(0.0, 0.0, 0.090),
            pupils: pair(0.032, 0.110, 0.080),
            inner_eye: pair(0.017, 0.110, 0.080),
            outer_eye: pair(0.047, 0.110, 0.070),
            nose_wings: pair(0.018, 0.068, 0.095),
            mouth_corners: pair(0.026, 0.045, 0.085),
            cheekbones: pair(0.068, 0.090, 0.030),
            neck_pit: Vec3::new(0.0, -0.060, 0.060),
            neck_circumference: 0.330,
        }
    }

    fn check(standard: ProportionStandard, f: &FaceLandmarks, name: &str) -> f32 {
        standard
            .measure(f)
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("no ratio {name}"))
            .deviation()
            .abs()
    }

    #[test]
    fn fitting_reaches_every_adjustable_ratio() {
        use ProportionStandard::*;
        let cases = [
            (
                MeasuredAverage,
                &[
                    "eye-mouth / face length",
                    "pupil distance / face width",
                    "sellion-chin / face width",
                    "mouth width / face width",
                    "nose width / face width",
                ][..],
            ),
            (
                GoldenRatio,
                &[
                    "eye-chin / eye-mouth",
                    "eye-chin / nostril-chin",
                    "mouth width / nose width",
                ],
            ),
            (
                NeoclassicalCanon,
                &[
                    "lower face / nose length",
                    "eye gap / nose width",
                    "mouth width / nose width",
                    "nose width / face width",
                ],
            ),
        ];
        for (standard, names) in cases {
            let fitted = standard.fit(&sample_face());
            for name in names {
                let d = check(standard, &fitted, name);
                assert!(d < 0.005, "{standard:?} {name}: off by {d}");
            }
        }
    }

    #[test]
    fn warp_hits_landmarks_keeps_eyes_rigid_and_fades_out() {
        let from = sample_face();
        let to = ProportionStandard::GoldenRatio.fit(&from);
        let eye = from.pupils[0] - Vec3::Z * 0.012;
        let warp = LandmarkWarp::between(&from, &to, &[(eye, 0.012)], 0.08);
        for (a, b) in from.points().into_iter().zip(to.points()) {
            assert!((a + warp.displacement(a)).distance(b) < 1e-4, "missed {a}");
        }
        let shift = to.pupils[0] - from.pupils[0];
        let edge = eye + Vec3::new(0.007, 0.007, 0.006);
        assert!((warp.displacement(edge) - shift).length() < 5e-4);
        assert_eq!(warp.displacement(Vec3::new(0.0, 1.0, 0.0)), Vec3::ZERO);
    }

    #[test]
    fn morph_normals_match_a_known_shear() {
        // Pushing a flat patch forward at one point tilts nearby normals away from it.
        let warp = LandmarkWarp::new(&[(Vec3::ZERO, Vec3::Z * 0.1)], 1.0);
        let morph = warp.morph_target("bump", &[Vec3::X * 0.3], &[Vec3::Z]);
        assert!(morph.position_deltas[0].z > 0.0);
        assert!(morph.normal_deltas[0].x > 0.0);
        assert!((Vec3::Z + morph.normal_deltas[0]).length() - 1.0 < 1e-4);
    }
}
