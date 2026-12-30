//! Anatomical human skeleton: 52 joints with measured proportions, joint limits and segment masses.
//!
//! Sources:
//! - Segment lengths, masses and centers of mass: de Leva (1996), *J. Biomech.* 29(9), table 4.
//! - Ankle height and shoulder width as fractions of stature: Drillis & Contini via Winter.
//! - Finger bones: Buryanov & Kotiuk (2010), *Int. J. Morphol.* 28(3), table I.
//! - Hip, knee, ankle, shoulder and elbow flexion plus forearm rotation: CDC Normal Joint Range of
//!   Motion Study, ages 20-44. Remaining ranges: standard clinical tables.
//!
//! Values with no published counterpart in those tables are marked "estimate" below.
//!
//! The rest pose is the anatomical reference for joint angles: standing, arms at the sides, palms
//! facing the thighs, every local rotation identity. `+Y` is up, `+Z` forward and `+X` the
//! character's left. Units are meters and kilograms.

use ab_math::{Mat4, Quat, Transform, Vec3};

use crate::composition::{regional_fat, BodyComposition};
use crate::skeleton::{Joint, Pose, Skeleton};

/// Joints of [`Humanoid`] other than fingers; the discriminant is the joint index.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HumanBone {
    Hips,
    Spine,
    Chest,
    UpperChest,
    Neck,
    Head,
    LeftClavicle,
    LeftUpperArm,
    LeftForearm,
    LeftHand,
    RightClavicle,
    RightUpperArm,
    RightForearm,
    RightHand,
    LeftThigh,
    LeftShin,
    LeftFoot,
    LeftToes,
    RightThigh,
    RightShin,
    RightFoot,
    RightToes,
}

/// Number of joints before the fingers.
pub const BODY_JOINTS: usize = 22;
/// Three joints on each of ten fingers follow the body joints.
pub const HUMANOID_JOINTS: usize = BODY_JOINTS + 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub const BOTH: [Self; 2] = [Self::Left, Self::Right];

    /// `+1` for the character's left, `-1` for the right.
    pub fn sign(self) -> f32 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }

    /// Joint index for the bone on this side; `left` names the left-hand variant.
    pub fn bone(self, left: HumanBone) -> usize {
        use HumanBone::*;
        let left = left as usize;
        match self {
            Self::Left => left,
            Self::Right if left >= LeftClavicle as usize => left + 4,
            Self::Right => left,
        }
    }
}

/// Joint index of a finger joint. `finger`: 0 = thumb to 4 = little; `segment`: 0 = nearest the palm.
pub fn finger_joint(side: Side, finger: usize, segment: usize) -> usize {
    debug_assert!(finger < 5 && segment < 3);
    let hand = match side {
        Side::Left => 0,
        Side::Right => 15,
    };
    BODY_JOINTS + hand + finger * 3 + segment
}

/// Which of de Leva's two samples the body follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BodyProfile {
    #[default]
    Female,
    Male,
}

/// Raw table values; lengths in mm for a body of `stature`, masses as fractions of body mass.
struct ProfileData {
    stature: f32,
    /// Mean mass in kg and age of the measured group.
    sample: (f32, f32),
    /// Vertex to cervicale (C7).
    head_neck: f32,
    /// Cervicale to xiphoid, xiphoid to navel, navel to mid-hip.
    trunk: [f32; 3],
    /// Mid-shoulder to mid-hip.
    shoulder_to_hip: f32,
    upper_arm: f32,
    forearm: f32,
    /// Wrist to the tip of the middle finger.
    hand: f32,
    thigh: f32,
    /// Knee to ankle joint center.
    shin: f32,
    foot: f32,
    mass: SegmentTable,
    com: SegmentTable,
    limits: LimitTable,
}

struct SegmentTable {
    head: f32,
    upper_trunk: f32,
    middle_trunk: f32,
    lower_trunk: f32,
    upper_arm: f32,
    forearm: f32,
    hand: f32,
    thigh: f32,
    shin: f32,
    foot: f32,
}

/// CDC means in degrees.
struct LimitTable {
    hip_extension: f32,
    hip_flexion: f32,
    knee_flexion: f32,
    knee_extension: f32,
    dorsiflexion: f32,
    plantarflexion: f32,
    shoulder_flexion: f32,
    elbow_flexion: f32,
    elbow_extension: f32,
    pronation: f32,
    supination: f32,
}

const FEMALE: ProfileData = ProfileData {
    stature: 1735.0,
    sample: (61.9, 19.0),
    head_neck: 243.7,
    trunk: [228.0, 205.3, 181.5],
    shoulder_to_hip: 497.9,
    upper_arm: 275.1,
    forearm: 264.3,
    hand: 170.1,
    thigh: 368.5,
    shin: 438.6,
    foot: 228.3,
    mass: SegmentTable {
        head: 0.0668,
        upper_trunk: 0.1545,
        middle_trunk: 0.1465,
        lower_trunk: 0.1247,
        upper_arm: 0.0255,
        forearm: 0.0138,
        hand: 0.0056,
        thigh: 0.1478,
        shin: 0.0481,
        foot: 0.0129,
    },
    com: SegmentTable {
        head: 0.4841,
        upper_trunk: 0.5050,
        middle_trunk: 0.4512,
        lower_trunk: 0.4920,
        upper_arm: 0.5754,
        forearm: 0.4559,
        hand: 0.3427,
        thigh: 0.3612,
        shin: 0.4352,
        foot: 0.4014,
    },
    limits: LimitTable {
        hip_extension: 18.1,
        hip_flexion: 133.8,
        knee_flexion: 141.9,
        knee_extension: 1.6,
        dorsiflexion: 13.8,
        plantarflexion: 62.1,
        shoulder_flexion: 172.0,
        elbow_flexion: 150.0,
        elbow_extension: 4.7,
        pronation: 82.0,
        supination: 90.6,
    },
};

// 0.5772 is a measured center of mass, not Euler's constant.
#[allow(clippy::approx_constant)]
const MALE: ProfileData = ProfileData {
    stature: 1741.0,
    sample: (73.0, 23.8),
    head_neck: 242.9,
    trunk: [242.1, 215.5, 145.7],
    shoulder_to_hip: 515.5,
    upper_arm: 281.7,
    forearm: 268.9,
    hand: 187.9,
    thigh: 422.2,
    shin: 440.3,
    foot: 258.1,
    mass: SegmentTable {
        head: 0.0694,
        upper_trunk: 0.1596,
        middle_trunk: 0.1633,
        lower_trunk: 0.1117,
        upper_arm: 0.0271,
        forearm: 0.0162,
        hand: 0.0061,
        thigh: 0.1416,
        shin: 0.0433,
        foot: 0.0137,
    },
    com: SegmentTable {
        head: 0.5002,
        upper_trunk: 0.5066,
        middle_trunk: 0.4502,
        lower_trunk: 0.6115,
        upper_arm: 0.5772,
        forearm: 0.4574,
        hand: 0.3624,
        thigh: 0.4095,
        shin: 0.4395,
        foot: 0.4415,
    },
    limits: LimitTable {
        hip_extension: 17.4,
        hip_flexion: 130.4,
        knee_flexion: 137.7,
        knee_extension: 1.0,
        dorsiflexion: 12.7,
        plantarflexion: 54.6,
        shoulder_flexion: 168.8,
        elbow_flexion: 144.6,
        elbow_extension: 0.8,
        pronation: 76.9,
        supination: 85.0,
    },
};

/// Metacarpal, proximal, middle and distal bone plus fingertip pad, in mm, thumb first.
/// The thumb has no middle phalanx; its three joints sit at the base of the first three bones.
const FINGER_BONES: [[f32; 5]; 5] = [
    [46.22, 31.57, 0.0, 21.67, 5.67],
    [68.12, 39.78, 22.38, 15.82, 3.84],
    [64.60, 44.63, 26.33, 17.40, 3.95],
    [58.00, 41.37, 25.65, 17.30, 3.95],
    [53.69, 32.74, 18.11, 15.96, 3.73],
];
/// Wrist center to metacarpal bases, on the hands of table I (estimate).
const CARPAL_LENGTH: f32 = 28.0;

const ANKLE_HEIGHT: f32 = 0.039;
/// Midline to acromion. The joint center lies a little inside it (estimate: 1.5% of stature).
const SHOULDER_HALF_WIDTH: f32 = 0.129 - 0.015;
/// Midline to hip joint center (estimate; the measured hip width of 0.191 includes soft tissue).
const HIP_HALF_WIDTH: f32 = 0.050;

/// Anatomical joint angles in radians, relative to the rest pose.
///
/// Positive values follow clinical convention. `flexion`: bending forward (knee: heel to buttock,
/// ankle: toes up, wrist and fingers: toward the palm). `abduction`: away from the midline (spine
/// and neck: toward the left; wrist: toward the thumb; ankle: eversion). `twist`: inward rotation
/// (forearm: pronation; spine and neck: turning left).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointAngles {
    pub flexion: f32,
    pub abduction: f32,
    pub twist: f32,
}

impl JointAngles {
    pub fn degrees(flexion: f32, abduction: f32, twist: f32) -> Self {
        Self {
            flexion: flexion.to_radians(),
            abduction: abduction.to_radians(),
            twist: twist.to_radians(),
        }
    }
}

/// Swing-twist limits of one joint. Ranges are `[min, max]` in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimits {
    pub flexion_axis: Vec3,
    pub abduction_axis: Vec3,
    pub twist_axis: Vec3,
    pub flexion: [f32; 2],
    pub abduction: [f32; 2],
    pub twist: [f32; 2],
}

impl JointLimits {
    /// Splits a local rotation into anatomical angles.
    pub fn angles(&self, rotation: Quat) -> JointAngles {
        let q = if rotation.w < 0.0 { -rotation } else { rotation };
        let along = q.xyz().dot(self.twist_axis);
        let twist = Quat::from_vec4((self.twist_axis * along).extend(q.w));
        let twist = if twist.length_squared() > 1e-10 {
            twist.normalize()
        } else {
            Quat::IDENTITY
        };
        let mut swing = q * twist.inverse();
        if swing.w < 0.0 {
            swing = -swing;
        }
        let swing = swing.to_scaled_axis();
        JointAngles {
            flexion: swing.dot(self.flexion_axis),
            abduction: swing.dot(self.abduction_axis),
            twist: 2.0 * twist.xyz().dot(self.twist_axis).atan2(twist.w),
        }
    }

    /// Local rotation for the given angles, without applying limits.
    pub fn rotation(&self, a: JointAngles) -> Quat {
        Quat::from_scaled_axis(self.flexion_axis * a.flexion + self.abduction_axis * a.abduction)
            * Quat::from_axis_angle(self.twist_axis, a.twist)
    }

    /// Limits angles: twist to its range, swing to an ellipse through the four extremes, so a
    /// joint cannot reach full flexion and full abduction at once.
    pub fn clamp_angles(&self, a: JointAngles) -> JointAngles {
        let reach = |value: f32, [min, max]: [f32; 2]| {
            let limit = if value < 0.0 { -min } else { max };
            if limit > 1e-4 {
                value / limit
            } else if value.abs() < 1e-6 {
                0.0
            } else {
                f32::INFINITY
            }
        };
        let mut out = a;
        // Locked directions first, then the ellipse over what is left.
        if reach(a.flexion, self.flexion).is_infinite() {
            out.flexion = 0.0;
        }
        if reach(a.abduction, self.abduction).is_infinite() {
            out.abduction = 0.0;
        }
        let r = reach(out.flexion, self.flexion).hypot(reach(out.abduction, self.abduction));
        if r > 1.0 {
            out.flexion /= r;
            out.abduction /= r;
        }
        out.twist = a.twist.clamp(self.twist[0], self.twist[1]);
        out
    }

    /// Nearest allowed rotation.
    pub fn clamp(&self, rotation: Quat) -> Quat {
        let angles = self.angles(rotation);
        let clamped = self.clamp_angles(angles);
        if clamped == angles {
            rotation
        } else {
            self.rotation(clamped)
        }
    }
}

/// Physical properties of the body part that moves with a joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// End of the bone in the joint's local space.
    pub tip: Vec3,
    /// Mass in kg.
    pub mass: f32,
    /// Fat as a fraction of `mass`.
    pub fat_fraction: f32,
    /// Center of mass in the joint's local space.
    pub center_of_mass: Vec3,
}

/// Human skeleton with matching per-joint limits and segments.
#[derive(Clone, Debug)]
pub struct Humanoid {
    pub skeleton: Skeleton,
    pub limits: Vec<JointLimits>,
    pub segments: Vec<Segment>,
    pub profile: BodyProfile,
    pub stature: f32,
    pub composition: BodyComposition,
    /// Contact points under each foot, `[left, right]`: heel (foot space), ball of the foot (foot
    /// space) and toe tip (toe space).
    pub sole: [[Vec3; 3]; 2],
}

impl Humanoid {
    /// Builds a 30-year-old of average build for the given stature (m) and mass (kg).
    pub fn new(profile: BodyProfile, stature: f32, mass: f32) -> Self {
        Self::with_composition(BodyComposition::estimate(profile, stature, mass, 30.0))
    }

    /// Builds a body from its size and composition. Bones follow stature; segment masses follow
    /// the measured group's, with fat above or below that group's level added where people
    /// store it.
    pub fn with_composition(composition: BodyComposition) -> Self {
        let BodyComposition { profile, stature, .. } = composition;
        let data = match profile {
            BodyProfile::Female => &FEMALE,
            BodyProfile::Male => &MALE,
        };
        let mut b = Builder::default();
        // Table lengths are in mm, so this also converts to meters.
        let limb = stature / data.stature;
        // The table's head, trunk and leg lengths do not add up exactly to standing height, so
        // they share the small difference.
        let column = data.head_neck + data.trunk.iter().sum::<f32>() + data.thigh + data.shin;
        let upright = stature * (1.0 - ANKLE_HEIGHT) / column;

        let ankle_y = ANKLE_HEIGHT * stature;
        let knee_y = ankle_y + data.shin * upright;
        let hip_y = knee_y + data.thigh * upright;
        let [upper, middle, lower] = data.trunk.map(|l| l * upright);
        let navel_y = hip_y + lower;
        let xiphoid_y = navel_y + middle;
        let c7_y = xiphoid_y + upper;
        let shoulder_y = hip_y + data.shoulder_to_hip * upright;
        let at = |x: f32, y: f32, z: f32| Vec3::new(x * stature, y, z * stature);

        // --- Trunk and head. Forward offsets (estimates) follow the curve of the spine.
        use HumanBone::*;
        let spine = |flex: f32, ext: f32, side: f32, turn: f32| {
            limits(
                [Vec3::X, -Vec3::Z, Vec3::Y],
                [-ext, flex],
                [-side, side],
                [-turn, turn],
            )
        };
        let free = spine(180.0, 180.0, 180.0, 180.0);
        // Thoracolumbar range (50 flexion, 25 extension, 25 side, 30 rotation) shared by three
        // joints: bending mostly low, turning mostly high.
        b.joint("hips", None, at(0.0, hip_y, 0.0), free);
        b.joint("spine", Some(Hips), at(0.0, navel_y, -0.004), spine(25.0, 12.0, 10.0, 5.0));
        b.joint("chest", Some(Spine), at(0.0, xiphoid_y, -0.012), spine(15.0, 8.0, 8.0, 12.0));
        b.joint(
            "upper_chest",
            Some(Chest),
            at(0.0, xiphoid_y + upper * 0.5, -0.018),
            spine(10.0, 5.0, 7.0, 13.0),
        );
        // Cervical range (60, 75, 45, 80) split evenly between neck and head.
        let cervical = spine(30.0, 37.5, 22.5, 40.0);
        b.joint("neck", Some(UpperChest), at(0.0, c7_y, -0.020), cervical);
        // Skull pivot between the ears (estimate: 42% of the way from C7 to the crown).
        let head_neck = data.head_neck * upright;
        b.joint("head", Some(Neck), at(0.0, c7_y + 0.42 * head_neck, -0.004), cervical);

        // --- Arms.
        let l = &data.limits;
        for side in Side::BOTH {
            let s = side.sign();
            let name = |part: &str| match side {
                Side::Left => format!("left_{part}"),
                Side::Right => format!("right_{part}"),
            };
            let shoulder = at(s * SHOULDER_HALF_WIDTH, shoulder_y, -0.012);
            let elbow = shoulder - Vec3::Y * data.upper_arm * limb;
            let wrist = elbow - Vec3::Y * data.forearm * limb;
            // Clinical shoulder ranges include shoulder blade motion, so the clavicle only adds
            // a small shrug (estimate).
            b.joint(
                &name("clavicle"),
                Some(UpperChest),
                at(s * 0.014, shoulder_y, 0.010),
                limits(
                    [Vec3::Y * -s, Vec3::Z * s, Vec3::X * s],
                    [-10.0, 10.0],
                    [-5.0, 20.0],
                    [0.0, 0.0],
                ),
            );
            // Hanging limbs: flexion swings forward, abduction outward, twist turns inward.
            let hanging = [-Vec3::X, Vec3::Z * s, Vec3::Y * -s];
            b.joint(
                &name("upper_arm"),
                on_side(side, LeftClavicle),
                shoulder,
                limits(hanging, [-50.0, l.shoulder_flexion], [-50.0, 180.0], [-90.0, 90.0]),
            );
            b.joint(
                &name("forearm"),
                on_side(side, LeftUpperArm),
                elbow,
                limits(
                    hanging,
                    [-l.elbow_extension, l.elbow_flexion],
                    [0.0, 0.0],
                    [-l.supination, l.pronation],
                ),
            );
            // Palms face the thighs: the wrist flexes inward and deviates toward the thumb.
            let palm = [Vec3::Z * -s, -Vec3::X, Vec3::Y * -s];
            b.joint(
                &name("hand"),
                on_side(side, LeftForearm),
                wrist,
                limits(palm, [-60.0, 60.0], [-30.0, 20.0], [0.0, 0.0]),
            );
        }

        // --- Legs.
        for side in Side::BOTH {
            let s = side.sign();
            let name = |part: &str| match side {
                Side::Left => format!("left_{part}"),
                Side::Right => format!("right_{part}"),
            };
            let x = s * HIP_HALF_WIDTH;
            let hanging = [-Vec3::X, Vec3::Z * s, Vec3::Y * -s];
            b.joint(
                &name("thigh"),
                Some(Hips),
                at(x, hip_y, 0.0),
                limits(
                    hanging,
                    [-l.hip_extension, l.hip_flexion],
                    [-20.0, 40.0],
                    [-50.0, 40.0],
                ),
            );
            b.joint(
                &name("shin"),
                on_side(side, LeftThigh),
                at(x, knee_y, 0.0),
                limits(
                    [Vec3::X, Vec3::Z * s, Vec3::Y * -s],
                    [-l.knee_extension, l.knee_flexion],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ),
            );
            b.joint(
                &name("foot"),
                on_side(side, LeftShin),
                at(x, ankle_y, 0.0),
                limits(
                    [-Vec3::X, Vec3::Z * -s, Vec3::Y * -s],
                    [-l.plantarflexion, l.dorsiflexion],
                    [-30.0, 20.0],
                    [0.0, 0.0],
                ),
            );
            // Ankle a quarter, ball of the foot 70% of the way from heel to toe (estimates, as is
            // the toe range).
            let foot = data.foot * limb;
            b.joint(
                &name("toes"),
                on_side(side, LeftFoot),
                Vec3::new(x * stature, 0.012 * stature, foot * 0.45),
                limits(
                    [-Vec3::X, Vec3::Y * s, Vec3::Z],
                    [-30.0, 60.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ),
            );
        }

        // --- Fingers, scaled so the middle finger ends at the table's hand length.
        let table_hand: f32 = CARPAL_LENGTH + FINGER_BONES[2].iter().sum::<f32>();
        let bone = data.hand / table_hand * limb;
        let mut finger_tips = Vec::with_capacity(30);
        for side in Side::BOTH {
            let s = side.sign();
            let wrist = b.position(side.bone(LeftHand));
            let label = match side {
                Side::Left => "left",
                Side::Right => "right",
            };
            for (f, bones) in FINGER_BONES.iter().enumerate() {
                let finger = ["thumb", "index", "middle", "ring", "little"][f];
                // Knuckles fan out toward the thumb side, which faces forward (estimate).
                let fan = [0.0_f32, 12.0, 2.0, -8.0, -18.0][f].to_radians();
                let (base, dirs, lengths, axes, ranges);
                if f == 0 {
                    // The thumb leaves the wrist forward and in front of the palm.
                    let dir = Vec3::new(-0.35 * s, -0.68, 0.64).normalize();
                    base = wrist + Vec3::new(-6.0 * s, -12.0, 14.0) * limb;
                    dirs = [dir, dir, dir];
                    lengths = [bones[0], bones[1], bones[3] + bones[4]];
                    let flex = dir.cross(Vec3::new(-s, 0.0, -0.4)).normalize();
                    axes = [flex, dir.cross(flex) * s, dir * s];
                    ranges = [[-20.0, 40.0], [-40.0, 60.0], [-30.0, 80.0]];
                } else {
                    let dir = Vec3::new(0.0, -fan.cos(), fan.sin());
                    base = wrist + dir * (CARPAL_LENGTH + bones[0]) * bone;
                    let straight = Vec3::new(0.0, -(fan * 0.35).cos(), (fan * 0.35).sin());
                    dirs = [straight; 3];
                    lengths = [bones[1], bones[2], bones[3] + bones[4]];
                    axes = [Vec3::Z * -s, -Vec3::X, Vec3::Y * -s];
                    ranges = [[-20.0, 90.0], [-30.0, 100.0], [-30.0, 70.0]];
                }
                let mut p = base;
                for k in 0..3 {
                    let parent = if k == 0 {
                        side.bone(LeftHand)
                    } else {
                        finger_joint(side, f, k - 1)
                    };
                    // Only the first joint spreads sideways (estimate).
                    let spread = if k == 0 { [-15.0, 15.0] } else { [0.0, 0.0] };
                    b.indexed_joint(
                        &format!("{label}_{finger}_{}", k + 1),
                        Some(parent),
                        p,
                        limits(axes, ranges[k], spread, [0.0, 0.0]),
                    );
                    let step = dirs[k] * lengths[k] * bone;
                    finger_tips.push(step);
                    p += step;
                }
            }
        }

        // --- Segments: bone ends, masses and centers of mass.
        let zero = Segment {
            tip: Vec3::ZERO,
            mass: 0.0,
            fat_fraction: 0.0,
            center_of_mass: Vec3::ZERO,
        };
        let mut segments = vec![zero; HUMANOID_JOINTS];
        let (m, c) = (&data.mass, &data.com);
        let pos = |bone: usize| b.position(bone);
        // Split the measured group's segment masses into fat and lean parts, then rebuild them
        // with this body's amounts. Within a region fat follows segment mass (estimate).
        let [trunk_fat, leg_fat, arm_fat] = regional_fat(profile);
        let regions = [
            (trunk_fat, m.upper_trunk + m.middle_trunk + m.lower_trunk),
            (leg_fat, 2.0 * (m.thigh + m.shin + m.foot)),
            (arm_fat, 2.0 * (m.upper_arm + m.forearm + m.hand)),
        ];
        let sample = BodyComposition::estimate(
            profile,
            data.stature / 1000.0,
            data.sample.0,
            data.sample.1,
        );
        let table_mass = regions.iter().map(|r| r.1).sum::<f32>() + m.head;
        let mut set = |bone: usize, tip: Vec3, fraction: f32, com: Vec3| {
            let name = HUMAN_REGIONS.get(bone).copied().unwrap_or(Region::Head);
            let fat_share = match name {
                Region::Head => 0.0,
                region => {
                    let (fat, region_mass) = regions[region as usize];
                    fat * fraction / region_mass
                }
            };
            let lean_share = (fraction / table_mass - fat_share * sample.fat_fraction)
                / (1.0 - sample.fat_fraction);
            let fat = fat_share * composition.fat_mass();
            let mass = fat + lean_share * composition.lean_mass();
            segments[bone] = Segment {
                tip,
                mass,
                fat_fraction: if mass > 0.0 { fat / mass } else { 0.0 },
                center_of_mass: com,
            };
        };
        // Trunk centers are measured from the top of each part, so convert to the joint below.
        let up = |h: f32| Vec3::Y * h;
        set(Hips as usize, up(lower), m.lower_trunk, up(lower * (1.0 - c.lower_trunk)));
        set(Spine as usize, up(middle), m.middle_trunk, up(middle * (1.0 - c.middle_trunk)));
        // The upper trunk spans two joints; half its mass goes to each, balanced about its center.
        let upper_com = upper * (1.0 - c.upper_trunk);
        let half = upper * 0.5;
        set(Chest as usize, up(half), m.upper_trunk * 0.5, up(upper_com - half * 0.5));
        set(UpperChest as usize, up(half), m.upper_trunk * 0.5, up(upper_com - half * 0.5));
        let to_head = pos(Head as usize) - pos(Neck as usize);
        set(Neck as usize, to_head, 0.0, Vec3::ZERO);
        let crown = up(head_neck - to_head.y);
        let head_com = up(head_neck * (1.0 - c.head) - to_head.y);
        set(Head as usize, crown, m.head, head_com);
        let foot = data.foot * limb;
        let mut sole = [[Vec3::ZERO; 3]; 2];
        for (i, side) in Side::BOTH.into_iter().enumerate() {
            let bone = |b| side.bone(b);
            let chain = |from, to| pos(bone(to)) - pos(bone(from));
            set(bone(LeftClavicle), chain(LeftClavicle, LeftUpperArm), 0.0, Vec3::ZERO);
            let d = chain(LeftUpperArm, LeftForearm);
            set(bone(LeftUpperArm), d, m.upper_arm, d * c.upper_arm);
            let d = chain(LeftForearm, LeftHand);
            set(bone(LeftForearm), d, m.forearm, d * c.forearm);
            let d = -Vec3::Y * data.hand * limb;
            let knuckles = pos(finger_joint(side, 2, 0)) - pos(bone(LeftHand));
            set(bone(LeftHand), knuckles, m.hand, d * c.hand);
            let d = chain(LeftThigh, LeftShin);
            set(bone(LeftThigh), d, m.thigh, d * c.thigh);
            let d = chain(LeftShin, LeftFoot);
            set(bone(LeftShin), d, m.shin, d * c.shin);
            let heel = Vec3::new(0.0, -ankle_y, -foot * 0.25);
            let com = Vec3::new(0.0, -ankle_y * 0.5, foot * (c.foot - 0.25));
            set(bone(LeftFoot), chain(LeftFoot, LeftToes), m.foot, com);
            let toe_y = pos(bone(LeftToes)).y;
            let toe_tip = Vec3::new(0.0, -toe_y, foot * 0.30);
            set(bone(LeftToes), toe_tip * Vec3::new(1.0, 0.5, 1.0), 0.0, Vec3::ZERO);
            sole[i] = [heel, Vec3::new(0.0, -ankle_y, foot * 0.45), toe_tip];
        }
        for (i, tip) in finger_tips.into_iter().enumerate() {
            set(BODY_JOINTS + i, tip, 0.0, Vec3::ZERO);
        }

        Self {
            skeleton: Skeleton::new(b.joints),
            limits: b.limits,
            segments,
            profile,
            stature,
            composition,
            sole,
        }
    }

    pub fn rest_pose(&self) -> Pose {
        self.skeleton.rest_pose()
    }

    /// Sets one joint of `pose` from anatomical angles, limited to the human range.
    pub fn set_angles(&self, pose: &mut Pose, joint: usize, angles: JointAngles) {
        let limits = &self.limits[joint];
        pose.local_transforms[joint].rotation = limits.rotation(limits.clamp_angles(angles));
    }

    pub fn angles(&self, pose: &Pose, joint: usize) -> JointAngles {
        self.limits[joint].angles(pose.local_transforms[joint].rotation)
    }

    /// Pulls every joint back into its human range. The root (hips) stays free.
    pub fn clamp_pose(&self, pose: &mut Pose) {
        for (t, limits) in pose.local_transforms.iter_mut().zip(&self.limits).skip(1) {
            t.rotation = limits.clamp(t.rotation);
        }
    }

    pub fn mass(&self) -> f32 {
        self.segments.iter().map(|s| s.mass).sum()
    }

    /// Whole-body center of mass for world matrices from [`Skeleton::compute_world_matrices`].
    pub fn center_of_mass(&self, world: &[Mat4]) -> Vec3 {
        let weighted: Vec3 = world
            .iter()
            .zip(&self.segments)
            .map(|(m, s)| m.transform_point3(s.center_of_mass) * s.mass)
            .sum();
        weighted / self.mass()
    }

    /// World positions of the heel, ball and toe tip of one foot.
    pub fn sole_points(&self, world: &[Mat4], side: Side) -> [Vec3; 3] {
        let [heel, ball, toe] = self.sole[usize::from(side == Side::Right)];
        let foot = world[side.bone(HumanBone::LeftFoot)];
        let toes = world[side.bone(HumanBone::LeftToes)];
        [
            foot.transform_point3(heel),
            foot.transform_point3(ball),
            toes.transform_point3(toe),
        ]
    }

    /// Declares `pose` as the one a mesh was modeled in, updating all inverse bind matrices.
    pub fn bind_to(&mut self, pose: &Pose) {
        let world = self.skeleton.compute_world_matrices(pose);
        for (joint, m) in self.skeleton.joints.iter_mut().zip(world) {
            joint.inverse_bind_matrix = m.inverse();
        }
    }
}

/// Where fat is counted; the discriminant indexes the regional table.
#[derive(Clone, Copy)]
enum Region {
    Trunk,
    Leg,
    Arm,
    Head,
}

/// Region of each body joint, in [`HumanBone`] order.
const HUMAN_REGIONS: [Region; BODY_JOINTS] = {
    use Region::*;
    [
        Trunk, Trunk, Trunk, Trunk, Head, Head, Arm, Arm, Arm, Arm, Arm, Arm, Arm, Arm, Leg, Leg,
        Leg, Leg, Leg, Leg, Leg, Leg,
    ]
};

fn on_side(side: Side, left: HumanBone) -> ParentRef {
    ParentRef(Some(side.bone(left)))
}

struct ParentRef(Option<usize>);

impl From<Option<HumanBone>> for ParentRef {
    fn from(bone: Option<HumanBone>) -> Self {
        Self(bone.map(|b| b as usize))
    }
}

fn limits(
    [flexion_axis, abduction_axis, twist_axis]: [Vec3; 3],
    flexion: [f32; 2],
    abduction: [f32; 2],
    twist: [f32; 2],
) -> JointLimits {
    let radians = |r: [f32; 2]| r.map(f32::to_radians);
    JointLimits {
        flexion_axis,
        abduction_axis,
        twist_axis,
        flexion: radians(flexion),
        abduction: radians(abduction),
        twist: radians(twist),
    }
}

#[derive(Default)]
struct Builder {
    joints: Vec<Joint>,
    limits: Vec<JointLimits>,
}

impl Builder {
    fn position(&self, joint: usize) -> Vec3 {
        // Rest rotations are identity, so the inverse bind is a pure translation.
        -self.joints[joint].inverse_bind_matrix.w_axis.truncate()
    }

    fn joint(&mut self, name: &str, parent: impl Into<ParentRef>, at: Vec3, limits: JointLimits) {
        self.indexed_joint(name, parent.into().0, at, limits);
    }

    fn indexed_joint(
        &mut self,
        name: &str,
        parent: Option<usize>,
        at: Vec3,
        limits: JointLimits,
    ) {
        let origin = parent.map_or(Vec3::ZERO, |p| self.position(p));
        self.joints.push(Joint {
            name: name.to_string(),
            parent,
            rest_transform: Transform::from_position(at - origin),
            inverse_bind_matrix: Mat4::from_translation(-at),
        });
        self.limits.push(limits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bodies() -> [Humanoid; 2] {
        [
            Humanoid::new(BodyProfile::Female, 1.65, 62.0),
            Humanoid::new(BodyProfile::Male, 1.78, 78.0),
        ]
    }

    #[test]
    fn proportions_match_the_published_tables() {
        for h in bodies() {
            assert_eq!(h.skeleton.joints.len(), HUMANOID_JOINTS);
            const { assert!(HUMANOID_JOINTS <= crate::MAX_SKIN_JOINTS) };
            let world = h.skeleton.compute_world_matrices(&h.rest_pose());
            let at = |b: HumanBone| world[b as usize].w_axis.truncate();
            let crown = at(HumanBone::Head) + h.segments[HumanBone::Head as usize].tip;
            assert!((crown.y - h.stature).abs() < 1e-3, "stature {}", crown.y);

            // Winter: elbow at 0.630 and wrist at 0.485 of stature, knee at 0.285, within 3%.
            for (bone, fraction) in [
                (HumanBone::LeftForearm, 0.630),
                (HumanBone::LeftHand, 0.485),
                (HumanBone::LeftShin, 0.285),
            ] {
                let f = at(bone).y / h.stature;
                assert!((f - fraction).abs() < 0.03, "{:?} {bone:?}: {f}", h.profile);
            }
            let upper_arm = at(HumanBone::LeftUpperArm).distance(at(HumanBone::LeftForearm));
            assert!((upper_arm / h.stature - 0.160).abs() < 0.003);

            // Middle fingertip closes the measured hand length.
            let tip = finger_joint(Side::Left, 2, 2);
            let end = world[tip].transform_point3(h.segments[tip].tip);
            let hand = end.distance(at(HumanBone::LeftHand)) / h.stature;
            assert!((hand - 0.103).abs() < 0.007, "hand {hand}");
        }
    }

    #[test]
    fn mass_and_balance_are_human() {
        for h in bodies() {
            assert!((h.mass() / if h.stature < 1.7 { 62.0 } else { 78.0 } - 1.0).abs() < 0.002);
            let world = h.skeleton.compute_world_matrices(&h.rest_pose());
            let com = h.center_of_mass(&world);
            // Standing center of mass sits near 55-57% of stature, over the feet.
            let height = com.y / h.stature;
            assert!((0.53..0.59).contains(&height), "{:?}: {height}", h.profile);
            assert!(com.x.abs() < 1e-4);
            let [heel, _, toe] = h.sole_points(&world, Side::Left);
            assert!(com.z > heel.z && com.z < toe.z, "com z {}", com.z);
            assert!(heel.y.abs() < 1e-4 && toe.y.abs() < 1e-4);
        }
    }

    #[test]
    fn positive_angles_move_limbs_the_anatomical_way() {
        let h = &bodies()[0];
        use HumanBone::*;
        // (joint, flexion, abduction, end joint, expected direction of travel)
        for side in Side::BOTH {
            let out = Vec3::X * side.sign();
            for (joint, flex, abd, end, dir) in [
                (LeftThigh, 40.0, 0.0, LeftFoot, Vec3::Z),
                (LeftThigh, 0.0, 30.0, LeftFoot, out),
                (LeftShin, 60.0, 0.0, LeftFoot, -Vec3::Z),
                (LeftFoot, 10.0, 0.0, LeftToes, Vec3::Y),
                (LeftUpperArm, 60.0, 0.0, LeftHand, Vec3::Z),
                (LeftUpperArm, 0.0, 60.0, LeftHand, out),
                (LeftForearm, 60.0, 0.0, LeftHand, Vec3::Z),
            ] {
                let mut pose = h.rest_pose();
                h.set_angles(&mut pose, side.bone(joint), JointAngles::degrees(flex, abd, 0.0));
                let rest = h.skeleton.compute_world_matrices(&h.rest_pose());
                let world = h.skeleton.compute_world_matrices(&pose);
                let i = side.bone(end);
                let moved = (world[i].w_axis - rest[i].w_axis).truncate();
                assert!(moved.dot(dir) > 0.01, "{side:?} {joint:?}: {moved}");
            }
            // Fingers curl toward the palm, which faces the body.
            let mut pose = h.rest_pose();
            h.set_angles(&mut pose, finger_joint(side, 1, 0), JointAngles::degrees(80.0, 0.0, 0.0));
            let world = h.skeleton.compute_world_matrices(&pose);
            let (a, b) = (finger_joint(side, 1, 0), finger_joint(side, 1, 1));
            assert!((world[b].w_axis - world[a].w_axis).truncate().dot(-out) > 0.01);
        }
        let mut pose = h.rest_pose();
        h.set_angles(&mut pose, Neck as usize, JointAngles::degrees(20.0, 0.0, 0.0));
        let world = h.skeleton.compute_world_matrices(&pose);
        assert!(world[Head as usize].w_axis.z > world[Neck as usize].w_axis.z + 0.01);
    }

    #[test]
    fn limits_round_trip_and_reject_impossible_poses() {
        let h = &bodies()[0];
        let hip = &h.limits[HumanBone::LeftThigh as usize];
        let wanted = JointAngles::degrees(35.0, 12.0, -20.0);
        let got = hip.angles(hip.rotation(wanted));
        assert!((got.flexion - wanted.flexion).abs() < 1e-4);
        assert!((got.abduction - wanted.abduction).abs() < 1e-4);
        assert!((got.twist - wanted.twist).abs() < 1e-4);
        assert_eq!(hip.clamp(hip.rotation(wanted)), hip.rotation(wanted));

        // A knee cannot bend backward, sideways or past its measured flexion.
        let knee = &h.limits[HumanBone::RightShin as usize];
        let knee_angles = |f, a| knee.angles(knee.clamp(knee.rotation(JointAngles::degrees(f, a, 0.0))));
        assert!((knee_angles(-60.0, 0.0).flexion.to_degrees() + 1.6).abs() < 0.01);
        assert!((knee_angles(175.0, 0.0).flexion.to_degrees() - 141.9).abs() < 0.01);
        assert!(knee_angles(30.0, 40.0).abduction.abs() < 1e-4);

        let mut pose = h.rest_pose();
        for (i, t) in pose.local_transforms.iter_mut().enumerate().skip(1) {
            t.rotation = Quat::from_scaled_axis(Vec3::new(i as f32, 2.0 * i as f32, 0.7));
        }
        h.clamp_pose(&mut pose);
        for (i, limits) in h.limits.iter().enumerate().skip(1) {
            let a = h.angles(&pose, i);
            for (value, [min, max]) in [
                (a.flexion, limits.flexion),
                (a.abduction, limits.abduction),
                (a.twist, limits.twist),
            ] {
                let name = &h.skeleton.joints[i].name;
                assert!(value > min - 2e-3 && value < max + 2e-3, "{name}: {value} not in {min}..{max}");
            }
        }
    }
}
