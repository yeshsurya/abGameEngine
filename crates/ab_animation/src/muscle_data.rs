//! Muscle parameters and attachment paths. Generated from two OpenSim models:
//!
//! - Legs and trunk: *Gait2392* by Delp, Loan, Hoy, Zajac, Topp, Rosen, Thelen, Anderson and Seth.
//!   Delp et al. (1990), *IEEE Trans. Biomed. Eng.* 37; Yamaguchi & Zajac (1989), *J. Biomech.* 22;
//!   Anderson & Pandy (1999, 2001).
//! - Elbow: *Arm26* by Reinbolt, Seth, Habib and Hamner, after Holzbaur, Murray & Delp (2005),
//!   *Ann. Biomed. Eng.* 33.
//!
//! Both models are licensed Creative Commons Attribution 3.0
//! (<https://creativecommons.org/licenses/by/3.0/>). Changes made here: points are measured from
//! the joint above them, lengths along the thigh, shin and upper arm are fractions of the bone, and
//! the knee's sliding is a table of its own, so the knee can turn about a fixed center.
//!
//! Coordinates are `[forward, up, outward]` in meters on a body 1.80 m tall.

/// Body part a path point is fixed to. Names the joint its coordinates are measured from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Site {
    /// Pelvis, from the hip joint center.
    Pelvis,
    /// Lower ribs and lumbar spine, from the hip joint center.
    Trunk,
    /// `up` is a fraction of the bone.
    Thigh,
    /// `up` is a fraction of the bone.
    Shin,
    /// From the ankle.
    Foot,
    /// Toes, from the ankle.
    Toes,
    /// Shoulder blade, from the shoulder joint center.
    Shoulder,
    /// `up` is a fraction of the bone.
    UpperArm,
    Forearm,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Point {
    Fixed(Site, [f32; 3]),
    /// Present only while knee flexion is in this range of degrees, where the path meets bone.
    Knee(Site, [f32; 3], [f32; 2]),
    /// Same for hip flexion.
    Hip(Site, [f32; 3], [f32; 2]),
    /// Kneecap tendon: position on the shin for every ten degrees of knee flexion.
    Kneecap(&'static [[f32; 3]; 13]),
}

pub(crate) struct MuscleData {
    pub name: &'static str,
    /// Peak isometric force in N, optimal fiber length and tendon slack length in m, pennation
    /// angle at optimal length in radians.
    pub parameters: [f32; 4],
    pub path: &'static [Point],
}

/// How far the shin slides along the thigh for every ten degrees of knee flexion, in shin axes:
/// `[forward, up]`.
pub(crate) const KNEE_SLIDE: [[f32; 2]; 13] = [
    [0.0, 0.0],
    [0.00151, -0.00052],
    [0.0039, -0.00047],
    [0.00614, -0.00012],
    [0.00829, 0.00042],
    [0.01051, 0.00134],
    [0.01268, 0.00261],
    [0.01467, 0.00412],
    [0.0165, 0.00583],
    [0.01817, 0.00776],
    [0.01971, 0.00986],
    [0.02115, 0.01212],
    [0.02254, 0.01451],
];

const RECT_FEM: [[f32; 3]; 13] = [
    [0.06176, 0.02098, 0.0014],
    [0.05343, 0.02276, 0.0014],
    [0.04839, 0.02342, 0.0014],
    [0.04514, 0.02384, 0.0014],
    [0.04221, 0.02424, 0.0014],
    [0.03937, 0.02459, 0.0014],
    [0.03657, 0.02492, 0.0014],
    [0.03374, 0.02521, 0.0014],
    [0.03076, 0.02531, 0.0014],
    [0.02751, 0.02511, 0.0014],
    [0.02391, 0.02466, 0.0014],
    [0.01995, 0.02406, 0.0014],
    [0.01558, 0.02341, 0.0014],
];
const VAS_MED: [[f32; 3]; 13] = [
    [0.05596, 0.02179, -0.0146],
    [0.04758, 0.02264, -0.0146],
    [0.04257, 0.02283, -0.0146],
    [0.03933, 0.02306, -0.0146],
    [0.03642, 0.02336, -0.0146],
    [0.03359, 0.02365, -0.0146],
    [0.0308, 0.02395, -0.0146],
    [0.02797, 0.02422, -0.0146],
    [0.02499, 0.02433, -0.0146],
    [0.02174, 0.02413, -0.0146],
    [0.01814, 0.02367, -0.0146],
    [0.01418, 0.02306, -0.0146],
    [0.00981, 0.02242, -0.0146],
];
const VAS_INT: [[f32; 3]; 13] = [
    [0.05546, 0.02529, 0.0018],
    [0.04653, 0.02601, 0.0018],
    [0.04126, 0.02612, 0.0018],
    [0.03792, 0.0263, 0.0018],
    [0.03495, 0.02657, 0.0018],
    [0.03208, 0.02685, 0.0018],
    [0.02927, 0.02714, 0.0018],
    [0.02644, 0.02741, 0.0018],
    [0.02346, 0.02752, 0.0018],
    [0.0202, 0.02731, 0.0018],
    [0.01661, 0.02685, 0.0018],
    [0.01264, 0.02625, 0.0018],
    [0.00827, 0.0256, 0.0018],
];
const VAS_LAT: [[f32; 3]; 13] = [
    [0.05996, 0.01959, 0.0165],
    [0.05187, 0.0211, 0.0165],
    [0.04697, 0.02164, 0.0165],
    [0.04378, 0.02201, 0.0165],
    [0.04088, 0.02238, 0.0165],
    [0.03806, 0.02273, 0.0165],
    [0.03527, 0.02304, 0.0165],
    [0.03245, 0.02333, 0.0165],
    [0.02947, 0.02344, 0.0165],
    [0.02621, 0.02324, 0.0165],
    [0.02262, 0.02278, 0.0165],
    [0.01866, 0.02218, 0.0165],
    [0.01429, 0.02153, 0.0165],
];

use Point::*;
use Site::*;

#[rustfmt::skip]
pub(crate) const MUSCLES: [MuscleData; 52] = [
    MuscleData {
        name: "Gluteus medius (front)",
        parameters: [819.0, 0.0535, 0.078, 0.13963],
        path: &[
            Fixed(Pelvis, [0.0299, 0.0965, 0.0374]),
            Fixed(Thigh, [-0.02167, -0.02956, 0.0555]),
        ],
    },
    MuscleData {
        name: "Gluteus medius (middle)",
        parameters: [573.0, 0.0845, 0.053, 0.0],
        path: &[
            Fixed(Pelvis, [-0.0148, 0.1106, -0.0069]),
            Fixed(Thigh, [-0.02573, -0.01465, 0.0527]),
        ],
    },
    MuscleData {
        name: "Gluteus medius (back)",
        parameters: [653.0, 0.0646, 0.053, 0.33161],
        path: &[
            Fixed(Pelvis, [-0.0516, 0.0766, -0.0187]),
            Fixed(Thigh, [-0.03085, -0.01187, 0.0518]),
        ],
    },
    MuscleData {
        name: "Gluteus minimus (front)",
        parameters: [270.0, 0.068, 0.016, 0.17453],
        path: &[
            Fixed(Pelvis, [0.024, 0.0581, 0.0221]),
            Fixed(Thigh, [-0.00708, -0.02627, 0.056]),
        ],
    },
    MuscleData {
        name: "Gluteus minimus (middle)",
        parameters: [285.0, 0.056, 0.026, 0.0],
        path: &[
            Fixed(Pelvis, [0.0074, 0.0596, 0.0156]),
            Fixed(Thigh, [-0.00948, -0.02627, 0.056]),
        ],
    },
    MuscleData {
        name: "Gluteus minimus (back)",
        parameters: [323.0, 0.038, 0.051, 0.01745],
        path: &[
            Fixed(Pelvis, [-0.0127, 0.0598, 0.0021]),
            Fixed(Thigh, [-0.01341, -0.02097, 0.055]),
        ],
    },
    MuscleData {
        name: "Semimembranosus",
        parameters: [1288.0, 0.08, 0.359, 0.2618],
        path: &[
            Fixed(Pelvis, [-0.0485, -0.03137, -0.01199]),
            Knee(Shin, [-0.0348, -0.08184, -0.01891], [-10.0, 32.0]),
            Fixed(Shin, [-0.027, -0.11095, -0.01957]),
        ],
    },
    MuscleData {
        name: "Semitendinosus",
        parameters: [410.0, 0.201, 0.2555, 0.08727],
        path: &[
            Fixed(Pelvis, [-0.05565, -0.04378, -0.02311]),
            Knee(Shin, [-0.04203, -0.06649, -0.02277], [-10.0, 19.0]),
            Fixed(Shin, [-0.03322, -0.12284, -0.02288]),
            Fixed(Shin, [-0.0113, -0.17349, -0.0245]),
            Fixed(Shin, [0.0027, -0.22233, -0.0193]),
        ],
    },
    MuscleData {
        name: "Biceps femoris (long)",
        parameters: [896.0, 0.109, 0.326, 0.0],
        path: &[
            Fixed(Pelvis, [-0.05526, -0.03647, -0.01406]),
            Fixed(Shin, [-0.0301, -0.08372, 0.02943]),
            Fixed(Shin, [-0.0234, -0.13093, 0.0343]),
        ],
    },
    MuscleData {
        name: "Biceps femoris (short)",
        parameters: [804.0, 0.173, 0.089, 0.40143],
        path: &[
            Fixed(Thigh, [0.0074, -0.53332, 0.0234]),
            Fixed(Shin, [-0.0301, -0.08372, 0.02943]),
            Fixed(Shin, [-0.0234, -0.13093, 0.0343]),
        ],
    },
    MuscleData {
        name: "Sartorius",
        parameters: [156.0, 0.52, 0.1, 0.0],
        path: &[
            Fixed(Pelvis, [0.0554, 0.0648, 0.0407]),
            Fixed(Thigh, [0.00106, -0.90141, -0.0421]),
            Fixed(Shin, [-0.0056, -0.09744, -0.0399]),
            Fixed(Shin, [0.006, -0.13698, -0.0383]),
            Fixed(Shin, [0.0243, -0.19535, -0.0252]),
        ],
    },
    MuscleData {
        name: "Adductor longus",
        parameters: [627.0, 0.138, 0.11, 0.10472],
        path: &[
            Fixed(Pelvis, [0.0391, -0.0175, -0.0666]),
            Fixed(Thigh, [0.0074, -0.53332, 0.0234]),
        ],
    },
    MuscleData {
        name: "Adductor brevis",
        parameters: [429.0, 0.133, 0.02, 0.0],
        path: &[
            Fixed(Pelvis, [0.012, -0.0254, -0.0671]),
            Fixed(Thigh, [0.00226, -0.30215, 0.0294]),
        ],
    },
    MuscleData {
        name: "Adductor magnus (upper)",
        parameters: [381.0, 0.087, 0.06, 0.08727],
        path: &[
            Fixed(Pelvis, [-0.0025, -0.0513, -0.058]),
            Fixed(Thigh, [-0.00312, -0.30594, 0.0339]),
        ],
    },
    MuscleData {
        name: "Adductor magnus (middle)",
        parameters: [343.0, 0.121, 0.12, 0.05236],
        path: &[
            Fixed(Pelvis, [-0.0124, -0.0531, -0.0527]),
            Fixed(Thigh, [0.008, -0.57728, 0.0227]),
        ],
    },
    MuscleData {
        name: "Adductor magnus (lower)",
        parameters: [488.0, 0.131, 0.249, 0.08727],
        path: &[
            Fixed(Pelvis, [-0.04038, -0.04803, -0.03468]),
            Fixed(Thigh, [0.01136, -0.96937, -0.0266]),
        ],
    },
    MuscleData {
        name: "Tensor fasciae latae",
        parameters: [233.0, 0.095, 0.425, 0.05236],
        path: &[
            Fixed(Pelvis, [0.0396, 0.0875, 0.0406]),
            Fixed(Thigh, [0.03053, -0.25137, 0.0597]),
            Fixed(Thigh, [0.01, -1.02293, 0.0357]),
            Fixed(Shin, [0.006, -0.11326, 0.0297]),
        ],
    },
    MuscleData {
        name: "Pectineus",
        parameters: [266.0, 0.1, 0.033, 0.0],
        path: &[
            Fixed(Pelvis, [0.0276, -0.0107, -0.0384]),
            Fixed(Thigh, [-0.01127, -0.20767, 0.0253]),
        ],
    },
    MuscleData {
        name: "Gracilis",
        parameters: [162.0, 0.352, 0.126, 0.05236],
        path: &[
            Fixed(Pelvis, [-0.00331, -0.0526, -0.05556]),
            Knee(Shin, [-0.02657, -0.07419, -0.03774], [-10.0, 25.0]),
            Fixed(Shin, [-0.01943, -0.11984, -0.0358]),
            Fixed(Shin, [0.006, -0.19442, -0.0228]),
        ],
    },
    MuscleData {
        name: "Gluteus maximus (upper)",
        parameters: [573.0, 0.142, 0.125, 0.08727],
        path: &[
            Fixed(Pelvis, [-0.0488, 0.1273, -0.0135]),
            Fixed(Pelvis, [-0.0584, 0.0673, 0.0051]),
            Fixed(Thigh, [-0.04542, -0.06265, 0.0392]),
            Fixed(Thigh, [-0.02706, -0.14299, 0.047]),
        ],
    },
    MuscleData {
        name: "Gluteus maximus (middle)",
        parameters: [819.0, 0.147, 0.127, 0.0],
        path: &[
            Fixed(Pelvis, [-0.0642, 0.0837, -0.0272]),
            Fixed(Pelvis, [-0.0669, 0.0141, 0.0079]),
            Fixed(Thigh, [-0.042, -0.1339, 0.0293]),
            Fixed(Thigh, [-0.01444, -0.25668, 0.0419]),
        ],
    },
    MuscleData {
        name: "Gluteus maximus (lower)",
        parameters: [552.0, 0.144, 0.145, 0.08727],
        path: &[
            Fixed(Pelvis, [-0.0849, 0.0347, -0.0777]),
            Fixed(Pelvis, [-0.0822, -0.0391, -0.0432]),
            Fixed(Thigh, [-0.02872, -0.263, 0.0135]),
            Fixed(Thigh, [-0.00439, -0.35849, 0.0411]),
        ],
    },
    MuscleData {
        name: "Iliacus",
        parameters: [1073.0, 0.1, 0.1, 0.12217],
        path: &[
            Fixed(Pelvis, [0.0033, 0.1026, 0.0019]),
            Fixed(Pelvis, [0.0449, 0.0111, -0.0024]),
            Hip(Pelvis, [0.0419, -0.0144, -0.0019], [-90.0, 45.0]),
            Fixed(Thigh, [0.00232, -0.13718, 0.0057]),
            Fixed(Thigh, [-0.01859, -0.15689, 0.0129]),
        ],
    },
    MuscleData {
        name: "Psoas",
        parameters: [1113.0, 0.1, 0.16, 0.13963],
        path: &[
            Fixed(Pelvis, [0.006, 0.1548, -0.0546]),
            Fixed(Pelvis, [0.0469, 0.0091, -0.0076]),
            Hip(Pelvis, [0.0419, -0.0144, -0.0019], [-90.0, 45.0]),
            Fixed(Thigh, [0.00218, -0.12809, 0.0038]),
            Fixed(Thigh, [-0.01812, -0.15082, 0.0104]),
        ],
    },
    MuscleData {
        name: "Quadratus femoris",
        parameters: [381.0, 0.054, 0.024, 0.0],
        path: &[
            Fixed(Pelvis, [-0.0436, -0.049, -0.0315]),
            Fixed(Thigh, [-0.03769, -0.0907, 0.0366]),
        ],
    },
    MuscleData {
        name: "Gemelli",
        parameters: [164.0, 0.024, 0.039, 0.0],
        path: &[
            Fixed(Pelvis, [-0.0426, -0.0159, -0.0121]),
            Fixed(Thigh, [-0.01416, -0.00834, 0.0443]),
        ],
    },
    MuscleData {
        name: "Piriformis",
        parameters: [444.0, 0.026, 0.115, 0.17453],
        path: &[
            Fixed(Pelvis, [-0.0689, 0.0664, -0.06]),
            Fixed(Pelvis, [-0.0486, 0.0385, -0.0178]),
            Fixed(Thigh, [-0.01476, -0.00909, 0.0437]),
        ],
    },
    MuscleData {
        name: "Rectus femoris",
        parameters: [1169.0, 0.114, 0.31, 0.08727],
        path: &[
            Fixed(Pelvis, [0.0412, 0.035, 0.0133]),
            Knee(Thigh, [0.03798, -1.01813, 0.0019], [83.65, 150.0]),
            Kneecap(&RECT_FEM),
        ],
    },
    MuscleData {
        name: "Vastus medialis",
        parameters: [1294.0, 0.089, 0.126, 0.08727],
        path: &[
            Fixed(Thigh, [0.01639, -0.53029, 0.0188]),
            Fixed(Thigh, [0.03875, -0.69955, 0.0009]),
            Knee(Thigh, [0.0416, -1.02268, -0.0125], [69.33, 150.0]),
            Knee(Thigh, [0.03224, -1.07497, -0.0131], [101.99, 150.0]),
            Kneecap(&VAS_MED),
        ],
    },
    MuscleData {
        name: "Vastus intermedius",
        parameters: [1365.0, 0.087, 0.136, 0.05236],
        path: &[
            Fixed(Thigh, [0.03119, -0.48607, 0.031]),
            Fixed(Thigh, [0.03587, -0.5265, 0.0285]),
            Knee(Thigh, [0.03888, -1.01813, 0.0055], [81.36, 150.0]),
            Kneecap(&VAS_INT),
        ],
    },
    MuscleData {
        name: "Vastus lateralis",
        parameters: [1871.0, 0.084, 0.157, 0.08727],
        path: &[
            Fixed(Thigh, [0.00691, -0.46839, 0.0349]),
            Fixed(Thigh, [0.02985, -0.65458, 0.0409]),
            Knee(Thigh, [0.04068, -1.01813, 0.0205], [69.33, 150.0]),
            Knee(Thigh, [0.03012, -1.07194, 0.0184], [110.01, 150.0]),
            Kneecap(&VAS_LAT),
        ],
    },
    MuscleData {
        name: "Gastrocnemius (medial)",
        parameters: [1558.0, 0.06, 0.39, 0.29671],
        path: &[
            Fixed(Thigh, [-0.01453, -0.99261, -0.0235]),
            Knee(Thigh, [-0.02543, -1.01611, -0.0258], [-10.0, 45.0]),
            Fixed(Foot, [-0.04877, -0.01095, 0.00262]),
        ],
    },
    MuscleData {
        name: "Gastrocnemius (lateral)",
        parameters: [683.0, 0.064, 0.38, 0.13963],
        path: &[
            Fixed(Thigh, [-0.01751, -0.99691, 0.0272]),
            Knee(Thigh, [-0.02543, -1.0151, 0.0274], [-10.0, 45.0]),
            Fixed(Foot, [-0.04877, -0.01095, 0.00262]),
        ],
    },
    MuscleData {
        name: "Soleus",
        parameters: [3549.0, 0.05, 0.25, 0.43633],
        path: &[
            Fixed(Shin, [-0.0024, -0.35651, 0.0071]),
            Fixed(Foot, [-0.04877, -0.01095, 0.00262]),
        ],
    },
    MuscleData {
        name: "Tibialis posterior",
        parameters: [1588.0, 0.031, 0.31, 0.20944],
        path: &[
            Fixed(Shin, [-0.0094, -0.31349, 0.0019]),
            Fixed(Shin, [-0.0144, -0.94209, -0.0229]),
            Fixed(Foot, [-0.00707, -0.00855, -0.02068]),
            Fixed(Foot, [0.02843, -0.02605, -0.02018]),
        ],
    },
    MuscleData {
        name: "Flexor digitorum longus",
        parameters: [310.0, 0.034, 0.4, 0.12217],
        path: &[
            Fixed(Shin, [-0.0083, -0.47581, -0.0018]),
            Fixed(Shin, [-0.0154, -0.94209, -0.0196]),
            Fixed(Foot, [-0.00517, -0.01045, -0.02008]),
            Fixed(Foot, [0.02203, -0.02435, -0.01838]),
            Fixed(Foot, [0.11703, -0.05005, 0.01952]),
            Fixed(Toes, [0.12813, -0.05175, 0.0237]),
            Fixed(Toes, [0.15853, -0.05105, 0.0305]),
            Fixed(Toes, [0.17413, -0.04995, 0.0332]),
        ],
    },
    MuscleData {
        name: "Flexor hallucis longus",
        parameters: [322.0, 0.043, 0.38, 0.17453],
        path: &[
            Fixed(Shin, [-0.0079, -0.54279, 0.0244]),
            Fixed(Shin, [-0.0186, -0.9486, -0.0174]),
            Fixed(Foot, [-0.01137, -0.01435, -0.01618]),
            Fixed(Foot, [0.05503, -0.03515, -0.01768]),
            Fixed(Foot, [0.12383, -0.04725, -0.01898]),
            Fixed(Toes, [0.14553, -0.05035, -0.0175]),
            Fixed(Toes, [0.18623, -0.05415, -0.0091]),
        ],
    },
    MuscleData {
        name: "Tibialis anterior",
        parameters: [905.0, 0.098, 0.223, 0.08727],
        path: &[
            Fixed(Shin, [0.0179, -0.37767, 0.0115]),
            Fixed(Shin, [0.0329, -0.91884, -0.0177]),
            Fixed(Foot, [0.06783, -0.02415, -0.02258]),
        ],
    },
    MuscleData {
        name: "Peroneus brevis",
        parameters: [435.0, 0.05, 0.161, 0.08727],
        path: &[
            Fixed(Shin, [-0.007, -0.61535, 0.0325]),
            Fixed(Shin, [-0.0198, -0.97302, 0.0283]),
            Fixed(Shin, [-0.0144, -0.99884, 0.0289]),
            Fixed(Foot, [-0.00167, -0.01495, 0.03122]),
            Fixed(Foot, [0.01893, -0.02005, 0.04222]),
        ],
    },
    MuscleData {
        name: "Peroneus longus",
        parameters: [943.0, 0.049, 0.345, 0.17453],
        path: &[
            Fixed(Shin, [0.0005, -0.36465, 0.0362]),
            Fixed(Shin, [-0.0207, -0.97791, 0.0286]),
            Fixed(Shin, [-0.0162, -1.00442, 0.0289]),
            Fixed(Foot, [-0.00497, -0.01895, 0.03002]),
            Fixed(Foot, [0.01933, -0.03135, 0.03632]),
            Fixed(Foot, [0.03643, -0.03505, 0.01972]),
            Fixed(Foot, [0.07153, -0.03345, -0.01048]),
        ],
    },
    MuscleData {
        name: "Peroneus tertius",
        parameters: [180.0, 0.079, 0.1, 0.22689],
        path: &[
            Fixed(Shin, [0.001, -0.65209, 0.0231]),
            Fixed(Shin, [0.0229, -0.94628, 0.0159]),
            Fixed(Foot, [0.03693, -0.01915, 0.03782]),
        ],
    },
    MuscleData {
        name: "Extensor digitorum longus",
        parameters: [512.0, 0.102, 0.345, 0.13963],
        path: &[
            Fixed(Shin, [0.0032, -0.32116, 0.0276]),
            Fixed(Shin, [0.0289, -0.93186, 0.0072]),
            Fixed(Foot, [0.04343, -0.00315, 0.00782]),
            Fixed(Foot, [0.11283, -0.03645, 0.02092]),
            Fixed(Toes, [0.13033, -0.03925, 0.0243]),
            Fixed(Toes, [0.17433, -0.04435, 0.034]),
        ],
    },
    MuscleData {
        name: "Extensor hallucis longus",
        parameters: [162.0, 0.111, 0.305, 0.10472],
        path: &[
            Fixed(Shin, [0.0012, -0.41093, 0.0228]),
            Fixed(Shin, [0.0326, -0.92674, -0.0085]),
            Fixed(Foot, [0.04823, -0.00305, -0.01318]),
            Fixed(Foot, [0.08053, -0.01105, -0.01778]),
            Fixed(Foot, [0.12463, -0.02805, -0.02008]),
            Fixed(Toes, [0.15983, -0.03985, -0.0155]),
            Fixed(Toes, [0.18633, -0.04055, -0.0096]),
        ],
    },
    MuscleData {
        name: "Erector spinae",
        parameters: [2500.0, 0.12, 0.03, 0.0],
        path: &[
            Fixed(Pelvis, [-0.0693, 0.11, -0.0399]),
            Fixed(Trunk, [-0.085, 0.2576, -0.0594]),
        ],
    },
    MuscleData {
        name: "Internal oblique",
        parameters: [900.0, 0.1, 0.1, 0.0],
        path: &[
            Fixed(Pelvis, [0.0307, 0.1361, 0.0322]),
            Fixed(Trunk, [0.04, 0.3076, -0.0685]),
        ],
    },
    MuscleData {
        name: "External oblique",
        parameters: [900.0, 0.12, 0.14, 0.0],
        path: &[
            Fixed(Pelvis, [0.0407, 0.0025, -0.0735]),
            Fixed(Trunk, [0.035, 0.2576, 0.0265]),
        ],
    },
    MuscleData {
        name: "Triceps (long)",
        parameters: [798.52, 0.134, 0.143, 0.20944],
        path: &[
            Fixed(Shoulder, [-0.0361, -0.00673, -0.02277]),
            Fixed(UpperArm, [-0.02954, -0.39397, -0.00179]),
            Fixed(UpperArm, [-0.0366, -0.77951, -0.00258]),
            Fixed(UpperArm, [-0.02305, -0.92138, -0.00075]),
            Fixed(Forearm, [-0.0219, 0.01046, -0.00078]),
        ],
    },
    MuscleData {
        name: "Triceps (lateral)",
        parameters: [624.3, 0.1138, 0.098, 0.15708],
        path: &[
            Fixed(UpperArm, [-0.00865, -0.43547, 0.00964]),
            Fixed(UpperArm, [-0.02649, -0.50028, 0.01543]),
            Fixed(UpperArm, [-0.0366, -0.77951, -0.00258]),
            Fixed(UpperArm, [-0.02305, -0.92138, -0.00075]),
            Fixed(Forearm, [-0.0219, 0.01046, -0.00078]),
        ],
    },
    MuscleData {
        name: "Triceps (medial)",
        parameters: [624.3, 0.1138, 0.0908, 0.15708],
        path: &[
            Fixed(UpperArm, [-0.01126, -0.47159, -0.00326]),
            Fixed(UpperArm, [-0.02919, -0.52132, -0.00439]),
            Fixed(UpperArm, [-0.0366, -0.77951, -0.00258]),
            Fixed(UpperArm, [-0.02305, -0.92138, -0.00075]),
            Fixed(Forearm, [-0.0219, 0.01046, -0.00078]),
        ],
    },
    MuscleData {
        name: "Biceps (long)",
        parameters: [624.3, 0.1157, 0.2723, 0.0],
        path: &[
            Fixed(Shoulder, [-0.02169, 0.01047, -0.02205]),
            Fixed(Shoulder, [-0.0114, 0.02091, -0.01361]),
            Fixed(UpperArm, [0.02131, 0.06174, 0.01028]),
            Fixed(UpperArm, [0.02367, -0.0176, 0.01223]),
            Fixed(UpperArm, [0.01286, -0.09735, 0.00256]),
            Fixed(UpperArm, [0.00906, -0.26639, 0.00163]),
            Fixed(UpperArm, [0.01448, -0.41753, 0.00538]),
            Fixed(UpperArm, [0.01912, -0.60399, 0.00113]),
            Fixed(Forearm, [0.00751, -0.04839, 0.02179]),
        ],
    },
    MuscleData {
        name: "Biceps (short)",
        parameters: [435.56, 0.1321, 0.1923, 0.0],
        path: &[
            Fixed(Shoulder, [0.02222, -0.00531, -0.03525]),
            Fixed(Shoulder, [0.01047, -0.03304, -0.02493]),
            Fixed(UpperArm, [0.00958, -0.26088, -0.0078]),
            Fixed(UpperArm, [0.01448, -0.41753, -0.00565]),
            Fixed(UpperArm, [0.01912, -0.60399, 0.00113]),
            Fixed(Forearm, [0.00751, -0.04839, 0.02179]),
        ],
    },
    MuscleData {
        name: "Brachialis",
        parameters: [987.26, 0.0858, 0.0535, 0.0],
        path: &[
            Fixed(UpperArm, [0.00315, -0.59883, 0.00377]),
            Fixed(Forearm, [-0.0032, -0.0239, 0.0009]),
        ],
    },
];
