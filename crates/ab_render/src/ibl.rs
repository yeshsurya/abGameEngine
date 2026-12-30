//! Procedural lookup tables & micro-detail textures for photorealistic human rendering.
//!
//! Generates:
//! - Pre-Integrated Skin Subsurface Scattering (SSS) LUT (Penner & Borshukov 6-Gaussian diffusion)
//! - Seamless tileable skin pore & micro-wrinkle tangent-space normal + micro-roughness map
//! - Procedural radial iris, limbal ring, pupil, and warm sclera eyeball texture

use std::f32::consts::{PI, TAU};

/// CPU-side RGBA8 procedural 2D texture ready for upload to `wgpu`.
#[derive(Clone, Debug)]
pub struct ProceduralTexture2D {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Evaluates the classic d'Eon & Luebke 6-Gaussian human skin diffusion profile at distance `r` (mm).
///
/// Each Gaussian component uses the 1D marginal normalization `1 / sqrt(2 * pi * v)` so that
/// integrating over a ring slice preserves per-channel energy balance (`R=G=B=1` on flat lit skin)
/// while letting long-wavelength red/orange hemoglobin scatter deep across the shadow terminator.
#[inline]
fn skin_diffusion_profile(r: f32) -> [f32; 3] {
    // (variance_mm2, [weight_r, weight_g, weight_b])
    const GAUSSIANS: [(f32, [f32; 3]); 6] = [
        (0.0064, [0.233, 0.455, 0.649]),
        (0.0484, [0.100, 0.336, 0.344]),
        (0.1870, [0.118, 0.198, 0.000]),
        (0.5670, [0.113, 0.007, 0.007]),
        (1.9900, [0.358, 0.004, 0.000]),
        (7.4100, [0.078, 0.000, 0.000]),
    ];

    let r2 = r * r;
    let mut sum = [0.0_f32; 3];
    for &(v, w) in &GAUSSIANS {
        let norm = 1.0 / (TAU * v).sqrt();
        let g = norm * (-r2 / (2.0 * v)).exp();
        sum[0] += w[0] * g;
        sum[1] += w[1] * g;
        sum[2] += w[2] * g;
    }
    sum
}

/// Generates a Pre-Integrated Skin Subsurface Scattering LUT (`size x size`, RGBA8 linear).
///
/// - **X (`u`)**: `NdotL * 0.5 + 0.5` in `[0, 1]` (`u = 0` is backlit `-1`, `u = 0.5` is terminator `0`, `u = 1` is direct `+1`).
/// - **Y (`v`)**: Surface curvature `1 / R` mapped to `[0, 1]` (`v = 0` is flat Lambertian, `v = 1` is high curvature like nose/ears/lips).
/// - **RGB**: Linear scattered diffuse irradiance showing warm red/orange hemoglobin bleed across the shadow terminator.
pub fn generate_skin_sss_lut(size: u32) -> ProceduralTexture2D {
    let size = size.max(1);
    let mut rgba8 = vec![0u8; (size * size * 4) as usize];

    // Precompute ring quadrature samples over [-PI, PI].
    const SAMPLES: usize = 72;
    let dx = TAU / SAMPLES as f32;
    let mut sample_angles = [0.0_f32; SAMPLES];
    let mut sample_chords = [0.0_f32; SAMPLES];
    for i in 0..SAMPLES {
        let x = -PI + (i as f32 + 0.5) * dx;
        sample_angles[i] = x;
        sample_chords[i] = 2.0 * (x.abs() * 0.5).sin();
    }

    let denom_size = (size.saturating_sub(1)).max(1) as f32;

    for y in 0..size {
        let v = (y as f32 + 0.5) / size as f32;
        // Curvature in mm^-1: near-zero at v=0 (flat), up to ~0.90 mm^-1 at v=1 (tight curves).
        let curvature = (y as f32 / denom_size) * 0.90;
        let radius = if curvature < 1e-4 {
            1e4_f32
        } else {
            1.0 / curvature
        };

        // Precompute diffusion kernel along the ring for this row's curvature.
        let mut weights = [[0.0_f32; 3]; SAMPLES];
        let mut norm = [0.0_f32; 3];
        if curvature >= 1e-4 {
            for i in 0..SAMPLES {
                let d = radius * sample_chords[i];
                let p = skin_diffusion_profile(d);
                weights[i] = p;
                norm[0] += p[0];
                norm[1] += p[1];
                norm[2] += p[2];
            }
        }

        for x in 0..size {
            let u = x as f32 / denom_size;
            let cos_theta = (u * 2.0 - 1.0).clamp(-1.0, 1.0);

            let rgb = if curvature < 1e-4 || norm[0] <= 1e-12 {
                // Flat limit approaches pure Lambertian response.
                let lambert = cos_theta.max(0.0);
                [lambert, lambert, lambert]
            } else {
                let theta = cos_theta.acos();
                let mut acc = [0.0_f32; 3];
                for i in 0..SAMPLES {
                    let ndotl = (theta + sample_angles[i]).cos().max(0.0);
                    let w = weights[i];
                    acc[0] += ndotl * w[0];
                    acc[1] += ndotl * w[1];
                    acc[2] += ndotl * w[2];
                }
                // Slight subtle dermal hemoglobin warmth boost across the terminator region.
                let r = (acc[0] / norm[0]).clamp(0.0, 1.0);
                let g = (acc[1] / norm[1]).clamp(0.0, 1.0);
                let b = (acc[2] / norm[2]).clamp(0.0, 1.0);
                let terminator_band = (1.0 - (cos_theta * 1.6).abs()).clamp(0.0, 1.0) * v;
                [
                    (r + terminator_band * 0.045).clamp(0.0, 1.0),
                    (g + terminator_band * 0.008).clamp(0.0, 1.0),
                    b,
                ]
            };

            let idx = ((y * size + x) * 4) as usize;
            rgba8[idx] = to_u8(rgb[0]);
            rgba8[idx + 1] = to_u8(rgb[1]);
            rgba8[idx + 2] = to_u8(rgb[2]);
            rgba8[idx + 3] = 255;
        }
    }

    ProceduralTexture2D {
        width: size,
        height: size,
        rgba8,
    }
}

/// Generates a seamlessly tileable skin pore & micro-wrinkle tangent-space normal map (`size x size`).
///
/// - **RGB**: Tangent-space normal (`(0.5, 0.5, 1.0)` = flat surface).
/// - **A**: Micro-roughness variation (`0.5` = neutral; pores & creases are rougher, plateaus smoother).
pub fn generate_pore_detail_normal(size: u32) -> ProceduralTexture2D {
    let size = size.max(1);
    let n = size as usize;
    let mut height = vec![0.0_f32; n * n];
    let mut rough_var = vec![0.5_f32; n * n];

    let inv_size = 1.0 / size as f32;

    for y in 0..n {
        let v = y as f32 * inv_size;
        for x in 0..n {
            let u = x as f32 * inv_size;

            // Layer 1 & 2: Seamless cellular Voronoi pore dimples (two complementary scales).
            let d1 = periodic_worley_f1(u, v, 14, 101);
            let d2 = periodic_worley_f1(u, v, 26, 239);
            let pore1 = 1.0 - smoothstep(0.06, 0.24, d1);
            let pore2 = 1.0 - smoothstep(0.05, 0.20, d2);
            let pore_depth = pore1 * 0.58 + pore2 * 0.34;

            // Layer 3: Polygonal dermal micro-wrinkles (Langer's lines / fine skin triangulation).
            let warp_u = u + (periodic_value_noise(u, v, 6, 311) - 0.5) * 0.035;
            let warp_v = v + (periodic_value_noise(u, v, 6, 419) - 0.5) * 0.035;
            let ridge1 = 1.0 - (periodic_value_noise(warp_u, warp_v, 10, 521) * 2.0 - 1.0).abs();
            let ridge2 = 1.0 - (periodic_value_noise(warp_u + 0.37, warp_v + 0.19, 18, 643) * 2.0 - 1.0).abs();
            let crease = ridge1.powf(3.0) * 0.30 + ridge2.powf(3.5) * 0.18;

            // Layer 4: Ultra-fine organic skin grain.
            let grain = (periodic_value_noise(u, v, 36, 787) - 0.5) * 0.10;

            let h = 0.72 - pore_depth * 0.48 - crease * 0.35 + grain;
            let idx = y * n + x;
            height[idx] = h;

            // Pores and creases trap light (slightly rougher); smooth dermal ridges catch oil sheen.
            let r_delta = (pore_depth * 0.32 + crease * 0.22 - grain * 0.4).clamp(-0.32, 0.38);
            rough_var[idx] = (0.46 + r_delta).clamp(0.12, 0.92);
        }
    }

    let mut rgba8 = vec![0u8; n * n * 4];
    // Scale gradient strength gently so normals look like natural human epidermis, not rough stone.
    let strength = 2.4_f32;

    for y in 0..n {
        let ym = (y + n - 1) % n;
        let yp = (y + 1) % n;
        for x in 0..n {
            let xm = (x + n - 1) % n;
            let xp = (x + 1) % n;

            let h_l = height[y * n + xm];
            let h_r = height[y * n + xp];
            let h_u = height[ym * n + x];
            let h_d = height[yp * n + x];

            let dx = (h_r - h_l) * strength;
            let dy = (h_d - h_u) * strength;
            let nx = -dx;
            let ny = -dy;
            let nz = 1.0_f32;
            let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();

            let idx = (y * n + x) * 4;
            rgba8[idx] = to_u8(nx * inv_len * 0.5 + 0.5);
            rgba8[idx + 1] = to_u8(ny * inv_len * 0.5 + 0.5);
            rgba8[idx + 2] = to_u8(nz * inv_len * 0.5 + 0.5);
            rgba8[idx + 3] = to_u8(rough_var[y * n + x]);
        }
    }

    ProceduralTexture2D {
        width: size,
        height: size,
        rgba8,
    }
}

/// Generates a procedural photorealistic human eyeball texture (`size x size`, RGBA8 sRGB).
///
/// Centered at UV `(0.5, 0.5)`:
/// - Deep black pupil (`r < 0.105`)
/// - Radial stroma fibers + golden-amber collarette + hazel/steel-blue iris (`0.105..0.285`)
/// - Dark slate limbal ring (`0.255..0.295`)
/// - Warm ivory sclera transitioning to soft pinkish vascular tint toward the UV border (`r > 0.295`)
pub fn generate_iris_eye_texture(size: u32) -> ProceduralTexture2D {
    let size = size.max(1);
    let mut rgba8 = vec![0u8; (size * size * 4) as usize];
    let inv_size = 1.0 / size as f32;

    for y in 0..size {
        let v = (y as f32 + 0.5) * inv_size;
        for x in 0..size {
            let u = (x as f32 + 0.5) * inv_size;
            let dx = u - 0.5;
            let dy = v - 0.5;
            let r = (dx * dx + dy * dy).sqrt();
            let angle = dy.atan2(dx); // [-PI, PI]
            let angle_norm = (angle + PI) / TAU; // [0, 1), periodic

            // Radial fiber noise sampled on a periodic angular domain (zero seam at +-PI).
            let radial_f1 = periodic_value_noise(angle_norm, r * 1.4, 42, 17);
            let radial_f2 = periodic_value_noise(angle_norm, r * 2.8, 96, 53);
            let crypts = periodic_value_noise(angle_norm, r * 5.0, 24, 97);
            let fibers = radial_f1 * 0.55 + radial_f2 * 0.30 + crypts * 0.15;

            // Iris normalized radius t in [0, 1] from pupil edge (0.105) to limbus (0.285).
            let iris_t = ((r - 0.105) / (0.285 - 0.105)).clamp(0.0, 1.0);

            // Base iris palette: warm amber collarette near pupil, rich hazel-teal-blue mid-stroma,
            // deep indigo-slate outer zone.
            let inner_amber = [0.56_f32, 0.39, 0.17];
            let mid_hazel_blue = [0.24_f32, 0.40, 0.44];
            let outer_deep = [0.11_f32, 0.18, 0.24];

            let collarette_blend = 1.0 - smoothstep(0.08, 0.46, iris_t + (radial_f1 - 0.5) * 0.16);
            let outer_blend = smoothstep(0.45, 0.92, iris_t);

            let mut iris_col = lerp3(mid_hazel_blue, outer_deep, outer_blend);
            iris_col = lerp3(iris_col, inner_amber, collarette_blend * 0.82);

            // Modulate stroma with radial fibers and concentric contraction furrows.
            let furrow = (iris_t * 18.0 + radial_f1 * 2.0).sin() * 0.5 + 0.5;
            let fiber_boost = 0.68 + fibers * 0.68 - (1.0 - furrow) * 0.08 * smoothstep(0.35, 0.85, iris_t);
            iris_col[0] = (iris_col[0] * fiber_boost).clamp(0.0, 1.0);
            iris_col[1] = (iris_col[1] * fiber_boost).clamp(0.0, 1.0);
            iris_col[2] = (iris_col[2] * fiber_boost).clamp(0.0, 1.0);

            // Subtle dark limbal ring framing the outer iris border.
            let limbus = smoothstep(0.248, 0.278, r) * (1.0 - smoothstep(0.285, 0.308, r));
            iris_col = lerp3(iris_col, [0.055, 0.075, 0.105], limbus * 0.82);

            // Deep jet-black pupil at the center with smooth antialiased edge.
            let pupil_edge = smoothstep(0.095, 0.112, r);
            let pupil_col = [0.024_f32, 0.022, 0.028];
            let iris_with_pupil = lerp3(pupil_col, iris_col, pupil_edge);

            // Sclera: warm ivory white near limbus grading to warm pinkish vascular edge.
            let sclera_ivory = [0.95_f32, 0.925, 0.895];
            let sclera_warm_edge = [0.90_f32, 0.74, 0.70];
            let edge_t = smoothstep(0.31, 0.58, r);
            let mut sclera_col = lerp3(sclera_ivory, sclera_warm_edge, edge_t * 0.68);

            // Ultra-subtle outer scleral capillaries.
            let vein_noise = periodic_value_noise(angle_norm, r * 3.5, 28, 307);
            let vein = (1.0 - (vein_noise * 2.0 - 1.0).abs()).powf(8.0) * smoothstep(0.33, 0.48, r);
            sclera_col = lerp3(sclera_col, [0.78, 0.36, 0.34], vein * 0.22);

            // Soft limbal transition from iris into sclera.
            let sclera_mask = smoothstep(0.280, 0.304, r);
            let final_col = lerp3(iris_with_pupil, sclera_col, sclera_mask);

            let idx = ((y * size + x) * 4) as usize;
            rgba8[idx] = to_u8(final_col[0]);
            rgba8[idx + 1] = to_u8(final_col[1]);
            rgba8[idx + 2] = to_u8(final_col[2]);
            rgba8[idx + 3] = 255;
        }
    }

    ProceduralTexture2D {
        width: size,
        height: size,
        rgba8,
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Deterministic integer hash returning a float in `[0, 1)`.
#[inline]
fn hash2d(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// Seamlessly tileable 2D value noise with period `freq` along both U and V.
fn periodic_value_noise(u: f32, v: f32, freq: i32, seed: u32) -> f32 {
    let fx = u.rem_euclid(1.0) * freq as f32;
    let fy = v.rem_euclid(1.0) * freq as f32;

    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);

    let ix0 = x0.rem_euclid(freq);
    let iy0 = y0.rem_euclid(freq);
    let ix1 = (ix0 + 1).rem_euclid(freq);
    let iy1 = (iy0 + 1).rem_euclid(freq);

    let n00 = hash2d(ix0, iy0, seed);
    let n10 = hash2d(ix1, iy0, seed);
    let n01 = hash2d(ix0, iy1, seed);
    let n11 = hash2d(ix1, iy1, seed);

    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

/// Seamlessly tileable Worley (cellular) F1 distance on a periodic `cells x cells` grid.
fn periodic_worley_f1(u: f32, v: f32, cells: i32, seed: u32) -> f32 {
    let gx = u.rem_euclid(1.0) * cells as f32;
    let gy = v.rem_euclid(1.0) * cells as f32;
    let cx = gx.floor() as i32;
    let cy = gy.floor() as i32;
    let fx = gx - cx as f32;
    let fy = gy - cy as f32;

    let mut min_dist_sq = 8.0_f32;
    for oy in -1..=1 {
        for ox in -1..=1 {
            let nx = (cx + ox).rem_euclid(cells);
            let ny = (cy + oy).rem_euclid(cells);
            let jx = 0.15 + 0.70 * hash2d(nx, ny, seed);
            let jy = 0.15 + 0.70 * hash2d(nx, ny, seed.wrapping_add(997));
            let dx = (ox as f32 + jx) - fx;
            let dy = (oy as f32 + jy) - fy;
            let d2 = dx * dx + dy * dy;
            if d2 < min_dist_sq {
                min_dist_sq = d2;
            }
        }
    }
    min_dist_sq.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_sss_lut_valid_and_warm_terminator() {
        let size = 64;
        let lut = generate_skin_sss_lut(size);
        assert_eq!(lut.width, size);
        assert_eq!(lut.height, size);
        assert_eq!(lut.rgba8.len(), (size * size * 4) as usize);

        // Fully lit (u = 1.0, flat y = 0) should be near 255.
        let lit_idx = ((0 * size + (size - 1)) * 4) as usize;
        assert!(lut.rgba8[lit_idx] >= 250);
        assert!(lut.rgba8[lit_idx + 1] >= 250);
        assert!(lut.rgba8[lit_idx + 2] >= 250);
        assert_eq!(lut.rgba8[lit_idx + 3], 255);

        // Backlit (u = 0.0, flat y = 0) should be dark.
        let dark_idx = 0;
        assert!(lut.rgba8[dark_idx] < 10);
        assert!(lut.rgba8[dark_idx + 2] < 10);

        // Across the shadow terminator (u ~ 0.45..0.5, high curvature y = 52),
        // red hemoglobin scatter must exceed blue scatter.
        let term_x = size / 2 - 2;
        let term_y = (size * 4) / 5;
        let term_idx = ((term_y * size + term_x) * 4) as usize;
        let r = lut.rgba8[term_idx];
        let g = lut.rgba8[term_idx + 1];
        let b = lut.rgba8[term_idx + 2];
        assert!(
            r > g && g >= b && r > b + 5,
            "Expected warm red>green>=blue terminator bleed, got RGB=({r}, {g}, {b})"
        );
    }

    #[test]
    fn pore_detail_normal_valid_tangent_space() {
        let size = 64;
        let tex = generate_pore_detail_normal(size);
        assert_eq!(tex.width, size);
        assert_eq!(tex.height, size);
        assert_eq!(tex.rgba8.len(), (size * size * 4) as usize);

        let mut z_sum: u64 = 0;
        let mut min_x: u8 = 255;
        let mut max_x: u8 = 0;
        let mut min_a: u8 = 255;
        let mut max_a: u8 = 0;

        for chunk in tex.rgba8.chunks_exact(4) {
            min_x = min_x.min(chunk[0]);
            max_x = max_x.max(chunk[0]);
            z_sum += chunk[2] as u64;
            min_a = min_a.min(chunk[3]);
            max_a = max_a.max(chunk[3]);
        }

        let avg_z = z_sum as f32 / (size * size) as f32;
        assert!(avg_z > 200.0, "Tangent normal Z should point strongly +Z, avg_z={avg_z}");
        assert!(max_x > min_x + 20, "Normal X should have pore/wrinkle variation");
        assert!(max_a > min_a + 15, "Alpha should contain micro-roughness variation");
    }

    #[test]
    fn iris_eye_texture_has_pupil_iris_and_sclera() {
        let size = 64;
        let tex = generate_iris_eye_texture(size);
        assert_eq!(tex.width, size);
        assert_eq!(tex.height, size);
        assert_eq!(tex.rgba8.len(), (size * size * 4) as usize);

        // Center pixel = dark pupil.
        let center = ((size / 2 * size + size / 2) * 4) as usize;
        assert!(tex.rgba8[center] < 25);
        assert!(tex.rgba8[center + 1] < 25);
        assert!(tex.rgba8[center + 2] < 25);

        // Mid-iris pixel (r ~ 0.19 -> offset ~12 px from center).
        let iris = ((size / 2 * size + (size / 2 + 12)) * 4) as usize;
        let iris_luma = tex.rgba8[iris] as u32 + tex.rgba8[iris + 1] as u32 + tex.rgba8[iris + 2] as u32;
        assert!(iris_luma > 100, "Mid-iris should be noticeably brighter than pupil");

        // Corner pixel = bright warm sclera.
        let corner = 0;
        assert!(tex.rgba8[corner] > 180);
        assert!(tex.rgba8[corner + 1] > 160);
        assert!(tex.rgba8[corner + 2] > 150);
        assert_eq!(tex.rgba8[corner + 3], 255);
    }
}
