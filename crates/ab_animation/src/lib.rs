//! `ab_animation` — Skeletal skinning, keyframe clips, analytic two-bone IK,
//! physiological look-at, and FACS/ARKit-style facial blendshapes for `abGameEngine`.

pub mod clip;
pub mod composition;
pub mod gait;
pub mod humanoid;
pub mod morph;
pub mod muscle;
mod muscle_data;
pub mod proportions;
pub mod ragdoll;
pub mod skeleton;

pub use clip::{AnimationClip, AnimationPlayer, JointTrack, MorphTrack};
pub use composition::{BmiClass, BodyComposition};
pub use gait::WalkCycle;
pub use humanoid::{
    finger_joint, BodyProfile, HumanBone, Humanoid, JointAngles, JointLimits, Segment, Side,
};
pub use morph::{apply_morphs, FacialExpression, FacialRig, MorphTarget};
pub use muscle::{Muscle, MuscleState, Musculature, TorqueRequest};
pub use proportions::{FaceLandmarks, LandmarkWarp, ProportionStandard, RatioCheck, PHI};
pub use ragdoll::{Drive, Ragdoll};
pub use skeleton::{
    compute_look_at_rotation, solve_two_bone_ik, Joint, Pose, Skeleton, MAX_SKIN_JOINTS,
};

#[cfg(test)]
mod tests {
    use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    use ab_math::{Mat4, Quat, Transform, Vec3};

    use super::*;

    #[test]
    fn skeleton_hierarchy_and_skin_matrices() {
        let root_rest = Transform::from_xyz(0.0, 1.0, 0.0);
        let child_rest = Transform::from_xyz(0.0, 1.0, 0.0);
        let tip_rest = Transform::from_xyz(1.0, 0.0, 0.0);

        let root_bind = root_rest.to_matrix();
        let child_bind = root_bind * child_rest.to_matrix();
        let tip_bind = child_bind * tip_rest.to_matrix();

        let skeleton = Skeleton::new(vec![
            Joint {
                name: "root".into(),
                parent: None,
                rest_transform: root_rest,
                inverse_bind_matrix: root_bind.inverse(),
            },
            Joint {
                name: "child".into(),
                parent: Some(0),
                rest_transform: child_rest,
                inverse_bind_matrix: child_bind.inverse(),
            },
            Joint {
                name: "tip".into(),
                parent: Some(1),
                rest_transform: tip_rest,
                inverse_bind_matrix: tip_bind.inverse(),
            },
        ]);

        assert_eq!(skeleton.find_joint("root"), Some(0));
        assert_eq!(skeleton.find_joint("child"), Some(1));
        assert_eq!(skeleton.find_joint("tip"), Some(2));
        assert_eq!(skeleton.find_joint("missing"), None);

        let rest_pose = skeleton.rest_pose();
        let rest_world = skeleton.compute_world_matrices(&rest_pose);
        assert!((rest_world[0].transform_point3(Vec3::ZERO) - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        assert!((rest_world[1].transform_point3(Vec3::ZERO) - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5);
        assert!((rest_world[2].transform_point3(Vec3::ZERO) - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-5);

        let rest_skin = skeleton.compute_skin_matrices(&rest_pose);
        assert_eq!(rest_skin.len(), MAX_SKIN_JOINTS);
        for mat in &rest_skin {
            let diff = (*mat - Mat4::IDENTITY).to_cols_array().iter().fold(0.0_f32, |acc, v| acc.max(v.abs()));
            assert!(diff < 1e-5, "rest skin matrix should be identity, max diff = {diff}");
        }

        // Rotate `child` by +90 deg around Z: `tip` swings from (1, 2, 0) to (0, 3, 0).
        let mut bent_pose = rest_pose;
        bent_pose.local_transforms[1].rotation = Quat::from_rotation_z(FRAC_PI_2);
        let bent_world = skeleton.compute_world_matrices(&bent_pose);
        let tip_world_pos = bent_world[2].transform_point3(Vec3::ZERO);
        assert!(
            (tip_world_pos - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5,
            "expected tip at (0, 3, 0), got {tip_world_pos:?}"
        );

        let bent_skin = skeleton.compute_skin_matrices(&bent_pose);
        let skinned_bind_vertex = bent_skin[2].transform_point3(Vec3::new(1.0, 2.0, 0.0));
        assert!(
            (skinned_bind_vertex - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5,
            "expected skinned bind vertex at (0, 3, 0), got {skinned_bind_vertex:?}"
        );
    }

    #[test]
    fn pose_blend_slerp_midpoint() {
        let a = Pose {
            local_transforms: vec![Transform {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            }],
        };
        // Negated quaternion tests shortest-path double-cover handling.
        let b = Pose {
            local_transforms: vec![Transform {
                position: Vec3::new(2.0, 4.0, 6.0),
                rotation: -Quat::from_rotation_y(FRAC_PI_2),
                scale: Vec3::splat(3.0),
            }],
        };

        let mid = Pose::blend(&a, &b, 0.5);
        let t = mid.local_transforms[0];

        assert!((t.position - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!((t.scale - Vec3::splat(2.0)).length() < 1e-5);

        let expected_dir = Quat::from_rotation_y(FRAC_PI_4) * Vec3::Z;
        let actual_dir = t.rotation * Vec3::Z;
        assert!(
            (actual_dir - expected_dir).length() < 1e-5,
            "expected 45 deg slerp midpoint {expected_dir:?}, got {actual_dir:?}"
        );
    }

    #[test]
    fn animation_clip_sampling_interpolates_keys() {
        let clip = AnimationClip {
            name: "wave".into(),
            duration: 2.0,
            joint_tracks: vec![JointTrack {
                joint_index: 0,
                times: vec![0.0, 1.0, 2.0],
                translations: vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(2.0, 4.0, 0.0),
                ],
                rotations: vec![
                    Quat::IDENTITY,
                    Quat::from_rotation_y(FRAC_PI_2),
                    Quat::IDENTITY,
                ],
                scales: vec![Vec3::ONE, Vec3::splat(2.0), Vec3::ONE],
            }],
            morph_tracks: vec![MorphTrack {
                target_name: "smile".into(),
                times: vec![0.0, 1.0, 2.0],
                weights: vec![0.0, 1.0, 0.5],
            }],
        };

        let base_pose = Pose {
            local_transforms: vec![Transform::IDENTITY],
        };

        let mut player = AnimationPlayer::new();
        player.advance(0.5, clip.duration);
        assert!((player.time - 0.5).abs() < 1e-6);

        let sampled = player.sample_pose(&clip, &base_pose);
        let t = sampled.local_transforms[0];
        assert!((t.position - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
        assert!((t.scale - Vec3::splat(1.5)).length() < 1e-5);
        let rot_dir = t.rotation * Vec3::Z;
        let expected_dir = Quat::from_rotation_y(FRAC_PI_4) * Vec3::Z;
        assert!((rot_dir - expected_dir).length() < 1e-5);

        let morphs = player.sample_morphs(&clip);
        assert_eq!(morphs.len(), 1);
        assert_eq!(morphs[0].0, "smile");
        assert!((morphs[0].1 - 0.5).abs() < 1e-5);

        // Advance into second interval [1.0, 2.0]
        player.advance(1.0, clip.duration);
        assert!((player.time - 1.5).abs() < 1e-6);
        let sampled2 = player.sample_pose(&clip, &base_pose);
        assert!((sampled2.local_transforms[0].position - Vec3::new(2.0, 2.0, 0.0)).length() < 1e-5);
        let morphs2 = player.sample_morphs(&clip);
        assert!((morphs2[0].1 - 0.75).abs() < 1e-5);

        // Wrap around when looping
        player.advance(1.0, clip.duration);
        assert!((player.time - 0.5).abs() < 1e-6);
    }

    #[test]
    fn two_bone_ik_reaches_target() {
        // 1. Planar arm test with explicit pole vector
        let root = Vec3::ZERO;
        let mid = Vec3::new(1.0, 0.0, 0.0);
        let end = Vec3::new(2.0, 0.0, 0.0);
        let target = Vec3::new(1.0, 1.0, 0.0);
        let pole = Vec3::new(0.0, 1.0, 0.0);

        let (root_rot, mid_rot) = solve_two_bone_ik(root, mid, end, target, pole);
        let new_mid = root + root_rot * (mid - root);
        let new_end = new_mid + (root_rot * mid_rot) * (end - mid);

        assert!(
            (new_end - target).length() < 1e-4,
            "planar IK end {new_end:?} missed target {target:?}"
        );
        assert!(((new_mid - root).length() - 1.0).abs() < 1e-5);
        assert!(((new_end - new_mid).length() - 1.0).abs() < 1e-5);
        assert!(new_mid.y > 0.5, "mid joint should bend toward +Y pole, got {new_mid:?}");

        // 2. General 3D non-coplanar test with unequal bone lengths
        let root3 = Vec3::new(0.2, 1.5, -0.3);
        let mid3 = Vec3::new(0.2, 1.0, -0.3); // l1 = 0.5
        let end3 = Vec3::new(0.2, 0.6, -0.3); // l2 = 0.4
        let target3 = Vec3::new(0.5, 1.1, 0.25);
        let pole3 = Vec3::new(0.0, 0.0, -1.0);

        let (r3, m3) = solve_two_bone_ik(root3, mid3, end3, target3, pole3);
        let new_mid3 = root3 + r3 * (mid3 - root3);
        let new_end3 = new_mid3 + (r3 * m3) * (end3 - mid3);

        assert!(
            (new_end3 - target3).length() < 1e-4,
            "3D IK end {new_end3:?} missed target {target3:?}"
        );
        assert!(((new_mid3 - root3).length() - 0.5).abs() < 1e-4);
        assert!(((new_end3 - new_mid3).length() - 0.4).abs() < 1e-4);

        // 3. Unreachable target extends fully along target direction without NaN
        let far_target = Vec3::new(5.0, 0.0, 0.0);
        let (rf, mf) = solve_two_bone_ik(root, mid, end, far_target, pole);
        let far_mid = root + rf * (mid - root);
        let far_end = far_mid + (rf * mf) * (end - mid);
        assert!(far_end.is_finite());
        assert!((far_end - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4);
    }

    #[test]
    fn look_at_rotation_clamps_yaw_and_pitch() {
        let forward = -Vec3::Z;
        let max_yaw = 45.0_f32.to_radians();
        let max_pitch = 30.0_f32.to_radians();

        // Within limits: aligns directly with target direction
        let mild_target = Vec3::new(0.25, 0.15, -1.0).normalize();
        let q_mild = compute_look_at_rotation(forward, mild_target, max_yaw, max_pitch);
        let looked = (q_mild * forward).normalize();
        assert!(
            (looked - mild_target).length() < 1e-4,
            "expected {mild_target:?}, got {looked:?}"
        );

        // Beyond limits: clamped to physiological bounds
        let extreme_target = Vec3::new(1.0, 1.0, 0.2).normalize();
        let q_clamped = compute_look_at_rotation(forward, extreme_target, max_yaw, max_pitch);
        let clamped_dir = (q_clamped * forward).normalize();
        let pitch = clamped_dir.y.asin();
        let yaw = clamped_dir.x.atan2(-clamped_dir.z);
        assert!(pitch <= max_pitch + 1e-4, "pitch exceeded clamp: {pitch}");
        assert!(yaw.abs() <= max_yaw + 1e-4, "yaw exceeded clamp: {yaw}");
    }

    #[test]
    fn facial_rig_morph_evaluation_and_blink_cycle() {
        let mut rig = FacialRig::new(vec![
            "smile".into(),
            "cheek_squint".into(),
            "jaw_open".into(),
            "blink".into(),
            "brow_up".into(),
        ]);

        rig.set_expression(FacialExpression::WarmSmile);

        let dt = 1.0 / 60.0;
        let mut max_blink = 0.0_f32;
        let mut post_blink_settled = false;
        let mut saw_blink_peak = false;

        // Run for 5.5 seconds: guarantees a full natural blink cycle (3.2 - 4.8s + 0.15s)
        for _ in 0..330 {
            rig.update_procedural_life(dt);
            let b = rig.get_weight("blink");
            if b > max_blink {
                max_blink = b;
            }
            if b > 0.85 {
                saw_blink_peak = true;
            } else if saw_blink_peak && b < 0.05 {
                post_blink_settled = true;
            }
        }

        assert!(
            max_blink > 0.85,
            "expected natural blink peak > 0.85, got {max_blink}"
        );
        assert!(
            post_blink_settled,
            "expected blink weight to return near 0 after 0.15s blink curve"
        );
        assert!(
            rig.get_weight("smile") > 0.8,
            "expected WarmSmile to converge smile weight, got {}",
            rig.get_weight("smile")
        );
        assert!(rig.breath_phase.is_finite() && rig.breath_phase >= 0.0);
        assert!(rig.eye_gaze_offset.is_finite());

        // Additive morph evaluation + normal renormalization
        let base_positions = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let base_normals = [Vec3::Y, Vec3::Y];
        let targets = [
            MorphTarget {
                name: "smile".into(),
                position_deltas: vec![Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.1, 0.2, 0.0)],
                normal_deltas: vec![Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.5)],
            },
            MorphTarget {
                name: "jaw_open".into(),
                position_deltas: vec![Vec3::new(0.0, -0.4, 0.0), Vec3::ZERO],
                normal_deltas: vec![Vec3::ZERO, Vec3::ZERO],
            },
        ];
        let weights = [0.5_f32, 0.25_f32];
        let mut out_positions = [Vec3::ZERO; 2];
        let mut out_normals = [Vec3::ZERO; 2];

        FacialRig::apply_morphs(
            &base_positions,
            &base_normals,
            &targets,
            &weights,
            &mut out_positions,
            &mut out_normals,
        );

        // v0: (0,0,0) + 0.5*(0,0.2,0) + 0.25*(0,-0.4,0) = (0, 0, 0)
        assert!((out_positions[0] - Vec3::ZERO).length() < 1e-5);
        // v1: (1,0,0) + 0.5*(0.1,0.2,0) = (1.05, 0.1, 0)
        assert!((out_positions[1] - Vec3::new(1.05, 0.1, 0.0)).length() < 1e-5);
        // Renormalized normals
        let expected_n0 = Vec3::new(0.25, 1.0, 0.0).normalize();
        let expected_n1 = Vec3::new(0.0, 1.0, 0.25).normalize();
        assert!((out_normals[0] - expected_n0).length() < 1e-5);
        assert!((out_normals[1] - expected_n1).length() < 1e-5);
        assert!((out_normals[0].length() - 1.0).abs() < 1e-5);
        assert!((out_normals[1].length() - 1.0).abs() < 1e-5);
    }
}
