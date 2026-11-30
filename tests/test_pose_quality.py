"""numpy checks for R3-hybrid's 4D-Humans quality gate (research.pose_quality)."""
import numpy as np
import pytest

from research import pose_quality as pq

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
REST = np.array([
    [0, 0, .95], [0, .09, .9], [0, -.09, .9], [0, 0, 1.05], [0, .09, .5], [0, -.09, .5], [0, 0, 1.2],
    [0, .09, .08], [0, -.09, .08], [0, 0, 1.3], [.1, .09, .02], [.1, -.09, .02], [0, 0, 1.5],
    [0, .08, 1.45], [0, -.08, 1.45], [0, 0, 1.65], [0, .18, 1.45], [0, -.18, 1.45], [0, .2, 1.18],
    [0, -.2, 1.18], [0, .2, .92], [0, -.2, .92], [0, .2, .85], [0, -.2, .85]])
IDENTITY = [1.0, 0.0, 0.0, 0.0]
# Camera looking along world +x: image x = -world y, image y = -world z, depth = world x.
CAMERA = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
LENS = {"fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0}


def about_y(degrees):
    half = np.radians(degrees) / 2
    return [float(np.cos(half)), 0.0, float(np.sin(half)), 0.0]


def frame(i, source="4d_humans", knee=0.0):
    body = [IDENTITY] * 23
    body[3] = about_y(knee)  # left knee (SMPL joint 4)
    return {"valid": True, "frame_idx": i, "timestamp_s": i / 10, "pose_source": source,
            "root_translation": [10.0, 0.1 * i, 0.0], "root_quat_wxyz": IDENTITY, "body_quats_wxyz": body}


def project(joints):
    local = joints @ CAMERA
    return local[:, :2] / local[:, 2:] * [LENS["fx"], LENS["fy"]] + [LENS["cx"], LENS["cy"]]


def keypoint_row(track_frame, uuid="p", shift=0.0, score=0.9):
    joints = pq.posed_joints(REST, PARENTS, track_frame["root_quat_wxyz"], track_frame["body_quats_wxyz"],
                             track_frame["root_translation"])
    pixels = project(joints)
    coco = np.zeros((17, 2))
    for c, j in pq.COCO_TO_SMPL:
        coco[c] = pixels[j]
    coco[:, 0] += shift
    top, bottom = pixels[:, 1].min(), pixels[:, 1].max()
    return {"uuid": uuid, "camera": "front", "frame": track_frame["frame_idx"], "keypoints_xy": coco.tolist(),
            "scores": [score] * 17, "bbox_xyxy": [0.0, float(top), 10.0, float(bottom)],
            "camera_rotation": CAMERA.tolist(), "camera_origin": [0.0, 0.0, 0.0], "intrinsics": LENS}


def manifest(uuid, frames, height):
    return {"observations": [{"uuid": uuid, "frame": f, "camera": "front", "usable": True,
                              "bbox_height_px": height, "smpl_valid": True, "pose_source": "4d_humans",
                              "bin": "far"} for f in frames]}


def test_posed_joints_match_rest_pose_plus_translation():
    joints = pq.posed_joints(REST, PARENTS, IDENTITY, [IDENTITY] * 23, [1.0, 2.0, 3.0])
    assert np.allclose(joints, REST + [1.0, 2.0, 3.0])


def test_posed_joints_rotate_children_about_the_parent():
    body = [IDENTITY] * 23
    body[3] = about_y(90)  # left knee bends: the ankle swings about the knee
    joints = pq.posed_joints(REST, PARENTS, IDENTITY, body, [0, 0, 0])
    knee, ankle = REST[4], joints[7]
    assert np.allclose(joints[4], knee)
    assert np.isclose(np.linalg.norm(ankle - knee), np.linalg.norm(REST[7] - REST[4]))
    assert np.isclose(ankle[2], knee[2], atol=1e-6)  # the shin now lies horizontal


def test_keypoints_that_agree_with_the_pose_make_good_frames():
    track = {"uuid": "p", "frames": [frame(i) for i in range(8)]}
    rows = [keypoint_row(f) for f in track["frames"]]
    rules = pq.QualityRules()
    verdict, records = pq.assess(track, REST, PARENTS, pq.tallest_boxes(manifest("p", range(8), 60)), rows, rules)
    assert all(r["good"] for r in records) and all(r["keypoint_error"] < 1e-6 for r in records)
    assert verdict["keep_4d_humans"] and verdict["good_fraction"] == 1.0


def test_disagreeing_keypoints_small_boxes_and_interpolated_frames_are_not_good():
    frames = [frame(0), frame(1), frame(2, source="omnire_interpolation"), frame(3)]
    track = {"uuid": "p", "frames": frames}
    rows = [keypoint_row(frames[0]), keypoint_row(frames[1], shift=60.0), keypoint_row(frames[2]),
            keypoint_row(frames[3])]
    tallest = pq.tallest_boxes(manifest("p", range(4), 60))
    tallest[("p", 3)] = 40.0
    records = pq.frame_quality(track, REST, PARENTS, tallest, rows, pq.QualityRules())
    assert [r["good"] for r in records] == [True, False, False, False]
    assert records[1]["keypoint_error"] > 0.15


def test_left_right_swaps_of_vitpose_are_forgiven():
    track_frame = frame(0, knee=40.0)
    row = keypoint_row(track_frame)
    coco = np.asarray(row["keypoints_xy"])
    for left, right in ((11, 12), (13, 14), (15, 16)):
        coco[[left, right]] = coco[[right, left]]
    row["keypoints_xy"] = coco.tolist()
    error = pq.keypoint_error(pq.posed_joints(REST, PARENTS, IDENTITY, track_frame["body_quats_wxyz"],
                                              track_frame["root_translation"]), row, pq.QualityRules())
    assert error < 1e-6


def test_unconfident_keypoints_fall_back_to_the_old_box_height():
    track = {"uuid": "p", "frames": [frame(0), frame(1)]}
    rows = [keypoint_row(f, score=0.1) for f in track["frames"]]
    tallest = {("p", 0): 90.0, ("p", 1): 60.0}
    records = pq.frame_quality(track, REST, PARENTS, tallest, rows, pq.QualityRules())
    assert [r["keypoint_error"] for r in records] == [None, None]
    assert [r["good"] for r in records] == [True, False]


def test_route_needs_enough_good_frames_and_fraction():
    rules = pq.QualityRules(min_frames=3, min_fraction=0.5)
    records = [{"frame": i, "measured": True, "box_px": 60, "keypoint_error": 0.05, "good": i < 3} for i in range(5)]
    assert pq.decide(records, rules)["keep_4d_humans"]
    records = [{"frame": i, "measured": True, "box_px": 60, "keypoint_error": 0.05, "good": i < 3} for i in range(8)]
    assert not pq.decide(records, rules)["keep_4d_humans"]


def test_clean_track_slerps_bad_frames_between_good_ones_only():
    frames = [frame(0, knee=0.0), frame(1, knee=80.0), frame(2, knee=40.0), frame(3, knee=-30.0)]
    cleaned = pq.clean_track({"uuid": "p", "frames": frames}, good_frames=[0, 2])
    after = cleaned["frames"]
    assert np.allclose(after[1]["body_quats_wxyz"][3], about_y(20.0))
    assert np.allclose(after[1]["root_translation"], [10.0, 0.1, 0.0])
    assert after[1]["pose_source"] == "hybrid_interpolation"
    assert after[3]["body_quats_wxyz"][3] == frames[3]["body_quats_wxyz"][3]  # outside the good span
    assert frames[1]["body_quats_wxyz"][3] == about_y(80.0)  # the input is not modified


def test_legacy_rule_counts_only_close_direct_tall_frames():
    rows = [
        {"uuid": "a", "frame": 0, "smpl_valid": True, "pose_source": "4d_humans", "bin": "mid", "bbox_height_px": 90},
        {"uuid": "a", "frame": 0, "smpl_valid": True, "pose_source": "4d_humans", "bin": "near", "bbox_height_px": 200},
        {"uuid": "a", "frame": 1, "smpl_valid": True, "pose_source": "4d_humans", "bin": "far", "bbox_height_px": 90},
        {"uuid": "a", "frame": 2, "smpl_valid": True, "pose_source": "omnire_interpolation", "bin": "near",
         "bbox_height_px": 200},
        {"uuid": "a", "frame": 3, "smpl_valid": True, "pose_source": "4d_humans", "bin": "near", "bbox_height_px": 70},
    ]
    assert pq.legacy_frames({"observations": rows}) == {"a": 1}


def test_joint_pairing_matches_far_fit():
    far_fit = pytest.importorskip("research.far_fit")
    assert pq.COCO_TO_SMPL == far_fit.COCO_TO_SMPL
    assert pq.SWAP == far_fit.SWAP and pq.LIMB_GROUPS == far_fit.LIMB_GROUPS
