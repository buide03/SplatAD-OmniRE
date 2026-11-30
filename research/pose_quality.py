"""Which pedestrians keep their 4D-Humans pose: a per-frame check against ViTPose, then a per-person route.

R3-gait-v4 kept a 4D-Humans track only with 5 frames of a box at least 80 px tall outside the far bin
(>= 30 m from the camera). Everyone else walked with the scene's borrowed gait, including people that
4D-Humans posed well, for instance someone crossing the road who is large in a side camera.

R3-hybrid checks each frame of the pose itself:

* the frame was measured by 4D-Humans (``pose_source == "4d_humans"``), not interpolated by OmniRe;
* the tallest usable box of that person at that frame, over all cameras, is at least ``min_box_px``;
* the SMPL joints of that frame, projected into the camera with the tallest ViTPose observation,
  land within ``max_error`` box heights (median over the confident keypoints) of ViTPose's keypoints.
  Two independent models that agree are trusted; a frame without keypoints to check needs the old
  ``unchecked_box_px`` instead.

A person keeps 4D-Humans when at least ``min_frames`` frames are good and they are at least
``min_fraction`` of the person's posed frames. Frames between two good frames that are not good are
replaced by slerp between those good frames, so a bad estimate never drags the mesh.

Everything here is numpy, so the report runs without the training environment:

    python -m research.pose_quality --tracks T.json --manifest M.json --keypoints K.json --body B.npz
"""
import argparse
import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .prepare import dump_json, read_json

# Same pairing as research.far_fit (COCO keypoint index -> SMPL joint index); tests keep them equal.
COCO_TO_SMPL = ((5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21),
                (11, 1), (12, 2), (13, 4), (14, 5), (15, 7), (16, 8))
SWAP = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
LIMB_GROUPS = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))


@dataclass
class QualityRules:
    min_box_px: float = 50.0
    """Tallest usable box of the person at that frame, over the cameras."""
    unchecked_box_px: float = 80.0
    """A frame without enough confident keypoints to check needs the R3-gait-v4 box height instead."""
    max_error: float = 0.15
    """Median distance of projected SMPL joints to ViTPose keypoints, in box heights."""
    min_score: float = 0.3
    min_keypoints: int = 6
    """Confident keypoints an observation needs before it can confirm or reject a pose."""
    min_frames: int = 5
    min_fraction: float = 0.4


def quat_matrices(q):
    """Rotation matrices [..., 3, 3] of quaternions [..., 4] in wxyz order."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), axis=-1).reshape(*q.shape[:-1], 3, 3)


def slerp(a, b, alpha):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    dot = (a * b).sum(-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot)
    angle = np.arccos(np.clip(dot, -1.0, 0.9995))
    curved = (np.sin((1 - alpha) * angle) * a + np.sin(alpha * angle) * b) / np.sin(angle)
    result = np.where(dot > 0.9995, a + alpha * (b - a), curved)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def rest_joints(body_path, betas):
    """SMPL rest joints [24, 3] of ``betas`` and the joint parents, from the prepare-smpl npz."""
    with np.load(body_path, allow_pickle=False) as source:
        shaped = source["v_template"] + source["shapedirs"][..., :10] @ np.asarray(betas, dtype=float)
        return source["J_regressor"] @ shaped, tuple(int(p) for p in source["parents"])


def posed_joints(rest, parents, root_quat, body_quats, translation):
    """World joints [24, 3] of one pose, as research.smpl_nodes.SMPLTrack poses an unanchored track."""
    rotations = quat_matrices(np.vstack((np.asarray(root_quat, dtype=float)[None],
                                         np.asarray(body_quats, dtype=float))))
    turn, place = [rotations[0]], [np.asarray(rest[0], dtype=float)]
    for j in range(1, len(parents)):
        parent = parents[j]
        turn.append(turn[parent] @ rotations[j])
        place.append(turn[parent] @ (rest[j] - rest[parent]) + place[parent])
    return np.stack(place) + np.asarray(translation, dtype=float)


def keypoint_error(joints, row, rules):
    """Median distance in box heights of the projected joints to one ViTPose observation, or None."""
    xy = np.asarray(row["keypoints_xy"], dtype=float)[[c for c, _ in COCO_TO_SMPL]]
    score = np.asarray(row["scores"], dtype=float)[[c for c, _ in COCO_TO_SMPL]]
    confident = score >= rules.min_score
    if confident.sum() < rules.min_keypoints:
        return None
    local = (joints[[j for _, j in COCO_TO_SMPL]] - np.asarray(row["camera_origin"])) @ np.asarray(row["camera_rotation"])
    if (local[confident, 2] <= 0.5).any():
        return None
    lens = row["intrinsics"]
    pixel = local[:, :2] / local[:, 2:] * [lens["fx"], lens["fy"]] + [lens["cx"], lens["cy"]]
    x1, y1, x2, y2 = row["bbox_xyxy"]
    height = max(float(y2 - y1), 1.0)
    direct = np.linalg.norm(pixel - xy, axis=-1) / height
    mirror = np.linalg.norm(pixel[list(SWAP)] - xy, axis=-1) / height
    errors = []
    for group in LIMB_GROUPS:
        group = [i for i in group if confident[i]]
        if not group:
            continue
        # ViTPose often swaps left and right on a small person: take the better assignment per group.
        chosen = direct[group] if direct[group].mean() <= mirror[group].mean() else mirror[group]
        errors.extend(chosen.tolist())
    return float(np.median(errors))


def tallest_boxes(manifest):
    """Tallest usable box height (px) per (uuid, frame), over the cameras."""
    tallest = {}
    for row in manifest["observations"]:
        if row.get("usable"):
            key = (row["uuid"], int(row["frame"]))
            tallest[key] = max(tallest.get(key, 0.0), float(row.get("bbox_height_px", 0.0)))
    return tallest


def legacy_frames(manifest, min_box_px=80.0):
    """R3-gait-v4's rule: per UUID, frames with a direct 4D-Humans pose, outside the far bin, with a box
    at least ``min_box_px`` tall in that camera."""
    frames = {}
    for row in manifest["observations"]:
        if (row.get("smpl_valid") and row.get("pose_source") == "4d_humans" and row.get("bin") != "far"
                and row.get("bbox_height_px", 0) >= min_box_px):
            frames.setdefault(row["uuid"], set()).add(row["frame"])
    return {uuid: len(found) for uuid, found in frames.items()}


def frame_quality(track, rest, parents, tallest, keypoints, rules):
    """One record per valid frame of ``track``: measured, box height, keypoint error, good."""
    by_frame = {}
    for row in keypoints:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    records = []
    for frame in track["frames"]:
        if not frame["valid"]:
            continue
        f = int(frame["frame_idx"])
        joints = posed_joints(rest, parents, frame["root_quat_wxyz"], frame["body_quats_wxyz"],
                              frame["root_translation"])
        height = tallest.get((track["uuid"], f), 0.0)
        checked = []
        for row in by_frame.get(f, []):
            error = keypoint_error(joints, row, rules)
            if error is not None:
                checked.append((row["bbox_xyxy"][3] - row["bbox_xyxy"][1], error, row.get("camera")))
        measured = frame.get("pose_source") == "4d_humans"
        record = {"frame": f, "timestamp_s": frame["timestamp_s"], "measured": measured, "box_px": round(height, 1),
                  "keypoint_error": None, "keypoint_camera": None}
        if checked:
            _, error, camera = max(checked, key=lambda item: item[0])
            record.update(keypoint_error=round(error, 4), keypoint_camera=camera)
            agrees = error <= rules.max_error
        else:
            agrees = height >= rules.unchecked_box_px
        record["good"] = bool(measured and height >= rules.min_box_px and agrees)
        records.append(record)
    return records


def decide(records, rules):
    """Whether the track keeps 4D-Humans, with the counts that decided it."""
    good = [r["frame"] for r in records if r["good"]]
    fraction = len(good) / len(records) if records else 0.0
    errors = [r["keypoint_error"] for r in records if r["keypoint_error"] is not None]
    return {
        "keep_4d_humans": len(good) >= rules.min_frames and fraction >= rules.min_fraction,
        "good_frames": good, "posed_frames": len(records), "good_fraction": round(fraction, 3),
        "measured_frames": sum(r["measured"] for r in records),
        "median_keypoint_error": round(float(np.median(errors)), 4) if errors else None,
        "max_box_px": max((r["box_px"] for r in records), default=0.0),
    }


def clean_track(track, good_frames):
    """A copy of ``track`` whose frames between two good frames are slerped from those good frames.

    Frames before the first or after the last good frame keep their own pose: there is nothing on
    both sides to interpolate from, and the gait prior and keypoints still hold them during training.
    """
    track = copy.deepcopy(track)
    valid = sorted((f for f in track["frames"] if f["valid"]), key=lambda f: f["timestamp_s"])
    good = set(good_frames)
    anchors = [i for i, f in enumerate(valid) if f["frame_idx"] in good]
    for left, right in zip(anchors, anchors[1:]):
        a, b = valid[left], valid[right]
        span = b["timestamp_s"] - a["timestamp_s"]
        for frame in valid[left + 1:right]:
            alpha = (frame["timestamp_s"] - a["timestamp_s"]) / span if span > 0 else 0.0
            frame["root_quat_wxyz"] = slerp(a["root_quat_wxyz"], b["root_quat_wxyz"], alpha).tolist()
            frame["body_quats_wxyz"] = slerp(a["body_quats_wxyz"], b["body_quats_wxyz"], alpha).tolist()
            frame["root_translation"] = (np.asarray(a["root_translation"]) * (1 - alpha)
                                         + np.asarray(b["root_translation"]) * alpha).tolist()
            frame["pose_source"] = "hybrid_interpolation"
    return track


def assess(track, rest, parents, tallest, keypoints, rules):
    records = frame_quality(track, rest, parents, tallest, keypoints, rules)
    return decide(records, rules), records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="JSON with every frame's record")
    for name, value in asdict(QualityRules()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args()
    rules = QualityRules(**{name: getattr(args, name) for name in asdict(QualityRules())})
    manifest = read_json(args.manifest)
    tracks = read_json(args.tracks)
    points = read_json(args.keypoints)
    if not (manifest["scene_id"] == str(tracks["scene_id"]) == str(points["scene_id"])):
        parser.error("Tracks, manifest and keypoints belong to different scenes")
    tallest = tallest_boxes(manifest)
    legacy = legacy_frames(manifest)
    keypoints = {}
    for row in points["observations"]:
        keypoints.setdefault(row["uuid"], []).append(row)
    report = {"scene_id": manifest["scene_id"], "rules": asdict(rules), "people": {}}
    print(f"{'UUID':10} {'frame':>5} {'4D':>4} {'tốt':>4} {'tỉ lệ':>6} {'box max':>8} {'sai số kp':>9} "
          f"{'v4':>4}  quyết định")
    for track in sorted(tracks["tracks"], key=lambda t: t["uuid"]):
        rest, parents = rest_joints(args.body, track["betas"])
        verdict, records = assess(track, rest, parents, tallest, keypoints.get(track["uuid"], []), rules)
        v4 = legacy.get(track["uuid"], 0) >= rules.min_frames
        route = "SMPL gần (như v4)" if v4 else ("SMPL xa: giữ 4D-Humans" if verdict["keep_4d_humans"]
                                                else "không dùng 4D-Humans: dáng đi hoặc khối cứng")
        error = verdict["median_keypoint_error"]
        print(f"{track['uuid'][:8]:10} {verdict['posed_frames']:>5} {verdict['measured_frames']:>4} "
              f"{len(verdict['good_frames']):>4} {verdict['good_fraction']:>6.2f} {verdict['max_box_px']:>8.0f} "
              f"{'-' if error is None else f'{error:.3f}':>9} {'có' if v4 else '-':>4}  {route}")
        report["people"][track["uuid"]] = {**verdict, "v4_smpl": v4, "route": route, "frames": records}
    if args.output:
        dump_json(args.output, report)
        print(args.output)


if __name__ == "__main__":
    main()
