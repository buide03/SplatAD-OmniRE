from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Type

import torch
from torch import nn
from torch.nn import functional as F

from nerfstudio.models.splatad import SplatADModel, SplatADModelConfig

from .far_fit import (PRIOR_SIGMA_RAD, SHAPE_FREE_M, SHAPE_HUBER_M, FarFit, choose_phase, gmof, relative,
                      rotation_vector)
from .gait import average_cycle, floor_planes, gait_cycle, library_cycle, paint, save_cycle, stature_betas
from .geometry import BodyModel, apply, blend, joint_transforms, matrix_quat, quat_matrix, slerp
from .pose_constraints import PoseConstraints
from .prepare import PEDESTRIANS, read_json, sha256, validate_tracks
from .smpl_nodes import GAUSSIAN_PARAMETERS, SMPLTrack
from .smpl_regularization import SMPLRegularizer

POSE_GROUPS = ("smpl_translation", "smpl_root_rotation", "smpl_body_rotation")
VARIANTS = ("R2", "R3")
SMPL_REGULARIZERS = ("trans_smooth", "joint_smooth", "local_offset", "knn", "max_scale", "sharp_shape")
CONTACT_WEIGHTS = {"foot_contact": "contact_weight", "ground_penetration": "contact_weight", "foot_slip": "slip_weight"}


def keypoint_silhouettes(keypoints, min_score, pad=0.1, minimum=6):
    """Image extent (x1, y1, x2, y2) of each observation's confident keypoints, padded by ``pad`` of the
    observation's box height, keyed by (uuid, camera, timestamp); observations with fewer than
    ``minimum`` confident keypoints are left out."""
    found = {}
    for uuid, rows in keypoints.items():
        for row in rows:
            points = [xy for xy, score in zip(row["keypoints_xy"], row["scores"], strict=True) if score >= min_score]
            if len(points) < minimum:
                continue
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            margin = pad * (row["bbox_xyxy"][3] - row["bbox_xyxy"][1])
            found[(uuid, row.get("camera"), round(float(row["timestamp_s"]), 3))] = (
                min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
    return found


@dataclass
class PedestrianModelConfig(SplatADModelConfig):
    _target: Type = field(default_factory=lambda: PedestrianModel)
    variant: Literal["R2", "R3"] = "R2"
    scene_id: str = "011"
    tracks_path: Path | None = None
    manifest_path: Path | None = None
    body_path: Path | None = None
    manifest_digest: str = ""
    smpl_init_opacity: float = 0.99
    # R3 only. Regularizer defaults follow DriveStudio configs/omnire.yaml.
    gait_min_travel: float = 0.5
    """Minimum summed cuboid travel in meters for a far walker (OmniRe traj_length_thres)."""
    gait_min_speed: float = 0.2
    """Minimum mean cuboid speed (m/s) for a far walker. Slower boxes are a standing person whose
    annotation jitters; a walk cycle would shuffle its legs, so it stays a rigid actor as in R2."""
    deform_seed_path: Path | None = None
    """Box-frame LiDAR returns and fill points coloured by the cameras, written by research.deform_seed.
    The aggregate colours the SMPL Gaussians of far walkers; per-frame returns feed the LiDAR term."""
    deform_seed_digest: str = ""
    deform_seed_min_points: int = 64
    """A far walker with fewer dataset points keeps the default grey SMPL colour."""
    keypoints_path: Path | None = None
    """ViTPose keypoints of the manifest observations, written by research.keypoints."""
    keypoints_digest: str = ""
    keypoint_min_score: float = 0.3
    keypoint_weight: float = 0.05
    """Far walkers: Geman-McClure penalty of projected SMPL joints against 2D keypoints (box heights)."""
    lidar_fit_weight: float = 0.05
    """Far walkers: Geman-McClure penalty of each frame's LiDAR returns to the posed Gaussians (meters)."""
    lidar_fit_frames: int = 4
    """Sweeps per far walker drawn at each step for the LiDAR term."""
    gait_prior_weight: float = 0.05
    """Far walkers: Geman-McClure of each joint's angle from its fitted gait pose, stronger where unseen."""
    pose_accel_weight: float = 0.1
    """Far walkers: rotation acceleration (rad) away from the gait over consecutive frames, whole sequence."""
    shape_anchor_weight: float = 0.05
    """Far walkers: Huber of each Gaussian's canonical drift (m) from its SMPL vertex beyond 3 cm."""
    occluder_margin_m: float = 0.5
    """An actor whose box centre is this much closer to the camera can hide a far walker's keypoints."""
    gait_phase_steps: int = 24
    """Grid of starting gait phases searched against the keypoints and LiDAR before training."""
    gait_library: Path | None = None
    """Folder of scene mean gaits. A scene with near walkers saves its own; one without borrows them."""
    far_ground: bool = True
    """Far walkers: stance feet on the annotated cuboid floor, no penetration, no slip."""
    smpl_follow_box: bool = True
    """Express each SMPL root in its learned cuboid frame, so trajectory optimization moves the mesh."""
    smpl_min_frames: int = 5
    """Frames with a direct 4D-Humans pose outside the far bin that a track needs to stay SMPL."""
    smpl_min_box_px: float = 80.0
    """Minimum bbox height for such a frame. Tracks below either limit walk with a borrowed gait cycle."""
    ground_path: Path | None = None
    ground_digest: str = ""
    ground_prefit: bool = True
    trans_smooth_weight: float = 0.01
    joint_smooth_weight: float = 0.01
    knn_weight: float = 0.001
    max_scale_weight: float = 0.05
    sharp_shape_weight: float = 1.0
    contact_weight: float = 0.1
    slip_weight: float = 0.1
    local_offset_weight: float = 0.01
    """Tether of the root to its start inside the learned box, in meters, for anchored tracks."""


class PedestrianModel(SplatADModel):
    """R2: SMPL pedestrians with trainable pose on SplatAD's own Gaussian bank.

    Background and vehicles train exactly as in SplatAD, including MCMC and actor flipping, so the
    variants differ only in how pedestrians are initialized and moved. R3 anchors SMPL to the learned
    box, adds OmniRe's SMPL regularizers and LiDAR ground contact, and gives walking pedestrians
    without a usable 4D-Humans pose an SMPL body driven by the scene's mean gait cycle, tied to their
    2D keypoints and per-frame LiDAR returns.
    """

    human_motion = True

    def split_seed_points(self, seed_points):
        background, actors = super().split_seed_points(seed_points)
        self.background_seeds = len(background)
        self.actor_seeds = [len(points) for points in actors]
        return background, actors

    def populate_modules(self):
        cfg = self.config
        r3 = cfg.variant == "R3"
        super().populate_modules()
        self.people = nn.ModuleList()
        self.far_fits = nn.ModuleDict()
        self.smpl_regularizers = []
        self.person_index = {}
        self.last_sensor = None
        self.last_rgb_index = None
        self.last_actor_time = None
        metadata = self.kwargs["metadata"]
        trajectories = metadata["trajectories"]
        self.actor_routes = [
            {"uuid": t["uuid"], "label": t["label"], "representation": "rigid",
             "seed_points": self.actor_seeds[i], "gaussians": int((self.id == i).sum())}
            for i, t in enumerate(trajectories)
        ]
        self.background_gaussians = int((self.id == len(trajectories)).sum())
        if cfg.manifest_path is not None and sha256(cfg.manifest_path) != cfg.manifest_digest:
            raise ValueError("The frozen observation manifest changed after the run was configured")
        if not 0.0 < cfg.smpl_init_opacity < 1.0:
            raise ValueError("SMPL initial opacity must be between 0 and 1")
        manifest = read_json(cfg.manifest_path)
        document = validate_tracks(read_json(cfg.tracks_path), cfg.scene_id)
        if sha256(cfg.tracks_path) != manifest["tracks_sha256"] or sha256(cfg.body_path) != document["body_sha256"]:
            raise ValueError("The pose JSON or neutral mesh does not match the frozen manifest")
        tracks = {track["uuid"]: track for track in document["tracks"]}
        selected = set(manifest["selected_uuids"])
        near_frames, planes = self.ground_inputs(manifest) if r3 else ({}, {})
        quality = self.smpl_quality(manifest) if r3 else {}
        body = BodyModel(cfg.body_path)
        replaced = []
        for index, trajectory in enumerate(trajectories):
            uuid = trajectory["uuid"]
            if uuid not in selected or not trajectory["deformable"]:
                continue
            track = tracks[uuid]
            valid = [f for f in track["frames"] if f["valid"]]
            if len(valid) < 2:
                continue
            if r3 and quality.get(uuid, 0) < cfg.smpl_min_frames:
                # A far or poorly observed pose would drag the mesh; the borrowed gait takes it.
                self.actor_routes[index]["smpl_rejected"] = f"{quality.get(uuid, 0)} close direct frames"
                continue
            self.person_index[uuid] = len(self.people)
            # Keep the starting LiDAR shuffle identical across rigid and SMPL runs.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + index)
                self.people.append(SMPLTrack(
                    track, body, metadata["scene_from_world"], metadata["scene_time_offset"],
                    feature_dim=cfg.feature_dim,
                    opacity=cfg.smpl_init_opacity,
                    optimize=True,
                ))
            replaced.append(index)
            route = self.actor_routes[index]
            route["rigid_gaussians_replaced"] = route["gaussians"]
            route.update(representation="smpl", gaussians=len(body.vertices))
            if r3:
                self.people[-1].exact_velocity = True
                if cfg.smpl_follow_box:
                    self.people[-1].anchor_to(self.box_reader(index))
                    route["follows_box"] = True
            if r3 and uuid in near_frames:
                person = self.people[-1]
                person.constraints = PoseConstraints(person, near_frames[uuid], planes.get(uuid, {}),
                                                     metadata["scene_from_world"], cfg.ground_prefit)
                route.update(ground_planes=int(person.constraints.valid_planes.sum()),
                             stance_frames=int(person.constraints.contact.any(dim=-1).sum()))
        if not replaced and not r3:
            raise ValueError("No selected UUID with at least two valid SMPL poses matched a PandaSet trajectory")
        if r3:
            replaced.extend(self.initialize_gait_people(trajectories, set(replaced), body))
            if not self.people:
                raise ValueError("R3 found no usable SMPL track and no walker to give a borrowed gait")
            for person in self.people:
                if person.box_at is not None:
                    # After the ground prefit, so the tether keeps that correction. Saved for resume.
                    person.register_buffer("tether_translation", person.translation.detach().clone())
            self.smpl_regularizers = [SMPLRegularizer(person) for person in self.people]
            self.prepare_box_table()
            self.prepare_far_batch()
        if selected - self.person_index.keys():
            print("Selected UUIDs left rigid:", sorted(selected - self.person_index.keys()))
        # Cuboid seeding ran before removal, keeping these points out of the background.
        keep = ~torch.isin(self.id.flatten().long(), torch.tensor(replaced, device=self.id.device, dtype=torch.long))
        for name, parameter in self.gauss_params.items():
            self.gauss_params[name] = nn.Parameter(parameter.detach()[keep], requires_grad=parameter.requires_grad)

    def smpl_quality(self, manifest):
        """Per UUID, frames with a direct 4D-Humans pose, outside the far bin, with a tall enough box."""
        cfg = self.config
        frames = {}
        for row in manifest["observations"]:
            if (row.get("smpl_valid") and row.get("pose_source") == "4d_humans" and row.get("bin") != "far"
                    and row.get("bbox_height_px", 0) >= cfg.smpl_min_box_px):
                frames.setdefault(row["uuid"], set()).add(row["frame"])
        return {uuid: len(found) for uuid, found in frames.items()}

    def box_reader(self, index):
        """Rotations [T, 3, 3] and centers [T, 3] of one actor box, from the trajectory being optimized."""
        def box_at(times):
            times = times.reshape(-1)
            boxes, _ = self.dynamic_actors.get_boxes2world(times, flatten=False)
            box = boxes.reshape(len(times), -1, 4, 4)[:, index]
            return box[..., :3, :3], box[..., :3, 3]
        box_at.actor = index
        return box_at

    def prepare_box_table(self):
        """Rows of the per-step box table: every pose time of every anchored track, then the render times.

        Each track used to query SplatAD's trajectories (all actors) several times per step, at its own
        pose times and at the render time. One query per step at the union of those times gives the same
        rows; the tracks index it. The rows are exact matches, so nothing is interpolated differently.
        """
        anchored = [person for person in self.people if person.box_at is not None]
        if not anchored or len(anchored) != len(self.people) or len({p.parents for p in anchored}) != 1:
            self.pose_times = None
            return
        times = torch.unique(torch.cat([person.times for person in anchored]))
        self.register_buffer("pose_times", times, persistent=False)
        self.register_buffer("render_offsets", anchored[0].render_offsets.clone(), persistent=False)
        offset = 0
        for person in anchored:
            rows = torch.searchsorted(times, person.times)
            if not torch.equal(times[rows], person.times):
                raise ValueError(f"Pose times of {person.uuid} are missing from the box table")
            person.register_buffer("box_rows", rows, persistent=False)
            person.box_rows_list = rows.tolist()
            person.box_actor = person.box_at.actor
            person.bank_offset = offset
            offset += len(person.times)
        # Each pose's rest skeleton and inverse rest transforms, for the pose bank of every step.
        self.register_buffer("bank_joints", torch.cat([p.joints.expand(len(p.times), -1, -1) for p in anchored]),
                             persistent=False)
        self.register_buffer("bank_inverse", torch.cat([p.inverse_canonical.expand(len(p.times), -1, -1, -1)
                                                        for p in anchored]), persistent=False)
        # What render_people needs to pose every track together: pose times padded with +inf (so a
        # batched search finds what each track's own search finds), frames, offsets and box columns.
        first = anchored[0]
        self.people_together = (len({len(p.vertices) for p in anchored}) == 1
                                and all(torch.equal(p.weights, first.weights) for p in anchored))
        width = max(len(p.times) for p in anchored)
        padded = torch.full((len(anchored), width), torch.inf, dtype=times.dtype, device=times.device)
        for row, person in enumerate(anchored):
            padded[row, :len(person.times)] = person.times
        tensor = lambda values: torch.tensor(values, dtype=torch.long, device=times.device)
        self.register_buffer("people_times", padded, persistent=False)
        self.register_buffer("people_count", tensor([len(p.times) for p in anchored]), persistent=False)
        self.register_buffer("people_offset", tensor([p.bank_offset for p in anchored]), persistent=False)
        self.register_buffer("people_actor", tensor([p.box_actor for p in anchored]), persistent=False)
        self.register_buffer("bank_times", torch.cat([p.times for p in anchored]), persistent=False)
        self.register_buffer("bank_frames", torch.cat([p.frame_ids for p in anchored]), persistent=False)
        self.register_buffer("people_joints", torch.stack([p.joints for p in anchored]), persistent=False)
        self.register_buffer("people_inverse", torch.stack([p.inverse_canonical for p in anchored]),
                             persistent=False)

    def box_table(self, time):
        """All actor boxes at every pose time and at ``time``, ``time`` + 0.01 s and ``time`` - 0.01 s,
        for one training step. ``time`` is converted like SMPLTrack.get_gaussians_at converts it."""
        query = time.to(self.pose_times).reshape(1) + self.render_offsets
        boxes, _ = self.dynamic_actors.get_boxes2world(torch.cat((self.pose_times, query)), flatten=False)
        boxes = boxes.reshape(len(self.pose_times) + len(query), -1, 4, 4)
        # The pose bank: every pose of every track through one kinematic chain. The losses read their
        # poses' joints and skinning transforms from it (SMPLTrack.joints_at, _world_transforms,
        # local_transforms) instead of running the chain for each of their own pose subsets.
        people = self.people
        roots = torch.cat([person.root for person in people])
        bodies = torch.cat([person.body for person in people])
        shifts = torch.cat([person.translation for person in people])
        quats = torch.cat((roots[:, None], bodies), dim=1)
        rotations = quat_matrix(quats)
        chain = joint_transforms(rotations, self.bank_joints, people[0].parents)
        joints = apply(chain[..., :3, :], self.bank_joints)
        skin = chain @ self.bank_inverse
        local = torch.cat((skin[..., :3, :3], skin[..., :3, 3:] + shifts[..., None, :, None]), dim=-1)
        return SimpleNamespace(rotation=boxes[..., :3, :3], position=boxes[..., :3, 3], render=len(self.pose_times),
                               joints=joints, local=local, quats=quats, shifts=shifts)

    def render_people(self, time, table):
        """Every track's Gaussians at ``time``, as SMPLTrack._exact_gaussians_at gives them, one track
        after another, but posed together: each operation runs once for all tracks instead of per track."""
        people = self.people
        step = 0.01
        t = time.to(self.pose_times).reshape(1) + self.render_offsets  # [3]: time, time + step, time - step
        # SMPLTrack._span of every track at the three times.
        index = torch.searchsorted(self.people_times, t.expand(len(people), -1).contiguous())
        last = (self.people_count - 1)[:, None]
        offset = self.people_offset[:, None]
        lo, hi = torch.minimum((index - 1).clamp_min(0), last), torch.minimum(index.clamp_min(0), last)
        times, frames = self.bank_times, self.bank_frames
        near = torch.where((t - times[lo + offset]).abs() <= (t - times[hi + offset]).abs(), lo, hi)
        contiguous = ((frames[hi + offset] - frames[lo + offset] == 1)
                      & (times[hi + offset] - times[lo + offset] <= 0.2))
        visible = contiguous | ((t - times[near + offset]).abs() <= 0.055)
        lo, hi = torch.where(contiguous, lo, near) + offset, torch.where(contiguous, hi, near) + offset
        alpha = ((t - times[lo]) / (times[hi] - times[lo]).clamp_min(1e-6)).clamp(0, 1)
        # SMPLTrack._posed_together of every track: [P, 3, ...].
        pose = slerp(table.quats[lo], table.quats[hi], alpha[..., None, None])
        shift = table.shifts[lo].lerp(table.shifts[hi], alpha[..., None])
        chain = joint_transforms(quat_matrix(pose), self.people_joints[:, None], people[0].parents)
        transform = chain @ self.people_inverse[:, None]
        transform = torch.cat((transform[..., :3, :3], transform[..., :3, 3:] + shift[..., None, :, None]), dim=-1)
        rows = slice(table.render, table.render + 3)
        rotation = table.rotation[rows][:, self.people_actor].transpose(0, 1)[:, :, None]
        position = table.position[rows][:, self.people_actor].transpose(0, 1)
        transform = torch.cat((rotation @ transform[..., :3], rotation @ transform[..., 3:]
                               + position[:, :, None, :, None]), dim=-1)
        transforms = blend(people[0].weights, transform)
        # SMPLTrack._exact_gaussians_at, with the tracks stacked.
        stack = lambda name: torch.stack([getattr(person, name) for person in people])
        means = stack("means")
        current, shown = transforms[:, 0], visible[:, 0]
        packet = {
            "means": apply(current, means),
            "quats": matrix_quat(current[..., :3] @ quat_matrix(stack("quats"))),
            "velocities": apply((transforms[:, 1] - transforms[:, 2]) / (2 * step), means) * shown[:, None, None],
            "scales": stack("scales").exp(),
            "opacities": stack("opacities").sigmoid().squeeze(-1) * shown[:, None],
            "features_dc": stack("features_dc"), "features_rest": stack("features_rest"),
        }
        return {name: value.flatten(0, 1) for name, value in packet.items()}

    def set_box_table(self, table):
        for person in self.people:
            person.box_table = table

    def ground_inputs(self, manifest):
        cfg = self.config
        near_frames = {}
        for row in manifest["observations"]:
            if row["usable"] and row["bin"] == "near" and row["smpl_valid"]:
                near_frames.setdefault(row["uuid"], set()).add(row["frame"])
        if cfg.ground_path is None:
            return near_frames, {}
        if sha256(cfg.ground_path) != cfg.ground_digest:
            raise ValueError("The ground-plane input changed after the run was configured")
        ground = read_json(cfg.ground_path)
        if (ground["schema_version"] != 1 or ground["scene_id"] != cfg.scene_id
                or ground["manifest_sha256"] != cfg.manifest_digest):
            raise ValueError("Ground planes must be generated from this run's manifest")
        return near_frames, ground["planes"]

    def deform_seeds(self):
        cfg = self.config
        if cfg.deform_seed_path is None:
            return {}
        if sha256(cfg.deform_seed_path) != cfg.deform_seed_digest:
            raise ValueError("The far-pedestrian seed file changed after the run was configured")
        from .deform_seed import load_seed

        return load_seed(cfg.deform_seed_path, cfg.scene_id)

    def gait_cycle(self, trajectories):
        """The scene's mean gait from its near SMPL walkers, else the gait library of other scenes, or None."""
        cfg = self.config
        index_of = {t["uuid"]: i for i, t in enumerate(trajectories)}
        cycles = []
        for person in self.people:
            if person.box_at is None:
                continue
            height = float(self.dynamic_actors.actor_sizes[index_of[person.uuid]][2])
            cycle = gait_cycle(person, person.anchor_rotation, person.anchor_position, height)
            if cycle is not None:
                cycles.append(cycle)
        if cycles:
            mean = average_cycle(cycles)
            mean["source"] = "scene"
            if cfg.gait_library is not None:
                save_cycle(Path(cfg.gait_library) / f"{cfg.scene_id}.json", mean, cfg.scene_id)
            return mean
        borrowed = library_cycle(cfg.gait_library, cfg.scene_id)
        if borrowed is not None:
            borrowed["source"] = "library"
        return borrowed

    def far_evidence(self):
        """ViTPose keypoints by UUID and (LiDAR timestamps, per-frame returns by UUID), when configured."""
        cfg = self.config
        keypoints, sweeps, lidar_times = {}, {}, []
        if cfg.keypoints_path is not None:
            if sha256(cfg.keypoints_path) != cfg.keypoints_digest:
                raise ValueError("The keypoint file changed after the run was configured")
            from .keypoints import load_keypoints

            for row in load_keypoints(cfg.keypoints_path, cfg.scene_id, cfg.manifest_digest):
                keypoints.setdefault(row["uuid"], []).append(row)
        if cfg.deform_seed_path is not None:
            from .deform_seed import load_lidar_frames

            lidar_times, sweeps = load_lidar_frames(cfg.deform_seed_path, cfg.scene_id)
        return keypoints, sweeps, lidar_times

    def initialize_gait_people(self, trajectories, replaced, body):
        """Walking pedestrians without a usable 4D-Humans pose: SMPL posed by the scene's mean gait."""
        cfg = self.config
        metadata = self.kwargs["metadata"]
        cycle = self.gait_cycle(trajectories)
        seeds = self.deform_seeds()
        keypoints, sweeps, lidar_times = self.far_evidence()
        silhouettes = keypoint_silhouettes(keypoints, cfg.keypoint_min_score)
        all_times = self.dynamic_actors.unique_timestamps
        _, present = self.dynamic_actors.get_boxes2world(all_times, flatten=False)
        present = present.reshape(len(all_times), -1)
        identity = [1.0, 0.0, 0.0, 0.0]
        moved = []
        for index, trajectory in enumerate(trajectories):
            if index in replaced or trajectory["label"] not in PEDESTRIANS or trajectory["stationary"]:
                continue
            positions = trajectory["poses"][:, :3, 3]
            travel = float((positions[1:] - positions[:-1]).norm(dim=-1).sum())
            route = self.actor_routes[index]
            frame_ids = present[:, index].nonzero().flatten()
            if travel < cfg.gait_min_travel or len(frame_ids) < 2:
                continue
            seconds = float(all_times[frame_ids[-1]] - all_times[frame_ids[0]])
            if travel < cfg.gait_min_speed * seconds:
                route["gait_skipped"] = f"moves {travel / seconds:.2f} m/s, slower than {cfg.gait_min_speed} m/s"
                continue
            if cycle is None:
                route["gait_skipped"] = "no near SMPL walker with a closed leg cycle and no gait library"
                continue
            uuid = trajectory["uuid"]
            times = all_times[frame_ids]
            box_at = self.box_reader(index)
            rotations, centers = (value.detach().float() for value in box_at(times))
            height = float(self.dynamic_actors.actor_sizes[index][2])
            betas = stature_betas(body, height)
            track = {"uuid": uuid, "betas": betas.tolist(), "frames": [
                {"valid": True, "frame_idx": int(f), "timestamp_s": float(t), "root_translation": [0.0, 0.0, 0.0],
                 "root_quat_wxyz": identity, "body_quats_wxyz": [identity] * 23}
                for f, t in zip(frame_ids, times)]}
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() + index)
                person = SMPLTrack(track, body, torch.eye(4), 0.0, feature_dim=cfg.feature_dim,
                                   opacity=cfg.smpl_init_opacity, optimize=True)
            person.anchor_to(box_at)
            rows = keypoints.get(uuid, [])
            fit = FarFit(person, rows, sweeps.get(uuid, []), metadata["scene_from_world"],
                         float(metadata["scene_time_offset"]), lidar_times, height, cfg.keypoint_min_score,
                         occluders=self.occluder_boxes(rows, index, silhouettes))
            decided = choose_phase(person, fit, cycle, times, rotations, centers, height, cfg.gait_phase_steps)
            person.exact_velocity = True
            if cfg.far_ground:
                # Every pose stands on its annotated cuboid floor, which the stance foot starts on.
                person.constraints = PoseConstraints(person, set(person.frame_ids.tolist()),
                                                     floor_planes(person, height), torch.eye(4), prefit=False)
                route.update(ground="cuboid_floor", stance_frames=int(person.constraints.contact.any(dim=-1).sum()))
            route["rigid_gaussians_replaced"] = route["gaussians"]
            route.update(representation="smpl_gait", gaussians=len(person.means), follows_box=True,
                         box_height_m=round(height, 3), shape_beta0=round(float(betas[0]), 3),
                         travel_m=round(travel, 2), gait_source=cycle["source"], gait_donors=cycle["donors"],
                         gait_period_s=round(cycle["period_s"], 3), gait_closing_deg=cycle["closing_deg"],
                         gait_swing_deg=cycle["swing_deg"], **decided)
            dataset = seeds.get(uuid)
            if dataset is not None and len(dataset[0]) >= cfg.deform_seed_min_points:
                points, colours, source = dataset
                route.update(colour_seed_points=len(points), colour_seed_lidar=int((source == 0).sum()),
                             colour_matched=round(paint(person, points, colours, len(times) // 2), 3))
            self.person_index[uuid] = len(self.people)
            # Every far walker keeps its fit: without keypoints or LiDAR it still has the gait prior and
            # the acceleration term, which are all that hold its per-frame pose to the walk.
            self.far_fits[str(len(self.people))] = fit
            self.people.append(person)
            moved.append(index)
        return moved

    @torch.no_grad()
    def occluder_boxes(self, rows, index, silhouettes=None):
        """For each keypoint observation of actor ``index``, the image boxes (x1, y1, x2, y2) of actors
        whose cuboid centre is at least ``occluder_margin_m`` closer to that camera and overlap it.

        A cuboid projects much wider than the person in it, so an occluder that has its own keypoints
        in the same image is covered by their extent (``silhouettes``) instead of its whole box.
        """
        silhouettes = silhouettes or {}
        uuids = [t["uuid"] for t in self.kwargs["metadata"]["trajectories"]]
        if not rows:
            return []
        metadata = self.kwargs["metadata"]
        offset = float(metadata["scene_time_offset"])
        scene_from_world = torch.as_tensor(metadata["scene_from_world"], dtype=torch.float32)
        rotation, origin = scene_from_world[:3, :3], scene_from_world[:3, 3]
        times = torch.tensor([row["timestamp_s"] - offset for row in rows], dtype=torch.float32)
        boxes, present = self.dynamic_actors.get_boxes2world(times, flatten=False)
        boxes = boxes.detach().float().reshape(len(times), -1, 4, 4)
        present = present.reshape(len(times), -1)
        sizes = self.dynamic_actors.actor_sizes.detach().float()
        signs = torch.tensor([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        corners = signs[None] * sizes[:, None]  # [A, 8, 3] in each box frame
        found = []
        for t, row in enumerate(rows):
            scene = corners @ boxes[t, :, :3, :3].transpose(-1, -2) + boxes[t, :, None, :3, 3]
            centre = boxes[t, :, :3, 3]
            camera_rotation = torch.tensor(row["camera_rotation"], dtype=torch.float32)
            camera_origin = torch.tensor(row["camera_origin"], dtype=torch.float32)
            to_camera = lambda points: ((points - origin) @ rotation - camera_origin) @ camera_rotation
            local, middle = to_camera(scene), to_camera(centre)
            lens = row["intrinsics"]
            focal = torch.tensor([lens["fx"], lens["fy"]])
            principal = torch.tensor([lens["cx"], lens["cy"]])
            pixel = local[..., :2] / local[..., 2:].clamp_min(0.5) * focal + principal
            x1, y1, x2, y2 = row["bbox_xyxy"]
            own = float(middle[index, 2])
            hiding = []
            for other in range(len(sizes)):
                if other == index or not bool(present[t, other]) or not bool((local[other, :, 2] > 0.5).all()):
                    continue
                if float(middle[other, 2]) > own - self.config.occluder_margin_m:
                    continue
                low, high = pixel[other].amin(0).tolist(), pixel[other].amax(0).tolist()
                key = (uuids[other], row.get("camera"), round(float(row["timestamp_s"]), 3))
                if key in silhouettes:
                    low, high = silhouettes[key][:2], silhouettes[key][2:]
                if low[0] < x2 and high[0] > x1 and low[1] < y2 and high[1] > y1:
                    hiding.append((*low, *high))
            found.append(hiding)
        return found

    def scene_gaussians(self, time):
        # The regularizers pick poses on the host. Bring the time over before this step's render is
        # queued, so this one wait does not hold the losses back until the render has run.
        r3 = self.training and self.people and self.config.variant == "R3"
        clock = time.detach().reshape(()).cpu() if r3 else None
        gaussians = super().scene_gaussians(time)
        if self.training:
            self.last_actor_time = time.detach()
            self.last_actor_clock = (self.last_actor_time, clock)
        if not self.people:
            return gaussians
        # The table lives from this render to the end of get_loss_dict, while the trajectories are fixed.
        table = self.box_table(time) if self.training and getattr(self, "pose_times", None) is not None else None
        self.set_box_table(table)
        if table is not None and self.human_motion and self.people_together:
            packet = self.render_people(time, table)
            return {name: torch.cat([value, packet[name]]) for name, value in gaussians.items()}
        articulated = [node.get_gaussians_at(time, self.human_motion, table) for node in self.people]
        return {name: torch.cat([value, *(person[name] for person in articulated)])
                for name, value in gaussians.items()}

    # SplatAD's step_post_backward runs unchanged: gsplat's MCMC only edits gauss_params (background
    # and rigid actors), never the SMPL Gaussians appended after them.

    def load_state_dict(self, state_dict, **kwargs):
        # MCMC resizes the bank between checkpoints. Optimizers are rebuilt after loading.
        for name, parameter in self.gauss_params.items():
            saved = state_dict[f"gauss_params.{name}"]
            if saved.shape != parameter.shape:
                self.gauss_params[name] = nn.Parameter(torch.empty_like(saved, device=parameter.device),
                                                       requires_grad=parameter.requires_grad)
        # Fixed SMPL counts preserve the parameter objects and their optimizer contract.
        result = nn.Module.load_state_dict(self, state_dict, **kwargs)
        # Pose times and frames are saved buffers; keep the host copies the losses index with in step.
        for person in getattr(self, "people", ()):
            person.times_cpu = person.times.detach().cpu().clone()
            person.frame_ids_cpu = person.frame_ids.detach().cpu().clone()
            if hasattr(person, "constraints"):
                person.constraints.near_cpu = person.constraints.near.detach().cpu().clone()
        if getattr(self, "pose_times", None) is not None:
            self.prepare_box_table()
        if getattr(self, "far_batch", None) is not None:
            self.prepare_far_batch()
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        if self.training:
            self.last_sensor = "rgb" if "image" in batch else "lidar"
            image_index = batch.get("image_idx") if self.last_sensor == "rgb" else None
            self.last_rgb_index = int(image_index) if image_index is not None else None
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training and self.config.variant == "R3":
            losses.update(self.r3_losses())
        if self.people:
            # The optimizer moves the trajectories next; nothing after this may read this step's boxes.
            self.set_box_table(None)
        return losses

    def r3_losses(self):
        cfg = self.config
        weights = {name: getattr(cfg, f"{name}_weight") for name in SMPL_REGULARIZERS}
        weights.update({name: getattr(cfg, attr) for name, attr in CONTACT_WEIGHTS.items()})
        terms = defaultdict(list)
        time = self.last_actor_time
        if time is not None:
            # The regularizers pick poses on the host, with the time scene_gaussians brought over for it.
            recorded, clock = getattr(self, "last_actor_clock", (None, None))
            time = clock if recorded is time and clock is not None else time.detach().reshape(()).cpu()
            for person, regularizer in zip(self.people, self.smpl_regularizers):
                for name, value in regularizer.losses(person, time, self.step, weights).items():
                    terms[name].append(value)
                if hasattr(person, "constraints"):
                    for name, value in person.constraints.losses(person, time).items():
                        terms[name].append(value)
        losses = {f"r3_{name}": torch.stack(values).mean() * weights[name]
                  for name, values in terms.items() if weights[name]}
        losses.update(self.far_losses())
        return losses

    def far_losses(self):
        """Keypoint, LiDAR, gait-prior and pose-acceleration terms of the far walkers, each averaged over
        the walkers that have it."""
        cfg = self.config
        terms = defaultdict(list)
        batch = getattr(self, "far_batch", None)
        for slot, fit in self.far_fits.items():
            person = self.people[int(slot)]
            if cfg.keypoint_weight:
                terms["keypoint"].append(fit.keypoint_loss(person))
            if cfg.lidar_fit_weight:
                terms["lidar_fit"].append(fit.lidar_loss(person, cfg.lidar_fit_frames))
            if batch is not None:
                continue  # The pose terms below come from far_pose_terms, all walkers at once.
            if getattr(cfg, "gait_prior_weight", 0.0):
                terms["gait_prior"].append(fit.gait_prior_loss(person))
            if getattr(cfg, "pose_accel_weight", 0.0):
                terms["pose_accel"].append(fit.pose_accel_loss(person))
            if getattr(cfg, "shape_anchor_weight", 0.0):
                terms["shape_anchor"].append(fit.shape_anchor_loss(person))
        weights = {"keypoint": cfg.keypoint_weight, "lidar_fit": cfg.lidar_fit_weight,
                   "gait_prior": getattr(cfg, "gait_prior_weight", 0.0),
                   "pose_accel": getattr(cfg, "pose_accel_weight", 0.0),
                   "shape_anchor": getattr(cfg, "shape_anchor_weight", 0.0)}
        losses = {}
        for name, values in terms.items():
            values = [v for v in values if v is not None]
            if values:
                losses[f"r3_{name}"] = torch.stack(values).mean() * weights[name]
        if batch is not None:
            for name, per_walker in self.far_pose_terms(batch, weights).items():
                losses[f"r3_{name}"] = per_walker.mean() * weights[name]
        return losses

    def prepare_far_batch(self):
        """Constants for far_pose_terms: the far walkers' poses laid end to end, which walker owns each
        pose, the gait-prior weights and their sums, the valid acceleration triples and canonical vertices."""
        slots = [int(slot) for slot in self.far_fits]
        if not slots:
            self.far_batch = None
            return
        people = [self.people[slot] for slot in slots]
        fits = [self.far_fits[str(slot)] for slot in slots]
        device = people[0].times.device
        counts = [len(person.times) for person in people]
        starts = [sum(counts[:walker]) for walker in range(len(counts))]
        accel = [(walker, fit.accel_index + start) for walker, (fit, start) in enumerate(zip(fits, starts))
                 if len(fit.accel_index)]
        long = lambda values: torch.tensor(values, dtype=torch.long, device=device)
        buffers = {
            "far_owner": torch.cat([torch.full((n,), walker, device=device) for walker, n in enumerate(counts)]),
            "far_prior_weight": torch.cat([fit.prior_weight for fit in fits]),
            "far_prior_sum": torch.stack([fit.prior_weight.sum() for fit in fits]),
            "far_accel_start": torch.cat([index for _, index in accel]) if accel else long([]),
            "far_accel_owner": (torch.cat([torch.full((len(index),), walker, device=device) for walker, index in accel])
                                if accel else long([])),
            "far_accel_count": long([len(fit.accel_index) for fit in fits]),
            "far_accel_walkers": long([walker for walker, _ in accel]),
            "far_vertices": torch.stack([person.vertices for person in people]),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)
        self.far_batch = SimpleNamespace(slots=slots, accel=bool(accel))

    def far_pose_terms(self, batch, weights):
        """FarFit's gait prior, pose acceleration and shape anchor of every far walker [F], computed for
        all walkers together: the same terms, summed per walker instead of in a loop over walkers."""
        people = [self.people[slot] for slot in batch.slots]
        walkers = len(people)
        terms = {}
        if weights["gait_prior"]:
            body = torch.cat([person.body for person in people])
            initial = torch.cat([person.initial_body for person in people])
            squared = rotation_vector(relative(body, initial)).square().sum(-1)
            weighted = (gmof(squared, PRIOR_SIGMA_RAD) * self.far_prior_weight).sum(-1)
            terms["gait_prior"] = weighted.new_zeros(walkers).index_add(0, self.far_owner, weighted) / self.far_prior_sum
        if weights["pose_accel"] and batch.accel:
            rotations = torch.cat([torch.cat((p.root[:, None], p.body), dim=1) for p in people])
            reference = torch.cat([torch.cat((p.initial_root[:, None], p.initial_body), dim=1) for p in people])
            offset = rotation_vector(relative(rotations, reference))
            start = self.far_accel_start
            accel = offset[start] - 2 * offset[start + 1] + offset[start + 2]
            charbonnier = ((accel.square().sum(-1) + 1e-6).sqrt() - 1e-3).sum(-1)
            total = charbonnier.new_zeros(walkers).index_add(0, self.far_accel_owner, charbonnier)
            mean = total / (self.far_accel_count * offset.shape[1]).clamp_min(1)
            terms["pose_accel"] = mean[self.far_accel_walkers]
        if weights["shape_anchor"]:
            means = torch.stack([person.means for person in people])
            drift = ((means - self.far_vertices).square().sum(-1) + 1e-12).sqrt()
            excess = (drift - SHAPE_FREE_M).clamp_min(0)
            huber = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=SHAPE_HUBER_M, reduction="none")
            terms["shape_anchor"] = huber.mean(-1)
        return terms

    def get_param_groups(self):
        groups = super().get_param_groups()
        if self.people:
            for name in GAUSSIAN_PARAMETERS:
                groups[f"smpl_{name}"] = [getattr(person, name) for person in self.people]
            for name, attr in zip(POSE_GROUPS, ("translation", "root", "body"), strict=True):
                groups[name] = [getattr(person, attr) for person in self.people]
        return groups
