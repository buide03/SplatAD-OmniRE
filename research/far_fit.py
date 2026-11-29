"""R3 far walkers: penalties from 2D keypoints and per-frame LiDAR, and the starting gait phase.

Photometric gradients cannot move a leg of a 30-90 px person several pixels, so the borrowed gait
(research.gait) is tied to two kinds of evidence whose gradient points at the answer from afar:

* keypoints: SMPL joints projected with the PandaSet camera of each ViTPose observation, against
  its 12 body keypoints (shoulders, elbows, wrists, hips, knees, ankles), weighted by confidence;
* LiDAR: each frame's Pandar64 returns inside the walker's cuboid (above its floor) against the
  posed Gaussian centres of that frame, both in the scene frame, so the term also reaches the box.

Both use the Geman-McClure penalty r^2 / (r^2 + sigma^2): quadratic near the answer, bounded for
outliers such as a return from an occluder. ViTPose often swaps the left and right limbs of a person
this small, so each arm and each leg pair is scored by whichever side assignment fits better. A
keypoint that falls inside the projected box of a closer actor (another pedestrian, a car) is
dropped: there ViTPose sees the occluder, or the wrong person, with full confidence.

Before training, the cadence (around the walk-ratio stride of research.gait), the starting phase and
a slow piecewise-linear phase drift are chosen to minimise the same two terms. During training two
more terms keep the per-frame poses on that gait:

* gait prior: Geman-McClure of each joint's angle from its gait pose, three times stronger for
  joints no keypoint observes and for frames without a visible keypoint (occluded, out of view);
* pose acceleration: second difference over consecutive frames of each joint's rotation away from
  the gait, on the whole sequence at every step, so one frame cannot twist alone;
* shape anchor: each Gaussian's canonical position stays within SHAPE_FREE_M of its SMPL vertex.
  Its skinning weights are those of that vertex, so a Gaussian that drifts from a hand to the chest
  would still swing with the hand and smear around the body.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .gait import gait_poses
from .geometry import apply, blend, constant

# COCO keypoint index -> SMPL joint index. The face has no SMPL joint.
COCO_TO_SMPL = ((5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21),
                (11, 1), (12, 2), (13, 4), (14, 5), (15, 7), (16, 8))
KEYPOINT_SIGMA = 0.1  # In box heights.
LIDAR_SIGMA_M = 0.1
FLOOR_MARGIN_M = 0.05  # Returns this close to the box floor are road.
MATCH_S = 0.06  # A keypoint or sweep belongs to the pose closer than this in time.
# Left/right swap of the 12 keypoints above, and the two groups scored on their own (arms, legs).
SWAP = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
LIMB_GROUPS = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))
PRIOR_SIGMA_RAD = 0.3
UNSEEN_WEIGHT = 3.0  # Gait prior weight for joints no keypoint observes and frames with no visible keypoint.
CADENCE_SCALES = (0.8, 0.9, 1.0, 1.12, 1.25)
CADENCE_PRIOR = 0.25  # Search cost per squared log of the cadence scale (1.25x costs 0.012).
WARP_KNOT_S = 2.0
WARP_STEPS = (0.15, 0.075)
WARP_LIMIT = 0.35  # Cycles of drift at a knot.
WARP_PRIOR = 0.5  # Search cost per squared cycle of drift.
WARP_MIN_KEYPOINTS = 8
SHAPE_FREE_M = 0.03  # Canonical drift allowed for free; beyond it a Huber penalty.
SHAPE_HUBER_M = 0.02


def gmof(squared, sigma):
    return squared / (squared + sigma ** 2)


def match(times, query):
    """Nearest pose index for each query time, and whether it is close enough."""
    index = (times[None] - query[:, None]).abs().argmin(-1)
    return index, (times[index] - query).abs() <= MATCH_S


def inside(xy, boxes):
    """Whether each point [K, 2] lies in any of ``boxes`` (x1, y1, x2, y2)."""
    hit = torch.zeros(len(xy), dtype=torch.bool)
    for x1, y1, x2, y2 in boxes:
        hit |= (xy[:, 0] >= x1) & (xy[:, 0] <= x2) & (xy[:, 1] >= y1) & (xy[:, 1] <= y2)
    return hit


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), dim=-1)


def rotation_vector(q):
    """Axis-angle vectors [..., 3] of unit quaternions [..., 4], with a gradient at zero rotation."""
    q = F.normalize(q, dim=-1)
    q = torch.where(q[..., :1] < 0, -q, q)
    sine = q[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[..., :1])
    # angle / sin(angle / 2) -> 2 as the rotation vanishes.
    factor = torch.where(sine > 1e-6, angle / sine.clamp_min(1e-6), torch.full_like(sine, 2.0))
    return q[..., 1:] * factor


def relative(q, reference):
    """Rotation from ``reference`` to ``q`` (both unit quaternions)."""
    conjugate = reference * constant((1.0, -1.0, -1.0, -1.0), reference)
    return quat_mul(conjugate, q)


class FarFit(nn.Module):
    """Keypoint and LiDAR targets of one far walker, as non-persistent buffers that follow the model."""

    def __init__(self, person, keypoints, sweeps, scene_from_world, time_offset, lidar_times, height,
                 min_score=0.3, occluders=None):
        super().__init__()
        times = person.times
        self.occluded_keypoints = 0
        self.register_buffer("scene_rotation", scene_from_world[:3, :3].float().clone(), persistent=False)
        self.register_buffer("scene_origin", scene_from_world[:3, 3].float().clone(), persistent=False)
        smpl = torch.tensor([j for _, j in COCO_TO_SMPL])
        self.register_buffer("smpl_joints", smpl, persistent=False)
        rows = []
        if keypoints:
            stamps = torch.tensor([r["timestamp_s"] - time_offset for r in keypoints], dtype=times.dtype)
            index, ok = match(times, stamps)
            hidden_by = occluders or [[]] * len(keypoints)
            for row, i, good, boxes in zip(keypoints, index.tolist(), ok.tolist(), hidden_by, strict=True):
                xy = torch.tensor(row["keypoints_xy"], dtype=torch.float32)[[c for c, _ in COCO_TO_SMPL]]
                score = torch.tensor(row["scores"], dtype=torch.float32)[[c for c, _ in COCO_TO_SMPL]]
                weight = torch.where(score >= min_score, score, torch.zeros_like(score))
                if boxes:
                    hidden = inside(xy, boxes) & (weight > 0)
                    self.occluded_keypoints += int(hidden.sum())
                    weight = torch.where(hidden, torch.zeros_like(weight), weight)
                if good and weight.sum() > 0:
                    lens = row["intrinsics"]
                    x1, y1, x2, y2 = row["bbox_xyxy"]
                    rows.append((i, torch.tensor(row["camera_rotation"]), torch.tensor(row["camera_origin"]),
                                 torch.tensor([lens["fx"], lens["fy"]]), torch.tensor([lens["cx"], lens["cy"]]),
                                 xy, weight, max(y2 - y1, 1.0)))
        columns = list(zip(*rows)) if rows else [[]] * 8
        stack = lambda values, shape: torch.stack(values).float() if values else torch.zeros(shape)
        self.register_buffer("kp_index", torch.tensor(columns[0], dtype=torch.long), persistent=False)
        self.register_buffer("kp_rotation", stack(columns[1], (0, 3, 3)), persistent=False)
        self.register_buffer("kp_origin", stack(columns[2], (0, 3)), persistent=False)
        self.register_buffer("kp_focal", stack(columns[3], (0, 2)), persistent=False)
        self.register_buffer("kp_centre", stack(columns[4], (0, 2)), persistent=False)
        self.register_buffer("kp_xy", stack(columns[5], (0, len(COCO_TO_SMPL), 2)), persistent=False)
        self.register_buffer("kp_weight", stack(columns[6], (0, len(COCO_TO_SMPL))), persistent=False)
        self.register_buffer("kp_scale", torch.tensor(columns[7], dtype=torch.float32), persistent=False)

        groups, points, owners = [], [], []
        for frame, returns in sweeps or []:
            if frame >= len(lidar_times):
                continue
            i, good = match(times, times.new_tensor([lidar_times[frame] - time_offset]))
            returns = torch.as_tensor(returns, dtype=torch.float32)
            returns = returns[returns[:, 2] > -height / 2 + FLOOR_MARGIN_M]
            if bool(good) and len(returns):
                owners.append(torch.full((len(returns),), len(groups)))
                groups.append(int(i))
                points.append(returns)
        self.register_buffer("lidar_index", torch.tensor(groups, dtype=torch.long), persistent=False)
        self.register_buffer("lidar_points", torch.cat(points) if points else torch.zeros(0, 3), persistent=False)
        self.register_buffer("lidar_owner", torch.cat(owners) if owners else torch.zeros(0, dtype=torch.long),
                             persistent=False)
        # The same returns padded per sweep [G, P, 3] with a validity mask, so a step scores its chosen
        # sweeps together instead of selecting each one's returns with a mask (a wait on the GPU each).
        width = max((len(p) for p in points), default=0)
        padded = torch.zeros(len(points), width, 3)
        valid = torch.zeros(len(points), width, dtype=torch.bool)
        for slot, returns in enumerate(points):
            padded[slot, :len(returns)] = returns
            valid[slot, :len(returns)] = True
        self.register_buffer("lidar_padded", padded, persistent=False)
        self.register_buffer("lidar_valid", valid, persistent=False)

        # Gait prior weights [T, 23]: joints and frames without keypoint evidence lean on the gait.
        seen = torch.zeros(len(times), dtype=torch.bool)
        seen[self.kp_index] = True
        observed = torch.full((23,), UNSEEN_WEIGHT)
        observed[[j - 1 for _, j in COCO_TO_SMPL]] = 1.0
        frames = torch.where(seen, 1.0, UNSEEN_WEIGHT)
        self.register_buffer("prior_weight", frames[:, None] * observed / UNSEEN_WEIGHT, persistent=False)
        steady = ((person.frame_ids[1:] - person.frame_ids[:-1] == 1)
                  & (times[1:] - times[:-1] <= 0.2) & (times[1:] > times[:-1]))
        self.register_buffer("accel_ok", steady[:-1] & steady[1:], persistent=False)
        self.register_buffer("accel_index", self.accel_ok.nonzero().flatten(), persistent=False)

    @property
    def keypoint_observations(self):
        return len(self.kp_index)

    @property
    def lidar_frames(self):
        return len(self.lidar_index)

    def project(self, person):
        """Pixels [N, 12, 2] of the SMPL joints at each keypoint observation, and which are in front."""
        joints = person.joints_at(self.kp_index)[:, self.smpl_joints]
        world = (joints - self.scene_origin) @ self.scene_rotation
        local = torch.einsum("njc,ncd->njd", world - self.kp_origin[:, None], self.kp_rotation)
        depth = local[..., 2]
        pixel = local[..., :2] / depth.clamp_min(0.5)[..., None] * self.kp_focal[:, None] + self.kp_centre[:, None]
        return pixel, depth > 0.5

    def keypoint_terms(self, person):
        """Weighted penalties [N, 2] of the arm and leg groups, each with its better left/right
        assignment, and their weights [N, 2]."""
        pixel, front = self.project(person)
        scale = self.kp_scale[:, None].square()
        swap = list(SWAP)
        direct = gmof((pixel - self.kp_xy).square().sum(-1) / scale, KEYPOINT_SIGMA) * self.kp_weight * front
        mirror = (gmof((pixel[:, swap] - self.kp_xy).square().sum(-1) / scale, KEYPOINT_SIGMA)
                  * self.kp_weight * front[:, swap])
        terms, weights = [], []
        for group in LIMB_GROUPS:
            group = list(group)
            terms.append(torch.minimum(direct[:, group].sum(-1), mirror[:, group].sum(-1)))
            weights.append((self.kp_weight * front)[:, group].sum(-1))
        return torch.stack(terms, -1), torch.stack(weights, -1)

    def keypoint_loss(self, person):
        if not self.keypoint_observations:
            return None
        terms, weights = self.keypoint_terms(person)
        return terms.sum() / weights.sum().clamp_min(1e-6)

    def gait_prior_loss(self, person):
        """Geman-McClure of each joint's angle from its gait pose, weighted by missing evidence."""
        squared = rotation_vector(relative(person.body, person.initial_body)).square().sum(-1)
        weight = self.prior_weight.to(squared)
        return (gmof(squared, PRIOR_SIGMA_RAD) * weight).sum() / weight.sum()

    def pose_accel_loss(self, person):
        """Mean second difference of every joint's rotation away from the gait, over consecutive frames."""
        if not len(self.accel_index):
            return None
        rotations = torch.cat((person.root[:, None], person.body), dim=1)
        reference = torch.cat((person.initial_root[:, None], person.initial_body), dim=1)
        offset = rotation_vector(relative(rotations, reference))
        accel = offset[:-2] - 2 * offset[1:-1] + offset[2:]
        # Charbonnier: the norm, smooth at zero.
        return ((accel.square().sum(-1) + 1e-6).sqrt() - 1e-3)[self.accel_index].mean()

    def shape_anchor_loss(self, person):
        """Mean Huber penalty of each Gaussian's canonical drift from its SMPL vertex beyond SHAPE_FREE_M."""
        drift = ((person.means - person.vertices).square().sum(-1) + 1e-12).sqrt()
        excess = (drift - SHAPE_FREE_M).clamp_min(0)
        return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=SHAPE_HUBER_M)

    def lidar_loss(self, person, frames=None):
        """Mean penalty of the returns of ``frames`` random sweeps (all when None) to the posed Gaussians."""
        if not self.lidar_frames:
            return None
        chosen = torch.arange(self.lidar_frames, device=self.lidar_index.device)
        if frames is not None and self.lidar_frames > frames:
            # A uniform random subset, drawn on the device: randperm of a short range is drawn on the host
            # and copied over, which waits for the GPU.
            chosen = torch.rand(self.lidar_frames, device=self.lidar_index.device).argsort()[:frames]
        index = self.lidar_index[chosen]
        # research.gait.local_mesh of these poses, with the transforms of the step's pose bank.
        mesh = apply(blend(person.weights, person.local_transforms(index)), person.means)
        rotation, position = person.box_poses(index)
        mesh = mesh @ rotation.transpose(-1, -2) + position[:, None]
        anchor_rotation, anchor_position = person.anchor_rotation[index], person.anchor_position[index]
        # The returns were cut with the annotated cuboid, which is the anchor box of each pose.
        returns = self.lidar_padded[chosen] @ anchor_rotation.transpose(-1, -2) + anchor_position[:, None]
        nearest = torch.cdist(returns, mesh).min(-1).values
        valid = self.lidar_valid[chosen]
        # The mean over the real returns of all chosen sweeps; padding rows carry no weight.
        return (gmof(nearest.square(), LIDAR_SIGMA_M) * valid).sum() / valid.sum()

    @torch.no_grad()
    def summary(self, person):
        result = {"keypoint_observations": self.keypoint_observations, "lidar_frames": self.lidar_frames}
        if self.occluded_keypoints:
            result["keypoints_occluded"] = self.occluded_keypoints
        if self.keypoint_observations:
            pixel, front = self.project(person)
            mirror = (pixel[:, list(SWAP)] - self.kp_xy).norm(dim=-1)
            error = (pixel - self.kp_xy).norm(dim=-1)
            for group in LIMB_GROUPS:
                group = list(group)
                flip = mirror[:, group].mean(-1) < error[:, group].mean(-1)
                error[:, group] = torch.where(flip[:, None], mirror[:, group], error[:, group])
            error = error[(self.kp_weight > 0) & front]
            result["keypoint_error_px"] = round(float(error.median()), 2) if len(error) else None
        if self.lidar_frames:
            result["lidar_fit"] = round(float(self.lidar_loss(person)), 4)
        return result

    @torch.no_grad()
    def cost(self, person):
        terms = [term for term in (self.keypoint_loss(person), self.lidar_loss(person)) if term is not None]
        return float(sum(terms)) if terms else 0.0


@torch.no_grad()
def choose_phase(person, fit, cycle, times, rotations, centers, height, steps, cadences=CADENCE_SCALES,
                 warp=True):
    """Pose ``person`` with the cadence, phase and phase drift that best explain its keypoints and LiDAR.

    A grid of cadence scales x phases comes first; each cadence pays CADENCE_PRIOR * log(scale)^2 so
    evidence has to earn a departure from the walk-ratio cadence. With enough keypoints, offsets at
    knots every WARP_KNOT_S seconds then follow a slowly changing pace (coordinate descent, each
    offset paying WARP_PRIOR * offset^2). Returns what was decided.
    """
    def pose(**options):
        root, body, shift, decided = gait_poses(cycle, person, times, rotations, centers, height, **options)
        for name, value in (("root", root), ("body", body), ("translation", shift)):
            getattr(person, name).copy_(value)
        return (root, body, shift), decided

    evidence = fit.keypoint_observations or fit.lidar_frames
    best = None
    for scale in cadences if evidence else (1.0,):
        for k in range(steps if evidence else 1):
            poses, decided = pose(phase=k / steps, cadence_scale=scale)
            cost = fit.cost(person) + CADENCE_PRIOR * math.log(scale) ** 2
            if best is None or cost < best[0]:
                best = (cost, poses, decided, {"phase": k / steps, "cadence_scale": scale})
    span = float(times[-1] - times[0])
    if warp and fit.keypoint_observations >= WARP_MIN_KEYPOINTS and span > WARP_KNOT_S:
        _, _, decided, options = best
        options = {**options, "hip_scale": decided["gait_hip_scale"]}
        knots = torch.linspace(float(times[0]), float(times[-1]), math.ceil(span / WARP_KNOT_S) + 1)
        offsets = torch.zeros(len(knots))
        for step in WARP_STEPS:
            for knot in range(len(knots)):
                for change in (-step, step):
                    trial = offsets.clone()
                    trial[knot] = (trial[knot] + change).clamp(-WARP_LIMIT, WARP_LIMIT)
                    poses, decided = pose(**options, warp=(knots, trial))
                    total = (fit.cost(person) + CADENCE_PRIOR * math.log(options["cadence_scale"]) ** 2
                             + WARP_PRIOR * float(trial.square().sum()))
                    if total < best[0]:
                        offsets = trial
                        best = (total, poses, decided, {**options, "warp": (knots, trial)})
    cost, poses, decided, _ = best
    for name, value in zip(("root", "body", "translation"), poses, strict=True):
        getattr(person, name).copy_(value)
        getattr(person, f"initial_{name}").copy_(value)
    return {**decided, "gait_phase_cost": round(cost, 4), **fit.summary(person)}
