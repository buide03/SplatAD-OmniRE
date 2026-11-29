"""A fixed set of articulated Gaussians per PandaSet UUID."""
import torch
from torch import nn

from .geometry import apply, blend, joint_transforms, matrix_quat, quat_matrix, mesh_gaussians, slerp

GAUSSIAN_PARAMETERS = ("means", "quats", "scales", "opacities", "features_dc", "features_rest")

class SMPLTrack(nn.Module):
    def __init__(self, track, body, scene_from_world, time_offset, feature_dim, opacity, optimize):
        super().__init__()
        self.uuid = track["uuid"]
        self.parents = body.parents
        betas = torch.tensor(track["betas"], dtype=torch.float32)
        vertices, joints, inverse = body.canonical(betas)
        frames = [frame for frame in track["frames"] if frame["valid"]]
        times = torch.tensor([f["timestamp_s"] - time_offset for f in frames], dtype=torch.float32)
        frame_ids = torch.tensor([f["frame_idx"] for f in frames])
        roots = torch.tensor([f["root_translation"] for f in frames], dtype=torch.float32)
        root_quats = torch.tensor([f["root_quat_wxyz"] for f in frames], dtype=torch.float32)
        body_quats = torch.tensor([f["body_quats_wxyz"] for f in frames], dtype=torch.float32)
        rotation = scene_from_world[:3, :3].float()
        # SMPL root rotations pivot about the pelvis, so rotate the offset about it too.
        roots = (roots + joints[0]) @ rotation.T + scene_from_world[:3, 3] - joints[0]
        root_quats = matrix_quat(rotation @ quat_matrix(root_quats))
        for name, x in {
            "betas": betas, "vertices": vertices, "joints": joints, "inverse_canonical": inverse,
            "faces": body.faces, "weights": body.weights, "times": times, "frame_ids": frame_ids,
            "vertex_ids": torch.arange(len(vertices)), "initial_translation": roots.clone(),
            "initial_root": root_quats.clone(), "initial_body": body_quats.clone(),
        }.items():
            self.register_buffer(name, x)
        self.translation = nn.Parameter(roots, requires_grad=optimize)
        self.replay_translation_tangents = None
        # R3: pose relative to the learned actor box, and velocities that carry gradients.
        self.box_at = None
        self.exact_velocity = False
        # One training step's boxes of every actor at every pose time (PedestrianModel.box_table), and
        # where this track's rows and actor column are in it. None outside a step: query box_at instead.
        self.box_table = None
        self.box_rows_list = None
        self.box_actor = None
        self.bank_offset = None  # First row of this track's poses in the table's pose bank.
        # Host copies for indices computed on the CPU, so a step does not wait on the GPU per person.
        self.times_cpu, self.frame_ids_cpu = times.clone(), frame_ids.clone()
        self.register_buffer("render_offsets", torch.tensor([0.0, 0.01, -0.01]), persistent=False)
        self.root = nn.Parameter(root_quats, requires_grad=optimize)
        self.body = nn.Parameter(body_quats, requires_grad=optimize)
        quats, scales = mesh_gaussians(vertices, body.faces)
        self.means = nn.Parameter(vertices.clone())
        self.quats = nn.Parameter(quats)
        self.scales = nn.Parameter(scales)
        self.opacities = nn.Parameter(torch.full_like(vertices[:, :1], opacity).logit())
        self.features_dc = nn.Parameter(torch.full_like(vertices, 0.5))
        self.features_rest = nn.Parameter(torch.randn(len(vertices), feature_dim))

    @torch.no_grad()
    def anchor_to(self, box_at):
        """Re-express the root in the frame of the actor's cuboid, which keeps training.

        ``box_at(times)`` returns box rotations [T, 3, 3] and centers [T, 3] in the scene frame.
        The mesh is unchanged at anchoring time; afterwards it follows the optimized trajectory.
        """
        rotation, position = box_at(self.times)
        rotation, position = rotation.detach().float(), position.detach().float()
        pelvis = self.joints[0]
        # Root rotations pivot about the pelvis: R_B (T_local(x) - j0) + j0 = T_world(x).
        local = lambda shift: ((pelvis + shift - position)[..., None, :] @ rotation).squeeze(-2) - pelvis
        turn = lambda quat: matrix_quat(rotation.transpose(-1, -2) @ quat_matrix(quat))
        self.translation.copy_(local(self.translation))
        self.initial_translation.copy_(local(self.initial_translation))
        self.root.copy_(turn(self.root))
        self.initial_root.copy_(turn(self.initial_root))
        self.register_buffer("anchor_rotation", rotation.clone())
        self.register_buffer("anchor_position", position.clone())
        self.box_at = box_at

    def scene_to_local(self, offset):
        """Rotate per-pose scene-frame offsets [F, 3] into the frame the translation lives in."""
        if self.box_at is None:
            return offset
        return (offset[..., None, :] @ self.anchor_rotation).squeeze(-2)

    def joints_at(self, index, initial=False):
        """Scene-frame positions of the 24 joints at pose indices [K] -> [K, 24, 3].

        Anchored tracks include the box at each pose's time, so losses on these positions see the
        motion a viewer sees, whether it comes from the local pose or from the learned box.
        """
        bank = None if initial else self.bank()
        if bank is not None:
            joints = bank.joints[self.bank_index(index)] + self.translation[index][..., None, :]
        else:
            roots = self.initial_root if initial else self.root
            body = self.initial_body if initial else self.body
            translation = self.initial_translation if initial else self.translation
            rotations = quat_matrix(torch.cat((roots[index][..., None, :], body[index]), dim=-2))
            transforms = joint_transforms(rotations, self.joints, self.parents)
            joints = apply(transforms[..., :3, :], self.joints) + translation[index][..., None, :]
        if self.box_at is None:
            return joints
        if initial:
            rotation, position = self.anchor_rotation[index], self.anchor_position[index]
        else:
            rotation, position = self.box_poses(index)
        return joints @ rotation.transpose(-1, -2) + position[..., None, :]

    def bank(self):
        """The step's table, when it holds this track's posed skeletons (PedestrianModel.box_table)."""
        table = self.box_table if self.training else None
        return table if table is not None and self.bank_offset is not None else None

    def bank_index(self, index):
        """Pose ``index`` (an int, a slice or a tensor) as rows of the table's pose bank."""
        if isinstance(index, int):
            return self.bank_offset + index
        if isinstance(index, slice):
            span = range(len(self.times))[index]
            return slice(self.bank_offset + span.start, self.bank_offset + span.stop, span.step)
        return index + self.bank_offset

    def local_transforms(self, index):
        """Skinning transforms [K, 24, 3, 4] of pose ``index`` in the box frame, before the box transform:
        the transforms research.gait.local_mesh blends."""
        bank = self.bank()
        if bank is not None:
            return bank.local[self.bank_index(index)]
        rotations = quat_matrix(torch.cat((self.root[index][..., None, :], self.body[index]), dim=-2))
        transform = joint_transforms(rotations, self.joints, self.parents) @ self.inverse_canonical
        shift = self.translation[index]
        return torch.cat((transform[..., :3, :3], transform[..., :3, 3:] + shift[..., None, :, None]), dim=-1)

    def box_poses(self, index):
        """Box rotations [K, 3, 3] and centres [K, 3] at the times of pose ``index`` (an int, a slice or
        a tensor), from the step's shared table when one is set; the same values as box_at would give."""
        table = self.box_table if self.training else None
        if table is None:
            return self.box_at(self.times[index].reshape(-1))
        if isinstance(index, int):
            row = self.box_rows_list[index]
            rows = slice(row, row + 1)
        else:
            rows = self.box_rows[index].reshape(-1)
        return table.rotation[rows, self.box_actor], table.position[rows, self.box_actor]

    def _span(self, time):
        """Query consecutive valid poses or briefly hold the endpoint of a segment."""
        index = torch.searchsorted(self.times, time)
        lo, hi = (index - 1).clamp(0, len(self.times) - 1), index.clamp(0, len(self.times) - 1)
        near = torch.where((time - self.times[lo]).abs() <= (time - self.times[hi]).abs(), lo, hi)
        contiguous = (self.frame_ids[hi] - self.frame_ids[lo] == 1) & (self.times[hi] - self.times[lo] <= 0.2)
        visible = contiguous | ((time - self.times[near]).abs() <= 0.055)
        lo, hi = torch.where(contiguous, lo, near), torch.where(contiguous, hi, near)
        alpha = ((time - self.times[lo]) / (self.times[hi] - self.times[lo]).clamp_min(1e-6)).clamp(0, 1)
        return lo, hi, alpha, visible

    @torch.no_grad()
    def prepare_smooth_replay(self):
        """Fit root translation derivatives for the valid runs in this checkpoint."""
        from scipy.interpolate import PchipInterpolator

        times = self.times.cpu().numpy()
        roots = self.translation.detach().cpu().numpy()
        gaps = ((self.frame_ids[1:] - self.frame_ids[:-1] != 1)
                | (self.times[1:] - self.times[:-1] > 0.2))
        ends = [*(gaps.nonzero().flatten() + 1).tolist(), len(times)]
        tangents = self.translation.detach().new_zeros(self.translation.shape)
        start = 0
        for end in ends:
            if end - start >= 2:
                span = slice(start, end)
                derivatives = PchipInterpolator(times[span], roots[span], axis=0)(times[span], nu=1)
                tangents[span] = tangents.new_tensor(derivatives)
            start = end
        self.replay_translation_tangents = tangents

    def _smooth_translation(self, lo, hi, alpha):
        start, end = self.translation[lo], self.translation[hi]
        dt = self.times[hi] - self.times[lo]
        left = self.replay_translation_tangents[lo]
        right = self.replay_translation_tangents[hi]
        delta = end - start
        position = start + alpha.square() * (3 - 2 * alpha) * delta
        position = position + dt * alpha * (1 - alpha) * ((1 - alpha) * left - alpha * right)
        speed = (6 * alpha * (1 - alpha) * delta / dt.clamp_min(1e-6)
                 + (1 - alpha) * (1 - 3 * alpha) * left + alpha * (3 * alpha - 2) * right)
        return position, speed

    def _world_transforms(self, index, other=None, alpha=None, initial=False, shift_override=None, time=None):
        bank = self.bank() if other is None and not initial and time is None else None
        if bank is not None:
            # The pose's own transforms, already in the step's bank.
            transform = bank.local[self.bank_index(index)]
        else:
            roots = self.initial_root if initial else self.root
            body = self.initial_body if initial else self.body
            translation = self.initial_translation if initial else self.translation
            q = torch.cat((roots[:, None], body), dim=1)
            pose, shift = q[index], translation[index]
            if other is not None:
                pose = slerp(pose, q[other], alpha)
                shift = shift.lerp(translation[other], alpha) if shift_override is None else shift_override
            transform = joint_transforms(quat_matrix(pose), self.joints, self.parents) @ self.inverse_canonical
            transform = torch.cat((transform[..., :3, :3], transform[..., :3, 3:] + shift[..., None, :, None]),
                                  dim=-1)
        if self.box_at is None:
            return transform
        if initial:
            rotation, position = self.anchor_rotation[index], self.anchor_position[index]
            if other is not None:
                turn = slerp(matrix_quat(rotation), matrix_quat(self.anchor_rotation[other]), alpha)
                rotation, position = quat_matrix(turn), position.lerp(self.anchor_position[other], alpha)
        else:
            # The box where the scene is queried, or at each pose's own time.
            rotation, position = self.box_at(time.reshape(1)) if time is not None else self.box_poses(index)
            rotation = rotation.reshape(*torch.as_tensor(index).shape, 3, 3)
            position = position.reshape(*torch.as_tensor(index).shape, 3)
        rotation = rotation[..., None, :, :]
        return torch.cat((rotation @ transform[..., :3], rotation @ transform[..., 3:]
                          + position[..., None, :, None]), dim=-1)

    def _posed(self, time, initial=False):
        lo, hi, alpha, visible = self._span(time)
        shift = (self._smooth_translation(lo, hi, alpha)[0]
                 if self.replay_translation_tangents is not None and not initial else None)
        transform = self._world_transforms(lo, hi, alpha, initial, shift_override=shift, time=time)
        return blend(self.weights, transform), visible

    def mesh_at(self, time, initial=False):
        time = time.to(self.times).reshape(())
        if self.box_at is not None:
            transform, visible = self._posed(time, initial)
            return apply(transform, self.vertices), visible
        lo, hi, alpha, visible = self._span(time)
        transform = self._world_transforms(lo, hi, alpha, initial)
        return apply(blend(self.weights, transform), self.vertices), visible

    def get_gaussians_at(self, time, motion=True, table=None):
        """``table``: the step's shared boxes, built at this same ``time`` (PedestrianModel.box_table)."""
        if self.box_at is not None or self.exact_velocity:
            return self._exact_gaussians_at(time.to(self.times).reshape(()), motion, table=table)
        lo, hi, alpha, visible = self._span(time.to(self.times).reshape(()))
        smooth_shift, root_speed = (self._smooth_translation(lo, hi, alpha)
                                    if self.replay_translation_tangents is not None else (None, None))
        transform = blend(self.weights, self._world_transforms(lo, hi, alpha, shift_override=smooth_shift))
        means = apply(transform, self.means)
        quats = matrix_quat(transform[..., :3] @ quat_matrix(self.quats))
        velocity = torch.zeros_like(means)
        if motion:
            with torch.no_grad():
                prev = (lo - 1).clamp_min(0)
                following = (hi + 1).clamp_max(len(self.times) - 1)
                same = lo == hi
                start = torch.where(same & (self.frame_ids[lo] - self.frame_ids[prev] == 1)
                                    & (self.times[lo] - self.times[prev] <= 0.2), prev, lo)
                end = torch.where(same & (self.frame_ids[following] - self.frame_ids[hi] == 1)
                                  & (self.times[following] - self.times[hi] <= 0.2), following, hi)
                dt = (self.times[end] - self.times[start]).clamp_min(1e-6)
                difference = self._world_transforms(end) - self._world_transforms(start)
                velocity = apply(blend(self.weights, difference / dt), self.means) * visible
                if root_speed is not None:
                    linear_root_speed = (self.translation[end] - self.translation[start]) / dt
                    velocity = velocity + (root_speed - linear_root_speed) * visible
        return {
            "means": means, "quats": quats, "velocities": velocity,
            "scales": self.scales.exp(), "opacities": self.opacities.sigmoid().squeeze(-1) * visible,
            "features_dc": self.features_dc, "features_rest": self.features_rest,
        }

    def _posed_together(self, times, boxes=None):
        """``_posed`` at several query times [Q] at once: one kinematic chain and one box query.

        The same operations per time as ``_posed`` without replay smoothing; ``boxes`` are the
        rotations [Q, 3, 3] and centres [Q, 3] of this track's box at ``times`` when already known.
        """
        lo, hi, alpha, visible = self._span(times)
        q = torch.cat((self.root[:, None], self.body), dim=1)
        pose = slerp(q[lo], q[hi], alpha[:, None, None])
        shift = self.translation[lo].lerp(self.translation[hi], alpha[:, None])
        transform = joint_transforms(quat_matrix(pose), self.joints, self.parents) @ self.inverse_canonical
        transform = torch.cat((transform[..., :3, :3], transform[..., :3, 3:] + shift[..., None, :, None]), dim=-1)
        if self.box_at is not None:
            rotation, position = boxes if boxes is not None else self.box_at(times)
            rotation = rotation[:, None]
            transform = torch.cat((rotation @ transform[..., :3], rotation @ transform[..., 3:]
                                   + position[:, None, :, None]), dim=-1)
        return blend(self.weights, transform), visible

    def _exact_gaussians_at(self, time, motion, step=0.01, table=None):
        """R3: the scene velocity is the central difference of the posed Gaussians, with gradients.

        It covers joint motion, root motion and the learned box trajectory, so rolling shutter and
        LiDAR sweep timing also supervise the pose and the box.
        """
        if self.replay_translation_tangents is not None or step != 0.01:
            transform, visible = self._posed(time)
            ahead = behind = None
            if motion:
                ahead, _ = self._posed(time + step)
                behind, _ = self._posed(time - step)
        else:
            # The time and the two velocity samples go through the chain together.
            count = 3 if motion else 1
            times = time.reshape(1) + self.render_offsets[:count]
            boxes = None
            if table is not None and self.box_at is not None and self.training:
                rows = slice(table.render, table.render + count)
                boxes = table.rotation[rows, self.box_actor], table.position[rows, self.box_actor]
            transforms, visible = self._posed_together(times, boxes)
            transform, visible = transforms[0], visible[0]
            ahead, behind = (transforms[1], transforms[2]) if motion else (None, None)
        means = apply(transform, self.means)
        quats = matrix_quat(transform[..., :3] @ quat_matrix(self.quats))
        velocity = torch.zeros_like(means)
        if motion:
            velocity = apply((ahead - behind) / (2 * step), self.means) * visible
        return {
            "means": means, "quats": quats, "velocities": velocity,
            "scales": self.scales.exp(), "opacities": self.opacities.sigmoid().squeeze(-1) * visible,
            "features_dc": self.features_dc, "features_rest": self.features_rest,
        }
