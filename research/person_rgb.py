"""R3-hybrid: a photometric term per pedestrian crop, so a small person pulls on its own mesh.

SplatAD's RGB loss averages over the whole image, where a far walker 40 x 80 px is about 0.1% of the
pixels: its gradient on the pose is close to zero. Here each SMPL person in the rendered image gets
the L1 of its own crop, averaged over that crop, so a 40 px walker weighs as much as a 300 px one.

The crop comes from projecting the person's posed mesh with the camera that was just rendered, so it
follows the mesh rather than the annotated cuboid. The term starts late and ramps up: colour moves a
limb by a few pixels at most, so keypoints and LiDAR bring the pose close first and RGB refines it.
"""
import math

import torch


def ramp(step, start, steps):
    """0 before ``start``, then linear to 1 over ``steps``."""
    if step < start:
        return 0.0
    return 1.0 if steps <= 0 else min(1.0, (step - start) / steps)


def projected_box(points, viewmat, lens, height, width, margin=0.1, min_px=8.0, min_inside=0.3):
    """Integer crop (x1, y1, x2, y2) around ``points`` [N, 3] seen by an OpenCV world-to-camera
    ``viewmat`` [4, 4] and intrinsics ``lens`` [3, 3], grown by ``margin`` of its height per side.

    None when the person is behind the camera, shorter than ``min_px`` or mostly outside the image.
    """
    local = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    front = local[:, 2] > 0.5
    if int(front.sum()) < 3:
        return None
    local = local[front]
    pixel = local[:, :2] / local[:, 2:] * torch.stack((lens[0, 0], lens[1, 1])) + lens[:2, 2]
    low, high = pixel.amin(0), pixel.amax(0)
    tall = float(high[1] - low[1])
    if tall < min_px:
        return None
    pad = margin * tall
    x1, y1 = float(low[0]) - pad, float(low[1]) - pad
    x2, y2 = float(high[0]) + pad, float(high[1]) + pad
    full = (x2 - x1) * (y2 - y1)
    cx1, cy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
    cx2, cy2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2 or (cx2 - cx1) * (cy2 - cy1) < min_inside * full:
        return None
    return cx1, cy1, cx2, cy2


def crop_l1(prediction, target, box, mask=None):
    """Mean absolute error of two [H, W, 3] images inside ``box``, over the unmasked pixels."""
    x1, y1, x2, y2 = box
    difference = (prediction[y1:y2, x1:x2] - target[y1:y2, x1:x2]).abs()
    if mask is None:
        return difference.mean()
    weight = mask[y1:y2, x1:x2].to(difference)
    return (difference * weight).sum() / (weight.sum() * difference.shape[-1]).clamp_min(1.0)
