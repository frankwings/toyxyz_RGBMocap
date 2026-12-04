"""Fit MoCapAnything V2 joint positions to the user's skeleton (NumPy only).

MCA2 predicts root-relative joint positions on the reference skeleton in a
Y-up frame. On custom rigs its bone lengths do not follow the rig, and its
rotation branch barely moves, so rotations are solved here from positions:

1. scale the prediction to the rig (total bone length),
2. keep each bone's predicted direction with the rig's bone length,
3. pull each leg so its end reaches the predicted end position (FABRIK),
4. solve one rotation per joint (Kabsch for branching joints, minimal swing
   otherwise) and rebuild positions by forward kinematics.

Rotations map the rig's rest pose to the frame (rest axes are the identity),
so the result is rigid by construction.
"""

import numpy as np

REACH_BONES = 3
FLOOR_PERCENTILE = 5.


def depth_order(parents):
    parents = np.asarray(parents)
    order, seen = [], set()
    while len(order) < len(parents):
        added = False
        for joint, parent in enumerate(parents):
            if joint not in seen and (parent < 0 or parent in seen):
                order.append(joint)
                seen.add(joint)
                added = True
        if not added:
            raise ValueError('The skeleton hierarchy has a cycle.')
    return order


def children(parents):
    parents = np.asarray(parents)
    return [np.flatnonzero(parents == joint) for joint in range(len(parents))]


def bones(parents):
    parents = np.asarray(parents)
    child = np.flatnonzero(parents >= 0)
    return child, parents[child]


def scale_to_rig(positions, parents, rest):
    """One factor that matches the median total bone length to the rig's."""
    child, parent = bones(parents)
    predicted = np.linalg.norm(positions[:, child] - positions[:, parent], axis=-1).sum(1)
    rig = np.linalg.norm(rest[child] - rest[parent], axis=-1).sum()
    median = float(np.median(predicted))
    if not np.isfinite(median) or median <= 0 or rig <= 0:
        raise ValueError('The predicted skeleton has no measurable size.')
    return rig / median


def leg_ends(parents, rest, fraction=.15):
    """Leaf joints in the lowest part of the rest pose (paws, hooves, feet)."""
    parents = np.asarray(parents)
    leaves = [j for j in range(len(parents)) if j not in set(parents.tolist())]
    height = rest[:, 1] - rest[:, 1].min()
    top = height.max()
    return [j for j in leaves if height[j] < fraction * top]


def chain(parents, joint, length):
    """Up to `length` bones ending at `joint`, ordered from the fixed end."""
    result = [joint]
    while len(result) <= length and parents[result[-1]] >= 0:
        result.append(int(parents[result[-1]]))
    return result[::-1]


def fabrik(points, target, iterations=20, tolerance=1e-4):
    """Move a chain's free end to `target` while keeping its base and bone lengths."""
    points = np.array(points, float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    base = points[0].copy()
    span = target - base
    distance = np.linalg.norm(span)
    if distance >= lengths.sum():
        direction = span / max(distance, 1e-12)
        points[1:] = base + direction * np.cumsum(lengths)[:, None]
        return points
    for _ in range(iterations):
        points[-1] = target
        for i in range(len(points) - 2, -1, -1):
            step = points[i] - points[i + 1]
            points[i] = points[i + 1] + step / max(np.linalg.norm(step), 1e-12) * lengths[i]
        points[0] = base
        for i in range(1, len(points)):
            step = points[i] - points[i - 1]
            points[i] = points[i - 1] + step / max(np.linalg.norm(step), 1e-12) * lengths[i - 1]
        if np.linalg.norm(points[-1] - target) < tolerance:
            break
    return points


def swing(source, target):
    """Batched shortest-arc rotations taking `source` directions onto `target`."""
    a = source / np.maximum(np.linalg.norm(source, axis=-1, keepdims=True), 1e-12)
    b = target / np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-12)
    axis = np.cross(a, b)
    sine = np.linalg.norm(axis, axis=-1)
    cosine = (a * b).sum(-1)
    result = np.broadcast_to(np.eye(3), a.shape[:-1] + (3, 3)).copy()
    regular = sine > 1e-9
    if regular.any():
        k = axis[regular] / sine[regular, None]
        angle = np.arctan2(sine[regular], cosine[regular])
        cross = np.zeros(k.shape[:-1] + (3, 3))
        cross[..., 0, 1], cross[..., 0, 2] = -k[..., 2], k[..., 1]
        cross[..., 1, 0], cross[..., 1, 2] = k[..., 2], -k[..., 0]
        cross[..., 2, 0], cross[..., 2, 1] = -k[..., 1], k[..., 0]
        result[regular] = (np.eye(3) + np.sin(angle)[:, None, None] * cross
                           + (1 - np.cos(angle))[:, None, None] * cross @ cross)
    opposite = (~regular) & (cosine < 0)
    if opposite.any():
        # Rotate 180 degrees about any axis perpendicular to the direction.
        v = a[opposite]
        helper = np.where(np.abs(v[:, :1]) < .9, [[1., 0., 0.]], [[0., 1., 0.]])
        k = np.cross(v, helper)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        result[opposite] = 2 * k[:, :, None] * k[:, None, :] - np.eye(3)
    return result


def kabsch(source, target):
    """Batched rotations best aligning point sets source[..., n, 3] to target."""
    covariance = np.einsum('...ni,...nj->...ij', target, source)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(u @ vt))
    sign[sign == 0] = 1.
    fix = np.broadcast_to(np.eye(3), u.shape).copy()
    fix[..., 2, 2] = sign
    return u @ fix @ vt


def global_rotations(positions, rest, parents):
    """Rest-to-frame rotation for every joint, from joint positions only."""
    parents = np.asarray(parents)
    frames, count = positions.shape[:2]
    kids = children(parents)
    rotations = np.broadcast_to(np.eye(3), (frames, count, 3, 3)).copy()
    for joint in depth_order(parents):
        parent = parents[joint]
        inherited = rotations[:, parent] if parent >= 0 else np.broadcast_to(np.eye(3), (frames, 3, 3))
        if len(kids[joint]) >= 2:
            source = np.broadcast_to(rest[kids[joint]] - rest[joint], (frames, len(kids[joint]), 3))
            target = positions[:, kids[joint]] - positions[:, joint, None]
            rotations[:, joint] = kabsch(source, target)
        elif len(kids[joint]) == 1:
            child = kids[joint][0]
            bent = np.einsum('tij,j->ti', inherited, rest[child] - rest[joint])
            rotations[:, joint] = swing(bent, positions[:, child] - positions[:, joint]) @ inherited
        else:
            rotations[:, joint] = inherited
    return rotations


def forward(rotations, rest, parents, root):
    """Joint positions from rest-to-frame rotations and the rig's bone offsets."""
    parents = np.asarray(parents)
    frames, count = rotations.shape[:2]
    positions = np.zeros((frames, count, 3))
    for joint in depth_order(parents):
        parent = parents[joint]
        if parent < 0:
            positions[:, joint] = root + 0. * rest[joint]
        else:
            positions[:, joint] = positions[:, parent] + np.einsum(
                'tij,j->ti', rotations[:, parent], rest[joint] - rest[parent])
    return positions


def solve(positions, rest, parents, root):
    """Rotations from positions, then positions from rotations (rigid)."""
    placed = positions - positions[:, :1] + rest[0]
    rotations = global_rotations(placed, rest, parents)
    return rotations, forward(rotations, rest, parents, root)


def fit(predicted, rest, parents, *, ends=None, reach=REACH_BONES):
    """Fit predicted positions [T, J, 3] (any unit, root-relative) to the rig.

    Returns rest-to-frame rotations, rig-rigid positions in metres with the
    clip's floor at y = 0, and a small numeric report.
    """
    predicted = np.asarray(predicted, float)
    rest = np.asarray(rest, float)
    parents = np.asarray(parents)
    if predicted.ndim != 3 or predicted.shape[1:] != rest.shape or not np.isfinite(predicted).all():
        raise ValueError('Predicted joints do not match the rig.')
    scale = scale_to_rig(predicted, parents, rest)
    target = predicted * scale
    ends = leg_ends(parents, rest) if ends is None else list(ends)
    rotations, positions = solve(target, rest, parents, target[:, 0])
    gap_before = np.linalg.norm(positions[:, ends] - target[:, ends], axis=-1) if ends else np.zeros((len(target), 0))
    if ends and reach > 0:
        reached = positions.copy()
        on_chain = set()
        for end in ends:
            links = chain(parents, end, reach)
            on_chain.update(links)
            for t in range(len(target)):
                reached[t, links] = fabrik(reached[t, links], target[t, end])
        # Joints hanging off a reached chain follow their nearest chain ancestor.
        for joint in depth_order(parents):
            if joint in on_chain:
                continue
            ancestor = parents[joint]
            while ancestor >= 0 and ancestor not in on_chain:
                ancestor = parents[ancestor]
            if ancestor >= 0:
                reached[:, joint] += reached[:, ancestor] - positions[:, ancestor]
        rotations, positions = solve(reached, rest, parents, target[:, 0])
    gap_after = np.linalg.norm(positions[:, ends] - target[:, ends], axis=-1) if ends else gap_before
    clearance = rest[:, 1] - rest[:, 1].min()
    lowest = (positions[:, ends, 1] - clearance[ends]).min(1) if ends else positions[..., 1].min(1)
    floor = float(np.percentile(lowest, FLOOR_PERCENTILE))
    positions[..., 1] -= floor
    child, parent = bones(parents)
    predicted_length = np.median(np.linalg.norm(target[:, child] - target[:, parent], axis=-1), axis=0)
    rig_length = np.linalg.norm(rest[child] - rest[parent], axis=-1)
    usable = rig_length >= .03 * (rest[:, 1].max() - rest[:, 1].min())
    ratio = predicted_length[usable] / rig_length[usable] if usable.any() else np.ones(1)
    report = dict(scale=float(scale), floor_offset_m=-floor, ends=[int(j) for j in ends],
                  bone_length_ratio=[float(ratio.min()), float(ratio.max())],
                  end_gap_m_median=[float(np.median(gap_before)) if gap_before.size else 0.,
                                    float(np.median(gap_after)) if gap_after.size else 0.])
    return rotations, positions, report


def world_matrices(rotations, positions):
    frames, count = positions.shape[:2]
    world = np.zeros((frames, count, 4, 4), np.float32)
    world[..., :3, :3] = rotations
    world[..., :3, 3] = positions
    world[..., 3, 3] = 1.
    return world


def tip_offsets(parents, rest):
    """End-site offsets: leaves extend 35 % of their parent bone, others are unused."""
    parents = np.asarray(parents)
    ends = np.tile(np.array([0., .02, 0.]), (len(parents), 1))
    kids = children(parents)
    for joint, parent in enumerate(parents):
        if parent >= 0 and not len(kids[joint]):
            bone = rest[joint] - rest[parent]
            if np.linalg.norm(bone) > 1e-4:
                ends[joint] = .35 * bone
    return ends
