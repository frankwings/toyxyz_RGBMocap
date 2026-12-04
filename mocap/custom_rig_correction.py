"""Motion Correction for custom rigs with any number of legs (NumPy only).

The human correction (`foot_contacts`, `contact_trajectory`, `anatomical_ik`)
assumes two SMPL legs. This module is a separate path for rigs such as MCA2
results; human results never call it.

Input is a rig-rigid motion whose root does not travel (MCA2 crops every frame)
on a Y-up floor at y = 0. Steps:

1. contacts: leg ends (or user-chosen joints) that are low relative to the
   lowest end, or slightly higher but nearly still (a settled paw);
2. root: the horizontal path that keeps planted ends still (median of their
   motion, weighted across legs), carried through flight phases; the height
   puts planted ends on the floor;
3. pinning: each planted end holds its first planted position on the floor
   (FABRIK over its last 3 bones), blended in and out over a few frames;
4. no floor penetration for any joint, then rotations are solved again so the
   rig stays rigid.
"""

import numpy as np

from .mca2_solve import chain, depth_order, fabrik, leg_ends, solve

DEFAULTS = dict(contacts='', strict_height=.03, settle_height=.15, settle_speed=.25, agree_speed=.6, chain=3, blend=3,
                min_frames=3, carry_seconds=.5, passes=3)


def contact_joints(names, parents, rest, chosen=''):
    """Indices of contact joints: named by the user, or the rig's low leaf joints."""
    if chosen:
        wanted = [name.strip() for name in chosen.split(',') if name.strip()]
        missing = [name for name in wanted if name not in names]
        if missing:
            raise ValueError('Unknown contact joints: ' + ', '.join(missing))
        return [names.index(name) for name in wanted]
    ends = leg_ends(parents, rest)
    if not ends:
        raise ValueError('No leg ends found. Name the contact joints explicitly.')
    return ends


def clearances(rest, ends, chosen):
    """Rest height of each contact joint above the rig's lowest point (0 for user-chosen joints)."""
    if chosen:
        return np.zeros(len(ends))
    lowest = rest[:, 1].min()
    return rest[ends, 1] - lowest


def runs(mask):
    """(start, stop) of each True run."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def clean(mask, min_frames):
    """Fill one-frame gaps, then drop runs shorter than min_frames."""
    mask = mask.copy()
    for start, stop in runs(~mask):
        if stop - start == 1 and start > 0 and stop < len(mask):
            mask[start:stop] = True
    for start, stop in runs(mask):
        if stop - start < min_frames:
            mask[start:stop] = False
    return mask


def detect(positions, ends, clearance, height, fps, options):
    """Planted flags [T, K] for the contact joints."""
    heights = positions[:, ends, 1] - clearance[None]
    relative = heights - heights.min(1, keepdims=True)
    strict = relative < options['strict_height'] * height
    # Planted ends move together relative to the root (all by minus the body's
    # velocity). A low end moving against that consensus is still swinging.
    velocity = np.zeros(heights.shape + (2,))
    velocity[1:] = np.diff(positions[:, ends][..., [0, 2]], axis=0) * fps
    velocity[0] = velocity[1] if len(velocity) > 1 else 0.
    for t in range(len(strict)):
        if strict[t].sum() >= 2:
            consensus = np.median(velocity[t][strict[t]], axis=0)
            strict[t] &= np.linalg.norm(velocity[t] - consensus, axis=-1) < options['agree_speed'] * height
    # A paw that hovers just above the floor and barely moves is settled on it.
    relative_motion = positions[:, ends] - positions[:, :1]
    speed = np.zeros(heights.shape)
    speed[1:] = np.linalg.norm(np.diff(relative_motion, axis=0), axis=-1) * fps
    speed[0] = speed[1] if len(speed) > 1 else 0.
    kernel = np.ones(5) / 5
    smooth = np.stack([np.convolve(np.pad(column, 2, mode='edge'), kernel, 'valid') for column in speed.T], 1)
    # The input root does not travel or drop, so a sitting body shows up as raised
    # paws: compare against the lowest contact joint, not against the floor.
    settle = (relative < options['settle_height'] * height) & (smooth < options['settle_speed'] * height)
    planted = strict | settle
    return np.stack([clean(planted[:, k], options['min_frames']) for k in range(len(ends))], 1), strict


def root_path(positions, ends, planted, clearance, fps, options):
    """Root offsets [T, 3] that keep planted contact joints still and on the floor."""
    frames = len(positions)
    offset = np.zeros((frames, 3))
    velocity = np.zeros(2)
    idle = 0
    carry = int(round(options['carry_seconds'] * fps))
    for t in range(1, frames):
        both = planted[t] & planted[t - 1]
        if both.any():
            step = positions[t, ends][both][:, [0, 2]] - positions[t - 1, ends][both][:, [0, 2]]
            velocity = -np.median(step, axis=0)
            idle = 0
        else:
            idle += 1
            if idle > carry:
                velocity = velocity * .8
        offset[t, [0, 2]] = offset[t - 1, [0, 2]] + velocity
    floor = np.full(frames, np.nan)
    for t in range(frames):
        if planted[t].any():
            floor[t] = (positions[t, ends, 1] - clearance)[planted[t]].min()
    known = np.flatnonzero(np.isfinite(floor))
    if len(known):
        floor = np.interp(np.arange(frames), known, floor[known])
    else:
        floor = np.zeros(frames)
    kernel = np.ones(5) / 5
    offset[:, 1] = -np.convolve(np.pad(floor, 2, mode='edge'), kernel, 'valid')
    return offset


def pin(world, parents, ends, planted, clearance, options, reference=None):
    """Hold each planted contact joint at its first planted floor position (taken from `reference`)."""
    reference = world if reference is None else reference
    pinned = world.copy()
    frames = len(world)
    weight_all = np.zeros((frames, len(ends)))
    for k, end in enumerate(ends):
        links = chain(parents, end, options['chain'])
        for start, stop in runs(planted[:, k]):
            target = reference[start, end].copy()
            target[1] = clearance[k]
            blend = options['blend']
            for t in range(max(0, start - blend), min(frames, stop + blend)):
                if t < start:
                    weight = (t - start + blend + 1) / (blend + 1)
                elif t >= stop:
                    weight = (stop + blend - t) / (blend + 1)
                else:
                    weight = 1.
                if weight <= weight_all[t, k]:
                    continue
                weight_all[t, k] = weight
                goal = (1 - weight) * reference[t, end] + weight * target
                pinned[t, links] = fabrik(world[t, links], goal)
    on_chain = {joint for end in ends for joint in chain(parents, end, options['chain'])}
    for joint in depth_order(parents):
        if joint in on_chain:
            continue
        ancestor = parents[joint]
        while ancestor >= 0 and ancestor not in on_chain:
            ancestor = parents[ancestor]
        if ancestor >= 0:
            pinned[:, joint] += pinned[:, ancestor] - world[:, ancestor]
    return pinned, weight_all


def correct(rotations, positions, names, parents, rest, fps, value=None):
    """Return corrected rotations, positions, contacts and a report. Inputs are not modified."""
    options = {**DEFAULTS, **(value or {})}
    parents = np.asarray(parents)
    rest = np.asarray(rest, float)
    positions = np.asarray(positions, float)
    chosen = options['contacts']
    ends = contact_joints(list(names), parents, rest, chosen)
    clearance = clearances(rest, ends, chosen)
    height = float(np.ptp(rest[:, 1])) or 1.
    planted, strict = detect(positions, ends, clearance, height, fps, options)
    offset = root_path(positions, ends, planted, clearance, fps, options)
    world = positions + offset[:, None]
    current = world
    for _ in range(options['passes']):
        # Re-solving rotations keeps the rig rigid; a branching joint's best-fit
        # rotation can nudge a pinned leg, so pin and solve again.
        pinned, weights = pin(current, parents, ends, planted, clearance, options, reference=world)
        lift = np.maximum(0., -pinned[..., 1].min(1))
        pinned[..., 1] += lift[:, None]
        new_rotations, new_positions = solve(pinned, rest, parents, pinned[:, 0])
        current = new_positions
    moved = np.linalg.norm(new_positions - world, axis=-1)
    report = dict(contacts=[names[j] for j in ends], planted_fraction=planted.mean(0).round(3).tolist(),
                  settled_frames=int((planted & ~strict).sum()),
                  root_travel_m=float(np.linalg.norm(offset[-1, [0, 2]] - offset[0, [0, 2]])),
                  root_path_m=float(np.linalg.norm(np.diff(offset[:, [0, 2]], axis=0), axis=1).sum()),
                  joint_change_m=dict(mean=float(moved.mean()), p99=float(np.percentile(moved, 99))),
                  max_floor_lift_m=float(lift.max()), lowest_joint_m=float(new_positions[..., 1].min()))
    return new_rotations, new_positions, dict(ends=np.array(ends), planted=planted, weights=weights,
                                              root=offset), report


def planted_speed(positions, ends, planted, fps):
    """Median and 90th percentile horizontal speed of joints planted in consecutive frames (m/s)."""
    values = []
    for t in range(len(positions) - 1):
        both = planted[t] & planted[t + 1]
        if both.any():
            step = positions[t + 1, ends][both][:, [0, 2]] - positions[t, ends][both][:, [0, 2]]
            values.extend(np.linalg.norm(step, axis=1) * fps)
    if not values:
        return None
    return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)))
