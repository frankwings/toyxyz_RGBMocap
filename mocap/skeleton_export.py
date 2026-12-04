"""Write a native skeleton's committed world transforms as BVH or FBX.

Shared by native-rig engines (GEM-X SOMA Native77, MoCapAnything V2 custom rigs).
`rest` holds each joint's rest transform and `frames` its per-frame world transform;
rotations are written relative to the rest axes.
"""

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from .export_options import centered_transform
from .source_bvh import continuous_angles, write_channels


def write_skeleton(path, fmt, names, parents, rest_transforms, ends, frames, fps, row, project, progress, *,
                   label, primary=None, root_name='Hips', ue5_target=None, ue5_skin=None, emit=None):
    count = len(names)
    rest = rest_transforms[:, :3, 3].astype(float)
    basis = rest_transforms[:, :3, :3].astype(float)
    if not np.isfinite(frames).all():
        raise ValueError(f'Non-finite {label} animation.')
    rotations = frames[:, :, :3, :3].copy()
    for axes in (basis, rotations):
        if (not np.allclose(axes.swapaxes(-1, -2) @ axes, np.eye(3), rtol=0, atol=1e-4)
                or not np.allclose(np.linalg.det(axes), 1., rtol=0, atol=1e-4)):
            raise ValueError(f'Invalid {label} rotation basis.')
    # Express every world rotation relative to the corresponding native rest axes.
    frames[:, :, :3, :3] = rotations @ basis.transpose(0, 2, 1)
    transform = np.eye(4)
    if row.get('place_at_origin'):
        transform = centered_transform(transform, frames[0, 0, :3, 3], {}, project)
    prepend = row.get('prepend_tpose', False)
    if ue5_target is not None:
        from .ue5_fbx import export_retargeted
        tip_local = np.einsum('nji,nj->ni', basis, ends)
        export_retargeted(path, names, rest, basis, frames[:, :, :3, 3], rotations, fps,
                          ue5_target, in_place=row.get('ue5_in_place', False), emit=emit,
                          source_tip_local=tip_local, skin=ue5_skin)
    elif fmt == 'fbx':
        from .bone_overlay import reference_frame
        from .fbx_writer import write as write_fbx

        # FBX bone tails follow local +Y. Use segment directions for display
        # and apply the same basis in the bind pose and every animation frame.
        directions = ends.astype(float)
        primary = primary or {}
        indices = {name: index for index, name in enumerate(names)}
        for joint, name in enumerate(names):
            children = np.flatnonzero(parents == joint)
            if len(children):
                child = indices.get(primary.get(name))
                tail = rest[child] if child in children else rest[children].mean(axis=0)
                directions[joint] = tail - rest[joint]
        directions[np.linalg.norm(directions, axis=1) < .001] = (0., .02, 0.)
        display = np.stack([reference_frame(direction) for direction in directions])
        tips = np.einsum('nji,nj->ni', display, directions)
        write_fbx(path, names, parents, rest, display, display, tips, frames, fps,
                  transform=transform, progress=progress, rig_name=row.get('rig_name', 'SourceAnimation'),
                  prepend_tpose=prepend, expected_bones=count, rest_pose=row.get('fbx_rest_pose'),
                  root_name=root_name)
    else:
        parent = parents[1:]
        positions = frames[:, :, :3, 3]
        world = frames[:, :, :3, :3]
        offsets = positions[:, 1:] - positions[:, parent]
        fixed = np.einsum('tnji,tnj->tni', world[:, parent], offsets)
        if np.max(abs(fixed - (rest[1:] - rest[parent]))) > 2e-5:
            raise ValueError(f'Non-rigid bone offset in committed {label} animation.')
        local = world.copy()
        local[:, 1:] = world[:, parent].swapaxes(-1, -2) @ world[:, 1:]
        roots = positions[:, 0] + transform[:3, 3]
        if prepend:
            roots = np.concatenate((roots[:1], roots))
            local = np.concatenate((np.broadcast_to(np.eye(3), (1, count, 3, 3)), local))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected')
            angles = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_euler('ZXY').reshape(len(roots), count, 3)
        for joint in range(count):
            angles[:, joint] = continuous_angles(angles[:, joint])
            progress(joint + 1, count)
        write_channels(path, names, parents, rest, ends, roots, np.degrees(angles), ['ZXY'] * count, fps,
                       exclusive=True)

