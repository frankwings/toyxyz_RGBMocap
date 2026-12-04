"""Export the selected SOMA Native77 motion without loading inference models."""

from pathlib import Path

import numpy as np

from .blend_support import Inputs
from .gemx_correct import KIND, selected
from .gemx_result import ASSET, FPS, JOINT_COUNT, POSE, RECEIPT, load_rig, manifest
from .motion_tools import selected_export
from .skeleton_export import write_skeleton


def write(path, row, source, destinations, fmt, progress, *, ue5_target=None, ue5_skin=None, emit=None):
    project = Path(row['project']).resolve()
    source = source.resolve()
    kind = row['kind']
    if kind not in ('initial', KIND):
        raise ValueError('Select the original or corrected SOMA motion.')
    if row.get('scene') is not None or row.get('symmetric_rest') or row.get('bvh_profile', 'generic') != 'generic':
        raise ValueError('SOMA export requires the native rest pose and Generic / Blender profile.')

    inputs = Inputs()
    for name in ('project.json', RECEIPT, ASSET):
        inputs.track(project / name)
    inputs.track(source)
    if selected_export(project, kind) != source:
        raise ValueError('The selected SOMA result changed. Export again.')
    folder = project
    if kind != 'initial':
        correction = selected(project)
        if correction is None:
            raise ValueError('Apply Correction before exporting the corrected SOMA motion.')
        folder = correction[0]
    pose_path = inputs.track(folder / POSE)
    if destinations.intersection(inputs.files):
        raise ValueError('An export destination overlaps a committed source file.')
    rig = load_rig(project)
    names = rig['names'].tolist()
    if any(not name.isascii() or any(c.isspace() or c in '{}:\0\1' for c in name) for name in names):
        raise ValueError('Invalid SOMA joint name.')
    parents = rig['parents']
    pose = np.load(pose_path, mmap_mode='r', allow_pickle=False)
    try:
        if pose.shape != (manifest(project)['frames'], JOINT_COUNT, 4, 4) or pose.dtype != np.float32:
            raise ValueError('Invalid SOMA animation dimensions.')
        frames = pose.astype(float)
    finally:
        pose._mmap.close()
    write_skeleton(path, fmt, names, parents, rig['rest'], rig['ends'], frames, FPS, row, project, progress,
                   label='SOMA', primary={'Hips': 'Spine1', 'Head': 'HeadEnd'}, ue5_target=ue5_target,
                   ue5_skin=ue5_skin, emit=emit)

    def verify():
        if selected_export(project, kind) != source:
            raise ValueError('The selected SOMA result changed during export. Retry.')
        inputs.verify()

    return verify
