"""Export the selected MoCapAnything V2 motion on the user's rig as BVH or FBX."""

from pathlib import Path

import numpy as np

from .blend_support import Inputs
from .mca2_correct import CORRECTED, KIND, RECORD, selected
from .mca2_result import ASSET, FPS, POSE, RECEIPT, load_rig, manifest
from .motion_tools import selected_export
from .skeleton_export import write_skeleton


def motion_file(project, kind):
    if kind == 'initial':
        return project / POSE
    if kind != KIND or selected(project) is None:
        raise ValueError('Apply Correction before exporting the corrected MCA2 motion.')
    return project / CORRECTED


def write(path, row, source, destinations, fmt, progress, *, ue5_target=None, ue5_skin=None, emit=None):
    project = Path(row['project']).resolve()
    source = source.resolve()
    kind = row['kind']
    if ue5_target is not None or row.get('fbx_profile', 'generic') != 'generic':
        raise ValueError('MCA2 rigs export with the Generic profile only.')
    if row.get('scene') is not None or row.get('symmetric_rest') or row.get('bvh_profile', 'generic') != 'generic':
        raise ValueError('MCA2 export requires the rig\'s own rest pose and the Generic / Blender profile.')
    inputs = Inputs()
    for name in ('project.json', RECEIPT, ASSET, *((RECORD,) if kind == KIND else ())):
        inputs.track(project / name)
    inputs.track(source)
    if selected_export(project, kind) != source:
        raise ValueError('The selected MCA2 result changed. Export again.')
    pose_path = inputs.track(motion_file(project, kind))
    if destinations.intersection(inputs.files):
        raise ValueError('An export destination overlaps a committed source file.')
    rig = load_rig(project)
    names = rig['names'].tolist()
    count = len(names)
    pose = np.load(pose_path, mmap_mode='r', allow_pickle=False)
    try:
        if pose.shape != (manifest(project)['frames'], count, 4, 4) or pose.dtype != np.float32:
            raise ValueError('Invalid MCA2 animation dimensions.')
        frames = pose.astype(float)
    finally:
        pose._mmap.close()
    # The user's rig keeps its own rest pose; the T/A-pose bind option applies to humanoid rigs.
    write_skeleton(path, fmt, names, rig['parents'], rig['rest'], rig['ends'], frames, FPS,
                   {**row, 'fbx_rest_pose': None}, project, progress, label='MCA2', root_name=None)

    def verify():
        if selected_export(project, kind) != source:
            raise ValueError('The selected MCA2 result changed during export. Retry.')
        inputs.verify()

    return verify
