"""Committed MoCapAnything V2 results on a user rig, readable without Torch.

The layout follows the GEM-X result (`gemx_result`) without its fixed SOMA
Native77 checks: any joint count up to MAX_JOINTS, one root at index 0 and
parents before children. Rest axes are the identity, so every world
transform rotates a joint from the rig's rest pose into the frame.
"""

import json
from pathlib import Path
import zipfile

from .result_artifacts import file_stat

RECEIPT = 'mca2-result.json'
ASSET = 'mca2-rig.npz'
POSE = 'mca2-world.npy'
PREDICTION = 'mca2-prediction.npy'
FILES = (ASSET, POSE, PREDICTION, 'input.mp4')
FPS = 30
MAX_JOINTS = 150
SKELETON = 'mca2-user-rig'
RIG_KEYS = ('names', 'parents', 'rest', 'ends')


def manifest(project):
    path = Path(project) / 'project.json'
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def is_project(project):
    try:
        return manifest(project).get('pipeline', {}).get('model') == 'mca2'
    except (OSError, ValueError, AttributeError):
        return False


def current(project, state=None):
    project = Path(project)
    try:
        state = manifest(project) if state is None else state
        receipt = project / RECEIPT
        if receipt.stat().st_size > 65536:
            return False
        record = json.loads(receipt.read_text(encoding='utf-8'))
        return (record['version'] == 1 and record['skeleton'] == SKELETON
                and record['frames'] == state['frames'] and 1 <= record['joints'] <= MAX_JOINTS
                and record['fps'] == state['fps'] == FPS and 4 <= state['frames'] <= 1800
                and state['pipeline']['model'] == 'mca2' and state['pipeline']['result'] in ('initial', 'corrected_initial')
                and set(record['outputs']) == set(FILES)
                and all(file_stat(project / name) == record['outputs'][name] for name in FILES))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate_rig(rig):
    import numpy as np
    names, parents, rest, ends = (rig[key] for key in RIG_KEYS)
    count = len(names)
    if (names.ndim != 1 or names.dtype.kind != 'U' or not 2 <= count <= MAX_JOINTS or len(set(names)) != count
            or any(not name or not name.isascii() or any(c.isspace() or c in '{}:\0\1' for c in name) for name in names)
            or parents.shape != (count,) or parents.dtype.kind not in 'iu' or parents[0] != -1
            or (parents[1:] < 0).any() or (parents[1:] >= np.arange(1, count)).any()
            or rest.shape != (count, 4, 4) or not np.isfinite(rest).all()
            or not np.allclose(rest[:, :3, :3], np.eye(3), atol=1e-6)
            or ends.shape != (count, 3) or not np.isfinite(ends).all()):
        raise ValueError('Invalid MCA2 rig.')
    return rig


def load_rig(project):
    import numpy as np
    path = Path(project) / ASSET
    limit = 4 * 1024**2
    if path.stat().st_size > limit:
        raise ValueError('MCA2 rig exceeds the metadata size limit.')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if sorted(e.filename for e in entries) != sorted(key + '.npy' for key in RIG_KEYS) or sum(e.file_size for e in entries) > limit:
            raise ValueError('Invalid MCA2 rig archive.')
    with np.load(path, allow_pickle=False) as data:
        rig = {key: data[key] for key in RIG_KEYS}
    return validate_rig(rig)


def save_rig(path, names, parents, rest_positions, ends):
    import numpy as np
    count = len(names)
    rest = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    rest[:, :3, 3] = rest_positions
    rig = dict(names=np.asarray(names, dtype=str), parents=np.asarray(parents, dtype=np.int32), rest=rest,
               ends=np.asarray(ends, dtype=np.float32))
    validate_rig(rig)
    with open(path, 'xb') as handle:
        np.savez(handle, **rig)


def preview_slots(rig):
    """The viewport frames and floors actors with 22 SMPL slots: root and four lowest leaf joints."""
    import numpy as np
    from .mca2_solve import leg_ends
    rest = rig['rest'][:, :3, 3]
    ends = leg_ends(rig['parents'], rest) or [int(np.argmin(rest[:, 1]))]
    ends = sorted(ends, key=lambda joint: rest[joint, 1])[:4]
    slots = [0] * 22
    for slot, joint in zip((7, 8, 10, 11), ends * 4):
        slots[slot] = joint
    return slots


def open_preview(result, cancelled):
    from .bone_overlay import geometry
    from .preview_data import FrameArray, LoadCancelled, motion_summary

    project = result.project
    if not current(project):
        return
    n = manifest(project)['frames']
    variants = [('initial', project / POSE)]
    from .mca2_correct import CORRECTED, KIND, selected
    if selected(project, ignore_options=True):
        variants.append((KIND, project / CORRECTED))
    rig = load_rig(project)
    count = len(rig['names'])
    slots = preview_slots(rig)
    for kind, path in variants:
        pose = result.arrays[kind + '_rig'] = FrameArray(path, max_blocks=2)
        if (pose.shape != (n, count, 4, 4) or pose.dtype.name != 'float32'
                or pose.path.stat().st_size != pose.offset + n * pose.stride):
            raise ValueError('Invalid MCA2 animation dimensions.')
        joints = pose[:, :, :3, 3][:, slots, :]
        result.arrays[kind + '_joints'] = joints
        result.summaries[kind + '_joints'] = motion_summary(joints)
        key = (str(path), *file_stat(path))
        bones = geometry(rig['rest'][:, :3, 3], rig['parents'], rig['ends'], key,
                         count=count, rest_axes=rig['rest'][:, :3, :3])
        result.target_assets[kind] = {'bones': bones, 'mesh_free': True}
    if cancelled() or not current(project):
        raise LoadCancelled()
