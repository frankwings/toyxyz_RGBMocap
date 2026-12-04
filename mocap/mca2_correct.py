"""Optional Motion Correction for MCA2 custom-rig results (base CPU runtime).

Writes a separate corrected motion next to the original (`mca2-corrected-world.npy`)
with its contacts and a record that ties it to the original result and options.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .mca2_result import ASSET, FPS, POSE, RECEIPT, current, load_rig, manifest
from .result_artifacts import file_stat
from .storage import atomic_json

KIND = 'corrected_initial'
RECORD = 'mca2-correction.json'
CORRECTED = 'mca2-corrected-world.npy'
CONTACTS = 'mca2-contacts.npz'
VERSION = 1
DEFAULTS = {'contacts': ''}


def options(value=None):
    if value is None:
        return dict(DEFAULTS)
    if not isinstance(value, dict) or not isinstance(value.get('contacts', ''), str) or len(value.get('contacts', '')) > 4096:
        raise ValueError('Invalid MCA2 correction settings')
    return {'contacts': value.get('contacts', '').strip()}


def project_options(state):
    try:
        return options(state.get('mca2_correction'))
    except ValueError:
        return options()


def selected(project, ignore_contacts=False, ignore_options=False):
    """(project, record) when the corrected motion matches the current original result."""
    del ignore_contacts
    project = Path(project)
    try:
        state = manifest(project)
        if not current(project, state):
            return None
        path = project / RECORD
        if path.stat().st_size > 1024**2:
            return None
        record = json.loads(path.read_text(encoding='utf-8'))
        if (record.get('version') != VERSION or record['source'] != file_stat(project / POSE)
                or record['rig'] != file_stat(project / ASSET)
                or record['outputs'] != {name: file_stat(project / name) for name in (CORRECTED, CONTACTS)}):
            return None
        if not ignore_options and record['options'] != project_options(state):
            return None
        return project, record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run(project, emit):
    from .custom_rig_correction import correct
    project = Path(project)
    state = manifest(project)
    if not current(project, state):
        raise ValueError('Reconstruct the MCA2 motion before Motion Correction.')
    values = project_options(state)
    stamps = {name: file_stat(project / name) for name in (POSE, ASSET, RECEIPT)}
    rig = load_rig(project)
    names = rig['names'].tolist()
    world = np.load(project / POSE, allow_pickle=False).astype(float)
    emit('progress', current=0, total=0, message='Correcting custom-rig contacts')
    rotations, positions, contacts, report = correct(world[..., :3, :3], world[..., :3, 3], names, rig['parents'],
                                                     rig['rest'][:, :3, 3].astype(float), FPS, values)
    from .mca2_solve import world_matrices
    for name in (CORRECTED, CONTACTS, RECORD):
        (project / name).unlink(missing_ok=True)
    np.save(project / CORRECTED, world_matrices(rotations, positions))
    with open(project / CONTACTS, 'xb') as handle:
        np.savez(handle, **contacts)
    if {name: file_stat(project / name) for name in stamps} != stamps:
        raise ValueError('The MCA2 result changed during correction. Apply Correction again.')
    atomic_json(project / RECORD, dict(version=VERSION, kind=KIND, options=values, report=report,
                                       source=stamps[POSE], rig=stamps[ASSET],
                                       outputs={name: file_stat(project / name) for name in (CORRECTED, CONTACTS)}))
    state['pipeline']['result'] = KIND
    state['mca2_correction'] = values
    atomic_json(project / 'project.json', state)
    emit('info', message=f"Contacts: {', '.join(report['contacts'])}. Root travel {report['root_travel_m']:.2f} m.")
    return project / RECORD


def main(argv, emit):
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--result', choices=(KIND,), default=KIND)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        output = run(args.project, emit)
    except (OSError, ValueError, RuntimeError) as error:
        emit('failed', stage='mca2_correct', message=str(error))
        return 1
    emit('mca2_corrected', project=str(args.project))
    emit('complete', stage='mca2_correct', output=str(output), elapsed=time.monotonic() - started)
    return 0
