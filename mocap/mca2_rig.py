"""Prepare a user's rigged FBX for MoCapAnything V2 once, then reuse it.

Runs in the MCA2 worker. The rig is normalised in Blender, then MCA2's own
custom-rig preprocessing (examples/custom_rig: stages 2-10) runs unchanged, except
that the reference image features are computed here from the transparent Blender
render, so RMBG-1.4 is never loaded. The cache lives under cache/mca2/rigs and is
keyed by the FBX bytes, the facing choice and the MCA2 source revision.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

import numpy as np

VERSION = 1
NAME = 'Rig'
MOTION = NAME + '#' + NAME + '-Rest'
FACINGS = ('auto', 'x+', 'x-', 'y+', 'y-', 'z+', 'z-')
FRONT_CUES = re.compile(r'head|skull|neck|jaw|nose|snout|muzzle|beak|eye|ear', re.I)


def facing_vector(facing):
    """A facing in the FBX's Blender axes (Z up) as MCA2 rig coordinates (Y up)."""
    axis = {'x': 0, 'y': 1, 'z': 2}[facing[0]]
    blender = np.zeros(3)
    blender[axis] = 1. if facing[1] == '+' else -1.
    x, y, z = blender
    return np.array([x, z, -y])


def read_bvh_rest(path):
    """Joint names, parents and rest offsets (in file units) from a BVH hierarchy."""
    names, parents, offsets, stack = [], [], [], []
    pending, end_site = None, False
    with open(path, encoding='utf-8', errors='strict') as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == 'MOTION':
                break
            if tokens[0] in ('ROOT', 'JOINT'):
                pending = len(names)
                names.append(tokens[1])
                parents.append(stack[-1] if stack else -1)
            elif tokens[0] == 'End':
                end_site = True
            elif tokens[0] == '{':
                stack.append(pending if not end_site else None)
            elif tokens[0] == '}':
                closed = stack.pop()
                if closed is None:
                    end_site = False
            elif tokens[0] == 'OFFSET' and not end_site:
                offsets.append([float(value) for value in tokens[1:4]])
    if not names or len(offsets) != len(names) or parents[0] != -1:
        raise ValueError('Invalid rig BVH: ' + str(path))
    parents = np.array(parents, dtype=np.int32)
    offsets = np.array(offsets, float)
    rest = np.zeros((len(names), 3))
    for joint, parent in enumerate(parents):
        rest[joint] = offsets[joint] + (rest[parent] if parent >= 0 else 0.)
    return names, parents, rest


def facing_check(names, parents, rest):
    """Head-like joints should sit in front (+Z) of the root after alignment."""
    del parents
    front = [j for j, name in enumerate(names) if FRONT_CUES.search(name)]
    length = float(np.ptp(rest[:, 2])) or 1.
    if not front:
        return 'unverified', 0.
    offset = float(rest[front, 2].mean() - rest[0, 2]) / length
    if abs(offset) < .1:
        return 'unverified', offset
    return ('front' if offset > 0 else 'reversed'), offset


def cache_key(fbx, facing, revision):
    digest = hashlib.sha256()
    with open(fbx, 'rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            digest.update(block)
    return hashlib.sha256(f'{VERSION}|{digest.hexdigest()}|{facing}|{revision}'.encode()).hexdigest()[:24]


def load(folder):
    info = json.loads((Path(folder) / 'rig.json').read_text(encoding='utf-8'))
    names, parents, rest = read_bvh_rest(Path(folder) / info['rest_bvh'])
    if names != info['names']:
        raise ValueError('Cached MCA2 rig changed. Delete it and run again.')
    return info, names, parents, rest


class Runner:
    def __init__(self, work, cfg, blender, emit, log):
        self.work, self.cfg, self.blender, self.emit, self.log = work, cfg, blender, emit, log
        import sys
        tools = Path(__file__).resolve().parents[1] / 'tools/bin'
        self.python = sys.executable
        # Absolute roots: MCA2 runs some helpers from its own folder.
        self.env = dict(os.environ, ZOO_ROOT=str(Path(work) / 'zoo'), BLENDER=str(blender), PYTHON=sys.executable, PYTHONNOUSERSITE='1',
                        PYTHONPATH=os.pathsep.join((str(cfg['site']), str(cfg['engine']))),
                        PATH=os.pathsep.join((str(tools), os.environ.get('PATH', ''))),
                        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', PYTHONIOENCODING='utf-8')

    def __call__(self, label, args, **env):
        self.emit('progress', current=0, total=0, message='Preparing rig: ' + label)
        with open(self.log, 'ab') as log:
            log.write(f'\n=== {label}\n'.encode())
            log.flush()
            child = subprocess.run([str(arg) for arg in args], cwd=self.work, env={**self.env, **env},
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if child.returncode:
            text = Path(self.log).read_bytes()[-2500:].decode('utf-8', 'replace')
            match = re.search(r'MCA2_RIG_ERROR (.*)', text)
            raise RuntimeError(match.group(1) if match else f'Rig preprocessing failed at {label}:\n{text}')

    def script(self, name):
        return [self.python, '-s', '-X', 'utf8', '-B', self.cfg['engine'] / 'preprocess' / name]


def reference_features(images, output, models):
    """DINOv2 features of the transparent reference render; never runs RMBG."""
    import torch
    from preprocess.image_process import prepare_image
    from transformers import AutoImageProcessor, Dinov2Model

    files = sorted(Path(images).glob('*.png'))
    if not files:
        raise RuntimeError('Blender did not render the rig reference image.')
    pictures = [prepare_image(str(file), bg_color=np.array([1., 1., 1.]), rmbg_net=no_rmbg) for file in files]
    processor = AutoImageProcessor.from_pretrained(str(models['dinov2']))
    encoder = Dinov2Model.from_pretrained(str(models['dinov2'])).to('cuda', torch.float16).eval()
    with torch.no_grad():
        pixels = processor(pictures, return_tensors='pt').pixel_values.to('cuda', dtype=torch.float16)
        embed = encoder(pixels).last_hidden_state.float().cpu().numpy()
    del encoder
    torch.cuda.empty_cache()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, image_embed=embed)


def no_rmbg(*args, **kwargs):
    raise RuntimeError('The reference render has no usable alpha. RMBG-1.4 is not used; check the rig mesh.')


def prepare(fbx, facing, cfg, models, blender, cache, emit):
    """Return the cached, preprocessed rig folder for this FBX and facing."""
    if facing not in FACINGS:
        raise ValueError('Unknown rig facing: ' + str(facing))
    fbx = Path(fbx).resolve(strict=True)
    if fbx.suffix.lower() != '.fbx' or fbx.stat().st_size > 512 * 1024**2:
        raise ValueError('Choose a rigged FBX file up to 512 MB.')
    revision = cfg.get('revision', '')
    folder = Path(cache) / cache_key(fbx, facing, revision)
    if (folder / 'rig.json').is_file():
        try:
            load(folder)
            emit('info', message='Using the cached MCA2 rig preprocessing.')
            return folder
        except (OSError, ValueError, KeyError):
            pass
    folder.parent.mkdir(parents=True, exist_ok=True)
    work = folder.with_name(folder.name + '.' + uuid.uuid4().hex[:8] + '.partial')
    work.mkdir()
    try:
        _prepare(work, fbx, facing, cfg, models, blender, emit)
        if folder.exists():
            shutil.rmtree(folder)
        work.rename(folder)
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
    return folder


def _prepare(work, fbx, facing, cfg, models, blender, emit):
    log = work / 'preprocess.log'
    run = Runner(work, cfg, blender, emit, log)
    source = work / 'fbx' / NAME
    source.mkdir(parents=True)
    run('normalise FBX in Blender', [blender, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
                                     '--python', Path(__file__).with_name('mca2_rig_blender.py'), '--', fbx, source, NAME])
    normalised = json.loads((source / 'rig.json').read_text(encoding='utf-8'))
    (source / 'rig.json').rename(work / 'normalised.json')
    run('clean leaf bones', [*run.script('fix_fbx_batch.py'), '--input_root', 'fbx', '--output_root', 'zoo/fixed_fbx',
                             '--blender', blender, '--workers', '1'])
    run('extract skeleton', [blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python',
                             cfg['engine'] / 'preprocess/extract_character_from_fbx.py'], DATA_ROOT=str(work / 'zoo/fixed_fbx'))

    def align(front):
        for name in ('characters_face_zplus', 'motions_face_zplus'):
            shutil.rmtree(work / 'zoo' / name, ignore_errors=True)
        args = [*run.script('align_character_face_zplus.py'), '--input_root', 'zoo/characters_fix_facezplus',
                '--output_root', 'zoo/characters_face_zplus', '--motion_root', 'zoo/motions',
                '--motion_output_root', 'zoo/motions_face_zplus']
        if front is not None:
            reference = work / 'facing' / NAME
            reference.mkdir(parents=True, exist_ok=True)
            np.save(reference / 'front.npy', np.asarray(front, float))
            args += ['--ref_dir', work / 'facing']
        run('align facing', args, ALIGN_REF_DIR='')
        aligned = work / 'zoo/characters_face_zplus' / NAME
        if not (aligned / 'front.npy').is_file():
            raise RuntimeError('MCA2 could not infer which way the rig faces. Choose the rig facing explicitly.')
        return aligned

    explicit = None if facing == 'auto' else facing_vector(facing)
    aligned = align(explicit)
    names, parents, rest = read_bvh_rest(aligned / f'{NAME}_ffs.bvh')
    verdict, offset = facing_check(names, parents, rest)
    corrected = False
    if facing == 'auto' and verdict == 'reversed':
        # MCA2 orients its symmetry plane by joint order and can pick the tail end.
        inferred = np.load(aligned / 'front.npy')
        emit('info', message='MCA2 inferred the rig facing backwards (head behind the root). Using the opposite facing.')
        aligned = align(-np.asarray(inferred, float))
        names, parents, rest = read_bvh_rest(aligned / f'{NAME}_ffs.bvh')
        verdict, offset = facing_check(names, parents, rest)
        corrected = True
    if verdict == 'reversed':
        emit('info', message='The head-like joints are behind the root after alignment. Check the rig facing option.')
    elif verdict == 'unverified':
        emit('info', message='Rig facing could not be checked from joint names. Set it explicitly if the motion is reversed.')
    run('rotate views', run.script('rotate_bvh_parallel.py'))
    run('extract poses', run.script('extract_bvh_pose.py'))
    run('joint names (T5)', [*run.script('build_species_info.py'), '--dataset_root', 'zoo', '--t5_model', models['t5']])
    run('scale', [*run.script('build_scale_cache.py'), '--bvh_pose_root', 'zoo/bvh_pose',
                  '--output', 'zoo/cache/__mesh2pose1002_species_scale_cache.pkl'])
    run('reference render (Blender)', [*run.script('render_bvh_videos_fast.py'), '--zoo-root', 'zoo',
                                       '--character-root', 'zoo/characters_face_zplus', '--blender', blender,
                                       '--scene', cfg['engine'] / 'preprocess/blank.blend', '--views', 'y0',
                                       '--max-frames', '2', '--workers', '1', '--exact-motion-filter', MOTION])
    emit('progress', current=0, total=0, message='Preparing rig: reference features')
    reference_features(work / 'zoo/video_fast_work/jobs' / MOTION / 'y0/images',
                       work / 'zoo/npz_train_image_only' / MOTION / 'y0.npz', models)
    # MCA2 stores species metadata as a pickled dict; this file was written by the step above.
    info = np.load(work / 'zoo/species_info_dict.npy', allow_pickle=True).item()[NAME]
    if list(info['joints_name']) != names:
        raise RuntimeError('MCA2 joint order differs from the rig hierarchy.')
    for required in ('zoo/bvh_pose/' + MOTION + '/y0.npz', 'zoo/bvh/' + MOTION + '/y0.bvh',
                     'zoo/cache/__mesh2pose1002_species_scale_cache.pkl'):
        if not (work / required).is_file():
            raise RuntimeError('Rig preprocessing did not produce ' + required)
    shutil.rmtree(work / 'zoo/video_fast_work', ignore_errors=True)
    record = dict(version=VERSION, fbx=fbx.name, facing=facing, facing_check=verdict, facing_offset=round(offset, 3),
                  facing_corrected=corrected, front=np.load(aligned / 'front.npy').tolist(),
                  rest_bvh=f'zoo/characters_face_zplus/{NAME}/{NAME}_ffs.bvh', ref_seq=MOTION + '/y0',
                  names=names, renamed={k: v for k, v in normalised['names'].items() if k != v},
                  revision=cfg.get('revision', ''))
    (work / 'rig.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
