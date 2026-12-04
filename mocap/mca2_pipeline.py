"""MoCapAnything V2 reconstruction on a user rig. Runs in the optional MCA2 worker.

Steps: a 30 fps working video, subject masks (SAM 3.1 or a mask video), one-time
rig preprocessing (mca2_rig), MCA2 position inference, then rotations solved on
the user's rig (mca2_solve). MCA2's own rotation branch is not used: on custom
rigs it does not follow its position output.
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
import uuid

import numpy as np

from .mca2_result import ASSET, FILES, FPS, POSE, PREDICTION, RECEIPT, SKELETON, save_rig
from .result_artifacts import file_stat
from .storage import atomic_json

WINDOW = 301  # MCA2 caps one inference sequence at 301 frames.
OVERLAP = 60


def emit(kind, **values):
    print('@@MOCAP@@' + json.dumps(dict(type=kind, **values)), flush=True)


def no_rmbg(*args, **kwargs):
    raise RuntimeError('A frame has no usable subject mask. RMBG-1.4 is not used.')


def block_rmbg():
    """MCA2 imports its RMBG-1.4 wrapper at module level. Never load that code."""
    stub = types.ModuleType('preprocess.briarmbg')

    class BriaRMBG:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError('RMBG-1.4 is not used by RGB MoCap.')

    stub.BriaRMBG = BriaRMBG
    sys.modules[stub.__name__] = stub


def windows(count, size=WINDOW, overlap=OVERLAP):
    if count <= size:
        return [(0, count)]
    step = size - overlap
    starts = list(range(0, count - size, step)) + [count - size]
    return [(start, start + size) for start in starts]


def blend_windows(parts, count, overlap=OVERLAP):
    """Cross-fade root-relative window predictions over their overlaps."""
    total = None
    weight = np.zeros(count)
    for (start, stop), values in parts:
        if total is None:
            total = np.zeros((count, *values.shape[1:]))
        ramp = np.ones(stop - start)
        steps = np.arange(1, stop - start + 1) / (overlap + 1)
        if start > 0:
            ramp = np.minimum(ramp, steps)
        if stop < count:
            ramp = np.minimum(ramp, steps[::-1])
        total[start:stop] += ramp[:, None, None] * (values - values[:, :1])
        weight[start:stop] += ramp
    return total / weight[:, None, None]


def write_frames(clip, masks, folder):
    """RGBA frames cropped around the subject; missing masks reuse the nearest found one."""
    import cv2
    packed, found, width, height = masks
    if not found.any():
        raise ValueError('The subject mask is empty on every frame. Check the SAM 3.1 prompt or mask video.')
    present = np.flatnonzero(found)
    capture = cv2.VideoCapture(str(clip))
    folder.mkdir(parents=True)
    count = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok or count >= len(found):
                break
            source = count if found[count] else int(present[np.argmin(abs(present - count))])
            from .mca2_masks import unpack
            mask = unpack(packed, source, width, height)
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(mask)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            # A margin keeps both alpha extremes above MCA2's 1 % validity threshold.
            mx, my = (x1 - x0) // 2 + 8, (y1 - y0) // 2 + 8
            x0, x1 = max(0, x0 - mx), min(image.shape[1], x1 + mx)
            y0, y1 = max(0, y0 - my), min(image.shape[0], y1 + my)
            rgba = np.dstack((image, mask * 255))[y0:y1, x0:x1]
            cv2.imwrite(str(folder / f'{count:05d}.png'), rgba)
            count += 1
    finally:
        capture.release()
    if count != len(found):
        raise ValueError(f'Working video has {count} frames; masks have {len(found)}.')
    return count


def use_engine(cfg):
    block_rmbg()
    engine = str(cfg['engine'])
    if engine not in sys.path:
        sys.path.insert(1, engine)


def infer(frames_dir, rig_folder, rig_info, joint_count, cfg, models):
    import torch
    use_engine(cfg)
    import inference.video2pose2rot as mca2
    from utils.config_utils import instantiate_from_config, load_yaml_config

    config = load_yaml_config(str(cfg['engine'] / 'examples/custom_rig/inference.yaml'))
    zoo = Path(rig_folder) / 'zoo'
    config['data'].update(base_dir=str(zoo), character_dir=str(zoo / 'characters_face_zplus'), memory_pkl_path='',
                          scale_dict_path=str(zoo / 'cache/__mesh2pose1002_species_scale_cache.pkl'),
                          bvh_roots=[str(zoo / 'bvh')], image_roots=[str(Path(frames_dir).parent)],
                          wild_flag=True, wild_mode=True)
    config['data']['retarget'].update(ref_seq=rig_info['ref_seq'], ref_idx=0)
    model = instantiate_from_config(config['model']).float().to('cuda').eval()
    checkpoint = torch.load(models['weights'] / 'video2pos2rot_epoch60.pt', map_location='cuda', weights_only=True)
    state = checkpoint.get('model', checkpoint)
    model.load_state_dict({(key[7:] if key.startswith('module.') else key): value for key, value in state.items()})
    del checkpoint, state
    pipe = mca2.DinoPipe('cuda', torch.float16, model_id=str(models['dinov2']))
    emit('progress', current=0, total=0, message='Encoding frames with DINOv2')
    features = mca2.extract_and_compare_image_features_with_rmbg(image_folder=str(frames_dir), pipe=pipe, rmbg_net=no_rmbg)
    del pipe
    torch.cuda.empty_cache()
    count = len(features)
    parts = []
    spans = windows(count)
    for index, (start, stop) in enumerate(spans):
        emit('progress', current=index, total=len(spans), message='Predicting rig joints with MoCapAnything V2')
        window = copy.deepcopy(config)
        batch = mca2.build_inference_batch(cfg=window, image_embed_np=features[start:stop])
        with torch.no_grad():
            output = model(batch, attention_kwargs=window['model']['attention_kwargs'])
        values = output['pred_position'].squeeze(0).float().cpu().numpy()[:, :joint_count]
        if values.shape[0] != stop - start:
            raise RuntimeError('MoCapAnything V2 returned an unexpected sequence length.')
        parts.append(((start, stop), values.astype(np.float64)))
    return blend_windows(parts, count)


def run_masks(clip, output, frames, width, height, prompt):
    from .paths import ROOT
    command = [sys.executable, '-I', '-X', 'utf8', '-B', '-u', str(ROOT / 'mca2_worker_boot.py'), 'mca2_masks',
               '--video', str(clip), '--output', str(output), '--frames', str(frames),
               '--width', str(width), '--height', str(height), '--prompt', prompt]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    failure = None
    for raw in child.stdout:
        line = raw.decode('utf-8', 'replace').rstrip()
        if line.startswith('@@MOCAP@@'):
            event = json.loads(line[len('@@MOCAP@@'):])
            if event.get('type') == 'progress':
                emit('progress', current=event.get('current', 0), total=event.get('total', 0), message=event.get('message', ''))
            elif event.get('type') == 'failed':
                failure = event.get('message')
        else:
            print(line, flush=True)
    if child.wait() or failure or not output.is_file():
        raise RuntimeError('SAM 3.1 masks failed: ' + (failure or f'exit code {child.returncode}'))


def reconstruct(request, cfg):
    from .compute_policy import configure_worker_cpu, gpu_memory_fraction
    from .mca2_masks import from_video, read
    from .mca2_models import folders
    from .mca2_options import options as mca2_options, require_rig
    from .mca2_rig import load as load_rig_cache, prepare
    from .mca2_solve import fit, tip_offsets, world_matrices
    from .models import missing
    from .paths import HOME
    from .project_workspace import create, media_path, read as read_workspace, set_active
    from .retarget.runtime import blender
    from .video import executable, probe

    threads = configure_worker_cpu('mca2_reconstruct')
    started = time.monotonic()
    if request.stat().st_size > 65536:
        raise ValueError('MCA2 request is too large.')
    job = json.loads(request.read_text(encoding='utf-8'))
    options = mca2_options(job.get('mca2_options'))
    rig_fbx = require_rig(options)
    root = Path(job['root']).resolve()
    video = Path(job['video']).resolve(strict=True)
    start, end = float(job['start']), float(job['end'])
    source = probe(video, include_seek_offset=True)
    seek_offset = source.pop('seek_offset')
    offset = 0.
    if (root / 'project.json').is_file():
        workspace = read_workspace(root)
        if workspace.get('media') and media_path(root, workspace).resolve() == video:
            offset = float(workspace.get('time_offset', 0.))
    from .rife_video import RECIPE, recipe, convert
    local_start = start - offset
    interpolation = recipe(job.get('interpolation') == RECIPE, source['fps'])
    stream_end = offset + source['duration']
    if math.isfinite(end) and stream_end < end <= stream_end + .5:
        end = stream_end
    length = round((end - start) * FPS)
    if (job.get('version') != 1 or not math.isfinite(start) or not math.isfinite(end)
            or not math.isfinite(offset) or not 0 <= local_start < end - offset <= source['duration'] + .002
            or not 4 <= length <= 1800 or end - start > 60.001):
        raise ValueError('Select 4–1,800 frames at 30 fps, up to 60 seconds, within the video.')
    if missing('mca2_assets'):
        raise ValueError('Prepare the required MoCapAnything V2 files in Model Manager.')
    models = folders()
    parent = root / 'mca2/results'
    if not parent.resolve().is_relative_to(root):
        raise ValueError('MCA2 project directory leaves its workspace.')
    create(root, video, source, 'mca2')
    if shutil.disk_usage(root).free < 1024**3:
        raise OSError('Free at least 1 GB for the MCA2 working frames.')
    project = parent / uuid.uuid4().hex
    project.mkdir(parents=True, exist_ok=False)
    finished = False
    timings = {}
    try:
        clip = project / 'input.mp4'
        emit('progress', current=0, total=0, message='Preparing 30 fps MCA2 working video')
        seek = local_start + seek_offset
        filters = f'trim=end={end-start:.9f},fps=30:start_time=0,pad=ceil(iw/2)*2:ceil(ih/2)*2'

        def working(source_video, target):
            command = [executable('ffmpeg'), '-v', 'error', '-nostdin', '-ss', f'{seek:.9f}', '-i', str(source_video),
                       '-map', '0:v:0', '-vf', filters, '-frames:v', str(length), '-c:v', 'libx264', '-crf', '18',
                       '-pix_fmt', 'yuv420p', '-threads', '2', '-an', '-movflags', '+faststart', str(target)]
            child = subprocess.run(command, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if child.returncode:
                raise ValueError('Cannot prepare working video: ' + child.stderr[-1000:].decode('utf-8', 'replace'))

        if interpolation:
            if options['mask_video']:
                raise ValueError('A mask video cannot be combined with frame interpolation.')
            convert(video, clip, local_start, length, layout='pad', emit=emit)
        else:
            working(video, clip)
        media = probe(clip)
        frames = media['frames']
        if abs(media['fps'] - FPS) > .001 or not max(4, length - 1) <= frames <= length:
            raise ValueError(f'Could not prepare the 30 fps trim: expected {length} frames, got {frames}.')
        length = frames
        mask_path = project / 'mca2-masks.npz'
        tick = time.monotonic()
        if options['mask_video']:
            emit('progress', current=0, total=0, message='Reading the mask video')
            trimmed = project / 'mask-input.mp4'
            working(Path(options['mask_video']).resolve(strict=True), trimmed)
            packed, found, (width, height) = from_video(trimmed, length, media['width'], media['height'])
            trimmed.unlink()
            from .mca2_masks import save
            save(mask_path, packed, found, width, height, '')
        else:
            run_masks(clip, mask_path, length, media['width'], media['height'], options['prompt'])
        masks = read(mask_path, length)
        timings['masks_s'] = round(time.monotonic() - tick, 2)
        revision = json.loads((Path(__file__).resolve().parents[1] / 'installer/mca2-runtime-lock.json')
                              .read_text(encoding='utf-8'))['source']['commit']
        tick = time.monotonic()
        use_engine(cfg)
        rig_folder = prepare(rig_fbx, options['facing'], {**cfg, 'revision': revision}, models, blender(),
                             HOME / 'cache/mca2/rigs', emit)
        timings['rig_s'] = round(time.monotonic() - tick, 2)
        rig_info, names, parents, rest = load_rig_cache(rig_folder)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('MoCapAnything V2 requires CUDA.')
        torch.set_num_threads(threads)
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction(free, total))
        torch.cuda.reset_peak_memory_stats()
        frames_dir = project / 'frames' / 'clip'
        tick = time.monotonic()
        write_frames(clip, masks, frames_dir)
        try:
            predicted = infer(frames_dir, rig_folder, rig_info, len(names), cfg, models)
        finally:
            shutil.rmtree(frames_dir.parent, ignore_errors=True)
        timings['inference_s'] = round(time.monotonic() - tick, 2)
        if predicted.shape != (length, len(names), 3) or not np.isfinite(predicted).all():
            raise ValueError('MoCapAnything V2 produced invalid joints.')
        emit('progress', current=0, total=0, message='Solving rotations on the rig')
        rotations, positions, report = fit(predicted, rest, parents)
        ends = tip_offsets(parents, rest)
        save_rig(project / ASSET, names, parents, rest, ends)
        np.save(project / POSE, world_matrices(rotations, positions))
        np.save(project / PREDICTION, (predicted * report['scale']).astype(np.float32))
        state = dict(version=1, source=source, start=start, end=end, fps=FPS, frames=length,
                     width=media['width'], height=media['height'], camera='static', stages={},
                     timeline=dict(start=start, step=1/FPS, frames=length),
                     pipeline=dict(model='mca2', result='initial'), mca2_options=options, workspace_root='../../..')
        if interpolation:
            state['interpolation'] = interpolation
        atomic_json(project / 'project.json', state)
        atomic_json(project / RECEIPT, dict(
            version=1, frames=length, fps=FPS, joints=len(names), skeleton=SKELETON, units='metres',
            axes='y-up-rig-front-plus-z', transforms='joint-to-world', rest_axes='identity',
            root='fixed-horizontally', floor='5th-percentile-of-leg-ends', revision=revision,
            runtime=cfg['identity'], rig=dict(fbx=rig_fbx.name, cache=rig_folder.name, facing=options['facing'],
                                               facing_check=rig_info['facing_check'],
                                               facing_corrected=rig_info['facing_corrected'],
                                               renamed=rig_info['renamed']),
            masks='video' if options['mask_video'] else 'sam31', solve=report, timings=timings,
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            outputs={name: file_stat(project / name) for name in FILES}))
        set_active(root, 'mca2', project, settings={'mca2_options': options})
        finished = True
        result = 'initial'
        if job.get('correct'):
            from .mca2_correct import KIND, options as correction_options, run as correct
            state['mca2_correction'] = correction_options(job.get('mca2_correction'))
            atomic_json(project / 'project.json', state)
            try:
                correct(project, emit)
                result = KIND
            except (OSError, ValueError, RuntimeError) as error:
                emit('info', message=f'MCA2 Motion Correction failed. Original motion was kept. {error}')
        emit('mca2_ready', project=str(project), root=str(root), result=result)
        emit('complete', stage='mca2_reconstruct', elapsed=time.monotonic() - started, output=str(project),
             peak_allocated_bytes=torch.cuda.max_memory_allocated())
    finally:
        if not finished and project.is_dir() and project.resolve().parent == parent.resolve():
            shutil.rmtree(project)


def main(argv, cfg):
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('mca2_reconstruct',))
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        reconstruct(args.request, cfg)
    except (OSError, ValueError, RuntimeError) as error:
        emit('failed', stage=args.stage, message=str(error))
        raise
    finally:
        args.request.unlink(missing_ok=True)
    return 0
