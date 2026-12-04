"""Subject masks for MoCapAnything V2 from the optional SAM 3.1 runtime.

Runs in its own ExMR process with the SAM 3.1 overlay (Setup_SAM31.cmd). A text
prompt picks the subject on one frame; SAM 3.1 tracks it through the clip. MCA2
then reads these masks as image alpha, so RMBG-1.4 is never used.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

LONGEST = 1024


def emit(kind, **values):
    print('@@MOCAP@@' + json.dumps(dict(type=kind, **values)), flush=True)


def mask_size(width, height):
    factor = min(1., LONGEST / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def save(path, packed, found, width, height, prompt):
    with open(path, 'xb') as handle:
        np.savez_compressed(handle, packed=packed, found=found, shape=np.array([height, width]),
                            prompt=np.array(prompt))


def read(path, frames):
    with np.load(path, allow_pickle=False) as data:
        height, width = map(int, data['shape'])
        packed, found = data['packed'], data['found']
    if (packed.shape != (frames, (height * width + 7) // 8) or found.shape != (frames,)
            or not 0 < height <= LONGEST or not 0 < width <= LONGEST):
        raise ValueError('Invalid MCA2 mask file.')
    return packed, found.astype(bool), width, height


def unpack(packed, frame, width, height):
    return np.unpackbits(packed[frame], count=width * height).reshape(height, width)


def from_video(path, frames, width, height):
    """A user mask video: white subject on black, one frame per working frame."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    small = mask_size(width, height)
    packed = np.zeros((frames, (small[0] * small[1] + 7) // 8), np.uint8)
    found = np.zeros(frames, bool)
    try:
        for frame in range(frames):
            ok, image = capture.read()
            if not ok:
                break
            gray = image if image.ndim == 2 else image.mean(axis=2)
            mask = cv2.resize((gray > 127).astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
            packed[frame] = np.packbits(mask.reshape(-1))
            found[frame] = mask.sum() >= 64
    finally:
        capture.release()
    return packed, found, small


def track(video, frames, width, height, prompt, seed):
    import torch
    from .models import BY_KEY, ready
    from .sam31_engine import offload_tracking, predictor
    from .sam31_runtime import activate, location

    model = BY_KEY['sam31_people']
    if not ready(model):
        raise ValueError('Download the optional SAM 3.1 checkpoint in Model Manager to make MCA2 masks.')
    overlay = location()
    activate(overlay)
    emit('progress', current=0, total=0, message='Loading SAM 3.1 for subject masks')
    engine = predictor(model.path, overlay)
    if frames < 12 or (seed and min(seed, frames - seed) < 12):
        engine.model.batched_grounding_batch_size = 1
    small = mask_size(width, height)
    packed = np.zeros((frames, (small[0] * small[1] + 7) // 8), np.uint8)
    found = np.zeros(frames, bool)
    done = set()
    import cv2
    with torch.inference_mode(), offload_tracking(engine):
        session = engine.handle_request(dict(type='start_session', resource_path=str(video),
                                             offload_video_to_cpu=True))['session_id']
        try:
            response = engine.handle_request(dict(type='add_prompt', session_id=session, frame_index=seed, text=prompt))
            outputs = response['outputs']
            candidates = [(float(np.asarray(mask).sum()), int(ident))
                          for ident, mask in zip(outputs['out_obj_ids'], outputs['out_binary_masks'])]
            if not candidates or max(candidates)[0] <= 0:
                raise ValueError(f'SAM 3.1 found no "{prompt}" on the prompt frame. Try another prompt or frame.')
            chosen = max(candidates)[1]

            def receive(frame, outputs):
                if frame in done:
                    return
                done.add(frame)
                for ident, mask in zip(outputs['out_obj_ids'], outputs['out_binary_masks']):
                    if int(ident) == chosen:
                        image = np.asarray(mask, dtype=np.uint8).reshape(mask.shape[-2:])
                        image = cv2.resize(image, small, interpolation=cv2.INTER_NEAREST)
                        packed[frame] = np.packbits(image.reshape(-1))
                        found[frame] = image.sum() >= 64
                        break
                if len(done) % 15 == 0 or len(done) == frames:
                    emit('progress', current=len(done), total=frames, message='Tracking the subject with SAM 3.1')

            receive(seed, outputs)
            directions = ('forward',) if seed == 0 else ('backward',) if seed == frames - 1 else ('forward', 'backward')
            for direction in directions:
                span = frames - seed if direction == 'forward' else frames
                for record in engine.handle_stream_request(dict(
                        type='propagate_in_video', session_id=session, start_frame_index=seed,
                        max_frame_num_to_track=span, propagation_direction=direction,
                        evict_cached_frame_outputs=True)):
                    receive(record['frame_index'], record['outputs'])
        finally:
            engine.handle_request(dict(type='close_session', session_id=session))
    if len(done) != frames:
        raise RuntimeError('SAM 3.1 did not process every frame.')
    return packed, found, small


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--prompt', default='animal')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        prompt = args.prompt.strip() or 'animal'
        if (len(prompt) > 256 or not 4 <= args.frames <= 1800 or not 0 <= args.seed < args.frames
                or not all(map(math.isfinite, (args.width, args.height)))):
            raise ValueError('Invalid MCA2 mask request.')
        packed, found, (width, height) = track(args.video, args.frames, args.width, args.height, prompt, args.seed)
        save(args.output, packed, found, width, height, prompt)
        emit('complete', stage='mca2_masks', output=str(args.output), elapsed=time.monotonic() - started)
        return 0
    except Exception as error:
        import traceback
        traceback.print_exc()
        emit('failed', stage='mca2_masks', message=str(error))
        return 1
