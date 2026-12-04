"""Optional MoCapAnything V2 overlay on the pinned Windows ExMR runtime.

Setup_MCA2.cmd extracts the pinned MCA2 source into `runtime_mca2/engine` and a
small hash-pinned package overlay into `runtime_mca2/site`. Workers run on the
ExMR Python and its CUDA PyTorch; the main application only reads result files.
"""

import hashlib
import json
import sys

from .paths import ROOT

LOCK = 'installer/mca2-runtime-lock.json'
PROFILE_VERSION = 1
NOTICE = 'Close RGB MoCap and run Setup_MCA2.cmd to prepare MoCapAnything V2.'


def lock_digest(root=ROOT):
    return hashlib.sha256((root / LOCK).read_bytes()).hexdigest()


def location(root=ROOT):
    folder = root / 'runtime_mca2'
    try:
        receipt = json.loads((folder / 'runtime.json').read_text(encoding='utf-8'))
        if (receipt != {'version': PROFILE_VERSION, 'lock': lock_digest(root)}
                or not (folder / 'engine/LICENSE').is_file()
                or not (folder / 'engine/inference/video2pose2rot.py').is_file()
                or not (folder / 'site').is_dir()):
            raise ValueError('MCA2 runtime is out of date')
    except (OSError, ValueError, TypeError) as error:
        raise RuntimeError(NOTICE) from error
    return folder


def configuration(root=ROOT):
    folder = location(root)
    python = root / 'runtime_exmr/python.exe'
    if not python.is_file():
        raise RuntimeError('The ExMR runtime is missing. Run install.cmd before Setup_MCA2.cmd.')
    return {'folder': folder, 'engine': folder / 'engine', 'site': folder / 'site', 'python': python,
            'identity': lock_digest(root)}


def command(stage, args):
    cfg = configuration()
    return [str(cfg['python']), '-I', '-X', 'utf8', '-B', '-u',
            str(ROOT / 'mca2_worker_boot.py'), stage, *map(str, args)]


def activate(cfg):
    """Put the overlay ahead of ExMR packages; the engine is added by the worker."""
    for path in (cfg['site'],):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return cfg
