"""Install the optional MoCapAnything V2 overlay over the existing ExMR Python."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocap.mca2_runtime import LOCK, PROFILE_VERSION, location, lock_digest
from tools.pinned_download import download
from tools.session_lock import app_lock
from tools.setup_mamma import extract_source


def verify(folder):
    """Import the inference and preprocessing modules MCA2 needs, on CUDA, without RMBG."""
    code = r'''
import sys, types
site, engine = sys.argv[1], sys.argv[2]
sys.path[:0] = [site, engine]
stub = types.ModuleType("preprocess.briarmbg")
class BriaRMBG:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise RuntimeError("RMBG is not used")
stub.BriaRMBG = BriaRMBG
sys.modules[stub.__name__] = stub
import torch
from pathlib import Path
import transformers, skimage
import inference.video2pose2rot as inference
import preprocess.extract_bvh_pose, preprocess.build_species_info, preprocess.build_scale_cache
assert Path(inference.__file__).is_relative_to(Path(engine))
assert Path(transformers.__file__).is_relative_to(Path(site))
if not torch.cuda.is_available():
    raise RuntimeError("MoCapAnything V2 requires CUDA.")
x = torch.randn((2, 8, 16), device="cuda", dtype=torch.float16)
assert torch.nn.functional.scaled_dot_product_attention(x, x, x).isfinite().all().item()
'''
    subprocess.run([sys.executable, '-I', '-X', 'utf8', '-B', '-c', code, str(folder / 'site'), str(folder / 'engine')],
                   check=True, timeout=300)


def install():
    from mocap.runtime_registry import activate
    activate(ROOT, 'exmr')
    try:
        existing = location()
    except RuntimeError:
        pass
    else:
        verify(existing)
        print('Verified MoCapAnything V2 runtime retained.')
        return
    lock = json.loads((ROOT / LOCK).read_text(encoding='utf-8'))
    (ROOT / '.setup').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.mca2-', dir=ROOT / '.setup') as name:
        stage = Path(name)
        overlay = stage / 'overlay'
        source = lock['source']
        print('Downloading MoCapAnything V2 source ' + source['commit'][:12], flush=True)
        archive = download(stage, 'mca2-' + source['commit'], source)
        extract_source(archive, source, overlay / 'engine')
        if not (overlay / 'engine/LICENSE').is_file():
            raise RuntimeError('Unexpected MoCapAnything V2 source layout.')
        requirements = stage / 'requirements.txt'
        requirements.write_text('\n'.join(f"{row['name']}=={row['version']} --hash=sha256:{row['sha256']}"
                                          for row in lock['packages']) + '\n', encoding='utf-8')
        env = dict(os.environ, PIP_CONFIG_FILE=os.devnull)
        subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                        '--no-deps', '--no-cache-dir', '--require-hashes', '--only-binary=:all:',
                        '--index-url', 'https://pypi.org/simple', '--target', str(overlay / 'site'),
                        '-r', str(requirements)], check=True, env=env, timeout=900)
        verify(overlay)
        (overlay / 'runtime.json').write_text(json.dumps(dict(version=PROFILE_VERSION, lock=lock_digest())),
                                              encoding='utf-8')
        destination = ROOT / 'runtime_mca2'
        backup = None
        if destination.exists():
            backup = ROOT / '.setup' / ('mca2-backup-' + uuid.uuid4().hex)
            destination.rename(backup)
        try:
            overlay.rename(destination)
        except OSError:
            if backup is not None:
                backup.rename(destination)
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
    print('MoCapAnything V2 runtime ready. Download its model files in Model Manager.')


if __name__ == '__main__':
    try:
        with app_lock(ROOT):
            install()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f'MoCapAnything V2 setup failed: {error}')
