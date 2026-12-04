"""Pinned public MoCapAnything V2 weights and the DINOv2 / T5 files it loads."""

import json

from .paths import ROOT

_manifest = json.loads((ROOT / 'installer/mca2-models.json').read_text(encoding='utf-8'))
ASSETS = _manifest['models']
KEYS = tuple(row['key'] for row in ASSETS)
INSTRUCTIONS = {}


def download_model(key, progress):
    from .models import BY_KEY, import_model_file, ready
    from .paths import HOME
    from tools.pinned_download import download

    model = BY_KEY[key]
    if ready(model):
        return model.path
    pin = dict(url=model.download_url, bytes=model.minimum_bytes, sha256=model.expected_sha256)
    if progress:
        progress('progress', current=0, total=0, message='Downloading ' + model.name)
    file = download(HOME / 'cache/mca2-downloads', key, pin)
    installed = import_model_file(key, file)
    file.unlink(missing_ok=True)
    return installed


def folders():
    """Local directories that transformers loads without network access."""
    from .models import BY_KEY
    return {name: BY_KEY[key].path.parent for name, key in (('weights', 'mca2_weights'),
                                                            ('dinov2', 'mca2_dinov2'), ('t5', 'mca2_t5'))}
