"""Lightweight MoCapAnything V2 settings; safe to import in the editor process."""

from pathlib import Path

FACINGS = {'auto': 'Automatic (checked)', 'y-': 'Blender front (-Y)', 'y+': '+Y', 'x+': '+X', 'x-': '-X',
           'z+': '+Z', 'z-': '-Z'}
DEFAULTS = {'rig': '', 'facing': 'auto', 'prompt': 'animal', 'mask_video': ''}
RIG_HELP = ('A rigged FBX with a skinned mesh: the skeleton that MoCapAnything V2 predicts and that export writes. '
            'Bring your own rig; animal rigs work best. The first run on a rig takes a few minutes for its one-time '
            'Blender preprocessing.')
FACING_HELP = ('Which way the character faces in the FBX, in Blender axes (Z up). Automatic uses MoCapAnything '
               'V2\'s estimate and reverses it when head-like joint names end up behind the root.')
PROMPT_HELP = ('SAM 3.1 text prompt that selects the subject on the first frame, for example "dog" or "horse". '
               'Requires Setup_SAM31.cmd and the SAM 3.1 model.')


def options(value=None):
    if value is None:
        return dict(DEFAULTS)
    if not isinstance(value, dict):
        raise ValueError('Invalid MCA2 settings')
    result = dict(DEFAULTS)
    for key in DEFAULTS:
        item = value.get(key, DEFAULTS[key])
        if not isinstance(item, str) or len(item) > 4096:
            raise ValueError('Invalid MCA2 settings')
        result[key] = item.strip()
    if result['facing'] not in FACINGS:
        raise ValueError('Invalid MCA2 rig facing')
    if not result['prompt'] or len(result['prompt']) > 256:
        raise ValueError('Enter a SAM 3.1 prompt of up to 256 characters.')
    return result


def require_rig(values):
    rig = values.get('rig', '')
    if not rig:
        raise ValueError('Choose the rigged FBX for MoCapAnything V2.')
    path = Path(rig)
    if path.suffix.lower() != '.fbx' or not path.is_file():
        raise ValueError('The MoCapAnything V2 rig must be an existing .fbx file: ' + rig)
    if values.get('mask_video') and not Path(values['mask_video']).is_file():
        raise ValueError('The mask video does not exist: ' + values['mask_video'])
    return path.resolve()
