"""Shared paths/helpers for the character + animation pipeline (tools/chars)."""
import os, subprocess, zipfile, json

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, 'work')
DOWNLOADS = os.path.join(HERE, 'downloads')
PREVIEWS = os.path.join(HERE, 'previews')
OUT = os.path.abspath(os.path.join(HERE, '..', '..', 'public', 'assets', 'chars'))

MPFB_URL = ('https://extensions.blender.org/download/'
            'sha256:c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad/add-on-mpfb-v2.0.18.zip')
PACK_BASE = 'https://files.makehumancommunity.org/asset_packs/'
# pack directory -> zip name (CC0 unless the name says cc-by)
PACKS = {
    'makehuman_system_assets': 'makehuman_system_assets_cc0.zip',
    'skins02': 'skins02_cc0.zip',
    'shirts01': 'shirts01_cc0.zip',
    'pants01': 'pants01_cc0.zip',
    'shoes01': 'shoes01_cc0.zip',
    'hair01': 'hair01_cc0.zip',
    'hats01': 'hats01_cc0.zip',
    'bodyparts05': 'bodyparts05_cc0.zip',
    'eyebrows01': 'eyebrows01_cc0.zip',
    'pants03': 'pants03_ccby.zip',
    'shoes02': 'shoes02_ccby.zip',
    'shirts03': 'shirts03_ccby.zip',
    'hats03': 'hats03_cc-by.zip',
    'hair03': 'hair03_ccby.zip',
    'pants02': 'pants02_ccby.zip',
}

BONES_CORE = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head',
              'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand',
              'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
              'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase',
              'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase']
FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
BONES_FINGERS = ['%sHand%s%d' % (s, f, i) for s in ('Left', 'Right') for f in FINGERS for i in (1, 2, 3)]
BONES_ALL = BONES_CORE + BONES_FINGERS


def ensure_mpfb():
    """Install (if needed) and enable the MPFB2 extension in the headless bpy module.
    Returns the python package ('bl_ext.user_default.mpfb')."""
    import bpy
    ext_dir = os.path.join(bpy.utils.user_resource('EXTENSIONS'), 'user_default', 'mpfb')
    if not os.path.exists(os.path.join(ext_dir, 'blender_manifest.toml')):
        z = os.path.join(DOWNLOADS, 'mpfb', 'mpfb-2.0.18.zip')
        if not os.path.exists(z):
            os.makedirs(os.path.dirname(z), exist_ok=True)
            subprocess.check_call(['curl', '-sS', '-L', '-o', z, MPFB_URL])
        os.makedirs(ext_dir, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ext_dir)
    bpy.ops.preferences.addon_enable(module='bl_ext.user_default.mpfb')
    from bl_ext.user_default.mpfb.services.locationservice import LocationService
    data = LocationService.get_user_data()
    # asset packs
    for pack, zname in PACKS.items():
        marker = os.path.join(data, 'packs', pack + '.json')
        if os.path.exists(marker):
            continue
        z = os.path.join(DOWNLOADS, 'packs', zname)
        if not os.path.exists(z):
            os.makedirs(os.path.dirname(z), exist_ok=True)
            subprocess.check_call(['curl', '-sS', '-L', '-o', z, PACK_BASE + pack + '/' + zname])
        with zipfile.ZipFile(z) as zf:
            zf.extractall(data)
    return data


def quiet_mpfb():
    """MPFB logs a lot to stdout; raise its default log level."""
    try:
        from bl_ext.user_default.mpfb.services.logservice import LogService
        LogService.set_default_log_level(LogService.WARN)
    except Exception:
        pass


def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(p, d, **kw):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(d, f, **kw)
