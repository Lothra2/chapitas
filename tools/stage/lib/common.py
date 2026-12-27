"""Shared constants and small helpers for the Chapitas stage pipeline.

Coordinate conventions
----------------------
Game / glTF space : +Y up, right handed, street along Z, batter looks toward -Z.
Blender space     : +Z up.  The glTF exporter maps Blender (x, y, z) -> glTF (x, z, -y).

All authoring code in this pipeline works in Blender space using the names
    x : lateral (same as game X)
    d : distance "down the street" from home plate toward the outfield (= Blender +Y = game -Z)
    h : height (= Blender +Z = game +Y)
so the pitcher's line is at d = +10 and the valley / low sun are toward d < 0.
"""
import os, math, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # tools/stage
PROJ = os.path.dirname(os.path.dirname(ROOT))                               # repo root
DL = os.path.join(ROOT, "dl")
WORK = os.path.join(ROOT, "work")
PREV = os.path.join(ROOT, "previews")
OUT_STAGE = os.path.join(PROJ, "public", "assets", "stage", "lasminas")
OUT_PROPS = os.path.join(PROJ, "public", "assets", "props")
for _p in (DL, WORK, PREV, OUT_STAGE, OUT_PROPS):
    os.makedirs(_p, exist_ok=True)

UA = "blender-asset-pipeline/1.0"

# ----------------------------------------------------------------------------
# Lighting contract
# ----------------------------------------------------------------------------
SUN_ELEV_DEG = 16.0
SUN_AZ_OFF = (-0.22, 0.95)          # horizontal (game x, game z) direction TO the sun, un-normalised
SUN_STRENGTH = 4.0


def sun_dir_game():
    """Unit vector pointing TO the sun in game coordinates."""
    hx, hz = SUN_AZ_OFF
    n = math.hypot(hx, hz)
    hx, hz = hx / n, hz / n
    c, s = math.cos(math.radians(SUN_ELEV_DEG)), math.sin(math.radians(SUN_ELEV_DEG))
    return np.array([hx * c, s, hz * c])


def g2b(v):
    """game (x, y, z) -> blender (x, -z, y)"""
    return np.array([v[0], -v[2], v[1]], dtype=float)


def b2g(v):
    """blender (x, y, z) -> game (x, z, -y)"""
    return np.array([v[0], v[2], -v[1]], dtype=float)


def sun_dir_blender():
    return g2b(sun_dir_game())


# Gameplay cameras (game coordinates)
CAM_BATTER = dict(pos=(0.35, 1.25, 2.9), look=(0.0, 1.0, -10.0), vfov=24.0)
CAM_PITCHER = dict(pos=(0.55, 1.75, -12.4), look=(0.0, 0.6, 1.0), vfov=30.0)
PREVIEW_RES = (1920, 886)


def srgb_oetf(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_eotf(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def lum(rgb):
    return np.asarray(rgb) @ np.array([0.2126, 0.7152, 0.0722])


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)
