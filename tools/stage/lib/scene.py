"""Create the Blender scene (objects, materials, sky, sun) from the procedural stage build."""
import os, math
import numpy as np
import bpy
from mathutils import Vector
from common import *
import bl, matlib


def is_source(mat):
    """Emissive meshes that only show where a lamp is: the lamps below do the lighting for them."""
    return mat in ("luz_bombillo", "luz_poste") or mat.startswith(("luz_f_", "luz_r_", "luz_eq"))


def cone_cos(half_deg, penumbra):
    """three.js SpotLight: smoothstep(cos(angle), cos(angle * (1 - penumbra)), cos(theta))."""
    a = math.radians(half_deg)
    return math.cos(a), math.cos(a * (1.0 - penumbra))


def lamp(sc, l):
    """One lamp of the stage as a Blender light.  three.js: E = I / d^2, Blender: E = P / (4 pi d^2), the same units as the sun.
    l: name, type (point | spot | area), p (game), color, intensity (candela) and, for spots, hacia (game point it aims at, default
    straight down), cone_deg (full cone) and penumbra; for areas, size (w, h), hacia and intensity in radiance."""
    kind = l.get("type", "point")
    li = bpy.data.lights.new(l["name"], {"spot": "SPOT", "area": "AREA"}.get(kind, "POINT"))
    li.color = l["color"]
    if kind == "area":
        w, h = l["size"]
        li.shape = "RECTANGLE"; li.size = w; li.size_y = h
        li.energy = l["intensity"] * w * h * math.pi                     # radiance L over the area: P = L * A * pi
        if "spread_deg" in l:
            li.spread = math.radians(l["spread_deg"])
    else:
        li.energy = 4.0 * math.pi * l["intensity"]
        li.shadow_soft_size = l.get("radius", 0.03)
    if kind == "spot":
        half = l.get("cone_deg", 150.0) / 2.0
        li.spot_size = math.radians(2.0 * half)
        if "penumbra" in l:
            c0, c1 = cone_cos(half, l["penumbra"])
            li.spot_blend = min(1.0, max(0.0, (c1 - c0) / max(1e-6, 1.0 - c0)))
        else:
            li.spot_blend = 0.6
    ob = bpy.data.objects.new(l["name"], li); sc.collection.objects.link(ob)
    ob.location = tuple(g2b(l["p"]))                         # a lamp shines along its local -Z = straight down
    if "hacia" in l:
        d = Vector(g2b(l["hacia"])) - Vector(g2b(l["p"]))
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False
    return ob


def farol_lamp(f):
    """The run-time key lamp of a night place (meta.farol, the same dictionary the game reads) in the format of lamp()."""
    p = f["p"]
    return dict(name="farol", type="spot", p=p, hacia=f.get("hacia") or (p[0], p[1] - 1.0, p[2]), color=f["color"], intensity=f["intensidad"],
                cone_deg=2.0 * f.get("angulo", 66.0), penumbra=f.get("penumbra", 0.35), radius=f.get("radio", 0.05))


def beam(sc, sun, al):
    """A key light that stands for floodlights has an edge (stage.json sun.alcance, the engine uses the same formula): full inside r0,
    nothing outside r1, measured from the line through `centro` toward the light.  A far spot lamp with that cone takes the place of the sun."""
    far = 400.0
    c = np.array(al["centro"], float)
    ob = lamp(sc, dict(name="haz", type="spot", p=tuple(c + sun_dir_game() * far), hacia=tuple(c), color=tuple(sun.data.color), intensity=sun.data.energy * far * far,
                       cone_deg=2.0 * math.degrees(math.atan(al["r1"] / far)), radius=1.85))
    ob.data.spot_blend = 1.0 - (al["r0"] / al["r1"]) ** 2
    bpy.data.objects.remove(sun)
    return ob


def lamps(sc, meta):
    """Every baked lamp of the stage.  Returns their objects."""
    return [lamp(sc, l) for l in meta.lights if l.get("baked") and l.get("type") in ("point", "spot", "area")]


def make(mb, lmuv=None, sky=None, sun_color=None, with_sun=not NIGHT, with_sky=True, samples=64):
    sc = bl.reset()
    bl.cycles(sc, samples=samples)
    obs = bl.objects_from_builder(mb, lmuv)
    for key, ob in obs.items():
        if key[0] == "backdrop":
            # an unlit matte far away: it never shades the stage, but its glow is part of the light arriving from the valley
            ob.visible_shadow = False
        if key[0].startswith("torres_"):                     # the poles the key light stands for: they do not shade their own light
            ob.visible_shadow = False
        if key[1].startswith("halo_"):                       # painted glow, added on screen by the game: seen by the camera only
            ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False
    skyj = {}
    p = os.path.join(WORK, "sky.json")
    if os.path.exists(p):
        skyj = load_json(p)
    if with_sky:
        bl.setup_world(sc, sky or os.path.join(OUT_STAGE, "sky.hdr"), 1.0)
    else:
        w = bpy.data.worlds.new("black"); sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    sun = None
    if with_sun:
        sun = bl.setup_sun(sc, sun_color or skyj.get("sun_color", (1.0, 0.8, 0.5)))
    return sc, obs, sun
