"""Step: export stage.glb and stage.json of La Parroquia.

Same files and the same contract as the other places (the GLB writer is the shared one in tools/stage/stage_export.py).  What is particular of
a night place: `farol` (the only run-time light, a street lamp), `noche` (lights that move), `gentio` (where the people of the party are),
`terreno` (no kerb, cars that play like walls), `menudo` (caps on the floor, weeds), a wide probe grid.

    python3 export.py            writes public/assets/stage/parroquia/stage.glb and stage.json (atomically)
    python3 export.py --dry      writes them to work/export_dry/ instead
    python3 export.py --entero   without the pruning of poda.py"""
import cfg
from cfg import *
import os, sys, json, math
import numpy as np
import stage_export as SE
import poda, gentio, flota, cosas

EXPOSURE_HINT = 1.88            # toneMappingExposure for AgX, chosen in the real engine
PISO_ABIERTO = 0.10             # radiance of a surface that reflects its surroundings completely (see lighting.ts, SpecEnvNode)
RELLENO = 1.15                  # bounce towards the camera: faces have to be read at night
AIRE = dict(calima=0.7, azul=0.5, rayos=0.5, g=0.42)
SONDA_TOPE = 0.34               # a probe beside a neon tube does not speak for the three metres around it: mean radiance it may have
BUDGET = dict(tris=115000, draws=95, glb=9e6, lightmaps=1.2e6, sky=2e6)


def sondas(P, meta):
    """Probes inside a car or a wall take the mean of their free neighbours; the ones beside a lamp are held back."""
    if not P:
        return P, {}
    key = lambda p: tuple(round(v, 3) for v in p["p"]); D = {key(p): np.array(p["sh"], float) for p in P}; ax = [sorted({k[i] for k in D}) for i in range(3)]; malas = set()
    for (x, y, z) in D:
        for b in meta.colliders:
            h = b["center"][1] - b["size"][1] / 2, b["center"][1] + b["size"][1] / 2
            if h[0] - .05 < y < h[1] + .12 and b["size"][1] > .5 and gentio._caja(b, x, z) < .10:
                malas.add((x, y, z)); break
    ix = {k: tuple(ax[i].index(k[i]) for i in range(3)) for k in D}; inv = {v: k for k, v in ix.items()}; buenas = {k: v for k, v in D.items() if k not in malas}; faltan = set(malas)
    while faltan:
        nuevas = {}
        for k in faltan:
            i, j, l = ix[k]; acc, w = 0, 0.0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dl in (-1, 0, 1):
                        q = inv.get((i + di, j + dj, l + dl))
                        if q in buenas and q != k:
                            u = 1.0 / (abs(di) + 1.4 * abs(dj) + abs(dl)); acc = acc + buenas[q] * u; w += u
            if w:
                nuevas[k] = acc / w
        if not nuevas:
            break
        buenas.update(nuevas); faltan -= set(nuevas)
    n = 0; out = []
    for p in P:
        sh = buenas.get(key(p), D[key(p)]); L = float(sh[0] @ [.2126, .7152, .0722]) / 3.5449
        if L > SONDA_TOPE * .6:                                                # soft knee
            t = SONDA_TOPE * (.6 + .4 * (1 - math.exp(-(L / SONDA_TOPE - .6) / .4))); sh = sh * (t / L); n += 1
        out.append(dict(p=p["p"], sh=[[round(float(v), 5) for v in r] for r in sh]))
    return out, dict(repaired=len(malas), held_back=n)


def cornetas():
    """Every open boot, the ones behind the plate too: the game plays the music of a car from here."""
    import build as BU
    out = []
    for cd in COCHES:
        if cd.get("abierta"):
            y, h = BU.BOCA[cd["modelo"]]; q = BU.coloca(cd) @ np.array([0.0, y, h, 1.0]); out.append([q[0], q[2], -q[1]])
    return out


def main():
    dry = "--dry" in sys.argv; out_dir = OUT_STAGE if not dry else os.path.join(WORK, "export_dry"); os.makedirs(out_dir, exist_ok=True)
    B = SE.load_build(); mb, meta, lmuv = B["mb"], B["meta"], B.get("lmuv"); todo = sum(len(t) for g in mb.groups.values() for t in g.T)
    pod = None if "--entero" in sys.argv else poda.aplica(mb, lmuv)
    if pod is None:
        print("NOT PRUNED (%d triangles): run poda.py after assemble.py" % todo)
    else:
        class Q:
            groups = pod[0]
        mb, lmuv = Q, pod[1]
    keys = sorted(mb.groups.keys(), key=lambda k: (k[0], k[1], k[2])); st = SE.write_glb(os.path.join(out_dir, "stage.glb"), mb, lmuv, keys, meta); st["tris_before_pruning"] = todo; print("stage.glb:", st)
    skyj = load_json(os.path.join(WORK, "sky.json")); res = os.path.join(WORK, "stage_results.json"); R = load_json(res) if os.path.exists(res) else {}
    lm = R.get("lminfo") or dict(files=[], Lmax=None, encoding="srgb", uv="TEXCOORD_1 (glTF convention, flipY=false)", intensity_hint="PI * Lmax")
    P, arreglo = sondas(R.get("probes", []), meta); G, mal = gentio.revisa(meta)
    for m in mal:
        print("  gentio:", m)
    bd = dict(meta.backdrop); bd["note"] = "Unlit shells with the painted distance: backdrop_frente (what the batter sees), backdrop_atras (what the pitcher sees) and a ring for the rest. Fog off, no shadows. Above their upper edge they fade into sky.hdr, which is the same sky they were painted over."
    notes = [
        "Lightmaps hold L = E/pi of ALL diffuse light except the direct light of `farol` (sky, the other street lamps, neon, windows, bounced light of the farol): use them as lightMap with intensity PI*Lmax and do not add diffuse IBL on lightmapped meshes.",
        "farol is the only run-time light: a sodium street lamp with its post on the left sidewalk. No sun: sun.intensity is 0.",
        "Materials luz_r_* and halo_r_* breathe with the music, luz_eq* is a level meter drawn from uv 0..1, halo_* are additive cards (src/gfx/noche.ts).",
        "landmarks.maleta_n: open boots, prize 'doble'. Their colliders leave the hole of the boot open, so the cap stays in it.",
        "The sidewalks have no collider: they are far behind the line where a cap is lost (terreno.perdida).",
        "cornetas: the open boots, where the music of each car comes from.  cavas: the coolers, where somebody digs in the ice.  cervezas: the bottles, cans and cups lying around, [x, y, z, what, turn, on its side, group], written afterwards by tools/gente/cervezas.py.",
        "gentio: where the people of the party stand. p is the point between the feet (for sienta the middle of the seat), mira what they look at, neon the colour of the boot that lights them.",
    ]
    J = dict(
        name=STAGE_ID, title=TITLE, units="meters", up="+Y", files=["stage.glb"],
        sun=dict(dir_to_sun=[0.0, 1.0, 0.0], color=[0.0, 0.0, 0.0], intensity=0.0, disco=False),
        sky="sky.hdr", sky_1k="sky_1k.hdr", fondo="fondo.hdr",
        sky_info=dict(convention="three.js equirect (u=atan2(z,x)/2pi+0.5, v=asin(y)/pi+0.5), no rotation needed", source=skyj.get("source"), E_sky_horizontal=skyj.get("E_sky_h"),
                      note="night glow of the city over CC0 clouds; below 11 degrees it holds the lights of the street for the reflections (reflejos.py), so the sky on screen comes from `fondo`"),
        exposure_hint=EXPOSURE_HINT, lightmaps=lm, colliders=meta.colliders, roofs=meta.roofs, landmarks=meta.landmarks, probes=P, probes_info=dict(R.get("probes_info", {}), **arreglo),
        lights=[], lights_baked=[dict(name=l["name"], type=l.get("type", "point"), p=l["p"], color=l["color"], intensity=l["intensity"]) for l in meta.lights if l.get("baked")],
        bounds=meta.bounds, backdrop=bd, aire=AIRE, cameras=dict(batter=CAMS["bateador"], **CAMS), piso_abierto=PISO_ABIERTO, relleno=RELLENO,
        vida=dict(guacamayas=False, papagayos=False, zamuros=False), farol=meta.farol, terreno=meta.terreno, menudo=meta.menudo, noche=meta.noche, gentio=G, cornetas=cornetas(), cavas=[[x, .4, -d] for (x, d, _, _), _ in cosas.CAVAS], notes=notes, stats=st)
    tmp = os.path.join(out_dir, "stage.json.tmp")
    with open(tmp, "w") as f:
        json.dump(tidy(J), f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, os.path.join(out_dir, "stage.json"))
    print("stage.json written:", len(meta.colliders), "colliders", len(meta.landmarks), "landmarks", len(P), "probes", arreglo, len(G), "people", os.path.getsize(os.path.join(out_dir, "stage.json")), "bytes")
    lmb = sum(os.path.getsize(os.path.join(OUT_STAGE, f)) for f in lm.get("files", []) if os.path.exists(os.path.join(OUT_STAGE, f))); sky = os.path.getsize(os.path.join(OUT_STAGE, "sky.hdr"))
    print("budgets: stage.glb %.2f MB (<= 9)   lightmaps %.2f MB (<= 1.2)   sky.hdr %.2f MB (<= 2)   draw calls %d (<= 95)   tris %d (<= 115000)" % (st["bytes"] / 1e6, lmb / 1e6, sky / 1e6, st["draws"], st["tris"])); ok = not mal
    for good, what in ((st["bytes"] <= BUDGET["glb"], "stage.glb over 9 MB"), (lmb <= BUDGET["lightmaps"], "lightmaps over 1.2 MB"), (st["draws"] <= BUDGET["draws"], "more than 95 draw calls"), (st["tris"] <= BUDGET["tris"], "more than 115000 triangles"), (sky <= BUDGET["sky"], "sky.hdr over 2 MB")):
        if not good:
            print("  BUDGET EXCEEDED:", what); ok = False
    return ok


def tidy(v):
    """Plain JSON numbers: numpy scalars become floats, float noise is rounded away."""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 5)
    return v


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
