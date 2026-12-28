"""Rebuild everything that ships for La Parroquia, from the CC0 downloads to the published files.

    python3 build_all.py                    every step (about an hour on 4 shared cores, the bake and the painted distance are most of it)
    python3 build_all.py --from assemble    the everyday loop: geometry -> pruning -> export -> validation; the bake is kept when it still fits
    python3 build_all.py --only export      one step
    python3 build_all.py --rebake           bake even if the published lightmaps still fit the geometry
    python3 build_all.py --keep-bake        never bake
    python3 build_all.py --list

Steps (each one runs in its own process; the generic ones live in tools/stage and get CHAPITAS_STAGE=parroquia):

    fetch      fetch.py                    CC0 sources from Poly Haven into tools/stage/dl (cached) and CREDITS.md
    textures   textures.py                 tiling PBR sets, glow, lit lamps -> work/tex
    follaje    follaje.py                  leaf atlas
    rotulos    rotulos.py                  number plates, stickers, signs, billboards
    pintura    carro_tex.py                paint of the cars (gaps, handles, dirt) and their lamps
    luces      textures.py --luces         what shines in the tail lamps (reads the atlas of the step before)
    decals     decals.py                   street decals
    cielo      sky.py                      sky.hdr / sky_1k.hdr / fondo.hdr + work/sky.json
    lejos      lejos.py todo               the painted distance: three shells rendered from geometry (about 20 minutes)
    assemble   assemble.py                 procedural geometry + lightmap chart packing -> work/stage_build.pkl
    bake       ../bake.py full             lightmaps (1.2 MB together) and the SH probe grid
    limpia     limpia.py                   smooths the light of the pier caps, too thin for the denoiser
    poda       poda.py --px 640            which triangles nobody ever sees (about 5 minutes)
    reflejos   reflejos.py                 the street painted into the hidden part of the sky, for the reflections
    export     export.py                   stage.glb + stage.json
    validate   ../validate.py parroquia    container, budget and contract checks, re-import in an empty Blender scene

Outputs go to public/assets/stage/parroquia; everything else stays under tools/stage/parroquia (work/, previews/).
The heavy steps are started with `nice -n 10`: the build machine is shared.  foto.webp is a screenshot of the game, see foto.mjs."""
import os, sys, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__)); GEN = os.path.dirname(HERE)
STEPS = [("fetch", HERE, ["fetch.py"]), ("textures", HERE, ["textures.py"]), ("follaje", HERE, ["follaje.py"]), ("rotulos", HERE, ["rotulos.py"]), ("pintura", HERE, ["carro_tex.py"]), ("luces", HERE, ["textures.py", "--luces"]), ("decals", HERE, ["decals.py"]),
         ("cielo", HERE, ["sky.py"]), ("lejos", HERE, ["lejos.py", "frente", "atras", "anillo", "--k", "1", "--s", "48"]), ("assemble", HERE, ["assemble.py"]), ("bake", GEN, ["bake.py", "full"]), ("limpia", HERE, ["limpia.py"]), ("poda", HERE, ["poda.py", "--px", "640"]),
         ("reflejos", HERE, ["reflejos.py"]), ("export", HERE, ["export.py"]), ("validate", GEN, ["validate.py", "parroquia"])]
NOISE = ("CUEW", "DeprecationWarning", "use_nodes", "EGL", "Vulkan", "Fra:", " Time:", "Saved:", "| INFO", "m = bpy")
ENV = dict(os.environ, CHAPITAS_STAGE="parroquia"); ENV.setdefault("BAKE_SA", "200"); ENV.setdefault("BAKE_SB", "128")


def run(name, cwd, args):
    t = time.time(); print("=" * 100 + "\n== %s : %s" % (name, " ".join(args)), flush=True)
    p = subprocess.Popen(["nice", "-n", "10", sys.executable] + args, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        if line.strip() and not any(k in line for k in NOISE):
            print("   " + line.rstrip(), flush=True)
    rc = p.wait(); print("== %s finished in %.0f s (exit code %d)" % (name, time.time() - t, rc), flush=True); return rc


def lightmaps_fit():
    """True when the published lightmaps were baked for exactly the current lightmap layout."""
    out = os.path.join(os.path.dirname(os.path.dirname(GEN)), "public", "assets", "stage", "parroquia")
    if not all(os.path.exists(os.path.join(out, f)) for f in ("lm_0.webp", "lm_1.webp")) or not os.path.exists(os.path.join(HERE, "work", "stage_results.json")):
        return False
    return subprocess.run([sys.executable, "bake.py", "check"], cwd=GEN, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main():
    a = sys.argv[1:]; steps = list(STEPS); names = [s[0] for s in steps]
    if "--list" in a:
        print("\n".join(names)); return 0
    if "--only" in a:
        steps = [s for s in steps if s[0] == a[a.index("--only") + 1]]
    elif "--from" in a:
        steps = steps[names.index(a[a.index("--from") + 1]):]
    t = time.time()
    for name, cwd, args in steps:
        if name == "bake" and "--only" not in a and ("--keep-bake" in a or ("--rebake" not in a and lightmaps_fit())):
            print("== bake skipped" + (" (--keep-bake)" if "--keep-bake" in a else ": the published lightmaps fit the current geometry"), flush=True); continue
        if run(name, cwd, args) != 0:
            print("STOPPED at step", name); return 1
    print("all steps done in %.0f s" % (time.time() - t)); return 0


if __name__ == "__main__":
    sys.exit(main())
