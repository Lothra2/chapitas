"""Rebuild everything that ships for the Cancha de Honor stage (UCV, nightfall), from the CC0 downloads to the published files.

    python3 build_all.py                    every step (40 to 60 minutes on 4 shared cores, the bake is most of it)
    python3 build_all.py --from assemble    the everyday loop: geometry -> export -> validation; the bake is kept when it still fits
    python3 build_all.py --only export      one step
    python3 build_all.py --rebake           bake even if the published lightmaps still fit the geometry
    python3 build_all.py --keep-bake        never bake
    python3 build_all.py --previews         also render previews of the game cameras in Blender
    python3 build_all.py --list

Steps (each one runs in its own process; the generic ones live in tools/stage and get CHAPITAS_STAGE=honor):

    fetch      fetch.py                 CC0 sources from Poly Haven into tools/stage/dl (cached) and CREDITS.md
    textures   textures.py              painted court, board marked concrete, planks, bark, nets, stains -> work/tex
    letreros   letreros.py              atlas of signs, sponsor boards, scoreboard, flyers, banner, bibs
    foliage    foliage.py               twigs, fallen leaves, weeds
    sky        sky.py                   sky.hdr / sky_1k.hdr + work/sky_full.npy (the light of the bake) + work/sky.json
    backdrop   backdrop.py              El Avila with the lit cross, the city and the baseball towers, two unlit textures (2 minutes)
    assemble   assemble.py              procedural geometry (build, cosas, detalle, arboles) + lightmap chart packing -> work/stage_build.pkl
    bake       ../bake.py full          lightmaps (lm_0.webp, lm_1.webp, 1.2 MB together) and the SH probe grid
    export     export.py                stage.glb + stage.json (places of the crowd: gentio.py)
    validate   ../validate.py honor     container, budget and contract checks (checks.py), re-import in an empty Blender scene

The picture of the menu, foto.webp, is a screenshot of the game: see foto.py.  The sounds of the place: tools/audio/ambience_honor.py.
Outputs go to public/assets/stage/honor; everything else stays under tools/stage/honor (work/, previews/).
The heavy steps are started with `nice -n 10`: the build machine is shared.
"""
import os, sys, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.dirname(HERE)
VIEWS = "bateador,pitcher,general,valle,menu,apuntar,repeA"
NICE = ["nice", "-n", "10"]
STEPS = [                                       # name, working directory, command
    ("fetch", HERE, ["fetch.py"]),
    ("textures", HERE, ["textures.py"]),
    ("letreros", HERE, ["letreros.py"]),
    ("foliage", HERE, ["foliage.py"]),
    ("sky", HERE, ["sky.py"]),
    ("backdrop", HERE, ["backdrop.py"]),
    ("assemble", HERE, ["assemble.py"]),
    ("bake", GEN, ["bake.py", "full"]),
    ("export", HERE, ["export.py"]),
    ("validate", GEN, ["validate.py", "honor"]),
]
PREVIEWS = [("preview", GEN, ["preview.py", "--views", VIEWS, "--samples", "48", "--scale", "0.5", "--exposure", "0.45"])]
NOISE = ("CUEW", "DeprecationWarning", "use_nodes", "EGL", "Vulkan", "Fra:", " Time:", "Saved:", "| INFO")
ENV = dict(os.environ, CHAPITAS_STAGE="honor")
ENV.setdefault("BAKE_SA", "80")                 # samples of the two bake passes the published lightmaps were made with
ENV.setdefault("BAKE_SB", "40")                 # (sky and lamps, bounced key light; OIDN after it)


def run(name, cwd, args):
    t = time.time()
    print("=" * 100 + "\n== %s : %s" % (name, " ".join(args)), flush=True)
    p = subprocess.Popen(NICE + [sys.executable] + args, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        if line.strip() and not any(k in line for k in NOISE):
            print("   " + line.rstrip(), flush=True)
    rc = p.wait()
    print("== %s finished in %.0f s (exit code %d)" % (name, time.time() - t, rc), flush=True)
    return rc


def lightmaps_fit():
    """True when the published lightmaps were baked for exactly the current lightmap layout."""
    out = os.path.join(os.path.dirname(os.path.dirname(GEN)), "public", "assets", "stage", "honor")
    if not all(os.path.exists(os.path.join(out, f)) for f in ("lm_0.webp", "lm_1.webp")) or not os.path.exists(os.path.join(HERE, "work", "stage_results.json")):
        return False
    return subprocess.run([sys.executable, "bake.py", "check"], cwd=GEN, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main():
    a = sys.argv[1:]
    steps = list(STEPS) + (PREVIEWS if "--previews" in a else [])
    names = [s[0] for s in steps]
    if "--list" in a:
        print("\n".join(names)); return 0
    if "--only" in a:
        steps = [s for s in steps if s[0] == a[a.index("--only") + 1]]
    elif "--from" in a:
        steps = steps[names.index(a[a.index("--from") + 1]):]
    t = time.time()
    for name, cwd, args in steps:
        if name == "bake" and "--only" not in a:
            if "--keep-bake" in a or ("--rebake" not in a and lightmaps_fit()):
                print("== bake skipped: the published lightmaps fit the current geometry" if "--keep-bake" not in a else "== bake skipped (--keep-bake)", flush=True)
                continue
        if run(name, cwd, args) != 0:
            print("STOPPED at step", name); return 1
    print("all steps done in %.0f s" % (time.time() - t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
