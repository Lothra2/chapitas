"""Rebuild everything that ships for the UCV stage ("Escuela de Petróleo, UCV"), from the CC0 downloads to the published files.

    python3 build_all.py                    every step (30 to 50 minutes on 4 shared cores, the bake is most of it)
    python3 build_all.py --from assemble    the everyday loop: geometry -> export -> validation; the bake is kept when it still fits
    python3 build_all.py --only export      one step
    python3 build_all.py --rebake           bake even if the published lightmaps still fit the geometry
    python3 build_all.py --keep-bake        never bake
    python3 build_all.py --previews         also render the path traced previews of the seven game cameras (slow) and, when
                                            there is none yet, the picture of the place for the menu (foto.webp)
    python3 build_all.py --list

Steps (each one runs in its own process; the generic ones live in tools/stage and get CHAPITAS_STAGE=ucv):

    fetch      fetch.py                 CC0 sources from Poly Haven into tools/stage/dl (cached) and CREDITS.md
    textures   textures.py              tiling PBR sets, mosaic, perforated blocks, windows -> work/tex
    sky        sky.py                   sky.hdr / sky_1k.hdr (sun removed, graded, oriented) + work/sky.json
    rotulos    rotulos.py               atlas of signs, flyers, banner, stains
    foliage    foliage.py               leaf cluster / frond / hedge atlas
    decals     decals.py                street decal atlas
    backdrop   backdrop.py              El Avila, its clouds and the city, painted into two unlit textures (about 2 minutes)
    assemble   assemble.py              procedural geometry + lightmap chart packing -> work/stage_build.pkl
    bake       ../bake.py full          lightmaps (lm_0.webp, lm_1.webp, 1.2 MB together) and the SH probe grid; samples from
                                        BAKE_SA / BAKE_SB (160 / 128 unless set)
    export     export.py                stage.glb + stage.json
    validate   ../validate.py ucv       container, budget and contract checks, re-import in an empty Blender scene
    emulate    ../emulate.py            "what the game draws" pictures from the published files (previews/emu_*.png)

Outputs go to public/assets/stage/ucv; everything else stays under tools/stage/ucv (work/, previews/).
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
    ("sky", HERE, ["sky.py"]),
    ("rotulos", HERE, ["rotulos.py"]),
    ("foliage", HERE, ["foliage.py"]),
    ("decals", HERE, ["decals.py"]),
    ("backdrop", HERE, ["backdrop.py"]),
    ("assemble", HERE, ["assemble.py"]),
    ("bake", GEN, ["bake.py", "full"]),
    ("export", HERE, ["export.py"]),
    ("validate", GEN, ["validate.py", "ucv"]),
    ("emulate", GEN, ["emulate.py", "--views", VIEWS, "--exposure", "0.32"]),      # not the game's exposure_hint: see export.py
]
PREVIEWS = [("preview", GEN, ["preview.py", "--final", "--views", VIEWS, "--samples", "64", "--exposure", "0.32"]),
            ("foto", HERE, ["foto.py"])]              # the picture for the menu, only when there is none yet
NOISE = ("CUEW", "DeprecationWarning", "use_nodes", "EGL", "Vulkan", "Fra:", " Time:", "Saved:", "| INFO")
ENV = dict(os.environ, CHAPITAS_STAGE="ucv")
ENV.setdefault("BAKE_SA", "160")                # samples of the two bake passes the published lightmaps were made with
ENV.setdefault("BAKE_SB", "128")                # (sky and bounced sun; about 22 minutes on 4 idle cores, OIDN after it)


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
    out = os.path.join(os.path.dirname(os.path.dirname(GEN)), "public", "assets", "stage", "ucv")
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
