"""Rebuild everything that ships for the "Las Minas" stage and the hero props, from the CC0 downloads to the published files.

    python3 build_all.py                    every step, from the downloads to the bake (about 35 minutes on 4 cores)
    python3 build_all.py --from assemble    start at a step (see STEPS); this one is the everyday loop (about 2 minutes):
                                            geometry -> export -> props -> validation, the bake is kept when it still fits
    python3 build_all.py --only export      one step
    python3 build_all.py --rebake           bake even if the published lightmaps still fit
    python3 build_all.py --keep-bake        never bake (also when the sky or the backdrop were just regenerated)
    python3 build_all.py --previews         also render the 1920 x 886 path traced previews and the prop close-ups (slow)
    python3 build_all.py --list

Steps (each one is a script of this directory, run in its own process):

    fetch      fetch.py            CC0 sources from Poly Haven into dl/ (cached) and CREDITS.md
    textures   textures.py         tiling PBR sets in work/tex
    sky        sky.py              sky.hdr / sky_1k.hdr (sun removed, graded, oriented) + work/sky.json
    signs      signs.py            sign / plant / street decal atlases
    backdrop   backdrop.py         the valley past the lookout, rendered to two unlit textures (about 5 minutes)
    assemble   stage_assemble.py   procedural geometry + lightmap chart packing -> work/stage_build.pkl
    bake       bake.py             lightmaps (lm_0.webp, lm_1.webp) and the SH probe grid (about 20 minutes on 4 cores)
    export     stage_export.py     stage.glb + stage.json
    props      props_build.py      gavera, chapa, palo, botella + props.json
    validate   validate.py         container checks, contract checks, re-import in an empty Blender scene
    emulate    emulate.py          "what the game draws" pictures from the published files (previews/emu_*.png)

Outputs go to public/assets/stage/lasminas and public/assets/props; everything else stays under tools/stage.
"""
import os, sys, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("fetch", ["fetch.py"]),
    ("textures", ["textures.py"]),
    ("sky", ["sky.py"]),
    ("signs", ["signs.py"]),
    ("backdrop", ["backdrop.py"]),
    ("assemble", ["stage_assemble.py"]),
    ("bake", ["bake.py", "full"]),
    ("export", ["stage_export.py"]),
    ("props", ["props_build.py"]),
    ("validate", ["validate.py"]),
    ("emulate", ["emulate.py", "--views", "batter,pitcher"]),
]
PREVIEWS = [
    ("preview_stage", ["preview.py", "--final", "--views", "batter,pitcher", "--samples", "64"]),
    ("preview_props", ["prop_preview.py", "gavera", "palo", "botella", "--samples", "64"]),
]
NOISE = ("CUEW", "DeprecationWarning", "use_nodes", "EGL", "Vulkan", "Fra:", " Time:", "Saved:", "| INFO")


def run(name, args):
    t = time.time()
    print("=" * 100 + "\n== %s : %s" % (name, " ".join(args)), flush=True)
    p = subprocess.Popen([sys.executable] + args, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        if line.strip() and not any(k in line for k in NOISE):
            print("   " + line.rstrip(), flush=True)
    rc = p.wait()
    print("== %s finished in %.0f s (exit code %d)" % (name, time.time() - t, rc), flush=True)
    return rc


def lightmaps_fit():
    """True when the published lightmaps were baked for exactly the current lightmap layout."""
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), "public", "assets", "stage", "lasminas")
    if not all(os.path.exists(os.path.join(out, f)) for f in ("lm_0.webp", "lm_1.webp")) or not os.path.exists(os.path.join(HERE, "work", "stage_results.json")):
        return False
    return subprocess.run([sys.executable, "bake.py", "check"], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main():
    a = sys.argv[1:]
    steps = list(STEPS) + (PREVIEWS if "--previews" in a else [])
    names = [s[0] for s in steps]
    if "--list" in a:
        print("\n".join(names)); return 0
    if "--only" in a:
        only = a[a.index("--only") + 1]
        steps = [s for s in steps if s[0] == only]
    elif "--from" in a:
        steps = steps[names.index(a[a.index("--from") + 1]):]
    if not steps:
        print("unknown step; use --list"); return 2
    t0 = time.time()
    ran = set()
    for name, args in steps:
        if name == "bake" and "--rebake" not in a and "--only" not in a:
            # the lightmaps take their light from the sky and from the glow of the backdrop: bake again when those were regenerated
            relit = bool(ran & {"sky", "backdrop"}) and "--keep-bake" not in a
            if not relit and lightmaps_fit():
                print("=" * 100 + "\n== bake skipped: the published lightmaps and probes belong to this exact lightmap layout (use --rebake to force)", flush=True)
                continue
            if "--keep-bake" in a:
                print("STOPPED: the lightmap layout changed, the published lightmaps no longer fit; run without --keep-bake"); return 4
        ran.add(name)
        rc = run(name, args)
        if rc != 0:
            print("STOPPED at step '%s'" % name)
            return rc
    print("all done in %.1f min" % ((time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
