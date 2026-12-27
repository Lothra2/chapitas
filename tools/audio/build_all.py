"""Rebuilds every shipped audio asset and verifies the result.

  python3 build_all.py                 everything, two renders at a time
  python3 build_all.py --jobs 3        more renders in parallel (each needs 1-3.5 GB of RAM)
  python3 build_all.py sfx stingers    only some groups: sfx ambience music stingers voices
  python3 build_all.py --no-verify     skip the final checks

Everything synthesized is deterministic (fixed seeds, bit-exact MP3 encoding):
a rebuild reproduces the same files, and analysis/checksums.json records them so
the next run can say what changed.  Voices are rebuilt from tools/audio/tts_cache/
with the takes listed in tts_cache/selection.json: no network, no cost.  New voice
lines are made with `python3 voices.py <event>` (Fish Audio API, see lib/fish.py).

Outputs: public/assets/audio/*.mp3, manifest.json and CREDITS.md there;
stems (not shipped) in tools/audio/stems/; images and numbers in tools/audio/analysis/.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

STEPS = [
    ("sfx", ["sfx_core.py"]),
    ("sfx", ["sfx_world.py"]),
    ("sfx", ["sfx_powers.py"]),
    ("ambience", ["ambience.py"]),
    ("stingers", ["music_stingers.py"]),
    ("music", ["music_tema_menu.py"]),
    ("music", ["music_duelo_a.py"]),
    ("music", ["music_duelo_b.py"]),
    ("music", ["music_tension.py"]),
    ("music", ["music_radio_changa.py"]),
    ("voices", ["voices.py", "--offline"]),
]
# After the others: it uses their synthesis as layers and replaces the effects and ambiences it knows with the
# versions made from CC0 recordings (tools/audio/fuentes_cc0/).  Whoever runs sfx_core, sfx_world, sfx_powers or
# ambience alone has to run `python3 sfx_reales.py --instala` afterwards.
AFTER = [
    ("sfx", ["sfx_reales.py", "--instala"]),
]
GROUPS = ("sfx", "ambience", "music", "stingers", "voices")


def run_step(step):
    group, cmd = step
    t0 = time.time()
    log_dir = os.path.join(HERE, "wav", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, cmd[0].replace(".py", ".log"))
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    return group, cmd[0], p.returncode, time.time() - t0, log


def write_credits():
    from lib import aio
    import voices
    rows = "\n".join(
        f"| {spk} | `{v['id']}` | {v['name']} | {v['author']} | {v['visibility']} | {v['source']} | {str(v['licensed']).lower()} | {', '.join(v['languages'])} |"
        for spk, v in voices.VOICES.items())
    from lib import registry
    import sfx_reales
    recorded_effects = "".join(sfx_reales.creditos())       # what is synthesized, what is recorded and by whom
    man, _ = registry.build_manifest()
    lista = sorted((e["cancion"] for e in man["music"].values() if e.get("cancion")), key=lambda c: c["n"])
    canciones = "| song | band | genre | seed |\n|---|---|---|---|\n" + "\n".join(f"| {c['titulo']} | {c['quien']} | {c['genero']} | {c['semilla']} |" for c in lista)
    text = f"""# Chapitas: audio credits

{recorded_effects}## Songs

{canciones}

The songs of the jukebox (`cancion_*.mp3`) were made for this game: the lyrics, the titles, the bands and
the arrangement notes were written here (`tools/audio/rocola/canciones.py`), and the performance, voices
included, was generated locally with the open model ACE-Step 1.5 XL Turbo (MIT licence). The prompts name
only genres, instruments, tempo and years. No existing song, artist or voice was named, quoted, uploaded or
imitated on purpose, and the singers do not exist. Several takes were compared with the Audiobox Aesthetics
model (Meta, CC BY 4.0) and with a local speech recogniser that checked the lyrics. The masters are ours
(`tools/audio/rocola/master.py`).

The theme of the intro (`tema_intro.mp3`) is an instrumental generated the same way and with the same model,
then cut so that its drop falls on the hit (`tools/audio/rocola/intro.py`).

## Voices

The shouted lines (`voz_*.mp3`) were generated with the Fish Audio text-to-speech API, model `s3-pro`,
using four voices from Fish Audio's public voice library. Only the text of each shout was sent to the
service. No voice was created or cloned for this project and no reference audio was uploaded.

| speaker in the manifest | Fish Audio voice id | name in the library | published by | visibility | source | licensed | languages |
|---|---|---|---|---|---|---|---|
{rows}

Visibility, source and the `licensed` flag are quoted as returned by `GET https://api.fish.audio/model/<id>`
on 2026-12-27. `source: voice_design` is the library's label for voices designed from a text description
with Fish Audio's voice-design tool. `licensed: false` means the library does not mark them as licensed
voices; use of the generated audio follows Fish Audio's terms for API output, which is worth a look before
a commercial release.

The clips were edited after generation (trimming, level, a touch of equalisation and saturation) and each
one was checked against its text with a local speech recogniser (`tools/audio/analysis/voices_report.json`).
"""
    path = os.path.join(aio.OUT_DIR, "CREDITS.md")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return path


def checksums():
    from lib import aio
    out = {}
    for name in sorted(os.listdir(aio.OUT_DIR)):
        with open(os.path.join(aio.OUT_DIR, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def main(argv):
    jobs = 2
    if "--jobs" in argv:
        jobs = int(argv[argv.index("--jobs") + 1])
    groups = [a for a in argv if a in GROUPS] or list(GROUPS)
    steps = [s for s in STEPS if s[0] in groups]
    after = [s for s in AFTER if s[0] in groups or "ambience" in groups]
    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(jobs) as ex:
        for phase in (steps, after):
            for group, name, code, dt, log in ex.map(run_step, phase):
                print(f"  [{group:8s}] {name:24s} {'ok' if code == 0 else 'FAILED (%d)' % code}  {dt:6.1f} s", flush=True)
                if code != 0:
                    failed.append(name)
                    with open(log, encoding="utf-8") as f:
                        print("".join(f.readlines()[-15:]))
    from lib import aio, registry
    man, missing = registry.build_manifest()
    write_credits()
    print(f"manifest: music {len(man['music'])}, sfx {len(man['sfx'])}, voices {len(man['voices'])}, ambience {len(man['ambience'])}"
          + (f"; sidecars without files: {missing}" if missing else ""))
    # what changed since the previous build
    sums = checksums()
    cpath = os.path.join(aio.ANA_DIR, "checksums.json")
    if os.path.exists(cpath):
        import json
        with open(cpath, encoding="utf-8") as f:
            old = json.load(f)
        changed = sorted(k for k in sums if k in old and old[k] != sums[k])
        added = sorted(k for k in sums if k not in old)
        gone = sorted(k for k in old if k not in sums)
        print(f"compared with the previous build: {len(changed)} changed, {len(added)} new, {len(gone)} removed")
        for k in (changed + added + gone)[:40]:
            print("   ", "changed" if k in changed else ("new" if k in added else "removed"), k)
    aio.save_json(cpath, sums)
    code = 1 if failed else 0
    if "--no-verify" not in argv:
        import verify
        code = max(code, verify.main())
    print("build_all: %s in %.0f s" % ("FAILED: " + ", ".join(failed) if failed else "done", time.time() - t0))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
