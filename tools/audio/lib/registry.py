"""Export helpers + sidecar metadata registry.

Every exported asset writes a small JSON sidecar in tools/audio/meta/. The
manifest is rebuilt from the sidecars whose files exist on disk, so it is
always valid and in sync with public/assets/audio/, even after partial builds.
"""
from __future__ import annotations

import glob
import json
import os
import zlib

import numpy as np
from scipy import signal

from . import aio
from .dsp import SR, db2lin, lin2db, mono, stereo, peak, fade, highshelf, biquad, loop_with_guards, secs, true_peak_db


def sfx_kbps(requested):
    """Map the per-family quality class to the shipped mono bitrate
    (>=160 asked = bright metallic material)."""
    return aio.SFX_KBPS_BRIGHT if requested >= 160 else aio.SFX_KBPS


def trim_silence_tail(x, floor_db=-60.0, pad=0.012):
    """Cut the tail after the last sample above floor_db (relative to the
    peak) + pad. Works for mono and stereo."""
    x = np.asarray(x, dtype=float)
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
    pk = a.max() if len(a) else 0.0
    if pk <= 0:
        return x
    idx = np.nonzero(a > pk * db2lin(floor_db))[0]
    end = min(len(x), int(idx[-1]) + 1 + secs(pad))
    return x[:end]

def trim_silence_head(x, floor_db=-66.0, keep=0.001):
    """Drop dead air before the first sample above floor_db (relative to the
    peak), keeping `keep` seconds of run-in.  One-shots must speak at once."""
    x = np.asarray(x, dtype=float)
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
    pk = a.max() if len(a) else 0.0
    if pk <= 0:
        return x
    first = int(np.argmax(a > pk * db2lin(floor_db)))
    return x[max(0, first - secs(keep)):]


META_DIR = os.path.join(aio.HERE, "meta")
os.makedirs(META_DIR, exist_ok=True)

GUARD = 0.25


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0x7FFFFFFF


def _write_meta(category, key, entry):
    path = os.path.join(META_DIR, f"{category}__{key}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"category": category, "key": key, "entry": entry}, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)       # atomic: parallel builds never read a half-written sidecar


def k_weight(x):
    """Approximate BS.1770 K-weighting at 44.1 kHz."""
    y = highshelf(x, 1681.0, 4.0, 0.707)
    return biquad(y, "hp", 38.0, 0.5)


def perceived_level_db(x, win=0.05):
    """Max K-weighted RMS over a sliding window (dB). Robust for short SFX."""
    m = mono(x)
    k = k_weight(np.concatenate([m, np.zeros(secs(0.02))]))
    w = max(8, min(len(k), secs(win)))
    p = signal.convolve(k * k, np.ones(w) / w, mode="full")
    return float(10.0 * np.log10(np.max(p) + 1e-20))


def finalize_family(sounds, peak_dbfs=-3.0, fade_out=0.004, fade_in=0.0003):
    """Equal perceived level across variants; loudest peak at peak_dbfs."""
    outs = []
    for x in sounds:
        x = np.asarray(x, dtype=float)
        x = x - np.mean(x, axis=0)  # DC
        x = fade(x, fade_in, fade_out)
        outs.append(x)
    levels = np.array([perceived_level_db(x) for x in outs])
    ref = float(np.median(levels))
    outs = [x * db2lin(ref - l) for x, l in zip(outs, levels)]
    pk = max(peak(x) for x in outs)
    g = db2lin(peak_dbfs) / pk
    return [x * g for x in outs]


def export_sfx_family(key, sounds, gain=1.0, bitrate=128, peak_dbfs=-3.0, category="sfx", extra=None,
                      fade_out=0.004, keep_wav=True, match=True):
    """Write <key>_<i>.mp3 (or <key>.mp3 when there is a single sound).
    Tails are trimmed (-60 dB re peak + 12 ms) before the fade-out."""
    bitrate = sfx_kbps(bitrate)
    sounds = [trim_silence_head(trim_silence_tail(x)) for x in sounds]
    if match:
        sounds = finalize_family(sounds, peak_dbfs, fade_out)
    else:
        sounds = [fade(np.asarray(x, float) - np.mean(x, axis=0), 0.0003, fade_out) for x in sounds]
        if peak_dbfs is not None:       # None = the caller already set the level
            sounds = [x * (db2lin(peak_dbfs) / max(peak(x), 1e-9)) for x in sounds]
    files, durs = [], []
    single = len(sounds) == 1
    for i, x in enumerate(sounds):
        name = f"{key}.mp3" if single else f"{key}_{i + 1}.mp3"
        aio.encode_mp3(x, os.path.join(aio.OUT_DIR, name), bitrate=bitrate)
        if keep_wav:
            aio.write_wav(os.path.join(aio.WAV_DIR, name.replace(".mp3", ".wav")), x)
        files.append(name)
        durs.append(round(len(x) / SR, 4))
    entry = {"file": files[0], "duration": durs[0], "gain": gain}
    if not single:
        entry["variants"] = files
        entry["durations"] = durs
    if extra:
        entry.update(extra)
    _write_meta(category, key, entry)
    return sounds


def export_loop(key, loop_audio, gain=1.0, bitrate=128, category="sfx", extra=None, stereo_out=None, keep_wav=True):
    """Seamless loop: file = [last 0.25 s][loop][first 0.25 s]."""
    x = np.asarray(loop_audio, dtype=float)
    if category == "sfx":
        bitrate = sfx_kbps(bitrate)
    elif category == "ambience":
        bitrate = aio.AMBIENCE_KBPS
    if stereo_out is True:
        x = stereo(x)
    elif stereo_out is False:
        x = mono(x)
    T = len(x) / SR
    g = loop_with_guards(x, GUARD)
    name = f"{key}.mp3"
    aio.encode_mp3(g, os.path.join(aio.OUT_DIR, name), bitrate=bitrate)
    if keep_wav:
        aio.write_wav(os.path.join(aio.WAV_DIR, f"{key}.wav"), g)
    entry = {"file": name, "duration": round(len(g) / SR, 5), "loop": {"start": GUARD, "end": round(GUARD + T, 6)}, "gain": gain}
    if extra:
        entry.update(extra)
    _write_meta(category, key, entry)
    return g


def export_oneshot(key, x, gain=1.0, bitrate=None, category="music", extra=None, keep_wav=True):
    bitrate = bitrate or aio.MUSIC_KBPS
    name = f"{key}.mp3"
    aio.encode_mp3(x, os.path.join(aio.OUT_DIR, name), bitrate=bitrate)
    if keep_wav:
        aio.write_wav(os.path.join(aio.WAV_DIR, f"{key}.wav"), x)
    entry = {"file": name, "duration": round(len(x) / SR, 4), "gain": gain}
    if extra:
        entry.update(extra)
    _write_meta(category, key, entry)
    return x


def write_meta(category, key, entry):
    _write_meta(category, key, entry)


def build_manifest():
    man = {"version": 1, "sampleRate": SR, "format": "mp3",
           "notes": "Loop files are [0.25 s pre-roll][loop][0.25 s post-roll]; play with loopStart/loopEnd from 'loop' "
                    "(a constant decoder offset below 0.25 s does not break the loop). Music ships as full mixes only. "
                    "Families list their takes in 'variants' (file names) with parallel 'durations'; voices also carry "
                    "'text', 'speaker' (of the first take) and a parallel 'speakers' array. Extra hints: music loops "
                    "'lp500Lufs' (loudness when low-passed at 500 Hz); stingers 'momentaryMaxLufs' and, for sting_playball, "
                    "'cue' (seconds to the final downbeat); radio_changa 'radioFilter' (suggested band-pass for a distant car "
                    "radio); alarma_carro 'oneShotSafe' with 'audibleFrom'/'audibleTo' (the file starts and ends in silence); "
                    "amb_barrio_tarde 'events' (times of the birds, dogs, motorcycle, children).",
           "music": {}, "sfx": {}, "voices": {}, "ambience": {}}
    missing = []
    for path in sorted(glob.glob(os.path.join(META_DIR, "*.json"))):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        entry = m["entry"]
        files = [entry.get("file")] + list(entry.get("variants", []) if isinstance(entry.get("variants"), list) else [])
        flat = []
        for fl in files:
            if isinstance(fl, dict):
                flat.append(fl.get("file"))
            elif fl:
                flat.append(fl)
        entry.pop("stems", None)        # stems are not shipped
        ok = all(os.path.exists(os.path.join(aio.OUT_DIR, fl)) for fl in flat)
        if not ok:
            missing.append(m["key"])
            continue
        man[m["category"]][m["key"]] = entry
    aio.save_json(os.path.join(aio.OUT_DIR, "manifest.json"), man)
    return man, missing
