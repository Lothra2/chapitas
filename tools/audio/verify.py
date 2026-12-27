"""Checks the shipped audio folder against the contract.  Nobody can listen to
these files in the build environment, so everything is measured:

  * manifest.json parses; every referenced file exists; no orphan files; total size <= 14 MB,
    and the jukebox songs, which are fetched one at a time, <= 34 MB
  * container facts (ffprobe): MP3, 44.1 kHz, channel count and bitrate per category, duration = manifest
  * music loops: integrated loudness -15 +-1 LUFS, true peak <= -1 dBTP, and the decoded MP3 is
    periodic over the loop (pre-roll == end of loop, post-roll == start of loop, wrap is continuous)
  * jukebox songs: loudness, peak, no dead air at either end, a beat every 0.3 to 0.9 s from start to end
  * stingers: true peak, loudest 400 ms
  * sfx / voices: mono (stereo for cine_, lento_ and gente_), peak, no leading silence, no trailing silence,
    voices near -16 LUFS (active part)

  python3 verify.py            prints a summary, writes analysis/verify_report.json, exit code 1 on failure
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, speech
from lib.dsp import SR, lin2db
from lib.seq import momentary_max_lufs

BUDGET_BYTES = 14 * 1024 * 1024
SONGS_BYTES = 34 * 1024 * 1024
EXPECT = {   # category -> (channels, allowed kbps)
    "music": (2, {aio.MUSIC_KBPS}),
    "ambience": (2, {aio.AMBIENCE_KBPS}),
    "sfx": (1, {aio.SFX_KBPS, aio.SFX_KBPS_BRIGHT}),
    "voices": (1, {aio.VOICE_KBPS}),
}
WIDE = ("cine_", "lento_", "gente_")     # effects made in stereo on purpose: the film, the slow motion and the crowd


def probe(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=codec_name,sample_rate,channels,bit_rate:format=duration", "-of", "json", path],
                       capture_output=True, text=True)
    j = json.loads(p.stdout)
    st = j["streams"][0]
    return {"codec": st["codec_name"], "sr": int(st["sample_rate"]), "ch": int(st["channels"]),
            "kbps": round(int(st["bit_rate"]) / 1000), "dur": float(j["format"]["duration"])}


def files_of(entry):
    v = entry.get("variants")
    return list(v) if isinstance(v, list) and v else [entry["file"]]


def edge_ms(x, thresh_db=-50.0):
    """Leading / trailing time below thresh (relative to the peak), in ms."""
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(axis=1)
    pk = a.max()
    idx = np.nonzero(a > pk * 10 ** (thresh_db / 20.0))[0]
    return 1000.0 * idx[0] / SR, 1000.0 * (len(a) - 1 - idx[-1]) / SR


def check_file(args):
    cat, key, name, entry, i = args
    path = os.path.join(aio.OUT_DIR, name)
    out = {"category": cat, "key": key, "file": name, "problems": []}
    bad = out["problems"].append
    pr = probe(path)
    out.update(pr)
    ch, rates = (2, {aio.AMBIENCE_KBPS}) if cat == "sfx" and key.startswith(WIDE) else EXPECT[cat]
    if pr["codec"] != "mp3":
        bad(f"codec {pr['codec']}")
    if pr["sr"] != SR:
        bad(f"sample rate {pr['sr']}")
    if pr["ch"] != ch:
        bad(f"{pr['ch']} channels, expected {ch}")
    if pr["kbps"] not in rates:
        bad(f"{pr['kbps']} kbps, expected {sorted(rates)}")
    durs = entry.get("durations")
    want = durs[i] if isinstance(durs, list) and durs else entry["duration"]
    x = aio.read_audio(path, SR, ch)
    out["decoded_s"] = round(len(x) / SR, 5)
    # a gapless-aware decoder returns exactly the samples that were encoded; the container itself is
    # rounded up to whole 26 ms frames plus the encoder padding
    if abs(len(x) / SR - want) > (0.08 if entry.get("cancion") else 0.002):
        bad(f"decodes to {len(x) / SR:.4f} s, manifest says {want}")
    if not -0.005 <= pr["dur"] - want <= 0.08:
        bad(f"container duration {pr['dur']:.3f} s, manifest says {want}")
    out["peak_db"] = round(float(lin2db(np.max(np.abs(x)))), 2)
    lead, trail = edge_ms(x)
    out["lead_ms"], out["trail_ms"] = round(lead, 1), round(trail, 1)
    loop = entry.get("loop")
    if loop:
        a, b = int(round(loop["start"] * SR)), int(round(loop["end"] * SR))
        g = a                                   # guard length
        if abs((b - a) / SR - (loop["end"] - loop["start"])) > 1e-4 or b + g > len(x) + 64:
            bad("loop points outside the file")
        else:
            xs = x if x.ndim == 2 else x[:, None]
            n = min(g, len(xs) - b)
            pre = xs[:g] - xs[b - g:b]              # pre-roll vs end of loop
            post = xs[b:b + n] - xs[a:a + n]        # post-roll vs start of loop
            ref = np.sqrt(np.mean(xs[a:b] ** 2)) + 1e-12
            out["loop_T"] = round((b - a) / SR, 6)
            out["preroll_err_db"] = round(float(lin2db(np.sqrt(np.mean(pre[1200:] ** 2)) / ref + 1e-9)), 1)
            out["postroll_err_db"] = round(float(lin2db(np.sqrt(np.mean(post[:n - 1200] ** 2)) / ref + 1e-9)), 1)
            # the wrap itself: sample step across the seam vs the usual sample-to-sample step
            d = np.abs(np.diff(xs[a:b], axis=0)).max(axis=1)
            step = float(np.abs(xs[a] - xs[b - 1]).max())
            out["seam_step_pct"] = round(float((d < step).mean() * 100.0), 1)
            # The guards are exact copies before encoding; after MP3 they differ by codec noise only
            # (about -15..-22 dB re the loop level at these bitrates).  A wrong loop length or a missing
            # guard would decorrelate them completely.
            def corr(u, v):
                u, v = u.ravel(), v.ravel()
                if max(np.std(u), np.std(v)) < 1e-6:        # both guards silent (the alarm one-shot/loop)
                    return 1.0
                return float(np.corrcoef(u, v)[0, 1])
            c_pre = corr(xs[1200:g], xs[b - g + 1200:b])
            c_post = corr(xs[b:b + n - 1200], xs[a:a + n - 1200])
            out["guard_corr"] = [round(c_pre, 4), round(c_post, 4)]
            if min(c_pre, c_post) < 0.9 or max(out["preroll_err_db"], out["postroll_err_db"]) > -11.0:
                bad(f"guards do not match the loop (corr {c_pre:.3f}/{c_post:.3f}, "
                    f"pre {out['preroll_err_db']} dB, post {out['postroll_err_db']} dB)")
            if out["seam_step_pct"] > 99.9:     # the step across the wrap must not stand out from ordinary sample steps
                bad("discontinuity at the loop seam")
    if cat == "music":
        m = aio.measure(path)
        out["lufs"], out["true_peak"] = m["lufs"], m["true_peak"]
        if m["true_peak"] > -1.0:
            bad(f"true peak {m['true_peak']} dBTP")
        if entry.get("cancion"):
            if abs(m["lufs"] + 15.0) > 1.0:
                bad(f"loudness {m['lufs']} LUFS")
            if lead > 400.0 or trail > 1200.0:
                bad(f"dead air: {lead:.0f} ms at the start, {trail:.0f} ms at the end")
            g = np.array(entry.get("golpes", []))
            d = np.diff(g)
            out["golpes"] = len(g)
            if len(g) < 60 or d.min() < 0.3 or d.max() > 0.9 or g[0] > 1.0 or g[-1] < pr["dur"] - 1.5:
                bad("the beat grid has holes")
        elif loop:
            if abs(m["lufs"] + 15.0) > 1.0:
                bad(f"loudness {m['lufs']} LUFS")
            if abs(m["lufs"] - entry.get("lufs", m["lufs"])) > 0.15:
                bad("manifest lufs differs from the file")
        else:
            out["momentary_max"] = round(momentary_max_lufs(x), 1)
            if not -13.0 <= out["momentary_max"] <= -10.0:
                bad(f"stinger loudest 400 ms {out['momentary_max']} LUFS")
            if lead > 15.0:
                bad(f"starts after {lead:.0f} ms")
    elif cat == "ambience":
        m = aio.measure(path)
        out["lufs"], out["true_peak"] = m["lufs"], m["true_peak"]
        if out["peak_db"] > -11.0:
            bad(f"peak {out['peak_db']} dBFS (should be near -12)")
    elif cat == "sfx":
        if out["peak_db"] > -2.0:
            bad(f"peak {out['peak_db']} dBFS")
        if not loop:
            dead_lead, _ = edge_ms(x, -70.0)        # whooshes fade in: only count real dead air
            _, dead_trail = edge_ms(x, -60.0)       # exports are trimmed at -60 dB re peak + 12 ms
            out["onset_ms"] = round(edge_ms(x, -20.0)[0], 1)
            if dead_lead > 8.0:
                bad(f"leading silence {dead_lead:.0f} ms")
            if dead_trail > 35.0:
                bad(f"trailing silence {dead_trail:.0f} ms")
    elif cat == "voices":
        mono = x if x.ndim == 1 else x.mean(axis=1)
        out["lufs_active"] = round(float(speech.active_lufs(mono)), 1)
        if abs(out["lufs_active"] + 16.0) > 1.5:
            bad(f"voice level {out['lufs_active']} LUFS")
        if out["peak_db"] > -0.8:
            bad(f"peak {out['peak_db']} dBFS")
        lead20, trail20 = edge_ms(mono, -30.0)
        out["lead_ms"], out["trail_ms"] = round(lead20, 1), round(trail20, 1)
        if lead20 > 21.0:
            bad(f"lead-in {lead20:.0f} ms")
        if trail20 > 200.0:
            bad(f"trailing silence {trail20:.0f} ms")
    return out


def main():
    man_path = os.path.join(aio.OUT_DIR, "manifest.json")
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    problems = []
    jobs, referenced = [], set()
    for cat in ("music", "sfx", "voices", "ambience"):
        for key, entry in man.get(cat, {}).items():
            names = files_of(entry)
            if entry.get("file") not in names:
                problems.append(f"{cat}.{key}: 'file' is not one of its variants")
            if isinstance(entry.get("variants"), list) and len(entry.get("durations", [])) != len(entry["variants"]):
                problems.append(f"{cat}.{key}: durations do not match variants")
            if cat == "voices":
                for fld in ("text", "speaker", "speakers", "event"):
                    if fld not in entry:
                        problems.append(f"voices.{key}: no '{fld}'")
                if len(entry.get("speakers", [])) != len(names):
                    problems.append(f"voices.{key}: speakers do not match variants")
            for i, name in enumerate(names):
                referenced.add(name)
                if not os.path.exists(os.path.join(aio.OUT_DIR, name)):
                    problems.append(f"{cat}.{key}: missing file {name}")
                else:
                    jobs.append((cat, key, name, entry, i))
    on_disk = {f for f in os.listdir(aio.OUT_DIR) if f.endswith(".mp3")}
    for f in sorted(on_disk - referenced):
        problems.append(f"orphan file not in the manifest: {f}")
    other = sorted(f for f in os.listdir(aio.OUT_DIR) if not f.endswith(".mp3") and f not in ("manifest.json", "CREDITS.md"))
    for f in other:
        problems.append(f"unexpected file in the audio folder: {f}")
    songs = {e["file"] for e in man["music"].values() if e.get("cancion")}
    size = lambda names: sum(os.path.getsize(os.path.join(aio.OUT_DIR, f)) for f in names)
    total, songs_total = size(set(os.listdir(aio.OUT_DIR)) - songs), size(songs)
    if total > BUDGET_BYTES:
        problems.append(f"folder is {total / 1048576:.2f} MB without the songs, budget is 14 MB")
    if songs_total > SONGS_BYTES:
        problems.append(f"the songs are {songs_total / 1048576:.2f} MB, budget is 34 MB")
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(check_file, jobs))
    for r in results:
        for p in r["problems"]:
            problems.append(f"{r['category']}.{r['key']} ({r['file']}): {p}")
    by_cat = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"files": 0, "bytes": 0, "seconds": 0.0})
        c["files"] += 1
        c["bytes"] += os.path.getsize(os.path.join(aio.OUT_DIR, r["file"]))
        c["seconds"] += r["dur"]
    report = {"total_bytes": total, "total_mb": round(total / 1048576, 3), "budget_mb": 14, "by_category": by_cat,
              "keys": {c: len(man.get(c, {})) for c in ("music", "sfx", "voices", "ambience")},
              "problems": problems, "files": results}
    aio.save_json(os.path.join(aio.ANA_DIR, "verify_report.json"), report)
    print(f"audio folder: {total / 1048576:.2f} MB of 14 MB, songs {songs_total / 1048576:.2f} MB of 34 MB, {len(results)} files, keys {report['keys']}")
    for c, v in by_cat.items():
        print(f"  {c:9s} {v['files']:4d} files  {v['bytes'] / 1048576:6.2f} MB  {v['seconds']:7.1f} s")
    for r in results:
        if r["category"] in ("music", "ambience"):
            extra = (f"loop T {r['loop_T']} s, guard corr {r['guard_corr'][0]}/{r['guard_corr'][1]}, seam step pct {r['seam_step_pct']}"
                     if "loop_T" in r else f"{r['golpes']} beats, starts at {r['lead_ms']} ms, ends {r['trail_ms']} ms early" if "golpes" in r
                     else f"loudest 400 ms {r.get('momentary_max')} LUFS, starts at {r['lead_ms']} ms")
            print(f"  {r['file']:24s} {r['dur']:8.3f} s  {r['lufs']:6.1f} LUFS  TP {r['true_peak']:5.1f}  {extra}")
    v = [r for r in results if r["category"] == "voices"]
    if v:
        print(f"  voices: level {min(r['lufs_active'] for r in v)} .. {max(r['lufs_active'] for r in v)} LUFS, "
              f"lead-in max {max(r['lead_ms'] for r in v)} ms, peak max {max(r['peak_db'] for r in v)} dBFS")
    sf_ = [r for r in results if r["category"] == "sfx"]
    if sf_:
        one = [r for r in sf_ if "loop_T" not in r]
        print(f"  sfx: peak max {max(r['peak_db'] for r in sf_)} dBFS; one-shots reach -20 dB re peak after "
              f"{min(r['onset_ms'] for r in one)}..{max(r['onset_ms'] for r in one)} ms")
    print("PROBLEMS: %d" % len(problems))
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
