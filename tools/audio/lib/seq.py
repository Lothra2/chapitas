"""Offline sequencer + stem mixer + mastering for the Chapitas music.

A Song owns Tracks; each Track belongs to a stem ("drums", "bass", "music",
"perc").  Tracks can send to shared effects ("room", "plate", "hall", "delay")
which are rendered per stem, so every stem carries its own ambience and the
stems add up exactly to the full mix.  Master dynamics are computed on the sum
and applied as one common gain curve to every stem (linked), which keeps
`sum(stems) == mix` after mastering.
"""
from __future__ import annotations

import os
import re
import zlib

import numpy as np

from . import aio, analysis, registry
from .dsp import (SR, rng, secs, stereo, mono, mix_into, pan as pan_fn, db2lin, lin2db, hp, lp, eq, reverb, delay_fx,
                  compressor_gain, limiter_gain, wrap_tail, periodic_process, loop_with_guards, saturate, true_peak_db,
                  note as note_num, peak, fade)

STEMS = ("drums", "bass", "music", "perc")


def parse(spec: str):
    """'B4:0 D5:2:1.5 F#4+A4:6:2:0.8' -> [(midis, step, len, vel), ...]
    Tokens are note[+note...]:step[:len[:vel]]. '|' advances one bar (16 steps)."""
    out = []
    base = 0.0
    for tok in spec.replace("\n", " ").split():
        if tok == "|":
            base += 16.0
            continue
        parts = tok.split(":")
        midis = tuple(note_num(p) for p in parts[0].split("+"))
        step = float(parts[1]) + base
        ln = float(parts[2]) if len(parts) > 2 and parts[2] != "" else 1.0
        vel = float(parts[3]) if len(parts) > 3 else 1.0
        out.append((midis, step, ln, vel))
    return out


def steps(pattern: str):
    """'x..x..x.' -> [(step, vel)], X=accent 1.0, x=0.8, o=0.55, -=0.35 ghost"""
    lv = {"X": 1.0, "x": 0.8, "o": 0.55, "-": 0.35}
    pat = pattern.replace(" ", "").replace("|", "")
    return [(i, lv[c]) for i, c in enumerate(pat) if c in lv]


class Track:
    def __init__(self, song, name, stem, gain_db=0.0, pan=0.0, sends=None, fx=None, h_vel=0.05, h_ms=0.0):
        self.song, self.name, self.stem = song, name, stem
        self.gain = float(db2lin(gain_db))
        self.pan = pan
        self.sends = sends or {}
        self.fx = fx
        self.h_vel, self.h_ms = h_vel, h_ms
        self.buf = np.zeros((song.n, 2))
        self.rng = rng(zlib.crc32(f"{song.name}/{name}".encode()))
        self.events = []  # (time_s, vel) for analysis

    def hit(self, x, bar, step=0.0, vel=1.0, pan=None, ms=0.0, human=True):
        """Place an already rendered sound at bar (0-based) + step (16ths)."""
        t = self.song.pos(bar, step) + ms / 1000.0
        v = vel
        if human:
            if self.h_ms:
                t += float(np.clip(self.rng.normal(0, self.h_ms), -2.5 * self.h_ms, 2.5 * self.h_ms)) / 1000.0
            if self.h_vel:
                v *= float(np.clip(1.0 + self.rng.normal(0, self.h_vel), 0.6, 1.25))
        if t < 0:               # pickups before bar 0 wrap to the loop end; one-shots just start at 0
            t = t + self.song.loop_s if self.song.loop else 0.0
        x = np.asarray(x)
        p = self.pan if pan is None else pan
        if x.ndim == 1:
            x = pan_fn(x, p)
        elif p:
            g = np.array([min(1.0, 1.0 - p), min(1.0, 1.0 + p)])
            x = x * g
        mix_into(self.buf, x, secs(t), v)
        self.events.append((t, v))

    def play(self, inst, spec, bar=0, transpose=0, vel=1.0, len_scale=1.0, strum_ms=0.0, **kw):
        """Play a parsed note spec with an instrument function."""
        for midis, st, ln, v in (parse(spec) if isinstance(spec, str) else spec):
            if isinstance(midis, str):
                midis = tuple(note_num(p) for p in midis.split("+"))
            elif isinstance(midis, (int, np.integer)):
                midis = (int(midis),)
            dur = ln * self.song.step_s * len_scale
            for i, m in enumerate(midis):
                x = inst(m + transpose, dur, v * vel, **kw)
                self.hit(x, bar, st, 1.0, ms=i * strum_ms)

    def render(self):
        y = self.buf
        if self.fx is not None:
            y = self.fx(y)
        return y * self.gain


class Song:
    def __init__(self, name, bpm, bars, seed=0, tail=6.0, loop=True):
        self.name, self.bpm, self.bars, self.loop = name, float(bpm), int(bars), loop
        self.beat_s = 60.0 / bpm
        self.bar_s = 4.0 * self.beat_s
        self.step_s = self.bar_s / 16.0
        self.loop_s = bars * self.bar_s
        self.n_loop = int(round(self.loop_s * SR))
        self.n = self.n_loop + secs(tail)
        self.tracks = []
        self.seed = seed
        self.fx_params = {
            "room": dict(t60=0.45, predelay=0.004, damp_hz=5500.0, size="room", seed=11, hp_hz=220.0),
            "plate": dict(t60=1.15, predelay=0.010, damp_hz=7000.0, size="plate", seed=12, hp_hz=320.0),
            "hall": dict(t60=1.9, predelay=0.022, damp_hz=5200.0, size="hall", seed=13, hp_hz=260.0),
        }
        self.delay_params = dict(time_s=self.beat_s * 0.75, feedback=0.36, repeats=6, lp_hz=3800.0, hp_hz=350.0)

    def pos(self, bar, step=0.0):
        return bar * self.bar_s + step * self.step_s

    def track(self, name, stem, **kw) -> Track:
        t = Track(self, name, stem, **kw)
        self.tracks.append(t)
        return t

    # ------------------------------------------------------------------
    def render_stems(self, stem_fx=None, verbose=False):
        """Returns dict stem -> stereo array of length n_loop (tails wrapped
        when looping) or n (one-shots)."""
        stems = {}
        for stem in STEMS:
            trs = [t for t in self.tracks if t.stem == stem]
            if not trs:
                continue
            dry = np.zeros((self.n, 2))
            sends = {}
            for t in trs:
                y = t.render()
                if verbose:
                    lv = registry.k_weight(y[: self.n_loop].mean(axis=1))
                    act = np.abs(y[: self.n_loop]).max(axis=1) > 1e-4
                    print(f"    {stem:5s} {t.name:10s} Kw-rms {10 * np.log10(np.mean(lv ** 2) + 1e-20):6.1f} dB  "
                          f"peak {lin2db(peak(y)):6.1f} dB  active {100 * act.mean():3.0f}%  n={len(t.events)}")
                dry += y
                for fxname, db in t.sends.items():
                    sends.setdefault(fxname, np.zeros((self.n, 2)))
                    sends[fxname] += y * db2lin(db)
            out = dry
            for fxname, sb in sends.items():
                if fxname == "delay":
                    wet = delay_fx(sb, **self.delay_params)
                    # a touch of hall on the echoes
                else:
                    wet = reverb(sb, **self.fx_params[fxname])
                if len(wet) > len(out):
                    out = np.concatenate([out, np.zeros((len(wet) - len(out), 2))], axis=0)
                out[: len(wet)] += wet
            if self.loop:
                out = wrap_tail(out, self.n_loop)
            if stem_fx and stem in stem_fx:
                fn = stem_fx[stem]
                out = periodic_process(out, fn) if self.loop else fn(out)
            stems[stem] = out
            if verbose:
                lv = registry.k_weight(out.mean(axis=1))
                print(f"  stem {stem}: peak {lin2db(peak(out)):.1f} dB  Kw-rms {10 * np.log10(np.mean(lv ** 2) + 1e-20):.1f} dB")
        if not self.loop:
            n = max(len(v) for v in stems.values())
            stems = {k: np.concatenate([v, np.zeros((n - len(v), 2))], axis=0) for k, v in stems.items()}
        return stems


def momentary_max_lufs(x, win=0.4):
    """Loudest 400 ms window, K-weighted (BS.1770 style, both channels summed)."""
    xs = stereo(x)
    p = registry.k_weight(xs[:, 0]) ** 2 + registry.k_weight(xs[:, 1]) ** 2
    w = min(len(p), secs(win))
    c = np.cumsum(np.concatenate([[0.0], p]))
    ms = (c[w:] - c[:-w]) / w
    return float(-0.691 + 10.0 * np.log10(np.max(ms) + 1e-20))


# ----------------------------------------------------------------------------
# mastering (linked across stems)
# ----------------------------------------------------------------------------
def master_stems(stems, loop=True, target_lufs=-15.0, ceiling_db=-1.6, glue=True, master_eq=None,
                 glue_thresh=-14.0, verbose=True, target_momentary=None):
    """Common master chain applied identically to each stem.
    Returns (stems_mastered, mix, info)."""
    names = list(stems.keys())

    def lin(fn, x):
        return periodic_process(x, fn) if loop else fn(x)

    # 1. linear master EQ (same filter on every stem)
    def meq(x):
        y = hp(x, 27.0, 4)
        if master_eq:
            y = eq(y, master_eq)
        return y

    st = {k: lin(meq, v) for k, v in stems.items()}
    mix = sum(st.values())
    info = {}
    # 2. glue compression: one gain curve from the mix
    if glue:
        ref = mix / (peak(mix) + 1e-12) * db2lin(-3.0)
        def gfn(x):
            return compressor_gain(x, thresh_db=glue_thresh, ratio=2.0, attack=0.030, release=0.22, knee_db=8.0, rms_win=0.01)
        g = periodic_process(ref, lambda x: np.stack([gfn(x)] * 2, axis=1))[:, 0] if loop else gfn(ref)
        info["glue_gr_db_max"] = float(-lin2db(g.min()))
        info["glue_gr_db_mean"] = float(-np.mean(lin2db(g)))
        st = {k: v * g[:, None] for k, v in st.items()}
        mix = sum(st.values())
    # 3. loudness
    if target_momentary is not None:    # one-shots: level by the loudest 400 ms, not by the tail-diluted average
        gain = db2lin(target_momentary - momentary_max_lufs(mix))
    else:
        m = aio.measure(loop_with_guards(mix, 3.0) if loop else mix)
        gain = db2lin(target_lufs - m["lufs"])
    st = {k: v * gain for k, v in st.items()}
    mix = mix * gain
    info["pre_limit_peak_db"] = float(lin2db(peak(mix)))
    # 4. limiter: one gain curve from the mix
    def lfn(x):
        return limiter_gain(x, ceiling_db=ceiling_db, lookahead=0.003, release=0.06)
    g = periodic_process(mix, lambda x: np.stack([lfn(x)] * 2, axis=1))[:, 0] if loop else lfn(mix)
    info["limit_gr_db_max"] = float(-lin2db(g.min()))
    info["limit_active_pct"] = float(100.0 * np.mean(g < 0.999))
    st = {k: v * g[:, None] for k, v in st.items()}
    mix = sum(st.values())
    info["true_peak_db"] = true_peak_db(mix)
    info["lufs_pre_encode"] = aio.measure(loop_with_guards(mix, 3.0) if loop else mix)["lufs"]
    if verbose:
        print("  master:", {k: round(v, 2) for k, v in info.items()})
    return st, mix, info


def export_music(key, stems, bpm, bars, key_name, loop=True, target_lufs=-15.0, stems_out=None, sections=None,
                 master_eq=None, glue=True, gain=1.0, glue_thresh=-14.0, zoom_bars=(8,), extra=None, verbose=True,
                 ceiling_db=-1.6, bitrate=None, target_momentary=None, tail_floor_db=-58.0):
    """Master, encode (CBR stereo), verify loudness/true-peak on the MP3,
    write analysis images + sidecar.  Only the full mix is shipped; stems_out
    lists stems that are additionally written to tools/audio/stems/ (same
    length and loop points, sum to the mix) for reference and analysis."""
    bitrate = bitrate or aio.MUSIC_KBPS
    st, mix, info = master_stems(stems, loop=loop, target_lufs=target_lufs, glue=glue, master_eq=master_eq,
                                 glue_thresh=glue_thresh, verbose=verbose, ceiling_db=ceiling_db,
                                 target_momentary=target_momentary)
    if not loop:                        # one-shots: cut the silent tail, short fade-out
        env = np.abs(mix).max(axis=1)
        idx = np.nonzero(env > db2lin(tail_floor_db))[0]
        end = min(len(mix), (int(idx[-1]) if len(idx) else 0) + secs(0.05))
        w = np.ones(end)
        fo = min(end, secs(0.12))
        w[end - fo:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo)))
        mix = mix[:end] * w[:, None]
        st = {k: v[:end] * w[:, None] for k, v in st.items()}
        info["momentary_max_lufs"] = momentary_max_lufs(mix)
    name = f"{key}.mp3"
    out_path = os.path.join(aio.OUT_DIR, name)
    trim = 1.0
    for attempt in range(4):
        payload = loop_with_guards(mix * trim, registry.GUARD) if loop else mix * trim
        aio.encode_mp3(payload, out_path, bitrate=bitrate, channels=2)
        m = aio.measure(out_path)
        if m["true_peak"] <= -1.0:
            break
        trim *= db2lin(-1.05 - m["true_peak"])
    info["mp3"] = m
    info["trim_db"] = float(lin2db(trim))
    T = len(mix) / SR
    entry = {"file": name, "duration": round(len(payload) / SR, 5), "gain": gain, "bpm": bpm, "key": key_name}
    if loop:
        entry["bars"] = bars
        entry["loop"] = {"start": registry.GUARD, "end": round(registry.GUARD + T, 6)}
    entry["lufs"] = m["lufs"]
    entry["truePeak"] = m["true_peak"]
    # the game low-passes the music (~500 Hz) for tense moments: report how loud that version is
    lpm = lp(mix * trim, 500.0, 2)
    info["lp500_lufs"] = aio.measure(loop_with_guards(lpm, 3.0) if loop else lpm)["lufs"]
    if loop:
        entry["lp500Lufs"] = info["lp500_lufs"]
    else:
        entry["momentaryMaxLufs"] = round(momentary_max_lufs(mix * trim), 1)
    stem_info = {}
    if stems_out:
        for s in stems_out:
            sname = f"{key}_{s}.mp3"
            sp = loop_with_guards(st[s] * trim, registry.GUARD) if loop else st[s] * trim
            aio.encode_mp3(sp, os.path.join(aio.STEM_DIR, sname), bitrate=bitrate, channels=2)
            sm = aio.measure(os.path.join(aio.STEM_DIR, sname))
            sm["file"] = sname
            stem_info[s] = sm
            aio.write_wav(os.path.join(aio.WAV_DIR, sname.replace(".mp3", ".wav")), sp)
    if extra:
        entry.update(extra)
    registry.write_meta("music", key, entry)
    aio.write_wav(os.path.join(aio.WAV_DIR, f"{key}.wav"), payload)
    # ---------------- analysis ----------------
    off = registry.GUARD if loop else 0.0
    analysis.plot_music(payload, os.path.join(aio.ANA_DIR, f"music_{key}_spec.png"), key, bpm=bpm,
                        bars=bars if loop else None, loop_offset=off, sections=sections)
    if loop:
        seam = analysis.plot_seam(payload, os.path.join(aio.ANA_DIR, f"music_{key}_seam.png"), key,
                                  registry.GUARD, registry.GUARD + T)
        info["seam_max_diff"] = seam
        for zb in zoom_bars:
            if zb < bars - 1:
                analysis.plot_bars_zoom(payload, os.path.join(aio.ANA_DIR, f"music_{key}_bars{zb + 1}.png"), key, bpm, zb, 2, off)
    info["bands"] = analysis.band_shares(mix)
    info["tilt_db_oct"] = analysis.spectral_tilt_db_per_oct(mix)
    info["stems"] = stem_info
    info["duration"] = entry["duration"]
    aio.save_json(os.path.join(aio.ANA_DIR, f"music_{key}_stats.json"), info)
    if verbose:
        print(f"  {key}: {m}  bands={ {k: round(v, 1) for k, v in info['bands'].items()} } tilt={info['tilt_db_oct']:.2f} dB/oct")
    return st, mix, info
