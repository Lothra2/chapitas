"""radio_changa - what the cars in the street are blasting.  Caracas "changa
tuki" / raptor-house spirit: hard four-on-the-floor, off-beat bass and open
hat, tribal toms, parallel minor rave stabs, a hoover lead, sirens and a
snare-roll breakdown.  A minor, 135 bpm, 32 bars, full mix.

Form (8-bar sections):
   1  Groove   drums + off-beat bass + tribal toms, stabs from bar 5      | Am | Am | F | G | Am | Am | F | Em |
   9  Riff     hoover lead over the stabs, 16th-note arpeggio answers
  17  Break    kick out: pad, echoing stabs, sirens, snare roll -> kick build (4ths, 8ths, 16ths), gap
  25  Drop     everything, lead in octaves, air horn; tom fill back to the top

The game is expected to band-limit it at runtime when it should sound like a
car radio down the street (manifest hint "radioFilter").
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import synths as S, drums as D
from lib.dsp import SR, saturate, db2lin
from lib.kit import STEM_FX
from lib.seq import Song, export_music

BPM, BARS, KEY = 135, 32, "A minor"
SECTIONS = [(0, "Groove"), (8, "Riff"), (16, "Break"), (24, "Drop")]
PROG = ["Am", "Am", "F", "G", "Am", "Am", "F", "Em"]
ROOT = {"Am": "A1", "F": "F1", "G": "G1", "Em": "E1"}
PADS = {"Am": "A3+C4+E4", "F": "A3+C4+F4", "G": "G3+B3+D4", "Em": "G3+B3+E4"}
ARP = {"Am": ["A4", "C5", "E5", "A5", "E5", "C5"], "F": ["A4", "C5", "F5", "A5", "F5", "C5"],
       "G": ["G4", "B4", "D5", "G5", "D5", "B4"], "Em": ["G4", "B4", "E5", "G5", "E5", "B4"]}
# one key = one whole minor chord (sampled-chord rave stab); only keys whose chord is diatonic: A (Am), D (Dm), E (Em)
STAB = {
    "Am": ["A4:0 A4:3 A4:6 E5:9 D5:12 A4:14", "A4:0 A4:3 A4:6 D5:9 E5:12 E5:14"],
    "F": ["A4:0 A4:3 D5:6 D5:9 A4:12 D5:14"],
    "G": ["E5:0 E5:3 D5:6 D5:9 E5:12 D5:14"],
    "Em": ["E5:0 E5:3 E5:6 E5:8:1:0.8 E5:10:1:0.85 E5:12:1:0.9 E5:13:1:0.9 E5:14:1:0.95 E5:15:1:1.0"],
}
LEAD = [   # hoover riff, two-bar question / answer
    "A4:0:7 C5:8:3 E5:11:5", "E5:0:3 D5:3:3 C5:6:2 A4:8:7",
    "A4:0:7 C5:8:3 F5:11:5", "D5:0:3 B4:3:3 G4:6:2 B4:8:7",
    "A4:0:7 C5:8:3 E5:11:5", "A5:0:3 G5:3:3 E5:6:2 C5:8:7",
    "A4:0:7 C5:8:3 F5:11:5", "E5:0:6 G5:6:2 E5:8:7",
]
TOMS = [[(3, 2, 0.8), (6, 1, 0.9), (7, 1, 0.6), (10, 2, 0.8), (13, 0, 0.9), (14, 0, 0.7)],
        [(2, 2, 0.7), (3, 2, 0.8), (6, 1, 0.9), (9, 0, 0.8), (10, 2, 0.8), (12, 1, 0.7), (14, 0, 0.9), (15, 0, 0.7)]]
TOM_F = (110.0, 146.8, 164.8)       # A2, D3, E3


def build(verbose=True):
    s = Song("radio_changa", BPM, BARS, seed=404)
    n = s.n
    t = np.arange(n) / SR
    pump = 1.0 - 0.6 * np.exp(-np.mod(t, s.beat_s) / 0.085)          # kick ducking ("pumping") for the sustained parts
    ducked = lambda x: x * pump[: len(x), None]

    kick = s.track("kick", "drums", gain_db=0.0, h_vel=0.01)
    clap = s.track("clap", "drums", gain_db=-3.0, sends={"plate": -13.0, "room": -12.0}, h_vel=0.04, h_ms=0.8)
    snare = s.track("snare", "drums", gain_db=-5.0, sends={"plate": -14.0, "room": -12.0}, h_vel=0.03)
    hat = s.track("hat", "drums", gain_db=-8.5, pan=0.2, h_vel=0.10, h_ms=1.0)
    ohat = s.track("ohat", "drums", gain_db=-6.5, pan=-0.15, sends={"room": -16.0}, h_vel=0.05)
    crash = s.track("crash", "drums", gain_db=-9.0, sends={"hall": -12.0}, h_vel=0.0)
    toms = s.track("toms", "perc", gain_db=-7.0, pan=0.1, sends={"room": -10.0}, h_vel=0.06, h_ms=2.0)
    conga = s.track("conga", "perc", gain_db=-6.0, pan=0.35, sends={"room": -12.0}, h_vel=0.08, h_ms=2.0)
    shaker = s.track("shaker", "perc", gain_db=-11.0, pan=-0.35, h_vel=0.10, h_ms=2.0)
    bell = s.track("bell", "perc", gain_db=-11.0, pan=-0.4, sends={"room": -14.0}, h_vel=0.06, h_ms=1.5)
    fx = s.track("fx", "perc", gain_db=-8.0, sends={"hall": -9.0, "delay": -12.0}, h_vel=0.0)
    bass = s.track("bass", "bass", gain_db=-6.5, h_vel=0.02)
    stab = s.track("stab", "music", gain_db=-2.5, sends={"plate": -10.0, "delay": -13.0, "hall": -15.0}, h_vel=0.03, h_ms=1.0)
    hoov = s.track("hoover", "music", gain_db=-8.5, sends={"hall": -11.0, "delay": -15.0}, h_vel=0.02, fx=ducked)
    hoov8 = s.track("hoover8", "music", gain_db=-13.0, sends={"hall": -11.0}, h_vel=0.02, fx=ducked)
    arp = s.track("arp", "music", gain_db=-5.0, pan=0.25, sends={"delay": -9.0, "plate": -12.0}, h_vel=0.05, h_ms=1.0)
    pad = s.track("pad", "music", gain_db=-10.0, sends={"hall": -8.0}, h_vel=0.0, fx=ducked)

    K = lambda i: D.kick(seed=i % 3, f_end=50.0, f_start=190.0, sweep=0.045, tau=0.13, click=0.75, drive=10.0, dur=0.33)
    T = lambda i, which: D.tom(seed=i % 3, f0=TOM_F[which], dur=0.32, tau=0.10)

    for bar in range(BARS):
        sec, k = divmod(bar, 8)
        ch = PROG[k]
        brk = sec == 2
        quiet = brk and k < 4               # no kick, no bass
        build_up = brk and k >= 4
        # ---------------- kick ----------------
        if not brk:
            for st in (0, 4, 8, 12):
                kick.hit(K(bar + st), bar, st, 1.0)
            if k == 7 and sec != 3:
                kick.hit(K(bar), bar, 14, 0.8)
        elif build_up:
            pat = {4: (0, 4, 8, 12), 5: (0, 4, 8, 12), 6: tuple(range(0, 16, 2)), 7: tuple(range(0, 12))}[k]
            for i, st in enumerate(pat):
                kick.hit(K(bar + st), bar, st, (0.7 + 0.05 * (k - 4)) * (0.8 + 0.2 * i / len(pat)))
        # ---------------- claps / hats ----------------
        if not (brk and k == 7):
            for st in (4, 12):
                clap.hit(D.clap(seed=(bar + st) % 4, fc=1600.0), bar, st, 1.0 if not quiet else 0.8)
        if not quiet and not (brk and k == 7):
            for st in range(16):
                hat.hit(D.hat(seed=(bar * 16 + st) % 5), bar, st, 0.85 if st % 4 == 2 else (0.5 if st % 2 == 0 else 0.3))
            for st in (2, 6, 10, 14):
                ohat.hit(D.hat(seed=(bar + st) % 3, open_=True, tau=0.075, dur=0.2), bar, st, 0.9)
        # ---------------- bass: off-beat ----------------
        if not brk:
            r = ROOT[ch]
            spec = " ".join(f"{r}:{st}:1.7" for st in (2, 6, 10, 14))
            if k in (3, 7):
                spec = " ".join(f"{r}:{st}:1.7" for st in (2, 6, 10)) + f" {r}:13:1:0.85 {r}:14:1.2"
            bass.play(S.bass, spec, bar, transpose=12, kind="saw", bright=0.55)
        elif build_up and k < 7:
            r = ROOT[ch]
            bass.play(S.bass, " ".join(f"{r}:{st}:1.7:{0.8 + 0.05 * (k - 4)}" for st in (2, 6, 10, 14)), bar, transpose=12, kind="saw", bright=0.5)
        # ---------------- tribal percussion ----------------
        if not quiet:
            for st, which, v in TOMS[bar % 2]:
                if brk and k == 7 and st >= 12:
                    continue
                toms.hit(T(bar + st, which), bar, st, v, pan=(-0.35, 0.0, 0.35)[which])
        if not brk:
            for st, kind, v in ((1, "tip", 0.4), (5, "slap", 0.8), (7, "open", 0.75), (9, "tip", 0.4), (13, "slap", 0.8), (15, "open", 0.8)):
                conga.hit(D.conga(seed=(bar + st) % 3, f0=220.0, kind=kind), bar, st, v)
        if not (brk and k == 7):
            for st in range(16):
                shaker.hit(D.shaker(seed=(bar * 16 + st) % 7, accent=st % 4 == 2), bar, st, 0.8 if st % 4 == 2 else 0.5, ms=-5.0)
        if sec in (1, 3):
            for st in (0, 3, 6, 8, 11, 14):
                bell.hit(D.cowbell(seed=st % 3, f0=660.0, open_=st in (0, 8)), bar, st, 0.9 if st in (0, 8) else 0.7)
        # ---------------- stabs ----------------
        if (sec == 0 and k >= 4) or sec in (1, 3):
            v = STAB[ch]
            stab.play(S.rave_stab, v[(k // 4) % len(v)] if ch != "Am" else v[k % 2], bar, len_scale=1.25, seed=1)
        elif brk and k in (0, 2):
            stab.play(S.rave_stab, "A4:0:2" if k == 0 else "E5:0:2", bar, seed=1)
        elif build_up:
            if k < 7:
                stab.play(S.rave_stab, " ".join(f"A4:{st}:1:{0.6 + 0.06 * (k - 4)}" for st in (0, 3, 6, 9, 12, 14)), bar, seed=1)
            else:
                stab.play(S.rave_stab, " ".join(f"E5:{st}:1:{0.7 + 0.025 * st}" for st in range(0, 12)), bar, len_scale=0.8, seed=1)
        # ---------------- hoover lead + arpeggio ----------------
        if sec in (1, 3):
            hoov.play(S.hoover, LEAD[k], bar, seed=1, sweep=-5.0 if k % 2 == 0 else 3.0)
            if sec == 3:
                hoov8.play(S.hoover, LEAD[k], bar, transpose=12, seed=2, sweep=-7.0)
            if k % 2 == 1 or sec == 3:
                notes = ARP[ch]
                rng_ = range(8, 16) if (sec == 1) else range(16)
                arp.play(S.pluck, " ".join(f"{notes[st % 6]}:{st}:0.9:{0.9 if st % 4 == 0 else 0.65}" for st in rng_), bar, bright=0.9)
        # ---------------- break: pad ----------------
        if brk:
            pad.play(S.pad, f"{PADS[ch]}:0:16", bar, bright=0.35 + 0.08 * k, seed=k)
        # ---------------- crashes ----------------
        if k == 0 and not brk:
            crash.hit(D.crash(seed=sec), bar, 0, 1.0 if sec == 3 else 0.8, human=False)

    # ---------------- sirens, rolls, transitions ----------------
    fx.hit(S.dub_siren(0.5, 700.0, 1500.0, 9.0), 16, 8, 0.45)
    fx.hit(S.dub_siren(0.5, 800.0, 1700.0, 11.0), 17, 8, 0.45)
    fx.hit(S.siren_rise(s.bar_s * 2.0, 480.0, 1500.0, seed=1), 18, 0, 0.55)
    snare.hit(D.roll(D.snare, 24, s.bar_s * 2.0, v0=0.12, v1=0.85, accel=0.6, seed=3), 18, 0, 0.9, human=False)
    snare.hit(D.roll(D.snare, 32, s.bar_s * 1.72, v0=0.3, v1=1.0, accel=0.25, seed=6), 22, 0, 1.0, human=False)
    fx.hit(S.riser(s.bar_s * 4.0 - s.beat_s, seed=2), 20, 0, 0.8)
    fx.hit(S.siren_rise(s.bar_s * 1.7, 600.0, 2100.0, seed=2, wobble=9.0), 22, 0, 0.5)
    fx.hit(S.airhorn(seed=5, pattern="triple", base_midi=69.0), 23, 12, 0.7)          # in the gap (A + C#-ish: dominant colour before the drop)
    fx.hit(S.impact(seed=2), 24, 0, 0.9)
    fx.hit(S.airhorn(seed=6, pattern="short", base_midi=67.0), 27, 14, 0.45)           # G + B over the G bar
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=3), 7, 8, 0.8)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=4), 15, 8, 0.8)
    fx.hit(S.zap(0.2), 11, 14, 0.4)
    fx.hit(S.zap(0.2), 27, 6, 0.4)
    # last bar: tom run + snare into the top
    for st, which, v in ((8, 2, 0.8), (9, 2, 0.7), (10, 1, 0.85), (11, 1, 0.75), (12, 0, 0.9), (13, 0, 0.8), (14, 0, 0.95), (15, 0, 1.0)):
        toms.hit(T(st, which), 31, st, v, pan=(-0.35, 0.0, 0.35)[which])
    for st, v in ((12, 0.6), (13, 0.7), (14, 0.85), (15, 1.0)):
        snare.hit(D.snare(seed=st % 4), 31, st, v)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=5), 31, 8, 0.8)

    def drum_bus(x):            # rawer than the reggaeton kit: harder clip
        return saturate(STEM_FX["drums"](x), 2.5, "tanh", oversample=2, makeup=False)

    stems = s.render_stems({"drums": drum_bus, "bass": STEM_FX["bass"], "music": STEM_FX["music"], "perc": STEM_FX["perc"]}, verbose=verbose)
    return s, stems


def main():
    s, stems = build()
    export_music("radio_changa", stems, BPM, BARS, KEY, loop=True, stems_out=["drums", "bass", "music", "perc"],
                 sections=SECTIONS, zoom_bars=(8, 22), extra={"radioFilter": {"highpass": 280, "lowpass": 3400}})
    return stems


if __name__ == "__main__":
    import time
    t0 = time.time()
    main()
    from lib import registry
    registry.build_manifest()
    print("done in %.1fs" % (time.time() - t0))
