"""duelo_a — main gameplay loop. Dembow in D minor, 94 bpm, 32 bars, sparse.

Form (8-bar phrases):
  A1  pizzicato ostinato (D-D-F head) over | Dm | Dm | Bb | A |
  A2  same + bell counter-melody
  B   | Gm | Gm | Dm | Dm | Gm | Gm | Bb | A | nylon-guitar arpeggios (bachata colour)
  A3  ostinato + synth-brass answers, fill back to the top
Stems: drums / bass / music / perc (extra percussion + FX for high intensity).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import synths as S, drums as D
from lib.dsp import hp, lp, peq, chorus, saturate, db2lin
from lib.kit import DembowKit, STEM_FX
from lib.seq import Song, export_music

BPM, BARS, KEY = 94, 32, "D minor"

# harmony per bar: (name, bass root, bass pattern variant)
A_PROG = ["Dm", "Dm", "Bb", "A", "Dm", "Dm", "Bb", "A"]
A2_PROG = ["Dm", "Dm", "Bb", "A", "Dm", "Dm", "Gm", "A"]
B_PROG = ["Gm", "Gm", "Dm", "Dm", "Gm", "Gm", "Bb", "A"]
PROG = A_PROG + A2_PROG + B_PROG + A_PROG

BASS = {
    "Dm": ["D2:0:2.6 D2:3:2.6 D2:6:1.6 D2:8:2.6 D2:11:2.6 A1:14:1.6:0.9",
           "D2:0:2.6 D2:3:2.6 F2:6:1.6:0.9 D2:8:2.6 D2:11:2.6 C2:14:1.6:0.9"],
    "Bb": ["Bb1:0:2.6 Bb1:3:2.6 Bb1:6:1.6 Bb1:8:2.6 Bb1:11:2.6 Bb1:14:1.6:0.9"],
    "A": ["A1:0:2.6 A1:3:2.6 A1:6:1.6 A1:8:2.6 A1:11:2.6 C#2:14:1.6:0.9"],
    "Gm": ["G1:0:2.6 G1:3:2.6 G1:6:1.6 G1:8:2.6 G1:11:2.6 D2:14:1.6:0.9",
           "G1:0:2.6 G1:3:2.6 Bb1:6:1.6:0.9 G1:8:2.6 G1:11:2.6 A1:14:1.6:0.9"],
}

# the hook: pizzicato ostinato, one bar per chord of the A progression
PIZZ = {
    0: "D4:0 D4:3 F4:6 A4:8 G4:11 F4:13",
    1: "D4:0 D4:3 F4:6 E4:8:2",
    2: "D4:0 D4:3 F4:6 Bb4:8 A4:11 F4:13",
    3: "C#4:0 C#4:3 E4:6 A4:8 G4:10 E4:12 C#4:14",
    4: "D4:0 D4:3 F4:6 A4:8 G4:11 F4:13",
    5: "D4:0 D4:3 F4:6 E4:8:2",
    6: "D4:0 D4:3 F4:6 Bb4:8 A4:11 F4:13",
    7: "C#4:0 C#4:3 E4:6 A4:8 G4:10 E4:12 A4:14",
}
PIZZ_GM = "D4:0 D4:3 G4:6 Bb4:8 A4:11 G4:13"

STAB = {  # staccato string chords on the snare accents
    "Dm": "A3+D4+F4", "Bb": "Bb3+D4+F4", "A": "A3+C#4+E4", "Gm": "Bb3+D4+G4",
}

BELL = {  # A2 counter-melody, long tones
    8: "A5:0:6 F5:6:2 E5:8:8",
    9: "D5:0:6 E5:6:2 F5:8:8",
    10: "D5:0:6 F5:6:2 Bb5:8:6 A5:14:2",
    11: "A5:0:8 G5:8:4 E5:12:4",
    12: "A5:0:6 F5:6:2 E5:8:8",
    13: "D5:0:6 E5:6:2 F5:8:6 A5:14:2",
    14: "Bb5:0:6 A5:6:2 G5:8:8",
    15: "E5:0:6 G5:6:2 A5:8:8",
}

NYLON = {  # B section arpeggios in 8ths with a 16th pickup
    "Gm": "G3:0:2 D4:2:2 G4:4:2 Bb4:6:2 D5:8:2 Bb4:10:2 G4:12:2 D4:14:1 G4:15:1",
    "Dm": "D3:0:2 A3:2:2 D4:4:2 F4:6:2 A4:8:2 F4:10:2 D4:12:2 A3:14:1 D4:15:1",
    "Bb": "Bb2:0:2 F3:2:2 Bb3:4:2 D4:6:2 F4:8:2 D4:10:2 Bb3:12:2 F3:14:1 Bb3:15:1",
    "A": "A2:0:2 E3:2:2 A3:4:2 C#4:6:2 E4:8:2 C#4:10:2 A3:12:2 G3:14:1 E3:15:1",
}

BRASS = {  # A3 answers
    25: [("F4+A4+D5", 8, 1.2, 0.8), ("F4+A4+D5", 11, 1.2, 0.85), ("F4+A4+D5", 14, 2.5, 1.0)],
    27: [("E4+G4+C#5", 8, 1.2, 0.8), ("E4+G4+C#5", 11, 1.2, 0.85), ("G4+C#5+E5", 14, 2.5, 1.0)],
    29: [("F4+A4+D5", 8, 1.2, 0.8), ("A4+D5+F5", 11, 1.2, 0.9), ("A4+D5+F5", 14, 2.5, 1.0)],
    31: [("E4+G4+C#5", 6, 1.2, 0.85), ("E4+G4+C#5", 8, 1.2, 0.85), ("G4+C#5+E5", 11, 1.2, 0.95)],
}


def build(verbose=True):
    s = Song("duelo_a", BPM, BARS, seed=101)
    kit = DembowKit(s, tune=62, kick_f=52.0, levels=dict(conga=-7.5, fill=-2.0))
    soft = lambda x: saturate(x, 7.0, "tanh", oversample=2)   # tame pluck transients, add body
    bass = s.track("bass", "bass", gain_db=-6.5, h_vel=0.03)
    pizz = s.track("pizz", "music", gain_db=0.0, pan=-0.12, sends={"room": -9.0, "hall": -16.0, "delay": -20.0}, h_vel=0.05, h_ms=2.0, fx=soft)
    pizz8 = s.track("pizz8", "music", gain_db=-4.5, pan=0.2, sends={"room": -9.0, "hall": -15.0}, h_vel=0.05, h_ms=2.5)
    stab = s.track("stab", "music", gain_db=-7.0, sends={"hall": -9.0}, h_vel=0.05, h_ms=1.5)
    bell = s.track("bell", "music", gain_db=-6.0, pan=0.1, sends={"hall": -7.0, "delay": -11.0}, h_vel=0.04, h_ms=2.0)
    nylon = s.track("nylon", "music", gain_db=4.5, pan=-0.25, sends={"room": -10.0, "hall": -13.0},
                    fx=lambda x: chorus(soft(x), rate=0.7, depth_ms=1.6, base_ms=9.0, mix=0.3), h_vel=0.07, h_ms=3.0)
    brass = s.track("brass", "music", gain_db=-5.0, pan=0.08, sends={"hall": -10.0, "room": -12.0}, h_vel=0.04, h_ms=2.0)
    fx = s.track("fx", "perc", gain_db=-7.0, sends={"hall": -9.0, "delay": -14.0}, h_vel=0.0)

    for bar in range(BARS):
        sec, k = divmod(bar, 8)          # section 0..3, bar in phrase 0..7
        chord = PROG[bar]
        last = k == 7
        # ---------------- drums stem ----------------
        kick_extra = [(15, 0.7)] if k in (3,) else ([(7, 0.6)] if k == 5 else [])
        kit.dembow(bar, kick_extra=kick_extra)
        kit.hats(bar, "..x...x...x...x." if sec != 2 else "..x.-.x...x.-.x.", open_at=(14,) if k in (3, 7) else ())
        if last:
            kit.fill_snare(bar, kind=(sec % 3))
        if k == 0:
            kit.crash_at(bar, 0, 0.9 if sec in (0, 2) else 0.7, seed=sec)
        # ---------------- bass stem -----------------
        pats = BASS[chord]
        bass.play(S.bass, pats[k % len(pats)], bar, kind="saw", bright=0.25)
        # ---------------- music stem ----------------
        if sec != 2:
            spec = PIZZ[k] if chord != "Gm" else PIZZ_GM
            pizz.play(S.pizz, spec, bar)
            pizz8.play(S.pizz, spec, bar, transpose=12, vel=0.8)  # octave double, quieter
            stab.play(S.strings, f"{STAB[chord]}:6:1.3:0.8 {STAB[chord]}:14:1.3:0.9", bar, attack=0.010)
        if sec == 1:
            bell.play(S.bell, BELL[bar], bar, ratio=3.5, index=2.2, tau=0.55)
        if sec == 2:
            nylon.play(S.nylon, NYLON[chord], bar, bright=0.65)
            stab.play(S.strings, f"{STAB[chord]}:3:1.2:0.6 {STAB[chord]}:11:1.2:0.6", bar, attack=0.010)
            if k in (3, 7):  # the head of the hook answers, keeps the identity
                pizz.play(S.pizz, "D4:8 D4:11 F4:14" if chord != "A" else "C#4:8 E4:11 A4:14", bar, vel=0.8)
        if sec == 3 and bar in BRASS:
            brass.play(S.brass, BRASS[bar], bar)
        # ---------------- perc stem -----------------
        kit.shake(bar, "oxoXoxoXoxoXoxoX")
        kit.tumbao(bar, variant=bar % 2)
        if sec in (1, 3):
            kit.campana(bar, pattern="L...h...L...h.h.")
        if sec == 3:
            kit.guira_bar(bar, 0.9)
        if sec == 2:
            kit.son_clave(bar)
        if last:
            kit.fill_timbal(bar, kind=[0, 2, 1, 3][sec])
        if k == 3:
            kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), bar, 14, 0.7)
            kit.fill.hit(D.timbal(seed=2, f0=kit.timbal_lo), bar, 15, 0.8)
    # FX in the perc stem
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=3), 7, 8, 0.8)
    fx.hit(S.zap(0.22), 15, 14, 0.55)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=4), 15, 8, 0.8)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=5), 23, 8, 0.9)
    fx.hit(S.airhorn(seed=1, pattern="triple", base_midi=69.0), 23, 12, 0.7)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=6), 31, 8, 0.8)
    fx.hit(S.airhorn(seed=2, pattern="short", base_midi=69.0), 31, 14, 0.5)

    stems = s.render_stems(STEM_FX, verbose=verbose)
    return s, stems


def main():
    s, stems = build()
    sections = [(0, "A1"), (8, "A2 +bell"), (16, "B nylon"), (24, "A3 +brass")]
    export_music("duelo_a", stems, BPM, BARS, KEY, loop=True, stems_out=["drums", "bass", "music", "perc"],
                 sections=sections, zoom_bars=(0, 22))
    return stems


if __name__ == "__main__":
    import time
    t = time.time()
    main()
    from lib import registry
    registry.build_manifest()
    print("done in %.1fs" % (time.time() - t))
