"""tension - two strikes / last out.  D minor with phrygian colour, 90 bpm,
24 bars, half-time feel: heartbeat kick, a low-passed 'shadow' of the dembow,
clock ticks, tremolo strings; builds over three 8-bar phrases and resets.
Stems: drums / bass / music.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import synths as S, drums as D
from lib.dsp import SR, saturate, lp, hp, peq, db2lin, compress
from lib.kit import drum_bus, bass_bus, music_bus
from lib.seq import Song, export_music

BPM, BARS, KEY = 90, 24, "D minor (phrygian colour)"

P2_ROOT = ["D2", "D2", "Bb1", "Bb1", "G1", "G1", "A1", "A1"]
P3_ROOT = ["D2", "Eb2", "D2", "Eb2", "F2", "G2", "A1", "A1"]
P2_STR = ["D5+F5+A5", "D5+F5+A5", "D5+F5+Bb5", "D5+F5+Bb5", "D5+G5+Bb5", "D5+G5+Bb5", "C#5+E5+G5", "C#5+E5+A5"]
P3_STR = ["F5+A5+D6", "G5+Bb5+Eb6", "A5+D6+F6", "Bb5+Eb6+G6", "A5+C6+F6", "Bb5+D6+G6", "A5+C#6+E6", "C#6+G6+A6"]
P2_BRASS = ["D3+A3", None, "Bb2+F3", None, "G2+D3", None, "A2+E3", None]
P3_BRASS = ["D3+A3+D4", "Eb3+Bb3+Eb4", "D3+A3+F4", "Eb3+Bb3+G4", "F3+C4+F4", "G3+D4+G4", "A3+E4+A4", "A3+G4+C#5"]
P2_TICK = ["D4", "D4", "D4", "D4", "D4", "D4", "C#4", "C#4"]
P3_TICK = ["D5", "Eb5", "D5", "Eb5", "F5", "G5", "A5", "A5"]
PIANO = {
    1: "D3:8:3 A3:11:3 Bb3:14:2", 2: "A3:0:6",
    3: "D3:8:3 Bb3:11:3 Eb4:14:2", 4: "D4:0:6",
    5: "D3:8:3 A3:11:3 Bb3:14:2", 6: "A3:0:6",
    7: "Eb3:8:3 Bb3:11:3 Eb4:14:2",
    8: "D4:0:4 F4:6:2 E4:8:6", 9: "D4:0:4 A4:6:2 G4:8:4 F4:12:4",
    10: "D4:0:4 F4:6:2 Bb4:8:6", 11: "A4:0:4 G4:6:2 F4:8:6",
    12: "D4:0:4 G4:6:2 Bb4:8:6", 13: "A4:0:4 G4:6:2 D4:8:6",
    14: "C#4:0:4 E4:6:2 A4:8:6", 15: "G4:0:4 E4:6:2 C#4:8:4 A3:12:4",
}
P3_OST = ["D", "Eb", "D", "Eb", "F", "G", "A", "A"]


def build(verbose=True):
    s = Song("tension", BPM, BARS, seed=303)

    def auto(pts):
        t = np.arange(s.n) / SR / s.bar_s
        b, v = zip(*pts)
        return db2lin(np.interp(t, b, v))[:, None]

    kick = s.track("kick", "drums", gain_db=-1.0, h_vel=0.02)
    snare = s.track("snare", "drums", gain_db=-1.0, sends={"plate": -8.0, "hall": -12.0}, h_vel=0.04, h_ms=0.5)
    sh1 = s.track("shadow1", "drums", gain_db=-9.0, sends={"plate": -7.0}, fx=lambda x: lp(x, 750.0, 2), h_vel=0.06, h_ms=1.0)
    sh2 = s.track("shadow2", "drums", gain_db=-9.0, sends={"plate": -8.0}, fx=lambda x: lp(x, 1700.0, 2), h_vel=0.06, h_ms=1.0)
    sh3 = s.track("shadow3", "drums", gain_db=-9.0, sends={"plate": -10.0}, fx=lambda x: lp(x, 4200.0, 2), h_vel=0.06, h_ms=1.0)
    tick = s.track("tick", "drums", gain_db=-10.0, sends={"room": -8.0, "plate": -14.0}, h_vel=0.04, h_ms=0.8)
    hat = s.track("hat", "drums", gain_db=-17.0, pan=0.2, sends={"room": -14.0}, h_vel=0.1, h_ms=1.5)
    toms = s.track("toms", "drums", gain_db=-5.0, sends={"hall": -10.0, "room": -10.0}, h_vel=0.05, h_ms=1.5)
    crash = s.track("crash", "drums", gain_db=-10.0, sends={"hall": -9.0}, h_vel=0.0)

    bass = s.track("bass", "bass", gain_db=-8.5, h_vel=0.02)

    trem = lambda x: x * (0.62 + 0.38 * np.sin(2 * np.pi * 11.0 * np.arange(len(x)) / SR + 0.7))[:, None]
    str_env = auto([(0, -60), (3.9, -60), (4, -14), (8, -9), (16, -6), (20, -3), (23.9, 0), (24, -60)])
    strings = s.track("strings", "music", gain_db=-7.0, sends={"hall": -6.0}, fx=lambda x: trem(x) * str_env, h_vel=0.03, h_ms=4.0)
    pizz = s.track("pizz", "music", gain_db=-3.5, pan=-0.15, sends={"room": -8.0, "hall": -12.0, "delay": -14.0}, h_vel=0.06, h_ms=2.0)
    piano = s.track("piano", "music", gain_db=-7.5, pan=0.1, sends={"hall": -5.0}, h_vel=0.05, h_ms=3.0)
    br_env = auto([(0, -60), (7.9, -60), (8, -8), (16, -4), (22, 0), (24, 0)])
    brass = s.track("brass", "music", gain_db=-10.0, sends={"hall": -8.0}, fx=lambda x: x * br_env, h_vel=0.03, h_ms=3.0)
    fx = s.track("fx", "music", gain_db=-10.0, sends={"hall": -8.0}, h_vel=0.0)

    K = lambda i, soft=False: D.kick(seed=i % 3, f_end=55.0, tau=0.15, dur=0.45, click=0.25 if soft else 0.4, drive=5.0)
    SN = lambda i: D.snare(seed=i % 4, f1=175.0, f2=290.0, noise_tau=0.12, dur=0.4)
    for bar in range(BARS):
        ph, k = divmod(bar, 8)
        # ---------------- drums ----------------
        kick.hit(K(bar), bar, 0, 1.0)
        kick.hit(K(bar + 1, True), bar, 3, 0.62)
        if ph >= 1:
            kick.hit(K(bar + 2, True), bar, 10, 0.7)
        if ph == 2:
            kick.hit(K(bar, True), bar, 11, 0.55)
            if k >= 4:
                kick.hit(K(bar, True), bar, 6, 0.6)
        if ph == 0:
            snare.hit(D.rim(seed=bar % 3), bar, 8, 0.9)
        else:
            snare.hit(SN(bar), bar, 8, 1.0)
            if ph == 2 and k % 2 == 1:
                snare.hit(SN(bar + 1), bar, 15, 0.35)
        sh = (sh1, sh2, sh3)[ph]
        if not (ph == 0 and k < 4):
            for st, v in ((3, 0.8), (6, 1.0), (11, 0.8), (14, 1.0)):
                sh.hit(D.snare(seed=(bar + st) % 4), bar, st, v)
        for st in (0, 4, 8, 12):
            hi = (st // 4) % 2 == 0
            tick.hit(D.clave(seed=st % 3, f0=1950.0 if hi else 1560.0), bar, st, 0.9 if hi else 0.7, pan=-0.3 if hi else 0.3)
        if (ph == 1 and k >= 4) or ph == 2:
            for st in range(0, 16, 2):
                hat.hit(D.hat(seed=st % 5), bar, st, 0.8 if st % 4 == 0 else 0.5)
            if ph == 2:
                for st in range(1, 16, 2):
                    hat.hit(D.hat(seed=st % 5), bar, st, 0.3)
        if ph == 2 and k % 2 == 1 and bar != 23:
            toms.hit(D.tom(seed=1, f0=98.0), bar, 12, 0.8)
            toms.hit(D.tom(seed=2, f0=73.4), bar, 14, 0.95)
        if ph == 1 and k == 7:
            toms.hit(D.tom(seed=1, f0=110.0), bar, 12, 0.7)
            toms.hit(D.tom(seed=2, f0=98.0), bar, 13, 0.8)
            toms.hit(D.tom(seed=0, f0=73.4), bar, 14, 0.95)
        # ---------------- bass -----------------
        if ph == 0:
            root = "Eb2" if k in (3, 7) else "D2"
            bass.play(S.bass, f"{root}:0:15", bar, kind="sub", bright=0.25)
        elif ph == 1:
            r = P2_ROOT[k]
            bass.play(S.bass, f"{r}:0:7.4 {r}:8:7.4:0.9", bar, kind="sub", bright=0.25)
        else:
            r = P3_ROOT[k]
            bass.play(S.bass, " ".join(f"{r}:{st}:1.5:{1.0 if st % 4 == 0 else 0.8}" for st in range(0, 16, 2)), bar, kind="saw", bright=0.25)
        # ---------------- music ----------------
        if ph == 0:
            alt = "Eb4" if k in (3, 7) else "D4"
            pizz.play(S.pizz, f"D4:0 D4:3:1:0.7 D4:6:1:0.8 {alt}:8 {alt}:11:1:0.7 {alt}:14:1:0.8", bar, vel=0.8)
            if k >= 4:
                strings.play(S.strings, "D5+A5:0:16", bar, attack=0.25, vel=0.8)
        elif ph == 1:
            tk = P2_TICK[k]
            pizz.play(S.pizz, f"{tk}:0 {tk}:3:1:0.7 {tk}:6:1:0.8 {tk}:8 {tk}:11:1:0.7 {tk}:14:1:0.8", bar, vel=0.9)
            strings.play(S.strings, f"{P2_STR[k]}:0:16", bar, attack=0.12, vel=0.85)
            if P2_BRASS[k]:
                brass.play(S.brass, f"{P2_BRASS[k]}:0:31", bar, vel=0.8)
        else:
            tk = P3_TICK[k]
            pizz.play(S.pizz, f"{tk}:0 {tk}:3:1:0.7 {tk}:6:1:0.8 {tk}:8 {tk}:11:1:0.7 {tk}:14:1:0.8", bar)
            strings.play(S.strings, f"{P3_STR[k]}:0:16", bar, attack=0.08)
            brass.play(S.brass, f"{P3_BRASS[k]}:0:14", bar, vel=0.9)
            n = P3_OST[k]
            piano.play(S.piano, " ".join(f"{n}{4 if (st // 2) % 2 == 0 else 5}:{st}:1.6:{0.9 if st % 4 == 0 else 0.7}" for st in range(0, 16, 2)), bar)
        if bar in PIANO:
            piano.play(S.piano, PIANO[bar], bar)
            piano.play(S.piano, PIANO[bar], bar, transpose=-12, vel=0.6)
    # final bar: snare roll + toms, crescendo, last 16th left empty
    r = D.roll(D.snare, 14, s.step_s * 7.0, v0=0.15, v1=1.0, accel=0.35, seed=5, f1=175.0, f2=290.0)
    snare.hit(r, 23, 8, 0.9, human=False)
    for st, f, v in ((8, 110.0, 0.6), (10, 98.0, 0.7), (12, 87.3, 0.8), (13, 87.3, 0.85), (14, 73.4, 1.0)):
        toms.hit(D.tom(seed=st % 3, f0=f), 23, st, v)
    fx.hit(S.riser(s.bar_s * 4.0 - s.step_s, seed=2), 20, 0, 0.9)
    fx.hit(S.reverse_crash(s.bar_s, seed=7), 15, 0, 0.7)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=8), 7, 8, 0.5)
    fx.hit(S.impact(seed=1), 0, 0, 0.9)
    crash.hit(D.crash(seed=2, dur=3.0, tau=0.9), 0, 0, 0.8, human=False)
    crash.hit(D.crash(seed=3), 16, 0, 0.6, human=False)

    def tense_drum_bus(x):
        return drum_bus(x)

    stems = s.render_stems({"drums": tense_drum_bus, "bass": bass_bus, "music": music_bus}, verbose=verbose)
    return s, stems


def main():
    s, stems = build()
    sections = [(0, "P1 heartbeat"), (8, "P2 + strings/brass"), (16, "P3 build")]
    export_music("tension", stems, BPM, BARS, KEY, loop=True, stems_out=["drums", "bass", "music"],
                 sections=sections, zoom_bars=(0, 22))
    return stems


if __name__ == "__main__":
    import time
    t = time.time()
    main()
    from lib import registry
    registry.build_manifest()
    print("done in %.1fs" % (time.time() - t))
