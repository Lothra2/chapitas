"""tema_menu - main theme.  Reggaeton of the 2000-2007 school (dembow, synth
pizzicato/pluck hook, nylon guitar from the bachata hybrid, brass on the
second hook), B minor, 96 bpm, 56 bars, loops as a whole.

Form (8-bar sections):
   1  Intro      nylon arpeggios + pad, clave and shaker, bell hints at the hook, half-time kick, abanico
   9  A          dembow, bass, pizzicato ostinato, string stabs            | Bm | G | Em | F#7 |
  17  B  hook    pluck + nylon lead           | Bm | F#7 | Bm | F#7 | Em | Bm | G | F#7 |
  25  A2         ostinato + bell counter-melody, congas, clave
  33  B2 hook    trumpets take the hook in two voices, campana + guira
  41  Breakdown  no kick: pad, guitar plays the second half of the hook, claps; snare build + riser
  49  Drop       everything, hook in octaves with piano, air horns; abanico back to the intro

The hook: one rhythm (steps 0 2 3 6 8 11 14) rising through the chord to its
fifth, leaning on the note above (the minor sixth G over Bm) and falling back.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import synths as S, drums as D
from lib.dsp import saturate, chorus
from lib.kit import DembowKit, STEM_FX
from lib.seq import Song, export_music

BPM, BARS, KEY = 96, 56, "B minor"
SECTIONS = [(0, "Intro"), (8, "A"), (16, "B hook"), (24, "A2"), (32, "B2 hook"), (40, "Breakdown"), (48, "Drop")]

A_PROG = ["Bm", "G", "Em", "F#"]
HOOK_PROG = ["Bm", "F#", "Bm", "F#", "Em", "Bm", "G", "F#"]
BRK_PROG = ["Em", "Bm", "G", "F#"] * 2


def chord_at(bar):
    sec, k = divmod(bar, 8)
    if sec in (0, 1, 3):
        return A_PROG[k % 4]
    if sec == 5:
        return BRK_PROG[k]
    return HOOK_PROG[k]


HOOK = [
    "B4:0:2 D5:2:1 F#5:3:3 F#5:6:2 G5:8:3 F#5:11:3 D5:14:2",
    "A#4:0:2 C#5:2:1 E5:3:3 E5:6:2 F#5:8:3 E5:11:3 C#5:14:2",
    "B4:0:2 D5:2:1 F#5:3:3 F#5:6:2 B5:8:3 A5:11:3 F#5:14:2",
    "E5:0:3 C#5:3:3 A#4:6:2 C#5:8:3 E5:11:3 F#5:14:2",
    "E5:0:2 G5:2:1 B5:3:3 B5:6:2 C#6:8:3 B5:11:3 G5:14:2",
    "D5:0:2 F#5:2:1 B5:3:3 B5:6:2 A5:8:3 F#5:11:3 D5:14:2",
    "B4:0:2 D5:2:1 G5:3:3 G5:6:2 F#5:8:3 E5:11:3 D5:14:2",
    "C#5:0:2 E5:2:1 F#5:3:3 F#5:6:2 E5:8:2 C#5:10:2 A#4:12:4",
]
HARM = [
    "F#4:0:2 B4:2:1 D5:3:3 D5:6:2 E5:8:3 D5:11:3 B4:14:2",
    "F#4:0:2 A#4:2:1 C#5:3:3 C#5:6:2 D5:8:3 C#5:11:3 A#4:14:2",
    "F#4:0:2 B4:2:1 D5:3:3 D5:6:2 F#5:8:3 F#5:11:3 D5:14:2",
    "C#5:0:3 A#4:3:3 F#4:6:2 A#4:8:3 C#5:11:3 C#5:14:2",
    "B4:0:2 E5:2:1 G5:3:3 G5:6:2 A5:8:3 G5:11:3 E5:14:2",
    "B4:0:2 D5:2:1 F#5:3:3 F#5:6:2 F#5:8:3 D5:11:3 B4:14:2",
    "G4:0:2 B4:2:1 D5:3:3 D5:6:2 D5:8:3 B4:11:3 B4:14:2",
    "A#4:0:2 C#5:2:1 C#5:3:3 C#5:6:2 C#5:8:2 A#4:10:2 F#4:12:4",
]

BASS = {
    "Bm": ["B1:0:2.6 B1:3:2.6 B1:6:1.6 B1:8:2.6 B1:11:2.6 F#1:14:1.6:0.9",
           "B1:0:2.6 B1:3:2.6 D2:6:1.6:0.9 B1:8:2.6 B1:11:2.6 A1:14:1.6:0.9"],
    "G": ["G1:0:2.6 G1:3:2.6 G1:6:1.6 G1:8:2.6 G1:11:2.6 D2:14:1.6:0.9"],
    "Em": ["E2:0:2.6 E2:3:2.6 E2:6:1.6 E2:8:2.6 E2:11:2.6 G1:14:1.6:0.9"],
    "F#": ["F#1:0:2.6 F#1:3:2.6 F#1:6:1.6 F#1:8:2.6 F#1:11:2.6 A#1:14:1.6:0.9",
           "F#1:0:2.6 F#1:3:2.6 C#2:6:1.6:0.9 F#1:8:2.6 E2:11:1.6:0.9 C#2:13:1:0.85 A#1:14:1.6:0.9"],
}
ROOT = {"Bm": "B1", "G": "G1", "Em": "E2", "F#": "F#1"}

OST = {   # A sections: pizzicato arpeggio on the tresillo, common tone on top of the bar line
    "Bm": ["B3:0 F#4:3 D4:6 B3:8 F#4:11 D4:14", "B3:0 F#4:3 D4:6 B3:8 F#4:11 B4:13 F#4:14"],
    "G": ["B3:0 G4:3 D4:6 B3:8 G4:11 D4:14"],
    "Em": ["B3:0 G4:3 E4:6 B3:8 G4:11 E4:14"],
    "F#": ["A#3:0 F#4:3 C#4:6 A#3:8 E4:11 C#4:14", "A#3:0 F#4:3 C#4:6 E4:8 C#4:10 A#3:12 F#3:14"],
}
STAB = {"Bm": "F#4+B4+D5", "G": "G4+B4+D5", "Em": "G4+B4+E5", "F#": "F#4+A#4+E5"}
PADS = {"Bm": "B3+D4+F#4", "G": "B3+D4+G4", "Em": "B3+E4+G4", "F#": "A#3+C#4+E4+F#4"}
NYLON = {
    "Bm": "B2:0:2 F#3:2:2 B3:4:2 D4:6:2 F#4:8:2 D4:10:2 B3:12:2 F#3:14:2",
    "G": "G2:0:2 D3:2:2 G3:4:2 B3:6:2 D4:8:2 B3:10:2 G3:12:2 D3:14:2",
    "Em": "E2:0:2 B2:2:2 E3:4:2 G3:6:2 B3:8:2 G3:10:2 E3:12:2 B2:14:2",
    "F#": "F#2:0:2 C#3:2:2 F#3:4:2 A#3:6:2 C#4:8:2 E4:10:2 C#4:12:2 A#3:14:2",
}
CTR = {   # A2 bell counter-melody
    "Bm": "F#5:0:6 D5:6:2 B4:8:8", "G": "B4:0:6 D5:6:2 G5:8:8", "Em": "G5:0:6 E5:6:2 B4:8:8", "F#": "A#4:0:6 C#5:6:2 F#5:8:6 E5:14:2",
}
PIANO = {"Bm": "B3+F#4+B4+D5", "G": "B3+G4+B4+D5", "Em": "B3+G4+B4+E5", "F#": "A#3+F#4+A#4+E5"}


def build(verbose=True):
    s = Song("tema_menu", BPM, BARS, seed=303)
    kit = DembowKit(s, tune=59, kick_f=52.0, levels=dict(conga=-7.5, fill=-2.0, bell=-9.5, clap=-6.0))
    soft = lambda x: saturate(x, 7.0, "tanh", oversample=2)
    bass = s.track("bass", "bass", gain_db=-6.5, h_vel=0.03)
    pizz = s.track("pizz", "music", gain_db=-1.5, pan=-0.15, sends={"room": -9.0, "hall": -16.0, "delay": -20.0}, h_vel=0.05, h_ms=2.0, fx=soft)
    pizz8 = s.track("pizz8", "music", gain_db=-6.0, pan=0.2, sends={"room": -9.0, "hall": -15.0}, h_vel=0.05, h_ms=2.5)
    stab = s.track("stab", "music", gain_db=-8.0, sends={"hall": -9.0}, h_vel=0.05, h_ms=1.5)
    pad = s.track("pad", "music", gain_db=-12.0, sends={"hall": -8.0}, h_vel=0.0)
    nylon = s.track("nylon", "music", gain_db=6.0, pan=-0.25, sends={"room": -10.0, "hall": -12.0},
                    fx=lambda x: chorus(soft(x), rate=0.7, depth_ms=1.6, base_ms=9.0, mix=0.3), h_vel=0.07, h_ms=3.0)
    lead = s.track("lead", "music", gain_db=-1.0, pan=0.05, sends={"plate": -10.0, "delay": -13.0, "hall": -15.0}, h_vel=0.04, h_ms=1.5)
    lead8 = s.track("lead8", "music", gain_db=-7.0, pan=-0.1, sends={"plate": -10.0, "delay": -15.0}, h_vel=0.04, h_ms=2.0)
    nylead = s.track("nylead", "music", gain_db=5.0, pan=0.25, sends={"room": -10.0, "plate": -12.0}, fx=soft, h_vel=0.05, h_ms=3.0)
    bell = s.track("bell", "music", gain_db=-7.0, pan=0.1, sends={"hall": -7.0, "delay": -11.0}, h_vel=0.04, h_ms=2.0)
    tpt = s.track("trumpet", "music", gain_db=-6.5, pan=0.18, sends={"plate": -11.0, "hall": -14.0}, h_vel=0.04, h_ms=2.0)
    tpt2 = s.track("trumpet2", "music", gain_db=-9.0, pan=0.32, sends={"plate": -11.0, "hall": -14.0}, h_vel=0.04, h_ms=3.0)
    bone = s.track("trombone", "music", gain_db=-9.0, pan=-0.08, sends={"plate": -12.0, "hall": -14.0}, h_vel=0.04, h_ms=3.0)
    piano = s.track("piano", "music", gain_db=-10.0, pan=-0.3, sends={"room": -11.0, "plate": -17.0}, h_vel=0.06, h_ms=2.5, fx=soft)
    clap = s.track("clap", "drums", gain_db=-7.0, sends={"plate": -12.0, "room": -12.0}, h_vel=0.05, h_ms=1.0)
    fx = s.track("fx", "perc", gain_db=-7.0, sends={"hall": -9.0, "delay": -14.0}, h_vel=0.0)

    def hook(bar, k, pluck=True, guitar=False, horns=False, octave=False, vel=1.0):
        if pluck:
            lead.play(S.pluck, HOOK[k], bar, vel=vel, bright=0.8, len_scale=1.0)
            bell.play(S.bell, HOOK[k], bar, vel=0.55 * vel, ratio=2.0, index=1.4, tau=0.30)
        if octave:
            lead8.play(S.pluck, HOOK[k], bar, transpose=12, vel=0.8 * vel, bright=0.9)
        if guitar:
            nylead.play(S.nylon, HOOK[k], bar, transpose=-12, vel=vel, bright=0.75)
        if horns:
            tpt.play(S.trumpet, HOOK[k], bar, vel=vel, seed=1)
            tpt2.play(S.trumpet, HARM[k], bar, vel=0.9 * vel, seed=2)
            bone.play(S.brass, HOOK[k], bar, transpose=-12, vel=0.9 * vel, seed=3)

    for bar in range(BARS):
        sec, k = divmod(bar, 8)
        ch = chord_at(bar)
        last = k == 7
        # ------------------------------------------------ Intro
        if sec == 0:
            nylon.play(S.nylon, NYLON[ch], bar, bright=0.65, vel=0.85 if k < 4 else 1.0)
            pad.play(S.pad, f"{PADS[ch]}:0:16", bar, bright=0.3, seed=k)
            kit.shake(bar, "o.x.o.x.o.x.o.x.", vel=0.8)
            kit.son_clave(bar, vel=0.7)
            if k >= 4:
                kit.kick.hit(kit._k(bar), bar, 0, 0.9)
                kit.kick.hit(kit._k(bar + 1), bar, 8, 0.75)
                for st, v in ((3, 0.5), (6, 0.7), (11, 0.5), (14, 0.7)):
                    kit.rim.hit(D.rim(seed=st % 3), bar, st, v * 2.2)
                kit.tumbao(bar, vel=0.8, variant=bar % 2)
                r = ROOT[ch]
                bass.play(S.bass, f"{r}:0:7.5 {r}:8:7.5:0.85", bar, kind="round", bright=0.4)
            if k == 4:
                bell.play(S.bell, "F#5:3:3:0.8 F#5:6:2:0.8 G5:8:3:0.9 F#5:11:5:0.8", bar, ratio=2.0, index=1.4, tau=0.4)
            if k == 6:
                bell.play(S.bell, "B5:3:3:0.8 B5:6:2:0.8 C#6:8:3:0.9 B5:11:5:0.8", bar, ratio=2.0, index=1.4, tau=0.4)
            if last:
                kit.fill_timbal(bar, kind=1)
            continue
        # ------------------------------------------------ Breakdown
        if sec == 5:
            pad.play(S.pad, f"{PADS[ch]}:0:16", bar, bright=0.3 + 0.08 * k, seed=k, vel=1.2)
            stab.play(S.strings, f"{STAB[ch]}:0:15:0.7", bar, attack=0.18)
            r = ROOT[ch]
            bass.play(S.bass, f"{r}:0:7.5 {r}:8:7.5:0.85", bar, kind="round", bright=0.4)
            hook(bar, 4 + k % 4, pluck=k >= 4, guitar=True, vel=0.9)
            kit.shake(bar, "oxoXoxoXoxoXoxoX", vel=0.8)
            for st in (6, 14):
                clap.hit(D.clap(seed=(bar + st) % 4), bar, st, 0.9)
            if k < 4:
                kit.son_clave(bar, vel=0.8)
            else:
                # the build: kick returns, snare doubles every bar
                for st in (0, 4, 8, 12):
                    kit.kick.hit(kit._k(bar + st), bar, st, 0.55 + 0.1 * (k - 4))
                pat = {4: (4, 12), 5: (0, 4, 8, 12), 6: tuple(range(0, 16, 2))}.get(k)
                if pat:
                    for st in pat:
                        kit.snare.hit(kit._s(bar + st), bar, st, 0.35 + 0.08 * (k - 4) + 0.01 * st)
            if k == 7:
                r_ = D.roll(D.snare, 14, s.step_s * 11.5, v0=0.25, v1=1.0, accel=0.3, seed=5)
                kit.snare.hit(r_, bar, 0, 0.9, human=False)
                kit.fill_timbal(bar, kind=0)
            continue
        # ------------------------------------------------ groove sections (A, B, A2, B2, Drop)
        is_hook = sec in (2, 4, 6)
        drop = sec == 6
        kick_extra = [(15, 0.7)] if k == 3 else ([(7, 0.6)] if k == 5 else [])
        if drop and k % 2 == 1:
            kick_extra = kick_extra + [(10, 0.6)]
        kit.dembow(bar, kick_extra=kick_extra)
        kit.hats(bar, "..x...x...x...x." if not is_hook else "..x.-.x...x.-.x.", open_at=(14,) if k in (3, 7) else ())
        if k == 0:
            kit.crash_at(bar, 0, 1.0 if is_hook else 0.75, seed=sec)
        if last:
            kit.fill_snare(bar, kind=sec % 3)
            kit.fill_timbal(bar, kind={1: 0, 2: 2, 3: 3, 4: 4, 6: 1}[sec])
        elif k == 3:
            kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), bar, 14, 0.7)
            kit.fill.hit(D.timbal(seed=2, f0=kit.timbal_lo), bar, 15, 0.8)
        pats = BASS[ch]
        bass.play(S.bass, pats[(k // 2) % len(pats)], bar, kind="saw", bright=0.25)
        # percussion
        kit.shake(bar, "oxoXoxoXoxoXoxoX")
        if sec >= 3:
            kit.tumbao(bar, variant=bar % 2)
        if sec == 3:
            kit.son_clave(bar)
        if sec in (4, 6):
            kit.campana(bar, pattern="L...h...L...h.h." if sec == 4 else "L.h.L.hhL.h.L.hh")
            kit.guira_bar(bar, 0.9)
        if drop:
            kit.martillo(bar, 0.8)
        # harmony + melody
        if not is_hook:
            o = OST[ch]
            spec = o[(k // 4) % len(o)]
            pizz.play(S.pizz, spec, bar)
            pizz8.play(S.pizz, spec, bar, transpose=12, vel=0.8)
            stab.play(S.strings, f"{STAB[ch]}:6:1.3:0.8 {STAB[ch]}:14:1.3:0.9", bar, attack=0.010)
            if sec == 3:
                bell.play(S.bell, CTR[ch], bar, ratio=3.5, index=2.2, tau=0.55)
        else:
            stab.play(S.strings, f"{STAB[ch]}:6:1.3:0.8 {STAB[ch]}:14:1.3:0.9", bar, attack=0.010)
            hook(bar, k, pluck=True, guitar=(sec == 2), horns=(sec in (4, 6)), octave=drop)
            if sec in (4, 6):
                spec = OST[ch][0]
                pizz.play(S.pizz, spec, bar, vel=0.75)
            if drop:
                p = PIANO[ch]
                piano.play(S.piano, f"{p}:0:1.5 {p}:3:1.5:0.85 {p}:6:1.5 {p}:8:1.5:0.85 {p}:11:1.5:0.85 {p}:14:1.5", bar)
    # ------------------------------------------------ transitions and ear candy
    kit.crash_at(0, 0, 0.7, seed=7)
    fx.hit(S.riser(s.bar_s, seed=1), 7, 0, 0.5)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=3), 15, 8, 0.8)
    fx.hit(S.zap(0.22), 23, 14, 0.5)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=4), 23, 8, 0.8)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=5), 31, 8, 0.9)
    fx.hit(S.airhorn(seed=1, pattern="triple", base_midi=66.0), 31, 12, 0.6)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=6), 39, 8, 0.8)
    fx.hit(S.riser(s.bar_s * 2.0 - s.step_s, seed=2), 46, 0, 0.9)
    fx.hit(S.impact(seed=1), 48, 0, 0.8)
    fx.hit(S.airhorn(seed=2, pattern="long", base_midi=74.0), 48, 0, 0.5)     # D + F#: inside the Bm chord
    fx.hit(S.airhorn(seed=3, pattern="triple", base_midi=66.0), 51, 12, 0.6)
    fx.hit(S.airhorn(seed=4, pattern="short", base_midi=66.0), 55, 14, 0.5)

    stems = s.render_stems(STEM_FX, verbose=verbose)
    return s, stems


EXPECT = {"Bm": {"B", "D", "F#", "G", "A", "E"}, "G": {"G", "B", "D", "F#", "E", "A"}, "Em": {"E", "G", "B", "C#", "F#", "D", "A"},
          "F#": {"F#", "Bb", "C#", "E", "D"}}


def main():
    s, stems = build()
    from lib import analysis
    exp = [EXPECT[chord_at(b)] for b in range(BARS)]
    lines, worst = analysis.chroma_report(stems["music"] + stems["bass"], BPM, BARS, 0.0, div=1, expected=exp, label="tema_menu music+bass")
    for k, txt, inn in lines:
        if k % 8 in (0, 1) or inn < 0.8:
            print(f"    bar {k + 1:2d} [{chord_at(k):2s}]: {txt}   in-chord/scale {100 * inn:.0f}%")
    export_music("tema_menu", stems, BPM, BARS, KEY, loop=True, stems_out=["drums", "bass", "music", "perc"],
                 sections=SECTIONS, zoom_bars=(16, 46))
    return stems


if __name__ == "__main__":
    import time
    t = time.time()
    main()
    from lib import registry
    registry.build_manifest()
    print("done in %.1fs" % (time.time() - t))
