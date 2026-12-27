"""duelo_b - second gameplay loop. Salsa/bomba percussion and a piano montuno
with a brass mambo over dembow.  G minor, 100 bpm, 32 bars.

One 16-step bar = one 3-2 son clave (two salsa bars in cut time).
Harmony cycle (2 bars):  | Gm  Cm | D7  Gm |
Form (8-bar phrases):
  M1  montuno + cascara + clave, tumbao bass
  M2  mambo: brass hook on top, campana
  BO  bomba break: barriles + cua, | Eb | D7 | vamp, sparse piano, brass long tones
  M3  montuno + brass variation, everything, abanico back to the top
Stems: drums / bass / music / perc.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import synths as S, drums as D
from lib.dsp import saturate, chorus, peq, hp
from lib.kit import DembowKit, STEM_FX
from lib.seq import Song, export_music

BPM, BARS, KEY = 100, 32, "G minor"

MONT_A = "G4+Bb4:1:1.5:0.8 D5:3:1.6 G4+Bb4:5:1.5:0.8 Eb5:7:2.4 G4+C5:8:1.5:0.85 Eb5:10:1.5 G4+C5:11:1.5:0.8 Eb5:13:1.6 D5:15:2.4"
MONT_B = "F#4+C5:1:1.5:0.8 D5:3:1.6 F#4+C5:5:1.5:0.8 G5:7:2.4 Bb4+D5:8:1.5:0.85 G5:10:1.5 Bb4+D5:11:1.5:0.8 F5:13:1.6 D5:15:2.4"

BASS_A = "D2:3:2.6:0.9 C2:6:4.6 G1:11:2.6:0.9 D2:14:4.6"
BASS_B = "A1:3:2.6:0.9 G1:6:4.6 D2:11:2.6:0.9 G1:14:4.6"

LEAD_A = "D5:0:2 G5:3:2 Bb5:6:2.6 G5:10:1.6 Eb5:12:3"
LEAD_B = "F#5:0:2 A5:3:2 C6:6:2 Bb5:10:1.6 G5:12:4"
HARM_A = "Bb4:0:2 D5:3:2 G5:6:2.6 Eb5:10:1.6 C5:12:3"
HARM_B = "D5:0:2 F#5:3:2 A5:6:2 G5:10:1.6 D5:12:4"
LEAD_B_TURN = "F#5:0:2 A5:3:2 C6:6:2 D6:8:2 C6:10:1.6 Bb5:12:1.6 A5:14:2"
HARM_B_TURN = "D5:0:2 F#5:3:2 A5:6:2 Bb5:8:2 A5:10:1.6 G5:12:1.6 F#5:14:2"
LEAD_A2 = "G5:0:2 Bb5:3:2 D6:6:2.6 C6:10:1.6 G5:12:3"
HARM_A2 = "D5:0:2 G5:3:2 Bb5:6:2.6 G5:10:1.6 Eb5:12:3"
LEAD_B2 = "A5:0:2 C6:3:2 D6:6:2 Bb5:10:1.6 G5:12:4"
HARM_B2 = "F#5:0:2 A5:3:2 C6:6:2 G5:10:1.6 D5:12:4"
LEAD_END = "A5:0:2 C6:3:2 D6:6:2 Bb5:8:1.6 A5:10:1.6 G5:12:4"
HARM_END = "F#5:0:2 A5:3:2 C6:6:2 G5:8:1.6 F#5:10:1.6 D5:12:4"

BO_CHORDS = ["Eb", "D7", "Eb", "D7", "Cm", "D7", "Gm", "D7"]
BO_ROOT = {"Eb": "Eb2", "D7": "D2", "Cm": "C2", "Gm": "G1"}
BO_PIANO = {"Eb": "G4+Bb4+Eb5", "D7": "F#4+A4+C5", "Cm": "G4+C5+Eb5", "Gm": "G4+Bb4+D5"}
BO_BONES = {"Eb": "G4+Bb4", "D7": "F#4+A4", "Cm": "G4+C5", "Gm": "G4+Bb4"}
BO_TRUMPET = {17: "D5:8:1.6 F#5:10:1.6 A5:12:3", 19: "C5:8:1.6 D5:10:1.6 F#5:12:3", 21: "A5:8:1.6 F#5:10:1.6 D5:12:3"}


def build(verbose=True):
    s = Song("duelo_b", BPM, BARS, seed=202)
    kit = DembowKit(s, tune=67, kick_f=49.0, snare=(208.0, 330.0),
                    levels=dict(conga=-6.0, bell=-8.5, clave=-8.0, fill=-2.0, shaker=-14.0, guira=-12.5, cascara=-9.5, barril=-4.5,
                                snare=-1.0, timbal=-10.0))
    soft = lambda x: saturate(x, 5.0, "tanh", oversample=2)
    bass = s.track("bass", "bass", gain_db=-6.0, h_vel=0.03)
    piano = s.track("piano", "music", gain_db=-7.0, pan=-0.15, sends={"room": -11.0, "plate": -17.0}, h_vel=0.06, h_ms=2.5, fx=soft)
    piano_lo = s.track("piano_lo", "music", gain_db=-10.0, pan=-0.3, sends={"room": -12.0}, h_vel=0.06, h_ms=2.5, fx=soft)
    tpt = s.track("trumpet", "music", gain_db=-8.0, pan=0.18, sends={"plate": -11.0, "hall": -14.0}, h_vel=0.04, h_ms=2.0)
    tpt2 = s.track("trumpet2", "music", gain_db=-10.5, pan=0.32, sends={"plate": -11.0, "hall": -14.0}, h_vel=0.04, h_ms=3.0)
    bone = s.track("trombone", "music", gain_db=-10.0, pan=-0.05, sends={"plate": -12.0, "hall": -14.0}, h_vel=0.04, h_ms=3.0)
    fx = s.track("fx", "perc", gain_db=-8.0, sends={"hall": -9.0}, h_vel=0.0)

    def horns(bar, lead, harm, vel=1.0):
        tpt.play(S.trumpet, lead, bar, vel=vel, seed=1)
        tpt2.play(S.trumpet, harm, bar, vel=vel * 0.9, seed=2)
        bone.play(S.brass, lead, bar, transpose=-12, vel=vel * 0.95, seed=3)

    for bar in range(BARS):
        sec, k = divmod(bar, 8)
        is_a = (bar % 2 == 0)
        last = k == 7
        # ---------------- drums -----------------
        if sec == 2:
            kit.dembow(bar, timbal=False, snare_vel=0.85, kick_extra=[(15, 0.6)] if k == 3 else [])
        else:
            kit.dembow(bar, kick_extra=[(7, 0.55)] if (k == 5) else [])
            kit.hats(bar, "..x...x...x...x.", open_at=(14,) if k in (3, 7) else ())
        if k == 0:
            kit.crash_at(bar, 0, 0.85 if sec in (1, 3) else 0.6, seed=sec + 1)
        if last and sec != 2:
            kit.fill_snare(bar, kind=sec % 3)
        # ---------------- bass ------------------
        if sec != 2:
            pat = BASS_A if is_a else BASS_B
            if bar == 15:   # next chord is Eb
                pat = "A1:3:2.6:0.9 G1:6:4.6 D2:11:2.6:0.9 Eb2:14:4.6"
            bass.play(S.bass, pat, bar, kind="round", bright=0.5)
        else:
            r = BO_ROOT[BO_CHORDS[k]]
            first = "" if bar == 16 else f"{r}:0:2.8 "
            end = "G1:14:4.6" if bar == 23 else f"{r}:14:1.6:0.9"
            bass.play(S.bass, f"{first}{r}:3:2.6:0.9 {r}:6:1.6:0.9 {r}:8:2.8 {r}:11:2.6:0.9 {end}", bar, kind="round", bright=0.5)
        # ---------------- music -----------------
        if sec != 2:
            m = MONT_A if is_a else MONT_B
            piano.play(S.piano, m, bar)
            piano_lo.play(S.piano, m, bar, transpose=-12, vel=0.85)
        else:
            ch = BO_CHORDS[k]
            if bar != 22:
                piano.play(S.piano, f"{BO_PIANO[ch]}:0:2.5:0.9 {BO_PIANO[ch]}:6:2:0.8 {BO_PIANO[ch]}:11:1.6:0.7", bar, strum_ms=9.0)
                bone.play(S.brass, f"{BO_BONES[ch]}:0:11:0.7", bar, seed=3)
            else:
                piano.play(S.piano, f"{BO_PIANO[ch]}:0:5", bar, strum_ms=12.0)
                bone.play(S.brass, f"{BO_BONES[ch]}:0:5:0.8", bar, seed=3)
            if bar in BO_TRUMPET:
                tpt.play(S.trumpet, BO_TRUMPET[bar], bar, vel=0.85, seed=1)
            if bar == 23:
                horns(bar, "D5:0:1.5:0.8 D5:3:1.5:0.85 D5:6:1.5:0.9 F#5:8:1.5:0.9 A5:11:1.5:0.95 C6:14:2",
                      "A4:0:1.5:0.8 A4:3:1.5:0.85 A4:6:1.5:0.9 D5:8:1.5:0.9 F#5:11:1.5:0.95 A5:14:2")
        if sec == 1:
            if bar == 15:
                horns(bar, LEAD_B_TURN, HARM_B_TURN)
            else:
                horns(bar, LEAD_A if is_a else LEAD_B, HARM_A if is_a else HARM_B)
        if sec == 3:
            if k < 4:
                horns(bar, LEAD_A if is_a else LEAD_B, HARM_A if is_a else HARM_B)
            elif bar == 31:
                horns(bar, LEAD_END, HARM_END)
            else:
                horns(bar, LEAD_A2 if is_a else LEAD_B2, HARM_A2 if is_a else HARM_B2)
        # ---------------- perc ------------------
        if sec == 2:
            if bar != 22:
                kit.bomba_bar(bar, variant=bar % 2)
            else:  # barrel solo bar
                for st, kind, v in ((0, "bass", 1.0), (3, "slap", 0.9), (4, "open", 0.8), (6, "open", 1.0), (7, "slap", 0.9),
                                    (8, "bass", 1.0), (10, "open", 0.85), (11, "slap", 0.95), (12, "open", 0.9), (13, "open", 0.95),
                                    (14, "slap", 1.0), (15, "open", 1.0)):
                    kit.barril.hit(D.barril(seed=st % 3, kind=kind), bar, st, v)
            kit.shake(bar, "X.x.X.x.X.x.X.x.", vel=1.1)
        else:
            kit.tumbao(bar, variant=bar % 2)
            kit.son_clave(bar)
            kit.shake(bar, "oxoXoxoXoxoXoxoX", vel=0.9)
            if sec == 0:
                kit.cascara_bar(bar)
            else:
                kit.campana(bar, pattern="L.h.L.hhL.h.L.hh")
                kit.guira_bar(bar, 0.85)
            if sec == 3:
                kit.martillo(bar, 0.8)
        if last:
            kit.fill_timbal(bar, kind=[2, 1, 4, 1][sec])
        elif k == 3:
            kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), bar, 14, 0.75)
            kit.fill.hit(D.timbal(seed=2, f0=kit.timbal_lo), bar, 15, 0.85)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=3), 7, 8, 0.8)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=4), 23, 8, 0.9)
    fx.hit(S.airhorn(seed=3, pattern="short", base_midi=67.0), 23, 14, 0.5)
    fx.hit(S.reverse_crash(s.beat_s * 2, seed=5), 31, 8, 0.7)
    stems = s.render_stems(STEM_FX, verbose=verbose)
    return s, stems


EXPECT = ([{"G", "Bb", "D"}, {"C", "Eb", "G", "Bb"}, {"D", "F#", "A", "C"}, {"G", "Bb", "D", "F"}] * 8
          + [{"Eb", "G", "Bb"}] * 2 + [{"D", "F#", "A", "C"}] * 2 + [{"Eb", "G", "Bb"}] * 2 + [{"D", "F#", "A", "C"}] * 2
          + [{"C", "Eb", "G"}] * 2 + [{"D", "F#", "A", "C"}] * 2 + [{"G", "Bb", "D"}] * 2 + [{"D", "F#", "A", "C"}] * 2
          + [{"G", "Bb", "D"}, {"C", "Eb", "G", "Bb"}, {"D", "F#", "A", "C"}, {"G", "Bb", "D", "F"}] * 4)


def main():
    s, stems = build()
    from lib import analysis
    lines, worst = analysis.chroma_report(stems["music"], BPM, BARS, 0.0, div=2, expected=EXPECT, label="duelo_b music")
    for k, txt, inn in lines[:8] + lines[32:40]:
        print(f"    bar {k // 2 + 1}.{k % 2 + 1}: {txt}   in-chord {100 * inn:.0f}%")
    sections = [(0, "M1 montuno"), (8, "M2 mambo"), (16, "BO bomba"), (24, "M3")]
    export_music("duelo_b", stems, BPM, BARS, KEY, loop=True, stems_out=["drums", "bass", "music", "perc"],
                 sections=sections, zoom_bars=(8, 16))
    return stems


if __name__ == "__main__":
    import time
    t = time.time()
    main()
    from lib import registry
    registry.build_manifest()
    print("done in %.1fs" % (time.time() - t))
