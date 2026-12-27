"""Stingers (non-looping, start on the downbeat, natural tails).

All the in-game ones stay inside D minor pentatonic (D F G A C) plus Bb, the
notes shared by the gameplay loops (D minor, G minor, D phrygian), so they sit
on top of whatever loop is running.

  sting_playball  3.8 s  timbal roll + rising horns into one big hit ("cue" = time of that downbeat)
  sting_hit       1.6 s  quick rising run into an F major stab
  sting_out       1.6 s  two-hit closing break (C5 -> Dm)
  sting_ponche    2.5 s  descending horn riff, then ba-dum-tss
  sting_inning    3.1 s  timbal break + three horn hits (Bb, C, Dm)
  sting_jonron    5 s    two-bar triumphant mambo riff, air horn, timbal fill
  sting_victoria  10 s   four-bar celebration: montuno, mambo horns, cha-cha-cha ending
  sting_derrota   5.5 s  tired descending trombones that deflate, flop, "ting"

Run:  python3 music_stingers.py [keys...]
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, analysis, registry, synths as S, drums as D
from lib.dsp import SR, TWO_PI, secs, saturate, sine, fade, env_points, db2lin, mono
from lib.kit import DembowKit, STEM_FX
from lib.seq import Song, export_music

ALLOWED = ("D", "F", "G", "A", "C", "Bb")       # pentatonic + Bb


def band(name, bpm, bars, tail=3.0, tune=62, seed=1, rev=1.0):
    s = Song(name, bpm, bars, seed=seed, tail=tail, loop=False)
    for fxp in s.fx_params.values():        # rev < 1: tighter rooms for the short stingers
        fxp["t60"] *= rev
    kit = DembowKit(s, tune=tune, kick_f=52.0, levels=dict(fill=-2.0, bell=-8.5, conga=-7.0, timbal=-9.0))
    soft = lambda x: saturate(x, 5.0, "tanh", oversample=2)
    t = SimpleNamespace(
        bass=s.track("bass", "bass", gain_db=-6.0, h_vel=0.02),
        tpt=s.track("trumpet", "music", gain_db=-5.0, pan=0.16, sends={"plate": -11.0, "hall": -15.0}, h_vel=0.03, h_ms=1.5),
        tpt2=s.track("trumpet2", "music", gain_db=-7.5, pan=0.3, sends={"plate": -11.0, "hall": -15.0}, h_vel=0.03, h_ms=2.5),
        bone=s.track("trombone", "music", gain_db=-6.5, pan=-0.12, sends={"plate": -12.0, "hall": -15.0}, h_vel=0.03, h_ms=2.5),
        piano=s.track("piano", "music", gain_db=-7.0, pan=-0.2, sends={"room": -11.0, "plate": -17.0}, h_vel=0.05, h_ms=2.0, fx=soft),
        fx=s.track("fx", "perc", gain_db=-7.0, sends={"hall": -10.0}, h_vel=0.0),
    )
    return s, kit, t


def horns(t, bar, lead, harm=None, low=None, vel=1.0):
    """lead = trumpet 1, harm = trumpet 2, low = trombones (default: lead an octave down)."""
    t.tpt.play(S.trumpet, lead, bar, vel=vel, seed=1)
    if harm:
        t.tpt2.play(S.trumpet, harm, bar, vel=vel * 0.9, seed=2)
    if low is None:
        t.bone.play(S.brass, lead, bar, transpose=-12, vel=vel * 0.95, seed=3)
    elif low:
        t.bone.play(S.brass, low, bar, vel=vel * 0.95, seed=3)


def droop(x, start=0.25, semis=-7.0, stretch=1.7, power=1.4):
    """The note sags in pitch and level after `start` seconds, like a horn
    player running out of air."""
    x = mono(x)
    n = len(x)
    m = int(n * stretch)
    t = np.arange(m) / SR
    u = np.clip((t - start) / max(1e-3, m / SR - start), 0.0, 1.0)
    pos = np.cumsum(2.0 ** (semis * u ** power / 12.0))
    pos = pos[pos < n - 1]
    y = np.interp(pos, np.arange(n), x)
    return fade(y * (1.0 - 0.75 * u[: len(y)] ** 1.5), 0.0, 0.08)


# ---------------------------------------------------------------------------
def sting_playball():
    s, kit, t = band("sting_playball", 100, 1, tail=3.0, rev=0.75)
    hi = kit.timbal_hi
    kit.fill.hit(D.roll(D.timbal, 15, s.bar_s * 0.96, v0=0.12, v1=1.0, accel=0.7, seed=4, f0=hi, dur=0.18, tau=0.05), 0, 0, 0.9, human=False)
    t.fx.hit(S.riser(s.bar_s, seed=2), 0, 0, 0.55)
    for st, v in ((0, 0.75), (4, 0.8), (8, 0.9), (12, 1.0)):
        kit.kick.hit(kit._k(st), 0, st, v)
        kit.bell.hit(D.cowbell(seed=st % 3, open_=True), 0, st, 0.5 + 0.04 * st)
    horns(t, 0, "A4:8:1.6:0.7 C5:10:1.6:0.78 D5:12:1:0.84 F5:13:1:0.9 G5:14:1:0.95 A5:15:1:1.0",
          "F4:8:1.6:0.7 A4:10:1.6:0.78 A4:12:1:0.84 C5:13:1:0.9 D5:14:1:0.95 F5:15:1:1.0")
    # the downbeat
    horns(t, 1, "D6:0:5", "A5:0:5", "D4+A4+D5+F5:0:5")
    t.bass.play(S.bass, "D2:0:5", 1, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 1, 0, 1.0)
    kit.snare.hit(kit._s(0), 1, 0, 0.9)
    kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_lo), 1, 0, 1.0)
    kit.crash.hit(D.crash(seed=2, dur=1.6, tau=0.38), 1, 0, 1.0, human=False)
    t.fx.hit(S.impact(seed=1, dur=1.2), 1, 0, 0.5)
    t.fx.hit(S.airhorn(seed=5, pattern="double", base_midi=65.0), 1, 0, 0.42)
    return s, dict(key="D minor", extra={"cue": round(s.bar_s, 4)}, floor=-48.0)


def sting_hit():
    s, kit, t = band("sting_hit", 112, 1, tail=2.0, tune=65, rev=0.5)
    horns(t, 0, "C5:0:1:0.85 D5:1:1:0.9 F5:2:1:0.95 A5:3:5:1.0", "G4:0:1:0.85 A4:1:1:0.9 C5:2:1:0.95 F5:3:5:1.0",
          "C4:0:1:0.8 D4:1:1:0.85 F4:2:1:0.9 F3+C4+F4:3:5:1.0")
    t.bass.play(S.bass, "C2:0:2.6:0.9 F2:3:5", 0, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 0, 0, 0.95)
    kit.kick.hit(kit._k(1), 0, 3, 1.0)
    kit.snare.hit(kit._s(1), 0, 3, 0.8)
    kit.bell.hit(D.cowbell(seed=0, open_=True), 0, 0, 0.8)
    kit.bell.hit(D.cowbell(seed=1, open_=True), 0, 3, 1.0)
    kit.fill.hit(D.timbal(seed=0, f0=kit.timbal_hi, dur=0.2, tau=0.05), 0, 2.4, 0.6)
    kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), 0, 3, 1.0)
    kit.crash.hit(D.crash(seed=4, dur=1.1, tau=0.22), 0, 3, 0.6, human=False)
    return s, dict(key="F major", floor=-44.0)


def sting_out():
    s, kit, t = band("sting_out", 100, 1, tail=2.0, rev=0.5)
    horns(t, 0, "C5:0:2:0.9 D5:3:5:1.0", "G4:0:2:0.9 F4+A4:3:5:1.0", "C3+G3:0:2:0.9 D3+A3:3:5:1.0")
    t.bass.play(S.bass, "C2:0:2.2:0.9 D2:3:5", 0, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 0, 0, 0.95)
    kit.fill.hit(D.timbal(seed=0, f0=kit.timbal_lo), 0, 0, 0.9)
    kit.kick.hit(kit._k(1), 0, 3, 1.0)
    kit.snare.hit(kit._s(0), 0, 3, 1.0)
    kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_lo * 0.75), 0, 3, 1.0)
    kit.crash.hit(D.crash(seed=5, dur=1.0, tau=0.2), 0, 3, 0.45, human=False)
    return s, dict(key="D minor", floor=-44.0)


def sting_ponche():
    s, kit, t = band("sting_ponche", 110, 1, tail=2.5, rev=0.6)
    last = lambda m, d, v, **kw: droop(S.brass(m, d, v, **kw), start=0.16, semis=-4.0, stretch=1.35)
    horns(t, 0, "A4:0:2:0.95 G4:2:2:0.9 F4:4:2:0.9", "F4:0:2:0.95 D4:2:2:0.9 C4:4:2:0.9", "A3:0:2:0.95 G3:2:2:0.9 F3:4:2:0.9")
    t.bone.play(last, "D3+A3+D4:6:3.2", 0, seed=3)
    t.tpt.play(S.trumpet, "D4:6:2.6:0.9", 0, seed=1)
    t.bass.play(S.bass, "D2:6:3", 0, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 0, 0, 0.9)
    kit.kick.hit(kit._k(1), 0, 6, 0.95)
    # ba-dum-tss
    kit.fill.hit(D.timbal(seed=0, f0=kit.timbal_hi, dur=0.25, tau=0.07), 0, 10, 0.85)
    kit.fill.hit(D.tom(seed=1, f0=112.0, dur=0.4, tau=0.12), 0, 11.5, 1.0)
    kit.kick.hit(kit._k(2), 0, 11.5, 0.85)
    tss = D.crash(seed=7, dur=0.9, tau=0.16)
    kit.crash.hit(tss, 0, 13, 0.75, human=False)
    kit.hat.hit(D.hat(seed=1, open_=True, tau=0.16, dur=0.6), 0, 13, 1.0)
    kit.snare.hit(D.rim(seed=1), 0, 13, 0.9)
    return s, dict(key="D minor", floor=-44.0)


def sting_inning():
    s, kit, t = band("sting_inning", 100, 1, tail=2.5, rev=0.6)
    hi, lo = kit.timbal_hi, kit.timbal_lo
    for st, f, v in ((0, hi, 0.9), (1.5, hi, 0.7), (3, lo, 0.9), (4, hi, 0.8), (5, hi, 0.75), (6, lo, 0.95), (7, lo, 0.9)):
        kit.fill.hit(D.timbal(seed=int(st * 2) % 3, f0=f, dur=0.3), 0, st, v)
    for st in (0, 4):
        kit.kick.hit(kit._k(st), 0, st, 0.9)
        kit.bell.hit(D.cowbell(seed=st % 3, open_=True), 0, st, 0.9)
    for st, kind, v in ((2, "slap", 0.8), (6, "open", 0.9), (7, "open", 0.8)):
        kit.conga.hit(D.conga(seed=st % 3, f0=kit.conga_f, kind=kind), 0, st, v)
    horns(t, 0, "F5:8:1.5:0.9 G5:10:1.5:0.95 A5:12:5:1.0", "D5:8:1.5:0.9 C5:10:1.5:0.95 F5:12:5:1.0",
          "Bb3+F4:8:1.5:0.9 C4+G4:10:1.5:0.95 D4+A4:12:5:1.0")
    t.bass.play(S.bass, "Bb1:8:1.6:0.95 C2:10:1.6:0.95 D2:12:5", 0, kind="saw", bright=0.3)
    for st, v in ((8, 0.9), (10, 0.95), (12, 1.0)):
        kit.kick.hit(kit._k(st), 0, st, v)
        kit.snare.hit(kit._s(st), 0, st, 0.75 * v)
    kit.crash.hit(D.crash(seed=6, dur=1.4, tau=0.3), 0, 12, 0.8, human=False)
    return s, dict(key="D minor", floor=-46.0)


def sting_jonron():
    s, kit, t = band("sting_jonron", 108, 2, tail=2.6, tune=65, rev=0.75)
    kit.dembow(0, ghost=False)
    kit.crash_at(0, 0, 1.0, seed=1)
    kit.campana(0, pattern="L.h.L.hhL.h.L.hh")
    kit.tumbao(0)
    kit.guira_bar(0, 0.9)
    kit.fill_timbal(0, kind=0)
    t.bass.play(S.bass, "F2:0:2.6 F2:3:2.6 F2:6:1.6:0.9 Bb1:8:2.6 Bb1:11:1:0.9 C2:12:2 C2:14:1.6:0.9", 0, kind="saw", bright=0.3)
    horns(t, 0, "F5:0:2 F5:3:1.5 A5:4:2 C6:6:2 D6:8:3 D6:11:1.3 C6:12:2 A5:14:1 C6:15:1",
          "C5:0:2 C5:3:1.5 F5:4:2 A5:6:2 Bb5:8:3 Bb5:11:1.3 G5:12:2 F5:14:1 G5:15:1")
    # bar 2: the big chord, air horn, pa-pa-PUM
    horns(t, 1, "C6:0:5.5", "A5:0:5.5", "F3+C4+F4+A4:0:5.5")
    t.bass.play(S.bass, "F2:0:5.5 F2:8:4.5", 1, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 1, 0, 1.0)
    kit.snare.hit(kit._s(0), 1, 0, 0.85)
    kit.crash_at(1, 0, 0.9, seed=2)
    t.fx.hit(S.airhorn(seed=7, pattern="triple", base_midi=65.0), 1, 1, 0.5)
    kit.fill.hit(D.timbal(seed=0, f0=kit.timbal_hi), 1, 6, 0.85)
    kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), 1, 7, 0.95)
    kit.fill.hit(D.timbal(seed=2, f0=kit.timbal_lo), 1, 8, 1.0)
    horns(t, 1, "F5+C6:8:4.5", "A5:8:4.5", "F3+C4+F4+A4:8:4.5")
    kit.kick.hit(kit._k(1), 1, 8, 1.0)
    kit.snare.hit(kit._s(1), 1, 8, 0.9)
    kit.crash.hit(D.crash(seed=3, dur=1.6, tau=0.38), 1, 8, 1.0, human=False)
    return s, dict(key="F major", floor=-48.0, sections=[(0, "riff"), (1, "chord + horn + cierre")])


MONT = {
    "F": "A4+C5:1:1.5:0.8 F5:3:1.6 A4+C5:5:1.5:0.8 F5:7:2.4 A4+C5:8:1.5:0.85 F5:10:1.5 A4+C5:11:1.5:0.8 G5:13:1.6 F5:15:2.4",
    "Bb": "Bb4+D5:1:1.5:0.8 F5:3:1.6 Bb4+D5:5:1.5:0.8 G5:7:2.4 Bb4+D5:8:1.5:0.85 G5:10:1.5 Bb4+D5:11:1.5:0.8 F5:13:1.6 D5:15:2.4",
    "GmC": "Bb4+D5:1:1.5:0.8 G5:3:1.6 Bb4+D5:5:1.5:0.8 F5:7:2.4 Bb4+C5:8:1.5:0.85 G5:10:1.5 Bb4+C5:11:1.5:0.8 G5:13:1.6 C5:15:2.4",
}


def sting_victoria():
    s, kit, t = band("sting_victoria", 108, 4, tail=2.6, tune=65, rev=0.8)
    bass = ["F2:0:2.6 F2:3:2.6 F2:6:1.6:0.9 F2:8:2.6 F2:11:2.6 C2:14:1.6:0.9",
            "Bb1:0:2.6 Bb1:3:2.6 Bb1:6:1.6:0.9 Bb1:8:2.6 Bb1:11:2.6 D2:14:1.6:0.9",
            "G1:0:2.6 G1:3:2.6 G1:6:1.6:0.9 C2:8:2.6 C2:11:2.6 C2:14:1.6:0.9"]
    lead = ["C5:0:2 F5:2:1 A5:3:3 A5:6:2 G5:8:2 F5:10:1 A5:11:3 C6:14:2",
            "D6:0:3 Bb5:3:3 D6:6:2 C6:8:3 Bb5:11:3 G5:14:2",
            "Bb5:0:2 G5:2:1 Bb5:3:3 D6:6:2 C5:8:1 D5:9:1 F5:10:1 G5:11:1 A5:12:1 C6:13:1 D6:14:2"]
    harm = ["A4:0:2 C5:2:1 F5:3:3 F5:6:2 D5:8:2 C5:10:1 F5:11:3 A5:14:2",
            "Bb5:0:3 F5:3:3 Bb5:6:2 A5:8:3 F5:11:3 D5:14:2",
            "G5:0:2 D5:2:1 G5:3:3 Bb5:6:2 A4:8:1 Bb4:9:1 C5:10:1 D5:11:1 F5:12:1 G5:13:1 Bb5:14:2"]
    for bar in range(3):
        kit.dembow(bar, ghost=False, kick_extra=[(15, 0.6)] if bar == 1 else [])
        kit.hats(bar, "..x...x...x...x.", open_at=(14,) if bar == 1 else ())
        kit.campana(bar, pattern="L.h.L.hhL.h.L.hh")
        kit.tumbao(bar, variant=bar % 2)
        kit.guira_bar(bar, 0.9)
        kit.shake(bar, "oxoXoxoXoxoXoxoX", vel=0.9)
        t.bass.play(S.bass, bass[bar], bar, kind="saw", bright=0.3)
        m = MONT[("F", "Bb", "GmC")[bar]]
        t.piano.play(S.piano, m, bar)
        t.piano.play(S.piano, m, bar, transpose=-12, vel=0.7)
        horns(t, bar, lead[bar], harm[bar])
    kit.crash_at(0, 0, 1.0, seed=1)
    kit.fill.hit(D.timbal(seed=1, f0=kit.timbal_hi), 1, 14, 0.75)
    kit.fill.hit(D.timbal(seed=2, f0=kit.timbal_lo), 1, 15, 0.85)
    kit.fill_timbal(2, kind=3)
    t.fx.hit(S.reverse_crash(s.beat_s * 2, seed=3), 2, 8, 0.8)
    # bar 4: arrival, abanico, cha-cha-cha
    horns(t, 3, "F6:0:6.5", "C6:0:6.5", "F3+C4+F4+A4:0:6.5")
    t.piano.play(S.piano, "F3+C4+F4+A4+C5+F5:0:7", 3, strum_ms=11.0)
    t.bass.play(S.bass, "F2:0:6.5 F2:8:1.6 F2:10:1.6 F2:12:5", 3, kind="saw", bright=0.3)
    kit.kick.hit(kit._k(0), 3, 0, 1.0)
    kit.snare.hit(kit._s(0), 3, 0, 0.85)
    kit.crash_at(3, 0, 1.0, seed=2)
    t.fx.hit(S.airhorn(seed=9, pattern="triple", base_midi=65.0), 3, 1, 0.45)
    kit.fill.hit(D.roll(D.timbal, 11, s.step_s * 5.6, v0=0.2, v1=0.95, accel=0.5, seed=8, f0=kit.timbal_hi, dur=0.18, tau=0.05), 3, 2.2, 0.9, human=False)
    horns(t, 3, "F5:8:1.5:0.9 A5:10:1.5:0.95 C6:12:5:1.0", "C5:8:1.5:0.9 F5:10:1.5:0.95 A5:12:5:1.0",
          "F3+C4+A4:8:1.5:0.9 F3+C4+A4:10:1.5:0.95 F3+C4+F4+A4:12:5:1.0")
    t.piano.play(S.piano, "A4+C5+F5:8:1.5:0.9 A4+C5+F5:10:1.5:0.95 F4+A4+C5+F5:12:5:1.0", 3)
    for st, v in ((8, 0.9), (10, 0.95), (12, 1.0)):
        kit.kick.hit(kit._k(st), 3, st, v)
        kit.snare.hit(kit._s(st), 3, st, 0.8 * v)
        kit.fill.hit(D.timbal(seed=st % 3, f0=kit.timbal_lo if st == 12 else kit.timbal_hi), 3, st, v)
        kit.bell.hit(D.cowbell(seed=st % 3, open_=True), 3, st, v)
    kit.crash.hit(D.crash(seed=4, dur=1.7, tau=0.4), 3, 12, 1.0, human=False)
    return s, dict(key="F major", floor=-48.0, sections=[(0, "F"), (1, "Bb"), (2, "Gm7 - C"), (3, "F: abanico + cha-cha-cha")],
                   allowed=ALLOWED)


def sting_derrota():
    s, kit, t = band("sting_derrota", 80, 2, tail=3.0, rev=0.7)
    sag = lambda m, d, v, **kw: droop(S.brass(m, d, v, **kw), start=0.30, semis=-7.0, stretch=1.9)
    sag_t = lambda m, d, v, **kw: droop(S.trumpet(m, d, v, **kw), start=0.30, semis=-7.0, stretch=1.9)
    # three tired sighs, each a step lower, then the long note that runs out of air
    t.bone.play(S.brass, "A3+A4:0:2.5:0.9 G3+G4:3:2.5:0.85 F3+F4:6.25:3:0.85", 0, seed=3)
    t.tpt2.play(S.trumpet, "F4:0:2.5:0.8 D4:3:2.5:0.75 D4:6.25:3:0.75", 0, seed=2)
    t.bone.play(sag, "Bb2+D4:10:6:0.95", 0, seed=3)
    t.tpt2.play(sag_t, "F4:10:6:0.7", 0, seed=2)
    t.bass.play(S.bass, "D2:0:2.4:0.8 C2:3:2.4:0.8 Bb1:6.25:3:0.8", 0, kind="round", bright=0.4)
    for st, kind, v in ((0, "mute", 0.8), (3, "mute", 0.7), (6.25, "open", 0.75)):
        kit.conga.hit(D.conga(seed=int(st) % 3, f0=kit.tumba_f, kind=kind), 0, st, v)
    kit.fill.hit(D.tom(seed=2, f0=92.0, dur=0.5, tau=0.16), 0, 10, 0.9)
    kit.kick.hit(kit._k(0), 0, 10, 0.8)
    # falling whistle while the horns deflate
    n = secs(0.62)
    u = np.arange(n) / n
    f = 1250.0 * (300.0 / 1250.0) ** (u ** 0.8) * (1 + 0.012 * np.sin(TWO_PI * 9.0 * np.arange(n) / SR))
    wh = (sine(f) + 0.2 * sine(2 * f)) * env_points(n, [(0, 0), (0.03, 0.9), (0.45, 0.7), (0.62, 0.0)])
    t.fx.hit(wh, 0, 14.5, 0.33)
    # flop ... ting
    kit.fill.hit(D.tom(seed=3, f0=70.0, dur=0.55, tau=0.18), 1, 4.5, 1.0)
    kit.kick.hit(kit._k(1), 1, 4.5, 0.7)
    kit.bell.hit(S.bell(96, 0.7, 0.9, ratio=3.5, index=1.6, tau=0.3), 1, 6.5, 0.55)
    return s, dict(key="D minor", floor=-44.0, allowed=ALLOWED + ("E",))


STINGERS = {
    "sting_playball": sting_playball, "sting_ponche": sting_ponche, "sting_out": sting_out, "sting_hit": sting_hit,
    "sting_jonron": sting_jonron, "sting_inning": sting_inning, "sting_victoria": sting_victoria, "sting_derrota": sting_derrota,
}


def in_scale_share(x, allowed=ALLOWED):
    """Share of pitched energy (95-1100 Hz) on the allowed pitch classes."""
    m = mono(x)
    P = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    f = np.fft.rfftfreq(len(m), 1.0 / SR)
    sel = (f >= 95.0) & (f <= 1100.0)
    midi = 69.0 + 12.0 * np.log2(f[sel] / 440.0)
    near = np.round(midi)
    ok = np.abs(midi - near) < 0.35
    c = np.bincount(near[ok].astype(int) % 12, weights=P[sel][ok], minlength=12)
    idx = [analysis.NOTE_NAMES.index(a) for a in allowed]
    return float(c[idx].sum() / (c.sum() + 1e-30)), {analysis.NOTE_NAMES[i]: round(100 * c[i] / c.sum(), 1) for i in np.argsort(c)[::-1][:6]}


def build(only=None, verbose=False):
    report, items = [], []
    for key, fn in STINGERS.items():
        if only and key not in only:
            continue
        s, opt = fn()
        stems = s.render_stems(STEM_FX, verbose=verbose)
        share, top = in_scale_share(stems["music"], opt.get("allowed", ALLOWED))
        st, mix, info = export_music(key, stems, int(s.bpm), s.bars, opt["key"], loop=False, target_momentary=-11.0,
                                     sections=opt.get("sections"), extra=opt.get("extra"), verbose=False,
                                     tail_floor_db=opt.get("floor", -52.0), gain=0.9)
        items.append((key, mono(mix)))
        report.append({"key": key, "dur": round(len(mix) / SR, 2), "lufs": info["mp3"]["lufs"], "tp": info["mp3"]["true_peak"],
                       "mom": round(info["momentary_max_lufs"], 1), "limit_gr": round(info["limit_gr_db_max"], 1),
                       "in_scale_pct": round(100 * share, 1), "top": top, **(opt.get("extra") or {})})
    if items and not only:
        analysis.contact_sheet(items, os.path.join(aio.ANA_DIR, "music_stingers.png"), "stingers", fmin=40.0, cols=4, nfft=2048, hop=256)
    return report


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    for r in build(only):
        print(r)
    registry.build_manifest()
