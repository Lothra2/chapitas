"""Shared drum-kit programming helpers for the reggaeton tracks.

Grid: 16 steps per bar.  The dembow: kick on every beat (0,4,8,12), snare /
timbal figure on steps 3, 6, 11, 14 (the 4th and 7th sixteenth of each half
bar), i.e. 3+3+2 over a four-on-the-floor kick.
"""
from __future__ import annotations

import numpy as np

from . import drums as D
from . import synths as S
from .dsp import (SR, secs, saturate, hp, lp, bp, peq, eq, compress, db2lin, highshelf, lowshelf, transient_shape)
from .seq import Song, Track, steps

KICK_STEPS = (0, 4, 8, 12)
SNARE_STEPS = ((3, 0.82), (6, 1.0), (11, 0.82), (14, 1.0))


class DembowKit:
    """Creates the standard tracks on a song and offers bar-level patterns."""

    def __init__(self, song: Song, tune=62, kick_f=52.0, snare=(196.0, 318.0), bright=1.0, levels=None,
                 conga_midi=None, perc_room=-14.0):
        self.s = song
        L = dict(kick=0.0, snare=0.0, rim=-12.0, timbal=-9.0, hat=-9.5, ohat=-12.0, shaker=-13.0, crash=-9.0,
                 conga=-9.0, bell=-10.0, guira=-12.0, clave=-9.0, fill=-3.5, bongo=-9.0, clap=-6.0)
        if levels:
            L.update(levels)
        self.L = L
        self.kick_f = kick_f
        self.snare_f = snare
        self.bright = bright
        f_tonic = 440.0 * 2 ** ((tune - 69) / 12.0)
        # tune the pitched percussion to the key (tonic / fifth)
        self.timbal_hi = f_tonic * (2.0 if f_tonic < 200 else 1.0)
        while self.timbal_hi < 330.0:
            self.timbal_hi *= 2.0
        while self.timbal_hi > 560.0:
            self.timbal_hi /= 2.0
        self.timbal_lo = self.timbal_hi * 2 ** (-5 / 12.0)
        cm = conga_midi if conga_midi is not None else tune
        fc = 440.0 * 2 ** ((cm - 69) / 12.0)
        while fc < 185.0:
            fc *= 2.0
        while fc > 320.0:
            fc /= 2.0
        self.conga_f = fc
        self.tumba_f = fc * 2 ** (-5 / 12.0)
        s = song
        drum_fx = lambda x: x
        self.kick = s.track("kick", "drums", gain_db=L["kick"], h_vel=0.015, h_ms=0.0)
        self.snare = s.track("snare", "drums", gain_db=L["snare"], sends={"plate": -17.0, "room": -12.0}, h_vel=0.04, h_ms=0.6)
        self.rim = s.track("rim", "drums", gain_db=L["rim"], pan=0.15, sends={"room": -12.0}, h_vel=0.06, h_ms=1.0)
        self.timbal = s.track("timbal", "drums", gain_db=L["timbal"], pan=-0.2, sends={"room": -10.0, "plate": -18.0}, h_vel=0.07, h_ms=1.5)
        self.hat = s.track("hat", "drums", gain_db=L["hat"], pan=0.22, sends={"room": -18.0}, h_vel=0.10, h_ms=1.5)
        self.crash = s.track("crash", "drums", gain_db=L["crash"], sends={"hall": -12.0}, h_vel=0.0)
        self.shaker = s.track("shaker", "perc", gain_db=L["shaker"], pan=-0.35, sends={"room": -16.0}, h_vel=0.12, h_ms=2.5)
        self.conga = s.track("conga", "perc", gain_db=L["conga"], pan=0.3, sends={"room": perc_room}, h_vel=0.09, h_ms=3.0)
        self.bell = s.track("bell", "perc", gain_db=L["bell"], pan=-0.4, sends={"room": perc_room}, h_vel=0.08, h_ms=2.5)
        self.guira = s.track("guira", "perc", gain_db=L["guira"], pan=0.45, sends={"room": -18.0}, h_vel=0.10, h_ms=2.5)
        self.clave = s.track("clave", "perc", gain_db=L["clave"], pan=-0.15, sends={"room": -10.0, "plate": -16.0}, h_vel=0.05, h_ms=1.5)
        self.fill = s.track("fill", "perc", gain_db=L["fill"], sends={"room": -11.0, "plate": -15.0}, h_vel=0.05, h_ms=1.0)
        self.bongo = s.track("bongo", "perc", gain_db=L["bongo"], pan=-0.3, sends={"room": perc_room}, h_vel=0.09, h_ms=3.0)
        self.casc = s.track("cascara", "perc", gain_db=L.get("cascara", -11.0), pan=-0.28, sends={"room": -12.0}, h_vel=0.08, h_ms=2.0)
        self.barril = s.track("barril", "perc", gain_db=L.get("barril", -6.0), pan=0.12, sends={"room": -11.0}, h_vel=0.07, h_ms=3.0)
        self._rr = 0

    # --- single voices -------------------------------------------------
    def _k(self, i=0):
        return D.kick(seed=i % 3, f_end=self.kick_f, tau=0.12, dur=0.40)

    def _s(self, i=0):
        return D.snare(seed=i % 4, f1=self.snare_f[0], f2=self.snare_f[1], bright=self.bright)

    # --- patterns ------------------------------------------------------
    def dembow(self, bar, kick=True, snare=True, kick_extra=(), snare_extra=(), ghost=True, timbal=True,
               kick_vel=1.0, snare_vel=1.0, drop_kick=()):
        if kick:
            for st in KICK_STEPS:
                if st in drop_kick:
                    continue
                self.kick.hit(self._k(bar + st), bar, st, kick_vel * (1.0 if st in (0, 8) else 0.96))
            for st, v in kick_extra:
                self.kick.hit(self._k(bar + int(st)), bar, st, v)
        if snare:
            for st, v in SNARE_STEPS:
                self.snare.hit(self._s(bar * 4 + st), bar, st, v * snare_vel)
                self.rim.hit(D.rim(seed=(bar + st) % 3), bar, st, v * snare_vel)
                if timbal and st in (3, 11):
                    self.timbal.hit(D.timbal(seed=(bar + st) % 3, f0=self.timbal_hi, dur=0.22, tau=0.06), bar, st, 0.8 * snare_vel)
            for st, v in snare_extra:
                self.snare.hit(self._s(bar * 4 + int(st) + 1), bar, st, v * snare_vel)
            if ghost and bar % 2 == 1:
                self.snare.hit(self._s(bar + 2), bar, 15, 0.22 * snare_vel)

    def hats(self, bar, pattern="..x...x...x...x.", open_at=()):
        for st, v in steps(pattern):
            self.hat.hit(D.hat(seed=(bar * 16 + st) % 5), bar, st, v)
        for st in open_at:
            self.hat.hit(D.hat(seed=(bar + st) % 3, open_=True, tau=0.11, dur=0.3), bar, st, 0.7)

    def shake(self, bar, pattern="oxoXoxoXoxoXoxoX", vel=1.0):
        for st, v in steps(pattern):
            self.shaker.hit(D.shaker(seed=(bar * 16 + st) % 7, accent=v > 0.9), bar, st, v * vel, ms=-6.0)

    def tumbao(self, bar, vel=1.0, variant=0):
        """Conga tumbao mapped to 16ths: heel-tip-slap-tip heel-tip-open-open."""
        for half in (0, 8):
            seq = [("mute", 0, 0.55), ("tip", 1, 0.35), ("slap", 2, 0.95), ("tip", 3, 0.35),
                   ("mute", 4, 0.55), ("tip", 5, 0.35), ("open", 6, 1.0), ("open", 7, 0.9)]
            if variant == 1 and half == 8:  # two-bar tumbao: tumba answers
                seq = [("mute", 0, 0.55), ("tip", 1, 0.35), ("slap", 2, 0.95), ("tip", 3, 0.35),
                       ("tumba", 4, 0.95), ("tumba", 5, 0.8), ("open", 6, 1.0), ("open", 7, 0.9)]
            for kind, st, v in seq:
                if kind == "tumba":
                    x = D.conga(seed=(bar + st) % 3, f0=self.tumba_f, kind="open")
                    self.conga.hit(x, bar, half + st, v * vel, pan=-0.05)
                else:
                    x = D.conga(seed=(bar + st) % 3, f0=self.conga_f, kind=kind)
                    self.conga.hit(x, bar, half + st, v * vel)

    def campana(self, bar, vel=1.0, pattern="L.h.L.hhL.h.L.hh"):
        for st, c in enumerate(pattern):
            if c == "L":
                self.bell.hit(D.cowbell(seed=st % 3, open_=True), bar, st, 1.0 * vel)
            elif c == "h":
                self.bell.hit(D.cowbell(seed=st % 3, open_=False), bar, st, 0.7 * vel)

    def son_clave(self, bar, vel=1.0, three_two=True):
        pat = (0, 3, 6, 10, 12) if three_two else (2, 4, 8, 11, 14)
        for st in pat:
            self.clave.hit(D.clave(seed=st % 3), bar, st, vel)

    def guira_bar(self, bar, vel=1.0, pattern="X.xxX.xxX.xxX.xx"):
        for st, v in steps(pattern):
            self.guira.hit(D.guira(seed=(bar + st) % 5, long_=v > 0.9), bar, st, v * vel, ms=-5.0)

    def martillo(self, bar, vel=1.0):
        hi, lo = self.conga_f * 2.0, self.conga_f * 1.5
        for half in (0, 8):
            for st, kind, f, v in ((0, "open", hi, 0.9), (1, "mute", hi, 0.4), (2, "open", hi, 0.7), (3, "mute", hi, 0.4),
                                   (4, "open", hi, 0.9), (5, "mute", hi, 0.4), (6, "open", lo, 1.0), (7, "mute", hi, 0.4)):
                self.bongo.hit(D.bongo(seed=(bar + st) % 3, f0=f, kind=kind), bar, half + st, v * vel)

    def cascara_bar(self, bar, vel=1.0, three_two=True):
        """Cascara (paila) for son clave, 16 steps = one clave."""
        pat = "X.xX.x.xX.x.Xx.x" if three_two else "X.x.Xx.xX.xX.x.x"
        for st, v in steps(pat):
            self.casc.hit(D.cascara(seed=(bar + st) % 4, accent=v > 0.9), bar, st, v * vel)

    def bomba_bar(self, bar, vel=1.0, variant=0):
        """Bomba-flavoured barrel pattern per half bar: bass . . slap . . open open
        (a tresillo with a doubled last stroke), cua sticks play the cinquillo."""
        for half in (0, 8):
            seq = [("bass", 0, 0.95), ("slap", 3, 0.8), ("open", 6, 1.0), ("open", 7, 0.85)]
            if variant == 1 and half == 8:      # subidor-style answer
                seq = [("bass", 0, 0.95), ("open", 2, 0.7), ("slap", 3, 0.85), ("open", 5, 0.8), ("open", 6, 1.0), ("slap", 7, 0.9)]
            for kind, st, v in seq:
                self.barril.hit(D.barril(seed=(bar + st) % 3, kind=kind), bar, half + st, v * vel)
            for st, v in steps("x.xx.xx."):
                self.casc.hit(D.rim(seed=(bar + st) % 3, f0=1350.0), bar, half + st, 0.8 * v * vel, pan=0.35)

    def crash_at(self, bar, step=0.0, vel=1.0, seed=0):
        self.crash.hit(D.crash(seed=seed), bar, step, vel, human=False)

    # --- fills ----------------------------------------------------------
    def fill_timbal(self, bar, kind=0, vel=1.0):
        """Timbal fills in the last beat(s) of `bar`."""
        hi, lo = self.timbal_hi, self.timbal_lo
        T = lambda f, s=0, d=0.42: D.timbal(seed=s, f0=f, dur=d)
        if kind == 0:      # pa-pa-pa-PUM: three highs and a low on the 'a'
            for st, f, v in ((12, hi, 0.8), (13, hi, 0.85), (14, hi, 0.95), (15, lo, 1.0)):
                self.fill.hit(T(f, st % 3), bar, st, v * vel)
        elif kind == 1:    # abanico: accelerating roll into the downbeat
            r = D.roll(D.timbal, 7, self.s.step_s * 3.6, v0=0.3, v1=1.0, accel=0.5, seed=bar, f0=hi, dur=0.2, tau=0.05)
            self.fill.hit(r, bar, 12, vel, human=False)
            self.fill.hit(T(hi, 1), bar + 1, 0, 1.0 * vel)
        elif kind == 2:    # syncopated hi-hi-lo . hi lo-lo
            for st, f, v in ((8, hi, 0.8), (9.5, hi, 0.75), (11, lo, 0.9), (12, hi, 0.85), (13, hi, 0.8), (14, lo, 1.0), (15, lo, 0.95)):
                self.fill.hit(T(f, int(st) % 3), bar, st, v * vel)
        elif kind == 3:    # 32nd-note snare-like roll on high timbal, two beats, crescendo
            r = D.roll(D.timbal, 16, self.s.step_s * 8, v0=0.2, v1=1.0, seed=bar + 3, f0=hi, dur=0.16, tau=0.04)
            self.fill.hit(r, bar, 8, vel, human=False)
        elif kind == 4:    # descending toms/timbales triplet feel
            for st, f, v in ((10, hi * 1.19, 0.8), (11.33, hi, 0.85), (12.67, lo, 0.9), (14, lo * 0.84, 1.0)):
                self.fill.hit(T(f, int(st) % 3), bar, st, v * vel)

    def fill_snare(self, bar, kind=0, vel=1.0):
        """Small snare variations that stay inside the drums stem."""
        if kind == 0:
            for st, v in ((12, 0.5), (13, 0.62), (15, 0.8)):
                self.snare.hit(self._s(st), bar, st, v * vel)
        elif kind == 1:
            for st, v in ((13, 0.6), (15, 0.75), (15.5, 0.85)):
                self.snare.hit(self._s(int(st)), bar, st, v * vel)
        elif kind == 2:  # roll 16ths last beat
            for k, st in enumerate((12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5)):
                self.snare.hit(self._s(k), bar, st, (0.3 + 0.08 * k) * vel)


def drum_bus(x):
    """Punchy, slightly raw: parallel compression + soft clip of the peaks."""
    y = compress(x, thresh_db=-16.0, ratio=4.0, attack=0.012, release=0.11, knee_db=6.0, mix=0.45, makeup_db=5.0)
    y = saturate(y, 3.5, "tanh", oversample=4, makeup=False) * db2lin(-1.0)
    return y


def bass_bus(x, excite_db=-7.0):
    """Clean lows + a parallel harmonic exciter so the bass line still reads
    on phone/tablet speakers that roll off below ~200 Hz."""
    y = lp(x, 5200.0, 2)
    y = peq(y, 110.0, 1.5, 0.9)
    y = peq(y, 900.0, 2.0, 1.0)
    b = bp(x, 60.0, 260.0, 2)
    ref = np.sqrt(np.mean(b ** 2)) + 1e-12
    h = saturate(b / (4.0 * ref), 16.0, "asym", oversample=4, makeup=False)
    h = bp(h, 230.0, 1900.0, 2)
    h *= ref / (np.sqrt(np.mean(h ** 2)) + 1e-12)
    return y + db2lin(excite_db) * h


def music_bus(x):
    y = hp(x, 130.0, 2)
    y = compress(y, thresh_db=-12.0, ratio=2.0, attack=0.015, release=0.18, knee_db=8.0, makeup_db=0.0)
    return y


def perc_bus(x):
    y = hp(x, 110.0, 2)
    y = compress(y, thresh_db=-12.0, ratio=2.5, attack=0.008, release=0.12, knee_db=6.0, makeup_db=0.0)
    return y


STEM_FX = {"drums": drum_bus, "bass": bass_bus, "music": music_bus, "perc": perc_bus}
