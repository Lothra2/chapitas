"""amb_barrio_tarde - 48 s seamless stereo loop: a Caracas street at dusk.

Bed (exactly periodic over the loop, built from FFT-synthesised noise):
city hum far below, light wind in gusts, evening crickets, a muffled radio
beat somewhere.  Events (all kept away from the seam): a great kiskadee
"cristofue" call, dogs answering each other, a motorcycle climbing far away,
children playing, a pair of macaws crossing overhead.  No melodic content.

Run:  python3 ambience.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, analysis, registry, drums as D
from lib.dsp import (SR, TWO_PI, rng, secs, white, bp, hp, lp, reson, hann_env, saw, sine, pulse, env_points,
                     periodic_noise, pan, reverb, mix_into, periodic_process, db2lin, lin2db, peak)

T = 48.0
N = secs(T)
tt = np.arange(N) / SR


def _norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def lfo(cycles, phase=0.0):
    """Sine with an integer number of cycles per loop (keeps the bed periodic)."""
    return np.sin(TWO_PI * cycles * tt / T + phase)


# ---------------------------------------------------------------------------
# bed
# ---------------------------------------------------------------------------
def bed():
    hum_shape = lambda f: (f > 28.0) / (1.0 + (f / 110.0) ** 2) / (1.0 + (f / 900.0) ** 4)
    wash_shape = lambda f: (f / 300.0) ** 2 / (1.0 + (f / 300.0) ** 2) / (1.0 + (f / 1400.0) ** 4)
    wind_shape = lambda f: (f / 420.0) ** 2 / (1.0 + (f / 420.0) ** 2) / (1.0 + (f / 2600.0) ** 4)
    leaf_shape = lambda f: (f / 3500.0) ** 4 / (1.0 + (f / 3500.0) ** 4) / (1.0 + (f / 9000.0) ** 6)
    out = np.zeros((N, 2))
    c = periodic_noise(N, 1, hum_shape)
    for ch, sd in enumerate((2, 3)):
        hum = 0.7 * c + 0.7 * periodic_noise(N, sd, hum_shape)
        out[:, ch] += db2lin(-33.0) * hum * (1.0 + 0.22 * lfo(3, 0.4 + ch) + 0.12 * lfo(7, 1.9))
        wash = periodic_noise(N, 10 + sd, wash_shape)
        out[:, ch] += db2lin(-41.0) * wash * (1.0 + 0.3 * lfo(2, 2.2 + 0.7 * ch) + 0.2 * lfo(5, 0.3))
        gust = np.clip(0.38 + 0.40 * lfo(5, 1.0 + 0.5 * ch) + 0.30 * lfo(8, 4.0 - 0.4 * ch) + 0.2 * lfo(13, 2.5), 0.05, 1.5) ** 1.5
        out[:, ch] += db2lin(-40.0) * periodic_noise(N, 20 + sd, wind_shape) * gust
        out[:, ch] += db2lin(-50.0) * periodic_noise(N, 30 + sd, leaf_shape) * gust ** 2
    return out


def crickets():
    out = np.zeros((N, 2))

    def chirper(period, f, pulses, gap, pan_p, level_db, phase, cyc):
        chirp = np.zeros(period)
        pl = secs(0.014)
        p = np.sin(TWO_PI * f * np.arange(pl) / SR) * np.hanning(pl)
        for k in range(pulses):
            mix_into(chirp, p, secs(0.02 + k * gap), 0.7 + 0.3 * (k / max(1, pulses - 1)))
        y = np.tile(chirp, N // period)
        assert len(y) == N
        y *= 0.7 + 0.3 * lfo(cyc, phase)
        out[:] += pan(y, pan_p) * db2lin(level_db)

    chirper(22050, 4350.0, 3, 0.030, 0.6, -34.0, 0.0, 3)      # 2 chirps/s
    chirper(29400, 4720.0, 2, 0.034, -0.5, -36.0, 2.0, 4)     # 1.5 chirps/s
    chirper(14700, 3980.0, 4, 0.022, 0.15, -41.0, 4.0, 5)     # further away
    # tree-cricket trill: 45 pulses/s, in 3 s phrases
    per = 980
    pulse_ = np.zeros(per)
    pl = secs(0.011)
    mix_into(pulse_, np.sin(TWO_PI * 3100.0 * np.arange(pl) / SR) * np.hanning(pl), 0, 1.0)
    trill = np.tile(pulse_, N // per)
    gate = np.clip(0.5 + 2.2 * np.sin(TWO_PI * 12 * tt / T + 0.8), 0.0, 1.0)
    out += pan(trill * gate, -0.8) * db2lin(-40.0)
    # "starting": thinner at the top of the loop, fuller by 38 s, easing back before the seam
    swell = 0.45 + 0.55 * (0.5 - 0.5 * np.cos(TWO_PI * np.clip(tt / 38.0, 0, 1) * 0.5)) ** 1.0
    back = np.clip((tt - 38.0) / 10.0, 0, 1)
    swell = swell * (1 - back) + (0.45 + 0.55 * (0.5 + 0.5 * np.cos(np.pi * back))) * back
    return out * swell[:, None]


def radio():
    """Somebody's stereo two blocks away: only the muffled dembow thump gets here."""
    y = np.zeros(N + secs(1.0))
    k = D.kick(seed=0, f_end=58.0, click=0.1, tau=0.11, dur=0.3)
    sn = D.snare(seed=0)
    for bar in range(20):                                    # 100 bpm: 20 bars = 48 s
        for st in (0, 4, 8, 12):
            mix_into(y, k, secs(bar * 2.4 + st * 0.15), 1.0)
        for st in (3, 6, 11, 14):
            mix_into(y, sn, secs(bar * 2.4 + st * 0.15), 0.25)
    y = y[:N]
    y = lp(y, 260.0, 2) + 0.12 * bp(y, 300.0, 900.0, 2)
    env = (0.5 - 0.5 * np.cos(TWO_PI * tt / T)) ** 1.5       # drifts in and out with the wind; silent at the seam
    return pan(y * env, 0.45) * db2lin(-27.0)


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def far(x, pan_p, lp_hz=2500.0, wet=0.6, t60=1.6, seed=1):
    y = lp(x, lp_hz, 2)
    d = pan(y, pan_p)
    w = reverb(y, t60=t60, predelay=0.03, damp_hz=min(lp_hz, 3500.0), seed=seed, size="hall", hp_hz=250.0) * wet
    out = np.zeros((max(len(d), len(w)), 2))
    out[: len(d)] += d
    out[: len(w)] += w
    return out


def bark(seed, f0, dur, formants):
    n = secs(dur)
    t = np.arange(n) / SR
    u = t / t[-1]
    jit = lp(white(n, seed + 1), 80.0, 2)
    jit /= np.std(jit) + 1e-9
    f = f0 * (1.0 + 0.25 * np.exp(-((u - 0.15) / 0.12) ** 2) - 0.30 * u) * (1 + 0.04 * jit)
    src = saw(f) * (0.7 + 0.3 * np.sign(np.sin(TWO_PI * np.cumsum(f) / SR * 0.5))) + 0.5 * white(n, seed + 2)
    y = sum(g * reson(src, fk, 5.0) for fk, g in zip(formants, (1.0, 0.8, 0.4)))
    return _norm(y * env_points(n, [(0, 0), (0.012, 1), (dur * 0.5, 0.8), (dur, 0)]))


def moto(dur=10.5, seed=5):
    """Small four-stroke single going up the hill through three gears."""
    n = secs(dur)
    t = np.arange(n) / SR
    f = env_points(n, [(0, 42), (2.6, 66), (2.75, 50), (5.6, 68), (5.75, 54), (9.0, 66), (dur, 60)])
    jit = lp(white(n, seed), 30.0, 2)
    f = f * (1 + 0.01 * jit / (np.std(jit) + 1e-9))
    src = pulse(f, None, 0.1) + 0.3 * white(n, seed + 1) * (0.5 + 0.5 * pulse(f, None, 0.3))
    y = reson(src, 170.0, 2.5) + 0.8 * reson(src, 410.0, 3.0) + 0.5 * reson(src, 880.0, 3.5) + 0.25 * src
    amp = env_points(n, [(0, 0), (1.5, 0.35), (4.5, 1.0), (7.0, 0.7), (dur, 0.0)])
    dip = 1 - 0.6 * np.exp(-((t - 2.68) / 0.08) ** 2) - 0.6 * np.exp(-((t - 5.68) / 0.08) ** 2)
    return _norm(lp(y, 1400.0, 2) * amp * dip)


VOWELS = {"a": (1050.0, 1650.0, 3300.0), "e": (700.0, 2400.0, 3400.0), "i": (420.0, 3000.0, 3700.0)}


def kid(seed, f0, contour, dur, vowel):
    """Far-away child's shout (formant synthesis, no words)."""
    n = secs(dur)
    t = np.arange(n) / SR
    u = t / t[-1]
    jit = lp(white(n, seed + 1), 40.0, 2)
    jit /= np.std(jit) + 1e-9
    cx = np.linspace(0, 1, len(contour))
    f = f0 * 2.0 ** (np.interp(u, cx, contour) / 12.0) * (1 + 0.02 * np.sin(TWO_PI * 6.0 * t)) * (1 + 0.015 * jit)
    src = 0.8 * saw(f) + 0.25 * white(n, seed + 2)
    y = sum(g * reson(src, fk, 6.0) for fk, g in zip(VOWELS[vowel], (1.0, 0.7, 0.35)))
    return _norm(y * hann_env(n, 0.3) ** 0.6)


def laugh(seed, f0, bursts):
    out = np.zeros(secs(0.17 * bursts + 0.15))
    for k in range(bursts):
        mix_into(out, kid(seed + k, f0 * 2 ** (-k / 12.0), (0, 2, -1), 0.10, "a"), secs(k * 0.17), 1.0 - 0.1 * k)
    return out


def kiskadee(seed):
    """Great kiskadee, three syllables: 'cris-to-FUEEE' (the last one a raspy down-slur)."""
    r = rng(seed)
    out = np.zeros(secs(0.85))

    def syl(dur, pts, rasp=0.0, harm=(1.0, 0.45, 0.2)):
        n = secs(dur)
        t = np.arange(n) / SR
        f = env_points(n, pts, kind="exp")
        y = sum(h * sine(f * (k + 1)) for k, h in enumerate(harm))
        if rasp:
            y = y * (1 - rasp * (0.5 + 0.5 * np.sin(TWO_PI * r.uniform(95, 125) * t)))
        return y * hann_env(n, 0.3) ** 0.5

    mix_into(out, syl(0.11, [(0, 2500), (0.05, 3350), (0.11, 2900)]), 0, 0.8)
    mix_into(out, syl(0.085, [(0, 2950), (0.085, 3300)]), secs(0.17), 0.7)
    mix_into(out, syl(0.34, [(0, 3300), (0.05, 3900), (0.34, 2350)], rasp=0.45), secs(0.30), 1.0)
    return _norm(out)


def squawk(seed, f0=290.0, dur=0.42):
    """Macaw: harsh, chaotic source through 1.3-3.4 kHz resonances."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    u = t / t[-1]
    ch = lp(white(n, seed + 1), 220.0, 2)
    ch /= np.std(ch) + 1e-9
    f = f0 * (1.05 - 0.14 * u) * (1 + 0.12 * ch)
    src = saw(f) * (0.55 + 0.45 * np.sign(np.sin(TWO_PI * np.cumsum(f) / SR * 0.5))) + 0.6 * white(n, seed + 2)
    y = reson(src, 1350.0, 4.0) + 0.9 * reson(src, 2300.0, 4.5) + 0.6 * reson(src, 3400.0, 5.0) + 0.15 * src
    rough = 0.6 + 0.4 * np.sin(TWO_PI * r.uniform(52, 72) * t)
    return _norm(y * rough * env_points(n, [(0, 0), (0.02, 1), (dur * 0.7, 0.85), (dur, 0)]))


def events():
    ev = np.zeros((N, 2))
    marks = []

    def put(x, t, gain, name=None):
        assert 2.0 <= t and t + len(x) / SR <= T - 1.0, (name, t, len(x) / SR)   # nothing near the seam
        mix_into(ev, x, secs(t), gain)
        if name:
            marks.append((t, name))

    # great kiskadee on a wire nearby: twice
    put(far(kiskadee(1), -0.25, lp_hz=7500.0, wet=0.22, t60=1.1, seed=3), 3.5, db2lin(-13.0), "cristofue")
    put(far(kiskadee(2), -0.25, lp_hz=7500.0, wet=0.22, t60=1.1, seed=3), 22.2, db2lin(-14.5), "cristofue")
    # dogs answering each other
    A = dict(f0=260.0, dur=0.17, formants=(600.0, 1150.0, 2300.0))
    B = dict(f0=420.0, dur=0.11, formants=(900.0, 1750.0, 3100.0))
    for k, t in enumerate((7.2, 7.55, 10.3, 10.65, 11.0, 40.9, 41.25)):
        put(far(bark(100 + k, **A), -0.55, lp_hz=2200.0, wet=0.7, t60=1.5, seed=5), t, db2lin(-22.0), "dog A" if k in (0, 5) else None)
    for k, t in enumerate((8.6, 8.85, 9.1, 11.9, 12.12, 39.4, 39.65, 39.9, 42.1)):
        put(far(bark(200 + k, **B), 0.7, lp_hz=1800.0, wet=0.9, t60=1.7, seed=6), t, db2lin(-26.0), "dog B" if k in (0, 5) else None)
    # motorcycle climbing, far left drifting towards the middle
    m = moto()
    mw = far(m, 0.0, lp_hz=1400.0, wet=0.5, t60=1.8, seed=7)
    p = np.linspace(-0.7, -0.15, len(mw))
    a = (p + 1.0) * np.pi / 4.0
    mw = np.stack([mw[:, 0] * np.cos(a), mw[:, 1] * np.sin(a)], axis=1) * np.sqrt(2.0)
    put(mw, 13.0, db2lin(-21.0), "motorcycle")
    # children playing down the street
    kids = [(24.3, kid(11, 480.0, (0, 5), 0.45, "e")), (25.1, kid(12, 430.0, (3, 0, -2), 0.5, "a")), (25.9, laugh(13, 560.0, 5)),
            (27.2, kid(14, 620.0, (0, 7, 2), 0.55, "i")), (28.0, kid(15, 450.0, (0, 4), 0.35, "e")), (28.8, laugh(16, 600.0, 4)),
            (29.6, kid(17, 500.0, (2, -3), 0.6, "a"))]
    for k, (t, x) in enumerate(kids):
        put(far(x, 0.5 + 0.05 * (k % 4), lp_hz=2600.0, wet=0.9, t60=1.6, seed=8), t, db2lin(-27.0), "children" if k == 0 else None)
    # two macaws crossing overhead, left to right
    seq = [(31.4, 285.0, 0.44), (32.1, 325.0, 0.30), (32.45, 325.0, 0.36), (32.9, 285.0, 0.40), (33.8, 325.0, 0.42),
           (34.5, 285.0, 0.46), (35.3, 325.0, 0.38), (36.2, 285.0, 0.40), (37.0, 325.0, 0.34)]
    for k, (t, f0, dur) in enumerate(seq):
        pos = -0.85 + 1.7 * (t - 31.0) / 6.5
        g = 0.30 + 0.70 * np.exp(-((t - 34.2) / 2.0) ** 2)
        put(far(squawk(300 + k, f0, dur), float(np.clip(pos, -0.9, 0.9)), lp_hz=5200.0, wet=0.35, t60=1.3, seed=9), t,
            db2lin(-15.0) * g, "macaws" if k == 0 else None)
    return ev, marks


def build():
    b = bed() + crickets() + radio()
    ev, marks = events()
    x = b + ev
    x = periodic_process(x, lambda y: hp(y, 30.0, 2))
    bed_only = periodic_process(b, lambda y: hp(y, 30.0, 2))
    g = db2lin(-12.0) / peak(x)
    x *= g
    stats = {"peak_db": round(float(lin2db(peak(x))), 2), "bed_rms_db": round(float(lin2db(np.sqrt(np.mean((bed_only * g) ** 2)))), 1),
             "dc": [float(x[:, 0].mean()), float(x[:, 1].mean())], "events": [(round(t, 1), n) for t, n in sorted(marks)],
             "seam_step": float(np.max(np.abs(x[0] - x[-1])))}
    return x, stats


def main():
    x, stats = build()
    g = registry.export_loop("amb_barrio_tarde", x, gain=0.8, category="ambience", stereo_out=True,
                             extra={"peakDb": -12.0, "events": [{"t": round(t + registry.GUARD, 2), "what": n} for t, n in stats["events"]]})
    analysis.plot_music(g, os.path.join(aio.ANA_DIR, "amb_barrio_tarde_spec.png"), "amb_barrio_tarde (file incl. 0.25 s guards)")
    stats["seam_max_diff"] = analysis.plot_seam(g, os.path.join(aio.ANA_DIR, "amb_barrio_tarde_seam.png"), "amb_barrio_tarde",
                                                registry.GUARD, registry.GUARD + T)
    m = aio.measure(os.path.join(aio.OUT_DIR, "amb_barrio_tarde.mp3"))
    stats["mp3"] = m
    stats["bands"] = analysis.band_shares(x)
    aio.save_json(os.path.join(aio.ANA_DIR, "amb_barrio_tarde_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
    registry.build_manifest()
