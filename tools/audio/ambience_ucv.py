"""amb_ucv_tarde - 48 s seamless stereo loop: the engineering side of the UCV campus at four in the afternoon.

Bed (exactly periodic over the loop): the highway behind the campus, wind in the royal palms (dry, rattling)
and in the big saman (soft), and the "chicharras", the cicadas that come in waves when the sun is hot.
Events, all away from the seam: a kiskadee, a flock of parakeets crossing overhead, students talking and
laughing at the cafetin, a game of dominoes, the bells of an ice cream cart, somebody practising tambor on
the lawn far away, one impatient horn on the highway.  Nothing melodic: the jukebox plays on top.

Run:  python3 ambience_ucv.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ambience as A
from ambience import N, T, tt, _norm, far, kid, kiskadee, lfo
from lib import aio, analysis, registry
from lib.dsp import (SR, TWO_PI, rng, secs, white, bp, hp, lp, reson, hann_env, saw, sine, env_points, periodic_noise,
                     pan, mix_into, periodic_process, db2lin, lin2db, peak, strike)


# ---------------------------------------------------------------------------
# bed
# ---------------------------------------------------------------------------
def bed():
    road_shape = lambda f: (f > 32.0) / (1.0 + (f / 150.0) ** 2) ** 0.75 / (1.0 + (f / 1300.0) ** 4)
    tyre_shape = lambda f: (f / 520.0) ** 2 / (1.0 + (f / 520.0) ** 2) / (1.0 + (f / 1500.0) ** 4)
    soft_shape = lambda f: (f / 700.0) ** 2 / (1.0 + (f / 700.0) ** 2) / (1.0 + (f / 3400.0) ** 4)
    palm_shape = lambda f: (f / 3000.0) ** 4 / (1.0 + (f / 3000.0) ** 4) / (1.0 + (f / 8200.0) ** 6)
    out = np.zeros((N, 2))
    c = periodic_noise(N, 41, road_shape)
    for ch, sd in enumerate((42, 43)):
        road = 0.7 * c + 0.7 * periodic_noise(N, sd, road_shape)
        out[:, ch] += db2lin(-34.0) * road * (1.0 + 0.16 * lfo(4, 0.9 + 0.6 * ch) + 0.10 * lfo(9, 2.4))
        pass_ = np.clip(0.55 + 0.35 * lfo(6, 0.2 + 0.9 * ch) + 0.28 * lfo(11, 3.1 - 0.7 * ch) + 0.2 * lfo(17, 1.3), 0.08, 1.6)
        out[:, ch] += db2lin(-42.0) * periodic_noise(N, 50 + sd, tyre_shape) * pass_
        gust = np.clip(0.36 + 0.42 * lfo(4, 0.3 + 0.6 * ch) + 0.28 * lfo(7, 2.6 - 0.5 * ch) + 0.18 * lfo(12, 5.0), 0.04, 1.5) ** 1.5
        out[:, ch] += db2lin(-39.0) * periodic_noise(N, 60 + sd, soft_shape) * gust
        # palm fronds: stiff leaves that knock on each other, so the hiss comes in grains
        grain = np.clip(periodic_noise(N, 70 + sd, lambda f: (f > 2.0) / (1.0 + (f / 21.0) ** 4)), 0.0, None) ** 1.4
        out[:, ch] += db2lin(-42.0) * periodic_noise(N, 80 + sd, palm_shape) * gust ** 1.8 * (0.35 + 0.9 * grain)
    return out


def chicharras():
    """Cicadas: every tymbal click rings near 5 kHz, some two hundred clicks a second. They start together, swell and stop."""
    out = np.zeros((N, 2))

    def one(fc, clicks, pan_p, level_db, on, seed):
        n_clicks = int(round(clicks * T))                                   # an integer number of clicks per loop
        ph = (np.arange(N) * n_clicks / N) % 1.0
        am = np.exp(-ph * 5.5) * (1.0 + 0.25 * lfo(int(T * 6), seed))
        shape = lambda f: np.exp(-0.5 * ((f - fc) / (0.045 * fc)) ** 2) + 0.22 * np.exp(-0.5 * ((f - 1.62 * fc) / (0.05 * fc)) ** 2)
        y = periodic_noise(N, seed, shape) * am
        env = np.zeros(N)
        for t0, up, hold, down in on:
            env += np.interp(tt, [t0, t0 + up, t0 + up + hold, t0 + up + hold + down], [0, 1, 0.9, 0], left=0, right=0) ** 1.5
        out[:] += pan(y * np.clip(env, 0, 1), pan_p) * db2lin(level_db)

    one(5150.0, 212.0, -0.65, -41.0, ((4.0, 5.0, 3.5, 2.5), (30.0, 6.0, 3.0, 3.0)), 91)
    one(5700.0, 187.0, 0.55, -44.0, ((6.5, 4.0, 4.0, 2.0), (33.0, 4.0, 3.5, 2.5)), 92)
    one(4650.0, 236.0, 0.05, -47.0, ((18.0, 4.0, 2.0, 3.0),), 93)
    return out


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def pericos(seed, birds=5, dur=3.6):
    """A flock of small parakeets: everybody screams at once, higher and thinner than a macaw."""
    r = rng(seed)
    out = np.zeros((secs(dur + 0.4), 2))
    for b in range(birds):
        t = r.uniform(0.0, 0.5)
        base = r.uniform(3100.0, 3900.0)
        while t < dur:
            d = r.uniform(0.055, 0.11)
            n = secs(d)
            f = env_points(n, [(0, base * r.uniform(1.0, 1.12)), (d * 0.45, base * r.uniform(1.10, 1.25)), (d, base * r.uniform(0.82, 0.95))], kind="exp")
            y = (sine(f) + 0.5 * sine(0.5 * f) + 0.25 * sine(1.5 * f)) * (0.55 + 0.45 * np.sin(TWO_PI * r.uniform(110, 170) * np.arange(n) / SR))
            y += 0.18 * white(n, seed + b)
            u = t / dur
            near = np.exp(-((u - 0.5) / 0.28) ** 2)
            p = float(np.clip(0.85 - 1.7 * u + r.uniform(-0.15, 0.15), -0.95, 0.95))
            mix_into(out, pan(y * hann_env(n, 0.3) ** 0.6, p), secs(t), (0.18 + 0.82 * near) * r.uniform(0.5, 1.0))
            t += d + r.uniform(0.03, 0.26)
    return out / (np.max(np.abs(out)) + 1e-12)


ADULT = {"a": (760.0, 1240.0, 2550.0), "e": (500.0, 1900.0, 2550.0), "o": (510.0, 940.0, 2450.0), "i": (320.0, 2300.0, 3000.0), "u": (340.0, 820.0, 2350.0)}


def talk(seed, f0, dur):
    """One voice of the table: syllables without words, with the tune of Caracas (it climbs and falls at the end)."""
    r = rng(seed)
    out = np.zeros(secs(dur + 0.3))
    t = 0.0
    while t < dur - 0.2:
        k = r.integers(4, 11)                                                # one sentence
        for j in range(k):
            d = r.uniform(0.09, 0.19)
            n = secs(d)
            u = j / k
            jit = lp(white(n, seed + j), 30.0, 2)
            f = f0 * 2.0 ** ((3.0 * np.sin(np.pi * u) - 3.5 * u ** 3 + r.uniform(-1, 1)) / 12.0) * (1.0 + 0.012 * jit / (np.std(jit) + 1e-9))
            v = ADULT["aeoiu"[r.integers(0, 5)]]
            src = saw(np.full(n, f) if np.isscalar(f) else f) + 0.12 * white(n, seed + 40 + j)
            y = sum(g * reson(src, fk, q) for fk, g, q in zip(v, (1.0, 0.55, 0.22), (6.0, 8.0, 9.0)))
            mix_into(out, _norm(y) * hann_env(n, 0.35) ** 0.5, secs(t), r.uniform(0.55, 1.0) * (1.0 - 0.35 * u))
            t += d * r.uniform(0.82, 1.05)
            if t > dur - 0.2:
                break
        t += r.uniform(0.25, 1.1)
    return out[: secs(dur + 0.3)]


def carcajada(seed, f0, bursts):
    out = np.zeros(secs(0.19 * bursts + 0.3))
    r = rng(seed)
    for k in range(bursts):
        n = secs(0.12)
        f = f0 * 2.0 ** ((4.0 - 1.1 * k + r.uniform(-0.6, 0.6)) / 12.0) * np.linspace(1.08, 0.9, n)
        src = saw(f) + 0.7 * white(n, seed + k)
        y = sum(g * reson(src, fk, q) for fk, g, q in zip(ADULT["a"], (1.0, 0.6, 0.3), (5.0, 7.0, 8.0)))
        mix_into(out, _norm(y) * hann_env(n, 0.25) ** 0.6, secs(k * r.uniform(0.165, 0.185)), 1.0 - 0.09 * k)
    return out


def ficha(seed, hard=1.0):
    """A domino slapped on a wooden table."""
    r = rng(seed)
    n = secs(0.32)
    tile = strike(r.uniform(1900.0, 5200.0, 7), r.uniform(0.003, 0.010, 7), np.exp(r.normal(0, 0.3, 7)), n, tc=0.00012, seed=seed, taper=0.008)
    table = strike(np.array([148.0, 231.0, 342.0, 517.0, 790.0]) * r.uniform(0.96, 1.04), np.array([0.05, 0.045, 0.035, 0.025, 0.018]),
                   np.array([0.8, 1.0, 0.8, 0.5, 0.3]), n, tc=0.0009, seed=seed + 1, taper=0.008)
    return 0.6 * _norm(tile) + hard * _norm(table)


def revuelve(seed, dur=2.6):
    """Shuffling the dominoes: a few hundred little knocks."""
    r = rng(seed)
    out = np.zeros(secs(dur + 0.2))
    bank = [_norm(strike(r.uniform(1700.0, 5600.0, 5), r.uniform(0.002, 0.007, 5), np.exp(r.normal(0, 0.4, 5)), secs(0.05), tc=0.0001, seed=seed + k, taper=0.008)) for k in range(14)]
    t = 0.0
    while t < dur:
        u = t / dur
        swirl = 0.55 + 0.45 * np.sin(TWO_PI * 2.1 * t)
        mix_into(out, bank[r.integers(0, 14)], secs(t), swirl * np.sin(np.pi * min(1.0, u * 1.02)) ** 0.5 * r.uniform(0.3, 1.0))
        t += r.exponential(0.011)
    return out


def campanitas(seed, hits):
    """The two little bells on the handle of the ice cream cart: the man shakes them while he walks."""
    r = rng(seed)
    out = np.zeros(secs(hits[-1] + 1.3))
    for k, t in enumerate(hits):
        f0 = (2140.0, 2510.0)[k % 2] * r.uniform(0.997, 1.003)
        part = f0 * np.array([1.0, 2.02, 2.74, 3.86, 5.31])
        y = strike(part, np.array([0.42, 0.24, 0.17, 0.09, 0.05]), np.array([1.0, 0.55, 0.45, 0.25, 0.15]), secs(1.2), tc=0.00016, seed=seed + k, taper=0.008)
        mix_into(out, _norm(y), secs(t), r.uniform(0.6, 1.0))
    return out


def tambor(seed, bars=5, bpm=128.0):
    """Tambor practice on the far lawn: skins only, in six, with the hands of somebody who is still learning."""
    r = rng(seed)
    step = 60.0 / bpm / 3.0
    out = np.zeros(secs(bars * 12 * step + 0.8))

    def piel(f0, tau, slap, sd):
        n = secs(0.45)
        t = np.arange(n) / SR
        y = np.sin(TWO_PI * np.cumsum(f0 * (1.0 + 0.55 * np.exp(-t / 0.012))) / SR) * np.exp(-t / tau)
        y += 0.5 * np.sin(TWO_PI * np.cumsum(1.59 * f0 * (1.0 + 0.3 * np.exp(-t / 0.01))) / SR) * np.exp(-t / (tau * 0.6))
        return y + slap * bp(white(n, sd), 700.0, 3200.0) * np.exp(-t / 0.013)

    cumaco, abierto, tapado = piel(86.0, 0.16, 0.25, seed), piel(172.0, 0.10, 0.5, seed + 1), piel(238.0, 0.035, 1.0, seed + 2)
    pat = [(0, cumaco, 1.0), (2, tapado, 0.5), (3, abierto, 0.8), (5, tapado, 0.55), (6, cumaco, 0.85), (7, abierto, 0.6), (9, abierto, 0.9), (11, tapado, 0.6)]
    for b in range(bars):
        for st, d, g in pat:
            if b == bars - 1 and st > 6:
                break
            mix_into(out, d, secs((b * 12 + st) * step + 0.02 + r.normal(0, 0.007)), g * r.uniform(0.8, 1.05))
    return out


def corneta(dur=0.32):
    n = secs(dur)
    y = saw(np.full(n, 392.0)) + saw(np.full(n, 494.0))
    return _norm(lp(y, 1600.0, 2) * env_points(n, [(0, 0), (0.015, 1), (dur - 0.03, 0.95), (dur, 0)]))


def events():
    ev = np.zeros((N, 2))
    marks = []

    def put(x, t, gain, name=None):
        assert 2.0 <= t and t + len(x) / SR <= T - 1.0, (name, t, len(x) / SR)   # nothing near the seam
        mix_into(ev, x, secs(t), gain)
        if name:
            marks.append((t, name))

    put(far(kiskadee(21), 0.45, lp_hz=7000.0, wet=0.2, t60=1.0, seed=3), 2.6, db2lin(-15.0), "cristofue")
    put(far(kiskadee(22), 0.45, lp_hz=7000.0, wet=0.2, t60=1.0, seed=3), 26.4, db2lin(-14.0), "cristofue")
    put(far(kiskadee(23), -0.7, lp_hz=5200.0, wet=0.4, t60=1.2, seed=4), 27.9, db2lin(-21.0))
    # the cafetin is behind the batter, to the right
    for k, (t, f0, d) in enumerate(((5.0, 124.0, 5.2), (7.4, 205.0, 4.4), (11.0, 138.0, 4.0), (29.4, 118.0, 4.6), (32.6, 214.0, 4.2), (35.4, 131.0, 3.8))):
        put(far(talk(400 + 60 * k, f0, d), 0.62 - 0.08 * (k % 3), lp_hz=1900.0, wet=0.7, t60=1.1, seed=11), t, db2lin(-27.5), "table talk" if k in (0, 3) else None)
    put(far(carcajada(700, 150.0, 6), 0.55, lp_hz=2300.0, wet=0.7, t60=1.1, seed=11), 12.4, db2lin(-23.5), "laugh")
    put(far(carcajada(710, 232.0, 5), 0.66, lp_hz=2500.0, wet=0.7, t60=1.1, seed=11), 13.1, db2lin(-26.0))
    put(far(carcajada(720, 140.0, 5), 0.55, lp_hz=2300.0, wet=0.7, t60=1.1, seed=11), 37.3, db2lin(-25.0))
    for k, t in enumerate((8.1, 10.2, 11.9, 30.8, 33.1, 34.7)):
        put(far(ficha(800 + 9 * k, 1.0), 0.58, lp_hz=5200.0, wet=0.35, t60=0.9, seed=12), t, db2lin(-21.0 - (k % 3)), "domino" if k in (0, 3) else None)
    put(far(revuelve(860), 0.58, lp_hz=5200.0, wet=0.3, t60=0.9, seed=12), 38.4, db2lin(-27.0), "shuffle")
    # overhead, from the right to the left
    fl = pericos(900)
    fl = np.stack([lp(fl[:, 0], 6500.0, 2), lp(fl[:, 1], 6500.0, 2)], axis=1)
    put(fl, 16.4, db2lin(-19.0), "parakeets")
    put(far(campanitas(930, [0.0, 0.19, 0.41, 0.58, 1.55, 1.73, 1.96]), -0.75, lp_hz=5200.0, wet=0.6, t60=1.3, seed=13), 21.2, db2lin(-26.0), "ice cream cart")
    put(far(campanitas(931, [0.0, 0.2, 0.39, 0.62]), -0.85, lp_hz=4200.0, wet=0.8, t60=1.4, seed=13), 42.0, db2lin(-30.0))
    tb = tambor(950)
    tb = tb * np.interp(np.arange(len(tb)) / len(tb), [0, 0.25, 0.75, 1], [0.35, 1, 1, 0.3])
    put(far(tb, -0.35, lp_hz=800.0, wet=0.9, t60=1.7, seed=14), 19.6, db2lin(-28.0), "tambor practice")
    put(far(corneta(0.18), -0.2, lp_hz=1100.0, wet=0.9, t60=1.8, seed=15), 15.2, db2lin(-30.0), "highway horn")
    put(far(corneta(0.55), -0.2, lp_hz=1100.0, wet=0.9, t60=1.8, seed=15), 15.5, db2lin(-30.0))
    put(far(kid(31, 340.0, (0, 6, 3), 0.5, "e"), -0.4, lp_hz=2200.0, wet=1.0, t60=1.7, seed=8), 24.6, db2lin(-28.0), "shout across the lawn")
    return ev, marks


def build():
    b = bed() + chicharras()
    ev, marks = events()
    x = periodic_process(b + ev, lambda y: hp(y, 30.0, 2))
    bed_only = periodic_process(b, lambda y: hp(y, 30.0, 2))
    g = db2lin(-12.0) / peak(x)
    x *= g
    stats = {"peak_db": round(float(lin2db(peak(x))), 2), "bed_rms_db": round(float(lin2db(np.sqrt(np.mean((bed_only * g) ** 2)))), 1),
             "dc": [float(x[:, 0].mean()), float(x[:, 1].mean())], "events": [(round(t, 1), n) for t, n in sorted(marks)],
             "seam_step": float(np.max(np.abs(x[0] - x[-1])))}
    return x, stats


def main():
    x, stats = build()
    g = registry.export_loop("amb_ucv_tarde", x, gain=0.8, category="ambience", stereo_out=True,
                             extra={"peakDb": -12.0, "events": [{"t": round(t + registry.GUARD, 2), "what": n} for t, n in stats["events"]]})
    analysis.plot_music(g, os.path.join(aio.ANA_DIR, "amb_ucv_tarde_spec.png"), "amb_ucv_tarde (file incl. 0.25 s guards)")
    stats["seam_max_diff"] = analysis.plot_seam(g, os.path.join(aio.ANA_DIR, "amb_ucv_tarde_seam.png"), "amb_ucv_tarde", registry.GUARD, registry.GUARD + T)
    stats["mp3"] = aio.measure(os.path.join(aio.OUT_DIR, "amb_ucv_tarde.mp3"))
    stats["bands"] = analysis.band_shares(x)
    aio.save_json(os.path.join(aio.ANA_DIR, "amb_ucv_tarde_stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
    registry.build_manifest()
