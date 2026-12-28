"""Sound effects built from real recordings plus the older synthesis.

The recordings are short CC0 (public domain) clips kept in tools/audio/fuentes_cc0/ with
their title, author, page and licence in fuentes.json.  Every effect here is a stack of
those clips and of layers from sfx_core / sfx_world / sfx_powers, mixed with fixed seeds:
the same sources give the same files.  It replaces the synthesized version of the families
it knows, adds the cinematic ones (gente_, latido, lento_, cine_, barrido, ...) and mixes the
two ambience loops.  It has to run after sfx_core, sfx_world, sfx_powers, ambience and
ambience_ucv (build_all.py does it in that order): each of them writes its own old version.

  python3 sfx_reales.py                     builds everything into a staging folder (never the game's)
  python3 sfx_reales.py hit_clean swing     only those families
  python3 sfx_reales.py --salida DIR        staging folder (default tools/audio/work/sfx_reales)
  python3 sfx_reales.py --instala           builds, then puts the result in the game: copies the files to
                                            public/assets/audio, writes the sidecars in meta/ and changes
                                            only these families in the manifest.json that is there
  python3 sfx_reales.py --instala --sin-construir     installs every family that the staging folder already holds
  python3 sfx_reales.py --instala --audio DIR --meta DIR     the same on another pair of folders (to rehearse)
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import sys

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib import aio, registry
from lib.dsp import (SR, TWO_PI, rng, secs, db2lin, lin2db, white, bp, hp, lp, peq, lowshelf, highshelf, env_ad,
                     env_exp, env_points, hann_env, morph_bp, morph_lp, saturate, compress, limit, fade, strike, sine,
                     saw, doppler_resample, reverb, mix_into, periodic_noise, pan, peak)
from lib.phys import cap_modes, cap_tick, wobble_times, whoosh, place
from lib.registry import seed_of, k_weight, perceived_level_db, trim_silence_head, trim_silence_tail

FUENTES = os.path.join(HERE, "fuentes_cc0")
_USADAS: set[str] = set()


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _lee(nombre):
    x = aio.read_audio(os.path.join(FUENTES, nombre + ".ogg"), SR, 1)
    x = x - np.mean(x)
    x.flags.writeable = False
    return x


def clip(nombre):
    """One of the recorded clips, mono."""
    _USADAS.add(nombre)
    return _lee(nombre)


def _norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def _nivel(x, db=-12.0, win=0.05):
    """Scale to a K-weighted loudness (loudest 50 ms): for layers that are not a single hit."""
    return x * float(db2lin(db - perceived_level_db(x, win)))


def tono(x, r):
    """Tape speed: r > 1 is higher and shorter."""
    if abs(r - 1.0) < 1e-3:
        return np.asarray(x, dtype=float)
    from fractions import Fraction
    f = Fraction(1.0 / r).limit_denominator(160)
    return signal.resample_poly(x, f.numerator, f.denominator)


def ataque(x, umbral=0.12, antes=0.0005):
    a = np.abs(x)
    return max(0, int(np.argmax(a > umbral * a.max())) - secs(antes))


def toma(nombre, r=1.0, a=0.0, b=None, graves=60.0, agudos=None, dura=None, cae=None, punta=True, umbral=0.12, orden=2):
    """A recorded clip ready to be a layer: cut a..b, vari-speed r, band limits, attack moved to the
    first sample, optional decay (hold seconds, time constant) and a peak of 1."""
    x = clip(nombre)[secs(a): secs(b) if b else None]
    x = tono(x, r)
    x = hp(x, graves, orden)
    if agudos:
        x = lp(x, agudos, 2)
    if punta:
        x = x[ataque(x, umbral):]
    if dura:
        x = x[: secs(dura)]
    x = np.array(x)
    if cae:
        t = np.arange(len(x)) / SR
        x *= np.exp(-np.maximum(0.0, t - cae[0]) / cae[1])
    return _norm(fade(x, 0.0002 if punta else 0.004, min(0.25 * len(x) / SR, 0.03)))


def limpia(x, baja=20.0, percentil=12.0, margen=2.0, n=1024):
    """Spectral gate: what is always there (hiss, hum of the room) goes down by up to `baja` dB."""
    m = len(x)
    f, t, Z = signal.stft(x, SR, nperseg=n, noverlap=n * 3 // 4)
    M = np.abs(Z)
    piso = np.percentile(uniform_filter1d(M, 5, axis=1), percentil, axis=1, keepdims=True) * margen
    g = np.clip(1.0 - (piso / (M + 1e-12)) ** 2, db2lin(-baja), 1.0)
    g = uniform_filter1d(uniform_filter1d(g, 3, axis=1), 3, axis=0)
    y = signal.istft(Z * g, SR, nperseg=n, noverlap=n * 3 // 4)[1]
    return y[:m] if len(y) >= m else np.pad(y, (0, m - len(y)))


def puno(dur=0.10, f0=420.0, f1=170.0, cae=0.020, s=0):
    """The punch under a hit: a falling low note driven until its harmonics (400-1500 Hz) speak on a phone."""
    n = secs(dur)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / 0.010)
    x = np.sin(TWO_PI * np.cumsum(f) / SR + 0.4) * env_ad(n, 0.0004, cae)
    x = saturate(x, 10.0, "asym", oversample=4)
    x += 0.25 * _norm(bp(white(n, s + 77), 500.0, 2200.0)) * env_exp(n, 0.006)
    return _norm(fade(hp(x, 60.0, 2), 0.0, 0.01))


def densa(x, db=4.0):
    """Drive: rounds the tips of a hit so the body can be louder."""
    return saturate(_norm(x), db, "tanh", oversample=4)


def al_pico(x, t, dur, sube=None, win=0.012):
    """Lay x on `dur` seconds so that its loudest moment falls exactly on second t."""
    e = uniform_filter1d(k_weight(x) ** 2, secs(win), mode="constant")
    k = int(np.argmax(e))
    n = secs(dur)
    y = np.zeros(n)
    a = secs(t) - k
    if a >= 0:
        m = min(n - a, len(x))
        y[a: a + m] = fade(x, min(0.015, 0.4 * k / SR), 0.0)[:m]          # the clip may begin with its hiss already up
    else:
        m = min(n, len(x) + a)
        y[:m] = x[-a: -a + m]
    return fade(y, sube if sube is not None else t * 0.6, min(0.06, (dur - t) * 0.5))


def clavada(sounds, t, win=0.010):
    """Shift every take so the measured peak of loudness is exactly at t (after the layers were summed)."""
    out = []
    for x in sounds:
        e = uniform_filter1d(k_weight(x) ** 2, secs(win), mode="constant")
        d = secs(t) - int(np.argmax(e))
        y = np.zeros(len(x))
        if d >= 0:
            y[d:] = x[: len(x) - d]
        else:
            y[:d] = x[-d:]
        out.append(y)
    return out


def sala(x, t60=1.2, nivel=0.3, s=1, predelay=0.012, agudos=6000.0, graves=200.0, dur=None, size="hall"):
    """Dry + synthetic room; returns stereo."""
    xs = x if x.ndim == 2 else np.stack([x, x], axis=1)
    w = reverb(xs, t60=t60, predelay=predelay, damp_hz=agudos, seed=s, size=size, hp_hz=graves)
    y = nivel * w
    y[: len(xs)] += xs
    return y[: secs(dur)] if dur else y


def st(n):
    return np.zeros((n, 2))


def pon(buf, x, t, g=1.0, p=0.0):
    """Mono layer into a stereo buffer at pan p."""
    mix_into(buf, pan(x, p) if x.ndim == 1 else x, secs(t), g)


# ---------------------------------------------------------------------------
# stick on cap
# ---------------------------------------------------------------------------
def hit_clean(i):
    """The stick meets the cap squarely: a dry crack, the hollow body of the wood, and the cap leaving with
    its ring.  Mostly the recordings as they are: natural tails sound truer than anything added on top."""
    import sfx_core
    s = seed_of("real", "hit_clean", i)
    y = np.zeros(secs(0.62))
    crac, rc = (("crac2", 0.92), ("crac3", 1.0), ("crac5", 1.08), ("crac1", 1.0))[i]
    lena, rl, gl = (("lena2", 0.95, 0.75), ("hacha2", 1.10, 0.70), ("hacha2", 1.25, 0.90), ("hacha1", 0.95, 0.70))[i]
    place(y, toma(crac, rc, graves=250, dura=0.24, cae=(0.030, 0.045)), 0.0, 1.0)
    place(y, toma(lena, rl, graves=180, dura=0.32, cae=(0.040, 0.050)), 0.0, gl)
    place(y, toma(("bonk2", "bonk3", "bonk4", "bonk2")[i], (1.0, 1.22, 0.92, 1.12)[i], graves=200, dura=0.22, cae=(0.020, 0.034)), 0.0, (0.42, 0.55, 0.40, 0.50)[i])
    place(y, toma(("tabla3", "mad4", "mad7", "tabla3")[i], (1.25, 1.1, 1.05, 1.4)[i], graves=220, dura=0.20, cae=(0.020, 0.040)), 0.0, 0.42)
    place(y, puno(0.10, 460, 215, 0.018, s), 0.0, 0.28)
    place(y, sfx_core.hit_clean(i), 0.0, 0.28)
    y = densa(y, 3.0)
    ping = toma(("clanc1", "moneda_aire", "clanc3", "moneda_aire")[i], (1.15, 0.80, 1.25, 0.92)[i], graves=2300, dura=0.60, cae=(0.05, 0.13))
    ping = doppler_resample(ping, 1.0 - 0.07 * np.linspace(0, 1, len(ping)))
    place(y, ping, 0.0015, (0.40, 0.36, 0.36, 0.36)[i])
    if i % 2 == 0:                                        # the ring of the cap itself, 5 to 8 kHz, on top of the clank
        place(y, toma("moneda_aire", (0.86, 0, 0.75, 0)[i], graves=2600, dura=0.5, cae=(0.05, 0.11)), 0.002, 0.20)
    return fade(y, 0.0, 0.12)


def hit_weak(i):
    """Off the tip or on the hands: the dull note of the wood and a cap that does not sing."""
    import sfx_core
    y = np.zeros(secs(0.44))
    a, ra, ag, cola = (("tabla1", 0.80, 6500, 0.090), ("mad7", 0.80, 6500, 0.090), ("tabla3", 1.02, 4200, 0.060))[i]
    place(y, toma(a, ra, graves=170, agudos=ag, dura=0.36, cae=(0.045, cola)), 0.0, 1.0)
    if i != 1:
        place(y, toma(("bonk1", "", "bonk4")[i], 0.95, graves=190, agudos=4000, dura=0.20, cae=(0.015, 0.035)), 0.0, 0.40)
        place(y, sfx_core.hit_weak(i), 0.0, 0.20)
    y = densa(y, 1.5)
    place(y, toma(("chapa_c", "chapa_a", "chapa_j")[i], 0.90, graves=900, agudos=7000, dura=0.06, cae=(0.002, 0.008)), 0.0, 0.16)
    return fade(y, 0.0, 0.06)


def hit_foul(i):
    """A graze: a thin tick and the cap spinning off with a falling ting."""
    import sfx_core
    y = np.zeros(secs(0.55))
    place(y, toma(("crac5", "lena1", "crac3")[i], 1.2, graves=1200, dura=0.10, cae=(0.004, 0.014)), 0.0, (0.35, 0.60, 0.50)[i])
    place(y, toma(("chapamesa5", "chapamesa6", "chapa_c")[i], 1.10, graves=900, dura=0.14, cae=(0.006, 0.022)), 0.0, 0.55)
    place(y, sfx_core.hit_foul(i), 0.0, 0.40)
    y = densa(y, 2.0)
    ric = toma(("metal1", "clinc", "moneda_aire")[i], (0.82, 0.86, 1.10)[i], graves=1500, dura=0.50, cae=(0.04, (0.12, 0.10, 0.11)[i]))
    ric = doppler_resample(ric, 1.10 - 0.22 * np.linspace(0, 1, len(ric)) ** 0.7)
    place(y, ric, 0.001, (0.75, 0.80, 0.60)[i])
    return fade(y, 0.0, 0.12)


# ---------------------------------------------------------------------------
# cap against things
# ---------------------------------------------------------------------------
CHAPAS = ("chapa_a", "chapa_e", "chapa_f", "chapa_g", "chapa_d", "chapa_h", "chapa_i")


def _chapa(k, r=1.0, graves=420.0, dura=None, cae=None, agudos=None):
    x = limpia(clip(CHAPAS[k % len(CHAPAS)]), 22.0, 10.0, 2.2, 512)
    x = hp(tono(x, r), graves, 2)
    if agudos:
        x = lp(x, agudos, 2)
    x = x[ataque(x, 0.10):]
    if dura:
        x = x[: secs(dura)]
    if cae:
        x = x * np.exp(-np.maximum(0.0, np.arange(len(x)) / SR - cae[0]) / cae[1])
    return _norm(fade(np.array(x), 0.0002, 0.03))


def chapa_piso(i):
    """The cap lands on the asphalt and dances: real drops, with the grit of the street under the first hit."""
    s = seed_of("real", "chapa_piso", i)
    r = rng(s)
    x = _chapa(i, r.uniform(0.95, 1.05), graves=520)
    y = np.zeros(len(x) + secs(0.02))
    y[: len(x)] = x
    n = secs(0.012)
    place(y, _norm(bp(white(n, s), 1400.0, 7000.0) * env_exp(n, 0.0016)), 0.0, 0.30)
    place(y, toma(("dedo4", "chapa_c", "chapa_j")[i % 3], 1.0, graves=900, dura=0.05, cae=(0.002, 0.010)), 0.0, 0.25)
    return densa(y, 3.5)


def chapa_gavera(i):
    """STRIKE: the cap dives into the crate. Plastic knock, the cap rattling between the bottles, glass."""
    import sfx_core
    s = seed_of("real", "chapa_gavera", i)
    r = rng(s)
    y = np.zeros(secs(1.0))
    place(y, toma(("plas1", "plas5", "plas4", "plas6")[i], r.uniform(0.92, 1.05), graves=120, agudos=9000, dura=0.34, cae=(0.03, 0.06)), 0.0, 0.95)
    place(y, puno(0.12, 330, r.uniform(150, 175), 0.024, s), 0.0, 0.45)
    place(y, sfx_core.chapa_gavera(i), 0.0, 0.60)
    y = densa(y, 4.0)
    caja = toma(("caja2", "caja3", "caja4", "caja5")[i], r.uniform(0.96, 1.05), graves=350, dura=0.80, cae=(0.16, 0.15))
    place(y, caja, r.uniform(0.018, 0.030), 0.62)
    place(y, toma(("vid2", "vid5", "vid3", "vid6")[i], r.uniform(0.94, 1.08), graves=1200, dura=0.36, cae=(0.03, 0.07)), r.uniform(0.028, 0.050), 0.40)
    place(y, _chapa(i + 2, 1.0, graves=900, dura=0.42, cae=(0.10, 0.10)), r.uniform(0.07, 0.10), 0.34)
    return fade(y, 0.0, 0.10)


def chapa_gavera_borde(i):
    """Clips the edge: stiff plastic, a tin tick, a bottle that shivers, and the cap on the floor."""
    import sfx_core
    s = seed_of("real", "chapa_gavera_borde", i)
    r = rng(s)
    y = np.zeros(secs(0.70))
    place(y, toma(("plas2", "plas3", "plas7")[i], r.uniform(1.15, 1.30), graves=420, dura=0.16, cae=(0.008, 0.028)), 0.0, 0.85)
    place(y, toma(("chapamesa6", "chapamesa2", "chapamesa4")[i], 1.08, graves=1100, dura=0.14, cae=(0.010, 0.030)), 0.0, 0.75)
    place(y, sfx_core.chapa_gavera_borde(i % 2)[: secs(0.14)], 0.0, 0.40)
    y = densa(y, 3.0)
    place(y, toma(("vid4", "vid2", "vid5")[i], r.uniform(1.06, 1.18), graves=1800, dura=0.28, cae=(0.02, 0.055)), 0.005, 0.32)
    place(y, _chapa((2, 5, 0)[i], 1.03, graves=600, dura=0.42, cae=(0.12, 0.10)), r.uniform(0.18, 0.23), 0.38)
    return fade(y, 0.0, 0.05)


def chapa_pared(i):
    """Block wall: a dead hard click with crumbs of plaster, then the cap falls to the pavement."""
    import sfx_world
    s = seed_of("real", "chapa_pared", i)
    r = rng(s)
    y = np.zeros(secs(1.05))
    place(y, toma(("chapamesa5", "chapamesa1", "chapamesa6")[i], 1.05, graves=800, dura=0.10, cae=(0.006, 0.018)), 0.0, 0.85)
    place(y, toma(("mad5", "mad8", "mad4")[i], 1.5, graves=500, agudos=6000, dura=0.05, cae=(0.003, 0.008)), 0.0, 0.55)
    place(y, sfx_world.chapa_pared(i)[: secs(0.10)], 0.0, 0.55)
    y = densa(y, 4.0)
    ng = secs(0.10)
    place(y, _norm(bp(white(ng, s + 1), 2200.0, 8000.0) * env_exp(ng, 0.018)), 0.004, 0.06)
    place(y, toma("moneda_aire", (0.95, 0.88, 1.0)[i], graves=3000, dura=0.24, cae=(0.02, 0.06)), 0.002, 0.16)
    place(y, _chapa((3, 1, 6)[i], r.uniform(0.98, 1.05), graves=600, dura=0.60, cae=(0.25, 0.12)), r.uniform(0.27, 0.36), 0.42)
    return fade(y, 0.0, 0.05)


def chapa_techo(i):
    """Zinc roof: the sheet booms and rattles, the cap skips down the corrugations."""
    import sfx_world
    s = seed_of("real", "chapa_techo", i)
    r = rng(s)
    y = np.zeros(secs(1.5))
    a, ra, ga = (("techo5", 0.90, 0.95), ("techo5", 1.02, 0.90), ("clanc4", 1.10, 0.90))[i]
    b, rb, gb = (("techo3", 0.80, 0.75), ("techo6", 0.80, 0.70), ("techo3", 0.92, 0.65))[i]
    c, rc = (("puerta3", 0.80), ("maleta", 0.80), ("techo6", 1.15))[i]
    place(y, toma(a, ra, graves=280, dura=0.6, cae=(0.08, 0.14)), 0.0, ga)
    place(y, toma(b, rb, graves=200, dura=1.2, cae=(0.14, 0.24)), 0.0, gb)
    place(y, toma(c, rc, graves=300, dura=1.0, cae=(0.12, 0.18)), 0.0, 0.60)
    place(y, toma("techo1", 1.0, graves=300, dura=0.4, cae=(0.04, 0.08)), 0.0, 0.35)
    place(y, sfx_world.chapa_techo(i % 2), 0.0, 0.42)
    y = densa(y, 4.0)
    place(y, toma("chapamesa2", 1.1, graves=1500, dura=0.08, cae=(0.004, 0.014)), 0.0, 0.35)
    t, g = r.uniform(0.17, 0.22), 0.42
    for k in range(5):                                   # each skip shakes the sheet a little
        place(y, _chapa(k + i, 1.05, graves=1300, dura=0.12, cae=(0.01, 0.03)), t, g)
        place(y, toma(("clanc3", "techo5", "techo1", "clanc4")[(k + i) % 4], 1.4, graves=400, dura=0.24, cae=(0.02, 0.05)), t, g * 0.65)
        t += r.uniform(0.13, 0.19) * 0.90 ** k
        g *= 0.74
    return fade(y, 0.0, 0.20)


def chapa_carro(i):
    """Car body: the panel goes 'tonk', the tin ticks on it, and a faint last bounce."""
    import sfx_world
    s = seed_of("real", "chapa_carro", i)
    r = rng(s)
    y = np.zeros(secs(0.80))
    place(y, toma(("clanc4", "techo5", "techo5")[i], (0.85, 1.20, 0.85)[i], graves=130, dura=0.5, cae=(0.05, 0.10)), 0.0, 1.0)
    if i:
        place(y, toma(("", "clanc3", "techo6")[i], (1.0, 0.85, 1.10)[i], graves=200, dura=0.4, cae=(0.03, 0.07)), 0.0, (0.0, 0.50, 0.90)[i])
    place(y, toma(("capo2", "capo2", "puerta1")[i], (1.05, 1.12, 1.05)[i], graves=150, dura=0.4, cae=(0.03, 0.07)), 0.0, 0.50)
    if i:
        place(y, sfx_world.chapa_carro(i % 2), 0.0, 0.40)
    y = densa(y, 4.0)
    place(y, toma("lata2", (1.05, 0.98, 1.12)[i], graves=1300, dura=0.12, cae=(0.008, 0.022)), 0.0, 0.42)
    place(y, _chapa(i + 1, 1.04, graves=1100, dura=0.40, cae=(0.08, 0.09)), r.uniform(0.12, 0.16), 0.10)
    return fade(y, 0.0, 0.08)


def premio_pipote(i):
    """An empty oil drum: a real one is hit, its body booms, and then it chatters on its rim until it stands still.
    The chatter keeps the times of the drum that rocks in the game (src/gfx/detail.ts, Pipote)."""
    s = seed_of("real", "premio_pipote", i)
    r = rng(s)
    y = np.zeros(secs(1.45))
    place(y, toma(("pipote1", "pipote3", "pipote2")[i], (0.84, 0.80, 0.88)[i], graves=95, dura=0.60, cae=(0.10, 0.19)), 0.0, 1.0)
    place(y, toma(("pipote5", "pipote4", "pipote6")[i], (0.90, 0.84, 0.95)[i], graves=48, agudos=5200, dura=0.42, cae=(0.09, 0.12)), 0.0, 0.90)
    y = densa(y, 4.0)
    place(y, _chapa(i, 1.02, graves=1200, dura=0.30, cae=(0.03, 0.06)), 0.0, 0.26)
    t, w = 0.0, 0.60
    for k in range(6):
        t += 2 * w / 6.4
        w *= 0.66
        n = ("pipote4", "pipote6", "pipote5")[(i + k) % 3]
        place(y, toma(n, r.uniform(0.62, 0.74), graves=70, agudos=3200, dura=0.16, cae=(0.012, 0.040)), t, 0.36 * 0.70 ** k)
    place(y, _chapa(i + 2, 1.0, graves=1100, dura=0.40, cae=(0.08, 0.09)), r.uniform(0.30, 0.36), 0.08)
    return fade(sala(y, t60=0.55, nivel=0.10, s=s, dur=1.45), 0.0, 0.25)


# ---------------------------------------------------------------------------
# air
# ---------------------------------------------------------------------------
def swing(i):
    """The stick cuts the air: a real whippy cane slowed down to the weight of a broomstick. Peak at 0.11 s."""
    s = seed_of("real", "swing", i)
    r = rng(s)
    dur = 0.30
    v = toma(("vara1", "vara3", "vara2", "vara5")[i], (0.80, 0.86, 0.78, 0.88)[i], graves=260, agudos=11000, punta=False)
    p = toma(("palito1", "palito2", "palito3", "palito2")[i], (1.15, 1.2, 1.05, 1.3)[i], graves=230, punta=False)
    y = al_pico(v, 0.11, dur) + 0.35 * _norm(al_pico(p, 0.11, dur))
    w = _norm(whoosh(secs(0.24), s, f_lo=280, f_hi=r.uniform(1500, 2000), q=1.4, skew=0.46, tone=0.5, tone_f=(170.0, 380.0)))
    y = _norm(y) + 0.42 * _norm(al_pico(w, 0.11, dur))
    return hp(y, 170.0, 2)


def swing_fuerte(i):
    """The full swing: longer, lower, with the air tearing at the end. Peak at 0.15 s."""
    s = seed_of("real", "swing_fuerte", i)
    r = rng(s)
    dur = 0.46
    a = toma(("rama1", "rama2", "rama3")[i], (0.72, 0.76, 0.70)[i], graves=180, agudos=12000, punta=False)
    b = toma(("vara2", "vara1", "vara3")[i], (0.62, 0.66, 0.60)[i], graves=300, punta=False)
    c = toma("palo2", (1.0, 1.1, 0.92)[i], graves=190, punta=False)
    y = _norm(al_pico(a, 0.15, dur)) + 0.55 * _norm(al_pico(b, 0.15, dur)) + 0.35 * _norm(al_pico(c, 0.15, dur))
    w = _norm(whoosh(secs(0.34), s, f_lo=200, f_hi=r.uniform(2200, 2800), q=1.2, skew=0.45, tone=0.7, tone_f=(160.0, r.uniform(430, 520)), rise=1.2))
    y = _norm(y) + 0.50 * _norm(al_pico(w, 0.15, dur))
    return hp(y, 130.0, 2)


def lanzamiento(i):
    """The release: a breath of arm, the fingers snap off the tin, and the cap leaves whirring. Flick at 0.09 s."""
    s = seed_of("real", "lanzamiento", i)
    r = rng(s)
    dur = 0.34
    y = np.zeros(secs(dur))
    a = toma("palito3", (1.25, 1.36, 1.16)[i], graves=260, agudos=5000, punta=False)
    y += 0.50 * _norm(al_pico(a, 0.080, dur, sube=0.05))
    w = _norm(whoosh(secs(0.17), s, f_lo=240, f_hi=1300, q=1.2, skew=0.5))
    y += (0.0, 0.30, 0.30)[i] * _norm(al_pico(w, 0.080, dur, sube=0.05))
    y *= np.exp(-np.maximum(0.0, np.arange(len(y)) / SR - 0.10) / 0.045)      # the air dies before the whir does
    t = 0.0895
    place(y, toma(("dedo4", "dedo1", "dedo4")[i], (1.15, 0.85, 1.00)[i], graves=500, dura=0.08, cae=(0.006, 0.014)), t, 0.95)
    place(y, toma(("chapamesa3", "chapamesa1", "chapamesa6")[i], 1.12, graves=1500, dura=0.08, cae=(0.006, 0.018)), t, (0.50, 0.0, 0.50)[i])
    n = secs(0.24)                                        # the cap spinning away: the whir of a real spinner, chopped by the turns
    u = np.arange(n) / n
    giro = hp(clip("trompo")[secs(0.5 + 0.7 * i):][: secs(0.6)], 1800.0, 2)
    giro = doppler_resample(giro, np.linspace(1.25, 0.95, n))
    vuelta = 0.55 + 0.45 * np.sin(TWO_PI * np.cumsum(np.linspace(62.0, 48.0, n)) / SR + r.uniform(0, 6))
    place(y, _norm(giro[:n] * vuelta[: len(giro)] * np.exp(-u[: len(giro)] * 3.2)), t + 0.003, (0.30, 0.15, 0.20)[i])
    return hp(y, 190.0, 2)


# ---------------------------------------------------------------------------
# hands, feet, stick on the ground
# ---------------------------------------------------------------------------
def atrapada(i):
    """Caught: the palm claps shut on the cap."""
    import sfx_world
    s = seed_of("real", "atrapada", i)
    r = rng(s)
    y = np.zeros(secs(0.32))
    place(y, toma(("manotazo1", "manotazo2", "manotazo3", "manotazo4")[i], r.uniform(0.86, 0.98), graves=240, dura=0.19, cae=(0.018, 0.034)), 0.0, 1.0)
    place(y, toma(("guante2", "guante1", "guante2", "guante3")[i], (1.25, 1.35, 1.1, 1.4)[i], graves=230, dura=0.18, cae=(0.012, 0.028)), 0.0, 0.45)
    place(y, sfx_world.atrapada(i % 3), 0.0, 0.22)
    y = densa(y, 2.5)
    place(y, toma(("chapa_c", "chapa_j", "chapa_a", "chapa_c")[i], (0.95, 0.9, 1.0, 1.05)[i], graves=1200, agudos=8000, dura=0.05, cae=(0.002, 0.009)), 0.001, 0.34)
    place(y, toma(("manotazo5", "manotazo4", "manotazo5", "manotazo2")[i], (0.8, 0.8, 0.9, 0.75)[i], graves=250, agudos=3500, dura=0.10, cae=(0.006, 0.016)), r.uniform(0.065, 0.085), 0.18)
    return y


def fildeada(i):
    """Off the ground on the run: tin scratching the asphalt, a short ring, and the hand closes."""
    s = seed_of("real", "fildeada", i)
    r = rng(s)
    y = np.zeros(secs(0.42))
    largo = (0.090, 0.115, 0.100)[i]
    ra = _norm(hp(limpia(clip(("raspa2", "raspa1", "raspa3")[i]), 12.0), 700.0, 2)[secs(0.02):][: secs(largo)])
    place(y, fade(ra, 0.002, 0.05), 0.0, 0.80)
    place(y, _chapa((5, 0, 2)[i], 1.0, graves=900, dura=0.13, cae=(0.05, 0.05)), 0.0, 0.55)
    place(y, toma("moneda_aire", (0.95, 0.90, 1.0)[i], graves=1500, dura=0.25, cae=(0.02, 0.05)), 0.0, 0.42)
    t = 0.02 + largo + r.uniform(0.0, 0.015)
    place(y, toma(("manotazo2", "manotazo5", "manotazo3")[i], 0.92, graves=220, dura=0.12, cae=(0.008, 0.020)), t, 0.60)
    return densa(y, 2.0)


def palo_piso(i):
    """The broomstick thrown on the asphalt: real boards dropped, pitched to the size of a stick."""
    import sfx_world
    s = seed_of("real", "palo_piso", i)
    x = toma(("tabla1", "tabla3", "tabla2", "tabla5")[i], (1.45, 1.35, 1.55, 1.30)[i], graves=170, dura=0.85, cae=(0.32, 0.10))
    y = np.zeros(len(x) + secs(0.05))
    place(y, x, 0.0, 0.90)
    viejo = sfx_world.palo_piso(i % 3)
    place(y, viejo, 0.0, 0.42)
    place(y, toma(("mad4", "mad7", "mad3", "mad5")[i], 1.12, graves=260, dura=0.18, cae=(0.010, 0.030)), 0.0, 0.40)
    n = secs(0.02)
    place(y, _norm(bp(white(n, s), 2000.0, 8000.0) * env_exp(n, 0.002)), 0.0, 0.16)
    return densa(y, 3.0)


def palo_toque(i):
    """The batter taps the ground with the tip while he waits."""
    import sfx_world
    s = seed_of("real", "palo_toque", i)
    y = np.zeros(secs(0.16))
    place(y, toma(("madtoca", "mad8", "mad6")[i], (0.95, 1.05, 0.92)[i], graves=180, agudos=5500, dura=0.13, cae=(0.006, 0.018)), 0.0, 1.0)
    place(y, sfx_world.palo_toque(i % 2), 0.0, 0.50)
    n = secs(0.03)
    place(y, _norm(bp(white(n, s), 2500.0, 7500.0) * env_exp(n, 0.004)), 0.0, 0.08)
    return y


PASOS = (("pasos2", 0.052), ("pasos2", 0.455), ("pasos1", 0.882), ("pasos2", 0.898), ("pasos2", 1.712), ("pasos3", 0.350), ("pasos2", 2.125), ("pasos3", 1.165))


def zapatos(i):
    """A sneaker on the street: a real step, a little closer than it was recorded."""
    import sfx_world
    s = seed_of("real", "zapatos", i)
    r = rng(s)
    n, t = PASOS[i]
    x = clip(n)[secs(t):][: secs(0.30)]
    x = hp(tono(x, r.uniform(0.96, 1.06)), 80.0, 2)
    x = highshelf(peq(lowshelf(x, 170.0, -3.0), 1200.0, 5.0, 0.7), 3000.0, 1.0)
    x = x[ataque(x, 0.10):]
    e = np.arange(len(x)) / SR
    x = _norm(fade(x * np.exp(-np.maximum(0.0, e - 0.12) / 0.045), 0.0005, 0.03))
    y = np.zeros(secs(0.32))
    place(y, x, 0.0, 1.0)
    place(y, lowshelf(sfx_world.zapatos(i % 6), 170.0, -6.0), 0.0, 0.15)
    return densa(y, 1.5)


def palma(i):
    """One person claps once: six real claps, hardly touched."""
    r = rng(seed_of("real", "palma", i))
    return densa(toma(("palm1", "palm3", "palm5", "palm6", "palm4", "palm7")[i], r.uniform(0.95, 1.05), graves=250, dura=0.26, cae=(0.05, 0.05)), 2.0)


def guacamayas(i):
    """Macaws crossing over the roofs: real parrots brought down to the size of a macaw, far away, coming
    and going, with the echo of the hill."""
    import sfx_world
    s = seed_of("real", "guacamayas", i)
    r = rng(s)
    dur = 3.0
    y = np.zeros(secs(dur))
    lo = limpia(clip("loro1"), 14.0, 15.0)
    a = (0.0, 2.6, 5.0)[i]
    x = tono(lo[secs(a): secs(a + 2.3)], (0.80, 0.86, 0.76)[i])
    place(y, _nivel(fade(x, 0.02, 0.4), -14.0), 0.0, 1.0)
    x = tono(lo[secs((3.0, 0.4, 2.0)[i]):][: secs(1.4)], (0.68, 0.72, 0.70)[i])
    place(y, _nivel(fade(x, 0.05, 0.4), -14.0), r.uniform(0.6, 0.9), 0.55)
    ara = limpia(clip("loro2"), 14.0, 20.0)
    place(y, _nivel(fade(tono(ara, 1.05), 0.05, 0.4), -14.0), 0.1, 0.45)
    viejo = _nivel(sfx_world.guacamayas(i), -14.0)
    y = 0.75 * y
    place(y, viejo, 0.02, 0.60)
    e = np.abs(lp(np.abs(np.pad(viejo, (0, max(0, len(y) - len(viejo))))[: len(y)]), 8.0, 2))      # the flock breathes with the two birds that lead
    y *= 0.45 + 0.55 * np.clip(e / (np.percentile(e, 90) + 1e-9), 0, 1)
    t = np.arange(len(y)) / SR
    y *= np.exp(-0.5 * ((t - 1.25) / 0.85) ** 2) * 0.85 + 0.15
    seco = lp(hp(y, 480.0, 2), 6500.0, 2)
    out = seco.copy()
    for dt, g, fc in ((0.074, 0.26, 3400.0), (0.131, 0.20, 2700.0), (0.213, 0.15, 2100.0), (0.347, 0.10, 1600.0), (0.52, 0.06, 1200.0)):
        k = secs(dt)
        out[k:] += g * lp(seco[:-k], fc, 2)
    return fade(out, 0.004, 0.45)


# ---------------------------------------------------------------------------
# menus: caps and bottles
# ---------------------------------------------------------------------------
def ui_click(i):
    y = np.zeros(secs(0.08))
    place(y, toma("chapa_j", 0.92, graves=700, dura=0.07, cae=(0.004, 0.012)), 0.0, 1.0)
    place(y, toma("clinc", 1.0, graves=900, dura=0.05, cae=(0.002, 0.007)), 0.0, 0.45)
    return y


def ui_elegir(i):
    y = np.zeros(secs(0.34))
    place(y, toma("vid2", 1.10, graves=900, dura=0.32, cae=(0.02, 0.060)), 0.0, 0.80)
    place(y, toma("chapamesa2", 1.15, graves=900, dura=0.08, cae=(0.004, 0.014)), 0.0, 0.70)
    return fade(y, 0.0, 0.08)


def ui_atras(i):
    y = np.zeros(secs(0.18))
    place(y, toma("chapamesa4", 0.80, graves=300, agudos=5000, dura=0.12, cae=(0.006, 0.020)), 0.0, 0.8)
    place(y, toma("mad8", 1.1, graves=220, agudos=4000, dura=0.14, cae=(0.008, 0.022)), 0.0, 0.7)
    return y


def ui_error(i):
    y = np.zeros(secs(0.26))
    place(y, toma("plas4", 0.86, graves=200, agudos=5000, dura=0.11, cae=(0.010, 0.022)), 0.0, 0.95)
    place(y, toma("plas3", 0.74, graves=170, agudos=4500, dura=0.13, cae=(0.012, 0.028)), 0.095, 0.95)
    return densa(y, 4.0)


def ui_listo(i):
    y = np.zeros(secs(0.52))
    place(y, toma("abre4", 1.0, graves=600, dura=0.08, cae=(0.006, 0.018)), 0.0, 0.60)
    place(y, toma("vid5", 0.98, graves=900, dura=0.20, cae=(0.02, 0.045)), 0.012, 0.65)
    place(y, toma("vid2", 1.32, graves=1100, dura=0.40, cae=(0.03, 0.085)), 0.085, 0.95)
    return fade(y, 0.0, 0.12)


# ---------------------------------------------------------------------------
# slow motion
# ---------------------------------------------------------------------------
def _marcha(x, r0, r1, dur, curva=0.8):
    """Tape brake / spin-up: play x at a speed that goes from r0 to r1 in `dur` seconds."""
    n = secs(dur)
    v = r0 * (r1 / r0) ** (np.linspace(0.0, 1.0, n) ** curva)
    x = lp(x, min(19000.0, 17000.0 / max(r0, r1)), 6)
    falta = int(np.sum(v)) + 16
    if len(x) < falta:                                    # not enough tape: go back and forth
        x = np.tile(np.concatenate([x, x[::-1]]), falta // (2 * len(x)) + 1)
    return doppler_resample(x, v)[:n]


def _nota(f, corte, q=1.2, partes=((1.0, 1.0), (1.503, 0.6), (2.01, 0.5))):
    x = sum(g * saw(f * k) for k, g in partes)
    return morph_lp(x, corte, q=q)


def lento_entra(i):
    """Time slows down: the spinning cap, the air and a low note all run down like a record that is
    being stopped, into a soft dark floor."""
    s = seed_of("real", "lento_entra", i)
    dur = (1.0, 0.82)[i]
    n = secs(dur)
    u = np.linspace(0.0, 1.0, n)
    y = st(n)
    giro = _marcha(hp(clip("trompo")[secs((0.3, 1.6)[i]):], 900.0, 2), 2.0, 0.13, dur, 0.70) * (1.0 - u) ** 0.5
    pon(y, _nivel(giro, -14.0), 0.0, 0.95, -0.35)
    otro = _marcha(hp(clip("cuerda"), 350.0, 2), 1.9, 0.20, dur, 0.75) * (1.0 - u) ** 0.5
    pon(y, _nivel(otro, -15.0), 0.0, 0.50, 0.4)
    f = (880.0, 988.0)[i] * (0.105 ** (u ** 0.80))        # the note falls a bit over three octaves
    nota = _nota(f, 7000.0 * (500.0 / 7000.0) ** (u ** 0.8), 1.3, ((1.0, 1.0), (1.006, 0.8), (1.503, 0.45), (0.5, 0.6)))
    nota = hp(nota, 160.0, 2) * env_points(n, [(0, 0.0), (0.008, 1.0), (0.55 * dur, 0.80), (dur, 0.0)])
    pon(y, _nivel(nota, -13.0), 0.0, 1.0)
    pon(y, toma(("boom3", "boom1")[i], 0.9, graves=70, agudos=2600, dura=0.7, cae=(0.05, 0.16)), 0.0, 0.34)
    pon(y, puno(0.16, 480, 120, 0.036, s), 0.0, 0.42)
    sub = saturate(sine(150.0 * (0.25 ** (u ** 0.6))), 10.0, "asym") * env_points(n, [(0, 0), (0.03, 0.7), (0.4 * dur, 1.0), (dur, 0.0)])
    pon(y, _nivel(sub, -13.0), 0.0, 0.42)
    y = saturate(y / peak(y), 2.5, "tanh", oversample=2)
    return fade(sala(y, 1.0, 0.16, s, dur=dur, graves=350.0), 0.0008, 0.30)


def lento_sale(i):
    """Time comes back: everything spins up and is sucked in, and at 0.45 s a snap lets it go."""
    s = seed_of("real", "lento_sale", i)
    t0, dur = 0.45, (0.86, 0.78)[i]
    n = secs(t0)
    u = np.linspace(0.0, 1.0, n)
    y = st(secs(dur))
    plato = tono(clip("plato1"), (1.10, 1.18)[i])
    plato = hp(plato[ataque(plato):][: secs(0.50)], 500.0, 2)[::-1][-n:] * u ** 0.8
    pon(y, _nivel(plato, -14.0), 0.0, 1.20, -0.25)
    giro = _marcha(hp(clip("trompo")[secs((2.0, 0.6)[i]):], 900.0, 2), 0.22, 2.0, t0, 1.25) * u ** 1.6
    pon(y, _nivel(giro, -15.0), 0.0, 0.45, 0.35)
    for ch in (0, 1):
        aire = morph_bp(white(n, s + 4 + ch), 400.0 * (7000.0 / 400.0) ** u, q=1.4) * u ** 2.2
        y[:n, ch] += 0.45 * _nivel(aire, -14.0)
    f = (70.0, 82.0)[i] * (9.0 ** (u ** 1.5))
    nota = _nota(f, 420.0 * (7000.0 / 420.0) ** (u ** 1.4), 1.6) * (0.05 + 0.95 * u ** 1.8)
    pon(y, _nivel(nota, -13.0), 0.0, 0.35)
    corte = np.ones(n)
    k = secs(0.007)                                       # a hair of silence before the snap makes it bigger
    corte[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0, 1, k))
    y[:n] = saturate(y[:n] / peak(y[:n]), 4.0, "tanh", oversample=2) * corte[:, None] * 0.75
    y[:n] *= (0.03 + 0.97 * u ** 0.8)[:, None]
    golpe = np.zeros(secs(dur - t0))
    place(golpe, toma(("crac2", "crac5")[i], 1.0, graves=300, dura=0.20, cae=(0.015, 0.050), umbral=0.2), 0.0, 0.95)
    place(golpe, toma(("tabla3", "hacha1")[i], (1.25, 1.10)[i], graves=250, dura=0.20, cae=(0.015, 0.045), umbral=0.2), 0.0, 0.50)
    place(golpe, toma("dedo1", (0.9, 1.0)[i], graves=500, dura=0.12, cae=(0.010, 0.020), umbral=0.2), 0.0, 0.70)
    place(golpe, puno(0.16, 460, 120, 0.034, s), 0.0, 0.60)
    cola = sala(densa(golpe, 4.0), 0.7, 0.30, s + 1, predelay=0.004, dur=dur - t0)
    mix_into(y, cola, n, 1.0)
    return fade(y, 0.0008, 0.16)


def _vuelo(t, tc, v, b, doppler=0.085):
    """Something passing by: gain and speed ratio at every sample (closest at tc)."""
    d = np.sqrt(b * b + (v * (t - tc)) ** 2)
    return b / d, 1.0 / (1.0 + doppler * v * v * (t - tc) / d)


def pasa_chapa(i):
    """A spinning cap goes past the ear in slow motion. Closest at 0.5 s.  A real spinner and a real rope
    being twirled, both bent by the Doppler of something that passes at a hand's distance."""
    s = seed_of("real", "pasa_chapa", i)
    dur, tc = 1.25, 0.5
    n = secs(dur)
    t = np.arange(n) / SR
    g, ratio = _vuelo(t, tc, (3.0, 4.2, 2.4)[i], (0.30, 0.34, 0.28)[i])
    ph = TWO_PI * np.cumsum((30.0, 21.0, 25.0)[i] * ratio) / SR
    hondo = (0.85, 0.60, 0.40)[i]                         # how much every turn is heard

    def cinta(nombre, a, graves, v, m):
        x = doppler_resample(hp(clip(nombre)[secs(a):], graves, 2), v * ratio)[:n]
        x = np.pad(x, (0, n - len(x)))
        return _norm(x) * (1.0 - m + m * (0.5 + 0.5 * np.sin(ph + 0.6)))

    aire = _norm(morph_bp(white(n, s + 1), 1300.0 * ratio ** 3, q=1.1) * (0.25 + 0.75 * (0.5 + 0.5 * np.sin(2 * ph)) ** 2))
    grave = _norm(morph_bp(white(n, s + 2), 420.0 * ratio ** 3, q=1.6) * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(ph)) ** 2))
    y = cinta("trompo", (0.0, 0.7, 1.3)[i], 900.0, (1.3, 1.2, 0.75)[i], hondo) * (0.70, 0.95, 0.65)[i]
    y += (0.20, 0.25, 0.45)[i] * aire + (0.0, 0.45, 0.45)[i] * grave
    y *= g ** 1.35
    y += 0.60 * cinta("cuerda", (0.0, 0.25, 0.5)[i], 250.0, 1.75, 0.0) * g
    so = toma(("soplo2", "palo3", "rama2")[i], (0.70, 0.45, 0.55)[i], graves=220, punta=False)
    y = _norm(y) + (0.40, 0.15, 0.35)[i] * _norm(al_pico(so, tc, dur, sube=0.15))
    return fade(_norm(hp(y, 200.0, 2)), 0.02, 0.35)


def zumbido_chapa(i):
    """Loop: the cap turning in the air right next to the camera (exactly 40 turns in 2 s)."""
    s = seed_of("real", "zumbido_chapa")
    r = rng(s)
    dur, giros = 2.0, 40
    n = secs(dur)
    t = np.arange(n) / SR
    ph = TWO_PI * giros * t / dur
    f, _, a = cap_modes(s, 1.0, -0.3, split=False)
    metal = np.zeros(n)
    for k, (fk, ak) in enumerate(zip(np.round(f * 0.55 * dur) / dur, a)):
        metal += ak * np.sin(TWO_PI * fk * t + r.uniform(0, 6.28)) * (0.5 + 0.5 * np.sin(ph + 1.1 * k)) ** 2
    banda = lambda fc, w: (lambda q: np.exp(-0.5 * (np.log2(np.maximum(q, 1.0) / fc) / w) ** 2))
    aire = periodic_noise(n, s + 1, banda(1500.0, 0.55)) * (0.2 + 0.8 * (0.5 + 0.5 * np.sin(2 * ph)) ** 2)
    grave = periodic_noise(n, s + 2, banda(520.0, 0.45)) * (0.3 + 0.7 * (0.5 + 0.5 * np.sin(ph)) ** 2)
    x = hp(clip("trompo"), 1500.0, 2)[secs(0.4):]         # the real spinner, joined with itself by a cross-fade
    m = secs(0.5)
    giro = np.array(x[: n])
    w = np.sqrt(np.linspace(0, 1, m))
    giro[:m] = x[:m] * w + x[n: n + m] * w[::-1]
    giro *= 0.4 + 0.6 * (0.5 + 0.5 * np.sin(ph + 0.6))
    return 0.42 * _norm(metal) + 0.50 * _norm(aire) + 0.45 * _norm(grave) + 0.55 * _norm(giro)


# ---------------------------------------------------------------------------
# the film
# ---------------------------------------------------------------------------
def cine_golpe(i):
    """Trailer hit: 0 wood, 1 zinc sheet, 2 glass and tin.  First a hard crack that a phone can play, then
    the weight: driven low notes, two booms, the sheet or the bottle slowed down, and a big room."""
    s = seed_of("real", "cine_golpe", i)
    dur = (1.70, 1.95, 1.80)[i]
    n = secs(0.9)
    u = np.arange(n) / n
    y = st(secs(dur))                                     # body
    baja = saturate(sine((130.0, 122.0, 104.0)[i] * (0.36 ** (u ** 0.45))), 12.0, "asym") * env_ad(n, 0.001, (0.16, 0.16, 0.26)[i])
    pon(y, _norm(hp(baja, 45.0, 2)), 0.0, (0.50, 0.70, 0.80)[i])
    pon(y, toma("boom1", (1.05, 0.98, 1.12)[i], graves=70, dura=1.3, cae=(0.10, 0.30)), 0.0, 0.55)
    pon(y, toma("boom2", (0.90, 1.20, 1.00)[i], graves=200, agudos=6000, dura=1.3, cae=(0.05, 0.30)), 0.0, 0.80, 0.15)
    chapa = toma(("techo2", "techo6", "vid7")[i], (0.70, 0.70, 0.64)[i], graves=200, dura=(1.6, 0.58, 1.6)[i], cae=(0.25, (0.40, 0.12, 0.40)[i]))
    pon(y, chapa, 0.0, 0.70, (-0.3, 0.35, -0.3)[i])       # the second sheet bounces at 0.6 s: cut before
    if i == 0:
        pon(y, toma("tabla2", 0.80, graves=180, dura=0.9, cae=(0.10, 0.16)), 0.0, 0.55, 0.2)
    g = st(secs(0.6))                                     # crack
    pon(g, toma(("hacha1", "clanc3", "clanc3")[i], (0.78, 0.78, 0.92)[i], graves=250, dura=0.5, cae=(0.04, 0.08)), 0.0, 1.0, (0.15, 0.25, 0.2)[i])
    pon(g, toma("puerta3", (0.75, 0.75, 0.82)[i], graves=180, dura=0.5, cae=(0.05, 0.10)), 0.0, 0.80)
    pon(g, toma(("crac1", "hacha2", "plas5")[i], (0.75, 0.85, 0.85)[i], graves=300, dura=0.3, cae=(0.03, 0.05)), 0.0, 0.60, -0.2)
    pon(g, puno(0.22, 620, 150, 0.045, s), 0.0, (0.90, 0.60, 0.90)[i])
    pl = toma(("plato4", "plato1", "plato2")[i], (0.95, 0.85, 1.0)[i], graves=700, dura=1.8, cae=(0.10, 0.32))
    pon(y, pl, 0.0, 0.14, 0.1)
    y = saturate(y / peak(y), 5.0, "tanh", oversample=2)
    y = 0.75 * y / peak(y)
    mix_into(y, saturate(g / peak(g), 4.0, "tanh", oversample=2), 0, 0.95)
    return fade(sala(y, 2.6, 0.40, s, dur=dur, graves=200.0), 0.0, 0.60)


def _cuenta(dur, t0, gap0, gap1, curva=1.0):
    """Times of a roll that accelerates from gap0 to gap1 seconds and never touches the end."""
    t, out = t0, []
    while t < dur - 0.012:
        out.append(t)
        u = (t - t0) / (dur - t0)
        t += gap0 * (gap1 / gap0) ** (u ** curva)
    return out


def cine_subida(i):
    """Riser of exactly 2 s or 4 s: a cap spinning up, caps drumming faster and faster on wood, a
    cymbal and a climbing note. It ends dry, ready for a hit."""
    s = seed_of("real", "cine_subida", i)
    r = rng(s)
    dur = (2.0, 4.0)[i]
    n = secs(dur)
    u = np.linspace(0.0, 1.0, n)
    y = st(n)
    base = (110.0, 98.0)[i]
    f = base * (4.0 ** (u ** 1.6))
    for k, (d, p) in enumerate(((1.0, 0.0), (1.0055, -0.7), (0.9945, 0.7))):
        nota = _nota(f * d, 380.0 * (8000.0 / 380.0) ** (u ** 1.5), 1.7, ((1.0, 1.0), (1.4983, 0.55), (2.0, 0.5), (2.9966, 0.25)))
        trem = 1.0 - (0.45 * u) * (0.5 + 0.5 * np.sin(TWO_PI * np.cumsum(4.0 + 16.0 * u ** 2) / SR))
        pon(y, _nivel(nota * trem * (0.02 + 0.98 * u ** 1.7), -13.0), 0.0, (0.75, 0.5, 0.5)[k], p)
    for ch in (0, 1):
        aire = morph_bp(white(n, s + 5 + ch), 320.0 * (9500.0 / 320.0) ** (u ** 1.3), q=1.6) * (0.015 + u ** 2.2)
        y[:, ch] += 0.50 * _nivel(aire, -15.0)
    giro = _marcha(hp(clip("trompo"), 800.0, 2), 0.16, 2.0, dur, 1.3) * (0.02 + u ** 1.7)
    pon(y, _nivel(giro, -15.0), 0.0, 0.70, 0.25)
    pl = hp(clip("plato3"), 350.0, 2)
    k = int(np.argmax(uniform_filter1d(pl ** 2, secs(0.02))))
    pl = pl[max(0, k - n): k]
    pl = _nivel(pl * np.linspace(0, 1, len(pl)) ** 0.5, -13.0)
    pon(y, fade(pl, 0.05, 0.0), dur - len(pl) / SR, 0.80, -0.2)
    ts = _cuenta(dur, (0.10, 0.25)[i], (0.26, 0.42)[i], 0.034, 0.9)
    for j, t in enumerate(ts):
        w = t / dur
        pon(y, toma(("chapamesa1", "chapamesa2", "chapamesa3", "chapamesa5")[j % 4], 0.9 + 0.35 * w, graves=500, dura=0.09, cae=(0.006, 0.022)),
            t, (0.10 + 0.34 * w ** 1.5) * r.uniform(0.85, 1.1), 0.55 * np.sin(j * 2.1))
        if j % 2 == 0 or w > 0.7:
            pon(y, puno(0.10, 240 + 160 * w, 95 + 60 * w, 0.022, s + j), t, 0.10 + 0.34 * w ** 1.4)
    y = saturate(y / peak(y), 5.0, "tanh", oversample=2)
    env = db2lin(-38.0) + (1 - db2lin(-38.0)) * u ** (0.9, 1.1)[i]
    return fade(y * env[:, None], 0.004, 0.004)


def cine_reves(i):
    """A cymbal played backwards, 1.5 s, that stops dead."""
    s = seed_of("real", "cine_reves", i)
    dur = 1.5
    n = secs(dur)
    y = st(n)
    for nom, v, p, g in (("plato2", 0.95, -0.45, 0.9), ("plato1", 1.12, 0.45, 0.8), ("brillo2", 1.0, 0.0, 0.30)):
        x = tono(clip(nom), v)
        x = hp(x[ataque(x):][: n], 260.0, 2)
        x = fade(x, 0.0, 0.25)[::-1]
        pon(y, _nivel(x, -14.0), dur - len(x) / SR, g, p)
    u = np.linspace(0, 1, n)
    f = 120.0 * 3.0 ** (u ** 2)
    pon(y, _nivel(_nota(f, 300.0 * 12.0 ** u, 1.2) * u ** 3, -14.0), 0.0, 0.45)
    y = sala(y, 0.8, 0.15, s, dur=dur)
    return fade(y * (0.012 + 0.988 * u ** 0.7)[:, None], 0.004, 0.005)


def cine_brillo(i):
    """Metal glitter for a logo or a medal: chimes and a few caps ringing in the air."""
    s = seed_of("real", "cine_brillo", i)
    r = rng(s)
    dur = 2.2
    y = st(secs(dur))
    a = hp(clip("brillo1"), 900.0, 2)
    pon(y, _nivel(fade(a[ataque(a, 0.05):][: secs(2.0)], 0.0, 0.8), -14.0), 0.0, 0.85, -0.3)
    b = tono(hp(clip("brillo2"), 800.0, 2), 1.33)
    pon(y, _nivel(fade(b[ataque(b, 0.05):][: secs(1.8)], 0.0, 0.8), -14.0), 0.03, 0.65, 0.35)
    for k in range(9):
        t = 0.02 + 0.075 * k + r.uniform(0, 0.03)
        pon(y, toma("moneda_aire", r.uniform(0.85, 1.35), graves=3000, dura=0.7, cae=(0.03, 0.14)), t, 0.30 * 0.90 ** k, r.uniform(-0.8, 0.8))
    f = np.array([2093.0, 2637.0, 3136.0, 3951.0, 4699.0, 6272.0])
    n = secs(1.6)
    for k, fk in enumerate(f):                            # a soft bell chord behind, so it reads as "gold" and not as noise
        pon(y, strike([fk, fk * 2.76], [0.45, 0.16], [1.0, 0.35], n, tc=0.0003, seed=s + k, taper=0.3), 0.045 * k, 0.075, 0.8 * np.sin(1.7 * k))
    y = sala(y / peak(y), 1.6, 0.35, s, dur=dur, agudos=9000.0, graves=700.0)
    return fade(y, 0.0, 0.8)


def barrido(i):
    """Replay wipe: air crossing the screen with a cap ringing in the middle (0.35 s)."""
    s = seed_of("real", "barrido", i)
    dur, tc = 0.72, 0.35
    n = secs(dur)
    a = toma(("soplo2", "soplo1", "rama3")[i], (1.05, 1.0, 0.55)[i], graves=260, punta=False)
    b = toma(("rama1", "vara2", "palo2")[i], (0.45, 0.42, 0.6)[i], graves=300, punta=False)
    y = _norm(al_pico(a, tc, dur, sube=0.2, win=0.03)) + 0.6 * _norm(al_pico(b, tc, dur, sube=0.2, win=0.03))
    t = np.arange(n) / SR
    fc = np.where(t < tc, 350.0 * (4800.0 / 350.0) ** (t / tc), 4800.0 * (520.0 / 4800.0) ** ((t - tc) / (dur - tc)))
    e = np.where(t < tc, (t / tc) ** 2.4, np.exp(-(t - tc) / 0.10))
    aire = morph_bp(white(n, s), fc, q=1.3) * e
    y = _norm(y) + 0.75 * _norm(aire)
    giro = _marcha(hp(clip("trompo")[secs(i * 0.8):], 1500.0, 2), 0.5, 1.7, dur, 1.0) * e
    y = _norm(y + 0.40 * _norm(giro)) * np.where(t < tc, 0.72, np.exp(-(t - tc) / (2.0, 0.40, 2.0)[i]))
    place(y, toma(("chapamesa2", "chapamesa6", "chapamesa5")[i], 1.0, graves=700, dura=0.14, cae=(0.008, 0.024)), tc, 0.75)
    place(y, toma("moneda_aire", (0.85, 0.75, 0.95)[i], graves=2400, dura=0.36, cae=(0.04, 0.10)), tc, 0.55)
    return fade(hp(y, 200.0, 2), 0.012, 0.10)


def chapa_gira(i):
    """A cap on its edge: it spins, leans, chatters faster and faster and lies down."""
    x = limpia(clip("gira2"), 16.0, 8.0)
    x = hp(tono(x, 1.10), 420.0, 2)
    x = x[ataque(x, 0.05):]
    e = uniform_filter1d(x ** 2, secs(0.004))
    fin = len(x) - int(np.argmax(e[::-1] > e.max() * 0.02))        # where the coin is finally flat
    y = np.zeros(fin + secs(0.16))
    y[:fin] = fade(_nivel(x[:fin], -14.0), 0.004, 0.004)
    wt, wu = wobble_times(min(3.0, fin / SR - 0.05), 11.0, 95.0, 0.45)
    t0 = fin / SR - (wt[-1] if len(wt) else 0) - 0.004
    for j, (t, u) in enumerate(zip(wt, wu)):
        place(y, cap_tick(secs(0.03), 4000 + j % 11, tc=0.00010, tau_scale=0.12 + 0.3 * u, bright=0.1, click=0.4), max(0.0, t0 + t), 0.055 * (0.35 + 0.65 * u))
    place(y, _chapa(0, 1.0, graves=500, dura=0.12, cae=(0.006, 0.020)), fin / SR, 0.30)
    return y


def destapa(i):
    """A cold bottle is opened: the cap cracks off, the gas breathes, the cap lands on the table."""
    y = np.zeros(secs(1.40))
    place(y, toma(("abre3", "abre2")[i], 1.0, graves=250, dura=0.30, cae=((0.05, 0.12)[i], 0.05)), 0.0, 0.95)
    gas = hp(tono(clip("gas1"), (1.0, 0.93)[i]), 1500.0, 2)[secs((0.10, 0.17)[i]):]
    place(y, _nivel(fade(gas, 0.01, 0.15), -16.0), 0.04, 0.60)
    place(y, _chapa((4, 2)[i], (1.04, 1.0)[i], graves=500, dura=0.80, cae=(0.45, 0.12)), (0.52, 0.47)[i], (0.42, 0.30)[i])
    if i:
        place(y, toma("vid3", 0.92, graves=900, dura=0.35, cae=(0.02, 0.06)), 0.002, 0.28)
    return fade(densa(y, 3.0), 0.0, 0.06)


def vidrio(i):
    """Cheers: bottles that touch, one clear clink and a smaller one behind."""
    s = seed_of("real", "vidrio", i)
    r = rng(s)
    y = np.zeros(secs(0.95))
    place(y, toma(("vid7", "vid8", "vid9")[i], (1.06, 1.0, 1.10)[i], graves=500, dura=0.85, cae=(0.12, 0.30)), 0.0, 0.90)
    place(y, toma(("vid2", "vid5", "vid3")[i], (0.96, 1.04, 0.90)[i], graves=700, dura=0.60, cae=(0.06, 0.20)), 0.0, 0.70)
    t = (0.115, 0.165, 0.090)[i]
    place(y, toma(("vid6", "vid4", "vid5")[i], r.uniform(1.02, 1.12), graves=900, dura=0.50, cae=(0.05, 0.18)), t, 0.50)
    if i != 1:
        place(y, toma(("vid9", "vid7", "vid8")[i], 1.18, graves=900, dura=0.5, cae=(0.05, 0.18)), t + r.uniform(0.07, 0.11), 0.26)
    return fade(densa(y, 2.0), 0.0, 0.25)


def papelillo(i):
    """Confetti cannon: a pop, the burst of air, and the paper raining down."""
    s = seed_of("real", "papelillo", i)
    r = rng(s)
    dur = 2.0
    y = np.zeros(secs(dur))
    place(y, toma("globo1", 0.85, graves=140, dura=0.30, cae=(0.02, 0.05)), 0.0, 1.0)
    place(y, toma("boom2", 1.2, graves=300, dura=0.70, cae=(0.03, 0.10)), 0.0, 0.70)
    place(y, toma("globo2", 0.75, graves=110, dura=0.40, cae=(0.03, 0.07)), 0.0, 0.55)
    y = densa(y, 1.5)
    n = secs(0.6)
    place(y, _norm(morph_bp(white(n, s + 1), 5200.0 * 0.22 ** np.linspace(0, 1, n), q=0.9) * env_exp(n, 0.14)), 0.004, 0.22)
    pa = hp(limpia(clip("papel1"), 10.0), 1800.0, 2)
    ho = hp(limpia(clip("hojas1"), 10.0), 2200.0, 2)
    lluvia = np.zeros(len(y))
    for k in range(110):
        t = 0.05 + 1.75 * r.random() ** 1.5
        src = pa if k % 3 else ho
        m = secs(r.uniform(0.015, 0.060))
        a = int(r.integers(0, len(src) - m - 1))
        g = fade(src[a: a + m], 0.002, 0.45 * m / SR)
        mix_into(lluvia, g / (np.sqrt(np.mean(g ** 2)) + 1e-6), secs(t), np.exp(-1.0 * t) * r.uniform(0.3, 1.0))
    y += 0.55 * _nivel(lluvia, -13.0)
    for k in range(7):
        place(y, toma("moneda_aire", r.uniform(1.1, 1.5), graves=4000, dura=0.12, cae=(0.006, 0.03)), 0.12 + 0.2 * k + r.uniform(0, 0.12), 0.04)
    return fade(y, 0.0, 0.7)


def moto_pasa(i):
    """A small motorcycle goes by at the end of the street."""
    x = clip("moto1")[secs(4.35): secs(9.75)]
    x = hp(lowshelf(x, 220.0, -9.0), 100.0, 2)
    x = highshelf(peq(x, 1300.0, 5.0, 0.7), 5000.0, -2.0)
    return fade(x, 1.1, 1.7)


def corneta(i):
    """A car says hello: 0 two happy toots, 1 one short toot.  With the wall across the street."""
    x = clip(("bocina1", "bocina2")[i])
    x = x[ataque(x, (0.06, 0.40)[i]): ][: secs((0.86, 0.62)[i])]
    x = hp(x, 260.0, 2)
    x = _norm(fade(x, 0.002, 0.05))
    y = np.zeros(len(x) + secs(0.22))
    y[: len(x)] = x
    for dt, g, fc in ((0.041, 0.22, 3800.0), (0.093, 0.13, 2600.0), (0.150, 0.07, 1900.0)):
        place(y, lp(x, fc, 2), dt, g)
    return fade(y, 0.0, 0.08)


# ---------------------------------------------------------------------------
# the people around the game
# ---------------------------------------------------------------------------
def _voz(nombre, r=1.0, a=0.0, dura=None, sube=0.03, baja=0.2, curva=None, graves=170.0, agudos=9000.0):
    """One recorded voice (or small knot of voices) with its own speed, entrance and pitch curve."""
    x = limpia(clip(nombre), 14.0, 8.0, 1.8)[secs(a):]
    x = lp(hp(x, graves, 2), agudos, 2)
    m = len(x) if not dura else min(len(x), secs(dura * r * 1.25))
    x = x[:m]
    n = int(len(x) / r)
    v = np.full(n, r)
    if curva is not None:
        v = r * np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(curva)), curva)
    y = doppler_resample(x, v)
    if dura:
        y = y[: secs(dura)]
    return _nivel(fade(y, sube, min(baja, 0.6 * len(y) / SR)), -15.0, 0.1)


def _calle(y, s, nivel=0.16, t60=0.5, dur=None):
    return sala(y, t60, nivel, s, predelay=0.018, agudos=4200.0, graves=260.0, dur=dur)


def gente_uf(i):
    """It went past by nothing: the friends go 'uuuh!', all at once and then letting it go."""
    s = seed_of("real", "gente_uf", i)
    dur = (1.20, 1.0, 1.35)[i]
    y = st(secs(dur))
    cae = (0.96, 1.05, 1.04, 0.97, 0.88)
    capas = (
        (("oh1", 1.06, 0.70, 0.00, -0.35, 0.95), ("oh2", 0.98, 0.42, 0.02, 0.40, 0.90), ("oh3", 1.16, 0.70, 0.05, 0.05, 0.50), ("susto4", 0.94, 0.05, 0.00, -0.6, 0.55)),
        (("oh2", 1.10, 0.40, 0.00, 0.30, 0.95), ("oh3", 0.96, 0.72, 0.015, -0.40, 0.85), ("oh1", 1.22, 0.85, 0.04, -0.1, 0.45), ("susto7", 0.90, 0.07, 0.00, 0.6, 0.50)),
        (("oh3", 1.05, 0.65, 0.00, -0.25, 0.95), ("oh1", 0.92, 0.80, 0.03, 0.45, 0.85), ("oh2", 1.18, 0.55, 0.06, 0.0, 0.50), ("susto5", 0.92, 0.03, 0.00, -0.55, 0.55)),
    )[i]
    for nom, r, a, t, p, g in capas:
        pon(y, _voz(nom, r, a, dur - t - 0.02, 0.03, 0.45, cae), t, g, p)
    y *= env_points(len(y), [(0, 0.85), (0.10, 1.0), (0.32 * dur, 0.95), (0.7 * dur, 0.50), (dur, 0.12)])[:, None]
    return fade(_calle(y, s, dur=dur), 0.0, 0.18)


def gente_grito(i):
    """The same friends when the cap goes over everybody: they all shout at once."""
    s = seed_of("real", "gente_grito", i)
    dur = (2.0, 2.35, 1.8)[i]
    y = st(secs(dur))
    capas = (                                             # clip, speed, from second, enters at, pan, gain
        (("bravo1", 0.93, 0.17, 0.00, -0.10, 0.90), ("bravo5", 0.96, 0.14, 0.03, 0.55, 0.90), ("bravo4", 0.90, 0.05, 0.05, -0.55, 0.60), ("bravo7", 0.94, 0.05, 0.06, 0.25, 0.60)),
        (("bravo3", 0.98, 0.10, 0.00, -0.45, 0.90), ("bravo1", 1.02, 0.17, 0.02, 0.45, 0.85), ("bravo7", 1.00, 0.05, 0.04, 0.05, 0.90)),
        (("bravo7", 0.95, 0.05, 0.00, 0.35, 0.90), ("bravo4", 0.92, 0.05, 0.02, -0.40, 0.90), ("bravo5", 0.90, 0.14, 0.04, 0.60, 0.60), ("bravo3", 0.93, 0.10, 0.05, -0.05, 0.60), ("bravo1", 0.97, 0.30, 0.02, -0.65, 0.60)),
    )[i]
    for nom, r, a, t, p, g in capas:
        pon(y, _voz(nom, r, a, dur - t - 0.02, 0.018, 0.75), t, g, p)
    return fade(compress(_calle(y, s, 0.10, dur=dur), -18.0, 1.5, 0.01, 0.15), 0.0, 0.55)


def gente_ay(i):
    """Three strikes: the friends deflate, 'aaah...'."""
    s = seed_of("real", "gente_ay", i)
    dur = (1.55, 1.75)[i]
    y = st(secs(dur))
    cae = (1.02, 1.0, 0.94, 0.86, 0.78)
    capas = (
        (("pena1", 1.0, 0.10, 0.00, 0.0, 1.0), ("pena1", 0.86, 0.14, 0.05, -0.5, 0.60), ("oh2", 0.86, 0.50, 0.03, 0.45, 0.55), ("suspiro", 0.95, 0.0, 0.10, 0.3, 0.30)),
        (("pena1", 0.93, 0.10, 0.00, 0.15, 1.0), ("pena1", 1.13, 0.12, 0.06, 0.55, 0.50), ("oh1", 0.80, 0.80, 0.02, -0.45, 0.60), ("oh3", 0.90, 0.80, 0.08, -0.1, 0.40)),
    )[i]
    for nom, r, a, t, p, g in capas:
        pon(y, _voz(nom, r, a, dur - t - 0.02, 0.05, 0.8, cae), t, g, p)
    return fade(_calle(y, s, dur=dur), 0.0, 0.45)


def gente_aplauso(i):
    """Eight or ten people clapping on the sidewalk."""
    s = seed_of("real", "gente_aplauso", i)
    r = rng(s)
    dur = 2.6
    n = secs(dur)
    y = st(n)
    for nom, v, a, p, g in ((("aplauso1", 1.0, 0.45, -0.3, 0.9), ("aplauso3", 1.04, 0.35, 0.4, 0.7)),
                            (("aplauso3", 0.97, 1.3, -0.35, 0.8), ("aplauso1", 1.06, 1.5, 0.35, 0.85)))[i]:
        x = hp(limpia(clip(nom), 10.0, 10.0), 420.0, 2)[secs(a):]
        x = tono(x, v)[:n]
        pon(y, _nivel(x, -15.0, 0.1), 0.0, g, p)
    for k in range(3):                                    # three of them are close to us
        t, gap, p = r.uniform(0.0, 0.10), r.uniform(0.19, 0.24), (-0.55, 0.1, 0.6)[k]
        while t < dur - 0.4:
            pon(y, toma(("palm1", "palm3", "palm4", "palm2", "palm5")[int(r.integers(0, 5))], r.uniform(0.92, 1.08), graves=450, dura=0.13, cae=(0.010, 0.022)),
                t, 0.24 * r.uniform(0.7, 1.1), p)
            t += gap * r.uniform(0.92, 1.10)
    y = _calle(y, s, 0.14, dur=dur)
    env = env_points(n, [(0, 0.85), (0.25, 1.0), (1.5, 0.9), (dur, 0.25)])
    return fade(y * env[:, None], 0.001, 0.7)


def latido(i):
    """One heartbeat, lub-dub: short dry thumps.  The 2nd to 6th harmonics and the dry knock are what a phone
    speaker gives back; the 60 Hz is for earphones."""
    s = seed_of("real", "latido", i)
    y = np.zeros(secs(0.72))

    def golpe(f0, f1, cae, g, t):
        n = secs(0.30)
        q = np.arange(n) / SR
        fase = TWO_PI * np.cumsum(f1 + (f0 - f1) * np.exp(-q / 0.02)) / SR
        x = np.sin(fase) * env_ad(n, 0.006, cae)
        x += 0.45 * sum(a * np.sin(k * fase + 0.7 * k) for k, a in ((2, 0.8), (3, 0.6), (4, 0.5), (5, 0.35), (6, 0.2))) * env_ad(n, 0.004, cae * 0.7)
        x = _norm(x) + 0.2 * _norm(lp(white(n, s + int(t * 1000)), 850.0, 2)) * env_ad(n, 0.003, 0.02)
        place(y, _norm(lp(x, 850.0, 2)), t, g)
        place(y, toma("golpeseco", 0.8, a=0.15, graves=60, agudos=900, dura=0.2, cae=(0.02, 0.05)), t, 0.8 * g)

    golpe((130.0, 145.0)[i], (60.0, 66.0)[i], (0.050, 0.038)[i], 1.0, 0.0)
    golpe((162.0, 180.0)[i], (72.0, 80.0)[i], (0.038, 0.028)[i], 0.70, (0.29, 0.25)[i])
    return fade(y, 0.001, 0.10)


# ---------------------------------------------------------------------------
# powers: the synthesized signature with the real thing inside.  Same length and same moments as before.
# ---------------------------------------------------------------------------
def _firma(nombre):
    import sfx_powers
    return _norm(getattr(sfx_powers, nombre)())


def poder_carga(i):
    """Charge, exactly 1.2 s, still rising when it is cut."""
    n = secs(1.2)
    u = np.linspace(0.0, 1.0, n)
    y = 0.75 * _firma("poder_carga")[:n]
    y += 0.55 * _norm(_marcha(hp(clip("trompo")[secs(0.4):], 900.0, 2), 0.30, 2.1, 1.2, 1.3) * (0.04 + u ** 1.5))
    pl = hp(clip("plato3"), 500.0, 2)
    k = int(np.argmax(uniform_filter1d(pl ** 2, secs(0.02))))
    pl = pl[max(0, k - n): k]
    y[n - len(pl):] += 0.40 * _norm(pl * np.linspace(0, 1, len(pl)))
    return fade(densa(y, 3.0), 0.01, 0.008)


def poder_abeja(i):
    """A real bee that comes, circles and goes."""
    x = tono(clip("abeja1")[secs(0.98): secs(1.98)], 1.05)
    x = highshelf(peq(lowshelf(hp(x, 170.0, 2), 360.0, -5.0), 1100.0, 11.0, 0.6), 2200.0, 9.0)
    b = highshelf(hp(clip("abeja2")[secs(0.28): secs(1.25)], 300.0, 2), 1500.0, 6.0)
    y = np.zeros(secs(0.95))
    place(y, _norm(x) * hann_env(len(x), 0.48) ** 0.35, 0.0, 0.9)
    place(y, _norm(b) * hann_env(len(b), 0.5) ** 0.6, 0.0, 0.45)
    y += 0.50 * _firma("poder_abeja")[: len(y)]
    return fade(y, 0.02, 0.05)


def poder_pelicano(i):
    """Two heavy wing beats and the squawk."""
    y = np.zeros(secs(1.0))
    ala = _norm(lp(hp(clip("alas1"), 90.0, 2), 5000.0, 2))
    for k, t in enumerate((0.0, 0.23)):
        x = tono(ala[secs(0.70): secs(0.90)], (0.95, 1.05)[k])
        place(y, _norm(x) * hann_env(len(x), 0.35) ** 0.5, t, 0.60)
    voz = tono(limpia(clip("loro1"), 14.0, 15.0)[secs(1.0):][: secs(0.44)], 0.85)
    place(y, _norm(fade(hp(voz, 300.0, 2), 0.02, 0.10)), 0.44, 1.0)
    place(y, _firma("poder_pelicano"), 0.0, 0.75)
    return fade(densa(y, 2.0), 0.003, 0.03)


def poder_frenazo(i):
    """Tyres that let go: two real squeals and a little of the older one."""
    y = np.zeros(secs(0.92))
    a = hp(clip("cauchos1")[: secs(0.60)], 320.0, 2)
    place(y, _norm(fade(a, 0.004, 0.08)), 0.0, 1.0)
    b = hp(tono(clip("cauchos2"), 0.90)[secs(0.80): secs(1.65)], 420.0, 2)
    place(y, _norm(fade(b, 0.02, 0.20)), 0.0, 0.60)
    y += 0.20 * _firma("poder_frenazo")[: len(y)]
    return fade(densa(y, 3.0), 0.001, 0.05)


def poder_hacha(i):
    """The axe: air, a real chop into a log at 0.165 s."""
    y = np.zeros(secs(0.85))
    place(y, _norm(al_pico(toma("rama2", 0.72, graves=200, punta=False), 0.120, 0.22, sube=0.06)), 0.0, 0.30)
    t = 0.165
    place(y, toma("hacha1", 1.0, graves=90, dura=0.60), t, 1.0)
    place(y, toma("hacha2", 1.0, graves=110, dura=0.45, cae=(0.10, 0.10)), t, 0.70)
    place(y, _firma("poder_hacha"), 0.0, 0.15)
    return _aliento(fade(y, 0.004, 0.05))


def poder_teleferico(i):
    """The cable car leaves: bell, motor, chain over the wheels."""
    y = np.zeros(secs(1.1))
    for t, g in ((0.10, 0.60), (0.56, 0.50)):
        place(y, toma("cadena", 0.92, a=0.05, graves=500, dura=0.50, cae=(0.36, 0.06)), t, g)
    m = hp(clip("taladro")[secs(0.55): secs(1.65)], 180.0, 2)
    place(y, _norm(fade(lp(m, 3800.0, 2), 0.08, 0.2)), 0.0, 0.35)
    y += 0.80 * _firma("poder_teleferico")[: len(y)]
    return fade(densa(y, 2.0), 0.002, 0.10)


def poder_mango(i):
    """The branch shakes, the stem snaps, the mango whistles down and lands."""
    y = np.zeros(secs(0.95))
    ho = hp(clip("mata")[secs(0.98): secs(1.28)], 600.0, 2)
    place(y, _norm(ho) * hann_env(len(ho), 0.4) ** 0.5, 0.0, 0.85)
    place(y, toma("crac5", 1.35, graves=900, dura=0.06, cae=(0.004, 0.012)), 0.17, 0.45)
    place(y, 0.65 * _firma("poder_mango"), 0.0, 1.0)
    place(y, toma("fruta", 0.80, graves=70, dura=0.35, cae=(0.08, 0.08)), 0.50, 1.10)
    place(y, toma("fruta", 1.25, graves=90, dura=0.25, cae=(0.04, 0.05)), 0.64, 0.38)
    return fade(densa(y, 3.0), 0.004, 0.05)


def poder_corte(i):
    """Steel through the air."""
    y = np.zeros(secs(0.80))
    place(y, toma("espada", 1.05, graves=500, punta=False), 0.0, 0.90)
    place(y, toma("cuchillo", 1.0, a=0.02, graves=700, punta=False), 0.0, 0.65)
    y += 0.45 * np.pad(_firma("poder_corte"), (0, len(y)))[: len(y)]
    return fade(densa(y, 2.0), 0.003, 0.15)


def poder_aleteo(i):
    """Feathers: a pigeon taking off, and under it the six beats of the older one."""
    y = 0.30 * _firma("poder_aleteo")
    x = hp(clip("alas2")[secs(0.30):], 150.0, 2)[: len(y)]
    place(y, _norm(fade(x, 0.01, 0.15)), 0.0, 1.0)
    return fade(densa(y, 2.0), 0.004, 0.05)


# ---------------------------------------------------------------------------
# places: the two 48 s loops
# ---------------------------------------------------------------------------
def _cinta(tramos, graves=250.0, agudos=None, cruce=1.5):
    """Recordings turned into a bed that closes on itself: (clip, second) pieces at the same level joined by
    cross-fades, the last one with the first."""
    import ambience as A
    m, paso = secs(cruce), A.N // len(tramos)
    sube = np.sin(np.linspace(0.0, np.pi / 2, m))
    y = np.zeros(A.N)
    for k, (nombre, a) in enumerate(tramos):
        x = hp(clip(nombre), graves, 2)
        if agudos:
            x = lp(x, agudos, 2)
        p = _cama(x[secs(a):][: paso + m], -30.0)
        if len(p) < paso + m:
            raise ValueError(f"{nombre} is too short to start at {a}")
        p[:m] *= sube
        p[-m:] *= sube[::-1]
        y[(np.arange(len(p)) + k * paso) % A.N] += p
    return y


def _cama(x, db):
    """Mean K-weighted level, for things that go on and on."""
    k = k_weight(x)
    return x * float(db2lin(db - 10.0 * np.log10(np.mean(k * k) + 1e-20)))


def _lecho(out, izq, der, db, **k):
    """The same place on both sides but at different moments: wide, and still whole on one speaker."""
    a, b = _cama(_cinta(izq, **k), db), _cama(_cinta(der, **k), db)
    out[:, 0] += 0.85 * a + 0.30 * b
    out[:, 1] += 0.30 * a + 0.85 * b


def _rato(nombre, a, b, sube, baja, graves=250.0, r=1.0, limpio=0.0):
    """A stretch of a recording that comes and goes."""
    x = clip(nombre)
    if limpio:
        x = limpia(x, limpio, 12.0)
    return _norm(fade(hp(tono(x[secs(a): secs(b)], r), graves, 2), sube, baja))


def _pasa(x, p0, p1):
    """Mono that crosses from p0 to p1."""
    q = (np.linspace(p0, p1, len(x)) + 1.0) * np.pi / 4.0
    return np.stack([x * np.cos(q), x * np.sin(q)], axis=1) * np.sqrt(2.0)


def _lugar(cama, sucesos, nivel=-29.0, techo=-12.3):
    """Bed + events ((sound, second, dB, name)): the loop at -29 LUFS with its peaks held under -12 dBFS."""
    import ambience as A
    from lib.dsp import periodic_process
    marcas = []
    x = np.array(cama)
    for y, t, db, nombre in sucesos:
        if t < 2.0 or t + len(y) / SR > A.T - 1.0:
            raise ValueError(f"{nombre}: {t:.1f} to {t + len(y) / SR:.1f} s is too close to the seam")
        mix_into(x, y, secs(t), float(db2lin(db)))
        if nombre:
            marcas.append((t, nombre))
    x = periodic_process(x, lambda q: hp(q, 30.0, 2))
    g = _lufs(x)
    x = x * float(db2lin(nivel - g))
    x = periodic_process(x, lambda q: limit(q, techo, 0.005, 0.12))
    return x, sorted(marcas)


def _lufs(x):
    """Gated loudness (BS.1770), close enough to balance."""
    k = np.stack([k_weight(x[:, 0]), k_weight(x[:, 1])], axis=1)
    p = uniform_filter1d(np.sum(k * k, axis=1), secs(0.4), mode="wrap")[:: secs(0.1)]
    L = -0.691 + 10.0 * np.log10(p + 1e-20)
    v = p[L > -70.0]
    v = p[L > -0.691 + 10.0 * np.log10(np.mean(v)) - 10.0]
    return float(-0.691 + 10.0 * np.log10(np.mean(v)))


def amb_barrio_tarde():
    """The hill at five in the afternoon.  From the synthesized version stay the city hum, the wind, a few
    crickets, somebody's stereo two blocks away and the kiskadee; the street, the children, the dogs, the
    motorcycle, the rooster and the other birds are recordings."""
    import ambience as A
    b = A.bed() + 0.55 * A.crickets() + 0.70 * A.radio()
    _lecho(b, (("pueblo", 0.0), ("calle1", 2.0), ("pueblo", 2.2), ("calle1", 6.0)), (("calle1", 4.5), ("pueblo", 1.4), ("calle1", 0.5), ("pueblo", 0.3)), -42.5, graves=260.0)
    _lecho(b, (("ninos2", 0.0), ("ninos1", 1.0), ("ninos2", 3.5)), (("ninos1", 3.5), ("ninos2", 1.5), ("ninos1", 0.0)), -46.5, graves=480.0, agudos=4200.0)
    far = A.far
    lejos = lambda x, p, f, w, t60=1.5, s=5: far(x, p, lp_hz=f, wet=w, t60=t60, seed=s)
    moto = _pasa(lp(_rato("moto3", 0.0, 4.8, 0.7, 1.6, 90.0), 2600.0, 2), -0.75, 0.55)
    ara = [_norm(guacamayas(k)) for k in (0, 1)]
    ev = [
        (lejos(_rato("pajaro1", 0.0, 3.2, 0.01, 0.2, 900.0), -0.35, 8000.0, 0.22, 1.1, 3), 3.2, -13.0, "bird"),
        (lejos(_rato("perro1", 0.0, 3.3, 0.01, 0.2, 180.0), -0.55, 3200.0, 0.45), 7.2, -13.5, "dog A"),
        (lejos(_rato("perro2", 0.0, 3.0, 0.01, 0.3, 200.0, 1.16), 0.70, 2300.0, 0.90, 1.7, 6), 9.7, -19.0, "dog B"),
        (moto, 13.4, -16.0, "motorcycle"),
        (lejos(_rato("gallo", 0.0, 2.2, 0.02, 0.2, 350.0), 0.30, 2600.0, 1.0, 1.9, 7), 19.6, -24.0, "rooster"),
        (far(A.kiskadee(2), -0.25, lp_hz=7500.0, wet=0.22, t60=1.1, seed=3), 22.6, -13.0, "cristofue"),
        (lejos(_rato("ninos3", 0.2, 9.5, 0.6, 2.2, 420.0), 0.55, 3800.0, 0.55, 1.4, 8), 23.8, -16.5, "children"),
        (_pasa(lp(ara[0], 5200.0, 2), -0.85, 0.10), 32.4, -12.5, "macaws"),
        (_pasa(lp(ara[1], 5200.0, 2), -0.05, 0.85), 34.6, -14.0, None),
        (lejos(_rato("perro2", 0.0, 3.0, 0.01, 0.3, 200.0, 1.10), 0.70, 2300.0, 0.90, 1.7, 6), 38.9, -20.0, "dog B"),
        (lejos(_rato("perro1", 0.0, 2.7, 0.01, 0.2, 180.0, 0.97), -0.62, 2600.0, 0.70), 40.6, -17.0, "dog A"),
        (lejos(_rato("pajaro3", 0.0, 2.6, 0.01, 0.2, 900.0), 0.45, 7000.0, 0.30, 1.1, 3), 42.8, -16.0, "bird"),
    ]
    return _lugar(b, ev)


def amb_ucv_tarde():
    """The lawn of the university at four in the afternoon.  Synthesized: the highway, the palms, the cicadas,
    the dominoes, the little bells of the ice cream cart, somebody learning the drum far away, the kiskadee.
    Recorded: the students talking outside, the birds and the flock of parakeets."""
    import ambience as A
    import ambience_ucv as U
    b = U.bed() + 0.8 * U.chicharras()
    _lecho(b, (("palenque", 0.5), ("palenque", 2.5), ("palenque", 1.5)), (("palenque", 2.3), ("palenque", 1.0), ("palenque", 0.2)), -43.0, graves=700.0, agudos=9000.0)
    corro = _cama(_cinta((("patio1", 0.0), ("patio1", 6.0), ("patio1", 3.0)), 260.0, 2900.0), -38.5)      # the cafetin, behind the batter to the right
    otro = _cama(_cinta((("patio1", 7.0), ("patio1", 2.0), ("patio1", 5.0)), 260.0, 2300.0), -46.0)
    b += pan(corro, 0.55) + pan(otro, -0.55)
    far = A.far
    lejos = lambda x, p, f, w, t60=1.1, s=11: far(x, p, lp_hz=f, wet=w, t60=t60, seed=s)
    bandada = _norm(hp(limpia(clip("loro3"), 12.0), 1500.0, 2)[secs(1.0): secs(5.6)])
    n = len(bandada)
    bandada = fade(doppler_resample(np.pad(bandada, (0, secs(1.0))), np.linspace(1.10, 0.95, n)), 1.4, 2.0)
    tb = U.tambor(950)
    tb = tb * np.interp(np.arange(len(tb)) / len(tb), [0, 0.25, 0.75, 1], [0.35, 1, 1, 0.3])
    ev = [
        (lejos(A.kiskadee(21), 0.45, 7000.0, 0.2, 1.0, 3), 2.6, -16.0, "cristofue"),
        (lejos(_rato("patio2", 0.0, 4.9, 0.5, 1.0, 260.0), 0.60, 2100.0, 0.6), 5.6, -17.0, "table talk"),
        (lejos(_rato("gorrion", 0.0, 2.2, 0.05, 0.3, 1500.0), -0.6, 7000.0, 0.3, 1.0, 4), 12.4, -21.0, "sparrow"),
        (_pasa(lp(bandada, 7500.0, 2), 0.85, -0.85), 16.2, -17.0, "parakeets"),
        (lejos(tb, -0.35, 800.0, 0.9, 1.7, 14), 19.6, -26.0, "tambor practice"),
        (lejos(U.campanitas(930, [0.0, 0.19, 0.41, 0.58, 1.55, 1.73, 1.96]), -0.75, 5200.0, 0.6, 1.3, 13), 21.2, -24.0, "ice cream cart"),
        (lejos(A.kiskadee(22), 0.45, 7000.0, 0.2, 1.0, 3), 26.4, -15.0, "cristofue"),
        (lejos(A.kiskadee(23), -0.7, 5200.0, 0.4, 1.2, 4), 27.9, -22.0, None),
        (lejos(_rato("patio2", 0.6, 5.0, 0.5, 1.0, 260.0, 0.94), 0.50, 1900.0, 0.7), 30.0, -18.0, "table talk"),
        (lejos(_rato("pajaro1", 0.0, 3.2, 0.02, 0.3, 900.0), -0.5, 7000.0, 0.35, 1.2, 4), 35.6, -19.0, "bird"),
        (lejos(U.revuelve(860), 0.58, 5200.0, 0.3, 0.9, 12), 38.4, -25.0, "shuffle"),
        (lejos(U.campanitas(931, [0.0, 0.2, 0.39, 0.62]), -0.85, 4200.0, 0.8, 1.4, 13), 42.0, -28.0, None),
    ]
    for k, t in enumerate((8.1, 10.2, 11.9, 30.8, 33.1, 34.7)):
        ev.append((lejos(U.ficha(800 + 9 * k, 1.0), 0.58, 5200.0, 0.35, 0.9, 12), t, -23.0 - (k % 3), "domino" if k in (0, 3) else None))
    return _lugar(b, ev)


# ---------------------------------------------------------------------------
# the list
# ---------------------------------------------------------------------------
def F(fn, tomas, gain, nivel, **k):
    """nivel = how loud the family is in the game: loudest 50 ms (K-weighted, dB) with the manifest gain
    already applied.  The old synthesized set was measured first and this one keeps its balance."""
    return dict(fn=fn, tomas=tomas, gain=gain, nivel=nivel, **k)


FAMILIAS = {
    "hit_clean": F(hit_clean, 4, 1.0, -11.0),
    "hit_weak": F(hit_weak, 3, 0.85, -16.5),
    "hit_foul": F(hit_foul, 3, 0.7, -18.0),
    "chapa_gavera": F(chapa_gavera, 4, 1.0, -14.5),
    "chapa_gavera_borde": F(chapa_gavera_borde, 3, 0.85, -17.0),
    "chapa_piso": F(chapa_piso, 7, 0.8, -19.5),
    "chapa_pared": F(chapa_pared, 3, 0.85, -18.5),
    "chapa_techo": F(chapa_techo, 3, 0.9, -12.5),
    "chapa_carro": F(chapa_carro, 3, 0.9, -12.8),
    "premio_pipote": F(premio_pipote, 3, 0.95, -12.4),
    "swing": F(swing, 4, 0.8, -15.0, clava=0.11),
    "swing_fuerte": F(swing_fuerte, 3, 0.95, -13.0, clava=0.15),
    "lanzamiento": F(lanzamiento, 3, 0.7, -17.5, clava=0.09, win=0.006),
    "atrapada": F(atrapada, 4, 0.9, -17.5),
    "fildeada": F(fildeada, 3, 0.8, -18.5),
    "palo_piso": F(palo_piso, 4, 0.75, -17.0),
    "palo_toque": F(palo_toque, 3, 0.45, -31.0),
    "zapatos": F(zapatos, 8, 0.55, -21.0),
    "palma": F(palma, 6, 0.7, -21.0),
    "guacamayas": F(guacamayas, 3, 0.4, -20.0, largo=True),
    "ui_click": F(ui_click, 1, 0.6, -20.5),
    "ui_elegir": F(ui_elegir, 1, 0.7, -17.0),
    "ui_atras": F(ui_atras, 1, 0.7, -20.0),
    "ui_error": F(ui_error, 1, 0.8, -17.0),
    "ui_listo": F(ui_listo, 1, 0.7, -16.0),
    "poder_carga": F(poder_carga, 1, 0.8, -14.6, largo=True, justo=True),
    "poder_abeja": F(poder_abeja, 1, 0.8, -15.0, largo=True),
    "poder_pelicano": F(poder_pelicano, 1, 0.8, -15.6, largo=True),
    "poder_frenazo": F(poder_frenazo, 1, 0.8, -15.6, largo=True),
    "poder_hacha": F(poder_hacha, 1, 0.8, -14.6),
    "poder_teleferico": F(poder_teleferico, 1, 0.8, -15.0),
    "poder_mango": F(poder_mango, 1, 0.8, -15.6),
    "poder_corte": F(poder_corte, 1, 0.8, -13.4),
    "poder_aleteo": F(poder_aleteo, 1, 0.8, -14.8),
    "gente_uf": F(gente_uf, 3, 0.8, -15.0, largo=True),
    "gente_grito": F(gente_grito, 3, 0.85, -13.0, largo=True),
    "gente_ay": F(gente_ay, 2, 0.7, -16.5, largo=True),
    "gente_aplauso": F(gente_aplauso, 2, 0.65, -17.5, largo=True),
    "latido": F(latido, 2, 1.0, -13.8, pico=0.01),
    "lento_entra": F(lento_entra, 2, 0.8, -13.0, largo=True, justo=True),
    "lento_sale": F(lento_sale, 2, 0.8, -12.0, largo=True, justo=True, pico=0.45),
    "pasa_chapa": F(pasa_chapa, 3, 0.7, -15.5, clava=0.5, win=0.06, largo=True),
    "zumbido_chapa": F(zumbido_chapa, 1, 0.4, -21.0, bucle=True),
    "cine_golpe": F(cine_golpe, 3, 0.9, -11.5, pico=0.0),
    "cine_subida": F(cine_subida, 2, 0.75, -12.5, largo=True, justo=True, picos=(2.0, 4.0)),
    "cine_reves": F(cine_reves, 1, 0.7, -14.0, largo=True, justo=True, pico=1.5),
    "cine_brillo": F(cine_brillo, 1, 0.55, -18.0, largo=True),
    "barrido": F(barrido, 3, 0.7, -14.5, clava=0.35, win=0.03),
    "chapa_gira": F(chapa_gira, 1, 0.7, -19.0, largo=True),
    "destapa": F(destapa, 2, 0.8, -16.0),
    "vidrio": F(vidrio, 3, 0.7, -17.0),
    "papelillo": F(papelillo, 1, 0.8, -14.5),
    "moto_pasa": F(moto_pasa, 1, 0.5, -20.0, largo=True),
    "corneta": F(corneta, 2, 0.5, -18.0, largo=True),
}


AMBIENTES = {"amb_barrio_tarde": amb_barrio_tarde, "amb_ucv_tarde": amb_ucv_tarde}


def nivel_db(x, win=0.05):
    """Loudest 50 ms, K-weighted. A stereo file counts the average power of its two sides, which is what
    makes it comparable with a mono file played in the centre."""
    x = np.asarray(x, dtype=float)
    k = k_weight(np.concatenate([x, np.zeros((secs(0.02),) + x.shape[1:])]))
    p = k * k if k.ndim == 1 else np.mean(k * k, axis=1)
    w = max(8, min(len(p), secs(win)))
    c = np.concatenate([[0.0], np.cumsum(p)])
    return float(10.0 * np.log10(max(1e-20, np.max(c[w:] - c[:-w]) / w)))


_FONO = signal.butter(3, 420.0, "hp", fs=SR, output="sos")


def sonoridad(x):
    """The number the families are balanced with: halfway between what earphones play and what is left on a
    phone speaker, which gives almost nothing below 400 Hz."""
    return 0.5 * nivel_db(x) + 0.5 * nivel_db(signal.sosfilt(_FONO, x, axis=0))


def _recorta(x, techo):
    """Soft clip: rounds the tip of a hit, keeps its attack."""
    c = float(db2lin(techo))
    y = signal.resample_poly(np.tanh(signal.resample_poly(x, 4, 1, axis=0) / c) * c, 1, 4, axis=0)
    return y[: len(x)]


def _lleva(x, quiero, techo, largo):
    """Brings x to the loudness `quiero` with its peak under `techo`."""
    for _ in range(10):
        x = x * float(db2lin(quiero - sonoridad(x)))
        if float(lin2db(peak(x))) <= techo + 0.02:
            break
        x = limit(x, techo, 0.003, 0.05) if largo else _recorta(x, techo)
        if peak(x) > float(db2lin(techo)):
            x = x * float(db2lin(techo)) / peak(x)
        if abs(quiero - sonoridad(x)) < 0.15:
            break
    return x


def _aliento(x):
    """The sounds with a fixed hit cannot be trimmed at the front: if they start from digital silence, a breath of
    air 56 dB under the peak joins the first sample with the rise."""
    a = np.abs(x) if x.ndim == 1 else np.max(np.abs(x), axis=1)
    k = int(np.argmax(a > np.max(a) * float(db2lin(-52.0))))
    if k < secs(0.004):
        return x
    n = min(len(x), k + secs(0.030))
    b = bp(white(n + secs(0.01), 77), 700.0, 5000.0)[secs(0.01):]
    b *= np.max(a) * float(db2lin(-56.0)) / (np.sqrt(np.mean(b * b)) + 1e-12)
    b = fade(b, 0.0008, min(0.030, 0.9 * n / SR))
    y = np.array(x)
    y[:n] += b if x.ndim == 1 else b[:, None]
    return y


def remata(sounds, e, techo=-3.0):
    """DC, trims, fades and level of a family."""
    if e.get("clava") is not None:
        sounds = clavada(sounds, e["clava"], e.get("win", 0.010))
    quiero = e["nivel"] - float(lin2db(e["gain"]))
    out = []
    for x in sounds:
        x = np.asarray(x, dtype=float)
        x = hp(x - np.mean(x, axis=0), 25.0, 2)
        if e.get("justo") or e.get("clava") is not None:
            x = _aliento(x)
        else:
            x = trim_silence_head(x)
        if not e.get("justo"):
            x = trim_silence_tail(x, -58.0)
        x = fade(x, 0.0003, 0.004)
        x = _lleva(x, quiero, techo, bool(e.get("largo")))
        out.append(fade(x - np.mean(x, axis=0), 0.0002, 0.003))        # the soft clip of a lopsided wave leaves a little DC
    return out


def _kbps(x):
    return 128 if x.ndim == 2 else aio.SFX_KBPS_BRIGHT


def exporta(key, sounds, e):
    """Encodes the takes and writes the sidecar.  The peak is checked on the decoded file."""
    nombres, duran = [], []
    solo = len(sounds) == 1
    for i, x in enumerate(sounds):
        nombre = f"{key}.mp3" if solo else f"{key}_{i + 1}.mp3"
        ruta = os.path.join(aio.OUT_DIR, nombre)
        for _ in range(4):
            aio.encode_mp3(x, ruta, bitrate=e.get("kbps") or _kbps(x))
            pk = float(lin2db(np.max(np.abs(aio.read_audio(ruta, SR, 1 if x.ndim == 1 else 2)))))
            if pk <= -2.15:
                break
            x = x * float(db2lin(-2.3 - pk))
        nombres.append(nombre)
        duran.append(round(len(x) / SR, 4))
    entry = {"file": nombres[0], "duration": duran[0], "gain": e["gain"]}
    if not solo:
        entry["variants"], entry["durations"] = nombres, duran
    if e.get("clava") is not None:
        entry["pico"] = e["clava"]
    elif e.get("pico") is not None:
        entry["pico"] = e["pico"]
    elif e.get("picos"):
        entry["picos"] = list(e["picos"])
    registry.write_meta("sfx", key, entry)
    return entry


def construye(claves=None, salida=None):
    aio.OUT_DIR = salida
    registry.META_DIR = os.path.join(salida, "meta")
    os.makedirs(registry.META_DIR, exist_ok=True)
    usos = {}
    for key, e in FAMILIAS.items():
        if claves and key not in claves:
            continue
        _USADAS.clear()
        sounds = [e["fn"](i) for i in range(e["tomas"])]
        if e.get("bucle"):
            x = sounds[0]
            x = _lleva(x - np.mean(x), e["nivel"] - float(lin2db(e["gain"])), -3.5, True)
            registry.export_loop(key, x, gain=e["gain"], bitrate=160, category="sfx", stereo_out=False, keep_wav=False)
            sounds = [x]
        else:
            sounds = remata(sounds, e)
            exporta(key, sounds, e)
        usos[key] = sorted(_USADAS)
        niv = [sonoridad(x) + float(lin2db(e["gain"])) for x in sounds]
        print(f"  {key:20s} x{len(sounds)}  {min(len(x) for x in sounds) / SR:5.2f}-{max(len(x) for x in sounds) / SR:4.2f} s  "
              f"level {min(niv):6.1f}..{max(niv):5.1f} dB (wanted {e['nivel']:5.1f})  peak {max(float(lin2db(peak(x))) for x in sounds):5.1f}", flush=True)
    for key, fn in AMBIENTES.items():
        if claves and key not in claves:
            continue
        _USADAS.clear()
        x, marcas = fn()
        registry.export_loop(key, x, gain=0.8, category="ambience", stereo_out=True, keep_wav=False,
                             extra={"peakDb": -12.0, "events": [{"t": round(t + registry.GUARD, 2), "what": n} for t, n in marcas]})
        usos[key] = sorted(_USADAS)
        print(f"  {key:20s} {len(x) / SR:5.2f} s loop  {_lufs(x):6.1f} LUFS  peak {float(lin2db(peak(x))):5.1f}", flush=True)
    return usos


# ---------------------------------------------------------------------------
# into the game
# ---------------------------------------------------------------------------
JUEGO, METAS = aio.OUT_DIR, registry.META_DIR            # taken before construye() points the exporters at the staging folder


def _archivos(entry):
    v = entry.get("variants")
    return list(v) if isinstance(v, list) and v else [entry["file"]]


def _copia(origen, destino):
    """Through a temporary name: whoever reads the folder at that moment never finds half a file."""
    tmp = f"{destino}.{os.getpid()}.tmp"
    shutil.copyfile(origen, tmp)
    os.replace(tmp, destino)


def _mete(d, key, entry):
    """d with d[key] = entry: in its place if it was there, else where the sorted order puts it. Nothing else moves."""
    if key in d:
        return {k: (entry if k == key else v) for k, v in d.items()}
    out, puesto = {}, False
    for k, v in d.items():
        if not puesto and k > key:
            out[key], puesto = entry, True
        out[k] = v
    if not puesto:
        out[key] = entry
    return out


def instala(salida, audio, metas):
    """Puts the staged families in the game's folder.  Only the families of this script are touched: the
    manifest is read at that moment and everything else in it stays as it was."""
    lote = {}
    for f in sorted(os.listdir(os.path.join(salida, "meta"))):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(salida, "meta", f), encoding="utf-8") as h:
            m = json.load(h)
        if m["key"] not in FAMILIAS and m["key"] not in AMBIENTES:
            continue
        faltan = [n for n in _archivos(m["entry"]) if not os.path.exists(os.path.join(salida, n))]
        if faltan:
            raise SystemExit(f"{m['key']}: {faltan} not in {salida}: build it again")
        lote[m["category"], m["key"]] = m["entry"]
    if not lote:
        raise SystemExit(f"nothing to install in {salida}")
    nuevos = sorted({n for e in lote.values() for n in _archivos(e)})
    for n in nuevos:
        _copia(os.path.join(salida, n), os.path.join(audio, n))
    os.makedirs(metas, exist_ok=True)
    registry.META_DIR = metas
    for (cat, key), entry in lote.items():
        registry.write_meta(cat, key, entry)
    ruta = os.path.join(audio, "manifest.json")
    with open(ruta, encoding="utf-8") as h:
        texto = h.read()
    man = json.loads(texto)
    if json.dumps(man, indent=2, ensure_ascii=False) + "\n" != texto:
        print("  note: the manifest was not in the usual format; its other entries keep their values, not their spacing")
    viejos = {n for (cat, key) in lote for n in (_archivos(man[cat][key]) if key in man.get(cat, {}) else [])}
    for (cat, key), entry in lote.items():
        man[cat] = _mete(man.get(cat, {}), key, entry)
    aio.save_json(ruta, man)
    en_uso = {n for cat in ("music", "sfx", "voices", "ambience") for e in man.get(cat, {}).values() for n in _archivos(e)}
    sobran = sorted(n for n in viejos - en_uso if os.path.exists(os.path.join(audio, n)))
    for n in sobran:
        os.remove(os.path.join(audio, n))
    pone_creditos(os.path.join(audio, "CREDITS.md"))
    peso = sum(os.path.getsize(os.path.join(audio, n)) for n in nuevos)
    print(f"installed {len(lote)} families, {len(nuevos)} files, {peso / 1e6:.2f} MB in {audio}"
          + (f"; removed {len(sobran)} old takes: {', '.join(sobran)}" if sobran else ""))


def creditos():
    """The two chapters of CREDITS.md that depend on this script (build_all.py uses them too)."""
    with open(os.path.join(FUENTES, "fuentes.json"), encoding="utf-8") as h:
        fuentes = json.load(h)
    limpio = lambda t: re.sub(r"\s+", " ", str(t)).replace("|", "/").strip()
    filas = "\n".join(f"| {limpio(f['titulo'])} | {limpio(f['autor'])} | {f['url']} | {', '.join(f.get('usada_en', []))} |" for f in fuentes)
    uno = """## Music, sound effects and ambience

Every backing track (`tema_menu`, `duelo_a`, `duelo_b`, `tension`, `radio_changa`, the `sting_*` stingers) is an
original work made for this game, synthesized by the Python scripts in `tools/audio/` (oscillators, filters,
physical and modal models, an offline sequencer and mixer). No samples, loops or MIDI files were used in them,
and no melody, riff, lyric or signature element of an existing song is quoted. The genres referenced
(reggaeton and its dembow rhythm, salsa and bomba percussion patterns, bachata-style guitar arpeggios,
Caracas "changa tuki") are stylistic conventions; the patterns, hooks and arrangements were written here.

The sound effects and the ambience loops were also made here. Some are synthesized in the same way; the others
are mixed by `tools/audio/sfx_reales.py` from short recordings that their authors gave to the public domain
(CC0 1.0, listed in the next chapter) and layers of that synthesis. The laughs, the ice, the cans and the toasts
of the Parroquia come from `tools/audio/parranda.py`, made in the same way, and the music of its cars (`carro_*.mp3`)
is a few bars of the songs of this game heard from outside the boot.

"""
    dos = f"""## Recorded sounds (CC0 1.0, public domain)

{len(fuentes)} recordings were cut, filtered and mixed into the effects. CC0 asks for no credit; this is the list
anyway, with thanks. The licence of each one is the one stated in the per-clip licence field of FSD50K, the
dataset that the Freesound team publishes with sounds of freesound.org (https://doi.org/10.5281/zenodo.4060432),
or in the licence field of the item page at archive.org. The clips that are used, with these same data, are in
`tools/audio/fuentes_cc0/`.

| sound | author | page | used in |
|---|---|---|---|
{filas}

"""
    return uno, dos


def pone_creditos(ruta):
    """Rewrites those two chapters in the CREDITS.md that is there and leaves the rest of it alone."""
    if not os.path.exists(ruta):
        return
    with open(ruta, encoding="utf-8") as h:
        partes = re.split(r"(?m)^(?=## )", h.read())
    uno, dos = creditos()
    partes = [p for p in partes if not p.startswith("## Recorded sounds")]
    i = next((k for k, p in enumerate(partes) if p.startswith("## Music, sound effects")), None)
    if i is None:
        partes[1:1] = [uno, dos]
    else:
        partes[i: i + 1] = [uno, dos]
    tmp = f"{ruta}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as h:
        h.write("".join(partes))
    os.replace(tmp, ruta)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("familias", nargs="*", help="only these families")
    p.add_argument("--salida", default=os.path.join(HERE, "work", "sfx_reales"), help="staging folder")
    p.add_argument("--instala", action="store_true", help="put the result in the game")
    p.add_argument("--sin-construir", action="store_true", help="install what the staging folder already holds")
    p.add_argument("--audio", default=JUEGO, help="where --instala writes the files and the manifest")
    p.add_argument("--meta", default=METAS, help="where --instala writes the sidecars")
    a = p.parse_args(argv)
    malas = [f for f in a.familias if f not in FAMILIAS and f not in AMBIENTES]
    if malas:
        p.error(f"unknown families: {', '.join(malas)}")
    if not a.sin_construir:
        usos = construye(set(a.familias) or None, a.salida)
        aio.save_json(os.path.join(a.salida, "usos.json"), usos)
    if a.instala:
        instala(a.salida, a.audio, a.meta)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
