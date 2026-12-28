"""amb_honor_noche - 48 s seamless stereo loop: the futsal court of the university at half past six in December, and premio_arco,
the cap in the net with the shout of everybody.

Synthesized: the hum of the valley, the wind, the crickets, the ballast of the floodlights, the chachalacas that argue before going to
sleep, the whistle and the ball of the game on the next court, the drum and the horn of the fans in the baseball stadium.
Recorded (CC0, the same sources as the other sounds, see fuentes_cc0/fuentes.json): the crowd of the stadium, the street, the parakeets,
the voices of the shout.  Nobody says a word in premio_arco: the game has its own voices for that.

Run:  python3 ambience_honor.py [folder]      with a folder the files stay there to be listened to and measured
"""
from __future__ import annotations

import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ambience as A
import ambience_ucv as U
import sfx_reales as R
from ambience import N, T, tt, _norm, far, lfo
from lib import aio, analysis, registry
from lib.dsp import (SR, TWO_PI, rng, secs, white, bp, hp, lp, reson, hann_env, saw, sine, env_points, periodic_noise, pan, mix_into,
                     db2lin, strike, reverb, fade, compress)


# ---------------------------------------------------------------------------
# bed
# ---------------------------------------------------------------------------
def balasto():
    """The transformers of the floodlights: twice the mains frequency and its harmonics, hardly there."""
    y = np.zeros(N)
    for k, a in ((1, 0.5), (2, 1.0), (3, 0.35), (4, 0.55), (6, 0.25), (8, 0.18)):
        y += a * np.sin(TWO_PI * 120 * k * tt + 0.7 * k)
    y += 0.25 * periodic_noise(N, 611, lambda f: np.exp(-0.5 * ((f - 480.0) / 26.0) ** 2) + 0.6 * np.exp(-0.5 * ((f - 960.0) / 40.0) ** 2))
    return _norm(y) * (0.85 + 0.15 * lfo(3, 0.6))


def grillos_cerca():
    """Two crickets in the grass behind the fence, one at each side, that do not agree on the tempo."""
    out = np.zeros((N, 2))
    for f, periodo, pulsos, paso, p, db, sd, ciclos in ((4180.0, 33600, 4, 0.024, 0.75, -36.0, 1, 2), (4560.0, 26880, 3, 0.027, -0.72, -37.5, 2, 3)):
        n = N // periodo
        chirp = np.zeros(periodo)
        pl = secs(0.013)
        for k in range(pulsos):
            mix_into(chirp, np.sin(TWO_PI * f * np.arange(pl) / SR) * np.hanning(pl), secs(0.02 + k * paso), 0.65 + 0.35 * k / (pulsos - 1))
        y = np.zeros(N); y[: n * periodo] = np.tile(chirp, n)
        out += pan(y * np.clip(0.55 + 0.6 * lfo(ciclos, 1.7 * sd), 0.0, 1.0), p) * db2lin(db)
    return out


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def guacharacas(seed, vueltas=7):
    """Chachalacas: a hoarse call of four syllables with the beat of a train, the pair takes turns."""
    r = rng(seed)
    out = np.zeros((secs(vueltas * 0.74 + 1.0), 2))
    for ave, (f0, p, g, corre) in enumerate(((470.0, -0.12, 1.0, 0.0), (355.0, 0.16, 0.8, 0.37))):
        t = corre
        for v in range(vueltas):
            for j, (d, m) in enumerate(((0.115, 0.92), (0.10, 1.10), (0.085, 1.02), (0.15, 0.86))):
                n = secs(d * r.uniform(0.92, 1.08))
                f = f0 * m * r.uniform(0.97, 1.03) * np.linspace(1.10, 0.90, n)
                ronca = 0.5 + 0.5 * np.sin(TWO_PI * r.uniform(78.0, 104.0) * np.arange(n) / SR)
                src = saw(f) * (0.35 + 0.65 * ronca) + 0.55 * white(n, seed + 100 * ave + 10 * v + j) * ronca
                y = 1.0 * reson(src, 980.0, 4.5) + 0.85 * reson(src, 1750.0, 5.5) + 0.35 * reson(src, 2900.0, 6.0)
                mix_into(out, pan(_norm(y) * hann_env(n, 0.22) ** 0.6, p), secs(t), g * r.uniform(0.75, 1.0) * np.interp(v, [0, 1, vueltas - 2, vueltas - 1], [0.55, 1, 1, 0.6]))
                t += d * 1.12
            t += 0.74 - 4 * 0.1125 * 1.12
    return _norm(out)


def silbato(seed, toques=((0.0, 0.16), (0.26, 0.52))):
    """Referee's whistle with its little ball inside."""
    out = np.zeros(secs(toques[-1][0] + toques[-1][1] + 0.2))
    r = rng(seed)
    for t, d in toques:
        n = secs(d)
        bola = 0.5 + 0.5 * np.sin(TWO_PI * np.cumsum(41.0 + 5.0 * lp(white(n, seed + 3), 12.0, 2) / 0.02) / SR)
        f = 2790.0 * (1.0 + 0.012 * bola)
        y = (sine(f) + 0.45 * sine(f * 1.094) + 0.16 * sine(2.0 * f)) * (0.45 + 0.55 * bola) + 0.16 * bp(white(n, seed + 9), 2200.0, 5200.0)
        mix_into(out, y * env_points(n, [(0, 0), (0.012, 1), (d - 0.03, 0.9), (d, 0)]), secs(t), r.uniform(0.9, 1.0))
    return _norm(out)


def pelota(seed, botes):
    """A heavy ball on a concrete floor, times and strengths given."""
    r = rng(seed)
    out = np.zeros(secs(botes[-1][0] + 0.4))
    for t, g in botes:
        n = secs(0.22)
        x = np.arange(n) / SR
        y = np.sin(TWO_PI * np.cumsum(96.0 * (1.0 + 0.7 * np.exp(-x / 0.010))) / SR) * np.exp(-x / 0.045)
        y += 0.42 * np.sin(TWO_PI * 238.0 * r.uniform(0.98, 1.02) * x) * np.exp(-x / 0.055)
        y += 0.65 * bp(white(n, seed + int(1000 * t)), 420.0, 1900.0) * np.exp(-x / 0.009)
        mix_into(out, y, secs(t), g)
    return _norm(out)


def trompetas(seed):
    """The band of the stadium, from far: a call of its own on three brass horns, and the drum answers."""
    paso = 0.168
    nota = ((0, 1.6, 62), (2, 0.8, 62), (3, 0.8, 65), (4, 1.6, 67), (6, 0.8, 65), (7, 2.6, 69), (11, 0.8, 67), (12, 3.4, 62))
    out = np.zeros(secs(17 * paso + 0.8))
    r = rng(seed)
    for voz, (iv, g) in enumerate(((0, 1.0), (-5, 0.7), (7, 0.35))):
        for st, d, m in nota:
            n = secs(d * paso)
            vib = 1.0 + 0.006 * np.sin(TWO_PI * 5.6 * np.arange(n) / SR + voz)
            f = 440.0 * 2.0 ** ((m + iv - 69) / 12.0) * vib * r.uniform(0.996, 1.004)
            y = lp(saw(f), 1500.0, 2) * env_points(n, [(0, 0), (0.025, 1), (0.6 * d * paso, 0.8), (d * paso, 0)])
            mix_into(out, y, secs(st * paso + r.uniform(0, 0.02)), g)
    return _norm(out)


def tribuna(seed, dur, sube, baja, voces=9, r0=0.74):
    """Hundreds of people half a block away: the recorded cheers, slowed down and stacked, with no single voice left."""
    r = rng(seed)
    n = secs(dur)
    out = np.zeros((n, 2))
    env = env_points(n, [(0, 0.0), (sube * 0.5, 0.35), (sube, 1.0), (max(sube + 0.1, dur - baja), 0.8), (dur - 0.45 * baja, 0.25), (dur, 0.0)])
    for k in range(voces):
        nom = ("bravo1", "bravo3", "bravo4", "bravo7", "bravo5")[k % 5]
        x = R.limpia(R.clip(nom), 14.0, 8.0, 1.8)
        x = hp(x, 220.0, 2)
        v = r0 * r.uniform(0.88, 1.14)
        y = R.tono(x[secs(r.uniform(0.05, 0.4)):], v)
        y = fade(y, 0.35, 0.8)
        p = r.uniform(-0.9, 0.9)
        t = r.uniform(0.0, 0.5)
        while t < dur - 0.6:                                             # each recording comes back until the end
            m = min(len(y), n - secs(t))
            mix_into(out, pan(R._nivel(fade(y[:m], 0.35, 0.6), -18.0, 0.1), p), secs(t), r.uniform(0.6, 1.0))
            t += len(y) / SR * r.uniform(0.55, 0.8)
    s = bp(white(n, seed + 70), 260.0, 1000.0) * (1.0 + 0.3 * lp(white(n, seed + 71), 6.0, 2) / 0.02)
    out += 0.35 * pan(_norm(s), 0.0) * np.max(np.abs(out)) * 0.6
    return out * env[:, None]


def amb_honor_noche():
    b = 0.85 * A.bed() + 0.75 * A.crickets() + grillos_cerca()
    b += pan(balasto(), 0.45) * db2lin(-49.0)
    R._lecho(b, (("calle1", 2.0), ("pueblo", 2.0), ("calle1", 6.0), ("pueblo", 0.6)), (("pueblo", 1.4), ("calle1", 0.5), ("pueblo", 0.3), ("calle1", 4.0)), -47.0, graves=240.0, agudos=2600.0)
    gente = R._cama(R._cinta((("patio1", 0.0), ("patio1", 6.0), ("patio1", 3.0), ("patio1", 9.0)), 240.0, 1150.0), -46.5)                  # the stadium, always there, to the right
    otra = R._cama(R._cinta((("patio1", 7.5), ("patio1", 2.0), ("patio1", 5.0), ("patio1", 1.0)), 240.0, 900.0), -49.0)
    b += pan(gente, 0.62) + pan(otra, 0.05)
    lejos = lambda x, p, f, w, t60=1.6, s=21: far(x, p, lp_hz=f, wet=w, t60=t60, seed=s)

    def estadio(x, f=1200.0, w=1.1):
        y = lp(x, f, 2)
        return 0.5 * y + w * reverb(y, t60=2.9, predelay=0.05, damp_hz=2200.0, seed=31, size="hall", hp_hz=180.0)[: len(y)]
    lado = np.array([[0.55, 1.0]])                                                                                                           # the stadium is to the right
    bandada = _norm(hp(R.limpia(R.clip("loro3"), 12.0), 1500.0, 2)[secs(5.2): secs(9.6)])
    bandada = fade(bandada, 1.3, 1.9)
    tb = U.tambor(1961, bars=4, bpm=118.0)
    ola1, ola2 = tribuna(5, 9.0, 2.6, 4.6), tribuna(6, 7.4, 1.0, 4.8, r0=0.80)
    ev = [
        (lejos(guacharacas(3, 7), -0.62, 3300.0, 0.55, 1.5, 22), 3.0, -20.0, "chachalacas"),
        (lejos(pelota(40, ((0.0, 1.0), (0.62, 0.9), (1.16, 0.7), (1.62, 0.55), (2.0, 0.4), (2.32, 0.3))), 0.70, 2300.0, 0.6, 1.3, 23), 8.6, -23.0, "ball"),
        (lejos(silbato(50), 0.55, 4200.0, 0.7, 1.6, 24), 11.4, -25.0, "whistle"),
        (estadio(ola1) * lado, 13.2, -9.0, "crowd rises"),
        (lejos(trompetas(8), 0.75, 1500.0, 1.2, 2.6, 25), 21.4, -25.0, "horns of the stadium"),
        (lejos(tb, 0.78, 520.0, 1.0, 2.4, 26), 23.6, -25.0, "drum of the stadium"),
        (R._pasa(lp(bandada, 6500.0, 2), -0.85, 0.35), 27.0, -19.0, "parakeets going to sleep"),
        (lejos(R._rato("bocina1", 0.0, 1.1, 0.02, 0.15, 200.0, 0.92), -0.35, 1200.0, 1.0, 2.0, 27), 31.8, -30.0, "horn on the avenue"),
        (estadio(ola2, 1500.0) * lado, 34.0, -8.0, "crowd explodes"),
        (lejos(guacharacas(9, 5), -0.75, 2600.0, 0.8, 1.7, 22), 39.2, -25.0, "chachalacas"),
        (lejos(silbato(51, ((0.0, 0.34),)), 0.60, 4000.0, 0.8, 1.6, 24), 31.0, -28.0, None),
        (lejos(pelota(41, ((0.0, 1.0), (0.50, 0.9), (1.0, 0.95), (1.52, 0.8), (2.0, 0.85))), 0.70, 2000.0, 0.7, 1.3, 23), 41.6, -25.0, "ball"),
        (lejos(A.kid(37, 300.0, (0, 5, 2), 0.45, "a"), 0.62, 2100.0, 0.9, 1.7, 8), 43.6, -28.0, "shout on the other court"),
    ]
    return R._lugar(b, ev)


def premio_arco(i):
    """The cap goes into the net: nylon, the knock of the tubes, and everybody jumps."""
    s = registry.seed_of("premio_arco", i)
    dur = 4.7
    n = secs(dur)
    y = R.st(n)
    # 1. the net: the cap hits the threads, the net runs back and falls
    m = secs(0.62)
    hilo = bp(white(m, s + 1), 1100.0, 6800.0) * env_points(m, [(0, 0), (0.003, 1.0), (0.045, 0.42), (0.16, 0.30), (0.34, 0.10), (0.62, 0.0)])
    grano = np.clip(lp(white(m, s + 2), 210.0, 2) / 0.05, 0.0, 3.0)
    vuelo = bp(white(m, s + 3), 420.0, 2600.0) * env_points(m, [(0, 0), (0.05, 0.7), (0.13, 1.0), (0.30, 0.35), (0.62, 0.0)])
    R.pon(y, _norm(hilo * (0.35 + grano)), 0.0, 0.85, 0.05)
    R.pon(y, _norm(vuelo), 0.01, 0.55, -0.1)
    R.pon(y, _norm(strike(np.array([171.0, 398.0, 655.0, 1090.0, 1730.0]), np.array([0.16, 0.14, 0.11, 0.07, 0.04]), np.array([0.8, 1.0, 0.7, 0.4, 0.25]), secs(0.7), tc=0.0008, seed=s + 4)), 0.055, 0.40, 0.0)
    R.pon(y, _norm(vuelo[::-1]) * hann_env(m, 0.4), 0.36, 0.22, 0.12)
    # 2. everybody at once: the friends beside the court, then the stands behind them
    capas = (("bravo1", 0.98, 0.17, 0.16, -0.25, 0.95), ("bravo5", 0.95, 0.14, 0.20, 0.55, 0.85), ("bravo3", 1.0, 0.10, 0.18, 0.15, 0.90), ("bravo7", 0.95, 0.05, 0.22, -0.60, 0.80),
             ("bravo4", 0.92, 0.05, 0.21, 0.75, 0.70), ("bravo1", 0.84, 0.30, 0.30, 0.65, 0.60), ("bravo3", 0.86, 0.30, 0.34, -0.75, 0.60), ("bravo7", 1.06, 0.20, 0.42, 0.30, 0.45),
             ("bravo4", 0.99, 0.60, 1.35, -0.35, 0.50), ("bravo1", 0.91, 0.70, 1.55, 0.40, 0.50))
    for nom, r, a, t, p, g in capas:
        R.pon(y, R._voz(nom, r, a, dur - t - 0.05, 0.03, 1.3), t, g, p)
    gr = tribuna(s % 1000, dur - 0.3, 0.55, 2.6, voces=10, r0=0.80)
    gr = lp(gr, 3200.0, 2)
    k = 0.75 * np.max(np.abs(y)) / np.max(np.abs(gr))
    y[secs(0.3): secs(0.3) + len(gr)] += k * gr[: n - secs(0.3)]
    # 3. an air horn of two notes in the stands and the hands at the end
    h = secs(0.95)
    c = _norm(lp(saw(np.full(h, 233.1)) + 0.9 * saw(np.full(h, 277.2)) + 0.35 * saw(np.full(h, 466.2)), 1900.0, 2) * env_points(h, [(0, 0), (0.03, 1), (0.80, 0.9), (0.95, 0)]))
    R.pon(y, c, 0.95, 0.13, 0.70); R.pon(y, c[: secs(0.5)] * env_points(secs(0.5), [(0, 0), (0.02, 1), (0.42, 0.9), (0.5, 0)]), 2.05, 0.09, 0.70)
    pal = R.gente_aplauso(0)
    q = min(len(pal), n - secs(1.7))
    y[secs(1.7): secs(1.7) + q] += 0.42 * fade(pal[:q], 0.5, 0.6)
    y = R._calle(y, s, 0.14, 0.9, dur=dur)
    env = env_points(n, [(0, 1.0), (2.3, 1.0), (3.4, 0.62), (dur, 0.0)])
    return fade(compress(y * env[:, None], -18.0, 1.6, 0.012, 0.18), 0.0, 0.6)


GOL = dict(fn=premio_arco, tomas=1, gain=0.75, nivel=-13.85, largo=True, kbps=160)


def main():
    salida = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "wav", "honor_out")
    juego = len(sys.argv) < 2
    os.makedirs(os.path.join(salida, "meta"), exist_ok=True)
    destino, metas = aio.OUT_DIR, registry.META_DIR
    aio.OUT_DIR = salida; registry.META_DIR = os.path.join(salida, "meta")
    x, marcas = amb_honor_noche()
    registry.export_loop("amb_honor_noche", x, gain=0.8, category="ambience", stereo_out=True, keep_wav=False,
                         extra={"peakDb": -12.0, "events": [{"t": round(t + registry.GUARD, 2), "what": q} for t, q in marcas]})
    print("amb_honor_noche %.2f s  %.1f LUFS" % (len(x) / SR, R._lufs(x)), marcas)
    y = R.remata([premio_arco(0)], GOL)
    R.exporta("premio_arco", y, GOL)
    print("premio_arco %.2f s  level %.1f dB (wanted %.1f)" % (len(y[0]) / SR, R.sonoridad(y[0]) + 20 * np.log10(GOL["gain"]), GOL["nivel"]))
    analysis.plot_music(x, os.path.join(salida, "amb.png"), "amb_honor_noche")
    analysis.plot_music(y[0], os.path.join(salida, "gol.png"), "premio_arco")
    aio.write_wav(os.path.join(salida, "gol.wav"), y[0]); aio.write_wav(os.path.join(salida, "amb.wav"), x)
    if juego:
        for f in ("amb_honor_noche.mp3", "premio_arco.mp3"):
            R._copia(os.path.join(salida, f), os.path.join(destino, f))
        for f in os.listdir(os.path.join(salida, "meta")):
            R._copia(os.path.join(salida, "meta", f), os.path.join(metas, f))
        aio.OUT_DIR, registry.META_DIR = destino, metas
        registry.build_manifest()


if __name__ == "__main__":
    main()
