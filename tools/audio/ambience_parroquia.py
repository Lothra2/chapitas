"""amb_parroquia_noche - 48 s seamless stereo loop: Friday night in the street behind the parish, and premio_maleta, the cap that lands in
somebody's open boot.

"Parabamos los carros y todos ponian su musica": three stereos at three places of the street, each with its own songs (ours, the ones of the
jukebox) through the lid of its boot, and each one changes the record when it feels like it.  Under them the motorway on its viaduct, with
the joints of the deck that go tu-tum under every wheel, crickets, little frogs in the grass of the wedge, bottles in the ice.
Recorded (CC0, see fuentes_cc0/fuentes.json): the people, the street, the bottles, the horn, the dog, the cap, the lid of a car.

Run:  python3 ambience_parroquia.py [folder]      with a folder the files stay there to be listened to and measured
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ambience as A
import ambience_ucv as U
import sfx_reales as R
from ambience import N, T, tt, _norm, lfo
from lib import aio, analysis, registry
from lib.dsp import (SR, TWO_PI, rng, secs, white, bp, hp, lp, reson, hann_env, env_points, periodic_noise, pan, mix_into, db2lin, strike,
                     reverb, fade, compress, saturate, peq)

CANCIONES = os.path.join(aio.OUT_DIR, "cancion_%s.mp3")


# ---------------------------------------------------------------------------
# the stereos
# ---------------------------------------------------------------------------
def maleta(x, caja=62.0, corte=2100.0, chilla=0.0):
    """What a song sounds like from outside, coming out of an open boot: the box rings at its own note, the lid eats the highs."""
    y = hp(x, 48.0, 2)
    y = peq(y, caja, 6.5, 1.6)
    y = peq(y, 420.0, -4.0, 0.9)
    y = lp(y, corte, 2)
    y = saturate(_norm(y), 5.0 + chilla, "tanh")
    lata = bp(np.abs(lp(y, 120.0, 2)) * white(len(y), 77), 900.0, 2400.0)                    # the number plate that rattles with the bass
    return _norm(y) + 0.05 * _norm(lata) * (np.abs(lp(y, 90.0, 2)) / (np.max(np.abs(lp(y, 90.0, 2))) + 1e-9)) ** 1.5


def carro(pistas, t0, p, db, caja, corte, sala, seed, chilla=0.0):
    """One stereo during the whole loop: excerpts one after the other from the second t0, closing on itself, with the silence of who is
    changing the record in between.  pistas = (song, second, share of the loop)."""
    out = np.zeros((N, 2))
    t = t0
    total = sum(q[2] for q in pistas)
    for k, (cancion, a, parte) in enumerate(pistas):
        largo = T * parte / total
        x = aio.read_audio(CANCIONES % cancion, SR, 1)[secs(a): secs(a + largo - 0.55 - 0.35 * (k % 2))]
        y = maleta(x, caja, corte, chilla)
        n = len(y)
        perilla = env_points(n, [(0, 0.0), (0.05, 0.35), (0.6, 0.45), (1.6, 1.0), (n / SR - 0.35, 1.0), (n / SR - 0.05, 0.7), (n / SR, 0.0)])                      # low first, then somebody finds the knob
        y = R._cama(y, db) * perilla
        e = 0.62 * y
        r = reverb(np.concatenate([y, np.zeros(secs(0.8))]), t60=1.1, predelay=0.02, damp_hz=1800.0, seed=seed, size="hall", hp_hz=70.0)[: n + secs(0.7)] * sala
        i = (secs(t) + np.arange(n)) % N
        w = pan(e, p)
        out[i] += w
        j = (secs(t) + np.arange(len(r))) % N
        out[j] += r
        t += largo
    return out


# ---------------------------------------------------------------------------
# bed
# ---------------------------------------------------------------------------
def autopista():
    """The motorway behind the columns, to the right, never quiet on a Friday."""
    grave = lambda f: (f > 32.0) / (1.0 + (f / 170.0) ** 2) ** 0.8 / (1.0 + (f / 1400.0) ** 4)
    caucho = lambda f: (f / 620.0) ** 2 / (1.0 + (f / 620.0) ** 2) / (1.0 + (f / 1900.0) ** 4)
    out = np.zeros((N, 2))
    c = periodic_noise(N, 1041, grave)
    for ch, (sd, g) in enumerate(((1042, 0.75), (1043, 1.15))):
        out[:, ch] += db2lin(-36.0) * g * (0.7 * c + 0.7 * periodic_noise(N, sd, grave)) * (1.0 + 0.18 * lfo(3, 0.9 + 0.5 * ch) + 0.1 * lfo(8, 2.0))
        pasa = np.clip(0.5 + 0.4 * lfo(7, 0.4 + 0.7 * ch) + 0.3 * lfo(12, 3.0 - 0.6 * ch) + 0.2 * lfo(19, 1.1), 0.06, 1.6)
        out[:, ch] += db2lin(-44.0) * g * periodic_noise(N, 1050 + sd, caucho) * pasa
    return out


def ranitas():
    """Little tree frogs: a clean peep that goes up, one answers the other from the grass at the end of the wall."""
    out = np.zeros((N, 2))
    for f, periodo, notas, p, db, corre, ciclos in ((2380.0, 67200, ((0.0, 1.0, 1.0), (0.125, 1.28, 0.8)), -0.82, -40.5, 0.0, 2), (2720.0, 57600, ((0.0, 1.0, 1.0), (0.115, 1.25, 0.7)), 0.86, -43.0, 0.33, 3), (3050.0, 100800, ((0.0, 1.0, 1.0),), -0.35, -46.0, 0.71, 1)):
        ciclo = np.zeros(periodo)
        for t, k, g in notas:
            n = secs(0.085)
            u = np.arange(n) / SR
            y = np.sin(TWO_PI * np.cumsum(f * k * (1.0 + 0.045 * np.minimum(1.0, u / 0.05))) / SR) * np.minimum(1.0, u / 0.006) * np.exp(-u / 0.028)
            mix_into(ciclo, y, secs(t + 0.02), g)
        m = N // periodo
        y = np.zeros(N)
        y[: m * periodo] = np.tile(ciclo, m)
        y = np.roll(y, secs(corre)) * np.clip(0.45 + 0.75 * lfo(ciclos, 2.1 * f), 0.0, 1.0)
        out += pan(y, p) * db2lin(db)
        out += 0.35 * db2lin(db) * reverb(np.concatenate([y[-secs(2.0):], y]), t60=1.0, predelay=0.03, damp_hz=5200.0, seed=int(f), size="hall", hp_hz=900.0)[secs(2.0): secs(2.0) + N]
    return out


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def junta(seed, cuantos=2):
    """A car crosses a joint of the deck: front wheels, back wheels, the whole girder answers."""
    r = rng(seed)
    out = np.zeros(secs(1.1 * cuantos + 0.9))
    t = 0.05
    for _ in range(cuantos):
        g = r.uniform(0.7, 1.0)
        paso = r.uniform(0.125, 0.165)
        for q in (0.0, paso):
            n = secs(0.55)
            y = strike(np.array([58.0, 91.0, 143.0, 212.0]) * r.uniform(0.97, 1.03), np.array([0.13, 0.10, 0.07, 0.04]), np.array([1.0, 0.8, 0.5, 0.3]), n, tc=0.004, seed=seed + int(1000 * t), taper=0.02)
            y += 0.25 * bp(white(n, seed + int(1000 * t) + 1), 260.0, 900.0) * np.exp(-np.arange(n) / SR / 0.03)
            mix_into(out, y, secs(t + q), g)
        t += r.uniform(0.75, 1.1)
    return _norm(out)


def hielo(seed, dur=1.9):
    """A hand looking for the last one in the cooler: ice, water and glass."""
    r = rng(seed)
    out = np.zeros(secs(dur + 0.6))
    cubo = [_norm(strike(r.uniform(1500.0, 5200.0, 5), r.uniform(0.004, 0.012, 5), np.exp(r.normal(0, 0.4, 5)), secs(0.07), tc=0.00016, seed=seed + k, taper=0.01)) for k in range(12)]
    t = 0.0
    while t < dur:
        u = t / dur
        mano = 0.35 + 0.65 * abs(np.sin(TWO_PI * 1.35 * t + 0.4))
        mix_into(out, cubo[r.integers(0, 12)], secs(t), mano * r.uniform(0.25, 1.0) * np.sin(np.pi * min(1.0, 0.08 + 0.92 * u)) ** 0.4)
        t += r.exponential(0.017)
    agua = bp(white(len(out), seed + 50), 380.0, 1500.0) * np.clip(lp(np.abs(white(len(out), seed + 51)), 9.0, 2) * 2.2 - 0.9, 0, 1) * env_points(len(out), [(0, 0), (0.2, 1), (dur, 0.7), (dur + 0.6, 0)])
    out = _norm(out) + 0.5 * _norm(agua)
    for k, (nom, q) in enumerate((("vid2", 0.35), ("vid5", 0.95), ("vid3", 1.55))):
        mix_into(out, _norm(hp(R.tono(R.clip(nom), 0.94 + 0.05 * k), 700.0, 2)), secs(q), (0.55, 0.45, 0.8)[k])
    return _norm(out)


def destapada(seed):
    """The lid comes off, the gas goes, the cap falls on the asphalt."""
    out = np.zeros(secs(1.7))
    mix_into(out, _norm(R.clip("abre2")), 0, 0.9); mix_into(out, _norm(hp(R.clip("gas1"), 1800.0, 2)), secs(0.05), 0.35)
    c = R.toma("chapa_d", 1.0, graves=600.0)
    mix_into(out, _norm(c), secs(0.62), 0.6)
    return _norm(out)


def risas(seed, voces=4):
    """Everybody laughs at once at the end of a story, half a block away."""
    r = rng(seed)
    out = np.zeros(secs(2.6))
    for k in range(voces):
        y = U.carcajada(seed + 10 * k, r.choice([128.0, 146.0, 171.0, 214.0, 236.0]) * r.uniform(0.95, 1.05), int(r.integers(4, 8)))
        mix_into(out, y, secs(r.uniform(0.0, 0.7)), r.uniform(0.5, 1.0))
    return _norm(out)


def lejos(x, p, f, w, t60=1.3, s=21):
    return A.far(x, p, lp_hz=f, wet=w, t60=t60, seed=s)


def amb_parroquia_noche():
    b = 0.42 * A.bed() + 1.15 * A.crickets() + 0.62 * autopista() + 1.7 * ranitas()
    R._lecho(b, (("calle1", 2.0), ("pueblo", 2.0), ("calle1", 6.0), ("pueblo", 0.6)), (("pueblo", 1.4), ("calle1", 0.5), ("pueblo", 0.3), ("calle1", 4.0)), -49.0, graves=240.0, agudos=2300.0)
    # people: three groups, never near enough to be understood
    for tramos, p, db, ag in (((("patio1", 0.0), ("patio1", 6.0), ("patio1", 3.0), ("patio1", 9.0)), -0.58, -40.5, 1600.0), ((("patio1", 8.0), ("patio1", 1.5), ("patio1", 5.0), ("patio1", 10.5)), 0.60, -40.0, 1750.0),
                              ((("patio1", 4.0), ("patio1", 9.8), ("patio1", 0.6), ("patio1", 7.0)), 0.05, -44.0, 1000.0)):
        b += pan(R._cama(R._cinta(tramos, 230.0, ag), db), p)
    # everybody plays his own music
    b += carro((("tomate_otra", 41.0, 1.0), ("caldero", 52.0, 0.85)), 9.3, 0.66, -36.6, 58.0, 1700.0, 0.55, 301)                       # the pick-up of the big wall, down the street to the right
    b += carro((("la_lenadora", 38.0, 0.9), ("changa_de_la_cuadra", 30.0, 1.1)), 27.4, -0.72, -38.2, 71.0, 2200.0, 0.50, 302, 2.0)       # the yellow one, to the left
    b += carro((("regueton_con_flamenco", 33.0, 1.0), ("el_ultimo_metrobus", 45.0, 0.7)), 40.2, -0.18, -43.5, 66.0, 900.0, 0.95, 303)      # one behind home, through its closed lid
    ev = [
        (lejos(R._rato("patio2", 0.0, 4.9, 0.5, 1.0, 260.0), -0.55, 1700.0, 0.7), 3.2, -20.0, "a story by the hot dog cart"),
        (lejos(hielo(41), 0.42, 5200.0, 0.25, 0.7), 6.4, -21.0, "bottles in the ice"),
        (lejos(destapada(42), 0.40, 6200.0, 0.22, 0.7), 9.2, -21.0, "a cap comes off"),
        (lejos(risas(43), -0.50, 2100.0, 0.7), 8.1, -23.0, "laughter"),
        (lejos(junta(44, 2), 0.72, 700.0, 0.8, 1.9, 22), 12.6, -20.0, "joint of the viaduct"),
        (lejos(R._rato("bocina2", 0.0, 0.42, 0.01, 0.06, 200.0, 1.0), 0.75, 1900.0, 0.9, 1.9, 23), 15.8, -26.0, "horn on the viaduct"),
        (lejos(R._rato("bocina2", 0.0, 0.7, 0.01, 0.10, 200.0, 1.0), 0.75, 1900.0, 0.9, 1.9, 23), 16.35, -26.0, None),
        (R._pasa(lp(_moto(), 1700.0, 2), 0.95, 0.15), 18.4, -23.0, "motorcycle on the viaduct"),
        (lejos(R._rato("perro1", 0.0, 3.3, 0.01, 0.2, 180.0, 0.98), -0.80, 1500.0, 1.0, 1.8, 24), 21.8, -27.0, "dog"),
        (lejos(risas(47, 5), 0.52, 2300.0, 0.6), 25.2, -21.5, "laughter"),
        (lejos(R._rato("bravo5", 0.0, 2.0, 0.02, 0.6, 250.0, 0.97), 0.55, 2000.0, 0.8, 1.4, 25), 25.9, -27.0, None),
        (lejos(junta(45, 3), 0.80, 620.0, 0.9, 1.9, 22), 28.7, -21.0, "joint of the viaduct"),
        (lejos(hielo(46, 1.3), -0.62, 4300.0, 0.35, 0.8), 32.2, -23.5, "bottles in the ice"),
        (lejos(destapada(48), -0.60, 5200.0, 0.3, 0.8), 34.4, -24.0, None),
        (lejos(R._rato("patio2", 0.6, 5.0, 0.5, 1.0, 260.0, 0.94), 0.48, 1800.0, 0.7), 33.4, -20.5, "a story by the blue car"),
        (lejos(_norm(hp(R.tono(R.clip("maleta"), 0.92), 60.0, 2)), -0.35, 1500.0, 0.7, 1.2, 26), 38.6, -23.0, "somebody closes a boot"),
        (lejos(junta(49, 2), 0.70, 700.0, 0.8, 1.9, 22), 40.6, -21.0, "joint of the viaduct"),
        (lejos(risas(50, 3), -0.45, 1900.0, 0.8), 42.0, -24.5, "laughter"),
        (lejos(R._rato("bocina1", 0.0, 1.0, 0.02, 0.15, 200.0, 0.92), -0.25, 900.0, 1.1, 2.1, 27), 36.4, -30.0, "horn far away"),
    ]
    return R._lugar(b, ev)


def _moto():
    return R._rato("moto3", 0.0, 4.8, 0.9, 1.7, 90.0, 0.96)


# ---------------------------------------------------------------------------
# the prize
# ---------------------------------------------------------------------------
def cable(n, s, densidad, duro=1.0):
    """The crackle of a loose plug: random clicks that ring in a small speaker, with the hum that enters by the open wire."""
    r = rng(s)
    y = np.zeros(n)
    t = 0.0
    while t < n / SR:
        i = secs(t)
        if i < n:
            m = min(n - i, secs(r.uniform(0.0008, 0.006)))
            y[i: i + m] += r.uniform(0.3, 1.0) * r.choice([-1.0, 1.0]) * np.linspace(1.0, 0.0, m) ** r.uniform(0.3, 2.0)
        t += r.exponential(1.0 / densidad)
    raspa = white(n, s + 1) * (lp(np.abs(white(n, s + 2)), 26.0, 2) > 0.80 * np.mean(np.abs(white(n, s + 2))) + 0.02 * r.uniform(-1, 1))
    y = y + 0.35 * raspa * duro
    u = np.arange(n) / SR
    zumba = np.sign(np.sin(TWO_PI * 60.0 * u)) * 0.5 + np.sin(TWO_PI * 180.0 * u) * 0.4 + np.sin(TWO_PI * 420.0 * u) * 0.2
    y = y + 0.16 * zumba * (lp(np.abs(white(n, s + 3)), 14.0, 2) > 0.78 * np.mean(np.abs(white(n, s + 3))))
    y = peq(lp(hp(y, 150.0, 2), 4200.0, 2), 1500.0, 5.0, 1.0)
    return _norm(saturate(_norm(y), 6.0, "tanh"))


def premio_maleta(i):
    """The cap into the boot: it hits the wooden box, the cone barks, the plug comes loose (the game cuts that radio for 1.5 s), somebody
    kicks it and the music comes back with a pop; the owner's friends laugh."""
    s = registry.seed_of("premio_maleta", i)
    dur = 3.3
    n = secs(dur)
    y = R.st(n)
    # 1. the cap on the box, and what is left of its jump inside the boot
    R.pon(y, _norm(R.toma("chapa_f", 0.94, graves=500.0)), 0.0, 0.62, 0.05)
    R.pon(y, _norm(R.toma("tabla2", 0.80, graves=90.0)), 0.0, 0.70, 0.0)
    for k, (t, g) in enumerate(((0.155, 0.40), (0.262, 0.28), (0.335, 0.20), (0.392, 0.13))):
        R.pon(y, _norm(R.toma(("chapa_c", "chapa_h", "chapamesa2", "chapamesa5")[k], 0.98 + 0.03 * k, graves=600.0, dura=0.16, cae=(0.02, 0.05))), t, g, (0.12, -0.10, 0.2, 0.05)[k])
    m = secs(0.75)
    u = np.arange(m) / SR
    caja = np.sin(TWO_PI * np.cumsum(66.0 * (1.0 + 0.9 * np.exp(-u / 0.012))) / SR) * np.exp(-u / 0.13) + 0.55 * np.sin(TWO_PI * 143.0 * u) * np.exp(-u / 0.075) + 0.35 * np.sin(TWO_PI * 231.0 * u + 0.5) * np.exp(-u / 0.05)
    R.pon(y, _norm(caja), 0.002, 0.95, 0.0)
    R.pon(y, _norm(hp(R.tono(R.clip("maleta"), 1.12), 90.0, 2)), 0.012, 0.42, -0.05)                      # the lid shakes
    # 2. the cone barks once and the plug goes
    lad = secs(0.17)
    q = np.arange(lad) / SR
    ladra = saturate(np.sin(TWO_PI * np.cumsum(118.0 * np.exp(-q / 0.35)) / SR) * np.minimum(1, q / 0.004) * np.exp(-q / 0.07), 15.0, "tanh")
    R.pon(y, _norm(lp(ladra, 1700.0, 2)), 0.030, 0.38, 0.0)
    c1 = cable(secs(0.62), s + 5, 95.0) * env_points(secs(0.62), [(0, 1.0), (0.10, 0.9), (0.30, 0.42), (0.45, 0.5), (0.62, 0.0)])
    R.pon(y, c1, 0.055, 0.34, 0.08)
    c2 = cable(secs(0.40), s + 9, 60.0, 0.6) * env_points(secs(0.40), [(0, 0.0), (0.03, 0.8), (0.12, 0.3), (0.40, 0.0)])
    R.pon(y, c2, 0.83, 0.20, -0.06)
    # 3. the kick, two false contacts and the pop of the music that returns
    R.pon(y, _norm(lp(R.tono(R.clip("puerta3"), 0.72), 1500.0, 2)), 1.10, 0.34, -0.1)
    c3 = cable(secs(0.30), s + 13, 120.0) * env_points(secs(0.30), [(0, 0.9), (0.06, 1.0), (0.12, 0.25), (0.22, 0.9), (0.30, 0.0)])
    R.pon(y, c3, 1.235, 0.30, 0.05)
    p = secs(0.11)
    pop = np.sin(TWO_PI * np.cumsum(np.linspace(150.0, 52.0, p)) / SR) * np.exp(-np.arange(p) / SR / 0.028)
    R.pon(y, _norm(pop), 1.495, 0.42, 0.0)
    # 4. the friends of the owner
    for k, (nom, r_, a, t, pn, g) in enumerate((("bravo5", 0.96, 0.14, 0.42, 0.45, 0.17), ("bravo3", 0.98, 0.10, 0.50, -0.40, 0.15), ("bravo1", 0.90, 0.20, 0.62, 0.15, 0.13))):
        R.pon(y, R._voz(nom, r_, a, min(2.0, dur - t - 0.1), 0.05, 0.9), t, g, pn)
    ja = lp(risas(s % 997, 4), 3000.0, 2)
    R.pon(y, ja[: n - secs(1.62)], 1.6, 0.15, 0.25)
    y = R._calle(y, s, 0.12, 0.7, dur=dur)
    return fade(compress(y, -16.0, 1.8, 0.004, 0.14), 0.0, 0.5)


PREMIO = dict(fn=premio_maleta, tomas=1, gain=0.95, nivel=-11.8, largo=True, kbps=160)


def main():
    salida = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "wav", "parroquia_out")
    juego = len(sys.argv) < 2
    os.makedirs(os.path.join(salida, "meta"), exist_ok=True)
    destino, metas = aio.OUT_DIR, registry.META_DIR
    aio.OUT_DIR = salida; registry.META_DIR = os.path.join(salida, "meta")
    R._USADAS.clear()
    x, marcas = amb_parroquia_noche()
    registry.export_loop("amb_parroquia_noche", x, gain=0.8, category="ambience", stereo_out=True, keep_wav=False,
                         extra={"peakDb": -12.0, "events": [{"t": round(t + registry.GUARD, 2), "what": q} for t, q in marcas]})
    print("amb_parroquia_noche %.2f s  %.1f LUFS" % (len(x) / SR, R._lufs(x)), "\n  recordings:", " ".join(sorted(R._USADAS)))
    R._USADAS.clear()
    y = R.remata([premio_maleta(0)], PREMIO)
    R.exporta("premio_maleta", y, PREMIO)
    print("premio_maleta %.2f s  level %.1f dB (wanted %.1f)" % (len(y[0]) / SR, R.sonoridad(y[0]) + 20 * np.log10(PREMIO["gain"]), PREMIO["nivel"]), "\n  recordings:", " ".join(sorted(R._USADAS)))
    analysis.plot_music(x, os.path.join(salida, "amb.png"), "amb_parroquia_noche"); analysis.plot_music(y[0], os.path.join(salida, "premio.png"), "premio_maleta")
    aio.write_wav(os.path.join(salida, "premio.wav"), y[0]); aio.write_wav(os.path.join(salida, "amb.wav"), x)
    if juego:
        for f in ("amb_parroquia_noche.mp3", "premio_maleta.mp3"):
            R._copia(os.path.join(salida, f), os.path.join(destino, f))
        for f in os.listdir(os.path.join(salida, "meta")):
            R._copia(os.path.join(salida, "meta", f), os.path.join(metas, f))
        aio.OUT_DIR, registry.META_DIR = destino, metas
        registry.build_manifest()


if __name__ == "__main__":
    main()
