"""The Friday night of the Parroquia, taken apart.  Everything here is played by the game from the very spot where it happens (src/game/parranda.ts):

  carro_<song>    what comes out of an open boot, a loop of whole bars of one of our own songs, muffled and mono.  Each match picks which cars sound
  risa            a group laughs at the end of a story                              recorded
  hielo           a hand looking for the last one in the cooler                      recorded
  lata, lata_aplasta   a can that opens, a can that is finished                      recorded
  brindis_salud, brindis_dentro   the toast of a group: the friends of voices.py together

Recorded = CC0 clips, see fuentes_cc0/fuentes.json.

Run:  python3 parranda.py [folder]      with a folder the files stay there to be measured
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ambience_parroquia as P
import sfx_reales as R
from lib import aio, registry
from lib.dsp import SR, secs, hp, lp, fade, mix_into, periodic_process, loop_with_guards, reverb, db2lin, compress

JUEGO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "assets", "audio"))
_MAN = json.load(open(os.path.join(JUEGO, "manifest.json")))["music"]
VOZ = os.path.join(JUEGO, "voz_%s.mp3")

# ---------------------------------------------------------------------------
# the music of each car
# ---------------------------------------------------------------------------
# song: note of its box, how much the lid lets through, drive, second from which to look for the stretch
CARROS = {
    "tomate_otra": (58.0, 1900.0, 0.0, 20.0),
    "caldero": (62.0, 2100.0, 1.0, 20.0),
    "la_lenadora": (71.0, 2400.0, 2.0, 20.0),
    "regueton_con_flamenco": (66.0, 1800.0, 0.0, 20.0),
    "changa_de_la_cuadra": (55.0, 2200.0, 1.5, 15.0),
    "polinizame": (64.0, 2000.0, 0.0, 20.0),
}
NIVEL_CARRO = -24.0        # mean K-weighted level of the file; the game puts it 12 dB lower and by distance


def vuelta(cancion, desde, corto=19.0, largo=27.0):
    """The stretch of a song that closes best on itself: whole bars, and what comes after its end sounds like its beginning."""
    x = aio.read_audio(os.path.join(JUEGO, "cancion_%s.mp3" % cancion), SR, 1)
    g = np.array(_MAN[cancion]["golpes"], dtype=float)
    medio = np.sort(np.concatenate([g, 0.5 * (g[1:] + g[:-1])]))                      # every half beat
    n, paso = 2048, 512
    w = np.hanning(n)
    M = np.stack([np.abs(np.fft.rfft(x[i: i + n] * w)) for i in range(0, len(x) - n, paso)])
    f = np.fft.rfftfreq(n, 1.0 / SR)
    bandas = np.unique(np.searchsorted(f, np.geomspace(45.0, 7000.0, 25)))
    B = np.stack([np.log1p(60.0 * M[:, a:b].mean(1)) for a, b in zip(bandas[:-1], bandas[1:])], axis=1)
    tono = np.zeros((len(M), 12))
    for k in np.where((f > 110) & (f < 1800))[0]:
        tono[:, int(round(12 * np.log2(f[k] / 440.0))) % 12] += M[:, k]
    tono /= tono.sum(1, keepdims=True) + 1e-9
    F = np.concatenate([(B - B.mean(0)) / (B.std(0) + 1e-6), 1.5 * (tono - tono.mean(0)) / (tono.std(0) + 1e-6)], axis=1)
    c = np.clip((medio * SR / paso).astype(int), 0, len(F) - 1)
    H = np.stack([F[a: max(a + 1, b)].mean(0) for a, b in zip(c[:-1], c[1:])])
    fuerza = np.stack([(x[int(a * SR): int(b * SR)] ** 2).mean() for a, b in zip(medio[:-1], medio[1:])])
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    mejor = None
    for a in range(8, len(g) - 40):
        for L in (32, 40, 48, 56, 64):
            if a + L + 6 >= len(g) or not corto <= g[a + L] - g[a] <= largo or g[a] < desde:
                continue
            i, j = 2 * a, 2 * (a + L)
            s = float((H[i - 8: i + 12] * H[j - 8: j + 12]).sum(1).mean())
            lleno = float(np.sqrt(fuerza[i:j].mean() / fuerza.mean()))
            v = s + 0.25 * min(1.1, lleno) + (0.05 if L % 16 == 0 else 0.0)
            if mejor is None or v > mejor[0]:
                mejor = (v, a, L, s)
    _, a, L, s = mejor
    i, j, m = secs(g[a]), secs(g[a + L]), secs(0.03)
    y = np.array(x[i:j])
    q = np.sqrt(np.linspace(0.0, 1.0, m))
    y[-m:] = x[j - m: j] * q[::-1] + x[i - m: i] * q                                     # the last breath is already the one before the beginning
    return y, L, s, g[a]


def carro(cancion):
    caja, corte, chilla, desde = CARROS[cancion]
    y, L, s, t = vuelta(cancion, desde)
    y = periodic_process(y, lambda q: P.maleta(q, caja, corte, chilla))
    n = len(y)
    sala = reverb(np.concatenate([y, y]), t60=1.0, predelay=0.018, damp_hz=1900.0, seed=301, size="hall", hp_hz=80.0)[n: 2 * n]
    y = R._norm(y) + 0.45 * R._norm(sala if sala.ndim == 1 else sala.mean(1))
    y = R._cama(y, NIVEL_CARRO)
    techo = float(db2lin(-3.0))
    return np.tanh(y / techo) * techo, L, s, t


# ---------------------------------------------------------------------------
# people
# ---------------------------------------------------------------------------
RISAS = (                                                       # clip, speed, enters at, gain
    (("risa_tres", 1.0, 0.0, 1.0),),
    (("risa_sala", 1.0, 0.0, 1.0),),
    (("risa_uni", 0.97, 0.0, 1.0), ("risa_el4", 1.0, 0.35, 0.5)),
    (("risa_el1", 1.0, 0.0, 1.0), ("risa_ella1", 0.97, 0.18, 0.8)),
    (("risa_ellas", 1.0, 0.0, 1.0),),
    (("risa_ella2", 0.95, 0.0, 0.85), ("risa_el2", 1.0, 0.12, 0.9)),
    (("risa_grupo", 1.0, 0.0, 1.0),),
    (("risa_ellas2", 0.97, 0.0, 0.9), ("risa_el5", 1.0, 0.30, 0.7)),
    (("risa_dos", 1.0, 0.0, 1.0), ("risa_ella3", 0.96, 0.25, 0.6), ("risa_el3", 1.0, 0.55, 0.55)),
)


def _gente(nombre, r=1.0):
    """One recorded laugh without its room, as it is heard from the street."""
    x = R.limpia(np.array(R.clip(nombre)), 16.0, 8.0, 1.8)
    x = lp(hp(R.tono(x, r), 170.0, 2), 7500.0, 2)
    return R._nivel(fade(x, 0.012, min(0.45, 0.35 * len(x) / SR)), -15.0, 0.1)


def risa(i):
    capas = [(_gente(n, r), t, g) for n, r, t, g in RISAS[i]]
    y = np.zeros(max(secs(t) + len(x) for x, t, _ in capas) + secs(0.05))
    for x, t, g in capas:
        mix_into(y, x, secs(t), g)
    return fade(compress(y, -18.0, 1.6, 0.006, 0.12), 0.0, 0.25)


def hielo(i):
    """The hand goes into the cooler, the cubes give way, the bottles inside touch each other and one comes out."""
    y = np.zeros(secs((2.05, 1.90, 1.75)[i]))
    for nom, r, t, g in ((("hielo_pila1", 1.0, 0.0, 0.85), ("nevera1", 1.05, 0.62, 0.60), ("hielo3", 1.05, 1.42, 0.35)),
                         (("hielo_pila2", 1.0, 0.0, 0.85), ("nevera2", 1.0, 0.95, 0.60), ("vid5", 1.0, 1.32, 0.35)),
                         (("hielo_pila3", 0.97, 0.0, 0.80), ("hielo2", 1.0, 0.42, 0.75), ("nevera3", 1.03, 0.70, 0.60)))[i]:
        x = R.toma(nom, r, graves=320.0)
        mix_into(y, x[: max(0, len(y) - secs(t))], secs(t), g)
    return fade(y, 0.0, 0.3)


def lata(i):
    """The ring bends the lid, the lid gives in and the gas goes."""
    y = np.zeros(secs(1.0))
    r = (1.0, 0.94)[i]
    gas = hp(R.tono(np.array(R.clip("gas4")), (1.0, 1.06)[i]), 1800.0, 2)
    gas = R._norm(fade(gas * np.exp(-np.arange(len(gas)) / SR / 0.2), 0.003, 0.1))
    mix_into(y, R._norm(R.tono(R.clip("lata_cruje"), r)), 0, (1.0, 0.85)[i])
    mix_into(y, R._norm(R.tono(R.clip("lata_tapa"), r)), secs((0.05, 0.075)[i]), 1.0)
    mix_into(y, gas[: len(y) - secs(0.08)], secs((0.05, 0.075)[i]), (0.20, 0.28)[i])
    return fade(y, 0.0, 0.2)


def lata_aplasta(i):
    return R.toma(("lata_aplasta1", "lata_aplasta2")[i], (1.0, 0.95)[i], graves=260.0, dura=0.9, cae=(0.35, 0.18))


def _voces(capas, cola=0.35):
    tomas = [(R.tono(aio.read_audio(VOZ % n, SR, 1), r), t, g) for n, r, t, g in capas]
    y = np.zeros(max(secs(t) + len(x) for x, t, _ in tomas) + secs(cola))
    for x, t, g in tomas:
        mix_into(y, R._nivel(lp(hp(x, 160.0, 2), 7000.0, 2), -15.0, 0.1), secs(t), g)
    return fade(y, 0.0, cola)


def brindis_salud(i):
    """¡Salud!  Three of them, and never at the same time."""
    return _voces(((("salud_pana1_1", 1.0, 0.0, 0.9), ("salud_pana3_3", 0.96, 0.05, 0.8), ("salud_pana2_2", 1.03, 0.11, 0.7)),
                   (("salud_pana3_3", 1.02, 0.0, 0.9), ("salud_pana2_2", 0.94, 0.07, 0.8)),
                   (("salud_pana2_2", 0.97, 0.0, 0.9), ("salud_pana1_1", 0.92, 0.06, 0.85), ("salud_pana3_3", 1.05, 0.13, 0.6)))[i])


def brindis_dentro(i):
    """¡Arriba, abajo, al centro y pa' dentro!"""
    a, b = (len(aio.read_audio(VOZ % n, SR, 1)) for n in ("pa_dentro_pana1_1", "pa_dentro_pana3_2"))
    if i == 0:
        return _voces((("pa_dentro_pana1_1", 1.0, 0.0, 0.9), ("pa_dentro_pana3_2", b / a, 0.03, 0.75)))
    y = _voces((("pa_dentro_pana3_2", 0.98, 0.0, 0.9),), 0.8)
    x = _gente("risa_dos")
    mix_into(y, x[: max(0, len(y) - secs(b / SR - 0.1))], secs(b / SR - 0.1), 0.5)
    return y


FAMILIAS = {
    "risa": R.F(risa, len(RISAS), 0.7, -17.0, largo=True, kbps=64),
    "hielo": R.F(hielo, 3, 0.6, -20.0, largo=True, kbps=64),
    "lata": R.F(lata, 2, 0.7, -18.0),
    "lata_aplasta": R.F(lata_aplasta, 2, 0.6, -21.0),
    "brindis_salud": R.F(brindis_salud, 3, 0.8, -15.5, largo=True, kbps=64),
    "brindis_dentro": R.F(brindis_dentro, 2, 0.8, -15.5, largo=True, kbps=64),
}


def main():
    salida = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "wav", "parranda_out")
    juego = len(sys.argv) < 2
    os.makedirs(os.path.join(salida, "meta"), exist_ok=True)
    destino, metas = aio.OUT_DIR, registry.META_DIR
    hechas = {}
    for k, e in FAMILIAS.items():
        R._USADAS.clear()
        hechas[k] = (R.remata([e["fn"](i) for i in range(e["tomas"])], e), sorted(R._USADAS))
    vueltas = {c: carro(c) for c in CARROS}
    aio.OUT_DIR = salida; registry.META_DIR = os.path.join(salida, "meta")
    peso = 0
    for k, (y, usadas) in hechas.items():
        R.exporta(k, y, FAMILIAS[k])
        print("%-15s %s  %s" % (k, " ".join("%.2fs" % (len(q) / SR) for q in y), " ".join(usadas)))
    for c, (y, L, s, t) in vueltas.items():
        nombre = "carro_%s.mp3" % c                                                 # nothing above 2.4 kHz is left: 48 kbps is plenty
        aio.encode_mp3(loop_with_guards(y, registry.GUARD), os.path.join(salida, nombre), bitrate=48)
        registry.write_meta("sfx", "carro_" + c, {"file": nombre, "duration": round(len(y) / SR + 2 * registry.GUARD, 5), "loop": {"start": registry.GUARD, "end": round(registry.GUARD + len(y) / SR, 6)}, "gain": 0.25, "cancion": c})
        print("%-30s %5.2f s, %d beats from %.1f s, closes %.2f, peak %.1f dB" % ("carro_" + c, len(y) / SR, L, t, s, 20 * np.log10(np.max(np.abs(y)))))
    for f in os.listdir(salida):
        if f.endswith(".mp3"):
            peso += os.path.getsize(os.path.join(salida, f))
    print("%.2f MB" % (peso / 1e6))
    if juego:
        for f in os.listdir(salida):
            if f.endswith(".mp3"):
                R._copia(os.path.join(salida, f), os.path.join(destino, f))
        for f in os.listdir(os.path.join(salida, "meta")):
            R._copia(os.path.join(salida, "meta", f), os.path.join(metas, f))
        aio.OUT_DIR, registry.META_DIR = destino, metas
        registry.build_manifest()


if __name__ == "__main__":
    main()
