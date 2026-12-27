"""Arma el tema del intro con una toma del generador y lo mete en el manifiesto.

  python intro.py <toma.wav> <segundo de la parada> <segundo del golpe>

La toma trae una subida, una parada cortica y el golpe. Aqui la parada se estira para que
quepa la chapa volando en camara lenta, con el propio golpe sonando al reves por debajo, y
el golpe queda en un segundo exacto del archivo: ahi es donde el palo le da.
"""
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
from lib import aio, dsp, registry
from lib.aio import SR
from master import master, pulso

GOLPE = 10.7


def main(toma, para, pega):
    x = aio.read_audio(toma, SR, 2)
    x = x if x.shape[1] == 2 else x.T
    x = x / np.abs(x).max() * 0.7
    s = lambda t: int(round(t * SR))
    sube = x[: s(para)].copy()
    n = s(0.09)
    sube[-n:] *= (np.linspace(1, 0, n) ** 1.5)[:, None]
    cae = x[s(pega) - s(0.004):].copy()
    n = s(0.004)
    cae[:n] *= np.linspace(0, 1, n)[:, None]
    hueco = GOLPE - para
    # El golpe al reves: crece desde nada y se corta justo antes.
    rev = dsp.hp(cae[: s(hueco * 1.05)], 420)[::-1].copy()
    e = np.linspace(0, 1, len(rev)) ** 2.6
    rev *= e[:, None] * 0.62
    n = s(0.012)
    rev[-n:] *= np.linspace(1, 0, n)[:, None]
    y = np.zeros((s(GOLPE) + len(cae), 2))
    y[: len(sube)] += sube
    a = s(GOLPE) - s(0.035) - len(rev)
    y[a: a + len(rev)] += rev
    y[s(GOLPE) - s(0.004): s(GOLPE) - s(0.004) + len(cae)] += cae
    antes = len(y)
    m, eq = master(y)
    # El recorte del comienzo corre todo: se busca de nuevo donde quedo el golpe.
    corr = np.argmax(np.correlate(np.abs(m[:, 0][s(GOLPE - 1): s(GOLPE + 0.4)]), np.abs(y[:, 0][s(GOLPE - 0.02): s(GOLPE + 0.2)]), "valid"))
    golpe = GOLPE - 1 + corr / SR + 0.02
    out = os.path.join(aio.OUT_DIR, "tema_intro.mp3")
    aio.encode_mp3(m, out, bitrate=128, channels=2)
    bpm, golpes = pulso(m, 99.4)
    q = aio.measure(out)
    registry.write_meta("music", "tema_intro", {"file": "tema_intro.mp3", "duration": round(len(m) / SR, 3), "bpm": bpm, "golpes": golpes, "golpe": round(golpe, 3), "gain": 1.0, "lufs": q["lufs"]})
    print("tema_intro", round(aio.duration_of(out), 2), "s, golpe en", round(golpe, 3), "pulso", bpm, q, eq, os.path.getsize(out) // 1000, "kB")
    print("golpes", golpes[:30])
    registry.build_manifest()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
