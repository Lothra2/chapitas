"""Masteriza las tomas escogidas de la rocola y las mete en el manifiesto del juego.

  python master.py <carpeta con las tomas .wav> <cancion>_<semilla> [mas...]

Cada cancion pasa por lo mismo: recorta silencios, acerca su balance de tonos a una curva
de disco de fiesta, pega un poco la mezcla, abre los agudos y sube a la misma fuerza que
las demas. Tambien mide el pulso para que la gente pueda moverse a tiempo.
"""
import os
import sys

import librosa
import numpy as np
from scipy.signal import firwin2, fftconvolve

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
from canciones import CANCIONES
from lib import aio, dsp, registry
from lib.aio import SR

FUERZA = -14.6
# Tercios de octava de un disco de fiesta tipico, en dB.
META = {40: -4, 50: -1, 63: 0, 80: 0, 100: -0.5, 125: -1.5, 160: -2.5, 200: -3.5, 250: -4.3, 315: -5, 400: -5.6, 500: -6.2,
        630: -7, 800: -7.8, 1000: -8.5, 1250: -9.2, 1600: -10, 2000: -10.8, 2500: -11.6, 3150: -12.5, 4000: -13.5,
        5000: -14.6, 6300: -16, 8000: -17.6, 10000: -19.5, 12500: -22.5, 16000: -28}


def tercios(x):
    m = x.mean(1)
    S = np.abs(librosa.stft(m.astype(np.float32), n_fft=8192, hop_length=4096)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=8192)
    P = S.mean(1)
    return {fc: 10 * np.log10(P[(f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))].sum() + 1e-20) for fc in META}


def balance(x, cuanto=0.6, tope=4.0):
    """Ecualizador que acerca la cancion a la curva, sin pasarse."""
    t = tercios(x)
    fc = np.array(list(META))
    d = np.array([META[k] - t[k] for k in META])
    centro = (fc >= 200) & (fc <= 4000)
    d = (d - d[centro].mean()) * cuanto
    d = np.convolve(np.pad(d, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    d = np.clip(d, -tope, tope)
    # Los agudos se pueden abrir, pero no se apagan: ahi vive el brillo de la voz.
    d = np.where(fc >= 8000, np.maximum(d, -2), d)
    fr = np.concatenate([[0, 20], fc, [SR / 2]])
    g = 10 ** (np.concatenate([[-12, -8], d, [d[-1]]]) / 20)
    h = firwin2(4095, fr / (SR / 2), g)
    y = np.stack([fftconvolve(x[:, c], h, mode="same") for c in (0, 1)], 1)
    return y, dict(zip(fc.tolist(), np.round(d, 1).tolist()))


def recorta(x):
    e = np.abs(x).max(1)
    v = int(0.02 * SR)
    e = np.array([e[i:i + v].max() for i in range(0, len(e), v)])
    hay = np.where(e > 10 ** (-42 / 20) * e.max())[0]
    a = max(0, hay[0] * v - int(0.03 * SR))
    b = min(len(x), (hay[-1] + 1) * v + int(0.25 * SR))
    y = x[a:b].copy()
    n = int(0.008 * SR)
    y[:n] *= np.linspace(0, 1, n)[:, None]
    n = int(0.35 * SR)
    y[-n:] *= (np.linspace(1, 0, n) ** 1.5)[:, None]
    return y


def master(x):
    x = recorta(x / np.abs(x).max() * 0.7)
    x, eq = balance(x)
    x = dsp.compress(x, thresh_db=-17, ratio=1.7, attack=0.02, release=0.18, knee_db=8)
    # Agudos mas abiertos, graves al centro.
    alto = dsp.hp(x, 2500)
    x = x + (dsp.width(alto, 1.25) - alto)
    lado = (x[:, 0] - x[:, 1]) / 2
    medio = (x[:, 0] + x[:, 1]) / 2
    lado = dsp.hp(lado, 130)
    x = np.stack([medio + lado, medio - lado], 1)
    for _ in range(3):
        x = x * aio.loudness_gain_for(x, FUERZA)
        x = dsp.limit(x, ceiling_db=-1.2, lookahead=0.004, release=0.09)
    return x, eq


def pulso(x, bpm):
    """Pulso y el segundo de cada golpe, alisado: la gente no baila a saltos."""
    y = librosa.resample(x.mean(1).astype(np.float32), orig_sr=SR, target_sr=22050)
    o = librosa.onset.onset_strength(y=y, sr=22050, hop_length=256)
    b = librosa.beat.beat_track(onset_envelope=o, sr=22050, hop_length=256, start_bpm=bpm, tightness=400, units="time")[1]
    if len(b) < 16:
        return float(bpm), []
    # Cada golpe se acerca a la recta de sus vecinos: quita el temblor y respeta si la banda se mueve.
    n = np.arange(len(b))
    liso = b.copy()
    for i in n:
        v = slice(max(0, i - 6), min(len(b), i + 7))
        k, c = np.polyfit(n[v], b[v], 1)
        liso[i] = k * i + c
    # Completa hasta los bordes con el paso que trae.
    k0, k1 = np.diff(liso[:9]).mean(), np.diff(liso[-9:]).mean()
    antes = np.arange(liso[0] - k0, 0, -k0)[::-1]
    fin = len(x) / SR
    despues = np.arange(liso[-1] + k1, fin, k1)
    g = np.concatenate([antes, liso, despues])
    return round(60 / float(np.median(np.diff(liso))), 2), [round(float(v), 3) for v in g]


if __name__ == "__main__":
    de, *tomas = sys.argv[1:]
    for t in tomas:
        n, semilla = t.rsplit("_", 1)
        c = CANCIONES[n]
        x, sr = __import__("soundfile").read(os.path.join(de, t + ".wav"))
        if sr != SR:
            x = np.stack([librosa.resample(x[:, i], orig_sr=sr, target_sr=SR) for i in (0, 1)], 1)
        y, eq = master(x)
        out = os.path.join(aio.OUT_DIR, f"cancion_{n}.mp3")
        aio.encode_mp3(y, out, bitrate=128, channels=2)
        m = aio.measure(out)
        bpm, golpes = pulso(y, c["bpm"])
        registry.write_meta("music", n, {
            "file": f"cancion_{n}.mp3",
            "cancion": {"titulo": c["titulo"], "quien": c["quien"], "genero": c["genero"], "emisora": c["emisora"], "n": list(CANCIONES).index(n), "semilla": int(semilla)},
            "duration": round(aio.duration_of(out), 3), "bpm": bpm, "golpes": golpes, "gain": 1.0, "lufs": m["lufs"],
        })
        print(t, f"{aio.duration_of(out):.1f} s", m, "pulso", bpm, len(golpes), "eq", eq, f"{os.path.getsize(out) / 1e6:.2f} MB", flush=True)
    man, faltan = registry.build_manifest()
    print("musica en el manifiesto:", [k for k in man["music"]], "faltan", faltan)
