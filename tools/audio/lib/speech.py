"""Speech helpers: analysis (F0, vocal-effort proxies), trimming, loudness
normalisation and local transcription checks for the TTS shouts."""
from __future__ import annotations

import difflib
import os
import re
import unicodedata

import numpy as np
from scipy import signal

from . import aio
from .dsp import SR, secs, db2lin, lin2db, hp, lp, bp, fade, peak, compress, limit, saturate, peq, highshelf
from .registry import k_weight

import threading

_SCRATCH = "/tmp/claude-0/s/435818284426/scratchpad/whisper/models"        # where the models were first downloaded
WHISPER_DIR = os.environ.get("CHAPITAS_WHISPER_DIR") or (
    _SCRATCH if os.path.isdir(_SCRATCH) else os.path.join(os.path.expanduser("~"), ".cache", "chapitas-whisper"))
_models = {}
_asr_lock = threading.Lock()


def load(path):
    return aio.read_audio(path, channels=1)


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def envelope(x, win=0.02):
    w = max(8, secs(win))
    return np.sqrt(signal.convolve(x * x, np.ones(w) / w, mode="same") + 1e-20)


def f0_track(x, fmin=70.0, fmax=450.0, frame=0.04, hop=0.01):
    """Autocorrelation pitch tracker; returns (f0 per frame, voiced mask)."""
    n = secs(frame)
    h = secs(hop)
    y = bp(x, 60.0, 1100.0, 2)
    lag_min, lag_max = int(SR / fmax), int(SR / fmin)
    f0s, voiced = [], []
    gate = peak(y) * db2lin(-28.0)
    w = np.hanning(n)
    for s in range(0, len(y) - n, h):
        fr = y[s:s + n]
        if np.max(np.abs(fr)) < gate:
            f0s.append(0.0)
            voiced.append(False)
            continue
        fr = (fr - fr.mean()) * w
        ac = signal.correlate(fr, fr, mode="full")[n - 1:]
        ac /= ac[0] + 1e-20
        seg = ac[lag_min:lag_max]
        k = int(np.argmax(seg))
        pk = float(seg[k])
        lag = lag_min + k
        # prefer the shortest lag whose peak is within 12% of the best (octave errors)
        cand = signal.find_peaks(seg, height=pk * 0.88)[0]
        if len(cand):
            lag = lag_min + int(cand[0])
        f0s.append(SR / lag)
        voiced.append(pk > 0.45)
    return np.array(f0s), np.array(voiced, dtype=bool)


def stats(x):
    """Numbers used to compare takes: duration, pitch, vocal effort, cleanliness."""
    x = np.asarray(x, float)
    f0, v = f0_track(x)
    fv = f0[v]
    f, P = signal.welch(x, fs=SR, nperseg=min(4096, max(256, len(x) // 2)))
    def band(lo, hi):
        sel = (f >= lo) & (f < hi)
        return float(np.sum(P[sel]) + 1e-20)
    env = envelope(x)
    pk = float(env.max())
    act = env > pk * db2lin(-30.0)
    noise = env[~act]
    return {
        "dur": round(len(x) / SR, 3),
        "f0_med": round(float(np.median(fv)), 1) if len(fv) else 0.0,
        "f0_p10": round(float(np.percentile(fv, 10)), 1) if len(fv) else 0.0,
        "f0_p90": round(float(np.percentile(fv, 90)), 1) if len(fv) else 0.0,
        "voiced": round(float(v.mean()), 2) if len(v) else 0.0,
        # vocal effort: energy 1-4 kHz against 100-800 Hz (shouting flattens the spectral tilt)
        "effort_db": round(10 * np.log10(band(1000, 4000) / band(100, 800)), 1),
        "hf_db": round(10 * np.log10(band(4000, 10000) / band(100, 4000)), 1),
        "peak_db": round(float(lin2db(peak(x))), 1),
        "crest_db": round(float(lin2db(peak(x)) - 10 * np.log10(np.mean(x[act] ** 2) + 1e-20)), 1) if act.any() else 0.0,
        "noise_db": round(float(lin2db(np.median(noise) + 1e-9) - lin2db(pk)), 1) if len(noise) > 200 else None,
    }


def active_lufs(x):
    """BS.1770-style loudness of the active part (works for clips shorter than
    the 400 ms gating block of the standard)."""
    k = k_weight(np.concatenate([x, np.zeros(secs(0.02))]))
    env = envelope(k, 0.05)
    act = env > env.max() * db2lin(-25.0)
    if not act.any():
        return -120.0
    return float(-0.691 + 10 * np.log10(np.mean(k[act] ** 2) + 1e-20))


# ----------------------------------------------------------------------------
# processing
# ----------------------------------------------------------------------------
def trim(x, lead_ms=12.0, tail_ms=60.0, thresh_db=-36.0):
    """Trim to the utterance: <= lead_ms before the first sound, short tail."""
    env = envelope(x, 0.008)
    thr = env.max() * db2lin(thresh_db)
    idx = np.nonzero(env > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, int(idx[0]) - secs(lead_ms / 1000.0))
    b = min(len(x), int(idx[-1]) + secs(tail_ms / 1000.0))
    return x[a:b]


def street_shout(x, target_lufs=-16.0, ceiling_db=-1.5, presence_db=2.5):
    """Clean-up + level: high-pass, trim, tame level jumps, a little presence
    so the shout cuts through music on small speakers, loudness to target."""
    y = hp(np.asarray(x, float), 95.0, 2)
    y = trim(y)
    y = y / (peak(y) + 1e-12) * db2lin(-3.0)
    y = compress(y, thresh_db=-20.0, ratio=3.0, attack=0.004, release=0.09, knee_db=8.0)
    y = peq(y, 2800.0, presence_db, 0.9)
    y = saturate(y, 3.0, "tanh", oversample=2)
    y = fade(y, 0.003, 0.045)
    g = db2lin(target_lufs - active_lufs(y))
    y = y * g
    if peak(y) > db2lin(ceiling_db):
        y = limit(y, ceiling_db=ceiling_db, lookahead=0.003, release=0.05)
    return fade(y, 0.002, 0.03)


# ----------------------------------------------------------------------------
# transcription check
# ----------------------------------------------------------------------------
def norm_text(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9ñ ]+", " ", t)
    t = re.sub(r"(.)\1{1,}", r"\1", t)        # collapse elongations: 'epaaa' -> 'epa'
    return re.sub(r"\s+", " ", t).strip()


def similarity(heard, expected_list):
    h = norm_text(heard)
    best = 0.0
    for e in expected_list:
        e = norm_text(e)
        r = difflib.SequenceMatcher(None, h, e).ratio()
        if e and e in h:
            r = max(r, 0.9)
        best = max(best, r)
    return best


def whisper(name="small"):
    if name not in _models:
        from faster_whisper import WhisperModel
        _models[name] = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=2, download_root=WHISPER_DIR)
    return _models[name]


def transcribe(path_or_array, model="small", prompt=None):
    """Local transcription (Spanish). Audio is decoded with ffmpeg to 16 kHz
    mono and padded with a little silence, which helps on very short shouts."""
    if isinstance(path_or_array, str):
        a = aio.read_audio(path_or_array, sr=16000, channels=1)
    else:
        a = signal.resample_poly(np.asarray(path_or_array, float), 160, 441)
    a = np.concatenate([np.zeros(4000), a, np.zeros(8000)]).astype(np.float32)
    with _asr_lock:
        segs, info = whisper(model).transcribe(a, language="es", beam_size=5, initial_prompt=prompt,
                                               condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segs).strip()
