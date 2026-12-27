"""Core DSP toolkit for the Chapitas audio build.

Everything here is plain numpy/scipy, vectorised and deterministic (all random
sources take explicit seeds).  Signals are float64 arrays in [-1, 1]; mono is
shape (n,), stereo is shape (n, 2).
"""
from __future__ import annotations

import numpy as np
from scipy import signal, ndimage

SR = 44100
TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def rng(seed) -> np.random.Generator:
    return np.random.default_rng(int(seed) & 0x7FFFFFFF)


def db2lin(db):
    return 10.0 ** (np.asarray(db, dtype=float) / 20.0)


def lin2db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def secs(t) -> int:
    """seconds -> samples"""
    return int(round(float(t) * SR))


def midi2hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


_NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note(name: str) -> int:
    """'A4' -> 69, 'Bb1' -> 34, 'F#3' -> 54"""
    name = name.strip()
    n = _NOTE[name[0].upper()]
    i = 1
    while i < len(name) and name[i] in "#b":
        n += 1 if name[i] == "#" else -1
        i += 1
    return 12 * (int(name[i:]) + 1) + n


def hz(name_or_midi) -> float:
    if isinstance(name_or_midi, str):
        return float(midi2hz(note(name_or_midi)))
    return float(midi2hz(name_or_midi))


def mono(x):
    x = np.asarray(x, dtype=float)
    return x if x.ndim == 1 else x.mean(axis=1)


def stereo(x):
    x = np.asarray(x, dtype=float)
    return x if x.ndim == 2 else np.stack([x, x], axis=1)


def pad_to(x, n):
    x = np.asarray(x, dtype=float)
    if len(x) >= n:
        return x[:n]
    shape = (n - len(x),) + x.shape[1:]
    return np.concatenate([x, np.zeros(shape)], axis=0)


def mix_into(buf, x, start, gain=1.0):
    """Add x into buf at sample offset start (clipped to the buffer)."""
    start = int(start)
    if start >= len(buf) or len(x) == 0:
        return
    if start < 0:
        x = x[-start:]
        start = 0
    end = min(len(buf), start + len(x))
    seg = x[: end - start]
    if buf.ndim == 2 and seg.ndim == 1:
        buf[start:end] += gain * seg[:, None]
    elif buf.ndim == 1 and seg.ndim == 2:
        buf[start:end] += gain * seg.mean(axis=1)
    else:
        buf[start:end] += gain * seg


def fade(x, fin=0.0, fout=0.0, shape="cos"):
    """Fade in/out (seconds). Works for mono and stereo."""
    x = np.array(x, dtype=float, copy=True)
    n = len(x)
    ni, no = min(n, secs(fin)), min(n, secs(fout))

    def ramp(m):
        r = (np.arange(m) + 0.5) / m
        return 0.5 - 0.5 * np.cos(np.pi * r) if shape == "cos" else r

    if ni > 0:
        w = ramp(ni)
        x[:ni] *= w if x.ndim == 1 else w[:, None]
    if no > 0:
        w = ramp(no)[::-1]
        x[n - no:] *= w if x.ndim == 1 else w[:, None]
    return x


def remove_dc(x, fc=20.0):
    sos = signal.butter(2, fc, "hp", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def peak(x) -> float:
    return float(np.max(np.abs(x))) if len(x) else 0.0


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def normalize_peak(x, dbfs=-3.0):
    p = peak(x)
    return x if p <= 0 else x * (db2lin(dbfs) / p)


def trim_tail(x, thresh_db=-70.0, pad=0.01):
    """Cut trailing silence below thresh (relative to peak)."""
    m = mono(x)
    p = peak(m)
    if p <= 0:
        return x
    idx = np.nonzero(np.abs(m) > p * db2lin(thresh_db))[0]
    if len(idx) == 0:
        return x
    end = min(len(x), idx[-1] + secs(pad))
    return x[:end]


# ----------------------------------------------------------------------------
# envelopes
# ----------------------------------------------------------------------------
def env_exp(n, tau):
    """exp decay, tau in seconds"""
    return np.exp(-np.arange(int(n)) / (max(tau, 1e-6) * SR))


def env_t60(n, t60):
    return env_exp(n, t60 / 6.9078)


def env_ad(n, attack, tau, curve=1.0):
    """linear(ish) attack then exponential decay"""
    n = int(n)
    na = max(1, secs(attack))
    e = env_exp(n, tau)
    a = np.minimum(1.0, (np.arange(n) + 1) / na) ** curve
    return a * e


def adsr(gate, a=0.005, d=0.08, s=0.7, r=0.08, total=None, d_curve=4.0):
    """ADSR with exponential-ish decay/release. gate, a, d, r in seconds.
    Returns envelope of length gate+release tail (or total samples)."""
    ng = secs(gate)
    nr = secs(r * 5.0)
    n = ng + nr if total is None else int(total)
    t = np.arange(n) / SR
    env = np.empty(n)
    a = max(a, 1.0 / SR)
    att = np.minimum(1.0, t / a)
    dec = s + (1.0 - s) * np.exp(-np.maximum(0.0, t - a) * d_curve / max(d, 1e-4))
    env = np.where(t < a, att, dec)
    # release from the level reached at the gate end
    lvl = env[min(ng, n - 1)] if ng < n else env[-1]
    rel = lvl * np.exp(-np.maximum(0.0, t - gate) / max(r, 1e-4))
    env = np.where(t >= gate, rel, env)
    return env


def env_points(n, pts, kind="lin"):
    """Piecewise envelope from [(time_s, value), ...]."""
    n = int(n)
    tt = np.array([p[0] for p in pts], dtype=float)
    vv = np.array([p[1] for p in pts], dtype=float)
    t = np.arange(n) / SR
    if kind == "exp":
        vv = np.log(np.maximum(vv, 1e-6))
        return np.exp(np.interp(t, tt, vv))
    return np.interp(t, tt, vv)


def hann_env(n, skew=0.5):
    """Bell-shaped 0..1..0 envelope with adjustable peak position (0..1)."""
    n = int(n)
    x = (np.arange(n) + 0.5) / n
    skew = min(max(skew, 0.02), 0.98)
    y = np.where(x < skew, x / skew * 0.5, 0.5 + (x - skew) / (1 - skew) * 0.5)
    return 0.5 - 0.5 * np.cos(TWO_PI * y)


# ----------------------------------------------------------------------------
# oscillators
# ----------------------------------------------------------------------------
def phase_of(freq, n=None, phase0=0.0):
    """Phase in cycles for scalar or per-sample frequency."""
    if np.isscalar(freq):
        return phase0 + float(freq) * np.arange(int(n)) / SR
    f = np.asarray(freq, dtype=float)
    ph = np.cumsum(f) / SR
    return phase0 + ph - ph[0]


def sine(freq, n=None, phase0=0.0):
    return np.sin(TWO_PI * phase_of(freq, n, phase0))


def _polyblep(t, dt):
    out = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    out[m] = x + x - x * x - 1.0
    m = t > 1.0 - dt
    x = (t[m] - 1.0) / dt[m]
    out[m] = x * x + x + x + 1.0
    return out


def saw(freq, n=None, phase0=0.0):
    """Band-limited (polyBLEP) sawtooth, range -1..1."""
    ph = phase_of(freq, n, phase0)
    t = ph - np.floor(ph)
    dt = np.full_like(t, float(freq) / SR) if np.isscalar(freq) else np.asarray(freq, float) / SR
    dt = np.clip(dt, 1e-7, 0.49)
    return 2.0 * t - 1.0 - _polyblep(t, dt)


def pulse(freq, n=None, pw=0.5, phase0=0.0):
    """Band-limited pulse as the difference of two saws. pw scalar or array."""
    ph = phase_of(freq, n, phase0)
    dt = np.full_like(ph, float(freq) / SR) if np.isscalar(freq) else np.asarray(freq, float) / SR
    dt = np.clip(dt, 1e-7, 0.49)
    t1 = ph - np.floor(ph)
    ph2 = ph + pw
    t2 = ph2 - np.floor(ph2)
    s1 = 2.0 * t1 - 1.0 - _polyblep(t1, dt)
    s2 = 2.0 * t2 - 1.0 - _polyblep(t2, dt)
    return (s1 - s2) * 0.5 + (2.0 * np.asarray(pw) - 1.0) * 0.0


def tri(freq, n=None, phase0=0.0):
    ph = phase_of(freq, n, phase0)
    t = ph - np.floor(ph)
    return 4.0 * np.abs(t - 0.5) - 1.0


def supersaw(freq, n, voices=7, detune_cents=18.0, seed=0, stereo_spread=0.8):
    """Detuned saw stack, returns stereo (n, 2)."""
    r = rng(seed)
    out = np.zeros((int(n), 2))
    offs = np.linspace(-1.0, 1.0, voices) if voices > 1 else np.array([0.0])
    for i, o in enumerate(offs):
        f = np.asarray(freq, float) * 2.0 ** (o * detune_cents / 1200.0)
        s = saw(f if not np.isscalar(freq) else float(f), n, phase0=r.random())
        pan = 0.5 + 0.5 * stereo_spread * o * (1 if i % 2 == 0 else -1)
        out[:, 0] += s * np.cos(pan * np.pi / 2)
        out[:, 1] += s * np.sin(pan * np.pi / 2)
    return out / np.sqrt(voices)


def white(n, seed=0):
    return rng(seed).standard_normal(int(n))


def pink(n, seed=0):
    """Pink noise (Kellett's economy filter)."""
    w = white(n, seed)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1.0, -2.494956002, 2.017265875, -0.522189400]
    return signal.lfilter(b, a, w) * 3.0


def periodic_noise(n, seed=0, shape=None):
    """Noise that is exactly periodic over n samples (for seamless loops).
    shape: optional callable f(freq_hz_array) -> magnitude."""
    n = int(n)
    r = rng(seed)
    nf = n // 2 + 1
    f = np.fft.rfftfreq(n, 1.0 / SR)
    mag = np.ones(nf) if shape is None else np.asarray(shape(f), dtype=float)
    ph = r.uniform(0, TWO_PI, nf)
    spec = mag * np.exp(1j * ph)
    spec[0] = 0.0
    x = np.fft.irfft(spec, n)
    return x / (np.std(x) + 1e-12)


# ----------------------------------------------------------------------------
# filters
# ----------------------------------------------------------------------------
def _clipf(fc):
    return float(min(max(fc, 5.0), SR * 0.49))


def lp(x, fc, order=2, zero_phase=False):
    sos = signal.butter(order, _clipf(fc), "lp", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0) if zero_phase else signal.sosfilt(sos, x, axis=0)


def hp(x, fc, order=2, zero_phase=False):
    sos = signal.butter(order, _clipf(fc), "hp", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0) if zero_phase else signal.sosfilt(sos, x, axis=0)


def bp(x, lo, hi, order=2, zero_phase=False):
    sos = signal.butter(order, [_clipf(lo), _clipf(hi)], "bp", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0) if zero_phase else signal.sosfilt(sos, x, axis=0)


def _rbj(kind, f0, q=0.707, gain_db=0.0):
    f0 = _clipf(f0)
    A = 10.0 ** (gain_db / 40.0)
    w0 = TWO_PI * f0 / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    if kind == "lp":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "hp":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bp":  # constant 0 dB peak gain
        b = [alpha, 0.0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "notch":
        b = [1.0, -2 * cw, 1.0]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        sq = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
        a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
    elif kind == "highshelf":
        sq = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
        a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b = np.array(b) / a[0]
    a = np.array(a) / a[0]
    return b, a


def biquad(x, kind, f0, q=0.707, gain_db=0.0):
    b, a = _rbj(kind, f0, q, gain_db)
    return signal.lfilter(b, a, x, axis=0)


def peq(x, f0, gain_db, q=1.0):
    return biquad(x, "peak", f0, q, gain_db)


def lowshelf(x, f0, gain_db, q=0.707):
    return biquad(x, "lowshelf", f0, q, gain_db)


def highshelf(x, f0, gain_db, q=0.707):
    return biquad(x, "highshelf", f0, q, gain_db)


def reson(x, f0, q=10.0):
    return biquad(x, "bp", f0, q)


def lp_res(x, fc, q=1.0, poles=2):
    y = biquad(x, "lp", fc, q)
    if poles >= 4:
        y = biquad(y, "lp", fc, 0.707)
    return y


def eq(x, bands):
    """bands: list of (kind, f0, gain_db, q) with kind in peak/lowshelf/highshelf/hp/lp"""
    y = x
    for band in bands:
        kind = band[0]
        if kind == "hp":
            y = hp(y, band[1], order=int(band[2]) if len(band) > 2 else 2)
        elif kind == "lp":
            y = lp(y, band[1], order=int(band[2]) if len(band) > 2 else 2)
        else:
            q = band[3] if len(band) > 3 else (1.0 if kind == "peak" else 0.707)
            y = biquad(y, kind, band[1], q, band[2])
    return y


def morph_lp(x, fc_env, q=1.0, fmin=80.0, fmax=16000.0, n_bands=16, poles=2):
    """Time-varying resonant low-pass approximated by cross-fading a bank of
    static filters with log-spaced cutoffs (fully vectorised)."""
    x = np.asarray(x, dtype=float)
    fc = np.clip(np.asarray(fc_env, dtype=float), fmin, fmax)
    if fc.ndim == 0:
        return lp_res(x, float(fc), q, poles)
    lo, hi = float(fc.min()), float(fc.max())
    if hi / lo < 1.02:
        return lp_res(x, np.sqrt(lo * hi), q, poles)
    k = max(2, int(np.ceil(np.log2(hi / lo) * n_bands / np.log2(fmax / fmin))) + 1)
    cuts = np.geomspace(lo, hi, k)
    pos = np.log(fc / lo) / np.log(hi / lo) * (k - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, k - 2)
    frac = pos - i0
    out = np.zeros_like(x)
    for i, c in enumerate(cuts):
        w = np.where(i0 == i, 1.0 - frac, 0.0) + np.where(i0 + 1 == i, frac, 0.0)
        if not np.any(w > 0):
            continue
        y = lp_res(x, c, q, poles)
        out += y * (w if x.ndim == 1 else w[:, None])
    return out


def morph_bp(x, fc_env, q=2.0, n_bands=14):
    """Time-varying band-pass by cross-fading static resonators."""
    x = np.asarray(x, dtype=float)
    fc = np.clip(np.asarray(fc_env, dtype=float), 30.0, 18000.0)
    lo, hi = float(fc.min()), float(fc.max())
    if hi / lo < 1.02:
        return reson(x, np.sqrt(lo * hi), q)
    k = max(2, int(np.ceil(np.log2(hi / lo) * n_bands / 4.0)) + 1)
    cuts = np.geomspace(lo, hi, k)
    pos = np.log(fc / lo) / np.log(hi / lo) * (k - 1)
    i0 = np.clip(np.floor(pos).astype(int), 0, k - 2)
    frac = pos - i0
    out = np.zeros_like(x)
    for i, c in enumerate(cuts):
        w = np.where(i0 == i, 1.0 - frac, 0.0) + np.where(i0 + 1 == i, frac, 0.0)
        if not np.any(w > 0):
            continue
        out += reson(x, c, q) * (w if x.ndim == 1 else w[:, None])
    return out


def comb_string(excitation, f0, n, t60=1.5, bright=0.5, pick=0.0):
    """Karplus-Strong style plucked string realised as one IIR comb with a
    loop low-pass (vectorised through scipy.signal.lfilter).
    bright 0..1 (loop filter), t60 seconds at f0."""
    n = int(n)
    period = SR / float(f0)
    # loop filter: y = (1-b) x[n] + b x[n-1]  (one-zero lowpass), b in 0..0.5
    b = 0.5 * (1.0 - bright)
    # phase delay of the one-zero filter ~ b samples at low freq
    D = period - b
    N = int(np.floor(D))
    frac = D - N
    if N < 2:
        N, frac = 2, 0.0
    # per-loop gain for desired T60
    g = 10.0 ** (-3.0 * period / (SR * max(t60, 1e-3)))
    # fractional delay by linear interpolation folded with the loop filter
    fir = np.convolve([1.0 - b, b], [1.0 - frac, frac])  # length 3
    a = np.zeros(N + len(fir))
    a[0] = 1.0
    a[N:N + len(fir)] -= g * fir
    x = np.zeros(n)
    m = min(n, len(excitation))
    x[:m] = excitation[:m]
    if pick > 0:  # pick-position comb
        d = int(round(pick * period))
        if 0 < d < n:
            x[d:] -= x[:-d].copy()
    return signal.lfilter([1.0], a, x)


# ----------------------------------------------------------------------------
# modal synthesis
# ----------------------------------------------------------------------------
def modal(freqs, taus, amps, n, phases=None, attack=0.0):
    """Sum of exponentially decaying sinusoids (impulse response of a set of
    resonant modes). taus are time constants in seconds."""
    n = int(n)
    freqs = np.asarray(freqs, dtype=float)
    taus = np.asarray(taus, dtype=float)
    amps = np.asarray(amps, dtype=float)
    keep = (freqs > 15.0) & (freqs < SR * 0.47)
    freqs, taus, amps = freqs[keep], taus[keep], amps[keep]
    if phases is None:
        phases = np.zeros(len(freqs))
    else:
        phases = np.asarray(phases, dtype=float)[keep]
    t = np.arange(n) / SR
    out = np.zeros(n)
    # chunk over modes to bound memory
    for i in range(0, len(freqs), 24):
        f = freqs[i:i + 24, None]
        tau = taus[i:i + 24, None]
        a = amps[i:i + 24, None]
        p = phases[i:i + 24, None]
        out += np.sum(a * np.exp(-t[None, :] / tau) * np.sin(TWO_PI * f * t[None, :] + p), axis=0)
    if attack > 0:
        na = max(1, secs(attack))
        out[:na] *= np.linspace(0.0, 1.0, na)
    return out


def contact_pulse(tc, kind="hann"):
    """Force pulse of a collision with contact time tc seconds."""
    m = max(2, int(round(tc * SR)))
    if kind == "half":
        return np.sin(np.pi * (np.arange(m) + 0.5) / m)
    return np.hanning(m + 2)[1:-1]


def strike(freqs, taus, amps, n, tc=0.0003, seed=0, noise=0.0, noise_band=(2000, 12000), taper=0.0):
    """Modal object struck with a contact pulse of duration tc: the pulse
    low-passes the modal response exactly as a real collision does.
    taper (seconds): fade the end of the buffer, so a ring that is still
    sounding when the buffer ends does not stop with a click."""
    ir = modal(freqs, taus, amps, n, phases=rng(seed).uniform(0, TWO_PI, len(np.atleast_1d(freqs))))
    p = contact_pulse(tc)
    p = p / np.sum(p)
    y = signal.fftconvolve(ir, p)[:n]
    if noise > 0:
        nn = int(min(n, max(8, tc * SR * 6)))
        b = bp(white(nn, seed + 1), noise_band[0], noise_band[1]) * env_exp(nn, tc * 1.5)
        y[:nn] += noise * b
    if taper > 0:
        m = int(min(len(y) * 0.25, taper * SR))
        if m > 1:
            y[len(y) - m:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(m) + 0.5) / m)
    return y


# ----------------------------------------------------------------------------
# nonlinearities / dynamics
# ----------------------------------------------------------------------------
def _os_apply(x, fn, factor=4):
    if factor <= 1:
        return fn(x)
    up = signal.resample_poly(x, factor, 1, axis=0)
    y = fn(up)
    return signal.resample_poly(y, 1, factor, axis=0)[: len(x)]


def saturate(x, drive_db=6.0, kind="tanh", mix=1.0, oversample=4, makeup=True):
    """Static waveshaper with oversampling. Output level roughly preserved."""
    g = db2lin(drive_db)

    def fn(v):
        v = v * g
        if kind == "tanh":
            return np.tanh(v)
        if kind == "soft":  # cubic soft clip
            v = np.clip(v, -1.5, 1.5)
            return v - (4.0 / 27.0) * v ** 3
        if kind == "asym":  # even harmonics (tube-ish)
            return np.tanh(v + 0.25 * v * v)
        if kind == "hard":
            return np.clip(v, -1.0, 1.0)
        if kind == "fold":
            return np.sin(v * np.pi / 2)
        raise ValueError(kind)

    x = np.asarray(x, dtype=float)
    y = _os_apply(x, fn, oversample)
    if makeup:
        # keep the rms of the processed signal equal to the input rms
        rx, ry = rms(x), rms(y)
        if ry > 0 and rx > 0:
            y = y * (rx / ry)
    if mix < 1.0:
        y = mix * y + (1.0 - mix) * x
    return y


def bitcrush(x, bits=10, rate_div=1):
    y = np.asarray(x, dtype=float)
    if rate_div > 1:
        idx = (np.arange(len(y)) // rate_div) * rate_div
        y = y[idx]
    q = 2.0 ** (bits - 1)
    return np.round(y * q) / q


def _peak_hold_release(level_db, release_s):
    """env[n] = max(level[n], env[n-1] - d): vectorised with a running max."""
    n = len(level_db)
    d = 60.0 / (max(release_s, 1e-4) * SR)  # release_s = time to fall 60 dB
    ramp = np.arange(n) * d
    return np.maximum.accumulate(level_db + ramp) - ramp


def envelope_follow(x, attack=0.005, release=0.12):
    """Peak envelope (linear) with one-pole attack and exponential release."""
    m = np.max(np.abs(stereo(x)), axis=1) if np.asarray(x).ndim == 2 else np.abs(x)
    ldb = lin2db(m + 1e-9)
    ldb = np.maximum(ldb, -120.0)
    env_db = _peak_hold_release(ldb, release * 6.9)  # release = time constant
    if attack > 0:
        a = np.exp(-1.0 / (attack * SR))
        env_db = signal.lfilter([1 - a], [1, -a], env_db, zi=[env_db[0] * a])[0]
    return db2lin(env_db)


def compressor_gain(x, thresh_db=-18.0, ratio=4.0, attack=0.01, release=0.15, knee_db=6.0, rms_win=0.0):
    """Feed-forward compressor: returns the gain curve (linear) for x."""
    xm = np.asarray(x, dtype=float)
    if rms_win > 0:
        m = xm if xm.ndim == 1 else np.sqrt(np.mean(xm ** 2, axis=1))
        k = max(1, secs(rms_win))
        m = np.sqrt(np.maximum(ndimage.uniform_filter1d(m * m, k, mode="nearest"), 0.0))   # running sum can dip below 0 on silence
        lev = lin2db(m + 1e-9)
    else:
        m = np.abs(xm) if xm.ndim == 1 else np.max(np.abs(xm), axis=1)
        lev = lin2db(m + 1e-9)
    lev = np.maximum(lev, -120.0)
    over = lev - thresh_db
    # soft knee static curve (gain reduction in dB, <= 0)
    slope = 1.0 / ratio - 1.0
    gr = np.where(over <= -knee_db / 2, 0.0,
                  np.where(over >= knee_db / 2, slope * over,
                           slope * (over + knee_db / 2) ** 2 / (2 * max(knee_db, 1e-6))))
    # smooth: release as a linear-in-dB recovery, attack as one-pole
    red = -gr  # positive reduction
    red = _peak_hold_release(red, release * 6.9 * 60.0 / 20.0)  # ~20 dB per 6.9*release
    if attack > 0:
        a = np.exp(-1.0 / (attack * SR))
        red = signal.lfilter([1 - a], [1, -a], red)
    return db2lin(-red)


def compress(x, thresh_db=-18.0, ratio=4.0, attack=0.01, release=0.15, knee_db=6.0, makeup_db=0.0, mix=1.0, rms_win=0.0):
    g = compressor_gain(x, thresh_db, ratio, attack, release, knee_db, rms_win)
    y = x * (g if np.asarray(x).ndim == 1 else g[:, None]) * db2lin(makeup_db)
    return mix * y + (1.0 - mix) * x if mix < 1.0 else y


def limiter_gain(x, ceiling_db=-1.0, lookahead=0.004, release=0.08):
    """Look-ahead brick-wall limiter gain curve (never overshoots the ceiling
    at sample peaks)."""
    xm = np.asarray(x, dtype=float)
    m = np.abs(xm) if xm.ndim == 1 else np.max(np.abs(xm), axis=1)
    c = float(db2lin(ceiling_db))
    need_db = np.minimum(0.0, lin2db(c / np.maximum(m, 1e-9)))  # <= 0
    red = -need_db
    L = max(3, secs(lookahead) | 1)
    # hold the max reduction over the look-ahead window (centred -> zero latency)
    red = ndimage.maximum_filter1d(red, L, mode="nearest")
    # exponential (linear-in-dB) release
    red = _peak_hold_release(red, release * 6.9 * 60.0 / 12.0)
    # the hold must also cover the smoothing window that follows
    red = ndimage.maximum_filter1d(red, L, mode="nearest")
    win = np.hanning(L + 2)[1:-1]
    win /= win.sum()
    red = np.convolve(np.pad(red, (L // 2, L // 2), mode="edge"), win, mode="valid")
    return db2lin(-red)


def limit(x, ceiling_db=-1.0, lookahead=0.004, release=0.08):
    g = limiter_gain(x, ceiling_db, lookahead, release)
    return x * (g if np.asarray(x).ndim == 1 else g[:, None])


def true_peak_db(x, factor=4):
    """Approximate inter-sample (true) peak in dBFS via 4x oversampling."""
    up = signal.resample_poly(np.asarray(x, dtype=float), factor, 1, axis=0)
    return float(lin2db(np.max(np.abs(up)) + 1e-12))


def transient_shape(x, attack_db=3.0, sustain_db=0.0, fast=0.001, slow=0.03):
    """Simple transient designer: difference of fast/slow envelopes."""
    ef = envelope_follow(x, attack=fast, release=0.02)
    es = envelope_follow(x, attack=slow, release=0.08)
    d = lin2db(ef + 1e-6) - lin2db(es + 1e-6)
    g_db = np.clip(d, 0, 12) / 12.0 * attack_db + np.clip(-d, 0, 12) / 12.0 * sustain_db
    g = db2lin(g_db)
    return x * (g if np.asarray(x).ndim == 1 else g[:, None])


# ----------------------------------------------------------------------------
# time / space effects
# ----------------------------------------------------------------------------
def delay_fx(x, time_s, feedback=0.35, repeats=7, lp_hz=4500.0, hp_hz=250.0, ping_pong=True, tail=True):
    """Feedback delay built from a finite number of echoes (each echo is
    filtered once more, like a tape/analog loop). Returns stereo wet only."""
    xs = stereo(x)
    d = secs(time_s)
    n = len(xs) + (d * repeats if tail else 0)
    out = np.zeros((n, 2))
    cur = xs.copy()
    for k in range(1, repeats + 1):
        cur = lp(hp(cur, hp_hz, 1), lp_hz, 1) * feedback
        if ping_pong:
            cur = cur[:, ::-1] * np.array([1.0, 1.0])
            if k == 1:
                cur = np.stack([cur.mean(axis=1) * 1.0, cur.mean(axis=1) * 0.25], axis=1)
        mix_into(out, cur, d * k)
    return out


_IR_CACHE = {}


def make_ir(t60=1.4, predelay=0.012, damp_hz=6000.0, low_t60_mult=1.15, seed=1, size="hall",
            early=True, hp_hz=180.0, density=1.0, stereo_width=1.0):
    """Synthesised stereo impulse response: sparse early reflections followed
    by exponentially decaying noise with frequency dependent decay."""
    key = (t60, predelay, damp_hz, low_t60_mult, seed, size, early, hp_hz, density, stereo_width)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    r = rng(seed)
    n = secs(t60 * 1.25 + predelay + 0.05)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    # late field: 3 bands with their own decay
    bands = [(None, 400.0, t60 * low_t60_mult), (400.0, damp_hz, t60), (damp_hz, None, t60 * 0.45)]
    for ch in range(2):
        w = r.standard_normal(n)
        acc = np.zeros(n)
        for lo, hi, rt in bands:
            if lo is None:
                b = lp(w, hi, 2)
            elif hi is None:
                b = hp(w, lo, 2)
            else:
                b = bp(w, lo, hi, 2)
            acc += b * np.exp(-6.9078 * t / rt)
        # build-up of echo density: fade the late field in
        buildup = {"room": 0.008, "plate": 0.004, "hall": 0.03}.get(size, 0.02)
        acc *= 1.0 - np.exp(-t / buildup)
        ir[:, ch] = acc
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True) + 1e-12)
    if early:
        span = {"room": 0.025, "plate": 0.012, "hall": 0.07}.get(size, 0.05)
        ne = int(10 * density)
        er = np.zeros((n, 2))
        for ch in range(2):
            times = np.sort(r.uniform(0.002, span, ne))
            gains = (0.75 ** np.arange(ne)) * r.choice([-1.0, 1.0], ne)
            for tt, gg in zip(times, gains):
                er[secs(tt), ch] += gg
        er = lp(er, 7000.0, 1)
        er /= np.sqrt(np.sum(er ** 2, axis=0, keepdims=True) + 1e-12)
        ir = ir + 0.55 * er
    ir = hp(ir, hp_hz, 2)
    if stereo_width < 1.0:
        mid = ir.mean(axis=1, keepdims=True)
        ir = mid + (ir - mid) * stereo_width
    pd = secs(predelay)
    ir = np.concatenate([np.zeros((pd, 2)), ir], axis=0)
    ir /= np.sqrt(np.sum(ir ** 2) / 2.0 + 1e-12)
    _IR_CACHE[key] = ir
    return ir


def reverb(x, t60=1.4, predelay=0.012, damp_hz=6000.0, seed=1, size="hall", hp_hz=180.0,
           tail=True, low_t60_mult=1.15, stereo_width=1.0):
    """Convolution reverb, returns stereo wet signal only (unit-energy IR)."""
    ir = make_ir(t60, predelay, damp_hz, low_t60_mult, seed, size, True, hp_hz, 1.0, stereo_width)
    xs = stereo(x)
    out = np.stack([signal.fftconvolve(xs[:, 0], ir[:, 0]), signal.fftconvolve(xs[:, 1], ir[:, 1])], axis=1)
    return out if tail else out[: len(xs)]


def chorus(x, rate=0.6, depth_ms=3.0, base_ms=12.0, mix=0.5, voices=2, seed=0):
    """Stereo chorus via modulated fractional delays (linear interpolation)."""
    xs = stereo(x)
    n = len(xs)
    r = rng(seed)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    idx = np.arange(n, dtype=float)
    for ch in range(2):
        acc = np.zeros(n)
        for v in range(voices):
            ph = r.uniform(0, TWO_PI)
            rt = rate * (1.0 + 0.23 * v) * (1.0 + 0.07 * ch)
            d = (base_ms + depth_ms * np.sin(TWO_PI * rt * t + ph)) * SR / 1000.0
            pos = idx - d
            acc += np.interp(pos, idx, xs[:, ch], left=0.0)
        out[:, ch] = acc / voices
    return (1.0 - mix) * xs + mix * out


def pan(x, p=0.0):
    """Constant-power pan of a mono signal, p in -1..1. Returns stereo."""
    a = (p + 1.0) * np.pi / 4.0
    m = mono(x)
    return np.stack([m * np.cos(a), m * np.sin(a)], axis=1) * np.sqrt(2.0) * 0.7071


def width(x, w=1.0):
    xs = stereo(x)
    mid = xs.mean(axis=1, keepdims=True)
    return mid + (xs - mid) * w


def haas(x, ms=12.0, side=1, level=0.7):
    m = mono(x)
    d = secs(ms / 1000.0)
    delayed = np.concatenate([np.zeros(d), m])[: len(m)] * level
    return np.stack([m, delayed], axis=1) if side > 0 else np.stack([delayed, m], axis=1)


def doppler_resample(x, ratio_env):
    """Resample x with a time-varying playback rate (ratio_env per output
    sample). Used for pitch bends on rendered audio."""
    pos = np.cumsum(np.asarray(ratio_env, dtype=float))
    pos -= pos[0]
    pos = pos[pos < len(x) - 1]
    return np.interp(pos, np.arange(len(x)), x)


def resample_pitch(x, semitones):
    """Change pitch and duration together (tape-speed style)."""
    ratio = 2.0 ** (semitones / 12.0)
    n_out = int(round(len(x) / ratio))
    if n_out < 2:
        return x
    # band-limited polyphase resampling
    from fractions import Fraction
    fr = Fraction(1.0 / ratio).limit_denominator(200)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)


def wrap_tail(x, n_loop):
    """Fold everything after n_loop back onto the start (periodic steady state
    of any linear effect tail)."""
    x = np.asarray(x, dtype=float)
    if len(x) <= n_loop:
        return pad_to(x, n_loop)
    out = x[:n_loop].copy()
    rest = x[n_loop:]
    while len(rest) > 0:
        seg = rest[:n_loop]
        out[: len(seg)] += seg
        rest = rest[n_loop:]
    return out


def periodic_process(x, fn, guard_s=3.0):
    """Run a (possibly non-linear, stateful) processor over a loop so that its
    state is in periodic steady state: prepend/append wrapped guards."""
    n = len(x)
    g = min(n, secs(guard_s))
    ext = np.concatenate([x[n - g:], x, x[:g]], axis=0)
    y = fn(ext)
    return y[g: g + n]


def loop_with_guards(x, guard_s=0.25):
    """[last guard][loop][first guard] layout used for seamless MP3 loops."""
    g = secs(guard_s)
    return np.concatenate([x[len(x) - g:], x, x[:g]], axis=0)
