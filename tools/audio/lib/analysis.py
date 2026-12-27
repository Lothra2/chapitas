"""Measurement and plots: log-frequency spectrograms, waveforms, loop seams,
band-energy balance, onset grids and SFX contact sheets."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .dsp import SR, mono, stereo, lin2db

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("lowmid", 250, 2000), ("highmid", 2000, 6000), ("high", 6000, 20000)]


def stft_db(x, nfft=4096, hop=None):
    x = mono(x)
    hop = hop or nfft // 4
    f, t, Z = signal.stft(x, fs=SR, nperseg=nfft, noverlap=nfft - hop, window="hann", padded=True, boundary="zeros")
    return f, t, lin2db(np.abs(Z) + 1e-9)


def log_spectrogram(ax, x, fmin=20.0, fmax=20000.0, nfft=4096, hop=None, vmin=-90, vmax=-10, title=None, cmap="magma"):
    f, t, S = stft_db(x, nfft, hop)
    m = (f >= fmin * 0.9) & (f <= fmax)
    ax.pcolormesh(t, f[m], S[m], shading="auto", vmin=vmin, vmax=vmax, cmap=cmap, rasterized=True)
    ax.set_yscale("log")
    ax.set_ylim(fmin, fmax)
    ticks = [t_ for t_ in (30, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000) if fmin <= t_ <= fmax]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t_) if t_ < 1000 else f"{t_ // 1000}k" for t_ in ticks], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    if title:
        ax.set_title(title, fontsize=8, loc="left")


def plot_music(x, path, title, bpm=None, bars=None, loop_offset=0.0, sections=None):
    """Full-length log spectrogram + waveform with bar grid / section labels."""
    xs = stereo(x)
    dur = len(xs) / SR
    fig, axes = plt.subplots(3, 1, figsize=(18, 9.5), gridspec_kw={"height_ratios": [3.2, 1.0, 1.0]}, constrained_layout=True)
    log_spectrogram(axes[0], xs, nfft=8192, hop=2048, title=f"{title} — log spectrogram (mono sum), dB")
    tt = np.arange(len(xs)) / SR
    step = max(1, len(xs) // 6000)
    # envelope waveform (min/max per pixel column)
    for ax, ch, name in ((axes[1], 0, "L"), (axes[2], 1, "R")):
        seg = xs[: len(xs) // step * step, ch].reshape(-1, step)
        ax.fill_between(tt[::step][: len(seg)], seg.min(axis=1), seg.max(axis=1), color="#1f5fa8", lw=0)
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(1.0, color="r", lw=0.5)
        ax.axhline(-1.0, color="r", lw=0.5)
        ax.set_ylabel(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, dur)
    axes[0].set_xlim(0, dur)
    if bpm and bars:
        bar_len = 240.0 / bpm
        for b in range(bars + 1):
            tb = loop_offset + b * bar_len
            for ax in axes:
                ax.axvline(tb, color="w" if ax is axes[0] else "k", lw=0.9 if b % 8 == 0 else 0.25, alpha=0.8 if b % 8 == 0 else 0.35)
        if sections:
            for b0, name in sections:
                axes[0].text(loop_offset + b0 * bar_len + 0.1, 15000, name, color="w", fontsize=8, va="top")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_bars_zoom(x, path, title, bpm, bar_start, n_bars=2, loop_offset=0.0):
    """Zoomed spectrogram of a few bars with a 16th-note grid, to check that
    kick/snare onsets sit where the pattern says."""
    bar_len = 240.0 / bpm
    t0 = loop_offset + bar_start * bar_len
    a, b = int(t0 * SR), int((t0 + n_bars * bar_len) * SR)
    seg = mono(x)[a:b]
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
    log_spectrogram(axes[0], seg, nfft=1024, hop=128, title=f"{title} — bars {bar_start + 1}..{bar_start + n_bars}, 16th grid")
    tt = np.arange(len(seg)) / SR
    axes[1].plot(tt, seg, lw=0.4, color="#1f5fa8")
    axes[1].set_xlim(0, n_bars * bar_len)
    axes[0].set_xlim(0, n_bars * bar_len)
    for s in range(16 * n_bars + 1):
        ts = s * bar_len / 16.0
        for ax in axes:
            ax.axvline(ts, color="w" if ax is axes[0] else "k", lw=1.0 if s % 4 == 0 else 0.3, alpha=0.9 if s % 4 == 0 else 0.5)
        if s < 16 * n_bars:
            axes[0].text(ts + 0.004, 17000, str(s % 16), color="w", fontsize=7, va="top")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_seam(x_guarded, path, title, loop_start_s, loop_end_s, span_ms=50.0):
    """Plot the loop seam: last span of the loop followed by the first span
    (what the player hears at the wrap), plus the raw file around both cuts."""
    xs = stereo(x_guarded)
    a, b = int(round(loop_start_s * SR)), int(round(loop_end_s * SR))
    h = int(span_ms / 1000.0 * SR)
    wrap = np.concatenate([xs[b - h:b], xs[a:a + h]], axis=0)
    cont = xs[b - h:b + h]  # the file continues identically past the loop end
    fig, axes = plt.subplots(3, 1, figsize=(14, 7.5), constrained_layout=True)
    t = (np.arange(2 * h) - h) / SR * 1000.0
    axes[0].plot(t, wrap[:, 0], lw=0.7, label="L")
    axes[0].plot(t, wrap[:, 1], lw=0.7, label="R", alpha=0.7)
    axes[0].axvline(0, color="r", lw=0.8)
    axes[0].set_title(f"{title} — wrap: [end-{span_ms:.0f}ms .. end] + [start .. start+{span_ms:.0f}ms]", fontsize=9, loc="left")
    axes[0].legend(fontsize=7)
    axes[1].plot(t, cont[:, 0], lw=0.7)
    axes[1].plot(t, cont[:, 1], lw=0.7, alpha=0.7)
    axes[1].axvline(0, color="r", lw=0.8)
    axes[1].set_title("file continuing through loop end (guard) — must look identical to the wrap", fontsize=9, loc="left")
    d = wrap - cont
    axes[2].plot(t, d[:, 0], lw=0.7)
    axes[2].plot(t, d[:, 1], lw=0.7, alpha=0.7)
    axes[2].set_title(f"difference wrap - continuation (max |d| = {np.max(np.abs(d)):.5f})", fontsize=9, loc="left")
    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.set_xlabel("ms from seam", fontsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return float(np.max(np.abs(d)))


def band_shares(x, bands=BANDS):
    """Energy share (%) per band from the long-term power spectrum."""
    m = mono(x)
    f, P = signal.welch(m, fs=SR, nperseg=16384, noverlap=8192)
    tot = np.sum(P[(f >= 20) & (f < 20000)]) + 1e-30
    out = {}
    for name, lo, hi in bands:
        sel = (f >= lo) & (f < hi)
        out[name] = float(100.0 * np.sum(P[sel]) / tot)
    sel = f < 30
    out["below30"] = float(100.0 * np.sum(P[sel]) / tot)
    return out


def third_octave_levels(x, lo=25.0, hi=16000.0):
    """Third-octave band levels (dB, relative to the total) of the long-term spectrum."""
    m = mono(x)
    f, P = signal.welch(m, fs=SR, nperseg=32768, noverlap=16384)
    n = int(np.floor(np.log2(hi / lo) * 3)) + 1
    centers = lo * 2.0 ** (np.arange(n) / 3.0)
    tot = np.sum(P[(f >= 20) & (f < 20000)]) + 1e-30
    lev = []
    for c in centers:
        sel = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        lev.append(10 * np.log10(np.sum(P[sel]) / tot + 1e-30))
    return centers, np.array(lev)


def plot_ltas(items, path, title):
    """Third-octave long-term spectra of several signals on one chart, with a
    reference corridor typical of commercial urban masters (see notes in
    build report): -2 dB/oct in band level from 100 Hz to 4 kHz, about
    -5 dB/oct above, and a +6..12 dB shelf below 100 Hz."""
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    fr = np.array([31.5, 63, 100, 250, 1000, 4000, 8000, 16000])
    ref = np.array([-14.0, -6.0, -9.0, -11.6, -15.6, -19.6, -24.6, -31.6])
    ax.fill_between(fr, ref - 4, ref + 4, color="#bbbbbb", alpha=0.5, label="reference corridor (urban masters)")
    for name, x in items:
        c, l = third_octave_levels(x)
        ax.plot(c, l, marker="o", ms=3, lw=1.4, label=name)
    ax.set_xscale("log")
    ax.set_xticks([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ax.set_xticklabels(["31", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"])
    ax.set_ylim(-60, 0)
    ax.set_ylabel("third-octave level re total (dB)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10, loc="left")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def spectral_tilt_db_per_oct(x, lo=100.0, hi=10000.0):
    """Slope of the long-term spectrum in third-octave bands (dB/octave)."""
    m = mono(x)
    f, P = signal.welch(m, fs=SR, nperseg=16384, noverlap=8192)
    centers = lo * 2.0 ** (np.arange(0, np.log2(hi / lo) * 3 + 1) / 3.0)
    lev = []
    for c in centers:
        sel = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        lev.append(10 * np.log10(np.sum(P[sel]) + 1e-20))
    slope = np.polyfit(np.log2(centers), np.array(lev), 1)[0]
    return float(slope)


def onset_strength(x, lo, hi, hop=64):
    """Half-wave rectified energy flux in a band (for grid checks)."""
    from .dsp import bp
    y = bp(mono(x), lo, hi, 4)
    e = np.sqrt(signal.convolve(y * y, np.ones(hop) / hop, mode="same"))[::hop]
    d = np.diff(lin2db(e + 1e-6), prepend=lin2db(e[0] + 1e-6))
    return np.maximum(d, 0.0), hop / SR


def grid_check(x, bpm, bars, loop_offset, lo, hi, expected_steps, bar_range=None, tol_ms=18.0):
    """Find onsets in a band and report how they fall on the 16th grid.
    Returns dict with hit rate on expected steps and histogram of onset steps."""
    o, dt = onset_strength(x, lo, hi)
    thr = np.percentile(o, 99.0) * 0.35
    pk, _ = signal.find_peaks(o, height=max(thr, 3.0), distance=int(0.05 / dt))
    times = pk * dt - loop_offset
    bar_len = 240.0 / bpm
    step_len = bar_len / 16.0
    hist = np.zeros(16, dtype=int)
    devs = []
    b0, b1 = bar_range if bar_range else (0, bars)
    for tm in times:
        if tm < b0 * bar_len - 0.01 or tm >= b1 * bar_len:
            continue
        s = tm / step_len
        k = int(round(s))
        dev = (s - k) * step_len * 1000.0
        if abs(dev) <= tol_ms:
            hist[k % 16] += 1
            devs.append(dev)
    nb = b1 - b0
    exp = {int(s): int(hist[int(s)]) for s in expected_steps}
    return {"bars": nb, "hist": hist.tolist(), "expected_hits": exp,
            "mean_dev_ms": float(np.mean(devs)) if devs else None,
            "std_dev_ms": float(np.std(devs)) if devs else None}


def contact_sheet(items, path, title, fmin=100.0, fmax=20000.0, cols=4, nfft=512, hop=32, vmin=-100, vmax=-15):
    """items: list of (name, array). One small log spectrogram + waveform per item."""
    n = len(items)
    cols = min(cols, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(4.6 * cols, 3.3 * rows),
                             gridspec_kw={"height_ratios": [3, 1] * rows}, constrained_layout=True, squeeze=False)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax_s, ax_w = axes[2 * r][c], axes[2 * r + 1][c]
        if i >= n:
            ax_s.axis("off")
            ax_w.axis("off")
            continue
        name, x = items[i]
        m = mono(x)
        pad = np.concatenate([np.zeros(nfft // 2), m, np.zeros(nfft // 2)])
        log_spectrogram(ax_s, pad, fmin=fmin, fmax=fmax, nfft=nfft, hop=hop, vmin=vmin, vmax=vmax,
                        title=f"{name}  {len(m) / SR * 1000:.0f} ms  pk {lin2db(np.max(np.abs(m)) + 1e-9):.1f} dB")
        tt = np.arange(len(m)) / SR
        ax_w.plot(tt, m, lw=0.4, color="#1f5fa8")
        ax_w.set_xlim(0, max(len(m), 1) / SR)
        ax_w.set_ylim(-1.05, 1.05)
        ax_w.tick_params(labelsize=6)
        ax_s.set_xlim(0, (len(m) + nfft) / SR)
        ax_s.set_xticks([])
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def describe(x, name=""):
    """Numeric summary of a short sound: duration, peak, DC, centroid, edges."""
    m = mono(x)
    n = len(m)
    spec = np.abs(np.fft.rfft(m * np.hanning(n))) if n > 16 else np.array([0.0])
    f = np.fft.rfftfreq(n, 1 / SR) if n > 16 else np.array([0.0])
    p = spec ** 2
    cen = float(np.sum(f * p) / (np.sum(p) + 1e-20))
    cum = np.cumsum(p) / (np.sum(p) + 1e-20)
    f10 = float(f[np.searchsorted(cum, 0.10)]) if n > 16 else 0.0
    f90 = float(f[min(len(f) - 1, np.searchsorted(cum, 0.90))]) if n > 16 else 0.0
    e = np.cumsum(m ** 2) / (np.sum(m ** 2) + 1e-20)
    t90 = float(np.searchsorted(e, 0.90) / SR)
    return {
        "name": name,
        "dur_ms": round(n / SR * 1000, 1),
        "peak_db": round(float(lin2db(np.max(np.abs(m)) + 1e-12)), 2),
        "rms_db": round(float(lin2db(np.sqrt(np.mean(m ** 2)) + 1e-12)), 2),
        "dc": round(float(np.mean(m)), 6),
        "first": round(float(abs(m[0])), 5),
        "last": round(float(abs(m[-1])), 5),
        "centroid_hz": round(cen),
        "f10_hz": round(f10),
        "f90_hz": round(f90),
        "t90_ms": round(t90 * 1000, 1),
    }


NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def chroma_segments(x, bpm, bars, offset=0.0, div=1, fmin=95.0, fmax=1100.0):
    """Pitch-class energy per bar (or per 1/div bar).  Used to check that the
    rendered harmony is what was written (catches wrong octaves/transpositions,
    tuning errors and clashing parts).  Returns array [bars*div, 12] (rows sum to 1)."""
    m = mono(x)
    bar_n = 240.0 / bpm * SR / div
    out = []
    for k in range(bars * div):
        a = int(round(offset * SR + k * bar_n))
        b = int(round(offset * SR + (k + 1) * bar_n))
        seg = m[a:b]
        if len(seg) < 256:
            out.append(np.zeros(12))
            continue
        w = np.hanning(len(seg))
        P = np.abs(np.fft.rfft(seg * w)) ** 2
        f = np.fft.rfftfreq(len(seg), 1.0 / SR)
        sel = (f >= fmin) & (f <= fmax)
        midi = 69.0 + 12.0 * np.log2(f[sel] / 440.0)
        near = np.round(midi)
        ok = np.abs(midi - near) < 0.35      # ignore energy between semitones
        pc = (near[ok].astype(int)) % 12
        c = np.bincount(pc, weights=P[sel][ok], minlength=12)
        out.append(c / (c.sum() + 1e-30))
    return np.array(out)


def chroma_report(x, bpm, bars, offset=0.0, div=1, expected=None, top=4, fmin=95.0, fmax=1100.0, label=""):
    """Prints the strongest pitch classes per segment; `expected` = list of
    sets of note names per segment -> reports the share of energy inside the set."""
    C = chroma_segments(x, bpm, bars, offset, div, fmin, fmax)
    worst = 1.0
    lines = []
    for k, c in enumerate(C):
        order = np.argsort(c)[::-1][:top]
        txt = " ".join(f"{NOTE_NAMES[i]}:{100 * c[i]:.0f}" for i in order if c[i] > 0.03)
        inn = None
        if expected is not None:
            exp = expected[k % len(expected)]
            idx = [NOTE_NAMES.index(n) for n in exp]
            inn = float(c[idx].sum())
            if c.sum() > 0:
                worst = min(worst, inn)
        lines.append((k, txt, inn))
    if label:
        print(f"  chroma[{label}] worst in-chord share: {100 * worst:.0f}%")
    return lines, worst
