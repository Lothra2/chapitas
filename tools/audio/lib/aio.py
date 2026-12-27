"""Audio file I/O, MP3 encoding and loudness measurement (ffmpeg)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from .dsp import SR, db2lin, stereo, mono

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(ROOT, "public", "assets", "audio")
WAV_DIR = os.path.join(HERE, "wav")
ANA_DIR = os.path.join(HERE, "analysis")
STEM_DIR = os.path.join(HERE, "stems")      # music stems are kept out of the shipped payload
for _d in (OUT_DIR, WAV_DIR, ANA_DIR, STEM_DIR):
    os.makedirs(_d, exist_ok=True)

# Shipped-payload encoding policy (whole public/assets/audio budget: 14 MB)
MUSIC_KBPS = 128        # stereo
AMBIENCE_KBPS = 128     # stereo
SFX_KBPS_BRIGHT = 96    # mono, metallic / wide-band material
SFX_KBPS = 80           # mono
VOICE_KBPS = 64         # mono speech


def write_wav(path, x, subtype="PCM_24"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(x, -1.0, 1.0), SR, subtype=subtype)


def read_audio(path, sr=SR, channels=None):
    """Decode any file with ffmpeg to float array at sr."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr)]
    if channels:
        cmd += ["-ac", str(channels)]
    cmd += ["-"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=channels", "-of", "csv=p=0", path], capture_output=True, text=True)
    ch = channels or int(probe.stdout.strip().split(",")[0] or 1)
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    return x.reshape(-1, ch) if ch > 1 else x


def encode_mp3(x, out_path, bitrate=128, channels=None):
    """Encode float array to CBR MP3 (libmp3lame, 44.1 kHz). The array is
    dithered to 24-bit WAV first; mono arrays give mono files."""
    x = np.asarray(x, dtype=float)
    if channels == 1:
        x = mono(x)
    elif channels == 2:
        x = stereo(x)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp = tf.name
    try:
        sf.write(tmp, np.clip(x, -1.0, 1.0), SR, subtype="PCM_24")
        ch = 1 if x.ndim == 1 else 2
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", tmp, "-codec:a", "libmp3lame", "-b:a", f"{bitrate}k",
               "-ar", str(SR), "-ac", str(ch), "-map_metadata", "-1", "-id3v2_version", "0",
               "-write_xing", "1", "-fflags", "+bitexact", "-flags:a", "+bitexact", out_path]
        subprocess.run(cmd, check=True)
    finally:
        os.unlink(tmp)
    return out_path


def measure(path_or_array):
    """Integrated loudness (LUFS), true peak (dBTP), LRA via ffmpeg ebur128."""
    tmp = None
    path = path_or_array
    if not isinstance(path_or_array, str):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = tf.name
        sf.write(tmp, np.clip(path_or_array, -1.0, 1.0), SR, subtype="FLOAT")
        path = tmp
    try:
        p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-filter_complex",
                            "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], capture_output=True, text=True)
        txt = p.stderr
        tail = txt[txt.rfind("Summary:"):]
        def grab(pat):
            m = re.search(pat, tail)
            return float(m.group(1)) if m else float("nan")
        res = {
            "lufs": grab(r"I:\s+(-?[\d.]+|-?inf)\s+LUFS"),
            "lra": grab(r"LRA:\s+(-?[\d.]+)\s+LU"),
            "true_peak": grab(r"Peak:\s+(-?[\d.]+|-?inf)\s+dBFS"),
        }
    finally:
        if tmp:
            os.unlink(tmp)
    return res


def duration_of(path) -> float:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(p.stdout.strip())


def loudness_gain_for(x, target_lufs):
    """Linear gain to bring array to target integrated loudness."""
    m = measure(x)
    if not np.isfinite(m["lufs"]):
        return 1.0
    return float(db2lin(target_lufs - m["lufs"]))


def save_json(path, obj):
    """Atomic write (temp file + rename) so readers never see a partial file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)
