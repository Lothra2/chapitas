"""Fish Audio text-to-speech client with an on-disk cache and a spend ledger.

* Requests go through the session's network proxy, which adds the credential;
  no API key is ever read or sent from here.
* Every synthesised take is cached in tools/audio/tts_cache/ (raw MP3 from the
  API + index.json).  Rebuilding from the cache costs nothing and needs no
  network.
* ledger.json records every network request (bytes of text, model, cost) so
  the total spend is auditable.  s3-pro is billed per UTF-8 byte of `text`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time

from . import aio

CACHE_DIR = os.path.join(aio.HERE, "tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
INDEX = os.path.join(CACHE_DIR, "index.json")
LEDGER = os.path.join(CACHE_DIR, "ledger.json")
API = "https://api.fish.audio"
USD_PER_BYTE = {"s3-pro": 15.0 / 1e6, "s3-pro-free": 0.0}
HARD_LIMIT_USD = 0.80          # set by the project lead
SOFT_STOP_USD = 0.70           # this client refuses paid requests beyond this

_lock = threading.Lock()


def _load(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def spent_usd():
    return float(sum(r.get("cost_usd", 0.0) for r in _load(LEDGER, [])))


def key_of(text, voice_id, model, take):
    h = hashlib.sha1(json.dumps([model, voice_id, text, int(take)], ensure_ascii=False).encode("utf-8")).hexdigest()
    return h[:20]


def cached(text, voice_id, model="s3-pro", take=1):
    k = key_of(text, voice_id, model, take)
    p = os.path.join(CACHE_DIR, k + ".mp3")
    return p if os.path.exists(p) and os.path.getsize(p) > 500 else None


def wallet():
    p = subprocess.run(["curl", "-sS", "--max-time", "30", f"{API}/wallet/self/api-credit"], capture_output=True, text=True)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"error": p.stdout[:200] + p.stderr[:200]}


def voice_info(voice_id):
    p = subprocess.run(["curl", "-sS", "--max-time", "30", f"{API}/model/{voice_id}"], capture_output=True, text=True)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {"error": p.stdout[:200] + p.stderr[:200]}


def tts(text, voice_id, model="s3-pro", take=1, offline=False, retries=4):
    """Returns the path of the raw take (cached). Raises on failure."""
    k = key_of(text, voice_id, model, take)
    out = os.path.join(CACHE_DIR, k + ".mp3")
    if os.path.exists(out) and os.path.getsize(out) > 500:
        return out
    if offline:
        raise FileNotFoundError(f"TTS take not in cache (offline build): {text!r} voice={voice_id} model={model} take={take}")
    nbytes = len(text.encode("utf-8"))
    cost = nbytes * USD_PER_BYTE.get(model, 15.0 / 1e6)
    with _lock:
        if cost > 0 and spent_usd() + cost > SOFT_STOP_USD:
            raise RuntimeError("TTS spend guard reached; refusing further paid requests")
    body = json.dumps({"text": text, "reference_id": voice_id, "format": "mp3", "mp3_bitrate": 192, "sample_rate": 44100,
                       "latency": "normal", "normalize": True, "language": "es"}, ensure_ascii=False)
    tmp = out + ".part"
    err = ""
    for attempt in range(retries):
        p = subprocess.run(["curl", "-sS", "--max-time", "120", "-X", "POST", f"{API}/v1/tts",
                            "-H", "Content-Type: application/json", "-H", f"model: {model}",
                            "--data-binary", body, "-o", tmp, "-w", "%{http_code}"], capture_output=True, text=True)
        code = p.stdout.strip()[-3:]
        if code == "200" and os.path.exists(tmp) and os.path.getsize(tmp) > 500:
            os.replace(tmp, out)
            with _lock:
                led = _load(LEDGER, [])
                led.append({"key": k, "model": model, "voice": voice_id, "take": take, "text": text, "bytes": nbytes,
                            "cost_usd": round(cost, 8), "ok": True})
                aio.save_json(LEDGER, led)
                idx = _load(INDEX, {})
                idx[k] = {"text": text, "voice": voice_id, "model": model, "take": take, "file": k + ".mp3"}
                aio.save_json(INDEX, idx)
            return out
        try:
            err = open(tmp, "rb").read(300).decode("utf-8", "replace") if os.path.exists(tmp) else p.stderr[:300]
        except Exception:
            err = p.stderr[:300]
        if os.path.exists(tmp):
            os.unlink(tmp)
        if code in ("429", "500", "502", "503", "504", "000"):
            time.sleep(2.0 * (attempt + 1) ** 2)
            continue
        break   # 4xx: do not retry (403/407 from the proxy must not be retried either)
    with _lock:
        led = _load(LEDGER, [])
        led.append({"key": k, "model": model, "voice": voice_id, "take": take, "text": text, "bytes": nbytes,
                    "cost_usd": 0.0, "ok": False, "error": f"http {code}: {err[:160]}"})
        aio.save_json(LEDGER, led)
    raise RuntimeError(f"TTS failed (http {code}): {err[:200]}")
