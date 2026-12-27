"""Genera las canciones de la rocola con ACE-Step 1.5 XL Turbo (licencia MIT) en el procesador.

  python genera.py <carpeta del modelo> <salida> <cancion> <semilla> [semilla...]   [--seg N]

Escribe <salida>/<cancion>_<semilla>.wav a 48 kHz en estereo. Los pesos no van en el
repositorio: huggingface.co/ACE-Music/acestep-v15-xl-turbo-diffusers (solo safetensors).
"""
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from diffusers import AceStepPipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canciones import CANCIONES
from temas import TEMAS

args = [a for a in sys.argv[1:] if not a.startswith("--")]
modelo, salida, cual, *semillas = args
seg = None
if "--seg" in sys.argv:
    seg = float(sys.argv[sys.argv.index("--seg") + 1])
    semillas = [s for s in semillas if s != sys.argv[sys.argv.index("--seg") + 1]]
torch.set_num_threads(int(os.environ.get("HILOS", "4")))
os.makedirs(salida, exist_ok=True)
t0 = time.time()
pipe = AceStepPipeline.from_pretrained(modelo, torch_dtype=torch.bfloat16)
pipe.vae.to(torch.float32)
pipe.vae.enable_tiling()
pipe.set_progress_bar_config(disable=True)
print(f"cargado en {time.time() - t0:.0f} s", flush=True)

for nombre in cual.split(","):
    c = CANCIONES.get(nombre) or TEMAS[nombre]
    letra = c["letra"]
    for a, b in c.get("pronuncia", {}).items():
        letra = letra.replace(a, b)
    for s in semillas:
        out = os.path.join(salida, f"{nombre}_{s}.wav")
        if os.path.exists(out):
            continue
        t0 = time.time()
        marca = [t0]

        def paso(p, i, t, kw):
            print(f"  paso {i + 1} {time.time() - marca[0]:.1f} s", flush=True)
            marca[0] = time.time()
            return {}

        with torch.inference_mode():
            lat = pipe(prompt=c["pide"], lyrics=letra, audio_duration=float(seg or c["seg"]), vocal_language="es",
                       num_inference_steps=8, shift=3.0, bpm=c["bpm"], keyscale=c["tono"], timesignature=c.get("compas", "4"),
                       generator=torch.Generator("cpu").manual_seed(int(s)), output_type="latent",
                       callback_on_step_end=paso).audios
            t1 = time.time()
            if lat.shape[1] != pipe.vae.config.decoder_input_channels:
                lat = lat.transpose(1, 2)
            np.save(out.replace(".wav", ".npy"), lat.float().cpu().numpy())
            wav = pipe.vae.decode(lat.float()).sample[0]
        x = wav.float().cpu().numpy().T
        x = x / max(1e-6, float(np.abs(x).max())) * 0.97
        sf.write(out, x, pipe.sample_rate, subtype="PCM_16")
        print(f"{nombre} {s}: {x.shape[0] / pipe.sample_rate:.1f} s de musica, difusion {t1 - t0:.0f} s, audio {time.time() - t1:.0f} s", flush=True)
