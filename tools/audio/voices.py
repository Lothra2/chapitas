"""Shouted voice lines (Fish Audio TTS, model s3-pro) for Chapitas.

  python3 voices.py              build everything (uses the cache; missing takes are requested and transcribed)
  python3 voices.py --offline    build from tts_cache/ only (no network, no cost); the takes recorded in
                                 tts_cache/selection.json are used as they are, without transcribing again
  python3 voices.py --offline --asr   same, but every take is transcribed again (needs faster-whisper)
  python3 voices.py strike bola  only these events

Speakers are four public, AI-designed library voices (no cloned people):
pana1/pana2/pana3 are the friends, narrador is the announcer/umpire.
Every clip is trimmed, level-matched and checked with a local transcription.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, fish, speech, registry, analysis
from lib.dsp import SR

MODEL = "s3-pro"
# Library metadata as returned by GET https://api.fish.audio/model/{id} on 2026-12-27 (used for CREDITS.md).
_META = {"visibility": "public", "source": "voice_design", "licensed": False, "languages": ["es"], "type": "tts"}
VOICES = {
    "pana1": {"id": "a4d0108b62ed4a05a74ed9132751860c", "name": "Ferran 2.0", "author": "Berry Oso", **_META},
    "pana2": {"id": "37eccc04983644d5af3f51baeb286f7d", "name": "Galinphy", "author": "Marcos Navarro", **_META},
    "pana3": {"id": "9dc50fac493c48c8a0ab66d3cc602a43", "name": "moto taxi", "author": "Gregorio Suarez", **_META},
    "narrador": {"id": "3f251f6dd1804c0c88993fe834d3aeb1", "name": "Locutor 1 Alex", "author": "Alexander Colmenares", **_META},
}
P1, P2, P3, NA = "pana1", "pana2", "pana3", "narrador"

D_SIG = "[shouting across the street, playful]"
D_UMP = "[shouting, loud baseball umpire call]"
D_FAN = "[shouting, excited]"
D_ANN = "[shouting, epic sports announcer]"

# event -> (display text, [spoken spellings, first is preferred], [accepted transcriptions], [(speaker, direction), ...])
LINES = {
    # ---- the owner's five signature shouts: three friends each ----
    "tomate_otra": ("¡Tómate otra!", ["¡Tómate otra!"], ["tomate otra"], [(P1, D_SIG), (P2, D_SIG), (P3, D_SIG)]),
    "llego_goleo": ("¡Llegó Goleo!", ["¡Llegó Goleo!", "¡Llegó Goléo!"], ["llego goleo"], [(P1, D_SIG), (P2, D_SIG), (P3, D_SIG)]),
    "viene_gian": ("¡Ahí viene el Gian!", ["¡Ahí viene el Yan!", "¡Ahí viene el Llan!"],
                   ["ahi viene el yan", "ahi viene el gian", "ahi viene el jan", "ahi viene el ian", "ahi viene el llan", "ay viene el yan"],
                   [(P1, D_SIG), (P2, D_SIG), (P3, D_SIG)]),
    "epa_chamo": ("¡Epaaa chamooo!", ["¡Epaaa, chamooo!", "¡Eeepaaa, chaaamooo!"], ["epa chamo"], [(P1, D_SIG), (P2, D_SIG), (P3, D_SIG)]),
    "chupalo": ("¡Chuuuúpalo!", ["¡Chuuuúpalo!", "¡Chuuuuúpalo!"], ["chupalo"],
                [(P1, "[shouting, mocking, drawn-out]"), (P2, "[shouting, mocking, drawn-out]"), (P3, "[shouting, mocking, drawn-out]")]),
    # ---- the owner's second batch of in-jokes: three friends each ----
    "guille": ("¡Se volteó Guille!", ["¡Se volteó Guille!", "¡Se volteó Guiye!"],
               ["se volteo guille", "se volteo guiye", "se volteo gille", "se volteo guiyel"],
               [(P1, "[shouting across the street, laughing]"), (P2, "[shouting across the street, laughing]"), (P3, "[shouting across the street, laughing]")]),
    "gasbarri": ("¡Llamen a Gasbarri!", ["¡Llamen a Gasbarri!", "¡Llamen a Gas-barri!"],
                 ["llamen a gasbarri", "llamen a gas barri", "llame a gasbarri", "llamen a gazbarri", "llamen agasbarri"],
                 [(P1, "[shouting, mock alarm]"), (P2, "[shouting, mock alarm]"), (P3, "[shouting, mock alarm]")]),
    "canoa": ("¿Se te moja la canoa?", ["¿Se te moja la canoa?"], ["se te moja la canoa"],
              [(P1, "[shouting, teasing, laughing]"), (P2, "[shouting, teasing, laughing]"), (P3, "[shouting, teasing, laughing]")]),
    "cancha_honor": ("¡Vamos pa' Cancha de Honor!", ["¡Vamos pa' cancha de honor!", "¡Vamos pa cancha de honor!"],
                     ["vamos pa cancha de honor", "vamos para cancha de honor", "vamos pa' cancha de honor"],
                     [(P1, "[shouting to friends, cheerful]"), (P2, "[shouting to friends, cheerful]"), (P3, "[shouting to friends, cheerful]")]),
    "parroquia": ("¡Vamos a tomar tranqui a la Parroquia!", ["¡Vamos a tomar tranqui a la Parroquia!", "¡Vamos a tomar, tranqui, a la Parroquia!"],
                  ["vamos a tomar tranqui a la parroquia", "vamos a tomar tranquila la parroquia", "vamos a tomar tranquilo a la parroquia"],
                  [(P1, "[shouting to friends, cheerful]"), (P2, "[shouting to friends, cheerful]"), (P3, "[shouting to friends, cheerful]")]),
    "si_lloras": ("¡Si tú lloras, yo lloro!", ["¡Si tú lloras, yo lloro!"], ["si tu lloras yo lloro"],
                  [(P1, "[shouting, mock crying, dramatic]"), (P2, "[shouting, mock crying, dramatic]"), (P3, "[shouting, mock crying, dramatic]")]),
    "champedro": ("¡Champedroooo!", ["¡Champedrooo!", "¡Chaampeeedrooo!"],
                  ["champedro", "chan pedro", "cham pedro", "champe dro", "champedroo", "san pedro"], [(P1, D_SIG), (P2, D_SIG), (P3, D_SIG)]),
    # ---- umpire / play calls: take 1 is always the announcer ----
    "strike": ("¡Strike!", ["¡Estrái!", "¡Estráik!", "¡Strike!"], ["estrai", "strike", "estraik", "estray", "es trai"], [(NA, D_UMP), (P3, D_FAN)]),
    "bola": ("¡Bola!", ["¡Bola!"], ["bola"], [(NA, D_UMP), (P1, D_FAN)]),
    "foul": ("¡Fao!", ["¡Fao!", "¡Fáo!", "¡Faul!"], ["fao", "fau", "foul", "faul"], [(NA, D_UMP), (P2, D_FAN)]),
    "ponche": ("¡Ponchao!", ["¡Ponchao!", "¡Ponchado!"], ["ponchao", "ponchau", "pon chau", "ponchado"], [(NA, D_UMP), (P3, "[shouting, mocking]")]),
    "out": ("¡Out!", ["¡Áut!", "¡Aut!", "¡Out!"], ["aut", "out"], [(NA, D_UMP), (P1, D_FAN)]),
    "quieto": ("¡Quieto!", ["¡Quieto!"], ["quieto"], [(NA, D_UMP), (P2, D_FAN)]),
    "hit": ("¡Jit!", ["¡Jit!", "¡Hit!"], ["jit", "hit", "git"], [(NA, D_UMP), (P3, D_FAN)]),
    "doble": ("¡Doble!", ["¡Doble!"], ["doble"], [(NA, D_UMP), (P1, D_FAN)]),
    "triple": ("¡Triple!", ["¡Triple!"], ["triple"], [(NA, D_UMP), (P2, D_FAN)]),
    "jonron": ("¡Jonrón!", ["¡Jonrón!", "¡Jonróoon!"], ["jonron", "honron", "home run", "jon ron"], [(NA, D_ANN), (P3, D_FAN)]),
    "la_boto": ("¡La botó, la botó!", ["¡La botó, la botó!"], ["la boto la boto"], [(NA, D_ANN), (P1, D_FAN)]),
    "base_bolas": ("¡Base por bolas!", ["¡Base por bolas!"], ["base por bolas"], [(NA, D_UMP), (P2, D_FAN)]),
    "carrera": ("¡Carrera!", ["¡Carrera!"], ["carrera"], [(NA, D_ANN), (P3, D_FAN)]),
    "cambio": ("¡Cambio!", ["¡Cambio!"], ["cambio"], [(NA, D_UMP), (P1, D_FAN)]),
    "play": ("¡Play!", ["¡Plei!", "¡Pléi!", "¡Play!"], ["plei", "play", "pley"], [(NA, D_UMP), (P2, D_FAN)]),
    "fin": ("¡Se acabó!", ["¡Se acabó!"], ["se acabo"], [(NA, D_ANN), (P3, D_FAN)]),
    # ---- banter from the friends ----
    "carro": ("¡Carro, carro!", ["¡Carro, carro!"], ["carro carro"], [(P1, "[shouting a warning, urgent]"), (P3, "[shouting a warning, urgent]")]),
    "dale": ("¡Dale pues!", ["¡Dale pues!"], ["dale pues"], [(P2, "[shouting, impatient]"), (P3, "[shouting, impatient]")]),
    "tirala": ("¡Tírala, vale!", ["¡Tírala, vale!"], ["tirala vale"], [(P1, "[shouting, impatient]"), (P2, "[shouting, impatient]")]),
    "batea": ("¡Batea, que es pa' hoy!", ["¡Batea, que es pa' hoy!", "¡Batea, que es pa hoy!"], ["batea que es pa hoy", "batea que es para hoy"],
              [(P3, "[shouting, teasing]"), (P1, "[shouting, teasing]")]),
    "casi": ("¡Uy, por un pelo!", ["¡Uy, por un pelo!"], ["uy por un pelo", "ui por un pelo", "huy por un pelo"],
             [(P2, "[shouting, surprised]"), (P1, "[shouting, surprised]")]),
    "batazo": ("¡Qué clase de batazo!", ["¡Qué clase de batazo!"], ["que clase de batazo"], [(P3, "[shouting, amazed]"), (P2, "[shouting, amazed]")]),
    "burla_bate": ("¡Ese no le pega ni a una piñata!", ["¡Ese no le pega ni a una piñata!"], ["ese no le pega ni a una piñata"],
                   [(P2, "[shouting, mocking]"), (P3, "[shouting, mocking]")]),
    "fria": ("¡Pásame una fría!", ["¡Pásame una fría!"], ["pasame una fria"], [(P3, "[shouting, cheerful]"), (P1, "[shouting, cheerful]")]),
    "rolin": ("¡Rolin!", ["¡Rólin!", "¡Rolin!"], ["rolin", "rolling", "roling", "rollin"], [(P1, "[shouting, urgent]"), (P2, "[shouting, urgent]")]),
    "mio": ("¡Mío, mío!", ["¡Mío, mío!"], ["mio mio"], [(P2, "[shouting, urgent]"), (P3, "[shouting, urgent]")]),
    "atrapada": ("¡La agarró!", ["¡La agarró!"], ["la agarro"], [(P1, D_FAN), (P3, D_FAN)]),
    "error": ("¡Se le cayó!", ["¡Se le cayó!"], ["se le cayo"], [(P2, "[shouting, mocking]"), (P1, "[shouting, mocking]")]),
    # ---- the two university places: the street of the parked cars and the futsal court ----
    "en_la_maleta": ("¡En la maleta!", ["¡En la maleta!"], ["en la maleta"], [(NA, D_ANN), (P1, D_FAN)]),
    "mi_carro": ("¡Epa, mi carro!", ["¡Epa, mi carro!", "¡Eeepa, mi carro!"], ["epa mi carro"],
                 [(P1, "[shouting, alarmed]"), (P2, "[shouting, alarmed]"), (P3, "[shouting, alarmed]")]),
    "corneta": ("¡La corneta, vale, la corneta!", ["¡La corneta, vale, la corneta!"], ["la corneta vale la corneta"],
                [(P1, "[shouting, mock despair]"), (P2, "[shouting, mock despair]"), (P3, "[shouting, mock despair]")]),
    "subele": ("¡Súbele volumen!", ["¡Súbele volumen!"], ["subele volumen", "sube el volumen", "subele el volumen"],
               [(P1, "[shouting to friends, cheerful]"), (P2, "[shouting to friends, cheerful]"), (P3, "[shouting to friends, cheerful]")]),
    # what the groups around the cars shout with the bottles up: parranda.py mixes the three friends into one group
    "salud": ("¡Salud!", ["¡Saluuud!", "¡Salud!"], ["salud", "salu"], [(P1, "[shouting a toast with friends, happy]"), (P2, "[shouting a toast with friends, happy]"), (P3, "[shouting a toast with friends, happy]")]),
    "pa_dentro": ("¡Arriba, abajo, al centro y pa' dentro!", ["¡Arriba, abajo, al centro y pa' dentro!", "¡Arriba, abajo, al centro, y pa dentro!"],
                  ["arriba abajo al centro y pa dentro", "arriba abajo al centro y para dentro", "arriba abajo al centro y para adentro", "arriba abajo al centro y pa adentro"],
                  [(P1, "[shouting a toast with friends, laughing]"), (P3, "[shouting a toast with friends, laughing]")]),
    "llegaron_frias": ("¡Llegaron las frías!", ["¡Llegaron las frías!"], ["llegaron las frias"],
                       [(P1, "[shouting to friends, thrilled]"), (P2, "[shouting to friends, thrilled]"), (P3, "[shouting to friends, thrilled]")]),
    "golazo": ("¡Golazo!", ["¡Golaaazo!", "¡Golazo!"], ["golazo", "golaso"], [(NA, D_ANN), (P1, D_FAN), (P3, D_FAN)]),
    "prendieron": ("¡Prendieron las luces!", ["¡Prendieron las luces!"], ["prendieron las luces"],
                   [(P2, "[shouting to friends, cheerful]"), (P3, "[shouting to friends, cheerful]")]),
    "hay_juego": ("¡Hoy hay juego en el Universitario!", ["¡Hoy hay juego en el Universitario!"], ["hoy hay juego en el universitario"],
                  [(P1, "[shouting to friends, excited]"), (P3, "[shouting to friends, excited]")]),
    # ---- pitch names, announcer ----
    "pitch_lenadora": ("¡La Leñadora!", ["¡La Leñadora!"], ["la leñadora"], [(NA, D_ANN)]),
    "pitch_polqueria": ("¡El Polquería!", ["¡El Polquería!", "¡El Pol-quería!"], ["el polqueria", "el polkeria", "el pol queria"], [(NA, D_ANN)]),
    "pitch_guajiro": ("¡Guajiro Salvaje!", ["¡Guajiro Salvaje!"], ["guajiro salvaje"], [(NA, D_ANN)]),
    "pitch_polinizame": ("¡Polinízame!", ["¡Polinízame!"], ["polinizame"], [(NA, D_ANN)]),
    "pitch_subeero": ("¡El Subeeeero!", ["¡El Subeeeero!", "¡El Subeeero!"], ["el subero", "el suvero", "el sube ero"], [(NA, D_ANN)]),
    "pitch_goldo": ("¡El Goldo!", ["¡El Goldo!"], ["el goldo", "el gordo"], [(NA, D_ANN)]),
    "pitch_sifrino": ("¡Sifrino de Bellomonte!", ["¡Sifrino de Bellomonte!", "¡Sifrino de Bello Monte!"],
                      ["sifrino de bellomonte", "sifrino de bello monte"], [(NA, D_ANN)]),
    "pitch_ponsigue": ("¡Ponsigué!", ["¡Ponsigué!"], ["ponsigue", "pon sigue"], [(NA, D_ANN)]),
    "pitch_flamenco": ("¡Reggaetón con Flamenco!", ["¡Reguetón con Flamenco!", "¡Reggaetón con Flamenco!"],
                       ["regueton con flamenco", "reggaeton con flamenco", "reggaeton con flamenco"], [(NA, D_ANN)]),
    "pitch_pelicano": ("¡El Pelícano de Nieto!", ["¡El Pelícano de Nieto!"], ["el pelicano de nieto"], [(NA, D_ANN)]),
    "pitch_mango": ("¡Mango Bajito!", ["¡Mango Bajito!"], ["mango bajito"], [(NA, D_ANN)]),
    "pitch_camionetica": ("¡La Camionetica!", ["¡La Camionetica!"], ["la camionetica"], [(NA, D_ANN)]),
    "pitch_teleferico": ("¡El Teleférico!", ["¡El Teleférico!"], ["el teleferico"], [(NA, D_ANN)]),
    "pitch_guarapita": ("¡La Guarapita!", ["¡La Guarapita!"], ["la guarapita"], [(NA, D_ANN)]),
}
SIGNATURE = ("tomate_otra", "llego_goleo", "viene_gian", "epa_chamo", "chupalo",
             "guille", "gasbarri", "canoa", "cancha_honor", "parroquia", "si_lloras", "champedro")
# very short calls: ASR is unreliable on sub-second shouts, so these need BOTH local models to agree
STRICT = ("strike", "out", "foul", "hit", "play", "bola", "ponche")
PASS = 0.72
MAX_REQ_PER_SLOT = 4


def attempts(event):
    """Ordered (spelling, take) attempts for a slot."""
    spell = LINES[event][1]
    if event in STRICT:
        out = [(spell[0], 1), (spell[0], 2), (spell[0], 3)] + [(sp, 1) for sp in spell[1:]]
        return out[:5]
    out = [(spell[0], 1), (spell[0], 2)]
    for sp in spell[1:]:
        out.append((sp, 1))
    out.append((spell[0], 3))
    return out[:MAX_REQ_PER_SLOT]


def evaluate(path, accepted, strict=False):
    x = speech.load(path)
    heard = speech.transcribe(path, "small")
    sim = speech.similarity(heard, accepted)
    model_used = "small"
    if strict:
        heard2 = speech.transcribe(path, "medium")
        sim2 = speech.similarity(heard2, accepted)
        heard, sim, model_used = f"{heard} / {heard2}", min(sim, sim2), "small+medium"
    elif sim < PASS:                     # second opinion from the larger model
        heard2 = speech.transcribe(path, "medium")
        sim2 = speech.similarity(heard2, accepted)
        if sim2 > sim:
            heard, sim, model_used = heard2, sim2, "medium"
    st = speech.stats(speech.trim(x))
    return {"heard": heard, "sim": round(float(sim), 3), "asr": model_used, **st}


SELECTION = os.path.join(fish.CACHE_DIR, "selection.json")


def load_selection():
    if os.path.exists(SELECTION):
        with open(SELECTION, encoding="utf-8") as f:
            return json.load(f)
    return {}


def build_slot(event, slot_i, speaker, direction, offline=False, min_takes=1, selection=None):
    text, spellings, accepted, _ = LINES[event]
    vid = VOICES[speaker]["id"]
    tried = []
    best = None
    sel = (selection or {}).get(f"{event}/{slot_i}")
    if sel and sel.get("speaker") == speaker and os.path.exists(os.path.join(fish.CACHE_DIR, sel["file"])):
        best = dict(sel, path=os.path.join(fish.CACHE_DIR, sel["file"]))
        return {"event": event, "slot": slot_i, "speaker": speaker, "text": text, "best": best,
                "tried": [best] * int(sel.get("requests", 1))}
    for n, (sp, take) in enumerate(attempts(event)):
        sent = f"{direction} {sp}"
        try:
            path = fish.tts(sent, vid, model=MODEL, take=take, offline=offline)
        except FileNotFoundError:
            continue
        except Exception as e:           # network / API failure: keep what we have
            tried.append({"sent": sent, "take": take, "error": str(e)[:200]})
            break
        ev = evaluate(path, accepted, strict=event in STRICT)
        ev.update({"sent": sent, "take": take, "path": path})
        tried.append(ev)
        best = max(tried, key=lambda e: (e["sim"] >= PASS, round(e["sim"], 1), e["effort_db"]))
        if best["sim"] >= PASS and n + 1 >= min_takes:
            break
    return {"event": event, "slot": slot_i, "speaker": speaker, "text": text, "best": best, "tried": tried}


def export_event(event, slots):
    text = LINES[event][0]
    files, durs, speakers, checks = [], [], [], []
    for s in slots:
        if not s["best"]:
            continue
        x = speech.load(s["best"]["path"])
        y = speech.street_shout(x)
        name = f"voz_{event}_{s['speaker']}_{len(files) + 1}.mp3"
        aio.encode_mp3(y, os.path.join(aio.OUT_DIR, name), bitrate=aio.VOICE_KBPS, channels=1)
        aio.write_wav(os.path.join(aio.WAV_DIR, name.replace(".mp3", ".wav")), y)
        files.append(name)
        durs.append(round(len(y) / SR, 3))
        speakers.append(s["speaker"])
        lead = int(np.argmax(np.abs(y) > 0.05 * np.max(np.abs(y)))) / SR * 1000.0
        checks.append({"file": name, "speaker": s["speaker"], "sent": s["best"]["sent"], "heard": s["best"]["heard"],
                       "sim": s["best"]["sim"], "ok": bool(s["best"]["sim"] >= PASS), "asr": s["best"]["asr"],
                       "requests": len(s["tried"]), "dur": durs[-1], "lead_ms": round(lead, 1),
                       "f0_med": s["best"]["f0_med"], "effort_db": s["best"]["effort_db"],
                       "lufs_active": round(speech.active_lufs(y), 1), "peak_db": round(float(20 * np.log10(np.max(np.abs(y)) + 1e-12)), 1)})
    if not files:
        return None
    entry = {"file": files[0], "duration": durs[0], "gain": 1.0, "variants": files, "durations": durs,
             "speakers": speakers, "speaker": speakers[0], "text": text, "event": event}
    registry.write_meta("voices", event, entry)
    return checks


def main(argv):
    offline = "--offline" in argv
    selection = load_selection() if (offline and "--asr" not in argv) else {}
    only = [a for a in argv if not a.startswith("--")]
    events = [e for e in LINES if not only or e in only]
    jobs = []
    for e in events:
        for i, (spk, direction) in enumerate(LINES[e][3]):
            jobs.append((e, i, spk, direction))
    if not offline:
        print("Fish Audio credit before:", fish.wallet().get("available_credit"), " ledger spend so far: $%.4f" % fish.spent_usd())
    if any(f"{e}/{i}" not in selection for e, i, _, _ in jobs):
        speech.whisper("small")         # warm the ASR model in the main thread (not thread-safe to construct)

    def run(j):
        e, i, spk, direction = j
        return build_slot(e, i, spk, direction, offline=offline, min_takes=2 if e in SIGNATURE else 1, selection=selection)

    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(run, jobs))
    report_path = os.path.join(aio.ANA_DIR, "voices_report.json")
    report = {}
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    by_event = {}
    for r in results:
        by_event.setdefault(r["event"], []).append(r)
    failed = []
    for e in events:
        checks = export_event(e, sorted(by_event[e], key=lambda r: r["slot"]))
        if checks is None:
            failed.append((e, "no audio"))
            continue
        report[e] = checks
        for c in checks:
            flag = "ok " if c["ok"] else "?? "
            if not c["ok"]:
                failed.append((c["file"], c["heard"]))
            print(f"  {flag}{c['file']:36s} {c['dur']:5.2f}s f0 {c['f0_med']:5.0f} eff {c['effort_db']:5.1f} "
                  f"lufs {c['lufs_active']:6.1f} pk {c['peak_db']:5.1f} req {c['requests']} sim {c['sim']:.2f} | {c['heard']}")
    aio.save_json(report_path, report)
    # remember which cached take each slot uses, so that offline rebuilds need no transcription
    sel_all = load_selection()
    for r in results:
        bst = r["best"]
        if bst:
            sel_all[f"{r['event']}/{r['slot']}"] = {
                "speaker": r["speaker"], "file": os.path.basename(bst["path"]), "sent": bst["sent"], "take": bst["take"],
                "heard": bst["heard"], "sim": bst["sim"], "asr": bst["asr"], "f0_med": bst["f0_med"],
                "effort_db": bst["effort_db"], "requests": len(r["tried"])}
    aio.save_json(SELECTION, sel_all)
    man, missing = registry.build_manifest()
    print(f"voices in manifest: {len(man['voices'])}; unverified: {len(failed)}")
    for f in failed:
        print("   unverified:", f)
    if not offline:
        print("Fish Audio credit after:", fish.wallet().get("available_credit"), " ledger spend: $%.4f" % fish.spent_usd())


if __name__ == "__main__":
    main(sys.argv[1:])
