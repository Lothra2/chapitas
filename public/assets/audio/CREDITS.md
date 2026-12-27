# Chapitas: audio credits

## Music, sound effects and ambience

Every backing track (`tema_menu`, `duelo_a`, `duelo_b`, `tension`, `radio_changa`, the `sting_*` stingers),
every sound effect and the ambience loop in this folder is an original work made for this game. All of it
is synthesized by the Python scripts in `tools/audio/` (oscillators, filters, physical and modal models,
an offline sequencer and mixer). No samples, loops, MIDI files or recordings from anywhere were used, and
no melody, riff, lyric or signature element of an existing song is quoted. The genres referenced
(reggaeton and its dembow rhythm, salsa and bomba percussion patterns, bachata-style guitar arpeggios,
Caracas "changa tuki") are stylistic conventions; the patterns, hooks and arrangements were written here.

## Songs

| song | band | genre | seed |
|---|---|---|---|
| Tómate otra | Los Panas | Reguetón | 11 |
| La Leñadora | La Nena de la Bajada | Reguetón | 11 |
| Reguetón con flamenco | Los Panas | Reguetón flamenco | 11 |
| Pa' la orilla | Los Panas | Playero | 11 |
| Polinízame | Los Panas | Playero | 11 |
| Se volteó Guille | Los Panas | Merengue | 11 |
| Caldero | El Catire de la Cuadra | Rap con tambor | 11 |
| Cancha de Honor | Los Repitentes | Ska | 11 |
| Changa de la cuadra | DJ Gavera | Changa | 11 |
| La última y nos vamos | Los de la Maleta | Salsa | 11 |

The songs of the jukebox (`cancion_*.mp3`) were made for this game: the lyrics, the titles, the bands and
the arrangement notes were written here (`tools/audio/rocola/canciones.py`), and the performance, voices
included, was generated locally with the open model ACE-Step 1.5 XL Turbo (MIT licence). The prompts name
only genres, instruments, tempo and years. No existing song, artist or voice was named, quoted, uploaded or
imitated on purpose, and the singers do not exist. Several takes were compared with the Audiobox Aesthetics
model (Meta, CC BY 4.0) and with a local speech recogniser that checked the lyrics. The masters are ours
(`tools/audio/rocola/master.py`).

## Voices

The shouted lines (`voz_*.mp3`) were generated with the Fish Audio text-to-speech API, model `s3-pro`,
using four voices from Fish Audio's public voice library. Only the text of each shout was sent to the
service. No voice was created or cloned for this project and no reference audio was uploaded.

| speaker in the manifest | Fish Audio voice id | name in the library | published by | visibility | source | licensed | languages |
|---|---|---|---|---|---|---|---|
| pana1 | `a4d0108b62ed4a05a74ed9132751860c` | Ferran 2.0 | Berry Oso | public | voice_design | false | es |
| pana2 | `37eccc04983644d5af3f51baeb286f7d` | Galinphy | Marcos Navarro | public | voice_design | false | es |
| pana3 | `9dc50fac493c48c8a0ab66d3cc602a43` | moto taxi | Gregorio Suarez | public | voice_design | false | es |
| narrador | `3f251f6dd1804c0c88993fe834d3aeb1` | Locutor 1 Alex | Alexander Colmenares | public | voice_design | false | es |

Visibility, source and the `licensed` flag are quoted as returned by `GET https://api.fish.audio/model/<id>`
on 2026-12-27. `source: voice_design` is the library's label for voices designed from a text description
with Fish Audio's voice-design tool. `licensed: false` means the library does not mark them as licensed
voices; use of the generated audio follows Fish Audio's terms for API output, which is worth a look before
a commercial release.

The clips were edited after generation (trimming, level, a touch of equalisation and saturation) and each
one was checked against its text with a local speech recogniser (`tools/audio/analysis/voices_report.json`).
