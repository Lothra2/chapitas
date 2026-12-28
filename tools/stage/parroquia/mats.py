"""Materials of La Parroquia (added to tools/stage/lib/matlib.py).  Colours are linear; `flat` is used while a texture is not painted yet."""
import os, json

_bd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "lejos.json")
_K = json.load(open(_bd))["K"] if os.path.exists(_bd) else {}                # the paintings of the distance store radiance / K

MATS = {
    # ---- cars: the colour of the paint is the vertex colour, the atlas carries gaps, handles, black trims and dirt
    "carro_pintura": dict(base=(1, 1, 1, 1), rough=0.24, metal=0.0, tex="carro", double=True),
    "carro_vidrio":  dict(base=(0.012, 0.014, 0.016, 0.80), rough=0.05, metal=0.0, alpha="BLEND"),
    "carro_negro":   dict(base=(1, 1, 1, 1), rough=0.55, double=True),
    "carro_forro":   dict(base=(1, 1, 1, 1), rough=0.9, double=True),
    "carro_cromo":   dict(base=(0.80, 0.80, 0.82, 1), rough=0.16, metal=1.0),
    "carro_luces":   dict(base=(1, 1, 1, 1), rough=0.12, tex="luces", flat=(0.45, 0.05, 0.04)),
    "carro_detalle": dict(base=(1, 1, 1, 1), rough=0.42, double=True),
    "carro_rin":     dict(base=(1, 1, 1, 1), rough=0.30, metal=0.85, double=True),
    "parlante":      dict(base=(1, 1, 1, 1), rough=0.55),
    "placas":        dict(base=(1, 1, 1, 1), rough=0.5, tex="placas", flat=(0.85, 0.85, 0.80), clamp=True),
    "letras":        dict(base=(1, 1, 1, 1), rough=0.5, tex="letras", alpha="BLEND", clamp=True, decal=True),
    # ---- the street
    "asfalto":       dict(base=(1, 1, 1, 1), rough=1.0, tile=3.0, tex="p_asfalto", flat=(.068, .068, .070)),
    "acera":         dict(base=(1, 1, 1, 1), rough=1.0, tile=2.4, tex="p_acera", flat=(.24, .235, .22)),
    "tierra":        dict(base=(1, 1, 1, 1), rough=1.0, tile=1.8, tex="p_tierra", flat=(.11, .085, .057)),
    "monte":         dict(base=(1, 1, 1, 1), rough=1.0, tile=2.4, tex="p_monte", flat=(.10, .12, .04)),
    "viaducto":      dict(base=(1, 1, 1, 1), rough=1.0, tile=4.0, tex="p_viaducto", flat=(.33, .32, .30)),
    "ladrillo":      dict(base=(1, 1, 1, 1), rough=1.0, tile=1.5, tex="p_ladrillo", flat=(.60, .60, .60)),
    "friso":         dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="p_friso", flat=(.82, .82, .82)),
    "bloque":        dict(base=(1, 1, 1, 1), rough=1.0, tile=1.6, tex="p_bloque", flat=(.62, .62, .60)),
    "techo":         dict(base=(1, 1, 1, 1), rough=1.0, tile=0.912, tex="p_techo", flat=(.80, .80, .80), double=True),
    "metal_pintado": dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=1.0, tex="p_metal", flat=(.79, .79, .79)),
    "corteza":       dict(base=(1, 1, 1, 1), rough=1.0, tile=1.0, tex="p_corteza", flat=(.12, .09, .065)),
    "malla":         dict(base=(1, 1, 1, 1), rough=0.6, metal=0.0, tile=0.34, tex="p_malla", alpha="MASK", cutoff=0.35, double=True, flat=(.3, .3, .3)),
    "puas":          dict(base=(1, 1, 1, 1), rough=0.45, metal=0.0, tex="p_puas", alpha="MASK", cutoff=0.35, double=True, flat=(.4, .4, .4)),
    "tela":          dict(base=(1, 1, 1, 1), rough=0.95, double=True, tile=0.5, tex="tela"),
    "follaje":       dict(base=(1, 1, 1, 1), rough=0.86, tex="u_follaje", flat=(.07, .15, .03), alpha="MASK", cutoff=0.4, double=True, clamp=True),
    "decals":        dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, tex="decals", alpha="BLEND", clamp=True, decal=True, use_ao=False),
    "vidrio_n":      dict(base=(.012, .015, .018, 1), rough=0.08, metal=0.0),
    "plastico":      dict(base=(1, 1, 1, 1), rough=0.38),
    "acero":         dict(base=(.62, .63, .64, 1), rough=0.30, metal=1.0),
    "caucho":        dict(base=(.022, .022, .023, 1), rough=0.8),
    # ---- lights of the cars (see src/gfx/noche.ts: luz_r_* breathes with the music, luz_eq is a level meter)
    "luz_eq":        dict(base=(0.02, 0.02, 0.02, 1), rough=0.3, emissive=(1.0, 0.0, 0.0), emissive_strength=3.0),
    "luz_f_stop":    dict(base=(0.3, 0.01, 0.01, 1), rough=0.3, emissive=(1.0, 0.03, 0.015), emissive_strength=3.0),
    "luz_f_cola":    dict(base=(1, 1, 1, 1), rough=0.15, tex="luces_cola", emissive=(1.0, 1.0, 1.0), emissive_strength=2.6),
    "luz_f_faro":    dict(base=(1, 1, 1, 1), rough=0.3, emissive=(1.0, 0.86, 0.62), emissive_strength=9.0),
    # ---- lamps
    "luz_poste":     dict(base=(1, .95, .85, 1), rough=0.4, emissive=(1.0, .74, .42), emissive_strength=26.0),
    "luz_f_sodio":   dict(base=(1, .9, .7, 1), rough=0.4, emissive=(1.0, .56, .20), emissive_strength=16.0),
    "luz_bombillo":  dict(base=(1, .9, .7, 1), rough=0.5, emissive=(1.0, .68, .34), emissive_strength=24.0),
    "luz_f_tubo":    dict(base=(1, 1, 1, 1), rough=0.5, emissive=(.74, .92, 1.0), emissive_strength=9.0),
    "luz_f_linterna": dict(base=(1, .95, .85, 1), rough=0.5, emissive=(1.0, .76, .44), emissive_strength=6.0),
    "luz_f_iglesia": dict(base=(.05, .04, .03, 1), rough=0.6, emissive=(1.0, .62, .26), emissive_strength=0.85),
    "luz_f_ventana": dict(base=(.05, .05, .05, 1), rough=0.6, emissive=(.80, .92, 1.0), emissive_strength=1.1),
    "luz_f_cortina": dict(base=(.05, .04, .03, 1), rough=0.6, emissive=(1.0, .56, .22), emissive_strength=0.9),
    "luz_f_torre":   dict(base=(0, 0, 0, 1), rough=1.0, tex="torre", emissive=(.80, .90, 1.0), emissive_strength=5.0, clamp=True),
    "luz_f_rojo":    dict(base=(.1, .01, .01, 1), rough=0.4, emissive=(1.0, .05, .02), emissive_strength=10.0),
    # ---- painted glow, added on screen by the game
    "halo_poste":    dict(base=(1, 1, 1, 1), tex="halo", unlit=True, alpha="BLEND", clamp=True, double=True),
    # ---- distance: unlit shells
    "backdrop_fondo":  dict(base=(1, 1, 1, 1), tex="lejos_anillo", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(.03, .025, .03)),
    "backdrop_frente": dict(base=(1, 1, 1, 1), tex="lejos_frente", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(.03, .025, .03)),
    "backdrop_atras":  dict(base=(1, 1, 1, 1), tex="lejos_atras", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(.03, .025, .03)),
}
for _n, _k in (("backdrop_fondo", "anillo"), ("backdrop_frente", "frente"), ("backdrop_atras", "atras")):
    _v = _K.get(_k, 1.0); MATS[_n]["base"] = (_v, _v, _v, 1)

_NEON = dict(rosa=(1.0, .10, .42), azul=(.08, .26, 1.0), verde=(.10, 1.0, .24), ambar=(1.0, .42, .05), morado=(.46, .10, 1.0), rojo=(1.0, .06, .03))
for _k, _c in _NEON.items():
    MATS["luz_r_" + _k] = dict(base=(.05, .05, .05, 1), rough=.4, emissive=_c, emissive_strength=9.0)
    MATS["halo_r_" + _k] = dict(base=tuple(.55 * x for x in _c) + (1,), tex="halo", unlit=True, alpha="BLEND", clamp=True, double=True)
