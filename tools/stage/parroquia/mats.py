"""Materials of La Parroquia (added to tools/stage/lib/matlib.py)."""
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
    # ---- lights of the cars (see src/gfx/noche.ts: luz_r_* breathes with the music, luz_eq is a level meter)
    "luz_eq":        dict(base=(0.02, 0.02, 0.02, 1), rough=0.3, emissive=(1.0, 0.0, 0.0), emissive_strength=3.0),
    "luz_f_stop":    dict(base=(0.3, 0.01, 0.01, 1), rough=0.3, emissive=(1.0, 0.03, 0.015), emissive_strength=3.0),
}
_NEON = dict(rosa=(1.0, .10, .42), azul=(.08, .26, 1.0), verde=(.10, 1.0, .24), ambar=(1.0, .42, .05), morado=(.46, .10, 1.0), rojo=(1.0, .06, .03))
for _k, _c in _NEON.items():
    MATS["luz_r_" + _k] = dict(base=(.05, .05, .05, 1), rough=.4, emissive=_c, emissive_strength=9.0)
