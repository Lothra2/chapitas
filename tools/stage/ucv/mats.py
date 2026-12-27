"""Materials of the UCV stage (added to lib/matlib.MATS when CHAPITAS_STAGE=ucv).

`flat` is the plain colour used while a texture set does not exist yet (layout previews); once work/tex/<tex>_base.webp
is there the base factor is white and the texture carries the colour.  Colours are linear.
"""
import os, json

_bd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "backdrop.json")
KB = json.load(open(_bd))["K"] if os.path.exists(_bd) else 1.0      # the backdrop paintings store radiance / KB

MATS = {
    # ---- ground
    "road":        dict(base=(1, 1, 1, 1), rough=1.0, tile=3.0, tex="u_asfalto", flat=(0.105, 0.105, 0.108)),
    "acera":       dict(base=(1, 1, 1, 1), rough=1.0, tile=2.4, tex="u_acera", flat=(0.42, 0.41, 0.39)),
    "piso":        dict(base=(1, 1, 1, 1), rough=1.0, tile=1.8, tex="u_piso", flat=(0.36, 0.35, 0.33)),
    "cesped":      dict(base=(1, 1, 1, 1), rough=1.0, tile=2.4, tex="u_cesped", flat=(0.10, 0.17, 0.045)),
    "tierra":      dict(base=(1, 1, 1, 1), rough=1.0, tile=1.6, tex="u_tierra", flat=(0.10, 0.075, 0.05)),
    # ---- architecture
    "concreto":    dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="u_concreto", flat=(0.43, 0.42, 0.40)),
    "friso":       dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="u_friso", flat=(0.80, 0.80, 0.80)),
    "mosaico":     dict(base=(1, 1, 1, 1), rough=1.0, tile=0.48, tex="u_mosaico", flat=(0.80, 0.80, 0.80)),
    # the coloured fields of the mural: same tesserae, drawn after the white ground (decal: no depth fight between layers)
    "mosaico_fig": dict(base=(1, 1, 1, 1), rough=1.0, tile=0.48, tex="u_mosaico", alpha="BLEND", decal=True, flat=(0.80, 0.80, 0.80)),
    "calado":      dict(base=(1, 1, 1, 1), rough=1.0, tile=1.2, tex="u_calado", flat=(0.62, 0.60, 0.56), alpha="MASK", cutoff=0.5, double=True),
    "metal_pintado": dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=1.0, tex="u_metal", flat=(0.8, 0.8, 0.8)),
    "ventana":     dict(base=(1, 1, 1, 1), rough=1.0, tex="u_ventana", flat=(0.07, 0.09, 0.10)),
    "seto":        dict(base=(1, 1, 1, 1), rough=1.0, tile=1.1, tex="u_seto", flat=(0.045, 0.10, 0.025)),
    "vidrio":      dict(base=(0.035, 0.05, 0.055, 1), rough=0.07, metal=0.0),
    "interior":    dict(base=(0.035, 0.033, 0.03, 1), rough=1.0),
    "negro":       dict(base=(0.03, 0.03, 0.032, 1), rough=0.7),
    "caucho":      dict(base=(0.035, 0.035, 0.036, 1), rough=0.85),
    "cromo":       dict(base=(0.75, 0.75, 0.76, 1), rough=0.25, metal=1.0),
    "aluminio":    dict(base=(0.62, 0.63, 0.64, 1), rough=0.42, metal=1.0),
    # ---- vegetation
    "corteza":     dict(base=(1, 1, 1, 1), rough=1.0, tile=1.0, tex="u_corteza", flat=(0.16, 0.12, 0.085)),
    "palma":       dict(base=(1, 1, 1, 1), rough=0.9, tile=1.0, tex="u_palma", flat=(0.4, 0.39, 0.35)),
    "follaje":     dict(base=(1, 1, 1, 1), rough=0.86, tex="u_follaje", flat=(0.07, 0.15, 0.03), alpha="MASK", cutoff=0.4, double=True, clamp=True),
    # ---- pump jacks (paint over old steel; colour comes from the vertices)
    "balancin":    dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=1.5, tex="u_metal", flat=(0.8, 0.8, 0.8)),
    # ---- signs and stains
    "rotulos":     dict(base=(1, 1, 1, 1), rough=0.85, tex="u_rotulos", alpha="BLEND", clamp=True, decal=True, flat=(0.8, 0.8, 0.75)),
    "pancarta":    dict(base=(1, 1, 1, 1), rough=0.9, tex="u_rotulos", alpha="MASK", cutoff=0.5, clamp=True, double=True, flat=(0.8, 0.8, 0.75)),
    "decals":      dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, tex="decals", alpha="BLEND", clamp=True, decal=True, use_ao=False),
    "tela":        dict(base=(1, 1, 1, 1), rough=0.95, double=True, tile=0.5, tex="tela"),
    # ---- car
    "carro_pintura": dict(base=(1, 1, 1, 1), rough=0.32, metal=0.0, double=True),
    "carro_vidrio": dict(base=(0.02, 0.028, 0.032, 0.55), rough=0.04, metal=0.0, alpha="BLEND"),
    "carro_detalle": dict(base=(1, 1, 1, 1), rough=0.6, metal=0.0, double=True),
    # ---- backdrop (unlit shells; the factor above 1 is deliberate: the paintings store radiance / factor so that the
    #      sunlit clouds keep their brightness next to the HDR sky)
    "backdrop_avila": dict(base=(KB, KB, KB, 1), tex="backdrop_avila", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.25, 0.35, 0.3)),
    "backdrop_fondo": dict(base=(KB, KB, KB, 1), tex="backdrop_fondo", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.3, 0.35, 0.35)),
}
