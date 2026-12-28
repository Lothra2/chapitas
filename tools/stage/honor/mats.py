"""Materials of the Cancha de Honor stage (added to lib/matlib.MATS when CHAPITAS_STAGE=honor).

`flat` is the plain colour used while a texture set does not exist yet (layout previews); once work/tex/<tex>_base.webp
is there the base factor is white and the texture carries the colour.  Colours are linear.
"""
import os, json

_bd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "backdrop.json")
KB = json.load(open(_bd))["K"] if os.path.exists(_bd) else 1.0      # the backdrop paintings store radiance / KB

MATS = {
    # ---- ground
    "cancha":      dict(base=(1, 1, 1, 1), rough=1.0, tile=4.0, tex="h_cancha", flat=(0.80, 0.80, 0.80)),
    "desgaste":    dict(base=(1, 1, 1, 1), rough=1.0, tile=5.0, tex="h_desgaste", alpha="BLEND", decal=True, flat=(0.45, 0.44, 0.42)),
    "tierra":      dict(base=(1, 1, 1, 1), rough=1.0, tile=2.6, tex="h_tierra", flat=(0.12, 0.09, 0.06)),
    "cesped":      dict(base=(1, 1, 1, 1), rough=1.0, tile=3.0, tex="h_cesped", flat=(0.08, 0.13, 0.04)),
    "ladrillo":    dict(base=(1, 1, 1, 1), rough=1.0, tile=6.0, tex="h_ladrillo", flat=(0.30, 0.13, 0.09)),
    # ---- architecture
    "grada":       dict(base=(1, 1, 1, 1), rough=1.0, tile=1.0, tex="h_grada", flat=(0.40, 0.39, 0.37)),
    "concreto":    dict(base=(1, 1, 1, 1), rough=1.0, tile=2.4, tex="h_concreto", flat=(0.52, 0.51, 0.48)),
    "liso":        dict(base=(1, 1, 1, 1), rough=1.0, tile=3.0, tex="h_liso", flat=(0.80, 0.80, 0.78)),
    "metal_pintado": dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=1.0, tex="h_metal", flat=(0.8, 0.8, 0.8)),
    "interior":    dict(base=(0.022, 0.022, 0.024, 1), rough=1.0),
    "madera":      dict(base=(1, 1, 1, 1), rough=1.0, tile=1.2, tex="h_madera", flat=(0.30, 0.19, 0.11)),
    "lona":        dict(base=(1, 1, 1, 1), rough=1.0, tile=1.6, tex="h_lona", double=True, flat=(0.020, 0.052, 0.036)),
    # small painted things: colour from the vertices
    "cosas":       dict(base=(1, 1, 1, 1), rough=0.62, metal=0.0, double=True),
    "brillo":      dict(base=(1, 1, 1, 1), rough=0.22, metal=0.0, double=True),
    # ---- nets
    "malla":       dict(base=(1, 1, 1, 1), rough=0.6, metal=0.0, tile=0.6, tex="h_malla", alpha="BLEND", double=True, use_ao=False, flat=(0.4, 0.4, 0.4)),
    "red_alta":    dict(base=(1, 1, 1, 1), rough=0.9, tile=1.2, tex="h_red_alta", alpha="BLEND", double=True, use_ao=False, flat=(0.2, 0.2, 0.2)),
    "red_arco":    dict(base=(1, 1, 1, 1), rough=0.9, tile=0.8, tex="h_red_arco", alpha="BLEND", double=True, use_ao=False, flat=(0.8, 0.8, 0.8)),
    # ---- vegetation
    "corteza":     dict(base=(1, 1, 1, 1), rough=1.0, tile=1.0, tex="h_corteza", flat=(0.14, 0.115, 0.09)),
    "follaje":     dict(base=(1, 1, 1, 1), rough=0.86, tex="h_follaje", flat=(0.07, 0.12, 0.03), alpha="MASK", cutoff=0.4, double=True, clamp=True),
    # ---- signs and stains
    "letreros":    dict(base=(1, 1, 1, 1), rough=0.8, tex="h_letreros", alpha="BLEND", clamp=True, decal=True, use_ao=False, flat=(0.8, 0.8, 0.75)),
    "manchas":     dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tex="h_manchas", alpha="BLEND", clamp=True, decal=True, use_ao=False, flat=(0.05, 0.05, 0.05)),
    "pancarta":    dict(base=(1, 1, 1, 1), rough=0.9, tex="h_letreros", double=True, clamp=True, use_ao=False, flat=(0.8, 0.8, 0.75)),
    # ---- lamps (they show where the light is; the lamps of the bake light the place)
    "luz_foco":    dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.96, 0.88), emissive_strength=26.0),
    "luz_tubo":    dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(0.80, 1.0, 0.88), emissive_strength=9.0),
    "luz_ambar":   dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.62, 0.26), emissive_strength=13.0),
    "luz_globo":   dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.72, 0.42), emissive_strength=7.0),
    "luz_roja":    dict(base=(0.02, 0.0, 0.0, 1), rough=0.4, emissive=(1.0, 0.06, 0.03), emissive_strength=9.0),
    "luz_led":     dict(base=(0.02, 0.004, 0.003, 1), rough=0.4, emissive=(1.0, 0.10, 0.035), emissive_strength=9.0),
    "luz_r_navidad_r": dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.07, 0.04), emissive_strength=11.0),
    "luz_r_navidad_v": dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(0.08, 1.0, 0.22), emissive_strength=8.0),
    "luz_r_navidad_a": dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.55, 0.10), emissive_strength=10.0),
    "luz_ventana": dict(base=(0.02, 0.02, 0.02, 1), rough=0.4, emissive=(1.0, 0.70, 0.36), emissive_strength=1.5),
    "halo_foco":   dict(base=(1.0, 1.0, 1.0, 1), tex="h_halo", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.0, 0.0, 0.0)),
    "halo_ambar":  dict(base=(1.0, 1.0, 1.0, 1), tex="h_halo", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.0, 0.0, 0.0)),
    # ---- backdrop (unlit shells with the radiance of the dusk)
    "backdrop_avila": dict(base=(KB, KB, KB, 1), tex="backdrop_avila", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.02, 0.03, 0.05)),
    "backdrop_fondo": dict(base=(KB, KB, KB, 1), tex="backdrop_fondo", unlit=True, alpha="BLEND", clamp=True, double=True, flat=(0.02, 0.03, 0.05)),
}
