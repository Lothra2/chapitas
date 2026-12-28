"""Material library: single source of truth for both the Cycles (bake / preview) materials and the glTF materials.

Each entry:  base (linear RGBA factor), rough, metal, tile (metres per texture repeat), tex (texture set name; the files
work/tex/<tex>_base.webp, _nrm.webp, _orm.webp are used when they exist), alpha, double, emissive, unlit ...
"""
import os
from common import WORK

TEXDIR = os.path.join(WORK, "tex")

MATS = {
    # ---- ground  (textured sets: the ORM texture carries absolute roughness / metalness, factors stay 1)
    "road":        dict(base=(1, 1, 1, 1), rough=1.0, tile=2.505, tex="road"),
    "acera":       dict(base=(1, 1, 1, 1), rough=1.0, tile=3.0, tex="acera"),
    "concreto":    dict(base=(1, 1, 1, 1), rough=1.0, tile=2.71, tex="concreto"),
    "tierra":      dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="tierra"),
    # ---- walls
    "bloque":      dict(base=(1, 1, 1, 1), rough=1.0, tile=2.52, tex="bloque"),
    "friso":       dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="friso"),
    "friso_turq":  dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="friso_turq"),
    "friso_rosa":  dict(base=(1, 1, 1, 1), rough=1.0, tile=1.8, tex="friso_rosa"),
    "friso_rustico": dict(base=(1, 1, 1, 1), rough=1.0, tile=1.23, tex="friso_rustico", nrm_scale=0.5),
    "ladrillo_friso": dict(base=(1, 1, 1, 1), rough=1.0, tile=1.85, tex="ladrillo_friso"),
    # ---- metal / roofs
    "zinc":        dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, tile=2.0, tex="zinc", double=True),
    "santamaria":  dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=3.0, tex="santamaria"),
    "metal_pintado": dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, tile=1.0, tex="metal_pintado"),
    "hierro":      dict(base=(1, 1, 1, 1), rough=0.62, metal=0.0, double=True),
    "galvanizado": dict(base=(0.62, 0.64, 0.66, 1), rough=0.45, metal=0.85),
    # ---- misc
    "madera":      dict(base=(1, 1, 1, 1), rough=1.0, tile=2.0, tex="madera"),
    "plastico":    dict(base=(1, 1, 1, 1), rough=0.45),
    "tela":        dict(base=(1, 1, 1, 1), rough=0.95, double=True, tile=0.5, tex="tela"),
    "negro":       dict(base=(0.03, 0.03, 0.032, 1), rough=0.7),
    "caucho":      dict(base=(0.035, 0.035, 0.036, 1), rough=0.85),
    "vidrio":      dict(base=(0.05, 0.065, 0.07, 1), rough=0.08, metal=0.0, double=True),
    "interior":    dict(base=(0.05, 0.045, 0.04, 1), rough=1.0),
    "rotulos":     dict(base=(1, 1, 1, 1), rough=0.85, tex="rotulos", alpha="BLEND", clamp=True, decal=True),
    "decals":      dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, tex="decals", alpha="BLEND", clamp=True, decal=True, use_ao=False),
    "follaje":     dict(base=(1, 1, 1, 1), rough=0.6, tex="follaje", alpha="MASK", cutoff=0.45, double=True, clamp=True),
    "props_a":     dict(base=(1, 1, 1, 1), rough=0.8, tex="props_a", clamp=True),
    "props_b":     dict(base=(1, 1, 1, 1), rough=0.8, tex="props_b", clamp=True),
    # ---- car
    "carro_pintura": dict(base=(1, 1, 1, 1), rough=0.30, metal=0.0, double=True),
    "carro_vidrio": dict(base=(0.02, 0.028, 0.032, 0.55), rough=0.04, metal=0.0, alpha="BLEND"),
    "carro_detalle": dict(base=(1, 1, 1, 1), rough=0.6, metal=0.0, double=True),
    "cromo":       dict(base=(0.75, 0.75, 0.76, 1), rough=0.25, metal=1.0),
    # ---- emissive
    "luz_bombillo": dict(base=(1, 0.9, 0.7, 1), rough=0.5, emissive=(1.0, 0.62, 0.28), emissive_strength=30.0),
    "luz_poste":   dict(base=(1, 0.95, 0.85, 1), rough=0.5, emissive=(1.0, 0.72, 0.38), emissive_strength=12.0),
    "luz_tv":      dict(base=(0.6, 0.7, 1, 1), rough=0.5, emissive=(0.45, 0.6, 1.0), emissive_strength=2.5),
    "luz_interior": dict(base=(1, 0.8, 0.5, 1), rough=1.0, emissive=(1.0, 0.6, 0.28), emissive_strength=1.2),
    # ---- backdrop (unlit mattes, no lightmap)
    # the textures hold scene radiance (sRGB encoded) with the aerial perspective already in them
    "backdrop_fondo": dict(base=(1, 1, 1, 1), tex="backdrop_fondo", unlit=True, alpha="BLEND", clamp=True, double=True),
    "backdrop_valle": dict(base=(1, 1, 1, 1), tex="backdrop_valle", unlit=True, alpha="BLEND", clamp=True, double=True),
    "default":     dict(base=(0.6, 0.6, 0.6, 1), rough=0.9),
}


def _stage_materials():
    """Stages after Las Minas keep their materials in tools/stage/<id>/mats.py (a dict MATS that is added to this library)."""
    from common import STAGE, SROOT
    p = os.path.join(SROOT, "mats.py")
    if STAGE != "lasminas" and os.path.exists(p):
        import importlib.util
        spec = importlib.util.spec_from_file_location("stage_mats", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        MATS.update(mod.MATS)


_stage_materials()


def resolve(name, texdir=None):
    """Return a copy of the material dict with texture file names filled in where the files exist."""
    texdir = texdir or TEXDIR
    m = dict(MATS[name])
    t = m.get("tex")
    if t:
        for key, suf in (("base_tex", "_base"), ("nrm_tex", "_nrm"), ("orm_tex", "_orm"), ("emissive_tex", "_emit")):
            for ext in (".webp", ".png", ".jpg"):
                p = os.path.join(texdir, t + suf + ext)
                if os.path.exists(p):
                    m[key] = p
                    break
        if "base_tex" not in m and m.get("flat") is not None:
            m["base"] = tuple(m["flat"]) + (m.get("base", (1, 1, 1, 1))[3],)      # layout stage: the texture is not painted yet
    return m


def uvs(name):
    return 1.0 / MATS[name].get("tile", 1.0)


def blender_material(name, texdir=None, lm_image=None):
    """Create (or fetch) the Cycles material for a library entry."""
    import bpy
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = resolve(name, texdir)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    base = m.get("base", (1, 1, 1, 1))
    bsdf.inputs["Roughness"].default_value = m.get("rough", 1.0)
    bsdf.inputs["Metallic"].default_value = m.get("metal", 0.0)
    # colour = factor * texture * vertex colour
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    alpha_src = None
    if m.get("base_tex"):
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(m["base_tex"], check_existing=True)
        img.image.colorspace_settings.name = "sRGB"
        if m.get("clamp"):
            img.extension = "EXTEND"
        mul0 = nt.nodes.new("ShaderNodeMix"); mul0.data_type = "RGBA"; mul0.blend_type = "MULTIPLY"; mul0.inputs[0].default_value = 1.0
        mul0.inputs[6].default_value = base
        nt.links.new(img.outputs["Color"], mul0.inputs[7])
        nt.links.new(mul0.outputs[2], mul.inputs[6])
        alpha_src = img.outputs["Alpha"]
    else:
        mul.inputs[6].default_value = base
    nt.links.new(vc.outputs["Color"], mul.inputs[7])
    if m.get("unlit"):
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(mul.outputs[2], em.inputs["Color"])
        em.inputs["Strength"].default_value = 1.0
        if name.startswith("halo_"):                                     # painted glow: added to what is behind, as in the game
            tr = nt.nodes.new("ShaderNodeBsdfTransparent"); ad = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(em.outputs[0], ad.inputs[0]); nt.links.new(tr.outputs[0], ad.inputs[1]); nt.links.new(ad.outputs[0], out.inputs["Surface"])
        elif m.get("alpha", "OPAQUE") != "OPAQUE" and alpha_src is not None:
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mx = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(alpha_src, mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], out.inputs["Surface"])
        else:
            nt.links.new(em.outputs[0], out.inputs["Surface"])
        return mat
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    if m.get("orm_tex"):
        orm = nt.nodes.new("ShaderNodeTexImage")
        orm.image = bpy.data.images.load(m["orm_tex"], check_existing=True)
        orm.image.colorspace_settings.name = "Non-Color"
        if m.get("clamp"):
            orm.extension = "EXTEND"
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(orm.outputs["Color"], sep.inputs[0])
        rm = nt.nodes.new("ShaderNodeMath"); rm.operation = "MULTIPLY"; rm.inputs[1].default_value = m.get("rough", 1.0)
        nt.links.new(sep.outputs[1], rm.inputs[0]); nt.links.new(rm.outputs[0], bsdf.inputs["Roughness"])
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = m.get("metal", 0.0)
        nt.links.new(sep.outputs[2], mm.inputs[0]); nt.links.new(mm.outputs[0], bsdf.inputs["Metallic"])
    if m.get("nrm_tex"):
        nimg = nt.nodes.new("ShaderNodeTexImage")
        nimg.image = bpy.data.images.load(m["nrm_tex"], check_existing=True)
        nimg.image.colorspace_settings.name = "Non-Color"
        if m.get("clamp"):
            nimg.extension = "EXTEND"
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UVMap"
        nm.inputs["Strength"].default_value = m.get("nrm_scale", 1.0)
        nt.links.new(nimg.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
    em = m.get("emissive")
    if em is not None and max(em) > 0:
        bsdf.inputs["Emission Color"].default_value = (*em, 1)
        bsdf.inputs["Emission Strength"].default_value = m.get("emissive_strength", 1.0)
    a = m.get("alpha", "OPAQUE")
    if a != "OPAQUE":
        am = nt.nodes.new("ShaderNodeMath"); am.operation = "MULTIPLY"
        am.inputs[1].default_value = base[3]
        if alpha_src is not None:
            nt.links.new(alpha_src, am.inputs[0])
        else:
            am.inputs[0].default_value = 1.0
        va = nt.nodes.new("ShaderNodeMath"); va.operation = "MULTIPLY"
        nt.links.new(am.outputs[0], va.inputs[0]); nt.links.new(vc.outputs["Alpha"], va.inputs[1])
        if a == "MASK":
            th = nt.nodes.new("ShaderNodeMath"); th.operation = "GREATER_THAN"; th.inputs[1].default_value = m.get("cutoff", 0.5)
            nt.links.new(va.outputs[0], th.inputs[0]); nt.links.new(th.outputs[0], bsdf.inputs["Alpha"])
        else:
            nt.links.new(va.outputs[0], bsdf.inputs["Alpha"])
    if m.get("clearcoat"):
        bsdf.inputs["Coat Weight"].default_value = m["clearcoat"]
        bsdf.inputs["Coat Roughness"].default_value = m.get("clearcoat_rough", 0.1)
    mat.use_backface_culling = not m.get("double", False)
    return mat
