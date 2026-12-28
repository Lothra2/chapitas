"""Pictures of the cars alone, close, in a small night studio (Cycles): python3 previa_coche.py chispa,centella [--abierta] [--det cerca] [--cam ...]"""
import cfg
from cfg import *
import sys, math, argparse
import numpy as np
import bpy
from mathutils import Vector
import bl, matlib
from meshkit import MB
import kit as K
import armado as AR
from kit import rgb

VISTAS = dict(
    atras34=((-1.9, -3.1, 1.45), (0.1, 1.2, 0.62), 40), lado=((-7.0, 1.9, 1.1), (0, 1.9, 0.72), 33), adelante34=((2.9, 6.9, 1.6), (0, 2.5, 0.62), 36),
    atras=((0.0, -4.6, 1.5), (0, 0.8, 0.68), 32), alto=((-3.4, -3.0, 4.2), (0, 1.9, 0.6), 36), juego=((-3.2, -9.6, 1.55), (0.3, 1.2, 0.8), 14))


def estudio(sc):
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.035, 0.04, 0.06, 1); bg.inputs[1].default_value = 1.0
    def area(p, q, s, e, c):
        li = bpy.data.lights.new("a", "AREA"); li.size = s; li.energy = e; li.color = c
        ob = bpy.data.objects.new("a", li); sc.collection.objects.link(ob); ob.location = p
        ob.rotation_euler = (Vector(q) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    area((-4.5, -2.0, 6.0), (0, 1.5, 0.5), 1.2, 900, (1.0, .72, .42)); area((6, 4, 5), (0, 2, .5), 3.0, 500, (.55, .68, 1.0)); area((-6, 6, 2.5), (0, 2, .5), 4.0, 160, (.8, .6, 1.0))
    me = bpy.data.meshes.new("piso"); s = 14; me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("piso", me); sc.collection.objects.link(ob)
    m = bpy.data.materials.new("piso"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.09, .09, .095, 1); m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .7
    me.materials.append(m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("modelos"); ap.add_argument("--abierta", action="store_true"); ap.add_argument("--det", default="cerca")
    ap.add_argument("--vistas", default="atras34,lado,adelante34"); ap.add_argument("--samples", type=int, default=24); ap.add_argument("--ancho", type=int, default=760)
    ap.add_argument("--alambre", action="store_true"); ap.add_argument("--color", default="#b3261e"); ap.add_argument("--tag", default=""); ap.add_argument("--solo", action="store_true", help="body only")
    ap.add_argument("--kit", default="doble"); ap.add_argument("--luz", default="azul")
    a = ap.parse_args(); vs = a.vistas.split(",")
    from PIL import Image
    for nom in a.modelos.split(","):
        sc = bl.reset(); bl.cycles(sc, samples=a.samples, threads=4)
        mb = MB(); mb.set(node="escena", mat="carro_negro")
        if a.solo:
            AR.pone_cuerpo(mb, nom, a.det, a.abierta, rgb(a.color))
        else:
            import flota
            flota.coche(mb, dict(modelo=nom, abierta=a.abierta, kit=a.kit, luz=a.luz, color=a.color, cara=-1, calcos=[("flanco", 2.15 if nom != "lanchon" else 2.6, .47, "cal_bombazo", dict(sg=-1)), ("flanco", 2.15, .47, "cal_bombazo", dict(sg=1)), ("par", 0, .05, "vis_suena")] + ([("lun", .0, .02, "cal_viernes")] if not a.abierta or nom not in ("chispa", "cabra") else [])), a.det)
        print(nom, mb.stats(), {k[1]: sum(len(t) for t in g.T) for k, g in mb.groups.items()})
        obs = bl.objects_from_builder(mb, None)
        estudio(sc)
        if a.alambre:
            for ob in obs.values():
                md = ob.modifiers.new("w", "WIREFRAME"); md.thickness = .006; md.use_replace = False; md.material_offset = 0
        fotos = []
        for v in vs:
            p, q, f = VISTAS[v]
            cd = bpy.data.cameras.new(v); cd.sensor_fit = "VERTICAL"; cd.angle_y = math.radians(f); ob = bpy.data.objects.new(v, cd); sc.collection.objects.link(ob); ob.location = p
            ob.rotation_euler = (Vector(q) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
            sc.render.resolution_x, sc.render.resolution_y = a.ancho, int(a.ancho * .56); sc.render.resolution_percentage = 100
            o = os.path.join(PREV, "coche_%s_%s%s.png" % (nom, v, a.tag)); bl.render(sc, ob, o, exposure=0.0); fotos.append(Image.open(o).convert("RGB"))
        W = Image.new("RGB", (fotos[0].width, sum(f.height for f in fotos)))
        y = 0
        for f in fotos:
            W.paste(f, (0, y)); y += f.height
        W.save(os.path.join(PREV, "coche_%s%s.png" % (nom, a.tag)))


main()
