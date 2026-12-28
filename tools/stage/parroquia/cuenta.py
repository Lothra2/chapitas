"""Triangles of each car by level of detail: python3 cuenta.py"""
import cfg
from meshkit import MB
import flota, armado as AR, coche as CO
for nom in CO.MODELOS:
    for det in ("cerca", "medio", "lejos"):
        mb = MB(); mb.set(node="escena", mat="carro_negro")
        flota.coche(mb, dict(modelo=nom, abierta=True, kit="triple" if nom == "chispa" else "cajon", luz="azul", pintura="rojo", cara=1), det)
        d = {}
        for k, g in mb.groups.items():
            d[k[1]] = d.get(k[1], 0) + sum(len(t) for t in g.T)
        cu = CO.modelo(nom); D = AR.DET[det]
        print("%-9s %-6s %6d  col %d filas %d" % (nom, det, sum(d.values()), len(AR.columnas(cu, D)), len(AR.filas(cu.costado, [cu.C.m * .5, .01, cu.C.m - .01], D))), {k: v for k, v in sorted(d.items(), key=lambda q: -q[1]) if v > 60})
