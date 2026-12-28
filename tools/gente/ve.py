"""Donde se ve a la gente desde las camaras del juego: para que la fiesta quede donde uno mira y no detras de los carros.

    python3 tools/gente/ve.py parroquia                 cuanto se ve de cada quien, camara por camara
    python3 tools/gente/ve.py parroquia --busca=batea   los mejores sitios libres del piso para esa camara
    python3 tools/gente/ve.py parroquia --mapa=out.jpg  todo visto desde arriba

Lo que se ve de alguien es la parte de su cuerpo que llega a la camara sin nada delante y dentro del cuadro de un telefono.
"""
import sys, os, math, json
import numpy as np
import bpy                                          # trae mathutils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import cabe

L = sys.argv[1]; OPC = {k: v for k, v in (o.lstrip('-').split('=') + [''] * (2 - len(o.split('='))) for o in sys.argv[2:] if o.startswith('--'))}
sys.path.insert(0, os.path.join(cabe.AQUI, '..', 'stage'))


def camaras():
    J = json.load(open(os.path.join(cabe.RUTA, 'stage.json')))
    return {k: (np.array(c['pos'], float), np.array(c['look'], float), float(c.get('vfov', c.get('fov')))) for k, c in J['cameras'].items()}, J


CAM, J = camaras()
NOMBRE = dict(batea='bateador', lanza='pitcher', apunta='apuntar', menu='menu')
ALTOS = (.12, .5, .85, 1.1, 1.3, 1.5, 1.66); ANCHOS = (-.17, 0, .17)
ASPECTO = 2.0


class Ojo:
    def __init__(s, nombre):
        s.o, m, f = CAM[NOMBRE[nombre]]; s.f = (m - s.o) / np.linalg.norm(m - s.o); s.r = np.cross(s.f, [0, 1, 0]); s.r /= np.linalg.norm(s.r); s.u = np.cross(s.r, s.f); s.t = math.tan(math.radians(f) / 2)

    def cuadro(s, p):
        """x, y de -1 a 1 en la pantalla y a cuanto queda."""
        d = np.asarray(p, float) - s.o; z = d @ s.f
        return (d @ s.r) / np.maximum(z, 1e-6) / (s.t * ASPECTO), (d @ s.u) / np.maximum(z, 1e-6) / s.t, z


def visible(arbol, ojo, p, alto=1.0, base=0.0):
    """(parte del cuerpo que se ve, alto que ocupa en la pantalla de 0 a 1, x en la pantalla)."""
    p = np.asarray(p, float); lado = np.cross([0, 1, 0], p - ojo.o); lado /= np.linalg.norm(lado); n = 0
    for h in ALTOS:
        for a in ANCHOS:
            q = p + lado * a + [0, base + h * alto, 0]; x, y, z = ojo.cuadro(q)
            if z < .5 or abs(x) > 1 or abs(y) > 1:
                continue
            d = Vector(q - ojo.o); l = d.length
            if arbol.ray_cast(Vector(ojo.o), d / l, l - .06)[0] is None:
                n += 1
    x, y, z = ojo.cuadro(p + [0, 1, 0])
    return n / (len(ALTOS) * len(ANCHOS)), 1.7 / max(z, .5) / (2 * ojo.t), x


def todo():
    W = cabe.Mundo()
    return W, BVHTree.FromPolygons([Vector(v) for v in W.V], [tuple(int(i) for i in f) for f in W.F], epsilon=0.0)


def libre(arbol, x, z, r=.34, techo=2.3):
    """Alto del piso si cabe alguien parado ahi, o None."""
    h = arbol.ray_cast(Vector((x, techo, z)), Vector((0, -1, 0)), techo + 1)
    if h[0] is None or h[1].y < .8 or h[0].y > .30:
        return None
    y = h[0].y
    for k in range(12):
        d = Vector((math.cos(k * math.pi / 6), 0, math.sin(k * math.pi / 6)))
        for a in (.22, .5, .8, 1.1, 1.4, 1.65):
            if arbol.ray_cast(Vector((x, y + a, z)), d, r if a > .3 else .26)[0] is not None:
                return None
    return y


if __name__ == '__main__':
    W, arbol = todo(); G = J['gentio']; ojos = {k: Ojo(k) for k in NOMBRE}
    if 'busca' in OPC:
        o = ojos[OPC['busca']]; res = []
        for z in np.arange(-44, 22, .25):
            for x in np.arange(-8.6, 9.01, .25):
                X, Y, Z = o.cuadro((x, 1, z))
                if Z < 2 or abs(X) > 1:
                    continue
                if -36 < z < 3 and abs(x) < 3.05:
                    continue
                y = libre(arbol, x, z)
                if y is None:
                    continue
                v, a, sx = visible(arbol, o, (x, y, z))
                if v > .3:
                    res.append((v * min(a, .45), v, a, sx, x, y, z))
        res.sort(reverse=True); ya = []
        for q in res:
            if all(math.hypot(q[4] - k[4], q[6] - k[6]) > .6 for k in ya):
                ya.append(q)
        for q in ya[:int(OPC.get('n') or 60)]:
            print('x %.2f y %.2f z %.2f  se ve %.0f%%  alto %.2f  en pantalla %+.2f' % (q[4], q[5], q[6], 100 * q[1], q[2], q[3]))
    else:
        suma = {k: 0 for k in ojos}
        for i, g in enumerate(G):
            base = -.45 if g['que'] == 'sienta' else 0; fila = []
            for k, o in ojos.items():
                v, a, sx = visible(arbol, o, g['p'], .72 if base else 1, base); suma[k] += v > .35
                fila.append('%s %3.0f%% %.2f %+.2f' % (k, 100 * v, a, sx) if v > 0 else '%s   .            ' % k)
            print('%2d %-7s (%5.2f, %6.2f)  ' % (i, g['que'], g['p'][0], g['p'][2]) + '   '.join(fila))
        print('se ven bien', suma, 'de', len(G))
