"""Las cervezas que la gente dejo por ahi: en el techo del carro, sobre la cava, en el piso al lado de la silla, y las que quedan en las gaveras.

    python3 tools/gente/cervezas.py parroquia           las busca, y dice donde quedaron
    python3 tools/gente/cervezas.py parroquia --escribe las anota en stage.json (`cervezas`), despues de cada export

Cada una se deja caer sobre la malla del lugar, al alcance de alguien de su grupo y donde la vea la camara que ve a ese grupo:
si el grupo no vino esa noche, sus cervezas tampoco estan.  Cada anotacion es [x, y, z, que, giro, echada, grupo]:
que 0 botella abierta, 1 lata, 2 vaso, 3 botella con su chapa.
"""
import sys, os, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cabe
from mathutils.bvhtree import BVHTree
from mathutils import Vector as V

L = sys.argv[1]; ESCRIBE = '--escribe' in sys.argv
RUTA = os.path.join(cabe.RUTA, 'stage.json')
ALTO = {0: .229, 1: .122, 2: .098, 3: .229}; RADIO = {0: .0305, 1: .0325, 2: .036, 3: .0305}
NO = ('vidrio', 'luz', 'neon', 'corneta', 'letras', 'road', 'cromo', 'malla', 'tela')     # donde nadie apoya una botella
# gaveras con botellas y cavas abiertas: x, d, alto de su fondo falso, giro, cuantas de 24 quedan
GAVERAS = dict(parroquia=[(-5.96, -6.0, .54, .38, 15), (4.70, -5.53, .27, -.3, 13), (-6.65, 2.25, 0, .15, 17), (5.06, 2.36, .27, .02, 14), (5.10, 1.75, 0, 1.4, 18)])
HIELO = dict(parroquia=[(4.05, -5.75, .27, .35, 7)])


def main():
    J = json.load(open(RUTA)); W = cabe.Mundo(); r = np.random.default_rng(11); T = W.V[W.F]
    sel = np.where((T[..., 0].max(1) > -9.5) & (T[..., 0].min(1) < 9.5) & (T[..., 2].max(1) > -31) & (T[..., 2].min(1) < 13) & (T[..., 1].min(1) < 3))[0]
    A = BVHTree.FromPolygons([V(p) for p in T[sel].reshape(-1, 3)], [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(len(sel))], epsilon=0.0)
    mat = lambda k: W.N[sel[k]]
    G = J['gentio']; out = []; puestas = []
    ojo = {v: np.array(J['cameras'][n]['pos']) for v, n in (('b', 'bateador'), ('l', 'pitcher'))}

    def cae(x, z, de, que, echada):
        """Donde queda parada, o None: el sitio tiene que ser plano y estar despejado."""
        R = .11 if echada else RADIO[que]; ys = []; h0 = None
        for u, w in ((0, 0), (R, 0), (-R, 0), (0, R), (0, -R), (.7 * R, .7 * R), (-.7 * R, -.7 * R)):
            h = A.ray_cast(V((x + u, de, z + w)), V((0, -1, 0)), de + .1)
            if h[0] is None or h[1].y < .96:
                return None
            ys.append(h[0].y); h0 = h0 or h
        y = max(ys)
        if y - min(ys) > (.006 if y > .25 else .012):
            return None
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):                 # nada pegado a los lados, ni encima
            for k in ((.03,) if echada else (.02, .10, .20)):
                if A.ray_cast(V((x, y + k, z)), V((math.cos(a), 0, math.sin(a))), R + .05)[0] is not None:
                    return None
        return y, mat(h0[2])

    def se_ve(p, v):
        d = ojo[v] - p; n = np.linalg.norm(d); h = A.ray_cast(V(p), V(d / n), n - .3); return h[0] is None

    grupos = {}
    for g in G:
        if g.get('grupo'):
            grupos.setdefault(g['grupo'], []).append(g)
    for nombre, de in sorted(grupos.items()):
        beben = [g for g in de if g.get('trago')] or de; sienta = [g for g in de if g['que'] == 'sienta']; v = nombre[0]; quedan = []
        baila = [g for g in de if g['que'] == 'baila']
        gusto = [dict(botella=0, lata=1, vaso=2)[g['trago']] for g in beben if g.get('trago')] or [0]
        pies = [np.array(g['p']) for g in de]
        for arriba, n in ((True, 1 + len(beben)), (False, 1 + len(beben) // 2 + len(sienta))):
            can = []
            for _ in range(5200 if arriba else 1600):
                b = np.array(beben[r.integers(len(beben))]['p']); a = r.uniform(0, 2 * np.pi); l = r.uniform(.42, 1.85 if baila else 1.12) if arriba else r.uniform(.26, .62); x, z = b[0] + l * math.sin(a), b[2] + l * math.cos(a)
                if min(math.hypot(x - q[0], z - q[2]) for q in pies) < (.36 if arriba else .25) or (abs(x) < 3.12 and -36 < z < 3):
                    continue
                que = int(gusto[r.integers(len(gusto))]) if r.random() < .8 else int(r.choice([0, 0, 1, 2])); echada = not arriba and que < 2 and r.random() < .35
                q = cae(x, z, 1.95 if arriba else b[1] + .25, que, echada)
                if q is None or (q[0] < b[1] + .28) == arriba or (arriba and any(m in q[1] for m in NO)):
                    continue
                y = q[0]; ve = se_ve(np.array([x, y + ALTO[que] * .6, z]), v)
                can.append((-(3.0 if ve else 0) + l * .8 + r.uniform(0, .5), x, y, z, que, echada))
            can.sort(); k = 0
            for c in can:
                if k >= n:
                    break
                p = np.array(c[1:4]); lej = min([9] + [float(np.hypot(p[0] - q[0], p[2] - q[2])) for q in quedan])
                if lej < (.10 if arriba else .22) or (k and arriba and lej > .55 and k < n - 1):       # las del techo van juntas, como las dejan
                    continue
                quedan.append(p); k += 1; out.append([round(c[1], 3), round(c[2], 4), round(c[3], 3), c[4], round(float(r.uniform(0, 6.28)), 2), int(c[5]), nombre]); puestas.append((nombre, 'arriba' if arriba else 'piso', c[4], c[5], c[0] < -1.5))
    for lista, dentro in ((GAVERAS, True), (HIELO, False)):
        for x, d, g, yaw, n in lista.get(L, []):
            sitios = [((i - 1.5) * .066, (k - 2.5) * .067) for i in range(4) for k in range(6)] if dentro else [(r.uniform(-.21, .21), r.uniform(-.09, .09)) for _ in range(60)]
            r.shuffle(sitios); van = []
            for u, w in sitios:
                if len(van) >= n:
                    break
                if not dentro and any(math.hypot(u - a, w - b) < .078 for a, b in van):
                    continue
                van.append((u, w)); X = x + u * math.cos(yaw) - w * math.sin(yaw); D = d + u * math.sin(yaw) + w * math.cos(yaw)
                lata = not dentro and r.random() < .35
                out.append([round(X, 3), round(g + (.078 if dentro else .02 if lata else -.075) + r.uniform(-.004, .004), 4), round(-D, 3), 1 if lata else 3, round(float(r.uniform(0, 6.28)), 2), 0, ''])
    print(L, len(out), 'cervezas:', {g: (sum(p[0] == g and p[1] == 'arriba' for p in puestas), sum(p[0] == g and p[1] == 'piso' for p in puestas), sum(p[0] == g and p[4] for p in puestas)) for g in sorted(grupos)}, '(arriba, piso, a la vista)')
    if ESCRIBE:
        J['cervezas'] = out; json.dump(J, open(RUTA, 'w'), ensure_ascii=False, separators=(',', ':')); print('anotadas en stage.json')


main()
