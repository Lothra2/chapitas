"""Que nadie del publico atraviese una pared: pasa cada cuerpo, en cada movimiento, contra la malla del escenario.

    NODE_PATH=$(npm root -g) node tools/gente/saca.mjs http://localhost:5173 lasminas     (con el juego andando)
    python3 tools/gente/cabe.py lasminas            dice quien toca que
    python3 tools/gente/cabe.py lasminas --busca    y a los que no caben les busca un sitio al lado
    python3 tools/gente/cabe.py lasminas --escribe  anota en stage.json lo que cada quien puede hacer ahi (`hace`)

Correr otra vez despues de cada export del lugar o de mover a alguien. Un hueso que cruza una superficie es un cuerpo que
la atraviesa. La piel se mide desde su hueso: lo que asoma del otro lado es lo que se metio.
"""
import sys, json, base64, time, os, math
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector

AQUI = os.path.dirname(os.path.abspath(__file__))
L = sys.argv[1]; OPC = sys.argv[2:]
RUTA = os.path.join(AQUI, '..', '..', 'public', 'assets', 'stage', L)
PASO = 3                                            # uno de cada tres instantes: a 15 por segundo nadie cruza una pared entre dos
PIEL = 0.030                                        # lo que se puede hundir la piel en una pared, una baranda o una tela
PISO = 0.045                                        # en el piso, que se pisa
ASIENTO = 0.075                                     # y donde uno se sienta
PADRE = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
HOJAS = (5, 9, 13, 17, 21)                          # cabeza, manos y puntas de los pies
AIRE = ('follaje', 'luz_', 'halo', 'brillo', 'resplandor', 'charco', 'mancha')      # hojas, luces y dibujos en el piso no son pared
REACCIONA = ['feliz_a', 'feliz_b', 'salta_a', 'risa_a', 'aplaude_a', 'agacha_a', 'quitad_a', 'quitai_a']
BASES = dict(baila=['suelto_a', 'suelto_b', 'suelto_c'], charla=['habla_a', 'oye_a'], mira=['para_b', 'para_c', 'para_a'], sienta=['sienta_a', 'sienta_b', 'sienta_c'], brinda=['vaso_a', 'vaso_b', 'para_v'])   # las de gentio.ts
# con la cerveza en la mano
CON_TRAGO = dict(baila=['suelto_b'], charla=['habla_v', 'oye_v', 'habla_w'], mira=['para_v', 'vaso_b', 'vaso_a'], sienta=['sienta_v', 'sienta_a'], brinda=BASES['brinda'])
ALZA = ['salud_a', 'salud_b', 'risa_v', 'brinda_c', 'agacha_v', 'quitad_v', 'quitai_v']
ZONAS = {1: (7,), 2: (13, 14), 3: (15, 16)}         # vaso, botella y lata: el molde trae los tres y cada quien lleva uno
VIRA = {'quitad': (0, .9, -.9), 'quitai': (0, .9, -.9), 'brinda': (0, .6, -.6)}      # lo que el juego los puede voltear para hacerlo
GIROS = (0, .3, -.3, .6, -.6, .9, -.9, 1.2, -1.2, 1.5, -1.5)
PASOS = (.42, .48, .54, .60, .66, .72)              # a cuanto de su asiento se puede parar

b64 = lambda s, t: np.frombuffer(base64.b64decode(s), t)
rot = lambda q, v: v + 2 * np.cross(q[..., :3], np.cross(q[..., :3], v) + v * q[..., 3:4])


class Cuerpos:
    """Las poses que el juego guarda en la textura de huesos, puestas en unos cuantos puntos de la piel y en los huesos."""

    def __init__(s, D):
        s.filas = D['filas']; s.H = b64(D['huesos'], np.float16).astype(np.float64).reshape(D['filas'], D['ancho'], 4); s.M = []
        for m in D['moldes']:
            z = b64(m['zona'], np.uint8).reshape(-1, m['nz'])[:, 0]; p = b64(m['pos'], np.float32).reshape(-1, 3).astype(float)
            j = b64(m['j'], np.uint8).reshape(-1, 4).astype(int); w = b64(m['w'], np.float32).reshape(-1, 4).astype(float)[:, :3]; w = w / w.sum(1, keepdims=True)
            H = np.array(m['H'], float); jefe = j[np.arange(len(p)), w.argmax(1)]
            # puntos repartidos: el mas lejano de los que ya estan
            el = [int(p[:, 1].argmax())]; d = np.linalg.norm(p - p[el[0]], axis=1); d[np.isin(z, (7, 13, 14, 15, 16))] = 0
            while len(el) < 260:
                k = int(d.argmax()); el.append(k); d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
            vaso = {}
            for q, zz in ZONAS.items():
                v = np.where(np.isin(z, zz))[0]; vaso[q] = v[:: max(1, len(v) // 24)]
            s.M.append(dict(p=p, j=j, w=w, H=H, piel=np.array(el), vaso=vaso, jefe=jefe))

    def pose(s, k, r, vaso):
        """(huesos, piel, de donde sale cada punto de piel) en el marco de la persona."""
        m = s.M[k]; B = s.H[r, k * 44:(k + 1) * 44]; Q = B[0::2] / np.linalg.norm(B[0::2], axis=1, keepdims=True); D = B[1::2]
        T = D[:, :3] * Q[:, 3:] - Q[:, :3] * D[:, 3:] + np.cross(Q[:, :3], D[:, :3])          # la otra mitad del cuaternion doble
        J = rot(Q, m['H']) + T; el = np.concatenate([m['piel'], m['vaso'][vaso]]) if vaso else m['piel']
        j, w, p = m['j'][el, :3], m['w'][el], m['p'][el]
        P = sum((rot(Q[j[:, e]], p) + T[j[:, e]]) * w[:, e:e + 1] for e in range(3))
        # el punto del hueso mas cercano: entre la articulacion y la que le sigue
        h = m['jefe'][el]; hijo = np.array([next((c for c in range(22) if PADRE[c] == i), i) for i in range(22)])[h]
        hijo = np.where(h == 3, 4, hijo); hijo = np.where(h == 0, 1, hijo)
        a, e = J[h], J[hijo] - J[h]; t = np.clip(((P - a) * e).sum(1) / np.maximum(1e-9, (e * e).sum(1)), 0, 1)[:, None]
        return J, P, a + e * t


def escenario():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    fuera = os.dup(1); nada = os.open(os.devnull, os.O_WRONLY); os.dup2(nada, 1)
    bpy.ops.import_scene.gltf(filepath=os.path.join(RUTA, 'stage.glb')); os.dup2(fuera, 1)
    V, F, N, base = [], [], [], 0
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.name.startswith('backdrop'):
            continue
        me = o.data; me.calc_loop_triangles(); W = np.array(o.matrix_world); n = len(me.loop_triangles)
        v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        t = np.empty(n * 3, int); me.loop_triangles.foreach_get('vertices', t); mi = np.empty(n, int); me.loop_triangles.foreach_get('material_index', mi)
        mats = [q.material.name if q.material else '-' for q in o.material_slots] or ['-']
        sirve = np.array([not any(a in mats[i] for a in AIRE) for i in mi], bool)
        V.append(np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])); F.append(t.reshape(-1, 3)[sirve] + base); base += len(v); N += [mats[i] for i in mi[sirve]]
    V = np.concatenate(V); F = np.concatenate(F)
    return V, F, N


class Mundo:
    def __init__(s):
        s.V, s.F, s.N = escenario(); s.lo = s.V[s.F].min(1); s.hi = s.V[s.F].max(1)

    def cerca(s, p, r=2.6):
        p = np.array(p); sel = np.where(((s.hi >= p - [r, 1.6, r]) & (s.lo <= p + [r, 2.6, r])).all(1))[0]
        return BVHTree.FromPolygons([Vector(x) for x in s.V[s.F[sel]].reshape(-1, 3)], [(3 * k, 3 * k + 1, 3 * k + 2) for k in range(len(sel))], epsilon=0.0), sel


def mide(C, W, arbol, sel, g, clip, tope=None):
    """Lo peor de un movimiento, en todo lo que el juego lo puede voltear para hacerlo."""
    return max(mide_uno(C, W, arbol, sel, g, clip, tope, v) for v in VIRA.get(clip['nombre'].split('_')[0], (0,)))


def mide_uno(C, W, arbol, sel, g, clip, tope, vira):
    """(hueso que cruza, hondo, material, alto). `tope` corta apenas algo no cabe."""
    c, s = math.cos(g['rumbo']), math.sin(g['rumbo']); p = np.array(g['p']); off = np.zeros(3); peor = (False, 0.0, '', 0.0)
    if g['que'] == 'sienta' and not clip['sienta']:
        off = np.array([0, -g['baja'] / g['tam'], g['paso']])
    al = lambda A: (lambda B: np.column_stack([B[:, 0] * c + B[:, 2] * s, B[:, 1], B[:, 2] * c - B[:, 0] * s]) + p)((A + off) * g['tam'])
    for r in range(clip['fila'], clip['fila'] + clip['n'], PASO):
        J, P, O = C.pose(g['molde'], r, g['trago'])
        if vira:                                    # alrededor de su cadera, como Gentio.voltea
            e, cv, sv = J[0] * [1, 0, 1], math.cos(vira), math.sin(vira)
            J, P, O = (np.column_stack([(A - e)[:, 0] * cv + (A - e)[:, 2] * sv, A[:, 1], (A - e)[:, 2] * cv - (A - e)[:, 0] * sv]) + e for A in (J, P, O))
        J, P, O = al(J), al(P), al(O)
        for i in range(1, 22):
            a = J[PADRE[i]]; d = J[i] - a; n = float(np.linalg.norm(d))
            hit = arbol.ray_cast(Vector(a), Vector(d / n), n)
            if hit[0] is not None:
                y = hit[0].y - p[1]
                if g['que'] == 'sienta' and clip['sienta'] and abs(y) < .05 and i in (14, 18, 15, 19):
                    continue
                if hit[1].y > .7 and y < .05 and i in (16, 17, 20, 21):
                    continue
                return (True, n, W.N[sel[hit[2]]], y) if tope is not None else max(peor, (True, n - hit[3], W.N[sel[hit[2]]], y))
        d = P - O; n = np.linalg.norm(d, axis=1)
        for k in np.where(n > .012)[0]:
            hit = arbol.ray_cast(Vector(O[k]), Vector(d[k] / n[k]), n[k] - .003)
            if hit[0] is None:
                continue
            h = n[k] - hit[3]; y = hit[0].y - p[1]; pies = -g['baja'] if g['que'] == 'sienta' else 0
            libre = PISO if hit[1].y > .7 and y < pies + .05 else ASIENTO if g['que'] == 'sienta' and y < .06 else PIEL
            if h > libre:
                if tope is not None:
                    return (False, h, W.N[sel[hit[2]]], y)
                peor = max(peor, (False, h, W.N[sel[hit[2]]], y))
    return peor


def movimientos(D, g):
    CL = {c['nombre']: c for c in D['clips']}; base = g['base'][:1] if g['pareja'] >= 0 else (CON_TRAGO if g['trago'] else BASES)[g['que']]
    if g['trago'] and g['pareja'] < 0:
        if g['que'] == 'sienta':
            return CL, base, ['salud_s'] + (['toma_s'] if g['trago'] == 2 else [])
        return CL, base, ['toma_b' if g['trago'] == 2 else 'toma_a'] + ALZA
    re = [] if g['pareja'] >= 0 else ['aplaude_s'] if g['que'] == 'sienta' else []
    re += [n for n in REACCIONA if n in CL and not (g['que'] == 'sienta' and n.startswith(('aplaude', 'agacha', 'quita'))) and not (g['pareja'] >= 0 and not n.startswith('feliz'))]
    return CL, base, re


def prueba(C, W, arbol, sel, g, CL, base, re, corta=None):
    """Que cabe y que no. El que esta sentado prueba ademas a cuantos pasos de su puesto celebra mejor."""
    R = {n: mide(C, W, arbol, sel, g, CL[n], corta) for n in base + re if g['que'] != 'sienta' or CL[n]['sienta']}
    if g['que'] != 'sienta':
        return g['paso'], R
    mejor = None
    for paso in PASOS:
        q = dict(g, paso=paso); r = {n: mide(C, W, arbol, sel, q, CL[n], corta) for n in re if not CL[n]['sienta']}; k = sum(v[1] == 0 for v in r.values())
        if mejor is None or k > mejor[0]:
            mejor = (k, paso, r)
        if k == len(r):
            break
    return mejor[1], {**R, **mejor[2]}


def main():
    D = json.load(open(os.path.join(AQUI, 'work', L + '.json'))); C = Cuerpos(D); W = Mundo(); t0 = time.time()
    quien = [int(x) for x in next((o.split('=')[1] for o in OPC if o.startswith('--quien=')), '').split(',') if x]
    hace = {}; pasos = {}; mal = []
    for i, g in enumerate(D['gente']):
        if quien and i not in quien:
            continue
        CL, base, re = movimientos(D, g); arbol, sel = W.cerca(g['p']); pasos[i], R = prueba(C, W, arbol, sel, g, CL, base, re)
        si = [n for n, q in R.items() if q[1] == 0]; hace[i] = si; no = {n: q for n, q in R.items() if q[1] > 0}
        b = [n for n in base if n in si]; f = [n for n in re if n in si and n.startswith(('feliz', 'salta', 'aplaude', 'salud'))]
        if no:
            print('%2d %-7s (%.2f, %.2f, %.2f)%s' % (i, g['que'], *g['p'], '' if b and f else '   NO CABE' if not b else '   no puede celebrar'))
            print('      si: %s' % ' '.join(si)); print('      no: ' + ', '.join('%s %s%.0f cm %s a %.2f' % (n, 'HUESO ' if q[0] else '', q[1] * 100, q[2], q[3]) for n, q in no.items()))
        if not b or not f:
            mal.append(i)
        if '--busca' in OPC and (no if '--todos' in OPC else i in mal):
            busca(D, C, W, g, i, CL, base, re)
    pegados = [] if quien else vecinos(C, D, hace, pasos)
    flojos = [i for i, h in hace.items() if not any(n.split('_')[0] in ('feliz', 'salta', 'aplaude', 'salud') for n in h)]
    print('%s: %d personas, %d por mover %s, %d parejas pegadas, sin celebracion %s, %.0f s' % (L, len(D['gente']), len(mal), mal, len(pegados), flojos, time.time() - t0))
    if '--escribe' in OPC:
        ruta = os.path.join(RUTA, 'stage.json'); j = json.load(open(ruta)); assert len(j['gentio']) == len(D['gente'])
        for i, q in enumerate(j['gentio']):
            q['hace'] = hace[i]; q.pop('paso', None)
            if q['que'] == 'sienta' and pasos[i] != .42:
                q['paso'] = pasos[i]
        json.dump(j, open(ruta, 'w'), ensure_ascii=False, separators=(',', ':')); print('anotado en stage.json')
    return mal


T0 = time.time()
# grosor de cada hueso, para medir a dos vecinos entre si: (articulacion, la que le sigue, radio)
HUESO = [(0, 1, .13), (1, 2, .12), (2, 3, .12), (3, 4, .10), (4, 5, .06), (5, 5, .10), (7, 8, .045), (8, 9, .04), (9, 9, .045), (11, 12, .045), (12, 13, .04), (13, 13, .045), (14, 15, .07), (15, 16, .05), (18, 19, .07), (19, 20, .05)]


def barrido(C, g, clip):
    """Por donde pasa el cuerpo en todo un movimiento: puntos con su grosor."""
    c, s = math.cos(g['rumbo']), math.sin(g['rumbo']); off = np.array([0, -g['baja'] / g['tam'], g['paso']]) if g['que'] == 'sienta' and not clip['sienta'] else np.zeros(3)
    P, R = [], []
    for r in range(clip['fila'], clip['fila'] + clip['n'], 5):
        J = (C.pose(g['molde'], r, False)[0] + off) * g['tam']; J = np.column_stack([J[:, 0] * c + J[:, 2] * s, J[:, 1], J[:, 2] * c - J[:, 0] * s]) + np.array(g['p'])
        for a, b, w in HUESO:
            for t in ((0,) if a == b else (.15, .5, .85)):
                P.append(J[a] + (J[b] - J[a]) * t + ([0, .08, 0] if a == b == 5 else 0)); R.append(w)
    return np.array(P), np.array(R)


def vecinos(C, D, hace, pasos):
    """Dos que estan cerca no se pueden meter uno en el otro, hagan lo que hagan y cuando lo hagan. Se quita la celebracion que mas estorba."""
    from scipy.spatial import cKDTree
    CL = {c['nombre']: c for c in D['clips']}; G = [dict(g, paso=pasos[i]) for i, g in enumerate(D['gente'])]; S = {}; mal = []
    esquiva = lambda n: n.startswith(('agacha', 'quita'))      # se mide por donde pasan en todo el movimiento, y esto dura un momento: que se rocen no importa
    def b(i, n):
        if (i, n) not in S:
            P, R = barrido(C, G[i], CL[n]); S[i, n] = [(cKDTree(P[R == w]), P[R == w], w) for w in np.unique(R)]
        return S[i, n]
    def hondo(i, a, j, c):
        return max(wi + wj - float(ti.query(pj, distance_upper_bound=.5)[0].min()) for ti, _, wi in b(i, a) for _, pj, wj in b(j, c))
    for i in range(len(G)):
        for j in range(i):
            if G[i]['pareja'] == j or math.dist(G[i]['p'], G[j]['p']) > 1.7:
                continue
            # cuando chocan las botellas se acercan a proposito
            Q = {(a, c): hondo(i, a, j, c) for a in hace[i] for c in hace[j] if not (a == c == 'brinda_c')}; Q = {k: v for k, v in Q.items() if v > (.17 if any(esquiva(n) for n in k) else .03)}
            while Q:
                cuenta = {}
                for a, c in Q:
                    cuenta[0, a] = cuenta.get((0, a), 0) + 1; cuenta[1, c] = cuenta.get((1, c), 0) + 1
                fija = lambda k: k[1].split('_')[0] in ('para', 'habla', 'oye', 'vaso', 'sienta', 'baila', 'suelto')
                celebra = lambda n: n.startswith(('feliz', 'salta', 'aplaude', 'salud'))
                ultima = lambda k: celebra(k[1]) and sum(map(celebra, hace[(i, j)[k[0]]])) < 2         # a nadie se le quita la unica que le queda, si se puede
                k = max(cuenta, key=lambda k: (not fija(k), not ultima(k), cuenta[k]))
                if fija(k) and sum(fija((0, n)) for n in hace[(i, j)[k[0]]]) < 2:
                    mal.append((j, i, max(Q.values()), max(Q, key=Q.get))); break
                hace[(i, j)[k[0]]].remove(k[1]); Q = {q: v for q, v in Q.items() if q[k[0]] != k[1]}
    for j, i, h, q in mal:
        print('   %d y %d se meten %.0f cm uno en el otro: %s con %s' % (j, i, h * 100, q[1], q[0]))
    return mal


def busca(D, C, W, g, i, CL, base, re):
    """El sitio mas cercano donde quepa lo que hace siempre y la mayor cantidad de celebraciones, sin moverlo de su piso."""
    arbol, sel = W.cerca(g['p'], 3.4); mejor = []
    piso = -g['baja'] if g['que'] == 'sienta' else 0.0
    otros = [q['p'] for k, q in enumerate(D['gente']) if k != i]
    for r in np.arange(0, .85, .07):
        for a in np.linspace(0, 2 * np.pi, max(1, int(r * 40)), endpoint=False):
            x, z = g['p'][0] + r * math.cos(a), g['p'][2] + r * math.sin(a)
            if any(math.hypot(x - o[0], z - o[2]) < .62 and abs(o[1] - g['p'][1]) < 1 for o in otros):
                continue
            pisos = [arbol.ray_cast(Vector((x + u, g['p'][1] + .5, z + v)), Vector((0, -1, 0)), 1.6)[0] for u, v in ((0, 0), (.14, 0), (-.14, 0), (0, .14), (0, -.14))]
            if any(h is None for h in pisos):
                continue
            y = float(np.median([h.y for h in pisos]))
            if abs(y - g['p'][1]) > .09 or max(abs(h.y - y) for h in pisos) > .03:
                continue
            # que se vea desde la calle: adentro de la casa cabe cualquiera
            pecho = Vector((x, y + (.5 if g['que'] == 'sienta' else 1.3), z)); a_ = Vector((0.0, pecho.y, z)) - pecho; h = arbol.ray_cast(pecho, a_.normalized(), min(a_.length, 3.0))
            if h[0] is not None and h[1].dot(a_) > 0:
                continue
            for dy in GIROS:
                if g['que'] == 'mira' and math.sin(g['rumbo'] + dy) * -np.sign(x) < .3:
                    continue                                    # viendo para la calle, no para adentro de su casa
                q = dict(g, p=[x, y, z], rumbo=g['rumbo'] + dy)
                b = [n for n in base if mide(C, W, arbol, sel, q, CL[n], 0)[1] == 0]
                if not b:
                    continue
                _, R = prueba(C, W, arbol, sel, q, CL, [], re, 0); f = [n for n in re if R[n][1] == 0]
                mejor.append((len(b) * 1.0 + 1.6 * len([n for n in f if not n.startswith('toma')]) - 2.2 * r - .8 * abs(dy), round(x, 2), round(y, 3), round(z, 2), round(q['rumbo'], 2), b, f))
        if mejor and max(mejor)[0] > len(base) + 1.6 * 3:
            break
        if time.time() - T0 > 100:
            break
    for m in sorted(mejor, key=lambda m: -m[0])[:3]:
        print('      -> (%.2f, %.3f, %.2f) rumbo %.2f: %s | %s' % (*m[1:5], ' '.join(m[5]), ' '.join(m[6])))
    if not mejor:
        print('      -> aqui cerca no hay donde ponerlo')


if __name__ == '__main__':
    sys.exit(1 if main() and '--busca' not in OPC else 0)
