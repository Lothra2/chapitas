"""Lee capturas BVH de la base de Carnegie Mellon (conversion de B. Hahne) y saca
la posicion y el giro de cada articulacion en metros."""
import re
import numpy as np

# Los datos vienen en pulgadas entre 0.45.
METRO = 2.54 / 100 / 0.45


def lee(path):
    s = open(path, encoding='latin1').read().replace('\r', '')
    cab, mov = s.split('MOTION', 1)
    names, parent, off, chans = [], [], [], []
    stack, last, end = [], None, False
    for line in cab.split('\n'):
        w = line.split()
        if not w:
            continue
        if w[0] in ('ROOT', 'JOINT'):
            names.append(w[1])
            parent.append(stack[-1] if stack else -1)
            off.append([0, 0, 0])
            chans.append([])
            last = len(names) - 1
            end = False
        elif w[0] == 'End':
            names.append(names[stack[-1]] + '_fin')
            parent.append(stack[-1])
            off.append([0, 0, 0])
            chans.append([])
            last = len(names) - 1
        elif w[0] == '{':
            stack.append(last)
        elif w[0] == '}':
            stack.pop()
        elif w[0] == 'OFFSET':
            off[last] = [float(x) for x in w[1:4]]
        elif w[0] == 'CHANNELS':
            chans[last] = w[2:]
    m = re.search(r'Frames:\s*(\d+)\s*\n\s*Frame Time:\s*([\d.]+)\s*\n', mov)
    n = int(m.group(1))
    dt = float(m.group(2))
    A = np.array(mov[m.end():].split(), dtype=np.float64)
    nc = sum(len(c) for c in chans)
    A = A[: (len(A) // nc) * nc].reshape(-1, nc)[:n]
    return names, np.array(parent), np.array(off) * METRO, chans, A, dt


def _rot(ax, a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if ax == 'X':
        r = [[o, z, z], [z, c, -s], [z, s, c]]
    elif ax == 'Y':
        r = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        r = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array([[np.broadcast_to(x, a.shape) for x in y] for y in r]), 2, 0)


def huesos(path):
    """Devuelve dt, posiciones {nombre: (n,3)} y giros {nombre: (n,3,3)} globales. El cuadro 0 es la T."""
    names, parent, off, chans, A, dt = lee(path)
    n = len(A)
    P, R = {}, {}
    c = 0
    for i, nm in enumerate(names):
        t = np.broadcast_to(off[i], (n, 3)).copy()
        r = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for ch in chans[i]:
            v = A[:, c]
            c += 1
            if ch.endswith('position'):
                t[:, 'XYZ'.index(ch[0])] += v * METRO
            else:
                r = r @ _rot(ch[0], np.radians(v))
        p = parent[i]
        if p < 0:
            P[nm], R[nm] = t, r
        else:
            pn = names[p]
            P[nm] = P[pn] + np.einsum('nij,nj->ni', R[pn], t)
            R[nm] = R[pn] @ r
    return dt, P, R
