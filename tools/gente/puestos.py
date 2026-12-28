#!/usr/bin/env python3
"""Donde se para la gente que no juega en los dos primeros lugares (clave `gentio` de stage.json).

La Parroquia y la Cancha de Honor traen los suyos desde su propio export. Este se corre despues del export de Las Minas
o de Petroleo, que no saben de esto:   python3 tools/gente/puestos.py

p    = el piso entre los pies, o el centro del asiento si se sienta
mira = el punto [x, z] que tiene de frente
pies = alto del piso donde apoya los pies el que se sienta
Los altos se midieron sobre la malla. Nadie por donde corre la chapa: ni en la calle ni en la acera antes de la ultima raya, y los balcones ya eran pared.
Despues de mover a alguien hay que correr saca.mjs y `cabe.py <lugar> --escribe`: miden que no atraviese nada y anotan lo que ahi puede hacer.
"""
import json, math, os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'assets', 'stage')


def e(x, y, z, que, mx, mz, **k):
    return dict(p=[x, y, z], mira=[mx, mz], que=que, **k)


def g(x, y, z, que, rumbo, **k):
    """Con el rumbo en radianes: 0 es hacia el que batea y positivo hacia la derecha de la calle."""
    return e(x, y, z, que, round(x + 3 * math.sin(rumbo), 2), round(z + 3 * math.cos(rumbo), 2), **k)


LUGARES = {
    'lasminas': [
        # los balcones: vista de palco. Tienen 60 cm de fondo: de frente a la calle, o en la puerta
        g(3.24, 3.05, -15.45, 'mira', -1.85),
        g(-3.21, 3.05, -23.08, 'mira', 1.85),
        g(3.52, 3.05, 1.25, 'mira', -2.1), g(3.6, 3.05, 0.55, 'charla', 0.44),
        g(-3.39, 3.0, -5.37, 'mira', 1.22),
        # el mirador, detras del que batea
        e(-3.35, -0.102, 12.47, 'sienta', -2.2, 2.0, pies=-0.884), e(-2.6, -0.102, 12.47, 'sienta', -1.8, 2.0, pies=-0.884),
        e(3.5, -0.102, 12.47, 'sienta', 1.8, 2.0, pies=-0.916), e(4.3, -0.102, 12.47, 'sienta', 2.4, 2.0, pies=-0.967),
        e(-5.05, -0.352, 9.0, 'brinda', -4.2, 9.9), e(-4.25, -0.488, 9.75, 'charla', -5.0, 9.1),
        # la gente de mas arriba, despues de la ultima raya
        g(3.45, 3.0, -36.1, 'mira', -1.2),
        g(-3.42, 0.15, -39.3, 'charla', 2.19), e(-3.36, 0.15, -40.15, 'brinda', -3.4, -39.2),
        e(3.45, 0.15, -41.6, 'mira', 1.5, -20.0),
    ],
    'ucv': [
        # el cafetin y la plaza, detras del que batea
        e(1.55, 0.64, 9.55, 'brinda', 2.3, 9.0), e(2.35, 0.64, 9.0, 'charla', 1.6, 9.5),
        e(-2.75, 0.64, 8.75, 'charla', -3.6, 9.1), g(-3.9, 0.64, 9.15, 'mira', 1.43),
        e(-10.8, 1.07, 9.42, 'sienta', -10.6, 2.0, pies=0.64), e(-10.1, 1.07, 9.45, 'sienta', -8.6, 2.0, pies=0.64),
        # la partida de domino que no se acaba, con uno parado mirando las piedras
        e(-7.2, 1.06, 10.7, 'sienta', -6.4, 9.9, pies=0.64), e(-5.6, 1.06, 10.7, 'sienta', -6.4, 9.9, pies=0.64), e(-7.2, 1.06, 9.1, 'sienta', -6.4, 9.9, pies=0.64),
        e(-8.0, 0.64, 9.9, 'mira', -6.4, 9.9),
        # el pasillo techado
        e(-6.55, 0.15, -14.3, 'charla', -6.9, -15.2), e(-6.95, 0.15, -15.15, 'brinda', -6.5, -14.2),
        e(-6.7, 0.15, -20.6, 'mira', -1.0, -10.0),
        e(-6.6, 0.15, -9.0, 'mira', -1.0, -2.0),
        # la acera del patio y el pasillo de bovedas del fondo
        e(-5.35, 0.15, -36.5, 'charla', -6.2, -36.8), e(-6.2, 0.15, -36.75, 'mira', -2.0, -20.0),
        e(-5.0, 0.15, -54.75, 'charla', -4.15, -54.7), e(-4.2, 0.15, -54.6, 'brinda', -5.0, -54.65),
        e(4.9, 0.15, -54.9, 'mira', 1.0, -30.0),
    ],
}

if __name__ == '__main__':
    for id_, lista in LUGARES.items():
        ruta = os.path.join(RAIZ, id_, 'stage.json')
        j = json.load(open(ruta))
        j['gentio'] = lista
        json.dump(j, open(ruta, 'w'), ensure_ascii=False, separators=(',', ':'))
        print(id_, len(lista), 'personas')
