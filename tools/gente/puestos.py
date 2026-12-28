#!/usr/bin/env python3
"""Donde se para la gente que no juega en los dos primeros lugares (clave `gentio` de stage.json).

La Parroquia y la Cancha de Honor traen los suyos desde su propio export. Este se corre despues del export de Las Minas
o de Petroleo, que no saben de esto:   python3 tools/gente/puestos.py

p    = el piso entre los pies, o el centro del asiento si se sienta
mira = el punto [x, z] que tiene de frente
pies = alto del piso donde apoya los pies el que se sienta
Los altos se midieron sobre la malla. Nadie por donde corre la chapa: ni en la calle ni en la acera antes de la ultima raya, y los balcones ya eran pared.
"""
import json, os

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'assets', 'stage')


def e(x, y, z, que, mx, mz, **k):
    return dict(p=[x, y, z], mira=[mx, mz], que=que, **k)


LUGARES = {
    'lasminas': [
        # los balcones: vista de palco
        e(3.1, 3.05, -15.35, 'mira', 0.5, -5.0), e(3.1, 3.05, -16.15, 'charla', 1.6, -12.0),
        e(-3.1, 3.05, -22.3, 'mira', -0.4, -8.0),
        e(3.08, 3.05, 0.55, 'charla', 0.2, 0.6), e(3.08, 3.05, 1.45, 'mira', 0.0, -4.0),
        e(-3.08, 3.0, -5.25, 'mira', -0.3, -2.0),
        # el mirador, detras del que batea
        e(-3.35, -0.102, 12.47, 'sienta', -2.2, 2.0, pies=-0.884), e(-2.6, -0.102, 12.47, 'sienta', -1.8, 2.0, pies=-0.884),
        e(3.5, -0.102, 12.47, 'sienta', 1.8, 2.0, pies=-0.916), e(4.3, -0.102, 12.47, 'sienta', 2.4, 2.0, pies=-0.967),
        e(-5.05, -0.374, 9.0, 'brinda', -4.2, 9.9), e(-4.25, -0.502, 9.75, 'charla', -5.0, 9.1),
        # la gente de mas arriba, despues de la ultima raya
        e(3.1, 3.0, -36.0, 'mira', 0.6, -20.0),
        e(-3.42, 0.15, -39.3, 'charla', -3.3, -40.3), e(-3.36, 0.15, -40.15, 'brinda', -3.4, -39.2),
        e(3.45, 0.15, -41.6, 'mira', 1.5, -20.0),
    ],
    'ucv': [
        # el cafetin y la plaza, detras del que batea
        e(1.55, 0.64, 9.55, 'brinda', 2.3, 9.0), e(2.35, 0.64, 9.0, 'charla', 1.6, 9.5),
        e(-2.75, 0.64, 8.75, 'charla', -3.6, 9.1), e(-3.55, 0.64, 9.15, 'mira', -1.6, 0.0),
        e(-10.75, 1.02, 9.62, 'sienta', -5.0, 1.0, pies=0.64), e(-10.05, 1.02, 9.62, 'sienta', -4.6, 1.0, pies=0.64),
        # el pasillo techado
        e(-6.55, 0.15, -14.3, 'charla', -6.9, -15.2), e(-6.95, 0.15, -15.15, 'brinda', -6.5, -14.2),
        e(-6.7, 0.15, -20.6, 'mira', -1.0, -10.0),
        e(-6.6, 0.15, -9.0, 'mira', -1.0, -2.0),
        # la acera del patio y el anden del fondo
        e(-5.35, 0.15, -36.5, 'charla', -6.2, -36.8), e(-6.2, 0.15, -36.75, 'mira', -2.0, -20.0),
        e(-4.9, 0.3, -57.3, 'charla', -4.1, -57.3), e(-4.1, 0.3, -57.35, 'brinda', -4.9, -57.2),
        e(4.9, 0.3, -57.3, 'mira', 1.0, -30.0),
    ],
}

if __name__ == '__main__':
    for id_, lista in LUGARES.items():
        ruta = os.path.join(RAIZ, id_, 'stage.json')
        j = json.load(open(ruta))
        j['gentio'] = lista
        json.dump(j, open(ruta, 'w'), ensure_ascii=False, separators=(',', ':'))
        print(id_, len(lista), 'personas')
