"""The cars of La Parroquia: invented designs, no badge, made by code.

A body is four smooth sheets (sides, bonnet and boot, cabin, roof) described by the drawings of `MODELOS`: two outlines seen from
above, three profiles (side, nose, tail), the line of the bonnet and the line of the roof.  Windows, wheel arches, lamps, bumpers
and the lid of the boot are outlines drawn on the sheets and cut exactly (lamina.py); the lid then turns on its hinge.  The gaps
between panels, handles, mouldings and dirt are painted on the same sheets (carro_tex.py).

Car space: x to the right, y forward (0 = rear bumper, L = nose), z up, metres.  `arma(...)` adds one car to the mesh builder.
"""
import math
import numpy as np
import lamina as LA
from lamina import ss, curva, Planta, Malla, base_bs, sd_poli, redondo, rejilla
import kit as K

TAU = 2 * math.pi


def R(*a):                      # a row of a profile: fraction towards the inner outline, outward offset, height = a + b * height of the edge
    return a


def rel(h0, r):
    """Height that goes from h0 (r = 0) to the edge of the bonnet (r = 1)."""
    return (h0 * (1 - r), r)


# ------------------------------------------------------------------ the drawings
def _chispa():
    """Small three door hatch of the nineties, lowered, with skirts."""
    m = dict(L=3.80, ruedas=(0.63, 3.05), rr=0.295, ra=0.338, via=0.715, anc=0.195, piso=0.17)
    m["C"] = [(0, 3.80), (0.30, 3.795), (0.58, 3.745), (0.755, 3.62), (0.815, 3.35), (0.822, 2.9), (0.826, 2.3), (0.826, 1.7), (0.822, 1.1), (0.812, 0.6),
              (0.795, 0.22), (0.72, 0.045), (0.42, 0.0), (0, 0)]
    m["D"] = [(0, 3.655), (0.28, 3.65), (0.52, 3.61), (0.665, 3.50), (0.715, 3.26), (0.737, 2.85), (0.756, 2.3), (0.762, 1.7), (0.757, 1.1), (0.745, 0.6),
              (0.718, 0.27), (0.63, 0.135), (0.38, 0.10), (0, 0.095)]
    m["capo"] = curva([0, 0.4, 1.2, 2.2, 2.6, 2.85, 3.2, 3.5, 3.66, 3.8], [0.965, 0.965, 0.945, 0.925, 0.915, 0.895, 0.835, 0.765, 0.705, 0.64])
    m["cae"] = curva([0, 2.4, 3.0, 3.8], [0.012, 0.015, 0.05, 0.05])
    m["lado"] = [R(.30, 0, .20, 0), R(.04, 0, .165, 0), R(0, .004, .185, 0), R(0, .006, .285, 0), R(.03, 0, .33, 0), R(.02, .004, .46, 0), R(0, .006, .60, 0), R(0, .006, .665, 0),
                 R(.10, 0, *rel(.665, .30)), R(.30, 0, *rel(.665, .78)), R(.46, 0, -.012, 1), R(.72, 0, .004, 1), R(1, 0, 0, 1)]
    m["frente"] = [R(.6, 0, .22, 0), R(.14, 0, .175, 0), R(-.02, 0, .20, 0), R(-.02, 0, .30, 0), R(.02, 0, .37, 0), R(0, 0, .47, 0), R(.06, 0, .515, 0), R(.18, 0, .53, 0),
                   R(.24, 0, .565, 0), R(.40, 0, -.045, 1), R(.55, 0, -.012, 1), R(.80, 0, 0, 1), R(1, 0, 0, 1)]
    m["cola"] = [R(.7, 0, .26, 0), R(.20, 0, .21, 0), R(-.04, 0, .235, 0), R(-.05, 0, .36, 0), R(-.02, 0, .47, 0), R(.03, 0, .545, 0), R(.36, 0, .565, 0), R(.44, 0, .60, 0),
                 R(.52, 0, .70, 0), R(.66, 0, *rel(.60, .78)), R(.78, 0, -.018, 1), R(.90, 0, -.002, 1), R(1, 0, 0, 1)]
    m["B"] = [(0, 2.93), (0.30, 2.915), (0.565, 2.82), (0.692, 2.63), (0.722, 2.25), (0.735, 1.7), (0.735, 1.1), (0.722, 0.62), (0.68, 0.32), (0.55, 0.185), (0.28, 0.15), (0, 0.145)]
    m["A"] = [(0, 2.06), (0.24, 2.05), (0.45, 2.00), (0.545, 1.87), (0.572, 1.62), (0.585, 1.35), (0.585, 1.08), (0.575, 0.80), (0.54, 0.575), (0.43, 0.47), (0.22, 0.44), (0, 0.435)]
    m["techo"] = curva([0.3, 0.5, 0.8, 1.3, 1.7, 1.95, 2.1], [1.355, 1.375, 1.395, 1.41, 1.40, 1.375, 1.35])
    m["comba"] = 0.045; m["borde"] = 0.055; m["panza"] = 0.022
    m["vidrios"] = dict(
        lat=[redondo([(2.47, .955), (1.985, 1.285), (1.24, 1.315), (1.24, .965)], [.03, .05, .02, .02]),
             redondo([(1.155, .97), (1.155, 1.313), (.72, 1.285), (.42, 1.03), (.47, .985)], [.02, .02, .07, .05, .05])],
        par=dict(base=.615, arriba=.475, h0=.055, h1=.075), lun=dict(base=.515, arriba=.44, h0=.09, h1=.075))
    m["faro"] = redondo([(.40, .575), (.86, .585), (.93, .70), (.47, .705)], [.04, .05, .03, .03])
    m["stop"] = redondo([(.61, .625), (.94, .64), (.99, .88), (.715, .90)], [.03, .04, .03, .03])
    m["parrilla"] = [redondo([(-.40, .235), (.40, .235), (.47, .37), (-.47, .37)], .035)]
    m["placa_t"] = (0.0, .43); m["placa_d"] = (0.0, .445)
    m["tapa"] = dict(tipo="portalon", w0=.515, w1=.585, h0=.60, bis=(.47, 1.385), ang=82.0)
    m["puertas"] = [[(2.50, .26), (2.60, .60), (2.56, .93)], [(1.20, .26), (1.20, .955)], [(2.50, .26), (1.20, .26)]]
    m["manilla"] = [(1.36, .80)]
    m["moldura"] = (.52, .60)
    m["alero"] = True
    return m


def _centella():
    """Four door saloon."""
    m = dict(L=4.28, ruedas=(0.92, 3.44), rr=0.30, ra=0.342, via=0.725, anc=0.195, piso=0.18)
    m["C"] = [(0, 4.28), (0.30, 4.275), (0.58, 4.225), (0.76, 4.10), (0.825, 3.80), (0.835, 3.3), (0.84, 2.6), (0.84, 1.9), (0.836, 1.2), (0.826, 0.65),
              (0.80, 0.22), (0.72, 0.05), (0.42, 0.0), (0, 0)]
    m["D"] = [(0, 4.12), (0.28, 4.115), (0.53, 4.07), (0.675, 3.95), (0.725, 3.70), (0.748, 3.25), (0.766, 2.6), (0.770, 1.9), (0.762, 1.2), (0.742, 0.65),
              (0.700, 0.27), (0.62, 0.145), (0.38, 0.115), (0, 0.11)]
    m["capo"] = curva([0, 0.12, 0.45, 0.9, 1.6, 2.6, 3.0, 3.25, 3.6, 3.95, 4.12, 4.28], [0.95, 0.975, 0.99, 0.985, 0.95, 0.925, 0.915, 0.895, 0.835, 0.765, 0.71, 0.66])
    m["cae"] = curva([0, 0.9, 1.4, 2.8, 3.4, 4.28], [0.035, 0.03, 0.015, 0.015, 0.05, 0.05])
    m["lado"] = [R(.30, 0, .21, 0), R(.04, 0, .175, 0), R(0, .004, .20, 0), R(0, .004, .29, 0), R(.02, 0, .33, 0), R(.02, .004, .46, 0), R(0, .006, .61, 0), R(0, .006, .675, 0),
                 R(.10, 0, *rel(.675, .30)), R(.30, 0, *rel(.675, .78)), R(.46, 0, -.012, 1), R(.72, 0, .004, 1), R(1, 0, 0, 1)]
    m["frente"] = [R(.6, 0, .22, 0), R(.14, 0, .18, 0), R(-.02, 0, .21, 0), R(-.02, 0, .31, 0), R(.02, 0, .38, 0), R(0, 0, .48, 0), R(.06, 0, .525, 0), R(.18, 0, .54, 0),
                   R(.24, 0, .575, 0), R(.40, 0, -.045, 1), R(.55, 0, -.012, 1), R(.80, 0, 0, 1), R(1, 0, 0, 1)]
    m["cola"] = [R(.7, 0, .27, 0), R(.20, 0, .22, 0), R(-.02, 0, .25, 0), R(-.03, 0, .37, 0), R(-.02, 0, .50, 0), R(.03, 0, .575, 0), R(.34, 0, .595, 0), R(.42, 0, .63, 0),
                 R(.50, 0, .73, 0), R(.62, 0, *rel(.63, .78)), R(.72, 0, -.02, 1), R(.87, 0, 0, 1), R(1, 0, 0, 1)]
    m["B"] = [(0, 3.32), (0.30, 3.305), (0.565, 3.215), (0.70, 3.03), (0.732, 2.65), (0.745, 2.1), (0.742, 1.6), (0.725, 1.18), (0.67, 0.92), (0.54, 0.80), (0.28, 0.765), (0, 0.76)]
    m["A"] = [(0, 2.46), (0.24, 2.45), (0.45, 2.40), (0.545, 2.27), (0.575, 2.05), (0.588, 1.85), (0.585, 1.65), (0.572, 1.47), (0.535, 1.33), (0.43, 1.25), (0.22, 1.225), (0, 1.22)]
    m["techo"] = curva([1.1, 1.25, 1.5, 1.85, 2.15, 2.35, 2.5], [1.355, 1.372, 1.392, 1.40, 1.392, 1.37, 1.345])
    m["comba"] = 0.045; m["borde"] = 0.055; m["panza"] = 0.022
    m["vidrios"] = dict(
        lat=[redondo([(2.86, .955), (2.385, 1.28), (2.02, 1.305), (2.02, .965)], [.03, .05, .02, .02]),
             redondo([(1.94, .97), (1.94, 1.305), (1.58, 1.285), (1.19, 1.05), (1.23, .995)], [.02, .02, .06, .05, .05])],
        par=dict(base=.615, arriba=.475, h0=.055, h1=.075), lun=dict(base=.60, arriba=.47, h0=.06, h1=.075))
    m["faro"] = redondo([(.40, .585), (.88, .595), (.96, .715), (.47, .72)], [.04, .05, .03, .03])
    m["stop"] = redondo([(.555, .665), (.99, .665), (1.03, .865), (.67, .885)], [.03, .04, .03, .03])
    m["parrilla"] = [redondo([(-.42, .25), (.42, .25), (.46, .36), (-.46, .36)], .03), redondo([(-.30, .60), (.30, .60), (.34, .685), (-.34, .685)], .03)]
    m["placa_t"] = (0.0, .425); m["placa_d"] = (0.0, .43)
    m["tapa"] = dict(tipo="maleta", w0=.475, w1=.60, h0=.635, yb=.725, ang=76.0)
    m["puertas"] = [[(2.88, .27), (2.98, .60), (2.93, .93)], [(1.98, .27), (1.98, .955)], [(2.88, .27), (1.98, .27)], [(1.98, .27), (1.36, .27), (1.24, .45), (1.13, .72), (1.12, .97)]]
    m["manilla"] = [(2.14, .81), (1.30, .82)]
    m["moldura"] = (.53, .61)
    m["alero"] = False
    return m


def _lanchon():
    """Big saloon of the seventies: long nose, long boot, chrome, vinyl roof."""
    m = dict(L=5.20, ruedas=(1.12, 4.18), rr=0.325, ra=0.375, via=0.79, anc=0.20, piso=0.22)
    m["C"] = [(0, 5.20), (0.38, 5.195), (0.74, 5.175), (0.905, 5.09), (0.93, 4.75), (0.94, 4.1), (0.95, 3.2), (0.955, 2.3), (0.95, 1.5), (0.94, 0.75),
              (0.92, 0.20), (0.86, 0.03), (0.48, 0.0), (0, 0)]
    m["D"] = [(0, 5.05), (0.36, 5.045), (0.70, 5.03), (0.835, 4.95), (0.855, 4.65), (0.865, 4.05), (0.875, 3.2), (0.88, 2.3), (0.872, 1.5), (0.855, 0.75),
              (0.835, 0.27), (0.775, 0.135), (0.45, 0.11), (0, 0.11)]
    m["capo"] = curva([0, 0.14, 0.6, 1.2, 1.9, 3.1, 3.7, 4.3, 4.9, 5.05, 5.2], [0.90, 0.925, 0.945, 0.955, 0.945, 0.93, 0.925, 0.905, 0.87, 0.85, 0.82])
    m["cae"] = curva([0, 1.3, 1.8, 3.2, 3.8, 5.2], [0.02, 0.02, 0.012, 0.012, 0.025, 0.03])
    m["lado"] = [R(.35, 0, .25, 0), R(.05, 0, .215, 0), R(0, .0, .24, 0), R(0, .0, .32, 0), R(.03, 0, .42, 0), R(.02, 0, .52, 0), R(-.02, 0, .60, 0), R(-.04, 0, .645, 0),
                 R(.12, 0, .665, 0), R(.20, 0, *rel(.665, .62)), R(.30, 0, -.020, 1), R(.55, 0, .006, 1), R(1, 0, 0, 1)]
    m["frente"] = [R(.7, 0, .30, 0), R(.35, 0, .27, 0), R(-.10, 0, .31, 0), R(-.16, 0, .36, 0), R(-.16, 0, .47, 0), R(-.08, 0, .52, 0), R(.30, 0, .535, 0), R(.36, 0, .57, 0),
                   R(.40, 0, .66, 0), R(.42, 0, *rel(.66, .70)), R(.48, 0, -.014, 1), R(.68, 0, .004, 1), R(1, 0, 0, 1)]
    m["cola"] = [R(.7, 0, .31, 0), R(.35, 0, .28, 0), R(-.10, 0, .32, 0), R(-.16, 0, .37, 0), R(-.16, 0, .48, 0), R(-.08, 0, .53, 0), R(.32, 0, .545, 0), R(.40, 0, .58, 0),
                 R(.44, 0, .68, 0), R(.48, 0, *rel(.66, .72)), R(.55, 0, -.014, 1), R(.72, 0, .004, 1), R(1, 0, 0, 1)]
    m["B"] = [(0, 3.86), (0.36, 3.845), (0.66, 3.77), (0.80, 3.58), (0.835, 3.15), (0.845, 2.6), (0.842, 2.1), (0.825, 1.66), (0.77, 1.42), (0.62, 1.32), (0.32, 1.29), (0, 1.285)]
    m["A"] = [(0, 3.02), (0.30, 3.01), (0.54, 2.965), (0.635, 2.84), (0.665, 2.62), (0.675, 2.42), (0.672, 2.22), (0.66, 2.02), (0.62, 1.87), (0.50, 1.79), (0.26, 1.765), (0, 1.76)]
    m["techo"] = curva([1.6, 1.78, 2.05, 2.42, 2.75, 2.95, 3.1], [1.325, 1.342, 1.362, 1.37, 1.362, 1.342, 1.32])
    m["comba"] = 0.035; m["borde"] = 0.05; m["panza"] = 0.018
    m["vidrios"] = dict(
        lat=[redondo([(3.42, .985), (2.93, 1.255), (2.52, 1.28), (2.52, .985)], [.02, .04, .015, .015]),
             redondo([(2.44, .985), (2.44, 1.28), (2.08, 1.265), (1.80, 1.02), (1.80, .985)], [.015, .015, .05, .03, .02])],
        par=dict(base=.73, arriba=.565, h0=.05, h1=.07), lun=dict(base=.68, arriba=.55, h0=.06, h1=.07))
    m["faro"] = redondo([(.50, .60), (.80, .60), (.80, .76), (.50, .76)], .012)
    m["stop"] = redondo([(.42, .62), (.88, .62), (.88, .79), (.42, .79)], .015)
    m["parrilla"] = [redondo([(-.47, .60), (.47, .60), (.47, .775), (-.47, .775)], .012)]
    m["placa_t"] = (0.0, .425); m["placa_d"] = (0.0, .42)
    m["tapa"] = dict(tipo="maleta", w0=.365, w1=.73, h0=.60, yb=1.20, ang=70.0, ancho_h=(.80, .86))
    m["puertas"] = [[(3.44, .28), (3.50, .60), (3.46, .95)], [(2.48, .28), (2.48, .965)], [(3.44, .28), (2.48, .28)], [(2.48, .28), (1.62, .28), (1.60, .55), (1.76, .96)]]
    m["manilla"] = [(2.62, .84), (1.90, .84)]
    m["moldura"] = (.615, .65)
    m["cromado"] = True
    m["alero"] = False
    return m


def _cabra():
    """Short boxy four wheel drive."""
    m = dict(L=3.62, ruedas=(0.66, 2.90), rr=0.355, ra=0.415, via=0.715, anc=0.225, piso=0.34)
    m["C"] = [(0, 3.62), (0.34, 3.615), (0.66, 3.59), (0.80, 3.50), (0.825, 3.20), (0.83, 2.7), (0.832, 2.2), (0.832, 1.7), (0.832, 1.1), (0.83, 0.6),
              (0.82, 0.17), (0.77, 0.03), (0.44, 0.0), (0, 0)]
    m["D"] = [(0, 3.50), (0.32, 3.495), (0.61, 3.475), (0.725, 3.40), (0.745, 3.12), (0.755, 2.7), (0.765, 2.2), (0.768, 1.7), (0.768, 1.1), (0.766, 0.6),
              (0.755, 0.20), (0.71, 0.085), (0.42, 0.065), (0, 0.065)]
    m["capo"] = curva([0, 1.0, 2.2, 2.5, 3.0, 3.4, 3.5, 3.62], [1.05, 1.05, 1.05, 1.045, 1.03, 1.0, 0.985, 0.96])
    m["cae"] = curva([0, 2.3, 2.7, 3.62], [0.01, 0.01, 0.03, 0.035])
    m["lado"] = [R(.35, 0, .38, 0), R(.05, 0, .345, 0), R(0, 0, .365, 0), R(0, 0, .43, 0), R(.03, 0, .47, 0), R(.02, 0, .56, 0), R(0, .0, .72, 0), R(0, .0, .80, 0),
                 R(.10, 0, .825, 0), R(.18, 0, *rel(.825, .62)), R(.28, 0, -.020, 1), R(.55, 0, .006, 1), R(1, 0, 0, 1)]
    m["frente"] = [R(.6, 0, .44, 0), R(.3, 0, .40, 0), R(-.16, 0, .43, 0), R(-.22, 0, .47, 0), R(-.22, 0, .57, 0), R(-.15, 0, .62, 0), R(.22, 0, .635, 0), R(.26, 0, .67, 0),
                   R(.30, 0, .76, 0), R(.34, 0, *rel(.76, .70)), R(.44, 0, -.016, 1), R(.68, 0, .004, 1), R(1, 0, 0, 1)]
    m["cola"] = [R(.6, 0, .44, 0), R(.3, 0, .40, 0), R(-.16, 0, .43, 0), R(-.22, 0, .47, 0), R(-.22, 0, .56, 0), R(-.15, 0, .60, 0), R(.36, 0, .615, 0), R(.42, 0, .65, 0),
                 R(.46, 0, .74, 0), R(.52, 0, *rel(.70, .72)), R(.62, 0, -.014, 1), R(.80, 0, .002, 1), R(1, 0, 0, 1)]
    m["B"] = [(0, 2.56), (0.36, 2.55), (0.65, 2.52), (0.742, 2.42), (0.752, 2.1), (0.757, 1.7), (0.757, 1.2), (0.755, 0.7), (0.745, 0.24), (0.70, 0.115), (0.40, 0.09), (0, 0.09)]
    m["A"] = [(0, 2.17), (0.32, 2.16), (0.57, 2.135), (0.655, 2.04), (0.672, 1.80), (0.682, 1.45), (0.682, 1.05), (0.680, 0.65), (0.668, 0.30), (0.62, 0.185), (0.36, 0.16), (0, 0.16)]
    m["techo"] = curva([0.1, 0.3, 0.8, 1.4, 1.9, 2.1, 2.2], [1.755, 1.77, 1.785, 1.79, 1.775, 1.755, 1.74])
    m["comba"] = 0.03; m["borde"] = 0.045; m["panza"] = 0.008
    m["vidrios"] = dict(
        lat=[redondo([(2.36, 1.105), (2.05, 1.64), (1.45, 1.66), (1.45, 1.105)], [.03, .05, .02, .02]),
             redondo([(1.36, 1.105), (1.36, 1.66), (.36, 1.65), (.33, 1.105)], [.03, .03, .05, .05])],
        par=dict(base=.645, arriba=.575, h0=.06, h1=.075), lun=dict(base=.60, arriba=.545, h0=.10, h1=.09))
    m["faro"] = redondo([(.50, .74), (.70, .74), (.70, .94), (.50, .94)], .098)
    m["stop"] = redondo([(.66, .68), (.80, .68), (.80, .92), (.66, .92)], .02)
    m["parrilla"] = [redondo([(-.40, .72), (.40, .72), (.40, .93), (-.40, .93)], .03)]
    m["placa_t"] = (0.44, .50); m["placa_d"] = (0.0, .52)
    m["tapa"] = dict(tipo="puerta", w0=.60, w1=.60, h0=.635, bis=(-.63, .05), ang=112.0, htop=1.70)
    m["puertas"] = [[(2.42, .40), (2.50, .70), (2.44, 1.05)], [(1.41, .40), (1.41, 1.06)], [(2.42, .40), (1.41, .40)]]
    m["manilla"] = [(1.55, .93)]
    m["moldura"] = (.60, .69)
    m["alero"] = False
    m["repuesto"] = True
    return m


def _burra():
    """Single cab pick-up, lowered; the wall of speakers rides in the bed."""
    m = dict(L=4.75, ruedas=(0.98, 3.92), rr=0.315, ra=0.365, via=0.745, anc=0.205, piso=0.21)
    m["C"] = [(0, 4.75), (0.33, 4.745), (0.64, 4.70), (0.82, 4.58), (0.865, 4.25), (0.872, 3.7), (0.875, 3.0), (0.876, 2.2), (0.876, 1.4), (0.874, 0.7),
              (0.865, 0.16), (0.82, 0.03), (0.46, 0.0), (0, 0)]
    m["D"] = [(0, 4.60), (0.31, 4.595), (0.58, 4.555), (0.725, 4.44), (0.765, 4.15), (0.785, 3.65), (0.798, 3.0), (0.802, 2.2), (0.802, 1.4), (0.80, 0.7),
              (0.79, 0.20), (0.745, 0.085), (0.43, 0.065), (0, 0.065)]
    m["capo"] = curva([0, 1.8, 1.9, 2.6, 3.4, 3.65, 4.0, 4.4, 4.6, 4.75], [1.0, 1.0, 1.0, 1.0, 0.995, 0.975, 0.925, 0.855, 0.80, 0.74])
    m["cae"] = curva([0, 3.2, 3.7, 4.75], [0.008, 0.012, 0.045, 0.05])
    m["lado"] = [R(.30, 0, .25, 0), R(.04, 0, .215, 0), R(0, 0, .235, 0), R(0, 0, .33, 0), R(.02, 0, .37, 0), R(.02, .004, .50, 0), R(0, .006, .64, 0), R(0, .006, .70, 0),
                 R(.12, 0, *rel(.70, .30)), R(.28, 0, *rel(.70, .80)), R(.40, 0, -.014, 1), R(.68, 0, .004, 1), R(1, 0, 0, 1)]
    m["frente"] = [R(.6, 0, .26, 0), R(.14, 0, .215, 0), R(-.02, 0, .24, 0), R(-.03, 0, .34, 0), R(.0, 0, .42, 0), R(0, 0, .52, 0), R(.08, 0, .57, 0), R(.20, 0, .585, 0),
                   R(.26, 0, .62, 0), R(.40, 0, -.045, 1), R(.55, 0, -.012, 1), R(.80, 0, 0, 1), R(1, 0, 0, 1)]
    m["cola"] = [R(.6, 0, .33, 0), R(.3, 0, .29, 0), R(-.12, 0, .32, 0), R(-.18, 0, .37, 0), R(-.18, 0, .47, 0), R(-.12, 0, .52, 0), R(.36, 0, .535, 0), R(.44, 0, .57, 0),
                 R(.48, 0, .68, 0), R(.54, 0, *rel(.60, .75)), R(.62, 0, -.014, 1), R(.80, 0, .002, 1), R(1, 0, 0, 1)]
    m["B"] = [(0, 3.72), (0.32, 3.705), (0.60, 3.615), (0.738, 3.43), (0.768, 3.10), (0.778, 2.75), (0.775, 2.40), (0.768, 2.12), (0.745, 1.955), (0.67, 1.90), (0.36, 1.885), (0, 1.885)]
    m["A"] = [(0, 2.93), (0.26, 2.92), (0.48, 2.87), (0.585, 2.75), (0.615, 2.58), (0.625, 2.42), (0.622, 2.27), (0.612, 2.12), (0.585, 2.02), (0.51, 1.975), (0.28, 1.96), (0, 1.96)]
    m["techo"] = curva([1.9, 2.0, 2.2, 2.45, 2.7, 2.88, 2.97], [1.555, 1.57, 1.585, 1.59, 1.578, 1.556, 1.535])
    m["comba"] = 0.04; m["borde"] = 0.055; m["panza"] = 0.016
    m["vidrios"] = dict(
        lat=[redondo([(3.29, 1.03), (2.82, 1.45), (2.20, 1.485), (2.13, 1.03)], [.03, .05, .05, .03])],
        par=dict(base=.66, arriba=.515, h0=.055, h1=.075), lun=dict(base=.62, arriba=.50, h0=.09, h1=.09))
    m["faro"] = redondo([(.42, .63), (.90, .64), (.98, .775), (.50, .785)], [.04, .05, .03, .03])
    m["stop"] = redondo([(.69, .60), (.865, .60), (.865, .94), (.69, .94)], .02)
    m["parrilla"] = [redondo([(-.40, .63), (.40, .63), (.44, .755), (-.44, .755)], .03), redondo([(-.42, .28), (.42, .28), (.46, .40), (-.46, .40)], .03)]
    m["placa_t"] = (0.0, .425); m["placa_d"] = (0.0, .47)
    m["tapa"] = None
    m["cajon"] = dict(x=.69, y0=.12, y1=1.83, h=.52)
    m["puertas"] = [[(3.32, .30), (3.42, .65), (3.37, .99)], [(2.08, .30), (2.08, .98)], [(3.32, .30), (2.08, .30)], [(1.865, .30), (1.865, 1.0)]]
    m["manilla"] = [(2.24, .86)]
    m["moldura"] = (.56, .64)
    m["alero"] = False
    return m


MODELOS = dict(chispa=_chispa, centella=_centella, lanchon=_lanchon, cabra=_cabra, burra=_burra)
_CACHE = {}


def modelo(nombre):
    if nombre not in _CACHE:
        _CACHE[nombre] = Cuerpo(nombre, MODELOS[nombre]())
    return _CACHE[nombre]


# ------------------------------------------------------------------ the sheets
class Cuerpo:
    def __init__(self, nombre, m):
        self.nombre, self.m = nombre, m
        self.C, self.D, self.B, self.A = (Planta(m[k]) for k in "CDBA")
        self.filas = {k: np.array(m[k], float) for k in ("lado", "frente", "cola")}
        self.K = len(m["lado"])
        # arc length around the car (sides sheet) and around the cabin
        u = np.linspace(0, self.C.m, 1500); p = self.C(u)
        self._su = (u, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])); self.Smax = self._su[1][-1]
        u = np.linspace(0, self.B.m, 1500); p = (self.B(u) + self.A(u)) / 2
        self._gu = (u, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])); self.Gmax = self._gu[1][-1]
        # developed height of the two walls, measured at the middle of the side
        t = np.linspace(0, 1, 400)
        q = self.costado(np.stack([np.full(400, self.C.m * .5), t], 1)); self._tw = (t, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]))
        q = self.cabina(np.stack([np.full(400, self.B.m * .5), t], 1)); self._tg = (t, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]))
        self.Tw, self.Tg = self._tw[1][-1], self._tg[1][-1]

    # ---- heights
    def h_capo(self, x, y):
        m = self.m
        return m["capo"](y) - m["cae"](y) * np.abs(np.asarray(x) / 0.78) ** 2.4

    def h_techo(self, x, y):
        w = max(p[0] for p in self.m["A"])
        return self.m["techo"](y) - self.m["comba"] * np.abs(np.asarray(x) / w) ** 2.2

    # ---- sheets: S = (n, 2)
    def _zonas(self, au):
        M = self.C.m
        f = 1 - ss(2.3, 4.3, au); c = ss(M - 4.4, M - 2.4, au)
        return f, c

    def costado(self, S):
        au = np.abs(S[:, 0]); sg = np.where(S[:, 0] < 0, -1.0, 1.0)
        c, d, n = self.C(au), self.D(au), self.C.n(au)
        N = base_bs(S[:, 1], self.K); wf, wc = self._zonas(au); wl = 1 - wf - wc
        F = self.filas
        q = wl[:, None] * (N @ F["lado"]) + wf[:, None] * (N @ F["frente"]) + wc[:, None] * (N @ F["cola"])
        hc = self.h_capo(d[:, 0], d[:, 1])
        p = c + q[:, :1] * (d - c); h = q[:, 2] + q[:, 3] * hc
        # the lip of the wheel arches
        o = q[:, 1].copy()
        for yw in self.m["ruedas"]:
            r = np.hypot(p[:, 1] - yw, np.maximum(h - self.m["rr"], 0)) - self.m["ra"]
            lip = 0.020 * np.exp(-(np.maximum(r - .012, 0) / 0.055) ** 2) * ss(0.03, 0.45, wl) * (1 - ss(self.m["ra"] + self.m["rr"] - .02, self.m["ra"] + self.m["rr"] + .12, h))
            o = o + lip * wl
        p = p + o[:, None] * n
        return np.stack([p[:, 0] * sg, p[:, 1], h], 1)

    def tapa(self, S):
        """Bonnet, waist and boot: u along the car (the same u as the sides), v from left to right."""
        d = self.D(np.clip(S[:, 0], 0, self.D.m)); x = d[:, 0] * S[:, 1]
        return np.stack([x, d[:, 1], self.h_capo(x, d[:, 1])], 1)

    def cabina(self, S):
        au = np.abs(S[:, 0]); sg = np.where(S[:, 0] < 0, -1.0, 1.0); m = self.m
        b, a, n = self.B(au), self.A(au), self.A.n(au)
        hb = self.h_capo(b[:, 0], b[:, 1]) - 0.02; ha = self.h_techo(a[:, 0], a[:, 1])
        r = m["borde"]; i = a - n * r; hi = self.h_techo(i[:, 0], i[:, 1])
        L = np.sqrt(((a - b) ** 2).sum(1) + (ha - hb) ** 2); k = r / L
        P = lambda p, h: np.concatenate([p, h[:, None]], 1)
        p0, p4, p5 = P(b, hb), P(a, ha), P(i, hi)
        nn = np.concatenate([n, np.zeros((len(n), 1))], 1)
        w = lambda f, g: p0 + (p4 - p0) * f + nn * g
        rows = [p0, w(.33, m["panza"]), w(.66, m["panza"]), w((1 - 1.3 * k)[:, None], m["panza"] * .25), p4, p5]
        N = base_bs(S[:, 1], 6)
        p = sum(N[:, k:k + 1] * rows[k] for k in range(6))
        p[:, 0] *= sg
        return p

    def techo(self, S):
        u = np.clip(S[:, 0], 0, self.A.m); a = self.A(u) - self.A.n(u) * self.m["borde"]; x = a[:, 0] * S[:, 1]
        return np.stack([x, a[:, 1], self.h_techo(x, a[:, 1])], 1)

    # ---- measures used by the outlines and by the paint
    def s_nariz(self, S):
        return np.interp(np.abs(S[:, 0]), *self._su)

    def s_cola(self, S):
        return self.Smax - np.interp(np.abs(S[:, 0]), *self._su)

    def s_cab(self, S):
        return np.interp(np.abs(S[:, 0]), *self._gu)

    # ---- outlines: f(P, S) -> signed distance
    def f_arco(self, P, S):
        m = self.m; f = np.full(len(P), 1.0); lado = np.abs(P[:, 0]) > 0.55 * max(p[0] for p in m["C"])
        for yw in m["ruedas"]:
            up = P[:, 2] > m["rr"]
            r = np.where(up, np.hypot(P[:, 1] - yw, P[:, 2] - m["rr"]), np.abs(P[:, 1] - yw)) - m["ra"]
            f = np.minimum(f, np.where(lado, r, 1.0))
        return f

    def f_lat(self, i):
        poly = self.m["vidrios"]["lat"][i]; M = self.B.m

        def f(P, S):
            au = np.abs(S[:, 0]); z = (au > 2.3) & (au < M - 1.9)
            return np.where(z, sd_poli(P[:, 1], P[:, 2], poly), 1.0)
        return f

    def _f_testa(self, q, frente):
        """Windscreen or rear window: outline in (x, developed height of the wall)."""
        M = self.B.m; uu = 0.0 if frente else float(M)
        t = np.linspace(0, 1, 300); p = self.cabina(np.stack([np.full(300, uu), t], 1)); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        h0, h1 = q["h0"], s[-1] - self.m["borde"] - q["h1"]
        poly = redondo([(-q["base"], h0), (q["base"], h0), (q["arriba"], h1), (-q["arriba"], h1)], [.05, .05, .06, .06])

        def f(P, S):
            au = np.abs(S[:, 0]); z = au < 4.2 if frente else au > M - 4.2
            return np.where(z, sd_poli(P[:, 0], np.interp(S[:, 1], t, s), poly), 1.0)
        return f

    def f_par(self):
        return self._f_testa(self.m["vidrios"]["par"], True)

    def f_lun(self):
        return self._f_testa(self.m["vidrios"]["lun"], False)

    def f_faro(self, P, S):
        return np.where(np.abs(S[:, 0]) < 5, sd_poli(self.s_nariz(S), P[:, 2], self.m["faro"]), 1.0)

    def f_stop(self, P, S):
        return np.where(np.abs(S[:, 0]) > self.C.m - 5, sd_poli(self.s_cola(S), P[:, 2], self.m["stop"]), 1.0)

    def f_parrilla(self, i):
        poly = self.m["parrilla"][i]
        return lambda P, S: np.where(np.abs(S[:, 0]) < 4, sd_poli(np.sign(S[:, 0]) * self.s_nariz(S), P[:, 2], poly), 1.0)

    def f_cromo(self, P, S):
        """Chrome bumpers of the old saloon."""
        M = self.C.m; au = np.abs(S[:, 0]); z = (au < 4.4) | (au > M - 4.4)
        return np.where(z, np.abs(P[:, 2] - np.where(au < 5, .425, .435)) - .105, 1.0)

    def ancho_tapa(self, h):
        q = self.m["tapa"]; a, b = q.get("ancho_h", (q["h0"], q["h0"] + .30))
        return q["w0"] + (q["w1"] - q["w0"]) * ss(a, b, h)

    def f_tapa(self, hoja):
        """The lid: its outline on the sides (tail), on the boot deck and, for a hatch, on the cabin."""
        q = self.m["tapa"]; tipo = q["tipo"]

        def f(P, S):
            ax, y, h = np.abs(P[:, 0]), P[:, 1], P[:, 2]
            if hoja == "costado":
                z = np.abs(S[:, 0]) > self.C.m - 4.0
                return np.where(z, np.maximum(ax - self.ancho_tapa(h), q["h0"] - h), 1.0)
            if hoja == "tapa":
                lim = q["yb"] if tipo == "maleta" else 0.62
                return np.maximum(ax - q["w1"], y - lim)
            M = self.B.m; z = np.abs(S[:, 0]) > M - 4.0
            a = q["w1"] + (self.m["vidrios"]["lun"]["arriba"] + .045 - q["w1"]) * ss(.98, 1.36, h) if tipo == "portalon" else np.full(len(P), q["w1"] - .02)
            top = q.get("htop", 9.0) if tipo == "puerta" else 9.0
            return np.where(z, np.maximum(np.maximum(ax - a, h - top), S[:, 1] - 0.93), 1.0)
        return f
