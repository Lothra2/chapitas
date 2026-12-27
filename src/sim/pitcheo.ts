// Los envios: como se mueve el pitcher en cada lanzamiento.
//
// Cada estilo trae varias tomas de un pitcher profesional. Un envio mezcla dos de
// ellas y le cambia el ritmo, la pausa con la pierna arriba, la altura de la patada
// y el angulo del brazo segun el pitcheo, asi que nunca salen dos iguales. Todo
// sale de la semilla: en linea y en la repeticion se ve el mismo.
//
// La simulacion solo usa dos cosas de aqui: cuanto falta para soltar y de donde
// sale la chapa. El resto es para el cuerpo (gfx/pitcher.ts).
//
// Marco: +Z hacia el home, +Y arriba, +X la izquierda del pitcher, y el origen en
// el pie de apoyo. Los datos tienen su propia licencia: ver src/data/pitcheo.ts.

import { PITCHEO_CRUDO } from '../data/pitcheo';
import { PROPIO_CRUDO } from '../data/propio';
import { CANALES_LIBRE, CH, Tabla, abrir, leer, mezclar, munecas } from './captura';
import { FIELD } from './field';
import type { PitchDef } from './pitches';
import { Rng, mixSeed } from './rng';
import { V3, clamp, lerp, smoothstep, v3 } from './vec';

/** Los cuatro primeros son de profesionales. El propio sale de los videos del Jefe. */
export type EstiloP = 'arriba' | 'tres' | 'bajo' | 'lado' | 'propio';

export const CANALES_P = CANALES_LIBRE;

const DEG = Math.PI / 180;

/** Altura natural del brazo de cada uno, en grados sobre la horizontal. */
const BRAZO: Record<EstiloP, number> = { arriba: 54, tres: 43, bajo: 33, lado: 16, propio: -22 };

const ESTILO_DE: Record<string, EstiloP> = { yo: 'propio', chamo: 'arriba', goleo: 'lado', gian: 'tres' };

export function estiloPDe(char: string): EstiloP {
  return ESTILO_DE[char] ?? 'tres';
}

interface Toma {
  T: Tabla;
  /** Arranca, sale la pierna, rodilla arriba, pisa, suelta, termina. */
  e: number[];
  /** Medio ancho de hombros, brazo derecho y brazo izquierdo. */
  c: number[];
}

const cache = new Map<EstiloP, Toma[]>();

function tomas(e: EstiloP): Toma[] {
  let t = cache.get(e);
  if (!t) {
    t = (e === 'propio' ? PROPIO_CRUDO : PITCHEO_CRUDO[e]).map((r) => ({ T: abrir(r, CANALES_P, 4096), e: r.e, c: r.c }));
    cache.set(e, t);
  }
  return t;
}

/** Lo que cada pitcheo le cambia al movimiento. Lo que no diga queda natural. */
interface Gesto {
  /** Angulo del brazo que busca, en grados. */
  brazo?: number;
  /** Mas de uno es mas rapido. */
  ritmo?: number;
  /** Segundos que se queda con la pierna arriba. */
  pausa?: number;
  /** Altura de la patada. */
  alza?: number;
  /** Golpes de pierna en el aire antes de salir. */
  zapateo?: number;
}

const GESTO: Record<string, Gesto> = {
  goldo: { ritmo: 0.86, pausa: 0.16, alza: 0.94 },
  guajiro: { ritmo: 1.12, alza: 1.1 },
  lenadora: { brazo: 58, alza: 1.06 },
  sifrino: { ritmo: 0.92, pausa: 0.2, alza: 1.1 },
  ponsigue: { ritmo: 1.05 },
  polqueria: { ritmo: 0.95, brazo: 30 },
  mango: { ritmo: 0.95 },
  polinizame: { brazo: 24 },
  flamenco: { pausa: 0.42, zapateo: 2 },
  pelicano: { ritmo: 0.92, brazo: 50, alza: 1.08 },
  camionetica: { pausa: 0.34, ritmo: 1.1 },
  guarapita: { ritmo: 1.06 },
};

/** Curva que pasa por unos nudos sin devolverse nunca. */
export class Curva {
  private d: number[] = [];

  constructor(private x: number[], private y: number[], s0 = 1, s1 = 1) {
    const n = x.length;
    const s: number[] = [];
    for (let i = 0; i < n - 1; i++) s.push((y[i + 1] - y[i]) / Math.max(1e-6, x[i + 1] - x[i]));
    this.d = new Array(n).fill(0);
    this.d[0] = Math.min(s0, 3 * s[0]);
    this.d[n - 1] = Math.min(s1, 3 * s[n - 2]);
    for (let i = 1; i < n - 1; i++) {
      const a = s[i - 1];
      const b = s[i];
      if (a <= 0 || b <= 0) continue;
      const h0 = x[i] - x[i - 1];
      const h1 = x[i + 1] - x[i];
      const w1 = 2 * h1 + h0;
      const w2 = h1 + 2 * h0;
      this.d[i] = (w1 + w2) / (w1 / a + w2 / b);
    }
  }

  at(x: number): number {
    const n = this.x.length;
    if (x <= this.x[0]) return this.y[0] + (x - this.x[0]) * this.d[0];
    if (x >= this.x[n - 1]) return this.y[n - 1] + (x - this.x[n - 1]) * this.d[n - 1];
    let i = 0;
    while (x > this.x[i + 1]) i++;
    const h = this.x[i + 1] - this.x[i];
    const u = (x - this.x[i]) / h;
    const u2 = u * u;
    const u3 = u2 * u;
    return (
      (2 * u3 - 3 * u2 + 1) * this.y[i] +
      (u3 - 2 * u2 + u) * h * this.d[i] +
      (3 * u2 - 2 * u3) * this.y[i + 1] +
      (u3 - u2) * h * this.d[i + 1]
    );
  }
}

// ---------------------------------------------------------------- giros

type Q4 = [number, number, number, number];

const eje = (x: number, y: number, z: number, a: number): Q4 => {
  const s = Math.sin(a / 2);
  return [x * s, y * s, z * s, Math.cos(a / 2)];
};
const por = (a: Q4, b: Q4): Q4 => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const parte = (q: Q4, k: number): Q4 => {
  // Angulos chicos: con repartir y normalizar sobra.
  const r: Q4 = [q[0] * k, q[1] * k, q[2] * k, 1 + (q[3] - 1) * k];
  const l = Math.hypot(...r);
  return [r[0] / l, r[1] / l, r[2] / l, r[3] / l];
};
const gira = (q: Q4, x: number, y: number, z: number): [number, number, number] => {
  const [a, b, c, w] = q;
  const tx = 2 * (b * z - c * y);
  const ty = 2 * (c * x - a * z);
  const tz = 2 * (a * y - b * x);
  return [x + w * tx + b * tz - c * ty, y + w * ty + c * tx - a * tz, z + w * tz + a * ty - b * tx];
};
const giraQ = (p: Float64Array, c: number, q: Q4): void => {
  const r = por(q, [p[c], p[c + 1], p[c + 2], p[c + 3]]);
  for (let i = 0; i < 4; i++) p[c + i] = r[i];
};
const giraV = (p: Float64Array, c: number, q: Q4): void => {
  const r = gira(q, p[c], p[c + 1], p[c + 2]);
  for (let i = 0; i < 3; i++) p[c + i] = r[i];
};

// ---------------------------------------------------------------- envio

const A = new Float64Array(CANALES_P);
const B = new Float64Array(CANALES_P);

export class Envio {
  /** Instantes de la toma mezclada. */
  readonly e: number[];
  readonly cuerpo: number[];
  /** Segundos desde el arranque hasta soltar. */
  readonly dur: number;
  /** Segundos despues de soltar que dura lo capturado. */
  readonly fin: number;
  /** De donde sale la chapa, en mundo. */
  readonly salida: V3;
  private reloj: Curva;
  private aA: Curva;
  private aB: Curva;
  private x0: number;
  private pausa: [number, number];

  constructor(
    readonly base: EstiloP,
    private a: Toma,
    private b: Toma,
    private m: number,
    readonly ritmo: number,
    pausa: number,
    /** Grados que se acuesta el tronco hacia el brazo. Negativo lo sube. */
    readonly brazo: number,
    readonly alza: number,
    readonly coil: number,
    readonly zapateo: number,
  ) {
    const e = a.e.map((x, i) => lerp(x, b.e[i], m));
    if (base !== 'propio') e[5] = Math.min(a.e[5], b.e[5]);
    this.e = e;
    this.fin = e[5];
    this.cuerpo = a.c.map((x, i) => lerp(x, b.c[i], m));
    // Del reloj del juego al de la toma. De pisar en adelante va a su velocidad.
    const D = 0.045;
    const y = [e[0], e[1], e[2] - D, e[2] + D, e[3], 0];
    const paso = 1 + (ritmo - 1) * 0.45;
    const dur = [0.24, (y[2] - y[1]) / ritmo, (2 * D) / ritmo + pausa, (y[4] - y[3]) / paso, -e[3]];
    const x = [0, 0, 0, 0, 0, 0];
    for (let i = 4; i >= 0; i--) x[i] = x[i + 1] - dur[i];
    this.reloj = new Curva(x, y);
    this.x0 = x[0];
    this.dur = -x[0];
    this.pausa = [x[2], x[3]];
    const c = e.slice(0, 5);
    this.aA = new Curva(c, a.e.slice(0, 5));
    this.aB = new Curva(c, b.e.slice(0, 5));
    const p = this.pose(0, new Float64Array(CANALES_P));
    const t = punta(p, this.cuerpo);
    this.salida = v3(clamp(t.x, -1.2, 0.2), clamp(t.y, 0.3, 2.3), FIELD.rubberZ + clamp(t.z, 0.6, 2.4));
  }

  /** Instante de la toma para un instante del juego (0 = suelta). */
  tau(x: number): number {
    return this.reloj.at(Math.max(this.x0, x));
  }

  /** Al reves: cuantos segundos faltan si el cuerpo va por ahi. */
  falta(tau: number): number {
    let lo = this.x0;
    let hi = 0;
    for (let i = 0; i < 30; i++) {
      const k = (lo + hi) / 2;
      if (this.reloj.at(k) < tau) lo = k;
      else hi = k;
    }
    return -(lo + hi) / 2;
  }

  /** Por donde va la pierna cuando el dedo hala: 0 parado, 1 rodilla arriba. */
  tiron(k: number): number {
    return lerp(this.e[1] - 0.02, this.e[2], clamp(k, 0, 1));
  }

  pose(x: number, out: Float64Array): Float64Array {
    this.enTau(this.tau(x), out);
    const [p0, p1] = this.pausa;
    if (this.zapateo > 0 && x > p0 && x < p1) {
      // Con la pierna arriba, zapatea en el aire.
      const u = (x - p0) / (p1 - p0);
      const k = Math.sin(Math.PI * this.zapateo * u) ** 2 * smoothstep(0, 0.12, u) * smoothstep(1, 0.88, u);
      out[CH.pieL + 1] -= 0.17 * k;
      out[CH.hip + 1] -= 0.03 * k;
      out[CH.girL + 1] -= 0.35 * k;
    }
    return out;
  }

  /** La pose en un instante de la toma. */
  enTau(tau: number, out: Float64Array): Float64Array {
    leer(this.a.T, this.aA.at(tau), A);
    leer(this.b.T, this.aB.at(tau), B);
    mezclar(A, B, this.m, out);
    const [, ini, pico, pisa] = this.e;
    // La patada, mas alta o mas baja.
    const up = smoothstep(ini, pico, tau) * (1 - smoothstep(pico, pisa - 0.12, tau));
    out[CH.pieL + 1] *= 1 + (this.alza - 1) * up;
    // Se enrolla un poco mas o un poco menos de espaldas.
    if (this.coil !== 0) {
      const q = eje(0, 1, 0, this.coil * DEG * up);
      giraQ(out, CH.tor, q);
      giraQ(out, CH.pel, parte(q, 0.5));
      for (const c of [CH.munR, CH.munL, CH.codR, CH.codL]) giraV(out, c, q);
      giraQ(out, CH.manR, q);
      giraQ(out, CH.manL, q);
    }
    if (this.brazo !== 0) this.acostar(tau, out);
    return out;
  }

  /** El angulo del brazo se cambia con el tronco, como lo hacen ellos. */
  private acostar(tau: number, p: Float64Array): void {
    const k = smoothstep(-0.52, -0.14, tau) * (1 - smoothstep(0.08, 0.42, tau));
    if (k <= 0) return;
    const deg = this.brazo * k;
    // Para tirar por debajo ademas se dobla hacia adelante y baja la cadera.
    const hondo = Math.max(0, deg - 14) / 26;
    const q = por(eje(0, 0, 1, deg * DEG), eje(1, 0, 0, hondo * 13 * DEG));
    const hx = p[CH.hip];
    const hy = p[CH.hip + 1];
    const hz = p[CH.hip + 2];
    const r = gira(q, p[CH.mid] - hx, p[CH.mid + 1] - hy, p[CH.mid + 2] - hz);
    const drop = 0.085 * hondo;
    p[CH.hip + 1] -= drop;
    p[CH.mid] = hx + r[0];
    p[CH.mid + 1] = hy + r[1] - drop;
    p[CH.mid + 2] = hz + r[2];
    giraQ(p, CH.tor, q);
    giraQ(p, CH.pel, parte(q, 0.32));
    giraQ(p, CH.cab, parte(q, 0.5));
    for (const c of [CH.munR, CH.munL, CH.codR, CH.codL]) giraV(p, c, q);
    giraQ(p, CH.manR, q);
    giraQ(p, CH.manL, q);
  }
}

/** La punta de los dedos que llevan la chapa. */
export function punta(p: Float64Array, c: number[]): V3 {
  const w = munecas(p, c).R;
  const q: Q4 = [p[CH.manR], p[CH.manR + 1], p[CH.manR + 2], p[CH.manR + 3]];
  const f = gira(q, 0.14, 0, 0.03);
  return v3(w[0] + f[0], w[1] + f[1], w[2] + f[2]);
}

/**
 * Escoge como va a tirar. `dedo` es cuando el jugador hala la pierna con el dedo:
 * ahi la pausa la pone el.
 */
export function planear(estilo: EstiloP, def: PitchDef, seed: number, dedo = false): Envio {
  const r = new Rng(mixSeed(seed, 91));
  const g = GESTO[def.id] ?? {};
  const sub = def.delivery === 'submarino';
  if (estilo === 'propio') return delJefe(g, sub, r, dedo);
  // Por debajo solo se tira viniendo de lado.
  const base: EstiloP = sub ? 'lado' : estilo;
  const T = tomas(base);
  const ia = r.int(T.length);
  const ib = (ia + 1 + r.int(T.length - 1)) % T.length;
  const m = r.range(0.05, 0.55);
  const natural = BRAZO[base];
  const busca = sub ? -24 : g.brazo !== undefined ? lerp(natural, g.brazo, 0.8) : natural;
  const brazo = clamp(natural - busca + r.range(-4, 4), -34, 44);
  const ritmo = clamp((g.ritmo ?? 1) * r.range(0.93, 1.09), 0.78, 1.25);
  const extra = r.chance(0.28) ? r.range(0.06, 0.24) : 0;
  const pausa = dedo ? 0 : (g.pausa ?? 0) * r.range(0.7, 1.2) + extra;
  const alza = (g.alza ?? 1) * r.range(0.9, 1.08);
  const coil = r.range(-7, 7);
  return new Envio(base, T[ia], T[ib], m, ritmo, pausa, brazo, alza, coil, dedo ? 0 : (g.zapateo ?? 0));
}

/**
 * El Jefe tira como en la vida real: de lado y soltando bajito, a veces casi por el
 * piso. Son dos tomas, una de cada manera, y cada envio queda en algun punto entre
 * las dos. Lo que pida el pitcheo se nota, pero sin quitarle su forma.
 */
function delJefe(g: Gesto, sub: boolean, r: Rng, dedo: boolean): Envio {
  const [a, b] = tomas('propio');
  const bajito = sub || r.chance(0.3);
  const m = bajito ? r.range(0.62, 1) : r.range(0, 0.36);
  const pide = g.brazo !== undefined ? clamp((BRAZO.propio - g.brazo) * 0.2, -14, 10) : 0;
  const brazo = pide + r.range(-5, 5);
  const ritmo = clamp((g.ritmo ?? 1) * r.range(0.93, 1.1), 0.78, 1.25);
  const pausa = dedo ? 0 : (g.pausa ?? 0) * r.range(0.7, 1.2) + (r.chance(0.28) ? r.range(0.06, 0.24) : 0);
  return new Envio('propio', a, b, m, ritmo, pausa, brazo, (g.alza ?? 1) * r.range(0.9, 1.35), r.range(-7, 7), dedo ? 0 : (g.zapateo ?? 0));
}
