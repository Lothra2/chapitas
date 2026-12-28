// Geometria de la cancha: la calle, la gavera, las rayas de tiza y los
// obstaculos. Todo en metros, +Y arriba. El plato esta en el origen, el
// bateador mira hacia -Z y el pitcher lanza desde z = -10 hacia +Z.

import { V3, v3, DEG, dist, dot, sub, add, mul, addScaled } from './vec';

export const TICK_HZ = 240;
export const DT = 1 / TICK_HZ;
export const GRAVITY = 9.81;

export const CHAPA_R = 0.016; // radio de la chapa (32 mm de diametro)
export const CHAPA_H = 0.006;
export const PALO_LEN = 1.15;
export const PALO_R = 0.012;

export interface GaveraGeom {
  /** Centro de la boca. */
  c: V3;
  ax: V3; // ancho
  au: V3; // alto dentro del plano de la boca
  an: V3; // normal de la boca, hacia el pitcher y hacia arriba
  hw: number;
  hh: number;
  depth: number;
}

function makeGavera(center: V3, tiltDeg: number): GaveraGeom {
  const t = tiltDeg * DEG;
  return {
    c: center,
    ax: v3(1, 0, 0),
    au: v3(0, Math.cos(t), Math.sin(t)),
    an: v3(0, Math.sin(t), -Math.cos(t)),
    hw: 0.24,
    hh: 0.16,
    depth: 0.26,
  };
}

export const FIELD = {
  rubberZ: -10,
  /**
   * La gavera va donde iria el catcher: una torre de tres. Dos acostadas de base
   * y la de arriba de lado, con la boca mirando al pitcher y un poco recostada.
   */
  gavera: makeGavera(v3(0, 0.68, 1.25), 12),
  gaveraBaseH: 0.52,
  /** Plano donde el palo encuentra la chapa. */
  contactZ: -0.05,
  /** Raiz del bateador derecho. Un palo de 1.15 m obliga a pararse lejos del plato,
   *  y un poco atras, para encontrar la chapa por delante del cuerpo. */
  batterRoot: v3(-1.055, 0, 0.5),
  lines: { hit: -12, doble: -20, triple: -28, jonron: -34 },
  streetHalf: 3.0,
  facadeX: 3.9,
  farZ: -58,
} as const;

export type ColliderTag = 'wall' | 'ground' | 'car' | 'roof' | 'pole' | 'prop';

export interface Box {
  c: V3;
  h: V3; // semi-tamanos
  cos: number;
  sin: number;
  tag: ColliderTag;
  name?: string;
}

/**
 * Algo del lugar que tiene premio si la chapa le pega en el aire.
 *  - napa: jonron con una carrera de mas, la ñapa.
 *  - doble: vale dos bases, caiga donde caiga.
 */
export type Premio = 'napa' | 'doble';

export interface Landmark {
  name: string;
  p: V3;
  r: number;
  /** Si es una boca por la que hay que entrar viniendo del home: medio ancho y medio alto. `p` es el centro. */
  boca?: { x: number; y: number };
  /** Se gana chocando con la caja que lleva su mismo nombre. Pasarle cerca no vale. */
  solido?: boolean;
  premio: Premio;
}

/**
 * Como es el piso de un lugar: hasta donde se corre de lado, si hay acera, que vale
 * darle a un carro y donde esperan los de atras. Lo que un lugar no diga es la calle
 * de siempre, seis metros entre dos filas de casas.
 */
export interface Terreno {
  /** Medio ancho pintado: hasta ahi llegan las rayas de tiza. */
  media: number;
  /** Hasta donde llega alguien de lado. */
  tope: number;
  /** La que cae al piso mas alla de esto se perdio. */
  perdida: number;
  /** Donde sube la acera, o null si es todo parejo. */
  brocal: number | null;
  /** El primer toque contra un carro vale dos bases. Si no, un carro es una pared que se queja. */
  carroDoble: boolean;
  /** Donde esperan los tres de atras, del mas cerca al mas lejos. */
  puestos: V3[];
}

export const CALLE: Terreno = {
  media: FIELD.streetHalf,
  /** Las paredes no se atraviesan. */
  tope: FIELD.facadeX - 0.4,
  /** Mas alla de esto ya esta detras de las casas. */
  perdida: FIELD.facadeX + 1.4,
  brocal: FIELD.streetHalf,
  carroDoble: true,
  // El primero va delante del carro, no adentro.
  puestos: [v3(-1.15, 0, -14.1), v3(1.55, 0, -22.5), v3(-0.4, 0, -30.5)],
};

/** Algo que una persona no atraviesa: el carro, un poste, la malla del arco. Ya trae el ancho del que corre. */
export interface Estorbo {
  x0: number;
  x1: number;
  z0: number;
  z1: number;
}

export interface StageGeom {
  boxes: Box[];
  terreno: Terreno;
  /** Lo que hay que rodear para correr. */
  estorbos: Estorbo[];
  /** Cosas a las que pegarles tiene premio (los zapatos del cable). */
  landmarks: Landmark[];
  /** Altura por encima de la cual una superficie plana cuenta como techo. */
  roofMinY: number;
}

export function estorbosDe(boxes: readonly Box[], tope: number): Estorbo[] {
  const m = 0.3;
  const E = boxes
    .filter((b) => (b.tag === 'car' || /^(poste|palo_arco|red_|balancin|pipote)/.test(b.name ?? '')) && Math.abs(b.c.x) < tope + 0.4 && b.c.y - b.h.y < 1.8)
    .map((b) => {
      // Lo que esta girado estorba en todo lo que ocupa.
      const x = Math.abs(b.cos) * b.h.x + Math.abs(b.sin) * b.h.z + m;
      const z = Math.abs(b.cos) * b.h.z + Math.abs(b.sin) * b.h.x + m;
      return { x0: b.c.x - x, x1: b.c.x + x, z0: b.c.z - z, z1: b.c.z + z, pila: /^pipote/.test(b.name ?? '') };
    });
  // Los pipotes amontonados son una sola cosa: el que rodea uno no se puede meter en el otro.
  const fin: Estorbo[] = [];
  let pila: Estorbo | null = null;
  for (const { pila: p, ...o } of E) {
    if (p && pila && o.x0 < pila.x1 && o.x1 > pila.x0 && o.z0 < pila.z1 && o.z1 > pila.z0) {
      pila.x0 = Math.min(pila.x0, o.x0);
      pila.x1 = Math.max(pila.x1, o.x1);
      pila.z0 = Math.min(pila.z0, o.z0);
      pila.z1 = Math.max(pila.z1, o.z1);
      continue;
    }
    fin.push(o);
    if (p) pila = o;
  }
  return fin;
}

const adentro = (o: Estorbo, x: number, z: number): boolean => x > o.x0 && x < o.x1 && z > o.z0 && z < o.z1;

/** Cabe alguien parado ahi. */
export const cabe = (E: readonly Estorbo[], x: number, z: number): boolean => !E.some((o) => adentro(o, x, z));

/** El camino derecho entre dos puntos se mete en `o`. Pegado al borde no cuenta. */
function atraviesa(o: Estorbo, x: number, z: number, tx: number, tz: number): boolean {
  const e = 0.001;
  let t0 = 0;
  let t1 = 1;
  for (const [p, d, a, b] of [
    [x, tx - x, o.x0 + e, o.x1 - e],
    [z, tz - z, o.z0 + e, o.z1 - e],
  ]) {
    if (Math.abs(d) < 1e-9) {
      if (p <= a || p >= b) return false;
      continue;
    }
    const u = (a - p) / d;
    const w = (b - p) / d;
    t0 = Math.max(t0, Math.min(u, w));
    t1 = Math.min(t1, Math.max(u, w));
    if (t0 >= t1) return false;
  }
  return true;
}

/**
 * Hacia donde salir para llegar a (tx, tz) sin atravesar nada, y cuanto se camina en total.
 * Con el camino libre es el mismo destino. Lo que quedo adentro se espera en la orilla.
 */
export function rodeo(E: readonly Estorbo[], x: number, z: number, tx: number, tz: number, tope: number): { x: number; z: number; d: number } {
  for (const o of E) {
    if (!adentro(o, tx, tz)) continue;
    const l = o.x0 < -tope ? Infinity : tx - o.x0;
    const r = o.x1 > tope ? Infinity : o.x1 - tx;
    const n = tz - o.z0;
    const s = o.z1 - tz;
    const m = Math.min(l, r, n, s);
    if (m === l) tx = o.x0;
    else if (m === r) tx = o.x1;
    else if (m === n) tz = o.z0;
    else tz = o.z1;
  }
  const libre = Math.hypot(tx - x, tz - z);
  for (const o of E) {
    if (!atraviesa(o, x, z, tx, tz)) continue;
    // Las cuatro esquinas, un pelo afuera y en ronda: cada una es vecina de la que sigue.
    const g = 0.02;
    const c = [
      [o.x0 - g, o.z0 - g],
      [o.x1 + g, o.z0 - g],
      [o.x1 + g, o.z1 + g],
      [o.x0 - g, o.z1 + g],
    ];
    let va = { x: tx, z: tz, d: Infinity };
    for (let i = 0; i < 4; i++) {
      const [cx, cz] = c[i];
      if (Math.abs(cx) > tope || atraviesa(o, x, z, cx, cz)) continue;
      const a = Math.hypot(cx - x, cz - z);
      if (!atraviesa(o, cx, cz, tx, tz)) {
        const d = a + Math.hypot(tx - cx, tz - cz);
        if (d < va.d) va = { x: cx, z: cz, d };
        continue;
      }
      for (const j of [(i + 1) % 4, (i + 3) % 4]) {
        const [vx, vz] = c[j];
        if (Math.abs(vx) > tope || atraviesa(o, vx, vz, tx, tz)) continue;
        const d = a + Math.hypot(vx - cx, vz - cz) + Math.hypot(tx - vx, tz - vz);
        if (d < va.d) va = { x: cx, z: cz, d };
      }
    }
    if (va.d < Infinity) return va;
  }
  return { x: tx, z: tz, d: libre };
}

/** El que se metio en algo sale por el lado mas cercano y sigue resbalando por ahi. */
export function saca(E: readonly Estorbo[], p: { x: number; z: number }, v: { x: number; z: number }): void {
  for (const o of E) {
    const l = p.x - o.x0;
    const r = o.x1 - p.x;
    const n = p.z - o.z0;
    const s = o.z1 - p.z;
    const m = Math.min(l, r, n, s);
    if (m <= 0) continue;
    if (m === l) p.x = o.x0;
    else if (m === r) p.x = o.x1;
    else if (m === n) p.z = o.z0;
    else p.z = o.z1;
    if (m === l || m === r) v.x = 0;
    else v.z = 0;
  }
}

export function makeBox(
  center: readonly number[],
  size: readonly number[],
  rotY: number,
  tag: ColliderTag,
  name?: string,
): Box {
  return {
    c: v3(center[0], center[1], center[2]),
    h: v3(size[0] / 2, size[1] / 2, size[2] / 2),
    cos: Math.cos(rotY),
    sin: Math.sin(rotY),
    tag,
    name,
  };
}

/** Alto del piso: la calle en cero y la acera subida, con el brocal en rampa para el pie. */
export function altoPiso(x: number, t: Terreno = CALLE): number {
  if (t.brocal === null) return 0;
  const d = (Math.abs(x) - (t.brocal - 0.13)) / 0.12;
  return d <= 0 ? 0 : d >= 1 ? 0.15 : 0.15 * d * d * (3 - 2 * d);
}

/** Alto del piso en cualquier punto de un lugar: aceras, islas, escalones. Solo para dibujar. */
export function sueloEn(stage: StageGeom, x: number, z: number): number {
  let y = 0;
  for (const b of stage.boxes) {
    if (b.tag !== 'ground') continue;
    const dx = x - b.c.x;
    const dz = z - b.c.z;
    if (Math.abs(dx * b.cos - dz * b.sin) <= b.h.x && Math.abs(dx * b.sin + dz * b.cos) <= b.h.z) y = Math.max(y, b.c.y + b.h.y);
  }
  return y;
}

/** Calle de respaldo: un pasillo simple. La usan las pruebas y el juego mientras carga el escenario. */
export function defaultStage(): StageGeom {
  const boxes: Box[] = [];
  const zc = (14 + FIELD.farZ) / 2;
  const zl = 14 - FIELD.farZ;
  // Fachadas de 6 m a cada lado, con techo arriba.
  boxes.push(makeBox([-(FIELD.facadeX + 3), 3, zc], [6, 6, zl], 0, 'wall', 'fachada_izq'));
  boxes.push(makeBox([FIELD.facadeX + 3, 3, zc], [6, 6, zl], 0, 'wall', 'fachada_der'));
  boxes.push(makeBox([0, 4, FIELD.farZ - 3], [20, 8, 6], 0, 'wall', 'fondo'));
  // Aceras.
  boxes.push(makeBox([-3.45, 0.075, zc], [0.9, 0.15, zl], 0, 'ground', 'acera_izq'));
  boxes.push(makeBox([3.45, 0.075, zc], [0.9, 0.15, zl], 0, 'ground', 'acera_der'));
  // El carro estacionado.
  boxes.push(makeBox([-2.15, 0.7, -17], [1.7, 1.4, 4.0], 0, 'car', 'carro'));
  return {
    boxes,
    terreno: CALLE,
    estorbos: estorbosDe(boxes, CALLE.tope),
    landmarks: [{ name: 'zapatos_cable', p: v3(0.4, 5.2, -36), r: 0.35, premio: 'napa' }],
    roofMinY: 2.4,
  };
}

export interface TerrenoJson {
  media?: number;
  tope?: number;
  perdida?: number;
  brocal?: number | null;
  carroDoble?: boolean;
  /** [x, z] de cada uno. */
  puestos?: number[][];
}

/** Lo que diga el lugar, y lo demas como la calle de siempre. */
export function terrenoDe(j: TerrenoJson | undefined): Terreno {
  if (!j) return CALLE;
  const media = j.media ?? CALLE.media;
  const tope = j.tope ?? CALLE.tope;
  const puestos = (j.puestos ?? []).filter((p) => Array.isArray(p) && p.length >= 2).map((p) => v3(p[0], 0, p[1]));
  return {
    media,
    tope,
    perdida: j.perdida ?? tope + (CALLE.perdida - CALLE.tope),
    brocal: j.brocal === undefined ? CALLE.brocal : j.brocal,
    carroDoble: j.carroDoble ?? true,
    puestos: puestos.length === 3 ? puestos : CALLE.puestos,
  };
}

export interface StageJson {
  terreno?: TerrenoJson;
  colliders?: { type?: string; center: number[]; size: number[]; rotY?: number; tag?: string; name?: string }[];
  landmarks?: Record<string, unknown> | { name: string; p?: number[]; pos?: number[]; position?: number[] }[];
}

const TAGS: ColliderTag[] = ['wall', 'ground', 'car', 'roof', 'pole', 'prop'];

/** La chapa, que se acaba de mover `dt` a velocidad `v` y va por `p`, le dio a esto. */
export function leDio(l: Landmark, p: V3, v: V3, dt: number): boolean {
  if (l.solido) return false;
  if (!l.boca) return dist(p, l.p) < l.r;
  // Cruzo el plano de la boca en este paso. El pelito es por el redondeo.
  return p.z <= l.p.z && p.z - v.z * dt > l.p.z - 1e-9 && Math.abs(p.x - l.p.x) < l.boca.x && Math.abs(p.y - l.p.y) < l.boca.y;
}

/** Lo que tiene premio y se gana de un trancazo: la chapa choco con la caja `name`. */
export const solidoDe = (stage: StageGeom, name: string | undefined): Landmark | undefined => (name ? stage.landmarks.find((l) => l.solido && l.name === name) : undefined);

/** Convierte el stage.json del escenario en la geometria que usa la simulacion. */
export function stageFromJson(j: StageJson): StageGeom {
  const base = defaultStage();
  const boxes: Box[] = [];
  for (const c of j.colliders ?? []) {
    if (!c.center || !c.size) continue;
    const tag = (TAGS as string[]).includes(c.tag ?? '') ? (c.tag as ColliderTag) : 'wall';
    // El piso de la calle es el plano y = 0: no hace falta una caja para el.
    if (tag === 'ground' && c.center[1] + c.size[1] / 2 < 0.03) continue;
    boxes.push(makeBox(c.center, c.size, c.rotY ?? 0, tag, c.name));
  }
  if (boxes.length < 2) return base;
  const landmarks: Landmark[] = [];
  const lm = j.landmarks;
  const pushLm = (name: string, raw: unknown) => {
    const o = raw as { p?: number[]; pos?: number[]; position?: number[]; r?: number; premio?: string; boca?: number[]; solido?: boolean } | number[];
    const arr = Array.isArray(o) ? o : (o?.p ?? o?.pos ?? o?.position);
    const premio = Array.isArray(o) ? undefined : (o?.premio ?? (name === 'zapatos_cable' ? 'napa' : undefined));
    if (Array.isArray(arr) && arr.length >= 3 && premio) {
      const r = Math.max(0.35, Math.min(1.5, (o as { r?: number }).r ?? 0.35));
      const boca = (o as { boca?: number[] }).boca;
      landmarks.push({ name, p: v3(arr[0], arr[1], arr[2]), r, premio: premio === 'doble' ? 'doble' : 'napa', ...(boca && { boca: { x: boca[0], y: boca[1] } }), ...((o as { solido?: boolean }).solido && { solido: true }) });
    }
  };
  if (Array.isArray(lm)) for (const l of lm) pushLm(l.name, l);
  else if (lm) for (const k of Object.keys(lm)) pushLm(k, (lm as Record<string, unknown>)[k]);
  const terreno = terrenoDe(j.terreno);
  return { boxes, terreno, estorbos: estorbosDe(boxes, terreno.tope), landmarks, roofMinY: 2.4 };
}

// ---------------------------------------------------------------- gavera

export interface GaveraLocal {
  x: number;
  y: number;
  w: number; // > 0 delante de la boca, < 0 adentro
}

export function gaveraLocal(g: GaveraGeom, p: V3): GaveraLocal {
  const d = sub(p, g.c);
  return { x: dot(d, g.ax), y: dot(d, g.au), w: dot(d, g.an) };
}

export function gaveraPoint(g: GaveraGeom, u: number, v: number, w = 0): V3 {
  return add(add(addScaled(g.c, g.ax, u * g.hw), mul(g.au, v * g.hh)), mul(g.an, w));
}

/** Donde toca la chapa a la gavera, si la toca. `inside` es que entro por la boca. */
export function gaveraHit(g: GaveraGeom, prev: V3, cur: V3, r: number): { inside: boolean; rim: boolean } | null {
  const a = gaveraLocal(g, prev);
  const b = gaveraLocal(g, cur);
  // Cruce de la boca de afuera hacia adentro.
  if (a.w > 0 && b.w <= 0) {
    const t = a.w / (a.w - b.w);
    const x = a.x + (b.x - a.x) * t;
    const y = a.y + (b.y - a.y) * t;
    const ex = Math.abs(x) - g.hw;
    const ey = Math.abs(y) - g.hh;
    if (ex <= 0 && ey <= 0) return { inside: true, rim: ex > -r || ey > -r };
    if (ex <= r && ey <= r) return { inside: false, rim: true };
  }
  // Golpe por fuera del cajon.
  if (Math.abs(b.x) <= g.hw + r && Math.abs(b.y) <= g.hh + r && b.w <= r && b.w >= -g.depth - r) {
    return { inside: b.w < 0 && Math.abs(b.x) < g.hw && Math.abs(b.y) < g.hh, rim: true };
  }
  return null;
}

// ---------------------------------------------------------------- cajas

export interface BoxHit {
  box: Box;
  n: V3; // normal en mundo, hacia afuera
  depth: number;
  top: boolean; // toco la cara de arriba
}

/** Esfera chica contra caja orientada (solo giro en Y). */
export function boxHit(b: Box, p: V3, r: number): BoxHit | null {
  const dx = p.x - b.c.x;
  const dz = p.z - b.c.z;
  const lx = dx * b.cos - dz * b.sin;
  const lz = dx * b.sin + dz * b.cos;
  const ly = p.y - b.c.y;
  const px = b.h.x + r - Math.abs(lx);
  if (px <= 0) return null;
  const py = b.h.y + r - Math.abs(ly);
  if (py <= 0) return null;
  const pz = b.h.z + r - Math.abs(lz);
  if (pz <= 0) return null;
  let nx = 0;
  let ny = 0;
  let nz = 0;
  let depth: number;
  if (py <= px && py <= pz) {
    ny = ly >= 0 ? 1 : -1;
    depth = py;
  } else if (px <= pz) {
    nx = lx >= 0 ? 1 : -1;
    depth = px;
  } else {
    nz = lz >= 0 ? 1 : -1;
    depth = pz;
  }
  // De local a mundo.
  const wx = nx * b.cos + nz * b.sin;
  const wz = -nx * b.sin + nz * b.cos;
  return { box: b, n: v3(wx, ny, wz), depth, top: ny > 0 };
}

export function firstBoxHit(stage: StageGeom, p: V3, r: number): BoxHit | null {
  let best: BoxHit | null = null;
  for (const b of stage.boxes) {
    // Descarte rapido por distancia.
    const rad = Math.max(b.h.x, b.h.z) * 1.4143 + r;
    if (Math.abs(p.x - b.c.x) > rad || Math.abs(p.z - b.c.z) > rad) continue;
    if (Math.abs(p.y - b.c.y) > b.h.y + r) continue;
    const h = boxHit(b, p, r);
    if (h && (!best || h.depth < best.depth)) best = h;
  }
  return best;
}

/** Territorio bueno: una cuna de 90 grados que se abre desde el plato. */
export function isFair(p: V3): boolean {
  return p.z <= -Math.abs(p.x) * 0.85 - 0.3;
}

/** Bases que vale una chapa segun donde la controlan o donde se para. */
export function basesForZ(z: number): 1 | 2 | 3 {
  const L = FIELD.lines;
  if (z > L.doble) return 1;
  if (z > L.triple) return 2;
  return 3;
}
