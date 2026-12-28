// Geometria de la cancha: la calle, la gavera, las rayas de tiza y los
// obstaculos. Todo en metros, +Y arriba. El plato esta en el origen, el
// bateador mira hacia -Z y el pitcher lanza desde z = -10 hacia +Z.

import { V3, v3, DEG, dot, sub, add, mul, addScaled } from './vec';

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

export interface StageGeom {
  boxes: Box[];
  terreno: Terreno;
  /** Cosas a las que pegarles tiene premio (los zapatos del cable). */
  landmarks: Landmark[];
  /** Altura por encima de la cual una superficie plana cuenta como techo. */
  roofMinY: number;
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
    const o = raw as { p?: number[]; pos?: number[]; position?: number[]; r?: number; premio?: string } | number[];
    const arr = Array.isArray(o) ? o : (o?.p ?? o?.pos ?? o?.position);
    const premio = Array.isArray(o) ? undefined : (o?.premio ?? (name === 'zapatos_cable' ? 'napa' : undefined));
    if (Array.isArray(arr) && arr.length >= 3 && premio) {
      const r = Math.max(0.35, Math.min(1.5, (o as { r?: number }).r ?? 0.35));
      landmarks.push({ name, p: v3(arr[0], arr[1], arr[2]), r, premio: premio === 'doble' ? 'doble' : 'napa' });
    }
  };
  if (Array.isArray(lm)) for (const l of lm) pushLm(l.name, l);
  else if (lm) for (const k of Object.keys(lm)) pushLm(k, (lm as Record<string, unknown>)[k]);
  return { boxes, terreno: terrenoDe(j.terreno), landmarks, roofMinY: 2.4 };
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
