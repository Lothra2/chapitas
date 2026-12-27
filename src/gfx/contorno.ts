// El contorno de un cuerpo, para que el palo lo rodee y nunca lo atraviese.
//
// Alrededor de cada hueso se mide hasta donde llega la piel (con ropa, pelo y gorra)
// en cada direccion. Donde la piel va pegada al hueso (cabeza, antebrazos, piernas)
// se mide una sola vez. En el tronco y los hombros, que se deforman con cada gesto,
// se vuelve a medir en cada cuadro sobre la piel ya deformada. Con eso se sabe si un
// punto esta adentro, cuanto y por donde sale mas rapido. El palo se prueba por
// tramos: el que se mete empuja al palo entero, que gira sobre las manos hasta quedar
// apoyado en la ropa.

import * as THREE from 'three/webgpu';
import { V, clamp } from './cuerpo';

export type Zona = 'tronco' | 'brazoL' | 'brazoR' | 'anteL' | 'anteR';

interface Hueso {
  h: string;
  /** Hacia cual otro corre su eje. */
  hijo: string | null;
  zona: Zona;
  /** La piel va con el hueso: se mide una vez. */
  fijo?: boolean;
  /** Puntas por donde tambien se puede salir a lo largo del eje [principio, final]. */
  libre?: [boolean, boolean];
}

const lados = (f: (s: 'Left' | 'Right', z: 'L' | 'R') => Hueso): Hueso[] => [f('Left', 'L'), f('Right', 'R')];

const HUESOS: Hueso[] = [
  { h: 'Hips', hijo: 'Spine', zona: 'tronco' },
  { h: 'Spine', hijo: 'Spine1', zona: 'tronco' },
  { h: 'Spine1', hijo: 'Spine2', zona: 'tronco' },
  { h: 'Spine2', hijo: 'Neck', zona: 'tronco' },
  { h: 'Neck', hijo: 'Head', zona: 'tronco', fijo: true },
  { h: 'Head', hijo: null, zona: 'tronco', fijo: true, libre: [true, true] },
  ...lados((s) => ({ h: `${s}Shoulder`, hijo: `${s}Arm`, zona: 'tronco', libre: [false, true] })),
  ...lados((s) => ({ h: `${s}UpLeg`, hijo: `${s}Leg`, zona: 'tronco', libre: [true, false] })),
  ...lados((s) => ({ h: `${s}Leg`, hijo: `${s}Foot`, zona: 'tronco', fijo: true })),
  ...lados((s, z) => ({ h: `${s}Arm`, hijo: `${s}ForeArm`, zona: `brazo${z}`, libre: [true, false] })),
  ...lados((s, z) => ({ h: `${s}ForeArm`, hijo: `${s}Hand`, zona: `ante${z}`, fijo: true })),
];

const GIROS = 24;
const REBANADA = 0.02;
const TOPE = 40;
/** Vertices por hueso que se vuelven a medir en cada cuadro. */
const CUANTOS = 620;

/** Vertices con lo que cada hueso les pone, listos para deformarlos sin pasar por la malla. */
interface Piel {
  n: number;
  hb: Uint8Array;
  w: Float32Array;
  loc: Float32Array;
}

/** Lo medido de un hueso. Es igual para todas las copias de un personaje. */
interface Perfil {
  def: Hueso;
  /** Ejes en el espacio del hueso. */
  eje: THREE.Vector3;
  e1: THREE.Vector3;
  /** Medida fija: radio por rebanada y por giro. */
  t0: number;
  n: number;
  r: Float32Array;
  piel: Piel | null;
  /** Esfera que lo encierra, en el espacio del hueso. */
  c: THREE.Vector3;
  R: number;
}

interface Medida {
  huesos: string[];
  perfiles: Perfil[];
}

const hechos = new WeakMap<object, Medida>();

const giroDe = (y: number, x: number): number => ((Math.round((Math.atan2(y, x) / (Math.PI * 2)) * GIROS) % GIROS) + GIROS) % GIROS;

/** Mide la piel. `clave` es el modelo original: las copias comparten la medida. */
export function perfiles(clave: object, bones: Record<string, THREE.Bone>, pieles: THREE.SkinnedMesh[]): Medida {
  const ya = hechos.get(clave);
  if (ya) return ya;
  const huesos: string[] = [];
  const idHueso = (n: string): number => {
    const i = huesos.indexOf(n);
    return i >= 0 ? i : huesos.push(n) - 1;
  };
  const de = new Map(HUESOS.map((x, i) => [x.h, i]));
  const nube: number[][] = HUESOS.map(() => []);
  /** Por vertice: 4 veces [hueso, peso, x, y, z]. */
  const piel: number[][] = HUESOS.map(() => []);
  const v = V();
  for (const s of pieles) {
    if (/eyelash|eyebrow|eyes|teeth|tongue/i.test(s.name)) continue;
    const g = s.geometry;
    const pos = g.attributes.position;
    const si = g.attributes.skinIndex;
    const sw = g.attributes.skinWeight;
    if (!pos || !si || !sw) continue;
    const aHueso = s.skeleton.boneInverses.map((b) => b.clone().multiply(s.bindMatrix));
    const nombre = s.skeleton.bones.map((b) => b.name);
    for (let i = 0; i < pos.count; i++) {
      const pone: number[] = [];
      let suma = 0;
      for (let k = 0; k < 4; k++) {
        const w = sw.getComponent(i, k);
        if (w < 0.04) continue;
        const j = si.getComponent(i, k);
        v.fromBufferAttribute(pos, i).applyMatrix4(aHueso[j]);
        pone.push(j, w, v.x, v.y, v.z);
        suma += w;
      }
      const cae = (m: number, x: number, y: number, z: number): void => {
        nube[m].push(x, y, z);
        if (HUESOS[m].fijo) return;
        for (let k = 0; k < 20; k += 5) {
          if (k < pone.length) piel[m].push(idHueso(nombre[pone[k]]), pone[k + 1] / suma, pone[k + 2], pone[k + 3], pone[k + 4]);
          else piel[m].push(0, 0, 0, 0, 0);
        }
      };
      let clav = false;
      for (let k = 0; k < pone.length; k += 5) {
        const m = de.get(nombre[pone[k]]);
        if (m === undefined || pone[k + 1] < (HUESOS[m].fijo ? 0.34 : 0.25)) continue;
        cae(m, pone[k + 2], pone[k + 3], pone[k + 4]);
        clav ||= /Shoulder/.test(HUESOS[m].h);
      }
      // La bola del hombro tambien cuenta para la clavicula, que es donde se recuesta el palo.
      if (clav) continue;
      for (let k = 0; k < pone.length; k += 5) {
        const n = nombre[pone[k]];
        if (!/^(Left|Right)Arm$/.test(n) || pone[k + 1] < 0.25) continue;
        const arm = bones[n];
        const eje = bones[n.replace('Arm', 'ForeArm')].position.clone().normalize();
        if (v.set(pone[k + 2], pone[k + 3], pone[k + 4]).dot(eje) > 0.045) continue;
        v.applyMatrix4(arm.matrix);
        cae(de.get(n.replace('Arm', 'Shoulder'))!, v.x, v.y, v.z);
      }
    }
  }
  const out: Perfil[] = [];
  HUESOS.forEach((def, i) => {
    const b = bones[def.h];
    const p = nube[i];
    if (!b || p.length < 60) return;
    const eje = def.hijo && bones[def.hijo] ? bones[def.hijo].position.clone().normalize() : V(0, 1, 0);
    if (eje.lengthSq() < 0.5) eje.set(0, 1, 0);
    const e1 = Math.abs(eje.x) < 0.8 ? V(1, 0, 0) : V(0, 0, 1);
    e1.addScaledVector(eje, -e1.dot(eje)).normalize();
    const c = V();
    for (let k = 0; k < p.length; k += 3) c.add(v.set(p[k], p[k + 1], p[k + 2]));
    c.divideScalar(p.length / 3);
    let R = 0;
    for (let k = 0; k < p.length; k += 3) R = Math.max(R, Math.hypot(p[k] - c.x, p[k + 1] - c.y, p[k + 2] - c.z));
    const x: Perfil = { def, eje, e1, t0: 0, n: 0, r: new Float32Array(0), piel: null, c, R };
    if (def.fijo) {
      x.r = new Float32Array(TOPE * GIROS);
      const e2 = V().crossVectors(eje, e1);
      [x.t0, x.n] = llena(x.r, p.length / 3, (k, q) => {
        const X = p[k * 3];
        const Y = p[k * 3 + 1];
        const Z = p[k * 3 + 2];
        q[0] = X * eje.x + Y * eje.y + Z * eje.z;
        q[1] = X * e1.x + Y * e1.y + Z * e1.z;
        q[2] = X * e2.x + Y * e2.y + Z * e2.z;
      });
    } else {
      const total = piel[i].length / 20;
      const cada = Math.max(1, Math.floor(total / CUANTOS));
      const n = Math.floor(total / cada);
      const q: Piel = { n, hb: new Uint8Array(n * 4), w: new Float32Array(n * 4), loc: new Float32Array(n * 12) };
      for (let j = 0; j < n; j++) {
        for (let k = 0; k < 4; k++) {
          const a = (j * cada * 4 + k) * 5;
          q.hb[j * 4 + k] = piel[i][a];
          q.w[j * 4 + k] = piel[i][a + 1];
          for (let z = 0; z < 3; z++) q.loc[(j * 4 + k) * 3 + z] = piel[i][a + 2 + z];
        }
      }
      x.piel = q;
    }
    out.push(x);
  });
  const m = { huesos, perfiles: out };
  hechos.set(clave, m);
  return m;
}

const _t = new Float32Array(4096);
const _y = new Float32Array(4096);
const _z = new Float32Array(4096);
const _c: [number, number, number] = [0, 0, 0];
const _lleno = new Uint8Array(TOPE);

/** Radio por rebanada y por giro de una nube de puntos (a lo largo, y las dos de los lados). */
function llena(r: Float32Array, cuantos: number, lee: (k: number, q: [number, number, number]) => void): [number, number] {
  let a = Infinity;
  let z = -Infinity;
  const T = cuantos > _t.length ? new Float32Array(cuantos) : _t;
  const Y = cuantos > _y.length ? new Float32Array(cuantos) : _y;
  const Z = cuantos > _z.length ? new Float32Array(cuantos) : _z;
  for (let k = 0; k < cuantos; k++) {
    lee(k, _c);
    T[k] = _c[0];
    Y[k] = _c[1];
    Z[k] = _c[2];
    if (_c[0] < a) a = _c[0];
    if (_c[0] > z) z = _c[0];
  }
  const n = clamp(Math.ceil((z - a) / REBANADA) + 1, 2, TOPE);
  r.fill(0, 0, n * GIROS);
  for (let k = 0; k < cuantos; k++) {
    const f = Math.min(n - 1, Math.round((T[k] - a) / REBANADA));
    const q = f * GIROS + giroDe(Z[k], Y[k]);
    const d = Math.hypot(Y[k], Z[k]);
    if (d > r[q]) r[q] = d;
  }
  rellena(r, n);
  return [a, n];
}

/** Donde no cayo ningun vertice vale lo que digan los vecinos: primero alrededor, despues a lo largo. */
function rellena(r: Float32Array, n: number): void {
  _lleno.fill(0);
  for (let f = 0; f < n; f++) {
    const o = f * GIROS;
    let hay = 0;
    for (let g = 0; g < GIROS; g++) if (r[o + g] > 0) hay++;
    if (hay < 3) continue;
    _lleno[f] = 1;
    if (hay === GIROS) continue;
    // Los de verdad van en positivo y los inventados en negativo hasta terminar la vuelta.
    for (let g = 0; g < GIROS; g++) {
      if (r[o + g] > 0) continue;
      let i = 1;
      while (r[o + ((g - i + GIROS) % GIROS)] <= 0) i++;
      let j = 1;
      while (r[o + ((g + j) % GIROS)] <= 0) j++;
      r[o + g] = -(r[o + ((g - i + GIROS) % GIROS)] * j + r[o + ((g + j) % GIROS)] * i) / (i + j);
    }
    for (let g = 0; g < GIROS; g++) r[o + g] = Math.abs(r[o + g]);
  }
  for (let f = 0; f < n; f++) {
    if (_lleno[f]) continue;
    let i = f;
    while (i >= 0 && !_lleno[i]) i--;
    let j = f;
    while (j < n && !_lleno[j]) j++;
    const dos = i >= 0 && j < n;
    const u = dos ? (f - i) / (j - i) : i >= 0 ? 0 : 1;
    for (let g = 0; g < GIROS; g++) {
      const A = i >= 0 ? r[i * GIROS + g] : 0;
      const B = j < n ? r[j * GIROS + g] : 0;
      // En las puntas se cierra; entre dos rebanadas buenas, lo de en medio.
      r[f * GIROS + g] = Math.max(r[f * GIROS + g], (A * (1 - u) + B * u) * (dos ? 1 : 0.5));
    }
  }
}

interface Parte {
  P: Perfil;
  b: THREE.Bone;
  hijo: THREE.Bone | null;
  /** Marco en el mundo: origen, eje y los dos de los lados. */
  o: THREE.Vector3;
  eje: THREE.Vector3;
  e1: THREE.Vector3;
  e2: THREE.Vector3;
  /** Medida vigente, en metros del mundo. */
  t0: number;
  n: number;
  alto: number;
  k: number;
  r: Float32Array;
  medida: boolean;
  c: THREE.Vector3;
  R: number;
  /** Por que lado venia pasando el palo (en e1, e2 y a lo largo), y hace cuanto. */
  l1: number;
  l2: number;
  l3: number;
  hace: number;
}

export interface Tramo {
  /** Desde donde y hasta donde se prueba, en metros desde las manos hacia la punta. */
  desde: number;
  hasta: number;
  /** Medio grueso del palo mas lo que se quiera de aire. */
  radio: number;
  zonas: Set<Zona>;
  /** Las manos no se mueven: solo gira. Para los brazos, que van pegados a ellas. */
  quieto?: boolean;
}

const _q = V();
const _l = V();
const _n = V();
const _m = V();

export class Contorno {
  private partes: Parte[] = [];
  private huesos: (THREE.Bone | null)[];

  constructor(medida: Medida, bones: Record<string, THREE.Bone>) {
    this.huesos = medida.huesos.map((n) => bones[n] ?? null);
    for (const P of medida.perfiles) {
      const b = bones[P.def.h];
      if (!b) continue;
      this.partes.push({
        P, b, hijo: P.def.hijo ? bones[P.def.hijo] ?? null : null,
        o: V(), eje: V(), e1: V(), e2: V(), t0: 0, n: 0, alto: REBANADA, k: 1, r: P.piel ? new Float32Array(TOPE * GIROS) : P.r,
        medida: false, c: V(), R: 0, l1: 0, l2: 0, l3: 0, hace: 9,
      });
    }
  }

  /** Los huesos ya se movieron: hay que volver a mirar donde estan. */
  mira(zonas: Set<Zona>): void {
    for (const p of this.partes) {
      if (!zonas.has(p.P.def.zona)) continue;
      const w = p.b.matrixWorld;
      const k = w.getMaxScaleOnAxis();
      p.medida = false;
      p.c.copy(p.P.c).applyMatrix4(w);
      // La piel que se deforma se puede salir un poco de donde estaba en reposo.
      p.R = p.P.R * k * (p.P.piel ? 1.12 : 1);
      p.o.setFromMatrixPosition(w);
      if (p.P.piel && p.hijo) p.eje.setFromMatrixPosition(p.hijo.matrixWorld).sub(p.o).normalize();
      else p.eje.copy(p.P.eje).transformDirection(w);
      p.e1.copy(p.P.e1).transformDirection(w);
      p.e1.addScaledVector(p.eje, -p.e1.dot(p.eje)).normalize();
      p.e2.crossVectors(p.eje, p.e1);
      if (!p.P.piel) {
        p.k = k;
        p.t0 = p.P.t0 * k;
        p.n = p.P.n;
        p.alto = REBANADA * k;
        p.medida = true;
      }
    }
  }

  /** Corte de camara o cambio de manos: lo de antes no cuenta. */
  olvida(): void {
    for (const p of this.partes) p.hace = 9;
  }

  /** Mide una parte sobre la piel tal como esta deformada en este momento. */
  private mide(p: Parte): void {
    const S = p.P.piel!;
    const { o, eje, e1, e2 } = p;
    const { hb, w, loc } = S;
    [p.t0, p.n] = llena(p.r, S.n, (k, q) => {
      let x = 0;
      let y = 0;
      let z = 0;
      for (let i = k * 4, f = i + 4; i < f; i++) {
        const u = w[i];
        if (u === 0) break;
        const m = this.huesos[hb[i]]!.matrixWorld.elements;
        const a = loc[i * 3];
        const b = loc[i * 3 + 1];
        const c = loc[i * 3 + 2];
        x += u * (m[0] * a + m[4] * b + m[8] * c + m[12]);
        y += u * (m[1] * a + m[5] * b + m[9] * c + m[13]);
        z += u * (m[2] * a + m[6] * b + m[10] * c + m[14]);
      }
      x -= o.x;
      y -= o.y;
      z -= o.z;
      q[0] = x * eje.x + y * eje.y + z * eje.z;
      q[1] = x * e1.x + y * e1.y + z * e1.z;
      q[2] = x * e2.x + y * e2.y + z * e2.z;
    });
    // Se mide con una muestra de los vertices: la tela de verdad llega un pelo mas afuera.
    for (let i = p.n * GIROS; i-- > 0; ) p.r[i] += 0.007;
    p.k = 1;
    p.alto = REBANADA;
    p.medida = true;
  }

  /** Hasta donde llega la piel en una rebanada y hacia un lado. */
  private radio(p: Parte, f: number, u1: number, u2: number): number {
    const g = ((Math.atan2(u2, u1) / (Math.PI * 2)) * GIROS + GIROS) % GIROS;
    const f0 = clamp(Math.floor(f), 0, p.n - 1);
    const f1 = Math.min(p.n - 1, f0 + 1);
    const u = clamp(f - f0, 0, 1);
    const g0 = Math.floor(g) % GIROS;
    const g1 = (g0 + 1) % GIROS;
    const h = g - Math.floor(g);
    const r = p.r;
    return (r[f0 * GIROS + g0] * (1 - h) + r[f0 * GIROS + g1] * h) * (1 - u) + (r[f1 * GIROS + g0] * (1 - h) + r[f1 * GIROS + g1] * h) * u;
  }

  /** Cuanto se mete un punto en una parte (negativo si queda aire). Deja en `n` la salida, en mundo. */
  private mete(p: Parte, x: THREE.Vector3, radio: number, n: THREE.Vector3): number {
    if (!p.medida) this.mide(p);
    _l.copy(x).sub(p.o);
    const t = _l.dot(p.eje);
    const f = (t - p.t0) / p.alto;
    const [la, lz] = p.P.def.libre ?? NINGUNA;
    const ax = (f + 0.5) * p.alto;
    const az = (p.n - 0.5 - f) * p.alto;
    if (ax < (la ? -radio : 0) || az < (lz ? -radio : 0)) return -Infinity;
    const y1 = _l.dot(p.e1);
    const y2 = _l.dot(p.e2);
    let d = Math.hypot(y1, y2);
    let u1 = d > 1e-6 ? y1 / d : 1;
    let u2 = d > 1e-6 ? y2 / d : 0;
    let R = this.radio(p, f, u1, u2);
    if (R <= 0) return -Infinity;
    // Si esta adentro porque de un cuadro al otro paso del eje, sale por donde venia.
    if (p.hace < 0.12 && d < R * p.k) {
      const s = p.l1 * y1 + p.l2 * y2;
      const l = Math.hypot(p.l1, p.l2);
      if (l > 0.5 && s < 0 && u1 * p.l1 + u2 * p.l2 < -0.1) {
        d = s / l;
        u1 = p.l1 / l;
        u2 = p.l2 / l;
        R = this.radio(p, f, u1, u2);
      }
    }
    let pen = R * p.k - d;
    n.copy(p.e1).multiplyScalar(u1).addScaledVector(p.e2, u2);
    // Por una punta suelta (la bola del hombro, la coronilla) tambien se sale a lo largo.
    if (la && ax < pen) {
      pen = ax;
      n.copy(p.eje).negate();
    }
    if (lz && az < pen) {
      pen = az;
      n.copy(p.eje);
    }
    return pen + radio;
  }

  /** Metros de aire entre un punto y el cuerpo (negativo si esta adentro). */
  aire(x: THREE.Vector3, zonas: Set<Zona>): number {
    let pen = -0.5;
    for (const p of this.partes) {
      if (!zonas.has(p.P.def.zona) || x.distanceTo(p.c) - p.R > -pen) continue;
      pen = Math.max(pen, this.mete(p, x, 0, _n));
    }
    return -pen;
  }

  /** Metros que un punto esta metido en el cuerpo (negativo si queda aire). Deja en `sale`, si se la dan, por donde se sale, en mundo. */
  dentro(x: THREE.Vector3, zonas: Set<Zona>, sale: THREE.Vector3 | null): number {
    let pen = -0.5;
    for (const p of this.partes) {
      if (!zonas.has(p.P.def.zona) || x.distanceTo(p.c) - p.R > -pen) continue;
      const e = this.mete(p, x, 0, _n);
      if (e <= pen) continue;
      pen = e;
      sale?.copy(_n);
    }
    return pen;
  }

  /** Lo mas metido que esta el palo ahora mismo, en metros. */
  hondo(H: THREE.Vector3, D: THREE.Vector3, o: Tramo): number {
    return this.peor(H, D, o, _n, false)?.pen ?? -1;
  }

  private peor(H: THREE.Vector3, D: THREE.Vector3, o: Tramo, n: THREE.Vector3, guarda: boolean): { pen: number; s: number } | null {
    let pen = -Infinity;
    let donde = 0;
    for (const p of this.partes) {
      if (!o.zonas.has(p.P.def.zona)) continue;
      // Lejos de la esfera que lo encierra no hay nada que probar.
      const c = _q.copy(p.c).sub(H);
      const s0 = clamp(c.dot(D), o.desde, o.hasta);
      const lejos = c.addScaledVector(D, -s0).length();
      if (lejos > p.R + o.radio + 0.03) {
        if (guarda) p.hace = 9;
        continue;
      }
      const a = Math.max(o.desde, s0 - p.R - 0.04);
      const b = Math.min(o.hasta, s0 + p.R + 0.04);
      const N = Math.max(1, Math.ceil((b - a) / 0.02));
      let mejor = -Infinity;
      for (let i = 0; i <= N; i++) {
        const s = a + ((b - a) * i) / N;
        const e = this.mete(p, _q.copy(H).addScaledVector(D, s), o.radio, _m);
        if (e <= mejor) continue;
        mejor = e;
        if (e > pen) {
          pen = e;
          donde = s;
          n.copy(_m);
        }
        if (guarda && e > -0.05) {
          p.l1 = _m.dot(p.e1);
          p.l2 = _m.dot(p.e2);
          p.l3 = _m.dot(p.eje);
        }
      }
      if (guarda) p.hace = mejor > -0.05 ? 0 : 9;
    }
    return pen > -Infinity ? { pen, s: donde } : null;
  }

  /**
   * Saca el palo del cuerpo moviendolo lo menos posible: gira sobre las manos H y,
   * si lo que toca esta pegado a ellas, las manos se apartan. Devuelve cuanto giro.
   */
  despeja(H: THREE.Vector3, D: THREE.Vector3, o: Tramo, dt: number): number {
    for (const p of this.partes) if (o.zonas.has(p.P.def.zona)) p.hace += dt;
    let girado = 0;
    for (let i = 0; i < 14; i++) {
      const w = this.peor(H, D, o, _n, false);
      if (!w || w.pen < 0.0008) break;
      const n = _n.addScaledVector(D, -_n.dot(D));
      const l = n.length();
      if (l < 0.05) {
        // De punta contra el cuerpo: no hay para donde girar, se retira.
        H.addScaledVector(D, -w.pen);
        continue;
      }
      n.divideScalar(l);
      const corre = o.quieto ? 0 : clamp(1 - (w.s - 0.1) / 0.22, 0, 1);
      if (corre > 0) H.addScaledVector(n, w.pen * corre);
      if (corre < 1) {
        const a = Math.min(0.3, ((w.pen * 1.04) / Math.max(0.12, w.s)) * (1 - corre));
        girado += a;
        D.multiplyScalar(Math.cos(a)).addScaledVector(n, Math.sin(a)).normalize();
      }
    }
    this.peor(H, D, o, _n, true);
    return girado;
  }
}

const NINGUNA: [boolean, boolean] = [false, false];
