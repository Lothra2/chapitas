// Un cuerpo movido por captura: cadera, columna, escapulas, cabeza y piernas.
//
// Las tablas de bateo y de pitcheo dicen como iba el cuerpo del profesional. Aqui
// se le pone ese movimiento a un esqueleto con otras medidas: los pies pisan donde
// pisaban, la cadera viaja a escala, el giro se reparte por la columna y las
// rodillas doblan hacia donde doblaban. Los brazos los resuelve cada quien.
//
// Espacio del modelo: +Y arriba, en reposo mira a +Z y su izquierda es +X.

import * as THREE from 'three/webgpu';
import { CADERA, CANALES_LIBRE, CH, mezclar, munecas, normalizar } from '../sim/captura';

export const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);
export const Q = (): THREE.Quaternion => new THREE.Quaternion();
export const DEG = Math.PI / 180;
export const UP = V(0, 1, 0);
export const clamp = (x: number, a: number, b: number): number => Math.min(b, Math.max(a, x));
export const smooth = (x: number): number => {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
};

export interface LegRig {
  up: string;
  lo: string;
  foot: string;
  toe: string;
  l1: number;
  l2: number;
  upInv: THREE.Quaternion;
  loInv: THREE.Quaternion;
  hip: THREE.Vector3; // en el espacio del hueso de la cadera
  ankleFromBall: THREE.Vector3; // tobillo respecto a la bola del pie, en reposo
  ballY: number;
}

/** Lo que un cuello gira comodo respecto al pecho, y el tope. A los lados, hacia abajo y hacia arriba. */
const CUELLO = { lado: [50 * DEG, 80 * DEG], abajo: [34 * DEG, 56 * DEG], arriba: [22 * DEG, 40 * DEG], ladeo: [22 * DEG, 38 * DEG] };

/** Hasta lo comodo pasa igual. De ahi en adelante cuesta cada vez mas y nunca llega al tope. */
function aprieta(a: number, [comodo, tope]: number[]): number {
  const x = Math.abs(a);
  return x <= comodo ? a : Math.sign(a) * (comodo + (tope - comodo) * (1 - Math.exp(-(x - comodo) / (tope - comodo))));
}

/**
 * Un giro alrededor de un hueso, con tope. Hasta `tope` pasa igual. De ahi en adelante lo
 * que le piden ya es para el otro lado, asi que se devuelve poco a poco y a media vuelta
 * vale cero: por donde se mire, nunca brinca.
 */
export function pliega(a: number, tope: number): number {
  const x = Math.atan2(Math.sin(a), Math.cos(a));
  const m = Math.abs(x);
  return m <= tope ? x : (Math.sign(x) * tope * (Math.PI - m)) / (Math.PI - tope);
}

const esfera = (a: THREE.Vector3, b: THREE.Vector3, k: number, out: THREE.Vector3): THREE.Vector3 => {
  const t = Math.acos(clamp(a.dot(b), -1, 1));
  const s = Math.sin(t);
  if (s < 1e-3) return out.copy(a).lerp(b, k).normalize();
  const x = Math.sin((1 - k) * t) / s;
  const y = Math.sin(k * t) / s;
  return out.set(a.x * x + b.x * y, a.y * x + b.y * y, a.z * x + b.z * y);
};

const _a = V();
const _b = V();
const _m = V();
const _p = V();
const _r = V();

/**
 * La mano de un sitio a otro como la lleva un hombro: en arco. `a` y `b` van desde el
 * hombro, en el marco del pecho (+Z al frente). `sx` es 1 en la izquierda y -1 en la derecha.
 */
export function arco(a: THREE.Vector3, b: THREE.Vector3, k: number, sx: number, out: THREE.Vector3): THREE.Vector3 {
  const la = a.length();
  const lb = b.length();
  if (la < 1e-4 || lb < 1e-4) return out.copy(a).lerp(b, k);
  const A = _a.copy(a).divideScalar(la);
  const B = _b.copy(b).divideScalar(lb);
  const ang = Math.acos(clamp(A.dot(B), -1, 1));
  // Cuanto mas lejos esta un sitio del otro, mas por fuera y por delante pasa. Y si uno
  // queda a la espalda y el otro al frente, por el costado.
  const cruza = A.z * B.z < 0 ? smooth((Math.abs(A.z - B.z) - 0.35) / 0.7) : 0;
  const w = Math.max(smooth((ang - 0.9) / 1.2), 0.85 * cruza);
  _m.copy(A).add(B);
  if (_m.lengthSq() > 1e-6) _m.normalize();
  _m.multiplyScalar(1 - w);
  _m.x += w * sx * (0.62 + 0.4 * cruza);
  _m.y -= w * 0.14;
  _m.z += w * 0.77 * (1 - cruza);
  _m.normalize();
  esfera(A, _m, k, _p);
  esfera(_m, B, k, _r);
  return esfera(_p, _r, k, out).multiplyScalar(la + (lb - la) * k);
}

/** Orientacion de un marco dado por una direccion y una bisagra. */
export function frameQ(dir: THREE.Vector3, hinge: THREE.Vector3, out: THREE.Quaternion): THREE.Quaternion {
  const d = dir.clone().normalize();
  const n = hinge.clone().addScaledVector(d, -hinge.dot(d)).normalize();
  return out.setFromRotationMatrix(new THREE.Matrix4().makeBasis(d, n, V().crossVectors(d, n)));
}

export const v3 = (p: Float64Array, c: number): THREE.Vector3 => V(p[c], p[c + 1], p[c + 2]);
export const q4 = (p: Float64Array, c: number): THREE.Quaternion => new THREE.Quaternion(p[c], p[c + 1], p[c + 2], p[c + 3]);
/** Para donde apunta la cadera, visto desde arriba. */
const rumboDe = (p: Float64Array): number => {
  const f = V(0, 0, 1).applyQuaternion(q4(p, CH.pel));
  return Math.atan2(f.x, f.z);
};
/** Cuanto se voltea el cuerpo de una pose a la otra. */
export const giroEntre = (a: Float64Array, b: Float64Array): number => {
  const d = rumboDe(b) - rumboDe(a);
  return Math.abs(Math.atan2(Math.sin(d), Math.cos(d)));
};
export const put3 = (p: Float64Array, c: number, v: THREE.Vector3): void => {
  p[c] = v.x;
  p[c + 1] = v.y;
  p[c + 2] = v.z;
};
export const put4 = (p: Float64Array, c: number, q: THREE.Quaternion): void => {
  p[c] = q.x;
  p[c + 1] = q.y;
  p[c + 2] = q.z;
  p[c + 3] = q.w;
};

export interface RigBones {
  bones: Record<string, THREE.Bone>;
  root: THREE.Object3D;
}

export interface Tronco {
  pelvis: THREE.Quaternion;
  chest: THREE.Quaternion;
  hipQ: THREE.Quaternion;
  hipP: THREE.Vector3;
  joint: THREE.Vector3;
  mid: THREE.Vector3;
  sh: { L: THREE.Vector3; R: THREE.Vector3 };
  clav: { L: THREE.Quaternion; R: THREE.Quaternion };
}

/** Lo que hace falta de una mano para leer como esta puesta. */
export interface ManoHueso {
  hand: THREE.Bone;
  f: THREE.Vector3;
  p: THREE.Vector3;
}

const LADOS: ['L' | 'R', string, number, number, number, number, number, number, number][] = [
  ['L', 'Left', CH.homL, CH.pieL, CH.girL, CH.rodL, CH.codL, CH.manL, CH.munL],
  ['R', 'Right', CH.homR, CH.pieR, CH.girR, CH.rodR, CH.codR, CH.manR, CH.munR],
];

export abstract class Cuerpo {
  /** Hubo un corte: lo que venia de antes ya no cuenta. Lo apaga el actor al terminar el cuadro. */
  corte = true;
  /** 0 = manda el clip, 1 = manda esta postura. */
  w = 0;
  goal = 0;
  protected restQ: Record<string, THREE.Quaternion> = {};
  protected legs: { L: LegRig; R: LegRig } | null = null;
  /** Cadena de la columna, en espacio local de cada hueso. */
  protected chain: { n: string; p: THREE.Vector3; k: number }[] = [];
  /** Clavicula y hombro respecto al pecho, en reposo. */
  protected girdle: Record<'L' | 'R', { bone: string; c: THREE.Vector3; s: THREE.Vector3 }> = {
    L: { bone: 'LeftShoulder', c: V(), s: V() },
    R: { bone: 'RightShoulder', c: V(), s: V() },
  };
  protected hipsParentInv = new THREE.Matrix4();
  protected hipsParentQ = Q();
  /** Del hueso de la cadera al medio de las dos articulaciones. */
  protected hipOff = V();
  protected s = 1;
  /** Largos del brazo y del antebrazo. */
  protected arm: [number, number] = [0.27, 0.26];
  /** La pose de ahora, en las columnas de la captura. */
  protected cur: Float64Array;
  /** De donde sale una transicion, con que velocidad venia todo y hace cuanto. */
  protected from: Float64Array;
  /** Por que lado va girando cada parte en la transicion de ahora. */
  protected lados = new Int8Array(CANALES_LIBRE);
  protected fromVel: Float64Array;
  protected vel: Float64Array;
  protected sinceFrom = 0;
  protected srcBuf: Float64Array;
  /** Cuanto le hace caso la cabeza a lo que mira: 1 = lo sigue, 0 = va como en la captura. */
  atencion = 1;
  /** La de verdad: cambia de una a otra como cambia una persona, no de golpe. */
  protected aten = 1;
  /** Cuanto de la inclinacion de la cabeza de la captura se deja pasar. */
  protected ladea = 1;
  /** 0..1: agacha la cabeza, el que abanico o se poncho no anda mirando el cielo. */
  protected agacha = 0;
  /** Lo que las piernas tienen corrida la cadera para alcanzar el piso. */
  protected corrido = V();
  /** Cabeceo con la musica, en radianes hacia abajo. */
  protected cabeceo = 0;
  /** Hacia donde dobla cada rodilla, girando sobre la pierna desde el frente de la cadera. */
  private rodilla = { L: 0, R: 0, hay: false };
  /** Para donde llevaba la cara en el cuadro anterior. */
  private readonly cara = { f: V(), hay: false };

  /** Hay que crearlo con el esqueleto en reposo y la raiz en el origen. */
  constructor(protected r: RigBones, canales: number) {
    this.cur = new Float64Array(canales);
    this.from = new Float64Array(canales);
    this.fromVel = new Float64Array(canales);
    this.vel = new Float64Array(canales);
    this.srcBuf = new Float64Array(canales);
    const b = r.bones;
    const need = ['Hips', 'Spine', 'Spine1', 'Spine2', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'RightUpLeg', 'RightLeg', 'RightFoot', 'LeftArm', 'RightArm'];
    if (need.some((n) => !b[n])) return;
    const inv = r.root.matrixWorld.clone().invert();
    const rootQ = r.root.getWorldQuaternion(Q()).invert();
    const pos = (n: string): THREE.Vector3 => b[n].getWorldPosition(V()).applyMatrix4(inv);
    for (const n in b) this.restQ[n] = rootQ.clone().multiply(b[n].getWorldQuaternion(Q()));
    const hp = b['Hips'].parent!;
    this.hipsParentInv.copy(inv).multiply(hp.matrixWorld).invert();
    this.hipsParentQ.copy(rootQ).multiply(hp.getWorldQuaternion(Q())).invert();
    const leg = (side: 'Left' | 'Right'): LegRig => {
      const H = pos(side + 'UpLeg');
      const K = pos(side + 'Leg');
      const A = pos(side + 'Foot');
      const toe = b[side + 'ToeBase'];
      const B = toe ? pos(side + 'ToeBase') : A.clone().add(V(0, -A.y + 0.02, 0.13));
      const hinge = V(1, 0, 0);
      return {
        up: side + 'UpLeg', lo: side + 'Leg', foot: side + 'Foot', toe: side + 'ToeBase',
        l1: H.distanceTo(K), l2: K.distanceTo(A),
        upInv: frameQ(K.clone().sub(H), hinge, Q()).invert().multiply(this.restQ[side + 'UpLeg']),
        loInv: frameQ(A.clone().sub(K), hinge, Q()).invert().multiply(this.restQ[side + 'Leg']),
        hip: b[side + 'UpLeg'].position.clone(),
        ankleFromBall: A.clone().sub(B),
        ballY: B.y,
      };
    };
    this.legs = { L: leg('Left'), R: leg('Right') };
    const mid = pos('LeftUpLeg').add(pos('RightUpLeg')).multiplyScalar(0.5);
    this.hipOff = mid.clone().sub(pos('Hips'));
    this.s = mid.y / CADERA;
    if (b['LeftHand']) this.arm = [pos('LeftArm').distanceTo(pos('LeftForeArm')), pos('LeftForeArm').distanceTo(pos('LeftHand'))];
    this.chain = [
      { n: 'Spine', p: b['Spine'].position.clone(), k: 0.26 },
      { n: 'Spine1', p: b['Spine1'].position.clone(), k: 0.62 },
      { n: 'Spine2', p: b['Spine2'].position.clone(), k: 1 },
    ];
    const top = pos('Spine2');
    for (const [s, side] of [['L', 'Left'], ['R', 'Right']] as ['L' | 'R', string][]) {
      const c = b[side + 'Shoulder'] ? pos(side + 'Shoulder') : top.clone();
      this.girdle[s].c = c.sub(top);
      this.girdle[s].s = pos(side + 'Arm').sub(top);
    }
  }

  get ok(): boolean {
    return !!this.legs;
  }

  /** La cabeza sigue haciendo lo que hacia con el que mandaba antes. */
  protected heredaMirada(o: Cuerpo): void {
    this.aten = o.aten;
    this.agacha = o.agacha;
    this.rodilla = { ...o.rodilla };
    this.cara.f.copy(o.cara.f);
    this.cara.hay = o.cara.hay;
    // Se lee de los huesos ya corridos: de aqui en adelante la cuenta empieza en cero.
    this.corrido.set(0, 0, 0);
  }

  /** Con que velocidad viene cada columna. */
  get impulso(): Float64Array {
    return this.vel;
  }

  /** Sigue con el impulso del que mandaba, en las columnas que las dos tablas comparten. */
  protected heredaImpulso(o: Cuerpo, hasta: number): void {
    // Un giro se escribe de dos maneras: que sea la misma, o la velocidad iria al reves.
    for (const c of [CH.pel, CH.tor, CH.cab, CH.manL, CH.manR]) {
      let d = 0;
      for (let i = 0; i < 4; i++) d += this.cur[c + i] * o.cur[c + i];
      if (d < 0) for (let i = 0; i < 4; i++) this.cur[c + i] *= -1;
    }
    this.vel.fill(0);
    this.vel.set(o.vel.subarray(0, hasta));
  }

  // --------------------------------------------------------- transiciones

  /** Guarda desde donde sale una transicion y con que velocidad venia todo. */
  protected mark(): void {
    this.from.set(this.cur);
    this.lados.fill(0);
    this.sinceFrom = 0;
    for (let c = 0; c < this.cur.length; c++) this.fromVel[c] = clamp(this.vel[c], -3, 3);
    for (const k of [CH.pieL, CH.girL, CH.pieR, CH.girR]) for (let i = 0; i < 3; i++) this.fromVel[k + i] = 0;
  }

  /** Con que velocidad viene cada parte: lo hereda la proxima transicion. */
  protected medir(before: Float64Array, dt: number): void {
    if (dt < 1e-5) return;
    this.aten += (this.atencion - this.aten) * (1 - Math.exp(-dt * 5));
    this.corrido.multiplyScalar(Math.exp(-dt * 7));
    const k = 1 - Math.exp(-dt * 40);
    for (let c = 0; c < this.cur.length; c++) this.vel[c] += ((this.cur[c] - before[c]) / dt - this.vel[c]) * k;
  }

  /** Lo que se venia moviendo no frena en seco: sigue un poquito y se funde. */
  protected inercia(): number {
    return 0.11 * (1 - Math.exp(-this.sinceFrom / 0.11));
  }

  /**
   * De la pose guardada a otra, t de 0 a 1. El cuerpo se funde y los pies que
   * cambian de sitio dan un paso, primero uno y despues el otro.
   */
  protected cruzar(to: Float64Array, t: number, primero: 'L' | 'R' = 'L'): void {
    const f = this.from;
    const slide = this.inercia();
    const src = this.srcBuf;
    for (let c = 0; c < src.length; c++) src[c] = f[c] + this.fromVel[c] * slide;
    normalizar(src);
    mezclar(src, to, smooth(t), this.cur, this.lados);
    this.enArco(src, to, smooth(t));
    const feetU = [smooth(t / 0.58), smooth((t - 0.42) / 0.58)];
    const L: [number, number] = [CH.pieL, CH.girL];
    const R: [number, number] = [CH.pieR, CH.girR];
    (primero === 'L' ? [L, R] : [R, L]).forEach(([a, g], i) => {
      const k = feetU[i];
      const far = Math.hypot(to[a] - f[a], to[a + 2] - f[a + 2]) + Math.abs(to[g] - f[g]) * 0.06;
      for (let c = 0; c < 3; c++) {
        this.cur[a + c] = f[a + c] + (to[a + c] - f[a + c]) * k;
        this.cur[g + c] = f[g + c] + (to[g + c] - f[g + c]) * k;
      }
      const lift = Math.sin(Math.PI * k) * Math.min(0.07, far * 0.5);
      this.cur[a + 1] += lift;
      this.cur[g + 1] += lift * 3.2;
    });
  }

  /** Las manos libres van de una pose a la otra alrededor del hombro: derecho pasarian por dentro del cuerpo. */
  protected enArco(a: Float64Array, b: Float64Array, k: number): void {
    if (this.cur.length !== CANALES_LIBRE || k >= 1) return;
    const A = q4(a, CH.tor).invert();
    const B = q4(b, CH.tor).invert();
    const C = q4(this.cur, CH.tor);
    for (const [c, sx] of [[CH.munL, 1], [CH.munR, -1]]) put3(this.cur, c, arco(v3(a, c).applyQuaternion(A), v3(b, c).applyQuaternion(B), k, sx, V()).applyQuaternion(C));
  }

  /** Lee en las columnas de la captura como estan los huesos en este momento, venga de donde venga. */
  protected leerHuesos(manos: { L: ManoHueso | null; R: ManoHueso | null }): void {
    if (!this.legs) return;
    const { bones: b, root } = this.r;
    const s = this.s;
    root.updateMatrixWorld(true);
    const inv = root.matrixWorld.clone().invert();
    const rq = root.getWorldQuaternion(Q()).invert();
    const pos = (n: string): THREE.Vector3 => b[n].getWorldPosition(V()).applyMatrix4(inv);
    const rot = (n: string): THREE.Quaternion => rq.clone().multiply(b[n].getWorldQuaternion(Q())).multiply(this.restQ[n].clone().invert());
    // La parte de un vector que se sale de una linea: hacia donde dobla.
    const dobla = (A: THREE.Vector3, M: THREE.Vector3, B: THREE.Vector3, si: THREE.Vector3): THREE.Vector3 => {
      const d = B.clone().sub(A).normalize();
      const v = M.clone().sub(A);
      v.addScaledVector(d, -v.dot(d));
      return v.length() > 0.004 ? v.normalize() : si;
    };
    const p = this.cur;
    put3(p, CH.hip, pos('LeftUpLeg').add(pos('RightUpLeg')).multiplyScalar(0.5 / s));
    put4(p, CH.pel, rot('Hips'));
    const pecho = rot('Spine2');
    put4(p, CH.tor, pecho);
    if (b['Head']) put4(p, CH.cab, rot('Head'));
    const sh = { L: pos('LeftArm'), R: pos('RightArm') };
    put3(p, CH.mid, sh.L.clone().add(sh.R).multiplyScalar(0.5 / s));
    const alPecho = pecho.clone().invert();
    const L = this.arm[0] + this.arm[1];
    for (const [k, side, hom, pie, gir, rod, cod, man, mun] of LADOS) {
      const g = this.girdle[k];
      if (b[g.bone]) {
        const a = g.s.clone().sub(g.c);
        const d = sh[k].clone().sub(pos(g.bone)).applyQuaternion(alPecho).setLength(a.length());
        put3(p, hom, d.sub(a).divideScalar(s * 0.9));
      }
      const leg = this.legs[k];
      const fq = rot(leg.foot);
      const e = new THREE.Euler().setFromQuaternion(fq, 'YXZ');
      const ball = b[leg.toe] ? pos(leg.toe) : pos(leg.foot).sub(leg.ankleFromBall.clone().applyQuaternion(fq));
      p[pie] = ball.x / s;
      p[pie + 1] = Math.max(0, (ball.y - leg.ballY - Math.abs(Math.sin(e.z)) * 0.032) / s);
      p[pie + 2] = ball.z / s;
      p[gir] = e.y;
      p[gir + 1] = e.x;
      p[gir + 2] = e.z / 0.8;
      put3(p, rod, dobla(pos(leg.up), pos(leg.lo), pos(leg.foot), V(Math.sin(e.y), 0, Math.cos(e.y))));
      const h = manos[k];
      if (!h || !b[side + 'ForeArm'] || !b[side + 'Hand']) continue;
      const W = pos(side + 'Hand');
      // En el bateo esa columna es del palo.
      if (k === 'R' || p.length === CANALES_LIBRE) put3(p, mun, W.clone().sub(sh[k]).divideScalar(L));
      put3(p, cod, dobla(sh[k], pos(side + 'ForeArm'), W, V(0, 0, -1)));
      // Marco de la mano: dedos, indice a menique y el que completa.
      const hq = rq.clone().multiply(h.hand.getWorldQuaternion(Q()));
      const f = h.f.clone().applyQuaternion(hq).normalize();
      const c = h.p.clone().applyQuaternion(hq).multiplyScalar(k === 'L' ? -1 : 1);
      c.addScaledVector(f, -c.dot(f)).normalize();
      put4(p, man, Q().setFromRotationMatrix(new THREE.Matrix4().makeBasis(f, V().crossVectors(c, f), c)));
    }
  }

  // -------------------------------------------------------------- cuerpo

  /** Columna y hombros para una pose, con un corrimiento de cadera y un giro extra. */
  protected torso(p: Float64Array, shift: THREE.Vector3, extra: THREE.Quaternion): Tronco {
    const part = Q().slerp(extra, 0.35);
    const pelvis = part.multiply(q4(p, CH.pel));
    const chest = extra.clone().multiply(q4(p, CH.tor));
    const hipQ = pelvis.clone().multiply(this.restQ['Hips']);
    const joint = v3(p, CH.hip).multiplyScalar(this.s).add(shift);
    const hipP = joint.clone().sub(this.hipOff.clone().applyQuaternion(pelvis));
    const at = hipP.clone();
    let q = hipQ;
    for (const c of this.chain) {
      at.add(c.p.clone().applyQuaternion(q));
      q = pelvis.clone().slerp(chest, c.k).multiply(this.restQ[c.n]);
    }
    const mid = V();
    const clav = { L: Q(), R: Q() };
    const sh = { L: V(), R: V() };
    for (const s of ['L', 'R'] as const) {
      const g = this.girdle[s];
      const a = g.s.clone().sub(g.c);
      const m = v3(p, s === 'L' ? CH.homL : CH.homR).multiplyScalar(this.s * 0.9);
      const b = a.clone().add(m);
      const d = Q().setFromUnitVectors(a.clone().normalize(), b.normalize());
      const ang = 2 * Math.acos(clamp(Math.abs(d.w), 0, 1));
      if (ang > 0.5) d.slerp(Q(), 1 - 0.5 / ang);
      clav[s] = d;
      mid.add(sh[s].copy(a.applyQuaternion(d).add(g.c).applyQuaternion(chest).add(at)));
    }
    mid.multiplyScalar(0.5);
    return { pelvis, chest, hipQ, hipP, joint, mid, sh, clav };
  }

  /** La pose que se esta mostrando: la de ahora, con lo que cada oficio le sume. */
  protected get pose(): Float64Array {
    return this.cur;
  }

  /** Donde va el tronco con esta pose. Cada oficio lo lleva a lo suyo. */
  protected follow(p: Float64Array): Tronco {
    return this.reach(p, V(), Q());
  }

  /**
   * Las piernas tienen un largo: si la cadera quedo muy lejos de un pie apoyado, baja.
   * Al despegar el pie no la suelta de golpe: vuelve a su sitio poco a poco.
   */
  protected reach(p: Float64Array, shift: THREE.Vector3, extra: THREE.Quaternion): Tronco {
    const base = shift.clone();
    shift.add(this.corrido);
    let t = this.torso(p, shift, extra);
    for (let i = 0; i < 2; i++) {
      for (const [L, a, g] of [[this.legs!.L, CH.pieL, CH.girL], [this.legs!.R, CH.pieR, CH.girR]] as [LegRig, number, number][]) {
        const pisa = 1 - smooth((p[a + 1] - 0.008) / 0.04);
        if (pisa <= 0) continue;
        const { ankle } = this.foot(L, p, a, g);
        const H = L.hip.clone().applyQuaternion(t.hipQ).add(t.hipP);
        const d = ankle.clone().sub(H);
        const over = (d.length() - (L.l1 + L.l2) * 0.992) * pisa;
        if (over > 0.001) {
          shift.addScaledVector(d.normalize(), over * 1.05);
          t = this.torso(p, shift, extra);
        }
      }
    }
    this.corrido.copy(shift).sub(base);
    return t;
  }

  protected foot(L: LegRig, p: Float64Array, a: number, g: number): { ankle: THREE.Vector3; q: THREE.Quaternion; yaw: THREE.Quaternion } {
    const s = this.s;
    const yaw = Q().setFromAxisAngle(UP, p[g]);
    const roll = clamp(p[g + 2], -0.5, 0.5) * 0.8;
    const q = yaw.clone().multiply(Q().setFromEuler(new THREE.Euler(p[g + 1], 0, roll, 'XYZ')));
    // Apoyado sobre un borde, la suela no entra al piso.
    const ball = V(p[a] * s, Math.max(0, p[a + 1]) * s + L.ballY + Math.abs(Math.sin(roll)) * 0.032, p[a + 2] * s);
    return { ankle: L.ankleFromBall.clone().applyQuaternion(q).add(ball), q, yaw };
  }

  /** Escribe los huesos del cuerpo (todo menos brazos y manos). */
  apply(lookDir: THREE.Vector3 | null, dt: number): void {
    if (!this.legs || this.w <= 0.001) return;
    const b = this.r.bones;
    const w = this.w;
    const { chest, pelvis, hipQ, hipP, clav } = this.follow(this.cur);
    const p = this.pose;

    const put = (name: string, modelQ: THREE.Quaternion, parentModelQ: THREE.Quaternion): void => {
      const bone = b[name];
      if (bone) bone.quaternion.slerp(parentModelQ.clone().invert().multiply(modelQ), w);
    };

    // Cadera.
    const hips = b['Hips'];
    hips.quaternion.slerp(this.hipsParentQ.clone().multiply(hipQ), w);
    hips.position.lerp(hipP.clone().applyMatrix4(this.hipsParentInv), w);

    // Columna: el giro se reparte, mas arriba que abajo.
    let prev = hipQ;
    for (const { n, k } of this.chain) {
      const q = pelvis.clone().slerp(chest, k).multiply(this.restQ[n]);
      put(n, q, prev);
      prev = q;
    }
    // Hombros: la escapula sube, baja y se adelanta como en la captura.
    for (const s of ['L', 'R'] as const) {
      const n = this.girdle[s].bone;
      if (b[n]) put(n, chest.clone().multiply(clav[s]).multiply(this.restQ[n]), prev);
    }
    // Cuello y cabeza: la cabeza sigue la chapa con la inclinacion que traia el bateador.
    if (b['Neck'] && b['Head']) {
      const look = this.cabeza(q4(p, CH.cab), chest, lookDir, dt);
      const neckQ = chest.clone().slerp(look, 0.45).multiply(this.restQ['Neck']);
      put('Neck', neckQ, prev);
      put('Head', look.multiply(this.restQ['Head']), neckQ);
    }
    const paso = this.corte || !this.rodilla.hay ? Infinity : dt * 15;
    this.rodilla.hay = true;
    this.leg('L', hipP, hipQ, pelvis, p, CH.pieL, CH.girL, CH.rodL, w, paso);
    this.leg('R', hipP, hipQ, pelvis, p, CH.pieR, CH.girR, CH.rodR, w, paso);
  }

  /**
   * Como queda la cabeza. Parte de como la llevaba la captura y se va hacia lo que
   * mira, pero solo hasta donde da un cuello desde donde esta el pecho en ese
   * instante. Lo que quedo a la espalda no se mira: para eso hay que voltearse.
   */
  private cabeza(cab: THREE.Quaternion, chest: THREE.Quaternion, lookDir: THREE.Vector3 | null, dt: number): THREE.Quaternion {
    const inv = chest.clone().invert();
    const f0 = V(0, 0, 1).applyQuaternion(cab).applyQuaternion(inv);
    // Angulos respecto al pecho: a los lados, y positivo hacia abajo.
    const lado0 = Math.atan2(f0.x, f0.z);
    const baja0 = -Math.asin(clamp(f0.y, -1, 1));
    let lado = lado0;
    let baja = baja0;
    if (lookDir) {
      const d = lookDir.clone().applyQuaternion(inv).normalize();
      const l = Math.atan2(d.x, d.z);
      const b = -Math.asin(clamp(d.y, -1, 1));
      const k = 0.92 * this.aten * (1 - smooth((Math.abs(l) - 98 * DEG) / (42 * DEG)));
      lado += (aprieta(l, CUELLO.lado) - lado) * k;
      baja += (aprieta(b, b > 0 ? CUELLO.abajo : CUELLO.arriba) - baja) * k;
    }
    baja += this.cabeceo;
    if (this.agacha > 0) baja += Math.max(0, CUELLO.abajo[1] - baja) * 0.62 * this.agacha;
    const hacia = (l: number, b: number, v: THREE.Vector3): THREE.Vector3 => v.set(Math.sin(l) * Math.cos(b), -Math.sin(b), Math.cos(l) * Math.cos(b)).applyQuaternion(chest);
    const f = hacia(lado, baja, V());
    // Voltear la cara toma su tiempo, aunque la chapa le pase por encima.
    const C = this.cara;
    const ang = C.f.angleTo(f);
    if (C.hay && !this.corte && ang > dt * 11) {
      const eje = V().crossVectors(C.f, f);
      if (eje.lengthSq() > 1e-8) f.copy(C.f).applyAxisAngle(eje.normalize(), dt * 11);
      // Si el pecho se movio mas que eso, la cabeza va con el.
      const d = f.clone().applyQuaternion(inv);
      const l = clamp(Math.atan2(d.x, d.z), Math.min(-CUELLO.lado[1], lado), Math.max(CUELLO.lado[1], lado));
      const b = clamp(-Math.asin(clamp(d.y, -1, 1)), Math.min(-CUELLO.arriba[1], baja), Math.max(CUELLO.abajo[1], baja));
      hacia(l, b, f);
    }
    C.f.copy(f);
    C.hay = true;
    // La inclinacion es la de la captura, sin que la oreja llegue al hombro.
    const up = V(0, 1, 0).applyQuaternion(cab);
    const x = V().crossVectors(up, f).normalize();
    const look = Q().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, V().crossVectors(f, x), f));
    const e = new THREE.Euler().setFromQuaternion(inv.multiply(look), 'YXZ');
    const ladeo = aprieta(e.z * this.ladea, CUELLO.ladeo);
    return ladeo === e.z ? look : Q().setFromEuler(e.set(e.x, e.y, ladeo)).premultiply(chest);
  }

  private leg(lado: 'L' | 'R', hipP: THREE.Vector3, hipQ: THREE.Quaternion, pelvis: THREE.Quaternion, p: Float64Array, a: number, g: number, k: number, w: number, paso: number): void {
    const L = this.legs![lado];
    const b = this.r.bones;
    const { ankle, q: footRot, yaw } = this.foot(L, p, a, g);
    const H = L.hip.clone().applyQuaternion(hipQ).add(hipP);
    const dir = ankle.clone().sub(H);
    const d = clamp(dir.length(), 0.2, (L.l1 + L.l2) * 0.997);
    dir.normalize();
    // La rodilla va donde iba la del profesional; casi estirada, sobre la punta del pie.
    const toe = V(0, 0, 1).applyQuaternion(yaw);
    const straight = smooth((d / (L.l1 + L.l2) - 0.95) / 0.05);
    const pole = v3(p, k).lerp(toe, straight * 0.7);
    pole.addScaledVector(dir, -pole.dot(dir));
    const claro = pole.length();
    // Una cadera gira hasta donde gira. Con la pierna casi estirada la captura no sabe para
    // donde doblaba la rodilla, y sin este tope el muslo daba la vuelta completa.
    const gira = Q().setFromUnitVectors(V(0, -1, 0).applyQuaternion(pelvis), dir);
    const al = V(0, 0, 1).applyQuaternion(pelvis).applyQuaternion(gira);
    let t = pliega(Math.atan2(V().crossVectors(al, pole).dot(dir), al.dot(pole)), 72 * DEG);
    // Y gira con peso: mientras menos se sabe para donde doblaba, menos se le hace caso.
    if (paso < Infinity) {
      const antes = this.rodilla[lado];
      const tope = paso * smooth(claro / 0.3) * (1 - 0.6 * straight);
      t = antes + clamp(t - antes, -tope, tope);
    }
    this.rodilla[lado] = t;
    pole.copy(al).applyAxisAngle(dir, t);
    const x = (L.l1 * L.l1 - L.l2 * L.l2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, L.l1 * L.l1 - x * x));
    const K = H.clone().addScaledVector(dir, x).addScaledVector(pole, h);
    const hinge = V().crossVectors(pole, dir);
    const upQ = frameQ(K.clone().sub(H), hinge, Q()).multiply(L.upInv);
    const A = H.clone().addScaledVector(dir, d);
    const loQ = frameQ(A.sub(K), hinge, Q()).multiply(L.loInv);
    const footQ = footRot.clone().multiply(this.restQ[L.foot]);
    const set = (name: string, q: THREE.Quaternion, parent: THREE.Quaternion): void => {
      const bone = b[name];
      if (bone) bone.quaternion.slerp(parent.clone().invert().multiply(q), w);
    };
    set(L.up, upQ, hipQ);
    set(L.lo, loQ, upQ);
    set(L.foot, footQ, loQ);
    // Los dedos se quedan en el piso cuando el talon sube.
    const lifted = smooth(p[a + 1] / 0.05);
    const pitch = p[g + 1];
    if (b[L.toe]) set(L.toe, yaw.clone().multiply(Q().setFromAxisAngle(V(1, 0, 0), pitch > 0 ? pitch * 0.75 * lifted : pitch)).multiply(this.restQ[L.toe]), footQ);
  }

  // --------------------------------------------------------------- brazos

  protected world(v: THREE.Vector3): THREE.Vector3 {
    return v.transformDirection(this.r.root.matrixWorld);
  }

  /** Hacia donde se dobla cada codo, en mundo. */
  elbow(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    return this.world(out.copy(v3(this.cur, side === 'L' ? CH.codL : CH.codR)));
  }

  /** Hacia donde mira cada palma, en mundo. */
  palm(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    out.set(0, 0, side === 'L' ? -1 : 1).applyQuaternion(q4(this.cur, side === 'L' ? CH.manL : CH.manR));
    return this.world(out);
  }

  /** Una mano sin nada que agarrar: muneca desde el hombro en largos de brazo, dedos y palma, en mundo. */
  hand(side: 'L' | 'R', rel: number, wrist: THREE.Vector3, fingers: THREE.Vector3, palm: THREE.Vector3): void {
    const q = q4(this.cur, side === 'L' ? CH.manL : CH.manR);
    const v = v3(this.cur, rel);
    const l = v.length();
    wrist.copy(v).transformDirection(this.r.root.matrixWorld).multiplyScalar(l);
    this.world(fingers.set(1, 0, 0).applyQuaternion(q));
    this.world(palm.set(0, 0, side === 'L' ? -1 : 1).applyQuaternion(q));
  }
}

/** Un cuerpo con las dos manos libres: cada una va por donde iba la de la captura. */
export abstract class CuerpoLibre extends Cuerpo {
  protected to = new Float64Array(CANALES_LIBRE);
  protected before = new Float64Array(CANALES_LIBRE);
  protected tronco: Tronco | null = null;
  /** Giro que hizo falta para llevar los hombros a su sitio. */
  protected giroT = Q();
  /** Del que hizo la toma: medio ancho de hombros, brazo derecho e izquierdo. */
  protected medidas: number[] | null = null;

  constructor(r: RigBones) {
    super(r, CANALES_LIBRE);
  }

  /**
   * Toma el cuerpo tal como estan los huesos en este momento, venga de un clip, del
   * bateo o de un envio, con el impulso que traia. Desde aqui manda este.
   */
  copiar(manos: { L: ManoHueso | null; R: ManoHueso | null }, o: Cuerpo | null = null): void {
    if (!this.legs) return;
    this.leerHuesos(manos);
    const p = this.cur;
    this.vel.fill(0);
    if (o) {
      this.heredaImpulso(o, CH.munR + 3);
      this.heredaMirada(o);
    }
    this.before.set(p);
    this.w = this.goal = 1;
  }

  /** Muda la raiz a otro sitio sin que el cuerpo se mueva en el mundo. */
  protected mudar(x: number, z: number): void {
    for (const c of [CH.hip, CH.mid, CH.pieL, CH.pieR]) {
      this.cur[c] -= x;
      this.cur[c + 2] -= z;
    }
    this.before.set(this.cur);
    const root = this.r.root;
    const a = root.rotation.y;
    const k = this.s * root.scale.x;
    root.position.x += (x * Math.cos(a) + z * Math.sin(a)) * k;
    root.position.z += (z * Math.cos(a) - x * Math.sin(a)) * k;
  }

  /** Los hombros van donde iban los de la captura, sin mover la cadera. */
  protected llevar(p: Float64Array, shift: THREE.Vector3): Tronco {
    const target = v3(p, CH.mid).multiplyScalar(this.s).add(shift);
    const extra = Q();
    let t = this.torso(p, shift, extra);
    for (let i = 0; i < 2; i++) {
      const axis = t.mid.clone().sub(t.joint);
      const L2 = axis.lengthSq();
      const e = target.clone().sub(t.mid);
      e.addScaledVector(axis, -e.dot(axis) / L2);
      const turn = V().crossVectors(axis, e).multiplyScalar(0.9 / L2);
      const a = turn.length();
      if (a < 1e-4) break;
      extra.premultiply(Q().setFromAxisAngle(turn.divideScalar(a), Math.min(a, 0.3)));
      t = this.torso(p, shift, extra);
    }
    this.giroT.copy(extra);
    return this.reach(p, shift, extra);
  }

  protected follow(p: Float64Array): Tronco {
    this.tronco = this.llevar(p, V());
    return this.tronco;
  }

  /** Lo que se le corrige a una muneca, desde el hombro y en metros del modelo. */
  protected corrige(_side: 'L' | 'R', _rel: THREE.Vector3): void {}

  /** Donde va cada muneca, en mundo. `hombro` es el del esqueleto, en mundo. */
  muneca(side: 'L' | 'R', hombro: THREE.Vector3, out: THREE.Vector3): void {
    const m = this.r.root.matrixWorld;
    const k = this.r.root.scale.x;
    const p = this.pose;
    const rel = v3(p, side === 'L' ? CH.munL : CH.munR).multiplyScalar(this.arm[0] + this.arm[1]);
    // Con las manos juntas manda la distancia entre ellas, no la de cada hombro.
    if (this.medidas && this.tronco) {
      const w = munecas(p, this.medidas);
      const d = Math.hypot(w.L[0] - w.R[0], w.L[1] - w.R[1], w.L[2] - w.R[2]);
      const c = (1 - smooth((d - 0.2) / 0.22)) * smooth(this.asentado);
      if (c > 0) {
        const q = side === 'L' ? w.L : w.R;
        const j = V(q[0], q[1], q[2]).sub(v3(p, CH.mid)).multiplyScalar(this.s).add(this.tronco.mid).sub(this.tronco.sh[side]);
        rel.lerp(j, c);
      }
    }
    this.corrige(side, rel);
    const l = rel.length();
    out.copy(rel).transformDirection(m).multiplyScalar(l * k).add(hombro);
  }

  /** 1 cuando ya se termino de pasar a la toma de la que son las medidas. */
  protected get asentado(): number {
    return 1;
  }

  mano(side: 'L' | 'R', fingers: THREE.Vector3, palm: THREE.Vector3): void {
    const q = q4(this.pose, side === 'L' ? CH.manL : CH.manR);
    this.world(fingers.set(1, 0, 0).applyQuaternion(q));
    this.world(palm.set(0, 0, side === 'L' ? -1 : 1).applyQuaternion(q));
  }
}
