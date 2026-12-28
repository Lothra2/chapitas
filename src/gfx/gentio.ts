// El gentio: la gente que no juega pero hace la noche. Bailan, echan cuentos,
// toman, se sientan a ver y brincan con lo que pasa en la calle.
//
// Son cuatro cuerpos livianos que se dibujan muchas veces, un solo dibujo por
// cuerpo. Los huesos no los mueve el telefono uno por uno: cada movimiento esta
// guardado en una textura (un renglon por instante) y el vertice lee ahi donde
// le toca. Al telefono le queda decidir quien hace que, y desde cuando.
//
// Los cuerpos salen de tools/chars/06_gentio.py y el movimiento, de personas de
// verdad (mocap.cs.cmu.edu), de tools/gente/gentio.py.

import * as THREE from 'three/webgpu';
import {
  Fn,
  attribute,
  cameraPosition,
  cross,
  dot,
  float,
  int,
  ivec2,
  mix,
  normalWorld,
  normalize,
  positionGeometry,
  normalGeometry,
  positionWorld,
  select,
  smoothstep,
  texture,
  textureLoad,
  transformNormalToView,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  sin,
  cos,
} from 'three/tsl';
import { MARGEN, RELLENO, type StageLight, type ProbeGrid } from './lighting';
import { RITMO } from './noche';
import { cameraMotionOnly } from './motion';
import { Contacto } from './contacto';
import { bota, texturas } from './memoria';
import { loadGLB } from './props';
import { makeBox, type Box } from '../sim/field';

type Node = any;

/** Un sitio donde se para alguien: lo pone el escenario. */
export interface SitioJson {
  /** El piso entre los pies. Si se sienta, el centro del asiento, arriba. */
  p: number[];
  /** Hacia donde mira: un punto [x, z]. */
  mira: number[];
  que: 'baila' | 'charla' | 'mira' | 'sienta' | 'brinda';
  /** Color de la luz que tiene al lado, si late con la musica. */
  neon?: number[];
  /** Alto del piso donde apoya los pies el que se sienta. */
  pies?: number;
  /** Lo que le cabe hacer ahi sin atravesar nada: lo mide tools/gente/cabe.py contra la malla del lugar. */
  hace?: string[];
  /** Cuanto camina al frente el que se para de su asiento. */
  paso?: number;
  /** Cual de los cuatro cuerpos, si importa: en un balcon angosto no cabe cualquiera. */
  cuerpo?: number;
  /** Lo que tiene en la mano. El que esta puesto a brindar siempre tiene algo. */
  trago?: 'vaso' | 'botella' | 'lata';
  /** Con quienes anda, y desde donde se ven: unos juegos vienen unos y otros juegos otros. */
  grupo?: string;
}

interface Clip {
  nombre: string;
  fila: number;
  n: number;
  dura: number;
  vuelta: boolean;
  /** Cuantos golpes de la musica dura una vuelta. */
  golpes: number;
  sienta: boolean;
}

/** Una cosa que alguien esta haciendo y por donde va. */
interface Paso {
  c: Clip;
  t: number;
  /** Corrimiento en el marco de la persona: pararse de la silla es dar un paso al frente. */
  off: [number, number, number];
  /** Cuanto se voltea para hacerlo, como el que brinda y encara al otro. */
  gira?: number;
}

interface Giro {
  c: number;
  s: number;
  x: number;
  y: number;
  z: number;
}

interface Persona {
  p: THREE.Vector3;
  /** Lo que se ve de su cuerpo de verdad para sombras y miradas. */
  rumbo: number;
  tam: number;
  molde: number;
  que: SitioJson['que'];
  /** Lo que hace cuando no pasa nada. */
  base: string[];
  a: Paso;
  b: Paso | null;
  k: number;
  cruce: number;
  /** Segundos para cambiar de cosa o para el proximo trago. */
  falta: number;
  /** Entra un pelo tarde al golpe, y va por otro compas. */
  desfase: number;
  /** Lo que tiene en la mano: nada, un vaso, una botella o una lata. */
  trago: 0 | 1 | 2 | 3;
  /** Como se echa el trago, si le cabe. */
  bebe: string | null;
  /** La chapa que le viene encima: como se la quita, volteado cuanto, y cuando arranca. */
  susto: { que: string; gira: number; t: number } | null;
  /** Vino hoy. */
  esta: boolean;
  grupo: string;
  /** Lo que le cabe hacer donde esta. */
  cabe: (n: string) => boolean;
  /** Reaccion que viene en camino. */
  luego: { que: string; t: number } | null;
  /** Hacia donde tiene la cabeza, y con cuanta calma la mueve. */
  giro: number;
  cabeceo: number;
  calma: number;
  /** Con quien baila, y de que lado del centro queda cuando se sueltan. */
  pareja: Persona | null;
  guia: boolean;
  lado: number;
  /** Cuando se sienta, a que altura le queda el piso, y a cuantos pasos se para. */
  baja: number;
  paso: number;
  yFuera: number;
  /** Las celebraciones que le caben. */
  alegre: { mucho: string[]; poco: string[]; rie: string | null };
}

/** Los que andan juntos: uno echa el cuento, los otros oyen, se rien, brindan y se echan el trago. */
interface Combo {
  de: Persona[];
  /** Quien tiene la palabra. */
  habla: Persona;
  falta: number;
  esta: boolean;
  /** Dos que ya brindaron y les quedo bien. Con esos se puede hacer el brindis largo. */
  saben: [Persona, Persona] | null;
  /** Ya empezaron a cantarlo: falta chocar. */
  cantan: boolean;
}

/** Lo que se oye de ellos. */
export type Bulla = 'brindis' | 'risa' | 'salud' | 'dentro';

const HUESOS = 22;
const PADRE = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20];
const CABEZA = 5;
const MANO = 13;
/** Lo que se guarda por instante para las sombras de los zapatos: dos tobillos, dos puntas y la cadera. */
const PISADA = [16, 17, 20, 21, 0];
const PISO_ASIENTO = 0.4;
const PASO_AL_FRENTE = 0.42;

/** Cuanto sigue la jugada con la cabeza mientras hace cada cosa. */
const MIRA: Record<string, number> = { para: 1, vaso: 0.95, sienta: 1, oye: 0.45, aplaude: 0.9, habla: 0.3, feliz: 0.35, suelto: 0.35, toma: 0.2, salud: 0.5, agacha: 0.5, quitad: 0.8, quitai: 0.8 };

const BASES: Record<SitioJson['que'], string[]> = {
  baila: ['suelto_a', 'suelto_b', 'suelto_c'],
  charla: ['habla_a', 'oye_a'],
  mira: ['para_b', 'para_c', 'para_a'],
  sienta: ['sienta_a', 'sienta_b', 'sienta_c'],
  brinda: ['vaso_a', 'vaso_b', 'para_v'],
};
/** Lo mismo con una cerveza en la mano. */
const CON_TRAGO: Record<SitioJson['que'], string[]> = {
  baila: ['suelto_b'],
  charla: ['habla_v', 'oye_v', 'habla_w'],
  mira: ['para_v', 'vaso_b', 'vaso_a'],
  sienta: ['sienta_v', 'sienta_a'],
  brinda: BASES.brinda,
};
const TRAGOS = { vaso: 1, botella: 2, lata: 3 } as const;
/** En que segundo del gesto se tocan las botellas, y cuanto separa sus centros. */
const CHOQUE = 0.86;
/** Cuando dicen "al centro" en el brindis largo. */
const AL_CENTRO = 1.75;
const PEGADAS = 0.053;
/** Lo mas que da un paso y lo mas que se voltea alguien para alcanzar la botella del otro. */
const ALCANZA = 0.24;
const VOLTEA = 1.15;
/** El paso con que se quitan no es del todo de lado: a cuanto del frente va. */
const AL_LADO = 0.97;

const CAMISAS = [0xe9e6df, 0x17171b, 0xb3231d, 0x1c2a4f, 0x7fb2d6, 0xd9772a, 0xd9b23a, 0xc9567d, 0x5b6236, 0x8e9196, 0x2b8f86, 0x5e1a2a, 0x3c7a45, 0x6d4a8c, 0x9fb8a0, 0x274b8f];
const JEANS = [0x24324e, 0x33486b, 0x1a2338, 0x4d6486, 0x151518, 0x2b3a58];
const PANTALONES = [0x9a8560, 0x6f6245, 0x1c1c20, 0x3f4636, 0x77716a];
const PIELES = [0xd2a184, 0xbf8a68, 0xa9734f, 0x8f5d3f, 0x6f4530, 0x553424];
const CABELLOS = [0x14100e, 0x1d1511, 0x2b1d15, 0x3a261a, 0x241a16];
const ZAPATOS = [0xdedbd4, 0x1b1b1e, 0x5a5f6a, 0x8a2c26, 0x2b3c63];
const VASOS = [0xc02a20, 0xc02a20, 0xe8e4da, 0x2456a0];
/** Vidrio y papel de cada cerveza, y el color de cada lata. Las marcas son las del juego: Guacamaya, Turpial, El Avila. */
const CERVEZAS = [[0x5a2c0e, 0xf2b233], [0x5a2c0e, 0xf2b233], [0x5a2c0e, 0xece6d6], [0x2f6b2c, 0xd8432b]];
const LATAS = [0x1d4f91, 0xf2b233, 0xe9e6df, 0xb3231d];

/** Filas de color: una por cada cosa que lleva puesta, en el orden de las zonas del molde. */
const Z_PIEL = 0;
const Z_PELO_A = 1;
const Z_PELO_B = 2;
const Z_CAMISA = 3;
const Z_PANTALON = 4;
const Z_ZAPATO = 5;
const Z_OJOS = 6;
const Z_VASO = 7;
const F_SH = 8;
const F_NEON = 11;
const F_FRANJA = 12;
const Z_VIDRIO = 13;
const Z_PAPEL = 14;
const Z_LATA = 15;
const Z_ALUMINIO = 16;
const FIJAS = 17;
const VIVAS = 6;

type Q4 = [number, number, number, number];

function qmul(a: ArrayLike<number>, ao: number, b: ArrayLike<number>, bo: number, o: Float64Array, oo: number): void {
  const ax = a[ao], ay = a[ao + 1], az = a[ao + 2], aw = a[ao + 3];
  const bx = b[bo], by = b[bo + 1], bz = b[bo + 2], bw = b[bo + 3];
  o[oo] = aw * bx + ax * bw + ay * bz - az * by;
  o[oo + 1] = aw * by - ax * bz + ay * bw + az * bx;
  o[oo + 2] = aw * bz + ax * by - ay * bx + az * bw;
  o[oo + 3] = aw * bw - ax * bx - ay * by - az * bz;
}

/** v girado por el cuaternion que empieza en q[i]. */
function gira(q: ArrayLike<number>, i: number, x: number, y: number, z: number, o: number[]): void {
  const qx = q[i], qy = q[i + 1], qz = q[i + 2], qw = q[i + 3];
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  o[0] = x + qw * tx + qy * tz - qz * ty;
  o[1] = y + qw * ty + qz * tx - qx * tz;
  o[2] = z + qw * tz + qx * ty - qy * tx;
}

const _a = new THREE.Vector3();
const _b = new THREE.Vector3();
const _q = new THREE.Quaternion();

/** Giro minimo que lleva la direccion de `d` a la de `h`. */
function entre(d: THREE.Vector3, x: number, y: number, z: number): Q4 {
  _q.setFromUnitVectors(_a.copy(d).normalize(), _b.set(x, y, z));
  return [_q.x, _q.y, _q.z, _q.w];
}

interface MoldeJson {
  huesos: number[][];
  manos: number[][][];
  /** El centro de lo que lleva en la mano, parado. */
  vaso: number[];
  alto: number;
}

interface Molde {
  /** Donde queda cada articulacion parado, para revisar que nadie atraviese nada (tools/gente/cabe.py). */
  huesos: number[][];
  geo: THREE.BufferGeometry;
  /** Articulacion de la cabeza parado, para voltearla. */
  cuello: THREE.Vector3;
  /** Donde estan los pies y la cadera en cada instante. */
  pisa: Float32Array;
  /** Y para donde apunta la cadera. */
  frente: Float32Array;
  /** Donde queda la botella en el instante del brindis, vista desde quien brinda. */
  choca: THREE.Vector3;
}

/** Pone un movimiento en un cuerpo: de los giros guardados a donde queda cada hueso. */
function vistete(j: MoldeJson, mov: Int16Array, ancho: number, clips: Clip[], filas: number, asiento: number, out: Uint16Array, columna: number, total: number): { pisa: Float32Array; frente: Float32Array; choca: THREE.Vector3 } {
  const H = j.huesos.map((h) => new THREE.Vector3(h[0], h[1], h[2]));
  const medio = _a.clone().addVectors(H[14], H[18]).multiplyScalar(0.5);
  const cad = medio.y;
  // Del cuerpo con los brazos a media asta a la cruz en que estan medidos los giros.
  const A = new Float64Array(HUESOS * 4);
  for (let i = 0; i < HUESOS; i++) A[i * 4 + 3] = 1;
  const pon = (i: number, q: Q4): void => A.set(q, i * 4);
  const d = new THREE.Vector3();
  for (const [h, p, s] of [[7, 14, 1], [11, 18, -1]] as const) {
    pon(h, entre(d.subVectors(H[h + 1], H[h]), s, 0, 0));
    pon(h + 1, entre(d.subVectors(H[h + 2], H[h + 1]), s, 0, 0));
    // La mano: los dedos hacia afuera y el pulgar al frente.
    const [f, u] = j.manos[s > 0 ? 0 : 1].map((v) => new THREE.Vector3(v[0], v[1], v[2]));
    const de = new THREE.Matrix4().makeBasis(f, u, new THREE.Vector3().crossVectors(f, u));
    const X = new THREE.Vector3(s, 0, 0);
    const Z = new THREE.Vector3(0, 0, 1);
    const a = new THREE.Matrix4().makeBasis(X, Z, new THREE.Vector3().crossVectors(X, Z));
    _q.setFromRotationMatrix(a.multiply(de.transpose()));
    pon(h + 2, [_q.x, _q.y, _q.z, _q.w]);
    pon(p, entre(d.subVectors(H[p + 1], H[p]), 0, -1, 0));
    pon(p + 1, entre(d.subVectors(H[p + 2], H[p + 1]), 0, -1, 0));
    d.subVectors(H[p + 3], H[p + 2]);
    const g = -Math.atan2(d.x, d.z) / 2;
    pon(p + 2, [0, Math.sin(g), 0, Math.cos(g)]);
    pon(p + 3, [0, Math.sin(g), 0, Math.cos(g)]);
  }
  const mitad = THREE.DataUtils.toHalfFloat;
  const pisa = new Float32Array(filas * PISADA.length * 3);
  const frente = new Float32Array(filas);
  const sentado = new Uint8Array(filas);
  for (const c of clips) if (c.sienta) sentado.fill(1, c.fila, c.fila + c.n);
  // Las piernas de quien se sienta se doblan lo que pida el asiento: se resuelven otra vez con el pie puesto en su piso.
  const muslo = [15, 19].map((i) => H[i].distanceTo(H[i - 1]));
  const pierna = [16, 20].map((i) => H[i].distanceTo(H[i - 1]));
  const V = [0, 1, 2, 3, 4].map(() => new THREE.Vector3());
  const dobla = (s: number, alza: number): void => {
    const i = s ? 18 : 14;
    const [h, k, a, k2, eje] = V;
    h.fromArray(P, i * 3);
    k.fromArray(P, i * 3 + 3).sub(h);
    a.fromArray(P, i * 3 + 6).sub(h);
    const k0 = k.clone();
    const t0 = a.clone().sub(k);
    const sube = H[i + 2].y + alza - (h.y + a.y);
    a.y += sube;
    const L1 = muslo[s];
    const L2 = pierna[s];
    const d = Math.min(a.length(), (L1 + L2) * 0.995);
    eje.copy(a).setLength(1);
    const x = (L1 * L1 - L2 * L2 + d * d) / (2 * d);
    // La rodilla se queda del mismo lado que estaba.
    k2.copy(k).addScaledVector(eje, -k.dot(eje)).setLength(Math.sqrt(Math.max(1e-6, L1 * L1 - x * x))).addScaledVector(eje, x);
    const q1 = _q.setFromUnitVectors(k0.normalize(), _a.copy(k2).normalize()).toArray() as Q4;
    const q2 = _q.setFromUnitVectors(t0.normalize(), _a.copy(eje).multiplyScalar(d).sub(k2).normalize()).toArray() as Q4;
    qmul(q1, 0, D.slice(i * 4, i * 4 + 4), 0, D, i * 4);
    qmul(q2, 0, D.slice(i * 4 + 4, i * 4 + 8), 0, D, i * 4 + 4);
    k2.add(h).toArray(P, i * 3 + 3);
    for (const j of [2, 3]) P[(i + j) * 3 + 1] += sube;
  };
  const D = new Float64Array(HUESOS * 4);
  const q = new Float64Array(4);
  const P = new Float64Array(HUESOS * 3);
  const o = [0, 0, 0];
  const ante = new Float64Array(HUESOS * 4);
  const choca = new THREE.Vector3(0, 1.2, 0.5);
  const br = clips.find((c) => c.nombre === 'brinda_c');
  const toque = br ? br.fila + Math.round((CHOQUE / br.dura) * (br.n - 1)) : -1;
  for (let r = 0; r < filas; r++) {
    const m = r * ancho;
    for (let i = 0; i < HUESOS; i++) {
      for (let k = 0; k < 4; k++) q[k] = mov[m + i * 4 + k] / 32767;
      const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
      for (let k = 0; k < 4; k++) q[k] /= l;
      qmul(q, 0, A, i * 4, D, i * 4);
      // El mismo giro se puede escribir con dos signos: siempre el mas cercano al renglon anterior.
      let s = 0;
      for (let k = 0; k < 4; k++) s += D[i * 4 + k] * ante[i * 4 + k];
      if (s < 0) for (let k = 0; k < 4; k++) D[i * 4 + k] = -D[i * 4 + k];
    }
    ante.set(D);
    gira(D, 0, 0, 0, 1, o);
    frente[r] = Math.atan2(o[0], o[2]);
    gira(D, 0, H[0].x - medio.x, H[0].y - medio.y, H[0].z - medio.z, o);
    P.set(o, 0);
    for (let i = 1; i < HUESOS; i++) {
      const p = PADRE[i];
      gira(D, p * 4, H[i].x - H[p].x, H[i].y - H[p].y, H[i].z - H[p].z, o);
      for (let k = 0; k < 3; k++) P[i * 3 + k] = P[p * 3 + k] + o[k];
    }
    const cx = (mov[m + 88] / 16384) * cad;
    const cy = (mov[m + 89] / 16384) * cad;
    const cz = (mov[m + 90] / 16384) * cad;
    const al = (mov[m + 91] / 16384) * cad;
    const ar = (mov[m + 92] / 16384) * cad;
    let y: number;
    if (sentado[r]) {
      // Aqui el piso es el de los pies, para saber cuanto les falta.
      y = cy + 0.113 * cad + asiento;
      for (let i = 0; i < HUESOS; i++) P[i * 3 + 1] += y;
      dobla(0, al);
      dobla(1, ar);
      for (let i = 0; i < HUESOS; i++) P[i * 3 + 1] -= y;
      y -= asiento;
    } else {
      // Manda el pie que esta apoyado.
      const wl = Math.exp(-al / 0.025);
      const wr = Math.exp(-ar / 0.025);
      y = ((H[16].y + al - P[16 * 3 + 1]) * wl + (H[20].y + ar - P[20 * 3 + 1]) * wr) / (wl + wr);
    }
    for (let i = 0; i < HUESOS; i++) {
      P[i * 3] += cx;
      P[i * 3 + 1] += y;
      P[i * 3 + 2] += cz;
      gira(D, i * 4, H[i].x, H[i].y, H[i].z, o);
      const w = (r * total + columna + i * 2) * 4;
      for (let k = 0; k < 4; k++) out[w + k] = mitad(D[i * 4 + k]);
      // El corrimiento va amarrado al giro (la otra mitad de un cuaternion doble). La tarjeta mezcla dos renglones en
      // linea recta: con el corrimiento suelto, en una vuelta rapida la cabeza se salia 24 cm de su sitio a medio camino.
      const [x, y2, z] = [P[i * 3] - o[0], P[i * 3 + 1] - o[1], P[i * 3 + 2] - o[2]];
      const [a, b, c, e] = [D[i * 4], D[i * 4 + 1], D[i * 4 + 2], D[i * 4 + 3]];
      out[w + 4] = mitad(x * e + y2 * c - z * b);
      out[w + 5] = mitad(y2 * e + z * a - x * c);
      out[w + 6] = mitad(z * e + x * b - y2 * a);
      out[w + 7] = mitad(-(x * a + y2 * b + z * c));
    }
    for (let k = 0; k < PISADA.length; k++) for (let e = 0; e < 3; e++) pisa[(r * PISADA.length + k) * 3 + e] = P[PISADA[k] * 3 + e];
    if (r === toque) {
      gira(D, MANO * 4, j.vaso[0] - H[MANO].x, j.vaso[1] - H[MANO].y, j.vaso[2] - H[MANO].z, o);
      choca.set(P[MANO * 3] + o[0], P[MANO * 3 + 1] + o[1], P[MANO * 3 + 2] + o[2]);
    }
  }
  return { pisa, frente, choca };
}

const parecidos = (a: number, b: number): boolean => [16, 8, 0].reduce((d, k) => d + Math.abs(((a >> k) & 255) - ((b >> k) & 255)), 0) < 120;
/** El mismo angulo por el camino corto. */
const corto = (a: number): number => Math.atan2(Math.sin(a), Math.cos(a));
const toca = <T>(a: T[], r: () => number): T => a[Math.min(a.length - 1, Math.floor(r() * a.length))];

export class Gentio {
  readonly group = new THREE.Group();
  readonly gente: Persona[] = [];
  private clips = new Map<string, Clip>();
  private moldes: Molde[] = [];
  private vivo: THREE.DataTexture;
  /** Las que hay que soltar al irse: viajan dentro de los nodos del material y nadie mas las ve. */
  private texturas = new Set<THREE.Texture>();
  private V: Float32Array;
  private contacto: Contacto | null;
  private atlas: THREE.Texture;
  /** Por que golpe va el baile: sigue a la cancion sin brincos. */
  private compas = 0;
  private tempo = 1.6;
  private golpeAntes: number | null = null;
  /** Lo que todos estan viendo, o null. */
  private foco = new THREE.Vector3();
  private hayFoco = false;
  private combos: Combo[] = [];
  private tope: number;
  /** Botellas que van a sonar: cuanto falta y donde. */
  private suenan: { t: number; que: Bulla; p: THREE.Vector3 }[] = [];
  /** Los grupos que vinieron esta vez. */
  readonly vinieron = new Set<string>();
  /** El que oye la calle: brindis, risas, un salud. */
  alSonar: ((que: Bulla, p: THREE.Vector3) => void) | null = null;
  /** Vuelta y corrimiento de las dos poses de quien se este mirando. */
  private giros: Giro[] = [0, 1].map(() => ({ c: 1, s: 0, x: 0, y: 0, z: 0 }));
  private tm = new THREE.Vector3();
  private tp = new THREE.Vector3();

  /** Trae los cuerpos y pone a cada quien en su sitio. Sin sitios no hay gentio. */
  static async crea(base: string, sitios: SitioJson[], tope: number, probes: ProbeGrid, L: StageLight, sombra: boolean): Promise<Gentio | null> {
    if (!sitios.length || tope <= 0) return null;
    const g = await loadGLB(base + 'assets/gente/gentio.glb');
    const ex = g?.parser?.json?.extras as { mov: number; ancho: number; clips: Record<string, Omit<Clip, 'nombre'>> } | undefined;
    if (!g || !ex) return null;
    const mov = (await g.parser.getDependency('accessor', ex.mov)) as THREE.BufferAttribute;
    // Donde la gente viene por grupos se preparan todos, y cada juego escoge quienes vinieron.
    const porGrupos = sitios.some((q) => q.grupo);
    return new Gentio(g.scene, mov.array as Int16Array, ex, porGrupos ? sitios : sitios.slice(0, tope), tope, probes, L, sombra);
  }

  private constructor(
    escena: THREE.Group,
    mov: Int16Array,
    ex: { ancho: number; clips: Record<string, Omit<Clip, 'nombre'>> },
    sitios: SitioJson[],
    tope: number,
    probes: ProbeGrid,
    L: StageLight,
    sombra: boolean,
  ) {
    this.group.name = 'gentio';
    this.tope = tope;
    for (const [nombre, c] of Object.entries(ex.clips)) this.clips.set(nombre, { nombre, ...c });
    const filas = mov.length / ex.ancho;
    const mallas: THREE.Mesh[] = [];
    escena.traverse((o) => (o as THREE.Mesh).isMesh && mallas.push(o as THREE.Mesh));
    for (const m of mallas) texturas(m.material as THREE.Material, (t) => this.texturas.add(t));
    const ancho = mallas.length * HUESOS * 2;
    const datos = new Uint16Array(ancho * filas * 4);
    const lista = [...this.clips.values()];
    // En cada lugar los asientos son del mismo alto, pelos mas pelos menos.
    const altos = sitios.filter((q) => q.que === 'sienta').map((q) => (q.pies === undefined ? PISO_ASIENTO : q.p[1] - q.pies)).sort((a, b) => a - b);
    // En un muro alto los pies quedan colgando.
    const asiento = Math.min(0.46, altos[altos.length >> 1] ?? PISO_ASIENTO);
    mallas.forEach((m, i) => {
      const j = m.userData as MoldeJson;
      const v = vistete(j, mov, ex.ancho, lista, filas, asiento, datos, i * HUESOS * 2, ancho);
      const h = j.huesos[CABEZA];
      this.moldes.push({ huesos: j.huesos, geo: m.geometry, cuello: new THREE.Vector3(h[0], h[1], h[2]), ...v });
    });
    const huesos = new THREE.DataTexture(datos, ancho, filas, THREE.RGBAFormat, THREE.HalfFloatType);
    huesos.minFilter = huesos.magFilter = THREE.LinearFilter;
    huesos.generateMipmaps = false;
    huesos.needsUpdate = true;
    this.atlas = (mallas[0].material as THREE.MeshStandardMaterial).map!;
    this.atlas.anisotropy = 4;

    this.reparte(sitios);
    const n = this.gente.length;
    this.V = new Float32Array(n * VIVAS * 4);
    this.vivo = new THREE.DataTexture(this.V, n, VIVAS, THREE.RGBAFormat, THREE.FloatType);
    const fijo = this.viste(sitios, probes);
    const mat = this.material(huesos, fijo, ancho, filas, L);
    for (const t of [huesos, this.vivo, fijo]) this.texturas.add(t);
    this.moldes.forEach((mo, i) => {
      const quienes = this.gente.flatMap((p, k) => (p.molde === i ? [k] : []));
      if (!quienes.length) {
        mo.geo.dispose();
        return;
      }
      const g = new THREE.InstancedBufferGeometry();
      g.index = mo.geo.index;
      for (const [k, a] of Object.entries(mo.geo.attributes)) g.setAttribute(k, a);
      g.setAttribute('quien', new THREE.InstancedBufferAttribute(new Float32Array(quienes), 1));
      g.instanceCount = quienes.length;
      g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
      mo.geo = g;
      const malla = new THREE.Mesh(g, mat);
      malla.name = 'gentio_' + i;
      malla.frustumCulled = false;
      malla.castShadow = sombra;
      malla.receiveShadow = true;
      this.group.add(malla);
    });
    this.contacto = new Contacto(n * 3);
    this.group.add(this.contacto.mesh);
    this.llegan((Math.random() * 1e9) | 0);
  }

  /**
   * Quienes vinieron hoy. Hay noches prendidas y noches tranquilas, y no siempre vienen los mismos,
   * pero siempre hay alguien a la vista: los grupos que empiezan por `b` se ven bateando y los
   * que empiezan por `l`, lanzando. Con la misma semilla vienen los mismos en los dos telefonos.
   */
  llegan(semilla: number): void {
    let s = (semilla ^ 0x5bd1e995) >>> 0;
    const r = (): number => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < 4; i++) r();
    const vienen = this.vinieron;
    vienen.clear();
    const cuantos = (g: string): number => this.gente.reduce((n, p) => n + (p.grupo === g ? 1 : 0), 0);
    let van = this.gente.filter((p) => !p.grupo).length;
    const nombres = [...new Set(this.gente.map((p) => p.grupo).filter(Boolean))];
    const baraja = (l: string[]): string[] => l.map((g) => [r(), g] as const).sort((a, b) => a[0] - b[0]).map((q) => q[1]);
    const [batea, lanza] = ['b', 'l'].map((v) => baraja(nombres.filter((g) => g[0] === v)));
    const prendida = r();
    const orden = batea.flatMap((g, i) => [g, ...lanza.slice(i, i + 1)]).concat(lanza.slice(batea.length));
    const quiero = Math.min(orden.length, 4 + Math.round(prendida * (orden.length - 4) * 0.62));
    for (const g of orden) {
      if (vienen.size >= quiero) break;
      const n = cuantos(g);
      if (van + n > this.tope) continue;
      vienen.add(g);
      van += n;
    }
    for (const p of this.gente) p.esta = !p.grupo || vienen.has(p.grupo);
    for (const c of this.combos) {
      c.esta = c.de[0].esta;
      c.falta = 1 + Math.random() * 6;
      c.cantan = false;
    }
    this.suenan.length = 0;
    this.moldes.forEach((mo, i) => {
      const a = mo.geo.getAttribute('quien') as THREE.InstancedBufferAttribute | undefined;
      if (!a) return;
      let k = 0;
      this.gente.forEach((p, q) => {
        if (p.molde === i && p.esta) a.array[k++] = q;
      });
      a.needsUpdate = true;
      (mo.geo as THREE.InstancedBufferGeometry).instanceCount = k;
    });
    this.update(0, null);
  }

  // ------------------------------------------------------------- quien es quien

  /** A cada sitio le toca alguien y algo que hacer. Dos que bailan cerca y se ven, son pareja. */
  private reparte(sitios: SitioJson[]): void {
    // Siempre los mismos en cada lugar: la gente no cambia de cara entre una jugada y otra, ni de un telefono a otro.
    let s = 0;
    const r = (): number => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    const pareja = new Map<number, { con: number; guia: boolean }>();
    sitios.forEach((a, i) => {
      if (a.que !== 'baila' || pareja.has(i)) return;
      let mejor = -1;
      let dm = 1.9;
      sitios.forEach((b, k) => {
        if (k === i || b.que !== 'baila' || pareja.has(k)) return;
        const d = Math.hypot(a.p[0] - b.p[0], a.p[2] - b.p[2]);
        if (d < dm && d > 0.4) {
          dm = d;
          mejor = k;
        }
      });
      if (mejor >= 0) {
        pareja.set(i, { con: mejor, guia: true });
        pareja.set(mejor, { con: i, guia: false });
      }
    });
    let parejas = 0;
    let solos = 0;
    let turno = 0;
    const cuenta: Record<string, number> = {};
    sitios.forEach((q, i) => {
      s = (Math.round(q.p[0] * 1000) * 73856093) ^ (Math.round(q.p[2] * 1000) * 19349663) ^ (i * 83492791);
      r();
      const p = new THREE.Vector3(q.p[0], q.p[1], q.p[2]);
      let rumbo = Math.atan2(q.mira[0] - q.p[0], q.mira[1] - q.p[2]);
      const c = pareja.get(i);
      const toma = c ? 0 : q.trago ? TRAGOS[q.trago] : q.que === 'brinda' ? TRAGOS.vaso : 0;
      let base: string[];
      let molde: number;
      let desfase = 0;
      if (c) {
        // La pareja comparte centro y marco: el movimiento de los dos se grabo junto.
        const o = sitios[c.con];
        p.set((q.p[0] + o.p[0]) / 2, (q.p[1] + o.p[1]) / 2, (q.p[2] + o.p[2]) / 2);
        const g = c.guia ? q : o;
        const h = c.guia ? o : q;
        rumbo = Math.atan2(-(h.p[2] - g.p[2]), h.p[0] - g.p[0]);
        const k = c.guia ? parejas : [...pareja.entries()].filter(([a, b]) => b.guia && a < c.con).length;
        const par = k % 2 === 0 ? ['baila_a', 'baila_b'] : ['baila_c', 'baila_d'];
        base = [par[c.guia ? 0 : 1]];
        molde = c.guia ? k % 2 : 2 + ((k + 1) % 2);
        desfase = k * 3;
        if (c.guia) parejas++;
      } else {
        const lista = (toma ? CON_TRAGO : BASES)[q.que] ?? BASES.mira;
        const k = (cuenta[q.que] = (cuenta[q.que] ?? -1) + 1);
        const e = (q.que === 'baila' ? solos++ : k) % lista.length;
        base = [...lista.slice(e), ...lista.slice(0, e)];
        molde = q.cuerpo ?? [0, 3, 1, 2][turno % 4];
        turno++;
        desfase = q.que === 'baila' ? Math.floor(r() * 4) * 2 : 0;
      }
      // De lo suyo, nada mas lo que cabe donde esta parado.
      const cabe = (n: string): boolean => !q.hace || q.hace.includes(n);
      if (!c) {
        const caben = base.filter(cabe);
        if (caben.length) base = caben;
        // El que baila solo o esta en un cuento sigue en eso. Los demas cambian de postura, pero tienen su preferida.
        base = q.que === 'baila' || q.que === 'charla' ? base.slice(0, 1) : [base[0], ...base];
      }
      const sienta = q.que === 'sienta';
      const trago = (toma || (base[0] === 'suelto_b' ? TRAGOS.vaso : 0)) as Persona['trago'];
      // La lata se toma por el borde, como el vaso. La botella se empina mas.
      const bebe = [trago === TRAGOS.botella ? (sienta ? 'toma_s' : 'toma_b') : trago && !sienta ? 'toma_a' : ''].filter((n) => n && cabe(n))[0] ?? null;
      // Con la cerveza en la mano no se aplaude ni se brinca: se alza.
      const alegre = trago
        ? {
            mucho: (sienta ? ['salud_s'] : ['salud_a', 'salud_b']).filter(cabe),
            poco: [sienta ? 'salud_s' : 'salud_a', ...(bebe ? [bebe] : [])].filter(cabe),
            rie: [sienta ? 'salud_s' : 'risa_v'].filter(cabe)[0] ?? null,
          }
        : {
            mucho: ['feliz_a', 'feliz_b', 'feliz_b', 'salta_a'].filter(cabe),
            poco: ['feliz_a', sienta ? 'aplaude_s' : 'aplaude_a', sienta ? 'aplaude_s' : 'aplaude_a'].filter(cabe),
            rie: [sienta ? 'aplaude_s' : 'risa_a'].filter(cabe)[0] ?? null,
          };
      const c0 = this.clips.get(base[0])!;
      const tam = 0.955 + r() * 0.09;
      const baja = q.que === 'sienta' ? (q.pies !== undefined ? q.p[1] - q.pies : PISO_ASIENTO) : 0;
      this.gente.push({
        p, rumbo, tam: c ? 1 : tam, molde, que: q.que, base,
        a: { c: c0, t: r() * c0.dura, off: [0, 0, 0] }, b: null, k: 0, cruce: 0.5,
        falta: 2 + r() * 14, desfase: desfase - 0.02 - (c ? 0 : r() * 0.05), trago, bebe, susto: null, esta: true, grupo: q.grupo ?? '', cabe, luego: null,
        pareja: null, guia: !!c?.guia, lado: 0,
        giro: 0, cabeceo: 0, calma: 2.2 + r() * 3, baja, paso: q.paso ?? PASO_AL_FRENTE, yFuera: p.y - baja, alegre,
      });
    });
    for (const [a, b] of pareja) this.gente[a].pareja = this.gente[b.con];
    const charlan = new Map<string, Persona[]>();
    for (const p of this.gente) if (p.grupo && !p.pareja && p.que === 'charla') charlan.set(p.grupo, [...(charlan.get(p.grupo) ?? []), p]);
    for (const de of charlan.values()) {
      if (de.length < 2) continue;
      this.combos.push({ de, habla: de[0], falta: 3, esta: true, saben: null, cantan: false });
      de.forEach((p, i) => this.palabra(p, i === 0));
      for (const p of de) p.a = { ...p.a, c: this.clips.get(p.base[0])! };
    }
  }

  /** Le toca hablar o le toca oir. */
  private palabra(p: Persona, habla: boolean): void {
    // Cada cuento se echa distinto.
    const cuento = !p.trago ? ['habla_a'] : Math.random() < 0.5 ? ['habla_v', 'habla_w'] : ['habla_w', 'habla_v'];
    const oye = [p.trago ? 'oye_v' : 'oye_a'];
    const n = (habla ? [...cuento, ...oye] : [...oye, ...cuento]).find((q) => p.cabe(q));
    if (n) p.base = [n];
  }

  /** Donde quedaria la botella de alguien si brinda ahi mismo, volteado `g` sobre su cadera. */
  private botella(p: Persona, g: number): THREE.Vector3 {
    const mo = this.moldes[p.molde];
    const c = mo.choca;
    const cl = this.clips.get('brinda_c')!;
    const f = cl.fila + (CHOQUE / cl.dura) * (cl.n - 1);
    const hx = this.lee(mo, f, 4, 0);
    const hz = this.lee(mo, f, 4, 2);
    const cg = Math.cos(g);
    const sg = Math.sin(g);
    const x = hx + (c.x - hx) * cg + (c.z - hz) * sg;
    const z = hz + (c.z - hz) * cg - (c.x - hx) * sg;
    const cs = Math.cos(p.rumbo);
    const sn = Math.sin(p.rumbo);
    return new THREE.Vector3(p.p.x + (x * cs + z * sn) * p.tam, p.p.y + c.y * p.tam, p.p.z + (z * cs - x * sn) * p.tam);
  }

  /** Dos chocan las botellas: cada uno pone la mitad de lo que falta para que se toquen. Dice si se dio. */
  private brindan(a: Persona, b: Persona): boolean {
    if (!a.trago || !b.trago || !a.cabe('brinda_c') || !b.cabe('brinda_c')) return false;
    const al = Math.atan2(b.p.x - a.p.x, b.p.z - a.p.z);
    const ga = corto(al - a.rumbo);
    const gb = corto(al + Math.PI - b.rumbo);
    if (Math.max(Math.abs(ga), Math.abs(gb)) > VOLTEA) return false;
    const A = this.botella(a, ga);
    const B = this.botella(b, gb);
    // Quedan pegadas de lado a lado en la linea que va de uno al otro.
    const u = [Math.sin(al), Math.cos(al)];
    const mx = (B.x - A.x - u[0] * PEGADAS) / 2;
    const mz = (B.z - A.z - u[1] * PEGADAS) / 2;
    if (Math.hypot(mx, mz) > ALCANZA || Math.abs(A.y - B.y) > 0.14) return false;
    for (const [p, g, s] of [[a, ga, 1], [b, gb, -1]] as const) {
      this.pide(p, 'brinda_c', 0.42);
      if (!p.b) return false;
      const cs = Math.cos(p.rumbo);
      const sn = Math.sin(p.rumbo);
      p.b.gira = g;
      p.b.off = [((mx * cs - mz * sn) * s) / p.tam, 0, ((mx * sn + mz * cs) * s) / p.tam];
    }
    this.suenan.push({ t: CHOQUE, que: 'brindis', p: A.lerp(B, 0.5) });
    return true;
  }

  /** Si alguno de los que vinieron esta a esos metros. */
  cerca(p: { x: number; z: number }, r: number): boolean {
    return this.gente.some((q) => q.esta && Math.hypot(q.p.x - p.x, q.p.z - p.z) < r);
  }

  /** Alguien que este tomando, para oirle la lata o la botella. */
  conTrago(): { que: 'vaso' | 'botella' | 'lata'; p: THREE.Vector3 } | null {
    const q = this.gente.filter((p) => p.esta && p.trago);
    if (!q.length) return null;
    const p = toca(q, Math.random);
    return { que: p.trago === TRAGOS.botella ? 'botella' : p.trago === TRAGOS.lata ? 'lata' : 'vaso', p: p.p.clone().setY(p.p.y + 1.1) };
  }

  /** Lo que sigue en un grupo: se rien del cuento, brindan, o habla otro. */
  private sigueElCuento(g: Combo): void {
    if (g.de.some((p) => p.b || p.luego || !p.base.includes(p.a.c.nombre))) {
      g.falta = 0.4;
      // Paso algo en la calle y se les olvido el brindis.
      g.cantan = false;
      return;
    }
    if (g.cantan) {
      g.cantan = false;
      this.brindan(g.saben![0], g.saben![1]);
      g.falta = 9 + Math.random() * 8;
      return;
    }
    const r = Math.random();
    const oyen = g.de.filter((p) => p !== g.habla);
    if (r < 0.3) {
      // Al que echo el cuento le toca de ultimo.
      const rien = oyen.filter((p) => p.alegre.rie);
      rien.forEach((p) => (p.luego = { que: p.alegre.rie!, t: Math.random() * 0.4 }));
      if (rien.length) this.suenan.push({ t: 0.35, que: 'risa', p: rien[0].p.clone().setY(rien[0].p.y + 1.5) });
      g.falta = 5 + Math.random() * 4;
      return;
    }
    if (r < 0.6 && g.saben && Math.random() < 0.35) {
      // El largo: arriba, abajo, al centro cuando chocan, y pa' dentro cuando toman.
      const p = g.saben[0].p.clone().lerp(g.saben[1].p, 0.5);
      this.suenan.push({ t: 0, que: 'dentro', p: p.setY(p.y + 1.5) });
      g.cantan = true;
      g.falta = AL_CENTRO - CHOQUE;
      return;
    }
    const otro = toca(oyen, Math.random);
    if (r < 0.6 && this.brindan(g.habla, otro)) {
      g.saben = [g.habla, otro];
      this.suenan.push({ t: CHOQUE - 0.3, que: 'salud', p: g.habla.p.clone().setY(g.habla.p.y + 1.5) });
      g.falta = 8 + Math.random() * 8;
    } else {
      for (const [p, habla] of [[g.habla, false], [otro, true]] as const) {
        const antes = p.base[0];
        this.palabra(p, habla);
        if (p.base[0] !== antes) this.pide(p, p.base[0], 0.9);
      }
      g.habla = otro;
      g.falta = 6 + Math.random() * 9;
    }
  }

  /** La ropa, la piel, el pelo y la luz que le llega a cada quien. */
  private viste(sitios: SitioJson[], probes: ProbeGrid): THREE.DataTexture {
    const n = this.gente.length;
    const F = new Float32Array(n * FIJAS * 4);
    let s = 90210 + n;
    const r = (): number => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    let s2 = 4711;
    const r2 = (): number => ((s2 = (s2 * 1664525 + 1013904223) >>> 0) / 4294967296);
    const c = new THREE.Color();
    // Los moldes vienen en gris 0.62: el color va sobre eso.
    const gris = c.setRGB(0.62, 0.62, 0.62, THREE.SRGBColorSpace).r;
    const pon = (k: number, f: number, hex: number, ver: number, vara = 0): void => {
      c.setHex(hex);
      if (vara) c.offsetHSL((r() - 0.5) * 0.02, (r() - 0.5) * vara, (r() - 0.5) * vara);
      F.set([c.r / gris, c.g / gris, c.b / gris, ver], (f * n + k) * 4);
    };
    const sh = new Float32Array(27);
    let camisa = Math.floor(r() * CAMISAS.length);
    this.gente.forEach((p, i) => {
      const mujer = p.molde >= 2;
      const piel = toca(PIELES, r);
      pon(i, Z_PIEL, piel, 1, 0.04);
      const cabello = toca(CABELLOS, r);
      const b = r() < 0.5;
      // En el primer molde el segundo pelo es una gorra.
      const gorra = p.molde === 0;
      pon(i, Z_PELO_A, cabello, b ? 0 : 1);
      pon(i, Z_PELO_B, gorra ? toca(CAMISAS, r) : cabello, b ? 1 : 0);
      // Una franela del color de la piel, de lejos, es alguien sin franela.
      do camisa = (camisa + 3 + Math.floor(r() * 4)) % CAMISAS.length;
      while (parecidos(CAMISAS[camisa], piel));
      pon(i, Z_CAMISA, CAMISAS[camisa], 1, 0.05);
      const jean = p.molde === 0 || p.molde === 2 || r() < 0.55;
      pon(i, Z_PANTALON, toca(jean ? JEANS : PANTALONES, r), 1, 0.05);
      pon(i, Z_ZAPATO, toca(ZAPATOS, r), 1);
      F.set([1, 1, 1, 1], (Z_OJOS * n + i) * 4);
      pon(i, Z_VASO, toca(VASOS, r), p.trago === TRAGOS.vaso ? 1 : 0);
      const [vidrio, papel] = toca(CERVEZAS, r2);
      pon(i, Z_VIDRIO, vidrio, p.trago === TRAGOS.botella ? 1 : 0);
      pon(i, Z_PAPEL, papel, p.trago === TRAGOS.botella ? 1 : 0);
      pon(i, Z_LATA, toca(LATAS, r2), p.trago === TRAGOS.lata ? 1 : 0);
      pon(i, Z_ALUMINIO, 0xc9ccd0, p.trago === TRAGOS.lata ? 1 : 0);
      // Una franja en el pecho para que no todas las franelas sean lisas.
      const franja = !mujer && r() < 0.4 ? 1 + Math.floor(r() * 2) : 0;
      c.setHex(toca([0xe9e6df, 0x17171b, 0xd9b23a, 0x8a2c26, 0x7fb2d6], r));
      F.set([c.r / gris, c.g / gris, c.b / gris, franja], (F_FRANJA * n + i) * 4);
      // La luz del sitio: una sola medida por persona, a la altura del pecho.
      probes.sample(p.p.x, p.p.y + (p.baja ? 0.55 : 1.15), p.p.z, sh);
      for (let k = 0; k < 3; k++) {
        const g = 1.023328;
        F.set([sh[9 + k] * g, sh[3 + k] * g, sh[6 + k] * g, sh[k] * 0.886227], ((F_SH + k) * n + i) * 4);
      }
      const q = sitios[i];
      const ne = q.neon ?? [0, 0, 0];
      F.set([ne[0], ne[1], ne[2], Math.atan2(q.mira[0] - q.p[0], q.mira[1] - q.p[2])], (F_NEON * n + i) * 4);
    });
    const t = new THREE.DataTexture(F, n, FIJAS, THREE.RGBAFormat, THREE.FloatType);
    t.needsUpdate = true;
    return t;
  }

  // ------------------------------------------------------------------- dibujo

  private material(huesos: THREE.DataTexture, fijo: THREE.DataTexture, ancho: number, filas: number, L: StageLight): THREE.Material {
    const quien: Node = int(attribute('quien', 'float') as Node);
    const vivo = (f: number): Node => textureLoad(this.vivo, ivec2(quien, int(f)));
    const de = (f: Node): Node => textureLoad(fijo, ivec2(quien, f));
    const vN: Node = varying(vec3(0), 'gN');
    const vC: Node = varying(vec3(0), 'gC');
    const vE: Node = varying(vec3(0), 'gE');
    const vF: Node = varying(vec4(0), 'gF');

    const m: any = new THREE.MeshLambertNodeMaterial();
    m.name = 'gentio';
    m.positionNode = Fn(() => {
      const zona: Node = (attribute('_zona', 'uvec4') as Node).toVar();
      const J: Node = attribute('skinIndex', 'uvec4');
      const W: Node = attribute('skinWeight', 'vec4');
      const lugar: Node = vivo(0).toVar();
      const paso: Node = vivo(1).toVar();
      const offA: Node = vivo(2).toVar();
      const offB: Node = vivo(3).toVar();
      const cab: Node = vivo(4).toVar();
      const vuelta: Node = vivo(5).toVar();
      const columna: Node = offA.w.mul(HUESOS * 2);
      const p0: Node = positionGeometry.toVar();
      const n0: Node = normalGeometry.toVar();

      const por = (a: Node, b: Node): Node => vec4((cross(a.xyz as any, b.xyz as any) as Node).add(b.xyz.mul(a.w)).add(a.xyz.mul(b.w)), a.w.mul(b.w).sub(dot(a.xyz as any, b.xyz as any)));
      const rota = (q: Node, v: Node): Node => v.add(cross(q.xyz as any, (cross(q.xyz as any, v as any) as Node).add(v.mul(q.w)) as any).mul(2));
      // La cabeza se voltea antes de que el cuerpo la lleve, alrededor de su articulacion.
      const cg: Node = cos(cab.x.mul(0.5)).toVar();
      const sg: Node = sin(cab.x.mul(0.5)).toVar();
      const cc: Node = cos(cab.y.mul(0.5)).toVar();
      const sc: Node = sin(cab.y.mul(0.5)).toVar();
      const qCab: Node = vec4(cg.mul(sc), sg.mul(cc), sg.mul(sc).negate(), cg.mul(cc)).toVar();
      const eje: Node = vec3(0, cab.z, cab.w).toVar();
      const dCab: Node = por(vec4(eje.sub(rota(qCab, eje)), 0), qCab).toVar();

      // Se mezclan los movimientos de los huesos y no los puntos que cada uno propone:
      // mezclando puntos, un codo muy doblado se aplasta como una manguera.
      const pose = (fila: Node): { p: Node; n: Node } => {
        const y: Node = fila.add(0.5).div(filas).toVar();
        const giro: Node = vec4(0).toVar();
        const corre: Node = vec4(0).toVar();
        let guia: Node | null = null;
        for (const e of ['x', 'y', 'z'] as const) {
          const h: Node = J[e];
          const w: Node = W[e];
          const x: Node = columna.add(float(h).mul(2)).add(0.5).toVar();
          const q0: Node = (texture(huesos, vec2(x.div(ancho), y)) as Node).level(0).toVar();
          const d0: Node = (texture(huesos, vec2(x.add(1).div(ancho), y)) as Node).level(0).toVar();
          const es: Node = h.equal(CABEZA);
          const q: Node = select(es, por(q0, qCab), q0).toVar();
          const d: Node = select(es, por(q0, dCab).add(por(d0, qCab)), d0).toVar();
          const k: Node = guia ? select((dot(guia as any, q as any) as Node).lessThan(0), w.negate(), w).toVar() : w;
          giro.addAssign(q.mul(k));
          corre.addAssign(d.mul(k));
          guia ??= q;
        }
        const u: Node = float(1).div(giro.length()).toVar();
        const q: Node = giro.mul(u).toVar();
        const d: Node = corre.mul(u).toVar();
        const t: Node = d.xyz.mul(q.w).sub(q.xyz.mul(d.w)).add(cross(q.xyz as any, d.xyz as any));
        return { p: rota(q, p0).add(t), n: rota(q, n0) };
      };
      const a = pose(paso.x);
      const b = pose(paso.y);
      const enY = (v: Node, co: Node, se: Node): Node => vec3(v.x.mul(co).add(v.z.mul(se)), v.y, v.z.mul(co).sub(v.x.mul(se)));
      const P: Node = mix(enY(a.p, vuelta.x, vuelta.y).add(offA.xyz), enY(b.p, vuelta.z, vuelta.w).add(offB.xyz), paso.z).mul(paso.w).toVar();
      const N: Node = mix(enY(a.n, vuelta.x, vuelta.y), enY(b.n, vuelta.z, vuelta.w), paso.z).toVar();
      const cy: Node = cos(lugar.w).toVar();
      const sy: Node = sin(lugar.w).toVar();
      const pos: Node = enY(P, cy, sy).add(lugar.xyz).toVar();
      const nor: Node = normalize(enY(N, cy, sy) as any).toVar() as any;

      // Lo que lleva puesto en esta parte del cuerpo. Lo que no lleva, no se dibuja.
      const z: Node = int(zona.x).toVar();
      const color: Node = de(z).toVar();
      const pintado: Node = float(zona.w).div(255);
      const pelo: Node = de(select(de(int(Z_PELO_A)).w.greaterThan(0.5), int(Z_PELO_A), int(Z_PELO_B)));
      const esPiel: Node = z.equal(Z_PIEL);
      // El vidrio y el aluminio agarran la luz en el canto.
      const canto: Node = float(1).sub((dot(nor as any, normalize((cameraPosition as Node).sub(pos) as any) as any) as Node).clamp(0, 1)).pow(2.5);
      const pulido: Node = select(z.equal(Z_VIDRIO), float(0.62), select(z.equal(Z_ALUMINIO), float(0.35), float(0)));
      vC.assign(select(esPiel, mix(color.xyz, pelo.xyz, pintado.mul(0.92)), color.xyz.add(canto.mul(pulido))));
      const fr: Node = de(int(F_FRANJA));
      vF.assign(vec4(fr.xyz, select(z.equal(Z_CAMISA), fr.w.mul(float(zona.z).div(255)), float(0))));

      // La luz: la del sitio, la corneta de al lado que late con la cancion y un pelo de rebote hacia la camara.
      const oclu: Node = float(zona.y).div(255).toVar();
      const R: Node = de(int(F_SH));
      const G: Node = de(int(F_SH + 1));
      const B: Node = de(int(F_SH + 2));
      const E: Node = vec3((dot(R.xyz as any, nor as any) as Node).add(R.w), (dot(G.xyz as any, nor as any) as Node).add(G.w), (dot(B.xyz as any, nor as any) as Node).add(B.w)).max(0).toVar();
      const haciaCam: Node = (dot(nor as any, normalize((cameraPosition as Node).sub(pos) as any) as any) as Node).clamp(0, 1);
      E.addAssign(vec3(R.w, G.w, B.w).mul(haciaCam.mul(haciaCam).mul(0.75).add(0.25)).mul(RELLENO).mul(0.55));
      const ne: Node = de(int(F_NEON)).toVar();
      const dir: Node = vec3(sin(ne.w).mul(0.96), 0.12, cos(ne.w).mul(0.96));
      E.addAssign(ne.xyz.mul((dot(nor as any, dir as any) as Node).mul(0.62).add(0.38).max(0)).mul((RITMO as Node).x.mul(0.6).add(0.62)));
      vE.assign(E.mul(oclu.mul(0.8).add(0.2)));
      vN.assign(nor);
      return select(color.w.greaterThan(0.5), pos, vec3(0, -50, 0));
    })();

    const tx: Node = texture(this.atlas, uv());
    const alto: Node = vF.w;
    // Una franja ancha en el pecho, o varias delgadas.
    const ancha: Node = smoothstep(0.6, 0.615, alto).mul(smoothstep(0.735, 0.72, alto));
    const h: Node = alto.sub(1).mul(9);
    const finas: Node = smoothstep(0.42, 0.5, h.fract().sub(0.5).abs()).mul(smoothstep(0.28, 0.3, alto.sub(1))).mul(smoothstep(0.88, 0.86, alto.sub(1)));
    const tinte: Node = mix(vC, vF.xyz, select(alto.greaterThan(1), finas, ancha).mul(select(alto.greaterThan(0.01), float(1), float(0))));
    m.colorNode = vec4(tx.rgb.mul(tinte), tx.a);
    m.alphaTest = 0.4;
    m.normalNode = transformNormalToView(vN);
    m.lightMapNode = vE;
    m.receivedShadowPositionNode = (positionWorld as any).sub((normalWorld as any).mul(MARGEN.normal)).sub((L.sol as any).mul(MARGEN.fondo));
    m.side = THREE.DoubleSide;
    m.shadowSide = THREE.FrontSide;
    cameraMotionOnly(m);
    return m;
  }

  // ----------------------------------------------------------------- que hacen

  private paso(n: string, p: Persona): Paso {
    const c = this.clips.get(n)!;
    // El que se para de su silla sigue parado en el mismo piso donde tenia los pies, y la pareja que se suelta queda lado a lado.
    const off: [number, number, number] = p.que === 'sienta' && !c.sienta ? [0, -p.baja / p.tam, p.paso] : [c.golpes ? 0 : p.lado, 0, 0];
    return { c, t: c.vuelta ? Math.random() * c.dura : 0, off };
  }

  private pide(p: Persona, n: string, cruce: number): void {
    if (!this.clips.has(n)) return;
    p.b = this.paso(n, p);
    p.k = 0;
    p.cruce = cruce;
  }

  /** Lo que paso en la calle: de 0 a 1 es motivo de bulla, y negativo es para echarse a reir. */
  reacciona(fuerza: number): void {
    if (fuerza < 0) this.seRien();
    else if (fuerza > 0) this.celebra(fuerza);
  }

  /** Cada quien lo celebra cuando le cae la locha. */
  private celebra(fuerza: number): void {
    for (const p of this.gente) {
      if (!p.esta) continue;
      // El que ya esta brincando termina ese brinco y despues sigue la fiesta.
      const va = p.b ?? p.a;
      const falta = /^(feliz|salta|salud|brinda)/.test(va.c.nombre) ? Math.max(0, va.c.dura - 0.5 - va.t) : 0;
      // La pareja se suelta junta, y solo por algo grande. Le toca a uno de los dos decidirlo.
      if (p.pareja) {
        const caben = p.alegre.mucho.filter((n) => n !== 'salta_a' && p.pareja!.alegre.mucho.includes(n));
        if (p.guia && !falta && caben.length && Math.random() < fuerza * 1.1 - 0.6) {
          const t = Math.random() * 0.4;
          // Cada quien se queda del lado donde lo agarro la vuelta.
          p.lado = this.antes(p, p.pareja) ? -0.46 : 0.46;
          p.pareja.lado = -p.lado;
          for (const q of [p, p.pareja]) q.luego = { que: toca(caben, Math.random), t };
        }
        continue;
      }
      if (Math.random() > 0.2 + fuerza * 0.8) continue;
      const lista = fuerza > 0.55 && p.alegre.mucho.length ? p.alegre.mucho : p.alegre.poco;
      if (!lista.length) continue;
      const que = toca(lista, Math.random);
      p.luego = { que, t: falta || Math.random() * (0.75 - fuerza * 0.35) };
    }
    // Y despues de alzarlas, a chocarlas.
    if (fuerza > 0.55) for (const g of this.combos) if (g.esta) g.falta = Math.min(g.falta, 1.2);
  }

  private seRien(): void {
    for (const p of this.gente) if (p.esta && p.alegre.rie && !p.base[0].startsWith('baila') && Math.random() < 0.3) p.luego = { que: p.alegre.rie, t: Math.random() * 0.7 };
  }

  /** Que se quede viendo la gente: la chapa, el que batea, o nada en particular. */
  mira(p: THREE.Vector3 | null): void {
    this.hayFoco = !!p;
    if (p) this.foco.copy(p);
  }

  /** Lo que ocupa cada uno de los que vinieron, para que un jugador que corre no les pase por dentro. */
  cajas(): Box[] {
    return this.gente.filter((p) => p.esta && !p.pareja).map((p) => makeBox([p.p.x, p.p.y + 0.8, p.p.z], [0.44, 1.7, 0.32], p.rumbo, 'prop', 'gente'));
  }

  /**
   * Por donde va a pasar la chapa que acaban de batear. Al que la tiene encima se agacha si le viene alta
   * y da un paso al lado si le viene baja, justo a tiempo. La que rueda le pasa entre los pies.
   */
  viene(camino: readonly { t: number; p: { x: number; y: number; z: number } }[]): void {
    for (const p of this.gente) {
      p.susto = null;
      if (!p.esta || p.pareja || p.baja) continue;
      for (let i = 1; i < camino.length; i++) {
        const a = camino[i - 1];
        const b = camino[i];
        const dx = b.p.x - a.p.x;
        const dz = b.p.z - a.p.z;
        const l2 = dx * dx + dz * dz;
        if (l2 < 1e-5) continue;
        const u = Math.max(0, Math.min(1, ((p.p.x - a.p.x) * dx + (p.p.z - a.p.z) * dz) / l2));
        const y = a.p.y + (b.p.y - a.p.y) * u - p.p.y;
        const lx = p.p.x - a.p.x - dx * u;
        const lz = p.p.z - a.p.z - dz * u;
        if (y < 0.14 || y > 1.82 || lx * lx + lz * lz > 0.1) continue;
        const t = a.t + (b.t - a.t) * u;
        const s = p.trago ? '_v' : '_a';
        // Hacia el lado que menos camina, y con el paso que menos lo voltea.
        const l = Math.sqrt(l2);
        const de = (lx * dz - lz * dx) / l;
        const va = Math.atan2(dz * (de < 0 ? -1 : 1), -dx * (de < 0 ? -1 : 1)) - p.rumbo;
        const pasos = (['quitad', 'quitai'] as const)
          .map((n) => ({ que: n + s, gira: corto(va - (n === 'quitad' ? -AL_LADO : AL_LADO)) }))
          .filter((q) => p.cabe(q.que))
          .sort((x, z) => Math.abs(x.gira) - Math.abs(z.gira));
        const agacha = p.cabe('agacha' + s) ? { que: 'agacha' + s, gira: 0 } : null;
        const como = y > 0.75 ? (agacha ?? pasos[0]) : (pasos[0] ?? agacha);
        // Agacharse toma medio segundo largo. Un paso a destiempo mete la pierna donde iba a pasar: o hay tiempo, o brinca de ultimo.
        const reflejo = 0.17 + Math.random() * 0.06;
        const antes = y > 0.75 ? 0.58 : t - 0.66 > reflejo ? 0.66 : 0.14;
        if (como) p.susto = { que: como.que, gira: Math.max(-1.1, Math.min(1.1, como.gira)), t: Math.max(reflejo, t - antes) };
        break;
      }
    }
  }

  /** Ya la agarraron: el que se iba a quitar se queda tranquilo. */
  yaLaTienen(): void {
    for (const p of this.gente) p.susto = null;
  }

  private llevaElGolpe(dt: number, golpe: number | null): void {
    if (golpe !== null && dt > 0) {
      if (this.golpeAntes !== null) {
        const v = (golpe - this.golpeAntes) / dt;
        if (v > 0.8 && v < 3.4) this.tempo += (v - this.tempo) * Math.min(1, dt * 2.5);
      }
      this.compas += this.tempo * dt;
      const e = golpe - this.compas;
      this.compas += (e - Math.round(e)) * Math.min(1, dt * 1.6);
    } else this.compas += this.tempo * dt;
    this.golpeAntes = golpe;
  }

  /** `dt` ya viene en el tiempo de la escena: en camara lenta la gente tambien va lenta. */
  update(dt: number, golpe: number | null): void {
    this.llevaElGolpe(dt, golpe);
    const n = this.gente.length;
    const V = this.V;
    const C = this.contacto;
    C?.empieza();
    for (const g of this.combos) if (g.esta && (g.falta -= dt) <= 0) this.sigueElCuento(g);
    for (let i = this.suenan.length - 1; i >= 0; i--) {
      const q = this.suenan[i];
      if ((q.t -= dt) > 0) continue;
      this.suenan.splice(i, 1);
      this.alSonar?.(q.que, q.p);
    }
    for (let i = 0; i < n; i++) {
      const p = this.gente[i];
      if (!p.esta) continue;
      p.a.t += dt;
      if (p.b) {
        p.b.t += dt;
        p.k += dt / p.cruce;
        if (p.k >= 1) {
          p.a = p.b;
          p.b = null;
          p.k = 0;
        }
      }
      if (p.susto && (p.susto.t -= dt) <= 0) {
        // Primero el pellejo: suelta lo que estaba haciendo.
        if (p.b && p.k > 0.5) [p.a, p.b] = [p.b, null];
        this.pide(p, p.susto.que, 0.16);
        if (p.b) p.b.gira = p.susto.gira;
        p.susto = p.luego = null;
      }
      if (p.luego && (p.luego.t -= dt) <= 0) {
        // Si iba a medio camino de otra cosa, primero llega: se apura, pero no brinca.
        if (p.b) p.cruce = Math.min(p.cruce, 0.28);
        else {
          this.pide(p, p.luego.que, p.que === 'sienta' && !p.luego.que.endsWith('_s') ? 0.55 : 0.3);
          p.luego = null;
        }
      }
      const c = p.a.c;
      if (!p.b) {
        const base = p.base.includes(c.nombre);
        // Lo que se hace una vez se acaba, y aplaudir cansa. Los dos de una pareja vuelven a bailar en el mismo instante.
        const listo = p.pareja ? p.a.t > 2.85 || (p.a.t > 2 && this.antes(p, p.pareja) === p.lado < 0) : p.a.t > (c.vuelta ? 3.2 : c.dura - 0.45);
        // Lo que se brinda se toma.
        if (c.nombre === 'brinda_c' && listo && p.bebe) this.pide(p, p.bebe, 0.5);
        else if (!base && listo) this.pide(p, p.base[0], p.que === 'sienta' && !c.sienta ? 0.75 : p.pareja ? 0.6 : 0.45);
        else if (base && (p.falta -= dt) <= 0) {
          p.falta = 7 + Math.random() * 16;
          if (p.bebe && !c.golpes && !c.nombre.startsWith('habla')) this.pide(p, p.bebe, 0.45);
          else if (p.base.length > 1) this.pide(p, toca(p.base, Math.random), 0.9);
        }
      }
      // La mirada: sigue la jugada hasta donde da el cuello, y al que esta en lo suyo le importa menos.
      const quiere = MIRA[(p.b && p.k > 0.5 ? p.b.c : c).nombre.split('_')[0]] ?? 0;
      let gy = 0;
      let gx = 0;
      if (this.hayFoco && quiere > 0) {
        const dx = this.foco.x - p.p.x;
        const dz = this.foco.z - p.p.z;
        const mo = this.moldes[p.molde];
        const ahora = p.b && p.k > 0.5 ? p.b : p.a;
        const d = corto(Math.atan2(dx, dz) - p.rumbo - this.frente(mo, this.fila(ahora, p)) - (ahora.gira ?? 0));
        if (Math.abs(d) < 2.1) {
          gy = Math.max(-1.05, Math.min(1.05, d)) * quiere;
          gx = Math.max(-0.55, Math.min(0.3, -Math.atan2(this.foco.y - (p.p.y + (p.baja ? 0.75 : 1.55)), Math.hypot(dx, dz)))) * quiere;
        }
      }
      const kk = Math.min(1, dt * p.calma);
      p.giro += (gy - p.giro) * kk;
      p.cabeceo += (gx - p.cabeceo) * kk;

      const fa = this.fila(p.a, p);
      const fb = p.b ? this.fila(p.b, p) : fa;
      const x = p.b ? p.k * p.k * (3 - 2 * p.k) : 0;
      const mo = this.moldes[p.molde];
      this.voltea(p, mo, fa, fb, x);
      V.set([p.p.x, p.p.y, p.p.z, p.rumbo], i * 4);
      const G = this.giros;
      V.set([fa, fb, x, p.tam], (n + i) * 4);
      V.set([G[0].x, G[0].y, G[0].z, p.molde], (2 * n + i) * 4);
      V.set([G[1].x, G[1].y, G[1].z, 0], (3 * n + i) * 4);
      V.set([p.giro, p.cabeceo, mo.cuello.y, mo.cuello.z], (4 * n + i) * 4);
      V.set([G[0].c, G[0].s, G[1].c, G[1].s], (5 * n + i) * 4);
      if (C) this.pisa(p, mo, fa, fb, x);
    }
    C?.termina();
    this.vivo.needsUpdate = true;
  }

  /** En que renglon va. Lo que se baila va con la musica y lo demas con su propio reloj. */
  private fila(s: Paso, p: Persona): number {
    const c = s.c;
    let u: number;
    if (c.golpes) {
      const v = (this.compas + p.desfase) / c.golpes;
      u = v - Math.floor(v);
    } else if (c.vuelta) u = (s.t % c.dura) / c.dura;
    else u = Math.min(1, s.t / c.dura);
    return c.fila + u * (c.n - 1);
  }

  /** En este punto del baile, `p` esta a la izquierda de su pareja. */
  private antes(p: Persona, q: Persona): boolean {
    const x = (o: Persona): number => this.lee(this.moldes[o.molde], this.fila({ c: this.clips.get(o.base[0])!, t: 0, off: [0, 0, 0] }, o), 4, 0);
    return x(p) < x(q);
  }

  /** Lo guardado de una pose entre dos renglones. */
  private lee(mo: Molde, f: number, j: number, e: number): number {
    const r = Math.floor(f);
    const w = PISADA.length * 3;
    const a = mo.pisa[r * w + j * 3 + e];
    return f > r ? a + (mo.pisa[(r + 1) * w + j * 3 + e] - a) * (f - r) : a;
  }

  private frente(mo: Molde, f: number): number {
    const r = Math.floor(f);
    const a = mo.frente[r];
    return f > r ? a + corto(mo.frente[r + 1] - a) * (f - r) : a;
  }

  /**
   * Pasar de un gesto a otro que mira para otro lado: la persona se voltea completa alrededor
   * de su cadera mientras cambia. Mezclar los dos cuerpos cruzados la dejaria hecha una lamina.
   */
  private voltea(p: Persona, mo: Molde, fa: number, fb: number, x: number): void {
    const pasos = [p.a, p.b ?? p.a];
    const d = p.b ? corto(this.frente(mo, fb) + (p.b.gira ?? 0) - this.frente(mo, fa) - (p.a.gira ?? 0)) : 0;
    for (let i = 0; i < 2; i++) {
      const g = this.giros[i];
      const w = (i ? -d * (1 - x) : d * x) + (pasos[i].gira ?? 0);
      const f = i ? fb : fa;
      g.c = Math.cos(w);
      g.s = Math.sin(w);
      const cx = this.lee(mo, f, 4, 0);
      const cz = this.lee(mo, f, 4, 2);
      const off = pasos[i].off;
      g.x = off[0] + cx - (cx * g.c + cz * g.s);
      g.y = off[1];
      g.z = off[2] + cz - (cz * g.c - cx * g.s);
    }
  }

  /** La sombra pegada a los zapatos, donde de verdad estan en este instante. */
  private pisa(p: Persona, mo: Molde, fa: number, fb: number, k: number): void {
    const cs = Math.cos(p.rumbo);
    const sn = Math.sin(p.rumbo);
    const [A, B] = this.giros;
    const pt = (j: number, o: THREE.Vector3): THREE.Vector3 => {
      const de = (f: number, g: Giro): number[] => {
        const x = this.lee(mo, f, j, 0);
        const z = this.lee(mo, f, j, 2);
        return [x * g.c + z * g.s + g.x, this.lee(mo, f, j, 1) + g.y, z * g.c - x * g.s + g.z];
      };
      const a = de(fa, A);
      const v = (k > 0 ? de(fb, B).map((y, e) => a[e] + (y - a[e]) * k) : a).map((y) => y * p.tam);
      return o.set(p.p.x + v[0] * cs + v[2] * sn, p.p.y + v[1], p.p.z + v[2] * cs - v[0] * sn);
    };
    const C = this.contacto!;
    C.zapato(pt(0, this.tm), pt(1, this.tp), p.yFuera);
    C.zapato(pt(2, this.tm), pt(3, this.tp), p.yFuera);
    C.cuerpo(pt(4, this.tm), p.yFuera);
  }

  dispose(): void {
    bota(this.group);
    for (const t of this.texturas) t.dispose();
  }
}
