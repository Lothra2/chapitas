// Lector de movimiento capturado. Las tablas de bateo y de pitcheo comparten las
// mismas columnas para el cuerpo y cada una le suma las suyas al final.

/** Que hay en cada columna. */
export const CH = {
  /** Centro de las dos articulaciones de la cadera. */
  hip: 0,
  /** Giros de pelvis, pecho y cabeza respecto a estar parado mirando a +Z. */
  pel: 3,
  tor: 7,
  cab: 11,
  /** Cuanto se corre cada hombro dentro del pecho (escapula). */
  homL: 15,
  homR: 18,
  /** Punto medio de los hombros. */
  mid: 21,
  /** Hacia donde se dobla cada rodilla. */
  rodL: 24,
  rodR: 27,
  /** Bola del pie, y giro, talon y borde. */
  pieL: 30,
  girL: 33,
  pieR: 36,
  girR: 39,
  /** Hacia donde se dobla cada codo. */
  codL: 42,
  codR: 45,
  /** Marco de cada mano: dedos, indice a menique. */
  manL: 48,
  manR: 52,
  /** Muneca derecha desde el hombro, sobre el largo del brazo. */
  munR: 56,
  // --- solo bateo
  /** Centro de las manos sobre el palo y direccion hacia la punta. */
  pal: 59,
  dir: 62,
  /** 1 = las dos manos en el palo, 0 = la de arriba ya solto. */
  dos: 65,
  // --- solo pitcheo
  /** Muneca izquierda desde el hombro, sobre el largo del brazo. */
  munL: 59,
} as const;

const QUATS = [CH.pel, CH.tor, CH.cab, CH.manL, CH.manR];
const DIRS = [CH.rodL, CH.rodR, CH.codL, CH.codR, CH.dir];

/** Altura de la articulacion de la cadera del cuerpo para el que estan medidos. */
export const CADERA = 0.93;

/** Columnas de un cuerpo con las dos manos libres (pitcheo y gente). */
export const CANALES_LIBRE = 62;

export interface Tabla {
  /** Columnas por fila. */
  n: number;
  t: Float64Array;
  v: Float64Array; // una fila por instante
  m: Float64Array; // pendientes
  t0: number;
  t1: number;
}

function ints(b64: string): Int16Array {
  const s = atob(b64);
  const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Int16Array(u.buffer);
}

/** Abre una tabla: tiempos en diezmilesimas y diferencias por columna. */
export function abrir(raw: { t: string; d: string }, canales: number, escala: number): Tabla {
  const tt = ints(raw.t);
  const d = ints(raw.d);
  const n = tt.length;
  const t = new Float64Array(n);
  for (let i = 0; i < n; i++) t[i] = tt[i] / 10000;
  const v = new Float64Array(n * canales);
  for (let c = 0; c < canales; c++) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
      acc += d[c * n + i];
      v[i * canales + c] = acc / escala;
    }
  }
  return armar(t, v, canales);
}

/** Tabla lista para leer a partir de filas ya en metros y radianes. */
export function armar(t: Float64Array, v: Float64Array, canales: number): Tabla {
  const n = t.length;
  // Pendientes por diferencias, con tiempos desiguales. En las puntas, quieto.
  const m = new Float64Array(n * canales);
  for (let i = 1; i < n - 1; i++) {
    const a = t[i] - t[i - 1];
    const b = t[i + 1] - t[i];
    for (let c = 0; c < canales; c++) {
      const s0 = (v[i * canales + c] - v[(i - 1) * canales + c]) / a;
      const s1 = (v[(i + 1) * canales + c] - v[i * canales + c]) / b;
      m[i * canales + c] = (s0 * b + s1 * a) / (a + b);
    }
  }
  return { n: canales, t, v, m, t0: t[0], t1: t[n - 1] };
}

/** Lee las columnas [from, to) en el instante tau. Pasa por los datos sin quebrarse. */
export function leer(T: Tabla, tau: number, out: Float64Array, from = 0, to = T.n): Float64Array {
  const { t, v, m } = T;
  const N = T.n;
  const n = t.length;
  if (tau <= t[0] || tau >= t[n - 1]) {
    const i = tau <= t[0] ? 0 : n - 1;
    for (let c = from; c < to; c++) out[c] = v[i * N + c];
  } else {
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const k = (lo + hi) >> 1;
      if (t[k] <= tau) lo = k;
      else hi = k;
    }
    const h = t[hi] - t[lo];
    const u = (tau - t[lo]) / h;
    const u2 = u * u;
    const u3 = u2 * u;
    const a0 = 2 * u3 - 3 * u2 + 1;
    const a1 = (u3 - 2 * u2 + u) * h;
    const b0 = 3 * u2 - 2 * u3;
    const b1 = (u3 - u2) * h;
    const p = lo * N;
    const q = hi * N;
    for (let c = from; c < to; c++) out[c] = a0 * v[p + c] + a1 * m[p + c] + b0 * v[q + c] + b1 * m[q + c];
  }
  normalizar(out, from, to);
  return out;
}

/** Deja de largo uno los giros y las direcciones. */
export function normalizar(x: Float64Array, from = 0, to = x.length): void {
  for (const q of QUATS) {
    if (q < from || q >= to) continue;
    const l = Math.sqrt(x[q] * x[q] + x[q + 1] * x[q + 1] + x[q + 2] * x[q + 2] + x[q + 3] * x[q + 3]) || 1;
    for (let i = 0; i < 4; i++) x[q + i] /= l;
  }
  for (const d of DIRS) {
    if (d < from || d >= to) continue;
    const l = Math.sqrt(x[d] * x[d] + x[d + 1] * x[d + 1] + x[d + 2] * x[d + 2]) || 1;
    for (let i = 0; i < 3; i++) x[d + i] /= l;
  }
}

/**
 * Mezcla dos poses completas cuidando que los giros vayan por el lado corto. Entre dos que
 * se siguen moviendo, el lado corto puede cambiar a medio camino, y ahi la mano daria un
 * latigazo: con `lado` (en ceros al arrancar) cada giro termina por donde empezo.
 */
export function mezclar(a: Float64Array, b: Float64Array, u: number, out: Float64Array, lado?: Int8Array): Float64Array {
  const N = out.length;
  for (const q of QUATS) {
    const d = a[q] * b[q] + a[q + 1] * b[q + 1] + a[q + 2] * b[q + 2] + a[q + 3] * b[q + 3];
    if (!lado) flip[q] = d < 0 ? 1 : 0;
    else {
      if (!lado[q] || d * lado[q] < -0.75) lado[q] = d < 0 ? -1 : 1;
      flip[q] = lado[q] < 0 ? 1 : 0;
    }
  }
  for (let c = 0; c < N; c++) if (!isQuat[c]) out[c] = a[c] + (b[c] - a[c]) * u;
  for (const q of QUATS) {
    const s = flip[q] ? -1 : 1;
    for (let i = 0; i < 4; i++) out[q + i] = a[q + i] + (s * b[q + i] - a[q + i]) * u;
  }
  normalizar(out);
  return out;
}

const flip = new Uint8Array(66);
const isQuat = new Uint8Array(66);
for (const q of QUATS) for (let i = 0; i < 4; i++) isQuat[q + i] = 1;

/** Donde quedan las dos munecas en el espacio de la captura. c: medio ancho de hombros, brazo derecho e izquierdo. */
export function munecas(p: Float64Array, c: number[]): { R: [number, number, number]; L: [number, number, number] } {
  const [x, y, z, w] = [p[CH.tor], p[CH.tor + 1], p[CH.tor + 2], p[CH.tor + 3]];
  // Medio vector de hombro a hombro, girado con el pecho.
  const vx = c[0] - (p[CH.homR] - p[CH.homL]) / 2;
  const vy = (p[CH.homL + 1] - p[CH.homR + 1]) / 2;
  const vz = (p[CH.homL + 2] - p[CH.homR + 2]) / 2;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  const h = [vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx];
  const R: [number, number, number] = [0, 0, 0];
  const L: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    R[i] = p[CH.mid + i] - h[i] + p[CH.munR + i] * c[1];
    L[i] = p[CH.mid + i] + h[i] + p[CH.munL + i] * c[2];
  }
  return { R, L };
}
