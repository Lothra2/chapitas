// La gente: la banca, los que fildean y las reacciones de todos.
//
// El movimiento es de personas de verdad (Carnegie Mellon, ver data/gente.ts). Aqui
// se encadena: de una toma se pasa a otra con el impulso que se traia y dando pasos,
// al correr la zancada la marca el piso, el cuerpo se inclina con lo que acelera, y
// para agarrar la chapa la cadera, el tronco y el brazo salen todos a buscarla.
//
// Espacio del modelo: +Z al frente, +Y arriba, +X su izquierda.

import * as THREE from 'three/webgpu';
import { CH, CANALES_LIBRE, Tabla, abrir, leer, mezclar } from '../sim/captura';
import { arco, Cuerpo, CuerpoLibre, Q, RigBones, Tronco, UP, V, clamp, giroEntre, put3, put4, q4, smooth, v3 } from './cuerpo';
import { Paredes } from './paredes';
import type { Box } from '../sim/field';

interface Toma {
  T: Tabla;
  c: number[];
  /** Metros por segundo a los que iba, si va corriendo. */
  v: number;
  /** El sitio que pide: hasta donde llegan los pies desde donde estaba parado. */
  sitio: number;
}

const TOMAS = new Map<string, Toma>();

/** Trae las tablas. Van aparte del programa porque pesan. */
export async function cargaGente(): Promise<void> {
  if (TOMAS.size) return;
  const { GENTE_CRUDO } = await import('../data/gente');
  for (const [n, r] of Object.entries(GENTE_CRUDO)) {
    const T = abrir(r, CANALES_LIBRE, 4096);
    // Aqui los tiempos vienen en milesimas.
    for (let i = 0; i < T.t.length; i++) T.t[i] *= 10;
    for (let i = 0; i < T.m.length; i++) T.m[i] /= 10;
    T.t0 *= 10;
    T.t1 *= 10;
    if (n.startsWith('sienta')) centrar(T);
    if (CIERRA[n]) cerrar(T, CIERRA[n]);
    let sitio = 0;
    for (let i = 0; i < T.t.length; i++) for (const c of [CH.pieL, CH.pieR]) sitio = Math.max(sitio, Math.hypot(T.v[i * CANALES_LIBRE + c], T.v[i * CANALES_LIBRE + c + 2]) + 0.12);
    TOMAS.set(n, { T, c: r.c, v: r.v ?? 0, sitio });
  }
}

/** Junta los pies sin mover la cadera. */
function cerrar(T: Tabla, k: number): void {
  const K = CANALES_LIBRE;
  for (let i = 0; i < T.t.length; i++) {
    const c = (T.v[i * K + CH.pieL] + T.v[i * K + CH.pieR]) / 2;
    for (const p of [CH.pieL, CH.pieR]) T.v[i * K + p] = c + (T.v[i * K + p] - c) * k;
    for (const p of [CH.rodL, CH.rodR]) T.v[i * K + p] *= k;
  }
}

/** Metros que queda la cadera detras de los pies al sentarse. */
export const ASIENTO = 0.4;

/** Cada quien se sento en su silla: aqui todos caen en el mismo asiento. */
function centrar(T: Tabla): void {
  const n = T.t.length;
  const K = CANALES_LIBRE;
  let x = 0;
  let z = 0;
  for (let i = 0; i < n; i++) {
    x += T.v[i * K + CH.hip] / n;
    z += T.v[i * K + CH.hip + 2] / n;
  }
  for (let i = 0; i < n; i++) {
    for (const c of [CH.hip, CH.mid, CH.pieL, CH.pieR]) {
      T.v[i * K + c] -= x;
      T.v[i * K + c + 2] -= z + ASIENTO;
    }
  }
}

/** Lo que se le puede pedir a una persona y con que tomas lo hace. */
const GESTOS: Record<string, string[]> = {
  idle_stand: ['para_a', 'para_b', 'para_c'],
  sit_idle: ['sienta_a', 'sienta_b', 'sienta_c'],
  drink: ['toma_a'],
  fielder_ready: ['listo_a', 'listo_b'],
  cheer: ['feliz_a', 'feliz_b', 'feliz_c', 'salta_a'],
  clap: ['para_b'],
  laugh: ['risa_a', 'risa_b', 'burla_a'],
  taunt: ['burla_a', 'risa_a', 'baila_a'],
  lament: ['triste_a', 'hombros_a', 'reclama_b'],
  complain: ['reclama_a', 'reclama_b'],
  dance: ['baila_a'],
  macarena: ['baila_b'],
  react_ponche_bat: ['reclama_a', 'triste_a', 'reclama_b'],
  react_hit_bat: ['feliz_a', 'feliz_c'],
  react_jonron: ['feliz_b', 'baila_a', 'feliz_a'],
  mira_batazo: ['para_a', 'para_b'],
};

/** Las que se encadenan solas, sin que nadie las pida. */
const RONDA = new Set(['idle_stand', 'sit_idle', 'drink', 'fielder_ready', 'mira_batazo']);

/** Cuanto mira a donde pasa la jugada mientras hace cada cosa. */
const ATENCION: Record<string, number> = { para: 0.6, sienta: 0.7, toma: 0.25, listo: 0.95, reclama: 0.75, burla: 0.8, hombros: 0.8 };

/** Cuanto se deja llevar por la musica mientras hace cada cosa. */
const LLEVA: Record<string, number> = { para: 1, sienta: 1, toma: 0.5, listo: 0.45, feliz: 0.5 };

/** Tomas donde las manos descansan en el cuerpo: ahi se arriman hasta tocarlo. */
const ARRIMA = new Set(['para', 'sienta', 'feliz', 'risa', 'triste']);

/** Lo bueno de cada toma. Fuera de ahi se dobla con las manos en la entrepierna o se ladea demasiado, y de cerca se ve raro. */
const TRAMO: Record<string, [number, number]> = { feliz_c: [0, 1.5], risa_b: [0.24, 2.8], triste_a: [0, 2.6] };

/** Los que ladean la cabeza mas de lo que se ve natural de cerca. */
const LADEO: Record<string, number> = { triste: 0.4, baila: 0.75 };

/** Tramos en que la rabia o la alegria cierra los punos. Suelta, la mano quedaba como saludando. */
const PUNOS: Record<string, [number, number]> = { feliz_c: [0.16, 2.0], salta_a: [0.3, 2.1] };

/** Los que se pararon con las piernas demasiado abiertas para la calle. */
const CIERRA: Record<string, number> = { hombros_a: 0.5, triste_a: 0.66 };

export function tieneGesto(n: string): boolean {
  return TOMAS.size > 0 && n in GESTOS;
}

export interface Alcance {
  /** Punto en mundo. */
  p: THREE.Vector3;
  /** De donde viene la chapa, en mundo: la palma la recibe. */
  viene: THREE.Vector3;
  lado: 'L' | 'R';
  /** Con las dos manos, y cuanto va ya la segunda. */
  dos: boolean;
  junta: number;
  w: number;
  meta: number;
  ritmo: number;
}

/** La misma pose mirando para otro lado: gira sobre el centro de la toma. */
function girar(p: Float64Array, ang: number): void {
  const q = Q().setFromAxisAngle(UP, ang);
  for (const c of [CH.hip, CH.mid, CH.pieL, CH.pieR, CH.rodL, CH.rodR, CH.codL, CH.codR, CH.munL, CH.munR]) put3(p, c, v3(p, c).applyQuaternion(q));
  for (const c of [CH.pel, CH.tor, CH.cab, CH.manL, CH.manR]) put4(p, c, q.clone().multiply(q4(p, c)));
  p[CH.girL] += ang;
  p[CH.girR] += ang;
}

export class GenteRig extends CuerpoLibre {
  modo: 'toma' | 'corre' = 'toma';
  nombre = '';
  private toma: Toma | null = null;
  private t = 0;
  private vel1 = 1;
  private ronda: string | null = null;
  private luego: (() => void) | null = null;
  /** Donde esta sentado, si esta sentado. */
  sentado = false;
  // --- pasar de una toma a otra
  private k = 1;
  private kDur = 1;
  private pasos = true;
  private primero: 'L' | 'R' = 'L';
  /** Donde hace la toma respecto a la raiz: el que quedo un paso mas alla no tiene que devolverse. */
  private lugar = V();
  /** Y hacia donde: 0 es de frente a donde mira la raiz. */
  private rumbo = 0;
  /** No le quita los ojos a la chapa. */
  private viendo = false;
  // --- la raiz, que la mueve otro
  private rx = 0;
  private rz = 0;
  private ra = 0;
  // --- correr
  private fase = 0;
  private rapidez = 0;
  private vx = 0;
  private vz = 0;
  /** Inclinacion por acelerar o frenar: cuanto, hacia +X y hacia +Z. */
  private inclina = V();
  private carrera: 'corre_a' | 'corre_b' = Math.random() < 0.5 ? 'corre_a' : 'corre_b';
  private paradoCorre = new Float64Array(CANALES_LIBRE);
  // --- buscar la chapa
  readonly alcance: Alcance = { p: V(), viene: V(0, 0, 1), lado: 'R', dos: false, junta: 0, w: 0, meta: 0, ritmo: 8 };
  private local = V();
  /** Donde estaba el punto, visto desde el cuerpo, al dejar de buscarlo. */
  private quedo = V();
  /** Cuanto se habia estirado el cuerpo en el cuadro anterior: corrimiento y giro del tronco. */
  private estirado = { s: V(), q: Q() };
  /** La mano la lleva quien juega: en camara lenta el cuerpo tiene que ir con el dedo. */
  private guiada = false;
  private paso = 0;
  private brinco = { t: -1, h: 0, sube: 0 };
  /** Aplaudiendo: cuanto le falta, a que ritmo y que tan metido esta. */
  private palmas = { t: 0, hz: 4, x: 0, w: 0 };
  private arrima = 0;
  /** Agachado y con las manos por delante, esperando la chapa. */
  private guardia = 0;
  private vista = new Float64Array(CANALES_LIBRE);
  /** Largo de la muneca al medio de la palma. */
  palma = 0.095;
  /** La musica que se oye en la calle: por que golpe va y cuanto invita, de 0 a 1. */
  readonly ritmo = { golpe: 0, invita: 0 };
  /** Cuanto la esta llevando ahora mismo. */
  private lleva = 0;
  /** Cada quien la lleva a su manera: con cuantas ganas, que tan tarde y si marca con el pie. */
  private readonly son = { ganas: 0.5 + Math.random() * 0.5, tarde: 0.02 + Math.random() * 0.1, pie: Math.random() < 0.45 ? (Math.random() < 0.5 ? CH.pieL : CH.pieR) : 0, lado: Math.random() < 0.5 ? 1 : -1 };
  /** Al correr, cada vez que un pie cae: con que fuerza, de 0 a 1. */
  pisada: ((fuerza: number) => void) | null = null;
  private aire = [false, false];
  /** Alto del piso en un punto del mundo, para subir el pie a la acera. */
  piso: ((x: number, z: number) => number) | null = null;
  /** Lo que hay en el lugar a la altura del cuerpo, y lo que de eso tiene al lado. */
  muros: readonly Box[] | null = null;
  private readonly paredes = new Paredes();
  /** Lo que el tronco se corre para no meterse en una pared, en mundo. */
  private esquiva = V();
  /** Lo que el codo no pudo quitarse girando: eso se quita con el cuerpo. */
  private sobra = V();
  /** Cada brazo: donde le quedo el hombro y la muneca, y lo que tiene de libre hacia la pared. */
  private roce = { L: { s: V(), w: V() }, R: { s: V(), w: V() } };
  /** Boca de la botella en el marco de la mano derecha (dedos, menique, palma), si tiene una. */
  boca: THREE.Vector3 | null = null;
  /** Donde quedaron los labios en este cuadro, en el espacio del modelo. */
  readonly labios = V(0, 1.55, 0.1);

  /** Hay que crearlo con el esqueleto en reposo y la raiz en el origen. */
  constructor(r: RigBones) {
    super(r);
    if (!this.legs) return;
    // Mientras no lleguen las tablas, parado derecho.
    const p = this.cur;
    p[CH.hip + 1] = 0.92;
    p[CH.mid + 1] = 1.42;
    for (const q of [CH.pel, CH.tor, CH.cab, CH.manL, CH.manR]) p[q + 3] = 1;
    p[CH.rodL + 2] = p[CH.rodR + 2] = 1;
    p[CH.codL + 2] = p[CH.codR + 2] = -1;
    p[CH.pieL] = 0.11;
    p[CH.pieR] = -0.11;
    p[CH.munL + 1] = p[CH.munR + 1] = -0.95;
  }

  // ------------------------------------------------------------- pedidos

  /**
   * Hace algo. Lo que es de esperar se repite variando; lo demas se hace una vez y
   * despues vuelve a lo que estaba (o a lo que diga `luego`).
   */
  pide(gesto: string, o: { cruce?: number; luego?: () => void; toma?: string; desde?: number; vel?: number; aqui?: boolean; rumbo?: number; fuerza?: boolean } = {}): boolean {
    const lista = GESTOS[gesto];
    if (!lista || !TOMAS.size) return false;
    if (gesto === 'clap') this.aplaude(1.8 + Math.random() * 1.4);
    else this.palmas.t = 0;
    // Al lado de una pared, lo que quepa.
    const caben = lista.filter((n) => (TOMAS.get(n)?.sitio ?? 0) < this.paredes.sitio);
    const libre = (caben.length ? caben : lista).filter((n) => n !== this.nombre);
    const n = o.toma ?? libre[Math.floor(Math.random() * libre.length)] ?? lista[0];
    const desde = o.desde ?? TRAMO[n]?.[0] ?? 0;
    this.viendo = gesto === 'mira_batazo';
    if (RONDA.has(gesto)) {
      if (!o.fuerza && this.ronda === gesto && this.modo === 'toma' && GESTOS[gesto].includes(this.nombre)) return true;
      this.ronda = gesto;
      this.sentado = gesto === 'sit_idle';
      this.luego = null;
    } else this.luego = o.luego ?? null;
    this.poner(n, o.cruce ?? 0.5, desde, o.vel ?? 1, o.aqui, o.rumbo);
    return true;
  }

  /** Tiene los punos cerrados en este momento de la toma. */
  get puno(): boolean {
    const p = this.modo === 'toma' && this.k > 0.55 ? PUNOS[this.nombre] : undefined;
    return !!p && this.t > p[0] && this.t < p[1];
  }

  /** De golpe, sin transicion: para cortes de camara. */
  planta(gesto: string, luego: (() => void) | null = null, toma?: string, desde?: number, vel?: number): void {
    const lista = GESTOS[gesto];
    if (!lista || !TOMAS.size) return;
    this.ronda = RONDA.has(gesto) ? gesto : null;
    this.sentado = gesto === 'sit_idle';
    this.luego = luego;
    const n = toma ?? lista[Math.floor(Math.random() * lista.length)];
    this.modo = 'toma';
    this.nombre = n;
    this.toma = TOMAS.get(n)!;
    this.medidas = this.toma.c;
    this.vel1 = vel ?? 0.92 + Math.random() * 0.16;
    this.lugar.set(0, 0, 0);
    this.rumbo = 0;
    this.viendo = false;
    // Lo que se repite entra por cualquier parte; un gesto se ve desde el principio.
    this.t = desde ?? (TRAMO[n]?.[0] ?? 0) + Math.random() * this.toma.T.t1 * (RONDA.has(gesto) ? 0.8 : 0.12);
    leer(this.toma.T, this.t, this.cur);
    this.vel.fill(0);
    this.corte = true;
    this.corrido.set(0, 0, 0);
    this.mark();
    this.k = 1;
    this.w = this.goal = 1;
    this.alcance.w = this.alcance.meta = 0;
    this.brinco.t = -1;
    this.inclina.set(0, 0, 0);
    this.guardia = n.startsWith('listo') ? 1 : 0;
    this.arrima = ARRIMA.has(n.split('_')[0]) ? 1 : 0;
    this.palmas.t = this.palmas.w = 0;
    this.anota();
    this.mira();
    this.aten = this.atencion;
    this.ladea = LADEO[n.split('_')[0]] ?? 1;
  }

  /** Aplaude parado como este, sin dejar lo que hacia con el resto del cuerpo. */
  aplaude(s: number): void {
    this.palmas.t = s;
    this.palmas.hz = 3.5 + Math.random() * 1.2;
  }

  /** Una toma en un instante, para revisarla. */
  posar(toma: string, t: number): void {
    this.planta('idle_stand');
    this.nombre = toma;
    this.toma = TOMAS.get(toma)!;
    this.medidas = this.toma.c;
    this.vel1 = 1;
    this.t = t;
    leer(this.toma.T, t, this.cur);
    this.guardia = toma.startsWith('listo') ? 1 : 0;
    this.arrima = ARRIMA.has(toma.split('_')[0]) ? 1 : 0;
    this.ladea = LADEO[toma.split('_')[0]] ?? 1;
    this.mira();
  }

  /** Suelta el cuerpo de una vez: lo toma el bateo o el pitcheo. */
  idle(): void {
    this.w = this.goal = 0;
    this.ronda = null;
    this.luego = null;
    this.sentado = false;
    this.alcance.w = this.alcance.meta = 0;
    this.palmas.t = this.palmas.w = 0;
    this.brinco.t = -1;
    this.nombre = '';
  }

  /** Desde ahora manda la carrera: la raiz la mueve otro y los pies la siguen. */
  corre(cruce = 0.2): void {
    if (this.modo === 'corre' || !TOMAS.size) return;
    const T = TOMAS.get(this.carrera)!;
    this.modo = 'corre';
    this.ronda = null;
    this.luego = null;
    this.sentado = false;
    this.toma = T;
    this.nombre = this.carrera;
    leer(TOMAS.get('listo_a')!.T, 0.4, this.paradoCorre);
    // Arranca con el pie que le quede atras.
    this.fase = this.cur[CH.pieL + 2] < this.cur[CH.pieR + 2] ? 0.55 : 0.05;
    this.go(cruce, false);
    this.mira();
  }

  get corriendo(): boolean {
    return this.modo === 'corre' && this.goal > 0;
  }

  /** Si ya esta en eso (de lo que se repite solo: esperar, estar listo, sentarse). */
  haciendo(gesto: string): boolean {
    return this.goal > 0 && this.modo === 'toma' && this.ronda === gesto;
  }

  /** Cuanto esta volteado el cuerpo respecto a la raiz, en radianes. */
  get volteado(): number {
    return this.goal > 0 && this.modo === 'toma' ? this.rumbo : 0;
  }

  /** Terminado lo que estaba haciendo (o repitiendo lo de esperar). */
  get libre(): boolean {
    return this.modo === 'toma' && !!this.ronda && !!GESTOS[this.ronda]?.includes(this.nombre);
  }

  /**
   * Sale a buscar un punto con la mano. `falta` es cuanto queda para que llegue la chapa.
   * Con `lado` la mano la lleva quien juega: va con esa, sin esperar, y salta si hace falta.
   */
  busca(p: { x: number; y: number; z: number }, viene: { x: number; y: number; z: number }, falta: number, lado?: 'L' | 'R', deLado?: number): void {
    const A = this.alcance;
    A.p.set(p.x, p.y, p.z);
    A.viene.set(viene.x, viene.y, viene.z);
    if (A.viene.lengthSq() < 0.01) A.viene.set(0, -1, 0);
    A.viene.normalize();
    this.guiada = !!lado;
    if (lado) {
      this.aLocal(A.p, this.local);
      if (A.meta === 0) {
        if (A.w < 0.05) A.lado = lado;
        A.junta = 0;
        A.meta = 1;
      }
      A.ritmo = 7;
      A.dos = Math.abs(this.local.x) < (A.dos ? 0.44 : 0.34);
      // De lado se llega menos arriba que de frente.
      const alto = (1.95 - 0.3 * Math.max(0, Math.abs(this.local.x) - 0.2)) * (this.s || 1);
      const h = clamp(this.local.y - alto + 0.05, 0.08, 0.42);
      const v = Math.sqrt((2 * h) / 9.81);
      if (this.local.y > alto && this.brinco.t < 0 && falta > 0.02 && falta < v + 0.16) this.brinco = { t: 0, h, sube: Math.max(falta, v + 0.05) };
      return;
    }
    if (A.meta === 0) {
      this.aLocal(A.p, this.local);
      const x = deLado ?? this.local.x;
      A.lado = x > 0.16 ? 'L' : 'R';
      A.dos = Math.abs(x) < 0.42 && this.local.y > 0.5;
      A.junta = A.dos ? 1 : 0;
      A.meta = 1;
      A.ritmo = Math.min(14, 1.45 / Math.max(0.05, falta));
      // Mas alta de lo que da el brazo: hay que saltar, y que lo mas alto sea justo cuando llega.
      const alto = 2.02 * (this.s || 1);
      if (this.local.y > alto && falta > 0.12) {
        const h = clamp(this.local.y - alto + 0.05, 0.08, 0.42);
        this.brinco = { t: 0, h, sube: Math.min(falta, 0.2 + Math.sqrt((2 * h) / 9.81)) };
      }
    }
  }

  /** Ya la tiene, o se fue: el brazo vuelve a lo que diga el cuerpo. */
  suelta(ritmo = 5): void {
    if (this.alcance.meta) this.aLocal(this.alcance.p, this.quedo);
    this.alcance.meta = 0;
    this.alcance.ritmo = ritmo;
  }

  /** Recibe el cuerpo de otro oficio, tal como estan los huesos y con su impulso. */
  empieza(manos: Parameters<CuerpoLibre['copiar']>[0], de: Cuerpo | null): void {
    this.copiar(manos, de);
    this.modo = 'toma';
    this.nombre = '';
    this.toma = null;
    this.medidas = null;
    this.ronda = null;
    this.luego = null;
    this.sentado = false;
    this.k = 1;
    this.lugar.set(0, 0, 0);
    this.rumbo = 0;
    this.viendo = false;
    this.inclina.set(0, 0, 0);
    this.vx = this.vz = 0;
    this.alcance.w = this.alcance.meta = 0;
    this.brinco.t = -1;
    // Nada de lo que hacia la ultima vez que uso este cuerpo: ni la guardia del que fildea ni el baile.
    this.guardia = this.arrima = this.lleva = 0;
    this.palmas.t = this.palmas.w = 0;
    this.ladea = 1;
    this.estirado.s.set(0, 0, 0);
    this.estirado.q.identity();
    this.anota();
  }

  // -------------------------------------------------------------- cuadro

  step(dt: number): void {
    this.sinceFrom += dt;
    this.w += (this.goal - this.w) * (1 - Math.exp(-dt * 9));
    if (Math.abs(this.goal - this.w) < 0.002) this.w = this.goal;
    if (!this.legs || !TOMAS.size || (this.w === 0 && this.goal === 0)) {
      this.anota();
      return;
    }
    // Lo que se movio la raiz desde el cuadro anterior, visto desde el cuerpo.
    const root = this.r.root;
    const esc = this.s * root.scale.x;
    const a = root.rotation.y;
    let wx = (root.position.x - this.rx) / esc;
    let wz = (root.position.z - this.rz) / esc;
    let da = Math.atan2(Math.sin(a - this.ra), Math.cos(a - this.ra));
    if (Math.hypot(wx, wz) > 1.2) wx = wz = da = 0;
    this.anota();
    if (this.muros) this.paredes.busca(this.muros, root.position.x, root.position.z, 1.15);
    const mx = wx * Math.cos(a) - wz * Math.sin(a);
    const mz = wz * Math.cos(a) + wx * Math.sin(a);
    this.empuje(mx, mz, dt);

    this.before.set(this.cur);
    this.k = Math.min(1, this.k + dt / this.kDur);
    const to = this.to;
    if (this.modo === 'corre') {
      this.zancada(dt, to);
      if (this.k < 1) this.funde(to, this.k);
      else this.cur.set(to);
    } else if (this.toma) {
      this.t += dt * this.vel1;
      const T = this.toma.T;
      leer(T, Math.min(this.t, T.t1), to);
      this.ubica(to);
      if (this.k < 1) {
        // Los pies que estaban en el piso se quedan donde estaban, aunque la raiz se mueva.
        this.clavar(mx, mz, da);
        if (this.pasos) this.cruzar(to, this.k, this.primero);
        else this.funde(to, this.k);
      } else this.cur.set(to);
      // Un poquito antes de que se acabe ya va para la otra: nunca se congela.
      if (this.t > (TRAMO[this.nombre]?.[1] ?? T.t1) - 0.3 * this.vel1) this.termina();
    }
    const A = this.alcance;
    this.paso = dt;
    A.w += clamp(A.meta - A.w, -dt * A.ritmo, dt * A.ritmo);
    // De regreso el brazo va con el cuerpo, no detras de un sitio que se quedo en la calle.
    if (!A.meta && A.w > 0) root.localToWorld(A.p.copy(this.quedo));
    A.junta += clamp((A.dos ? 1 : 0) - A.junta, -dt * 6, dt * 6);
    const P = this.palmas;
    P.t = Math.max(0, P.t - dt);
    P.x += dt * P.hz;
    P.w += clamp((P.t > 0 ? 1 : 0) - P.w, -dt * 3, dt * 3.6);
    this.guardia += ((this.nombre.startsWith('listo') ? 1 : 0) - this.guardia) * (1 - Math.exp(-dt * 5));
    this.arrima += ((ARRIMA.has(this.nombre.split('_')[0]) ? 1 : 0) - this.arrima) * (1 - Math.exp(-dt * 6));
    // Con la musica solo se mueve el que esta tranquilo.
    const nombre = this.nombre.split('_')[0];
    this.ladea += ((this.modo === 'toma' ? (LADEO[nombre] ?? 1) : 1) - this.ladea) * (1 - Math.exp(-dt * 5));
    const suelto = this.modo === 'toma' && this.brinco.t < 0 && this.palmas.w < 0.1 && !this.viendo ? (LLEVA[nombre] ?? 0) : 0;
    this.lleva += clamp(this.ritmo.invita * suelto - this.lleva, -dt * 1.6, dt * 0.7);
    if (this.brinco.t >= 0) {
      this.brinco.t += dt;
      if (this.brinco.t > this.brinco.sube + 0.65) this.brinco.t = -1;
    }
    if (dt > 1e-5) this.medir(this.before, dt);
  }

  private anota(): void {
    this.rx = this.r.root.position.x;
    this.rz = this.r.root.position.z;
    this.ra = this.r.root.rotation.y;
  }

  private mira(): void {
    const n = this.nombre.split('_')[0];
    this.atencion = this.modo === 'corre' ? 0.9 : this.viendo ? 0.97 : (ATENCION[n] ?? 0.18);
  }

  private go(dur: number, pasos: boolean): void {
    this.mark();
    this.k = 0;
    this.kDur = Math.max(0.01, dur);
    this.pasos = pasos;
  }

  /** Lleva la toma a donde la esta haciendo. */
  private ubica(p: Float64Array): void {
    const l = this.lugar;
    if (this.rumbo) girar(p, this.rumbo);
    if (l.x === 0 && l.z === 0) return;
    for (const c of [CH.hip, CH.mid, CH.pieL, CH.pieR]) {
      p[c] += l.x;
      p[c + 2] += l.z;
    }
  }

  private poner(n: string, cruce: number, desde: number, vel: number, aqui?: boolean, rumbo?: number): void {
    const T = TOMAS.get(n);
    if (!T) return;
    const venia = this.modo;
    this.modo = 'toma';
    this.nombre = n;
    this.toma = T;
    this.t = desde;
    this.vel1 = vel * (0.94 + Math.random() * 0.12);
    // Si hay que mudar los pies, que le de tiempo de dar los pasos.
    leer(T.T, desde, this.to);
    // Lo de esperar sigue como estaba parado. Cualquier otra cosa va de frente.
    if (rumbo !== undefined) this.rumbo = rumbo;
    else if (!RONDA.has(this.ronda ?? '')) this.rumbo = 0;
    if (aqui) {
      if (this.rumbo) girar(this.to, this.rumbo);
      const medio = (p: Float64Array, c: number): number => (p[CH.pieL + c] + p[CH.pieR + c]) / 2;
      this.lugar.set(medio(this.cur, 0) - medio(this.to, 0), 0, medio(this.cur, 2) - medio(this.to, 2)).clampLength(0, 0.5);
      leer(T.T, desde, this.to);
    } else if (aqui === undefined && !RONDA.has(this.ronda ?? '')) this.lugar.set(0, 0, 0);
    this.ubica(this.to);
    const lejos = Math.max(
      Math.hypot(this.to[CH.pieL] - this.cur[CH.pieL], this.to[CH.pieL + 2] - this.cur[CH.pieL + 2]),
      Math.hypot(this.to[CH.pieR] - this.cur[CH.pieR], this.to[CH.pieR + 2] - this.cur[CH.pieR + 2]),
    );
    // Se levanta primero el pie que tiene menos peso encima. Si hay que irse para un lado,
    // el de ese lado: al reves se cruzan las piernas.
    const h = this.cur[CH.hip];
    const va = (this.to[CH.pieL] + this.to[CH.pieR] - this.cur[CH.pieL] - this.cur[CH.pieR]) / 2;
    this.primero = Math.abs(va) > 0.09 ? (va > 0 ? 'L' : 'R') : Math.abs(this.cur[CH.pieL] - h) > Math.abs(this.cur[CH.pieR] - h) ? 'L' : 'R';
    // Media vuelta no se da en lo que se da un paso.
    const vuelta = Math.max(0, giroEntre(this.cur, this.to) - 0.9) * 0.3;
    this.go(Math.max(cruce, 0.36 + lejos * 0.75 + vuelta), venia !== 'corre' || lejos < 0.5);
    this.mira();
  }

  private termina(): void {
    const f = this.luego;
    this.luego = null;
    if (f) {
      f();
      if (this.t < 0.3 * this.vel1 || this.modo !== 'toma') return;
    }
    const r = this.ronda ?? 'idle_stand';
    this.ronda = null;
    this.pide(r, { cruce: this.sentado ? 0.9 : 0.7 });
  }

  /** De la pose guardada a otra sin dar pasos. */
  private funde(to: Float64Array, k: number): void {
    const slide = this.inercia();
    const src = this.vista;
    for (let c = 0; c < src.length; c++) src[c] = this.from[c] + this.fromVel[c] * slide;
    mezclar(src, to, smooth(k), this.cur, this.lados);
    this.enArco(src, to, smooth(k));
  }

  private clavar(mx: number, mz: number, da: number): void {
    if (Math.abs(mx) + Math.abs(mz) + Math.abs(da) < 1e-6) return;
    const c = Math.cos(-da);
    const s = Math.sin(-da);
    for (const [pie, gir] of [[CH.pieL, CH.girL], [CH.pieR, CH.girR]]) {
      const x = this.from[pie] - mx;
      const z = this.from[pie + 2] - mz;
      this.from[pie] = x * c + z * s;
      this.from[pie + 2] = z * c - x * s;
      this.from[gir] -= da;
    }
  }

  // -------------------------------------------------------------- correr

  /** Rapidez y aceleracion de la raiz: con eso se inclina. */
  private empuje(mx: number, mz: number, dt: number): void {
    if (dt < 1e-5) return;
    const k = 1 - Math.exp(-dt * 16);
    const x0 = this.vx;
    const z0 = this.vz;
    this.vx += (mx / dt - this.vx) * k;
    this.vz += (mz / dt - this.vz) * k;
    this.rapidez = Math.hypot(this.vx, this.vz);
    const ax = clamp((this.vx - x0) / dt, -12, 12);
    const az = clamp((this.vz - z0) / dt, -12, 12);
    const g = this.modo === 'corre' ? 0.03 : 0.012;
    const e = 1 - Math.exp(-dt * 9);
    // Estirado hacia la chapa ya tiene el peso repartido: se echa menos.
    const t = 1 - 0.6 * this.alcance.w;
    this.inclina.x += (clamp(ax * g, -0.3, 0.3) * t - this.inclina.x) * e;
    this.inclina.z += (clamp(az * g, -0.2, 0.3) * t - this.inclina.z) * e;
  }

  /** La zancada: mas rapido, pasos mas largos y un poco mas seguidos. */
  private zancada(dt: number, to: Float64Array): void {
    const T = this.toma!;
    const v = this.rapidez;
    const largo = clamp(Math.pow(v / T.v, 0.68), 0.28, 1.3);
    const ciclo = T.T.t1;
    this.fase = (this.fase + (dt * v) / (T.v * largo * ciclo)) % 1;
    leer(T.T, this.fase * ciclo, to);
    // De espaldas o de lado tambien: los pies van hacia donde va la raiz.
    const ang = v > 0.4 ? Math.atan2(this.vx, this.vz) : 0;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    for (const pie of [CH.pieL, CH.pieR]) {
      const z = to[pie + 2] * largo;
      to[pie] += z * s;
      to[pie + 2] = z * c;
      to[pie + 1] *= 0.45 + 0.55 * Math.min(1.15, largo);
    }
    [CH.pieL, CH.pieR].forEach((pie, i) => {
      const y = to[pie + 1];
      if (y > 0.05) this.aire[i] = true;
      else if (this.aire[i] && y < 0.02) {
        this.aire[i] = false;
        this.pisada?.(clamp((v - 0.8) / 5, 0, 1));
      }
    });
    const amp = smooth(v / 2);
    if (amp < 1) {
      const pies = [CH.pieL, CH.pieR, CH.girL, CH.girR].map((q) => v3(to, q));
      mezclar(this.paradoCorre, to, amp, to);
      [CH.pieL, CH.pieR, CH.girL, CH.girR].forEach((q, i) => {
        const b = v3(this.paradoCorre, q);
        put3(to, q, b.lerp(pies[i], 0.25 + 0.75 * amp));
      });
    }
    this.medidas = T.c;
  }

  /** Cada pie a la altura del piso que tiene debajo, y la cadera entre los dos. */
  private pisar(q: Float64Array): void {
    const r = this.r.root;
    const k = this.s * r.scale.x;
    const c = Math.cos(r.rotation.y);
    const s = Math.sin(r.rotation.y);
    const alto = (pie: number): number => (this.piso!(r.position.x + (q[pie] * c + q[pie + 2] * s) * k, r.position.z + (q[pie + 2] * c - q[pie] * s) * k) - r.position.y) / k;
    const a = alto(CH.pieL);
    const b = alto(CH.pieR);
    if (Math.abs(a) < 1e-3 && Math.abs(b) < 1e-3) return;
    q[CH.pieL + 1] += a;
    q[CH.pieR + 1] += b;
    const m = Math.min(a, b) * 0.62 + Math.max(a, b) * 0.38;
    q[CH.hip + 1] += m;
    q[CH.mid + 1] += m;
  }

  // ------------------------------------------------------- buscar la chapa

  private aLocal(p: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
    return this.r.root.worldToLocal(out.copy(p));
  }

  protected get pose(): Float64Array {
    return this.vista;
  }

  protected get asentado(): number {
    return this.modo === 'toma' ? this.k : 0;
  }

  /** La pose de ahora con la inclinacion y el salto encima. */
  private postura(p: Float64Array): Float64Array {
    const q = this.vista;
    q.set(p);
    const L = this.inclina;
    const ang = Math.hypot(L.x, L.z);
    if (ang > 0.002) {
      const R = Q().setFromAxisAngle(V(L.z / ang, 0, -L.x / ang), ang);
      const giro = (c: number, r: THREE.Quaternion): void => put4(q, c, r.clone().multiply(q4(q, c)));
      for (const c of [CH.hip, CH.mid, CH.munL, CH.munR, CH.codL, CH.codR]) put3(q, c, v3(q, c).applyQuaternion(R));
      const media = Q().slerp(R, 0.8);
      giro(CH.pel, media);
      giro(CH.tor, R);
      giro(CH.manL, R);
      giro(CH.manR, R);
    }
    const G = this.guardia;
    if (G > 0.002) {
      q[CH.hip + 1] -= 0.05 * G;
      q[CH.hip + 2] -= 0.03 * G;
      q[CH.mid + 1] -= 0.075 * G;
      q[CH.mid + 2] += 0.05 * G;
      for (const [m, sx] of [[CH.munL, 1], [CH.munR, -1]]) {
        q[m] += 0.13 * sx * G;
        q[m + 1] += 0.05 * G;
        q[m + 2] += 0.32 * G;
      }
    }
    this.bailoteo(q);
    if (this.piso) this.pisar(q);
    const y = this.salto();
    if (y !== 0) {
      q[CH.hip + 1] += y;
      q[CH.mid + 1] += y * 1.04;
      if (y > 0) {
        for (const [pie, gir] of [[CH.pieL, CH.girL], [CH.pieR, CH.girR]]) {
          q[pie + 1] += y;
          q[gir + 1] += Math.min(0.75, y * 3.4);
        }
      }
    }
    if (this.paredes.n) {
      // Ni el pie patea la pared.
      const root = this.r.root;
      const k = this.s * root.scale.x;
      const c = Math.cos(root.rotation.y);
      const s = Math.sin(root.rotation.y);
      const u = V();
      for (const pie of [CH.pieL, CH.pieR]) {
        if (!this.paredes.saca(root.localToWorld(V(q[pie], q[pie + 1] + 0.06, q[pie + 2]).multiplyScalar(this.s)), 0.12, u)) continue;
        q[pie] += (u.x * c - u.z * s) / k;
        q[pie + 2] += (u.z * c + u.x * s) / k;
      }
    }
    return q;
  }

  /** El cuerpo lleva la musica: cae en el golpe, la cadera va y viene cada dos, y el pie marca. */
  private bailoteo(q: Float64Array): void {
    const w = this.lleva * this.son.ganas;
    this.cabeceo = 0;
    if (w < 0.004) return;
    const f = (this.ritmo.golpe - this.son.tarde) * Math.PI * 2;
    const cae = Math.pow(0.5 + 0.5 * Math.cos(f), 1.7);
    const vaiven = Math.sin(f / 2) * this.son.lado;
    this.cabeceo = (0.2 * cae - 0.05) * w;
    q[CH.homL + 1] += 0.014 * vaiven * w;
    q[CH.homR + 1] -= 0.014 * vaiven * w;
    if (this.sentado) {
      q[CH.mid + 1] -= 0.012 * cae * w;
      q[CH.mid] += 0.016 * vaiven * w;
      q[CH.mid + 2] += 0.012 * cae * w;
    } else {
      q[CH.hip + 1] -= 0.022 * cae * w;
      q[CH.hip] += 0.026 * vaiven * w;
      q[CH.mid + 1] -= 0.027 * cae * w;
      q[CH.mid] += 0.006 * vaiven * w;
      // La cadera sube del lado que carga el peso.
      put4(q, CH.pel, Q().setFromAxisAngle(V(0, 0, 1), 0.075 * vaiven * w).multiply(q4(q, CH.pel)));
    }
    const pie = this.son.pie;
    if (!pie) return;
    const sube = (1 - cae) * Math.min(1, w * 1.8);
    q[pie + 1] += 0.038 * sube;
    q[(pie === CH.pieL ? CH.girL : CH.girR) + 1] -= 0.24 * sube;
  }

  private salto(): number {
    const b = this.brinco;
    if (b.t < 0) return 0;
    const v0 = Math.sqrt(2 * 9.81 * b.h);
    const despega = b.sube - v0 / 9.81;
    const x = b.t - despega;
    if (x < 0) return -0.13 * smooth(b.t / Math.max(0.05, despega) / 0.7) * (1 - smooth((b.t / Math.max(0.05, despega) - 0.75) / 0.25));
    const y = v0 * x - 4.905 * x * x;
    if (y > 0) return y;
    // Cae y amortigua.
    const c = x - (2 * v0) / 9.81;
    return -0.16 * Math.sin(Math.min(1, c / 0.34) * Math.PI) * Math.min(1, b.h * 4);
  }

  protected follow(p: Float64Array): Tronco {
    const q = this.postura(p);
    let t = this.llevar(q, V());
    const E = this.estirado;
    // Aunque la mano ya la solto, el tronco termina de enderezarse a su paso.
    if (this.alcance.w > 0.001 || E.s.lengthSq() > 1e-7 || Math.abs(E.q.w) < 0.999999) t = this.estirar(q, t);
    if (this.paredes.n || this.esquiva.lengthSq() > 1e-8) t = this.aparta(q, t);
    this.tronco = t;
    return t;
  }

  /** La cadera, los hombros y la cabeza se quedan de este lado de la pared, aunque los pies esten pegados a ella. */
  private aparta(q: Float64Array, t0: Tronco): Tronco {
    const root = this.r.root;
    const suma = V();
    const u = V();
    const p = V();
    const cabeza = t0.mid.clone().add(V(0, 0.27 * this.s, 0.03 * this.s).applyQuaternion(t0.chest));
    for (const [de, m] of [[t0.sh.L, 0.15], [t0.sh.R, 0.15], [cabeza, 0.14], [t0.joint, 0.17]] as [THREE.Vector3, number][]) {
      root.localToWorld(p.copy(de)).add(suma);
      if (this.paredes.saca(p, m, u) > 0) suma.add(u);
    }
    if (this.corte || !this.paredes.n) this.sobra.set(0, 0, 0);
    suma.add(this.sobra.multiplyScalar(Math.exp(-this.paso * 1.5)));
    // Se quita con el cuerpo, no de un golpe.
    const E = this.esquiva;
    const d = E.distanceTo(suma);
    const da = this.corte ? Infinity : this.paso * 3.2;
    if (d > da) E.lerp(suma, da / d);
    else E.copy(suma);
    if (E.lengthSq() < 1e-8) return t0;
    const a = root.rotation.y;
    const k = root.scale.x;
    const dx = (E.x * Math.cos(a) - E.z * Math.sin(a)) / k;
    const dz = (E.z * Math.cos(a) + E.x * Math.sin(a)) / k;
    const S = this.estirado;
    return this.reach(q, S.s.clone().add(V(dx, 0, dz)), S.q.clone().multiply(this.giroT));
  }

  /** La cadera, el tronco y las rodillas acompanan al brazo hasta donde haga falta. */
  private estirar(q: Float64Array, t0: Tronco): Tronco {
    const A = this.alcance;
    const T = this.aLocal(A.p, this.local);
    const L = (this.arm[0] + this.arm[1]) * 0.96;
    const shift = V();
    const base = this.giroT.clone();
    const extra = base.clone();
    let t = t0;
    let doblado = 0;
    // Para recogerla del piso se dobla mas: rodillas, cadera y espalda.
    const hondo = smooth((0.55 - T.y) / 0.45);
    const lejos = 0.3 + 0.06 * hondo;
    for (let i = 0; i < 9; i++) {
      const sh = t.sh[A.lado];
      const d = T.clone().sub(sh);
      const over = d.length() - L - this.palma * 0.9;
      if (over < 0.006) break;
      d.normalize();
      shift.addScaledVector(V(d.x, 0, d.z), over * 0.42);
      const h = Math.hypot(shift.x, shift.z);
      if (h > lejos) {
        shift.x *= lejos / h;
        shift.z *= lejos / h;
      }
      shift.y = clamp(shift.y + d.y * over * (d.y < 0 ? 0.42 : 0.15), -0.32 - 0.12 * hondo, 0.03);
      const eje = sh.clone().sub(t.joint);
      const e = d.multiplyScalar(over * 0.9);
      e.addScaledVector(eje, -e.dot(eje) / eje.lengthSq());
      const turn = V().crossVectors(eje, e).multiplyScalar(1 / eje.lengthSq());
      const a = turn.length();
      const dobla = 1.3 + 0.2 * hondo;
      if (a > 1e-4 && doblado < dobla) {
        const g = Math.min(a, 0.42, dobla - doblado);
        doblado += g;
        extra.premultiply(Q().setFromAxisAngle(turn.divideScalar(a), g));
      }
      t = this.torso(q, shift, extra);
    }
    const w = smooth(A.w);
    if (w < 1) {
      shift.multiplyScalar(w);
      extra.copy(base.clone().slerp(extra, w));
    }
    // Un tronco no cambia de lado de golpe: se dobla y se corre a velocidad de persona.
    const E = this.estirado;
    extra.multiply(base.clone().invert());
    if (!this.corte) {
      const ang = E.q.angleTo(extra);
      const prisa = this.guiada ? 4 : 1;
      // Yendo por la chapa llega a tiempo; de regreso se va frenando.
      const llega = A.meta ? 1 : 1 - Math.exp(-this.paso * 11);
      const gira = Math.min(this.paso * 8.5 * prisa, ang * llega);
      if (ang > gira) extra.copy(E.q.clone().slerp(extra, gira / ang));
      const l = E.s.distanceTo(shift);
      const corre = Math.min(this.paso * 3 * prisa, l * llega);
      if (l > corre) shift.copy(E.s.clone().lerp(shift, corre / l));
    }
    E.q.copy(extra);
    E.s.copy(shift);
    extra.multiply(base);
    return this.reach(q, shift, extra);
  }

  /** Cuanto manda la chapa en cada mano. */
  private peso(side: 'L' | 'R'): number {
    const A = this.alcance;
    return side === A.lado ? smooth(A.w) : smooth(A.w) * 0.85 * smooth(A.junta);
  }

  /**
   * El brazo que no va a buscar la chapa hace contrapeso: se abre hacia el otro lado cuando
   * el cuerpo se estira o se agacha. Quieto en la captura, de espaldas parecia cortado.
   */
  private contrapeso(side: 'L' | 'R'): number {
    const A = this.alcance;
    if (side === A.lado || A.w <= 0.001) return 0;
    const T = this.aLocal(A.p, V());
    const estira = Math.max(smooth((Math.abs(T.x) - 0.25) / 0.4), smooth((0.8 - T.y) / 0.6));
    return smooth(A.w) * (1 - smooth(A.junta)) * estira * 0.9;
  }

  /** Marco de la mano que va a recibir: dedos hacia donde se estira, palma hacia donde viene. */
  private recibe(side: 'L' | 'R', dedos: THREE.Vector3, palma: THREE.Vector3): void {
    const A = this.alcance;
    const inv = Q().setFromRotationMatrix(new THREE.Matrix4().extractRotation(this.r.root.matrixWorld)).invert();
    const T = this.aLocal(A.p, this.local);
    const sh = this.tronco!.sh[side];
    dedos.copy(T).sub(sh).normalize();
    // Arriba se recibe con los dedos hacia arriba, abajo hacia abajo.
    const alto = smooth((T.y - 0.55) / 0.7);
    dedos.lerp(V(0, alto * 2 - 1, 0.25 * (1 - alto)), 0.45).normalize();
    palma.copy(A.viene).applyQuaternion(inv).negate();
    if (T.y < 0.35) palma.set(0, -0.35, 1);
    palma.addScaledVector(dedos, -palma.dot(dedos));
    if (palma.lengthSq() < 0.02) palma.set(0, 0.2, 1).addScaledVector(dedos, -dedos.z);
    palma.normalize();
  }

  /**
   * Manos en la cintura, en los muslos o en la barriga: el de la captura era de otro
   * grueso, asi que la mano se arrima hasta tocar este cuerpo. Tambien evita que lo atraviese.
   */
  private toca(side: 'L' | 'R', rel: THREE.Vector3): void {
    const t = this.tronco!;
    const s = this.s;
    // Muneca en el marco de la pelvis, desde el centro de la cadera.
    const inv = t.pelvis.clone().invert();
    const w = rel.clone().add(t.sh[side]).sub(t.joint).applyQuaternion(inv);
    const y = w.y / s;
    const zona = smooth((y - 0.0) / 0.07) * (1 - smooth((y - 0.3) / 0.14));
    if (zona <= 0) return;
    // El contorno del cuerpo a esa altura, como un ovalo.
    const cz = 0.012 * s;
    const ang = Math.atan2((w.z - cz) / 0.118, w.x / 0.165);
    const bx = Math.cos(ang) * 0.165 * s;
    const bz = Math.sin(ang) * 0.118 * s + cz;
    const r = Math.hypot(w.x, w.z - cz);
    const b = Math.hypot(bx, bz - cz);
    const d = (r - b) / s;
    const pegado = 0.036;
    const lejos = 0.27;
    if (d > lejos || r < 1e-4) return;
    const jala = Math.pow(smooth((d - pegado) / (lejos - pegado)), 1.4);
    const q = d < pegado ? pegado : pegado + (d - pegado) * (1 + (jala - 1) * this.arrima);
    const n = 1 + (((b + q * s) / r - 1) * zona);
    w.x *= n;
    w.z = cz + (w.z - cz) * n;
    rel.copy(w.applyQuaternion(t.pelvis).add(t.joint).sub(t.sh[side]));
  }

  /** Al empinarla, la boca de la botella llega a los labios. */
  private bebe(rel: THREE.Vector3): void {
    const b = this.boca!;
    const q = q4(this.vista, CH.manR);
    // Columnas del marco: dedos, menique y el que completa, que en la derecha es la palma.
    const d = V(b.x, b.y, b.z).applyQuaternion(q).add(rel).add(this.tronco!.sh.R);
    d.subVectors(this.labios, d);
    const l = d.length();
    this.sorbo = this.nombre.startsWith('toma') ? 1 - smooth((l - 0.11) / 0.16) : 0;
    rel.addScaledVector(d, this.sorbo);
  }

  /** Cuanto esta bebiendo ahora mismo. */
  sorbo = 0;

  /** Donde va la muneca al aplaudir, desde el hombro. */
  private palmada(side: 'L' | 'R'): THREE.Vector3 {
    const t = this.tronco!;
    const abre = 0.5 - 0.5 * Math.cos(this.palmas.x * Math.PI * 2);
    const sx = side === 'L' ? 1 : -1;
    // Una mano golpea a la otra: la derecha se mueve mas.
    const x = sx * (0.03 + abre * (side === 'R' ? 0.13 : 0.075));
    return V(x, -0.27 + (side === 'R' ? 0.035 : 0) + abre * 0.03, 0.28).multiplyScalar(this.s).applyQuaternion(t.chest).add(t.mid).sub(t.sh[side]);
  }

  protected corrige(side: 'L' | 'R', rel: THREE.Vector3): void {
    if (this.tronco) this.toca(side, rel);
    if (this.tronco && this.palmas.w > 0) rel.lerp(this.palmada(side), smooth(this.palmas.w));
    if (side === 'R' && this.boca && this.tronco) this.bebe(rel);
    const c = this.contrapeso(side);
    if (c > 0) {
      const sx = side === 'L' ? 1 : -1;
      arco(rel.clone(), V(sx * 0.41, -0.24, 0.07).multiplyScalar(this.s), c, sx, rel);
    }
    const k = this.peso(side);
    if (k <= 0.001 || !this.tronco) return;
    const f = V();
    const n = V();
    this.recibe(side, f, n);
    const T = this.aLocal(this.alcance.p, V());
    if (side !== this.alcance.lado) T.x += (side === 'L' ? 1 : -1) * 0.1;
    // La chapa queda en la palma, no en la muneca.
    T.addScaledVector(f, -this.palma).addScaledVector(n, -0.02).sub(this.tronco.sh[side]);
    const L = (this.arm[0] + this.arm[1]) * 0.985;
    if (T.length() > L) T.setLength(L);
    const pecho = this.tronco.chest;
    const inv = pecho.clone().invert();
    arco(rel.clone().applyQuaternion(inv), T.applyQuaternion(inv), k, side === 'L' ? 1 : -1, rel).applyQuaternion(pecho);
  }

  /**
   * La muneca de este lado de la pared. El brazo no se encoge contra ella: lo que no
   * puede abrirse para alla se va a lo largo, que es lo que hace cualquiera.
   */
  muneca(side: 'L' | 'R', hombro: THREE.Vector3, out: THREE.Vector3): void {
    super.muneca(side, hombro, out);
    if (!this.paredes.n) return;
    const u = V();
    const v = this.paredes.saca(out, 0.075, u);
    if (v > 1e-4) {
      const l = out.distanceTo(hombro);
      out.add(u);
      u.divideScalar(v);
      const rel = out.clone().sub(hombro);
      const n = rel.dot(u);
      const t = rel.clone().addScaledVector(u, -n);
      const quiere = Math.sqrt(Math.max(0, l * l - n * n));
      // Iba derecho contra la pared: un poco al frente y hacia donde ya apuntaba, arriba o abajo.
      const falta = quiere - t.length();
      if (falta > 0.01) {
        const fr = this.world(V(0, 0, 1)).multiplyScalar(0.55);
        fr.y += t.y > -0.05 ? 0.35 : -0.75;
        fr.addScaledVector(u, -fr.dot(u));
        t.addScaledVector(fr, Math.min(1, falta / 0.12) * 0.22);
        t.setLength(Math.min(quiere, t.length() + falta * 0.8));
      }
      out.copy(hombro).add(t).addScaledVector(u, n);
      if (this.paredes.saca(out, 0.05, u) > 0) out.add(u);
    }
    const R = this.roce[side];
    R.s.copy(hombro);
    R.w.copy(out);
  }

  /** Los dedos tampoco entran: la mano se acuesta contra la pared. */
  private acuesta(side: 'L' | 'R', fingers: THREE.Vector3, palm: THREE.Vector3): void {
    const u = V();
    const punta = this.roce[side].w.clone().addScaledVector(fingers, 0.18);
    const v = this.paredes.saca(punta, 0.015, u);
    if (v < 1e-4) return;
    u.divideScalar(v);
    const n = fingers.dot(u);
    const t = fingers.clone().addScaledVector(u, -n);
    if (t.lengthSq() < 0.03) {
      const b = this.roce[side].w.clone().sub(this.roce[side].s).normalize();
      t.add(b.addScaledVector(u, -b.dot(u)).multiplyScalar(0.3));
    }
    const c = clamp(n + v / 0.18, -1, 1);
    fingers.copy(t.setLength(Math.sqrt(1 - c * c))).addScaledVector(u, c).normalize();
    palm.addScaledVector(fingers, -palm.dot(fingers));
    if (palm.lengthSq() < 0.02) palm.copy(u).negate().addScaledVector(fingers, u.dot(fingers));
    palm.normalize();
  }

  /** El codo que quedo del otro lado gira alrededor del brazo hasta salir. */
  private saleCodo(side: 'L' | 'R', polo: THREE.Vector3): void {
    const { s, w } = this.roce[side];
    const k = this.r.root.scale.x;
    const [l1, l2] = [this.arm[0] * k, this.arm[1] * k];
    const a = w.clone().sub(s);
    const d = clamp(a.length(), 0.08, (l1 + l2) * 0.998);
    a.normalize();
    const p = polo.clone().addScaledVector(a, -polo.dot(a));
    if (p.lengthSq() < 1e-6) return;
    p.normalize();
    const x = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
    if (h < 0.02) return;
    const u = V();
    const v = this.paredes.saca(s.clone().addScaledVector(a, x).addScaledVector(p, h), 0.09, u);
    if (v < 1e-4) return;
    u.divideScalar(v).addScaledVector(a, -u.dot(a));
    const c = u.length();
    if (c < 0.05) return;
    u.divideScalar(c);
    const g = clamp(p.dot(u) + v / (h * c), -1, 1);
    const o = p.addScaledVector(u, -p.dot(u));
    if (o.lengthSq() < 1e-4) o.crossVectors(a, u);
    polo.copy(o.setLength(Math.sqrt(1 - g * g))).addScaledVector(u, g).normalize();
    if (this.paredes.saca(s.clone().addScaledVector(a, x).addScaledVector(polo, h), 0.07, u) > 0) this.sobra.addScaledVector(u, 0.3).clampLength(0, 0.2);
  }

  mano(side: 'L' | 'R', fingers: THREE.Vector3, palm: THREE.Vector3): void {
    this.manoLibre(side, fingers, palm);
    if (this.paredes.n) this.acuesta(side, fingers, palm);
  }

  private manoLibre(side: 'L' | 'R', fingers: THREE.Vector3, palm: THREE.Vector3): void {
    super.mano(side, fingers, palm);
    if (this.tronco && this.palmas.w > 0) {
      const sx = side === 'L' ? 1 : -1;
      const w = smooth(this.palmas.w);
      fingers.lerp(this.world(V(-sx * 0.2, 0.5, 0.85).normalize().applyQuaternion(this.tronco.chest)), w).normalize();
      palm.lerp(this.world(V(-sx, 0.05, 0.1).applyQuaternion(this.tronco.chest)), w);
      palm.addScaledVector(fingers, -palm.dot(fingers)).normalize();
    }
    const c = this.contrapeso(side);
    if (c > 0) {
      const sx = side === 'L' ? 1 : -1;
      fingers.lerp(this.world(V(sx * 0.86, -0.2, 0.42).normalize()), c).normalize();
      palm.lerp(this.world(V(sx * -0.15, -0.9, 0.3).normalize()), c);
      palm.addScaledVector(fingers, -palm.dot(fingers)).normalize();
    }
    const k = this.peso(side);
    if (k <= 0.001 || !this.tronco) return;
    const f = V();
    const n = V();
    this.recibe(side, f, n);
    this.world(f);
    this.world(n);
    fingers.lerp(f, k).normalize();
    palm.lerp(n, k);
    palm.addScaledVector(fingers, -palm.dot(fingers)).normalize();
  }

  elbow(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    out.copy(v3(this.vista, side === 'L' ? CH.codL : CH.codR));
    if (this.palmas.w > 0) out.lerp(V(side === 'L' ? 0.75 : -0.75, -0.65, -0.1), smooth(this.palmas.w)).normalize();
    const c = this.contrapeso(side);
    if (c > 0) out.lerp(V(side === 'L' ? 0.35 : -0.35, -0.75, -0.55), c * 0.9).normalize();
    const k = this.peso(side);
    // Estirandose, el codo mira hacia afuera y abajo.
    if (k > 0) out.lerp(V(side === 'L' ? 0.6 : -0.6, -0.6, -0.45), k * 0.8).normalize();
    this.world(out);
    if (this.paredes.n) this.saleCodo(side, out);
    return out;
  }
}
