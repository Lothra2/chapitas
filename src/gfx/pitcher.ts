// El cuerpo del pitcher, de los pies a la cabeza.
//
// El envio es movimiento capturado a pitchers profesionales (ver sim/pitcheo.ts),
// un estilo por personaje y ninguno igual al anterior. Aqui se le pone a un cuerpo
// con otras medidas, se amarra al reloj de la jugada para que la chapa salga justo
// de sus dedos, y se llena lo de los lados: como espera, como se cuadra, como cae
// despues de soltar y como se devuelve a la raya.
//
// Espacio del modelo: +Z hacia el home, +Y arriba, +X su izquierda.

import * as THREE from 'three/webgpu';
import { CH, normalizar } from '../sim/captura';
import { CANALES_P, Envio, munecas } from '../sim/pitcheo';
import { FIELD } from '../sim/field';
import { Cuerpo, DEG, Q, RigBones, Tronco, UP, V, clamp, put3, put4, q4, smooth, v3 } from './cuerpo';

export type PitchState = 'espera' | 'tiron' | 'envio' | 'fin' | 'vuelve';
export type Parada = 'busca' | 'manos' | 'suelto' | 'mira' | 'rodillas' | 'celebra' | 'lamenta';
type T3 = [number, number, number];

/** Lo que tarda en cuadrarse antes de arrancar, si estaba esperando. */
export const CUADRA = 0.42;

interface Brazo {
  /** Muneca, en metros del cuerpo de referencia. */
  m: T3;
  /** Hacia donde van los dedos, la palma y el codo. */
  d: T3;
  p: T3;
  c: T3;
}

interface Figura {
  /** x, z y giro de cada pie. */
  izqPie: T3;
  derPie: T3;
  cad: T3;
  /** Giro, inclinacion adelante y de lado, en grados. */
  pel: T3;
  tor: T3;
  cab: T3;
  izq: Brazo;
  der: Brazo;
}

const COLGAR = (s: 1 | -1): Brazo => ({ m: [0.255 * s, 0.87, 0.05], d: [-0.05 * s, -0.96, 0.24], p: [-0.98 * s, 0.05, 0.12], c: [0.38 * s, 0, -0.92] });

const FIGURAS: Record<Parada, Figura> = {
  // Se inclina a medir la gavera, el brazo de tirar guindando.
  busca: {
    izqPie: [0.2, 0.05, 16], derPie: [-0.15, -0.03, -30],
    cad: [0.0, 0.885, -0.13], pel: [5, 22, 0], tor: [9, 33, 3], cab: [0, 6, 0],
    izq: { m: [0.205, 0.73, 0.12], d: [-0.3, -0.72, 0.62], p: [-0.22, -0.6, -0.77], c: [0.86, 0.2, -0.45] },
    der: { m: [-0.275, 0.82, 0.13], d: [0.1, -0.93, 0.34], p: [0.95, 0.06, -0.2], c: [-0.6, 0.05, -0.8] },
  },
  // Soba la chapa con las dos manos, mirandosela.
  manos: {
    izqPie: [0.17, 0.0, 14], derPie: [-0.13, 0.0, -24],
    cad: [-0.035, 0.921, -0.03], pel: [-3, 0, -2], tor: [-2, 6, 1], cab: [-2, 26, 0],
    izq: { m: [0.125, 1.0, 0.27], d: [-0.82, 0.16, 0.46], p: [-0.25, 0.72, -0.62], c: [0.72, -0.62, -0.3] },
    der: { m: [-0.135, 1.06, 0.26], d: [0.86, -0.06, 0.44], p: [0.24, -0.62, -0.72], c: [-0.76, -0.56, -0.32] },
  },
  // Una mano en la cintura y la otra lanzando la chapa como moneda.
  suelto: {
    izqPie: [0.2, 0.1, 26], derPie: [-0.12, 0.0, -14],
    cad: [-0.055, 0.922, -0.015], pel: [10, -3, -4], tor: [8, 1, 3], cab: [4, 2, 2],
    izq: { m: [0.235, 1.0, -0.02], d: [-0.5, -0.32, 0.8], p: [-0.82, -0.1, -0.55], c: [0.82, 0.05, -0.55] },
    der: { m: [-0.245, 1.03, 0.25], d: [0.16, 0.12, 0.98], p: [0.22, 0.96, -0.14], c: [-0.42, -0.72, -0.55] },
  },
  // Despues de soltar: parado, viendo que paso.
  mira: {
    izqPie: [0.17, 0.0, 10], derPie: [-0.17, 0.02, -12],
    cad: [0.01, 0.908, -0.03], pel: [0, 5, 0], tor: [2, 11, 0], cab: [0, 4, 0],
    izq: { m: [0.262, 0.87, 0.12], d: [-0.1, -0.88, 0.45], p: [-0.94, -0.02, -0.24], c: [0.46, -0.05, -0.88] },
    der: { m: [-0.262, 0.875, 0.14], d: [0.1, -0.87, 0.47], p: [0.94, -0.02, -0.24], c: [-0.46, -0.05, -0.88] },
  },
  rodillas: {
    izqPie: [0.2, 0.0, 14], derPie: [-0.2, 0.0, -14],
    cad: [0.0, 0.8, -0.2], pel: [0, 34, 0], tor: [0, 52, 0], cab: [0, 8, 0],
    izq: { m: [0.225, 0.62, 0.1], d: [-0.18, -0.66, 0.72], p: [-0.2, -0.72, -0.66], c: [0.8, 0.2, -0.55] },
    der: { m: [-0.225, 0.62, 0.1], d: [0.18, -0.66, 0.72], p: [0.2, -0.72, -0.66], c: [-0.8, 0.2, -0.55] },
  },
  // Puno cerrado, codo abajo: esa era.
  celebra: {
    izqPie: [0.19, 0.1, 12], derPie: [-0.19, -0.06, -26],
    cad: [0.0, 0.862, -0.06], pel: [-10, 8, 0], tor: [-20, 16, -5], cab: [0, -4, 0],
    izq: { m: [0.28, 0.98, 0.16], d: [-0.2, -0.35, 0.9], p: [-0.86, -0.36, -0.33], c: [0.6, -0.3, -0.74] },
    der: { m: [-0.24, 1.17, 0.24], d: [0.18, 0.86, 0.46], p: [0.86, 0.06, -0.48], c: [-0.45, -0.76, -0.48] },
  },
  // Las dos manos a la cabeza.
  lamenta: {
    izqPie: [0.16, 0.0, 14], derPie: [-0.17, 0.0, -16],
    cad: [0.02, 0.918, -0.01], pel: [6, -3, 0], tor: [10, -7, 0], cab: [8, 16, 0],
    izq: { m: [0.2, 1.6, 0.05], d: [-0.86, 0.5, -0.12], p: [-0.5, -0.84, -0.2], c: [0.92, 0.1, 0.38] },
    der: { m: [-0.2, 1.6, 0.05], d: [0.86, 0.5, -0.12], p: [0.5, -0.84, -0.2], c: [-0.92, 0.1, 0.38] },
  },
};

/** Marco de una mano a partir de los dedos y de hacia donde mira la palma. */
function manoQ(side: 'L' | 'R', d: T3, p: T3): THREE.Quaternion {
  const f = V(...d).normalize();
  const n = V(...p);
  n.addScaledVector(f, -n.dot(f)).normalize();
  const c = n.multiplyScalar(side === 'L' ? -1 : 1);
  return Q().setFromRotationMatrix(new THREE.Matrix4().makeBasis(f, V().crossVectors(c, f), c));
}

export class PitcherRig extends Cuerpo {
  state: PitchState = 'espera';
  /** Donde queda la chapa pellizcada en el marco de la mano: dedos, menique, palma. */
  readonly chapa = V(0.13, 0, 0.03);
  /** Lo que sube la chapa cuando la lanza como moneda, y las vueltas que da. */
  vuelo = 0;
  giro = 0;
  private fig = {} as Record<Parada, Float64Array>;
  private how: Parada = 'manos';
  private to = new Float64Array(CANALES_P);
  private before = new Float64Array(CANALES_P);
  private t = 1;
  private dur = 1;
  private time = Math.random() * 20;
  private cambio = 3;
  private plan: Envio | null = null;
  /** Reloj de la jugada: 0 es cuando suelta. */
  private x = -9;
  private alDia = false;
  private tau = 0;
  private tauV = 0;
  private tiro = 0;
  /** Lo que hay que mover la mano para que la chapa salga del punto exacto. */
  private ajuste = V();
  private tronco: Tronco | null = null;
  private seguir = 0;
  private luego: Parada = 'mira';
  private moneda = -1;
  private proxMoneda = 1;
  // --- caminar de vuelta a la raya
  private meta = V();
  /** Su puesto en la raya, en mundo. */
  private raya = V();
  private viaje: { desde: THREE.Vector3; t: number; dur: number } | null = null;
  private pie: 'L' | 'R' | null = null;
  private pieK = 0;
  private pieDe = V();
  private ultimo: 'L' | 'R' = 'L';

  /** Hay que crearlo con el esqueleto en reposo y la raiz en el origen. */
  constructor(r: RigBones) {
    super(r, CANALES_P);
    if (!this.legs) return;
    for (const k of Object.keys(FIGURAS) as Parada[]) this.fig[k] = this.armar(FIGURAS[k]);
    this.cur.set(this.fig.manos);
    this.mark();
  }

  private armar(o: Figura): Float64Array {
    const p = new Float64Array(CANALES_P);
    const e = (a: T3): THREE.Quaternion => Q().setFromEuler(new THREE.Euler(a[1] * DEG, a[0] * DEG, -a[2] * DEG, 'YXZ'));
    put3(p, CH.hip, V(...o.cad));
    put4(p, CH.pel, e(o.pel));
    put4(p, CH.tor, e(o.tor));
    put4(p, CH.cab, e(o.cab));
    for (const [pie, gir, rod, f] of [[CH.pieL, CH.girL, CH.rodL, o.izqPie], [CH.pieR, CH.girR, CH.rodR, o.derPie]] as [number, number, number, T3][]) {
      put3(p, pie, V(f[0], 0, f[1]));
      p[gir] = f[2] * DEG;
      put3(p, rod, V(Math.sin(f[2] * DEG), 0, Math.cos(f[2] * DEG)));
    }
    // De aqui salen los hombros de este cuerpo: las manos van a sitios, no a angulos.
    const t = this.torso(p, V(), Q());
    put3(p, CH.mid, t.mid.clone().divideScalar(this.s));
    const L = this.arm[0] + this.arm[1];
    for (const [side, mun, man, cod, b] of [['L', CH.munL, CH.manL, CH.codL, o.izq], ['R', CH.munR, CH.manR, CH.codR, o.der]] as ['L' | 'R', number, number, number, Brazo][]) {
      const rel = V(...b.m).multiplyScalar(this.s).sub(t.sh[side]).divideScalar(L);
      if (rel.length() > 0.985) rel.setLength(0.985);
      put3(p, mun, rel);
      put4(p, man, manoQ(side, b.d, b.p));
      put3(p, cod, V(...b.c).normalize());
    }
    return p;
  }

  // ------------------------------------------------------------ estados

  private go(dur: number): void {
    this.mark();
    this.t = 0;
    this.dur = Math.max(0.01, dur);
  }

  /** De golpe, en la raya y esperando: para cortes de camara y cambios de turno. */
  snap(): void {
    this.raya.copy(this.r.root.position);
    this.state = 'espera';
    this.how = Math.random() < 0.5 ? 'manos' : 'suelto';
    this.cur.set(this.fig[this.how]);
    this.vel.fill(0);
    this.mark();
    this.t = 1;
    this.cambio = 1.6 + Math.random() * 2;
    this.moneda = -1;
    this.vuelo = this.giro = 0;
    this.plan = null;
    this.viaje = null;
    this.pie = null;
    this.w = this.goal = 1;
  }

  /** Fija una postura, para revisarla. */
  posar(como: Parada): void {
    this.snap();
    this.state = 'fin';
    this.how = como;
    this.cur.set(this.fig[como]);
    this.mark();
  }

  idle(): void {
    this.w = this.goal = 0;
    this.state = 'espera';
    this.plan = null;
    this.viaje = null;
    this.vuelo = this.giro = 0;
  }

  on(): void {
    this.goal = 1;
  }

  /** Suelta el cuerpo (corre a fildear o reacciona con su clip), parado donde quedo. */
  off(): void {
    if (this.goal === 0) return;
    if (this.state === 'envio') this.caer();
    this.goal = 0;
    this.viaje = null;
  }

  /** El dedo del jugador lleva la pierna. */
  halar(plan: Envio, k: number): void {
    if (this.plan !== plan || this.state !== 'tiron') {
      this.empezar(plan);
      this.state = 'tiron';
      this.tau = plan.tiron(0);
      this.tauV = 0;
      this.go(0.34);
    }
    this.tiro = k;
  }

  /** Por donde va el cuerpo en el envio: con eso se sabe cuanto falta. */
  get avance(): number {
    return this.tau;
  }

  /** Arranca el envio. Desde aqui manda el reloj de la jugada. */
  tirar(plan: Envio): void {
    if (this.state !== 'tiron' || this.plan !== plan) {
      this.empezar(plan);
      this.go(CUADRA + 0.1);
    }
    this.state = 'envio';
    this.x = -9;
  }

  private empezar(plan: Envio): void {
    this.plan = plan;
    this.viaje = null;
    this.vuelo = this.giro = 0;
    this.moneda = -1;
    if (this.w < 0.05) this.cur.set(this.fig.mira);
    this.on();
    // Si todavia venia caminando, la raiz se va a la raya y el paso cubre lo que falte.
    const root = this.r.root;
    const k = this.s * root.scale.x;
    const a = root.rotation.y;
    const wx = (this.raya.x - root.position.x) / k;
    const wz = (this.raya.z - root.position.z) / k;
    if (Math.hypot(wx, wz) > 0.005) this.mudar(wx * Math.cos(a) - wz * Math.sin(a), wz * Math.cos(a) + wx * Math.sin(a));
    root.rotation.y = 0;
    // Con este cuerpo, donde quedaria la chapa al soltar y cuanto falta para el punto.
    this.ajuste.set(0, 0, 0);
    const p = plan.pose(0, new Float64Array(CANALES_P));
    const t = this.llevar(p, V());
    const cap = this.chapa.clone().applyQuaternion(q4(p, CH.manR)).add(t.sh.R).addScaledVector(v3(p, CH.munR), this.arm[0] + this.arm[1]);
    this.ajuste.set(plan.salida.x, plan.salida.y, plan.salida.z - FIELD.rubberZ).sub(cap);
    if (this.ajuste.length() > 0.3) this.ajuste.setLength(0.3);
  }

  /** El reloj de la jugada, en segundos respecto a soltar. */
  reloj(x: number): void {
    this.x = Math.max(this.x, x);
    this.alDia = true;
  }

  /** Que hace al terminar de caer. */
  remate(como: 'mira' | 'rodillas' | 'celebra' | 'lamenta', dur = 0.55): void {
    if (this.state !== 'fin') {
      if (this.state === 'envio') this.luego = como;
      return;
    }
    this.how = como;
    this.go(dur);
  }

  /** Camina de espaldas hasta la raya. Devuelve cuanto tarda. */
  volver(meta: THREE.Vector3): number {
    const root = this.r.root;
    const d = Math.hypot(meta.x - root.position.x, meta.z - root.position.z);
    this.meta.copy(meta);
    this.plan = null;
    if (this.w < 0.05) {
      this.cur.set(this.fig.mira);
      this.vel.fill(0);
    }
    this.on();
    if (d < 0.08) {
      if (this.state !== 'espera') {
        this.state = 'espera';
        this.how = Math.random() < 0.6 ? 'manos' : 'suelto';
        this.cambio = 2 + Math.random() * 2;
        this.go(0.6);
      }
      return 0.6;
    }
    if (this.state === 'vuelve' && this.viaje) return this.viaje.dur - this.viaje.t + 0.3;
    this.state = 'vuelve';
    this.how = 'manos';
    this.viaje = { desde: root.position.clone(), t: 0, dur: d / 1.15 + 0.5 };
    this.pie = null;
    this.go(0.5);
    return this.viaje.dur + 0.3;
  }

  // -------------------------------------------------------------- cuadro

  step(dt: number): void {
    this.time += dt;
    this.sinceFrom += dt;
    this.w += (this.goal - this.w) * (1 - Math.exp(-dt * (this.goal > this.w ? 9 : 7)));
    if (Math.abs(this.goal - this.w) < 0.002) this.w = this.goal;
    if (!this.legs || (this.w === 0 && this.goal === 0)) return;
    this.before.set(this.cur);
    this.t = Math.min(1, this.t + dt / this.dur);
    const to = this.to;
    if (this.state === 'envio' && this.plan) {
      // Si la jugada ya se detuvo, el cuerpo termina de caer por su cuenta.
      if (!this.alDia && this.x > -8) this.x += dt;
      this.alDia = false;
      this.plan.pose(this.x, to);
      this.tau = this.plan.tau(this.x);
      this.vida(to, this.x < -0.5 ? 0.35 : 0);
      if (this.t < 1) this.cruzar(to, this.t, 'R');
      else this.cur.set(to);
      if (this.x > this.plan.fin) this.caer();
    } else if (this.state === 'tiron' && this.plan) {
      // La pierna sigue al dedo con peso, no pegada.
      const goal = this.plan.tiron(this.tiro);
      this.tauV += ((goal - this.tau) * 95 - this.tauV * 17) * dt;
      this.tau = clamp(this.tau + this.tauV * dt, this.plan.e[0], this.plan.e[2] + 0.02);
      this.plan.enTau(this.tau, to);
      this.vida(to, 0.4);
      if (this.t < 1) this.cruzar(to, this.t, 'R');
      else this.cur.set(to);
    } else if (this.state === 'vuelve') this.caminar(dt);
    else {
      if (this.state === 'espera') this.esperar(dt);
      to.set(this.fig[this.how]);
      this.vida(to, 1);
      this.gestos(to);
      if (this.t < 1) this.cruzar(to, this.t, this.state === 'fin' ? 'R' : 'L');
      else this.cur.set(to);
    }
    this.medir(this.before, dt);
  }

  /** Ya solto y se acabo lo capturado: el pie de atras cae y se endereza. */
  private caer(): void {
    const D = v3(this.cur, CH.pieL).sub(v3(this.fig[this.luego], CH.pieL));
    this.mudar(D.x, D.z);
    this.state = 'fin';
    this.how = this.luego;
    this.luego = 'mira';
    this.plan = null;
    this.go(0.82);
  }

  /** Muda la raiz a otro sitio sin que el cuerpo se mueva en el mundo. */
  private mudar(x: number, z: number): void {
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

  /** Mientras espera cambia de postura cada tanto. */
  private esperar(dt: number): void {
    this.cambio -= dt;
    if (this.cambio <= 0 && this.moneda < 0) {
      const o: Parada[] = (['busca', 'manos', 'suelto'] as Parada[]).filter((k) => k !== this.how);
      this.how = o[Math.floor(Math.random() * o.length)];
      this.cambio = 2.4 + Math.random() * 2.6;
      this.go(0.62);
      this.proxMoneda = 0.8 + Math.random() * 0.6;
    }
    // La chapa al aire, como moneda.
    if (this.how === 'suelto' && this.t >= 1) {
      this.proxMoneda -= dt;
      if (this.moneda < 0 && this.proxMoneda <= 0) this.moneda = 0;
    }
    if (this.moneda >= 0) {
      this.moneda += dt;
      const T = 0.46;
      const u = (this.moneda - 0.12) / T;
      this.vuelo = u > 0 && u < 1 ? 4 * 0.255 * u * (1 - u) : 0;
      this.giro = clamp(u, 0, 1) * Math.PI * 6;
      if (this.moneda > T + 0.3) {
        this.moneda = -1;
        this.vuelo = this.giro = 0;
        this.proxMoneda = Math.random() < 0.6 ? 0.15 : 1.2 + Math.random();
      }
    }
  }

  /** La mano que lanza la moneda baja, empuja y recibe. */
  private gestos(p: Float64Array): void {
    if (this.moneda >= 0) {
      const m = this.moneda;
      const y = m < 0.07 ? -0.05 * smooth(m / 0.07) : m < 0.14 ? -0.05 + 0.13 * smooth((m - 0.07) / 0.07) : 0.08 * (1 - smooth((m - 0.14) / 0.2)) - 0.045 * Math.exp(-(((m - 0.62) / 0.07) ** 2));
      p[CH.munR + 1] += y;
    }
    if (this.state === 'espera' && this.how === 'manos') {
      const k = Math.sin(this.time * 5.2) * smooth(this.t);
      p[CH.munR] += k * 0.016;
      p[CH.munR + 2] += Math.cos(this.time * 5.2) * 0.012;
      put4(p, CH.manR, q4(p, CH.manR).multiply(Q().setFromAxisAngle(V(1, 0, 0), k * 0.14)));
    }
  }

  /** Nadie esta quieto. */
  private vida(p: Float64Array, calm: number): void {
    if (calm <= 0) return;
    const T = this.time;
    const dx = (Math.sin(T * 1.7) * 0.01 + Math.sin(T * 0.77 + 1) * 0.011) * calm;
    const dy = Math.sin(T * 3.4 + 0.6) * 0.003 * calm;
    const dz = Math.sin(T * 1.13 + 2) * 0.006 * calm;
    for (const [c, k] of [[CH.hip, 1], [CH.mid, 1.3]] as [number, number][]) {
      p[c] += dx * k;
      p[c + 1] += dy * k;
      p[c + 2] += dz * k;
    }
    put4(p, CH.tor, Q().setFromAxisAngle(UP, Math.sin(T * 1.03) * 0.03 * calm).multiply(q4(p, CH.tor)));
    const br = Math.sin(T * 1.6);
    for (const c of [CH.homL, CH.homR]) p[c + 1] += br * 0.004;
    p[CH.munL + 2] += Math.sin(T * 1.31 + 1) * 0.012 * calm;
  }

  /** De espaldas y a pasos: el pie apoyado se queda clavado en el piso. */
  private caminar(dt: number): void {
    const v = this.viaje!;
    const root = this.r.root;
    const k = this.s * root.scale.x;
    const x0 = root.position.x;
    const z0 = root.position.z;
    v.t = Math.min(v.dur, v.t + dt);
    const u = smooth(v.t / v.dur);
    root.position.x = v.desde.x + (this.meta.x - v.desde.x) * u;
    root.position.z = v.desde.z + (this.meta.z - v.desde.z) * u;
    root.rotation.y = Math.atan2(Math.sin(root.rotation.y), Math.cos(root.rotation.y)) * Math.exp(-dt * 5);
    const a = root.rotation.y;
    const wx = (root.position.x - x0) / k;
    const wz = (root.position.z - z0) / k;
    const mx = wx * Math.cos(a) - wz * Math.sin(a);
    const mz = wz * Math.cos(a) + wx * Math.sin(a);
    const sp = dt > 1e-5 ? Math.hypot(mx, mz) / dt : 0;
    const p = this.to;
    p.set(this.fig[v.t < v.dur * 0.55 ? 'mira' : 'manos']);
    this.vida(p, 0.6);
    // El cuerpo se funde aparte; los pies van a lo suyo.
    const f = this.fig.manos;
    const feet = { L: v3(this.cur, CH.pieL), R: v3(this.cur, CH.pieR) };
    for (const s of ['L', 'R'] as const) {
      const c = s === 'L' ? CH.pieL : CH.pieR;
      const g = s === 'L' ? CH.girL : CH.girR;
      const home = v3(f, c);
      if (this.pie === s) {
        const T = 0.3;
        this.pieK = Math.min(1, this.pieK + dt / T);
        const e = smooth(this.pieK);
        const goal = home.clone().add(V((mx / Math.max(dt, 1e-5)) * 0.16, 0, (mz / Math.max(dt, 1e-5)) * 0.16));
        feet[s].set(this.pieDe.x + (goal.x - this.pieDe.x) * e, Math.sin(Math.PI * e) * 0.06 + this.pieDe.y * (1 - e), this.pieDe.z + (goal.z - this.pieDe.z) * e);
        if (this.pieK >= 1) {
          this.ultimo = s;
          this.pie = null;
        }
      } else {
        feet[s].x -= mx;
        feet[s].z -= mz;
        feet[s].y = Math.max(0, feet[s].y - dt * 1.2);
      }
      put3(p, c, feet[s]);
      p[g] = this.cur[g] + (f[g] - this.cur[g]) * (1 - Math.exp(-dt * 6));
      p[g + 1] = this.pie === s ? Math.sin(Math.PI * this.pieK) * 0.3 : this.cur[g + 1] * Math.exp(-dt * 14);
      p[g + 2] = this.cur[g + 2] * Math.exp(-dt * 10);
    }
    if (!this.pie) {
      const otro = this.ultimo === 'L' ? 'R' : 'L';
      const lejos = (s: 'L' | 'R'): number => feet[s].distanceTo(v3(f, s === 'L' ? CH.pieL : CH.pieR));
      const cual = sp > 0.12 ? otro : lejos('L') > 0.03 ? 'L' : lejos('R') > 0.03 ? 'R' : null;
      if (cual) {
        this.pie = cual;
        this.pieK = 0;
        this.pieDe.copy(feet[cual]);
      } else if (v.t >= v.dur) {
        // Llego: se queda esperando.
        this.state = 'espera';
        this.how = 'manos';
        this.viaje = null;
        this.cambio = 1.4 + Math.random() * 2;
        this.go(0.45);
      }
    }
    const cx = (feet.L.x + feet.R.x) / 2;
    const cz = (feet.L.z + feet.R.z) / 2;
    const load = this.pie ? Math.sin(Math.PI * this.pieK) * (this.pie === 'L' ? -1 : 1) : 0;
    p[CH.hip] = p[CH.mid] = cx + load * 0.045;
    p[CH.hip + 2] += cz * 0.8;
    p[CH.mid + 2] += cz * 0.8;
    p[CH.hip + 1] += -0.012 + Math.abs(load) * 0.018;
    const sw = this.pie ? Math.cos(Math.PI * this.pieK) * (this.pie === 'L' ? 1 : -1) * clamp(sp / 1.2, 0, 1) : 0;
    p[CH.munL + 2] += sw * 0.09;
    p[CH.munR + 2] -= sw * 0.09;
    // Lo de arriba persigue con suavidad, los pies ya estan puestos.
    const e = 1 - Math.exp(-dt * 7);
    const pies = [CH.pieL, CH.girL, CH.pieR, CH.girR].map((c) => v3(p, c));
    for (let c = 0; c < CANALES_P; c++) {
      let d = p[c] - this.cur[c];
      for (const q of [CH.pel, CH.tor, CH.cab, CH.manL, CH.manR]) if (c >= q && c < q + 4 && this.cur[q] * p[q] + this.cur[q + 1] * p[q + 1] + this.cur[q + 2] * p[q + 2] + this.cur[q + 3] * p[q + 3] < 0) d = -p[c] - this.cur[c];
      this.cur[c] += d * e;
    }
    normalizar(this.cur);
    [CH.pieL, CH.girL, CH.pieR, CH.girR].forEach((c, i) => put3(this.cur, c, pies[i]));
  }

  // -------------------------------------------------------------- cuerpo

  /** Los hombros van donde iban los del profesional, sin mover la cadera. */
  private llevar(p: Float64Array, shift: THREE.Vector3): Tronco {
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
    return this.reach(p, shift, extra);
  }

  /** Cuanto se corrige la mano para que la chapa salga del punto exacto. */
  private get corrige(): number {
    if (this.state !== 'envio' || !this.plan) return 0;
    return smooth((this.x + 0.17) / 0.15) * (1 - smooth((this.x - 0.015) / 0.16));
  }

  protected follow(p: Float64Array): Tronco {
    this.seguir = this.corrige;
    this.tronco = this.llevar(p, this.ajuste.clone().multiplyScalar(0.35 * this.seguir));
    return this.tronco;
  }

  // --------------------------------------------------------------- brazos

  /** Donde va cada muneca, en mundo. `hombro` es el del esqueleto, en mundo. */
  muneca(side: 'L' | 'R', hombro: THREE.Vector3, out: THREE.Vector3): void {
    const m = this.r.root.matrixWorld;
    const k = this.r.root.scale.x;
    const p = this.cur;
    const rel = v3(p, side === 'L' ? CH.munL : CH.munR).multiplyScalar(this.arm[0] + this.arm[1]);
    if (side === 'R' && this.seguir > 0) rel.addScaledVector(this.ajuste, 0.65 * this.seguir);
    // Con las manos juntas manda la distancia entre ellas, no la de cada hombro.
    if (this.plan && this.tronco) {
      const w = munecas(p, this.plan.cuerpo);
      const d = Math.hypot(w.L[0] - w.R[0], w.L[1] - w.R[1], w.L[2] - w.R[2]);
      const c = (1 - smooth((d - 0.2) / 0.22)) * smooth(this.t);
      if (c > 0) {
        const q = side === 'L' ? w.L : w.R;
        const j = V(q[0], q[1], q[2]).sub(v3(p, CH.mid)).multiplyScalar(this.s).add(this.tronco.mid).sub(this.tronco.sh[side]);
        rel.lerp(j, c);
      }
    }
    const l = rel.length();
    out.copy(rel).transformDirection(m).multiplyScalar(l * k).add(hombro);
  }

  mano(side: 'L' | 'R', fingers: THREE.Vector3, palm: THREE.Vector3): void {
    const q = q4(this.cur, side === 'L' ? CH.manL : CH.manR);
    this.world(fingers.set(1, 0, 0).applyQuaternion(q));
    this.world(palm.set(0, 0, side === 'L' ? -1 : 1).applyQuaternion(q));
  }

  /** Puno cerrado: celebra. */
  get puno(): boolean {
    return this.state === 'fin' && this.how === 'celebra';
  }

  /** Se esta mirando las manos en vez del home. */
  get distraido(): boolean {
    return this.state === 'espera' && this.how === 'manos' && this.t > 0.4 && Math.sin(this.time * 0.9) > -0.2;
  }
}
