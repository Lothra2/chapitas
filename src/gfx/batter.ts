// El cuerpo del bateador, de los pies a la cabeza.
//
// La guardia, la carga, el paso, el swing y el final son movimiento capturado a
// bateadores profesionales (ver sim/bateo.ts), uno distinto por personaje. Aqui
// se le pone ese movimiento a un cuerpo con otras medidas y se amarra a la
// jugada: el reloj de la carga lo marca el pitcheo, el palo lo manda la
// simulacion y el cuerpo entero va a buscarlo, asi que las manos nunca se
// despegan aunque la chapa venga por las rodillas.
//
// Espacio del modelo: +Z hacia el plato, +X hacia el pitcher, +Y arriba.

import * as THREE from 'three/webgpu';
import type { BatPose } from '../sim/swing';
import { CANALES, CH, Estilo, Tabla, leer, mezclar, normalizar, tabla } from '../sim/bateo';
import { Cuerpo, DEG, Q, RigBones, Tronco, UP, V, clamp, put3, put4, q4, smooth, v3 } from './cuerpo';

/** Del pomo al centro de las dos manos. */
const HANDS = 0.115;
/** Hasta donde llega la carga si nadie manda a hacer swing. */
const ESPERA = -0.15;
/** Paso del swing capturado mientras carga, respecto al reloj del juego. */
const RITMO = 0.79;
const LOWER: [number, number][] = [
  [CH.hip, CH.tor],
  [CH.rodL, CH.codL],
];

export type RigState = 'descanso' | 'guardia' | 'carga' | 'swing' | 'fin';

/** Marco de una mano a partir de hacia donde mira la palma y del palo que agarra. */
function handQ(side: 'L' | 'R', palm: THREE.Vector3, stick: THREE.Vector3): THREE.Quaternion {
  const S = side === 'L' ? -1 : 1;
  const a = stick.clone().normalize().negate();
  const p = palm.clone().addScaledVector(a, -palm.dot(a)).normalize();
  const c = p.clone().multiplyScalar(S);
  const f = V().crossVectors(a, c);
  return Q().setFromRotationMatrix(new THREE.Matrix4().makeBasis(f, a, c));
}

export class BatterRig extends Cuerpo {
  state: RigState = 'descanso';
  phi = 0;
  private T: Tabla = tabla('chamo');
  private reposo = { hombro: new Float64Array(CANALES), piso: new Float64Array(CANALES) };
  private how: 'hombro' | 'piso' = 'hombro';
  private tmp = new Float64Array(CANALES);
  private tmp2 = new Float64Array(CANALES);
  private t = 1;
  private dur = 1;
  private tau = -1.2;
  private armed = false;
  private offLow = 0;
  private knobOff = V();
  private dirOff = Q();
  /** Donde estaban las manos del profesional en este instante. */
  private stickRef = V();
  private time = Math.random() * 20;
  private tap = 0;
  private sched: number | null = null;
  readonly knob = V();
  readonly dir = V(0, 1, 0);
  /** El palo paso y no toco nada. */
  fallo = false;
  /** Cuanto lleva parado en el final del swing. */
  private finT = 0;
  /** Se llama cuando la punta toca el piso mientras espera. */
  onTap: (() => void) | null = null;

  /** Hay que crearlo con el esqueleto en reposo y la raiz en el origen. */
  constructor(r: RigBones) {
    super(r, CANALES);
    if (!this.legs) return;
    this.estilo('chamo');
    this.snap('descanso');
    this.w = this.goal = 0;
  }

  /** De quien aprendio a batear. */
  estilo(e: Estilo): void {
    this.T = tabla(e);
    this.buildRest();
  }

  /**
   * Entre pitcheos, de pie y suelto. Dos formas: el palo recostado del hombro de
   * atras, o abajo con la punta tocando el piso. Los pies son los mismos de su
   * guardia, un poco mas juntos.
   */
  private buildRest(): void {
    const e = (yaw: number, fwd: number, side: number): THREE.Quaternion => Q().setFromEuler(new THREE.Euler(fwd * DEG, yaw * DEG, -side * DEG, 'YXZ'));
    for (const how of ['hombro', 'piso'] as const) {
      const p = this.reposo[how];
      const floor = how === 'piso';
      leer(this.T, this.T.t0, p);
      const cx = (p[CH.pieL] + p[CH.pieR]) / 2;
      const cz = (p[CH.pieL + 2] + p[CH.pieR + 2]) / 2;
      for (const c of [CH.pieL, CH.pieR]) {
        p[c] = cx + clamp(p[c] - cx, -0.24, 0.24) * 0.92;
        p[c + 1] = 0;
        p[c + 2] = cz + (p[c + 2] - cz) * 0.6;
      }
      p[CH.girL] = 26 * DEG;
      p[CH.girR] = -8 * DEG;
      for (const c of [CH.girL, CH.girR]) p[c + 1] = p[c + 2] = 0;
      put3(p, CH.hip, V(cx - (floor ? 0.01 : 0.045), floor ? 0.89 : 0.905, cz - (floor ? 0.09 : 0.04)));
      put4(p, CH.pel, floor ? e(14, 6, 1) : e(16, 0, 3));
      put4(p, CH.tor, floor ? e(12, 20, 0) : e(12, 3, -3));
      put4(p, CH.cab, e(62, floor ? 4 : 0, 0));
      for (const c of [CH.homL, CH.homR]) put3(p, c, V(0, -0.012, 0.02));
      put3(p, CH.rodL, V(0.42, 0, 0.9).normalize());
      put3(p, CH.rodR, V(-0.12, 0, 0.99).normalize());
      // Donde quedan los hombros de este cuerpo, para apoyar ahi el palo.
      const sh = this.legs ? this.torso(p, V(), Q()).mid.divideScalar(this.s) : V(cx, 1.38, cz);
      put3(p, CH.mid, sh);
      const h = floor ? V(cx + 0.01, 0.87, sh.z + 0.28) : V(sh.x - 0.12, sh.y - 0.045, sh.z + 0.25);
      const d = floor ? V(0.26, -0.84, 0.4) : V(sh.x - 0.2, sh.y + 0.08, sh.z - 0.03).sub(h);
      d.normalize();
      put3(p, CH.pal, h);
      put3(p, CH.dir, d);
      put3(p, CH.codL, floor ? V(0.8, -0.45, -0.3).normalize() : V(0.4, -0.92, 0.05).normalize());
      put3(p, CH.codR, floor ? V(-0.8, -0.45, -0.3).normalize() : V(-0.42, -0.9, -0.05).normalize());
      p[CH.dos] = 1;
      this.easyHands(p, h, d);
    }
  }

  /**
   * Con que giro sobre el palo quedan mas comodas las dos munecas. Las palmas
   * siempre se miran entre si: es un solo giro para las dos manos.
   */
  private easyHands(p: Float64Array, hands: THREE.Vector3, d: THREE.Vector3): void {
    if (!this.legs) return;
    const s = this.s;
    const t = this.torso(p, V(), Q());
    const e1 = V().crossVectors(UP, d).normalize();
    const e2 = V().crossVectors(d, e1);
    let best = Infinity;
    // La palma de abajo mira hacia atras, como en cualquier bateador derecho.
    const back = Math.atan2(-e2.x, -e1.x) / DEG;
    for (let k = 0; k < 45; k++) {
      const deg = back - 42 + 6 * (k % 15);
      const at = (x: number): THREE.Vector3 => e1.clone().multiplyScalar(Math.cos(x * DEG)).addScaledVector(e2, Math.sin(x * DEG));
      const q = { L: handQ('L', at(deg), d), R: handQ('R', at(deg + 170 + 18 * Math.floor(k / 15)), d) };
      let c = 0;
      for (const side of ['L', 'R'] as const) {
        const S = t.sh[side];
        const f = V(1, 0, 0).applyQuaternion(q[side]);
        const W = hands.clone().multiplyScalar(s).addScaledVector(d, side === 'L' ? -0.042 : 0.042).addScaledVector(f, -0.1);
        const [l1, l2] = this.arm;
        const dir = W.clone().sub(S);
        const D = dir.length();
        dir.divideScalar(D);
        const r = clamp(D, Math.abs(l1 - l2) + 0.02, (l1 + l2) * 0.995);
        const a = (l1 * l1 - l2 * l2 + r * r) / (2 * r);
        const pole = v3(p, side === 'L' ? CH.codL : CH.codR);
        pole.addScaledVector(dir, -pole.dot(dir)).normalize();
        const E = S.clone().addScaledVector(dir, a).addScaledVector(pole, Math.sqrt(Math.max(0, l1 * l1 - a * a)));
        const u = W.clone().sub(E).normalize();
        // La diagonal del palo en la mano absorbe lo que pueda.
        const across = u.dot(f);
        const sl = clamp(30 * DEG + 0.55 * (Math.atan2(u.dot(d), Math.max(0.05, across)) - 30 * DEG), 12 * DEG, 55 * DEG);
        const ff = f.clone().multiplyScalar(Math.cos(sl)).addScaledVector(d, Math.sin(sl));
        c += u.angleTo(ff) ** 2 + (Math.max(0, D - r) * 12) ** 2;
      }
      if (c < best) {
        best = c;
        put4(p, CH.manL, q.L);
        put4(p, CH.manR, q.R);
      }
    }
  }

  // ------------------------------------------------------------ estados

  private go(dur: number): void {
    this.mark();
    this.t = 0;
    this.dur = Math.max(0.01, dur);
  }

  /** Entre pitcheos: el palo al hombro, o abajo tocando el piso con la punta. */
  rest(dur = 0.7, how: 'hombro' | 'piso' = 'hombro'): void {
    if (this.state === 'descanso' && this.how === how) return;
    this.state = 'descanso';
    this.how = how;
    this.sched = null;
    this.go(dur);
    this.tap = dur + 0.4 + Math.random() * 1.2;
  }

  /** En guardia, listo para lo que venga. */
  ready(dur = 0.55): void {
    if (this.state === 'guardia' || this.state === 'carga' || this.state === 'swing') return;
    this.state = 'guardia';
    this.tau = this.T.t0;
    this.go(dur);
  }

  /** Cuanto falta para que la chapa llegue al plato. Con eso carga y da el paso solo. */
  track(left: number): void {
    if (this.state === 'swing') return;
    this.sched = left;
    if (this.state === 'guardia' && this.want(left) > this.tau) this.state = 'carga';
  }

  /** Instante del swing capturado que toca cuando faltan `left` segundos. */
  private want(left: number): number {
    const x = -0.118 - (left - 0.15) * RITMO;
    // Se acerca al punto de disparo y ahi se aguanta.
    const a = ESPERA - 0.1;
    return x < a ? x : a + 0.1 * (1 - Math.exp(-(x - a) / 0.1));
  }

  /** Arranca el swing. pose = la del palo en la simulacion en este instante. */
  swing(pose: BatPose, tau: number): void {
    if (this.state === 'swing') return;
    // Lo que falte por acomodar se absorbe en la primera mitad del swing.
    this.stickWorld(this.cur, this.knob, this.dir);
    this.knobOff.set(this.knob.x - pose.knob.x, this.knob.y - pose.knob.y, this.knob.z - pose.knob.z);
    this.dirOff.setFromUnitVectors(V(pose.dir.x, pose.dir.y, pose.dir.z).normalize(), this.dir);
    this.armed = (this.state === 'carga' || this.state === 'guardia') && this.t > 0.97;
    this.offLow = this.armed ? Math.min(0, this.tau - tau) : 0;
    this.mark();
    if (this.armed) {
      // Lo poco que se aparta de la captura (el meneo, la respiracion) se va fundiendo.
      leer(this.T, tau + this.offLow, this.tmp);
      for (let c = 0; c < CANALES; c++) this.from[c] = this.cur[c] - this.tmp[c];
    }
    this.state = 'swing';
    this.phi = 0;
    this.fallo = false;
  }

  /** Vuelve a agarrar el palo desde donde este, sin que salte. */
  take(knob: THREE.Vector3, dir: THREE.Vector3): void {
    this.cur.set(this.reposo.hombro);
    this.readStick(knob, dir);
    this.vel.fill(0);
    this.state = 'fin';
    this.finT = -1e9; // el que lo toma dice cuando seguir
    this.mark();
    this.t = 1;
  }

  /** Apaga la postura de una vez: este personaje ya no batea. */
  idle(): void {
    this.w = this.goal = 0;
    this.state = 'descanso';
  }

  /** Suelta la postura (corre, celebra o lamenta con su clip). */
  off(): void {
    this.goal = 0;
  }

  on(): void {
    this.goal = 1;
  }

  /** De golpe, sin transicion: para cortes de camara y cambios de bateador. */
  snap(state: 'descanso' | 'guardia', how: 'hombro' | 'piso' = 'hombro'): void {
    this.state = state;
    this.how = how;
    this.tau = this.T.t0;
    this.sched = null;
    if (state === 'descanso') this.cur.set(this.reposo[how]);
    else leer(this.T, this.tau, this.cur);
    this.vel.fill(0);
    this.mark();
    this.t = 1;
    this.w = this.goal = 1;
  }

  // ---------------------------------------------------------------- palo

  private stickWorld(p: Float64Array, knob: THREE.Vector3, dir: THREE.Vector3): void {
    const m = this.r.root.matrixWorld;
    // El palo vive en metros del juego: no se encoge con el cuerpo.
    dir.copy(v3(p, CH.dir)).transformDirection(m);
    knob.copy(v3(p, CH.pal)).applyMatrix4(m).addScaledVector(dir, -HANDS);
  }

  private readStick(knob: THREE.Vector3, dir: THREE.Vector3): void {
    const inv = this.r.root.matrixWorld.clone().invert();
    put3(this.cur, CH.pal, knob.clone().addScaledVector(dir, HANDS).applyMatrix4(inv));
    put3(this.cur, CH.dir, dir.clone().transformDirection(inv));
  }

  // -------------------------------------------------------------- cuadro

  /**
   * Avanza la postura. Si hay swing, pose, tau y phi vienen de la simulacion.
   * Deja en knob y dir donde va el palo.
   */
  step(dt: number, swing: { pose: BatPose; tau: number; phi: number } | null): void {
    this.time += dt;
    this.sinceFrom += dt;
    this.w += (this.goal - this.w) * (1 - Math.exp(-dt * (this.goal > this.w ? 10 : 7)));
    if (Math.abs(this.goal - this.w) < 0.002) this.w = this.goal;
    const before = this.tmp2;
    before.set(this.cur);

    if (this.state === 'swing' && swing) this.stepSwing(swing);
    else {
      if (this.state === 'swing') {
        // Se queda en la pose final hasta que le digan otra cosa.
        this.state = 'fin';
        this.finT = 0;
        this.mark();
        this.t = 1;
      }
      // Nadie se queda de estatua: el que abanico se recoge de una vez, el que le
      // dio se queda viendola un momento y despues baja el palo.
      this.finT += dt;
      if (this.state === 'fin' && this.finT > (this.fallo ? 0.1 : 0.5)) this.rest(this.fallo ? 1.05 : 1.25, this.fallo ? 'hombro' : 'piso');
      this.stepIdle(dt);
    }
    const abajo = this.fallo && ((this.state === 'swing' && this.phi > 1.1) || this.state === 'fin' || (this.state === 'descanso' && this.t < 0.45)) ? 1 : 0;
    this.agacha += (abajo - this.agacha) * (1 - Math.exp(-dt * (abajo ? 9 : 4)));
    if (this.agacha < 0.002) this.agacha = 0;
    this.medir(before, dt);
  }

  private stepSwing(swing: { pose: BatPose; tau: number; phi: number }): void {
    this.phi = swing.phi;
    const p = this.tmp;
    // El tronco se pone al dia antes que las piernas: el pie que venia en el aire
    // alcanza a caer.
    const kUp = 1 - smooth(this.phi / 0.55);
    const kLo = 1 - smooth(this.phi / 0.95);
    this.tau = swing.tau + this.offLow * kUp;
    leer(this.T, this.tau, p);
    if (this.offLow < 0 && kLo > 0) for (const [a, b] of LOWER) leer(this.T, swing.tau + this.offLow * kLo, p, a, b);
    const k0 = 1 - smooth(this.phi / 0.6);
    if (k0 > 0) {
      if (this.armed) {
        for (let c = 0; c < CANALES; c++) p[c] += this.from[c] * k0;
        normalizar(p);
      } else mezclar(this.from, p, 1 - k0, p); // lo agarraron a medio armar
    }
    this.cur.set(p);
    this.knob.set(swing.pose.knob.x, swing.pose.knob.y, swing.pose.knob.z);
    this.dir.set(swing.pose.dir.x, swing.pose.dir.y, swing.pose.dir.z);
    const k = 1 - smooth(this.phi / 0.45);
    if (k > 0) {
      this.knob.addScaledVector(this.knobOff, k);
      this.dir.applyQuaternion(Q().slerp(this.dirOff, k)).normalize();
    }
    // La tabla dice donde iban las manos; el palo de verdad dice donde estan. La
    // diferencia la usa apply() para llevar el cuerpo.
    this.stickRef.copy(v3(p, CH.pal));
    this.readStick(this.knob, this.dir);
  }

  private stepIdle(dt: number): void {
    const T = this.time;
    this.t = Math.min(1, this.t + dt / this.dur);
    const u = smooth(this.t);
    const to = this.tmp;
    if (this.state === 'fin') to.set(this.from);
    else if (this.state === 'descanso') to.set(this.reposo[this.how]);
    else {
      if (this.state === 'carga' && this.sched !== null) this.tau += clamp(this.want(this.sched) - this.tau, 0, dt * 2.4);
      // En guardia se mece adelante y atras por su propio movimiento.
      else this.tau = this.T.t0 + 0.11 + 0.1 * Math.sin(T * 1.25);
      leer(this.T, this.tau, to);
    }
    this.life(to, T, dt);
    if (this.t < 1 || this.state === 'fin') {
      if (this.state === 'fin') {
        const slide = this.inercia();
        for (let c = 0; c < CANALES; c++) to[c] += this.fromVel[c] * slide;
        normalizar(to);
        this.cur.set(to);
      } else {
        this.cruzar(to, this.t);
        this.swingStickAround(this.from, to, u);
      }
    } else this.cur.set(to);
    this.stickRef.copy(v3(this.cur, CH.pal));
    this.stickWorld(this.cur, this.knob, this.dir);
  }

  /** Si el palo tiene que dar media vuelta pasa por delante del cuerpo, nunca a traves. */
  private swingStickAround(f: Float64Array, to: Float64Array, u: number): void {
    const a = v3(f, CH.dir).normalize();
    const b = v3(to, CH.dir).normalize();
    const d = V();
    if (a.angleTo(b) > 1.75) {
      const via = V(0.35, -0.2, 0.92).normalize();
      if (u < 0.5) slerpDir(a, via, smooth(u * 2) * 0.5 + u, d);
      else slerpDir(via, b, 1 - (smooth((1 - u) * 2) * 0.5 + (1 - u)), d);
      const k = Math.sin(Math.PI * u);
      this.cur[CH.pal + 2] += k * 0.16;
      this.cur[CH.pal + 1] += k * 0.05;
    } else slerpDir(a, b, u, d);
    put3(this.cur, CH.dir, d);
  }

  /** Nadie esta quieto: peso de un pie al otro, respiracion, el meneo del palo. */
  private life(p: Float64Array, T: number, dt: number): void {
    const calm = this.state === 'descanso' ? 1 : this.state === 'guardia' ? 0.7 : this.state === 'fin' ? 0.5 : 0.12;
    const dx = (Math.sin(T * 1.9) * 0.011 + Math.sin(T * 0.83 + 1) * 0.01) * calm;
    const dy = (Math.sin(T * 3.8 + 0.6) * 0.003 - Math.abs(Math.sin(T * 0.95)) * 0.004) * calm;
    const dz = Math.sin(T * 1.27 + 2) * 0.005 * calm;
    for (const [c, k] of [[CH.hip, 1], [CH.mid, 1.25], [CH.pal, 1.1]] as [number, number][]) {
      p[c] += dx * k;
      p[c + 1] += dy * k;
      p[c + 2] += dz * k;
    }
    const turn = Q().setFromAxisAngle(UP, Math.sin(T * 1.13) * 0.035 * calm);
    put4(p, CH.tor, turn.clone().multiply(q4(p, CH.tor)));
    const br = Math.sin(T * 1.6);
    for (const c of [CH.homL, CH.homR]) p[c + 1] += br * 0.004;
    if (this.state === 'guardia' || this.state === 'carga') {
      // El meneo: circulitos con la punta, cada tanto uno grande.
      const big = Math.pow(Math.max(0, Math.sin(T * 0.62)), 6);
      const amp = this.state === 'guardia' ? (0.05 + 0.13 * big) * smooth(this.t) : 0.02;
      const d = v3(p, CH.dir);
      const e1 = V().crossVectors(UP, d);
      if (e1.lengthSq() < 1e-4) e1.set(1, 0, 0);
      e1.normalize();
      const e2 = V().crossVectors(d, e1);
      d.addScaledVector(e1, Math.sin(T * 4.4) * amp).addScaledVector(e2, Math.cos(T * 4.4) * amp * 0.8).normalize();
      put3(p, CH.dir, d);
      p[CH.pal] += Math.sin(T * 4.4 + 1.2) * amp * 0.09;
      p[CH.pal + 1] += br * 0.005 + Math.sin(T * 4.4) * amp * 0.05;
      if (this.state === 'guardia') p[CH.girL + 1] += Math.max(0, Math.sin(T * 1.9 + 2.4)) * 0.12; // golpea con el talon, impaciente
    } else if (this.state === 'descanso' && this.how === 'hombro') {
      // El palo descansa en el hombro: lo rueda un poquito y lo hace rebotar.
      const k = Math.max(0, Math.sin(T * 0.9 + 0.7)) ** 8;
      const d = v3(p, CH.dir);
      d.y += k * Math.abs(Math.sin(T * 7)) * 0.05;
      d.z += Math.sin(T * 0.7) * 0.012;
      put3(p, CH.dir, d.normalize());
      p[CH.pal + 1] += br * 0.006 - k * Math.abs(Math.sin(T * 7)) * 0.012;
    } else if (this.state === 'descanso') {
      // Toquecitos con la punta en el piso.
      this.tap -= dt;
      const was = this.tap + dt;
      if ((was > 0.25 && this.tap <= 0.25) || (was > 0.01 && this.tap <= 0.01)) this.onTap?.();
      const k = this.tap < 0.5 && this.tap > 0 ? Math.sin((0.5 - this.tap) * Math.PI * 4) ** 2 : 0;
      if (this.tap <= 0) this.tap = 1.6 + Math.random() * 2.6;
      const d = v3(p, CH.dir);
      d.y += k * 0.14 + Math.sin(T * 1.7) * 0.012;
      d.x += Math.sin(T * 1.1) * 0.02;
      put3(p, CH.dir, d.normalize());
      p[CH.pal + 1] += br * 0.005;
    }
  }

  // -------------------------------------------------------------- cuerpo

  /**
   * El cuerpo va con las manos: los hombros se colocan donde estaban los del
   * profesional respecto al palo. Una parte la pone la cadera y otra la
   * inclinacion del tronco, asi los brazos conservan su forma.
   */
  protected follow(p: Float64Array): Tronco {
    const target = v3(p, CH.mid).multiplyScalar(this.s);
    // Un cuerpo mas alto o mas bajo que el palo: las manos mandan.
    const ref = this.stickRef.clone().multiplyScalar(this.s);
    const goHand = v3(p, CH.pal).sub(ref);
    target.addScaledVector(goHand, this.state === 'swing' || this.state === 'fin' ? 0.85 : 0.75);
    const shift = V();
    const extra = Q();
    let t = this.torso(p, shift, extra);
    for (let i = 0; i < 3; i++) {
      const e = target.clone().sub(t.mid);
      if (e.length() < 0.002) break;
      const axis = t.mid.clone().sub(t.joint);
      const L2 = axis.lengthSq();
      const n = axis.clone().divideScalar(Math.sqrt(L2));
      const along = e.dot(n);
      const side = e.clone().addScaledVector(n, -along);
      shift.addScaledVector(n, along * 0.8).addScaledVector(side, 0.4);
      shift.y = clamp(shift.y, -0.2 * this.s, 0.09 * this.s);
      const turn = V().crossVectors(axis, side.multiplyScalar(0.6)).divideScalar(L2);
      const a = turn.length();
      if (a > 1e-5) extra.premultiply(Q().setFromAxisAngle(turn.divideScalar(a), Math.min(a, 0.35)));
      t = this.torso(p, shift, extra);
    }
    return this.reach(p, shift, extra);
  }

  // --------------------------------------------------------------- brazos

  /** 1 = las dos manos en el palo, 0 = la de arriba va suelta. */
  get two(): number {
    return this.cur[CH.dos];
  }

  /** La mano que solto: sigue sola por donde iba la del profesional. */
  free(wrist: THREE.Vector3, fingers: THREE.Vector3, palm: THREE.Vector3): void {
    this.hand('R', CH.munR, wrist, fingers, palm);
  }
}

function slerpDir(a: THREE.Vector3, b: THREE.Vector3, u: number, out: THREE.Vector3): void {
  const q = Q().setFromUnitVectors(a, b);
  out.copy(a).applyQuaternion(Q().slerp(q, clamp(u, 0, 1))).normalize();
}
