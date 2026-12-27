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
import { CANALES, CH, Estilo, Tabla, leer, mezclar, normalizar, recogida, tabla } from '../sim/bateo';
import { Cuerpo, DEG, ManoHueso, Q, RigBones, Tronco, UP, V, clamp, put3, put4, q4, smooth, v3 } from './cuerpo';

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

/**
 * Por donde puede pasar un palo agarrado delante del pecho sin cruzar el cuerpo: del
 * piso sube por el frente, pasa por arriba y cae sobre el hombro de atras.
 */
const ARCO = [V(0.25, -0.9, 0.35), V(0.14, -0.3, 0.94), V(-0.08, 0.5, 0.86), V(-0.32, 0.92, 0.2), V(-0.36, 0.62, -0.7), V(-0.3, 0.25, -0.92)].map((v) => v.normalize());

function arco(f: number, out: THREE.Vector3): THREE.Vector3 {
  const n = ARCO.length - 1;
  const x = clamp(f, 0, n);
  const i = Math.min(n - 1, Math.floor(x));
  const u = x - i;
  const p = [ARCO[Math.max(0, i - 1)], ARCO[i], ARCO[i + 1], ARCO[Math.min(n, i + 2)]];
  const k = [-u + 2 * u * u - u * u * u, 2 - 5 * u * u + 3 * u * u * u, u + 4 * u * u - 3 * u * u * u, -u * u + u * u * u];
  out.set(0, 0, 0);
  p.forEach((v, j) => out.addScaledVector(v, k[j] / 2));
  return out.normalize();
}

/** Parte del recorrido en que la punta va arriba y al frente. */
const FRENTE = 2.15;

/** De a hasta b con la velocidad que se pida en cada punta. */
function hermite(t: number, a: number, b: number, ma: number, mb: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * ma + (3 * t2 - 2 * t3) * b + (t3 - t2) * mb;
}

/** En que parte del recorrido va un palo que apunta para alla. */
function fase(d: THREE.Vector3): number {
  let best = -2;
  let f = 0;
  const v = V();
  for (let x = 0; x <= ARCO.length - 1; x += 0.1) {
    const c = arco(x, v).dot(d);
    if (c > best) {
      best = c;
      f = x;
    }
  }
  return f;
}

/** Cuanto se llevan las manos a los hombros cuando el palo no va por donde iba el del profesional. */
const LLEVA = 0.85;

/** Lo que separa los dos pies al final del swing, cuando el de atras ya se arrastro. */
const ABIERTO = 0.72;
/** Un brazo suelto que cuelga, visto desde el pecho y en largos de brazo. */
const CUELGA = V(-0.22, -0.84, 0.3);
/**
 * El que termina con las dos manos en el palo le da la vuelta al cuerpo. En que instante
 * de su swing ya no da mas, y hasta donde lo desanda para tenerlo otra vez por delante.
 */
const VUELTA: Partial<Record<Estilo, [number, number]>> = { jefe: [0.385, 0.135], chamo: [0.44, 0.235] };
/** Columnas de los brazos: giran con el pecho. */
const BRAZO_DIR = [CH.codL, CH.codR, CH.munR];

/** Desde aqui el palo ya cruzo de la mano izquierda al otro hombro. */
const PASADO = 0.84;

export type RigState = 'descanso' | 'guardia' | 'carga' | 'swing' | 'recoge';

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
  how: 'hombro' | 'piso' = 'hombro';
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
  // --- la salida del swing
  private e: Estilo = 'chamo';
  /** La captura que cuenta como se termina: de dos manos o de una. */
  private R: Tabla = recogida('a');
  /** Segundos desde el contacto, y el mismo instante en esa captura. */
  private tC = 0;
  private rT = 0;
  /** Donde pisa al dar el golpe y hasta donde se arrastra el pie de atras. */
  private pisa = { L: V(), R: V(), giro: 0, llega: V() };
  /** Con cual pie empieza a acomodarse. */
  private primero: 'L' | 'R' = 'L';
  /** En que parte del recorrido sale y llega el palo. Se busca una sola vez por transicion. */
  private readonly fases = { sale: -1, llega: 0 };
  /** Lo que el palo de la jugada se aparta del que pide el cuerpo. */
  private sobra = { pal: V(), dir: Q(), k: 0 };
  /** Lo que habia en el cuadro anterior: manos en el palo y rumbo del pie de atras. */
  private antes = { dos: 1, giro: 0 };
  private rec = new Float64Array(CANALES);
  private rIni = new Float64Array(CANALES);
  private rFin = new Float64Array(CANALES);
  private pro = new Float64Array(CANALES);
  private bra = new Float64Array(CANALES);
  /** Cuanto llevan las manos al cuerpo. Al volver a agarrar el palo empieza en nada. */
  private engancha = 1;
  /** El palo viene de la mano izquierda. */
  private cruza = false;
  /** Ya lo estan esperando: de la recogida pasa derecho a la guardia. */
  private apuro = false;
  /** Lo mandaron a armarse cuando apenas agarraba el palo otra vez: primero lo termina de pasar. */
  private luego = 0;
  private prisa = 1;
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
    this.e = e;
    this.T = tabla(e);
    this.R = recogida(VUELTA[e] ? 'a' : 'b');
    this.buildRest();
    // Despues del golpe el pie de adelante esta clavado y el de atras viene en la punta.
    const p = this.tmp;
    leer(this.T, 0.26, p);
    this.pisa.L.copy(v3(p, CH.pieL)).setY(0);
    this.pisa.giro = p[CH.girL];
    leer(this.T, 0.13, p);
    this.pisa.R.copy(v3(p, CH.pieR)).setY(0);
    const r = this.reposo.piso;
    const { L, R, llega } = this.pisa;
    llega.set(Math.max(R.x, L.x - ABIERTO), 0, R.z + (r[CH.pieR + 2] - R.z) * 0.4);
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
    this.cruza = false;
    this.luego = 0;
    // Quedo un paso adelante de su sitio: para echarse atras se mueve primero el de atras.
    this.primero = this.cur[CH.pieR] - this.reposo.piso[CH.pieR] > 0.08 ? 'R' : 'L';
    this.mark();
    this.t = 0;
    this.dur = Math.max(0.01, dur);
  }

  /** Entre pitcheos: el palo al hombro, o abajo tocando el piso con la punta. */
  rest(dur = 0.7, how: 'hombro' | 'piso' = 'hombro'): void {
    // De un swing no se salta al descanso: primero termina y recoge el palo.
    if (this.state === 'swing' || this.state === 'recoge') {
      this.how = how;
      return;
    }
    if (this.state === 'descanso' && this.how === how) return;
    this.descansa(dur, how);
  }

  private descansa(dur: number, how: 'hombro' | 'piso'): void {
    this.state = 'descanso';
    this.how = how;
    this.sched = null;
    this.go(dur);
    this.tap = dur + 0.4 + Math.random() * 1.2;
  }

  /** En guardia, listo para lo que venga. */
  ready(dur = 0.55): void {
    if (this.state === 'guardia' || this.state === 'carga') return;
    if (this.state === 'swing' || this.state === 'recoge') {
      this.apuro = true;
      return;
    }
    if (this.cruza && this.t < PASADO) this.luego = dur;
    else this.arma(dur);
  }

  private arma(dur: number): void {
    this.state = 'guardia';
    this.tau = this.T.t0;
    this.go(dur);
  }

  /** Cuanto falta para que la chapa llegue al plato. Con eso carga y da el paso solo. */
  track(left: number): void {
    if (this.state === 'swing') return;
    // Ya viene la chapa y no ha terminado de recoger: se arma desde donde vaya.
    if (this.state === 'recoge') {
      if (left > 0.8) return void (this.apuro = true);
      this.arma(0.42);
    }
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
    this.how = 'piso';
    this.apuro = false;
    this.phi = 0;
    this.fallo = false;
    this.tC = this.rT = -1;
    this.sobra.k = 0;
  }

  /**
   * Vuelve a agarrar el palo con las dos manos, desde como este parado en este
   * momento y con el palo donde lo tenga. Nada salta: de ahi sale la transicion.
   */
  recibe(manos: { L: ManoHueso | null; R: ManoHueso | null }, palo: { knob: THREE.Vector3; dir: THREE.Vector3; vel: THREE.Vector3; gira: THREE.Vector3 }, dur: number, how: 'hombro' | 'piso', de: Cuerpo): void {
    if (!this.legs) return;
    this.leerHuesos(manos);
    this.heredaMirada(de);
    this.heredaImpulso(de, CH.munR + 3);
    this.engancha = 0;
    this.readStick(palo.knob, palo.dir);
    this.cur[CH.dos] = 0;
    // El palo tambien sigue con lo que traia.
    const inv = this.r.root.getWorldQuaternion(Q()).invert();
    put3(this.vel, CH.pal, palo.vel.clone().applyQuaternion(inv));
    put3(this.vel, CH.dir, palo.gira.clone().cross(palo.dir).applyQuaternion(inv));
    this.w = this.goal = 1;
    this.descansa(dur, how);
    this.cruza = true;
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
    this.luego = 0;
    this.prisa = 1;
    this.w = this.goal = 1;
    this.engancha = 1;
    this.corrido.set(0, 0, 0);
    this.corte = true;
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
    this.engancha = Math.min(1, this.engancha + dt / 0.7);
    this.w += (this.goal - this.w) * (1 - Math.exp(-dt * (this.goal > this.w ? 10 : 7)));
    if (Math.abs(this.goal - this.w) < 0.002) this.w = this.goal;
    const before = this.tmp2;
    before.set(this.cur);

    if (this.state === 'swing' && swing) this.stepSwing(swing, dt);
    else {
      // Se quedo sin jugada a medio camino: termina el swing por su cuenta.
      if (this.state === 'swing') {
        this.tC = this.rT = this.tau;
        this.state = 'recoge';
      }
      if (this.state === 'recoge') this.stepRecoge(dt);
      else this.stepIdle(dt);
    }
    const abajo = this.fallo && ((this.state === 'swing' && this.phi > 1.1) || (this.state === 'recoge' && this.rT < 1.2)) ? 1 : 0;
    this.agacha += (abajo - this.agacha) * (1 - Math.exp(-dt * (abajo ? 9 : 4)));
    if (this.agacha < 0.002) this.agacha = 0;
    this.medir(before, dt);
  }

  private stepSwing(swing: { pose: BatPose; tau: number; phi: number }, dt: number): void {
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
      } else mezclar(this.from, p, 1 - k0, p, this.lados); // lo agarraron a medio armar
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
    if (this.tau <= 0) {
      this.antes.dos = p[CH.dos];
      this.antes.giro = p[CH.girR];
      this.stickRef.copy(v3(p, CH.pal));
      this.readStick(this.knob, this.dir);
      return;
    }
    // Ya le dio, o paso de largo. Desde aqui el cuerpo termina su movimiento y el palo de
    // la jugada le va entregando el mando al de las manos.
    this.tC = this.rT = this.tau;
    this.sigue(this.cur, this.tC, this.rT, dt);
    const pal = v3(this.cur, CH.pal);
    const dir = v3(this.cur, CH.dir).normalize();
    this.stickRef.copy(pal);
    this.readStick(this.knob, this.dir);
    this.sobra.pal.copy(v3(this.cur, CH.pal)).sub(pal);
    this.sobra.dir.setFromUnitVectors(dir, v3(this.cur, CH.dir).normalize());
    this.sobra.k = 1 - smooth((this.tC - 0.05) / 0.17);
    this.pongaPalo(pal, dir);
    if (this.sobra.k <= 0) this.state = 'recoge';
  }

  /** El palo que piden las manos, mas lo que todavia quede del de la jugada. */
  private pongaPalo(pal: THREE.Vector3, dir: THREE.Vector3): void {
    const { pal: x, dir: q, k } = this.sobra;
    if (k > 0) {
      pal.addScaledVector(x, k);
      dir.applyQuaternion(Q().slerp(q, k)).normalize();
    }
    put3(this.cur, CH.pal, pal);
    put3(this.cur, CH.dir, dir);
    this.stickWorld(this.cur, this.knob, this.dir);
  }

  private stepIdle(dt: number): void {
    const T = this.time;
    if (this.luego && this.t >= PASADO) {
      this.arma(this.luego);
      this.sinceFrom = dt;
    }
    this.prisa += ((this.luego ? 1.7 : 1) - this.prisa) * (1 - Math.exp(-dt * 8));
    this.t = Math.min(1, this.t + (dt * this.prisa) / this.dur);
    const u = smooth(this.t);
    const to = this.tmp;
    if (this.state === 'descanso') to.set(this.reposo[this.how]);
    else {
      if (this.state === 'carga' && this.sched !== null) this.tau += clamp(this.want(this.sched) - this.tau, 0, dt * 2.4);
      // En guardia se mece adelante y atras por su propio movimiento.
      else this.tau = this.T.t0 + 0.11 + 0.1 * Math.sin(T * 1.25);
      leer(this.T, this.tau, to);
    }
    this.life(to, T, dt);
    if (this.t < 1) {
      this.cruzar(to, this.t, this.primero);
      this.rodea(this.from, to, u);
      this.delante(smooth(this.t / 0.22) * smooth((1 - this.t) / 0.22));
    } else this.cur.set(to);
    this.stickRef.copy(v3(this.cur, CH.pal));
    this.stickWorld(this.cur, this.knob, this.dir);
  }

  /** De un lado al otro las manos pasan por delante del pecho y de la cara, no pegadas al hombro. */
  private delante(k: number): void {
    const tor = q4(this.cur, CH.tor);
    const mid = v3(this.cur, CH.mid);
    const v = v3(this.cur, CH.pal).sub(mid).applyQuaternion(tor.clone().invert());
    const y = v.y - 0.04;
    // Volviendo a agarrar el palo las manos vienen de abajo: la barriga y la cadera tambien estorban.
    const cerca = 1 - smooth(((y < 0 && this.cruza ? -y - 0.45 : Math.abs(y)) - 0.2) / 0.22);
    const falta = 0.27 - v.z;
    v.z += 0.5 * (falta + Math.hypot(falta, 0.05)) * cerca * k;
    put3(this.cur, CH.pal, v.applyQuaternion(tor).add(mid));
  }

  protected override mark(): void {
    super.mark();
    this.fases.sale = -1;
  }

  /** El palo no va por lo mas corto, que es a traves del cuerpo: sube y baja por delante. */
  private rodea(f: Float64Array, to: Float64Array, u: number): void {
    const a = v3(f, CH.dir).addScaledVector(v3(this.fromVel, CH.dir), this.inercia()).normalize();
    const b = v3(to, CH.dir).normalize();
    const F = this.fases;
    if (F.sale < 0) {
      F.sale = fase(v3(f, CH.dir).addScaledVector(v3(this.fromVel, CH.dir), 0.11).normalize());
      F.llega = fase(b);
    }
    const fa = F.sale;
    const fb = F.llega;
    const A = V();
    const qa = Q().setFromUnitVectors(arco(fa, A), a);
    const qb = Q().setFromUnitVectors(arco(fb, A), b);
    const I = Q();
    let x: number;
    if (this.cruza && fb > FRENTE + 0.4) {
      // Viene en la mano izquierda y termina en el hombro derecho: mientras las manos
      // pasan de un lado al otro la punta va al frente, y al hombro cae de ultimo.
      const t = this.t;
      const s1 = (FRENTE - fa) / 0.5;
      const s2 = (fb - FRENTE) / 0.5;
      const m = s1 * s2 > 0 ? (2 * s1 * s2) / (s1 + s2) : 0;
      x = t < 0.5 ? hermite(t * 2, fa, FRENTE, 0, m * 0.5) : hermite(t * 2 - 1, FRENTE, fb, m * 0.5, 0);
      qa.slerp(I, smooth(t / 0.62));
      qb.slerp(I, 1 - smooth((t - 0.4) / 0.6));
      qa.multiply(qb);
      this.cur[CH.pal + 2] += Math.sin(Math.PI * u) * 0.07;
    } else {
      x = fa + (fb - fa) * u;
      qa.slerp(qb, u);
      // Mientras pasa por delante de la cara las manos se separan un poco del pecho.
      this.cur[CH.pal + 2] += Math.sin(Math.PI * u) * smooth((Math.abs(fb - fa) - 0.8) / 2) * 0.07;
    }
    put3(this.cur, CH.dir, arco(x, A).applyQuaternion(qa).normalize());
  }

  /** Un cuadro de lo que viene despues del golpe, con su propio reloj. */
  private stepRecoge(dt: number): void {
    // Con el pitcher ya moviendose se apura un poco, como cualquiera.
    const d = dt * (this.apuro ? 1.3 : 1);
    // El palo de la jugada iba un pelo mas lento que el reloj.
    this.tC += d * (0.86 + 0.14 * smooth((this.tC - 0.2) / 0.25));
    // El que le dio la vuelta al cuerpo con el palo se tarda un poco mas en devolverse.
    const larga = VUELTA[this.e] ? 0.36 * smooth((this.tC - 0.34) / 0.1) * (1 - smooth((this.tC - 0.66) / 0.16)) : 0;
    this.rT += d * ((this.tC < 0.34 ? 0.86 + 0.14 * smooth((this.tC - 0.2) / 0.25) : 1) - larga + 0.16 * smooth((this.tC - 0.7) / 0.3));
    leer(this.T, Math.min(this.tC, this.T.t1), this.tmp);
    this.cur.set(this.tmp);
    this.sigue(this.cur, this.tC, this.rT, dt);
    this.life(this.cur, this.time, dt);
    const pal = v3(this.cur, CH.pal);
    this.stickRef.copy(pal);
    this.sobra.k *= Math.exp(-dt * 14);
    if (this.sobra.k < 0.003) this.sobra.k = 0;
    this.pongaPalo(pal, v3(this.cur, CH.dir).normalize());
    if (this.rT > (this.how === 'piso' && !this.apuro ? 1.7 : 1.88)) {
      if (this.apuro) this.arma(0.62);
      else this.descansa(0.85, this.how);
    }
  }

  /**
   * Del contacto en adelante. El profesional pone el golpe y el recorrido del palo, y el
   * cuerpo se va pasando al de una captura que si cuenta como termina un swing: el pie de
   * atras se arrastra, el peso cae en la pierna de adelante, el tronco se endereza y se
   * devuelve. Es un solo movimiento, sin pararse. Llega la pose del profesional en t y
   * sale la de verdad. r es el reloj de la otra captura.
   */
  private sigue(p: Float64Array, t: number, r: number, dt: number): void {
    if (t <= 0) return;
    const pro = this.pro;
    const q = this.rec;
    pro.set(p);
    leer(this.R, r, q);
    this.pies(p, pro, q, t, r);
    // La cadera de la captura, parada sobre los pies de este bateador.
    const wH = suave5((t - 0.12) / 0.5);
    const wT = suave5((t - 0.1) / 0.42);
    const u = clamp((q[CH.hip] - q[CH.pieR]) / (q[CH.pieL] - q[CH.pieR]), -0.5, 1.5);
    const entre = (x: Float64Array, c: number): number => x[CH.pieR + c] + u * (x[CH.pieL + c] - x[CH.pieR + c]);
    // Remata alto, parado sobre la pierna de adelante, no arrodillado.
    const alto = smooth((t - 0.15) / 0.35) * (1 - smooth((r - 1.05) / 0.5));
    const cad = V(entre(p, 0) - 0.05 * alto, q[CH.hip + 1] + 0.055 * alto, q[CH.hip + 2] - entre(q, 2) + entre(p, 2));
    const espalda = v3(pro, CH.mid).sub(v3(pro, CH.hip)).lerp(v3(q, CH.mid).sub(v3(q, CH.hip)), wT);
    const largo = v3(q, CH.mid).distanceTo(v3(q, CH.hip));
    espalda.setLength(largo + (v3(pro, CH.mid).distanceTo(v3(pro, CH.hip)) - largo) * (1 - wT));
    cad.lerpVectors(v3(pro, CH.hip), cad, wH);
    put3(p, CH.hip, cad);
    put3(p, CH.mid, cad.add(espalda));
    for (const c of [CH.pel, CH.tor, CH.cab]) put4(p, c, q4(pro, c).slerp(q4(q, c), wT));
    for (const c of [CH.homL, CH.homR]) put3(p, c, v3(pro, c).lerp(v3(q, c), wT));
    for (const c of [CH.rodL, CH.rodR]) put3(p, c, v3(pro, c).lerp(v3(q, c), wT).normalize());

    // Los brazos y el palo van pegados al pecho, este como este.
    const b = VUELTA[this.e];
    if (b) {
      // Llega hasta donde da la vuelta, se aguanta y desanda el arco: por ahi mismo entro.
      const [da, por] = b;
      const x = da - 0.05;
      const va = t < x ? t : da - 0.05 * Math.exp(-(t - x) / 0.05);
      leer(this.T, va - (da - por) * suave5((t - 0.5) / 0.62), pro);
    }
    this.brazos(pro, p);
    const mano = b ? smooth((t - 0.9) / 0.34) : suave5((t - 0.28) / 0.4);
    if (mano > 0) {
      const mio = this.bra;
      mio.set(p);
      this.brazos(q, p);
      this.junta(mio, p, mano);
    }
    // La que solto baja a su lado en vez de ir abriendo camino.
    const baja = 0.5 * smooth((r - (b ? 0.8 : 0.6)) / 0.35) * (1 - smooth((r - 1.4) / 0.25));
    if (baja > 0) put3(p, CH.munR, v3(p, CH.munR).lerp(CUELGA.clone().applyQuaternion(q4(p, CH.tor)), baja));
    // La mano de arriba suelta y vuelve a agarrar sin saltos.
    const dos = r < (b ? 0.5 : 1) ? (b ? 1 : pro[CH.dos]) : q[CH.dos];
    p[CH.dos] = this.tC > 0.12 ? clamp(dos, this.antes.dos - dt * 6, this.antes.dos + dt * 5) : dos;
    this.antes.dos = p[CH.dos];
  }

  /** Los brazos y el palo de una captura, llevados al pecho que tiene la pose p. */
  private brazos(q: Float64Array, p: Float64Array): void {
    const g = q4(p, CH.tor).multiply(q4(q, CH.tor).invert());
    put3(p, CH.pal, v3(q, CH.pal).sub(v3(q, CH.mid)).applyQuaternion(g).add(v3(p, CH.mid)));
    put3(p, CH.dir, v3(q, CH.dir).applyQuaternion(g).normalize());
    for (const c of BRAZO_DIR) put3(p, c, v3(q, c).applyQuaternion(g));
    for (const c of [CH.manL, CH.manR]) put4(p, c, g.clone().multiply(q4(q, c)));
  }

  /** De los brazos de a a los que ya tiene p. */
  private junta(a: Float64Array, p: Float64Array, k: number): void {
    if (k >= 1) return;
    put3(p, CH.pal, v3(a, CH.pal).lerp(v3(p, CH.pal), k));
    const d = v3(a, CH.dir).normalize();
    put3(p, CH.dir, d.clone().applyQuaternion(Q().slerp(Q().setFromUnitVectors(d, v3(p, CH.dir).normalize()), k)));
    for (const c of [CH.codL, CH.codR]) put3(p, c, v3(a, c).lerp(v3(p, c), k).normalize());
    put3(p, CH.munR, v3(a, CH.munR).lerp(v3(p, CH.munR), k));
    for (const c of [CH.manL, CH.manR]) put4(p, c, q4(a, c).slerp(q4(p, c), k));
  }

  /**
   * Los pies al salir del swing. El de adelante esta clavado y vuelve por el aire cuando
   * volvio el de la captura. El de atras se arrastra en la punta detras del cuerpo, gira
   * hacia el pitcher y baja el talon cuando el cuerpo se devuelve.
   */
  private pies(p: Float64Array, pro: Float64Array, q: Float64Array, t: number, r: number): void {
    const { L, R, giro, llega } = this.pisa;
    const to = this.reposo.piso;
    const w = suave5((t - 0.1) / 0.36);
    const a = this.rIni;
    const z = this.rFin;
    leer(this.R, 0.4, a, CH.pieL, CH.codL);
    leer(this.R, 1.72, z, CH.pieL, CH.codL);
    const dx = z[CH.pieL] - a[CH.pieL];
    const dz = z[CH.pieL + 2] - a[CH.pieL + 2];
    const k = r < 0.4 ? 0 : clamp(((q[CH.pieL] - a[CH.pieL]) * dx + (q[CH.pieL + 2] - a[CH.pieL + 2]) * dz) / (dx * dx + dz * dz), 0, 1);
    const fijo = smooth((t - 0.16) / 0.1);
    for (const [c, m] of [[CH.pieL, L], [CH.pieR, R]] as [number, THREE.Vector3][]) {
      p[c] = pro[c] + (m.x - pro[c]) * fijo;
      p[c + 2] = pro[c + 2] + (m.z - pro[c + 2]) * fijo;
      p[c + 1] = pro[c + 1] + (q[c + 1] - pro[c + 1]) * w;
    }
    // Cae parado un paso mas adelante de su sitio, a lo ancho de siempre.
    p[CH.pieL] += (to[CH.pieL] + llega.x - to[CH.pieR] - p[CH.pieL]) * k;
    p[CH.pieL + 2] += (to[CH.pieL + 2] + llega.z - to[CH.pieR + 2] - p[CH.pieL + 2]) * k;
    const arrastra = suave5((t - 0.15) / 0.46);
    p[CH.pieR] += (llega.x - p[CH.pieR]) * arrastra;
    p[CH.pieR + 2] += (llega.z - p[CH.pieR + 2]) * arrastra;
    // El de adelante gira en el talon, del rumbo que traia al de su descanso.
    const g = clamp((q[CH.girL] - a[CH.girL]) / (z[CH.girL] - a[CH.girL]), 0, 1);
    p[CH.girL] = pro[CH.girL] + (giro - pro[CH.girL]) * fijo;
    p[CH.girL] += (to[CH.girL] - p[CH.girL]) * (r < 0.4 ? 0 : g);
    for (const i of [1, 2]) p[CH.girL + i] = pro[CH.girL + i] + (q[CH.girL + i] - pro[CH.girL + i]) * w;
    // Con el talon arriba el rumbo de un pie enreda: se mezcla el giro completo.
    const pie = (x: Float64Array): THREE.Quaternion => Q().setFromEuler(new THREE.Euler(x[CH.girR + 1], x[CH.girR], x[CH.girR + 2] * 0.8, 'YXZ'));
    const e = new THREE.Euler().setFromQuaternion(pie(pro).slerp(pie(q), w), 'YXZ');
    p[CH.girR] = e.y + Math.round((this.antes.giro - e.y) / (2 * Math.PI)) * 2 * Math.PI;
    this.antes.giro = p[CH.girR];
    p[CH.girR + 1] = e.x;
    p[CH.girR + 2] = e.z / 0.8;
  }

  /** Nadie esta quieto: peso de un pie al otro, respiracion, el meneo del palo. */
  private life(p: Float64Array, T: number, dt: number): void {
    const calm = this.state === 'descanso' ? 1 : this.state === 'guardia' ? 0.7 : this.state === 'recoge' ? 0.5 * smooth((this.tC - 0.4) / 0.6) : 0.12;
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
    target.addScaledVector(v3(p, CH.pal).sub(ref), LLEVA * smooth(this.engancha));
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

  /**
   * Cuanto se le permite al contorno del cuerpo mover el palo. En el golpe nada: ahi
   * el palo esta donde dice la jugada.
   */
  get rodeo(): number {
    if (this.state !== 'swing') return 1;
    return Math.max(1 - smooth((this.phi - 0.1) / 0.35), smooth((this.phi - 1.55) / 0.5));
  }

  /** Ya termino el swing y esta de pie: puede ponerse a hacer otra cosa. */
  get parado(): boolean {
    return this.state !== 'swing' && (this.state !== 'recoge' || this.rT > 1.52);
  }

  /** Ya solto todo lo que traia el swing y todavia no vuelve a agarrar el palo: puede pararse a ver. */
  get salio(): boolean {
    return this.state === 'recoge' && this.rT > 1.08;
  }

  /** Hacia donde tiene el pecho, girando desde el frente de la raiz. */
  get rumbo(): number {
    const f = V(0, 0, 1).applyQuaternion(q4(this.cur, CH.tor));
    return Math.atan2(f.x, f.z);
  }

  /** El swing todavia va con su impulso: los codos van a la velocidad de la captura. */
  get suelto(): boolean {
    return this.state === 'swing' || (this.state === 'recoge' && this.tC < 0.6);
  }

  /** 1 = las dos manos en el palo, 0 = la de arriba va suelta. */
  get two(): number {
    return this.cur[CH.dos];
  }

  /** La mano que solto: sigue sola por donde iba la del profesional. */
  free(wrist: THREE.Vector3, fingers: THREE.Vector3, palm: THREE.Vector3): void {
    this.hand('R', CH.munR, wrist, fingers, palm);
  }
}

/** De 0 a 1 saliendo y llegando sin tiron, ni de velocidad ni de fuerza. */
function suave5(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * t * (t * (t * 6 - 15) + 10);
}
