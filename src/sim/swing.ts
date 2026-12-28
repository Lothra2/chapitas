// El palo de escoba y el contacto.
//
// El recorrido del palo no es un arco inventado: sale del swing capturado de un
// bateador profesional (ver bateo.ts), acomodado para que la parte buena del
// palo pase justo por donde el jugador apunto. El contacto se calcula de verdad,
// palo (cilindro) contra chapa, paso a paso. De ahi sale todo lo que pasa en el
// beisbol: si le pegas temprano la jalas, tarde va al otro lado, por debajo del
// centro la elevas y por arriba la entierras.

import { V3, v3, add, addScaled, cross, dot, len, mul, norm, sub, clamp, clamp01, lerp, smooth, DEG } from './vec';
import { FIELD, PALO_LEN, PALO_R, CHAPA_R } from './field';
import { Chapa } from './chapa';
import { Rng } from './rng';
import { CANALES, CH, Estilo, Tabla, leer, tabla } from './bateo';

export interface SwingInput {
  /** Tick de la simulacion en que arranca el swing. */
  tick: number;
  /** A donde manda la punta buena del palo, en el plano de contacto. */
  aimX: number;
  aimY: number;
  /** Palazo: mas rapido y mas largo, con menos margen. */
  power: boolean;
}

export interface BatPose {
  knob: V3;
  dir: V3;
}

export interface SwingPlan {
  t0: number; // segundo en que arranca
  T: number; // duracion hasta el contacto ideal
  /** Cuanto del swing capturado se recorre en ese tiempo. */
  tramo: number;
  power: boolean;
  estilo: Estilo;
  root: V3;
  /** Centro de las manos en el contacto, en mundo. */
  hc: V3;
  /** Lo que hay que correr las manos y bajar la punta respecto al swing original. */
  dh: V3; // en el espacio del bateador
  de: number;
  /** Radio efectivo del palo para el contacto (la ayuda lo engorda). */
  rEff: number;
  aim: V3;
}

/** Distancia de las manos al punto bueno del palo. */
export const SWEET = 0.74;
/** Del pomo al centro de las manos. */
export const HANDS = 0.115;

/** Cuanto del swing capturado se recorre desde el toque hasta el contacto. */
const TRAMO = 0.118;
const TRAMO_PALAZO = 0.14;
/** Del toque al contacto, en segundos. */
export const TARDA = 0.15;
export const TARDA_PALAZO = 0.17;
/** El palazo arranca mas lento y llega mas rapido. */
const LATIGO = 0.2;

const buf = new Float64Array(CANALES);
const PAL = CH.pal;
const DIR = CH.dir;

/** Del espacio del bateador (x al pitcher, z al plato) al mundo. */
function toWorld(root: V3, x: number, y: number, z: number): V3 {
  return v3(root.x + z, root.y + y, root.z - x);
}

function poseAt(T: Tabla, tau: number, root: V3): BatPose {
  leer(T, tau, buf, PAL, DIR + 3);
  const h = toWorld(root, buf[PAL], buf[PAL + 1], buf[PAL + 2]);
  const d = v3(buf[DIR + 2], buf[DIR + 1], -buf[DIR]);
  return { knob: addScaled(h, d, -HANDS), dir: d };
}

/** El palo mientras espera, para quien no tenga cuerpo que lo cargue. */
export function stancePose(root: V3 = FIELD.batterRoot, t = 0, estilo: Estilo = 'chamo'): BatPose {
  return poseAt(tabla(estilo), -1 + Math.sin(t * 0.7) * 0.1, root);
}

/** Segundo del swing capturado que toca en el instante t. */
export function swingTau(plan: SwingPlan, t: number): number {
  const phi = (t - plan.t0) / plan.T;
  const tramo = plan.tramo;
  const a = plan.power ? LATIGO : 0.06;
  if (phi <= 1) return -tramo * (1 - phi - a * phi * (phi - 1));
  const rate = (tramo * (1 + a)) / plan.T;
  // Despues del contacto sigue al mismo paso y se acerca al tiempo real.
  const k = t - plan.t0 - plan.T;
  const real = 0.86;
  return real * k + (rate - real) * 0.12 * (1 - Math.exp(-k / 0.12));
}

/** El swing capturado ya no tiene mas que contar. */
export function swingOver(plan: SwingPlan, t: number): boolean {
  return swingTau(plan, t) >= tabla(plan.estilo).t1;
}

export function planSwing(input: SwingInput, t0: number, rEff: number, root: V3 = FIELD.batterRoot, estilo: Estilo = 'chamo'): SwingPlan {
  const zc = FIELD.contactZ;
  const ax = clamp(input.aimX, -0.7, 0.75);
  const ay = clamp(input.aimY, 0.12, 1.55);
  // Las manos bajan con la bola, pero la mitad: lo demas lo pone la inclinacion
  // del palo, como hacen los profesionales. Nunca tanto que la punta raspe el piso.
  const lowest = ((PALO_LEN / (HANDS + SWEET)) * ay - 0.045) / (PALO_LEN / (HANDS + SWEET) - 1);
  const yk = clamp(Math.min(0.5 * ay + 0.77, lowest), 0.45, 1.34);
  // Adentro los brazos se recogen, afuera se estiran, y lo que falte lo pone el
  // palo: adentro le pega mas cerca de las manos, afuera mas en la punta.
  const want = ax - root.x;
  const zk = clamp(0.3 + 0.62 * (want - 1.055), 0.16, 0.5);
  const knob = toWorld(root, root.z - zc, yk, zk);
  const aim = v3(ax, ay, zc);
  const d = norm(sub(aim, knob));
  const hc = addScaled(knob, d, HANDS);
  const T = tabla(estilo);
  leer(T, 0, buf, PAL, DIR + 3);
  const de = Math.atan2(d.y, d.x) - Math.atan2(buf[DIR + 1], buf[DIR + 2]);
  return {
    t0,
    T: input.power ? TARDA_PALAZO : TARDA,
    tramo: input.power ? TRAMO_PALAZO : TRAMO,
    power: input.power,
    estilo,
    root,
    hc,
    dh: v3(root.z - hc.z - buf[PAL], hc.y - root.y - buf[PAL + 1], hc.x - root.x - buf[PAL + 2]),
    de,
    rEff,
    aim,
  };
}

/** Cuanto pesa el ajuste al sitio apuntado en cada momento: todo en el contacto. */
function pesoAjuste(tau: number): number {
  if (tau <= 0) return smooth(1 + tau / 0.105);
  return 1 - 0.85 * smooth((tau - 0.05) / 0.2);
}

/** Pose del palo en el segundo t. */
export function batPose(plan: SwingPlan, t: number): BatPose {
  const tau = swingTau(plan, t);
  leer(tabla(plan.estilo), tau, buf, PAL, DIR + 3);
  const w = pesoAjuste(tau);
  const a = plan.de * w;
  const c = Math.cos(a);
  const s = Math.sin(a);
  const dx = buf[DIR];
  const dy = buf[DIR + 1] * c + buf[DIR + 2] * s;
  const dz = buf[DIR + 2] * c - buf[DIR + 1] * s;
  const h = toWorld(plan.root, buf[PAL] + plan.dh.x * w, buf[PAL + 1] + plan.dh.y * w, buf[PAL + 2] + plan.dh.z * w);
  let d = v3(dz, dy, -dx);
  let knob = addScaled(h, d, -HANDS);
  // El palo de escoba es mas largo que un bate: la punta no puede entrar al piso.
  const tip = knob.y + d.y * PALO_LEN;
  if (tip < 0.05) {
    const up = clamp((0.05 * Math.exp((tip - 0.05) / 0.05) - h.y) / (PALO_LEN - HANDS), -0.98, 0.98);
    const k = Math.sqrt(Math.max(0, 1 - up * up) / Math.max(1e-9, d.x * d.x + d.z * d.z));
    d = v3(d.x * k, up, d.z * k);
    knob = addScaled(h, d, -HANDS);
  }
  return { knob, dir: d };
}

/** El swing ya paso: desde aqui no puede tocar la chapa. */
export function swingDone(plan: SwingPlan, t: number): boolean {
  return (t - plan.t0) / plan.T > 1.6;
}

export interface Contact {
  /** Punto del palo, en metros desde el pomo. */
  s: number;
  /** Desfase vertical: > 0 el palo paso por debajo del centro de la chapa (la eleva), < 0 por arriba (la entierra). */
  offset: number;
  /** Velocidad de salida. */
  exitSpeed: number;
  /** Angulo de elevacion de salida, grados. */
  launchDeg: number;
  /** Angulo horizontal: 0 al centro, positivo hacia +X. */
  sprayDeg: number;
  /** 0..1, que tan de lleno. */
  quality: number;
  /** Cuanto despues de su punto ideal la encontro el palo, en segundos: positivo si el swing salio adelantado. */
  timing: number;
  p: V3;
}

/**
 * Busca el contacto entre el palo y la chapa en este sub-paso. Si lo hay,
 * cambia la velocidad y el estado de la chapa y devuelve los datos del golpe.
 */
export function tryContact(plan: SwingPlan, c: Chapa, t: number, dt: number, rng: Rng): Contact | null {
  const phi = (t - plan.t0) / plan.T;
  if (phi < 0.5 || phi > 1.45) return null;
  const pose = batPose(plan, t);
  const rel = sub(c.p, pose.knob);
  const s = clamp(dot(rel, pose.dir), 0.3, PALO_LEN);
  const q = addScaled(pose.knob, pose.dir, s);
  const delta = sub(c.p, q);
  const d = len(delta);
  const rTouch = plan.rEff + CHAPA_R;
  if (d > rTouch || d < 1e-6) return null;

  // Velocidad de ese punto del palo, por diferencia de poses.
  const h = 0.0008;
  const a = batPose(plan, t - h);
  const b = batPose(plan, t + h);
  const vb = mul(sub(addScaled(b.knob, b.dir, s), addScaled(a.knob, a.dir, s)), 1 / (2 * h));

  const u = sub(c.v, vb);
  // La normal sale de la geometria real: con el palo engordado por la ayuda, el
  // desfase se reparte en ese radio mas grande.
  let n = mul(delta, 1 / d);
  const un = dot(u, n);
  if (un >= 0) return null; // ya se estan separando

  // Calidad: cerca del centro del palo y en la zona buena de la vara.
  const offAxis = norm(cross(pose.dir, norm(vb)));
  const offRaw = dot(delta, offAxis) / rTouch; // + arriba del palo
  const along = Math.abs(s - (HANDS + SWEET)) / 0.36;
  const quality = clamp01(1 - 0.75 * Math.abs(offRaw) ** 1.6) * clamp01(1.08 - 0.55 * along * along);

  // Una chapa no rebota como pelota: se deforma y parte de la energia se pierde.
  const e = 0.36 + 0.16 * quality;
  const ut = addScaled(u, n, -un);
  // Un golpe sucio sale con mas desvio: el borde dentado engancha.
  const scatter = (1 - quality) * 0.35;
  n = norm(add(n, v3(rng.gauss() * scatter * 0.3, rng.gauss() * scatter * 0.3, rng.gauss() * scatter * 0.2)));
  const uOut = add(mul(ut, 0.72), mul(n, -un * e));
  c.v = add(vb, uOut);

  const exitSpeed = len(c.v);
  const horiz = Math.hypot(c.v.x, c.v.z);
  const launchDeg = Math.atan2(c.v.y, horiz) / DEG;
  const sprayDeg = Math.atan2(c.v.x, -c.v.z) / DEG;

  // Como sale el disco: de lleno sale plano y girando (planea lejos), sucio sale
  // dando tumbos y el aire lo frena en seco.
  const vh = norm(c.v);
  const upRef = Math.abs(vh.y) > 0.95 ? v3(0, 0, -1) : v3(0, 1, 0);
  const side = norm(cross(upRef, vh));
  const flat = cross(vh, side);
  const sail = quality * quality;
  const bank = (rng.next() - 0.5) * (0.3 + 1.2 * (1 - sail));
  const aoa = 0.05 + 0.06 * rng.next();
  let nn = add(mul(flat, Math.cos(bank)), mul(side, Math.sin(bank)));
  nn = norm(addScaled(nn, vh, -Math.sin(aoa)));
  c.n = nn;
  c.w = (rng.chance(0.5) ? 1 : -1) * lerp(40, 420, sail) * (0.7 + 0.6 * rng.next());
  const tumbleAxis = norm(cross(nn, vh));
  // El giro aguanta el disco: solo un golpe sucio lo pone a dar vueltas.
  c.tumble = mul(tumbleAxis, (0.5 + 38 * (1 - quality) ** 1.7) * (0.6 + 0.8 * rng.next()));
  c.kp = 0.2;
  c.p = addScaled(q, n, rTouch + 0.002);
  void dt;

  return {
    s,
    offset: offRaw,
    exitSpeed,
    launchDeg,
    sprayDeg,
    quality,
    timing: t - (plan.t0 + plan.T),
    p: { ...c.p },
  };
}

/** Velocidad del punto bueno del palo en el contacto ideal, m/s. Para pruebas y para la IA. */
export function sweetSpeed(plan: SwingPlan): number {
  const tc = plan.t0 + plan.T;
  const h = 0.001;
  const a = batPose(plan, tc - h);
  const b = batPose(plan, tc + h);
  const s = HANDS + SWEET;
  return len(sub(addScaled(b.knob, b.dir, s), addScaled(a.knob, a.dir, s))) / (2 * h);
}

export { PALO_R };
