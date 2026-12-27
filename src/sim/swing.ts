// El palo de escoba y el contacto.
//
// El swing es un modelo geometrico: las manos van del hombro al frente y el
// palo barre un arco. El contacto se calcula de verdad, palo (cilindro) contra
// chapa, paso a paso. De ahi sale todo lo que pasa en el beisbol: si le pegas
// temprano la jalas, tarde va al otro lado, por debajo del centro la elevas y
// por arriba la entierras.

import { V3, v3, add, addScaled, cross, dot, len, mul, norm, sub, clamp, clamp01, lerp, lerpV, smooth, DEG } from './vec';
import { FIELD, PALO_LEN, PALO_R, CHAPA_R } from './field';
import { Chapa } from './chapa';
import { Rng } from './rng';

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
  power: boolean;
  h0: V3;
  hc: V3;
  hf: V3;
  yaw0: number;
  yawC: number;
  el0: number;
  elC: number;
  exp: number;
  /** Radio efectivo del palo para el contacto (la ayuda lo engorda). */
  rEff: number;
  aim: V3;
}

/** Distancia de las manos al punto bueno del palo. */
export const SWEET = 0.74;
const HANDS = 0.115; // del pomo al centro de las manos

const STANCE = {
  hands: v3(0.2, 1.24, 0.3), // respecto a la raiz del bateador
  yaw: -24 * DEG,
  el: 56 * DEG,
};

function dirFrom(yaw: number, el: number): V3 {
  const c = Math.cos(el);
  return v3(c * Math.sin(yaw), Math.sin(el), c * Math.cos(yaw));
}

export function stancePose(root: V3 = FIELD.batterRoot, t = 0): BatPose {
  // Un vaiven leve, el palo nunca esta quieto.
  const sway = Math.sin(t * 2.1) * 0.035;
  const h = add(root, v3(STANCE.hands.x, STANCE.hands.y + Math.sin(t * 1.3) * 0.01, STANCE.hands.z));
  const d = dirFrom(STANCE.yaw + sway, STANCE.el + Math.sin(t * 1.7) * 0.03);
  return { knob: addScaled(h, d, -HANDS), dir: d };
}

export function planSwing(input: SwingInput, t0: number, rEff: number, root: V3 = FIELD.batterRoot): SwingPlan {
  const zc = FIELD.contactZ;
  const ax = clamp(input.aimX, -0.7, 0.75);
  const ay = clamp(input.aimY, 0.12, 1.55);
  // Las manos bajan con la bola, pero menos: el palo se inclina.
  const yh = clamp(0.48 * ay + 0.56, 0.6, 1.2);
  const dy = ay - yh;
  const reach = Math.sqrt(Math.max(0.04, SWEET * SWEET - dy * dy));
  // Hasta donde llegan los brazos sin perder la postura.
  const xh = clamp(ax - reach, root.x + 0.1, root.x + 0.62);
  const hc = v3(xh, yh, zc + 0.03);
  const aim = v3(ax, ay, zc);
  const dc = norm(sub(aim, hc));
  const yawC = Math.atan2(dc.x, dc.z);
  const elC = Math.asin(clamp(dc.y, -1, 1));
  const h0 = add(root, STANCE.hands);
  const hf = add(root, v3(0.3, 1.42, -0.34));
  return {
    t0,
    T: input.power ? 0.17 : 0.15,
    power: input.power,
    h0,
    hc,
    hf,
    yaw0: STANCE.yaw,
    yawC,
    el0: STANCE.el,
    elC,
    exp: input.power ? 2.9 : 2.3,
    rEff,
    aim,
  };
}

/** Pose del palo en el segundo t. */
export function batPose(plan: SwingPlan, t: number): BatPose {
  const phi = (t - plan.t0) / plan.T;
  if (phi <= 0) {
    const d = dirFrom(plan.yaw0, plan.el0);
    return { knob: addScaled(plan.h0, d, -HANDS), dir: d };
  }
  let h: V3;
  let yaw: number;
  let el: number;
  const span = plan.yawC - plan.yaw0;
  if (phi <= 1) {
    // Las manos llegan antes que el palo: primero bajan, despues la punta latiguea.
    h = lerpV(plan.h0, plan.hc, smooth(Math.min(1, phi / 0.82)));
    yaw = plan.yaw0 + span * Math.pow(phi, plan.exp);
    el = lerp(plan.el0, plan.elC, smooth(Math.pow(phi, 0.75)));
  } else {
    // Despues del contacto el palo sigue de largo y sube al hombro.
    const k = phi - 1;
    const w = span * plan.exp; // velocidad angular en el contacto, por unidad de fase
    yaw = plan.yawC + (w * (1 - Math.exp(-1.9 * k))) / 1.9;
    const f = smooth(Math.min(1, k / 1.5));
    h = lerpV(plan.hc, plan.hf, f);
    el = lerp(plan.elC, 28 * DEG, f);
  }
  const d = dirFrom(yaw, el);
  return { knob: addScaled(h, d, -HANDS), dir: d };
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
  /** Adelantado (< 0) o atrasado (> 0), en segundos. */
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
  c.tumble = mul(tumbleAxis, lerp(36, 0.8, Math.sqrt(sail)) * (0.6 + 0.8 * rng.next()));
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
