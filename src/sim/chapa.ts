// El vuelo de la chapa.
//
// Una chapa no vuela como una pelota. Es un disco de 2 gramos que gira: plana
// planea y se acuesta de lado como un frisbee, de canto corta el aire como una
// rueda y el giro la hunde o la levanta, y sin giro aletea como hoja que cae.
// Este modelo junta esas tres cosas: sustentacion y arrastre segun el angulo de
// ataque, efecto Magnus por el giro, y precesion del eje (el disco se va
// acostando mientras vuela). No hay datos publicados para chapas, los
// coeficientes estan ajustados para que se comporte como en la calle.

import {
  V3,
  v3,
  add,
  addScaled,
  cross,
  dot,
  len,
  mul,
  norm,
  rotateAxis,
  sub,
  clamp,
  reject,
  anyPerp,
} from './vec';
import { GRAVITY, CHAPA_R, StageGeom, firstBoxHit, BoxHit } from './field';
import { Rng } from './rng';

export const AERO = {
  mass: 0.0022,
  rho: 1.07, // Caracas esta a 900 m
  /** 0.5 * rho * area / masa, en 1/m. */
  K: (0.5 * 1.07 * Math.PI * CHAPA_R * CHAPA_R) / 0.0022,
  CD0: 0.11, // de canto
  CDA: 1.05, // de frente suma hasta ~1.15
  CL0: 0.02,
  CLMAX: 0.8, // sustentacion = CLMAX * sin(2 alfa)
  KMAG: 4.2e-4, // Magnus
  KP: 5.5, // precesion por momento de cabeceo
  TRIM: 0.07, // angulo de ataque donde el momento se anula (rad)
  W0: 70,
  SPIN_DECAY: 0.22,
  KT: 0.3, // par que hace aletear a un disco sin giro
  WSTAB: 110, // giro por encima del cual el disco es estable
  TUMBLE_DAMP: 0.9,
  TUMBLE_MAX: 55,
};

export type ChapaMode = 'air' | 'ground' | 'rest' | 'held';

export interface Chapa {
  p: V3;
  v: V3;
  /** Normal de la cara de arriba. */
  n: V3;
  /** Giro alrededor de n, rad/s. */
  w: number;
  /** Velocidad angular perpendicular a n: el aleteo. */
  tumble: V3;
  /** Segundos desde que salio de la mano. */
  t: number;
  mode: ChapaMode;
  /** Angulo acumulado de giro, solo para dibujarla. */
  spinAngle: number;
  /** En el piso: rueda de canto (rola lejos) o resbala acostada. */
  onEdge: boolean;
  bounces: number;
  /** Cuanto se acuesta en vuelo (precesion). 1 al lanzarla, menos despues del batazo. */
  kp: number;
}

export function newChapa(p: V3, v: V3, n: V3, w: number, tumble: V3 = v3()): Chapa {
  return { p, v, n: norm(n), w, tumble, t: 0, mode: 'air', spinAngle: 0, onEdge: false, bounces: 0, kp: 1 };
}

export function cloneChapa(c: Chapa): Chapa {
  return {
    p: { ...c.p },
    v: { ...c.v },
    n: { ...c.n },
    w: c.w,
    tumble: { ...c.tumble },
    t: c.t,
    mode: c.mode,
    spinAngle: c.spinAngle,
    onEdge: c.onEdge,
    bounces: c.bounces,
    kp: c.kp,
  };
}

/** Una fuerza extra sobre la chapa: asi se hacen los poderes. Devuelve aceleracion. */
export type ForceFn = (c: Chapa, dt: number) => V3 | null;

/** Aceleracion aerodinamica mas gravedad. */
export function aeroAccel(c: Chapa): V3 {
  const s = len(c.v);
  const g = v3(0, -GRAVITY, 0);
  if (s < 0.05) return g;
  const vh = mul(c.v, 1 / s);
  const vn = dot(vh, c.n);
  const sinA = -vn;
  const cosA = Math.sqrt(Math.max(0, 1 - vn * vn));
  const lraw = addScaled(c.n, vh, -vn);
  const ll = len(lraw);
  const q = AERO.K * s * s;
  const cd = AERO.CD0 + AERO.CDA * sinA * sinA;
  let a = addScaled(g, vh, -q * cd);
  if (ll > 1e-6) {
    const cl = AERO.CL0 + AERO.CLMAX * 2 * sinA * cosA;
    a = addScaled(a, lraw, (q * cl) / ll);
  }
  // Magnus: el giro arrastra aire y empuja de lado.
  a = addScaled(a, cross(c.n, c.v), AERO.KMAG * c.w);
  return a;
}

/** Un paso de vuelo libre. No mira choques. */
export function stepAir(c: Chapa, dt: number, extra?: ForceFn | null): void {
  let a = aeroAccel(c);
  if (extra) {
    const e = extra(c, dt);
    if (e) a = add(a, e);
  }
  // Euler semi-implicito: estable para este arrastre con dt <= 1/240.
  c.v = addScaled(c.v, a, dt);
  c.p = addScaled(c.p, c.v, dt);

  const s = len(c.v);
  if (s > 0.5) {
    const vh = mul(c.v, 1 / s);
    const vn = dot(vh, c.n);
    const sinA = -vn;
    const cosA = Math.sqrt(Math.max(0, 1 - vn * vn));
    // Precesion: el momento de cabeceo acuesta el disco alrededor de su direccion de vuelo.
    const wAbs = Math.abs(c.w);
    const roll = (-Math.sign(c.w || 1) * AERO.KP * c.kp * (sinA - AERO.TRIM) * cosA * s * s) / (wAbs + AERO.W0);
    if (roll !== 0) c.n = rotateAxis(c.n, vh, roll * dt);
    // Aleteo: sin giro que lo sostenga, el aire lo voltea.
    const unstable = 1 / (1 + (wAbs / AERO.WSTAB) * (wAbs / AERO.WSTAB));
    if (unstable > 0.02) {
      const lraw = addScaled(c.n, vh, -vn);
      const ll = len(lraw);
      if (ll > 1e-5) {
        const axis = norm(cross(vh, lraw));
        c.tumble = addScaled(c.tumble, axis, AERO.KT * sinA * cosA * s * s * unstable * dt);
      }
    }
  }
  const tl = len(c.tumble);
  if (tl > 1e-6) {
    c.tumble = reject(c.tumble, c.n);
    const t2 = len(c.tumble);
    if (t2 > AERO.TUMBLE_MAX) c.tumble = mul(c.tumble, AERO.TUMBLE_MAX / t2);
    c.n = norm(add(c.n, mul(cross(c.tumble, c.n), dt)));
    c.tumble = mul(c.tumble, Math.max(0, 1 - AERO.TUMBLE_DAMP * dt));
  }
  c.w *= 1 - AERO.SPIN_DECAY * dt;
  c.spinAngle += c.w * dt;
  c.t += dt;
}

// ------------------------------------------------------------ piso y paredes

export type ImpactKind = 'piso' | 'pared' | 'carro' | 'techo' | 'poste' | 'cosa' | 'acera';

export interface Impact {
  kind: ImpactKind;
  p: V3;
  speed: number;
  /** Cayo arriba de algo alto: se embarco. */
  roof: boolean;
  name?: string;
}

const REST: Record<string, number> = { wall: 0.34, car: 0.46, roof: 0.22, pole: 0.3, prop: 0.28, ground: 0.3 };

const IMPACT_KIND: Record<string, ImpactKind> = {
  wall: 'pared',
  car: 'carro',
  roof: 'techo',
  pole: 'poste',
  prop: 'cosa',
  ground: 'acera',
};

function bounce(c: Chapa, n: V3, e: number, fric: number, rng: Rng): void {
  const vn = dot(c.v, n);
  if (vn >= 0) return;
  const vt = addScaled(c.v, n, -vn);
  // Una chapa cae de canto o de plano: el rebote sale irregular.
  const jitter = 0.75 + rng.next() * 0.5;
  c.v = add(mul(vt, 1 - fric), mul(n, -vn * e * jitter));
  // Tras el golpe pierde giro y queda aleteando.
  c.w *= 0.35;
  const kick = anyPerp(c.n);
  c.tumble = addScaled(c.tumble, rotateAxis(kick, c.n, rng.next() * 6.283), 14 + 12 * rng.next());
  c.bounces++;
}

/**
 * Avanza la chapa un paso con choques contra piso y cajas. Devuelve el impacto
 * si hubo uno. Con la chapa en el piso la mueve por rozamiento.
 */
export function stepWorld(c: Chapa, dt: number, stage: StageGeom, rng: Rng, extra?: ForceFn | null): Impact | null {
  if (c.mode === 'rest' || c.mode === 'held') return null;
  if (c.mode === 'ground') return stepGround(c, dt, stage, rng);

  stepAir(c, dt, extra);
  const r = CHAPA_R * 0.6;
  let impact: Impact | null = null;

  const hit = firstBoxHit(stage, c.p, r);
  if (hit) {
    impact = resolveBox(c, hit, stage, rng);
  } else if (c.p.y <= 0.006) {
    const speed = len(c.v);
    c.p.y = 0.006;
    impact = { kind: 'piso', p: { ...c.p }, speed, roof: false };
    const vy = -c.v.y;
    bounce(c, v3(0, 1, 0), REST.ground, 0.28, rng);
    if (vy < 1.4 || c.v.y < 0.75) settle(c, rng);
  }
  return impact;
}

function resolveBox(c: Chapa, hit: BoxHit, stage: StageGeom, rng: Rng): Impact {
  const speed = len(c.v);
  c.p = addScaled(c.p, hit.n, hit.depth + 1e-4);
  const tag = hit.box.tag;
  const topY = hit.box.c.y + hit.box.h.y;
  const roof = hit.top && (tag === 'roof' || topY >= stage.roofMinY);
  const impact: Impact = {
    kind: roof ? 'techo' : IMPACT_KIND[tag] ?? 'pared',
    p: { ...c.p },
    speed,
    roof,
    name: hit.box.name,
  };
  if (roof) {
    // Se quedo arriba.
    c.v = v3();
    c.mode = 'rest';
    return impact;
  }
  const vy = -dot(c.v, hit.n);
  // Una malla se la traga: cede, la frena y la deja caer.
  const malla = hit.box.name?.startsWith('red_');
  bounce(c, hit.n, malla ? 0.05 : (REST[tag] ?? 0.3), malla ? 0.85 : 0.3, rng);
  if (hit.top && (vy < 1.4 || c.v.y < 0.75)) {
    // Quedo sobre algo bajo (la acera).
    c.p.y = topY + 0.006;
    settle(c, rng);
  }
  return impact;
}

function settle(c: Chapa, rng: Rng): void {
  c.mode = 'ground';
  c.v.y = 0;
  // A veces la chapa queda rodando de canto y se va lejos: el rolin.
  const sp = Math.hypot(c.v.x, c.v.z);
  c.onEdge = sp > 3 && rng.chance(0.25);
  if (!c.onEdge) c.n = v3(0, rng.chance(0.5) ? 1 : -1, 0);
}

function stepGround(c: Chapa, dt: number, stage: StageGeom, rng: Rng): Impact | null {
  const sp = Math.hypot(c.v.x, c.v.z);
  if (sp < 0.12) {
    c.v = v3();
    c.mode = 'rest';
    c.onEdge = false;
    return null;
  }
  // De canto rola, pero en asfalto bravo no dura: se acuesta al rato.
  if (c.onEdge && rng.chance(dt * 1.3)) {
    c.onEdge = false;
    c.n = v3(0, 1, 0);
  }
  // Acostada raspa y se va trabando con los dientes. De canto rola.
  const mu = c.onEdge ? 0.3 : 0.95;
  const dec = mu * GRAVITY * dt;
  const k = Math.max(0, sp - dec) / sp;
  c.v.x *= k;
  c.v.z *= k;
  c.p.x += c.v.x * dt;
  c.p.z += c.v.z * dt;
  if (c.onEdge) {
    // De canto: el eje queda horizontal, perpendicular al avance, y va bailando.
    const dir = norm(v3(c.v.x, 0, c.v.z));
    c.n = norm(v3(-dir.z, 0.05 * Math.sin(c.t * 9), dir.x));
    c.spinAngle += (sp / CHAPA_R) * dt;
    if (sp < 1.1) {
      c.onEdge = false;
      c.n = v3(0, 1, 0);
    }
  } else {
    c.spinAngle += c.w * dt;
    c.w *= 1 - 3.5 * dt;
  }
  c.t += dt;
  // Choque lateral con brocales, paredes, el carro.
  const probe = v3(c.p.x, c.p.y + 0.02, c.p.z);
  const hit = firstBoxHit(stage, probe, CHAPA_R);
  if (hit && !hit.top) {
    const speed = sp;
    c.p.x += hit.n.x * (hit.depth + 1e-4);
    c.p.z += hit.n.z * (hit.depth + 1e-4);
    const vn = c.v.x * hit.n.x + c.v.z * hit.n.z;
    if (vn < 0) {
      c.v.x -= 1.3 * vn * hit.n.x;
      c.v.z -= 1.3 * vn * hit.n.z;
      c.v.x *= 0.6;
      c.v.z *= 0.6;
      if (rng.chance(0.6)) c.onEdge = false;
    }
    return { kind: IMPACT_KIND[hit.box.tag] ?? 'pared', p: { ...c.p }, speed, roof: false, name: hit.box.name };
  }
  return null;
}

/** Simula hasta cruzar un plano dado por punto y normal. Devuelve el punto de cruce. */
export function flyToPlane(
  c0: Chapa,
  planeP: V3,
  planeN: V3,
  dt: number,
  extra: ForceFn | null,
  maxT = 4,
): { p: V3; t: number; v: V3; hitGround: boolean } | null {
  const c = cloneChapa(c0);
  let prev = dot(sub(c.p, planeP), planeN);
  let hitGround = false;
  const steps = Math.ceil(maxT / dt);
  for (let i = 0; i < steps; i++) {
    const p0 = c.p;
    stepAir(c, dt, extra);
    if (c.p.y <= 0.006) hitGround = true;
    const d = dot(sub(c.p, planeP), planeN);
    if (prev > 0 && d <= 0) {
      const f = prev / (prev - d);
      return {
        p: add(p0, mul(sub(c.p, p0), f)),
        t: c.t - dt * (1 - f),
        v: { ...c.v },
        hitGround,
      };
    }
    prev = d;
    if (c.p.y < -3) break;
  }
  return null;
}

export { clamp };
