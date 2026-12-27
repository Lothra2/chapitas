// El repertorio. Cada pitcheo es una forma de soltar la chapa (velocidad,
// inclinacion, giro) y, en los poderes, una fuerza extra que exagera lo que la
// fisica ya hace. La punteria se resuelve simulando: el pitcher apunta a un
// punto de la boca de la gavera y se busca el angulo de salida que llega ahi.

import { V3, v3, add, addScaled, cross, dot, mul, norm, rotateAxis, sub, DEG, clamp, smoothstep, len } from './vec';
import { Chapa, ForceFn, newChapa, flyToPlane, cloneChapa, stepAir } from './chapa';
import { FIELD, GRAVITY, DT, gaveraPoint, GaveraGeom } from './field';

export type Delivery = 'lateral' | 'submarino';

export type PowerKind =
  | 'none'
  | 'abeja'
  | 'flamenco'
  | 'pelicano'
  | 'frenazo'
  | 'espiral'
  | 'sube'
  | 'hacha'
  | 'teleferico'
  | 'mango'
  | 'corte'
  | 'aleteo';

export interface PitchDef {
  id: string;
  name: string;
  /** Una linea que lo describe en la carta. */
  blurb: string;
  delivery: Delivery;
  /** m/s al soltar, con el brazo a fondo. */
  speed: number;
  /** Grados que se acuesta el disco de lado. 90 es de canto, como rueda. */
  bank: number;
  /** Grados de nariz arriba. */
  pitchUp: number;
  /** Giro en rad/s. El signo decide hacia donde se acuesta y como muerde el aire. */
  spin: number;
  /** Aleteo inicial, rad/s. */
  tumble: number;
  power: PowerKind;
  /** Chapas de poder que cuesta. 0 es un pitcheo normal. */
  cost: number;
  /** Cuanto se le escapa al pitcher: multiplica el error. */
  wild: number;
  /** Color de la estela. */
  color: number;
  /** Que tan dificil es de leer para el bateador, 0 a 1. */
  trick: number;
}

export const PITCHES: PitchDef[] = [
  {
    id: 'goldo',
    name: 'El Goldo',
    blurb: 'Gorda y lenta, flotando. Fácil de tirar, fácil de batear.',
    delivery: 'lateral',
    speed: 14.5,
    bank: 4,
    pitchUp: 5,
    spin: 260,
    tumble: 0,
    power: 'none',
    cost: 0,
    wild: 0.7,
    color: 0xffd27a,
    trick: 0.05,
  },
  {
    id: 'guajiro',
    name: 'Guajiro Salvaje',
    blurb: 'A todo brazo y sin modales. Rápida y se abre al final.',
    delivery: 'lateral',
    speed: 25.5,
    bank: -14,
    pitchUp: 1.5,
    spin: 420,
    tumble: 0,
    power: 'none',
    cost: 0,
    wild: 1.55,
    color: 0xff5a36,
    trick: 0.35,
  },
  {
    id: 'lenadora',
    name: 'La Leñadora',
    blurb: 'De canto y con hacha: viene alta y se desploma.',
    delivery: 'lateral',
    speed: 21,
    bank: 86,
    pitchUp: 0,
    spin: 380,
    tumble: 0,
    power: 'hacha',
    cost: 0,
    wild: 1.1,
    color: 0xc9773a,
    trick: 0.5,
  },
  {
    id: 'subeero',
    name: 'El Subeeeero',
    blurb: 'Sale de abajo y sube cuando ya le tiraste.',
    delivery: 'submarino',
    speed: 20.5,
    bank: 0,
    pitchUp: 9,
    spin: 400,
    tumble: 0,
    power: 'sube',
    cost: 0,
    wild: 1.1,
    color: 0x7ad1ff,
    trick: 0.55,
  },
  {
    id: 'sifrino',
    name: 'Sifrino de Bellomonte',
    blurb: 'Curva amplia y elegante. Se pasea antes de entrar.',
    delivery: 'lateral',
    speed: 17,
    bank: 34,
    pitchUp: 6,
    spin: 330,
    tumble: 0,
    power: 'none',
    cost: 0,
    wild: 1.0,
    color: 0xf4a6d7,
    trick: 0.45,
  },
  {
    id: 'ponsigue',
    name: 'Ponsigué',
    blurb: 'Parece recta. Al final se corre una cuarta.',
    delivery: 'lateral',
    speed: 22.5,
    bank: -6,
    pitchUp: 2,
    spin: 380,
    tumble: 0,
    power: 'corte',
    cost: 0,
    wild: 1.0,
    color: 0xb9e36a,
    trick: 0.65,
  },
  {
    id: 'polqueria',
    name: 'El Polquería',
    blurb: 'Una polquería de pitcheo: aletea y ni ella sabe dónde cae.',
    delivery: 'lateral',
    speed: 16,
    bank: 10,
    pitchUp: 4,
    spin: 150,
    tumble: 0,
    power: 'aleteo',
    cost: 0,
    wild: 1.7,
    color: 0xd8d2c4,
    trick: 0.7,
  },
  {
    id: 'mango',
    name: 'Mango Bajito',
    blurb: 'Se ve facilita y se hunde debajo del palo.',
    delivery: 'submarino',
    speed: 18,
    bank: 3,
    pitchUp: 3,
    spin: 300,
    tumble: 0,
    power: 'mango',
    cost: 0,
    wild: 0.9,
    color: 0xffb02e,
    trick: 0.5,
  },
  {
    id: 'teleferico',
    name: 'El Teleférico',
    blurb: 'Sube en diagonal como pa el Ávila y se baja en la estación.',
    delivery: 'submarino',
    speed: 17.5,
    bank: -18,
    pitchUp: 8,
    spin: 340,
    tumble: 0,
    power: 'teleferico',
    cost: 0,
    wild: 1.2,
    color: 0x9ad0c2,
    trick: 0.6,
  },
  // ----- poderes
  {
    id: 'polinizame',
    name: 'Polinízame',
    blurb: 'PODER. Zumba y zigzaguea como abeja brava.',
    delivery: 'lateral',
    speed: 19,
    bank: 0,
    pitchUp: 3,
    spin: 520,
    tumble: 0,
    power: 'abeja',
    cost: 2,
    wild: 0.9,
    color: 0xffe23b,
    trick: 0.9,
  },
  {
    id: 'flamenco',
    name: 'Reggaetón con Flamenco',
    blurb: 'PODER. Dos quiebres: perrea pa un lado y zapatea pal otro.',
    delivery: 'lateral',
    speed: 20,
    bank: 12,
    pitchUp: 3,
    spin: 380,
    tumble: 0,
    power: 'flamenco',
    cost: 2,
    wild: 0.9,
    color: 0xff3d7f,
    trick: 0.95,
  },
  {
    id: 'pelicano',
    name: 'El Pelícano de Nieto',
    blurb: 'PODER. Planea alto, mira pa abajo y se clava.',
    delivery: 'lateral',
    speed: 16.5,
    bank: 0,
    pitchUp: 7,
    spin: 300,
    tumble: 0,
    power: 'pelicano',
    cost: 3,
    wild: 0.8,
    color: 0x8fd3ff,
    trick: 0.9,
  },
  {
    id: 'camionetica',
    name: 'La Camionetica',
    blurb: 'PODER. Frena en seco a media cuadra y arranca otra vez.',
    delivery: 'lateral',
    speed: 23,
    bank: 0,
    pitchUp: 3,
    spin: 380,
    tumble: 0,
    power: 'frenazo',
    cost: 2,
    wild: 0.9,
    color: 0x5fe0b0,
    trick: 1.0,
  },
  {
    id: 'guarapita',
    name: 'La Guarapita',
    blurb: 'PODER. Viene en espiral, prendida y dando vueltas.',
    delivery: 'submarino',
    speed: 18.5,
    bank: 0,
    pitchUp: 4,
    spin: 460,
    tumble: 0,
    power: 'espiral',
    cost: 3,
    wild: 0.9,
    color: 0xc77dff,
    trick: 1.0,
  },
];

export const PITCH_BY_ID: Record<string, PitchDef> = Object.fromEntries(PITCHES.map((p) => [p.id, p]));

/** De donde sale la chapa segun el movimiento. Se puede pisar con los datos de la captura. */
export const RELEASE: Record<Delivery, { pos: V3; tRelease: number; tEnd: number }> = {
  lateral: { pos: v3(-0.74, 1.3, FIELD.rubberZ + 1.25), tRelease: 1.55, tEnd: 2.6 },
  submarino: { pos: v3(-0.58, 0.66, FIELD.rubberZ + 1.3), tRelease: 1.45, tEnd: 2.5 },
};

export interface PitchCall {
  pitchId: string;
  /** Punto de mira en la boca de la gavera: -1..1 es adentro, mas alla es bola a proposito. */
  aimU: number;
  aimV: number;
  /** 0..1, cuanto brazo le mete. */
  effort: number;
  /** Error de ejecucion, en metros en el plano de la gavera. */
  errU: number;
  errV: number;
  /** Error relativo de velocidad. */
  errSpeed: number;
  seed: number;
}

export interface Launch {
  def: PitchDef;
  call: PitchCall;
  release: V3;
  target: V3;
  chapa: Chapa;
  power: ForceFn | null;
  /** Vuelo previsto hasta el plano de contacto. */
  tToPlate: number;
  /** Por donde cruza el plano de contacto si nadie la toca. */
  cross: V3;
  /** Velocidad al cruzar. */
  crossV: V3;
  /** Donde termina en el plano de la gavera (ya con el error). */
  end: V3;
  speed: number;
  /** Cuanto se aparta de la linea recta, en metros (x lateral, y vertical). */
  breakX: number;
  breakY: number;
}

function dirFrom(az: number, el: number): V3 {
  const ce = Math.cos(el);
  return v3(Math.sin(az) * ce, Math.sin(el), Math.cos(az) * ce);
}

/** Normal del disco al soltarlo, dada la direccion de salida. */
function discNormal(f: V3, bankDeg: number, pitchUpDeg: number): V3 {
  const up = v3(0, 1, 0);
  const r = norm(cross(up, f)); // derecha del lanzamiento (+X si va hacia +Z)
  const u = cross(f, r);
  let n = add(mul(u, Math.cos(bankDeg * DEG)), mul(r, Math.sin(bankDeg * DEG)));
  n = rotateAxis(n, r, -pitchUpDeg * DEG);
  return norm(n);
}

/** La fuerza del poder. `u` es el avance de 0 (mano) a 1 (plato). */
export function makePower(def: PitchDef, release: V3, seed: number): ForceFn | null {
  const kind = def.power;
  if (kind === 'none') return null;
  const z0 = release.z;
  const z1 = FIELD.contactZ;
  const span = z1 - z0;
  const ph = ((seed >>> 3) % 1000) / 1000;
  const side = (seed & 1) === 0 ? 1 : -1;
  const g = GRAVITY;
  return (c: Chapa): V3 | null => {
    const u = (c.p.z - z0) / span;
    if (u < 0 || u > 1.35) return null;
    const s = len(c.v);
    switch (kind) {
      case 'abeja': {
        const env = smoothstep(0.08, 0.5, u) * (1 - smoothstep(0.86, 1.0, u));
        const a = 62 * env;
        return v3(
          a * Math.sin(6.2832 * (3.3 * c.t + ph)),
          0.45 * a * Math.sin(6.2832 * (4.6 * c.t + ph * 2)) + 0.35 * g * env,
          0,
        );
      }
      case 'flamenco': {
        const a1 = smoothstep(0.05, 0.2, u) * (1 - smoothstep(0.42, 0.52, u));
        const a2 = smoothstep(0.5, 0.6, u) * (1 - smoothstep(0.88, 1.0, u));
        return v3(side * (16 * a1 - 24 * a2), -0.8 * g * a2 + 0.5 * g * a1, 0);
      }
      case 'pelicano': {
        const hover = 1 - smoothstep(0.52, 0.66, u);
        const dive = smoothstep(0.6, 0.74, u) * (1 - smoothstep(0.9, 1.0, u));
        return v3(0, 0.93 * g * hover - 2.6 * g * dive, 0);
      }
      case 'frenazo': {
        if (s < 0.3) return null;
        // Por tiempo y no por distancia: frena en seco, queda colgada y arranca.
        const brake = smoothstep(0.13, 0.16, c.t) * (1 - smoothstep(0.36, 0.4, c.t));
        const go = smoothstep(0.38, 0.42, c.t) * (1 - smoothstep(0.6, 0.7, c.t));
        const k = brake * 34 * (3.2 - s) + go * 20 * (25 - s);
        const a = mul(c.v, k / s);
        a.y += g * (1.0 * brake + 0.5 * go);
        return a;
      }
      case 'espiral': {
        const env = smoothstep(0.06, 0.3, u) * (1 - smoothstep(0.86, 1.0, u));
        const w = 6.2832 * 2.7;
        const a = 44 * env;
        return v3(a * Math.cos(w * c.t + ph * 6.28), a * Math.sin(w * c.t + ph * 6.28) + 0.3 * g * env, 0);
      }
      case 'sube': {
        const k = smoothstep(0.55, 0.8, u) * (1 - smoothstep(0.9, 1.0, u));
        return v3(0, 1.55 * g * k, 0);
      }
      case 'hacha': {
        const k = smoothstep(0.5, 0.72, u) * (1 - smoothstep(0.9, 1.0, u));
        return v3(0, -2.1 * g * k, 0);
      }
      case 'teleferico': {
        const up = 1 - smoothstep(0.45, 0.6, u);
        const down = smoothstep(0.58, 0.72, u) * (1 - smoothstep(0.9, 1.0, u));
        return v3(side * 4.5 * up, 0.8 * g * up - 1.9 * g * down, 0);
      }
      case 'mango': {
        const k = smoothstep(0.68, 0.86, u) * (1 - smoothstep(0.9, 1.0, u));
        return v3(0, -1.7 * g * k, 0);
      }
      case 'aleteo': {
        // Sin giro que la sostenga, la chapa cabecea y se ladea: se le impone ese
        // vaiven al eje y el aire hace el resto.
        if (s < 1) return null;
        const f = mul(c.v, 1 / s);
        const r = norm(cross(v3(0, 1, 0), f));
        const up = cross(f, r);
        const roll = 0.42 * Math.sin(6.2832 * (2.3 * c.t + ph)) * smoothstep(0.03, 0.2, c.t);
        const pit = 0.1 + 0.2 * Math.sin(6.2832 * (3.1 * c.t + ph * 3));
        let n = add(mul(up, Math.cos(roll)), mul(r, Math.sin(roll)));
        n = rotateAxis(n, r, -pit);
        c.n = norm(n);
        return null;
      }
      case 'corte': {
        const k = smoothstep(0.66, 0.8, u) * (1 - smoothstep(0.92, 1.0, u));
        return v3(-26 * k, -0.25 * g * k, 0);
      }
    }
    return null;
  };
}

function makeChapa(def: PitchDef, release: V3, az: number, el: number, speed: number, seed: number): Chapa {
  const f = dirFrom(az, el);
  const n = discNormal(f, def.bank, def.pitchUp);
  let tumble = v3();
  if (def.tumble > 0) {
    const r = norm(cross(v3(0, 1, 0), f));
    const ang = ((seed >>> 5) % 628) / 100;
    tumble = mul(rotateAxis(r, f, ang), def.tumble);
  }
  return newChapa({ ...release }, mul(f, speed), n, def.spin, tumble);
}

export function effortSpeed(def: PitchDef, effort: number): number {
  return def.speed * (0.8 + 0.2 * clamp(effort, 0, 1.1));
}

/**
 * Busca el angulo de salida que lleva la chapa al punto de mira y le suma el
 * error de ejecucion. Devuelve el lanzamiento listo para volar.
 */
export function solveLaunch(call: PitchCall, gavera: GaveraGeom = FIELD.gavera, releaseOverride?: V3): Launch {
  const def = PITCH_BY_ID[call.pitchId] ?? PITCHES[0];
  const release = releaseOverride ?? RELEASE[def.delivery].pos;
  const speed0 = effortSpeed(def, call.effort);
  const target = gaveraPoint(gavera, call.aimU, call.aimV);
  const power = makePower(def, release, call.seed);

  const to = sub(target, release);
  const D = len(to);
  let az = Math.atan2(to.x, to.z);
  // Arranque balistico: compensa la caida de un tiro sin sustentacion.
  const tGuess = D / (speed0 * 0.85);
  let el = Math.atan2(to.y + 0.5 * GRAVITY * tGuess * tGuess * 0.55, Math.hypot(to.x, to.z));
  let best = { az, el, miss: Infinity };
  let gain = 0.9;
  for (let i = 0; i < 26; i++) {
    const c = makeChapa(def, release, az, el, speed0, call.seed);
    const hit = flyToPlane(c, target, gavera.an, DT, power, 4);
    if (!hit) {
      el += 3 * DEG;
      continue;
    }
    const d = sub(hit.p, target);
    const mx = dot(d, gavera.ax);
    const my = dot(d, gavera.au);
    const miss = Math.hypot(mx, my);
    if (miss < best.miss) best = { az, el, miss };
    else gain = Math.max(0.35, gain * 0.7);
    if (miss < 0.002) break;
    az -= (gain * mx) / D;
    el -= (gain * my * 0.9) / D;
    el = clamp(el, -25 * DEG, 50 * DEG);
  }
  az = best.az;
  el = best.el;

  // Error de ejecucion: se le va de lado, alta o baja, y con mas o menos brazo.
  const azE = az + call.errU / D;
  const elE = el + call.errV / D;
  const speed = speed0 * (1 + call.errSpeed);
  const chapa = makeChapa(def, release, azE, elE, speed, call.seed);

  const plateP = v3(0, 0, FIELD.contactZ);
  const cross0 = flyToPlane(chapa, plateP, v3(0, 0, -1), DT, power, 4);
  const endHit = flyToPlane(chapa, gavera.c, gavera.an, DT, power, 4);
  const crossP = cross0 ? cross0.p : addScaled(release, dirFrom(azE, elE), D);
  const tToPlate = cross0 ? cross0.t : D / speed;

  // Quiebre: distancia maxima a la linea recta entre la mano y el cruce.
  let breakX = 0;
  let breakY = 0;
  {
    const c = cloneChapa(chapa);
    const steps = Math.ceil(tToPlate / DT);
    const line = sub(crossP, release);
    const ll = len(line) || 1;
    for (let i = 0; i < steps; i++) {
      stepAir(c, DT, power);
      const f = clamp(dot(sub(c.p, release), line) / (ll * ll), 0, 1);
      const on = addScaled(release, line, f);
      const dx = c.p.x - on.x;
      const dy = c.p.y - on.y;
      if (Math.abs(dx) > Math.abs(breakX)) breakX = dx;
      if (Math.abs(dy) > Math.abs(breakY)) breakY = dy;
    }
  }

  return {
    def,
    call,
    release: { ...release },
    target,
    chapa,
    power,
    tToPlate,
    cross: crossP,
    crossV: cross0 ? cross0.v : mul(dirFrom(azE, elE), speed),
    end: endHit ? endHit.p : target,
    speed,
    breakX,
    breakY,
  };
}

/**
 * La ventana sobre el plato por la que pasan las chapas que terminan en la
 * gavera. Es la zona de strike que ve el bateador.
 */
export function strikeWindow(release: V3 = RELEASE.lateral.pos, gavera: GaveraGeom = FIELD.gavera): {
  cx: number;
  cy: number;
  hw: number;
  hh: number;
} {
  const zc = FIELD.contactZ;
  const back = gavera.c.z - zc;
  const f = back / (gavera.c.z - release.z);
  // Una chapa que planea llega bajando unos 5 grados.
  const drop = Math.tan(5 * DEG) * back;
  return {
    cx: gavera.c.x + (release.x - gavera.c.x) * f,
    cy: gavera.c.y + drop,
    hw: gavera.hw * (1 - f) + 0.02,
    hh: gavera.hh * (1 - f) * Math.cos(12 * DEG) + 0.035,
  };
}
