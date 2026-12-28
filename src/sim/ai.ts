// La maquina: pitcher y bateador controlados por el juego, con tres niveles.
// La dificultad tambien define cuanta ayuda recibe el jugador humano.

import { Rng } from './rng';
import { PITCHES, PitchCall, PitchDef, Launch } from './pitches';
import { MatchState, fielding } from './rules';
import { SwingInput } from './swing';
import { ADELANTO, type AMano } from './play';
import { DT, FIELD, gaveraLocal } from './field';
import { clamp } from './vec';

export type DifficultyId = 'facil' | 'normal' | 'dificil';

export interface Difficulty {
  id: DifficultyId;
  label: string;
  // --- ayudas al humano
  /** Radio efectivo del palo, metros (el real es 0.012). */
  batR: number;
  /** Perdon de tiempo en el swing, 0..1. */
  timingAssist: number;
  /** Cuanto se va sola la mira del bateador hacia la chapa, 0..1. */
  aimAssist: number;
  /** Paso del reloj en el ultimo tramo cuando se batea sin camara lenta: 1 es tiempo real. */
  slowmo: number;
  /** Y con camara lenta, en un pitcheo comun. */
  lenta: number;
  /** Cuanto dice la verdad la pista cuando se asoma y cuando ya hay que darle, 0..1. */
  verdad: [number, number];
  /** Si sale el aro que se cierra cuando hay que darle, y si la mira avisa que esta bien puesta. */
  aro: boolean;
  /** Error base del pitcher humano, metros por unidad de fallo del gesto. */
  pitchErr: number;
  // --- la maquina
  cpuPitchErr: number; // metros, desviacion
  cpuEffort: [number, number];
  cpuTimingErr: number; // segundos
  cpuAimErr: number; // metros
  cpuEye: number; // 0..1, que tan bien distingue bola de strike
  cpuPower: number; // probabilidad de usar poder si lo tiene
  cpuBatR: number; // radio efectivo del palo de la maquina
  cpuRitmo: number; // cuanto lo descuadra un cambio de velocidad, segundos por segundo
  cpuFieldSkill: number; // manos de sus fildeadores
  myFieldSkill: number; // manos de los fildeadores del humano
  /** Cuando quien juega lleva la mano del que fildea. */
  mano: AMano & {
    /** Segundos de reloj que dura la camara lenta. */
    dura: number;
    /** Como agarra mas, la maquina batea mejor: por cuanto se multiplican sus errores. */
    bate: number;
  };
}

export const DIFFICULTY: Record<DifficultyId, Difficulty> = {
  facil: {
    id: 'facil',
    label: 'Pana',
    batR: 0.043,
    timingAssist: 0.42,
    aimAssist: 0.28,
    slowmo: 0.5,
    lenta: 0.26,
    verdad: [0.4, 0.95],
    aro: true,
    pitchErr: 0.16,
    cpuPitchErr: 0.12,
    cpuEffort: [0.0, 0.45],
    cpuTimingErr: 0.032,
    cpuAimErr: 0.07,
    cpuEye: 0.45,
    cpuPower: 0.25,
    cpuBatR: 0.04,
    cpuRitmo: 0.26,
    cpuFieldSkill: 0.7,
    myFieldSkill: 0.95,
    mano: { radio: 0.28, baila: 0, dura: 1.8, bate: 0.5 },
  },
  normal: {
    id: 'normal',
    label: 'Callejero',
    batR: 0.036,
    timingAssist: 0.28,
    aimAssist: 0.24,
    slowmo: 0.68,
    lenta: 0.32,
    verdad: [0.3, 0.85],
    aro: true,
    pitchErr: 0.22,
    cpuPitchErr: 0.14,
    cpuEffort: [0.3, 0.85],
    cpuTimingErr: 0.02,
    cpuAimErr: 0.055,
    cpuEye: 0.65,
    cpuPower: 0.5,
    cpuBatR: 0.04,
    cpuRitmo: 0.2,
    cpuFieldSkill: 0.85,
    myFieldSkill: 0.85,
    mano: { radio: 0.21, baila: 0, dura: 1.45, bate: 0.55 },
  },
  dificil: {
    id: 'dificil',
    label: 'Leyenda del barrio',
    batR: 0.027,
    timingAssist: 0.1,
    aimAssist: 0.06,
    slowmo: 0.88,
    lenta: 0.45,
    verdad: [0.3, 0.9],
    aro: false,
    pitchErr: 0.3,
    cpuPitchErr: 0.09,
    cpuEffort: [0.6, 1.0],
    cpuTimingErr: 0.0165,
    cpuAimErr: 0.046,
    cpuEye: 0.82,
    cpuPower: 0.75,
    cpuBatR: 0.036,
    cpuRitmo: 0.13,
    cpuFieldSkill: 0.95,
    myFieldSkill: 0.75,
    mano: { radio: 0.17, baila: 0.3, dura: 1.1, bate: 0.52 },
  },
};

/** El pitcher de la maquina elige pitcheo, mira y ejecucion. */
export function cpuPitch(m: MatchState, d: Difficulty, rng: Rng, lastId?: string): PitchCall {
  const team = fielding(m);
  const power = m.power[team];
  const ahead = m.strikes - m.balls; // > 0: el pitcher manda
  const pool: PitchDef[] = [];
  const weights: number[] = [];
  for (const p of PITCHES) {
    if (p.cost > power) continue;
    let w = 1;
    if (p.cost > 0) {
      // Los poderes se guardan para rematar.
      w = d.cpuPower * (m.strikes === 2 ? 3.2 : 0.7) * (m.bases.some(Boolean) ? 1.5 : 1);
    } else {
      if (p.id === 'goldo') w = m.balls === 3 ? 2.4 : 0.6;
      if (p.id === 'guajiro') w = ahead <= 0 ? 1.6 : 1.0;
      if (p.trick > 0.5) w *= m.strikes === 2 ? 1.7 : 0.9;
      if (m.balls === 3) w *= 1.5 - p.wild * 0.5;
    }
    if (p.id === lastId) w *= 0.45;
    pool.push(p);
    weights.push(w);
  }
  const def = rng.weighted(pool, weights);

  // La mira: con ventaja busca las esquinas y afuera, con tres bolas va al medio.
  let u: number;
  let v: number;
  if (m.balls === 3) {
    u = rng.range(-0.45, 0.45);
    v = rng.range(-0.45, 0.45);
  } else if (m.strikes === 2 && rng.chance(0.5 + 0.2 * d.cpuEye)) {
    // Carnada: justo afuera, para que le tire.
    const ang = rng.range(0, 6.283);
    u = Math.cos(ang) * rng.range(1.15, 1.6);
    v = Math.sin(ang) * rng.range(1.15, 1.6);
  } else {
    const ang = rng.range(0, 6.283);
    const r = rng.range(0.25, 0.95);
    u = Math.cos(ang) * r;
    v = Math.sin(ang) * r;
  }
  const err = d.cpuPitchErr * def.wild;
  return {
    pitchId: def.id,
    aimU: u,
    aimV: v,
    effort: rng.range(d.cpuEffort[0], d.cpuEffort[1]),
    errU: rng.gauss() * err,
    errV: rng.gauss() * err * 0.8,
    errSpeed: rng.gauss() * 0.02,
    seed: rng.u32(),
  };
}

/** Lo que recuerda el bateador de la maquina: con que lo vienen trabajando. */
export interface Memoria {
  id: string;
  /** Segundos que tardo la ultima en llegar al plato. */
  llegada: number;
  /** Cuantas iguales van seguidas. */
  seguidas: number;
}

export function recuerda(mem: Memoria | null, launch: Launch): Memoria {
  const id = launch.def.id;
  return { id, llegada: launch.tToPlate, seguidas: mem && mem.id === id ? mem.seguidas + 1 : 1 };
}

/**
 * Que le hace la memoria al swing. Si le repiten el pitcheo lo lee, y si le
 * cambian la velocidad el cuerpo sale con el ritmo de la anterior: `ritmo`
 * negativo es que se adelanta.
 */
export function lectura(mem: Memoria | null | undefined, launch: Launch, d: Difficulty): { error: number; ritmo: number } {
  if (!mem) return { error: 1, ritmo: 0 };
  const rep = mem.id === launch.def.id ? Math.min(3, mem.seguidas) : 0;
  return { error: [1.08, 0.96, 0.86, 0.77][rep], ritmo: clamp((mem.llegada - launch.tToPlate) * d.cpuRitmo, -0.045, 0.03) };
}

/**
 * El bateador de la maquina mira el lanzamiento y decide. Devuelve el swing
 * programado o null si la deja pasar.
 */
export function cpuSwing(
  launch: Launch,
  m: MatchState,
  d: Difficulty,
  rng: Rng,
  tRelease: number,
  mem?: Memoria | null,
): SwingInput | null {
  const def = launch.def;
  const { error: lee, ritmo } = lectura(mem, launch, d);
  // Donde cree que va a terminar: la verdad mas un error que crece con el engano.
  const loc = gaveraLocal(FIELD.gavera, launch.end);
  const blur = (1 - d.cpuEye) * (0.5 + def.trick) * lee;
  const u = loc.x / FIELD.gavera.hw + rng.gauss() * blur * 0.9;
  const v = loc.y / FIELD.gavera.hh + rng.gauss() * blur * 0.9;
  const out = Math.max(Math.abs(u), Math.abs(v));
  let pSwing: number;
  if (out < 1.05) pSwing = 0.62 + 0.2 * d.cpuEye + (m.strikes === 2 ? 0.16 : 0) - (m.balls === 3 && m.strikes < 2 ? 0.1 : 0);
  else pSwing = clamp(0.55 - (out - 1.05) * (0.6 + d.cpuEye), 0.02, 0.6) + (m.strikes === 2 ? 0.15 : 0);
  if (!rng.chance(clamp(pSwing, 0, 0.97))) return null;

  const power = m.strikes < 2 && rng.chance(0.22);
  const T = power ? 0.17 : 0.15;
  const tErr = rng.gauss() * d.cpuTimingErr * (1 + 0.9 * def.trick) * lee + ritmo;
  const aErr = d.cpuAimErr * (1 + 0.8 * def.trick) * lee;
  const t0 = tRelease + launch.tToPlate - ADELANTO - T + tErr;
  return {
    tick: Math.max(1, Math.round(t0 / DT)),
    // Apunta por debajo del centro para elevarla: a veces linea, a veces globo.
    aimX: launch.cross.x + rng.gauss() * aErr,
    aimY: launch.cross.y - rng.range(0.006, 0.034) + rng.gauss() * aErr,
    power,
  };
}

/** Error de ejecucion del pitcher humano a partir de la calidad de su gesto. */
export function humanPitchError(
  def: PitchDef,
  d: Difficulty,
  gestureU: number,
  gestureV: number,
  rng: Rng,
): { errU: number; errV: number; errSpeed: number } {
  // gestureU/V: desvio del gesto, -1..1. Mas un temblor minimo para que nunca sea robotico.
  const k = d.pitchErr * def.wild;
  return {
    errU: gestureU * k + rng.gauss() * k * 0.12,
    errV: gestureV * k + rng.gauss() * k * 0.12,
    errSpeed: rng.gauss() * 0.012,
  };
}
