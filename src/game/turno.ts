// Lo que se le ayuda a quien batea: el reloj que se frena cuando la chapa viene
// llegando y el aro que se cierra cuando hay que darle. Nada de esto le cambia el
// camino a la chapa, y en linea los dos lados sacan la misma cuenta.

import type { Difficulty } from '../sim/ai';
import type { PlaySim } from '../sim/play';
import { DT, FIELD, GRAVITY } from '../sim/field';

/** Sale a su velocidad y se frena en esta parte del camino. */
const DESDE = 0.3;
/** De aqui en adelante ya ni el swing mas apurado llega: el reloj se suelta. */
const HASTA = 0.95;
/** Entre estos dos puntos del camino la pista pasa de enganar a decir por donde es. */
const ASOMA = 0.2;
const CLARA = 0.52;
/** Lo que queda para decidir en un pitcheo comun, en segundos de jugada. */
const COMUN = 0.23;

/**
 * El segundo de la jugada en que conviene tocar BATEA. El palo perdona mas al que le da
 * un pelo tarde que al que se adelanta, y el dedo siempre llega un pelo tarde.
 */
export const momento = (sim: PlaySim): number => sim.idealSwingTick(false) * DT + 0.01;

const frena = (sim: PlaySim): number => sim.tRelease + sim.launch.tToPlate * DESDE;

/** A que paso corre el reloj mientras la chapa viene y nadie le ha tirado. */
export function reloj(sim: PlaySim, d: Difficulty, lenta: boolean): number {
  if (sim.phase !== 'vuelo' || sim.contact || sim.swing) return 1;
  const prog = sim.flightTime / Math.max(0.05, sim.launch.tToPlate);
  if (!lenta) return prog > DESDE && prog < 1.08 ? d.slowmo : 1;
  if (prog <= DESDE || prog >= HASTA) return 1;
  // Las rapidas se frenan mas que las lentas, sin emparejarlas: una rapida sigue siendo rapida.
  const queda = Math.max(0.06, momento(sim) - frena(sim));
  return Math.min(1, d.lenta * Math.sqrt(queda / COMUN));
}

/** Cuanto le falta al aro para cerrar: 1 cuando se frena el reloj, 0 cuando hay que darle, negativo si ya paso. */
export const falta = (sim: PlaySim): number => (momento(sim) - sim.time) / Math.max(0.06, momento(sim) - frena(sim));

/** Que parte del camino lleva la chapa: 0 al salir de la mano, 1 en el plato. */
export const camino = (sim: PlaySim): number => sim.flightTime / Math.max(0.05, sim.launch.tToPlate);

/**
 * Por donde va a cruzar. Al principio dice por donde cruzaria si siguiera derecho, que asi es
 * como enganan los pitcheos que quiebran, y se va corrigiendo hacia la verdad con tiempo de sobra
 * para llevar la mira. Cuanto dice la verdad lo pone la dificultad.
 */
export function pista(sim: PlaySim, d: Difficulty): { x: number; y: number } | null {
  const c = sim.chapa;
  if (c.mode !== 'air' || c.v.z <= 0.5 || c.p.z >= FIELD.contactZ) return null;
  const t = (FIELD.contactZ - c.p.z) / c.v.z;
  const x = c.p.x + c.v.x * t;
  const y = c.p.y + c.v.y * t - 0.5 * GRAVITY * 0.45 * t * t;
  const [a, b] = d.verdad;
  const u = Math.max(0, Math.min(1, (camino(sim) - ASOMA) / (CLARA - ASOMA)));
  const k = a + (b - a) * u * u * (3 - 2 * u);
  return { x: x + (sim.launch.cross.x - x) * k, y: y + (sim.launch.cross.y - y) * k };
}
