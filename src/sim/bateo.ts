// Los swings capturados a bateadores profesionales.
//
// Cada estilo es un swing completo, de la guardia al final, con el tiempo en
// segundos respecto al contacto (0 = el palo atravesado frente al plato). Lo
// usan las dos mitades del juego: la simulacion saca de aqui el recorrido del
// palo y el personaje saca el cuerpo entero, asi manos y palo nunca se pelean.
//
// Los datos vienen de src/data/bateo.ts, que tiene su propia licencia.

import { BATEO_CRUDO } from '../data/bateo';
import { RECOGE_CRUDO } from '../data/recoge';
import { Tabla, abrir } from './captura';

export { CADERA, CH, leer, mezclar, normalizar } from './captura';
export type { Tabla } from './captura';

export type Estilo = 'jefe' | 'chamo' | 'goleo' | 'gian';

export const CANALES = 66;

const cache = new Map<Estilo, Tabla>();

export function tabla(e: Estilo): Tabla {
  let T = cache.get(e);
  if (!T) {
    T = abrir(BATEO_CRUDO[e] ?? BATEO_CRUDO.chamo, CANALES, 8192);
    cache.set(e, T);
  }
  return T;
}

const sueltas = new Map<string, Tabla>();

/**
 * Despues del swing: el cuerpo se devuelve, el palo baja por delante en una mano y
 * la otra lo vuelve a agarrar. `a` es de quien termina con las dos manos en el palo
 * y `b` de quien termina con una. Aqui el cero es el final del swing.
 */
export function recogida(e: 'a' | 'b'): Tabla {
  let T = sueltas.get(e);
  if (!T) {
    T = abrir(RECOGE_CRUDO[e], CANALES, 8192);
    sueltas.set(e, T);
  }
  return T;
}

const ESTILO_DE: Record<string, Estilo> = { yo: 'jefe', chamo: 'chamo', goleo: 'goleo', gian: 'gian' };

/** De quien aprendio a batear cada personaje. */
export function estiloDe(char: string): Estilo {
  return ESTILO_DE[char] ?? 'chamo';
}
