// Los swings capturados a bateadores profesionales.
//
// Cada estilo es un swing completo, de la guardia al final, con el tiempo en
// segundos respecto al contacto (0 = el palo atravesado frente al plato). Lo
// usan las dos mitades del juego: la simulacion saca de aqui el recorrido del
// palo y el personaje saca el cuerpo entero, asi manos y palo nunca se pelean.
//
// Los datos vienen de src/data/bateo.ts, que tiene su propia licencia.

import { BATEO_CRUDO } from '../data/bateo';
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

const ESTILO_DE: Record<string, Estilo> = { yo: 'jefe', chamo: 'chamo', goleo: 'goleo', gian: 'gian' };

/** De quien aprendio a batear cada personaje. */
export function estiloDe(char: string): Estilo {
  return ESTILO_DE[char] ?? 'chamo';
}
