// Ajustes del jugador. Se guardan en el navegador si se puede.

import type { DifficultyId } from '../sim/ai';
import type { Innings } from '../sim/rules';
import { LugarId, lugarValido, marcasValidas } from '../game/lugares';
import { EmisoraId, emisoraValida } from '../audio/rocola';

export type Tier = 'bajo' | 'medio' | 'alto' | 'ultra';

export interface Settings {
  tier: Tier | 'auto';
  /** Con que se dibuja. En iPhone y iPad, auto es WebGL2. */
  motor: 'auto' | 'webgl' | 'webgpu';
  music: number;
  /** Que pone la rocola. */
  emisora: EmisoraId;
  sfx: number;
  voices: number;
  difficulty: DifficultyId;
  innings: Innings;
  foulPoncha: boolean;
  /** Donde se juega. */
  lugar: LugarId;
  /** Donde ya se ha jugado: marcas de `marcaDe`. */
  conoce: string[];
  /** Los lugares nuevos o reformados que ya abrieron el juego una vez. */
  estreno: string[];
  /** Mostrar por donde va a cruzar la chapa mientras se batea. */
  rastro: boolean;
  /** La chapa se frena cuando viene llegando, para que de chance de poner la mira y darle. */
  lenta: boolean;
  /** Las que se pueden agarrar vivas: llevando la mano en camara lenta, o que vayan solos. */
  atajar: 'mano' | 'solos';
  /** Cuantas ha jugado ya: las primeras se explican. */
  atajadas: number;
  vibrar: boolean;
  seenHelp: boolean;
}

const KEY = 'chapitas.ajustes.v1';

const DEFAULTS: Settings = {
  tier: 'auto',
  motor: 'auto',
  music: 0.7,
  emisora: 'mezcla',
  sfx: 0.9,
  voices: 1,
  difficulty: 'normal',
  innings: 5,
  foulPoncha: false,
  lugar: 'lasminas',
  conoce: [],
  estreno: [],
  rastro: true,
  lenta: true,
  atajar: 'mano',
  atajadas: 0,
  vibrar: true,
  seenHelp: false,
};

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const s = { ...DEFAULTS, ...(JSON.parse(raw) as Partial<Settings>) };
      s.lugar = lugarValido(s.lugar);
      s.conoce = marcasValidas(s.conoce);
      s.estreno = marcasValidas(s.estreno);
      s.emisora = emisoraValida(s.emisora);
      return s;
    }
  } catch {
    /* sin almacenamiento: se juega igual */
  }
  return { ...DEFAULTS };
}

export function saveSettings(s: Settings): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* nada */
  }
}

/** Parametros de la URL, utiles para pruebas: ?q=alto&gl=1&demo=1 */
export function urlFlags(): Record<string, string> {
  const out: Record<string, string> = {};
  try {
    new URLSearchParams(location.search).forEach((v, k) => (out[k] = v));
  } catch {
    /* nada */
  }
  return out;
}
