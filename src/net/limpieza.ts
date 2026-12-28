// Lo que llega por la red lo pudo escribir cualquiera. Aqui se revisa forma y
// rango antes de que toque el juego: un numero raro no puede colgar la fisica.

import type { NetMsg } from './session';
import { PITCH_BY_ID } from '../sim/pitches';
import type { OutcomeType } from '../sim/play';
import type { SwingInput } from '../sim/swing';
import { esLugar } from '../game/lugares';

const TIPOS: NetMsg['t'][] = ['hola', 'dale', 'listo', 'pitch', 'va', 'swing', 'mano', 'result', 'bye', 'lleno', 'ping'];
const FINALES: OutcomeType[] = ['strike_cantado', 'strike_abanicado', 'bola', 'foul', 'golpeado', 'out_fly', 'out_rolin', 'out_techo', 'hit', 'jonron'];

function num(x: unknown, lo: number, hi: number): number | null {
  return typeof x === 'number' && Number.isFinite(x) ? Math.max(lo, Math.min(hi, x)) : null;
}

function swing(x: unknown): SwingInput | null {
  if (!x || typeof x !== 'object') return null;
  const o = x as Record<string, unknown>;
  const tick = num(o.tick, 0, 6000);
  const aimX = num(o.aimX, -4, 4);
  const aimY = num(o.aimY, -4, 4);
  if (tick === null || aimX === null || aimY === null) return null;
  return { tick: Math.round(tick), aimX, aimY, power: o.power === true };
}

export function limpia(x: unknown): NetMsg | null {
  if (!x || typeof x !== 'object') return null;
  const o = x as Record<string, unknown>;
  const t = o.t as NetMsg['t'];
  if (!TIPOS.includes(t)) return null;
  const m: NetMsg = { t };
  const n = num(o.n, 0, 1e6);
  if (n !== null) m.n = Math.round(n);
  const v = num(o.v, 0, 1e6);
  if (v !== null) m.v = v;
  if (t === 'dale') {
    m.seed = Math.round(num(o.seed, 0, 0x7fffffff) ?? 1);
    m.innings = ([3, 5, 7, 9] as const).find((k) => k === o.innings) ?? 5;
    m.foulPoncha = o.foulPoncha === true;
    m.atajar = o.atajar === 'solos' ? 'solos' : 'mano';
    m.lenta = o.lenta !== false;
    m.lugar = esLugar(o.lugar) ? o.lugar : 'lasminas';
  } else if (t === 'pitch') {
    const c = o.call as Record<string, unknown> | null;
    if (!c || typeof c !== 'object' || typeof c.pitchId !== 'string' || !Object.hasOwn(PITCH_BY_ID, c.pitchId)) return null;
    const f = [num(c.aimU, -1.8, 1.8), num(c.aimV, -1.9, 1.9), num(c.effort, 0, 1), num(c.errU, -3, 3), num(c.errV, -3, 3), num(c.errSpeed, -0.2, 0.2), num(c.seed, -0x80000000, 0xffffffff)];
    if (f.some((k) => k === null)) return null;
    m.call = { pitchId: c.pitchId, aimU: f[0]!, aimV: f[1]!, effort: f[2]!, errU: f[3]!, errV: f[4]!, errSpeed: f[5]!, seed: f[6]! };
    m.clipAt = num(o.clipAt, 0, 3) ?? 0;
  } else if (t === 'swing') {
    const i = swing(o.input);
    if (!i) return null;
    m.input = i;
  } else if (t === 'mano') {
    if (!Array.isArray(o.pasos)) return null;
    m.hasta = Math.round(num(o.hasta, 0, 1e6) ?? 0);
    m.pasos = [];
    for (const x of o.pasos.slice(0, 400) as Record<string, unknown>[]) {
      // De lado, hasta donde llega la cancha mas ancha.
      const f = [num(x?.tick, 0, 6000), num(x?.x, -14, 14), num(x?.y, 0, 3)];
      if (f.some((k) => k === null)) return null;
      m.pasos.push({ tick: Math.round(f[0]!), x: f[1]!, y: f[2]! });
    }
  } else if (t === 'result') {
    if (!FINALES.includes(o.type as OutcomeType)) return null;
    m.type = o.type as OutcomeType;
    m.bases = Math.round(num(o.bases, 0, 4) ?? 0) as 0 | 1 | 2 | 3 | 4;
    m.napa = m.type === 'jonron' && o.napa === true;
    m.swing = swing(o.swing);
  }
  return m;
}
