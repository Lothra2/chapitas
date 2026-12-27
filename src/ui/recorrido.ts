// El dibujito de cada carta: por donde se mueve de verdad ese pitcheo, visto
// desde el bateador. Sale de la misma fisica del juego, no es un adorno.

import { DT } from '../sim/field';
import { stepAir, cloneChapa } from '../sim/chapa';
import { solveLaunch, type PitchDef } from '../sim/pitches';

const cache = new Map<string, string>();

/** Puntos (0..1) del recorrido: chiquito al salir y grande al llegar. */
function traza(def: PitchDef): { x: number; y: number; k: number }[] {
  const L = solveLaunch({ pitchId: def.id, aimU: 0, aimV: 0, effort: 0.7, errU: 0, errV: 0, errSpeed: 0, seed: 4242 });
  const c = cloneChapa(L.chapa);
  const p0 = { ...c.p };
  const p1 = L.end;
  const out: { x: number; y: number; k: number }[] = [];
  const n = Math.ceil(L.tToPlate / DT);
  for (let i = 0; i <= n; i++) {
    const k = Math.min(1, (c.p.z - p0.z) / (p1.z - p0.z));
    if (i % 4 === 0 || i === n) {
      // Lo que se aparta de la linea recta es lo que importa: eso es el quiebre.
      const dx = c.p.x - (p0.x + (p1.x - p0.x) * k);
      const dy = c.p.y - (p0.y + (p1.y - p0.y) * k);
      out.push({ x: dx, y: dy, k });
    }
    stepAir(c, DT / 2, L.power);
    stepAir(c, DT / 2, L.power);
  }
  return out;
}

export function dibujo(def: PitchDef, color: string): string {
  const hecho = cache.get(def.id);
  if (hecho) return hecho;
  const W = 100;
  const H = 46;
  const pts = traza(def);
  const sub = def.delivery === 'submarino';
  // Sale de la izquierda y llega a la derecha. La base sube o baja segun la mano.
  const y0 = sub ? 0.74 : 0.36;
  const y1 = 0.52;
  const at = (p: { x: number; y: number; k: number }) => {
    const e = p.k * p.k * 0.35 + p.k * 0.65;
    return { x: 8 + e * 80, y: (y0 + (y1 - y0) * p.k) * H - p.y * 62 + p.x * 40 };
  };
  // Si el quiebre es enorme se encoge para que quepa.
  const raw = pts.map(at);
  let lo = Infinity;
  let hi = -Infinity;
  for (const p of raw) {
    lo = Math.min(lo, p.y);
    hi = Math.max(hi, p.y);
  }
  const alto = hi - lo;
  const s = alto > H - 14 ? (H - 14) / alto : 1;
  const mid = (hi + lo) / 2;
  const off = Math.max(7 - (mid - (alto * s) / 2), Math.min(0, H - 7 - (mid + (alto * s) / 2)));
  const P = raw.map((p) => ({ x: p.x, y: mid + (p.y - mid) * s + off }));
  // Una cinta que se ensancha: lejos es un hilo, cerca viene encima.
  const izq: string[] = [];
  const der: string[] = [];
  for (let i = 0; i < P.length; i++) {
    const a = P[Math.max(0, i - 1)];
    const b = P[Math.min(P.length - 1, i + 1)];
    const l = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const w = 0.5 + 2.5 * (i / (P.length - 1)) ** 1.6;
    const nx = (-(b.y - a.y) / l) * w;
    const ny = ((b.x - a.x) / l) * w;
    izq.push(`${(P[i].x + nx).toFixed(1)} ${(P[i].y + ny).toFixed(1)}`);
    der.unshift(`${(P[i].x - nx).toFixed(1)} ${(P[i].y - ny).toFixed(1)}`);
  }
  const f = P[P.length - 1];
  const dientes = Array.from({ length: 21 }, (_, i) => {
    const a = (i / 21) * Math.PI * 2;
    return `${(f.x + Math.cos(a) * 7).toFixed(1)} ${(f.y + Math.sin(a) * 7).toFixed(1)}`;
  }).join('L');
  const svg =
    `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">` +
    `<path d="M${izq.join('L')}L${der.join('L')}Z" fill="${color}" stroke="#14100c" stroke-width="1.1" stroke-linejoin="round"/>` +
    `<path d="M${dientes}Z" fill="${color}" stroke="#14100c" stroke-width="1.4" stroke-linejoin="round"/>` +
    `<circle cx="${f.x.toFixed(1)}" cy="${f.y.toFixed(1)}" r="4.1" fill="#f4efe4" stroke="#14100c" stroke-width="1"/>` +
    `</svg>`;
  cache.set(def.id, svg);
  return svg;
}
