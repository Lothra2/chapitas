import { describe, expect, it } from 'vitest';
import { CANALES_P, EstiloP, planear } from '../src/sim/pitcheo';
import { PITCHES, PITCH_BY_ID } from '../src/sim/pitches';
import { FIELD } from '../src/sim/field';

const ESTILOS: EstiloP[] = ['arriba', 'tres', 'bajo', 'lado'];

describe('envios del pitcher', () => {
  it('la misma semilla da exactamente el mismo movimiento', () => {
    const a = new Float64Array(CANALES_P);
    const b = new Float64Array(CANALES_P);
    for (const s of ESTILOS) {
      const p = planear(s, PITCH_BY_ID.lenadora, 4321);
      const q = planear(s, PITCH_BY_ID.lenadora, 4321);
      expect(q.dur).toBe(p.dur);
      expect(q.salida).toEqual(p.salida);
      for (const x of [-1.2, -0.5, 0, 0.2]) {
        p.pose(x, a as never);
        q.pose(x, b as never);
        expect(Array.from(b)).toEqual(Array.from(a));
      }
    }
  });

  it('dos lanzamientos seguidos nunca son iguales', () => {
    for (const s of ESTILOS) {
      const vistos = new Set<string>();
      for (let k = 1; k <= 12; k++) {
        const e = planear(s, PITCH_BY_ID.guajiro, k * 977);
        vistos.add(`${e.dur.toFixed(2)} ${e.salida.x.toFixed(2)} ${e.salida.y.toFixed(2)} ${e.brazo.toFixed(0)}`);
      }
      expect(vistos.size).toBeGreaterThanOrEqual(11);
    }
  });

  it('el reloj va y vuelve, y la chapa sale de un sitio posible', () => {
    for (const s of ESTILOS) {
      for (const def of PITCHES) {
        for (let k = 1; k <= 6; k++) {
          const e = planear(s, def, k * 7919);
          expect(e.dur).toBeGreaterThan(0.9);
          expect(e.dur).toBeLessThan(3.2);
          for (const x of [-0.9, -0.6, -0.2]) expect(Math.abs(e.falta(e.tau(x)) + x)).toBeLessThan(0.012);
          expect(e.salida.y).toBeGreaterThan(0.29);
          expect(e.salida.y).toBeLessThan(2);
          expect(Math.abs(e.salida.x)).toBeLessThan(1.21);
          const paso = e.salida.z - FIELD.rubberZ;
          expect(paso).toBeGreaterThan(0.9);
          expect(paso).toBeLessThan(2.41);
        }
      }
    }
  });
});
