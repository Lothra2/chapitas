import { describe, it, expect } from 'vitest';
import { PITCHES, solveLaunch, strikeWindow, RELEASE } from '../src/sim/pitches';
import { FIELD, gaveraLocal, gaveraPoint, DT } from '../src/sim/field';
import { cloneChapa, stepAir } from '../src/sim/chapa';
import { dot, sub, len } from '../src/sim/vec';

const call = (id: string, u = 0, v = 0, effort = 1) => ({
  pitchId: id, aimU: u, aimV: v, effort, errU: 0, errV: 0, errSpeed: 0, seed: 12345,
});

describe('repertorio', () => {
  it('cada pitcheo llega a donde se apunta', () => {
    const rows: string[] = [];
    for (const def of PITCHES) {
      let worst = 0;
      for (const [u, v] of [[0, 0], [0.9, 0.9], [-0.9, -0.9], [1.6, 0], [0, -1.8], [-1.8, 1.5]]) {
        const L = solveLaunch(call(def.id, u, v));
        const target = gaveraPoint(FIELD.gavera, u, v);
        const miss = len(sub(L.end, target));
        worst = Math.max(worst, miss);
      }
      const L = solveLaunch(call(def.id));
      // velocidad y angulo de llegada
      const vz = L.crossV.z, vy = L.crossV.y;
      const sp = len(L.crossV);
      // altura maxima
      const c = cloneChapa(L.chapa);
      let ymax = c.p.y, ymin = c.p.y;
      for (let i = 0; i < Math.ceil(L.tToPlate / DT); i++) { stepAir(c, DT, L.power); ymax = Math.max(ymax, c.p.y); ymin = Math.min(ymin, c.p.y); }
      rows.push(
        `${def.id.padEnd(12)} v0=${L.speed.toFixed(1)} t=${L.tToPlate.toFixed(3)}s cruce=(${L.cross.x.toFixed(2)},${L.cross.y.toFixed(2)}) vLlegada=${sp.toFixed(1)} baja=${(Math.atan2(-vy, vz) * 57.3).toFixed(0)}° quiebre=(${L.breakX.toFixed(2)},${L.breakY.toFixed(2)}) ymax=${ymax.toFixed(2)} peorError=${(worst * 1000).toFixed(0)}mm`,
      );
      expect(worst).toBeLessThan(0.03);
      expect(L.tToPlate).toBeGreaterThan(0.3);
      expect(L.tToPlate).toBeLessThan(1.4);
    }
    console.log('\n' + rows.join('\n'));
    console.log('ventana', JSON.stringify(strikeWindow()));
  });

  it('es determinista', () => {
    const a = solveLaunch(call('polinizame', 0.3, -0.2));
    const b = solveLaunch(call('polinizame', 0.3, -0.2));
    expect(a.cross).toEqual(b.cross);
    expect(a.chapa.v).toEqual(b.chapa.v);
  });
});
