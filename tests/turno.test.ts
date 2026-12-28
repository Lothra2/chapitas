import { readFileSync } from 'fs';
import { describe, expect, it } from 'vitest';
import { DIFFICULTY, cpuPitch, type DifficultyId } from '../src/sim/ai';
import { DT, stageFromJson } from '../src/sim/field';
import { planear } from '../src/sim/pitcheo';
import { PITCH_BY_ID, strikeWindow } from '../src/sim/pitches';
import { PlaySim, defaultFielders } from '../src/sim/play';
import { Rng } from '../src/sim/rng';
import { newMatch } from '../src/sim/rules';
import { camino, falta, momento, pista, reloj } from '../src/game/turno';

const stage = stageFromJson(JSON.parse(readFileSync('public/assets/stage/lasminas/stage.json', 'utf8')));
const BRAZOS = ['arriba', 'tres', 'bajo', 'lado'] as const;
const NIVELES = ['facil', 'normal', 'dificil'] as const;
const W = strikeWindow();

function pitcheo(id: DifficultyId, i: number, rng: Rng): PlaySim {
  const d = DIFFICULTY[id];
  const call = cpuPitch(newMatch({ innings: 9 }), d, rng, undefined);
  const envio = planear(BRAZOS[i % 4], PITCH_BY_ID[call.pitchId], call.seed);
  return new PlaySim({ stage, call, fielders: defaultFielders(d.cpuFieldSkill, stage.terreno), batR: d.batR, timingAssist: d.timingAssist, tRelease: 0.2, release: envio.salida });
}

describe('la ayuda a quien batea', () => {
  for (const id of NIVELES) {
    it(`el reloj se frena al final y se suelta con el swing (${id})`, () => {
      const rng = new Rng(4);
      const d = DIFFICULTY[id];
      const llegan: number[] = [];
      for (let i = 0; i < 40; i++) {
        const s = pitcheo(id, i, rng);
        let paso = 1;
        let segundos = 0;
        while (s.time < momento(s)) {
          paso = reloj(s, d, true);
          expect(paso).toBeGreaterThan(0.12);
          expect(paso).toBeLessThanOrEqual(1);
          // Nunca va mas rapido con la ayuda que sin ella.
          expect(paso).toBeLessThanOrEqual(reloj(s, d, false) + 1e-9);
          if (s.phase === 'vuelo') {
            if (camino(s) < 0.3) expect(paso).toBe(1);
            segundos += DT / paso;
          }
          s.step();
        }
        expect(paso).toBeLessThan(0.75);
        llegan.push(segundos);
        s.swingNow(0, 0.7, false);
        expect(reloj(s, d, true)).toBe(1);
      }
      llegan.sort((a, b) => a - b);
      console.log(`[${id}] del brazo al aro cerrado: ${llegan[0].toFixed(2)} a ${llegan[39].toFixed(2)} s, la mitad en ${llegan[20].toFixed(2)}`);
      // Da tiempo de ver, llevar el dedo y tocar, y no se pone a esperar nadie.
      expect(llegan[0]).toBeGreaterThan(id === 'dificil' ? 0.35 : 0.5);
      expect(llegan[39]).toBeLessThan(2);
    });

    it(`la pista ya no engana cuando hay que darle (${id})`, () => {
      const rng = new Rng(7);
      const d = DIFFICULTY[id];
      const err: number[] = [];
      for (let i = 0; i < 80; i++) {
        const s = pitcheo(id, i, rng);
        while (s.time < momento(s) - 0.02) s.step();
        const p = pista(s, d)!;
        err.push(Math.hypot(p.x - s.launch.cross.x, p.y - s.launch.cross.y));
      }
      err.sort((a, b) => a - b);
      console.log(`[${id}] la pista queda a ${(err[40] * 100).toFixed(1)} cm, y la peor de cada diez a ${(err[72] * 100).toFixed(1)}`);
      // Lo que perdona el palo.
      expect(err[40]).toBeLessThan(d.batR);
    });
  }

  it('el aro cierra a tiempo: tocando ahi con la mira puesta casi todas se dan', () => {
    const rng = new Rng(11);
    let da = 0;
    const N = 120;
    for (let i = 0; i < N; i++) {
      const s = pitcheo('normal', i, rng);
      let antes = Infinity;
      while (falta(s) > 0) {
        expect(falta(s)).toBeLessThan(antes);
        antes = falta(s);
        s.step();
      }
      const L = s.launch.cross;
      s.swingNow(L.x, L.y - 0.012, i % 3 === 0);
      s.runToEnd();
      if (s.contact) da++;
    }
    console.log(`con el aro: ${da} de ${N}`);
    expect(da / N).toBeGreaterThan(0.88);
  });

  it('el mismo aro sirve para los dos botones, y el palazo perdona menos', () => {
    const tira = (power: boolean, alto: number): { da: number; lado: number } => {
      const rng = new Rng(5);
      let da = 0;
      const lados: number[] = [];
      for (let i = 0; i < 90; i++) {
        const s = pitcheo('normal', i, rng);
        while (falta(s) > 0) s.step();
        const L = s.launch.cross;
        s.swingNow(L.x, L.y + alto, power);
        while (!s.contact && !s.outcome) s.step();
        if (!s.contact) continue;
        da++;
        lados.push(s.contact.sprayDeg);
      }
      return { da, lado: lados.sort((a, b) => a - b)[lados.length >> 1] ?? 0 };
    };
    const suave = tira(false, -0.012);
    const duro = tira(true, -0.012);
    expect(suave.da).toBeGreaterThan(84);
    expect(duro.da).toBeGreaterThan(84);
    // Tocando cuando cierra, con cualquiera de los dos sale para el medio.
    expect(Math.abs(suave.lado)).toBeLessThan(10);
    expect(Math.abs(duro.lado)).toBeLessThan(10);
    expect(tira(true, 0.045).da).toBeLessThan(tira(false, 0.045).da);
  });

  it('una persona con el dedo le da a la mayoria con camara lenta, y a la velocidad de la calle le cuesta mas', () => {
    // Ve la pista con un cuarto de segundo de atraso, lleva el dedo como lo lleva la gente y toca cuando cierra el aro.
    const F = 1 / 60;
    const d = DIFFICULTY.normal;
    const turno = (lenta: boolean): number => {
      const rng = new Rng(21);
      let tira = 0;
      let da = 0;
      for (let i = 0; i < 260; i++) {
        const s = pitcheo('normal', i, rng);
        const L = s.launch.cross;
        if (Math.abs(L.x - W.cx) > W.hw || Math.abs(L.y - W.cy) > W.hh) continue;
        const mira = { x: W.cx, y: W.cy };
        const tiembla = { x: rng.gauss() * 0.024, y: rng.gauss() * 0.024 };
        const tarde = 0.03 + rng.gauss() * 0.045;
        const vista: ({ x: number; y: number } | null)[] = [];
        let paso = 1;
        let acc = 0;
        let cerro = Infinity;
        let t = 0;
        while (!s.swing && s.phase !== 'en_juego' && !s.outcome) {
          paso += (reloj(s, d, lenta) - paso) * Math.min(1, F * 16);
          acc += F * paso;
          while (acc >= DT) {
            s.step();
            acc -= DT;
          }
          t += F;
          const p = s.phase === 'vuelo' ? pista(s, d) : null;
          vista.push(p && camino(s) > 0.2 ? p : null);
          const v = vista[vista.length - 16];
          if (v) {
            const q = 1 - Math.exp(-F / 0.14);
            mira.x += (v.x + tiembla.x - mira.x) * q;
            mira.y += (v.y + tiembla.y - mira.y) * q;
          }
          if (p) {
            const k = d.aimAssist * Math.min(1, camino(s) * 1.4) * F * 7;
            mira.x += (p.x - mira.x) * k;
            mira.y += (p.y - mira.y) * k;
          }
          // Quien se adelanta toca antes de que cierre: se cuenta con el paso que lleva el reloj.
          if (cerro === Infinity && s.phase === 'vuelo' && s.time - momento(s) >= Math.min(0, tarde) * paso) cerro = t + Math.max(0, tarde);
          if (t >= cerro && s.phase === 'vuelo') s.swingNow(mira.x, mira.y - 0.012, false);
        }
        if (!s.swing) continue;
        tira++;
        s.runToEnd();
        if (s.contact) da++;
      }
      return da / tira;
    };
    const con = turno(true);
    const sin = turno(false);
    console.log(`le da a ${(con * 10).toFixed(1)} de cada 10 con camara lenta, ${(sin * 10).toFixed(1)} sin ella`);
    expect(con).toBeGreaterThan(0.62);
    expect(con).toBeLessThan(0.95);
    expect(sin).toBeLessThan(con - 0.12);
    expect(sin).toBeGreaterThan(0.25);
  });
});
