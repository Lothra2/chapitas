// La camara de atajar: nadie se le para encima ni tapa la mano mientras la chapa viene.

import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Atajada } from '../src/game/atajada';
import type { Shot } from '../src/gfx/camera';
import { DIFFICULTY, cpuPitch } from '../src/sim/ai';
import { firstBoxHit, stageFromJson } from '../src/sim/field';
import { planear } from '../src/sim/pitcheo';
import { PITCH_BY_ID } from '../src/sim/pitches';
import { PlaySim, defaultFielders } from '../src/sim/play';
import { Rng } from '../src/sim/rng';
import { newMatch } from '../src/sim/rules';

const BRAZOS = ['arriba', 'tres', 'bajo', 'lado'] as const;

/** Juega hasta juntar `n` chapas que alguien puede agarrar viva y revisa la toma de cada una. */
function revisa(lugar: string, n: number, deFrente: boolean): { encima: number; tapan: number; choca: number } {
  const stage = stageFromJson(JSON.parse(readFileSync(new URL(`../public/assets/stage/${lugar}/stage.json`, import.meta.url), 'utf8')));
  const d = DIFFICULTY.normal;
  // Con esta semilla la toma vieja, que solo miraba el golpe, fallaba en los dos lugares.
  const rng = new Rng(11);
  const antes = deFrente ? { x: 0.1, y: 1.55, z: 4.35 } : { x: 0.55, y: 2.7, z: -14.6 };
  let toma: Shot | null = null;
  let viaje = 0;
  const mundo = {
    stage: { geom: stage },
    cam: { current: { pos: antes }, go: (s: Shot, dur: number) => ((toma = s), (viaje = dur)) },
  } as unknown as ConstructorParameters<typeof Atajada>[0];
  const malas = { encima: 0, tapan: 0, choca: 0 };
  for (let i = 0, hechas = 0; hechas < n && i < 4000; i++) {
    const call = cpuPitch(newMatch({ innings: 9 }), d, rng, undefined);
    const envio = planear(BRAZOS[i % 4], PITCH_BY_ID[call.pitchId], call.seed);
    const sim = new PlaySim({ stage, call, fielders: defaultFielders(d.cpuFieldSkill, stage.terreno), batR: 0.05, timingAssist: 0, tRelease: 0.2, release: envio.salida, estilo: 'jefe', mano: d.mano });
    const L = sim.launch.cross;
    sim.queueSwing({ tick: sim.idealSwingTick(false) + Math.round((rng.next() - 0.5) * 9), aimX: L.x + (rng.next() - 0.5) * 0.06, aimY: L.y - rng.next() * 0.05, power: rng.next() < 0.4 });
    while (!sim.contact && !sim.outcome) sim.step();
    for (let j = 0; j < 4 && sim.contact && !sim.chance && !sim.outcome; j++) sim.step();
    const k = sim.chance;
    if (!k) continue;
    hechas++;
    const quieto = { ...sim.fielders[0].p };
    new Atajada(mundo, { w: 932, h: 430 } as ConstructorParameters<typeof Atajada>[1]).empieza(sim, deFrente);
    const c = toma!.pos;
    if (viaje > 0) {
      for (let j = 4; j < 40; j++) {
        const t = j / 40;
        if (firstBoxHit(stage, { x: antes.x + (c.x - antes.x) * t, y: antes.y + (c.y - antes.y) * t, z: antes.z + (c.z - antes.z) * t }, 0.1)) {
          malas.choca++;
          break;
        }
      }
    }
    let encima = false;
    let tapan = 0;
    let pasos = 0;
    while (k.lejos < 0 && !sim.outcome) {
      sim.step();
      if (sim.tick < k.desde) continue;
      pasos++;
      for (const f of sim.fielders) {
        if (f.id === k.fielder) continue;
        // El que lanzo se queda donde termino su envio.
        const p = f.isPitcher ? quieto : f.p;
        if (Math.hypot(p.x - c.x, p.z - c.z) < 0.62) encima = true;
        const vx = k.x - c.x;
        const vz = k.z - c.z;
        const u = ((p.x - c.x) * vx + (p.z - c.z) * vz) / (vx * vx + vz * vz);
        if (u > 0.03 && u < 0.86 && c.y + (k.y - c.y) * u < 1.78 && Math.hypot(c.x + vx * u - p.x, c.z + vz * u - p.z) < 0.3) {
          tapan++;
          break;
        }
      }
    }
    if (encima) malas.encima++;
    if (tapan > pasos * 0.12) malas.tapan++;
  }
  return malas;
}

describe('la camara de atajar', () => {
  for (const lugar of ['ucv', 'parroquia']) {
    it(`${lugar}: por la espalda nadie se le atraviesa`, () => {
      expect(revisa(lugar, 45, false)).toEqual({ encima: 0, tapan: 0, choca: 0 });
    }, 30000);
    it(`${lugar}: de frente tampoco`, () => {
      expect(revisa(lugar, 30, true)).toEqual({ encima: 0, tapan: 0, choca: 0 });
    }, 30000);
  }
});
