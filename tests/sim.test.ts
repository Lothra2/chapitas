import { readFileSync } from 'fs';
import { describe, it, expect } from 'vitest';
import { PlaySim, defaultFielders, presiente, Outcome } from '../src/sim/play';
import { CALLE, DT, altoPiso, cabe, leDio, rodeo, stageFromJson, terrenoDe, type StageGeom, type Terreno } from '../src/sim/field';
import { newChapa, stepWorld } from '../src/sim/chapa';
import { newMatch, applyOutcome, batting, MatchState } from '../src/sim/rules';
import { DIFFICULTY, cpuPitch, cpuSwing, Difficulty } from '../src/sim/ai';
import { Rng } from '../src/sim/rng';
import { planSwing, sweetSpeed } from '../src/sim/swing';
import { planear } from '../src/sim/pitcheo';
import { PITCH_BY_ID, strikeWindow } from '../src/sim/pitches';

// La calle de verdad, la misma que se ve en el juego.
const stage = stageFromJson(JSON.parse(readFileSync('public/assets/stage/lasminas/stage.json', 'utf8')));
const BRAZOS = ['arriba', 'tres', 'bajo', 'lado'] as const;
const BATES = ['jefe', 'chamo', 'goleo', 'gian'] as const;

function playPitch(m: MatchState, d: Difficulty, rng: Rng, last?: string) {
  const call = cpuPitch(m, d, rng, last);
  const envio = planear(BRAZOS[m.inning % 4], PITCH_BY_ID[call.pitchId], call.seed);
  const sim = new PlaySim({
    stage, call, fielders: defaultFielders(d.cpuFieldSkill), batR: d.cpuBatR, timingAssist: 0,
    tRelease: 0.2, release: envio.salida, estilo: BATES[m.order[batting(m)] % 4],
  });
  const sw = cpuSwing(sim.launch, m, d, rng, sim.tRelease);
  if (sw) sim.queueSwing(sw);
  const o = sim.runToEnd();
  return { o, call, sim };
}

function cuenta(tot: Record<string, number>, o: Outcome) {
  const k = o.type === 'hit' ? `hit${o.bases}` : o.type;
  tot[k] = (tot[k] ?? 0) + 1;
}

describe('swing', () => {
  it('la punta buena va a velocidad creible', () => {
    const p = planSwing({ tick: 0, aimX: 0, aimY: 0.76, power: false }, 0, 0.012);
    const pp = planSwing({ tick: 0, aimX: 0, aimY: 0.76, power: true }, 0, 0.012);
    const v = sweetSpeed(p), vp = sweetSpeed(pp);
    console.log('velocidad del palo', v.toFixed(1), 'palazo', vp.toFixed(1));
    expect(v).toBeGreaterThan(14);
    expect(v).toBeLessThan(34);
    expect(vp).toBeGreaterThan(v);
  });
});

describe('jugada', () => {
  it('un swing perfecto conecta y uno a destiempo abanica', () => {
    const call = { pitchId: 'goldo', aimU: 0, aimV: 0, effort: 0.5, errU: 0, errV: 0, errSpeed: 0, seed: 7 };
    const mk = () => new PlaySim({ stage, call, fielders: defaultFielders(0.8), batR: 0.045, timingAssist: 0 });
    const a = mk();
    a.queueSwing({ tick: a.idealSwingTick(), aimX: a.launch.cross.x, aimY: a.launch.cross.y - 0.01, power: false });
    const oa = a.runToEnd();
    expect(oa.contact).toBeTruthy();
    console.log('perfecto:', oa.type, oa.bases, 'salida', oa.contact!.exitSpeed.toFixed(1), 'm/s elev', oa.contact!.launchDeg.toFixed(0), 'lado', oa.contact!.sprayDeg.toFixed(0), 'metros', oa.metros?.toFixed(1));
    const b = mk();
    b.queueSwing({ tick: b.idealSwingTick() - 40, aimX: b.launch.cross.x, aimY: b.launch.cross.y, power: false });
    const ob = b.runToEnd();
    expect(ob.type).toBe('strike_abanicado');
    const c = mk();
    const oc = c.runToEnd();
    expect(oc.type).toBe('strike_cantado');
    expect(oc.adentro).toBe(true);
  });

  it('temprano la jala y tarde va al otro lado', () => {
    const call = { pitchId: 'guajiro', aimU: 0, aimV: 0, effort: 0.4, errU: 0, errV: 0, errSpeed: 0, seed: 99 };
    const spray: string[] = [];
    for (const off of [-5, -3, -2, -1, 0, 1, 2, 3, 5]) {
      const s = new PlaySim({ stage, call, fielders: defaultFielders(0.8), batR: 0.045, timingAssist: 0 });
      s.queueSwing({ tick: s.idealSwingTick() + off, aimX: s.launch.cross.x, aimY: s.launch.cross.y - 0.01, power: false });
      const o = s.runToEnd();
      spray.push(`${(off * DT * 1000).toFixed(0)}ms:${o.contact ? o.contact.sprayDeg.toFixed(0) + '°/' + o.contact.launchDeg.toFixed(0) + '°/' + o.contact.exitSpeed.toFixed(0) : 'abanico'}(${o.type})`);
    }
    console.log('tiempo -> lado/elev/vel:', spray.join('  '));
  });

  it('es determinista', () => {
    const run = () => {
      const rng = new Rng(4242);
      const m = newMatch();
      const { o } = playPitch(m, DIFFICULTY.normal, rng);
      return JSON.stringify(o);
    };
    expect(run()).toBe(run());
  });
});

describe('atajarla con la mano', () => {
  const d = DIFFICULTY.normal;
  const arma = (semilla: number, mano: Difficulty['mano'] | null, u: { x: number; y: number }): PlaySim => {
    const m = newMatch({ innings: 9 });
    const call = cpuPitch(m, d, new Rng(semilla));
    const envio = planear('tres', PITCH_BY_ID[call.pitchId], call.seed);
    const sim = new PlaySim({
      stage, call, fielders: defaultFielders(d.myFieldSkill), batR: d.cpuBatR, timingAssist: 0,
      tRelease: 0.2, release: envio.salida, estilo: 'jefe', mano,
    });
    sim.queueSwing({ tick: sim.idealSwingTick(false) + (semilla % 7) - 3, aimX: sim.launch.cross.x + u.x, aimY: sim.launch.cross.y + u.y, power: semilla % 3 === 0 });
    return sim;
  };
  /** Todas las que se pueden agarrar en muchas jugadas distintas. */
  const chances = (n: number): { sim: PlaySim; otra: () => PlaySim }[] => {
    const l: { sim: PlaySim; otra: () => PlaySim }[] = [];
    for (let k = 1; l.length < n && k < 900; k++) {
      const u = { x: ((k * 37) % 13) / 200 - 0.03, y: -((k * 17) % 11) / 250 };
      const otra = (): PlaySim => {
        const q = arma(k, d.mano, u);
        while (!q.contact && q.phase !== 'listo') q.step();
        return q;
      };
      const sim = otra();
      if (sim.chance) l.push({ sim, otra });
    }
    return l;
  };

  it('ponerle la mano es out, dejarla pasar no', () => {
    const l = chances(24);
    expect(l.length).toBe(24);
    for (const { sim, otra } of l) {
      const p = { x: 0, y: 0 };
      while (sim.phase !== 'listo') {
        if (sim.atajando) {
          sim.pista(p);
          sim.lleva(p.x, p.y);
        }
        sim.step();
      }
      expect(sim.outcome!.viva).toBe(true);
      expect(['out_fly', 'out_rolin']).toContain(sim.outcome!.type);
      expect(sim.outcome!.fielder).toBe(sim.chance!.fielder);
      const quieta = otra();
      expect(quieta.runToEnd().viva).toBeFalsy();
    }
  });

  it('el aro no engana: poner la mano una sola vez, a mitad de camino, es agarrarla', () => {
    for (const mano of [DIFFICULTY.facil.mano, DIFFICULTY.normal.mano, DIFFICULTY.dificil.mano]) {
      let n = 0;
      for (let k = 1; n < 12 && k < 900; k++) {
        const sim = arma(k, mano, { x: ((k * 37) % 13) / 200 - 0.03, y: -((k * 17) % 11) / 250 });
        while (!sim.contact && sim.phase !== 'listo') sim.step();
        if (!sim.chance) continue;
        n++;
        const p = { x: 0, y: 0 };
        let puesta = false;
        while (sim.phase !== 'listo') {
          if (sim.atajando && sim.porLlegar <= 0.5) {
            const q = sim.pista();
            if (!puesta) {
              sim.pista(p);
              sim.lleva(p.x, p.y);
              puesta = true;
            }
            // De aqui en adelante no se mueve de su sitio.
            expect(Math.hypot(q.x - p.x, q.y - p.y)).toBeLessThan(1e-9);
          }
          sim.step();
        }
        expect(sim.outcome!.viva).toBe(true);
      }
      expect(n).toBe(12);
    }
  });

  it('la repeticion, con los pasos de la mano grabados, sale igualita', () => {
    for (const { sim, otra } of chances(16)) {
      const p = { x: 0, y: 0 };
      let k = 0;
      while (sim.phase !== 'listo') {
        // Un dedo de verdad: tarde, a saltos y temblando.
        if (sim.atajando && ++k % 4 === 0 && k > 40) {
          sim.pista(p);
          sim.lleva(p.x + Math.sin(k) * 0.08, p.y + Math.cos(k * 1.7) * 0.08);
        }
        sim.step();
      }
      const b = otra();
      b.sigueMano(sim.pasosMano);
      expect(b.runToEnd()).toEqual(sim.outcome);
      expect(b.tick).toBe(sim.tick);
    }
  });
});

describe('partido completo maquina contra maquina', () => {
  // Rangos amplios: avisan si un cambio de fisica o de movimiento dana el juego.
  const RANGO = { facil: [0.6, 5], normal: [2, 9], dificil: [2.5, 11] } as const;
  for (const id of ['facil', 'normal', 'dificil'] as const) {
    it(`da numeros de beisbol (${id})`, () => {
      const d = DIFFICULTY[id];
      const tot: Record<string, number> = {};
      const J = 6;
      let runs = 0, hits = 0, pitches = 0;
      for (let g = 0; g < J; g++) {
        const rng = new Rng(500 + g * 31);
        const m = newMatch({ innings: 5 });
        let last: string | undefined;
        let guard = 0;
        while (!m.over && guard++ < 2500) {
          const { o, call } = playPitch(m, d, rng, last);
          last = call.pitchId;
          cuenta(tot, o);
          applyOutcome(m, o);
        }
        expect(m.over).toBe(true);
        runs += m.score[0] + m.score[1];
        hits += m.hits[0] + m.hits[1];
        pitches += m.pitches;
      }
      const n = Object.values(tot).reduce((a, b) => a + b, 0);
      console.log(`[${id}] por juego: carreras ${(runs / J).toFixed(1)} hits ${(hits / J).toFixed(1)} jonrones ${((tot.jonron ?? 0) / J).toFixed(1)} pitcheos ${(pitches / J).toFixed(0)}\n  ` +
        Object.entries(tot).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${((100 * v) / n).toFixed(1)}%`).join(', '));
      expect(runs / J).toBeGreaterThan(RANGO[id][0]);
      expect(runs / J).toBeLessThan(RANGO[id][1]);
      expect(tot.jonron ?? 0).toBeGreaterThan(0);
    }, 60000);
  }
});

describe('bateador humano simulado', () => {
  // Pulso y ojo de una persona normal: ni regalado ni imposible.
  const RANGO = { facil: [0.42, 0.72], normal: [0.24, 0.5], dificil: [0.12, 0.42] } as const;
  const W = strikeWindow();
  for (const id of ['facil', 'normal', 'dificil'] as const) {
    it(`promedio de bateo creible (${id})`, () => {
      const d = DIFFICULTY[id];
      const rng = new Rng(9);
      const tot: Record<string, number> = {};
      let runs = 0, outs = 0, last: string | undefined;
      const E = 20;
      for (let e = 0; e < E; e++) {
        const m = newMatch({ innings: 9 });
        for (let i = 0; i < 90 && m.half === 0 && !m.over; i++) {
          const call = cpuPitch(m, d, rng, last);
          last = call.pitchId;
          const envio = planear(BRAZOS[e % 4], PITCH_BY_ID[call.pitchId], call.seed);
          const sim = new PlaySim({
            stage, call, fielders: defaultFielders(d.cpuFieldSkill), batR: d.batR, timingAssist: d.timingAssist,
            tRelease: 0.2, release: envio.salida,
          });
          const c = sim.launch.cross;
          const fuera = Math.abs(c.x - W.cx) > W.hw + 0.03 || Math.abs(c.y - W.cy) > W.hh + 0.03;
          if (rng.chance(fuera ? 0.36 : 0.8)) {
            const power = rng.chance(0.4);
            const y = c.y - 0.012;
            const dx = rng.gauss() * 0.066 * (1 - d.aimAssist);
            const dy = rng.gauss() * 0.055 * (1 - d.aimAssist);
            const dt = rng.gauss() * 0.028 * (0.4 + 0.6 * d.slowmo);
            sim.queueSwing({ tick: Math.max(1, sim.idealSwingTick(power) + Math.round(dt / DT)), aimX: c.x + dx, aimY: y + dy, power });
          }
          const o = sim.runToEnd();
          cuenta(tot, o);
          applyOutcome(m, o);
        }
        runs += m.score[0];
        outs += 3;
      }
      const hits = (tot.hit1 ?? 0) + (tot.hit2 ?? 0) + (tot.hit3 ?? 0) + (tot.jonron ?? 0);
      const avg = hits / (hits + outs);
      console.log(`[${id}] promedio ${avg.toFixed(3)} carreras por inning ${(runs / E).toFixed(2)} jonrones por inning ${((tot.jonron ?? 0) / E).toFixed(2)}`);
      expect(avg).toBeGreaterThan(RANGO[id][0]);
      expect(avg).toBeLessThan(RANGO[id][1]);
    }, 60000);
  }
});

describe('el terreno de cada lugar', () => {
  // Una cancha: el doble de ancha, sin aceras. Y una calle con carros que no valen base.
  const cancha = terrenoDe({ media: 10, tope: 9.6, brocal: null, puestos: [[-4.5, -15], [4.5, -19], [0, -29]] });

  it('lo que un lugar no dice queda como en la calle de siempre', () => {
    expect(terrenoDe(undefined)).toEqual(CALLE);
    expect(altoPiso(3.2)).toBeGreaterThan(0.1);
    expect(altoPiso(2.5)).toBe(0);
    expect(altoPiso(3.2, cancha)).toBe(0);
    expect(defaultFielders(0.8, cancha).slice(1).map((f) => [f.home.x, f.home.z])).toEqual([[-4.5, -15], [4.5, -19], [0, -29]]);
  });

  it('en una cancha ancha la que cae a siete metros de lado se juega, en la calle se pierde', () => {
    const perdidas = (t: Terreno) => {
      const g: StageGeom = { ...stage, boxes: [], landmarks: [], terreno: t };
      let n = 0;
      for (let i = 0; i < 160; i++) {
        const call = { pitchId: 'goldo', aimU: 0, aimV: 0, effort: 0.5, errU: 0, errV: 0, errSpeed: 0, seed: 100 + i };
        const s = new PlaySim({ stage: g, call, fielders: defaultFielders(0.8, t), batR: 0.045, timingAssist: 0 });
        s.queueSwing({ tick: s.idealSwingTick() + (i % 7) - 3, aimX: s.launch.cross.x, aimY: s.launch.cross.y - 0.012, power: i % 2 === 0 });
        if (s.runToEnd().type === 'out_techo') n++;
      }
      return n;
    };
    expect(perdidas(CALLE)).toBeGreaterThan(20);
    expect(perdidas(cancha)).toBeLessThan(6);
  });

  it('para llegar al otro lado de algo se rodea por el camino mas corto', () => {
    const arco = [{ x0: -2, x1: 2, z0: -31, z1: -30 }];
    expect(rodeo(arco, 1.6, -28, 5, -33, 9)).toEqual({ x: 5, z: -33, d: Math.hypot(3.4, 5) });
    const atras = rodeo(arco, 1.6, -28, 0.5, -33, 9);
    expect(atras.x).toBeCloseTo(2.02, 2);
    expect(atras.z).toBeCloseTo(-29.98, 2);
    expect(atras.d).toBeGreaterThan(5.1);
    expect(atras.d).toBeLessThan(6.2);
    // Lo que quedo adentro se espera en la orilla.
    expect(rodeo(arco, 4, -28, 1.7, -30.4, 9)).toMatchObject({ x: 2, z: -30.4 });
  });

  it('nadie atraviesa el carro ni se para adentro a agarrarla', () => {
    const d = DIFFICULTY.normal;
    const E = stage.estorbos;
    let cerca = 0;
    let chances = 0;
    for (let k = 0; k < 260; k++) {
      const call = cpuPitch(newMatch({ innings: 9 }), d, new Rng(900 + k));
      const s = new PlaySim({ stage, call, fielders: defaultFielders(0.8), batR: 0.05, timingAssist: 0, mano: k % 2 ? d.mano : null });
      // Casi todas hacia el lado del carro.
      s.queueSwing({ tick: s.idealSwingTick() - 3 + (k % 5), aimX: s.launch.cross.x, aimY: s.launch.cross.y - (k % 9) * 0.004, power: k % 3 === 0 });
      while (s.phase !== 'listo' && s.tick < 9 / DT) {
        s.step();
        for (const f of s.fielders) {
          if (!cabe(E, f.p.x, f.p.z)) throw new Error(`jugada ${k}: alguien adentro en ${f.p.x.toFixed(2)}, ${f.p.z.toFixed(2)}`);
          if (f.state !== 'listo' && E.some((o) => o.x1 - o.x0 > 1.5 && f.p.x < o.x1 + 0.05 && f.p.z > o.z0 - 0.05 && f.p.z < o.z1 + 0.05)) cerca++;
        }
      }
      if (s.chance) {
        chances++;
        expect(cabe(E, s.chance.base, s.chance.z - 0.36)).toBe(true);
      }
    }
    // Que de verdad se haya jugado por ahi.
    expect(cerca).toBeGreaterThan(100);
    expect(chances).toBeGreaterThan(20);
  });
});

describe('reglas', () => {
  const mk = (type: Outcome['type'], bases: Outcome['bases'] = 0): Outcome => ({ type, bases, tick: 0 });
  it('tres strikes es out y tres outs cambian', () => {
    const m = newMatch({ innings: 5 });
    for (let i = 0; i < 3; i++) applyOutcome(m, mk('strike_cantado'));
    expect(m.outs).toBe(1);
    for (let i = 0; i < 6; i++) applyOutcome(m, mk('strike_abanicado'));
    expect(m.half).toBe(1);
    expect(m.outs).toBe(0);
  });
  it('cuatro bolas es base y con bases llenas entra carrera', () => {
    const m = newMatch();
    for (let i = 0; i < 12; i++) applyOutcome(m, mk('bola'));
    expect(m.bases).toEqual([true, true, true]);
    for (let i = 0; i < 4; i++) applyOutcome(m, mk('bola'));
    expect(m.score[0]).toBe(1);
  });
  it('el foul no poncha salvo que se pida', () => {
    const m = newMatch();
    for (let i = 0; i < 6; i++) applyOutcome(m, mk('foul'));
    expect(m.strikes).toBe(2);
    expect(m.outs).toBe(0);
    const m2 = newMatch({ foulPoncha: true });
    for (let i = 0; i < 3; i++) applyOutcome(m2, mk('foul'));
    expect(m2.outs).toBe(1);
  });
  it('jonron con bases llenas son cuatro', () => {
    const m = newMatch();
    applyOutcome(m, mk('hit', 1)); applyOutcome(m, mk('hit', 1)); applyOutcome(m, mk('hit', 1));
    expect(m.bases).toEqual([true, true, true]);
    applyOutcome(m, mk('jonron', 4));
    expect(m.score[0]).toBe(4);
    expect(m.bases).toEqual([false, false, false]);
  });
  it('el de casa no batea si ya gana y hay carrera que deja en el terreno', () => {
    const m = newMatch({ innings: 3 });
    const outs3 = () => { for (let i = 0; i < 3; i++) applyOutcome(m, mk('out_fly')); };
    outs3(); // alta 1
    applyOutcome(m, mk('jonron', 4)); outs3(); // baja 1: casa 1
    outs3(); outs3(); // 2
    outs3(); // alta 3
    expect(m.over).toBe(true);
    expect(m.winner).toBe(1);
    const w = newMatch({ innings: 3 });
    const o3 = () => { for (let i = 0; i < 3; i++) applyOutcome(w, mk('out_fly')); };
    o3(); o3(); o3(); o3(); o3(); // llega a la baja del 3, 0 a 0
    expect(batting(w)).toBe(1);
    applyOutcome(w, mk('jonron', 4));
    expect(w.over).toBe(true);
    expect(w.winner).toBe(1);
  });
  it('en empate se va a extra innings', () => {
    const m = newMatch({ innings: 3 });
    for (let i = 0; i < 18; i++) applyOutcome(m, mk('out_fly'));
    expect(m.over).toBe(false);
    expect(m.inning).toBe(4);
  });
});

describe('el arco de la Cancha de Honor', () => {
  const honor = stageFromJson(JSON.parse(readFileSync('public/assets/stage/honor/stage.json', 'utf8')));
  const arco = honor.landmarks.find((l) => l.name === 'arco')!;

  /** Tira una chapa de canto hacia el fondo y dice por donde entro y donde quedo. */
  const patea = (x: number, y: number, vx: number, z = -24, vz = -20) => {
    const c = newChapa({ x, y, z }, { x: vx, y: 1.2, z: vz }, { x: 1, y: 0, z: 0 }, 160);
    const rng = new Rng(7);
    let entro = 0;
    for (let i = 0; i < 240 * 6 && c.mode !== 'rest'; i++) {
      stepWorld(c, DT, honor, rng);
      if (leDio(arco, c.p, c.v, DT)) entro++;
    }
    return { entro, p: c.p };
  };

  it('solo vale la que entra por la boca, y la malla se la queda', () => {
    for (const [x, y] of [[0, 1], [-1.2, 0.8], [1.2, 1.3], [0.6, 0.6]]) {
      const r = patea(x, y, 0);
      expect(r.entro, `entra por ${x}`).toBe(1);
      expect(r.p.z).toBeGreaterThan(-31.2);
      expect(r.p.z).toBeLessThan(-29);
      expect(Math.abs(r.p.x)).toBeLessThan(1.7);
    }
  });

  it('por fuera del palo, por encima del travesano y desde atras no es gol', () => {
    expect(patea(2.1, 1, 0).entro).toBe(0);
    expect(patea(-2.4, 0.8, 0).entro).toBe(0);
    expect(patea(0, 2.9, 0).entro).toBe(0);
    expect(patea(2.6, 1, 0, -33, 14).entro).toBe(0);
  });
});

describe('los pipotes de la Escuela de Petroleo', () => {
  const ucv = stageFromJson(JSON.parse(readFileSync('public/assets/stage/ucv/stage.json', 'utf8')));

  it('no hay carros, y los pipotes amontonados se rodean como una sola cosa', () => {
    expect(ucv.boxes.some((b) => b.tag === 'car')).toBe(false);
    expect(ucv.landmarks.filter((l) => l.solido).map((l) => l.name).sort()).toEqual(['pipote_1', 'pipote_2', 'pipote_3', 'pipote_4', 'pipote_5', 'pipote_6', 'pipote_7']);
    const pila = ucv.estorbos.filter((o) => o.z0 < -16.5 && o.z1 > -17 && o.x0 < -2);
    expect(pila.length).toBe(1);
    expect(ucv.terreno.puestos.length).toBe(3);
    for (const p of ucv.terreno.puestos) expect(cabe(ucv.estorbos, p.x, p.z)).toBe(true);
  });

  it('el que la chapa toca de aire es doble, con la caja y no por pasarle cerca', () => {
    let dobles = 0;
    let rodando = 0;
    let cerca = 0;
    for (let k = 0; k < 900; k++) {
      const call = { pitchId: 'goldo', aimU: 0, aimV: 0, effort: 0.5, errU: 0, errV: 0, errSpeed: 0, seed: 3000 + k };
      const cfg = { stage: ucv, call, fielders: [], batR: 0.05, timingAssist: 0 };
      const s = new PlaySim(cfg);
      // Hacia el lado de los pipotes: un pelo temprano.
      const swing = { tick: s.idealSwingTick() - 2 - (k % 4), aimX: s.launch.cross.x, aimY: s.launch.cross.y - (k % 15) * 0.0016, power: k % 3 === 0 };
      s.queueSwing(swing);
      const o = s.runToEnd();
      const toques = s.events.filter((e) => e.type === 'impacto').map((e) => e.impact!.name ?? '');
      const primero = /^pipote/.test(toques[0] ?? '');
      if (primero) {
        dobles++;
        expect(o).toMatchObject({ type: 'hit', bases: 2, premio: toques[0] });
        expect(presiente(cfg, swing)).toMatchObject({ sale: true, premio: { name: toques[0] } });
      } else {
        expect(o.premio === undefined || o.premio === 'balancin').toBe(true);
        if (toques.some((n) => /^pipote/.test(n))) rodando++;
        if (s.trail.some((p) => ucv.landmarks.some((l) => l.solido && Math.hypot(p.x - l.p.x, p.y - l.p.y, p.z - l.p.z) < 0.6))) cerca++;
      }
    }
    console.log(`pipotes: ${dobles} dobles, ${rodando} de rebote, ${cerca} cerca sin premio`);
    expect(dobles).toBeGreaterThan(8);
    expect(cerca).toBeGreaterThan(0);
  });
});
