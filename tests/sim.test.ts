import { describe, it, expect } from 'vitest';
import { PlaySim, defaultFielders, Outcome } from '../src/sim/play';
import { defaultStage, DT } from '../src/sim/field';
import { newMatch, applyOutcome, batting, MatchState } from '../src/sim/rules';
import { DIFFICULTY, cpuPitch, cpuSwing, Difficulty } from '../src/sim/ai';
import { Rng } from '../src/sim/rng';
import { planSwing, sweetSpeed } from '../src/sim/swing';
import { PITCHES } from '../src/sim/pitches';

const stage = defaultStage();

function playPitch(m: MatchState, d: Difficulty, rng: Rng, last?: string) {
  const call = cpuPitch(m, d, rng, last);
  const sim = new PlaySim({ stage, call, fielders: defaultFielders(d.cpuFieldSkill), batR: d.cpuBatR, timingAssist: 0 });
  const sw = cpuSwing(sim.launch, m, d, rng, sim.tRelease);
  if (sw) sim.queueSwing(sw);
  const o = sim.runToEnd();
  return { o, call, sim };
}

function playGame(seed: number, d: Difficulty, innings: 5 | 7 | 9 = 5) {
  const rng = new Rng(seed);
  const m = newMatch({ innings });
  const tally: Record<string, number> = {};
  let last: string | undefined;
  let guard = 0;
  const dist: number[] = [];
  const ev: number[] = [];
  while (!m.over && guard++ < 3000) {
    const { o, call } = playPitch(m, d, rng, last);
    last = call.pitchId;
    const key = o.type === 'hit' ? `hit${o.bases}` : o.type;
    tally[key] = (tally[key] ?? 0) + 1;
    if (o.contact) { ev.push(o.contact.exitSpeed); if (o.type === 'hit' || o.type === 'jonron' || o.type.startsWith('out')) dist.push(o.metros ?? 0); }
    applyOutcome(m, o);
  }
  return { m, tally, dist, ev, guard };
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

describe('partido completo maquina contra maquina', () => {
  for (const id of ['facil', 'normal', 'dificil'] as const) {
    it(`termina y da numeros de beisbol (${id})`, () => {
      const total: Record<string, number> = {};
      let runs = 0, games = 0, pitches = 0, hits = 0;
      const dist: number[] = [];
      const ev: number[] = [];
      for (let g = 0; g < 14; g++) {
        const r = playGame(1000 + g * 77, DIFFICULTY[id]);
        expect(r.m.over).toBe(true);
        games++;
        runs += r.m.score[0] + r.m.score[1];
        hits += r.m.hits[0] + r.m.hits[1];
        pitches += r.m.pitches;
        for (const k in r.tally) total[k] = (total[k] ?? 0) + r.tally[k];
        dist.push(...r.dist); ev.push(...r.ev);
      }
      const n = Object.values(total).reduce((a, b) => a + b, 0);
      const pct = Object.entries(total).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${(100 * v / n).toFixed(1)}%`).join(', ');
      dist.sort((a, b) => a - b); ev.sort((a, b) => a - b);
      const q = (a: number[], f: number) => a.length ? a[Math.floor((a.length - 1) * f)].toFixed(0) : '-';
      console.log(`[${id}] carreras/juego ${(runs / games).toFixed(1)} hits/juego ${(hits / games).toFixed(1)} pitcheos/juego ${(pitches / games).toFixed(0)}\n  ${pct}\n  metros p10/p50/p90/max ${q(dist, .1)}/${q(dist, .5)}/${q(dist, .9)}/${q(dist, 1)}  salida p50/p90 ${q(ev, .5)}/${q(ev, .9)} m/s`);
    }, 120000);
  }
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
