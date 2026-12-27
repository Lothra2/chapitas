// Las reglas del partido, tal como se jugaba:
// tres strikes es out, cuatro bolas es base, tres outs y se cambia,
// a 5, 7 o 9 innings. No se corren las bases: los corredores son fantasmas.

import type { Outcome } from './play';

export type Innings = 3 | 5 | 7 | 9;

export interface MatchConfig {
  innings: Innings;
  /** Con dos strikes el foul poncha. En la calle se jugaba de las dos formas. */
  foulPoncha: boolean;
  /** Chapas de poder que hacen falta para llenar el medidor. */
  powerMax: number;
}

export const DEFAULT_MATCH: MatchConfig = { innings: 5, foulPoncha: false, powerMax: 6 };

export interface MatchState {
  cfg: MatchConfig;
  inning: number; // desde 1
  /** 0 = arriba (batea el visitante), 1 = abajo (batea el de casa). */
  half: 0 | 1;
  outs: number;
  balls: number;
  strikes: number;
  bases: [boolean, boolean, boolean];
  score: [number, number];
  /** Carreras por inning de cada equipo. */
  line: [number[], number[]];
  hits: [number, number];
  /** Turno al bate dentro de cada equipo. */
  order: [number, number];
  /** Chapas de poder de cada equipo (las gana pitcheando y bateando). */
  power: [number, number];
  over: boolean;
  winner: 0 | 1 | -1;
  pitches: number;
}

export type RuleEventType =
  | 'strike'
  | 'bola'
  | 'foul'
  | 'ponche'
  | 'base_bolas'
  | 'golpeado'
  | 'out'
  | 'hit'
  | 'jonron'
  | 'carrera'
  | 'cambio'
  | 'fin';

export interface RuleEvent {
  type: RuleEventType;
  n?: number;
  team?: 0 | 1;
  text?: string;
}

export function newMatch(cfg: Partial<MatchConfig> = {}): MatchState {
  return {
    cfg: { ...DEFAULT_MATCH, ...cfg },
    inning: 1,
    half: 0,
    outs: 0,
    balls: 0,
    strikes: 0,
    bases: [false, false, false],
    score: [0, 0],
    line: [[0], []],
    hits: [0, 0],
    order: [0, 0],
    power: [0, 0],
    over: false,
    winner: -1,
    pitches: 0,
  };
}

/** Equipo al bate. */
export const batting = (m: MatchState): 0 | 1 => m.half;
/** Equipo en el campo. */
export const fielding = (m: MatchState): 0 | 1 => (m.half === 0 ? 1 : 0);

function addPower(m: MatchState, team: 0 | 1, n: number): void {
  m.power[team] = Math.max(0, Math.min(m.cfg.powerMax, m.power[team] + n));
}

export function spendPower(m: MatchState, team: 0 | 1, n: number): boolean {
  if (m.power[team] < n) return false;
  m.power[team] -= n;
  return true;
}

function score(m: MatchState, n: number, ev: RuleEvent[]): void {
  if (n <= 0) return;
  const t = batting(m);
  m.score[t] += n;
  const line = m.line[t];
  line[line.length - 1] += n;
  ev.push({ type: 'carrera', n, team: t });
}

/** Avanza a todos `n` bases, con el bateador incluido. Devuelve las carreras. */
function advance(m: MatchState, n: number): number {
  let runs = 0;
  const b = m.bases;
  const next: [boolean, boolean, boolean] = [false, false, false];
  for (let i = 2; i >= 0; i--) {
    if (!b[i]) continue;
    const to = i + n;
    if (to >= 3) runs++;
    else next[to] = true;
  }
  if (n >= 4) runs++;
  else next[n - 1] = true;
  m.bases = next;
  return runs;
}

/** Base por bolas o golpeado: solo avanzan los forzados. */
function walk(m: MatchState): number {
  const b = m.bases;
  let runs = 0;
  if (b[0]) {
    if (b[1]) {
      if (b[2]) runs++;
      b[2] = true;
    }
    b[1] = true;
  }
  b[0] = true;
  return runs;
}

function nextBatter(m: MatchState): void {
  m.balls = 0;
  m.strikes = 0;
  m.order[batting(m)]++;
}

function out(m: MatchState, ev: RuleEvent[]): void {
  m.outs++;
  ev.push({ type: 'out', n: m.outs });
  nextBatter(m);
  if (m.outs >= 3) changeSides(m, ev);
}

function changeSides(m: MatchState, ev: RuleEvent[]): void {
  m.outs = 0;
  m.balls = 0;
  m.strikes = 0;
  m.bases = [false, false, false];
  const last = m.cfg.innings;
  if (m.half === 0) {
    // Si el de casa ya gana al terminar la parte alta del ultimo, no batea.
    if (m.inning >= last && m.score[1] > m.score[0]) return end(m, ev);
    m.half = 1;
    m.line[1].push(0);
  } else {
    if (m.inning >= last && m.score[0] !== m.score[1]) return end(m, ev);
    m.half = 0;
    m.inning++;
    m.line[0].push(0);
  }
  ev.push({ type: 'cambio' });
}

function end(m: MatchState, ev: RuleEvent[]): void {
  m.over = true;
  m.winner = m.score[0] === m.score[1] ? -1 : m.score[0] > m.score[1] ? 0 : 1;
  ev.push({ type: 'fin', team: m.winner === -1 ? undefined : m.winner });
}

function checkWalkOff(m: MatchState, ev: RuleEvent[]): void {
  if (!m.over && m.half === 1 && m.inning >= m.cfg.innings && m.score[1] > m.score[0]) end(m, ev);
}

/** Aplica el resultado de un lanzamiento. Devuelve lo que hay que cantar. */
export function applyOutcome(m: MatchState, o: Outcome): RuleEvent[] {
  const ev: RuleEvent[] = [];
  if (m.over) return ev;
  m.pitches++;
  const bat = batting(m);
  const fld = fielding(m);
  switch (o.type) {
    case 'strike_cantado':
    case 'strike_abanicado':
      m.strikes++;
      addPower(m, fld, 1);
      if (m.strikes >= 3) {
        ev.push({ type: 'ponche' });
        addPower(m, fld, 1);
        out(m, ev);
      } else ev.push({ type: 'strike', n: m.strikes });
      break;
    case 'foul':
      if (m.strikes < 2) {
        m.strikes++;
        ev.push({ type: 'foul', n: m.strikes });
      } else if (m.cfg.foulPoncha) {
        ev.push({ type: 'ponche' });
        out(m, ev);
      } else ev.push({ type: 'foul', n: m.strikes });
      break;
    case 'bola':
      m.balls++;
      if (m.balls >= 4) {
        ev.push({ type: 'base_bolas' });
        const r = walk(m);
        nextBatter(m);
        score(m, r, ev);
      } else ev.push({ type: 'bola', n: m.balls });
      break;
    case 'golpeado': {
      ev.push({ type: 'golpeado' });
      const r = walk(m);
      nextBatter(m);
      score(m, r, ev);
      break;
    }
    case 'out_fly':
    case 'out_rolin':
    case 'out_techo':
      addPower(m, fld, 1);
      out(m, ev);
      break;
    case 'hit': {
      m.hits[bat]++;
      addPower(m, bat, o.bases >= 2 ? 2 : 1);
      ev.push({ type: 'hit', n: o.bases });
      const r = advance(m, o.bases);
      nextBatter(m);
      score(m, r, ev);
      break;
    }
    case 'jonron': {
      m.hits[bat]++;
      addPower(m, bat, 3);
      ev.push({ type: 'jonron' });
      const r = advance(m, 4) + (o.napa ? 1 : 0);
      nextBatter(m);
      score(m, r, ev);
      break;
    }
  }
  checkWalkOff(m, ev);
  return ev;
}

export function cloneMatch(m: MatchState): MatchState {
  return JSON.parse(JSON.stringify(m)) as MatchState;
}

export const inningLabel = (m: MatchState): string => `${m.half === 0 ? 'Alta' : 'Baja'} del ${m.inning}`;
