// Una jugada completa: del impulso del pitcher hasta que la chapa queda
// resuelta (strike, bola, foul, out o hit). Corre a paso fijo y no depende
// del dibujo: con las mismas entradas da siempre el mismo resultado.

import { V3, v3, add, addScaled, dist, distXZ, len, mul, norm, sub, clamp, clamp01 } from './vec';
import {
  DT,
  FIELD,
  CHAPA_R,
  StageGeom,
  gaveraHit,
  firstBoxHit,
  isFair,
  basesForZ,
} from './field';
import { Chapa, cloneChapa, stepAir, stepWorld, Impact, newChapa } from './chapa';
import { Launch, PitchCall, RELEASE, solveLaunch } from './pitches';
import { BatPose, Contact, SwingInput, SwingPlan, batPose, planSwing, stancePose, swingDone, tryContact } from './swing';
import type { Estilo } from './bateo';
import { Rng, mixSeed } from './rng';

export type Phase = 'impulso' | 'vuelo' | 'en_juego' | 'listo';

export type OutcomeType =
  | 'strike_cantado'
  | 'strike_abanicado'
  | 'bola'
  | 'foul'
  | 'golpeado'
  | 'out_fly'
  | 'out_rolin'
  | 'out_techo'
  | 'hit'
  | 'jonron';

export interface Outcome {
  type: OutcomeType;
  /** Bases que avanza el bateador: 0 si no aplica, 4 en jonron. */
  bases: 0 | 1 | 2 | 3 | 4;
  /** La chapa entro limpia por la boca de la gavera. */
  adentro?: boolean;
  contact?: Contact;
  /** Donde quedo resuelta la jugada. */
  where?: V3;
  fielder?: number;
  carro?: boolean;
  zapatos?: boolean;
  pared?: boolean;
  /** Se quedo corta: no paso la primera raya. */
  corta?: boolean;
  /** Metros desde el plato. */
  metros?: number;
  tick: number;
}

export type SimEventType =
  | 'suelta'
  | 'swing'
  | 'abanico'
  | 'contacto'
  | 'gavera'
  | 'impacto'
  | 'atrapada'
  | 'se_cayo'
  | 'fildeada'
  | 'resultado'
  | 'alarma'
  | 'zapatos';

export interface SimEvent {
  tick: number;
  type: SimEventType;
  p?: V3;
  impact?: Impact;
  contact?: Contact;
  fielder?: number;
  adentro?: boolean;
  speed?: number;
}

export type FielderState = 'listo' | 'reacciona' | 'corre' | 'atrapa' | 'la_tiene' | 'falla' | 'apoya';

export interface Fielder {
  id: number;
  home: V3;
  p: V3;
  vel: V3;
  state: FielderState;
  target: V3;
  /** Segundos que tarda en arrancar. */
  react: number;
  speed: number;
  reach: number;
  /** 0..1 que tan buenas manos. */
  skill: number;
  /** Hacia donde mira, radianes alrededor de Y (0 = +Z). */
  facing: number;
  /** Para la animacion: altura a la que intenta la atrapada. */
  catchY: number;
  isPitcher: boolean;
  stateT: number;
}

export interface FielderSetup {
  home: V3;
  skill: number;
  isPitcher?: boolean;
}

export function defaultFielders(skill: number): FielderSetup[] {
  return [
    // Despues de tirar queda parado un paso adelante de la raya.
    { home: v3(-0.05, 0, FIELD.rubberZ + 1.3), skill, isPitcher: true },
    { home: v3(-1.5, 0, -15.5), skill },
    { home: v3(1.55, 0, -22.5), skill },
    { home: v3(-0.4, 0, -30.5), skill },
  ];
}

export interface PlayConfig {
  stage: StageGeom;
  call: PitchCall;
  fielders: FielderSetup[];
  /** Radio efectivo del palo (ayuda al bateador). */
  batR: number;
  /** 0..1: cuanto se corrige el tiempo del swing hacia el ideal. */
  timingAssist: number;
  /** Segundos desde el arranque del impulso hasta soltar. */
  tRelease?: number;
  /** Punto de salida de la chapa, si viene de la animacion capturada. */
  release?: V3;
  batterRoot?: V3;
  /** De quien es el swing: cambia el recorrido del palo. */
  estilo?: Estilo;
}

interface PathSample {
  t: number;
  p: V3;
  air: boolean;
  touched: boolean;
}

const T_ROLIN_OUT = 2.0; // un rolin recogido antes de esto y antes de la raya de doble es out
const MAX_INPLAY = 9;
/** El batazo perfecto se da un pelo antes del plato: ahi el palo la manda derecho. */
export const ADELANTO = 0.008;
/** Mas alla de esto ya esta detras de las casas. */
const PERDIDA_X = FIELD.facadeX + 1.4;

export class PlaySim {
  readonly cfg: PlayConfig;
  readonly launch: Launch;
  readonly tRelease: number;
  readonly releaseTick: number;
  tick = 0;
  phase: Phase = 'impulso';
  chapa: Chapa;
  swing: SwingPlan | null = null;
  private queued: SwingInput | null = null;
  /** El toque que arranco el swing: con el y con cfg se rehace la jugada identica. */
  input: SwingInput | null = null;
  private whiffed = false;
  contact: Contact | null = null;
  outcome: Outcome | null = null;
  fielders: Fielder[];
  events: SimEvent[] = [];
  /** Trayectoria recorrida, para estela y repeticion. */
  trail: V3[] = [];
  private rngBounce: Rng;
  private rngField: Rng;
  private rngBat: Rng;
  private touched = false; // ya toco piso, pared o algo
  private firstTouchFair: boolean | null = null;
  private firstTouchGround = false;
  private wallTouched = false;
  private contactTick = 0;
  private settleTick = -1;
  private chaser = -1;
  private path: PathSample[] = [];
  private fumbleUntil = -1;
  private batterRoot: V3;

  constructor(cfg: PlayConfig) {
    this.cfg = cfg;
    const rel = cfg.release;
    this.launch = solveLaunch(cfg.call, FIELD.gavera, rel);
    this.tRelease = cfg.tRelease ?? RELEASE[this.launch.def.delivery].tRelease;
    this.releaseTick = Math.round(this.tRelease / DT);
    this.chapa = cloneChapa(this.launch.chapa);
    this.chapa.mode = 'held';
    this.rngBounce = new Rng(mixSeed(cfg.call.seed, 11));
    this.rngField = new Rng(mixSeed(cfg.call.seed, 23));
    this.rngBat = new Rng(mixSeed(cfg.call.seed, 37));
    this.batterRoot = cfg.batterRoot ?? FIELD.batterRoot;
    this.fielders = cfg.fielders.map((f, i) => ({
      id: i,
      home: { ...f.home },
      p: { ...f.home },
      vel: v3(),
      state: 'listo' as FielderState,
      target: { ...f.home },
      react: (f.isPitcher ? 0.5 : 0.27) + 0.1 * (1 - f.skill),
      speed: 5.4 + 1.1 * f.skill,
      reach: 0.85,
      skill: f.skill,
      facing: 0,
      catchY: 1.2,
      isPitcher: !!f.isPitcher,
      stateT: 0,
    }));
  }

  get time(): number {
    return this.tick * DT;
  }

  /** Segundos desde que la chapa salio de la mano (negativo antes). */
  get flightTime(): number {
    return (this.tick - this.releaseTick) * DT;
  }

  /** Tick en que habria que arrancar un swing normal para llegar justo. */
  idealSwingTick(power = false): number {
    const T = power ? 0.17 : 0.15;
    return Math.round((this.tRelease + this.launch.tToPlate - ADELANTO - T) / DT);
  }

  /** Programa un swing (la IA o el otro jugador en linea). */
  queueSwing(input: SwingInput): void {
    if (this.swing || this.phase === 'en_juego' || this.phase === 'listo') return;
    this.queued = input;
  }

  /** Swing ahora mismo. */
  swingNow(aimX: number, aimY: number, power: boolean): SwingInput | null {
    if (this.swing || this.phase === 'en_juego' || this.phase === 'listo') return null;
    const input: SwingInput = { tick: this.tick, aimX, aimY, power };
    this.startSwing(input);
    return input;
  }

  private startSwing(input: SwingInput): void {
    const t0 = input.tick * DT;
    const plan = planSwing(input, t0, this.cfg.batR, this.batterRoot, this.cfg.estilo);
    // Perdon de tiempo: el swing se estira o se apura un poco hacia el contacto ideal.
    const ideal = this.tRelease + this.launch.tToPlate - ADELANTO;
    const err = ideal - (t0 + plan.T);
    const shift = clamp(err * this.cfg.timingAssist, -0.4 * plan.T, 0.45 * plan.T);
    plan.T += shift;
    this.swing = plan;
    this.input = { ...input };
    this.queued = null;
    this.events.push({ tick: this.tick, type: 'swing' });
  }

  batPoseNow(alpha = 0): BatPose {
    const t = (this.tick + alpha) * DT;
    if (this.swing) return batPose(this.swing, t);
    return stancePose(this.batterRoot, t, this.cfg.estilo);
  }

  step(): void {
    if (this.phase === 'listo') return;
    if (this.queued && this.tick >= this.queued.tick) this.startSwing({ ...this.queued, tick: this.tick });

    if (this.phase === 'impulso') {
      if (this.tick >= this.releaseTick) {
        this.chapa = cloneChapa(this.launch.chapa);
        this.phase = 'vuelo';
        this.events.push({ tick: this.tick, type: 'suelta', p: { ...this.chapa.p }, speed: this.launch.speed });
      }
    } else if (this.phase === 'vuelo') {
      this.stepFlight();
    } else if (this.phase === 'en_juego') {
      this.stepInPlay();
    }
    if ((this.tick & 3) === 0 && this.chapa.mode !== 'held') this.trail.push({ ...this.chapa.p });
    this.tick++;

    if (this.outcome && this.settleTick >= 0 && this.tick >= this.settleTick) this.phase = 'listo';
  }

  // ------------------------------------------------------------- vuelo

  private stepFlight(): void {
    const c = this.chapa;
    const t = this.time;
    const sw = this.swing;
    const swingLive = !!sw && !this.contact && !swingDone(sw, t) && (t - sw.t0) / sw.T > 0.45;
    const sub = swingLive ? 20 : 2;
    const h = DT / sub;
    for (let i = 0; i < sub; i++) {
      const prev = c.p;
      if (this.outcome) {
        // Ya esta cantada: la chapa sigue cayendo solo para verse.
        stepWorld(c, h, this.cfg.stage, this.rngBounce, null);
        continue;
      }
      stepAir(c, h, this.launch.power);
      const tn = t + (i + 1) * h;

      if (sw && !this.contact) {
        const hit = tryContact(sw, c, tn, h, this.rngBat);
        if (hit) {
          this.onContact(hit);
          return;
        }
      }
      // La gavera.
      const g = gaveraHit(FIELD.gavera, prev, c.p, CHAPA_R);
      if (g) {
        this.events.push({ tick: this.tick, type: 'gavera', p: { ...c.p }, adentro: g.inside, speed: len(c.v) });
        if (g.inside) {
          // Queda bailando adentro.
          c.v = mul(c.v, 0.12);
          c.p = addScaled(c.p, FIELD.gavera.an, -0.1);
          c.mode = 'rest';
        } else {
          c.v = v3(c.v.x * 0.2, Math.abs(c.v.y) * 0.3 + 0.8, -Math.abs(c.v.z) * 0.25);
        }
        this.finish(sw ? 'strike_abanicado' : 'strike_cantado', 0, { adentro: g.inside });
        continue;
      }
      // El bateador.
      const br = this.batterRoot;
      if (c.p.y < 1.8 && Math.hypot(c.p.x - br.x, c.p.z - br.z) < 0.21) {
        c.v = v3(0.6, -0.5, -0.4);
        this.events.push({ tick: this.tick, type: 'impacto', p: { ...c.p }, impact: { kind: 'cosa', p: { ...c.p }, speed: 5, roof: false, name: 'bateador' } });
        this.finish(sw ? 'strike_abanicado' : 'golpeado', 0);
        continue;
      }
      // Piso o cualquier otra cosa antes de la gavera: bola.
      if (c.p.y <= 0.006 || c.p.z > 3.2 || Math.abs(c.p.x) > 3.6 || firstBoxHit(this.cfg.stage, c.p, CHAPA_R * 0.6)) {
        this.finish(sw ? 'strike_abanicado' : 'bola', 0);
        continue;
      }
    }
    if (sw && !this.contact && !this.whiffed && swingDone(sw, t)) {
      this.whiffed = true;
      this.events.push({ tick: this.tick, type: 'abanico' });
    }
    if (!this.outcome && this.flightTime > 4) this.finish(sw ? 'strike_abanicado' : 'bola', 0);
  }

  private onContact(hit: Contact): void {
    this.contact = hit;
    this.contactTick = this.tick;
    this.phase = 'en_juego';
    this.events.push({ tick: this.tick, type: 'contacto', p: { ...hit.p }, contact: hit, speed: hit.exitSpeed });
    const c = this.chapa;
    // Para atras: foul de una vez.
    if (c.v.z > 0.5) {
      this.firstTouchFair = false;
      this.finish('foul', 0, { contact: hit }, 1.6);
      return;
    }
    this.planFielding();
  }

  // ---------------------------------------------------------- en juego

  private planFielding(): void {
    // La trayectoria se puede predecir exacta porque los rebotes usan un
    // generador propio que aqui se clona.
    const ghost = cloneChapa(this.chapa);
    const rng = new Rng(this.rngBounce.state);
    const path: PathSample[] = [];
    let touched = false;
    const h = DT / 4;
    const steps = Math.ceil(7.5 / h);
    for (let i = 0; i < steps; i++) {
      const imp = stepWorld(ghost, h, this.cfg.stage, rng, null);
      if (imp) touched = true;
      if (i % 16 === 0) path.push({ t: (i + 1) * h, p: { ...ghost.p }, air: ghost.mode === 'air', touched });
      if (ghost.mode === 'rest') {
        path.push({ t: (i + 1) * h, p: { ...ghost.p }, air: false, touched: true });
        break;
      }
    }
    this.path = path;

    let bestI = Infinity;
    let best = -1;
    for (const f of this.fielders) {
      for (let i = 0; i < path.length && i < bestI; i++) {
        const s = path[i];
        if (s.p.y > 2.35) continue;
        if (s.p.z > -1.5) continue; // nadie se mete encima del bateador
        const run = Math.max(0, s.t - f.react) * f.speed * 0.92;
        if (distXZ(f.p, s.p) <= f.reach + run) {
          bestI = i;
          best = f.id;
          break;
        }
      }
    }
    const end = path[path.length - 1].p;
    if (best < 0) {
      // Nadie llega: el mas cercano al final sale a buscarla.
      let bd = Infinity;
      for (const f of this.fielders) {
        const d = distXZ(f.p, end);
        if (d < bd) {
          bd = d;
          best = f.id;
        }
      }
      bestI = path.length - 1;
    }
    this.chaser = best;
    for (const f of this.fielders) {
      f.state = 'reacciona';
      f.stateT = 0;
      if (f.id === best) {
        const s = path[Math.min(bestI, path.length - 1)];
        f.target = v3(s.p.x, 0, s.p.z);
        f.catchY = s.p.y;
      } else {
        // Los demas apoyan: se acercan a la jugada sin estorbar.
        const to = sub(v3(end.x, 0, end.z), f.home);
        const d = len(to) || 1;
        f.target = addScaled(f.home, to, Math.min(1, 2.2 / d));
      }
    }
  }

  private stepInPlay(): void {
    const c = this.chapa;
    const sub = 4;
    const h = DT / sub;
    for (let i = 0; i < sub; i++) {
      const wasAir = c.mode === 'air';
      const prevZ = c.p.z;
      const imp = stepWorld(c, h, this.cfg.stage, this.rngBounce, null);
      if (imp) this.onImpact(imp);
      if (this.outcome) continue;
      // Jonron de aire: cruza la raya sin haber tocado nada, por la calle o por
      // encima de los techos.
      if (wasAir && !this.touched && prevZ > FIELD.lines.jonron && c.p.z <= FIELD.lines.jonron && isFair(c.p)) {
        this.finish('jonron', 4, { contact: this.contact!, where: { ...c.p } }, 2.6);
      }
      // Los zapatos del cable.
      if (wasAir && !this.touched) {
        for (const lm of this.cfg.stage.landmarks) {
          if (dist(c.p, lm.p) < lm.r) {
            this.events.push({ tick: this.tick, type: 'zapatos', p: { ...lm.p } });
            c.v = mul(c.v, 0.35);
            this.finish('jonron', 4, { contact: this.contact!, where: { ...lm.p }, zapatos: true }, 2.6);
            break;
          }
        }
      }
    }
    this.stepFielders();
    if (!this.outcome) {
      const since = (this.tick - this.contactTick) * DT;
      if (c.mode === 'rest' || since > MAX_INPLAY) this.resolveAtRest();
    }
  }

  private onImpact(imp: Impact): void {
    this.events.push({ tick: this.tick, type: 'impacto', p: imp.p, impact: imp, speed: imp.speed });
    if (imp.kind === 'carro' && imp.speed > 3) this.events.push({ tick: this.tick, type: 'alarma', p: imp.p });
    const first = !this.touched;
    this.touched = true;
    if (!first || this.outcome) return;
    const fair = isFair(imp.p);
    this.firstTouchFair = fair;
    this.firstTouchGround = imp.kind === 'piso' || imp.kind === 'acera';
    if (!fair) {
      this.finish('foul', 0, { contact: this.contact!, where: imp.p }, 1.8);
      return;
    }
    if (imp.roof || (imp.kind === 'piso' && Math.abs(imp.p.x) > PERDIDA_X)) {
      // Se embarco (en un techo o detras de las casas): despues de la raya de
      // jonron la boto, antes es out.
      if (imp.p.z <= FIELD.lines.jonron) this.finish('jonron', 4, { contact: this.contact!, where: imp.p }, 2.4);
      else this.finish('out_techo', 0, { contact: this.contact!, where: imp.p }, 2.0);
      return;
    }
    if (imp.kind === 'carro') {
      this.finish('hit', 2, { contact: this.contact!, where: imp.p, carro: true }, 2.4);
      return;
    }
    if (imp.kind === 'pared' || imp.kind === 'poste' || imp.kind === 'cosa') this.wallTouched = true;
  }

  private stepFielders(): void {
    const c = this.chapa;
    const dt = DT;
    for (const f of this.fielders) {
      f.stateT += dt;
      if (f.state === 'listo' || f.state === 'la_tiene') {
        f.vel = v3();
        continue;
      }
      if (f.state === 'reacciona') {
        if (f.stateT >= f.react) {
          f.state = f.id === this.chaser ? 'corre' : 'apoya';
          f.stateT = 0;
        }
        continue;
      }
      if (f.state === 'falla') {
        f.vel = mul(f.vel, 0.9);
        if (f.stateT > 0.45) {
          f.state = 'corre';
          f.stateT = 0;
        }
        continue;
      }
      // El que persigue corrige hacia la chapa cuando ya esta cerca o en el piso.
      if (f.id === this.chaser && (c.mode !== 'air' || distXZ(f.p, c.p) < 2.5)) {
        f.target = v3(c.p.x, 0, c.p.z);
      }
      const to = v3(f.target.x - f.p.x, 0, f.target.z - f.p.z);
      const d = len(to);
      const maxV = f.state === 'apoya' ? f.speed * 0.55 : f.speed;
      const want = d > 0.05 ? mul(to, Math.min(maxV, d / 0.12) / d) : v3();
      // Aceleracion limitada: no arranca ni frena de golpe.
      const dv = sub(want, f.vel);
      const dvl = len(dv);
      const maxDv = 11 * dt;
      f.vel = dvl > maxDv ? addScaled(f.vel, dv, maxDv / dvl) : want;
      f.p = addScaled(f.p, f.vel, dt);
      const sp = len(f.vel);
      if (sp > 0.4) f.facing = Math.atan2(f.vel.x, f.vel.z);

      if (f.id !== this.chaser || this.tick < this.fumbleUntil) continue;
      if (c.mode === 'held') continue;
      const dxz = distXZ(f.p, c.p);
      if (c.mode === 'air') {
        if (dxz < f.reach && c.p.y < 2.4 && c.p.y > 0.05 && c.p.z < -1.2) this.tryCatch(f, sp);
      } else if (dxz < f.reach * 0.75) {
        this.fieldIt(f);
      }
    }
  }

  private tryCatch(f: Fielder, runSpeed: number): void {
    const c = this.chapa;
    const sp = len(c.v);
    f.catchY = c.p.y;
    if (this.touched) {
      // Ya pico: se recoge, no es out de fly.
      if (sp < 9) this.fieldIt(f);
      return;
    }
    const tight = clamp01(runSpeed / f.speed);
    const p = clamp(f.skill * (1 - 0.018 * Math.max(0, sp - 8)) - 0.2 * tight, 0.08, 0.97);
    if (this.rngField.chance(p)) {
      c.mode = 'held';
      c.v = v3();
      f.state = 'la_tiene';
      f.vel = v3();
      this.events.push({ tick: this.tick, type: 'atrapada', p: { ...c.p }, fielder: f.id });
      this.finish('out_fly', 0, { contact: this.contact!, where: { ...c.p }, fielder: f.id }, 1.7);
    } else {
      // Se le cayo: rebota en la mano y sigue viva.
      this.events.push({ tick: this.tick, type: 'se_cayo', p: { ...c.p }, fielder: f.id });
      const away = norm(v3(c.v.x, 0, c.v.z));
      c.v = v3(away.x * sp * 0.18 + this.rngField.gauss() * 0.8, 1.2 + this.rngField.next(), away.z * sp * 0.18 + this.rngField.gauss() * 0.8);
      c.w *= 0.2;
      this.touched = true;
      if (this.firstTouchFair === null) {
        this.firstTouchFair = isFair(c.p);
        this.firstTouchGround = false;
        this.wallTouched = true; // ya no puede ser rolin de out
      }
      f.state = 'falla';
      f.stateT = 0;
      this.fumbleUntil = this.tick + Math.round(0.55 / DT);
    }
  }

  private fieldIt(f: Fielder): void {
    const c = this.chapa;
    c.mode = 'held';
    c.v = v3();
    f.state = 'la_tiene';
    f.vel = v3();
    f.catchY = Math.min(0.4, c.p.y + 0.1);
    this.events.push({ tick: this.tick, type: 'fildeada', p: { ...c.p }, fielder: f.id });
    if (this.outcome) return;
    const since = (this.tick - this.contactTick) * DT;
    const where = { ...c.p };
    if (this.firstTouchFair === false) {
      this.finish('foul', 0, { contact: this.contact!, where }, 1.2);
      return;
    }
    // Para ser hit tiene que pasar la primera raya. Y si es un rolin que alguien
    // recoge rapido antes de la de doble, tambien es out.
    if (where.z > FIELD.lines.hit) {
      this.finish('out_rolin', 0, { contact: this.contact!, where, fielder: f.id, corta: since > 1.2 }, 1.5);
      return;
    }
    if (where.z > FIELD.lines.doble && this.firstTouchGround && !this.wallTouched && since <= T_ROLIN_OUT) {
      this.finish('out_rolin', 0, { contact: this.contact!, where, fielder: f.id }, 1.5);
      return;
    }
    this.finish('hit', basesForZ(where.z), { contact: this.contact!, where, fielder: f.id, pared: this.wallTouched }, 1.6);
  }

  private resolveAtRest(): void {
    const c = this.chapa;
    const where = { ...c.p };
    if (this.firstTouchFair === false || !isFair(where)) {
      this.finish('foul', 0, { contact: this.contact!, where }, 1.0);
      return;
    }
    if (where.z > FIELD.lines.hit) {
      this.finish('out_rolin', 0, { contact: this.contact!, where, corta: true }, 1.2);
      return;
    }
    this.finish('hit', basesForZ(where.z), { contact: this.contact!, where, pared: this.wallTouched }, 1.2);
  }

  private finish(type: OutcomeType, bases: 0 | 1 | 2 | 3 | 4, extra: Partial<Outcome> = {}, settle = 1.1): void {
    if (this.outcome) return;
    const where = extra.where ?? { ...this.chapa.p };
    this.outcome = {
      type,
      bases,
      tick: this.tick,
      where,
      metros: Math.hypot(where.x, where.z),
      ...extra,
    };
    this.settleTick = this.tick + Math.round(settle / DT);
    this.events.push({ tick: this.tick, type: 'resultado', p: where });
  }

  /** Corre la jugada hasta el final. Para pruebas, IA contra IA y el lado remoto. */
  runToEnd(maxTicks = 240 * 16): Outcome {
    while (this.phase !== 'listo' && this.tick < maxTicks) this.step();
    if (!this.outcome) this.finish('bola', 0);
    return this.outcome!;
  }
}

export { newChapa, add };
