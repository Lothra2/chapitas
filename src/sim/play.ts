// Una jugada completa: del impulso del pitcher hasta que la chapa queda
// resuelta (strike, bola, foul, out o hit). Corre a paso fijo y no depende
// del dibujo: con las mismas entradas da siempre el mismo resultado.

import { V3, v3, add, addScaled, dist, distXZ, len, mul, norm, sub, clamp, clamp01, smoothstep } from './vec';
import {
  DT,
  FIELD,
  CHAPA_R,
  CALLE,
  StageGeom,
  Terreno,
  gaveraHit,
  firstBoxHit,
  isFair,
  leDio,
  solidoDe,
  basesForZ,
  cabe,
  rodeo,
  saca,
} from './field';
import { Chapa, cloneChapa, stepAir, stepWorld, Impact, newChapa } from './chapa';
import { Launch, PitchCall, RELEASE, solveLaunch } from './pitches';
import { BatPose, Contact, SwingInput, SwingPlan, batPose, planSwing, TARDA, TARDA_PALAZO, stancePose, swingDone, tryContact } from './swing';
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
  /** Le pego a algo del lugar que tiene premio: su nombre. */
  premio?: string;
  /** El jonron trae una carrera de mas. */
  napa?: boolean;
  pared?: boolean;
  /** Se quedo corta: no paso la primera raya. */
  corta?: boolean;
  /** La agarro quien juega, llevando la mano: viva es out aunque ya haya picado. */
  viva?: boolean;
  /** Y de no agarrarla era jonron. */
  robo?: boolean;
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
  | 'se_fue'
  | 'fildeada'
  | 'resultado'
  | 'alarma'
  | 'premio';

export interface SimEvent {
  tick: number;
  type: SimEventType;
  /** Que cosa del lugar fue, en 'premio'. */
  name?: string;
  p?: V3;
  impact?: Impact;
  contact?: Contact;
  fielder?: number;
  adentro?: boolean;
  speed?: number;
}

/** El que apoya va al trote: que parte de su velocidad usa. */
export const APOYA = 0.55;

export type FielderState = 'listo' | 'reacciona' | 'corre' | 'ataja' | 'la_tiene' | 'falla' | 'apoya';

/** Quien juega lleva la mano del que la va a buscar. */
export interface AMano {
  /** Metros entre la mano y la chapa que se perdonan. */
  radio: number;
  /** Metros que se corre el aro mientras la chapa viene lejos. Con 0 no se mueve nunca. */
  baila: number;
}

/** Una chapa viva a la que alguien llega. Se resuelve cuando cruza el plano `z`. */
export interface Chance {
  fielder: number;
  x: number;
  y: number;
  z: number;
  /** Metros por segundo que trae al llegar. */
  v: V3;
  /** Desde cuando se lleva la mano y cuando llega la chapa, en pasos. */
  desde: number;
  tick: number;
  /** Todavia no ha tocado nada. */
  aire: boolean;
  /** Donde se para el que fildea si nadie lo mueve. */
  base: number;
  /** Desde donde llega resbalando el aro a su sitio. */
  ex: number;
  ey: number;
  /** Sola era jonron. */
  robo: boolean;
  /** Ya paso, y a cuantos metros de la mano. Negativo mientras no pase. */
  lejos: number;
}

/** Un movimiento del dedo: a donde quiere la mano desde ese paso. */
export interface PasoMano {
  tick: number;
  x: number;
  y: number;
}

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

/** Donde y cuando alguien se va a encontrar con la chapa, y como viene corriendo. */
export interface Encuentro {
  p: V3;
  v: V3;
  t: number;
  x: number;
  z: number;
  vx: number;
  vz: number;
}

export interface FielderSetup {
  home: V3;
  skill: number;
  isPitcher?: boolean;
}

export function defaultFielders(skill: number, terreno: Terreno = CALLE): FielderSetup[] {
  return [
    // Despues de tirar queda parado un paso adelante de la raya.
    { home: v3(-0.05, 0, FIELD.rubberZ + 1.3), skill, isPitcher: true },
    ...terreno.puestos.map((p) => ({ home: { ...p }, skill })),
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
  /** Si esta, las que se pueden agarrar vivas las decide la mano de quien juega. */
  mano?: AMano | null;
}

interface PathSample {
  t: number;
  p: V3;
  v: V3;
  air: boolean;
  touched: boolean;
  /** De aqui en adelante la jugada ya esta cantada. */
  fin: boolean;
}

const T_ROLIN_OUT = 2.0; // un rolin recogido antes de esto y antes de la raya de doble es out
const MAX_INPLAY = 9;
/** Lo que le queda al palo de alcance cuando una persona tira el palazo. */
const ALCANCE_PALAZO = 0.85;

/** El batazo perfecto se da un pelo antes del plato: ahi el palo la manda derecho. */
export const ADELANTO = 0.008;
/** Mas alto que esto no se recoge nada, aunque este quieta. */
const ALCANCE_Y = 2.15;
/** Segundos antes de que llegue en que la mano pasa a manos de quien juega. */
const VENTANA = 0.62;
/** De aqui en adelante (de 1 a 0) el aro ya no se mueve de su sitio. */
const ARO_QUIETO = 0.5;
/** El que ataja se para un poco detras de donde la espera la mano. */
const ATRAS = 0.36;
/** Lo que da el brazo de lado con el cuerpo estirado. */
export const BRAZADA = 0.95;
const MANO_V = 9.5;

/** Lo que va a pasar con este swing, sabido antes de tiempo. */
export interface Presagio {
  /** Segundo del golpe o, si no hay, de cuando la chapa pasa por el plato. */
  t: number;
  contact: Contact | null;
  /** Se va por encima de todo, o le da a algo con premio. */
  sale: boolean;
  /** Metros que vuela antes de tocar algo. */
  vuela: number;
  foul: boolean;
  /** Que canta el arbitro si no hubo golpe. */
  type: OutcomeType | null;
  /** Por donde pasa la raya del jonron y a cuanto va, si la pasa en el aire. */
  cruce?: { p: V3; v: V3 };
  /** A que le va a dar de una, si le da a algo con premio. */
  premio?: { name: string; p: V3 };
}

/**
 * Corre la jugada aparte, sin los que fildean, nada mas hasta saber si se va. Con eso el
 * reloj se puede frenar antes del golpe de los batazos grandes. No decide nada.
 */
export function presiente(cfg: PlayConfig, input: SwingInput | null): Presagio {
  const g = new PlaySim({ ...cfg, fielders: [], mano: null });
  if (input) g.queueSwing(input);
  while (!g.contact && !g.outcome && g.tick < 6 / DT) g.step();
  const k = g.contact;
  if (!k) return { t: g.tRelease + g.launch.tToPlate, contact: null, sale: false, vuela: 0, foul: false, type: g.outcome?.type ?? null };
  const out: Presagio = { t: g.time, contact: k, sale: false, vuela: 0, foul: !!g.outcome, type: null };
  if (out.foul) return out;
  const c = cloneChapa(g.chapa);
  const rng = new Rng(mixSeed(cfg.call.seed, 11));
  const h = DT / 4;
  let toco = false;
  for (let i = 0; i < 3 / h; i++) {
    const z = c.p.z;
    const imp = stepWorld(c, h, cfg.stage, rng, null);
    if (!toco) out.vuela = Math.hypot(c.p.x, c.p.z);
    if (imp) {
      if (!toco) out.foul = !isFair(imp.p);
      if (out.foul) break;
      const lm = toco ? undefined : solidoDe(cfg.stage, imp.name);
      if (lm) {
        out.sale = true;
        out.premio = { name: lm.name, p: { ...imp.p } };
        break;
      }
      // Pegar en una pared y embarcarse despues de la raya tambien es botarla.
      if (imp.roof || (imp.kind === 'piso' && Math.abs(imp.p.x) > cfg.stage.terreno.perdida)) {
        out.sale = imp.p.z <= FIELD.lines.jonron;
        break;
      }
      if ((imp.kind === 'carro' && cfg.stage.terreno.carroDoble) || (imp.kind === 'piso' && c.p.z > FIELD.lines.triple)) break;
      toco = true;
      continue;
    }
    if (toco) continue;
    if (z > FIELD.lines.jonron && c.p.z <= FIELD.lines.jonron && isFair(c.p)) {
      out.sale = true;
      out.cruce = { p: { ...c.p }, v: { ...c.v } };
      break;
    }
    const lm = cfg.stage.landmarks.find((l) => leDio(l, c.p, c.v, h));
    if (lm) {
      out.sale = true;
      out.premio = { name: lm.name, p: { ...c.p } };
      break;
    }
  }
  return out;
}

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
  private premiado = false;
  private contactTick = 0;
  private settleTick = -1;
  private chaser = -1;
  private path: PathSample[] = [];
  /** El recorrido previsto deja de valer cuando a alguien se le cae la chapa. */
  private pathOk = false;
  private fumbleUntil = -1;
  private batterRoot: V3;
  private terreno: Terreno;
  /** La que se puede agarrar viva en esta jugada. */
  chance: Chance | null = null;
  /** Donde va la mano y donde la quiere el dedo. */
  readonly mano = { x: 0, y: 1.1 };
  private readonly quiere = { x: 0, y: 1.1 };
  /** Todo lo que dijo el dedo: con esto se rehace la jugada identica. */
  readonly pasosMano: PasoMano[] = [];
  private iMano = 0;

  constructor(cfg: PlayConfig) {
    this.cfg = cfg;
    this.terreno = cfg.stage.terreno;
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

  /** Batea una persona, y no la maquina: va guiada por un solo aro para los dos botones. */
  private get conAro(): boolean {
    return this.cfg.timingAssist > 0;
  }

  /** Tick en que habria que arrancar un swing normal para llegar justo. */
  idealSwingTick(power = false): number {
    const T = power && !this.conAro ? TARDA_PALAZO : TARDA;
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
    if (input.power && this.conAro) {
      // El palazo de una persona llega a la misma hora que su swing normal y va igual de duro. Lo que cuesta es
      // que perdona menos: las mismas carreras que con el normal, con mas jonrones y mas abanicadas.
      plan.tramo *= TARDA / plan.T;
      plan.T = TARDA;
      plan.rEff *= ALCANCE_PALAZO;
    }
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
        this.finish(sw ? 'strike_abanicado' : 'strike_cantado', 0, { adentro: g.inside }, sw ? 0.62 : 0.8);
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

  /** Por donde va a pasar la chapa bateada, si nadie la toca. */
  get camino(): readonly PathSample[] {
    return this.path;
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
    if (this.fielders.length) this.planFielding();
  }

  // ---------------------------------------------------------- en juego

  private preveCamino(): void {
    // La trayectoria se puede predecir exacta porque los rebotes usan un
    // generador propio que aqui se clona.
    const ghost = cloneChapa(this.chapa);
    const rng = new Rng(this.rngBounce.state);
    const path: PathSample[] = [];
    let touched = false;
    let fin = false;
    const h = DT / 4;
    const steps = Math.ceil(7.5 / h);
    for (let i = 0; i < steps; i++) {
      const z = ghost.p.z;
      const imp = stepWorld(ghost, h, this.cfg.stage, rng, null);
      if (imp) {
        // Lo mismo que decide onImpact, para saber hasta donde sigue viva.
        if (!touched && (!isFair(imp.p) || (imp.kind === 'carro' && this.terreno.carroDoble) || solidoDe(this.cfg.stage, imp.name))) fin = true;
        if (imp.roof || (imp.kind === 'piso' && Math.abs(imp.p.x) > this.terreno.perdida)) fin = true;
        touched = true;
      } else if (!touched && ((z > FIELD.lines.jonron && ghost.p.z <= FIELD.lines.jonron) || this.cfg.stage.landmarks.some((l) => leDio(l, ghost.p, ghost.v, h)))) fin = true;
      if (i % 16 === 0) path.push({ t: (i + 1) * h, p: { ...ghost.p }, v: { ...ghost.v }, air: ghost.mode === 'air', touched, fin });
      if (ghost.mode === 'rest') {
        path.push({ t: (i + 1) * h, p: { ...ghost.p }, v: v3(), air: false, touched: true, fin });
        break;
      }
    }
    this.path = path;
    this.pathOk = true;
  }

  /** Lo que hay que caminar de verdad hasta la chapa, rodeando lo que haya en el medio. */
  private camina(de: V3, a: V3): number {
    const E = this.cfg.stage.estorbos;
    if (!E.length) return distXZ(de, a);
    const q = rodeo(E, de.x, de.z, a.x, a.z, this.terreno.tope);
    return q.d + (cabe(E, a.x, a.z) ? 0 : this.orilla(a));
  }

  /** De la orilla de un estorbo a la chapa que quedo adentro: eso lo pone el brazo. */
  private orilla(a: V3): number {
    let m = 0;
    for (const o of this.cfg.stage.estorbos) m = Math.max(m, Math.min(a.x - o.x0, o.x1 - a.x, a.z - o.z0, o.z1 - a.z));
    return m;
  }

  /** Hasta donde llega alguien de lado. */
  private enCalle(x: number): number {
    const t = this.terreno.tope;
    return Math.max(-t, Math.min(t, x));
  }

  private planFielding(): void {
    if (!this.pathOk) this.preveCamino();
    const tope = this.terreno.tope;
    const path = this.path;
    let bestI = Infinity;
    let best = -1;
    for (const f of this.fielders) {
      for (let i = 0; i < path.length && i < bestI; i++) {
        const s = path[i];
        if (s.p.y > 2.35 || Math.abs(s.p.x) > tope + 0.6) continue;
        if (s.p.z > -1.5) continue; // nadie se mete encima del bateador
        const run = Math.max(0, s.t - f.react) * f.speed * 0.92;
        if (distXZ(f.p, s.p) <= f.reach + run && this.camina(f.p, s.p) <= f.reach + run) {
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
    if (this.cfg.mano) this.chance = this.buscaChance();
    if (this.chance) best = this.chance.fielder;
    this.chaser = best;
    for (const f of this.fielders) {
      f.state = 'reacciona';
      f.stateT = 0;
      if (this.chance && f.id === best) {
        f.target = v3(this.chance.base, 0, this.chance.z - ATRAS);
        f.catchY = this.chance.y;
      } else if (f.id === best) {
        const s = path[Math.min(bestI, path.length - 1)];
        f.target = v3(this.enCalle(s.p.x), 0, s.p.z);
        f.catchY = s.p.y;
      } else {
        // Los demas apoyan: se acercan a la jugada sin estorbar.
        const to = sub(v3(end.x, 0, end.z), f.home);
        const d = len(to) || 1;
        f.target = addScaled(f.home, to, Math.min(1, 2.2 / d));
        f.target.x = this.enCalle(f.target.x);
      }
    }
  }

  // ------------------------------------------------- agarrarla con la mano

  /** Que pasaria si los que fildean fueran solos: la misma jugada desde aqui, aparte. */
  private solos(): Outcome {
    const s = Object.create(PlaySim.prototype) as PlaySim;
    Object.assign(s, this, {
      cfg: { ...this.cfg, mano: null },
      chapa: cloneChapa(this.chapa),
      rngBounce: new Rng(this.rngBounce.state),
      rngField: new Rng(this.rngField.state),
      fielders: this.fielders.map((f) => ({ ...f, p: { ...f.p }, vel: { ...f.vel }, target: { ...f.target } })),
      events: [],
      trail: [],
    });
    s.planFielding();
    s.tick++;
    return s.runToEnd();
  }

  /**
   * De todas las veces que alguien llega a la chapa viva, la mejor para jugarla: de aire
   * antes que picando, comoda antes que incomoda y rapida antes que muerta. Lo que ya es
   * out sin ayuda no se juega.
   */
  private buscaChance(): Chance | null {
    const tope = this.terreno.tope;
    const solo = this.solos().type;
    if (solo !== 'hit' && solo !== 'jonron' && solo !== 'out_fly') return null;
    const E = this.cfg.stage.estorbos;
    /** Al lado de la chapa hay donde pararse. */
    const hay = (s: PathSample, lado: number, falta: number): boolean => cabe(E, this.enCalle(s.p.x + lado * falta), s.p.z - ATRAS);
    let mejor: { f: Fielder; s: PathSample; sobra: number } | null = null;
    let nota = -Infinity;
    for (const f of this.fielders) {
      for (const s of this.path) {
        if (s.fin) break;
        const vz = -s.v.z;
        const rapida = len(s.v);
        if (s.t < 0.34 || s.p.z > -5 || s.p.y > 2.1 || Math.abs(s.p.x) > tope || vz < 2 || Math.abs(s.v.x) > vz * 1.1) continue;
        if (s.touched && rapida < 3.4) continue;
        if (E.length && !hay(s, 1, BRAZADA * 0.7) && !hay(s, -1, BRAZADA * 0.7)) continue;
        // Corriendo a donde la alcanza estirado, y a donde la espera comodo. Cuando el
        // tiempo se frene ya tiene que estar parado: el que vino corriendo tiene que frenar,
        // el que la tenia de frente, como el que lanza, nada mas saca la mano.
        const vuelta = E.length ? rodeo(E, f.p.x, f.p.z, s.p.x, s.p.z - ATRAS, tope).d - Math.hypot(f.p.x - s.p.x, f.p.z - (s.p.z - ATRAS)) : 0;
        const sobra = (brazo: number): number => {
          const dx = Math.max(0, Math.abs(f.p.x - s.p.x) - brazo);
          const corre = Math.hypot(dx, f.p.z - (s.p.z - ATRAS)) + Math.max(0, vuelta);
          return s.t - f.react - 0.16 - corre / (f.speed * 0.92) - 0.36 * Math.min(1, 0.2 + corre / 1.4);
        };
        if (sobra(BRAZADA * 0.86) < 0) continue;
        const comodo = sobra(0.45);
        const q = s.touched
          ? 0.7 * Math.min(0.2, comodo) - 0.13 * Math.max(0, 8 - rapida) - 0.03 * Math.max(0, rapida - 14) - 0.6 * Math.max(0, 0.75 - s.t)
          : 1.3 - 0.55 * Math.abs(s.p.y - 1.25) + 0.9 * Math.min(0.45, comodo) - 0.025 * Math.max(0, rapida - 11) - 0.6 * Math.max(0, 0.75 - s.t);
        if (q > nota) {
          nota = q;
          mejor = { f, s, sobra: comodo };
        }
      }
    }
    if (!mejor) return null;
    const { f, s, sobra } = mejor;
    const rng = new Rng(mixSeed(this.cfg.call.seed, 53));
    const { baila } = this.cfg.mano!;
    // Queda del lado por donde viene corriendo. Mientras mas apurado, mas lejos.
    let lado = Math.abs(f.p.x - s.p.x) > 0.25 ? Math.sign(f.p.x - s.p.x) : rng.chance(0.5) ? 1 : -1;
    const falta = clamp(sobra > 0 ? rng.range(0.55, 0.8) : BRAZADA * 0.86, 0.5, BRAZADA * 0.86);
    if (Math.abs(s.p.x + lado * falta) > tope - 0.05) lado = -lado;
    if (!hay(s, lado, falta) && hay(s, -lado, falta)) lado = -lado;
    const base = this.enCalle(s.p.x + lado * falta);
    const tick = this.tick + Math.round(s.t / DT);
    const ang = rng.range(0, Math.PI * 2);
    const err = baila * rng.range(0.7, 1.2);
    const alto = s.p.y > 0.5;
    this.mano.x = this.quiere.x = base;
    this.mano.y = this.quiere.y = alto ? 1.15 : 0.62;
    return {
      fielder: f.id,
      x: s.p.x,
      y: s.p.y,
      z: s.p.z,
      v: { ...s.v },
      tick,
      desde: tick - Math.round(Math.min(VENTANA, s.t - f.react - 0.1) / DT),
      aire: !s.touched,
      base,
      ex: Math.cos(ang) * err,
      // La que viene por el piso casi no se mueve de alto.
      ey: Math.sin(ang) * err * (alto ? 0.75 : 0.25),
      robo: solo === 'jonron',
      lejos: -1,
    };
  }

  /** Se esta jugando una con la mano. */
  get atajando(): boolean {
    const k = this.chance;
    return !!k && k.lejos < 0 && !this.outcome && this.phase === 'en_juego' && this.tick >= k.desde;
  }

  /** De 1 a 0: lo que le queda a la chapa para llegar a la mano. */
  get porLlegar(): number {
    const k = this.chance;
    return k ? clamp01((k.tick - this.tick) / Math.max(1, k.tick - k.desde)) : 0;
  }

  /**
   * Donde hay que poner la mano. El aro no engana: dejarla ahi es agarrarla. Donde se mueve,
   * llega resbalando y se queda quieto con la mitad del tiempo por delante.
   */
  pista(out: { x: number; y: number } = { x: 0, y: 0 }): { x: number; y: number } {
    const k = this.chance!;
    const s = smoothstep(ARO_QUIETO, 1, this.porLlegar);
    out.x = this.enCalle(k.x + k.ex * s);
    out.y = Math.max(0.05, k.y + k.ey * s);
    return out;
  }

  /** Que tan lejos esta la mano del aro, en radios: hasta 1, y sin moverla, esa chapa es suya. */
  get lejosMano(): number {
    const k = this.chance;
    if (!k) return Infinity;
    const s = smoothstep(ARO_QUIETO, 1, this.porLlegar);
    return Math.hypot(this.mano.x - (k.x + k.ex * s), this.mano.y - (k.y + k.ey * s)) / this.cfg.mano!.radio;
  }

  /** Por donde va a pasar la chapa mientras se ataja: ya se sabe desde el golpe. */
  caminoMano(): V3[] {
    const k = this.chance!;
    const de = (k.desde - this.contactTick) * DT - 0.02;
    const a = (k.tick - this.contactTick) * DT;
    return this.path.filter((s) => s.t >= de && s.t <= a).map((s) => s.p);
  }

  /** El dedo quiere la mano aqui, desde ya. Devuelve lo que hay que contarle al otro lado. */
  lleva(x: number, y: number): PasoMano | null {
    if (!this.atajando) return null;
    const m = { tick: this.tick, x: Math.round(x * 1000) / 1000, y: Math.round(y * 1000) / 1000 };
    const u = this.pasosMano[this.pasosMano.length - 1];
    if (u && u.x === m.x && u.y === m.y) return null;
    if (u && u.tick === m.tick) this.pasosMano[this.pasosMano.length - 1] = m;
    else this.pasosMano.push(m);
    this.iMano = Math.min(this.iMano, this.pasosMano.length - 1);
    return m;
  }

  /** Lo que ya dijo el dedo: para la repeticion y para el que esta del otro lado de la red. */
  sigueMano(l: readonly PasoMano[]): void {
    for (const m of l) this.pasosMano.push({ ...m });
  }

  /** Hasta donde se puede llevar la mano ahora mismo. */
  tope(m: { x: number; y: number }): { x: number; y: number } {
    const k = this.chance;
    const bx = k ? this.fielders[k.fielder].p.x : 0;
    const t = this.terreno.tope;
    m.x = clamp(m.x, Math.max(-t, bx - BRAZADA - 0.5), Math.min(t, bx + BRAZADA + 0.5));
    m.y = clamp(m.y, 0.03, 2.25);
    return m;
  }

  private stepMano(f: Fielder): void {
    const L = this.pasosMano;
    while (this.iMano < L.length && L[this.iMano].tick <= this.tick) {
      this.quiere.x = L[this.iMano].x;
      this.quiere.y = L[this.iMano].y;
      this.iMano++;
    }
    const m = this.mano;
    const q = this.tope({ ...this.quiere });
    // La mano va a velocidad de mano: llegar tarde tambien es fallar.
    const dx = q.x - m.x;
    const dy = q.y - m.y;
    const d = Math.hypot(dx, dy);
    const k = d > MANO_V * DT ? (MANO_V * DT) / d : 1;
    m.x += dx * k;
    m.y += dy * k;
    m.x = clamp(m.x, f.p.x - BRAZADA, f.p.x + BRAZADA);
    // El cuerpo se arrima cuando el brazo ya va estirado.
    const lejos = m.x - f.p.x;
    f.target.x = this.enCalle(Math.abs(lejos) > 0.5 ? m.x - Math.sign(lejos) * 0.42 : f.p.x + f.vel.x * 0.1);
    f.catchY = m.y;
  }

  /** La chapa llego al plano de la mano: o estaba ahi, o no. */
  private cruza(): void {
    const k = this.chance!;
    const f = this.fielders[k.fielder];
    const c = this.chapa;
    const R = this.cfg.mano!.radio;
    const d = Math.hypot(this.mano.x - c.p.x, this.mano.y - c.p.y);
    k.lejos = d;
    if (d <= R) {
      const aire = !this.touched;
      c.p.x = this.mano.x;
      c.p.y = this.mano.y;
      c.mode = 'held';
      c.v = v3();
      f.state = 'la_tiene';
      f.vel = v3();
      f.catchY = this.mano.y;
      this.events.push({ tick: this.tick, type: 'atrapada', p: { ...c.p }, fielder: f.id });
      this.finish(aire ? 'out_fly' : 'out_rolin', 0, { contact: this.contact!, where: { ...c.p }, fielder: f.id, viva: true, robo: k.robo }, 0.5);
      return;
    }
    if (d <= R * 1.55) {
      this.seCae(f);
      return;
    }
    this.events.push({ tick: this.tick, type: 'se_fue', p: { ...c.p }, fielder: f.id });
    f.state = 'falla';
    f.stateT = 0;
    this.releva(f);
  }

  /** Se le fue: la persigue el que primero llegue. */
  private releva(fallo: Fielder): void {
    const i0 = Math.round(((this.tick - this.contactTick) * DT) / (4 * DT));
    let bt = Infinity;
    for (const f of this.fielders) {
      const espera = f === fallo ? 0.8 : f.state === 'reacciona' ? f.react - f.stateT : 0;
      for (let i = i0; i < this.path.length; i++) {
        const s = this.path[i];
        const t = (i - i0) * 4 * DT;
        if (t >= bt) break;
        if (i < this.path.length - 1 && (s.p.y > ALCANCE_Y || Math.abs(s.p.x) > this.terreno.tope + 0.6 || len(s.v) > 8)) continue;
        const falta = this.camina(f.p, s.p);
        if (falta - f.reach * 0.7 <= Math.max(0, t - espera) * f.speed * 0.9 || i === this.path.length - 1) {
          bt = i === this.path.length - 1 ? espera + falta / f.speed + t : t;
          this.chaser = f.id;
          f.target = v3(this.enCalle(s.p.x), 0, s.p.z);
          break;
        }
      }
    }
    for (const f of this.fielders) if (f !== fallo && f.state !== 'reacciona') f.state = f.id === this.chaser ? 'corre' : 'apoya';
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
      const k = this.chance;
      if (k && k.lejos < 0 && !this.outcome && prevZ > k.z && c.p.z <= k.z + 1e-7) this.cruza();
      if (c.mode === 'held') break;
      if (wasAir && !this.touched && !this.premiado) this.buscaPremio();
      if (this.outcome) continue;
      // Jonron de aire: cruza la raya sin haber tocado nada, por la calle o por
      // encima de los techos.
      if (wasAir && !this.touched && prevZ > FIELD.lines.jonron && c.p.z <= FIELD.lines.jonron && isFair(c.p)) {
        this.finish('jonron', 4, { contact: this.contact!, where: { ...c.p } }, 2.6);
      }
    }
    this.stepFielders();
    if (!this.outcome) {
      const since = (this.tick - this.contactTick) * DT;
      if (c.mode === 'rest' || since > MAX_INPLAY) this.resolveAtRest();
    }
  }

  /** Lo que guinda, se mueve o esta abierto y vale mas. Puede mejorar un jonron ya cantado. */
  private buscaPremio(): void {
    const c = this.chapa;
    for (const lm of this.cfg.stage.landmarks) {
      if (!leDio(lm, c.p, c.v, DT)) continue;
      const o = this.outcome;
      if (o && !(o.type === 'jonron' && lm.premio === 'napa')) return;
      this.premiado = true;
      // A una boca se entra por un sitio, lo demas suena entero.
      const p = lm.boca ? c.p : lm.p;
      this.events.push({ tick: this.tick, type: 'premio', name: lm.name, p: { ...p } });
      // Lo que se golpea frena la chapa. A una boca entra derecho: la frena lo que haya adentro.
      if (!lm.boca) c.v = mul(c.v, 0.35);
      if (o) {
        o.premio = lm.name;
        o.napa = true;
      } else if (lm.premio === 'napa') this.finish('jonron', 4, { contact: this.contact!, where: { ...p }, premio: lm.name, napa: true }, 2.6);
      else this.finish('hit', 2, { contact: this.contact!, where: { ...p }, premio: lm.name }, 2.6);
      return;
    }
  }

  private onImpact(imp: Impact): void {
    this.events.push({ tick: this.tick, type: 'impacto', p: imp.p, impact: imp, speed: imp.speed });
    if (imp.kind === 'carro' && imp.speed > 3) this.events.push({ tick: this.tick, type: 'alarma', p: imp.p });
    const first = !this.touched;
    this.touched = true;
    if (this.outcome) return;
    const fair = isFair(imp.p);
    if (first) {
      this.firstTouchFair = fair;
      this.firstTouchGround = imp.kind === 'piso' || imp.kind === 'acera';
      if (!fair) {
        this.finish('foul', 0, { contact: this.contact!, where: imp.p }, 1.8);
        return;
      }
    }
    if (imp.roof || (imp.kind === 'piso' && Math.abs(imp.p.x) > this.terreno.perdida)) {
      // Se embarco (en un techo o detras de las casas), de una o despues de pegar en
      // una pared: despues de la raya de jonron la boto, antes es out.
      if (imp.p.z <= FIELD.lines.jonron) this.finish('jonron', 4, { contact: this.contact!, where: imp.p }, 2.4);
      else this.finish('out_techo', 0, { contact: this.contact!, where: imp.p }, 2.0);
      return;
    }
    const lm = first ? solidoDe(this.cfg.stage, imp.name) : undefined;
    if (lm) {
      this.premiado = true;
      this.events.push({ tick: this.tick, type: 'premio', name: lm.name, p: { ...imp.p } });
      this.finish(lm.premio === 'napa' ? 'jonron' : 'hit', lm.premio === 'napa' ? 4 : 2, { contact: this.contact!, where: imp.p, premio: lm.name, napa: lm.premio === 'napa' || undefined }, 2.6);
      return;
    }
    if (first && imp.kind === 'carro' && this.terreno.carroDoble) {
      this.finish('hit', 2, { contact: this.contact!, where: imp.p, carro: true }, 2.4);
      return;
    }
    if (first && (imp.kind === 'pared' || imp.kind === 'poste' || imp.kind === 'cosa' || imp.kind === 'carro')) this.wallTouched = true;
  }

  /**
   * Donde y dentro de cuanto le llega la chapa al que la persigue, si todo sigue como
   * va, y donde va a estar parado el (x, z). No toca la jugada: sirve para que el
   * cuerpo salga a buscarla con tiempo.
   */
  encuentro(id: number, hasta = 1): Encuentro | null {
    const f = this.fielders[id];
    const c = this.chapa;
    if (!f || id !== this.chaser || this.phase !== 'en_juego' || c.mode === 'held' || f.state === 'la_tiene') return null;
    const k = this.chance;
    if (k && k.lejos < 0 && id === k.fielder) {
      // Esta la lleva quien juega: el brazo va a donde el dedo diga.
      const t = Math.max(0, (k.tick - this.tick) * DT);
      return this.atajando ? { p: v3(this.mano.x, this.mano.y, k.z), v: { ...k.v }, t, x: f.p.x, z: f.p.z, vx: f.vel.x, vz: f.vel.z } : null;
    }
    const E = this.cfg.stage.estorbos;
    const paso = 4 * DT;
    const i0 = ((this.tick - this.contactTick) * DT) / paso;
    // La que ya pico y todavia viene dura no se deja agarrar en el aire.
    let dura = false;
    const at = (t: number, out: V3): boolean => {
      if (this.pathOk) {
        const s = this.path[Math.min(this.path.length - 1, Math.round(i0 + t / paso))];
        out.x = s.p.x;
        out.y = s.p.y;
        out.z = s.p.z;
        dura = s.touched && len(s.v) >= 9;
        return s.air;
      }
      dura = this.touched && len(c.v) >= 9 && t < 0.1;
      // Ya se le cayo a alguien: de memoria, como caeria una moneda.
      out.x = c.p.x + c.v.x * Math.min(t, 0.5);
      out.z = c.p.z + c.v.z * Math.min(t, 0.5);
      const y = c.p.y + c.v.y * t - 4.905 * t * t;
      out.y = Math.max(0.01, y);
      return y > 0.02;
    };
    const q = v3();
    const antes = v3();
    let x = f.p.x;
    let z = f.p.z;
    let vx = f.vel.x;
    let vz = f.vel.z;
    let espera = f.state === 'reacciona' ? f.react - f.stateT : f.state === 'falla' ? 0.45 - f.stateT : 0;
    let tx = f.target.x;
    let tz = f.target.z;
    at(0, q);
    for (let t = 0; t <= hasta; t += paso) {
      antes.x = q.x;
      antes.y = q.y;
      antes.z = q.z;
      const aire = at(t, q);
      const d = Math.hypot(x - q.x, z - q.z);
      if (this.tick + t / DT >= this.fumbleUntil && espera <= 0 && (aire ? !dura && d < f.reach && q.y < 2.4 && q.y > 0.05 && q.z < -1.2 : d < f.reach * 0.75 && q.y < ALCANCE_Y)) {
        const v = t > 0 ? mul(sub(q, antes), 1 / paso) : { ...c.v };
        return { p: { ...q }, v, t, x, z, vx, vz };
      }
      if (espera > 0) {
        espera -= paso;
        continue;
      }
      if (!aire || d < 2.5) {
        tx = this.enCalle(q.x);
        tz = q.z;
      }
      const r = rodeo(E, x, z, tx, tz, this.terreno.tope);
      const ex = r.x - x;
      const ez = r.z - z;
      const k = r.d > 0.05 ? Math.min(f.speed, r.d / 0.12) / Math.max(1e-6, Math.hypot(ex, ez)) : 0;
      const ax = ex * k - vx;
      const az = ez * k - vz;
      const al = Math.hypot(ax, az);
      const m = al > 11 * paso ? (11 * paso) / al : 1;
      vx += ax * m;
      vz += az * m;
      x = this.enCalle(x + vx * paso);
      z += vz * paso;
      if (E.length) {
        const p = { x, z };
        const v = { x: vx, z: vz };
        saca(E, p, v);
        x = p.x;
        z = p.z;
        vx = v.x;
        vz = v.z;
      }
    }
    return null;
  }

  private stepFielders(): void {
    const c = this.chapa;
    const E = this.cfg.stage.estorbos;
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
      const aMano = !!this.chance && this.chance.lejos < 0 && f.id === this.chance.fielder && !this.outcome;
      if (aMano && this.tick >= this.chance!.desde) {
        f.state = 'ataja';
        this.stepMano(f);
      }
      // El que persigue corrige hacia la chapa cuando ya esta cerca o en el piso.
      if (f.id === this.chaser && !aMano && (c.mode !== 'air' || distXZ(f.p, c.p) < 2.5)) {
        f.target = v3(this.enCalle(c.p.x), 0, c.p.z);
      }
      const va = rodeo(E, f.p.x, f.p.z, f.target.x, f.target.z, this.terreno.tope);
      const to = v3(va.x - f.p.x, 0, va.z - f.p.z);
      const d = va.d;
      const maxV = f.state === 'apoya' ? f.speed * APOYA : f.speed;
      // El que la va a agarrar con calma frena a tiempo; el que persigue sigue de largo.
      const llega = aMano ? Math.min(d / 0.1, Math.sqrt(16 * d)) : d / 0.12;
      const want = d > 0.05 || (aMano && d > 0.004) ? mul(to, Math.min(maxV, llega) / Math.max(1e-6, len(to))) : v3();
      // Aceleracion limitada: no arranca ni frena de golpe.
      const dv = sub(want, f.vel);
      const dvl = len(dv);
      const maxDv = 11 * dt;
      f.vel = dvl > maxDv ? addScaled(f.vel, dv, maxDv / dvl) : want;
      f.p = addScaled(f.p, f.vel, dt);
      f.p.x = this.enCalle(f.p.x);
      if (E.length) saca(E, f.p, f.vel);
      const sp = len(f.vel);
      if (sp > 0.4) f.facing = Math.atan2(f.vel.x, f.vel.z);

      if (f.id !== this.chaser || aMano || this.tick < this.fumbleUntil) continue;
      if (c.mode === 'held') continue;
      const dxz = distXZ(f.p, c.p);
      if (c.mode === 'air') {
        if (dxz < f.reach && c.p.y < 2.4 && c.p.y > 0.05 && c.p.z < -1.2) this.tryCatch(f, sp);
      } else if (dxz < f.reach * 0.75 && c.p.y < ALCANCE_Y) {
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
    } else this.seCae(f);
  }

  /** Se le cayo: rebota en la mano y sigue viva. */
  private seCae(f: Fielder): void {
    const c = this.chapa;
    const sp = len(c.v);
    this.events.push({ tick: this.tick, type: 'se_cayo', p: { ...c.p }, fielder: f.id });
    const away = norm(v3(c.v.x, 0, c.v.z));
    c.v = v3(away.x * sp * 0.18 + this.rngField.gauss() * 0.8, 1.2 + this.rngField.next(), away.z * sp * 0.18 + this.rngField.gauss() * 0.8);
    c.mode = 'air';
    c.w *= 0.2;
    this.touched = true;
    this.pathOk = false;
    if (this.firstTouchFair === null) this.firstTouchFair = isFair(c.p);
    this.firstTouchGround = false;
    this.wallTouched = true; // ya no puede ser rolin de out
    f.state = 'falla';
    f.stateT = 0;
    this.fumbleUntil = this.tick + Math.round(0.55 / DT);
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
