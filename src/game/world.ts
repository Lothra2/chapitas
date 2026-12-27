// El mundo: escenario, cosas, personajes, camara y efectos, y como se colocan
// para cada jugada. No decide nada del partido; solo muestra lo que le dicen.

import * as THREE from 'three/webgpu';
import type { Gfx } from '../gfx/renderer';
import { loadStage, StageInfo } from '../gfx/stage';
import { buildGavera, buildChapa, buildPalo, buildChalk, buildReticles, GaveraView, ChapaView, PaloView, Reticles } from '../gfx/props';
import { Actor, AnimDb, CharAsset, loadAnims, loadCharacter, makeDummyAsset, PlayOpts } from '../gfx/actor';
import { ProbeLight } from '../gfx/lighting';
import { CameraDirector } from '../gfx/camera';
import { Fx } from '../gfx/fx';
import { Rod } from '../gfx/rod';
import { Detalle } from '../gfx/detail';
import { DT, FIELD, PALO_LEN, PALO_R, makeBox } from '../sim/field';
import { batPose, swingOver, swingTau } from '../sim/swing';
import { estiloDe } from '../sim/bateo';
import { Envio, estiloPDe, planear } from '../sim/pitcheo';
import type { PitchDef } from '../sim/pitches';
import type { SwingPlan } from '../sim/swing';
import type { PlaySim, Fielder } from '../sim/play';

export type Control = 'human' | 'human2' | 'cpu' | 'remote';

export interface PlayerDef {
  name: string;
  char: string;
  /** Voz que le toca, del manifiesto de sonido. */
  voice: string;
}

export interface TeamDef {
  name: string;
  short: string;
  css: string;
  top: number;
  bottom: number;
  control: Control;
  roster: PlayerDef[];
}

// 'yo' es el personaje con la cara del dueno: solo existe en la version privada.
const CHAR_NAMES = ['yo', 'chamo', 'goleo', 'gian'];

/** Cadenas de respaldo: si falta un clip se usa el siguiente que exista. */
const FALLBACK: Record<string, string[]> = {
  pitch_idle: ['idle_stand'],
  bat_idle: ['idle_stand'],
  bat_swing_b: ['bat_swing_a'],
  bat_swing_a: ['bat_swing_b'],
  pitch_b: ['pitch_a'],
  pitch_a: ['pitch_b'],
  fielder_ready: ['idle_stand', 'pitch_idle'],
  idle_stand: ['pitch_idle', 'fielder_ready'],
  run: ['walk'],
  catch_high: ['catch_low', 'cheer'],
  catch_low: ['catch_high'],
  react_ponche: ['cheer', 'clap'],
  react_strike: ['clap', 'cheer'],
  react_hit: ['lament'],
  react_jonron_contra: ['lament'],
  taunt: ['cheer', 'clap'],
  react_strike_bat: ['lament'],
  react_ponche_bat: ['lament'],
  react_hit_bat: ['cheer'],
  react_jonron: ['cheer'],
  bat_taunt: ['cheer'],
  cheer: ['clap'],
  clap: ['cheer'],
  lament: [],
  shout: ['cheer', 'clap'],
  laugh: ['cheer', 'clap'],
  drink: ['idle_stand'],
  sit_idle: ['idle_stand'],
  sit_cheer: ['cheer'],
  bat_take: [],
};

export class World {
  readonly cam: CameraDirector;
  readonly fx: Fx;
  gavera!: GaveraView;
  chapa!: ChapaView;
  palo!: PaloView;
  reticles!: Reticles;
  vida!: Detalle;
  /** Pasa una pareja de guacamayas: el juego le pone el grito. */
  alPasarGuacamayas: (() => void) | null = null;
  private assets = new Map<string, CharAsset>();
  private actors = new Map<string, Actor>();
  pitcher: Actor | null = null;
  batter: Actor | null = null;
  fielders: Actor[] = [];
  bench: Actor[] = [];
  private propProbe = new ProbeLight();
  private chapaProbe = new ProbeLight();
  private paloProbe = new ProbeLight();
  /** La chapa descansando dentro de la gavera despues de un strike. */
  private rattle = 0;
  private rattleFrom = new THREE.Vector3();
  private tmp = new THREE.Vector3();
  private heldBy: Actor | null = null;
  /** Acaba de llegar al plato: todavia no se ha puesto el palo al hombro. */
  private nuevo = true;
  spinVis = 0;
  /** Quien manda en el palo: la postura de bateo, una sola mano o la gravedad. */
  private stickMode: 'cuerpo' | 'mano' | 'suelto' = 'cuerpo';
  private rod = new Rod(PALO_LEN, PALO_R);
  private plan: SwingPlan | null = null;
  private swingT = 0;
  /** Reloj de la simulacion en este cuadro, o null si esta detenida. */
  private simT: number | null = null;
  /** Salto entre la mano y el punto de salida, que se absorbe en los primeros metros. */
  private relOff = new THREE.Vector3();
  private relAge = 1;
  private capPos = new THREE.Vector3();
  private capN = new THREE.Vector3(0, 1, 0);
  private knob = new THREE.Vector3();
  private dir = new THREE.Vector3(0, 1, 0);
  /** Golpes del palo contra el piso, para el sonido. */
  onStick: ((what: 'piso' | 'toque', strength: number) => void) | null = null;

  private constructor(
    readonly gfx: Gfx,
    readonly stage: StageInfo,
    readonly db: AnimDb,
  ) {
    this.cam = new CameraDirector(gfx);
    this.fx = new Fx(gfx.tier.particles, gfx.air!, gfx.sun!);
    this.rod.onHit = (v, at) => {
      this.onStick?.('piso', Math.min(1, v / 5));
      if (v > 1.5) this.fx.dust(at, Math.min(0.5, v / 9));
    };
  }

  static async create(gfx: Gfx, base: string, onProgress: (p: number, text: string) => void): Promise<World> {
    onProgress(0.05, 'Barriendo la calle');
    const stage = await loadStage(gfx, 'lasminas', base, (f) => onProgress(0.05 + f * 0.45, 'Barriendo la calle'));
    onProgress(0.52, 'Buscando a los panas');
    const db = await loadAnims(base);
    const w = new World(gfx, stage, db);
    for (const n of CHAR_NAMES) {
      const a = (await loadCharacter(base, n, db)) ?? (n === 'chamo' ? await loadCharacter(base, 'rick', db) : null);
      if (a) w.assets.set(n, a);
      onProgress(0.52 + (0.26 * (w.assets.size + 1)) / CHAR_NAMES.length, 'Buscando a los panas');
    }
    if (w.assets.size === 0) w.assets.set('dummy', makeDummyAsset());
    onProgress(0.8, 'Apilando las gaveras');
    w.propProbe.update(stage.probes, 0, 0.6, 0.5, 1);
    w.gavera = await buildGavera(base, stage, w.propProbe);
    w.chapa = await buildChapa(base, stage, w.chapaProbe);
    w.palo = await buildPalo(base, stage, w.paloProbe);
    w.reticles = buildReticles();
    const chalk = buildChalk(stage, w.propProbe);
    gfx.scene.add(w.gavera.group, w.chapa.group, w.palo.group, chalk, w.reticles.group, w.fx.group);
    w.reticles.group.visible = false;
    w.chapa.visible = false;
    w.vida = new Detalle(stage, gfx.tier, w.propProbe, () => w.alPasarGuacamayas?.());
    gfx.scene.add(w.vida.group);
    // La base de la torre tambien para la chapa en la simulacion.
    const gz = FIELD.gavera.c.z + 0.14;
    stage.geom.boxes.push(makeBox([0, FIELD.gaveraBaseH / 2, gz], [0.5, FIELD.gaveraBaseH, 0.34], 0, 'prop', 'gavera_base'));
    onProgress(0.95, 'Pintando las rayas');
    return w;
  }

  get hasRealChars(): boolean {
    return !this.assets.has('dummy');
  }

  private assetFor(char: string, i: number): CharAsset {
    const a = this.assets.get(char) ?? (char === 'yo' ? this.assets.get('chamo') : undefined);
    if (a) return a;
    const all = [...this.assets.values()];
    return all[i % all.length];
  }

  private actorFor(team: 0 | 1, idx: number, def: TeamDef): Actor {
    const key = `${team}:${idx}`;
    let a = this.actors.get(key);
    if (!a) {
      const p = def.roster[idx];
      a = new Actor(this.assetFor(p.char, team * 2 + idx), this.db, this.stage.light);
      // Variar un poco el tono de la franela dentro del equipo para que no sean clones.
      const c = new THREE.Color(def.top);
      const hsl = { h: 0, s: 0, l: 0 };
      c.getHSL(hsl);
      c.setHSL(hsl.h + (idx - 1.5) * 0.012, hsl.s, Math.min(0.9, hsl.l * (0.9 + idx * 0.06)));
      a.setOutfit({ top: c.getHex(), bottom: def.bottom });
      a.root.userData.player = p;
      a.rig.estilo(estiloDe(p.char));
      this.actors.set(key, a);
      this.gfx.scene.add(a.root);
    }
    a.root.visible = true;
    return a;
  }

  /** Reparte a todo el mundo para un turno al bate. */
  setSides(teams: [TeamDef, TeamDef], batTeam: 0 | 1, batterIdx: number, pitcherIdx: number): void {
    const fieldTeam = (1 - batTeam) as 0 | 1;
    for (const a of this.actors.values()) {
      a.root.visible = false;
      a.stand();
      a.rig.onTap = null;
    }
    this.rod.active = false;
    this.stickMode = 'cuerpo';
    this.plan = null;
    const fdef = teams[fieldTeam];
    const bdef = teams[batTeam];
    this.pitcher = this.actorFor(fieldTeam, pitcherIdx % fdef.roster.length, fdef);
    this.pitcher.place(0, 0, FIELD.rubberZ, 0);
    this.pitcher.root.updateMatrixWorld(true);
    this.pitcher.pitch.snap();
    this.fielders = [];
    const others = fdef.roster.map((_, i) => i).filter((i) => i !== pitcherIdx % fdef.roster.length);
    const homes = [
      [-1.5, -15.5],
      [1.55, -22.5],
      [-0.4, -30.5],
    ];
    for (let k = 0; k < 3; k++) {
      const a = this.actorFor(fieldTeam, others[k % others.length], fdef);
      if (this.fielders.includes(a)) {
        a.root.visible = true;
        continue;
      }
      a.place(homes[k][0], 0, homes[k][1], 0);
      this.play(a, 'fielder_ready', { fade: 0.3, at: k * 0.7 });
      a.releaseBat();
      this.fielders.push(a);
    }
    this.batter = this.actorFor(batTeam, batterIdx % bdef.roster.length, bdef);
    const br = FIELD.batterRoot;
    this.batter.place(br.x, br.y, br.z, Math.PI / 2);
    this.batter.root.updateMatrixWorld(true);
    this.batter.rig.snap('descanso', 'piso');
    this.nuevo = true;
    this.batter.rig.onTap = () => this.onStick?.('toque', 0.5);
    // Los demas del equipo que batea esperan en la acera.
    this.bench = [];
    const maxBench = this.gfx.tier.crowd;
    const spots = this.stage.spots;
    let s = batTeam === 0 ? 0 : Math.floor(spots.length / 2);
    for (let i = 0; i < bdef.roster.length && this.bench.length < maxBench; i++) {
      if (i === batterIdx % bdef.roster.length) continue;
      const spot = spots[s % Math.max(1, spots.length)];
      s++;
      if (!spot) break;
      const a = this.actorFor(batTeam, i, bdef);
      a.place(spot.p.x, spot.p.y, spot.p.z, spot.facing);
      a.releaseBat();
      this.play(a, 'idle_stand', { fade: 0.3, at: i * 1.1 });
      this.bench.push(a);
    }
    this.pitcherIdle();
    this.batterIdle();
  }

  /** Reproduce un clip con su cadena de respaldo. */
  play(a: Actor | null, name: string, o: PlayOpts = {}): string | null {
    if (!a) return null;
    return a.play(name, { ...o, or: [...(o.or ?? []), ...(FALLBACK[name] ?? [])] });
  }

  /** Escoge como va a tirar el que esta en la raya. */
  envio(def: PitchDef, seed: number, dedo = false): Envio {
    const who = this.pitcher?.root.userData.player as PlayerDef | undefined;
    return planear(estiloPDe(who?.char ?? 'chamo'), def, seed, dedo);
  }

  /** El pitcher se devuelve a la raya y espera. Devuelve cuanto tarda en llegar. */
  pitcherIdle(): number {
    const p = this.pitcher;
    if (!p) return 0;
    p.face.set('concentrado');
    this.hold(p);
    this.play(p, 'idle_stand', { fade: 0.35 });
    const home = this.tmp.set(0, 0, FIELD.rubberZ);
    if (p.root.position.distanceTo(home) > 3.4) {
      p.place(0, 0, FIELD.rubberZ, 0);
      p.pitch.snap();
      return 0;
    }
    p.stay();
    return p.pitch.volver(home);
  }

  /** Como le cayo lo que paso: se le ve en el cuerpo al terminar de caer. */
  pitcherReact(como: 'mira' | 'rodillas' | 'celebra' | 'lamenta', dur = 0.5): void {
    this.pitcher?.pitch.remate(como, dur);
  }

  /** Todos como estaban al empezar la jugada, para volver a pasarla. */
  rebobina(envio: Envio, sim: PlaySim): void {
    this.clearRattle();
    const p = this.pitcher;
    if (p) {
      this.fstate.delete(p);
      p.place(0, 0, FIELD.rubberZ, 0);
      p.pitch.snap();
      p.pitch.tirar(envio);
      p.face.set('concentrado');
      this.hold(p);
    }
    sim.fielders.forEach((f, i) => {
      const a = f.isPitcher ? null : this.fielders[i - 1];
      if (!a) return;
      this.fstate.delete(a);
      a.place(f.home.x, f.home.y, f.home.z, 0);
      this.play(a, 'fielder_ready', { fade: 0, at: i * 0.7 });
    });
    const b = this.batter;
    if (b) {
      const br = FIELD.batterRoot;
      b.place(br.x, br.y, br.z, Math.PI / 2);
      this.plan = null;
      this.rod.active = false;
      this.stickMode = 'cuerpo';
      this.nuevo = false;
      this.play(b, 'idle_stand', { fade: 0 });
      b.rig.on();
      b.rig.snap('guardia');
      b.face.set('concentrado');
    }
  }

  /** Avanza solo los cuerpos, sin camara ni particulas: para llegar al instante que se quiere. */
  calienta(dt: number): void {
    if (this.batter) this.driveBatter(this.batter, dt);
    if (this.pitcher) this.drivePitcher(this.pitcher, dt);
    for (const a of [this.batter, this.pitcher, ...this.fielders]) {
      if (!a) continue;
      a.timeScale = 1;
      a.update(dt, this.stage.probes);
    }
    this.attach(dt, dt);
  }

  private drivePitcher(p: Actor, sdt: number): void {
    const P = p.pitch;
    P.step(sdt);
    if (P.goal === 0) return;
    if (this.heldBy === p) {
      const aire = P.vuelo > 0.012;
      p.setHand('R', aire ? 'soft' : 'pinch', aire ? 30 : 24);
    } else p.setHand('R', P.puno ? 'grip' : 'soft', P.puno ? 14 : 22);
    if (P.state === 'espera') p.lookAt(P.distraido || P.vuelo > 0 ? this.capPos : this.tmp.set(0, 0.9, 0.8), P.distraido ? 0.8 : 0.9);
  }

  /** Entre pitcheos: palo abajo, mirando al pitcher. */
  batterIdle(): void {
    const b = this.batter;
    if (!b) return;
    this.plan = null;
    this.watchPitcher();
    b.face.set('neutro');
    if (this.stickMode !== 'cuerpo') {
      // Lo recoge o lo vuelve a tomar con las dos manos.
      if (this.stickMode === 'suelto') b.rig.snap('descanso');
      else b.rig.take(this.palo.knob, this.palo.dir);
      this.stickMode = 'cuerpo';
      this.rod.active = false;
    }
    b.rig.on();
    b.rig.rest(0.8, this.nuevo ? 'piso' : 'hombro');
    this.play(b, 'idle_stand', { fade: 0.35 });
  }

  /** El pitcher arranca: a armarse. */
  batterReady(): void {
    const b = this.batter;
    if (!b || this.stickMode !== 'cuerpo') return;
    this.nuevo = false;
    b.rig.on();
    b.rig.ready(0.6);
    b.face.set('concentrado');
  }

  private watchPitcher(): void {
    const b = this.batter;
    if (!b) return;
    if (this.pitcher) this.pitcher.headPoint(this.tmp);
    else this.tmp.set(-0.2, 1.5, FIELD.rubberZ);
    b.lookAt(this.tmp, 0.95);
  }

  /** El swing de la simulacion pasa a los musculos. */
  batterSwing(plan: SwingPlan, t: number): void {
    const b = this.batter;
    this.plan = plan;
    this.swingT = t;
    if (!b) return;
    b.rig.on();
    b.rig.swing(batPose(plan, t), swingTau(plan, t));
    b.face.set('esfuerzo', plan.T + 0.25, 'concentrado');
  }

  /**
   * Reaccion de cuerpo entero del bateador. `stick` dice que pasa con el palo:
   * se lo queda en la mano, se le cae o lo lanza al aire. Devuelve false si no
   * hay animacion para eso; entonces reacciona con la cara y la postura.
   */
  batterReact(clip: string, stick: 'mano' | 'cae' | 'lanza' = 'mano'): boolean {
    const b = this.batter;
    if (!b) return false;
    const chain = [clip, ...(FALLBACK[clip] ?? [])];
    if (!chain.some((n) => b.has(n))) {
      b.rig.rest(0.9);
      return false;
    }
    this.play(b, clip, { fade: 0.25 });
    this.plan = null;
    b.rig.off();
    if (stick === 'mano') {
      this.stickMode = 'mano';
      b.releaseBat('L');
      return true;
    }
    this.stickMode = 'suelto';
    b.releaseBat();
    const v = this.tmp;
    if (stick === 'lanza') {
      // La perreada: sale girando hacia arriba y hacia el lado de afuera.
      v.set(-0.9, 3.4, -0.6);
      const w = new THREE.Vector3(0, 1, 0).cross(this.palo.dir).normalize().multiplyScalar(-11);
      this.rod.drop(this.palo.knob, this.palo.dir, v, w);
    } else this.rod.drop(this.palo.knob, this.palo.dir, v.set(-0.2, -0.1, 0.1), new THREE.Vector3(0.6, 0, 0.9));
    return true;
  }

  /** Quien tiene la chapa en la mano. Al soltarla los dedos se abren. */
  hold(a: Actor | null): void {
    if (this.heldBy && this.heldBy !== a) this.heldBy.setHand('R', 'soft', 22);
    this.heldBy = a;
    a?.setHand('R', 'pinch', 14);
  }

  /** La chapa sale de la mano, no de una tabla: el salto se absorbe volando. */
  letGo(p: { x: number; y: number; z: number }): void {
    if (this.heldBy) {
      // El envio pasa la mano por el punto exacto: ahi no hay nada que absorber.
      if (this.heldBy.pitch.state === 'envio') this.relOff.set(0, 0, 0);
      else this.relOff.copy(this.capPos).sub(this.tmp.set(p.x, p.y, p.z));
      if (this.relOff.length() > 0.8) this.relOff.setLength(0.8);
      this.relAge = 0;
    }
    this.hold(null);
  }

  private driveBatter(b: Actor, sdt: number): void {
    const rig = b.rig;
    let sw: { pose: ReturnType<typeof batPose>; tau: number; phi: number } | null = null;
    const plan = this.plan;
    if (plan) {
      this.swingT = this.simT !== null ? Math.max(this.swingT, this.simT) : this.swingT + sdt;
      const phi = (this.swingT - plan.t0) / plan.T;
      sw = { pose: batPose(plan, this.swingT), tau: swingTau(plan, this.swingT), phi };
      if (swingOver(plan, this.swingT)) this.plan = null;
    }
    rig.step(sdt, sw);
    if (this.stickMode !== 'cuerpo') return;
    this.palo.set(rig.knob, rig.dir);
    b.holdBat(rig.knob, rig.dir, 1);
    if (sw && sw.phi < 1.6) this.fx.batSweep(rig.knob, rig.dir, PALO_LEN);
  }

  /** Lo que va pegado a una mano se coloca despues de mover los huesos. */
  private attach(sdt: number, dt: number): void {
    const b = this.batter;
    if (this.stickMode === 'mano' && b?.stickInHand('L', this.knob, this.dir)) this.palo.set(this.knob, this.dir);
    else if (this.stickMode === 'suelto') {
      this.rod.step(sdt, (x) => (Math.abs(x) > 3 ? 0.15 : 0));
      this.rod.read(this.knob, this.dir);
      this.palo.set(this.knob, this.dir);
    }
    this.paloProbe.update(this.stage.probes, this.palo.knob.x, 1.0, this.palo.knob.z, dt);
    if (this.heldBy) {
      this.chapa.visible = true;
      this.heldBy.pinchPoint('R', this.capPos);
      this.heldBy.pinchNormal('R', this.capN);
      const P = this.heldBy.pitch;
      if (P.vuelo > 0) {
        this.capPos.y += P.vuelo;
        this.capN.applyAxisAngle(this.tmp.set(1, 0, 0), P.giro);
      }
      this.chapa.set(this.capPos, this.capN, 0);
      this.chapaProbe.update(this.stage.probes, this.capPos.x, Math.max(0.3, this.capPos.y), this.capPos.z, dt);
      this.chapa.present(this.gfx.camera, this.stage.sunDir, 0.9, 0, dt);
    }
  }

  /** Coloca chapa y fildeadores segun la simulacion y le da el reloj al bateador. */
  syncPlay(sim: PlaySim | null, alpha: number, dt: number): void {
    const cam = this.gfx.camera;
    const live = !!sim && sim.phase !== 'listo';
    this.simT = live ? sim!.time + alpha * DT : null;
    const c = sim?.chapa;
    const b = this.batter;
    if (live) this.pitcher?.pitch.reloj(this.simT! - sim!.tRelease);
    if (b && live && !this.plan && this.stickMode === 'cuerpo') {
      // La carga y el paso los marca el reloj del pitcheo: el pie de adelante cae
      // justo antes de que haya que decidir.
      const tf = sim!.time - sim!.tRelease;
      if (sim!.phase === 'impulso' && tf > -0.7 && (b.rig.state === 'descanso' || b.rig.state === 'fin')) this.batterReady();
      if (sim!.phase === 'impulso' || sim!.phase === 'vuelo') b.rig.track(sim!.launch.tToPlate - tf - alpha * DT);
    }
    if (b && this.stickMode === 'cuerpo') {
      if (c && c.mode !== 'held' && live) b.lookAt(this.chapa.pos, 1);
      else if (!sim || sim.phase === 'impulso') this.watchPitcher();
    }
    // Chapa.
    if (c && c.mode !== 'held') {
      this.chapa.visible = true;
      if (this.rattle > 0) {
        // Bailando dentro de la gavera: cae al fondo y se queda.
        this.rattle = Math.max(0, this.rattle - dt);
        const k = 1 - this.rattle / 0.5;
        const g = FIELD.gavera;
        this.tmp.set(g.c.x + (this.rattleFrom.x - g.c.x) * 0.6, g.c.y - g.hh + 0.03, g.c.z + 0.16);
        this.chapa.group.position.lerpVectors(this.rattleFrom, this.tmp, Math.min(1, k * k));
        this.spinVis += dt * 30 * (1 - k);
        this.chapa.set(this.chapa.group.position, { x: Math.sin(this.spinVis) * 0.5, y: 1, z: Math.cos(this.spinVis * 1.3) * 0.5 }, this.spinVis);
      } else if (c.mode === 'rest' && this.rattleFrom.lengthSq() > 0 && sim!.outcome?.adentro) {
        // ya quieta en el fondo
      } else {
        const p = this.tmp.set(c.p.x + c.v.x * alpha * DT, c.p.y + c.v.y * alpha * DT, c.p.z + c.v.z * alpha * DT);
        if (this.relAge < 0.4) {
          this.relAge += dt;
          p.addScaledVector(this.relOff, Math.exp(-this.relAge * 13));
        }
        this.chapa.set(p, c.n, c.spinAngle);
        this.fx.trailPoint(p);
      }
      this.chapaProbe.update(this.stage.probes, this.chapa.pos.x, Math.max(0.3, this.chapa.pos.y), this.chapa.pos.z, dt);
      this.chapa.present(cam, this.stage.sunDir, c.mode === 'air' ? 1.25 : 0.9, c.mode === 'air' ? 1 : 0.3, dt);
    } else if (!this.heldBy) this.chapa.visible = false;

    // Fildeadores.
    if (sim) {
      for (let i = 0; i < sim.fielders.length; i++) {
        const f = sim.fielders[i];
        const a = f.isPitcher ? this.pitcher : this.fielders[i - 1];
        if (!a) continue;
        if (f.isPitcher) {
          // Mientras no le toque la chapa, manda su envio.
          if (f.state === 'listo' || f.state === 'reacciona' || f.state === 'apoya') {
            this.fstate.delete(a);
            continue;
          }
          a.pitch.off();
        }
        this.syncFielder(a, f, sim);
      }
    }
  }

  private fstate = new WeakMap<Actor, string>();

  private syncFielder(a: Actor, f: Fielder, sim: PlaySim): void {
    const prev = this.fstate.get(a);
    a.follow(f.p.x, f.p.y, f.p.z, f.facing);
    const sp = Math.hypot(f.vel.x, f.vel.z);
    let want = f.state as string;
    if (f.state === 'corre' && sp < 0.6) want = 'listo';
    if (want !== prev) {
      this.fstate.set(a, want);
      switch (want) {
        case 'listo':
        case 'apoya':
          this.play(a, 'fielder_ready', { fade: 0.25 });
          break;
        case 'reacciona':
          this.play(a, 'fielder_ready', { fade: 0.12, speed: 1.6 });
          break;
        case 'corre':
          this.play(a, 'run', { fade: 0.14, loop: true });
          break;
        case 'atrapa':
          this.play(a, f.catchY > 0.9 ? 'catch_high' : 'catch_low', { fade: 0.1 });
          break;
        case 'la_tiene':
          this.play(a, 'cheer', { fade: 0.25 });
          a.face.set('sonrisa', 2);
          break;
        case 'falla':
          this.play(a, 'lament', { fade: 0.2 });
          a.face.set('pena', 2);
          break;
      }
    }
    if (want === 'corre') a.setSpeed(Math.max(0.6, Math.min(1.5, sp / 5.2)));
    const c = sim.chapa;
    a.lookAt(c.p, 0.9);
  }

  /** La chapa entro limpia: que baile dentro de la gavera. */
  startRattle(from: { x: number; y: number; z: number }): void {
    this.rattle = 0.5;
    this.rattleFrom.set(from.x, from.y, from.z);
  }

  clearRattle(): void {
    this.rattle = 0;
    this.rattleFrom.set(0, 0, 0);
  }

  everyone(): Actor[] {
    const out: Actor[] = [];
    if (this.pitcher) out.push(this.pitcher);
    if (this.batter) out.push(this.batter);
    return out.concat(this.fielders, this.bench);
  }

  /** Busca al personaje al que le toca una voz, para moverle la boca. */
  actorForVoice(voice: string): Actor | null {
    for (const a of this.everyone()) if ((a.root.userData.player as PlayerDef | undefined)?.voice === voice) return a;
    return null;
  }

  update(dt: number, simScale: number, voiceLevel: number, speaker: string): void {
    const talker = speaker ? this.actorForVoice(speaker) : null;
    const sdt = dt * simScale;
    if (this.batter) this.driveBatter(this.batter, sdt);
    if (this.pitcher) this.drivePitcher(this.pitcher, sdt);
    for (const a of this.actors.values()) {
      if (!a.root.visible) continue;
      const main = a === this.pitcher || a === this.batter || this.fielders.includes(a);
      a.timeScale = main ? simScale : 1;
      a.face.talk = a === talker ? voiceLevel : 0;
      a.update(dt, this.stage.probes);
    }
    this.attach(sdt, dt);
    this.gavera.update(dt);
    this.vida.update(dt);
    this.cam.update(dt);
    this.fx.update(sdt, dt, this.gfx.camera);
  }
}
