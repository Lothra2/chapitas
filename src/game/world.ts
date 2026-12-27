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
import { FIELD, makeBox } from '../sim/field';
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

const CHAR_NAMES = ['chamo', 'goleo', 'gian'];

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
  spinVis = 0;

  private constructor(
    readonly gfx: Gfx,
    readonly stage: StageInfo,
    readonly db: AnimDb,
  ) {
    this.cam = new CameraDirector(gfx);
    this.fx = new Fx(gfx.tier.particles);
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
    const a = this.assets.get(char);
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
      this.actors.set(key, a);
      this.gfx.scene.add(a.root);
    }
    a.root.visible = true;
    return a;
  }

  /** Reparte a todo el mundo para un turno al bate. */
  setSides(teams: [TeamDef, TeamDef], batTeam: 0 | 1, batterIdx: number, pitcherIdx: number): void {
    const fieldTeam = (1 - batTeam) as 0 | 1;
    for (const a of this.actors.values()) a.root.visible = false;
    const fdef = teams[fieldTeam];
    const bdef = teams[batTeam];
    this.pitcher = this.actorFor(fieldTeam, pitcherIdx % fdef.roster.length, fdef);
    this.pitcher.place(0, 0, FIELD.rubberZ, 0);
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

  pitcherIdle(): void {
    const p = this.pitcher;
    if (!p) return;
    if (!this.play(p, 'pitch_idle', { fade: 0.35 })) p.scrub('pitch_a', 0, 0.35, ['pitch_b']);
    p.lookAt(this.tmp.set(0, 0.9, 0.8), 0.7);
    p.face.set('concentrado');
    this.heldBy = p;
  }

  batterIdle(): void {
    const b = this.batter;
    if (!b) return;
    if (!this.play(b, 'bat_idle', { fade: 0.35 })) b.scrub('bat_swing_a', 0, 0.35, ['bat_swing_b']);
    b.lookAt(this.tmp.set(-0.6, 1.4, FIELD.rubberZ + 1), 0.85);
    b.face.set('concentrado');
  }

  /** Quien tiene la chapa en la mano. */
  hold(a: Actor | null): void {
    this.heldBy = a;
  }

  /** Coloca chapa, palo y fildeadores segun la simulacion. */
  syncPlay(sim: PlaySim | null, alpha: number, dt: number): void {
    const cam = this.gfx.camera;
    // Palo: siempre lo dicta la simulacion (o la postura de espera).
    if (this.batter) {
      const pose = sim ? sim.batPoseNow(alpha) : null;
      if (pose) {
        this.palo.set(pose.knob, pose.dir);
        this.batter.holdBat(this.palo.knob, this.palo.dir, 1);
      }
    }
    // Chapa.
    const c = sim?.chapa;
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
        const p = { x: c.p.x + c.v.x * alpha * (1 / 240), y: c.p.y + c.v.y * alpha * (1 / 240), z: c.p.z + c.v.z * alpha * (1 / 240) };
        this.chapa.set(p, c.n, c.spinAngle);
        this.fx.trailPoint(p);
      }
    } else if (this.heldBy) {
      this.chapa.visible = true;
      const p = this.heldBy.pinchPoint('R', this.tmp);
      this.chapa.set(p, { x: 0.3, y: 0.9, z: 0.2 }, 0);
    } else {
      this.chapa.visible = false;
    }
    if (this.chapa.visible) {
      this.chapaProbe.update(this.stage.probes, this.chapa.pos.x, Math.max(0.3, this.chapa.pos.y), this.chapa.pos.z, dt);
      const flying = !!c && c.mode === 'air';
      this.chapa.present(cam, this.stage.sunDir, flying ? 1.25 : 0.9, dt);
    }
    this.paloProbe.update(this.stage.probes, this.palo.knob.x, 1.0, this.palo.knob.z, dt);

    // Fildeadores.
    if (sim) {
      for (let i = 0; i < sim.fielders.length; i++) {
        const f = sim.fielders[i];
        const a = f.isPitcher ? this.pitcher : this.fielders[i - 1];
        if (!a) continue;
        if (f.isPitcher && (f.state === 'listo' || f.state === 'reacciona' || f.state === 'apoya')) continue;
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
    for (const a of this.actors.values()) {
      if (!a.root.visible) continue;
      const main = a === this.pitcher || a === this.batter || this.fielders.includes(a);
      a.timeScale = main ? simScale : 1;
      a.face.talk = a === talker ? voiceLevel : 0;
      a.update(dt, this.stage.probes);
    }
    this.gavera.update(dt);
    this.cam.update(dt);
    this.fx.update(dt, this.gfx.camera, this.stage.sunDir);
  }
}
