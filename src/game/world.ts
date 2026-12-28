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
import { LucesDeNoche, marcaRitmo } from '../gfx/noche';
import { Gentio } from '../gfx/gentio';
import { Cervezas } from '../gfx/cervezas';
import { bota } from '../gfx/memoria';
import { LUGARES, type LugarId } from './lugares';
import { buildCorotos, Corotos } from '../gfx/corotos';
import { ASIENTO, cargaGente, tieneGesto } from '../gfx/gente';
import { Fildeador } from './fildeo';
import { Box, DT, FIELD, PALO_LEN, PALO_R, altoPiso, makeBox, sueloEn } from '../sim/field';
import { murosDe } from '../gfx/paredes';
import { batPose, swingOver, swingTau } from '../sim/swing';
import { estiloDe } from '../sim/bateo';
import { Envio, estiloPDe, planear } from '../sim/pitcheo';
import type { PitchDef } from '../sim/pitches';
import type { SwingPlan } from '../sim/swing';
import type { PlaySim } from '../sim/play';

export type Control = 'human' | 'human2' | 'cpu' | 'remote';

export interface PlayerDef {
  name: string;
  char: string;
  /** Voz que le toca, del manifiesto de sonido. */
  voice: string;
  // Los que comparten molde no son gemelos: cambia la piel, la forma de la cabeza y el pantalon.
  piel?: [number, number, number];
  cabeza?: [number, number, number];
  pantalon?: number;
}

export interface TeamDef {
  name: string;
  short: string;
  css: string;
  top: number;
  control: Control;
  roster: PlayerDef[];
}

// 'yo' es el personaje con la cara del dueno: solo existe en la version privada.
declare const __YO__: boolean;
const CHAR_NAMES = [...(__YO__ ? ['yo'] : []), 'chamo', 'goleo', 'gian'];

const ARRIBA = new THREE.Vector3(0, 1, 0);

export class World {
  readonly cam: CameraDirector;
  readonly fx: Fx;
  gavera!: GaveraView;
  chapa!: ChapaView;
  palo!: PaloView;
  reticles!: Reticles;
  vida!: Detalle;
  /** Carros que pasan lejos y flashes en la tribuna. */
  noche!: LucesDeNoche;
  /** La gente que no juega: la que baila al lado de los carros y la de las gradas. */
  gentio: Gentio | null = null;
  private cervezas: Cervezas | null = null;
  /** Por donde va la musica, para lo que late con ella. */
  private golpeMusica: number | null = null;
  /** Pasa una pareja de guacamayas: el juego le pone el grito. */
  alPasarGuacamayas: (() => void) | null = null;
  /** Un balancin que se queja, y donde queda. */
  alCrujir: ((p: THREE.Vector3) => void) | null = null;
  private assets = new Map<string, CharAsset>();
  private actors = new Map<string, Actor>();
  private sonda = new Float32Array(27);
  pitcher: Actor | null = null;
  batter: Actor | null = null;
  fielders: Actor[] = [];
  bench: Actor[] = [];
  private propProbe = new ProbeLight();
  private chapaProbe = new ProbeLight();
  private paloProbe = new ProbeLight();
  /** La camara va pegada a la chapa, 0 a 1: ahi se ve sola, sin el brillo que la marca de lejos. */
  cerca = 0;
  /** 1 mientras se la lanzan a quien juega: de lejos la chapa sale mas grande y prendida, que hay que verla venir. */
  faro = 0;
  /** La chapa descansando dentro de la gavera despues de un strike. */
  private rattle = 0;
  private rattleFrom = new THREE.Vector3();
  private tmp = new THREE.Vector3();
  private heldBy: Actor | null = null;
  private heldSide: 'L' | 'R' = 'R';
  /** Salto entre donde se agarro la chapa y la mano, que se absorbe cerrando los dedos. */
  private capOff = new THREE.Vector3();
  private capAge = 1;
  /** De 1 a 0: cuanto manda todavia el sitio donde la agarraron. */
  private capK = 0;
  /** Los que fildean, con su peso. El pitcher entra aqui solo cuando le toca la chapa. */
  private fil = new Map<Actor, Fildeador>();
  private filP: Fildeador | null = null;
  /** Las paredes, los carros y los postes que quedan a la altura de la gente. */
  private readonly muros: Box[];
  /** Cuantos de esos son del lugar: despues vienen los del publico, que cambian de un juego a otro. */
  private readonly delLugar: number;
  private pFildea = false;
  /** Cuanto se volteo el pitcher a ver la chapa que le paso por encima, en radianes. */
  private volteo = 0;
  private pVuelve = false;
  /** La jugada que se esta mostrando. */
  private jugada: PlaySim | null = null;
  /** A quien mira cada uno de la banca cuando no pasa nada, y por cuanto rato. */
  private ojos = new WeakMap<Actor, { a: Actor | null; t: number }>();
  /** Se acabo el partido: nadie juega, unos gozan y otros sufren. */
  private deFiesta = false;
  /** El que anda con su botella en la acera. */
  private tomador: Actor | null = null;
  private corotos: Corotos | null = null;
  private tiza: THREE.Group | null = null;
  /** Acaba de llegar al plato: todavia no se ha puesto el palo al hombro. */
  private nuevo = true;
  spinVis = 0;
  /** Quien manda en el palo: la postura de bateo, una sola mano o la gravedad. */
  private stickMode: 'cuerpo' | 'mano' | 'suelto' = 'cuerpo';
  /** Lo que va a hacer el bateador apenas termine su swing. */
  private pendiente: { va: () => void; cuando: () => boolean } | null = null;
  /** Va a volver a agarrar el palo con las dos: primero baja el brazo. */
  private agarra: { falta: number; how: 'hombro' | 'piso'; arma: boolean } | null = null;
  private rod = new Rod(PALO_LEN, PALO_R);
  private soltado = false;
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
  /** Alguien corriendo pone el pie: donde y con cuanta fuerza. */
  onPaso: ((p: THREE.Vector3, fuerza: number) => void) | null = null;
  /** Golpes del palo contra el piso, para el sonido. */
  onStick: ((what: 'piso' | 'toque', strength: number) => void) | null = null;

  private constructor(
    readonly gfx: Gfx,
    readonly lugar: LugarId,
    readonly stage: StageInfo,
    readonly db: AnimDb,
    fx: Fx | null,
  ) {
    this.cam = new CameraDirector(gfx);
    this.muros = murosDe(stage.geom.boxes);
    this.delLugar = this.muros.length;
    this.fx = fx ?? new Fx(gfx.tier.particles, gfx.air!, gfx.clave!);
    this.fx.gpu.cambiaClave(gfx.clave!);
    this.fx.suelo = (x, z) => sueloEn(stage.geom, x, z);
    this.fx.contacto.terreno = stage.geom.terreno;
    this.rod.onHit = (v, at) => {
      this.onStick?.('piso', Math.min(1, v / 5));
      if (v > 1.5) this.fx.dust(at, Math.min(0.5, v / 9));
    };
  }

  /**
   * Arma un lugar completo. Si ya habia uno, primero lo desarma: dos calles a la
   * vez no caben en un telefono. La gente se queda, solo se cambia de cuadra.
   */
  static async create(gfx: Gfx, base: string, lugar: LugarId, onProgress: (p: number, text: string) => void, antes: World | null = null): Promise<World> {
    antes?.desarma();
    onProgress(0.05, 'Barriendo la calle');
    const tope = antes ? 0.78 : 0.45;
    const stage = await loadStage(gfx, lugar, base, (f) => onProgress(0.05 + f * tope, 'Barriendo la calle'));
    gfx.copia(LUGARES[lugar].imagen);
    gfx.geom = stage.geom;
    gfx.cine.solColor.value.set(stage.sunColor.r, stage.sunColor.g, stage.sunColor.b);
    if (!antes) onProgress(0.52, 'Buscando a los panas');
    const db = antes ? antes.db : (await Promise.all([loadAnims(base), cargaGente()]))[0];
    const w = new World(gfx, lugar, stage, db, antes?.fx ?? null);
    if (antes) for (const [n, a] of antes.assets) w.assets.set(n, a);
    else
      for (const n of CHAR_NAMES) {
        const a = await loadCharacter(base, n, db);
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
    const pie = (i: number, d: number): { x: number; y: number; z: number } => {
      const q = stage.spots[i];
      return { x: q.p.x + Math.sin(q.facing) * d, y: q.p.y, z: q.p.z + Math.cos(q.facing) * d };
    };
    const asientos = stage.spots.flatMap((q, i) => (q.sit && !q.propio ? [pie(i, -ASIENTO * 0.58)] : []));
    // Una cava por acera, entre el segundo y el tercero de cada banca.
    const medio = Math.floor(stage.spots.length / 2);
    const cavas = [1, medio + 1].flatMap((i) => {
      const a = stage.spots[i];
      const b = stage.spots[i + 1];
      if (!a || !b) return [];
      const lado = Math.sign(a.p.x);
      // Un pelo por detras de la gente.
      return [{ x: (a.p.x + b.p.x) / 2 + lado * 0.15, y: a.p.y, z: (a.p.z + b.p.z) / 2, giro: -lado * (Math.PI / 2 - 0.16) }];
    });
    w.corotos = await buildCorotos(base, stage, asientos, cavas);
    gfx.scene.add(w.corotos.group);
    w.tiza = buildChalk(stage, w.propProbe);
    gfx.scene.add(w.gavera.group, w.chapa.group, w.palo.group, w.tiza, w.reticles.group, w.fx.group);
    w.reticles.group.visible = false;
    w.chapa.visible = false;
    w.vida = new Detalle(stage, gfx.tier, w.propProbe, () => w.alPasarGuacamayas?.(), (p) => w.alCrujir?.(p));
    w.noche = new LucesDeNoche(stage.noche, gfx.tier.id === 'bajo');
    gfx.scene.add(w.vida.group, w.noche.group);
    w.gentio = await Gentio.crea(base, stage.gentio, gfx.tier.gentio, stage.probes, stage.light, gfx.tier.id !== 'bajo');
    if (w.gentio) gfx.scene.add(w.gentio.group);
    if (stage.cervezas.length) {
      w.cervezas = new Cervezas(stage.cervezas, stage.probes);
      gfx.scene.add(w.cervezas.group);
    }
    w.alrededor();
    // La base de la torre tambien para la chapa en la simulacion.
    const gz = FIELD.gavera.c.z + 0.14;
    stage.geom.boxes.push(makeBox([0, FIELD.gaveraBaseH / 2, gz], [0.5, FIELD.gaveraBaseH, 0.34], 0, 'prop', 'gavera_base'));
    onProgress(0.95, 'Pintando las rayas');
    return w;
  }

  /** Otro juego, otra gente alrededor. */
  llegaGente(semilla: number): void {
    this.gentio?.llegan(semilla);
    this.alrededor();
  }

  /** El que corre rodea a los que estan mirando igual que a una pared. */
  private alrededor(): void {
    this.muros.length = this.delLugar;
    if (this.gentio) this.muros.push(...this.gentio.cajas());
    this.cervezas?.pon(this.gentio?.vinieron ?? null);
  }

  /** Suelta todo lo de esta calle. Los moldes de la gente y el polvo pasan al lugar que viene. */
  private desarma(): void {
    for (const a of this.actors.values()) a.dispose();
    this.actors.clear();
    for (const g of [this.gavera.group, this.chapa.group, this.palo.group, this.reticles.group, this.tiza, this.corotos?.group, this.vida.group, this.noche.group]) if (g) bota(g);
    this.gentio?.dispose();
    this.cervezas?.dispose();
    this.fx.group.removeFromParent();
    this.stage.dispose();
  }

  /** Corte de escena: no queda nada en el aire de lo anterior. */
  despeja(): void {
    this.fx.limpia();
    this.vida.limpia();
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
      c.setHSL(hsl.h + (idx - 1.5) * 0.005, hsl.s * (1 - (idx % 2) * 0.08), Math.min(0.9, hsl.l * (0.88 + idx * 0.07)));
      a.setOutfit({ top: c.getHex(), bottom: p.pantalon, piel: p.piel, cabeza: p.cabeza });
      a.root.userData.player = p;
      a.rig.estilo(estiloDe(p.char));
      a.gente.piso = (x) => altoPiso(x, this.stage.geom.terreno);
      a.gente.muros = this.muros;
      const pies = a.root.position;
      a.gente.pisada = (f) => this.onPaso?.(pies, f);
      this.actors.set(key, a);
      this.gfx.scene.add(a.root);
    }
    a.root.visible = true;
    return a;
  }

  /** Cuanto hay que abrir el lente para que una cara se lea en ese sitio, en pasos. */
  luzPara(p: { x: number; z: number }): number {
    this.stage.probes.sample(p.x, 1.4, p.z, this.sonda);
    const s = this.sonda;
    const l = (0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]) / 3.5449;
    return Math.max(0, Math.min(0.9, 0.56 * Math.log2(0.17 / Math.max(0.02, l))));
  }

  /** Los que estan en la calle ahora mismo. */
  gente(): Actor[] {
    return [...this.actors.values()].filter((a) => a.root.visible);
  }

  /**
   * El cierre del partido. Los que ganaron en el medio de la calle y los otros atras;
   * si `desde` es el que perdio, al reves: su pena al frente y la bulla al fondo.
   * Devuelve quien esta en la calle y si gano.
   */
  fiesta(teams: [TeamDef, TeamDef], gana: 0 | 1, desde: 0 | 1): { a: Actor; gano: boolean }[] {
    const gente: { a: Actor; gano: boolean }[] = [];
    for (const a of this.actors.values()) {
      a.root.visible = false;
      a.stand();
      a.rig.onTap = null;
    }
    this.hold(null);
    this.clearRattle();
    this.chapa.visible = false;
    this.plan = null;
    this.jugada = null;
    this.pitcher = this.batter = null;
    this.fielders = [];
    this.bench = [];
    this.fil.clear();
    this.tomador?.botella(false);
    this.tomador = null;
    if (this.corotos?.botella) this.corotos.botella.visible = false;
    this.deFiesta = true;
    // El palo ya no hace falta: queda tirado donde cayo.
    this.stickMode = 'suelto';
    this.rod.drop(this.knob.set(1.5, 0.5, -2.2), this.dir.set(0.5, -0.25, -0.8).normalize(), this.tmp.set(0.2, 0, -0.3), new THREE.Vector3(0.4, 0.6, 0.2));
    const gozan = [['cheer', 'dance', 'cheer', 'laugh'], ['macarena', 'cheer', 'dance'], ['cheer', 'clap', 'dance'], ['laugh', 'cheer', 'macarena']];
    const sufren = [['lament', 'complain'], ['complain', 'lament'], ['lament', 'complain'], ['lament', 'complain']];
    // [x, z] de cada quien, el primero es la figura del equipo.
    const frente = [[0.05, -4.25], [-1.2, -4.8], [1.25, -4.7], [0.5, -6.1]];
    const fondo = [[-2.45, -8.6], [2.2, -9.4], [-1.25, -10.6], [1.0, -11.4]];
    const frenteP = [[-0.5, -3.05], [1.05, -3.75], [-1.75, -4.4], [2.0, -5.2]];
    const fondoP = [[0.25, -7.2], [-1.2, -7.7], [1.5, -7.6], [0.1, -8.9]];
    const mitad = this.gfx.tier.crowd === 0 ? 2 : 4;
    for (const t of [gana, (1 - gana) as 0 | 1]) {
      const def = teams[t];
      const gano = t === gana;
      const sitios = desde === gana ? (gano ? frente : fondo) : gano ? fondoP : frenteP;
      const n = t === desde ? 4 : mitad;
      for (let i = 0; i < Math.min(n, def.roster.length); i++) {
        const a = this.actorFor(t, i, def);
        const [x, z] = sitios[i];
        a.place(x, 0, z, -x * 0.13 + (Math.random() - 0.5) * 0.3);
        a.releaseBat();
        this.rutina(a, (gano ? gozan : sufren)[i], 0);
        this.bench.push(a);
        gente.push({ a, gano });
      }
    }
    return gente;
  }

  /** Una cosa detras de otra mientras dure la fiesta. */
  private rutina(a: Actor, lista: string[], i: number): void {
    const sigue = (): void => {
      if (this.deFiesta) this.rutina(a, lista, i + 1);
    };
    const gesto = lista[i % lista.length];
    if (!tieneGesto(gesto)) return void a.play(gesto);
    if (i === 0) {
      a.rig.idle();
      a.pitch.idle();
      a.gente.planta(gesto, sigue);
    } else a.gente.pide(gesto, { cruce: 0.45, luego: sigue });
  }

  /** Reparte a todo el mundo para un turno al bate. */
  setSides(teams: [TeamDef, TeamDef], batTeam: 0 | 1, batterIdx: number, pitcherIdx: number): void {
    const fieldTeam = (1 - batTeam) as 0 | 1;
    for (const a of this.actors.values()) {
      a.root.visible = false;
      a.stand();
      a.rig.onTap = null;
    }
    this.deFiesta = false;
    this.rod.active = false;
    this.stickMode = 'cuerpo';
    this.plan = this.pendiente = this.agarra = null;
    const fdef = teams[fieldTeam];
    const bdef = teams[batTeam];
    this.pitcher = this.actorFor(fieldTeam, pitcherIdx % fdef.roster.length, fdef);
    this.pitcher.place(0, 0, FIELD.rubberZ, 0);
    this.pitcher.root.updateMatrixWorld(true);
    this.pitcher.pitch.snap();
    const geom = this.stage.geom;
    const obst = geom.estorbos;
    const orilla = geom.terreno.tope - 0.02;
    this.filP = new Fildeador(this.pitcher, { x: 0, z: FIELD.rubberZ }, obst, orilla, this.muros);
    this.pFildea = this.pVuelve = false;
    this.volteo = 0;
    this.fil.clear();
    this.fielders = [];
    const others = fdef.roster.map((_, i) => i).filter((i) => i !== pitcherIdx % fdef.roster.length);
    const homes = geom.terreno.puestos.map((p) => [p.x, p.z]);
    for (let k = 0; k < 3; k++) {
      const a = this.actorFor(fieldTeam, others[k % others.length], fdef);
      if (this.fielders.includes(a)) {
        a.root.visible = true;
        continue;
      }
      a.place(homes[k][0], 0, homes[k][1], Math.atan2(-homes[k][0], -homes[k][1]));
      a.releaseBat();
      this.play(a, 'idle_stand', { fade: 0 });
      this.fil.set(a, new Fildeador(a, { x: homes[k][0], z: homes[k][1] }, obst, orilla, this.muros));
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
    this.tomador?.botella(false);
    this.tomador = null;
    const maxBench = this.gfx.tier.crowd;
    const spots = this.stage.spots;
    let s = batTeam === 0 ? 0 : Math.floor(spots.length / 2);
    for (let i = 0; i < bdef.roster.length && this.bench.length < maxBench; i++) {
      if (i === batterIdx % bdef.roster.length) continue;
      const spot = spots[s % Math.max(1, spots.length)];
      s++;
      if (!spot) break;
      const a = this.actorFor(batTeam, i, bdef);
      // El que se sienta pone los pies delante del asiento.
      const d = spot.sit ? ASIENTO * 0.42 : 0;
      a.place(spot.p.x + Math.sin(spot.facing) * d, spot.p.y, spot.p.z + Math.cos(spot.facing) * d, spot.facing);
      a.releaseBat();
      this.play(a, spot.sit ? 'sit_idle' : 'idle_stand', { fade: 0 });
      this.bench.push(a);
      const p = a.root.userData.player as PlayerDef;
      if (!this.tomador && !spot.sit && p.char !== 'yo' && this.corotos?.botella) {
        this.tomador = a;
        a.botella(true);
        this.play(a, 'drink', { fade: 0 });
      }
    }
    if (this.corotos?.botella) this.corotos.botella.visible = !!this.tomador;
    this.pitcherIdle();
    this.batterIdle();
  }

  /**
   * Pone a alguien a hacer algo con todo el cuerpo. Con `fade` 0 es de golpe, para
   * cortes de camara; si no, sigue desde como este parado.
   */
  play(a: Actor | null, name: string, o: PlayOpts = {}): string | null {
    if (!a) return null;
    if (!tieneGesto(name)) {
      if (import.meta.env.DEV) console.warn('sin gesto:', name);
      return a.play(name, o);
    }
    if (o.fade === 0) {
      a.rig.idle();
      a.pitch.idle();
      a.gente.planta(name);
    } else {
      a.tomar();
      a.gente.pide(name, { cruce: o.fade, vel: o.speed, aqui: o.aqui });
    }
    return name;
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
    this.volteo = 0;
    p.face.set('concentrado');
    const home = this.tmp.set(0, 0, FIELD.rubberZ);
    const d = p.root.position.distanceTo(home);
    if (p.gente.goal > 0 && d > 2.2) {
      // Fue a buscar la chapa: se devuelve trotando y al llegar se acomoda.
      if (!this.pFildea) this.filP!.lee();
      this.pFildea = this.pVuelve = true;
      return d / 3.6 + 1.7;
    }
    this.pFildea = this.pVuelve = false;
    p.aLanzar();
    this.hold(p);
    p.stay();
    return p.pitch.volver(home);
  }

  /** El pitcher tiene que estar en la raya ya: alguien va a lanzar. Dice si hubo que ponerlo de golpe. */
  aRaya(): boolean {
    const p = this.pitcher;
    if (!p || p.gente.goal === 0) return false;
    this.pFildea = this.pVuelve = false;
    this.volteo = 0;
    p.gente.idle();
    p.place(0, 0, FIELD.rubberZ, 0);
    p.root.updateMatrixWorld(true);
    p.pitch.snap();
    this.hold(p);
    return true;
  }

  /**
   * Como le cayo lo que paso: se le ve en el cuerpo al terminar de caer. Si hay tiempo
   * (`gesto`), lo celebra o lo sufre completo; si no, es una postura y sigue.
   */
  pitcherReact(como: 'mira' | 'rodillas' | 'celebra' | 'lamenta', gesto: string | null = null): void {
    const p = this.pitcher;
    if (!p) return;
    if (p.gente.goal > 0) {
      // Fue el mismo el que la fildeo.
      if (gesto && !this.pVuelve) {
        this.filP?.ocupa(2.4);
        this.play(p, gesto, { fade: 0.4 });
      }
      return;
    }
    if (gesto && tieneGesto(gesto)) p.pitch.alFin(() => this.play(p, gesto, { fade: 0.4 }));
    else p.pitch.remate(como);
  }

  /**
   * Le dieron y la chapa le paso por encima: al terminar de caer se voltea a verla, con los
   * pies y todo, hasta donde haga falta para que el cuello ponga el resto.
   */
  private pitcherMira(p: Actor): void {
    const sim = this.jugada;
    if (this.volteo || !sim || !sim.contact || sim.phase !== 'en_juego' || p.gente.goal > 0 || p.pitch.state === 'envio') return;
    if ((sim.outcome && sim.outcome.type !== 'jonron') || !tieneGesto('mira_batazo')) return;
    const c = this.chapa.pos;
    const dx = c.x - p.root.position.x;
    const ver = Math.atan2(dx, c.z - p.root.position.z) - p.root.rotation.y;
    const falta = Math.abs(Math.atan2(Math.sin(ver), Math.cos(ver)));
    if (falta < 1.15) return;
    // El envio termina con el cuerpo cayendo hacia su izquierda: si da lo mismo, sigue por ahi.
    this.volteo = (dx < -0.4 ? -1 : 1) * Math.min(1.75, falta - 0.55);
    p.tomar();
    p.gente.pide('mira_batazo', { cruce: 0.6, aqui: true, rumbo: this.volteo });
  }

  /** El pitcher ya esta volteado viendo como se va. */
  get pitcherViendo(): boolean {
    return !!this.volteo && !!this.pitcher && this.pitcher.gente.haciendo('mira_batazo');
  }

  /** Todos como estaban al empezar la jugada, para volver a pasarla. */
  rebobina(envio: Envio, sim: PlaySim): void {
    this.clearRattle();
    const p = this.pitcher;
    this.pFildea = this.pVuelve = false;
    this.volteo = 0;
    if (p) {
      p.gente.idle();
      p.place(0, 0, FIELD.rubberZ, 0);
      p.pitch.snap();
      p.pitch.tirar(envio);
      p.face.set('concentrado');
      this.hold(p);
    }
    sim.fielders.forEach((f, i) => {
      const a = f.isPitcher ? null : this.fielders[i - 1];
      if (!a) return;
      a.place(f.home.x, f.home.y, f.home.z, Math.atan2(-f.home.x, -f.home.z));
      this.play(a, 'fielder_ready', { fade: 0 });
      this.fil.get(a)?.lee();
    });
    const b = this.batter;
    if (b) {
      const br = FIELD.batterRoot;
      b.place(br.x, br.y, br.z, Math.PI / 2);
      this.plan = this.pendiente = this.agarra = null;
      this.rod.active = false;
      this.stickMode = 'cuerpo';
      this.nuevo = false;
      b.gente.idle();
      b.rig.on();
      b.rig.snap('guardia');
      b.face.set('concentrado');
    }
  }

  /** Avanza solo los cuerpos, sin camara ni particulas: para llegar al instante que se quiere. */
  calienta(dt: number): void {
    this.mueve(dt);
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
    this.plan = this.pendiente = this.agarra = null;
    this.watchPitcher();
    b.face.set('neutro');
    const how = this.nuevo ? 'piso' : 'hombro';
    if (this.stickMode === 'mano') {
      // Con los brazos en alto o abiertos nadie agarra un palo con las dos manos.
      this.agarra = { falta: 0.62, how, arma: false };
      if (b.cuelga() > 0.3) b.gente.pide('idle_stand', { toma: 'para_a', desde: 0, cruce: 0.55, aqui: true, fuerza: true });
      return;
    } else {
      b.gente.idle();
      // El palo que lanzo quedo en la calle: este ya viene con otro.
      if (this.stickMode === 'suelto') b.rig.snap('descanso', 'piso');
      b.rig.on();
      b.rig.rest(0.9, how);
    }
    this.stickMode = 'cuerpo';
    this.rod.active = false;
  }

  private coge(): void {
    const { how, arma } = this.agarra!;
    this.agarra = null;
    this.batter!.vuelveAlPalo(1.0, how);
    this.stickMode = 'cuerpo';
    if (arma) this.batterReady();
  }

  /** El pitcher arranca: a armarse. */
  batterReady(): void {
    const b = this.batter;
    if (this.agarra) this.agarra.arma = true;
    if (!b || this.stickMode !== 'cuerpo') return;
    this.nuevo = false;
    this.pendiente = null;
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
    if (this.agarra) this.coge();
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
    if (!tieneGesto(clip)) {
      b.rig.rest(0.9);
      return false;
    }
    const va = (): void => {
      this.play(b, clip, { fade: 0.4, aqui: true });
      this.plan = this.agarra = null;
      this.stickMode = 'mano';
      b.cargaPalo();
      if (stick !== 'mano')
        b.tiraPalo(stick === 'lanza', (knob, dir, v, w) => {
          this.stickMode = 'suelto';
          this.rod.drop(knob, dir, v, w);
          this.soltado = true;
        });
    };
    // Nadie se pone a reclamar con el swing a medio terminar.
    if (this.stickMode === 'cuerpo' && !b.rig.parado) this.pendiente = { va, cuando: () => b.rig.parado };
    else {
      this.pendiente = null;
      va();
    }
    return true;
  }

  /**
   * Le dio. Termina el swing y se queda de pie viendo para donde va la chapa, con el palo
   * abajo en la izquierda, volteado hacia la calle hasta donde haga falta.
   */
  batterMira(): void {
    const b = this.batter;
    if (!b || !tieneGesto('mira_batazo')) return;
    const va = (): void => {
      const r = b.root.rotation.y;
      const p = this.chapa.pos;
      const pecho = b.rig.rumbo;
      let ver = Math.atan2(p.x - b.root.position.x, p.z - b.root.position.z) - r;
      ver = Math.atan2(Math.sin(ver), Math.cos(ver));
      // El cuello pone lo suyo: el cuerpo gira nada mas lo que falta, y nunca de espaldas al plato.
      const rumbo = Math.min(1.45, Math.max(0.2, ver - Math.min(0.55, Math.max(-0.55, ver - pecho))));
      b.tomar();
      b.gente.pide('mira_batazo', { cruce: 0.75, aqui: true, rumbo });
      this.plan = null;
      this.stickMode = 'mano';
      b.cargaPalo();
    };
    this.pendiente = { va, cuando: () => b.rig.salio || b.rig.parado };
  }

  /** Quien tiene la chapa y en cual mano. Al soltarla los dedos se abren. */
  hold(a: Actor | null, lado: 'L' | 'R' = 'R', desde: THREE.Vector3 | null = null): void {
    if (this.heldBy && (this.heldBy !== a || this.heldSide !== lado)) this.heldBy.setHand(this.heldSide, 'soft', 22);
    this.heldBy = a;
    this.heldSide = lado;
    this.capK = 0;
    if (a && desde) {
      this.capOff.copy(desde).sub(a.gente.alcance.p);
      this.capAge = 0;
      this.capK = 1;
    }
    a?.setHand(lado, 'pinch', desde ? 30 : 14);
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
    if (this.pendiente && rig.goal > 0 && this.pendiente.cuando()) {
      const { va } = this.pendiente;
      this.pendiente = null;
      va();
    }
    const A = this.agarra;
    if (A) {
      A.falta -= sdt * (A.arma ? 1.5 : 1);
      if (A.falta <= 0 || b.cuelga() < 0.2) this.coge();
    }
    let sw: { pose: ReturnType<typeof batPose>; tau: number; phi: number } | null = null;
    const plan = this.plan;
    if (plan) {
      this.swingT = this.simT !== null ? Math.max(this.swingT, this.simT) : this.swingT + sdt;
      const phi = (this.swingT - plan.t0) / plan.T;
      sw = { pose: batPose(plan, this.swingT), tau: swingTau(plan, this.swingT), phi };
      if (swingOver(plan, this.swingT)) this.plan = null;
    }
    if (sw && sw.phi > 1.1) rig.fallo = !!this.jugada && !this.jugada.contact;
    rig.step(sdt, sw);
    if (this.stickMode !== 'cuerpo') return;
    this.palo.set(rig.knob, rig.dir);
    b.holdBat(rig.knob, rig.dir, 1);
    if (sw && sw.phi < 1.6) this.fx.batSweep(rig.knob, rig.dir, PALO_LEN);
  }

  /** Lo que va pegado a una mano se coloca despues de mover los huesos. */
  /** Lo que hace la banca con lo que paso. Cada quien a su ritmo, y el de la botella no aplaude. */
  benchReact(a: Actor, gesto: string): void {
    this.play(a, a === this.tomador && gesto === 'clap' ? 'cheer' : gesto, { fade: 0.35 });
  }

  /** Alto del piso en cada x: sube donde este lugar tiene acera. */
  private readonly pisoEn = (x: number): number => altoPiso(x, this.stage.geom.terreno);

  private attach(sdt: number, dt: number): void {
    const bot = this.corotos?.botella;
    if (bot && this.tomador) {
      this.tomador.botellaEn(bot.position, this.tmp);
      bot.quaternion.setFromUnitVectors(ARRIBA, this.tmp);
      this.corotos!.luzBotella.update(this.stage.probes, bot.position.x, bot.position.y, bot.position.z, dt);
    }
    const b = this.batter;
    // Donde de verdad quedo la mano: el palo va con ella.
    if (this.stickMode === 'cuerpo' && b && b.batIK > 0.5) this.palo.set(b.batKnob, b.batDir);
    if (this.stickMode === 'mano' && b) this.palo.set(b.batKnob, b.batDir);
    else if (this.stickMode === 'suelto') {
      // En el cuadro en que lo suelta la mano ya lo movio.
      if (this.soltado) this.soltado = false;
      else this.rod.step(sdt, this.pisoEn);
      this.rod.read(this.knob, this.dir);
      this.palo.set(this.knob, this.dir);
    }
    this.paloProbe.update(this.stage.probes, this.palo.knob.x, 1.0, this.palo.knob.z, dt);
    if (this.heldBy) {
      this.chapa.visible = true;
      this.heldBy.pinchPoint(this.heldSide, this.capPos);
      this.heldBy.pinchNormal(this.heldSide, this.capN);
      if (this.capK > 0) {
        this.capAge += sdt;
        const sitio = this.tmp.copy(this.capOff).multiplyScalar(Math.exp(-this.capAge * 30)).add(this.heldBy.gente.alcance.p);
        // La chapa no vuela a la mano: si la mano todavia va por ella, la espera donde la agarraron.
        if (this.capAge > 0.22 || sitio.distanceTo(this.capPos) < 0.09) this.capK = this.capK < 0.01 ? 0 : this.capK * Math.exp(-sdt * 24);
        this.capPos.lerp(sitio, this.capK);
      }
      const P = this.heldBy.pitch;
      if (P.vuelo > 0) {
        this.capPos.y += P.vuelo;
        this.capN.applyAxisAngle(this.tmp.set(1, 0, 0), P.giro);
      }
      this.chapa.set(this.capPos, this.capN, 0);
      this.chapaProbe.update(this.stage.probes, this.capPos.x, Math.max(0.3, this.capPos.y), this.capPos.z, dt);
      this.chapa.present(this.gfx.camera, this.stage.luzEn(this.capPos), 0.9, 0, dt);
    }
  }

  /** La chapa puesta a mano en la calle, de su tamano de verdad. */
  posaChapa(p: THREE.Vector3, n: THREE.Vector3, giro: number, dt: number): void {
    this.chapa.visible = true;
    this.chapa.set(p, n, giro);
    this.chapaProbe.update(this.stage.probes, p.x, 0.3, p.z, dt);
    this.chapa.cerca = 0.25;
    this.chapa.present(this.gfx.camera, this.stage.luzEn(p), 0, 0, dt);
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
      if (sim!.phase === 'impulso' && tf > -0.7 && (b.rig.state === 'descanso' || b.rig.state === 'recoge')) this.batterReady();
      // El que ya le tiro a esta no se vuelve a armar para la misma chapa.
      if (sim!.phase === 'impulso' || (sim!.phase === 'vuelo' && !sim!.swing)) b.rig.track(sim!.launch.tToPlate - tf - alpha * DT);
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
        this.fx.trailPoint(p, Math.hypot(c.v.x, c.v.y, c.v.z));
      }
      this.chapaProbe.update(this.stage.probes, this.chapa.pos.x, Math.max(0.3, this.chapa.pos.y), this.chapa.pos.z, dt);
      this.chapa.cerca = this.cerca;
      this.chapa.present(cam, this.stage.luzEn(this.chapa.pos), (c.mode === 'air' ? 1.25 + 0.55 * this.faro : 0.9) * (1 - 0.5 * this.cerca), (c.mode === 'air' ? 1 + 1.4 * this.faro : 0.3) * (1 - 0.9 * this.cerca), dt);
    } else if (!this.heldBy) this.chapa.visible = false;

    this.jugada = sim;
  }

  /** Los cuerpos avanzan: el que batea, el que lanza y los que fildean. */
  private mueve(sdt: number): void {
    if (this.batter) this.driveBatter(this.batter, sdt);
    const sim = this.jugada;
    const agarra = (a: Actor, lado: 'L' | 'R'): void => this.hold(a, lado, this.chapa.pos);
    const p = this.pitcher;
    if (p) {
      const f = sim?.fielders.find((x) => x.isPitcher) ?? null;
      // Mientras no le toque la chapa, manda su envio.
      if (f && !this.pFildea && (f.state === 'corre' || f.state === 'ataja' || f.state === 'la_tiene' || f.state === 'falla')) {
        this.pFildea = true;
        this.volteo = 0;
        p.tomar();
        this.filP!.lee();
      }
      if (this.pFildea) {
        this.filP!.paso(f, sim, sdt, agarra);
        if (this.pVuelve && this.filP!.lejos < 0.35) this.pitcherIdle();
      } else {
        this.pitcherMira(p);
        this.drivePitcher(p, sdt);
      }
    }
    this.fielders.forEach((a, i) => this.fil.get(a)?.paso(sim?.fielders[i + 1] ?? null, sim, sdt, agarra));
    this.miradas(sdt);
  }

  /** Nadie mira al vacio: la chapa si esta viva y, si no, a la jugada o al pana de al lado. */
  private miradas(dt: number): void {
    const sim = this.jugada;
    const viva = !!sim && sim.chapa.mode !== 'held' && sim.phase !== 'listo' && (sim.phase !== 'en_juego' || !sim.outcome || sim.outcome.type === 'jonron');
    this.gentio?.mira(viva ? this.chapa.pos : this.batter ? this.batter.root.position : null);
    if (sim?.chapa.mode === 'held') this.gentio?.yaLaTienen();
    for (const a of this.fielders) {
      if (viva) a.lookAt(this.chapa.pos, 0.95);
      else if (this.pitcher && !sim) a.lookAt(this.pitcher.headPoint(this.tmp), 0.85);
      else if (this.batter) a.lookAt(this.batter.headPoint(this.tmp), 0.8);
    }
    if (this.pitcher && this.pitcher.gente.goal > 0 && viva) this.pitcher.lookAt(this.chapa.pos, 0.95);
    if (this.batter && this.batter.gente.goal > 0) {
      if (viva) this.batter.lookAt(this.chapa.pos, 1);
      else if (this.pitcher) this.batter.lookAt(this.pitcher.headPoint(this.tmp), 0.8);
    }
    for (const a of this.bench) {
      if (viva) {
        a.lookAt(this.chapa.pos, 0.95);
        continue;
      }
      let o = this.ojos.get(a);
      if (!o) this.ojos.set(a, (o = { a: null, t: 0 }));
      o.t -= dt;
      if (o.t <= 0) {
        // En la fiesta se mira a los panas y, a ratos, a la camara.
        const otros = this.deFiesta ? [null, null, ...this.bench.slice(0, 4).filter((x) => x !== a)] : [this.pitcher, this.batter, this.batter, ...this.bench.filter((x) => x !== a)];
        o.a = otros[Math.floor(Math.random() * otros.length)];
        o.t = 1.2 + Math.random() * 3.2;
      }
      if (o.a) a.lookAt(o.a.headPoint(this.tmp), 0.85);
      else if (this.deFiesta) a.lookAt(this.tmp.copy(this.gfx.camera.position), 0.75);
    }
  }

  /** Los que fildean hacen algo en su sitio antes de volver a su puesto. */
  fieldReact(i: number, gesto: string, dur = 2.2): void {
    const a = this.fielders[i];
    if (!a || a.gente.corriendo) return;
    this.fil.get(a)?.ocupa(dur);
    this.play(a, gesto, { fade: 0.35 });
  }

  /** Acaba de agarrarla y la camara corta a su cara: arranca con los brazos subiendo. */
  festeja(a: Actor): void {
    a.rig.idle();
    a.pitch.idle();
    a.gente.planta('cheer', null, 'feliz_c', 0.3, 0.8);
    this.fil.get(a)?.ocupa(3);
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

  /** Busca al personaje al que le toca una voz, para moverle la boca. Si se sabe quien fue, es ese. */
  actorForVoice(voice: string, de = ''): Actor | null {
    let otro: Actor | null = null;
    for (const a of this.everyone()) {
      const p = a.root.userData.player as PlayerDef | undefined;
      if (!p || !a.root.visible) continue;
      if (de && p.name === de) return a;
      if (!otro && p.voice === voice) otro = a;
    }
    return otro;
  }

  /** La gente lleva la musica que se oye. `invita` de 0 a 1. */
  musica(golpe: number | null, invita: number): void {
    this.golpeMusica = golpe;
    for (const a of this.everyone()) {
      const r = a.gente.ritmo;
      if (golpe !== null) r.golpe = golpe;
      r.invita = golpe === null ? 0 : this.bench.includes(a) ? invita : invita * 0.6;
    }
  }

  update(dt: number, simScale: number, voiceLevel: number, talker: Actor | null): void {
    const sdt = dt * simScale;
    this.mueve(sdt);
    for (const a of this.actors.values()) {
      if (!a.root.visible) continue;
      const main = a === this.pitcher || a === this.batter || this.fielders.includes(a);
      a.timeScale = main ? simScale : 1;
      a.face.talk = a === talker ? voiceLevel : 0;
      a.desde(a.root.position.distanceTo(this.gfx.camera.position));
      a.update(dt, this.stage.probes);
    }
    this.attach(sdt, dt);
    const C = this.fx.contacto;
    C.empieza();
    for (const a of this.actors.values()) if (a.root.visible) a.pisa(C);
    C.termina();
    this.gavera.update(dt);
    const farol = this.stage.farol;
    if (farol) {
      farol.update(dt);
      farol.aplica(this.gfx.clave as THREE.SpotLight, this.gfx.air!);
    }
    this.vida.update(dt, sdt);
    marcaRitmo(dt, this.golpeMusica);
    // En camara lenta el gentio va con la jugada. Al volver, el baile agarra el golpe otra vez.
    this.gentio?.update(dt * Math.max(0.1, simScale), simScale > 0.75 ? this.golpeMusica : null);
    this.cam.update(dt);
    this.noche.update(dt, this.gfx.camera);
    this.fx.update(sdt, dt, this.gfx.camera);
  }
}
