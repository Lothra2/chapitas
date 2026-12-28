// El partido: quien lanza, quien batea, que camara toca, que se grita y
// cuando. La fisica y las reglas viven en src/sim; aqui se convierten en un
// juego que se ve, se oye y se toca.

import * as THREE from 'three/webgpu';
import type { Gfx } from '../gfx/renderer';
import type { Viewport } from '../core/viewport';
import { Settings, saveSettings } from '../core/settings';
import { Atajada } from './atajada';
import { camino, falta, momento, pista, reloj } from './turno';
import { Suspenso } from './suspenso';
import { Parranda } from './parranda';
import { Intro, TEMA } from './intro';
import { World, TeamDef, Control } from './world';
import { LUGARES, LugarId, abiertos, cantoDe, lugarValido, marcaDe, porConocer, premioBase } from './lugares';
import { UI, DiscoView, Mode, PadRelease, PlanItem, TeamView } from '../ui/ui';
import { AudioEngine } from '../audio/engine';
import { Rocola } from '../audio/rocola';
import { SHOTS, closeUp, golRepetido, Shot } from '../gfx/camera';
import { ponMarcador } from '../gfx/noche';
import type { Actor } from '../gfx/actor';
import { PlaySim, SimEvent, Outcome, defaultFielders, presiente } from '../sim/play';
import { MatchState, newMatch, applyOutcome, batting, fielding, spendPower, inningLabel, RuleEvent } from '../sim/rules';
import { PITCHES, PITCH_BY_ID, PitchCall, strikeWindow } from '../sim/pitches';
import type { Envio } from '../sim/pitcheo';
import { estiloDe } from '../sim/bateo';
import { CUADRA } from '../gfx/pitcher';
import { DIFFICULTY, Difficulty, Memoria, cpuPitch, cpuSwing, humanPitchError, lectura, recuerda } from '../sim/ai';
import { CHAPA_R, DT, FIELD, GRAVITY } from '../sim/field';
import { Rng, mixSeed } from '../sim/rng';
import { HANDS, SWEET, type SwingInput } from '../sim/swing';
import type { NetSession, NetMsg } from '../net/session';

type Phase = 'intro' | 'menu' | 'espera' | 'apunta' | 'impulso' | 'vivo' | 'muestra' | 'final';

interface Timer {
  t: number;
  fn: () => void;
}

const WIN = strikeWindow();

function teamsFor(mode: Mode | 'demo', localHome: boolean, lugar: LugarId): [TeamDef, TeamDef] {
  let c0: Control = 'cpu';
  let c1: Control = 'human';
  if (mode === 'dos') {
    c0 = 'human';
    c1 = 'human2';
  } else if (mode === 'online') {
    c0 = localHome ? 'remote' : 'human';
    c1 = localHome ? 'human' : 'remote';
  } else if (mode === 'demo') {
    c0 = 'cpu';
    c1 = 'cpu';
  }
  // Los del lugar baten de primero: llegaron antes.
  const locales: TeamDef = { ...LUGARES[lugar].rival, control: c0 };
  const panas: TeamDef = {
    name: 'Los Panas',
    short: 'Panas',
    css: '#f2b233',
    top: 0xe9b23a,
    control: c1,
    roster: [
      { name: 'El Jefe', char: 'yo', voice: 'pana1' },
      { name: 'Goleo', char: 'goleo', voice: 'pana2' },
      { name: 'Gian', char: 'gian', voice: 'pana3', pantalon: 0xc4c9d2 },
      { name: 'El Catire', char: 'chamo', voice: 'pana1', piel: [1.36, 1.34, 1.32], cabeza: [0.975, 1.02, 1] },
    ],
  };
  return [locales, panas];
}

export class Game {
  phase: Phase = 'menu';
  mode: Mode | 'demo' = 'demo';
  private bateaDemo = 0;
  private motoEn = 0;
  /** Los equipos ya cambiaron de puesto y falta decir quien viene. */
  private porPresentar = false;
  private teams: [TeamDef, TeamDef] = teamsFor('demo', true, 'lasminas');
  match: MatchState = newMatch();
  private diff: Difficulty = DIFFICULTY.normal;
  private rng = new Rng(1);
  private seed = 1;
  private sim: PlaySim | null = null;
  private acc = 0;
  private simScale = 1;
  private hitStop = 0;
  private evIdx = 0;
  private clock = 0;
  /** Hasta cuando esta sonando la alarma de un carro. */
  private alarma = 0;
  private timers: Timer[] = [];
  private paused = false;
  private view: 'pitcher' | 'batter' = 'batter';
  private sideKey = '';
  private lastPitchId: string | undefined;
  /** Con que viene trabajando el pitcher al bateador de la maquina, y como le cae este pitcheo. */
  private memoria: Memoria | null = null;
  private lee = { error: 1, ritmo: 0 };
  private pitchNo = 0;
  // pitcheo humano
  private selected = 'goldo';
  private aim = { u: 0, v: 0 };
  private pull = 0;
  private side = 0;
  private ring = 0;
  private ringDir = 1;
  private keyPull = false;
  /** El envio que el jugador esta armando con el dedo. */
  private envio: Envio | null = null;
  private tipsPitch = 0;
  private tipsBat = 0;
  // bateo humano
  private pci = { x: WIN.cx, y: WIN.cy };
  private pciPulse = 0;
  private pxPerM = 300;
  private swung = false;
  private swingTick = -1;
  // dos en un telefono
  private plan: PlanItem[] = [];
  private planAt = 0;
  // en linea
  private net: NetSession | null = null;
  private netPending: { call: PitchCall; clipAt: number } | null = null;
  private netResult: NetMsg | null = null;
  private netSwing: SwingInput | null = null;
  private awaitingResult = false;
  /** Hasta que pitcheo esta listo el otro para batear. */
  private netListo = 0;
  /** En linea, si se batea en camara lenta: lo escogio quien abrio la sala. */
  private netLenta = true;
  private lentoOido = false;
  /** La mira del bateador esta puesta por donde viene la chapa. */
  private puesta = false;
  /** A que paso iba el reloj cuando toco BATEA. */
  private swingPaso = 1;
  /** Ida y vuelta de la senal, en segundos. */
  private rtt = 0.35;
  /** Cuando salio el ultimo pitcheo mio hacia el otro, en el reloj de verdad. */
  private netSalio = 0;
  /** Lo de agarrarla viva. En linea, hasta que paso se sabe lo que hizo la mano del otro. */
  private ata!: Atajada;
  private susp!: Suspenso;
  private parranda!: Parranda;
  private intro: Intro | null = null;
  private manoHasta = Infinity;
  /** En linea lo escoge quien abre la sala, y vale para los dos. */
  private netMano = false;
  /** Cuantas seguidas dejo pasar sin mover el dedo. */
  private sinMover = 0;
  private manoVa = 0;
  private manoT = 0;
  private keys = new Set<string>();
  // la repeticion
  private ultima: { sim: PlaySim; envio: Envio } | null = null;
  /** `tc` es el instante del golpe y `tp` el del premio, si le dio a algo. */
  /** Primer plano de alguien que se mueve: la camara lo acompana, con calma. */
  private retrato: { a: Actor; toma: Shot; facing: number; lado: number } | null = null;
  private repe: { tc: number; tp: number; cerca: Shot | null; tras: number; parte: 0 | 1 | 2 | 3; aviso: boolean; sale: boolean; luego: () => void } | null = null;
  // el sonido de la calle
  private dicho = new Map<string, number>();
  private charlaEn = 0;
  private brava = false;
  private calla = 0;
  private tmpV = new THREE.Vector3();
  private tmpV2 = new THREE.Vector3();
  private cabeza = new THREE.Vector3();
  debug = false;
  /** El jugador cambio la calidad o el motor a mano. */
  onMotor: (() => void) | null = null;
  private world!: World;
  /** Arma otro lugar. Lo pone quien sabe de rutas y de la pantalla de carga. */
  cargaLugar: ((id: LugarId, antes: World) => Promise<World>) | null = null;
  /** En plena mudanza no se mueve ni se dibuja nada. */
  mudando = false;
  readonly rocola: Rocola;

  constructor(
    private gfx: Gfx,
    world: World,
    private ui: UI,
    private audio: AudioEngine,
    private vp: Viewport,
    private settings: Settings,
  ) {
    ui.onPause = () => this.pause();
    ui.onAnyTap = (suelto) => {
      audio.unlock(suelto);
      if (!suelto && this.repe && !this.paused) this.finRepe();
    };
    ui.onSound = (n) => audio.sfx(n);
    window.addEventListener('keydown', (e) => this.onKey(e, true));
    window.addEventListener('keyup', (e) => this.onKey(e, false));
    const seFue = (fuera: boolean): void => {
      if (fuera && this.phase !== 'menu' && this.phase !== 'intro' && this.phase !== 'final' && this.mode !== 'online') this.pause();
      if (fuera) audio.salir();
      else audio.volver();
    };
    document.addEventListener('visibilitychange', () => seFue(document.hidden));
    window.addEventListener('pagehide', () => seFue(true));
    window.addEventListener('pageshow', () => seFue(document.hidden));
    this.rocola = new Rocola(audio);
    this.rocola.emisora = settings.emisora;
    this.rocola.alCambiar = (c) => {
      this.dileCual();
      ui.repintaRocola?.();
      // En el menu ya se lee abajo. Jugando sale la tarjetica.
      if (this.phase !== 'menu' && !ui.sheetOpen) ui.suena(c);
    };
    this.rocola.alMover = () => ui.pintaDisco();
    ui.disco = () => this.discoAhora();
    this.montaMundo(world);
    this.applyVolumes();
  }

  /** El juego escucha lo que pasa en la calle: pasos, palos, guacamayas. */
  private montaMundo(world: World): void {
    this.world = world;
    this.ata = new Atajada(world, this.vp);
    this.susp?.apaga();
    this.susp = new Suspenso(this.gfx, this.audio, this.ui, world);
    this.parranda?.calla();
    this.parranda = new Parranda(this.audio, world, this.gfx.camera.position, (p) => this.lado(p));
    this.parranda.llega((Math.random() * 1e9) | 0);
    world.alPasarGuacamayas = () => this.audio.sfx('guacamayas', { gain: 0.55, pan: Math.random() * 0.8 - 0.4, wet: 0.2, delay: 0.4 + Math.random() });
    world.alCrujir = (p) => {
      const k = Math.min(1, 9 / Math.max(6, this.gfx.camera.position.distanceTo(p)));
      this.audio.sfx('balancin_cruje', { gain: k * (this.phase === 'vivo' ? 0.5 : 0.85), pan: this.lado(p), rate: 0.92 + Math.random() * 0.14, wet: 0.35 });
    };
    world.onPaso = (p, f) => {
      const d = this.gfx.camera.position.distanceTo(p);
      const k = (0.12 + 0.5 * f) * Math.min(1, 5 / Math.max(2, d));
      if (k > 0.03) this.audio.sfx('zapatos', { gain: k, pan: this.lado(p), rate: 0.94 + 0.12 * Math.random(), wet: 0.12 });
    };
    world.onStick = (what, k) => {
      const g = this.phase === 'menu' ? 0.3 : this.phase === 'intro' ? 0.45 : 1;
      if (what === 'piso') this.audio.sfx(this.audio.has('palo_piso') ? 'palo_piso' : 'hit_weak', { gain: k * g });
      else if (this.audio.has('palo_toque')) this.audio.sfx('palo_toque', { gain: k * g });
    };
  }

  /** Se va con todo el mundo a jugar a otro lugar. */
  private async muda(id: LugarId): Promise<void> {
    if (!this.cargaLugar || this.mudando) return;
    this.mudando = true;
    this.susp.apaga();
    this.clearTimers();
    this.sim = null;
    this.envio = null;
    this.cortaRepe();
    this.ui.menuHide();
    this.ui.closeSheet();
    this.ui.hudShow(false);
    this.ui.controlsHide();
    void this.audio.ambience(null);
    this.parranda.calla();
    try {
      this.montaMundo(await this.cargaLugar(id, this.world));
    } finally {
      this.sideKey = '';
      this.mudando = false;
    }
  }

  // ------------------------------------------------------------- utilidades

  private at(delay: number, fn: () => void): void {
    this.timers.push({ t: this.clock + delay, fn });
  }

  private clearTimers(): void {
    this.timers.length = 0;
    this.retrato = null;
    this.ui.cortina.olvida();
  }

  /**
   * Pasa la cortina de la chapa y hace el cambio cuando no se ve nada. Con `ya` la pantalla
   * amanece tapada: lo que viene despues de tocar un boton no puede esperar.
   */
  private cortina(cambio: (() => void) | null, ya = false): void {
    this.audio.sfx('barrido', { gain: ya ? 0.3 : 0.5, offset: ya ? 0.3 : 0 });
    this.ui.cortina.pasa(cambio, ya);
  }

  private applyVolumes(): void {
    this.audio.setVolumes(this.settings.music, this.settings.sfx, this.settings.voices);
  }

  private get batTeam(): 0 | 1 {
    return batting(this.match);
  }

  private get fldTeam(): 0 | 1 {
    return fielding(this.match);
  }

  private isLocalHuman(c: Control): boolean {
    return c === 'human' || c === 'human2';
  }

  /** El equipo del jugador local, para decidir si una jugada es buena o mala noticia. */
  private get myTeam(): 0 | 1 | -1 {
    if (this.mode === 'cpu') return 1;
    if (this.mode === 'online') return this.teams[1].control === 'human' ? 1 : 0;
    return -1;
  }

  private views(): [TeamView, TeamView] {
    return [
      { name: this.teams[0].name, short: this.teams[0].short, color: this.teams[0].css },
      { name: this.teams[1].name, short: this.teams[1].short, color: this.teams[1].css },
    ];
  }

  private updateHud(): void {
    const pt = this.myTeam === -1 ? this.fldTeam : (this.myTeam as 0 | 1);
    this.ui.hudUpdate(this.match, this.views(), pt, this.myTeam === -1 ? 'poder ' + this.teams[pt].short : 'poder');
    ponMarcador(this.match.score[1], this.match.score[0], this.match.inning);
  }

  private voice(key: string, speaker?: string): void {
    void this.audio.voice(key, { speaker });
  }

  /** Grito de uno de los del equipo: se lo pone en la boca a quien le toque. */
  private shout(keys: string[], team: 0 | 1, gain = 1): void {
    const libres = keys.filter((k) => this.audio.hasVoice(k) && this.clock - (this.dicho.get(k) ?? -99) > 14);
    // Lo que se acaba de gritar descansa: nadie repite el mismo chiste dos veces seguidas.
    if (!libres.length) return;
    const k = libres[Math.floor(Math.random() * libres.length)];
    this.dicho.set(k, this.clock);
    const roster = this.teams[team].roster;
    const who = roster[Math.floor(Math.random() * roster.length)];
    void this.audio.voice(k, { speaker: who.voice, de: who.name, gain });
  }

  /** Si el turno se alarga, la gente se impacienta y suelta lo suyo. */
  private charla(): void {
    if (this.phase !== 'apunta' && this.phase !== 'espera') return;
    if (this.clock > this.motoEn) {
      // Por la otra calle pasa una moto. Detras de Petroleo no hay otra calle.
      if (this.motoEn && this.world.lugar !== 'ucv') this.audio.sfx('moto_pasa', { gain: 0.32, pan: Math.random() < 0.5 ? -0.5 : 0.5, wet: 0.3, rate: 0.95 + Math.random() * 0.1 });
      this.motoEn = this.clock + 50 + Math.random() * 60;
    }
    if (this.clock < this.charlaEn) return;
    this.charlaEn = this.clock + 9 + Math.random() * 8;
    const m = this.match;
    if (this.phase === 'apunta') this.shout(['tirala', 'dale', 'fria', ...this.convida().slice(0, 1), ...(this.world.lugar === 'honor' ? ['hay_juego'] : this.world.lugar === 'parroquia' ? ['llegaron_frias'] : [])], this.batTeam, 0.8);
    else if (m.strikes === 2) this.shout(['dale', 'tomate_otra', 'canoa'], this.fldTeam, 0.8);
    else this.shout(['batea', 'dale', 'fria', 'champedro'], this.batTeam, 0.8);
  }

  /** Le dieron a un carro y el dueno esta ahi. No reclama por cada golpe. */
  private elDueno(): void {
    if (this.clock - (this.dicho.get('mi_carro') ?? -99) > 45) this.shout(['mi_carro'], 0);
  }

  /** A donde se convida despues: nadie invita al sitio donde ya esta parado. */
  private convida(): string[] {
    const aqui = this.world.lugar;
    return [aqui === 'parroquia' ? '' : 'parroquia', aqui === 'honor' ? '' : 'cancha_honor'].filter(Boolean);
  }

  /** De que lado de la pantalla queda un punto del mundo. */
  private lado(p: { x: number; y: number; z: number }): number {
    const v = this.tmpV2.set(p.x, p.y, p.z).applyMatrix4(this.gfx.camera.matrixWorldInverse);
    return v.x / Math.max(1.5, Math.hypot(v.x, v.z));
  }

  /** La musica del turno: la cancion sigue, y se apaga cuando se juega el partido. */
  private ponerMusica(): void {
    const m = this.match;
    const dif = Math.abs(m.score[0] - m.score[1]);
    const llenas = m.bases[0] && m.bases[1] && m.bases[2];
    this.brava = m.outs === 2 && ((m.inning >= m.cfg.innings && dif <= 2) || llenas);
    this.rocola.turno(this.brava);
  }

  /** Palmas de la gente, desparejas como son de verdad. */
  private palmas(n: number, desde = 0): void {
    for (let i = 0; i < n; i++) this.audio.sfx('palma', { gain: 0.35 + Math.random() * 0.3, pan: Math.random() * 1.4 - 0.7, delay: desde + i * 0.13 + Math.random() * 0.16 });
  }

  // ----------------------------------------------------------------- intro

  /** Detras de la pantalla de carga: la gente en su sitio y el batazo escogido, esperando el primer toque. */
  alistaIntro(): void {
    this.phase = 'intro';
    this.mode = 'demo';
    this.clearTimers();
    this.sim = null;
    this.ui.hudShow(false);
    this.ui.controlsHide();
    this.world.reticles.group.visible = false;
    // Batean Los Panas, y de primero El Jefe.
    this.teams = teamsFor('demo', true, this.world.lugar);
    this.match = newMatch({ innings: 9 });
    this.match.half = 1;
    this.sideKey = '';
    this.setSides(true);
    this.intro = new Intro(this.gfx, this.audio, this.ui, this.world, () => {
      this.intro = null;
      this.simScale = 1;
      this.rocola.presenta();
      this.showMenu();
      this.world.cam.go(SHOTS.menu, 0);
    });
    this.intro.prepara();
    this.audio.alista(TEMA);
  }

  /** Primer toque. La primera vez se ve completo, despues entra directo al batazo. */
  arrancaIntro(completo: boolean): void {
    if (!this.intro) return this.showMenu();
    this.audio.unlock();
    this.audio.preload(
      ['chapa_gira', 'cine_golpe', 'vidrio', 'gente_grito', 'cine_brillo', 'latido', 'barrido', 'cine_subida', 'lanzamiento', 'lento_entra', 'lento_sale', 'pasa_chapa', 'swing_fuerte', 'hit_clean', 'gente_uf', 'gente_aplauso'],
      ['epa_chamo'],
    );
    void this.audio.ambience(LUGARES[this.world.lugar].ambiente);
    this.intro.arranca(completo);
  }

  /** Desde los ajustes: otra vez, completo. */
  verIntro(): void {
    if (this.phase !== 'menu') return;
    this.ui.quitaMenu();
    this.rocola.calla(0.3);
    this.alistaIntro();
    this.arrancaIntro(true);
  }

  // ------------------------------------------------------------------ menu

  showMenu(): void {
    if (this.mode === 'online' && !this.match.over) this.net?.send({ t: 'bye' });
    // Del partido al menu cambia todo el mundo de sitio.
    const corte = this.phase !== 'menu' && this.phase !== 'intro';
    this.phase = 'menu';
    this.mode = 'demo';
    this.clearTimers();
    this.sim = null;
    this.cortaRepe();
    this.susp.apaga();
    this.net?.close();
    this.net = null;
    this.ui.hudShow(false);
    this.ui.controlsHide();
    this.world.reticles.group.visible = false;
    this.world.cam.stopTrack();
    this.world.cam.go(SHOTS.menu, corte ? 0 : 1.4);
    if (corte) this.cortina(null, true);
    this.audio.tension(0);
    // En un lugar recien abierto lo primero que suena es su cancion. En los demas, el tema del juego.
    const aqui = LUGARES[this.world.lugar];
    this.rocola.menu(porConocer(aqui, this.settings.conoce) ? aqui.cancion : undefined);
    void this.audio.ambience(LUGARES[this.world.lugar].ambiente);
    // De fondo, un partido de la maquina contra si misma.
    this.teams = teamsFor('demo', true, this.world.lugar);
    this.bateaDemo = Math.floor(Math.random() * this.teams[0].roster.length);
    this.match = this.partidoDemo();
    this.seed = (Math.random() * 1e9) | 0;
    this.rng = new Rng(this.seed);
    this.diff = DIFFICULTY.normal;
    this.sideKey = '';
    this.setSides();
    this.at(2.5, () => this.demoPitch());
    const l = LUGARES[this.world.lugar];
    this.ui.menu({
      donde: `${l.nombre} · ${l.hora}`,
      onPlay: () => this.elegir('cpu'),
      onTwo: () => this.elegir('dos'),
      onOnline: () => this.openLobby(),
      onHow: () => this.ui.how(() => this.ui.closeSheet()),
      onSettings: () => this.openSettings(),
      onRocola: () => this.abreRocola(() => this.ui.closeSheet()),
      onSiguiente: () => this.rocola.siguiente(),
    });
    this.dileCual();
  }

  // ---------------------------------------------------------------- rocola

  /** En el menu se ve que esta puesto. */
  private dileCual(): void {
    const sin = this.rocola.emisora === 'nada' || this.rocola.emisora === 'pistas';
    this.ui.cual(sin ? null : this.rocola.actual, this.rocola.emisora === 'nada');
  }

  /** El reproductor de la pantalla del juego: cada emisora es un disco. */
  private discoAhora(): DiscoView {
    const r = this.rocola;
    const sin = r.sinCanciones;
    const guarda = (fn: () => void) => () => {
      fn();
      this.settings.emisora = r.emisora;
      saveSettings(this.settings);
    };
    return {
      actual: sin ? null : r.actual,
      disco: r.emisoras.find((e) => e.id === r.emisora) ?? r.emisoras[0],
      pista: sin ? 0 : r.deEmisora(r.emisora).findIndex((c) => c.id === r.actual?.id) + 1,
      sonando: r.sonando,
      leyendo: r.sonando && this.audio.leyendo,
      anterior: guarda(() => r.anterior()),
      pausa: guarda(() => r.pausa()),
      siguiente: guarda(() => r.siguiente()),
      otroDisco: guarda(() => r.otroDisco()),
      lista: () => {
        this.ui.cierraDisco();
        if (this.mode === 'online') return this.abreRocola(() => this.ui.closeSheet());
        this.paused = true;
        this.audio.tension(0);
        this.abreRocola(() => this.resume());
      },
    };
  }

  private abreRocola(alCerrar: () => void): void {
    const r = this.rocola;
    this.audio.tension(0);
    r.escoge(true);
    this.ui.rocola(
      () => ({
        emisoras: r.emisoras,
        emisora: r.emisora,
        canciones: r.canciones,
        actual: r.actual,
        pon: (id) => {
          r.pon(id);
          this.settings.emisora = r.emisora;
          saveSettings(this.settings);
          this.dileCual();
        },
        toca: (id) => {
          r.toca(id);
          this.settings.emisora = r.emisora;
          saveSettings(this.settings);
          this.dileCual();
        },
        siguiente: () => r.siguiente(),
      }),
      () => {
        r.escoge(false);
        alCerrar();
      },
    );
  }

  /** Primero donde, despues con que reglas. Con un solo lugar abierto se va directo a las reglas. */
  private elegir(modo: Mode, fin: (s: Settings) => void = (s) => this.start(modo, s), atras: () => void = () => this.ui.closeSheet()): void {
    const sitios = abiertos();
    const reglas = (): void => this.ui.setup(modo, this.settings, fin, sitios.length > 1 ? donde : atras);
    const donde = (): void =>
      this.ui.lugares(
        sitios,
        this.settings.lugar,
        this.settings.conoce,
        (id) => {
          this.settings.lugar = id;
          reglas();
        },
        atras,
      );
    if (sitios.length > 1) donde();
    else reglas();
  }

  private guardaAjustes(s: Settings): void {
    if (s.tier !== this.settings.tier || s.motor !== this.settings.motor) this.onMotor?.();
    Object.assign(this.settings, s);
    saveSettings(this.settings);
    this.applyVolumes();
  }

  private openSettings(): void {
    this.ui.settings(
      this.settings,
      (s) => this.guardaAjustes(s),
      () => this.ui.closeSheet(),
      this.ficha(),
      () => this.verIntro(),
    );
  }

  /** Batea siempre el mismo hasta que se vuelva al menu: ahi atras nadie cambia de puesto. */
  private partidoDemo(): MatchState {
    const m = newMatch({ innings: 9 });
    m.order[0] = this.bateaDemo;
    return m;
  }

  private demoPitch(): void {
    if (this.phase !== 'menu') return;
    this.match = this.partidoDemo();
    this.setSides();
    const call = cpuPitch(this.match, this.diff, this.rng, this.lastPitchId);
    this.startPitch(call, 0, true);
  }

  // --------------------------------------------------------------- arranque

  start(mode: Mode, s: Settings, opts: { seed?: number; localHome?: boolean; net?: NetSession } = {}): void {
    // En linea mandan las reglas de quien abrio la sala: no se guardan como mias.
    if (mode !== 'online') {
      Object.assign(this.settings, s);
      saveSettings(this.settings);
    }
    this.audio.unlock();
    // Si se esta probando un lugar en obra no se mueve de ahi.
    const lugar = LUGARES[this.world.lugar].listo ? lugarValido(s.lugar) : this.world.lugar;
    if (lugar !== this.world.lugar && this.cargaLugar) {
      void this.muda(lugar).then(() => this.start(mode, { ...s, lugar: this.world.lugar }, opts));
      return;
    }
    const marca = marcaDe(LUGARES[lugar]);
    if (!this.settings.conoce.includes(marca)) {
      this.settings.conoce.push(marca);
      saveSettings(this.settings);
    }
    const premios = Object.keys(LUGARES[lugar].premios).map((k) => 'premio_' + k).filter((k) => this.audio.has(k));
    const calle = lugar === 'parroquia' ? ['risa', 'brindis_salud', 'brindis_dentro', 'destapa', 'lata', 'lata_aplasta', 'hielo'] : [];
    const suyos = lugar === 'parroquia' ? ['en_la_maleta', 'corneta', 'mi_carro', 'llegaron_frias'] : lugar === 'honor' ? ['golazo', 'prendieron'] : lugar === 'lasminas' ? ['mi_carro'] : [];
    this.audio.preload(
      [...premios, 'swing', 'swing_fuerte', 'hit_clean', 'hit_weak', 'hit_foul', 'chapa_gavera', 'chapa_gavera_borde', 'chapa_piso', 'lanzamiento', 'chapa_pared', 'chapa_techo', 'chapa_carro', 'atrapada', 'fildeada', 'zapatos', 'palo_piso', 'palma', 'poder_carga', 'barrido', 'vidrio', 'papelillo', 'corneta', 'cine_reves', ...calle],
      ['play', 'strike', 'bola', 'foul', 'ponche', 'out', 'hit', 'jonron', 'epa_chamo', 'batazo', 'llego_goleo', 'viene_gian', 'tomate_otra', 'chupalo', 'champedro', 'guille', 'si_lloras', 'gasbarri', ...suyos],
      ['sting_playball', 'sting_hit', 'sting_out', 'sting_ponche', 'sting_jonron'],
    );
    this.mode = mode;
    this.net = opts.net ?? null;
    this.netPending = null;
    this.netMano = s.atajar === 'mano';
    this.netLenta = s.lenta;
    this.netListo = 0;
    this.rtt = 0.35;
    this.teams = teamsFor(mode, opts.localHome ?? true, this.world.lugar);
    this.diff = mode === 'cpu' ? DIFFICULTY[this.settings.difficulty] : DIFFICULTY.normal;
    this.match = newMatch({ innings: s.innings, foulPoncha: s.foulPoncha });
    this.seed = opts.seed ?? (Math.random() * 1e9) | 0;
    this.rng = new Rng(this.seed);
    this.world.llegaGente(this.seed);
    this.parranda.llega(this.seed);
    this.clearTimers();
    this.sim = null;
    this.cortaRepe();
    this.susp.apaga();
    this.sideKey = '';
    this.pitchNo = 0;
    this.plan = [];
    this.lastPitchId = undefined;
    this.memoria = null;
    this.ui.menuHide();
    this.ui.closeSheet();
    this.ui.hudShow(true);
    this.phase = 'muestra';
    this.porPresentar = false;
    this.setSides(true);
    this.view = this.vistaQueToca();
    this.world.cam.go(this.vistaGeneral(), 0);
    this.cortina(null, true);
    this.updateHud();
    this.audio.tension(0);
    this.dicho.clear();
    void this.audio.ambience(LUGARES[this.world.lugar].ambiente);
    // La cancion se va para el carro mientras presentan, y vuelve con el primer turno.
    this.rocola.empieza(LUGARES[this.world.lugar].cancion);
    // El redoble cae en 2.4 s: ahi entran el letrero, la voz y la camara.
    this.audio.sting('sting_playball');
    this.ui.callout(this.teams[0].name, 'contra ' + this.teams[1].name, 2100);
    this.at(0.7, () => this.shout(this.world.lugar === 'honor' ? ['prendieron'] : ['epa_chamo', 'champedro'], 1));
    this.at(2.4, () => {
      this.ui.banner('¡Play ball!', { size: 'grande', ms: 1500 });
      this.voice('play', 'narrador');
      this.world.cam.impact(0.3);
    });
    this.at(3.3, () => this.ponerMusica());
    // Un respiro mirando el barrio y despues la camara baja hasta el juego.
    this.at(0.5, () => this.world.cam.go(this.shotForView(), 2.6));
    this.at(3.7, () => {
      this.presenta(true);
      this.nextPitch();
    });
    // Lo que el otro mando mientras aqui se armaba la calle entra ahora.
    const net = opts.net;
    if (net) {
      net.escucha((msg) => this.onNet(msg));
      if (!net.viva) this.at(0.1, () => this.seFue('Tu pana se desconectó antes de empezar.'));
    }
  }

  /** Desde donde le toca ver al que tiene el aparato. */
  private vistaQueToca(): 'pitcher' | 'batter' {
    if (this.mode !== 'cpu' && this.mode !== 'online') return 'batter';
    return this.teams[this.fldTeam].control === 'human' ? 'pitcher' : 'batter';
  }

  /** La toma abierta: el valle si toca pitchear, la calle si toca batear. */
  private vistaGeneral(): Shot {
    return this.vistaQueToca() === 'pitcher' ? SHOTS.valle : SHOTS.general;
  }

  private pitcherIdx(team: 0 | 1): number {
    return Math.floor((this.match.inning - 1) / 2) % this.teams[team].roster.length;
  }

  /** Quien le batea a quien: mientras no cambie, cada uno sigue en su puesto. */
  private get llaveLados(): string {
    return `${this.match.inning}:${this.match.half}:${this.match.order[this.batTeam]}`;
  }

  private setSides(callado = false): void {
    const m = this.match;
    const bat = this.batTeam;
    const key = this.llaveLados;
    if (key === this.sideKey) return;
    const newHalf = key.split(':').slice(0, 2).join(':') !== this.sideKey.split(':').slice(0, 2).join(':');
    this.sideKey = key;
    this.world.setSides(this.teams, bat, m.order[bat], this.pitcherIdx(this.fldTeam));
    // El que entra algo vio desde la acera, pero no todo.
    if (this.memoria) this.memoria.seguidas = Math.min(1, this.memoria.seguidas);
    if (newHalf) this.memoria = null;
    this.plan = [];
    this.planAt = 0;
    if (this.phase !== 'menu' && !callado) this.presenta(newHalf);
  }

  /** Dice quien viene a batear, y la cuadra lo recibe. */
  private presenta(entrada: boolean): void {
    const bat = this.batTeam;
    const who = this.teams[bat].roster[this.match.order[bat] % this.teams[bat].roster.length];
    this.ui.callout('Al bate: ' + who.name, this.teams[bat].short, 2000);
    if (/goleo/i.test(who.name)) this.shout(['llego_goleo'], bat);
    else if (/gian/i.test(who.name)) this.shout(['viene_gian'], bat);
    else if (entrada) this.shout(['epa_chamo', 'champedro', 'dale', 'batea'], bat);
  }

  private shotForView(): Shot {
    return this.view === 'pitcher' ? SHOTS.pitcher : SHOTS.bateador;
  }

  // ---------------------------------------------------------- cada pitcheo

  private nextPitch(): void {
    if (this.phase === 'menu') return;
    if (this.match.over) return this.finish();
    // Viene otro bateador: cambian de puesto detras de la cortina.
    if (this.llaveLados !== this.sideKey && !this.ui.cortina.tapada) return this.cortina(() => this.nextPitch());
    const m = this.match;
    const nuevo = this.llaveLados !== this.sideKey || this.ui.cortina.tapada;
    this.setSides();
    if (this.porPresentar) this.presenta(true);
    this.porPresentar = false;
    this.sim = null;
    this.retrato = null;
    this.evIdx = 0;
    this.acc = 0;
    this.simScale = 1;
    this.swung = false;
    this.swingTick = -1;
    this.netSwing = null;
    this.netResult = null;
    this.awaitingResult = false;
    const w = this.world;
    w.clearRattle();
    const vuelta = w.pitcherIdle();
    w.batterIdle();
    w.fx.trailStop();
    w.fx.setMarker(null);
    w.cam.stopTrack();
    w.cam.setPush(0);
    this.gfx.post.focusFx.value = 0;
    this.audio.tension(0.25);
    this.susp.nuevo(m);
    if (m.balls === 0 && m.strikes === 0 && this.pitchNo > 0) this.ponerMusica();
    this.charlaEn = this.clock + 6 + Math.random() * 5;
    this.updateHud();

    const pc = this.teams[this.fldTeam].control;
    const bc = this.teams[this.batTeam].control;
    this.view = this.vistaQueToca();
    // Lo primero que se ve al abrirse es el que viene a batear, y de ahi a la vista de siempre.
    if (nuevo) w.cam.go(this.view === 'pitcher' ? SHOTS.pitcher : SHOTS.bateadorCara, 0);
    this.pci.x = WIN.cx;
    this.pci.y = WIN.cy;
    if (bc === 'human') this.net?.send({ t: 'listo', n: this.pitchNo + 1 });

    if (this.mode === 'dos') return this.nextPitchTwo(vuelta);

    if (pc === 'human') {
      this.enterAim();
    } else {
      this.phase = 'espera';
      w.cam.go(SHOTS.bateador, 0.9);
      // En los grandes, primero se miran a los ojos.
      const duelo = pc === 'cpu' && !this.ui.discoAbierto ? this.susp.duelo(m, Math.max(0.25, vuelta)) : 0;
      if (duelo) {
        this.ui.controlsHide();
        w.reticles.group.visible = false;
        this.at(duelo, () => this.enterBat());
      } else if (this.isLocalHuman(bc)) this.enterBat();
      if (pc === 'cpu') {
        const call = cpuPitch(m, this.diff, this.rng, this.lastPitchId);
        // Si estas cambiando el disco, el pitcher te espera.
        const lanza = (): void => (this.ui.discoAbierto && this.mode === 'cpu' ? this.at(0.4, lanza) : this.startPitch(call, 0));
        this.at(Math.max(vuelta, this.rng.range(1.2, 2.2), duelo && duelo + 0.9), lanza);
      } else if (this.netPending) {
        const p = this.netPending;
        this.netPending = null;
        this.at(0.4, () => this.startPitch(p.call, p.clipAt));
      } else {
        this.ui.tip('Tu pana está escogiendo el pitcheo');
      }
    }
  }

  private nextPitchTwo(vuelta: number): void {
    const w = this.world;
    // Si el pitcher fue a buscar la chapa, se le espera.
    const llega = this.clock + vuelta;
    const fld = this.fldTeam;
    const bat = this.batTeam;
    const pitcherName = this.teams[fld].name;
    const batterName = this.teams[bat].name;
    this.phase = 'espera';
    w.cam.go(SHOTS.bateador, 0.9);
    const go = () => {
      this.enterBat();
      const lanza = (): void => (this.ui.discoAbierto ? this.at(0.4, lanza) : this.throwPlanned());
      this.at(Math.max(1.3, llega - this.clock), lanza);
    };
    if (this.plan.length === 0) {
      this.ui.controlsHide();
      w.reticles.group.visible = false;
      const openPlanner = () =>
        this.ui.planner({
          pitches: PITCHES,
          power: this.match.power[fld],
          who: pitcherName,
          batter: batterName,
          max: 5,
          onDone: (plan) => {
            this.plan = plan;
            this.planAt = 0;
            this.ui.notice('Pásale el teléfono', `Ahora batea ${batterName}. Cuando lo tengas en la mano, dale.`, 'Listo', () => {
              this.ui.closeSheet();
              go();
            });
          },
        });
      this.ui.notice('Le toca pitchear a ' + pitcherName, `${batterName}: suelta el teléfono y no mires.`, 'Soy el pitcher', openPlanner);
    } else go();
  }

  private throwPlanned(): void {
    if (this.phase !== 'espera' || this.plan.length === 0) return;
    const it = this.plan[this.planAt % this.plan.length];
    this.planAt++;
    let def = PITCH_BY_ID[it.pitchId];
    if (def.cost > this.match.power[this.fldTeam]) def = PITCH_BY_ID['guajiro'];
    const k = 0.2 * def.wild * (0.55 + it.effort * 0.6);
    const call: PitchCall = {
      pitchId: def.id,
      aimU: it.u,
      aimV: it.v,
      effort: it.effort,
      errU: this.rng.gauss() * k,
      errV: this.rng.gauss() * k,
      errSpeed: this.rng.gauss() * 0.012,
      seed: mixSeed(this.seed, ++this.pitchNo),
    };
    this.pitchNo--;
    this.startPitch(call, 0);
  }

  // ------------------------------------------------------- pitcheo humano

  private enterAim(): void {
    const w = this.world;
    this.phase = 'apunta';
    this.pull = 0;
    this.ring = 0;
    this.ringDir = 1;
    if (PITCH_BY_ID[this.selected].cost > this.match.power[this.fldTeam]) this.selected = 'guajiro';
    w.cam.go(SHOTS.apuntar, 0.8);
    w.reticles.group.visible = true;
    w.reticles.zone.visible = false;
    w.reticles.pci.visible = false;
    w.reticles.hint.visible = false;
    w.reticles.aim.visible = true;
    this.poneMira();
    this.ui.pitchUI({
      pitches: PITCHES,
      power: this.match.power[this.fldTeam],
      selected: this.selected,
      leida: this.teams[this.batTeam].control === 'cpu' && this.memoria && this.memoria.seguidas >= 2 ? this.memoria.id : null,
      onSelect: (id) => {
        this.selected = id;
        this.audio.sfx('ui_elegir');
        this.ui.callout(PITCH_BY_ID[id].name, PITCH_BY_ID[id].blurb, 2200);
      },
      onAim: (dx, dy) => this.moveAim(dx, dy),
      onPadDown: () => this.padDown(),
      onPadMove: (p, s) => {
        this.pull = p;
        this.side = s;
        this.poneMira();
      },
      onPadUp: (r) => this.padUp(r),
    });
    if (this.tipsPitch < 2) this.ui.tip(`Escoge la carta, arrastra para apuntar, ${this.ui.alReves ? 'empuja LANZA hacia arriba' : 'hala LANZA'} y suéltalo cuando el aro cierre`, true);
    this.tipsPitch++;
  }

  private moveAim(dx: number, dy: number): void {
    if (this.phase !== 'apunta' && this.phase !== 'impulso') return;
    const k = 2.6 / (this.ui.u * 26);
    // El pitcher mira al reves que el bateador: lo que en su pantalla es derecha, en la calle es -X.
    this.aim.u = Math.max(-1.8, Math.min(1.8, this.aim.u - dx * k));
    this.aim.v = Math.max(-1.9, Math.min(1.9, this.aim.v - dy * k));
    this.poneMira();
  }

  /** La mira del pitcheo. Halando torcido se ladea para ese mismo lado, que es para donde se va a ir la chapa. */
  private poneMira(): void {
    const def = PITCH_BY_ID[this.selected];
    const u = this.aim.u + (this.phase === 'impulso' ? this.ladeo(this.side, this.pull) * this.diff.pitchErr * def.wild : 0);
    this.world.reticles.setAim(u, this.aim.v, Math.abs(u) <= 1 && Math.abs(this.aim.v) <= 1);
  }

  /** Lo que tuerce el lanzamiento un dedo ladeado, para el mismo lado en que se ve en la pantalla. */
  private ladeo(side: number, effort: number): number {
    return -side * (0.6 + effort * 0.6);
  }

  private padDown(): void {
    if (this.phase !== 'apunta') return;
    if (this.mode === 'online' && this.netListo < this.pitchNo + 1) {
      this.ui.tip('Espera un pelo, tu pana todavía está viendo la jugada');
      return;
    }
    this.phase = 'impulso';
    this.pull = 0;
    this.side = 0;
    this.ring = 0;
    this.ringDir = 1;
    const def = PITCH_BY_ID[this.selected];
    this.envio = this.world.envio(def, mixSeed(this.seed, this.pitchNo + 1), true);
    // Si todavia venia trotando de buscar la chapa, se corta: que no se vea aparecer en la raya.
    const corta = this.world.aRaya();
    this.world.pitcher?.pitch.halar(this.envio, 0);
    this.world.batterReady();
    this.world.cam.go(SHOTS.pitcher, corta ? 0 : 0.45);
    this.ui.tip(null);
    if (def.cost > 0) this.audio.sfx('poder_carga', { gain: 0.7 });
    this.audio.tension(0.8);
  }

  private padUp(r: PadRelease): void {
    if (this.phase !== 'impulso') return;
    const def = PITCH_BY_ID[this.selected];
    let effort = r.effort;
    let gu = r.side;
    let gv: number;
    if (r.tap) {
      // Toque rapido: una chapa suave y sin mucho control.
      effort = 0.3;
      gu = this.rng.range(-0.5, 0.5);
      gv = this.rng.range(-0.5, 0.5);
    } else {
      // El aro: soltar antes de que cierre la deja baja, despues la deja alta.
      const miss = Math.max(0, 0.9 - this.ring) / 0.9;
      gv = this.ringDir > 0 ? -miss : miss;
      gu = this.ladeo(gu, effort);
      gv *= 0.6 + effort * 0.6;
    }
    const e = humanPitchError(def, this.diff, gu, gv, this.rng);
    const call: PitchCall = {
      pitchId: def.id,
      aimU: this.aim.u,
      aimV: this.aim.v,
      effort,
      errU: e.errU,
      errV: e.errV,
      errSpeed: e.errSpeed,
      seed: mixSeed(this.seed, this.pitchNo + 1),
    };
    const P = this.world.pitcher?.pitch;
    const clipAt = this.envio ? Math.max(0.01, (P?.avance ?? this.envio.tiron(this.pull)) - this.envio.e[0]) : 0;
    if (!r.tap) {
      const q = Math.max(Math.abs(gu), Math.abs(gv));
      this.ui.timing(q < 0.12 ? '¡Clavado!' : q < 0.4 ? 'Bien' : gv < -0.4 ? 'La soltaste antes' : gv > 0.4 ? 'La soltaste tarde' : 'Torcida');
    }
    this.net?.send({ t: 'pitch', n: this.pitchNo + 1, call, clipAt });
    this.netSalio = performance.now() / 1000;
    this.startPitch(call, clipAt);
  }

  // --------------------------------------------------------- bateo humano

  private enterBat(): void {
    const w = this.world;
    w.reticles.group.visible = true;
    w.reticles.aim.visible = false;
    w.reticles.pci.visible = true;
    w.reticles.setZoneOpacity(1);
    w.reticles.setHint(0, 0, 0);
    w.reticles.setPci(this.pci.x, this.pci.y, false, 0);
    this.ui.batUI({
      onMove: (dx, dy) => this.movePci(dx, dy),
      onHover: (x, y) => this.hoverPci(x, y),
      onSwing: (power) => this.swing(power),
    });
    if (this.tipsBat < 2)
      this.ui.tip(this.diff.aro && this.settings.rastro ? 'Lleva la mira al punto rojo y toca BATEA cuando se cierre el aro' : 'Arrastra para poner la mira donde viene la chapa y toca BATEA un pelo antes de que llegue');
    this.tipsBat++;
  }

  private measurePx(): void {
    const cam = this.gfx.camera;
    cam.updateMatrixWorld();
    const a = this.tmpV.set(WIN.cx - 0.5, WIN.cy, FIELD.contactZ).project(cam).x;
    const b = this.tmpV.set(WIN.cx + 0.5, WIN.cy, FIELD.contactZ).project(cam).x;
    this.pxPerM = Math.max(40, Math.abs(b - a) * 0.5 * this.vp.w);
  }

  private clampPci(): void {
    this.pci.x = Math.max(WIN.cx - WIN.hw - 0.34, Math.min(WIN.cx + WIN.hw + 0.34, this.pci.x));
    this.pci.y = Math.max(WIN.cy - WIN.hh - 0.34, Math.min(WIN.cy + WIN.hh + 0.4, this.pci.y));
  }

  private movePci(dx: number, dy: number): void {
    this.measurePx();
    // En un telefono el dedo tiene menos espacio que en una tableta, pero la mira tiene que poder quedar finita.
    const k = (1.35 + 0.4 * Math.max(0, Math.min(1, (this.vp.h - 430) / 400))) / this.pxPerM;
    this.pci.x += dx * k;
    this.pci.y -= dy * k;
    this.clampPci();
  }

  private hoverPci(x: number, y: number): void {
    const cam = this.gfx.camera;
    const ndc = this.tmpV.set((x / this.vp.w) * 2 - 1, -((y / this.vp.h) * 2 - 1), 0.5).unproject(cam);
    const dir = ndc.sub(cam.position).normalize();
    if (Math.abs(dir.z) < 1e-4) return;
    const t = (FIELD.contactZ - cam.position.z) / dir.z;
    if (t <= 0) return;
    this.pci.x = cam.position.x + dir.x * t;
    this.pci.y = cam.position.y + dir.y * t;
    this.clampPci();
  }

  private swing(power: boolean): void {
    const sim = this.sim;
    if (!sim || this.phase !== 'vivo' || this.swung) return;
    if (!this.isLocalHuman(this.teams[this.batTeam].control)) return;
    const input = sim.swingNow(this.pci.x, this.pci.y, power);
    if (!input) return;
    this.swung = true;
    this.swingTick = input.tick;
    this.swingPaso = Math.max(0.15, this.simScale);
    this.pciPulse = 1;
    this.net?.send({ t: 'swing', n: this.pitchNo, input });
  }

  // ------------------------------------------------------------ el pitcheo

  private startPitch(call: PitchCall, clipAt: number, demo = false): void {
    const w = this.world;
    const m = this.match;
    const def = PITCH_BY_ID[call.pitchId] ?? PITCH_BY_ID['guajiro'];
    this.pitchNo++;
    this.lastPitchId = def.id;
    spendPower(m, this.fldTeam, def.cost);
    // El cuerpo decide cuando y de donde sale la chapa. clipAt dice por donde iba
    // el impulso cuando el jugador solto el dedo; en cero, arranca de parado.
    const dedo = clipAt > 0;
    const envio = dedo && this.envio ? this.envio : w.envio(def, call.seed, dedo);
    this.envio = null;
    const tRelease = dedo ? envio.falta(envio.e[0] + clipAt) : envio.dur + CUADRA;
    const release = envio.salida;
    const bc = this.teams[this.batTeam].control;
    const pc = this.teams[this.fldTeam].control;
    const humanBat = this.isLocalHuman(bc) || bc === 'remote';
    const d = this.diff;
    // Las que se pueden agarrar vivas las decide la mano de quien fildea, si asi lo escogio.
    // Con un solo telefono lo tiene el que batea: ahi van solos.
    const aMano = !demo && (this.mode === 'online' ? this.netMano : this.mode === 'cpu' && pc === 'human' && this.settings.atajar === 'mano');
    const fieldSkill = pc === 'cpu' && this.mode === 'cpu' ? d.cpuFieldSkill : this.mode === 'cpu' ? d.myFieldSkill : 0.8;
    const sim = new PlaySim({
      stage: w.stage.geom,
      call,
      fielders: defaultFielders(fieldSkill, w.stage.geom.terreno),
      batR: humanBat ? d.batR : d.cpuBatR,
      timingAssist: humanBat ? d.timingAssist : 0,
      tRelease,
      release,
      mano: aMano ? d.mano : null,
      estilo: estiloDe(this.teams[this.batTeam].roster[m.order[this.batTeam] % this.teams[this.batTeam].roster.length].char),
    });
    this.sim = sim;
    this.ultima = { sim, envio };
    this.ata.termina();
    this.manoHasta = Infinity;
    this.evIdx = 0;
    this.acc = 0;
    this.phase = demo ? 'menu' : 'vivo';
    this.swung = false;
    if (bc === 'cpu') {
      this.lee = lectura(this.memoria, sim.launch, d);
      const falla = aMano ? 1 - (1 - d.mano.bate) * LUGARES[w.lugar].compensa : 1;
      const bate = aMano ? { ...d, cpuTimingErr: d.cpuTimingErr * falla, cpuAimErr: d.cpuAimErr * falla } : d;
      const sw = cpuSwing(sim.launch, m, bate, this.rng, sim.tRelease, this.memoria);
      if (sw) sim.queueSwing(sw);
      this.memoria = recuerda(this.memoria, sim.launch);
      if (!demo) this.susp.sabeDesdeYa(sim, sw, m);
    }
    if (this.netSwing && bc === 'remote') sim.queueSwing(this.netSwing);
    // El pitcher arranca o sigue su impulso.
    if (w.aRaya() && !demo && this.view === 'batter') w.cam.go(SHOTS.bateador, 0);
    const p = w.pitcher;
    if (p) {
      p.pitch.tirar(envio);
      p.face.set('concentrado');
      p.lookAt(this.tmpV.set(0, 0.8, 1.2), 0.9);
    }
    w.hold(p);
    this.at(Math.max(0, tRelease - 1.5), () => w.batterReady());
    this.at(Math.max(0, tRelease - 0.3), () => p?.face.set('esfuerzo', 0.75, 'concentrado'));
    const zas = this.audio.pico('lanzamiento');
    this.at(Math.max(0, tRelease - zas), () => this.audio.sfx('lanzamiento', { gain: demo ? 0.3 : 1, pan: this.lado(release), offset: Math.max(0, zas - tRelease) }));
    this.ui.tip(null);
    this.ui.padState(0, '');
    if (!demo) {
      this.audio.tension(0.9);
      this.updateHud();
    }
    if (this.view === 'pitcher' && !demo) {
      this.ui.controlsHide();
      w.reticles.aim.visible = true;
      w.cam.go(SHOTS.pitcher, 0.4);
      this.ui.callout(def.name, Math.round(sim.launch.speed * 3.6) + ' km/h', 2000);
      this.voice('pitch_' + def.id, 'narrador');
    } else if (!demo) {
      w.cam.go(SHOTS.bateadorFoco, Math.max(0.5, tRelease));
    }
  }

  private onSimEvent(e: SimEvent, demo: boolean): void {
    const w = this.world;
    const sim = this.sim!;
    const def = sim.launch.def;
    const g = demo ? 0.35 : 1;
    switch (e.type) {
      case 'suelta': {
        w.letGo(e.p ?? sim.chapa.p);
        w.fx.trailStart(def.color);
        if (def.cost > 0) this.audio.sfx('poder_' + def.power, { gain: g * 0.9 });
        if (this.view === 'pitcher' && !demo) w.cam.go(SHOTS.pitcherSuelta, sim.launch.tToPlate * 1.25);
        if (this.view === 'batter' && !demo) this.measurePx();
        break;
      }
      case 'swing': {
        const power = !!sim.swing?.power;
        if (!demo && this.mode !== 'online' && this.isLocalHuman(this.teams[this.batTeam].control)) this.susp.sabeAlSwing(sim, this.match);
        // El silbido llega a lo mas fuerte cuando el palo cruza, no cuando arranca. Con el
        // tiempo frenado llega mas tarde y mas grave.
        const son = power ? 'swing_fuerte' : 'swing';
        const extra = demo ? 0 : this.susp.demora;
        const rate = extra > 0.15 ? 0.6 : 1;
        const falta = (sim.swing?.T ?? 0.15) + (1 - this.simScale) * 0.058 + extra;
        this.audio.sfx(son, { gain: g, rate, delay: Math.max(0, falta - this.audio.pico(son) / rate) });
        if (sim.swing) w.batterSwing(sim.swing, sim.time);
        break;
      }
      case 'abanico': {
        if (this.view === 'batter' && this.isLocalHuman(this.teams[this.batTeam].control) && !demo) {
          // Que fue lo que fallo: si con la misma mira y a tiempo le daba, fue el momento.
          const justo = Math.round(momento(sim) / DT);
          const ms = (this.swingTick - justo) * DT * 1000;
          const i = sim.input ?? { tick: this.swingTick, aimX: this.pci.x, aimY: this.pci.y, power: false };
          const dy = i.aimY - sim.launch.cross.y;
          const dx = i.aimX - sim.launch.cross.x;
          const fueLaHora = Math.abs(ms) > 60 || !!presiente(sim.cfg, { ...i, tick: justo }).contact;
          const txt = fueLaHora ? (ms < 0 ? 'Muy temprano' : 'Muy tarde') : Math.abs(dy) > Math.abs(dx) ? (dy > 0 ? 'Le pasaste por arriba' : 'Le pasaste por abajo') : 'Lejos de la chapa';
          this.ui.timing(txt, 1100);
        }
        break;
      }
      case 'contacto': {
        const c = e.contact!;
        const clean = c.quality > 0.62;
        this.audio.sfx(clean ? 'hit_clean' : c.quality > 0.3 ? 'hit_weak' : 'hit_foul', { gain: g * (0.8 + c.quality * 0.4), rate: 0.96 + c.quality * 0.08 });
        w.fx.spark(e.p!, { x: sim.chapa.v.x, y: sim.chapa.v.y, z: sim.chapa.v.z }, c.quality);
        w.fx.trailStart(clean ? 0xfff2c0 : 0xd8d2c4);
        if (!demo) {
          w.cam.impact(0.35 + c.quality * 0.8);
          this.gfx.post.flash.value = clean ? 0.3 : 0.1;
          this.audio.tension(0);
          if (clean) this.shout(['batazo', 'epa_chamo'], this.batTeam);
          if (this.view === 'batter' && this.isLocalHuman(this.teams[this.batTeam].control)) {
            // En el reloj de quien juega: con la calle frenada, un dedo que falla poquito falla milesimas de la jugada.
            const ms = ((this.swingTick * DT - momento(sim)) * 1000) / this.swingPaso;
            const largo = c.s - HANDS - SWEET;
            const txt =
              Math.abs(ms) > 110
                ? ms < 0 ? 'Adelantado' : 'Atrasado'
                : Math.abs(ms) > 45
                  ? ms < 0 ? 'Un pelo adelantado' : 'Un pelo atrasado'
                  : c.quality > 0.8
                    ? '¡Perfecto!'
                    : Math.abs(c.offset) > 0.4
                      ? c.offset > 0 ? 'Le diste por debajo' : 'Le diste por arriba'
                      : Math.abs(largo) > 0.16 ? (largo > 0 ? 'Con la puntica' : 'Pegado a las manos') : 'Bien';
            this.ui.timing(txt, 1100);
          }
          this.ui.controlsHide();
          w.reticles.group.visible = false;
          // La camara se despega y sigue la chapa.
          const follow = this.view === 'batter' ? new THREE.Vector3(0.9, 2.5, 4.2) : new THREE.Vector3(2.6, 3.3, -5.5);
          const persigue = (): void => {
            if (!sim.chance) w.cam.track(w.chapa.pos, follow, 34);
          };
          this.hitStop = this.susp.golpe(e.p!, c.quality, this.view, persigue, !sim.chance);
          if (sim.chance) this.alguienLlega(sim);
          this.gfx.post.focusFx.value = 0;
        }
        w.pitcher?.lookAt(w.chapa.pos, 1);
        w.batter?.lookAt(w.chapa.pos, 1);
        w.batterMira();
        for (const a of w.bench) a.lookAt(w.chapa.pos, 0.9);
        w.gentio?.viene(sim.camino);
        break;
      }
      case 'gavera': {
        this.audio.sfx(e.adentro ? 'chapa_gavera' : 'chapa_gavera_borde', { gain: g, pan: this.lado(e.p!) });
        // En la gavera quedan botellas vacias.
        if (e.adentro) this.audio.sfx('vidrio', { gain: g * 0.4, delay: 0.035, pan: this.lado(e.p!), rate: 1.05 + Math.random() * 0.12 });
        if (!e.adentro) this.calla = this.clock + 0.26;
        w.gavera.hit(e.adentro ? 0.9 : 0.6);
        w.fx.puff(e.p!, [0.95, 0.85, 0.6], e.adentro ? 1 : 0.6);
        w.fx.trailStop();
        if (e.adentro) w.startRattle(e.p!);
        if (!demo) w.cam.impact(0.25);
        break;
      }
      case 'impacto': {
        const k = e.impact!;
        const loud = Math.min(1, 0.25 + k.speed / 18) * g;
        const pan = this.lado(k.p);
        // Los golpes contra pared, carro y techo ya traen su rebote grabado.
        if (/^pipote/.test(k.name ?? '')) {
          this.audio.sfx('premio_pipote', { gain: Math.min(1, loud * 1.15), pan, rate: k.p.y > 1.78 ? 1.09 : k.p.y > 0.9 ? 1.04 : 1 });
          this.calla = this.clock + 0.5;
          w.vida.pipotazo(k.name!, k.p, k.speed);
          w.fx.puff(k.p, [0.95, 0.86, 0.68], 1.3);
          if (k.speed > 5) w.fx.spark(k.p, { x: 0, y: 0.4, z: 1 }, 0.45);
          if (!demo) w.cam.impact(0.3);
        } else if (k.kind === 'piso' || k.kind === 'acera') {
          if (this.clock > this.calla) this.audio.sfx('chapa_piso', { gain: loud, pan });
          if (k.speed > 2) w.fx.dust(k.p, Math.min(1.2, k.speed / 9));
        } else if (k.kind === 'carro') {
          this.audio.sfx('chapa_carro', { gain: loud, pan });
          this.calla = this.clock + 0.32;
          w.fx.puff(k.p, [1, 0.9, 0.7]);
        } else if (k.kind === 'techo') {
          this.audio.sfx('chapa_techo', { gain: loud, pan });
          this.calla = this.clock + 0.6;
        } else {
          this.audio.sfx('chapa_pared', { gain: loud, pan });
          this.calla = this.clock + 0.34;
          if (k.speed > 3) w.fx.puff(k.p, [0.85, 0.8, 0.74], 0.7);
        }
        break;
      }
      case 'atrapada':
        this.audio.sfx('atrapada', { gain: g, pan: this.lado(e.p ?? sim.chapa.p) });
        if (!demo) this.shout(['atrapada', 'mio'], this.fldTeam);
        if (sim.outcome?.viva) this.laAgarro(sim, e.fielder!);
        break;
      case 'se_cayo':
        if (this.ata.viva) this.seLeFue('Se te salió de la mano');
        if (!demo) this.audio.sfx('gente_ay', { gain: 0.45, delay: 0.1 });
        if (!demo) this.shout(['error', 'casi', 'guille'], this.batTeam);
        break;
      case 'se_fue':
        this.seLeFue(this.ata.porQue(sim));
        this.shout(['casi', 'error', 'guille'], this.batTeam);
        break;
      case 'fildeada':
        this.audio.sfx('fildeada', { gain: g * 0.6, pan: this.lado(e.p ?? sim.chapa.p) });
        break;
      case 'alarma':
        // Con carros a los dos lados una misma chapa puede despertar a varios: suena uno.
        if (this.clock < this.alarma) break;
        this.alarma = this.clock + 5;
        this.audio.sfx('alarma_carro', { gain: g, pan: this.lado(e.p ?? sim.chapa.p) });
        this.at(4.1, () => this.audio.sfx('alarma_off', { gain: g }));
        if (!demo) this.at(0.9, () => this.elDueno());
        break;
      case 'premio': {
        // El pipote ya sono con el trancazo.
        if (/^pipote/.test(e.name ?? '')) {
          if (!demo) w.cam.impact(0.5);
          break;
        }
        this.audio.sfx(this.sonidoPremio(e.name), { gain: g, pan: this.lado(e.p ?? sim.chapa.p) });
        if (!demo && premioBase(e.name ?? '') === 'maleta') {
          this.audio.seCorta(1.5);
          this.parranda.corta(e.p ?? sim.chapa.p, 1.5);
        }
        const pozo = w.vida.golpea(e.name ?? '', sim.chapa.p, sim.chapa.v);
        if (pozo) this.revienta(pozo, demo);
        break;
      }
      default:
        break;
    }
  }

  private sonidoPremio(name = ''): string {
    const base = premioBase(name);
    return base === 'zapatos_cable' ? 'zapatos' : this.audio.has('premio_' + base) ? 'premio_' + base : 'chapa_carro';
  }

  /** Le dieron al balancin: el pozo revienta y la camara se va corriendo a verlo. */
  private revienta(p: THREE.Vector3, demo: boolean): void {
    const w = this.world;
    w.fx.chorro(p);
    if (demo) return;
    this.susp.quitate();
    w.cam.impact(0.8);
    for (let i = 0; i < 10; i++) this.at(0.26 + i * 0.3, () => w.cam.impact(0.32 - i * 0.026));
    this.at(0.18, () => {
      w.cam.stopTrack();
      w.cam.go(SHOTS.pozo, 0);
      w.cam.go(SHOTS.pozo2, 3.6);
    });
  }

  // -------------------------------------------------- agarrarla con la mano

  /** El que tiene este aparato es el que fildea. */
  private get atajoYo(): boolean {
    return this.isLocalHuman(this.teams[this.fldTeam].control);
  }

  /** Alguien le llega viva: la camara se va con el antes de que el tiempo se frene. */
  private alguienLlega(sim: PlaySim): void {
    const yo = this.atajoYo;
    this.ata.empieza(sim, !yo);
    this.manoVa = 0;
    this.manoT = 0;
    this.manoHasta = this.mode === 'online' && !yo ? sim.chance!.desde : Infinity;
    if (!yo) return;
    // El dedo puede ir cayendo en la pantalla desde ya.
    this.ui.atajaUI({
      onMove: (dx, dy) => this.sim && this.ata.mueve(this.sim, dx, dy),
      onHover: (x, y) => this.sim && this.ata.apunta(this.sim, x, y),
    });
  }

  /** A que paso va el tiempo mientras la chapa llega a la mano. */
  private ritmoAtajada(sim: PlaySim, dt: number): number {
    const k = sim.chance!;
    const yo = this.atajoYo;
    if (this.ata.llevo === 0) {
      this.audio.sfx('swing_fuerte', { rate: 0.42, gain: 0.75, wet: 0.5 });
      this.audio.tension(0.85);
      if (yo) {
        const nuevo = this.settings.atajadas < 3;
        this.ui.agarrala(true, nuevo ? 'arrastra el dedo, lleva la mano al aro y déjala ahí. En verde es tuya' : '');
        this.settings.atajadas++;
        saveSettings(this.settings);
      }
    }
    const lento = ((k.tick - k.desde) * DT) / this.diff.mano.dura;
    if (!yo && this.manoHasta < Infinity) {
      // La mano es del otro: se va pisandole los talones, sin pasarlo.
      const falta = (this.manoHasta - sim.tick) * DT;
      this.manoT = falta > 0 ? 0 : this.manoT + dt;
      if (this.manoT > 8) this.manoHasta = Infinity;
      return lento * Math.max(0.03, Math.min(1.12, falta / 0.03));
    }
    // Las dos primeras veces la calle espera a que muevas el dedo.
    if (yo && this.mode !== 'online' && this.settings.atajadas < 3 && !this.ata.movio && this.ata.llevo < 2.6) return 0.03;
    return lento;
  }

  /** Lo que hizo la mano viaja en pedacitos, para que el otro la vea moverse. */
  private cuentaMano(sim: PlaySim, dt: number, fin = false): void {
    if (this.mode !== 'online' || !this.atajoYo) return;
    this.manoT += dt;
    if (!fin && this.manoT < 0.07) return;
    this.manoT = 0;
    this.net?.send({ t: 'mano', n: this.pitchNo, hasta: fin ? 1e6 : sim.tick, pasos: sim.pasosMano.slice(this.manoVa) });
    this.manoVa = sim.pasosMano.length;
  }

  private laAgarro(sim: PlaySim, quien: number): void {
    const w = this.world;
    this.cuentaMano(sim, 0, true);
    this.ata.termina();
    this.ui.agarrala(false);
    this.hitStop = 0.14;
    w.cam.impact(0.55);
    this.gfx.post.flash.value = 0.28;
    this.gfx.post.focusFx.value = 0;
    const a = quien === 0 ? w.pitcher : w.fielders[quien - 1];
    a?.face.set('festejo', 3);
  }

  private seLeFue(txt: string): void {
    const sim = this.sim!;
    this.cuentaMano(sim, 0, true);
    if (this.atajoYo) {
      this.ui.timing(txt, 1300);
      this.sinMover = this.ata.movio ? 0 : this.sinMover + 1;
      // Dos sin tocarla: capaz lo que quiere es batear y pitchear nada mas.
      if (this.sinMover === 2 && this.mode === 'cpu') this.at(1.5, () => this.ui.tip('¿Prefieres que atajen solos? Está en Pausa, Ajustes, Atajar'));
    }
    this.ui.agarrala(false);
    this.ui.controlsHide();
    this.gfx.post.focusFx.value = 0;
    this.audio.tension(0);
    this.ata.vaTras(sim);
    this.ata.termina();
  }

  // --------------------------------------------------------- el resultado

  private resolve(): void {
    const sim = this.sim!;
    let o = sim.outcome!;
    const bc = this.teams[this.batTeam].control;
    if (this.mode === 'online') {
      if (bc === 'human') {
        // Yo batee: mi resultado manda.
        this.net?.send({ t: 'result', n: this.pitchNo, type: o.type, bases: o.bases, napa: o.napa === true, swing: sim.input });
      } else {
        if (!this.netResult) {
          this.awaitingResult = true;
          return;
        }
        const r = this.netResult;
        if (r.type !== o.type || r.bases !== o.bases || !!r.napa !== !!o.napa) o = { ...o, type: r.type!, bases: r.bases!, napa: !!r.napa };
      }
    }
    this.awaitingResult = false;
    this.present(o);
  }

  private present(o: Outcome): void {
    const sim = this.sim!;
    const m = this.match;
    const w = this.world;
    const bat = this.batTeam;
    const fld = this.fldTeam;
    const def = sim.launch.def;
    const wasView = this.view;
    const evs: RuleEvent[] = applyOutcome(m, o);
    const has = (t: string) => evs.some((e) => e.type === t);
    const canto = o.premio ? cantoDe(w.lugar, o.premio) : undefined;
    const runs = evs.filter((e) => e.type === 'carrera').reduce((s, e) => s + (e.n ?? 1), 0);
    this.phase = 'muestra';
    const encima = this.susp.canta(has('fin'));
    this.ui.controlsHide();
    w.reticles.group.visible = false;
    this.gfx.post.focusFx.value = 0;
    this.audio.tension(0);
    this.updateHud();
    const my = this.myTeam;
    const goodFor = (team: 0 | 1): 'bueno' | 'malo' => (my === -1 || my === team ? 'bueno' : 'malo');
    let hold = 1.4;
    type Gesto = Parameters<NonNullable<typeof w.pitcher>['face']['set']>[0];
    const pitcherDo = (como: 'mira' | 'rodillas' | 'celebra' | 'lamenta', face: Gesto, move: 'no' | 'si' | null = null, gesto: string | null = null) => {
      w.pitcherReact(como, gesto);
      w.pitcher?.face.set(face, 2.4);
      if (move) this.at(0.5, () => w.pitcher?.gesture(move, 1.1));
    };
    // Si no paso nada grande se devuelve de una vez a la raya.
    const seguir = (delay: number) => this.at(delay, () => w.pitcherIdle());
    // Cuerpo entero: para lo que termina el turno. El swing se deja acabar primero.
    const batterDo = (clip: string, face: Gesto, stick: 'mano' | 'cae' | 'lanza' = 'mano', delay = 0.25) => {
      w.batter?.face.set(face, 2.6);
      this.at(delay, () => {
        if (!w.batterReact(clip, stick)) w.batter?.gesture(face === 'pena' || face === 'rabia' ? 'no' : 'si', 1.3);
      });
    };
    // Sin soltar la postura: cara, cabeza y vuelta a la calma.
    const batterStay = (face: Gesto, move: 'no' | 'si' | 'arriba' | 'abajo' | null, delay = 0.45) => {
      const who = w.batter;
      who?.face.set(face, 1.5, 'concentrado');
      this.at(delay, () => {
        if (move) who?.gesture(move, 1.2);
        who?.rig.rest(0.95);
      });
    };
    // Entre varios, cada quien pone su cara.
    const una = <T,>(...x: T[]): T => x[Math.floor(Math.random() * x.length)];
    const caras: Record<'bien' | 'mal', () => Gesto> = { bien: () => una<Gesto>('festejo', 'festejo', 'risa', 'sonrisa'), mal: () => una<Gesto>('pena', 'pena', 'rabia', 'sorpresa') };
    const benchDo = (clip: string, face: 'bien' | 'mal') => {
      w.bench.forEach((a, i) => {
        this.at(i * 0.1 + Math.random() * 0.35, () => {
          w.benchReact(a, clip);
          a.face.set(caras[face](), 2.2 + Math.random());
        });
      });
    };
    const fieldDo = (clip: string, face: 'bien' | 'mal') => {
      w.fielders.forEach((a, i) => {
        if (o.viva && o.fielder === i + 1) return;
        this.at(0.1 + i * 0.13, () => {
          w.fieldReact(i, clip);
          a.face.set(caras[face](), 2 + Math.random());
        });
      });
    };
    const cutTo = (who: 'pitcher' | 'batter', delay: number, len: number) => {
      const a = who === 'pitcher' ? w.pitcher : w.batter;
      if (!a) return;
      this.at(delay, () => {
        // De frente a como quedo parado: el que bateo se volteo a ver la chapa.
        const facing = a.root.rotation.y + a.gente.volteado;
        const lado = who === 'pitcher' ? 0.55 : -0.5;
        const toma = closeUp(a.headPoint(new THREE.Vector3()), facing, lado, 2.3, 19);
        w.cam.stopTrack();
        w.cam.go(toma, 0, true);
        w.cam.setPush(0.6);
        a.lookAt(w.gfx.camera.position, 0.5);
        this.retrato = { a, toma, facing, lado };
      });
      this.at(delay + len, () => {
        w.cam.setPush(0);
        this.retrato = null;
      });
    };

    if (this.teams[bat].control === 'cpu') {
      // Que se entienda por que: lo descuadro el cambio de velocidad, o ya se lo sabia.
      if (o.type === 'strike_abanicado' && Math.abs(this.lee.ritmo) > 0.016) this.ui.timing(this.lee.ritmo < 0 ? '¡Lo adelantaste con la lenta!' : '¡No llegó a la rápida!', 1500);
      else if ((o.type === 'hit' || o.type === 'jonron') && this.lee.error < 0.8) this.ui.timing('Se la sabía. Cambia el pitcheo', 1800);
    }
    this.at(0.12, () => w.gentio?.reacciona(o.type === 'jonron' ? 1 : o.type === 'hit' ? 0.3 + o.bases * 0.17 : o.viva ? (o.robo ? 0.95 : 0.6) : o.type.startsWith('out') ? 0.3 : has('ponche') ? -1 : 0));
    switch (o.type) {
      case 'strike_cantado':
      case 'strike_abanicado': {
        if (has('ponche')) {
          this.ui.banner('¡Ponchao!', { kind: goodFor(fld), size: 'grande', sub: o.type === 'strike_abanicado' ? 'abanicando' : 'se quedó mirando', ms: 1900 });
          this.voice('ponche', 'narrador');
          this.audio.sting('sting_ponche');
          pitcherDo('celebra', una<Gesto>('burla', 'risa'), null, 'taunt');
          batterDo('react_ponche_bat', 'pena', 'mano', o.type === 'strike_abanicado' ? 0.35 : 0.1);
          // Cada ponche tiene su chiste: el que se quedo mirando, el que se volteo tirandole duro.
          const chiste = o.type === 'strike_cantado' ? ['canoa', 'canoa', 'si_lloras', 'chupalo'] : sim.swing?.power ? ['guille', 'guille', 'si_lloras', 'burla_bate'] : ['tomate_otra', 'chupalo', 'burla_bate', 'si_lloras', 'guille'];
          this.at(0.9, () => this.shout(chiste, fld));
          this.at(1.5, () => this.palmas(5));
          fieldDo('cheer', 'bien');
          benchDo('lament', 'mal');
          cutTo('pitcher', 0.55, 1.7);
          hold = 2.7;
        } else {
          this.ui.banner('¡Strike!', { kind: goodFor(fld), sub: o.type === 'strike_abanicado' ? 'abanicó' : o.adentro ? 'adentro de la gavera' : 'le pegó a la gavera', ms: 1100 });
          this.voice('strike', 'narrador');
          pitcherDo(o.type === 'strike_abanicado' ? 'celebra' : 'mira', 'sonrisa', o.type === 'strike_abanicado' ? null : 'si');
          seguir(o.type === 'strike_abanicado' ? 1.25 : 0.85);
          if (o.type === 'strike_abanicado') batterStay('rabia', 'no', 0.55);
          else batterStay('sorpresa', 'no', 0.35);
          hold = 1.5;
        }
        break;
      }
      case 'bola': {
        if (has('base_bolas')) {
          this.ui.banner('Base por bolas', { kind: goodFor(bat), size: 'chico', ms: 1500 });
          this.voice('base_bolas', 'narrador');
          pitcherDo('rodillas', 'rabia', null, 'complain');
          batterDo('react_hit_bat', 'sonrisa');
          hold = 2.0;
        } else {
          this.ui.banner('Bola', { kind: goodFor(bat), size: 'chico', sub: `${m.balls} y ${m.strikes}`, ms: 950 });
          this.voice('bola', 'narrador');
          pitcherDo('mira', 'rabia', 'no');
          seguir(0.8);
          batterStay('burla', 'si', 0.3);
          hold = 1.3;
        }
        break;
      }
      case 'foul': {
        pitcherDo(has('ponche') ? 'celebra' : 'mira', has('ponche') ? 'sonrisa' : 'concentrado');
        if (!has('ponche')) seguir(1.0);
        batterStay('esfuerzo', has('ponche') ? 'abajo' : null, 0.7);
        this.ui.banner('Foul', { kind: has('ponche') ? goodFor(fld) : 'bueno', size: 'chico', sub: has('ponche') ? 'y ponchado' : '', ms: 1000 });
        this.voice(has('ponche') ? 'ponche' : 'foul', 'narrador');
        hold = has('ponche') ? 2.0 : 1.4;
        break;
      }
      case 'golpeado': {
        this.ui.banner('¡Golpeado!', { kind: goodFor(bat), size: 'chico', sub: 'toma tu base', ms: 1500 });
        pitcherDo('lamenta', 'pena', null, 'lament');
        batterDo('complain', 'rabia', 'mano', 0);
        this.audio.sfx('gente_ay', { gain: 0.8, delay: 0.08 });
        this.at(0.5, () => this.shout(['gasbarri'], bat));
        hold = 2.0;
        break;
      }
      case 'out_fly':
      case 'out_rolin':
      case 'out_techo': {
        const sub = o.viva ? (o.robo ? '¡jonrón robado!' : o.type === 'out_fly' ? 'agarrada de aire' : 'agarrada viva') : o.type === 'out_fly' ? 'atrapada de aire' : o.type === 'out_rolin' ? (o.corta ? 'no pasó la raya' : 'rolin recogido') : (o.where?.y ?? 9) < 1 ? LUGARES[w.lugar].perdida : (LUGARES[w.lugar].techo ?? 'se embarcó en el techo');
        this.ui.banner('¡Out!', { kind: goodFor(fld), size: o.robo ? 'grande' : undefined, sub, ms: o.viva ? 1900 : 1500 });
        this.voice('out', 'narrador');
        if (o.viva) {
          // El que la agarro la celebra primero que nadie, y de frente.
          const f = o.fielder ?? 0;
          const a = f === 0 ? w.pitcher : w.fielders[f - 1];
          if (a) {
            w.festeja(a);
            const t = this.ata.retrato(a);
            w.cam.go(t, 0);
            t.pos.lerp(t.look, 0.16);
            w.cam.go(t, 3);
          }
          this.palmas(o.robo ? 9 : 5, 0.35);
        }
        if (o.type === 'out_rolin' && !o.corta && !o.viva) this.at(0.75, () => this.shout(['rolin'], fld));
        else if (o.type === 'out_techo') this.at(0.75, () => this.shout(['gasbarri', 'chupalo', 'burla_bate', 'casi'], fld));
        this.audio.sting('sting_out', 0.8);
        if (!o.viva || o.fielder) pitcherDo('celebra', una<Gesto>('sonrisa', 'risa'), null, 'cheer');
        batterDo('react_ponche_bat', 'rabia');
        fieldDo('cheer', 'bien');
        benchDo('lament', 'mal');
        hold = o.viva ? 2.4 : 2.1;
        break;
      }
      case 'hit': {
        const word = o.bases === 1 ? '¡Hit!' : o.bases === 2 ? '¡Doble!' : '¡Triple!';
        const sub = canto ?? (o.carro ? '¡le dio al carro!' : o.metros ? `${Math.round(o.metros)} metros` : '');
        this.ui.banner(word, { kind: goodFor(bat), sub, ms: 1700 });
        const maleta = premioBase(o.premio ?? '') === 'maleta';
        this.voice(maleta ? 'en_la_maleta' : o.bases === 1 ? (Math.random() < 0.35 ? 'quieto' : 'hit') : o.bases === 2 ? 'doble' : 'triple', 'narrador');
        if (o.carro) {
          // Al dueno no le hizo gracia.
          this.at(0.6, () => this.elDueno());
          for (const [t, r] of [[1.5, 1.04], [1.78, 1.04]]) this.at(t, () => this.audio.sfx('corneta', { gain: 0.42, pan: -0.3, wet: 0.3, rate: r }));
        }
        // El del sonido es de los del lugar, bateen ellos o no.
        else if (maleta) this.at(1.1, () => this.shout(['corneta'], 0));
        else if (o.bases > 1) this.at(0.8, () => this.shout(['epa_chamo', 'champedro', 'batazo', 'chupalo'], bat));
        this.palmas(3 + o.bases * 2, 0.5);
        this.audio.sting('sting_hit', 0.8);
        pitcherDo(o.bases > 1 ? 'lamenta' : 'rodillas', 'rabia', 'no', o.bases > 1 ? 'lament' : 'complain');
        batterDo('react_hit_bat', una<Gesto>('sonrisa', 'risa', 'festejo'));
        benchDo('cheer', 'bien');
        hold = 2.4;
        break;
      }
      case 'jonron': {
        this.ui.banner('¡Jonrón!', { kind: goodFor(bat), size: 'grande', sub: canto ?? (o.metros ? `${Math.round(o.metros)} metros` : 'la botó'), ms: 2600 });
        const gol = premioBase(o.premio ?? '') === 'arco';
        this.voice(gol ? 'golazo' : 'jonron', 'narrador');
        this.at(gol ? 1.0 : 0.8, () => this.shout([gol ? 'golazo' : 'la_boto'], bat));
        this.at(2.0, () => this.shout(['chupalo', 'champedro', 'si_lloras', 'gasbarri', 'tomate_otra'], bat));
        this.palmas(12, 0.9);
        this.audio.sting('sting_jonron');
        pitcherDo('lamenta', 'pena', null, 'lament');
        batterDo('react_jonron', 'festejo', 'lanza', 0.2);
        this.at(1.2, () => {
          w.fx.confetti({ x: FIELD.batterRoot.x + 0.4, y: 3.1, z: FIELD.batterRoot.z }, 2.4, 170);
          this.audio.sfx('papelillo', { gain: 0.8 });
        });
        // El que iba pasando tambien lo celebra. Por Petroleo no pasan carros: ahi le caen a palmadas a los pipotes.
        if (w.lugar === 'ucv') for (const [t, g] of [[1.7, 0.5], [1.96, 0.38], [2.22, 0.5], [2.35, 0.36], [2.48, 0.56]]) this.at(t, () => this.audio.sfx('premio_pipote', { gain: g, pan: -0.4, wet: 0.4 }));
        else {
          this.at(1.7, () => this.audio.sfx('corneta', { gain: 0.55, pan: -0.45, wet: 0.35 }));
          this.at(2.15, () => this.audio.sfx('corneta', { gain: 0.45, pan: -0.45, wet: 0.35, rate: 0.98 }));
        }
        benchDo('cheer', 'bien');
        fieldDo('lament', 'mal');
        // De la chapa volando se corta al que la boto.
        if (encima) w.cam.go(SHOTS.laBoto, 0);
        cutTo('batter', 1.3, 2.0);
        this.gfx.post.flash.value = 0.5;
        hold = 3.6;
        break;
      }
    }
    if (has('out') && !o.type.startsWith('out') && !has('ponche')) hold = Math.max(hold, 1.6);
    if (runs > 0) {
      this.at(Math.min(1.0, hold * 0.5), () => {
        this.ui.toast(`${runs === 1 ? 'Una carrera' : runs + ' carreras'} para ${this.teams[bat].name}`, 2400);
        this.voice('carrera', 'narrador');
      });
    }
    if (wasView === 'batter' && this.mode !== 'demo' && ['strike_cantado', 'strike_abanicado', 'bola', 'golpeado'].includes(o.type) && !has('ponche')) w.cam.go(SHOTS.bateadorCara, encima ? 0 : 0.55);
    // El que bateaba ve despues que pitcheo era.
    if (wasView === 'batter' && this.mode !== 'demo') this.ui.callout('Era ' + def.name, Math.round(sim.launch.speed * 3.6) + ' km/h', 1900, true);
    // Un jonron se vuelve a ver, siempre.
    const cierre = (fn: () => void) => (o.type === 'jonron' ? () => this.cortina(() => this.repite(fn)) : fn);
    if (has('fin')) {
      this.at(hold + 0.3, cierre(() => (this.ui.cortina.tapada ? this.finish() : this.cortina(() => this.finish()))));
      return;
    }
    if (has('cambio')) {
      const cambio = (): void => {
        this.ui.banner('Cambio', { size: 'chico', sub: inningLabel(m), ms: 1700 });
        this.voice('cambio', 'narrador');
        this.audio.sting('sting_inning', 0.7);
        w.cam.stopTrack();
        w.despeja();
        this.sim = null;
        this.setSides(true);
        this.porPresentar = true;
        this.view = this.vistaQueToca();
        w.cam.go(this.vistaGeneral(), 0);
        // Entre innings la musica se oye desde el carro.
        this.rocola.carro();
        this.at(1.5, () => this.shout([...this.convida(), 'fria', 'tomate_otra', ...(this.rocola.emisora === 'nada' ? [] : ['subele'])], bat));
        this.at(2.3, () => this.audio.sfx('destapa', { gain: 0.5, pan: 0.6, wet: 0.2 }));
        this.at(3.1, () => this.nextPitch());
      };
      this.at(hold, () => this.cortina(cambio));
      return;
    }
    this.at(hold, cierre(() => this.nextPitch()));
  }

  // -------------------------------------------------------- la repeticion

  /** La misma jugada, calculada otra vez con la misma semilla, lenta y desde otro lado. */
  private repite(luego: () => void): void {
    const u = this.ultima;
    const w = this.world;
    const rehacer = (): PlaySim => {
      const s = new PlaySim(u!.sim.cfg);
      if (u!.sim.input) s.queueSwing(u!.sim.input);
      s.sigueMano(u!.sim.pasosMano);
      return s;
    };
    if (!u?.sim.contact || this.phase !== 'muestra') return luego();
    this.susp.apaga();
    const copia = rehacer();
    while (!copia.contact && copia.phase !== 'listo') copia.step();
    if (!copia.contact) return luego();
    const tc = copia.time;
    const sim = rehacer();
    this.sim = sim;
    this.evIdx = 0;
    this.acc = 0;
    this.hitStop = 0;
    this.simScale = 0.35;
    const ep = u.sim.events.find((e) => e.type === 'premio');
    this.repe = { tc, tp: ep ? ep.tick * DT : 0, cerca: ep?.name === 'balancin' ? SHOTS.repePozo : ep?.name === 'arco' ? golRepetido(ep.p!) : null, tras: ep?.name === 'arco' ? 0.24 : 0.06, parte: 0, aviso: false, sale: false, luego };
    w.despeja();
    w.fx.barrido = 0;
    w.fx.estela = 0.22;
    w.cam.stopTrack();
    w.cam.setPush(0);
    w.rebobina(u.envio, sim);
    // Los cuerpos llegan al instante de arranque con su propio impulso, sin saltos.
    const desde = tc - 0.46;
    while (sim.time < desde - 0.9 && sim.phase !== 'listo') sim.step();
    while (sim.time < desde && sim.phase !== 'listo') {
      for (let i = 0; i < 4; i++) sim.step();
      while (this.evIdx < sim.events.length) this.onRepeEvent(sim.events[this.evIdx++], true);
      w.syncPlay(sim, 0, 4 * DT);
      w.calienta(4 * DT);
    }
    w.cam.go(SHOTS.repeA, 0);
    w.cam.go(SHOTS.repeA2, 2.6);
    w.cam.enfoca = this.cabeza;
    this.ui.repite(true);
    this.audio.tension(0.8);
  }

  private onRepeEvent(e: SimEvent, mudo = false): void {
    const w = this.world;
    const sim = this.sim!;
    if (e.type === 'suelta') {
      w.letGo(e.p ?? sim.chapa.p);
      w.fx.trailStart(sim.launch.def.color);
    } else if (e.type === 'swing') {
      if (sim.swing) w.batterSwing(sim.swing, sim.time);
      if (!mudo) this.audio.sfx('swing_fuerte', { rate: 0.4, gain: 0.8, delay: 0.25, wet: 0.5 });
    } else if (e.type === 'contacto') {
      w.fx.puff(e.p!, [0.95, 0.88, 0.74], 0.4);
      w.fx.trailStart(0xfff2c0);
      this.gfx.post.flash.value = 0.22;
      w.cam.impact(0.5);
      w.batterMira();
      w.gentio?.viene(sim.camino);
      this.audio.sfx('hit_clean', { rate: 0.52, gain: 1, wet: 0.9 });
    } else if (e.type === 'impacto') {
      const k = e.impact!;
      if (k.speed > 3) w.fx.puff(k.p, [0.85, 0.8, 0.74], 0.7);
      if (/^pipote/.test(k.name ?? '')) w.vida.pipotazo(k.name!, k.p, k.speed);
    } else if (e.type === 'premio') {
      this.audio.sfx(this.sonidoPremio(e.name), { rate: 0.62, gain: 1, wet: 0.7 });
      w.cam.impact(0.9);
      const pozo = w.vida.golpea(e.name ?? '', sim.chapa.p, sim.chapa.v, 0.12);
      if (pozo) w.fx.chorro(pozo, 0.12);
    }
  }

  private stepRepe(dt: number): void {
    const R = this.repe!;
    const sim = this.sim!;
    const w = this.world;
    const t = sim.time - R.tc;
    // Corre hasta que arranca el palo, casi se detiene en el golpe y suelta la chapa.
    // Si le dio a algo con premio, vuela hasta alla y se vuelve a detener.
    const falta = R.tp ? R.tp - sim.time : 9;
    const v = R.parte === 0 ? (t < -0.17 ? 0.34 : t < 0.03 ? 0.13 : 0.24) : !R.tp ? 0.6 : falta > 0.3 ? 1.05 : falta > -R.tras ? 0.14 : 0.85;
    this.simScale += (v - this.simScale) * Math.min(1, dt * 9);
    this.acc += dt * this.simScale;
    while (this.acc >= DT) {
      sim.step();
      this.acc -= DT;
    }
    while (this.evIdx < sim.events.length) this.onRepeEvent(sim.events[this.evIdx++]);
    if (!R.aviso && R.parte === 0 && t > -0.235) {
      // El plato al reves va creciendo y se corta justo en el batazo.
      R.aviso = true;
      this.audio.sfx('cine_reves', { gain: 0.7 });
    }
    w.syncPlay(sim, this.acc / DT, dt);
    w.batter?.headPoint(this.cabeza);
    if (R.parte === 0 && t > 0.14) {
      R.parte = 1;
      w.cam.go(SHOTS.repeB, 0);
    } else if (R.parte === 1 && t > 0.3) {
      R.parte = 2;
      w.cam.track(w.chapa.pos, null, 27);
    } else if (R.parte === 2 && R.cerca && falta < 0.34) {
      R.parte = 3;
      w.cam.stopTrack();
      w.cam.go(R.cerca, 0);
    } else if ((R.tp ? falta < -1.56 + R.tras : t > 1.7) || sim.phase === 'listo') this.finRepe();
  }

  /** Se fue al menu o empezo otro juego a mitad de la repeticion. */
  private cortaRepe(): void {
    if (!this.repe) return;
    this.repe = null;
    this.ui.repite(false);
    this.world.fx.barrido = 1;
    this.world.fx.estela = 1;
    this.world.cam.stopTrack();
  }

  private finRepe(): void {
    const R = this.repe;
    if (!R || R.sale) return;
    // Sigue pasando hasta que la cortina la tapa.
    R.sale = true;
    this.cortina(() => {
      if (this.repe !== R) return;
      this.repe = null;
      this.sim = null;
      this.simScale = 1;
      this.world.cam.stopTrack();
      this.world.despeja();
      this.world.fx.barrido = 1;
      this.world.fx.estela = 1;
      this.ui.repite(false);
      R.luego();
    });
  }

  private finish(): void {
    const m = this.match;
    const w = this.world;
    this.phase = 'final';
    this.clearTimers();
    this.susp.apaga();
    this.sim = null;
    this.ui.controlsHide();
    this.ui.hudShow(false);
    w.reticles.group.visible = false;
    const my = this.myTeam;
    const gana = (m.winner === -1 ? 1 : m.winner) as 0 | 1;
    const perdi = my !== -1 && m.winner !== my && m.winner !== -1;
    const msg = m.winner === -1 ? 'Empate' : my === -1 ? `Ganaron ${this.teams[gana].name}` : perdi ? 'Perdiste, pana' : '¡Ganaste!';
    this.rocola.calla(0.5);
    this.audio.sting(perdi ? 'sting_derrota' : 'sting_victoria');
    this.voice('fin', 'narrador');
    this.palmas(14, 0.6);
    this.at(1.6, () => this.shout(['epa_chamo', 'champedro', 'chupalo', 'si_lloras'], gana));
    this.at(4.4, () => this.phase === 'final' && this.shout(this.convida(), gana));
    this.at(perdi ? 5.2 : 8.6, () => this.phase === 'final' && this.rocola.carro());
    // Corte a la calle: los que ganaron la agarran para ellos.
    w.cam.stopTrack();
    w.despeja();
    w.fiesta(this.teams, gana, perdi ? (my as 0 | 1) : gana).forEach(({ a, gano }) => {
      const cara = (): void => {
        if (this.phase !== 'final') return;
        const u = Math.random();
        // El que se esta riendo con el cuerpo se rie con la cara.
        const rie = a.gente.nombre.startsWith('risa') || a.gente.nombre.startsWith('burla');
        a.face.set(gano ? (rie || u < 0.3 ? 'risa' : u < 0.8 ? 'festejo' : 'sonrisa') : u < 0.65 ? 'pena' : u < 0.9 ? 'rabia' : 'sorpresa', 3);
        this.at(1.3 + Math.random() * 1.5, cara);
      };
      cara();
    });
    const [t1, t2, t3] = perdi ? [SHOTS.pena, SHOTS.pena2, SHOTS.penaPizarra] : [SHOTS.fiesta, SHOTS.fiesta2, SHOTS.fiestaPizarra];
    w.cam.go(t1, 0);
    w.cam.go(t2, 7);
    const z = perdi ? -7.4 : -4.7;
    for (let i = 0; i < 5; i++) {
      this.at(0.15 + i * 0.85, () => {
        w.fx.confetti({ x: (Math.random() - 0.5) * 2.6, y: 3.9, z: z - Math.random() * 1.5 }, 3.2, 130);
        if (i % 2 === 0) this.audio.sfx('papelillo', { gain: 0.6, pan: Math.random() - 0.5 });
      });
    }
    // Se destapan las frias para el brindis.
    for (const t of [2.5, 3.05, 3.9]) this.at(t, () => this.phase === 'final' && this.audio.sfx('destapa', { gain: 0.6, pan: Math.random() * 1.2 - 0.6, rate: 0.95 + Math.random() * 0.1, wet: 0.2 }));
    this.at(5.1, () => this.phase === 'final' && this.audio.sfx('vidrio', { gain: 0.55, pan: 0.2, wet: 0.25 }));
    const [v0, v1] = this.teams;
    this.ui.banner(msg, { size: 'grande', kind: perdi ? 'malo' : 'bueno', sub: `${v0.name} ${m.score[0]}, ${v1.name} ${m.score[1]}`, ms: 2900 });
    const mode = this.mode;
    this.at(4.4, () => {
      w.cam.go(t3, 1.6);
      this.ui.final(m, this.views(), msg, {
        onAgain: () => {
          if (mode === 'online' || mode === 'demo') {
            this.showMenu();
            if (mode === 'online') this.openLobby();
          } else this.start(mode, this.settings);
        },
        onExit: () => this.showMenu(),
      });
    });
  }

  // ------------------------------------------------------------------ pausa

  pause(): void {
    if (this.paused || this.phase === 'menu' || this.phase === 'intro' || this.phase === 'final') return;
    if (this.ui.sheetOpen) return;
    this.paused = true;
    this.ui.cierraDisco();
    this.audio.tension(1);
    this.ui.pause({
      onResume: () => this.resume(),
      onRestart: () => {
        this.resume();
        if (this.mode === 'online' || this.mode === 'demo') this.showMenu();
        else this.start(this.mode, this.settings);
      },
      onExit: () => {
        this.resume();
        this.showMenu();
      },
      onSettings: () =>
        this.ui.settings(
          this.settings,
          (s) => this.guardaAjustes(s),
          () => {
            this.paused = false;
            this.ui.closeSheet();
            this.pause();
          },
          this.ficha(),
        ),
      onRocola: () =>
        this.abreRocola(() => {
          this.paused = false;
          this.ui.closeSheet();
          this.pause();
        }),
      onHow: () =>
        this.ui.how(() => {
          this.paused = false;
          this.ui.closeSheet();
          this.pause();
        }),
    });
  }

  /** Con que se esta dibujando y a que paso: sirve para saber que le pesa a cada equipo. */
  private ficha(): string {
    const { info, tier, pixelSize, medida } = this.gfx;
    const como = info.webgpu ? 'WebGPU' : 'WebGL2';
    return `${como} · ${tier.label} · ${pixelSize[0]}×${pixelSize[1]} · ${Math.round(1000 / medida.cuadro)} cps · ${medida.cpu.toFixed(1)} ms`;
  }

  private resume(): void {
    this.paused = false;
    this.ui.closeSheet();
    this.audio.tension(this.phase === 'vivo' ? 0.9 : 0.25);
  }

  // ------------------------------------------------------------- en linea

  private openLobby(): void {
    const trae = import('../net/session').then(({ openLobby }) => {
      // Mientras llegaba se fueron a jugar otra cosa.
      if (this.phase !== 'menu') return;
      openLobby(this.ui, this.settings, {
        onStart: (net, seed, localHome, cfg) => {
          net.onClose = () => this.seFue('Tu pana se desconectó o se fue la señal.');
          this.start('online', { ...this.settings, ...cfg }, { seed, localHome, net });
        },
        onBack: () => this.ui.closeSheet(),
        onTwo: () => this.elegir('dos'),
        onReglas: () => {
          const listo = (): void => this.openLobby();
          this.elegir('online', (s) => (this.guardaAjustes(s), listo()), listo);
        },
      });
    });
    trae.catch(() => this.phase === 'menu' && this.ui.notice('No hay señal', 'El juego en línea no terminó de cargar. Revisa la conexión y vuelve a abrir el juego.', 'Volver', () => this.ui.closeSheet()));
  }

  private onNet(msg: NetMsg): void {
    if (this.mode !== 'online') return;
    if (msg.t === 'listo') {
      this.netListo = Math.max(this.netListo, msg.n ?? 0);
      if (this.phase === 'apunta') this.ui.tip(null);
    } else if (msg.t === 'pitch' && msg.call) {
      this.net?.send({ t: 'va', n: msg.n });
      if (this.phase === 'espera' && !this.sim) {
        this.ui.tip(null);
        this.startPitch(msg.call, msg.clipAt ?? 0);
      } else this.netPending = { call: msg.call, clipAt: msg.clipAt ?? 0 };
    } else if (msg.t === 'va') {
      if (msg.n === this.pitchNo) this.rtt = Math.max(0.02, Math.min(1.5, performance.now() / 1000 - this.netSalio));
    } else if (msg.t === 'swing' && msg.input) {
      if (msg.n !== this.pitchNo) return;
      this.netSwing = msg.input;
      const sim = this.sim;
      if (sim && this.phase === 'vivo' && !sim.swing) {
        if (sim.tick <= msg.input.tick) sim.queueSwing(msg.input);
        else this.rewindWithSwing(msg.input);
      }
    } else if (msg.t === 'mano' && msg.pasos) {
      if (msg.n !== this.pitchNo || !this.sim) return;
      this.sim.sigueMano(msg.pasos);
      this.manoHasta = (msg.hasta ?? 0) >= 1e5 ? Infinity : (msg.hasta ?? 0);
    } else if (msg.t === 'result') {
      if (msg.n !== this.pitchNo) return;
      this.netResult = msg;
      const sim = this.sim;
      if (sim && msg.swing && !sim.swing && !this.netSwing) this.rewindWithSwing(msg.swing);
      // Un jonron se canta antes de que la chapa caiga: aqui puede estar todavia en el aire.
      if (this.awaitingResult && this.sim?.outcome) this.resolve();
    } else if (msg.t === 'bye') this.seFue('Tu pana se fue del juego.');
  }

  private seFue(txt: string): void {
    if (this.mode !== 'online' || this.phase === 'final' || this.phase === 'menu') return;
    this.net?.close();
    this.net = null;
    this.ui.notice('Se acabó la partida', txt, 'Al menú', () => this.showMenu());
  }

  /**
   * En la pantalla de quien lanza, el impulso se estira lo que tarda la senal en
   * ir y volver. Asi, cuando la chapa llega al plato, ya se sabe si el otro le
   * hizo swing y el batazo sale derecho, sin brincos.
   */
  private ritmoRed(sim: PlaySim): number {
    const falta = sim.tRelease - sim.time;
    if (falta <= 0.01) return 1;
    const llevo = performance.now() / 1000 - this.netSalio - sim.time;
    const debo = Math.max(0, this.rtt + 0.07 - llevo);
    return Math.max(0.22, falta / (falta + debo));
  }

  /** El swing del otro llego tarde: se rehace la jugada hasta el instante actual con el swing puesto. */
  private rewindWithSwing(input: SwingInput): void {
    const old = this.sim;
    if (!old) return;
    const sim = new PlaySim(old.cfg);
    sim.queueSwing(input);
    const until = old.tick;
    while (sim.tick < until && sim.phase !== 'listo') sim.step();
    this.sim = sim;
    if (this.ultima) this.ultima.sim = sim;
    this.netSwing = input;
    // Con el swing puesto la jugada puede seguir: ya se resolvera cuando termine.
    if (sim.phase !== 'listo') this.awaitingResult = false;
    // Solo se presentan los eventos nuevos desde el swing.
    this.evIdx = sim.events.findIndex((e) => e.tick >= input.tick && e.type !== 'suelta');
    if (this.evIdx < 0) this.evIdx = sim.events.length;
  }

  // ----------------------------------------------------------------- teclas

  private onKey(e: KeyboardEvent, down: boolean): void {
    const k = e.key.toLowerCase();
    if (down) this.keys.add(k);
    else this.keys.delete(k);
    if (down && e.repeat) return;
    if (this.phase === 'intro') {
      if (down) this.intro?.salta();
      return;
    }
    if (down && k === 'escape') {
      if (this.paused) this.resume();
      else this.pause();
      return;
    }
    if (down && k === 'f' && !e.metaKey && !e.ctrlKey) this.ui.pidePantalla();
    if (down && k === 'f3') {
      this.debug = !this.debug;
      if (!this.debug) this.ui.debug(null);
    }
    if (this.paused || this.ui.sheetOpen) return;
    if (this.phase === 'apunta' || this.phase === 'impulso') {
      if (down && (k === ' ' || k === 'enter')) {
        e.preventDefault();
        if (this.phase === 'apunta') {
          this.keyPull = true;
          this.padDown();
        }
      } else if (!down && (k === ' ' || k === 'enter') && this.keyPull) {
        this.keyPull = false;
        this.padUp({ effort: this.pull, side: 0, tap: this.pull < 0.12 });
      } else if (down && this.phase === 'apunta' && (k === 'q' || k === 'e')) {
        const usable = PITCHES.filter((p) => p.cost <= this.match.power[this.fldTeam]);
        const i = usable.findIndex((p) => p.id === this.selected);
        this.selected = usable[(i + (k === 'e' ? 1 : usable.length - 1)) % usable.length].id;
        this.enterAim();
        this.ui.callout(PITCH_BY_ID[this.selected].name, PITCH_BY_ID[this.selected].blurb, 1800);
      }
    } else if (this.phase === 'vivo' || this.phase === 'espera') {
      if (down && (k === ' ' || k === 'z')) {
        e.preventDefault();
        this.swing(false);
      } else if (down && k === 'x') this.swing(true);
    }
  }

  private keyAim(dt: number): void {
    const K = this.keys;
    const dx = (K.has('arrowright') || K.has('d') ? 1 : 0) - (K.has('arrowleft') || K.has('a') ? 1 : 0);
    const dy = (K.has('arrowdown') || K.has('s') ? 1 : 0) - (K.has('arrowup') || K.has('w') ? 1 : 0);
    if (!dx && !dy) return;
    const px = this.ui.u * 30 * dt;
    if (this.phase === 'apunta' || this.phase === 'impulso') this.moveAim(dx * px, dy * px);
    else if (this.ata.viva && this.atajoYo) this.sim && this.ata.mueve(this.sim, dx * px * 2.6, dy * px * 2.6);
    else if (this.view === 'batter') this.movePci(dx * px * 2.2, dy * px * 2.2);
  }

  // -------------------------------------------------------------- por cuadro

  frame(dtReal: number): void {
    const w = this.world;
    const dt = this.paused ? 0 : dtReal;
    this.clock += dt;
    if (this.paused) this.ui.cortina.oculta();
    else {
      this.ui.cortina.frame(dt);
      // Temporizadores.
      for (let i = 0; i < this.timers.length; ) {
        if (this.timers[i].t <= this.clock) {
          const fn = this.timers[i].fn;
          this.timers.splice(i, 1);
          fn();
        } else i++;
      }
      this.keyAim(dt);
      this.charla();
      this.sigueRetrato(dt);
      this.stepPitchHold(dt);
      if (this.phase === 'intro') {
        if (this.intro?.activo) this.simScale = this.intro.frame(dt);
        else {
          this.simScale = 1;
          this.world.syncPlay(null, 0, dt);
        }
      } else if (this.repe) this.stepRepe(dt);
      else {
        this.susp.update(dt, this.sim, {
          fase: this.phase,
          localBat: this.view === 'batter' && this.isLocalHuman(this.teams[this.batTeam].control) && !this.swung,
          m: this.match,
          enLinea: this.mode === 'online',
          swung: () => {
            // Ya cruzo el plato: darle al boton ahora no cuenta.
            this.swung = true;
            this.ui.controlsHide();
            this.world.reticles.group.visible = false;
          },
        });
        this.stepSim(dt);
        this.susp.camara(dt, this.sim);
      }
    }
    const post = this.gfx.post;
    post.flash.value = Math.max(0, post.flash.value - dtReal * 2.6);
    this.audio.update();
    const grita = this.audio.speaker ? w.actorForVoice(this.audio.speaker, this.audio.dijo?.de) : null;
    this.audio.lugar(grita ? this.lado(grita.root.position) : 0, this.lado(w.stage.landmarks.radio ?? w.stage.landmarks.carro ?? { x: -2.15, y: 0.7, z: -17 }));
    // La gente lleva la musica, mas cuando suena el carro. Con la chapa en el aire se les olvida.
    this.parranda.update(dtReal, this.settings.music, this.phase === 'intro' ? 0 : this.phase === 'vivo' ? 0.6 : 1);
    w.musica(this.audio.golpe(), this.phase === 'vivo' ? 0.2 : this.audio.estado.carro ? 1 : 0.75);
    w.update(dt, this.simScale, this.audio.level, grita);
    if (this.debug) {
      const s = this.sim;
      this.ui.debug(
        `${this.gfx.info.name}\n${this.gfx.tier.label} x${this.gfx.renderScale.toFixed(2)} ${this.gfx.pixelSize.join('x')}\nfase ${this.phase} sim ${s ? s.phase + ' t' + s.tick : '-'}\nvista ${this.view} escala ${this.simScale.toFixed(2)}`,
      );
    }
  }

  /** El que celebra brinca y se agacha: que la cara no se salga del cuadro. */
  private sigueRetrato(dt: number): void {
    const r = this.retrato;
    if (!r) return;
    const s = closeUp(r.a.headPoint(this.tmpV), r.facing, r.lado, 2.3, 19);
    const k = 1 - Math.exp(-dt * 4.5);
    r.toma.pos.lerp(s.pos, k);
    r.toma.look.lerp(s.look, k * 1.25);
  }

  private stepPitchHold(dt: number): void {
    if (this.phase !== 'impulso') return;
    if (this.keyPull) this.pull = Math.min(1, this.pull + dt * 1.25);
    if (this.envio) this.world.pitcher?.pitch.halar(this.envio, this.pull);
    // El aro va y viene; con mas brazo va mas rapido.
    const period = 1.05 - 0.5 * this.pull;
    this.ring += (this.ringDir * dt) / period;
    if (this.ring >= 1) {
      this.ring = 1;
      this.ringDir = -1;
    } else if (this.ring <= 0) {
      this.ring = 0;
      this.ringDir = 1;
    }
    this.ui.padState(this.ring * 100, this.ring > 0.9 ? '¡ya!' : this.pull < 0.15 ? (this.ui.alReves ? 'empuja hacia arriba' : 'hala hacia abajo') : this.pull > 0.85 ? 'a fondo' : 'suelta cuando cierre');
    this.world.cam.setPush(this.pull * 0.6);
  }

  /** Si la chapa se frena cuando viene llegando. En linea lo escogio quien abrio la sala. */
  private get conLenta(): boolean {
    return this.mode === 'online' ? this.netLenta : this.settings.lenta;
  }

  /** La calle se apaga un pelo y se oye venir la chapa. */
  private oyeLento(on: boolean, prog: number): void {
    if (on !== this.lentoOido) {
      this.lentoOido = on;
      this.audio.lento(on ? 0.3 : 0);
    }
    if (on) this.audio.lazo('zumbido_chapa', 0.2 + 0.4 * prog, 0.8);
    else if (!this.susp.estado.frenado) this.audio.lazo('zumbido_chapa', 0);
  }

  private stepSim(dt: number): void {
    const sim = this.sim;
    const w = this.world;
    const demo = this.phase === 'menu';
    if (!sim || (this.phase !== 'vivo' && this.phase !== 'menu' && this.phase !== 'muestra')) {
      w.syncPlay(null, 0, dt);
      if (this.phase === 'espera' && this.view === 'batter' && this.isLocalHuman(this.teams[this.batTeam].control)) w.reticles.setPci(this.pci.x, this.pci.y, false, 0);
      return;
    }
    const bc = this.teams[this.batTeam].control;
    const localBat = this.isLocalHuman(bc) && this.view === 'batter' && !demo;
    let scale = 1;
    let prog = 0;
    const viene = sim.phase === 'vuelo' && !sim.contact;
    if (viene) {
      prog = camino(sim);
      // En linea los dos lados van al mismo paso, si no el que lanza se adelanta.
      if (localBat || this.mode === 'online') scale = reloj(sim, this.diff, this.conLenta);
    }
    if (localBat) {
      this.oyeLento(scale < 0.6, prog);
      w.faro = viene ? 1 : 0;
    }
    const mando = this.mode === 'online' && this.phase === 'vivo' && this.view === 'pitcher';
    if (mando && sim.time < sim.tRelease) scale = this.ritmoRed(sim);
    const juega = !!this.ata.viva && sim.atajando;
    if (juega) scale = this.ritmoAtajada(sim, dt);
    else if (!demo) scale = this.susp.ritmo(sim, scale, dt);
    if (this.hitStop > 0) {
      this.hitStop -= dt;
      scale = 0.03;
    }
    this.simScale += (scale - this.simScale) * Math.min(1, dt * 16);
    if (sim.phase !== 'listo') {
      this.acc += dt * this.simScale;
      let guard = 0;
      while (this.acc >= DT && guard++ < 60) {
        if (sim.tick >= this.manoHasta) {
          this.acc = DT * 0.5;
          break;
        }
        sim.step();
        this.acc -= DT;
        if (simDone(sim)) break;
      }
      if (guard >= 60) this.acc = 0;
    }
    if (juega) this.cuentaMano(sim, dt);
    while (this.evIdx < sim.events.length) this.onSimEvent(sim.events[this.evIdx++], demo);
    w.syncPlay(sim, this.acc / DT, dt);

    // Mira del bateador, pista y ayuda.
    if (localBat && sim.phase !== 'en_juego' && sim.phase !== 'listo') {
      const d = this.diff;
      const p = pista(sim, d);
      const asoma = d.id === 'facil' ? 0.12 : d.id === 'normal' ? 0.2 : 0.3;
      const ve = !!p && this.settings.rastro && prog > asoma;
      w.reticles.setHint(p?.x ?? 0, p?.y ?? 0, ve ? Math.min(0.9, (prog - asoma) * 5) : 0);
      if (p && !sim.swing) {
        const k = d.aimAssist * Math.min(1, prog * 1.4) * dt * 7;
        this.pci.x += (p.x - this.pci.x) * Math.min(1, k);
        this.pci.y += (p.y - this.pci.y) * Math.min(1, k);
      }
      this.pciPulse = Math.max(0, this.pciPulse - dt * 4);
      // Verde cuando esta puesta por donde viene, como la mano cuando ataja.
      if (!sim.swing) this.puesta = ve && d.aro && Math.hypot(p!.x - this.pci.x, p!.y - this.pci.y) < d.batR + CHAPA_R;
      w.reticles.setPci(this.pci.x, this.pci.y, this.puesta, this.pciPulse);
      w.reticles.setAro(viene && !sim.swing && d.aro && this.settings.rastro ? falta(sim) : null);
      this.gfx.post.focusFx.value += ((prog > 0.3 && prog < 1.1 ? Math.min(0.6, (1 - this.simScale) * 1.6) : 0) - this.gfx.post.focusFx.value) * Math.min(1, dt * 8);
    }
    if (this.ata.viva) {
      const puesta = this.ata.puesta;
      this.ata.cuadro(sim, dt, this.atajoYo);
      if (this.ata.puesta && !puesta) this.audio.sfx('ui_elegir', { rate: 1.25, gain: 0.45 });
      if (sim.atajando) this.gfx.post.focusFx.value += (0.9 - this.gfx.post.focusFx.value) * Math.min(1, dt * 7);
    }
    // Donde va a caer: aro en el piso para el que fildea o mira.
    if (sim.phase === 'en_juego' && sim.chapa.mode === 'air' && !demo && !this.ata.viva && !this.susp.encima) {
      const c = sim.chapa;
      const vy = c.v.y;
      const disc = vy * vy + 2 * GRAVITY * Math.max(0, c.p.y);
      const t = (vy + Math.sqrt(disc)) / GRAVITY;
      if (t > 0.25) w.fx.setMarker({ x: c.p.x + c.v.x * t * 0.8, z: c.p.z + c.v.z * t * 0.8 }, Math.min(0.85, t));
      else w.fx.setMarker(null);
    } else w.fx.setMarker(null);

    if (sim.phase === 'listo') {
      if (demo) {
        const o = sim.outcome!;
        applyOutcome(this.match, o);
        this.sim = null;
        this.world.clearRattle();
        this.at(0.7, () => {
          if (this.phase !== 'menu') return;
          const vuelta = this.world.pitcherIdle();
          this.world.batterIdle();
          this.at(Math.max(0.9, vuelta), () => this.demoPitch());
        });
      } else if (this.phase === 'vivo' && (!this.awaitingResult || this.netResult)) {
        this.resolve();
      }
    } else if (this.phase === 'vivo' && !this.awaitingResult && sim.outcome?.type === 'jonron' && !sim.outcome.premio && (sim.tick - sim.outcome.tick) * DT > 1.25) {
      // Ya se fue y no le dio a nada mas: se canta sin esperar a que caiga.
      this.resolve();
    } else if (this.phase === 'vivo' && !this.awaitingResult && sim.outcome && this.susp.yaSeVio && (sim.tick - sim.outcome.tick) * DT > 0.34) {
      // La camara ya mostro si entro o no: se canta de una vez.
      this.resolve();
    }
  }

  // --------------------------------------------- guardar entre recargas

  snapshot(): unknown {
    if (this.phase === 'menu' || this.mode === 'demo' || this.mode === 'online') return {};
    return { lugar: this.world.lugar, mode: this.mode, match: this.match, seed: this.seed, pitchNo: this.pitchNo };
  }

  restore(data: any): boolean {
    if (!data || !data.match || (data.mode !== 'cpu' && data.mode !== 'dos')) return false;
    this.start(data.mode, { ...this.settings, lugar: this.world.lugar }, { seed: data.seed });
    this.clearTimers();
    this.match = data.match as MatchState;
    this.pitchNo = data.pitchNo ?? 0;
    this.sideKey = '';
    this.at(0.6, () => this.nextPitch());
    return true;
  }
}

function simDone(sim: PlaySim): boolean {
  return sim.phase === 'listo';
}
