// La parranda: lo que suena en la calle de la Parroquia un viernes. Cada carro con
// su musica, la gente que brinda y se rie, la mano que busca la ultima en el hielo.
// Todo sale del sitio donde pasa, y bajito: la cancion del juego es la que manda.

import type { AudioEngine } from '../audio/engine';
import type { Bulla } from '../gfx/gentio';
import type { World } from './world';
import { Rng } from '../sim/rng';

interface Punto {
  x: number;
  y: number;
  z: number;
}

interface Carro {
  p: Punto;
  /** Lo que tiene puesto, y lo que pone si el juego esta tocando esa misma. */
  discos: string[];
  suena: string | null;
  /** Lo que le falta para volver: le cayo una chapa adentro. */
  mudo: number;
}

/** Cuantos carros tienen la musica prendida a la vez. Con mas ya no es musica, es bulla. */
const CARROS = 3;
/** A estos metros de la camara un carro se oye a su nivel. Mas cerca sube apenas: no puede taparle la cancion al juego. */
const A_SU_NIVEL = 9;
const DE_CERCA = 1.15;
/** El nivel de los carros: con la cancion del juego de frente, cuando sale de otro carro mas de la calle, y con el juego callado. */
const POR_DEBAJO = 0.62;
const ENTRE_CARROS = 0.9;
const DE_FRENTE = 2.6;
/** Un hilo de sonido, para que el disco siga corriendo mientras esta mudo. */
const HILO = 1e-4;
/** De la boca de una maleta a lo que cae o suena en ella. */
const EN_LA_MALETA = 1.6;
/** Lo que se espera para volver a oir lo mismo en otro grupo, en segundos. */
const DESCANSO: Record<Bulla, number> = { brindis: 0, risa: 8, salud: 6, dentro: 25 };

export class Parranda {
  private carros: Carro[] = [];
  /** La noche que hay que prender en cuanto esten los discos. */
  private noche: number | null = null;
  private nivel = POR_DEBAJO;
  private cada = 0;
  private falta = 5;
  private hora = 0;
  private bulla = 1;
  private sono: Partial<Record<Bulla, number>> = {};

  constructor(
    private readonly audio: AudioEngine,
    private readonly world: World,
    /** Donde esta parado el que oye, y de que lado de la pantalla le queda algo. */
    private readonly oido: Punto,
    private readonly lado: (p: Punto) => number,
  ) {
    if (world.gentio) world.gentio.alSonar = (que, p) => this.oye(que, p);
  }

  /** Otro juego: otros carros prendidos y otros discos. */
  llega(semilla: number): void {
    this.calla();
    this.noche = semilla;
  }

  calla(): void {
    for (const c of this.carros) if (c.suena) this.audio.lazo(c.suena, 0);
    this.carros = [];
    this.noche = null;
  }

  private prende(semilla: number, discos: string[]): void {
    const r = new Rng(semilla ^ 0x5a17);
    const baraja = <T>(l: readonly T[]): T[] => {
      const q = [...l];
      for (let i = q.length - 1; i > 0; i--) {
        const j = r.int(i + 1);
        [q[i], q[j]] = [q[j], q[i]];
      }
      return q;
    };
    // El carro que toca la cancion del juego no pone otra.
    const { cornetas, landmarks } = this.world.stage;
    const radio = landmarks.radio;
    const donde = cornetas.filter((c) => !radio || Math.hypot(c.x - radio.x, c.z - radio.z) > EN_LA_MALETA);
    const d = baraja(discos);
    // Uno a cada lado de la calle y uno detras del plato: bate quien bate y lance quien lance, siempre hay algo sonando.
    const zona = (c: Punto): number => (c.z > 0 ? 2 : c.x < 0 ? 0 : 1);
    const van = baraja(donde).sort((a, b) => zona(a) - zona(b));
    const escogidos = van.filter((c, i) => i === 0 || zona(c) !== zona(van[i - 1])).slice(0, CARROS);
    this.carros = escogidos.map((p, i) => ({ p, discos: [d[i % d.length], d[(i + escogidos.length) % d.length]], suena: null, mudo: 0 }));
  }

  /** Cayo una chapa en esa maleta: a ese carro tambien se le va la musica. */
  corta(p: Punto, seg: number): void {
    for (const c of this.carros) if (Math.hypot(c.p.x - p.x, c.p.z - p.z) < EN_LA_MALETA) c.mudo = seg;
  }

  private lejos(p: Punto): number {
    return Math.hypot(p.x - this.oido.x, p.y - this.oido.y, p.z - this.oido.z);
  }

  /**
   * `volumen` es el que le pusieron a la musica. `bulla` es cuanto se oye la gente: menos
   * con la chapa viva, y nada en el intro.
   */
  update(dt: number, volumen: number, bulla: number): void {
    this.bulla = bulla;
    this.hora += dt;
    if (this.noche !== null) {
      const discos = this.audio.discosDeCarro;
      if (discos.length) {
        this.prende(this.noche, discos);
        this.noche = null;
      }
    }
    if (!this.carros.length) return;
    // El que quita la musica del juego se queda con la de la calle.
    const { musica: cancion, carro } = this.audio.estado;
    this.nivel += ((!cancion ? DE_FRENTE : carro ? ENTRE_CARROS : POR_DEBAJO) - this.nivel) * Math.min(1, dt / 0.9);
    for (const c of this.carros) c.mudo = Math.max(0, c.mudo - dt);
    if ((this.falta -= dt) <= 0) {
      this.falta = 7 + Math.random() * 10;
      if (bulla === 1) this.ruidito();
    }
    if ((this.cada -= dt) > 0) return;
    this.cada = 0.06;
    for (const c of this.carros) {
      const pone = volumen > 0 && bulla > 0 ? (c.discos.find((q) => q !== 'carro_' + cancion) ?? null) : null;
      if (c.suena && c.suena !== pone) this.audio.lazo(c.suena, 0);
      c.suena = pone;
      if (!pone) continue;
      // El de al lado manda y los demas quedan de fondo: con todos parejos no se entiende ninguno.
      const g = Math.min(DE_CERCA, Math.pow(A_SU_NIVEL / Math.max(3, this.lejos(c.p)), 1.4)) * this.nivel * Math.min(1.2, Math.sqrt(volumen / 0.7));
      this.audio.lazo(pone, c.mudo > 0 ? HILO : g, 1, this.lado(c.p) * 0.8);
    }
  }

  private suelta(name: string, p: Punto, gain: number, wet: number): void {
    if (!this.bulla) return;
    const k = Math.min(1, 7 / Math.max(4, this.lejos(p))) * this.bulla;
    this.audio.sfx(name, { gain: gain * k, pan: this.lado(p) * 0.8, wet });
  }

  /** Lo que hace la gente se oye en el momento en que lo hace. */
  private oye(que: Bulla, p: Punto): void {
    // Dos grupos que se rien seguidito suenan a risa grabada.
    if (this.hora - (this.sono[que] ?? -99) < DESCANSO[que]) return;
    this.sono[que] = this.hora;
    if (que === 'brindis') this.suelta('vidrio', p, 0.75, 0.25);
    else if (que === 'risa') this.suelta('risa', p, 0.8, 0.3);
    else this.suelta(que === 'dentro' ? 'brindis_dentro' : 'brindis_salud', p, 0.75, 0.3);
  }

  /** Lo que se oye suelto por ahi: una que se destapa, el hielo, la lata que se acabo. */
  private ruidito(): void {
    const { gentio, stage } = this.world;
    const quien = gentio?.conTrago();
    const r = Math.random();
    if (quien && r < 0.5) this.suelta(quien.que === 'botella' ? 'destapa' : 'lata', quien.p, 0.55, 0.22);
    else if (quien?.que === 'lata' && r < 0.65) this.suelta('lata_aplasta', quien.p, 0.6, 0.22);
    else if (stage.cavas.length) {
      // En la cava que tenga gente al lado. La primera es la que esta abierta, la de los que juegan.
      const con = stage.cavas.filter((c) => gentio?.cerca(c, 2.5));
      this.suelta('hielo', con[Math.floor(Math.random() * con.length)] ?? stage.cavas[0], 0.7, 0.22);
    }
  }
}
