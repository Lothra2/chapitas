// La rocola: que suena y de donde sale. En el menu y en el turno la cancion va de
// frente. Entre innings sigue la misma, pero por las cornetas del carro. Cuando se
// juega el partido alguien apaga el carro y queda la tension sola.

import type { AudioEngine } from './engine';

export type EmisoraId = 'mezcla' | 'regueton' | 'playa' | 'rumba' | 'esquina' | 'changa' | 'pistas' | 'nada';

export interface Emisora {
  id: EmisoraId;
  nombre: string;
  sub: string;
}

export const EMISORAS: Emisora[] = [
  { id: 'mezcla', nombre: 'De todo', sub: 'un poquito de cada una' },
  { id: 'regueton', nombre: 'Reguetón', sub: 'del bueno, del 2005' },
  { id: 'playa', nombre: 'Playero', sub: 'cava, arena y cornetas' },
  { id: 'rumba', nombre: 'Rumba', sub: 'cumbia, gaita y bachata' },
  { id: 'esquina', nombre: 'La esquina', sub: 'rap, ska y pop rock' },
  { id: 'changa', nombre: 'Changa', sub: 'raptor house' },
  { id: 'pistas', nombre: 'Solo pistas', sub: 'sin que nadie cante' },
  { id: 'nada', nombre: 'Apagada', sub: 'la calle y ya' },
];

export const emisoraValida = (x: unknown): EmisoraId => EMISORAS.find((e) => e.id === x)?.id ?? 'mezcla';

export interface Cancion {
  id: string;
  titulo: string;
  quien: string;
  genero: string;
  emisora: EmisoraId;
  /** Acaba de llegar a la rocola. */
  estreno?: boolean;
}

type Momento = 'menu' | 'turno' | 'brava' | 'carro' | 'callada';

export class Rocola {
  emisora: EmisoraId = 'mezcla';
  /** La que esta puesta, aunque ahora mismo este callada. */
  actual: Cancion | null = null;
  /** Empezo a sonar una cancion. */
  alCambiar: ((c: Cancion) => void) | null = null;
  /** Cambio algo de lo que muestra el reproductor. */
  alMover: (() => void) | null = null;
  /** La paro el jugador. */
  parada = false;
  /** El jugador pidio algo en plena jugada brava: suena lo suyo y no la tension. */
  private manda = false;
  /** Las que ya pasaron, para poder devolverse. */
  private historia: Cancion[] = [];
  private momento: Momento = 'callada';
  /** Estan escogiendo en la pantalla de la rocola: se oye de frente, pase lo que pase. */
  private escogiendo = false;
  private todas: Cancion[] | null = null;
  private bolsa: Cancion[] = [];
  /** Por que segundo iba cuando la callaron. */
  private iba = 0;
  private vuelta = 0;
  private oidas = new Set<string>();
  private tema = false;
  /** La que esta puesta la pidio quien juega: no se le quita. */
  private pedida = false;

  constructor(private audio: AudioEngine) {
    audio.alTerminar = (n) => {
      if (this.tema) {
        this.tema = false;
        return this.aplica(0.05);
      }
      if (this.actual?.id !== n) return;
      this.elige();
      this.pedida = false;
      this.suena(0.05);
    };
    audio.alEmpezar = (n, desde) => {
      if (this.actual?.id !== n) return;
      this.iba = 0;
      this.oidas.add(n);
      if (!desde) this.alCambiar?.(this.actual);
      this.alMover?.();
    };
  }

  /** Todas las canciones que trae el manifiesto, en su orden. */
  get canciones(): Cancion[] {
    if (!this.todas || !this.todas.length) this.todas = this.audio.canciones();
    return this.todas;
  }

  /** Las que pasan por una emisora. */
  deEmisora(id: EmisoraId): Cancion[] {
    return id === 'mezcla' ? this.canciones : this.canciones.filter((c) => c.emisora === id);
  }

  /** Las emisoras que tienen algo que poner. */
  get emisoras(): Emisora[] {
    return EMISORAS.filter((e) => e.id === 'pistas' || e.id === 'nada' || this.deEmisora(e.id).length > 0);
  }

  // ------------------------------------------------------- lo que pide el juego

  /** Viene sonando el tema del intro: en el menu se deja hasta que se acabe o pidan otra cosa. */
  presenta(): void {
    this.tema = this.emisora !== 'nada';
  }

  /** Al abrir el juego la primera que suena es `delLugar`, o el tema de siempre. */
  menu(delLugar?: string): void {
    if (!this.actual) this.deAqui(delLugar);
    this.pasa('menu', 1.2);
  }

  /**
   * Empieza un partido: mientras presentan, la musica se oye desde el carro. Si el
   * lugar tiene su cancion y todavia no ha sonado, entra con el partido. Si lo que
   * suena lo pidio quien juega, espera su turno.
   */
  empieza(delLugar?: string): void {
    if (this.deAqui(delLugar) && !this.pedida && !this.parada) {
      this.elige();
      this.iba = 0;
    }
    this.vuelta = 0;
    this.pasa(this.emisora === 'pistas' ? 'callada' : 'carro', 0.6);
  }

  /** Empieza un turno. `brava` es que se esta jugando el partido. */
  turno(brava: boolean): void {
    this.manda = false;
    this.pasa(brava ? 'brava' : 'turno', 1.4);
  }

  /** Cambio de inning: la musica se va para el carro. */
  carro(): void {
    this.vuelta++;
    this.pasa('carro', 0.9);
  }

  calla(fade = 0.6): void {
    this.pasa('callada', fade);
  }

  // --------------------------------------------------- lo que pide el jugador

  /** Abrieron o cerraron la pantalla de la rocola. */
  escoge(on: boolean): void {
    this.escogiendo = on;
    this.aplica(0.4);
  }

  pon(id: EmisoraId): void {
    this.toma();
    if (id === this.emisora) return this.aplica(0.3);
    this.emisora = id;
    this.bolsa = [];
    const sirve = this.actual && this.deEmisora(id).some((c) => c.id === this.actual!.id);
    if (!sirve) {
      this.actual = null;
      this.iba = 0;
    }
    this.aplica(0.5);
  }

  /** Una en particular. Si la emisora no la pasa, se cambia a la mezcla. */
  toca(id: string): void {
    const c = this.canciones.find((x) => x.id === id);
    if (!c) return;
    this.toma();
    if (!this.deEmisora(this.emisora).includes(c)) {
      this.emisora = 'mezcla';
      this.bolsa = [];
    }
    this.pasada();
    this.actual = c;
    this.iba = 0;
    this.bolsa = this.bolsa.filter((x) => x.id !== id);
    this.aplica(0.35);
  }

  siguiente(): void {
    if (this.sinCanciones) return this.pon('mezcla');
    this.toma();
    this.elige();
    this.aplica(0.35);
  }

  /** Como en cualquier reproductor: primero vuelve al comienzo, y si esta empezando, a la de antes. */
  anterior(): void {
    if (this.sinCanciones || !this.actual) return this.siguiente();
    const va = this.audio.vaLaMusica(this.actual.id) || this.iba;
    this.toma();
    this.iba = 0;
    const antes = va > 4 ? null : this.historia.pop();
    if (antes) {
      this.bolsa.unshift(this.actual);
      this.actual = antes;
    } else if (this.audio.reinicia(this.actual.id)) return this.alMover?.();
    this.aplica(0.2);
  }

  /** El boton de parar y seguir. */
  pausa(): void {
    if (this.sonando) {
      this.parada = true;
      this.aplica(0.12);
    } else if (this.emisora === 'nada') this.pon('mezcla');
    else {
      this.toma();
      this.aplica(0.12);
    }
  }

  /** Saca el disco y mete el otro. */
  otroDisco(): void {
    const discos = this.emisoras.filter((e) => e.id !== 'nada');
    const i = discos.findIndex((e) => e.id === this.emisora);
    this.pon(discos[(i + 1) % discos.length].id);
  }

  /** Se oye algo de la rocola ahora mismo. */
  get sonando(): boolean {
    if (this.parada || this.emisora === 'nada') return false;
    const m = this.ahora;
    return m !== 'callada' && m !== 'brava';
  }

  get sinCanciones(): boolean {
    return this.emisora === 'nada' || this.emisora === 'pistas';
  }

  // ------------------------------------------------------------------- por dentro

  /** Pone de primera la cancion del lugar, si todavia no ha sonado. */
  private deAqui(id?: string): boolean {
    const c = this.emisora === 'mezcla' && id && this.actual?.id !== id && !this.oidas.has(id) ? this.canciones.find((x) => x.id === id) : null;
    if (c) this.bolsa = [c, ...this.bolsa.filter((x) => x.id !== c.id)];
    return !!c;
  }

  private pasa(m: Momento, fade: number): void {
    this.momento = m;
    this.aplica(fade);
  }

  /** El jugador metio la mano: lo que pida suena ya. */
  private toma(): void {
    this.parada = false;
    this.manda = true;
    this.pedida = true;
  }

  private get ahora(): Momento {
    return this.escogiendo ? 'menu' : this.manda && this.momento === 'brava' ? 'turno' : this.momento;
  }

  private pasada(): void {
    if (!this.actual) return;
    this.historia.push(this.actual);
    if (this.historia.length > 20) this.historia.shift();
  }

  /** Lo que tiene que estar sonando segun la emisora y el momento. */
  private aplica(fade: number): void {
    this.arma(fade);
    this.alMover?.();
  }

  private arma(fade: number): void {
    const a = this.audio;
    const m = this.ahora;
    if (this.tema && m === 'menu' && !this.escogiendo && !this.manda && !this.parada) return;
    this.tema = false;
    if (this.parada) {
      if (this.actual) this.iba = a.vaLaMusica(this.actual.id) || this.iba;
      void a.music(null, fade, undefined, true);
      void a.radio(false);
      return;
    }
    if (this.emisora === 'nada') {
      void a.music(null, fade);
      void a.radio(false);
      return;
    }
    if (this.emisora === 'pistas') {
      a.porElCarro(false);
      void a.radio(m === 'carro');
      const n = m === 'menu' ? 'tema_menu' : m === 'brava' ? 'tension' : m === 'turno' ? (this.vuelta % 2 ? 'duelo_b' : 'duelo_a') : null;
      void a.music(n, fade);
      return;
    }
    void a.radio(false);
    if (m === 'callada' || m === 'brava') {
      if (this.actual) this.iba = a.vaLaMusica(this.actual.id) || this.iba;
      if (m === 'brava') a.porElCarro(false);
      void a.music(m === 'brava' ? 'tension' : null, fade);
      return;
    }
    a.porElCarro(m === 'carro');
    if (!this.actual) this.elige();
    this.suena(fade);
  }

  private suena(fade: number): void {
    if (!this.actual || !this.sonando) return;
    void this.audio.music(this.actual.id, fade, this.iba || undefined);
    if (this.bolsa[0]) this.audio.adelanta(this.bolsa[0].id);
  }

  /** Saca la proxima de la bolsa. No se repite hasta que pasen todas. */
  private elige(): void {
    const lista = this.deEmisora(this.emisora);
    const antes = this.actual?.id;
    this.pasada();
    this.iba = 0;
    if (!this.bolsa.length) {
      this.bolsa = [...lista];
      for (let i = this.bolsa.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [this.bolsa[i], this.bolsa[j]] = [this.bolsa[j], this.bolsa[i]];
      }
      // La primera de la noche es siempre el tema del juego.
      if (this.emisora === 'mezcla' && !this.oidas.size) this.bolsa.sort((a, b) => +(b === lista[0]) - +(a === lista[0]));
      if (this.bolsa.length > 1 && this.bolsa[0].id === antes) this.bolsa.push(this.bolsa.shift()!);
    }
    this.actual = this.bolsa.shift() ?? null;
  }
}
