// Toda la interfaz: menus, marcador, letreros y controles tactiles. Es HTML
// encima del lienzo. No guarda estado del juego: recibe datos y avisa toques.

import { h, clear, tap, suelta, sigueDedo, capSvg } from './dom';
import { Cortina } from './cortina';
import { dibujo } from './recorrido';
import type { Viewport } from '../core/viewport';
import { Pantalla, type CasoPantalla } from '../core/pantalla';
import type { Settings, Tier } from '../core/settings';
import type { MatchState } from '../sim/rules';
import type { PitchDef } from '../sim/pitches';
import { calcomaniaDe, type Lugar, type LugarId } from '../game/lugares';
import type { Cancion, Emisora, EmisoraId } from '../audio/rocola';
import { DIFFICULTY, DifficultyId } from '../sim/ai';

export interface TeamView {
  name: string;
  short: string;
  color: string;
}

export type Mode = 'cpu' | 'dos' | 'online';

/** Lo que la rocola le muestra a la pantalla y lo que se le puede pedir. */
export interface RocolaView {
  emisoras: Emisora[];
  emisora: EmisoraId;
  canciones: Cancion[];
  actual: Cancion | null;
  pon: (id: EmisoraId) => void;
  toca: (id: string) => void;
  siguiente: () => void;
}

/** Lo que muestra el reproductor que esta en la pantalla del juego, y sus botones. */
export interface DiscoView {
  /** null si el disco puesto no trae canciones. */
  actual: Cancion | null;
  disco: Emisora;
  pista: number;
  sonando: boolean;
  /** Todavia no arranca: se esta bajando. */
  leyendo: boolean;
  anterior: () => void;
  pausa: () => void;
  siguiente: () => void;
  otroDisco: () => void;
  lista: () => void;
}

export interface PadRelease {
  /** 0..1 cuanto halo. */
  effort: number;
  /** -1..1 que tan torcido solto. */
  side: number;
  /** Fue un toque sin halar. */
  tap: boolean;
}

export interface PlanItem {
  pitchId: string;
  u: number;
  v: number;
  effort: number;
}

const CAP_ON = capSvg('#f2b233');
/** La chapa del juego, la misma del icono. */
const EMBLEMA = import.meta.env.BASE_URL + 'assets/ui/emblema.webp';
const icono = (d: string): string => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}" fill="currentColor"/></svg>`;
const OTRA = icono('M4 5l9 7-9 7zM15 5h4v14h-4z');
const ANTES = icono('M20 5l-9 7 9 7zM9 5H5v14h4z');
const SUENA = icono('M6 4l14 8-14 8z');
const PARA = icono('M5 4h5v16H5zM14 4h5v16h-5z');
const LISTA = icono('M3 5h12v2.6H3zM3 10.7h12v2.6H3zM3 16.4h8V19H3zM17 5h4v2.8h-2V17a2.8 2.8 0 1 1-2-2.7z');
const SACA = icono('M12 4l8 9H4zM4 16h16v3H4z');
const LLENA = icono('M3 3h7v3H6v4H3zM14 3h7v7h-3V6h-4zM3 14h3v4h4v3H3zM18 14h3v7h-7v-3h4z');
const CHIQUITA = icono('M7 3h3v7H3V7h4zM14 3h3v4h4v3h-7zM3 14h7v7H7v-4H3zM14 14h7v3h-4v4h-3z');
/** El telefono acostado con la barra de la app en una punta. */
const ACOSTADO = `<svg viewBox="0 0 150 76" aria-hidden="true"><rect x="3" y="3" width="144" height="70" rx="12" fill="#232018"/><rect x="8" y="8" width="134" height="60" rx="8" fill="#f2b233"/><path d="M8 16a8 8 0 0 1 8-8h8v60h-8a8 8 0 0 1-8-8z" fill="#8a8376"/><rect x="12" y="28" width="6" height="20" rx="3" fill="#232018"/><text x="83" y="44.5" text-anchor="middle" font-family="'Bowlby One',Impact,sans-serif" font-size="17" fill="#232018">CHAPITAS</text></svg>`;
/** El candado de la rotacion, como sale en el Centro de Control. */
const CANDADO = `<svg viewBox="0 0 76 76" aria-hidden="true"><circle cx="38" cy="38" r="35" fill="#f4efe4" stroke="#232018" stroke-width="5"/><path d="M59 38a21 21 0 1 1-6.2-14.9" fill="none" stroke="#d8432b" stroke-width="5" stroke-linecap="round"/><path d="M55 13l0 12-12 0z" fill="#d8432b"/><rect x="28" y="36" width="20" height="16" rx="3" fill="#d8432b"/><path d="M32 36v-5a6 6 0 0 1 12 0v5" fill="none" stroke="#d8432b" stroke-width="4"/></svg>`;

export class UI {
  private root: HTMLElement;
  private vp: Viewport;
  private lLoad: HTMLElement;
  private lHud: HTMLElement;
  private lCtl: HTMLElement;
  /** Los botones que se pueden tocar en cualquier momento: van por encima de los controles. */
  private lBot: HTMLElement;
  private lMenu: HTMLElement;
  private lSheet: HTMLElement;
  private lTop: HTMLElement;
  /** La que tapa mientras cambian de puesto. */
  readonly cortina: Cortina;
  // hud
  private elScore!: HTMLElement;
  private elPower!: HTMLElement;
  private elBanner: HTMLElement | null = null;
  private bannerTimer = 0;
  private elCallout!: HTMLElement;
  private calloutTimer = 0;
  private elTip!: HTMLElement;
  private elTiming!: HTMLElement;
  private elMomento!: HTMLElement;
  private elCine: HTMLElement | null = null;
  private elLetrero: HTMLElement | null = null;
  private elTitulo: HTMLElement | null = null;
  private elSalta: HTMLElement | null = null;
  private timingTimer = 0;
  private elRepe: HTMLElement | null = null;
  private elToast!: HTMLElement;
  private toastTimer = 0;
  private elDbg!: HTMLElement;
  private elCual: HTMLElement | null = null;
  private elSuena: HTMLElement | null = null;
  private elDisco!: HTMLElement;
  private repro: HTMLElement | null = null;
  private reproTimer = 0;
  private discoPuesto = '';
  /** De donde sale lo que muestra el reproductor. */
  disco: (() => DiscoView) | null = null;
  private suenaTimer = 0;
  /** La hoja de la rocola esta abierta y cambio la cancion. */
  repintaRocola: (() => void) | null = null;
  private lastPower = -1;
  private readonly pantalla = new Pantalla();
  /** Donde bajar el dedo saca de la pantalla completa se lanza empujando hacia arriba. */
  alReves = false;
  private pad: HTMLElement | null = null;
  private padRingEl: HTMLElement | null = null;
  private padLabel: HTMLElement | null = null;
  private cartas: HTMLElement | null = null;
  onPause: (() => void) | null = null;
  /** Un toque en cualquier parte. `suelto` cuando el dedo ya se levanto. */
  onAnyTap: ((suelto: boolean) => void) | null = null;
  /** Que boton sono. */
  onSound: ((name: string) => void) | null = null;

  constructor(root: HTMLElement, vp: Viewport) {
    this.root = root;
    this.vp = vp;
    this.lHud = h('div', { class: 'layer hidden' });
    this.lCtl = h('div', { class: 'layer' });
    this.lBot = h('div', { class: 'layer hidden' });
    this.lMenu = h('div', { class: 'layer' });
    this.lSheet = h('div', { class: 'layer' });
    this.lTop = h('div', { class: 'layer' });
    this.lLoad = h('div', { class: 'layer' });
    this.cortina = new Cortina(EMBLEMA);
    root.append(this.lHud, this.lCtl, this.lBot, this.lMenu, this.lSheet, this.lTop, this.cortina.el, this.lLoad);
    this.buildHud();
    vp.onResize((s) => {
      const u = Math.min(s.h / 100, s.w / 178);
      vp.root.style.setProperty('--u', u.toFixed(3) + 'px');
      // Las tabletas son mas altas: hay sitio de sobra arriba y menos a los lados.
      const tableta = s.w / s.h < 1.6;
      vp.root.classList.toggle('tableta', tableta);
      // Una tableta dentro del navegador, o una computadora: entre el titulo y los botones no cabe nada.
      vp.root.classList.toggle('justa', !tableta && s.w / u < 198);
    });
    root.addEventListener(
      'pointerdown',
      (e) => {
        this.onAnyTap?.(false);
        // Los botones que se quitan al tocarlos ya no estan en la pagina cuando el
        // dedo se levanta, y ese aviso no llega a la ventana: se escucha en ellos.
        for (const ev of ['pointerup', 'touchend']) e.target?.addEventListener(ev, () => this.onAnyTap?.(true), { once: true, passive: true });
        // Tocar fuera del reproductor lo cierra, y el toque sigue siendo de la jugada.
        if (this.repro && !(e.target as Element | null)?.closest?.('.repro, .disco')) this.cierraDisco();
        const b = (e.target as Element | null)?.closest?.('.btn, .opcion, .pausa, .corneta > div, .disco, .repro .toca');
        if (b) this.onSound?.(b.classList.contains('opcion') ? 'ui_elegir' : b.classList.contains('sec') ? 'ui_atras' : 'ui_click');
      },
      { capture: true },
    );
    // El permiso para sonar lo da el dedo al levantarse, no al apoyarse.
    for (const ev of ['pointerup', 'touchend', 'click', 'keydown'] as const) window.addEventListener(ev, () => this.onAnyTap?.(true), { capture: true, passive: true });
    this.pantalla.onCambio = () => {
      this.alReves = this.pantalla.llena && this.pantalla.fragil;
      this.root.querySelectorAll<HTMLElement>('.llenar').forEach((b) => this.rotulaPantalla(b));
      if (this.padLabel && this.pad && !this.pad.classList.contains('cargando')) this.padLabel.textContent = this.comoLanza;
    };
    // Nada de menu contextual ni zoom por gesto.
    root.addEventListener('contextmenu', (e) => e.preventDefault());
    document.addEventListener('gesturestart', (e) => e.preventDefault());
  }

  get u(): number {
    return Math.min(this.vp.h / 100, this.vp.w / 178);
  }

  // ------------------------------------------------------ pantalla completa

  private get comoLanza(): string {
    return this.alReves ? 'empuja y suelta' : 'hala y suelta';
  }

  private rotulaPantalla(b: HTMLElement): void {
    const si = this.pantalla.llena;
    b.innerHTML = (si ? CHIQUITA : LLENA) + `<span>${si ? 'Salir de pantalla completa' : 'Pantalla completa'}</span>`;
  }

  /** El boton, o nada si el juego ya se abrio sin barras. */
  private botonPantalla(): HTMLElement | null {
    if (this.pantalla.caso === 'instalado') return null;
    // Con el click: apoyar el dedo no alcanza para pedir la pantalla.
    const b = suelta(h('div', { class: 'btn chico llenar', role: 'button' }), () => this.pidePantalla());
    this.rotulaPantalla(b);
    return b;
  }

  /** Entra o sale de la pantalla completa, o explica como se logra en este aparato. */
  pidePantalla(): void {
    const c = this.pantalla.caso;
    if (this.pantalla.llena || c === 'va') void this.pantalla.alterna().then((bien) => bien || this.guiaPantalla('no'));
    else if (c !== 'instalado') this.guiaPantalla(c);
  }

  private guiaPantalla(c: CasoPantalla): void {
    // Va encima de lo que haya: al cerrarla sigue ahi el menu o la pausa.
    const cierra = (): void => el.remove();
    const paso = (svg: string, t: string): HTMLElement => h('div', { class: 'paso' }, h('div', { html: svg }), h('p', null, t));
    const cuerpo: HTMLElement[] =
      c === 'fragil'
        ? [
            h('p', null, 'Se puede, con un detalle: en el iPad, bajar el dedo rápido te saca de la pantalla completa y Apple no deja apagar ese gesto.'),
            h('p', null, 'Por eso así se lanza al revés: empuja el botón LANZA hacia arriba y suéltalo. La mira, con el dedo tranquilo.'),
          ]
        : c === 'iphone'
          ? [
              h('p', null, 'En el iPhone, Apple solo les da la pantalla completa a los videos. Así se ve lo más grande que deja una página:'),
              h(
                'div',
                { class: 'dos-pasos' },
                paso(CANDADO, 'Con el teléfono parado, abre el Centro de Control y bloquea la rotación.'),
                paso(ACOSTADO, 'Acuéstalo con la cámara a la izquierda. El juego se voltea solo y la barra queda en esa punta.'),
              ),
            ]
          : c === 'instala'
            ? [h('p', null, 'Toca Compartir y después Agregar a inicio. Ábrelo desde el icono y sale completo, sin barras.')]
            : c === 'ipad-app'
              ? [h('p', null, 'La app donde lo abriste no da pantalla completa. Abre el mismo link en Safari y toca este botón otra vez.')]
              : [h('p', null, 'Este navegador no la dio. Prueba abriendo el mismo link en Chrome, Edge o Safari.')];
    const el = h(
      'div',
      { class: 'hoja llena-guia' },
      h(
        'div',
        { class: 'papel' },
        h('h2', null, c === 'iphone' ? 'Más grande en el iPhone' : 'Pantalla completa'),
        ...cuerpo,
        h(
          'div',
          { class: 'pie-hoja' },
          c === 'fragil' ? tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Volver'), cierra) : h('span'),
          c === 'fragil'
            ? suelta(h('div', { class: 'btn', role: 'button' }, 'Probar'), () => {
                cierra();
                void this.pantalla.alterna().then((bien) => bien || this.guiaPantalla('ipad-app'));
              })
            : tap(h('div', { class: 'btn', role: 'button' }, 'Listo'), cierra),
        ),
      ),
    );
    this.root.querySelector('.llena-guia')?.remove();
    this.lTop.append(el);
  }

  // ---------------------------------------------------------------- carga

  loading(p: number, text = ''): void {
    if (!this.lLoad.firstChild) {
      this.lLoad.append(
        h(
          'div',
          { class: 'carga' },
          h('img', { class: 'emblema', src: EMBLEMA, alt: '' }),
          h('div', { class: 'logo' }, h('b', null, 'Chapitas'), h('span', null, 'béisbol de calle')),
          h('div', { class: 'barra' }, h('i')),
          h('p', null, ''),
        ),
      );
    }
    const bar = this.lLoad.querySelector('.barra i') as HTMLElement;
    bar.style.width = Math.round(Math.max(0, Math.min(1, p)) * 100) + '%';
    (this.lLoad.querySelector('p') as HTMLElement).textContent = text;
  }

  loadingDone(): void {
    const c = this.lLoad.querySelector('.carga');
    if (!c) return;
    c.classList.add('fuera');
    setTimeout(() => c.remove(), 700);
  }

  /**
   * Todo listo y esperando el primer toque. Hace falta uno de verdad, con el dedo ya
   * levantado: sin eso el telefono no deja sonar la musica del intro.
   */
  puerta(fn: () => void): void {
    const c = this.lLoad.querySelector<HTMLElement>('.carga');
    if (!c) return fn();
    c.classList.add('lista');
    (c.querySelector('p') as HTMLElement).textContent = 'Toca para empezar';
    let ya = false;
    const entra = (): void => {
      if (ya) return;
      ya = true;
      window.removeEventListener('keydown', entra);
      this.onSound?.('ui_elegir');
      c.classList.add('entra');
      fn();
      this.loadingDone();
    };
    suelta(c, entra);
    window.addEventListener('keydown', entra);
  }

  // ---------------------------------------------------------------- intro

  /** Donde y cuando, abajo a la izquierda, como en el cine. Con null se va. */
  letrero(grande: string | null, chico = ''): void {
    const v = this.elLetrero;
    if (v) {
      v.classList.add('sale');
      setTimeout(() => v.remove(), 600);
      this.elLetrero = null;
    }
    if (!grande) return;
    this.elLetrero = h('div', { class: 'letrero' }, h('b', null, grande), h('span', null, chico));
    this.lTop.append(this.elLetrero);
  }

  /** El nombre del juego cayendo letra por letra. */
  titulo(on: boolean): void {
    const v = this.elTitulo;
    if (!on) {
      if (!v) return;
      this.elTitulo = null;
      const logo = this.lMenu.querySelector<HTMLElement>('.logo');
      if (logo) return this.alPuesto(v, logo);
      v.classList.add('sale');
      setTimeout(() => v.remove(), 450);
      return;
    }
    if (v) return;
    const letras = h('div', { class: 'letras', 'aria-label': 'Chapitas' });
    [...'Chapitas'].forEach((c, i) => {
      const b = h('b', { 'aria-hidden': 'true' }, c);
      b.style.setProperty('--i', String(i));
      letras.append(b);
    });
    this.elTitulo = h('div', { class: 'titulo' }, letras, h('span', null, 'béisbol de calle'));
    this.lTop.append(this.elTitulo);
  }

  /** El titulo grande vuela hasta el logo del menu y se vuelve el. */
  private alPuesto(v: HTMLElement, logo: HTMLElement): void {
    const de = v.querySelector<HTMLElement>('.letras')!;
    const a = logo.querySelector<HTMLElement>('b')!;
    // Con las medidas de la hoja, no de la pantalla: el telefono puede estar parado y todo girado.
    const centro = (e: HTMLElement): { x: number; y: number } => {
      let x = e.offsetWidth / 2;
      let y = e.offsetHeight / 2;
      for (let p: HTMLElement | null = e; p && p.id !== 'ui'; p = p.offsetParent as HTMLElement | null) {
        x += p.offsetLeft;
        y += p.offsetTop;
      }
      return { x, y };
    };
    const p = centro(de);
    const q = centro(a);
    const k = parseFloat(getComputedStyle(a).fontSize) / parseFloat(getComputedStyle(de.firstElementChild!).fontSize);
    logo.classList.add('viene');
    v.classList.add('vuela');
    const va = de.animate([{ transform: 'rotate(-4deg)' }, { transform: `translate(${q.x - p.x}px, ${q.y - p.y}px) rotate(-4deg) scale(${k})` }], { duration: 560, easing: 'cubic-bezier(0.62, 0, 0.16, 1)', fill: 'forwards' });
    const llego = (): void => {
      logo.classList.remove('viene');
      v.remove();
    };
    va.onfinish = va.oncancel = llego;
  }

  /** Toda la pantalla sirve para saltarse el intro. */
  salta(fn: (() => void) | null): void {
    this.elSalta?.remove();
    this.elSalta = null;
    if (!fn) return;
    this.elSalta = tap(h('div', { class: 'salta', role: 'button' }, h('span', null, 'Toca para saltar')), fn);
    this.lTop.append(this.elSalta);
  }

  /** Quita el menu y las hojas de un golpe, para una escena. */
  quitaMenu(): void {
    this.menuHide();
    this.closeSheet();
  }

  // ----------------------------------------------------------------- menu

  menu(hd: {
    donde: string;
    onPlay: () => void;
    onTwo: () => void;
    onOnline: () => void;
    onHow: () => void;
    onSettings: () => void;
    onRocola: () => void;
    onSiguiente: () => void;
  }): void {
    clear(this.lMenu);
    clear(this.lSheet);
    const b = (cls: string, label: string, sub: string, fn: () => void) =>
      tap(h('div', { class: 'btn ' + cls, role: 'button' }, h('span', null, label), h('small', null, sub)), fn);
    this.lMenu.append(
      h(
        'div',
        { class: 'menu' },
        h(
          'div',
          null,
          h(
            'div',
            { class: 'logo' },
            h('b', null, 'Chapitas'),
            h('span', null, 'béisbol de calle, Caracas 2000 y pico'),
            h('img', { class: 'tapa', src: EMBLEMA, alt: '' }),
          ),
        ),
        h(
          'div',
          { class: 'lado' },
          b('', 'Jugar', 'contra la máquina', hd.onPlay),
          b('sec', 'Dos panas', 'un solo teléfono', hd.onTwo),
          b('sec', 'En línea', 'cada quien en el suyo', hd.onOnline),
          h(
            'div',
            { class: 'fila' },
            tap(h('div', { class: 'btn chico azul', role: 'button', style: { flex: '1' } }, 'Cómo se juega'), hd.onHow),
            tap(h('div', { class: 'btn chico azul', role: 'button', style: { flex: '1' } }, 'Ajustes'), hd.onSettings),
          ),
        ),
        h(
          'div',
          { class: 'pie' },
          h(
            'div',
            { class: 'corneta' },
            tap(h('div', { class: 'cual', role: 'button', 'aria-label': 'La rocola' }, this.barritas(), (this.elCual = h('span', null, 'La rocola'))), hd.onRocola),
            tap(h('div', { class: 'otra', role: 'button', 'aria-label': 'Otra canción', html: OTRA }), hd.onSiguiente),
          ),
          h('div', { class: 'donde' }, hd.donde),
        ),
        this.botonPantalla(),
      ),
    );
  }

  private barritas(): HTMLElement {
    return h('i', { class: 'barritas' }, h('b'), h('b'), h('b'), h('b'));
  }

  /** Que esta sonando, en la cornetica del menu. */
  cual(c: Cancion | null, apagada = false): void {
    if (!this.elCual) return;
    clear(this.elCual);
    this.elCual.parentElement?.parentElement?.classList.toggle('callada', apagada || !c);
    if (c) this.elCual.append(h('strong', null, c.titulo), ' ', c.quien);
    else this.elCual.append(h('strong', null, 'La rocola'), apagada ? ' apagada' : ' solo pistas');
  }

  /** La tarjetica que sale cuando cambia la cancion, como en los juegos de esos anos. */
  suena(c: Cancion): void {
    this.elSuena?.remove();
    clearTimeout(this.suenaTimer);
    if (this.repro) return;
    const el = h('div', { class: 'suena' }, h('div', { class: 'cinta' }, h('i'), h('i')), h('div', null, h('b', null, c.titulo), h('span', null, `${c.quien} · ${c.genero}`)));
    this.elSuena = el;
    this.lTop.append(el);
    this.suenaTimer = window.setTimeout(() => {
      el.classList.add('fuera');
      this.suenaTimer = window.setTimeout(() => el.remove(), 500);
    }, 4600);
  }

  // ----------------------------------------------------------- reproductor

  get discoAbierto(): boolean {
    return !!this.repro;
  }

  private abreDisco(): void {
    if (this.repro) return this.cierraDisco();
    const v = this.disco;
    if (!v) return;
    this.elSuena?.remove();
    const tecla = (cls: string, nombre: string, svg: string, fn: () => void): HTMLElement =>
      tap(h('div', { class: 'toca ' + cls, role: 'button', 'aria-label': nombre, html: svg }), () => {
        fn();
        this.pintaDisco();
      });
    this.repro = h(
      'div',
      { class: 'repro' },
      tap(h('div', { class: 'toca bandeja', role: 'button', 'aria-label': 'Cambiar el disco' }, h('span', { class: 'saca', html: SACA })), () => {
        v().otroDisco();
        this.pintaDisco();
      }),
      h(
        'div',
        { class: 'frontal' },
        h('div', { class: 'pantallita' }, h('b', { class: 'num' }), h('div', { class: 'letras' }, h('b'), h('span')), this.barritas()),
        h(
          'div',
          { class: 'teclas' },
          tecla('antes', 'La de antes', ANTES, () => v().anterior()),
          tecla('para', 'Parar o seguir', PARA, () => v().pausa()),
          tecla('otra', 'La que viene', OTRA, () => v().siguiente()),
          tecla('lista', 'La rocola completa', LISTA, () => v().lista()),
        ),
      ),
    );
    this.discoPuesto = '';
    this.elDisco.classList.add('abierto');
    this.lHud.classList.add('con-disco');
    this.lBot.append(this.repro);
    this.pintaDisco();
  }

  cierraDisco(): void {
    clearTimeout(this.reproTimer);
    this.elDisco.classList.remove('abierto');
    this.lHud.classList.remove('con-disco');
    const el = this.repro;
    this.repro = null;
    if (!el) return;
    el.classList.add('fuera');
    setTimeout(() => el.remove(), 220);
  }

  /** Pone al dia el disquito y el reproductor, si esta abierto. */
  pintaDisco(): void {
    if (!this.disco) return;
    const v = this.disco();
    this.elDisco.classList.toggle('gira', v.sonando);
    this.elDisco.dataset.disco = v.disco.id;
    const el = this.repro;
    if (!el) return;
    clearTimeout(this.reproTimer);
    this.reproTimer = window.setTimeout(() => this.cierraDisco(), 7000);
    el.classList.toggle('gira', v.sonando);
    el.classList.toggle('callada', !v.sonando);
    (el.querySelector('.num') as HTMLElement).textContent = v.actual && v.pista ? String(v.pista).padStart(2, '0') : '--';
    const [titulo, sub] = [el.querySelector('.letras b') as HTMLElement, el.querySelector('.letras span') as HTMLElement];
    titulo.textContent = v.actual ? v.actual.titulo : v.disco.nombre;
    sub.textContent = v.actual ? (v.leyendo ? 'Leyendo el disco...' : `${v.actual.quien} · ${v.actual.genero}`) : v.disco.sub;
    el.classList.toggle('leyendo', v.leyendo);
    const para = el.querySelector('.para') as HTMLElement;
    if (para.dataset.va !== String(v.sonando)) {
      para.dataset.va = String(v.sonando);
      para.innerHTML = v.sonando ? PARA : SUENA;
    }
    if (this.discoPuesto === v.disco.id) return;
    // Sale el disco viejo y entra el nuevo.
    const bandeja = el.querySelector('.bandeja') as HTMLElement;
    const viejo = bandeja.querySelector('.cd:not(.sale)') as HTMLElement | null;
    const nuevo = h('div', { class: 'cd' + (viejo ? ' entra' : ''), data: { disco: v.disco.id } }, h('i', null, h('b', null, v.disco.nombre)));
    if (viejo) {
      viejo.className = 'cd sale';
      setTimeout(() => viejo.remove(), 320);
    }
    bandeja.prepend(nuevo);
    this.discoPuesto = v.disco.id;
  }

  /** La rocola: a la izquierda las emisoras, a la derecha lo que pasan. */
  rocola(v: () => RocolaView, onClose: () => void): void {
    const pinta = (): void => {
      const r = v();
      const lista = r.emisora === 'nada' || r.emisora === 'pistas' ? [] : r.emisora === 'mezcla' ? r.canciones : r.canciones.filter((c) => c.emisora === r.emisora);
      const nota =
        r.emisora === 'nada'
          ? 'Sin música. Se oye la calle, los panas y la chapa.'
          : r.emisora === 'pistas'
            ? 'Las pistas de fondo, para jugar concentrado.'
            : '';
      const el = h(
        'div',
        { class: 'rocola' },
        h(
          'div',
          { class: 'emisoras' },
          ...r.emisoras.map((e) =>
            tap(h('div', { class: 'opcion' + (e.id === r.emisora ? ' on' : ''), role: 'button' }, e.nombre, h('small', null, e.sub)), () => {
              r.pon(e.id);
              pinta();
            }),
          ),
        ),
        h(
          'div',
          { class: 'temas' },
          nota ? h('p', null, nota) : null,
          // La lista se desliza: la cancion se escoge al soltar, no al apoyar el dedo.
          ...lista.map((c) =>
            suelta(
              h('div', { class: 'tema' + (c.id === r.actual?.id ? ' on' : ''), role: 'button' }, this.barritas(), h('div', null, h('b', null, c.titulo), h('span', null, `${c.quien} · ${c.genero}`)), c.estreno ? h('i', { class: 'estreno' }, 'Nueva') : null),
              () => {
                this.onSound?.('ui_elegir');
                r.toca(c.id);
                pinta();
              },
            ),
          ),
        ),
      );
      const viejo = paper.querySelector('.rocola');
      const y = viejo?.querySelector('.temas')?.scrollTop ?? 0;
      viejo?.replaceWith(el);
      if (!viejo) paper.querySelector('h2')!.after(el);
      const temas = el.querySelector('.temas') as HTMLElement;
      temas.scrollTop = y;
      // Una sombra abajo avisa que la lista sigue.
      const sigue = (): void => void temas.classList.toggle('sigue', temas.scrollTop + temas.clientHeight < temas.scrollHeight - 4);
      temas.addEventListener('scroll', sigue, { passive: true });
      sigue();
      otra.toggleAttribute('disabled', !lista.length);
    };
    const otra = tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Otra canción'), () => {
      v().siguiente();
      pinta();
    });
    const paper = this.sheet(h('h2', null, 'La rocola'), h('div', { class: 'pie-hoja' }, otra, h('span'), tap(h('div', { class: 'btn', role: 'button' }, 'Listo'), onClose)));
    paper.classList.add('ancho');
    pinta();
    this.repintaRocola = () => (paper.isConnected ? pinta() : void (this.repintaRocola = null));
  }

  menuHide(): void {
    clear(this.lMenu);
  }

  closeSheet(): void {
    clear(this.lSheet);
  }

  get sheetOpen(): boolean {
    return !!this.lSheet.firstChild;
  }

  private sheet(...children: (Node | string | null)[]): HTMLElement {
    clear(this.lSheet);
    this.elSuena?.remove();
    const paper = h('div', { class: 'papel' }, ...children);
    this.lSheet.append(h('div', { class: 'hoja' }, paper));
    return paper;
  }

  private choice<T extends string | number | boolean>(
    opts: { v: T; label: string; sub?: string; off?: boolean }[],
    cur: T,
    on: (v: T) => void,
  ): HTMLElement {
    const row = h('div', { class: 'fila' });
    const els: HTMLElement[] = [];
    opts.forEach((o) => {
      const el = h('div', { class: 'opcion' + (o.v === cur ? ' on' : '') + (o.off ? ' off' : ''), role: 'button' }, o.label, o.sub ? h('small', null, o.sub) : null);
      tap(el, () => {
        els.forEach((x) => x.classList.remove('on'));
        el.classList.add('on');
        on(o.v);
      });
      els.push(el);
      row.append(el);
    });
    return row;
  }

  /** Donde se juega hoy: una foto por lugar, con su gente y su regla de la casa. */
  lugares(sitios: Lugar[], cur: LugarId, conoce: string[], onPick: (id: LugarId) => void, onBack: () => void): void {
    const calcomania = (l: Lugar): HTMLElement | null => {
      const t = calcomaniaDe(l, conoce);
      return t ? h('i', { class: 'nuevo' }, t) : null;
    };
    const tarjetas = sitios.map((l) =>
      tap(
        h(
          'div',
          { class: 'sitio' + (l.id === cur ? ' on' : ''), role: 'button', 'aria-label': l.nombre },
          h('div', { class: 'foto', style: { backgroundImage: `url(${import.meta.env.BASE_URL}assets/stage/${l.id}/foto.webp)` } }, calcomania(l)),
          h('div', { class: 'nombre' }, h('b', null, l.nombre), h('span', null, l.hora)),
          h('p', null, h('strong', { style: { color: l.rival.css } }, l.rival.name), h('br'), l.regla),
        ),
        () => onPick(l.id),
      ),
    );
    const paper = this.sheet(
      h('h2', null, '¿Dónde jugamos?'),
      h('div', { class: 'sitios' }, ...tarjetas),
      h('div', { class: 'pie-hoja' }, tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Volver'), onBack), h('span')),
    );
    paper.classList.add('ancho');
  }

  /** Antes de arrancar: innings y dificultad. */
  setup(mode: Mode, s: Settings, onStart: (s: Settings) => void, onBack: () => void): void {
    const cfg = { ...s };
    const title = mode === 'cpu' ? 'Contra la máquina' : mode === 'dos' ? 'Dos panas, un teléfono' : 'En línea';
    const bloque = (t: string, opts: HTMLElement): HTMLElement => h('div', null, h('h3', null, t), opts);
    const innings = bloque(
      'Innings',
      this.choice(
        [
          { v: 3, label: '3', sub: 'un ratico' },
          { v: 5, label: '5', sub: 'lo normal' },
          { v: 7, label: '7', sub: 'con calma' },
          { v: 9, label: '9', sub: 'completo' },
        ],
        cfg.innings,
        (v) => (cfg.innings = v as 3 | 5 | 7 | 9),
      ),
    );
    const rival = bloque(
      'Rival',
      this.choice(
        (Object.keys(DIFFICULTY) as DifficultyId[]).map((id) => ({
          v: id,
          label: DIFFICULTY[id].label,
          sub: id === 'facil' ? 'palo gordo y suavecito' : id === 'normal' ? 'como en la cuadra' : 'sin aro y sin perdón',
        })),
        cfg.difficulty,
        (v) => (cfg.difficulty = v as DifficultyId),
      ),
    );
    // Con un solo telefono lo tiene el que batea: ahi atajan solos y no hay nada que escoger.
    const atajar = bloque(
      '¿Quién ataja las chapas?',
      this.choice(
        [
          { v: 'solos', label: 'Van solos', sub: 'tú bateas y pitcheas' },
          { v: 'mano', label: 'Yo, con el dedo', sub: 'en cámara lenta' },
        ],
        cfg.atajar,
        (v) => (cfg.atajar = v as Settings['atajar']),
      ),
    );
    const lenta = bloque(
      'Cuando te lanzan',
      this.choice(
        [
          { v: true, label: 'Cámara lenta', sub: 'se frena al llegar' },
          { v: false, label: 'De verdad', sub: 'a la velocidad de la calle' },
        ],
        cfg.lenta,
        (v) => (cfg.lenta = v as boolean),
      ),
    );
    const foul = bloque(
      'Foul con dos strikes',
      this.choice(
        [
          { v: false, label: 'Sigue vivo', sub: 'como en el béisbol' },
          { v: true, label: 'Ponchado', sub: 'regla de la calle' },
        ],
        cfg.foulPoncha,
        (v) => (cfg.foulPoncha = v as boolean),
      ),
    );
    const paper = this.sheet(
      h('h2', null, title),
      h('div', { class: 'armar' }, innings, mode === 'cpu' ? rival : null, lenta, mode === 'dos' ? null : atajar, foul),
      h(
        'div',
        { class: 'pie-hoja' },
        tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Volver'), onBack),
        tap(h('div', { class: 'btn', role: 'button' }, mode === 'online' ? 'Listo' : '¡Play ball!'), () => onStart(cfg)),
      ),
    );
    paper.classList.add('ancho');
  }

  how(onClose: () => void): void {
    this.sheet(
      h('h2', null, 'Cómo se juega'),
      h(
        'div',
        { class: 'pasos' },
        h(
          'div',
          null,
          h('b', null, 'Pitchear'),
          h('p', null, 'Escoge la carta del pitcheo. Arrastra el dedo para mover la mira sobre la boca de la gavera.'),
          h('p', null, 'Hala el botón LANZA derechito hacia abajo y suéltalo cuando el aro cierre. Mientras más halas, más duro va y más se te escapa. Si lo ladeas, se va para ese lado.'),
          h('p', null, 'Mézclalos. Si repites, el bateador te lee. Una lenta después de una rápida lo deja abanicando.'),
        ),
        h(
          'div',
          null,
          h('b', null, 'Batear'),
          h('p', null, 'Arrastra el dedo y lleva la mira al punto rojo, que es por donde viene la chapa. Cuando la mira se pone verde, está bien puesta.'),
          h('p', null, 'Toca BATEA cuando el aro se cierre sobre la mira. Si esperas a que la chapa llegue, ya es tarde.'),
          h('p', null, 'PALAZO le da más duro pero perdona menos. Pegarle por debajo la eleva, por arriba la entierra. La cámara lenta se quita antes de jugar o en Ajustes.'),
        ),
        h(
          'div',
          null,
          h('b', null, 'Atajar'),
          h('p', null, 'Si uno de los tuyos le llega, todo se pone en cámara lenta. Arrastra el dedo, lleva la mano al aro y déjala ahí. Si se pone verde, es tuya.'),
          h('p', null, 'Si la agarras viva es out, aunque ya haya picado. Si se te va, es hit. ¿Solo quieres batear y pitchear? Escoge "Van solos" antes de jugar o en Ajustes.'),
        ),
        h(
          'div',
          null,
          h('b', null, 'Reglas'),
          h('p', null, 'Si la chapa entra o toca la gavera es strike. Tres strikes es out, cuatro bolas es base, tres outs y se cambia.'),
          h('p', null, 'Las rayas de tiza dicen cuánto vale el batazo: hit, doble, triple y jonrón. De aire es out, y si se embarca en un techo también.'),
          h('p', null, 'Cada lugar tiene su regla de la casa: sale en su foto antes de jugar. En Las Minas pegarle al carro es doble, y en Petróleo a los pipotes. Jugando bien ganas chapas de poder para los pitcheos especiales.'),
        ),
      ),
      h('div', { class: 'pie-hoja' }, h('span'), tap(h('div', { class: 'btn', role: 'button' }, 'Dale'), onClose)),
    ).classList.add('ancho');
  }

  settings(s: Settings, onChange: (s: Settings) => void, onClose: () => void, gpu: string, onIntro?: () => void): void {
    const cfg = { ...s };
    const push = () => onChange({ ...cfg });
    const renglon = (label: string, sub: string, opts: HTMLElement) => h('div', { class: 'renglon' }, h('h3', null, label, sub ? h('small', null, sub) : null), opts);
    const vol = (label: string, key: 'music' | 'sfx' | 'voices') =>
      renglon(
        label,
        '',
        this.choice(
          [
            { v: 0, label: 'No' },
            { v: 0.4, label: 'Bajito' },
            { v: 0.7, label: 'Normal' },
            { v: 1, label: 'Duro' },
          ],
          [0, 0.4, 0.7, 1].reduce((a, b) => (Math.abs(b - cfg[key]) < Math.abs(a - cfg[key]) ? b : a)),
          (v) => {
            cfg[key] = v as number;
            push();
          },
        ),
      );
    const MOTORES = { auto: 'Motor: auto', webgl: 'Motor: WebGL2', webgpu: 'Motor: WebGPU' } as const;
    const motor = tap(h('div', { class: 'btn sec chico', role: 'button' }, MOTORES[cfg.motor]), () => {
      cfg.motor = cfg.motor === 'auto' ? 'webgpu' : cfg.motor === 'webgpu' ? 'webgl' : 'auto';
      motor.textContent = MOTORES[cfg.motor];
      push();
    });
    const paper = this.sheet(
      h('h2', null, 'Ajustes'),
      vol('Música', 'music'),
      vol('Efectos', 'sfx'),
      vol('Gritos', 'voices'),
      renglon(
        'Pista',
        'por dónde viene la chapa y cuándo darle',
        this.choice(
          [
            { v: true, label: 'Sí' },
            { v: false, label: 'No' },
          ],
          cfg.rastro,
          (v) => {
            cfg.rastro = v as boolean;
            push();
          },
        ),
      ),
      renglon(
        'Batear',
        'la chapa cuando viene llegando',
        this.choice(
          [
            { v: true, label: 'Cámara lenta' },
            { v: false, label: 'De verdad' },
          ],
          cfg.lenta,
          (v) => {
            cfg.lenta = v as boolean;
            push();
          },
        ),
      ),
      renglon(
        'Atajar',
        'cuando alguien le llega a la chapa',
        this.choice(
          [
            { v: 'solos', label: 'Van solos' },
            { v: 'mano', label: 'Yo, con el dedo' },
          ],
          cfg.atajar,
          (v) => {
            cfg.atajar = v as Settings['atajar'];
            push();
          },
        ),
      ),
      renglon(
        'Imagen',
        'cambia al volver a entrar',
        this.choice(
          [
            { v: 'auto', label: 'Auto' },
            { v: 'bajo', label: 'Bajo' },
            { v: 'medio', label: 'Medio' },
            { v: 'alto', label: 'Alto' },
            { v: 'ultra', label: 'Ultra' },
          ] as { v: Tier | 'auto'; label: string }[],
          cfg.tier,
          (v) => {
            cfg.tier = v as Tier | 'auto';
            push();
          },
        ),
      ),
      h(
        'div',
        { class: 'pie-hoja' },
        tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Créditos'), () => this.creditos(() => this.settings(cfg, onChange, onClose, gpu, onIntro))),
        onIntro ? tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Ver el intro'), onIntro) : null,
        h('span', { class: 'gpu' }, gpu),
        motor,
        tap(h('div', { class: 'btn', role: 'button' }, 'Listo'), onClose),
      ),
    );
    paper.classList.add('ancho');
  }

  creditos(onClose: () => void): void {
    const linea = (t: string, x: string) => h('div', null, h('b', null, t), h('p', null, x));
    this.sheet(
      h('h2', null, 'Créditos'),
      h(
        'div',
        { class: 'pasos' },
        linea('Movimiento', 'El bateo y el pitcheo salen de capturas de peloteros de verdad. Material adaptado de The OpenBiomechanics Project, Driveline Baseball Research and Development y Kyle Boddy, openbiomechanics.org. Licencia CC BY-NC-SA 4.0, uso no comercial.'),
        linea('La gente', 'La banca, los que fildean, los que celebran y el gentío que baila son gente de verdad moviéndose: datos de mocap.cs.cmu.edu, base creada con fondos de NSF EIA-0196217.'),
        linea('Personajes', 'Hechos con MakeHuman y MPFB (CC0). Ropa de MindFront, Elvaerwyn, DredNicolson y punkduck (CC BY 4.0 y CC BY 3.0) con los colores cambiados. Lo demás de MRT, Namuhekam, Cortu, Toigo y culturalibre (CC0).'),
        linea('La calle', 'Modelada por código. Texturas, cielo y corotos de Poly Haven (CC0). Motor three.js (MIT). Letras Bowlby One, Caveat Brush y Barlow Condensed.'),
        linea('Sonido', 'Las canciones tienen letra original y se grabaron con ACE-Step 1.5, un modelo libre (MIT). Los efectos y el ambiente mezclan grabaciones de verdad de Freesound y The Designer’s Choice, todas de dominio público (CC0), con sonido hecho por código. Voces generadas con Fish Audio.'),
      ),
      h('p', { class: 'estado' }, 'Las cervezas, los negocios y los personajes son inventados. La gavera no.'),
      h('div', { class: 'pie-hoja' }, h('span'), tap(h('div', { class: 'btn', role: 'button' }, 'Volver'), onClose)),
    ).classList.add('ancho');
  }

  pause(hd: { onResume: () => void; onRestart: () => void; onExit: () => void; onSettings: () => void; onHow: () => void; onRocola: () => void }): void {
    this.sheet(
      h('div', { class: 'cabeza' }, h('h2', null, 'Pausa'), this.botonPantalla()),
      h(
        'div',
        { class: 'pausas' },
        tap(h('div', { class: 'btn', role: 'button' }, 'Seguir'), hd.onResume),
        tap(h('div', { class: 'btn sec', role: 'button' }, 'La rocola'), hd.onRocola),
        tap(h('div', { class: 'btn sec', role: 'button' }, 'Cómo se juega'), hd.onHow),
        tap(h('div', { class: 'btn sec', role: 'button' }, 'Ajustes'), hd.onSettings),
        tap(h('div', { class: 'btn sec', role: 'button' }, 'Empezar de nuevo'), hd.onRestart),
        tap(h('div', { class: 'btn rojo', role: 'button' }, 'Salir al menú'), hd.onExit),
      ),
    );
  }

  final(m: MatchState, teams: [TeamView, TeamView], msg: string, hd: { onAgain: () => void; onExit: () => void }): void {
    const n = Math.max(m.line[0].length, m.line[1].length, m.cfg.innings);
    const head = h('tr', null, h('th', null, ''));
    for (let i = 1; i <= n; i++) head.append(h('th', null, String(i)));
    head.append(h('th', null, 'C'), h('th', null, 'H'));
    const row = (t: 0 | 1) => {
      const tr = h('tr', null, h('td', null, teams[t].name));
      for (let i = 0; i < n; i++) tr.append(h('td', null, m.line[t][i] === undefined ? '·' : String(m.line[t][i])));
      tr.append(h('td', { class: 'tot' }, String(m.score[t])), h('td', null, String(m.hits[t])));
      return tr;
    };
    this.sheet(
      h('h2', null, msg),
      h('table', { class: 'linea' }, h('thead', null, head), h('tbody', null, row(0), row(1))),
      h(
        'div',
        { class: 'pie-hoja' },
        tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Menú'), hd.onExit),
        tap(h('div', { class: 'btn', role: 'button' }, 'Revancha'), hd.onAgain),
      ),
    ).parentElement!.classList.add('pizarra');
  }

  /** Cartel de pantalla completa: pasar el telefono, esperar al otro, etc. */
  notice(title: string, text: string, btn: string | null, onOk?: () => void, btn2?: string, onBtn2?: () => void): void {
    this.sheet(
      h('h2', null, title),
      h('p', null, text),
      h(
        'div',
        { class: 'pie-hoja' },
        btn2 ? tap(h('div', { class: 'btn sec chico', role: 'button' }, btn2), () => onBtn2?.()) : h('span'),
        btn ? tap(h('div', { class: 'btn', role: 'button' }, btn), () => onOk?.()) : h('span'),
      ),
    );
  }

  /** Sala de juego en linea. */
  lobby(o: {
    code: string;
    status: string;
    canHost: boolean;
    onTwo: () => void;
    onHost: () => void;
    onJoin: (code: string) => void;
    onBack: () => void;
    note: string;
    /** Con que se va a abrir la sala: lugar e innings. */
    reglas: string;
    onReglas: () => void;
  }): { salas(codes: string[], gente: number): void } {
    let typed = '';
    const shown = h('div', { class: 'rotulo codigo' }, o.code || '····');
    const keys = h('div', { class: 'teclas' });
    for (const k of ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '←']) {
      keys.append(
        tap(h('div', { class: 'opcion', role: 'button', 'aria-label': k === '←' ? 'Borrar' : k }, k), () => {
          if (k === '←') typed = typed.slice(0, -1);
          else if (typed.length < 4) typed += k;
          shown.textContent = (typed + '····').slice(0, 4);
          if (typed.length === 4) o.onJoin(typed);
        }),
      );
    }
    const lista = h('div', { class: 'fila salas' });
    const gente = h('p', { class: 'gente' });
    const espera = !!o.code;
    this.sheet(
      h('h2', null, 'En línea'),
      h('p', null, o.note),
      espera
        ? h('div', { class: 'sala-abierta' }, shown, h('p', null, o.status))
        : o.canHost
          ? h(
              'div',
              { class: 'pasos' },
              h(
                'div',
                null,
                h('b', null, 'Abrir una sala'),
                h('p', null, 'Te sale un código de 4 números. Pásaselo a tu pana.'),
                h('p', { class: 'reglas' }, o.reglas),
                h(
                  'div',
                  { class: 'fila' },
                  tap(h('div', { class: 'btn chico', role: 'button' }, 'Abrir sala'), o.onHost),
                  tap(h('div', { class: 'btn chico sec', role: 'button' }, 'Cambiar'), o.onReglas),
                ),
                gente,
              ),
              h('div', null, h('b', null, 'Entrar'), lista, shown, keys),
            )
          : null,
      espera ? null : h('p', { class: 'estado' }, o.status),
      h(
        'div',
        { class: 'pie-hoja' },
        tap(h('div', { class: 'btn sec chico', role: 'button' }, espera ? 'Cancelar' : 'Volver'), o.onBack),
        espera || o.canHost ? h('span') : tap(h('div', { class: 'btn chico', role: 'button' }, 'Dos en un teléfono'), o.onTwo),
      ),
    );
    let antes = '';
    return {
      salas: (codes, n) => {
        gente.textContent = n > 0 ? `Hay ${n} ${n === 1 ? 'persona' : 'personas'} más con el juego abierto.` : '';
        const clave = codes.join();
        if (clave === antes) return;
        antes = clave;
        lista.replaceChildren(...codes.map((c) => tap(h('div', { class: 'opcion', role: 'button' }, 'Sala ' + c), () => o.onJoin(c))));
      },
    };
  }

  // ------------------------------------------------------------------ HUD

  private buildHud(): void {
    this.elScore = h('div', { class: 'marcador' });
    this.elPower = h('div', { class: 'poder' });
    this.elCallout = h('div', { class: 'pregon' });
    this.elTip = h('div', { class: 'consejo' });
    this.elTiming = h('div', { class: 'tiempo' });
    const pause = tap(h('div', { class: 'pausa', role: 'button', 'aria-label': 'Pausa' }, h('i'), h('i')), () => this.onPause?.());
    this.elDisco = tap(h('div', { class: 'disco', role: 'button', 'aria-label': 'La música' }, h('i')), () => this.abreDisco());
    this.elMomento = h('div', { class: 'momento' });
    this.lHud.append(this.elScore, this.elPower, this.elCallout, this.elTip, this.elTiming, this.elMomento);
    this.lBot.append(this.elDisco, pause);
    this.elToast = h('div', { class: 'aviso' });
    this.elDbg = h('div', { class: 'dbg hidden' });
    this.lTop.append(this.elToast, this.elDbg);
  }

  hudShow(on: boolean): void {
    this.lHud.classList.toggle('hidden', !on);
    this.lBot.classList.toggle('hidden', !on);
    this.cierraDisco();
    if (!on) {
      clear(this.lCtl);
      this.pad = null;
    }
  }

  hudUpdate(m: MatchState, teams: [TeamView, TeamView], powerTeam: 0 | 1, powerLabel: string): void {
    const dots = (n: number, max: number, cls: string) => {
      const d = h('div', { class: 'puntos ' + cls });
      for (let i = 0; i < max; i++) d.append(h('i', { class: i < n ? 'on' : '' }));
      return d;
    };
    clear(this.elScore);
    this.elScore.append(
      h('div', { class: 'entrada' }, h('small', null, m.half === 0 ? '▲ alta' : '▼ baja'), String(m.inning)),
      h(
        'div',
        { class: 'tabla' },
        h('i', { class: 'bate' + (m.half === 0 ? ' on' : '') }),
        h('span', { class: 'eq' }, teams[0].short),
        h('span', { class: 'pt' }, String(m.score[0])),
        h('i', { class: 'bate' + (m.half === 1 ? ' on' : '') }),
        h('span', { class: 'eq' }, teams[1].short),
        h('span', { class: 'pt' }, String(m.score[1])),
      ),
      h(
        'div',
        { class: 'cuenta' },
        h('span', null, 'B'),
        dots(m.balls, 3, 'b'),
        h('span', null, 'S'),
        dots(m.strikes, 2, 's'),
        h('span', null, 'O'),
        dots(m.outs, 2, 'o'),
      ),
      h('div', { class: 'bases' }, h('i', { class: m.bases[0] ? 'on' : '' }), h('i', { class: m.bases[1] ? 'on' : '' }), h('i', { class: m.bases[2] ? 'on' : '' })),
    );
    const p = m.power[powerTeam];
    clear(this.elPower);
    this.elPower.append(h('span', { style: { marginRight: 'calc(var(--u) * 1)' } }, powerLabel));
    for (let i = 0; i < m.cfg.powerMax; i++) {
      const w = h('span', { html: CAP_ON });
      const svg = w.firstElementChild as SVGElement;
      if (i < p) svg.classList.add('on');
      if (i < p && i >= this.lastPower && this.lastPower >= 0) {
        svg.classList.add('nuevo');
        setTimeout(() => svg.classList.remove('nuevo'), 60);
      }
      this.elPower.append(svg);
    }
    this.lastPower = p;
  }

  banner(text: string, o: { kind?: 'bueno' | 'malo'; size?: 'chico' | 'grande'; sub?: string; ms?: number } = {}): void {
    clearTimeout(this.bannerTimer);
    this.elBanner?.remove();
    const el = h('div', { class: `cartel entra ${o.kind === 'malo' ? 'malo' : ''} ${o.size ?? ''}` }, h('b', null, text), o.sub ? h('span', null, o.sub) : null);
    this.lTop.append(el);
    this.elBanner = el;
    this.bannerTimer = window.setTimeout(() => {
      el.classList.remove('entra');
      el.classList.add('sale');
      setTimeout(() => el.remove(), 320);
      if (this.elBanner === el) this.elBanner = null;
    }, o.ms ?? 1500);
  }

  /** `abajo` cuando arriba hay un letrero grande: asi no se tapan. */
  callout(text: string, extra = '', ms = 1800, abajo = false): void {
    clearTimeout(this.calloutTimer);
    this.elCallout.classList.toggle('abajo', abajo);
    clear(this.elCallout);
    this.elCallout.append(text, extra ? h('small', null, extra) : '');
    this.elCallout.classList.add('on');
    this.calloutTimer = window.setTimeout(() => this.elCallout.classList.remove('on'), ms);
  }

  tip(text: string | null, pitcheando = false): void {
    if (!text) {
      this.elTip.classList.remove('on');
      return;
    }
    this.elTip.textContent = text;
    this.elTip.classList.toggle('abajo', pitcheando);
    this.elTip.classList.add('on');
  }

  /** Franjas y rotulo de la repeticion. */
  repite(on: boolean): void {
    this.elRepe?.remove();
    this.elRepe = null;
    this.lHud.classList.toggle('en-repe', on);
    this.lBot.classList.toggle('en-repe', on);
    if (on) this.cierraDisco();
    if (!on) return;
    this.elRepe = h('div', { class: 'repe' }, h('i'), h('i'), h('b', null, 'Repetición'), h('small', null, 'toca para seguir'));
    this.lTop.append(this.elRepe);
  }

  /** Franjas de cine: se quita todo lo que no sea la jugada. */
  cine(on: boolean): void {
    this.lHud.classList.toggle('en-cine', on);
    this.lBot.classList.toggle('en-cine', on);
    this.lCtl.classList.toggle('en-cine', on);
    if (on === !!this.elCine) return;
    if (on) {
      this.cierraDisco();
      this.elCine = h('div', { class: 'cine' }, h('i'), h('i'));
      this.lTop.prepend(this.elCine);
      return;
    }
    const el = this.elCine!;
    this.elCine = null;
    el.classList.add('sale');
    setTimeout(() => el.remove(), 320);
  }

  /** Lo que se juega en este pitcheo, arriba y latiendo. Vacio lo quita. */
  momento(text: string, fuerte = false): void {
    this.elMomento.classList.toggle('on', !!text);
    this.elMomento.classList.toggle('fuerte', fuerte);
    if (text) this.elMomento.textContent = text;
  }

  timing(text: string, ms = 900): void {
    clearTimeout(this.timingTimer);
    this.elTiming.textContent = text;
    this.elTiming.classList.add('on');
    this.timingTimer = window.setTimeout(() => this.elTiming.classList.remove('on'), ms);
  }

  toast(text: string, ms = 2200): void {
    clearTimeout(this.toastTimer);
    this.elToast.textContent = text;
    this.elToast.classList.add('on');
    this.toastTimer = window.setTimeout(() => this.elToast.classList.remove('on'), ms);
  }

  debug(text: string | null): void {
    this.elDbg.classList.toggle('hidden', !text);
    if (text) this.elDbg.textContent = text;
  }

  // ------------------------------------------------------ zona de arrastre

  private dragZone(onMove: (dx: number, dy: number) => void, onHover?: (x: number, y: number) => void, onClick?: (button: number) => void): HTMLElement {
    const z = h('div', { class: 'zona-arrastre' });
    let id = -1;
    let lx = 0;
    let ly = 0;
    z.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse') {
        onClick?.(e.button);
        if (onHover) return;
      }
      if (id !== -1) return;
      id = e.pointerId;
      const p = this.vp.toLocal(e.clientX, e.clientY);
      lx = p.x;
      ly = p.y;
      sigueDedo(z, e);
    });
    z.addEventListener('pointermove', (e) => {
      const p = this.vp.toLocal(e.clientX, e.clientY);
      if (e.pointerType === 'mouse' && onHover) {
        onHover(p.x, p.y);
        return;
      }
      if (e.pointerId !== id) return;
      onMove(p.x - lx, p.y - ly);
      lx = p.x;
      ly = p.y;
    });
    const end = (e: PointerEvent) => {
      if (e.pointerId === id) id = -1;
    };
    z.addEventListener('pointerup', end);
    z.addEventListener('pointercancel', end);
    return z;
  }

  // --------------------------------------------------------------- pitcheo

  pitchUI(o: {
    pitches: PitchDef[];
    power: number;
    selected: string;
    /** El pitcheo que el bateador ya leyo de tanto verlo. */
    leida?: string | null;
    onSelect: (id: string) => void;
    onAim: (dx: number, dy: number) => void;
    onPadDown: () => void;
    onPadMove: (pull: number, side: number) => void;
    onPadUp: (r: PadRelease) => void;
  }): void {
    clear(this.lCtl);
    const zone = this.dragZone(o.onAim);
    const cards = h('div', { class: 'cartas' });
    const els = new Map<string, HTMLElement>();
    for (const p of o.pitches) {
      const cost = h('span', { class: 'costo' });
      for (let i = 0; i < p.cost; i++) cost.append(h('span', { html: CAP_ON }).firstElementChild!);
      const el = h(
        'div',
        { class: 'carta' + (p.id === o.selected ? ' on' : '') + (p.cost > o.power ? ' no' : ''), role: 'button', style: { '--c': '#' + p.color.toString(16).padStart(6, '0') } as never },
        h('b', { class: p.name.length > 20 ? 'largo' : '' }, p.name),
        p.id === o.leida ? h('i', { class: 'leida' }, 'Ya la leyó') : '',
        h('div', { class: 'dato' }, h('span', { class: 'traza', html: dibujo(p, '#' + p.color.toString(16).padStart(6, '0')) }), h('span', { class: 'km' }, p.cost ? cost : '', String(Math.round(p.speed * 3.6)), p.cost ? '' : h('small', null, 'km/h'))),
      );
      el.style.setProperty('--c', '#' + p.color.toString(16).padStart(6, '0'));
      // Un toque sin arrastrar elige; arrastrar desplaza la fila.
      let sx = 0;
      let moved = false;
      el.addEventListener('pointerdown', (e) => {
        sx = e.clientX + e.clientY;
        moved = false;
      });
      el.addEventListener('pointermove', (e) => {
        if (Math.abs(e.clientX + e.clientY - sx) > 12) moved = true;
      });
      el.addEventListener('pointerup', () => {
        if (moved) return;
        els.forEach((x) => x.classList.remove('on'));
        el.classList.add('on');
        o.onSelect(p.id);
      });
      els.set(p.id, el);
      cards.append(el);
    }
    const ring = h('div', { class: 'aro' });
    const label = h('small', null, this.comoLanza);
    const pad = h('div', { class: 'lanzar', role: 'button', 'aria-label': 'Lanzar' }, ring, h('span', null, 'Lanza'), label);
    let id = -1;
    let x0 = 0;
    let y0 = 0;
    let maxPull = 0;
    let side = 0;
    let pull = 0;
    pad.addEventListener('pointerdown', (e) => {
      if (id !== -1) return;
      e.preventDefault();
      id = e.pointerId;
      const p = this.vp.toLocal(e.clientX, e.clientY);
      x0 = p.x;
      y0 = p.y;
      maxPull = 0;
      pull = 0;
      side = 0;
      pad.classList.add('cargando');
      sigueDedo(pad, e);
      o.onPadDown();
    });
    pad.addEventListener('pointermove', (e) => {
      if (e.pointerId !== id) return;
      const p = this.vp.toLocal(e.clientX, e.clientY);
      const u = this.u;
      const abajo = this.alReves ? -1 : 1;
      pull = Math.max(0, Math.min(1, ((p.y - y0) * abajo) / (u * 24)));
      side = Math.max(-1, Math.min(1, (p.x - x0) / (u * 13)));
      maxPull = Math.max(maxPull, pull);
      pad.style.transform = `translate(${(side * u * 3).toFixed(1)}px, ${(pull * abajo * u * 7).toFixed(1)}px)`;
      o.onPadMove(pull, side);
    });
    const end = (e: PointerEvent) => {
      if (e.pointerId !== id) return;
      id = -1;
      pad.classList.remove('cargando');
      pad.style.transform = '';
      ring.style.setProperty('--p', '0');
      o.onPadUp({ effort: pull, side, tap: maxPull < 0.12 });
    };
    pad.addEventListener('pointerup', end);
    pad.addEventListener('pointercancel', end);
    this.pad = pad;
    this.padRingEl = ring;
    this.padLabel = label;
    this.cartas = cards;
    this.lCtl.append(zone, cards, pad);
    const orillas = () => {
      cards.classList.toggle('al-inicio', cards.scrollLeft < 4);
      cards.classList.toggle('al-final', cards.scrollLeft > cards.scrollWidth - cards.clientWidth - 4);
    };
    cards.addEventListener('scroll', orillas, { passive: true });
    const on = els.get(o.selected);
    // Se centra a mano: scrollIntoView tambien arrastra a los contenedores de afuera.
    requestAnimationFrame(() => {
      if (on) cards.scrollLeft = on.offsetLeft - (cards.clientWidth - on.offsetWidth) / 2;
      orillas();
    });
  }

  /** Aro del boton de lanzar: 0..100 y un texto corto. */
  padState(p: number, text: string): void {
    if (this.padRingEl) this.padRingEl.style.setProperty('--p', p.toFixed(1));
    if (this.padLabel && this.padLabel.textContent !== text) this.padLabel.textContent = text;
    // Ya escogiste: la mano se baja para que se vea el cuerpo lanzando.
    this.cartas?.classList.toggle('fuera', text !== '');
  }

  // ----------------------------------------------------------------- bateo

  batUI(o: { onMove: (dx: number, dy: number) => void; onHover: (x: number, y: number) => void; onSwing: (power: boolean) => void }): void {
    clear(this.lCtl);
    this.pad = null;
    const zone = this.dragZone(o.onMove, o.onHover, (button) => o.onSwing(button === 2));
    const swing = tap(h('div', { class: 'batear', role: 'button' }, 'Batea'), () => o.onSwing(false));
    const power = tap(h('div', { class: 'palazo', role: 'button' }, 'Palazo'), () => o.onSwing(true));
    this.lCtl.append(zone, power, swing);
  }

  /** Toda la pantalla sirve para llevar la mano. */
  atajaUI(o: { onMove: (dx: number, dy: number) => void; onHover: (x: number, y: number) => void }): void {
    clear(this.lCtl);
    this.pad = null;
    this.lCtl.append(this.dragZone(o.onMove, o.onHover));
  }

  /** El grito de que esta se puede agarrar, y como. */
  agarrala(on: boolean, ayuda = ''): void {
    this.root.querySelector('.agarrala')?.remove();
    if (on) this.lCtl.append(h('div', { class: 'agarrala' }, h('b', null, '¡Agárrala!'), ayuda ? h('small', null, ayuda) : null));
  }

  controlsHide(): void {
    clear(this.lCtl);
    this.pad = null;
    this.padRingEl = null;
    this.padLabel = null;
    this.cartas = null;
  }

  // ---------------------------------------------- dos en un mismo telefono

  /** El pitcher arma en secreto los pitcheos del turno. */
  planner(o: { pitches: PitchDef[]; power: number; who: string; batter: string; max: number; onDone: (plan: PlanItem[]) => void }): void {
    const plan: PlanItem[] = [];
    let sel = o.pitches[0].id;
    let u = 0;
    let v = 0;
    let effort = 0.7;
    let spent = 0;
    const list = h('div', { class: 'lista' });
    const els = new Map<string, HTMLElement>();
    const refresh = () => {
      for (const p of o.pitches) {
        const el = els.get(p.id)!;
        el.classList.toggle('on', p.id === sel);
        el.classList.toggle('no', p.cost > o.power - spent);
      }
    };
    for (const p of o.pitches) {
      const el = h('div', { class: 'carta', role: 'button' }, h('b', { class: p.name.length > 20 ? 'largo' : '' }, p.name), h('div', { class: 'dato' }, h('span', { class: 'traza', html: dibujo(p, '#' + p.color.toString(16).padStart(6, '0')) }), h('span', { class: 'km' }, String(Math.round(p.speed * 3.6)), h('small', null, p.cost ? `${p.cost} chapas` : 'km/h'))));
      el.style.setProperty('--c', '#' + p.color.toString(16).padStart(6, '0'));
      tap(el, () => {
        sel = p.id;
        refresh();
      });
      els.set(p.id, el);
      list.append(el);
    }
    const dot = h('div', { class: 'punto' });
    const mouth = h('div', { class: 'boca' }, h('div', { class: 'caja' }), dot, h('em', null, 'toca donde la quieres'));
    const place = () => {
      dot.style.left = 50 + u * 28 + '%';
      dot.style.top = 50 - v * 26 + '%';
    };
    place();
    const point = (e: PointerEvent) => {
      const r = mouth.getBoundingClientRect();
      // El rectangulo viene en pantalla; se pasa al sistema del juego.
      const a = this.vp.toLocal(r.left, r.top);
      const b = this.vp.toLocal(r.right, r.bottom);
      const p = this.vp.toLocal(e.clientX, e.clientY);
      const x0 = Math.min(a.x, b.x);
      const x1 = Math.max(a.x, b.x);
      const y0 = Math.min(a.y, b.y);
      const y1 = Math.max(a.y, b.y);
      const fx = (p.x - x0) / (x1 - x0);
      const fy = (p.y - y0) / (y1 - y0);
      u = Math.max(-1.7, Math.min(1.7, (fx - 0.5) / 0.28));
      v = Math.max(-1.8, Math.min(1.8, (0.5 - fy) / 0.26));
      place();
    };
    mouth.addEventListener('pointerdown', (e) => {
      point(e);
      sigueDedo(mouth, e);
    });
    mouth.addEventListener('pointermove', (e) => {
      if (e.buttons || e.pointerType !== 'mouse') point(e);
    });
    const queue = h('div', { class: 'cola' });
    const count = h('small', null, `hasta ${o.max}`);
    const done = tap(h('div', { class: 'btn', role: 'button' }, 'Listo, pásalo'), () => {
      if (plan.length === 0) add();
      o.onDone(plan);
    });
    const add = () => {
      const def = o.pitches.find((p) => p.id === sel)!;
      if (plan.length >= o.max || def.cost > o.power - spent) return;
      spent += def.cost;
      plan.push({ pitchId: sel, u, v, effort });
      queue.append(h('span', null, `${plan.length}. ${def.name}`));
      count.textContent = `${plan.length} de ${o.max}`;
      refresh();
    };
    this.sheet(
      h('h2', null, `${o.who}: arma tus pitcheos`),
      h('p', null, `Que ${o.batter} no vea. Escoge pitcheo, toca dónde lo quieres y agrégalo. Se lanzan en ese orden y si se acaban, se repiten.`),
      h(
        'div',
        { class: 'plan' },
        list,
        mouth,
        h(
          'div',
          { class: 'brazo' },
          this.choice(
            [
              { v: 0.35, label: 'Suave' },
              { v: 0.7, label: 'Normal' },
              { v: 1, label: 'A fondo' },
            ],
            effort,
            (x) => (effort = x as number),
          ),
          tap(h('div', { class: 'btn sec chico', role: 'button' }, 'Agregar ', count), add),
          queue,
          done,
        ),
      ),
    ).classList.add('ancho');
    refresh();
  }
}
