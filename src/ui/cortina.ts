// La cortina de la transmision: tres franjas cruzan la pantalla y la chapa pasa rodando con
// ellas. Mientras esta todo tapado la gente cambia de puesto y la camara de sitio, y nadie
// ve a uno desaparecer de un lado y aparecer en otro.

import { h } from './dom';

/** Lo que tarda en taparse todo. El sonido `barrido` llega a lo mas fuerte justo ahi. */
export const TAPA = 0.35;
const DURA = 0.8;
/** Cuando entra cada franja, cuando se va despues de taparse y cuanto tarda en cruzar. */
const FRANJAS = [
  { clase: 'mango', entra: 0, sale: 0.15, cruza: 0.27 },
  { clase: 'rojo', entra: 0.045, sale: 0.075, cruza: 0.27 },
  { clase: 'noche', entra: 0.09, sale: 0, cruza: 0.26 },
] as const;

const recorta = (x: number): number => Math.min(1, Math.max(0, x));

export class Cortina {
  readonly el: HTMLElement;
  private franjas: HTMLElement[];
  private chapa: HTMLElement;
  private t = -1;
  private quieta = 0;
  private cambio: (() => void) | null = null;
  private ancho = 0;
  private suave = false;

  constructor(img: string) {
    this.franjas = FRANJAS.map((f) => h('i', { class: f.clase }));
    const cara = h('img', { src: img, alt: '', draggable: 'false' }) as HTMLImageElement;
    // Que la primera vez ya este lista para pintar.
    void cara.decode?.().catch(() => {});
    this.chapa = h('div', { class: 'rueda' }, h('i'), cara);
    this.el = h('div', { class: 'cortina', 'aria-hidden': 'true' }, ...this.franjas, this.chapa);
    this.quita();
  }

  get activa(): boolean {
    return this.t >= 0;
  }

  /** La pantalla esta tapada del todo. */
  get tapada(): boolean {
    return this.quieta > 0;
  }

  /** Tapa, hace el cambio y destapa. Con `ya` sale tapada de una vez, para lo que no puede esperar. */
  pasa(cambio: (() => void) | null, ya = false): void {
    this.cambio = cambio;
    this.ancho = this.el.parentElement?.clientWidth || 800;
    this.suave = !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (ya) {
      this.t = TAPA;
      this.quieta = 2;
    } else if (this.t < 0 || this.t > TAPA) {
      this.t = 0;
      this.quieta = 0;
    }
    this.pinta();
  }

  /** Lo que iba a pasar detras ya no va. Si estaba tapando, igual termina de pasar. */
  olvida(): void {
    this.cambio = null;
  }

  /** En pausa no estorba: al seguir vuelve por donde iba. */
  oculta(): void {
    if (this.t >= 0) this.el.style.display = 'none';
  }

  frame(dt: number): void {
    if (this.t < 0) return;
    if (this.quieta > 0) {
      // Primero se ve cerrada, y en el cuadro que sigue se hace el cambio: eso puede tardar.
      if (--this.quieta === 1) {
        const fn = this.cambio;
        this.cambio = null;
        fn?.();
      }
    } else {
      const antes = this.t;
      this.t += Math.min(dt, 1 / 24);
      if (antes < TAPA && this.t >= TAPA) {
        this.t = TAPA;
        this.quieta = 2;
      }
    }
    if (this.t > DURA) this.quita();
    else this.pinta();
  }

  private quita(): void {
    this.t = -1;
    this.quieta = 0;
    this.el.style.display = 'none';
  }

  private pinta(): void {
    this.el.style.display = '';
    const t = this.t;
    if (this.suave) {
      // Quien pidio menos movimiento ve un fundido.
      this.el.style.opacity = String(t < TAPA ? recorta(t / (TAPA * 0.8)) : 1 - recorta((t - TAPA) / 0.3));
      return;
    }
    this.el.style.opacity = '';
    for (let i = 0; i < FRANJAS.length; i++) {
      const f = FRANJAS[i];
      const a = 1 - recorta((t - f.entra) / f.cruza);
      const b = recorta((t - TAPA - f.sale) / f.cruza);
      const x = b > 0 ? b * b * 100 : -a * a * 100;
      this.franjas[i].style.transform = `translate3d(${x.toFixed(2)}%,0,0) skewX(-12deg)`;
    }
    // Rueda: lo que gira es lo que avanza.
    const a = 1 - recorta(t / TAPA);
    const b = recorta((t - TAPA) / (DURA - TAPA - 0.06));
    const x = 0.8 * this.ancho * (b * b - a * a);
    const r = this.chapa.offsetWidth / 2 || 90;
    const golpe = 1 + 0.1 * Math.exp(-Math.abs(t - TAPA) * 14);
    this.chapa.style.transform = `translate3d(${x.toFixed(1)}px,0,0) rotate(${((x / r) * 57.3 - 6).toFixed(1)}deg) scale(${golpe.toFixed(3)})`;
  }
}
