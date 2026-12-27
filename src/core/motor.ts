// La red de seguridad del motor de dibujo. Recuerda entre visitas si el equipo
// aguanto, y si no aguanto baja un escalon la proxima vez:
//   1. dos arranques seguidos que no llegan a buen puerto, cambia de motor o de calidad
//   2. imagen completamente negra, vuelve a WebGL2
//   3. lento aun con la resolucion en el minimo, tope de calidad mas bajo por unos dias

import type { Tier } from './settings';

// La v1 aprendia mal: tomaba por lento un telefono en ahorro de bateria y lo
// dejaba en Bajo para siempre. Lo que haya guardado se bota.
const KEY = 'chapitas.motor.v2';
/** Lo que dura un tope de calidad antes de volver a probar mas arriba. */
const VENCE = 3 * 24 * 3600 * 1000;
const ESCALA: Tier[] = ['bajo', 'medio', 'alto', 'ultra'];

interface Memo {
  /** Arranques que no llegaron a estar firmes. */
  intentos: number;
  /** El ultimo arranque uso WebGPU. */
  gpu: boolean;
  /** Con que calidad arranco. */
  tier: Tier | null;
  /** WebGPU ya fallo en este equipo. */
  soloGl: boolean;
  /** Calidad maxima que aguanta, y hasta cuando se le cree. */
  tope: Tier | null;
  topeHasta: number;
}

const VACIO: Memo = { intentos: 0, gpu: false, tier: null, soloGl: false, tope: null, topeHasta: 0 };

export function abajo(t: Tier): Tier {
  return ESCALA[Math.max(0, ESCALA.indexOf(t) - 1)];
}

export function menor(a: Tier, b: Tier): Tier {
  return ESCALA.indexOf(a) < ESCALA.indexOf(b) ? a : b;
}

export class Motor {
  private m: Memo = { ...VACIO };

  constructor() {
    try {
      const raw = localStorage.getItem(KEY);
      if (raw) this.m = { ...VACIO, ...(JSON.parse(raw) as Partial<Memo>) };
    } catch {
      /* sin memoria se arranca normal */
    }
    try {
      localStorage.removeItem('chapitas.motor.v1');
    } catch {
      /* nada */
    }
    if (this.m.tope && Date.now() > this.m.topeHasta) this.m.tope = null;
    if (this.m.intentos >= 2) {
      if (this.m.gpu) this.m.soloGl = true;
      else if (this.m.tier) this.topa(abajo(this.m.tier));
      this.m.intentos = 0;
      this.guarda();
    }
  }

  get soloGl(): boolean {
    return this.m.soloGl;
  }

  get tope(): Tier | null {
    return this.m.tope;
  }

  private topa(t: Tier): void {
    this.m.tope = t;
    this.m.topeHasta = Date.now() + VENCE;
  }

  private guarda(): void {
    try {
      localStorage.setItem(KEY, JSON.stringify(this.m));
    } catch {
      /* nada */
    }
  }

  empieza(gpu: boolean, tier: Tier): void {
    this.m.intentos++;
    this.m.gpu = gpu;
    this.m.tier = tier;
    this.guarda();
  }

  /**
   * Ya lleva rato dibujando bien, o el jugador se fue por su cuenta. Lo segundo
   * tambien cuenta: cuando el telefono mata la pagina por falta de memoria no
   * avisa, asi que si aviso no fue un arranque fallido.
   */
  firme(): void {
    if (this.m.intentos === 0) return;
    this.m.intentos = 0;
    this.guarda();
  }

  /** WebGPU dibujo en negro. Devuelve true si vale la pena recargar. */
  negro(): boolean {
    if (this.m.soloGl) return false;
    this.m.soloGl = true;
    this.m.intentos = 0;
    this.guarda();
    return true;
  }

  lento(tier: Tier): void {
    const t = abajo(tier);
    if (t === tier || (this.m.tope && ESCALA.indexOf(this.m.tope) <= ESCALA.indexOf(t))) return;
    this.topa(t);
    this.guarda();
  }

  /** El jugador escogio a mano: se olvida lo aprendido. */
  olvida(): void {
    this.m = { ...VACIO };
    this.guarda();
  }
}

/** Mira si lo ultimo que se dibujo es todo negro. Hay que llamarlo justo despues de dibujar. */
export function estaNegro(canvas: HTMLCanvasElement): boolean {
  try {
    const c = document.createElement('canvas');
    c.width = 24;
    c.height = 14;
    const g = c.getContext('2d', { willReadFrequently: true });
    if (!g) return false;
    g.drawImage(canvas, 0, 0, 24, 14);
    const d = g.getImageData(0, 0, 24, 14).data;
    let top = 0;
    for (let i = 0; i < d.length; i += 4) top = Math.max(top, d[i], d[i + 1], d[i + 2]);
    return top < 6;
  } catch {
    return false;
  }
}
