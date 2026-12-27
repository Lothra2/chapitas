// Cuanta resolucion aguanta el equipo. Mide lo que dura cada cuadro y busca el
// nivel mas alto que sostiene el paso.
//
// La trampa: un cuadro lento no siempre es culpa de la resolucion. El iPhone
// dibuja a 30 cuadros pase lo que pase cuando esta en ahorro de bateria, cuando se
// calienta o cuando nadie ha tocado la pagina. Bajar puntos ahi es perder imagen
// por nada. Por eso primero se prueba con el minimo: si asi no mejora, la culpa es
// de otro y la resolucion vuelve a donde estaba.

export const NIVELES = [0.5, 0.6, 0.7, 0.8, 0.9, 1];

/** Mas lento que esto se nota. */
const LENTO = 20.5;
/** Con esto va parejo a 60. */
const PAREJO = 18.2;
/** Cuadros por medicion y los que se botan al cambiar de tamano. */
const MUESTRA = 40;
const RESPIRO = 14;
/** Segundos hasta volver a probar mas arriba, y hasta volver a sospechar de la resolucion. */
const SUBE = 45;
const SOSPECHA = 90;

type Estado = 'quieto' | 'normal' | 'prueba' | 'busca';

export class Paso {
  private estado: Estado = 'quieto';
  private i = NIVELES.length - 1;
  private m: number[] = [];
  private respiro = 0;
  /** Milisegundos de juego medidos, para las esperas. */
  private t = 0;
  private antes = { i: 0, ms: 0 };
  private lo = 0;
  private hi = 0;
  private subeEn = 0;
  private cadaCuanto = SUBE;
  private sospechaEn = 0;
  private cadaSospecha = SOSPECHA;
  private ahogos = 0;
  /** Ya se comprobo que la resolucion es lo que pesa, y ni en el minimo da. */
  ahogado = false;

  /** Hasta que alguien toca la pagina el navegador la lleva a media maquina: no se mide. */
  arranca(): void {
    if (this.estado !== 'quieto') return;
    this.estado = 'normal';
    this.respiro = 120;
  }

  /** Recibe lo que duro el cuadro y devuelve la escala de resolucion, 0.5 a 1. */
  mide(ms: number): number {
    if (this.estado === 'quieto') return NIVELES[this.i];
    // Un tropezon largo es la app cargando o volviendo de otra parte.
    if (ms > 250) {
      this.m.length = 0;
      this.respiro = Math.max(this.respiro, 30);
      return NIVELES[this.i];
    }
    this.t += ms;
    if (this.respiro > 0) {
      this.respiro--;
      return NIVELES[this.i];
    }
    this.m.push(ms);
    if (this.m.length >= MUESTRA) {
      this.m.sort((a, b) => a - b);
      const n = Math.floor(MUESTRA * 0.88);
      let s = 0;
      for (let k = 0; k < n; k++) s += this.m[k];
      this.m.length = 0;
      this.decide(s / n);
    }
    return NIVELES[this.i];
  }

  private pon(i: number): void {
    if (i === this.i) return;
    this.i = i;
    this.respiro = RESPIRO;
  }

  private decide(ms: number): void {
    const s = this.t / 1000;
    if (this.estado === 'prueba') {
      // Con la cuarta parte de los puntos, mejoro o no mejoro?
      if (ms > this.antes.ms * 0.9) {
        this.estado = 'normal';
        this.sospechaEn = s + this.cadaSospecha;
        this.cadaSospecha = Math.min(900, this.cadaSospecha * 2);
        this.pon(this.antes.i);
        return;
      }
      this.cadaSospecha = SOSPECHA;
      if (ms > LENTO) {
        // Ayuda, pero ni asi llega.
        this.estado = 'normal';
        this.ahogos = 1;
        return;
      }
      this.lo = 0;
      this.hi = this.antes.i;
      this.estado = 'busca';
      this.parte();
      return;
    }
    if (this.estado === 'busca') {
      if (ms < PAREJO) this.lo = this.i;
      else this.hi = this.i;
      this.parte();
      return;
    }
    if (ms > LENTO) {
      if (this.i === 0) {
        if (this.ahogos > 0 && ++this.ahogos > 9) this.ahogado = true;
        return;
      }
      if (s < this.sospechaEn) return;
      // Si se puso lento por haber subido, ese era el techo y se espera el doble.
      if (this.subeEn > s + this.cadaCuanto - 6) this.cadaCuanto = Math.min(600, this.cadaCuanto * 2);
      this.antes = { i: this.i, ms };
      this.estado = 'prueba';
      this.pon(0);
      return;
    }
    if (ms < PAREJO) {
      this.ahogos = 0;
      if (this.i < NIVELES.length - 1 && s > this.subeEn) {
        this.subeEn = s + this.cadaCuanto;
        this.pon(this.i + 1);
      }
    }
  }

  /** Mitad y mitad entre lo que aguanta y lo que no, hasta quedar en el mejor. */
  private parte(): void {
    if (this.hi - this.lo <= 1) {
      this.estado = 'normal';
      this.subeEn = this.t / 1000 + this.cadaCuanto;
      this.pon(this.lo);
      return;
    }
    this.pon((this.lo + this.hi) >> 1);
  }
}
