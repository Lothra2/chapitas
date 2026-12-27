// La pantalla completa, que cada aparato da a su manera. En la computadora y en Android la
// pagina la pide y ya. El iPad tambien la da, pero bajar el dedo lo saca y ese gesto no se
// puede apagar, asi que alli se lanza al reves. El iPhone se la guarda a los videos: queda
// acomodar el telefono, o instalar el juego cuando tenga su propia direccion.

/** Que se puede hacer aqui. */
export type CasoPantalla =
  /** Se pide y listo. */
  | 'va'
  /** Se puede, pero bajar el dedo saca. */
  | 'fragil'
  /** iPad dentro de una app que no la da. */
  | 'ipad-app'
  | 'iphone'
  /** En su propia direccion se puede instalar. */
  | 'instala'
  | 'no'
  /** Ya se abrio desde el icono: no hay nada que pedir. */
  | 'instalado';

const ua = navigator.userAgent;
const IPHONE = /iPhone|iPod/.test(ua);
const IPAD = /iPad/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);

const casa = (q: string): boolean => {
  try {
    return matchMedia(q).matches;
  } catch {
    return false;
  }
};

export class Pantalla {
  /** Se abrio desde un icono, sin barras. Se mira al entrar: despues, pedirla tambien cuenta como eso. */
  private readonly instalado = casa('(display-mode: standalone), (display-mode: fullscreen)') || (navigator as { standalone?: boolean }).standalone === true;
  onCambio: (() => void) | null = null;

  constructor() {
    for (const e of ['fullscreenchange', 'webkitfullscreenchange']) document.addEventListener(e, () => this.onCambio?.());
  }

  get llena(): boolean {
    const d = document as Document & { webkitFullscreenElement?: Element };
    return !!(d.fullscreenElement ?? d.webkitFullscreenElement);
  }

  /** El dedo que baja saca de la pantalla completa. */
  get fragil(): boolean {
    return IPHONE || IPAD;
  }

  get caso(): CasoPantalla {
    const d = document as Document & { webkitFullscreenEnabled?: boolean };
    if (this.instalado) return 'instalado';
    if (d.fullscreenEnabled || d.webkitFullscreenEnabled) return this.fragil ? 'fragil' : 'va';
    const suelto = window.parent === window && !document.querySelector('meta[name="empacado"]');
    if (suelto && this.fragil) return 'instala';
    return IPHONE ? 'iphone' : IPAD ? 'ipad-app' : 'no';
  }

  /** Entra o sale. Solo funciona llamada desde un toque. Devuelve si quedo como se pidio. */
  async alterna(): Promise<boolean> {
    const d = document as Document & { webkitExitFullscreen?: () => void };
    const e = document.documentElement as HTMLElement & { webkitRequestFullscreen?: () => void };
    const quiere = !this.llena;
    try {
      if (!quiere) await (d.exitFullscreen ? d.exitFullscreen() : d.webkitExitFullscreen?.());
      else if (e.requestFullscreen) await e.requestFullscreen({ navigationUI: 'hide' });
      else if (e.webkitRequestFullscreen) e.webkitRequestFullscreen();
      else return false;
    } catch {
      return false;
    }
    // En un telefono, de una vez acostado. Donde no se deja, el juego se voltea solo.
    if (quiere) (screen.orientation as { lock?: (o: string) => Promise<void> } | undefined)?.lock?.('landscape').catch(() => {});
    return true;
  }
}
