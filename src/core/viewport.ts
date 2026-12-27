// La pantalla del juego siempre es apaisada. Si el telefono esta en vertical
// (o la app que lo muestra no gira), todo el juego se gira 90 grados y el
// jugador sostiene el telefono de lado. Los toques se convierten al mismo
// sistema, asi el resto del codigo nunca se entera.

export interface Size {
  w: number;
  h: number;
}

type Listener = (s: Size) => void;

export class Viewport {
  readonly root: HTMLElement;
  w = 1280;
  h = 720;
  rotated = false;
  private listeners: Listener[] = [];

  constructor(root: HTMLElement) {
    this.root = root;
    this.update = this.update.bind(this);
    window.addEventListener('resize', this.update);
    window.addEventListener('orientationchange', () => setTimeout(this.update, 60));
    if (window.visualViewport) window.visualViewport.addEventListener('resize', this.update);
    this.update();
  }

  private update(): void {
    const W = Math.max(1, window.innerWidth);
    const H = Math.max(1, window.innerHeight);
    const rot = H > W * 1.05;
    this.rotated = rot;
    this.w = rot ? H : W;
    this.h = rot ? W : H;
    const st = this.root.style;
    st.width = this.w + 'px';
    st.height = this.h + 'px';
    st.transform = rot ? `translateX(${W}px) rotate(90deg)` : '';
    this.root.classList.toggle('rot', rot);
    for (const l of this.listeners) l({ w: this.w, h: this.h });
  }

  onResize(l: Listener): void {
    this.listeners.push(l);
    l({ w: this.w, h: this.h });
  }

  /** De coordenadas de pantalla a coordenadas del juego. */
  toLocal(clientX: number, clientY: number): { x: number; y: number } {
    if (!this.rotated) return { x: clientX, y: clientY };
    return { x: clientY, y: window.innerWidth - clientX };
  }

  /** Un desplazamiento de pantalla, girado igual que la vista. */
  deltaToLocal(dx: number, dy: number): { x: number; y: number } {
    if (!this.rotated) return { x: dx, y: dy };
    return { x: dy, y: -dx };
  }

  get aspect(): number {
    return this.w / this.h;
  }
}
