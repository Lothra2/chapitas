// Bucle principal. La simulacion avanza a paso fijo; el dibujo va libre.

export interface LoopHooks {
  /** dt real, en segundos, ya acotado. */
  frame(dt: number, now: number): void;
}

export class Loop {
  private last = 0;
  private running = false;
  private raf = 0;
  fps = 60;
  frameMs = 16;
  /** Lo que duro este cuadro, sin suavizar. */
  crudo = 16;

  constructor(private hooks: LoopHooks) {
    this.tick = this.tick.bind(this);
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    this.raf = requestAnimationFrame(this.tick);
    document.addEventListener('visibilitychange', () => {
      this.last = performance.now();
    });
  }

  stop(): void {
    this.running = false;
    cancelAnimationFrame(this.raf);
  }

  private tick(now: number): void {
    if (!this.running) return;
    this.raf = requestAnimationFrame(this.tick);
    let dt = (now - this.last) / 1000;
    this.last = now;
    if (dt <= 0) return;
    this.crudo = dt * 1000;
    this.frameMs += (dt * 1000 - this.frameMs) * 0.05;
    this.fps = 1000 / this.frameMs;
    if (dt > 0.1) dt = 0.1;
    this.hooks.frame(dt, now / 1000);
  }
}

/** Emisor de eventos minimo y tipado. */
export class Emitter<T extends Record<string, unknown>> {
  private map = new Map<keyof T, Set<(p: never) => void>>();

  on<K extends keyof T>(k: K, fn: (p: T[K]) => void): () => void {
    let set = this.map.get(k);
    if (!set) this.map.set(k, (set = new Set()));
    set.add(fn as (p: never) => void);
    return () => set!.delete(fn as (p: never) => void);
  }

  emit<K extends keyof T>(k: K, p: T[K]): void {
    const set = this.map.get(k);
    if (set) for (const fn of [...set]) (fn as (p: T[K]) => void)(p);
  }
}
