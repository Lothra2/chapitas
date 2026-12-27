// Generador pseudoaleatorio con semilla. Toda la simulacion usa esto y nunca
// Math.random, para que una jugada se pueda repetir identica (repeticiones,
// pruebas y partidas en linea).

export class Rng {
  private s: number;

  constructor(seed: number) {
    this.s = seed >>> 0 || 0x9e3779b9;
  }

  /** Entero de 32 bits. */
  u32(): number {
    let t = (this.s += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }

  /** Uniforme en [0, 1). */
  next(): number {
    return this.u32() / 4294967296;
  }

  range(a: number, b: number): number {
    return a + (b - a) * this.next();
  }

  int(n: number): number {
    return Math.floor(this.next() * n);
  }

  chance(p: number): boolean {
    return this.next() < p;
  }

  /** Normal estandar aproximada (suma de uniformes, sin funciones trascendentes). */
  gauss(): number {
    let s = 0;
    for (let i = 0; i < 6; i++) s += this.next();
    return (s - 3) * 1.41421356;
  }

  pick<T>(arr: readonly T[]): T {
    return arr[this.int(arr.length)];
  }

  /** Eleccion ponderada. */
  weighted<T>(items: readonly T[], weights: readonly number[]): T {
    let total = 0;
    for (const w of weights) total += Math.max(0, w);
    let r = this.next() * total;
    for (let i = 0; i < items.length; i++) {
      r -= Math.max(0, weights[i]);
      if (r <= 0) return items[i];
    }
    return items[items.length - 1];
  }

  fork(): Rng {
    return new Rng(this.u32());
  }

  get state(): number {
    return this.s;
  }
}

/** Mezcla dos enteros en una semilla. */
export function mixSeed(a: number, b: number): number {
  let h = (a ^ 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (b + 0x9e3779b9 + (h << 6) + (h >>> 2)), 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}
