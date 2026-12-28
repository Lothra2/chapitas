// Las paredes que alguien tiene al lado: ninguna parte del cuerpo pasa de ahi.
//
// Un gesto de la captura no sabe donde lo van a hacer. Al lado de una casa, el brazo
// que se abre le entra a la pared. Aqui cada punto del cuerpo que se metio en una caja
// del lugar sabe por donde sale y cuanto, y quien arma la pose decide que hace con eso.

import * as THREE from 'three/webgpu';
import type { Box } from '../sim/field';
import { smooth } from './cuerpo';

/** Lo que queda a la altura del cuerpo: ni el piso, ni los techos, ni lo que no pasa de la rodilla. */
export const murosDe = (boxes: readonly Box[]): Box[] =>
  boxes.filter((b) => b.tag !== 'ground' && b.tag !== 'roof' && b.c.y - b.h.y < 2 && b.c.y + b.h.y > 0.62 && !/^gavera/.test(b.name ?? ''));

/** Mas delgado que esto se le puede dar la vuelta con el brazo: un poste, un tubo. */
const DELGADO = 0.3;

interface Lado {
  b: Box;
  /** El cuerpo visto desde la caja. */
  x: number;
  z: number;
  /** Punto mas cercano y hacia donde queda libre, para lo delgado. */
  qx: number;
  qz: number;
  nx: number;
  nz: number;
}

export class Paredes {
  private lados: Lado[] = [];
  n = 0;
  /** Lo que hay hasta la mas cercana, hasta donde se busco. */
  sitio = Infinity;

  /** Las que le quedan a `r` metros o menos a quien esta parado en (x, z). */
  busca(muros: readonly Box[], x: number, z: number, r: number): void {
    this.n = 0;
    this.sitio = Infinity;
    for (const b of muros) {
      const dx = x - b.c.x;
      const dz = z - b.c.z;
      const lx = dx * b.cos - dz * b.sin;
      const lz = dx * b.sin + dz * b.cos;
      const ex = lx - Math.max(-b.h.x, Math.min(b.h.x, lx));
      const ez = lz - Math.max(-b.h.z, Math.min(b.h.z, lz));
      const d = Math.hypot(ex, ez);
      // El que esta adentro se sento o se monto ahi a proposito.
      if (d > r || d < 0.01) continue;
      const l = (this.lados[this.n] ??= { b, x: 0, z: 0, qx: 0, qz: 0, nx: 0, nz: 0 });
      this.n++;
      this.sitio = Math.min(this.sitio, d);
      l.b = b;
      l.x = lx;
      l.z = lz;
      l.nx = (ex * b.cos + ez * b.sin) / d;
      l.nz = (ez * b.cos - ex * b.sin) / d;
      l.qx = x - l.nx * d;
      l.qz = z - l.nz * d;
    }
  }

  /**
   * Cuanto y hacia donde hay que mover un punto de grosor `m` para que quede de este lado
   * de todo. Devuelve cuanto; `out` queda con el corrimiento.
   */
  saca(p: THREE.Vector3, m: number, out: THREE.Vector3): number {
    out.set(0, 0, 0);
    for (let vuelta = 0; vuelta < 2; vuelta++) {
      let movio = false;
      for (let i = 0; i < this.n; i++) {
        const l = this.lados[i];
        const b = l.b;
        // Por encima de un muro bajito el brazo pasa, y por debajo de un balcon tambien.
        const alto = (1 - smooth((p.y - b.c.y - b.h.y) / 0.12)) * (1 - smooth((b.c.y - b.h.y - p.y) / 0.12));
        if (alto <= 0) continue;
        const px = p.x + out.x;
        const pz = p.z + out.z;
        if (b.h.x < DELGADO && b.h.z < DELGADO) {
          const s = (px - l.qx) * l.nx + (pz - l.qz) * l.nz;
          if (s >= m) continue;
          const t = Math.abs((pz - l.qz) * l.nx - (px - l.qx) * l.nz);
          const v = (m - s) * (1 - smooth((t - Math.max(b.h.x, b.h.z) - m) / 0.2)) * alto;
          if (v <= 1e-4) continue;
          out.x += l.nx * v;
          out.z += l.nz * v;
          movio = true;
          continue;
        }
        const dx = px - b.c.x;
        const dz = pz - b.c.z;
        const x = dx * b.cos - dz * b.sin;
        const z = dx * b.sin + dz * b.cos;
        const fueraX = Math.abs(l.x) > b.h.x;
        const fueraZ = Math.abs(l.z) > b.h.z;
        // Sale por la cara que da a donde esta parado, o por una esquina si le queda mas cerca.
        const sx = fueraX ? Math.sign(l.x) : Math.sign(x) || 1;
        const sz = fueraZ ? Math.sign(l.z) : Math.sign(z) || 1;
        const ax = b.h.x + m - x * sx;
        const az = b.h.z + m - z * sz;
        if (ax <= 1e-4 || az <= 1e-4) continue;
        const porX = ax < az;
        const v = Math.min(ax, az) * alto;
        const ux = porX ? sx * v : 0;
        const uz = porX ? 0 : sz * v;
        out.x += ux * b.cos + uz * b.sin;
        out.z += uz * b.cos - ux * b.sin;
        movio = true;
      }
      if (!movio) break;
    }
    return Math.hypot(out.x, out.z);
  }
}
