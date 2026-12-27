// El palo cuando nadie lo agarra: se cae, rebota y rueda. Dos puntas unidas por
// una vara rigida, que es toda la fisica que hace falta para que se crea.

import * as THREE from 'three/webgpu';

const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);

export class Rod {
  private a = V();
  private b = V();
  private va = V();
  private vb = V();
  active = false;
  private rest = 0;
  /** Se llama con la fuerza de cada golpe contra el piso. */
  onHit: ((speed: number, p: THREE.Vector3) => void) | null = null;

  constructor(private length: number, private radius: number) {}

  /** Lo suelta desde donde esta. v = velocidad del centro, w = giro en rad/s. */
  drop(knob: THREE.Vector3, dir: THREE.Vector3, v: THREE.Vector3, w: THREE.Vector3): void {
    this.a.copy(knob);
    this.b.copy(knob).addScaledVector(dir, this.length);
    const half = dir.clone().multiplyScalar(this.length / 2);
    const spin = V().crossVectors(w, half);
    this.va.copy(v).sub(spin);
    this.vb.copy(v).add(spin);
    this.active = true;
    this.rest = 0;
  }

  step(dt: number, floor: (x: number, z: number) => number): void {
    if (!this.active || dt <= 0) return;
    const n = Math.max(1, Math.ceil(dt / 0.004));
    const h = dt / n;
    for (let i = 0; i < n; i++) this.tick(h, floor);
  }

  private tick(h: number, floor: (x: number, z: number) => number): void {
    if (this.rest > 0.4) return;
    for (const [p, v] of [
      [this.a, this.va],
      [this.b, this.vb],
    ]) {
      v.y -= 9.81 * h;
      p.addScaledVector(v, h);
    }
    // La vara no se estira: corregir largo y velocidad a lo largo del eje.
    const d = V().subVectors(this.b, this.a);
    const L = d.length();
    d.divideScalar(L);
    const fix = (L - this.length) / 2;
    this.a.addScaledVector(d, fix);
    this.b.addScaledVector(d, -fix);
    const rel = V().subVectors(this.vb, this.va).dot(d) / 2;
    this.va.addScaledVector(d, rel);
    this.vb.addScaledVector(d, -rel);
    let touching = 0;
    for (const [p, v] of [
      [this.a, this.va],
      [this.b, this.vb],
    ]) {
      const y = floor(p.x, p.z) + this.radius;
      if (p.y >= y) continue;
      p.y = y;
      touching++;
      if (v.y < 0) {
        const hit = -v.y;
        if (hit > 0.7) this.onHit?.(hit, p);
        v.y = hit > 0.35 ? hit * 0.34 : 0;
      }
      const k = Math.exp(-h * 7);
      v.x *= k;
      v.z *= k;
    }
    const slow = this.va.lengthSq() + this.vb.lengthSq() < 0.02;
    this.rest = touching === 2 && slow ? this.rest + h : 0;
  }

  read(knob: THREE.Vector3, dir: THREE.Vector3): void {
    knob.copy(this.a);
    dir.subVectors(this.b, this.a).normalize();
  }
}
