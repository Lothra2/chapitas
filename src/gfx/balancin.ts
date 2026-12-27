// Los balancines de la Escuela de Petroleo. El mecanismo es el de verdad: la
// manivela da vueltas, la biela empuja la cola de la viga y la cabeza de caballo
// sube y baja la barra del pozo. Cada pieza sale de la geometria de las otras,
// por eso la subida y la bajada no duran lo mismo.

import * as THREE from 'three/webgpu';

interface BalancinJson {
  tipo?: string;
  /** Donde arranca la vuelta, para que dos vecinos no vayan iguales. */
  fase?: number;
  golpes_por_minuto?: number;
  nodos: { viga: string; manivela: string; biela: string; barra: string };
  u: number[];
  eje: number[];
  arriba: number[];
  pivote_viga: number[];
  centro_manivela: number[];
  radio_manivela: number;
  cola: number[];
  largo_biela: number;
  pasador_reposo: number[];
  angulo_manivela_reposo: number;
  radio_cabeza: number;
  barra: { x: number; z: number; y_reposo: number };
  signo_rama?: number;
}

const vec = (a: number[]): THREE.Vector3 => new THREE.Vector3(a[0], a[1], a[2]);

export class Balancin {
  /** La boca del pozo, por donde revienta si le pegan. */
  readonly pozo: THREE.Vector3;
  private viga: THREE.Object3D;
  private manivela: THREE.Object3D;
  private biela: THREE.Object3D;
  private barra: THREE.Object3D;
  private u: THREE.Vector3;
  private eje: THREE.Vector3;
  private arr: THREE.Vector3;
  private pivote: THREE.Vector3;
  private centro: THREE.Vector3;
  private r: number;
  private largo: number;
  private a: number;
  private a0: number;
  private th0: number;
  private g0: number;
  private cabeza: number;
  private y0: number;
  private rama: number;
  private w: number;
  private th: number;
  /** El golpe: cuanto se sacude la manivela y cuanto se acelera. */
  private temblor = 0;
  private temblorV = 0;
  private prisa = 0;
  /** Se queja cuando la viga cambia de direccion, arriba y abajo. */
  alCrujir: ((p: THREE.Vector3) => void) | null = null;
  private pin = new THREE.Vector3();
  private cola = new THREE.Vector3();
  private d = new THREE.Vector3();

  private constructor(j: BalancinJson, n: { viga: THREE.Object3D; manivela: THREE.Object3D; biela: THREE.Object3D; barra: THREE.Object3D }) {
    this.viga = n.viga;
    this.manivela = n.manivela;
    this.biela = n.biela;
    this.barra = n.barra;
    this.u = vec(j.u).normalize();
    this.eje = vec(j.eje).normalize();
    this.arr = vec(j.arriba).normalize();
    this.pivote = vec(j.pivote_viga);
    this.centro = vec(j.centro_manivela);
    this.r = j.radio_manivela;
    this.largo = j.largo_biela;
    this.rama = j.signo_rama ?? -1;
    this.cabeza = j.radio_cabeza;
    this.y0 = j.barra.y_reposo;
    this.th0 = j.angulo_manivela_reposo;
    this.th = this.th0 + (j.fase ?? 0);
    this.w = ((j.golpes_por_minuto ?? 8) * Math.PI * 2) / 60;
    const cola = vec(j.cola);
    const a = this.d.copy(cola).sub(this.pivote);
    this.a = a.length();
    this.a0 = this.angulo(a);
    this.g0 = this.angulo(cola.sub(vec(j.pasador_reposo)));
    this.pozo = new THREE.Vector3(j.barra.x, 1.62, j.barra.z);
    this.pon();
  }

  /** Los que traiga el escenario. Si a uno le falta una pieza, se queda quieto y ya. */
  static busca(datos: unknown, raiz: THREE.Object3D): Map<string, Balancin> {
    const out = new Map<string, Balancin>();
    if (!datos || typeof datos !== 'object') return out;
    for (const [k, v] of Object.entries(datos as Record<string, BalancinJson>)) {
      if (!v || typeof v !== 'object' || v.tipo !== 'balancin') continue;
      const pieza = (n: string): THREE.Object3D | undefined => raiz.getObjectByName(n);
      const viga = pieza(v.nodos.viga);
      const manivela = pieza(v.nodos.manivela);
      const biela = pieza(v.nodos.biela);
      const barra = pieza(v.nodos.barra);
      if (viga && manivela && biela && barra) out.set(k, new Balancin(v, { viga, manivela, biela, barra }));
    }
    return out;
  }

  private angulo(v: THREE.Vector3): number {
    return Math.atan2(v.dot(this.arr), v.dot(this.u));
  }

  private punto(o: THREE.Vector3, c: THREE.Vector3, r: number, a: number): THREE.Vector3 {
    return o.copy(c).addScaledVector(this.u, Math.cos(a) * r).addScaledVector(this.arr, Math.sin(a) * r);
  }

  private pon(): void {
    const th = this.th + this.temblor;
    const pin = this.punto(this.pin, this.centro, this.r, th);
    const d = this.d.copy(pin).sub(this.pivote);
    const D = this.angulo(d);
    const l = d.length();
    const c = (this.a * this.a + l * l - this.largo * this.largo) / (2 * this.a * l);
    const A = D + this.rama * Math.acos(Math.max(-1, Math.min(1, c)));
    const phi = A - this.a0;
    this.viga.quaternion.setFromAxisAngle(this.eje, phi);
    this.manivela.quaternion.setFromAxisAngle(this.eje, th - this.th0);
    const cola = this.punto(this.cola, this.pivote, this.a, A);
    this.biela.position.copy(pin);
    this.biela.quaternion.setFromAxisAngle(this.eje, this.angulo(cola.sub(pin)) - this.g0);
    this.barra.position.y = this.y0 + this.cabeza * phi;
  }

  /** Le dieron un chapazo: se estremece completo y el motor se embala. */
  golpe(): void {
    this.temblorV += 5.5;
    this.prisa = 1;
  }

  update(dt: number): void {
    this.prisa *= Math.exp(-dt * 0.42);
    const antes = Math.floor(this.th / Math.PI);
    this.th += this.w * dt * (1 + this.prisa * 4.5);
    if (Math.floor(this.th / Math.PI) !== antes) this.alCrujir?.(this.pivote);
    if (this.th > this.th0 + Math.PI * 200) this.th -= Math.PI * 200;
    if (this.temblor !== 0 || this.temblorV !== 0) {
      const n = Math.max(1, Math.ceil(dt / 0.008));
      const h = dt / n;
      for (let i = 0; i < n; i++) {
        this.temblorV += (-900 * this.temblor - 7 * this.temblorV) * h;
        this.temblor += this.temblorV * h;
      }
      if (Math.abs(this.temblor) < 1e-4 && Math.abs(this.temblorV) < 1e-3) this.temblor = this.temblorV = 0;
    }
    this.pon();
  }
}
