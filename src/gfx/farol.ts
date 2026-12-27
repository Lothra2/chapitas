// La luz que manda de noche: un bombillo con su plato, o un poste. A diferencia
// del sol esta ahi mismo, a cuatro metros: las sombras se abren desde el, lo que
// se aleja se apaga y, si le pegan, se mece y con el se mece la calle entera.

import * as THREE from 'three/webgpu';
import type { Air, AirOpts } from './air';

export interface FarolJson {
  /** Donde esta el bombillo. */
  p: number[];
  /** Hacia donde apunta. Si no se dice, derecho hacia abajo. */
  hacia?: number[];
  color: number[];
  /** Candelas, en la escala del horneado. */
  intensidad: number;
  /** Medio angulo del cono, en grados, y que parte se difumina. */
  angulo?: number;
  penumbra?: number;
  /** De donde guinda el cable. Si no guinda, no se mece. */
  cuelga?: number[] | null;
  /** Pieza del escenario que se mece con el, con el origen en el amarre. */
  nodo?: string;
}

export class Farol {
  readonly p = new THREE.Vector3();
  readonly dir = new THREE.Vector3(0, -1, 0);
  readonly color = new THREE.Color();
  readonly cd: number;
  readonly angulo: number;
  readonly penumbra: number;
  private base = new THREE.Vector3();
  private dir0 = new THREE.Vector3();
  private amarre: THREE.Vector3 | null = null;
  private brazo = new THREE.Vector3();
  private nodo: THREE.Object3D | null = null;
  private ang = new THREE.Vector2();
  private vel = new THREE.Vector2();
  private q = new THREE.Quaternion();
  private e = new THREE.Euler();
  private t = Math.random() * 50;
  /** Lo que le falta de fallar despues de un golpe. */
  private falla = 0;
  private bajon = 9 + Math.random() * 20;
  /** Cuanto alumbra ahora mismo, 0 a 1. */
  brillo = 1;
  /** Hierros que brillan con el: el vidrio del bombillo. */
  private vidrio: { m: THREE.MeshStandardMaterial; k: number }[] = [];

  constructor(j: FarolJson) {
    this.base.set(j.p[0], j.p[1], j.p[2]);
    this.p.copy(this.base);
    if (j.hacia) this.dir0.set(j.hacia[0], j.hacia[1], j.hacia[2]).sub(this.base).normalize();
    else this.dir0.set(0, -1, 0);
    this.dir.copy(this.dir0);
    this.color.setRGB(j.color[0], j.color[1], j.color[2]);
    this.cd = j.intensidad;
    this.angulo = ((j.angulo ?? 66) * Math.PI) / 180;
    this.penumbra = j.penumbra ?? 0.35;
    if (j.cuelga) {
      this.amarre = new THREE.Vector3(j.cuelga[0], j.cuelga[1], j.cuelga[2]);
      this.brazo.copy(this.base).sub(this.amarre);
    }
  }

  /** La pieza del escenario que se mece con la luz. */
  amarra(o: THREE.Object3D | null | undefined): void {
    this.nodo = o ?? null;
    o?.traverse((x) => {
      const m = (x as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined;
      if (!m?.isMaterial || !m.emissive || m.emissive.getHex() === 0) return;
      this.vidrio.push({ m, k: m.emissiveIntensity });
      // El vidrio no se hace sombra a si mismo.
      x.castShadow = false;
    });
  }

  /** Le pegaron: se mece y parpadea. */
  golpe(v: { x: number; z: number }): void {
    const k = this.amarre ? 1.1 : 0;
    this.vel.x += Math.max(-9, Math.min(9, v.z)) * k * 0.32;
    this.vel.y -= Math.max(-9, Math.min(9, v.x)) * k * 0.32;
    this.falla = 1.1;
  }

  update(dt: number): void {
    this.t += dt;
    const t = this.t;
    if (this.amarre) {
      const w2 = 9.81 / Math.max(0.3, this.brazo.length());
      const raf = 0.5 + 0.5 * Math.sin(t * 0.23) * Math.sin(t * 0.071 + 1);
      const n = Math.max(1, Math.ceil(dt / 0.02));
      for (let i = 0; i < n; i++) {
        const h = dt / n;
        this.vel.x += (-w2 * Math.sin(this.ang.x) - 0.42 * this.vel.x + Math.sin(t * 1.27) * 0.16 * raf) * h;
        this.vel.y += (-w2 * Math.sin(this.ang.y) - 0.42 * this.vel.y + Math.sin(t * 0.93 + 2) * 0.2 * raf) * h;
        this.ang.x += this.vel.x * h;
        this.ang.y += this.vel.y * h;
      }
      this.q.setFromEuler(this.e.set(this.ang.x, 0, this.ang.y));
      this.p.copy(this.brazo).applyQuaternion(this.q).add(this.amarre);
      this.dir.copy(this.dir0).applyQuaternion(this.q);
      if (this.nodo) {
        this.nodo.quaternion.copy(this.q);
        this.nodo.updateMatrix();
        this.nodo.matrixWorldNeedsUpdate = true;
      }
    }
    // La corriente de la casa: un pelo de temblor siempre, y cada tanto un bajon.
    let b = 1 - 0.018 * (0.5 + 0.5 * Math.sin(t * 37)) * (0.5 + 0.5 * Math.sin(t * 5.3));
    this.bajon -= dt;
    if (this.bajon < 0) {
      b *= this.bajon > -0.07 || (this.bajon < -0.13 && this.bajon > -0.18) ? 0.62 : 0.97;
      if (this.bajon < -0.3) this.bajon = 14 + Math.random() * 30;
    }
    if (this.falla > 0) {
      this.falla -= dt;
      b *= Math.sin(t * 61) * Math.sin(t * 23.7) > 0.12 ? 1 : 0.25 + 0.5 * (1 - this.falla);
    }
    this.brillo = b;
    for (const v of this.vidrio) v.m.emissiveIntensity = v.k * b;
  }

  /** Pasa posicion y brillo a la luz y al aire. */
  aplica(luz: THREE.SpotLight, air: Air): void {
    luz.position.copy(this.p);
    luz.target.position.copy(this.p).add(this.dir);
    luz.intensity = this.cd * this.brillo;
    luz.updateMatrixWorld(true);
    luz.target.updateMatrixWorld(true);
    air.mueveFarol(this.p, this.dir, this.color, this.cd * this.brillo);
  }
}

/** Crea el foco de la noche con su mapa de sombra. */
export function luzDeFarol(f: Farol, lado: number): THREE.SpotLight {
  const l = new THREE.SpotLight(f.color.clone(), f.cd, 0, f.angulo, f.penumbra, 2);
  l.name = 'farol';
  l.castShadow = true;
  const s = l.shadow;
  s.mapSize.set(lado, lado);
  s.camera.near = 0.25;
  s.camera.far = 46;
  // Mira hacia abajo: sin un arriba fijo, al mecerse el mapa entero daria vueltas.
  s.camera.up.set(0, 0, -1);
  s.bias = -0.0009;
  s.normalBias = 0.022;
  s.radius = 2.6;
  return l;
}

export type { AirOpts };
