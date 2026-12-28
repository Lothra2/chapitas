// La sombra de contacto: la luz del cielo no se mete debajo de un zapato. El sol ya pone la
// suya, pero en la acera y bajo los aleros la gente parecia flotar sobre el piso. Va todo en
// una sola pasada de dibujo, sin importar cuantos sean.

import * as THREE from 'three/webgpu';
import { attribute, uv, vec4 } from 'three/tsl';
import { CALLE, altoPiso, type Terreno } from '../sim/field';
import { cameraMotionOnly } from './motion';

type Node = any;

export class Contacto {
  readonly mesh: THREE.Mesh;
  /** El piso de este lugar. */
  terreno: Terreno = CALLE;
  private pos: Float32Array;
  private alfa: Float32Array;
  private geo = new THREE.BufferGeometry();
  private n = 0;

  /** `max` son las manchas que caben: tres por persona. */
  constructor(private max = 40) {
    this.pos = new Float32Array(max * 12);
    this.alfa = new Float32Array(max * 4);
    const uvs = new Float32Array(max * 8);
    const idx = new Uint16Array(max * 6);
    for (let i = 0; i < max; i++) {
      uvs.set([0, 0, 1, 0, 1, 1, 0, 1], i * 8);
      const k = i * 4;
      idx.set([k, k + 2, k + 1, k, k + 3, k + 2], i * 6);
    }
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('alfa', new THREE.BufferAttribute(this.alfa, 1).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.geo.setIndex(new THREE.BufferAttribute(idx, 1));
    const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const d: Node = uv().sub(0.5).length().mul(2).oneMinus().clamp(0, 1);
    // Oscura pegada a la suela y se pierde suave: 3d² - 2d³ al cuadrado hacia el borde.
    const s: Node = d.mul(d).mul(d.mul(-2).add(3));
    (mat as any).colorNode = vec4(0.012, 0.01, 0.012, s.mul(attribute('alfa', 'float')));
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = -4;
    cameraMotionOnly(mat);
    this.mesh = new THREE.Mesh(this.geo, mat);
    this.mesh.name = 'contacto';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
  }

  /** Una mancha ovalada en el piso. (ux, uz) es hacia donde va lo largo, y las medidas son desde el centro. */
  private mancha(x: number, z: number, ux: number, uz: number, largo: number, ancho: number, a: number, piso?: number): void {
    if (this.n >= this.max || a < 0.01) return;
    // Que no quede colgando por fuera del borde de la acera.
    const borde = this.terreno.brocal === null || piso !== undefined ? Infinity : Math.abs(x) - this.terreno.brocal;
    if (Math.abs(borde) < largo) {
      const k = Math.max(0.35, Math.abs(borde) / largo);
      largo *= k;
      ancho *= k;
    }
    const y = (piso ?? altoPiso(x, this.terreno)) + 0.006;
    const o = this.n * 12;
    const lx = ux * largo;
    const lz = uz * largo;
    const ax = -uz * ancho;
    const az = ux * ancho;
    const P = this.pos;
    P[o] = x - lx - ax; P[o + 1] = y; P[o + 2] = z - lz - az;
    P[o + 3] = x + lx - ax; P[o + 4] = y; P[o + 5] = z + lz - az;
    P[o + 6] = x + lx + ax; P[o + 7] = y; P[o + 8] = z + lz + az;
    P[o + 9] = x - lx + ax; P[o + 10] = y; P[o + 11] = z - lz + az;
    this.alfa.fill(a, this.n * 4, this.n * 4 + 4);
    this.n++;
  }

  empieza(): void {
    this.n = 0;
  }

  /** Un zapato: del tobillo a la punta. Al levantarlo se le va la sombra. `alto` es el piso, si no es el de la calle. */
  zapato(tobillo: THREE.Vector3, punta: THREE.Vector3, alto?: number): void {
    const piso = alto ?? altoPiso(tobillo.x, this.terreno);
    const h = Math.max(0, Math.min(tobillo.y - 0.1, punta.y - 0.035) - piso);
    let ux = punta.x - tobillo.x;
    let uz = punta.z - tobillo.z;
    const l = Math.hypot(ux, uz) || 1;
    ux /= l;
    uz /= l;
    const k = Math.exp(-(h * h) / 0.0049);
    this.mancha((tobillo.x + punta.x) / 2 + ux * 0.015, (tobillo.z + punta.z) / 2 + uz * 0.015, ux, uz, 0.25 + h, 0.145 + h, 0.78 * k, alto);
  }

  /** Lo que tapa el cuerpo entero, mas ancho y mas claro. */
  cuerpo(cadera: THREE.Vector3, alto?: number): void {
    const h = cadera.y - (alto ?? altoPiso(cadera.x, this.terreno));
    this.mancha(cadera.x, cadera.z, 1, 0, 0.62, 0.62, 0.34 * Math.min(1, Math.max(0, 1.75 - h)), alto);
  }

  termina(): void {
    this.geo.setDrawRange(0, this.n * 6);
    this.mesh.visible = this.n > 0;
    this.geo.getAttribute('position').needsUpdate = true;
    this.geo.getAttribute('alfa').needsUpdate = true;
  }
}
