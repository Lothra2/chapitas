// Las cervezas que la gente dejo por ahi: en el techo del carro, sobre la cava,
// en el piso al lado de la silla, y las que quedan en las gaveras. Donde va cada
// una lo escoge tools/gente/cervezas.py sobre la malla del lugar.
//
// Son cuatro dibujos: la botella abierta, la lata, el vaso y la que tiene chapa,
// que solo lleva el cuello porque lo demas queda dentro de la gavera o del hielo.
// El vidrio se ve por la luz que le llega de atras.

import * as THREE from 'three/webgpu';
import {
  Fn,
  attribute,
  cameraPosition,
  cross,
  dot,
  float,
  normalGeometry,
  normalize,
  positionGeometry,
  select,
  transformNormalToView,
  varying,
  vec3,
} from 'three/tsl';
import type { ProbeGrid } from './lighting';
import { RITMO } from './noche';
import { cameraMotionOnly } from './motion';
import { bota } from './memoria';
import { Rng } from '../sim/rng';

type Node = any;

/** x, y, z, que es (0 botella abierta, 1 lata, 2 vaso, 3 botella con su chapa), giro, si esta echada, y de quienes es. */
export type CervezaJson = [number, number, number, number, number, number, string];

const VIDRIO = 0;
const PAPEL = 1;
const CHAPA = 2;
const PINTURA = 3;
const LATA = 4;
const VASO = 5;
const TRAGO = 6;

/** El vidrio y la etiqueta: marron casi siempre, verde de vez en cuando. */
const BOTELLAS: [number, number][] = [[0x5e2c0c, 0xf2b233], [0x5e2c0c, 0xf2b233], [0x54270a, 0xece6d6], [0x5e2c0c, 0xc23a26], [0x1f5a26, 0xd8432b]];
const LATAS: [number, number][] = [[0x1d4f91, 0xe9e6df], [0xf2b233, 0x7a1f16], [0xe9e6df, 0x1d4f91], [0xb3231d, 0xf0e2c0]];
const VASOS: [number, number][] = [[0xc02a20, 0xb86a14], [0xe8e4da, 0xc98420], [0x2456a0, 0xb86a14]];

type Punto = [number, number, number];
/** Contornos: alto, radio y de que es la franja que sube desde ahi. */
const PIE: Punto[] = [[0, 0.026, VIDRIO], [0.005, 0.0305, VIDRIO], [0.034, 0.0305, PAPEL]];
const CUELLO: Punto[] = [[0.098, 0.0305, VIDRIO], [0.13, 0.0302, VIDRIO], [0.158, 0.019, VIDRIO], [0.168, 0.0158, PAPEL], [0.19, 0.0138, VIDRIO], [0.213, 0.0128, VIDRIO]];
const PERFIL: Punto[][] = [
  [...PIE, ...CUELLO, [0.2165, 0.0135, VIDRIO], [0.217, 0.0095, VIDRIO], [0.2, 0.0085, VIDRIO]],
  [[0, 0.0245, LATA], [0.007, 0.0325, PINTURA], [0.036, 0.0325, PAPEL], [0.084, 0.0325, PINTURA], [0.111, 0.0325, LATA], [0.121, 0.0268, LATA], [0.1185, 0.024, LATA], [0.118, 0, LATA]],
  [[0, 0.024, VASO], [0.098, 0.036, VASO], [0.098, 0.0342, VASO], [0.066, 0.0312, TRAGO], [0.0655, 0, TRAGO]],
  [...CUELLO, [0.2135, 0.0155, CHAPA], [0.2215, 0.015, CHAPA], [0.2265, 0.0095, CHAPA], [0.2275, 0, CHAPA]],
];
const LADOS = 9;
const ANCHO = 28;

/** Un torneado. Cada franja lleva su normal: el canto se ve filoso. */
function torno(perfil: Punto[]): THREE.InstancedBufferGeometry {
  const P: number[] = [];
  const N: number[] = [];
  const Z: number[] = [];
  const I: number[] = [];
  for (let i = 0; i + 1 < perfil.length; i++) {
    const [h0, r0, z] = perfil[i];
    const [h1, r1] = perfil[i + 1];
    const l = Math.hypot(h1 - h0, r1 - r0) || 1;
    const nr = (h1 - h0) / l;
    const ny = (r0 - r1) / l;
    const b = P.length / 3;
    for (let k = 0; k <= LADOS; k++) {
      const a = (k / LADOS) * Math.PI * 2;
      const [c, s] = [Math.cos(a), Math.sin(a)];
      P.push(c * r0, h0, s * r0, c * r1, h1, s * r1);
      N.push(c * nr, ny, s * nr, c * nr, ny, s * nr);
      // Al pie le da menos luz: es la sombra de donde esta apoyada.
      Z.push(z, 0.45 + 0.55 * Math.min(1, h0 / 0.05), z, 0.45 + 0.55 * Math.min(1, h1 / 0.05));
      if (k < LADOS) I.push(b + k * 2, b + k * 2 + 1, b + k * 2 + 2, b + k * 2 + 1, b + k * 2 + 3, b + k * 2 + 2);
    }
  }
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  g.setAttribute('parte', new THREE.Float32BufferAttribute(Z, 2));
  g.setIndex(I);
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
  return g;
}

export class Cervezas {
  readonly group = new THREE.Group();
  private todas: { de: string; v: Float32Array }[][] = PERFIL.map(() => []);
  private mallas: { malla: THREE.Mesh; geo: THREE.InstancedBufferGeometry; datos: THREE.InstancedInterleavedBuffer }[];

  constructor(lista: CervezaJson[], probes: ProbeGrid) {
    this.group.name = 'cervezas';
    const r = new Rng(1998);
    const c = new THREE.Color();
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    const sh = new Float32Array(27);
    for (const [x, y, z, que, giro, echada, de] of lista) {
      const v = new Float32Array(ANCHO);
      // La echada queda de lado.
      e.set(echada ? Math.PI / 2 : 0, giro, 0, 'YXZ');
      q.setFromEuler(e);
      v.set([x, y + (echada ? (que === 1 ? 0.0325 : 0.0305) : 0), z, 0], 0);
      v.set([q.x, q.y, q.z, q.w], 4);
      const colores = [BOTELLAS, LATAS, VASOS, BOTELLAS][que];
      const [a, b] = colores[r.int(colores.length)];
      c.setHex(a);
      v.set([c.r, c.g, c.b, 0], 8);
      c.setHex(b);
      v.set([c.r, c.g, c.b, 0], 12);
      probes.sample(x, y + 0.12, z, sh);
      const k = 1.023328;
      for (let i = 0; i < 3; i++) v.set([sh[9 + i] * k, sh[3 + i] * k, sh[6 + i] * k, sh[i] * 0.886227], 16 + i * 4);
      this.todas[que].push({ de, v });
    }
    const mat = this.material();
    this.mallas = PERFIL.map((perfil, que) => {
      const geo = torno(perfil);
      const datos = new THREE.InstancedInterleavedBuffer(new Float32Array(ANCHO * Math.max(1, this.todas[que].length)), ANCHO, 1);
      ['cP', 'cQ', 'cA', 'cB', 'cR', 'cG', 'cZ'].forEach((n, i) => geo.setAttribute(n, new THREE.InterleavedBufferAttribute(datos, 4, i * 4)));
      const malla = new THREE.Mesh(geo, mat);
      malla.name = 'cervezas_' + que;
      malla.frustumCulled = false;
      malla.receiveShadow = true;
      this.group.add(malla);
      return { malla, geo, datos };
    });
    this.pon(null);
  }

  /** Las de los que vinieron, y las que son del lugar. Sin lista, todas. */
  pon(vinieron: ReadonlySet<string> | null): void {
    this.mallas.forEach(({ malla, geo, datos }, que) => {
      let n = 0;
      for (const b of this.todas[que]) if (!b.de || !vinieron || vinieron.has(b.de)) (datos.array as Float32Array).set(b.v, n++ * ANCHO);
      datos.needsUpdate = true;
      geo.instanceCount = n;
      malla.visible = n > 0;
    });
  }

  private material(): THREE.Material {
    const vC: Node = varying(vec3(0), 'cvC');
    const vE: Node = varying(vec3(0), 'cvE');
    const vN: Node = varying(vec3(0), 'cvN');
    const vS: Node = varying(float(0), 'cvS');
    const vR: Node = varying(vec3(0), 'cvR');
    const m: any = new THREE.MeshPhongNodeMaterial();
    m.name = 'cervezas';
    m.positionNode = Fn(() => {
      const parte: Node = (attribute('parte', 'vec2') as Node).toVar();
      const P: Node = (attribute('cP', 'vec4') as Node).toVar();
      const Q: Node = (attribute('cQ', 'vec4') as Node).toVar();
      const A: Node = (attribute('cA', 'vec4') as Node).toVar();
      const B: Node = attribute('cB', 'vec4');
      const luz = [attribute('cR', 'vec4') as Node, attribute('cG', 'vec4') as Node, attribute('cZ', 'vec4') as Node];
      const rota = (v: Node): Node => v.add(cross(Q.xyz as any, (cross(Q.xyz as any, v as any) as Node).add(v.mul(Q.w)) as any).mul(2));
      const pos: Node = rota(positionGeometry).add(P.xyz).toVar();
      const nor: Node = rota(normalGeometry).toVar();
      const ver: Node = normalize((cameraPosition as Node).sub(pos) as any).toVar() as any;
      const E = (n: Node): Node => vec3(...(luz.map((c) => (dot(c.xyz as any, n as any) as Node).add(c.w)) as [Node, Node, Node])).max(0);
      const z: Node = parte.x;
      const es = (k: number): Node => z.sub(k).abs().lessThan(0.5);
      const vidrio: Node = es(VIDRIO);
      const metal: Node = es(LATA).or(es(CHAPA));
      const canto: Node = float(1).sub((dot(nor as any, ver as any) as Node).abs().clamp(0, 1)).pow(2.2).toVar();
      // El papel, la chapa y el trago llevan el segundo color, y la lata pelada el suyo.
      const color: Node = select(es(PAPEL).or(es(TRAGO)).or(es(CHAPA)), B.xyz, select(es(LATA), vec3(0.62), A.xyz)).toVar();
      vC.assign(color);
      // En el borde se refleja la calle, sin tenirse del color de la botella.
      const espejo: Node = nor.mul((dot(nor as any, ver as any) as Node).mul(2)).sub(ver);
      vR.assign(E(espejo).mul(canto.mul(select(vidrio, float(0.3), select(metal, float(0.26), float(0.05)))).add(select(metal, float(0.05), float(0.012)))));
      // Lo que se ve por el vidrio es la luz que viene de atras.
      const deAtras: Node = E(ver.negate()).mul(float(1).sub(canto).mul(1.1).add(0.1));
      vE.assign(select(vidrio, E(nor).mul(0.4).add(deAtras), E(nor).add(E(ver).mul(0.25))).mul(parte.y).mul((RITMO as Node).x.mul(0.25).add(0.9)));
      vS.assign(select(vidrio, float(0.7), select(metal, float(0.6), float(0.08))));
      vN.assign(nor);
      return pos;
    })();
    m.colorNode = vC;
    m.lightMapNode = vE;
    m.emissiveNode = vR;
    m.normalNode = transformNormalToView(vN);
    m.specularNode = vec3(vS);
    m.shininessNode = float(46);
    m.side = THREE.DoubleSide;
    cameraMotionOnly(m);
    return m;
  }

  dispose(): void {
    bota(this.group);
  }
}
