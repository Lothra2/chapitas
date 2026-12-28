// La vida del barrio: guacamayas que cruzan en pareja, zamuros dando vueltas
// arriba, papagayos volando desde las azoteas, chapas viejas en la acera, monte
// en las juntas y ropa que se mueve con la brisa. Todo es geometria hecha por
// codigo y el movimiento se resuelve en el vertice.

import * as THREE from 'three/webgpu';
import {
  attribute,
  uniform,
  float,
  vec3,
  vec4,
  sin,
  cos,
  exp,
  abs,
  sign,
  min,
  max,
  mix,
  dot,
  normalize,
  smoothstep,
  positionGeometry,
  positionLocal,
  normalGeometry,
  transformNormalToView,
  varying,
} from 'three/tsl';
import { Rng } from '../sim/rng';
import { luzDeHojas, sinBrillo, type HojasJson } from './hojas';
import { FIELD, CHAPA_R, CHAPA_H, sueloEn } from '../sim/field';
import type { StageInfo } from './stage';
import { ProbeLight, dynamicMaterial } from './lighting';
import { Balancin } from './balancin';
import { Pozo } from './chorro';
import type { TierSpec } from './renderer';

type Node = any;

/** Junta vertices, caras y colores a mano. */
class Malla {
  p: number[] = [];
  c: number[] = [];
  extra: number[] = [];
  i: number[] = [];

  v(x: number, y: number, z: number, col: number[], extra = 0): number {
    this.p.push(x, y, z);
    this.c.push(col[0], col[1], col[2]);
    this.extra.push(extra);
    return this.p.length / 3 - 1;
  }
  tri(a: number, b: number, c: number): void {
    this.i.push(a, b, c);
  }
  quad(a: number, b: number, c: number, d: number): void {
    this.i.push(a, b, c, a, c, d);
  }
  geo(g: THREE.BufferGeometry = new THREE.BufferGeometry()): THREE.BufferGeometry {
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3));
    g.setAttribute('tinte', new THREE.Float32BufferAttribute(this.c, 3));
    g.setAttribute('extra', new THREE.Float32BufferAttribute(this.extra, 1));
    g.setIndex(this.i);
    g.computeVertexNormals();
    return g;
  }
}

const lin = (hex: number): number[] => {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
};

// ----------------------------------------------------------------- las aves

/**
 * Un ave mirando a +Z. Las alas van abiertas sobre X y `extra` guarda cuanto se
 * alejan del hombro. Arriba y abajo llevan colores distintos: la guacamaya es
 * azul por encima y amarilla por debajo.
 */
function aveGeometry(n: number, o: { azul: number[]; amarillo: number[]; cola: number; ancho: number; cuerda: number; pico: number[] }): THREE.InstancedBufferGeometry {
  const m = new Malla();
  // Cuerpo: anillos a lo largo de Z.
  const est: [number, number, number][] = [
    [-0.16, 0.018, 0.0],
    [-0.06, 0.05, 0.0],
    [0.06, 0.068, -0.004],
    [0.17, 0.058, 0.004],
    [0.24, 0.05, 0.018],
    [0.3, 0.05, 0.026],
    [0.345, 0.028, 0.018],
  ];
  const K = 7;
  let prev: number[] = [];
  for (const [z, r, y] of est) {
    const ring: number[] = [];
    for (let k = 0; k < K; k++) {
      const a = (k / K) * Math.PI * 2 + Math.PI / 2;
      const up = Math.sin(a);
      const t = Math.min(1, Math.max(0, up * 2 + 0.45));
      ring.push(m.v(Math.cos(a) * r, y + up * r * 0.95, z, o.azul.map((v, i) => v * t + o.amarillo[i] * (1 - t))));
    }
    if (prev.length) for (let k = 0; k < K; k++) m.quad(prev[k], ring[k], ring[(k + 1) % K], prev[(k + 1) % K]);
    prev = ring;
  }
  // Pico ganchudo.
  const pt = m.v(0, -0.022, 0.392, o.pico);
  for (let k = 0; k < K; k++) m.tri(prev[k], pt, prev[(k + 1) % K]);
  // Cola larga: arriba y abajo.
  for (const s of [1, -1]) {
    const col = s > 0 ? o.azul : o.amarillo;
    const y = s * 0.004;
    const a = m.v(-0.028, y, -0.12, col);
    const b = m.v(0.028, y, -0.12, col);
    const c = m.v(0.034, y - 0.01, -0.12 - o.cola * 0.55, col);
    const d = m.v(-0.034, y - 0.01, -0.12 - o.cola * 0.55, col);
    const e = m.v(0, y - 0.02, -0.12 - o.cola, col);
    if (s > 0) {
      m.quad(a, b, c, d);
      m.tri(d, c, e);
    } else {
      m.quad(d, c, b, a);
      m.tri(e, c, d);
    }
  }
  // Alas: seis tramos, con la mano mas angosta y echada hacia atras.
  const N = 6;
  for (const lado of [1, -1])
    for (const s of [1, -1]) {
      const col = s > 0 ? o.azul : o.amarillo;
      let pa = -1;
      let pb = -1;
      for (let k = 0; k <= N; k++) {
        const t = k / N;
        const x = 0.045 + t * o.ancho;
        const flecha = 0.05 * Math.sin(t * Math.PI) - 0.16 * t * t;
        const ch = o.cuerda * (1 - 0.18 * t - 0.62 * t ** 5);
        const oscuro = t > 0.7 && s < 0 ? 0.55 : 1;
        const cc = col.map((v) => v * oscuro);
        const a = m.v(lado * x, s * 0.004, 0.17 + flecha, cc, x - 0.045);
        const b = m.v(lado * x, s * 0.004 - 0.006, 0.17 + flecha - ch, cc.map((v) => v * 0.8), x - 0.045);
        if (k) {
          if (lado * s > 0) m.quad(pa, a, b, pb);
          else m.quad(pb, b, a, pa);
        }
        pa = a;
        pb = b;
      }
    }
  const g = new THREE.InstancedBufferGeometry();
  m.geo(g);
  for (const k of ['f0', 'f1', 'f2', 'f3']) g.setAttribute(k, new THREE.InstancedBufferAttribute(new Float32Array(n * 4), 4).setUsage(THREE.DynamicDrawUsage));
  g.instanceCount = n;
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
  return g;
}

class Bandada {
  readonly mesh: THREE.Mesh;
  private f: THREE.InstancedBufferAttribute[];
  private m = new THREE.Matrix4();
  private q = new THREE.Quaternion();
  private e = new THREE.Euler(0, 0, 0, 'YXZ');
  private s = new THREE.Vector3();

  constructor(readonly n: number, geo: THREE.InstancedBufferGeometry, private largo: number, sun: { dir: THREE.Vector3; color: THREE.Color }) {
    this.f = ['f0', 'f1', 'f2', 'f3'].map((k) => geo.getAttribute(k) as THREE.InstancedBufferAttribute);
    const [f0, f1, f2, f3] = ['f0', 'f1', 'f2', 'f3'].map((k) => attribute(k, 'vec4') as Node);
    // f3: angulo del ala ahora, atraso de la punta, tinte, vuelta del cuerpo por el aleteo.
    const lado: Node = sign(positionGeometry.x);
    const r: Node = (attribute('extra', 'float') as Node).max(0);
    const L1 = largo * 0.42;
    const den: Node = min(r, L1);
    const fue: Node = max(r.sub(L1), 0);
    const a1: Node = f3.x;
    const a2: Node = f3.x.add(f3.y);
    const base: Node = abs(positionGeometry.x).sub(r);
    const p: Node = vec3(
      lado.mul(base.add(den.mul(cos(a1))).add(fue.mul(cos(a2)))),
      positionGeometry.y.add(den.mul(sin(a1))).add(fue.mul(sin(a2))).add(f3.w),
      positionGeometry.z,
    );
    const ang: Node = mix(a1, a2, smoothstep(0, 0.05, fue)).mul(smoothstep(0, 0.02, r));
    const n0: Node = normalGeometry;
    const nr: Node = vec3(n0.x.mul(cos(ang)).sub(n0.y.mul(sin(ang)).mul(lado)), n0.y.mul(cos(ang)).add(n0.x.mul(sin(ang)).mul(lado)), n0.z);
    const v4: Node = vec4(p, 1);
    const w: Node = vec3(dot(f0, v4), dot(f1, v4), dot(f2, v4));
    const v3n: Node = vec4(nr, 0);
    const wn: Node = normalize(vec3(dot(f0, v3n), dot(f1, v3n), dot(f2, v3n)) as Node);
    const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.72, metalness: 0, side: THREE.DoubleSide });
    const m: any = mat;
    m.positionNode = w;
    m.normalNode = transformNormalToView(varying(wn) as Node);
    const col: Node = varying((attribute('tinte', 'vec3') as Node).mul(f3.z));
    m.colorNode = col;
    // A contraluz las plumas dejan pasar la luz.
    const paso: Node = dot(varying(wn) as Node, uniform(sun.dir) as Node).negate().max(0);
    m.emissiveNode = col.mul(uniform(sun.color) as Node).mul(paso).mul(0.9);
    this.mesh = new THREE.Mesh(geo, mat);
    this.mesh.frustumCulled = false;
    this.mesh.name = 'aves';
  }

  pon(i: number, x: number, y: number, z: number, rumbo: number, cabeceo: number, ladeo: number, esc: number, ala: number, atraso: number, tinte: number): void {
    this.e.set(cabeceo, rumbo, ladeo);
    this.q.setFromEuler(this.e);
    this.m.compose(new THREE.Vector3(x, y, z), this.q, this.s.setScalar(esc));
    const M = this.m.elements;
    for (let r = 0; r < 3; r++) this.f[r].setXYZW(i, M[r], M[4 + r], M[8 + r], M[12 + r]);
    this.f[3].setXYZW(i, ala, atraso, tinte, -Math.sin(ala) * this.largo * 0.16);
  }

  listo(): void {
    for (const a of this.f) a.needsUpdate = true;
  }
}

/** Por donde pasan las guacamayas: algunas las ve el bateador, otras el pitcher. */
const RUTAS: [number, number, number, number, number, number][] = [
  [-34, 17.5, -58, 36, 21, -72],
  [30, 16, -50, -32, 19, -64],
  [38, 19, 52, -44, 24, 78],
  [-40, 17, 46, 40, 22, 70],
  [4, 13, 40, -3, 17, -90],
  [-26, 13.5, -34, 30, 17.5, -48],
];

class Guacamayas {
  readonly band: Bandada;
  private t = 9;
  private dur = 0;
  private ruta = RUTAS[0];
  private rng = new Rng(77);
  private pares: { dx: number; dy: number; dz: number; w: number; f: number; e: number }[] = [];

  constructor(n: number, stage: StageInfo, private canto: () => void) {
    const geo = aveGeometry(n, { azul: lin(0x1673c8), amarillo: lin(0xf2b010), cola: 0.5, ancho: 0.5, cuerda: 0.19, pico: lin(0x15120f) });
    this.band = new Bandada(n, geo, 0.5, { dir: stage.sunDir, color: stage.sunColor });
    this.nueva();
    // La primera pasada no se hace esperar.
    this.t = -4;
  }

  private nueva(): void {
    const r = this.rng;
    this.ruta = RUTAS[r.int(RUTAS.length)];
    const L = Math.hypot(this.ruta[3] - this.ruta[0], this.ruta[4] - this.ruta[1], this.ruta[5] - this.ruta[2]);
    this.dur = L / r.range(9.5, 11.5);
    this.t = -r.range(16, 34);
    this.pares = [];
    for (let i = 0; i < this.band.n; i++) {
      // Andan de a dos, casi pegadas.
      const par = i >> 1;
      const c = i & 1;
      this.pares.push({ dx: par * r.range(-2.4, 2.4) + c * 0.75, dy: par * r.range(-1.1, 1.1) + c * 0.3, dz: -par * r.range(1.5, 3.2) - c * 0.55, w: r.range(24, 27.5), f: r.range(0, 6.28), e: r.range(0.94, 1.08) });
    }
  }

  update(dt: number): void {
    const antes = this.t;
    this.t += dt;
    const on = this.t >= 0 && this.t < this.dur;
    this.band.mesh.visible = on;
    if (this.t >= this.dur) return this.nueva();
    if (!on) return;
    if (antes < 0) this.canto();
    const [x0, y0, z0, x1, y1, z1] = this.ruta;
    const k = this.t / this.dur;
    const rumbo = Math.atan2(x1 - x0, z1 - z0);
    const cs = Math.cos(rumbo);
    const sn = Math.sin(rumbo);
    const curva = Math.sin(k * Math.PI);
    for (let i = 0; i < this.band.n; i++) {
      const p = this.pares[i];
      const f = this.t * p.w + p.f;
      const flota = Math.sin(this.t * 0.9 + p.f) * 0.35;
      const lx = p.dx + curva * 3 + flota;
      const lz = p.dz;
      const ala = 0.18 + Math.sin(f) * 0.62;
      this.band.pon(
        i,
        x0 + (x1 - x0) * k + lx * cs + lz * sn,
        y0 + (y1 - y0) * k + p.dy + Math.sin(this.t * 1.3 + p.f) * 0.25,
        z0 + (z1 - z0) * k - lx * sn + lz * cs,
        rumbo + Math.cos(k * Math.PI) * 0.12,
        -0.04,
        Math.cos(this.t * 0.9 + p.f) * 0.16,
        p.e,
        ala,
        Math.sin(f - 1.1) * 0.42,
        1,
      );
    }
    this.band.listo();
  }
}

/** Zamuros: suben en la termica sin aletear, siempre dando vueltas. */
class Zamuros {
  readonly band: Bandada;
  private t = 40;
  private z: { cx: number; cy: number; cz: number; r: number; w: number; f: number; e: number }[] = [];

  constructor(n: number, stage: StageInfo) {
    const geo = aveGeometry(n, { azul: lin(0x16130f), amarillo: lin(0x221d18), cola: 0.13, ancho: 0.72, cuerda: 0.25, pico: lin(0x2a2420) });
    this.band = new Bandada(n, geo, 0.72, { dir: stage.sunDir, color: stage.sunColor });
    const r = new Rng(31);
    for (let i = 0; i < n; i++) {
      const lejos = i % 2 === 0;
      this.z.push({ cx: r.range(-18, 14), cy: r.range(34, 52), cz: lejos ? r.range(-150, -110) : r.range(95, 140), r: r.range(9, 19), w: r.range(0.16, 0.24) * (i % 3 ? 1 : -1), f: r.range(0, 6.28), e: r.range(1.15, 1.4) });
    }
  }

  update(dt: number): void {
    this.t += dt;
    for (let i = 0; i < this.z.length; i++) {
      const b = this.z[i];
      const a = b.f + this.t * b.w;
      const s = Math.sign(b.w);
      const x = b.cx + Math.cos(a) * b.r;
      const zz = b.cz + Math.sin(a) * b.r;
      const rumbo = Math.atan2(-Math.sin(a) * s, Math.cos(a) * s);
      const temblor = Math.sin(this.t * 2.3 + b.f * 7) * 0.05;
      this.band.pon(i, x, b.cy + Math.sin(this.t * 0.21 + b.f) * 1.5, zz, rumbo, 0.02, 0.3 * s + temblor, b.e, 0.2 + temblor * 0.5, 0.08, 1);
    }
    this.band.listo();
  }
}

// -------------------------------------------------------------- papagayos

/** Papagayo de papel y caña con su cola de trapos. Vuela amarrado a una azotea. */
function papagayo(t: Node, o: { p: THREE.Vector3; cols: number[]; esc: number; fase: number }, stage: StageInfo): THREE.Mesh {
  const m = new Malla();
  const A = o.cols.map(lin);
  // Hexagono mas alto que ancho, en gajos de tres colores.
  const R = 0.5;
  const pts: [number, number][] = [];
  for (let k = 0; k < 6; k++) {
    const a = Math.PI / 6 + (k * Math.PI) / 3;
    pts.push([Math.cos(a) * R * 0.86, Math.sin(a) * R * 1.12]);
  }
  for (let k = 0; k < 6; k++) {
    const c = A[k % A.length];
    const [ax, ay] = pts[k];
    const [bx, by] = pts[(k + 1) % 6];
    const i0 = m.v(0, 0, 0.05, c, -1);
    const i1 = m.v(ax, ay, 0, c, -1);
    const i2 = m.v(bx, by, 0, c, -1);
    m.tri(i0, i1, i2);
  }
  // Verguillas.
  const palo = lin(0x7a5a34);
  for (const k of [0, 1, 2]) {
    const [ax, ay] = pts[k];
    const l = Math.hypot(ax, ay);
    const nx = (-ay / l) * 0.012;
    const ny = (ax / l) * 0.012;
    m.quad(m.v(ax + nx, ay + ny, 0.058, palo, -1), m.v(ax - nx, ay - ny, 0.058, palo, -1), m.v(-ax - nx, -ay - ny, 0.058, palo, -1), m.v(-ax + nx, -ay + ny, 0.058, palo, -1));
  }
  // Cola: una tira con lazos; extra va de 0 a 1.
  const N = 26;
  const base = -R * 1.12;
  let pa = -1;
  let pb = -1;
  for (let k = 0; k <= N; k++) {
    const u = k / N;
    const lazo = k % 4 === 2 ? 0.075 : 0.014;
    const c = k % 4 === 2 || k % 4 === 1 ? A[(k >> 2) % A.length] : lin(0xe8e0d0);
    const a = m.v(-lazo, base, 0, c, u);
    const b = m.v(lazo, base, 0, c, u);
    if (k) m.quad(pa, pb, b, a);
    pa = a;
    pb = b;
  }
  const g = m.geo();
  g.boundingSphere = new THREE.Sphere(o.p.clone(), 8);
  const u: Node = attribute('extra', 'float');
  const f: Node = t.mul(1).add(o.fase);
  const cola: Node = u.max(0);
  // Todo el papagayo cabecea y la cola lo sigue con retraso.
  const giro: Node = sin(f.mul(0.83)).mul(0.22).add(sin(f.mul(1.9)).mul(0.08));
  const largo = 3.6;
  const px: Node = positionGeometry.x.add(sin(f.mul(2.3).sub(cola.mul(7.5))).mul(cola.mul(0.42)).add(cola.mul(cola).mul(0.7)));
  const py: Node = positionGeometry.y.sub(cola.mul(largo));
  const pz: Node = positionGeometry.z.add(cos(f.mul(1.7).sub(cola.mul(6))).mul(cola.mul(0.3)));
  const c: Node = cos(giro);
  const s: Node = sin(giro);
  const local: Node = vec3(px.mul(c).sub(py.mul(s)), py.mul(c).add(px.mul(s)), pz).mul(o.esc);
  const vaiven: Node = vec3(sin(f.mul(0.31)).mul(1.7), sin(f.mul(0.47).add(1)).mul(0.8), 0);
  const mat = new THREE.MeshStandardNodeMaterial({ roughness: 0.8, side: THREE.DoubleSide });
  const mm: any = mat;
  mm.positionNode = local.add(vaiven).add(vec3(o.p.x, o.p.y, o.p.z));
  mm.normalNode = transformNormalToView(vec3(0, 0.35, o.p.z > 0 ? -0.94 : 0.94) as Node);
  const tinte: Node = attribute('tinte', 'vec3');
  mm.colorNode = tinte;
  // Papel de seda: con el sol detras se enciende.
  mm.emissiveNode = tinte.mul(uniform(stage.sunColor) as Node).mul(o.p.z > 0 ? 0.55 : 0.12);
  const mesh = new THREE.Mesh(g, mat);
  mesh.name = 'papagayo';
  mesh.frustumCulled = false;
  return mesh;
}

// ------------------------------------------------------ chapas viejas y monte

const MARCAS = [0xd9a514, 0xb3261e, 0x1e4f9e, 0x23703f, 0xd8d2c6, 0x7a1f3d, 0x8d8a84, 0x9a5b2d];

function chapaVieja(): THREE.BufferGeometry {
  const m = new Malla();
  const K = 21;
  const w = [1, 1, 1];
  const metal = [0.3, 0.285, 0.26];
  const c = m.v(0, CHAPA_H, 0, [1.5, 1.5, 1.45]);
  const top: number[] = [];
  const bor: number[] = [];
  for (let k = 0; k < K; k++) {
    const a = (k / K) * Math.PI * 2;
    const x = Math.cos(a);
    const z = Math.sin(a);
    top.push(m.v(x * CHAPA_R * 0.84, CHAPA_H * 0.97, z * CHAPA_R * 0.84, w));
    const rr = CHAPA_R * (k % 2 ? 1.07 : 0.93);
    bor.push(m.v(x * rr, 0.0006, z * rr, metal, 1));
  }
  for (let k = 0; k < K; k++) {
    const n = (k + 1) % K;
    m.tri(c, top[n], top[k]);
    m.quad(top[k], top[n], bor[n], bor[k]);
  }
  return m.geo();
}

/** Repartidas como quedan de verdad: en montoncitos contra el brocal. */
function chapasEnElPiso(n: number, stage: StageInfo, probe: ProbeLight): THREE.InstancedMesh {
  const src = new THREE.MeshStandardNodeMaterial({ metalness: 0.55, roughness: 0.42, side: THREE.DoubleSide });
  const mat: any = dynamicMaterial(src, probe, stage.light);
  const geo = chapaVieja();
  const marca = new Float32Array(n * 3);
  geo.setAttribute('marca', new THREE.InstancedBufferAttribute(marca, 3));
  // La tapa lleva el color de la marca y el borde se queda en lata pelada.
  mat.colorNode = mix((attribute('marca', 'vec3') as Node).mul(attribute('tinte', 'vec3')), attribute('tinte', 'vec3') as Node, attribute('extra', 'float'));
  const im = new THREE.InstancedMesh(geo, mat, n);
  const r = new Rng(2003);
  const M = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  const col = new THREE.Color();
  const borde = stage.geom.terreno.media;
  const focos: number[][] = stage.menudo.chapas ?? [
    [-2.72, 1.6, 0.9],
    [2.7, 0.4, 0.8],
    [-2.7, -4.5, 1.6],
    [2.72, -7.8, 1.5],
    [2.7, -11, 1.2],
    [-2.74, -12.5, 1.6],
    [0.9, 2.1, 0.7],
  ];
  for (let i = 0; i < n; i++) {
    const f = focos[r.int(focos.length)];
    const suelta = r.chance(stage.menudo.chapas ? 0.12 : 0.3);
    const lado = r.chance(0.5) ? 1 : -1;
    const x = suelta ? lado * (borde - Math.abs(r.gauss()) * 0.5 - 0.05) : f[0] + r.gauss() * (Math.abs(f[0]) > 2 ? 0.16 : 0.4);
    const z = suelta ? r.range(4, -30) : f[1] + r.gauss() * f[2];
    const boca = r.chance(0.35);
    e.set((boca ? Math.PI : 0) + r.gauss() * 0.06, r.range(0, 6.28), r.gauss() * 0.06);
    q.setFromEuler(e);
    M.compose(new THREE.Vector3(Math.max(0.04 - borde, Math.min(borde - 0.04, x)), boca ? CHAPA_H : 0, z), q, new THREE.Vector3(1, 1, 1));
    im.setMatrixAt(i, M);
    // Curtidas por el sol y los carros.
    col.setHex(boca ? 0x9b958a : MARCAS[r.int(MARCAS.length)]).multiplyScalar(r.range(0.3, 0.75));
    marca.set([col.r, col.g, col.b], i * 3);
  }
  im.name = 'chapas_viejas';
  im.receiveShadow = true;
  im.frustumCulled = false;
  return im;
}

function mataDeMonte(): THREE.BufferGeometry {
  const m = new Malla();
  const r = new Rng(5);
  for (let k = 0; k < 9; k++) {
    const a = r.range(0, 6.28);
    const h = r.range(0.45, 1);
    const w = r.range(0.035, 0.06);
    const abre = r.range(0.12, 0.55);
    const px = Math.cos(a);
    const pz = Math.sin(a);
    const ox = r.range(-0.12, 0.12);
    const oz = r.range(-0.12, 0.12);
    const verde = [0.055 + r.next() * 0.05, 0.1 + r.next() * 0.06, 0.022];
    const seco = [0.24, 0.2, 0.08];
    let ia = -1;
    let ib = -1;
    for (let j = 0; j <= 3; j++) {
      const t = j / 3;
      const s = t * t * abre;
      const an = w * (1 - t * 0.92);
      const c = verde.map((v, i) => v * (0.45 + 0.75 * t) + seco[i] * t * t * 0.55);
      const x = ox + px * s;
      const z = oz + pz * s;
      const y = h * t * (1 - 0.18 * t * abre);
      const i0 = m.v(x - pz * an, y, z + px * an, c, t);
      const i1 = m.v(x + pz * an, y, z - px * an, c, t);
      if (j) m.quad(ia, ib, i1, i0);
      ia = i0;
      ib = i1;
    }
  }
  const g = m.geo();
  // Todas las hojas miran un poco arriba: se ilumina como una mata y no como papel.
  const N = g.getAttribute('normal') as THREE.BufferAttribute;
  for (let i = 0; i < N.count; i++) {
    const v = new THREE.Vector3(N.getX(i) * 0.4, Math.abs(N.getY(i)) * 0.4 + 0.75, N.getZ(i) * 0.4).normalize();
    N.setXYZ(i, v.x, v.y, v.z);
  }
  return g;
}

function monte(n: number, t: Node, stage: StageInfo, probe: ProbeLight): THREE.InstancedMesh {
  const src = new THREE.MeshStandardNodeMaterial({ roughness: 0.85, side: THREE.DoubleSide });
  const mat: any = dynamicMaterial(src, probe, stage.light);
  const h: Node = attribute('extra', 'float');
  const w: Node = positionLocal;
  const rafaga: Node = sin(t.mul(0.5).add(w.z.mul(0.21))).mul(0.5).add(0.6);
  const mov: Node = sin(t.mul(3.1).add(w.z.mul(5.3)).add(w.x.mul(3))).mul(0.018).add(0.012).mul(rafaga).mul(h.mul(h));
  mat.positionNode = w.add(vec3(mov, mov.mul(-0.2), mov.mul(0.8)));
  mat.colorNode = attribute('tinte', 'vec3');
  const paso: Node = float(0.16).mul(h);
  mat.emissiveNode = (attribute('tinte', 'vec3') as Node).mul(uniform(stage.sunColor) as Node).mul(paso);
  const im = new THREE.InstancedMesh(mataDeMonte(), mat, n);
  const r = new Rng(88);
  const M = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const Y = new THREE.Vector3(0, 1, 0);
  const col = new THREE.Color();
  const filas = stage.menudo.monte;
  const pesoTotal = filas?.reduce((a, f) => a + (f[4] ?? 1), 0) ?? 0;
  for (let i = 0; i < n; i++) {
    const lado = r.chance(0.5) ? 1 : -1;
    const brocal = r.chance(0.62);
    // Contra el brocal, abajo, o arriba en la junta con la fachada.
    let x = lado * (brocal ? FIELD.streetHalf - r.range(0.0, 0.05) : FIELD.facadeX - r.range(0.03, 0.09));
    const grupo = Math.floor(r.next() * 14) * 3.1;
    let z = 6 - grupo - r.next() * 1.4;
    let y = brocal ? 0 : 0.15;
    if (filas?.length) {
      let q = r.next() * pesoTotal;
      const f = filas.find((g) => (q -= g[4] ?? 1) <= 0) ?? filas[0];
      x = f[0] + r.gauss() * 0.035;
      y = f[1];
      // En manchones, no en fila india.
      const largo = f[3] - f[2];
      const m = Math.max(1, Math.round(Math.abs(largo) / 2.6));
      z = f[2] + (largo * (Math.floor(r.next() * m) + 0.5)) / m + r.gauss() * 0.4;
    }
    const s = r.range(0.05, 0.13) * (r.chance(0.15) ? 1.7 : 1);
    q.setFromAxisAngle(Y, r.range(0, 6.28));
    M.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(s, s * r.range(0.8, 1.35), s));
    im.setMatrixAt(i, M);
    im.setColorAt(i, col.setRGB(r.range(0.75, 1.2), r.range(0.8, 1.1), r.range(0.6, 1)));
  }
  im.name = 'monte';
  im.receiveShadow = true;
  im.frustumCulled = false;
  return im;
}

// ---------------------------------------------------- ropa y matas del escenario

/** Peso de 0 (amarrado) a 1 (suelto) por pieza: cada prenda cuelga de su borde de arriba. */
function pesos(g: THREE.BufferGeometry, colgado: boolean): void {
  const pos = g.getAttribute('position');
  const idx = g.getIndex();
  const n = pos.count;
  const padre = new Int32Array(n).map((_, i) => i);
  const raiz = (a: number): number => {
    while (padre[a] !== a) a = padre[a] = padre[padre[a]];
    return a;
  };
  const une = (a: number, b: number) => {
    const x = raiz(a);
    const y = raiz(b);
    if (x !== y) padre[x] = y;
  };
  // Los vertices repetidos en el mismo punto son la misma costura.
  const visto = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const k = `${pos.getX(i).toFixed(3)},${pos.getY(i).toFixed(3)},${pos.getZ(i).toFixed(3)}`;
    const o = visto.get(k);
    if (o === undefined) visto.set(k, i);
    else une(i, o);
  }
  const m = idx ? idx.count : n;
  const at = (i: number) => (idx ? idx.getX(i) : i);
  for (let i = 0; i < m; i += 3) {
    une(at(i), at(i + 1));
    une(at(i), at(i + 2));
  }
  const lo = new Map<number, number>();
  const hi = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const r = raiz(i);
    const y = pos.getY(i);
    lo.set(r, Math.min(lo.get(r) ?? 1e9, y));
    hi.set(r, Math.max(hi.get(r) ?? -1e9, y));
  }
  const w = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    const r = raiz(i);
    const a = lo.get(r)!;
    const b = hi.get(r)!;
    const k = (pos.getY(i) - a) / Math.max(0.05, b - a);
    w[i * 2] = colgado ? (1 - k) * Math.min(1, b - a) : k * Math.min(1, b - a);
    w[i * 2 + 1] = (r * 0.618) % 6.28;
  }
  g.setAttribute('brisa', new THREE.BufferAttribute(w, 2));
}

function brisa(root: THREE.Object3D, t: Node, hojas: HojasJson | null): number {
  let n = 0;
  const hechos = new Set<THREE.Material>();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const name = (mesh.name + ' ' + (mesh.parent?.name ?? '')).toLowerCase();
    const ropa = /ropa|tendedero/.test(name);
    const mata = /mata|follaje|planta/.test(name);
    if (hojas && /cesped|seto/.test((mesh.material as THREE.Material).name)) sinBrillo(mesh.material);
    if (!ropa && !mata) return;
    if (mata && !/follaje|hoja|planta/.test(String((mesh.material as THREE.Material).name).toLowerCase())) return;
    pesos(mesh.geometry, ropa);
    // Las copas de los arboles hacen sombra moteada en la calle; una mata en su pote no hace falta.
    mesh.castShadow = ropa || (/follaje/.test(name) && !/mata|planta/.test(name));
    const mat: any = (mesh.material as THREE.Material).clone();
    if (hechos.has(mat)) return;
    hechos.add(mat);
    mat.side = THREE.DoubleSide;
    if (mata && hojas) luzDeHojas(mat, hojas);
    const b: Node = attribute('brisa', 'vec2');
    const p: Node = positionLocal;
    const raf: Node = sin(t.mul(0.43).add(p.x.mul(0.12)).add(p.z.mul(0.17))).mul(0.5).add(0.65);
    const f: Node = t.mul(ropa ? 2.1 : 1.6).add(b.y);
    const k: Node = b.x.mul(ropa ? b.x.add(0.25) : b.x);
    // Una pancarta amarrada por las puntas apenas respira: detras tiene la baranda.
    const amp = /amarrad/.test(name) ? 0.045 : ropa ? 0.17 : 0.05;
    const s1: Node = sin(f.add(p.y.mul(ropa ? 2.4 : 4)).add(p.x.mul(3)));
    const s2: Node = cos(f.mul(1.37).add(p.z.mul(ropa ? 2.8 : 5)));
    mat.positionNode = p.add(vec3(s2.mul(0.45), s1.mul(s1).mul(ropa ? 0.25 : 0.1), s1.add(0.35)).mul(k).mul(raf).mul(amp));
    mesh.material = mat;
    n++;
  });
  return n;
}

/** Los zapatos guindados del cable: un pendulo que se mece con la brisa y salta si le pegan. */
class Zapatos {
  private ang = new THREE.Vector2();
  private vel = new THREE.Vector2();
  private t = 0;
  constructor(private o: THREE.Object3D) {}

  golpe(v: { x: number; z: number }): void {
    this.vel.x += v.z * 0.5;
    this.vel.y -= v.x * 0.5;
  }

  update(dt: number): void {
    this.t += dt;
    const t = this.t;
    const raf = 0.55 + 0.45 * Math.sin(t * 0.31) * Math.sin(t * 0.083 + 1);
    const wx = Math.sin(t * 1.7) * 0.9 + Math.sin(t * 0.63 + 2) * 0.7;
    const wy = Math.sin(t * 1.21 + 1) * 1.1;
    const n = Math.max(1, Math.ceil(dt / 0.02));
    for (let i = 0; i < n; i++) {
      const h = dt / n;
      this.vel.x += (-21 * Math.sin(this.ang.x) - 0.5 * this.vel.x + wx * raf) * h;
      this.vel.y += (-21 * Math.sin(this.ang.y) - 0.5 * this.vel.y + wy * raf) * h;
      this.ang.x += this.vel.x * h;
      this.ang.y += this.vel.y * h;
    }
    this.o.rotation.set(this.ang.x, Math.sin(t * 0.37) * 0.25 * raf, this.ang.y);
    this.o.updateMatrix();
    this.o.matrixWorldNeedsUpdate = true;
  }
}

/**
 * La malla del arco del fondo. La chapa la infla por donde entra, la onda corre
 * hasta los tubos y la malla se queda temblando. Lo de adelante va amarrado al
 * travesaño y a los postes: mientras mas atras, mas suelta.
 */
class Red {
  /** Por donde entro (x, y), cuanto esta inflada y cuanto tiembla. */
  private golpeN = uniform(new THREE.Vector4(0, 1, 0, 0));
  /** Por donde va la onda y su fase. */
  private onda = uniform(new THREE.Vector2(0, 0));
  private infla = 0;
  private vel = 0;
  private edad = 9;
  private espera = -1;

  constructor(mesh: THREE.Mesh, t: Node) {
    const g = mesh.geometry;
    if (!g.boundingBox) g.computeBoundingBox();
    const mat: any = (mesh.material as THREE.Material).clone();
    const G: Node = this.golpeN;
    const O: Node = this.onda;
    const p: Node = positionLocal;
    const suelta: Node = smoothstep(0, 0.8, float(g.boundingBox!.max.z).sub(p.z));
    const d: Node = p.xy.sub(G.xy).length();
    const bolsa: Node = exp(d.mul(d).mul(-2.6));
    const cerca: Node = d.sub(O.x);
    const anillo: Node = exp(cerca.mul(cerca).mul(-5)).mul(sin(d.mul(8).sub(O.y)));
    const aire: Node = sin(t.mul(1.3).add(p.x.mul(1.9)).add(p.y.mul(2.7))).mul(0.01);
    const k: Node = bolsa.mul(G.z).add(anillo.mul(G.w)).add(aire);
    mat.positionNode = p.add(vec3(0, k.mul(0.2), k.negate()).mul(suelta));
    mesh.material = mat;
  }

  golpe(p: { x: number; y: number } | undefined, espera = 0): void {
    if (p) {
      this.golpeN.value.x = p.x;
      this.golpeN.value.y = p.y;
    }
    this.espera = espera;
  }

  limpia(): void {
    this.infla = this.vel = 0;
    this.edad = 9;
    this.espera = -1;
    this.pon();
  }

  update(dt: number): void {
    if (this.espera >= 0 && (this.espera -= dt) < 0) {
      this.vel = 4.6;
      this.edad = 0;
    }
    if (this.edad > 8) return;
    this.edad += dt;
    const n = Math.max(1, Math.ceil(dt / 0.01));
    for (let i = 0; i < n; i++) {
      const h = dt / n;
      this.vel += (-64 * this.infla - 5.2 * this.vel) * h;
      this.infla += this.vel * h;
    }
    this.pon();
  }

  private pon(): void {
    this.golpeN.value.z = this.infla;
    this.golpeN.value.w = 0.085 * Math.exp(-this.edad * 1.7) * Math.min(1, this.edad * 9);
    this.onda.value.set(this.edad * 2.4, this.edad * 21);
  }
}

/**
 * Un pipote vacio. El trancazo lo para en el canto de atras, cae y repica de lado a lado, cada vez mas
 * corto, hasta que se asienta. Siempre se apoya en un borde: nunca se hunde en el piso.
 */
class Pipote {
  /** Donde esta parado. */
  readonly casa = new THREE.Vector3();
  private dir = new THREE.Vector3(1, 0, 0);
  private eje = new THREE.Vector3(0, 0, 1);
  private borde = new THREE.Vector3();
  private ang = 0;
  private vel = 0;

  constructor(private o: THREE.Object3D) {
    this.casa.copy(o.position);
  }

  /** Lo empujan hacia (dx, dz). */
  golpe(dx: number, dz: number, fuerza: number): void {
    const l = Math.hypot(dx, dz) || 1;
    this.dir.set(dx / l, 0, dz / l);
    this.eje.set(this.dir.z, 0, -this.dir.x);
    this.ang = 1e-5;
    this.vel = fuerza;
  }

  quieto(): void {
    if (!this.ang) return;
    this.ang = this.vel = 0;
    this.pon();
  }

  update(dt: number): void {
    if (!this.ang) return;
    const n = Math.max(1, Math.ceil(dt / 0.004));
    const h = dt / n;
    for (let i = 0; i < n && this.ang; i++) {
      const lado = Math.sign(this.ang);
      this.vel -= lado * 6.4 * h;
      const a = this.ang + this.vel * h;
      if (a * lado > 0) {
        this.ang = a;
        continue;
      }
      // Cayo parado y le quedo impulso para el otro canto.
      this.vel *= 0.66;
      this.ang = Math.abs(this.vel) < 0.045 ? 0 : -lado * 1e-5;
    }
    this.pon();
  }

  private pon(): void {
    const q = this.o.quaternion.setFromAxisAngle(this.eje, this.ang);
    this.borde.copy(this.dir).multiplyScalar(0.27 * Math.sign(this.ang));
    this.o.position.copy(this.casa).add(this.borde).sub(this.borde.applyQuaternion(q));
    this.o.updateMatrix();
    this.o.matrixWorldNeedsUpdate = true;
  }
}

// ------------------------------------------------------------------- todo junto

export class Detalle {
  readonly group = new THREE.Group();
  private t = uniform(0);
  private guaca: Guacamayas | null = null;
  private zamuros: Zamuros | null = null;
  private zapatos: Zapatos | null = null;
  private balancines: Map<string, Balancin>;
  /** El del premio: el que queda en la direccion de la calle. */
  private premiado: Balancin | null = null;
  private pozo: Pozo | null = null;
  private red: Red | null = null;
  private pipotes = new Map<string, Pipote>();
  private marcas: StageInfo['landmarks'];

  constructor(stage: StageInfo, tier: TierSpec, probe: ProbeLight, canto: () => void, cruje: (p: THREE.Vector3) => void) {
    const bajo = tier.id === 'bajo';
    const medio = tier.id === 'medio';
    const hay = stage.vida;
    this.group.name = 'vida';
    if (!bajo) {
      if (hay.guacamayas) {
        this.guaca = new Guacamayas(medio ? 4 : 6, stage, canto);
        this.group.add(this.guaca.band.mesh);
      }
      if (hay.zamuros) {
        this.zamuros = new Zamuros(medio ? 4 : 7, stage);
        this.group.add(this.zamuros.band.mesh);
      }
      this.group.add(monte(medio ? 90 : 190, this.t, stage, probe));
    }
    this.group.add(chapasEnElPiso(bajo ? 40 : medio ? 80 : 150, stage, probe));
    if (hay.papagayos) {
      this.group.add(papagayo(this.t, { p: new THREE.Vector3(-11, 23, -74), cols: [0xf2c21b, 0x1d4fa8, 0xc8281e], esc: 1.5, fase: 0 }, stage));
      this.group.add(papagayo(this.t, { p: new THREE.Vector3(9.5, 21, 62), cols: [0xe8432e, 0xf4e7c8, 0x2a8f5b], esc: 1.4, fase: 2.4 }, stage));
      if (!bajo) this.group.add(papagayo(this.t, { p: new THREE.Vector3(-15, 25, 80), cols: [0x7b3fb0, 0xf2c21b, 0x2fa7c4], esc: 1.4, fase: 4.1 }, stage));
    }
    if (!bajo) brisa(stage.group, this.t, stage.hojas);
    const z = stage.group.getObjectByName('zapatos_tela');
    if (z) this.zapatos = new Zapatos(z);
    this.marcas = stage.landmarks;
    // En el archivo el nodo es un grupo y la malla va adentro.
    const nodo = stage.group.getObjectByName('red_norte');
    const red = (nodo && [nodo, ...nodo.children].find((o) => (o as THREE.Mesh).isMesh)) as THREE.Mesh | undefined;
    if (red) this.red = new Red(red, this.t);
    for (const l of Object.keys(stage.landmarks)) {
      const o = /^pipote/.test(l) && stage.group.getObjectByName(l);
      if (o) this.pipotes.set(l, new Pipote(o));
    }
    this.balancines = Balancin.busca(stage.animados, stage.group);
    for (const o of this.balancines.values()) o.alCrujir = cruje;
    const b = stage.landmarks.balancin;
    if (b) {
      let cerca = 6;
      for (const o of this.balancines.values()) {
        const d = Math.hypot(o.pozo.x - b.x, o.pozo.z - b.z);
        if (d < cerca) {
          cerca = d;
          this.premiado = o;
        }
      }
    }
    if (this.premiado) {
      const p = this.premiado.pozo;
      this.pozo = new Pozo(p, sueloEn(stage.geom, p.x, p.z), stage, tier);
      this.group.add(this.pozo.group);
    }
  }

  /** La chapa, que va por `p` a `v`, le dio a algo con premio: que se note. Si era un pozo, devuelve por donde revienta. */
  golpea(name: string, p: { x: number; y: number; z: number }, v: { x: number; y: number; z: number }, espera?: number): THREE.Vector3 | null {
    if (name === 'zapatos_cable') this.zapatos?.golpe(v);
    if (name === 'arco') {
      // Entro por la boca: la malla la siente cuando le llega al fondo, y por donde le llega.
      const t = Math.max(0, Math.min(0.5, (this.marcas[name].z - 0.9 - p.z) / Math.min(-1, v.z)));
      this.red?.golpe({ x: p.x + v.x * t, y: Math.max(0.15, p.y + (v.y - 4.9 * t) * t) }, t);
    }
    if (name !== 'balancin' || !this.premiado) return null;
    this.premiado.golpe();
    this.pozo?.revienta(espera);
    return this.premiado.pozo;
  }

  /** La chapa choco en `p` contra el pipote `name`: se va para el otro lado, y los que tiene pegados lo sienten. */
  pipotazo(name: string, p: { x: number; z: number }, rapidez: number): void {
    const o = this.pipotes.get(name);
    if (!o) return;
    const dx = o.casa.x - p.x;
    const dz = o.casa.z - p.z;
    const f = Math.min(0.72, 0.14 + rapidez * 0.036);
    const cerca = [...this.pipotes.values()].filter((q) => q !== o && Math.hypot(q.casa.x - o.casa.x, q.casa.z - o.casa.z) <= 0.8);
    // El que no tiene a nadie encima se bambolea a gusto: es el que todo el mundo esta viendo.
    o.golpe(dx, dz, cerca.some((q) => q.casa.y - o.casa.y > 0.4) ? f : f * 1.6);
    for (const q of cerca) {
      const sube = q.casa.y - o.casa.y;
      // Los que tiene montados arriba se mecen mas que los del lado, y a los de abajo casi no les llega.
      if (sube < -1) continue;
      q.golpe(dx + (q.casa.x - o.casa.x) * 0.5, dz + (q.casa.z - o.casa.z) * 0.5, f * (sube > 1 ? 0.55 : sube > 0.4 ? 0.62 : sube < -0.4 ? 0.16 : 0.3));
    }
  }

  /** Corte de escena: el pozo se cierra. */
  limpia(): void {
    for (const p of this.pipotes.values()) p.quieto();
    this.pozo?.limpia();
    this.red?.limpia();
  }

  /** `sdt` es el tiempo de la jugada: lo que se golpea va en camara lenta con ella. */
  update(dt: number, sdt = dt): void {
    this.t.value += dt;
    this.guaca?.update(dt);
    this.zamuros?.update(dt);
    this.zapatos?.update(sdt);
    for (const b of this.balancines.values()) b.update(sdt);
    this.pozo?.update(sdt);
    this.red?.update(sdt);
    for (const p of this.pipotes.values()) p.update(sdt);
  }
}
