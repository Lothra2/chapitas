// El pozo reventado. La columna de crudo esta hecha de parcelas que salen una
// detras de otra: cada vertice es la que salio hace `t` segundos con la presion
// que habia en ese instante, y de ahi en adelante es caida con roce. Por eso las
// pulsadas suben por la columna, arriba se abre en hongo y lo que baja se rompe
// en hebras y gotas, sin animar nada a mano.

import * as THREE from 'three/webgpu';
import {
  Fn,
  attribute,
  uniform,
  varying,
  float,
  vec2,
  vec3,
  sin,
  cos,
  exp,
  sqrt,
  abs,
  sign,
  max,
  mix,
  dot,
  cross,
  length,
  normalize,
  select,
  smoothstep,
  dFdx,
  dFdy,
  texture,
  positionGeometry,
  positionView,
  positionViewDirection,
  transformNormalToView,
} from 'three/tsl';
import { ProbeLight, dynamicMaterial } from './lighting';
import { movimientoPropio } from './motion';
import { tiempoDeCaida } from './particles';
import type { StageInfo } from './stage';
import type { TierSpec } from './renderer';

type Node = any;

/** Metros que sube sobre la boca, segundos que sale y segundos que tarda en reventar despues del golpe. */
export const CHORRO = { alto: 8.6, dura: 4.2, espera: 0.26 };

/** Roce y gravedad del crudo en el aire: los mismos de las gotas sueltas. */
const K = 0.34;
const G = 9.8;
const VT = -G / K;
/** Lo que se lo lleva la brisa, en metros por segundo. */
const BRISA = 0.32;

/** Con que parte de la velocidad maxima sale el crudo a los `t` segundos de reventar. */
export function presion(t: number, dura: number): number {
  if (t > dura) return 0;
  const x = Math.max(0, t);
  const cola = Math.min(1, Math.max(0, (x / dura - 0.62) / 0.38));
  const late = 0.9 + 0.07 * Math.sin(x * 19) + 0.04 * Math.sin(x * 43 + 1);
  const q = late * (1 + 0.16 * Math.exp(-x * 5)) * (1 - cola) ** 1.35 * (1 - 0.25 * cola * (1 - Math.sin(x * 27)));
  return Math.sqrt(Math.max(0, q));
}

/** A cuanto tiene que salir para llegar a esa altura con el roce del aire. */
export function velocidadPara(alto: number): number {
  let a = 1;
  let b = 80;
  for (let i = 0; i < 40; i++) {
    const v = (a + b) / 2;
    // Arriba la velocidad es cero: ahi t = ln((v - VT) / -VT) / K.
    const t = Math.log((v - VT) / -VT) / K;
    const h = VT * t + ((v - VT) * (1 - Math.exp(-K * t))) / K;
    if (h < alto) a = v;
    else b = v;
  }
  return b;
}

/** R: manchones grandes. G: la red de hebras de un liquido que se rompe. B: gotas. Se repite por los cuatro lados. */
function telaDeCrudo(): THREE.DataTexture {
  const S = 256;
  let s = 20031;
  const rnd = (): number => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const d = new Uint8Array(S * S * 4);
  const malla = (n: number): Float32Array => Float32Array.from({ length: n * n * 3 }, rnd);
  const suave = (u: number): number => u * u * (3 - 2 * u);
  const valor = (g: Float32Array, n: number, x: number, y: number): number => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const fx = suave(x - xi);
    const fy = suave(y - yi);
    const at = (i: number, j: number): number => g[((((j % n) + n) % n) * n + (((i % n) + n) % n)) * 3];
    return (at(xi, yi) * (1 - fx) + at(xi + 1, yi) * fx) * (1 - fy) + (at(xi, yi + 1) * (1 - fx) + at(xi + 1, yi + 1) * fx) * fy;
  };
  /** Distancias a la celda mas cercana y a la segunda, y el azar de la primera. */
  const celdas = (g: Float32Array, n: number, x: number, y: number): [number, number, number] => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    let a = 9;
    let b = 9;
    let r = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const k = ((((yi + j) % n) + n) % n) * n + ((((xi + i) % n) + n) % n);
      const dx = xi + i + g[k * 3] - x;
      const dy = yi + j + g[k * 3 + 1] - y;
      const q = Math.sqrt(dx * dx + dy * dy);
      if (q < a) {
        b = a;
        a = q;
        r = g[k * 3 + 2];
      } else if (q < b) b = q;
    }
    return [a, b, r];
  };
  const v4 = malla(4);
  const v9 = malla(9);
  const v18 = malla(18);
  const c12 = malla(12);
  const c26 = malla(26);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const u = x / S;
    const v = y / S;
    const fbm = valor(v4, 4, u * 4, v * 4) * 0.5 + valor(v9, 9, u * 9, v * 9) * 0.32 + valor(v18, 18, u * 18, v * 18) * 0.18;
    const [a, b] = celdas(c12, 12, u * 12, v * 12);
    const hebra = Math.max(0, 1 - (b - a) / 0.62);
    const [g, , az] = celdas(c26, 26, u * 26, v * 26);
    const gota = Math.max(0, 1 - g / (0.28 + az * 0.42));
    d.set([Math.round(Math.min(1, Math.max(0, (fbm - 0.5) * 1.7 + 0.5)) * 255), Math.round(Math.sqrt(hebra) * 255), Math.round(Math.sqrt(gota) * 255), 255], (y * S + x) * 4);
  }
  const t = new THREE.DataTexture(d, S, S);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

interface Capa {
  /** Que tanto se abre, en veces lo que sube. */
  abre: number;
  /** Radio en la boca. */
  boca: number;
  /** Velocidad frente a la del centro. */
  v: number;
  /** Cuanto hueco tiene al salir y al caer. */
  hueco: [number, number];
  /** En que parte del vuelo se empieza a romper en gotas. */
  rompe: number;
}

const CAPAS: Capa[] = [
  { abre: 0.014, boca: 0.13, v: 1, hueco: [0.02, 0.6], rompe: 0.5 },
  { abre: 0.047, boca: 0.1, v: 0.97, hueco: [0.22, 0.64], rompe: 0.3 },
  { abre: 0.098, boca: 0.07, v: 0.9, hueco: [0.46, 0.68], rompe: 0.08 },
];

export class Pozo {
  readonly group = new THREE.Group();
  private readonly t: Node = uniform(-1);
  /** Cuanto avanzo la jugada en el ultimo cuadro, para que el barrido de la columna sea el suyo. */
  private readonly paso: Node = uniform(0);
  private readonly sonda = new ProbeLight();
  private readonly fin: number;
  private activo = false;
  /** Los primeros cuadros se dibuja vacio: el programa queda listo y no hay tiron cuando reviente. */
  private ensayo = 4;

  /** `boca` es por donde sale y `piso` la altura de la grama alrededor. */
  constructor(boca: THREE.Vector3, piso: number, stage: StageInfo, tier: TierSpec) {
    this.group.name = 'pozo';
    this.sonda.update(stage.probes, boca.x, boca.y + 2, boca.z, 1);
    const vmax = velocidadPara(CHORRO.alto);
    const tela = telaDeCrudo();
    const capas = tier.id === 'bajo' ? CAPAS.slice(0, 2) : CAPAS;
    const vuelo = Math.max(...capas.map((c) => tiempoDeCaida(boca.y, vmax * c.v * 1.08, K, G, piso))) + 0.05;
    this.fin = CHORRO.dura + vuelo;
    this.group.add(this.columna(boca, piso, vmax, capas, tela, stage, tier), this.charco(boca, piso, tela, stage));
    this.group.traverse((o) => (o.frustumCulled = false));
  }

  private crudo(): THREE.MeshStandardNodeMaterial {
    const m = new THREE.MeshStandardNodeMaterial({ color: new THREE.Color(0.0125, 0.0088, 0.0058), roughness: 0.17, metalness: 0, side: THREE.DoubleSide });
    m.name = 'crudo';
    return m;
  }

  private columna(boca: THREE.Vector3, piso: number, vmax: number, capas: Capa[], tela: THREE.Texture, stage: StageInfo, tier: TierSpec): THREE.Mesh {
    const A = tier.id === 'bajo' ? 20 : 34;
    const L = tier.id === 'bajo' ? 44 : 76;
    const pos: number[] = [];
    const c1: number[] = [];
    const c2: number[] = [];
    const idx: number[] = [];
    capas.forEach((c, k) => {
      const o = pos.length / 3;
      const tf = tiempoDeCaida(boca.y, vmax * c.v * 1.08, K, G, piso) + 0.05;
      for (let j = 0; j <= L; j++) for (let i = 0; i <= A; i++) {
        // Mas anillos donde el crudo va mas rapido.
        pos.push(i / A, (j / L) ** 1.15 * tf, k);
        c1.push(c.abre, c.boca, c.v, k * 1.9 + 0.4);
        c2.push(tf, c.hueco[0], c.hueco[1], c.rompe);
      }
      for (let j = 0; j < L; j++) for (let i = 0; i < A; i++) {
        const q = o + j * (A + 1) + i;
        idx.push(q, q + 1, q + A + 2, q, q + A + 2, q + A + 1);
      }
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('capa', new THREE.Float32BufferAttribute(c1, 4));
    g.setAttribute('capb', new THREE.Float32BufferAttribute(c2, 4));
    g.setIndex(idx);

    const capa: Node = attribute('capa', 'vec4');
    const capb: Node = attribute('capb', 'vec4');
    const T: Node = this.t;
    const dura = CHORRO.dura;
    const vN: Node = varying(vec3(0, 1, 0), 'cN');
    /** Vuelta, hora de salida, parte del vuelo y altura. */
    const vP: Node = varying(vec3(0), 'cP');
    const vY: Node = varying(float(0), 'cY');
    const vC: Node = varying(capb, 'cC');
    const vS: Node = varying(capa.w, 'cS');
    const vV: Node = varying(vec3(0), 'cV');

    const empuje = (te: Node): Node => {
      const x: Node = max(te, 0).toVar();
      const cola: Node = x.div(dura).sub(0.62).div(0.38).clamp(0, 1).toVar();
      const late: Node = sin(x.mul(19)).mul(0.07).add(sin(x.mul(43).add(1)).mul(0.04)).add(0.9);
      const q: Node = late.mul(exp(x.mul(-5)).mul(0.16).add(1)).mul(max(float(1).sub(cola), 1e-4).pow(1.35)).mul(float(1).sub(cola.mul(0.25).mul(float(1).sub(sin(x.mul(27))))));
      return sqrt(max(q, 0));
    };
    const va = (th: Node, t: Node): { p: Node; V: Node; e: Node } => {
      const te: Node = T.sub(t).toVar();
      const w: Node = capa.w;
      const lomo: Node = sin(th.mul(3).add(te.mul(9)).add(w)).mul(0.5)
        .add(sin(th.mul(5).sub(te.mul(13)).add(w.mul(2.3))).mul(0.3))
        .add(sin(th.mul(2).add(te.mul(23)).add(w.mul(5.1))).mul(0.2)).toVar();
      const V: Node = empuje(te).mul(vmax).mul(capa.z).toVar();
      const e: Node = exp(t.mul(-K)).toVar();
      const av: Node = float(1).sub(e).div(K).toVar();
      const r: Node = capa.y.mul(lomo.mul(0.3).add(1)).add(V.mul(capa.x).mul(lomo.mul(0.5).add(1)).mul(av));
      // La boca escupe para un lado y para el otro: la columna culebrea.
      const bx: Node = sin(te.mul(7.3)).mul(0.6).add(sin(te.mul(17.1).add(2)).mul(0.4)).mul(0.022).mul(V).mul(av);
      const bz: Node = sin(te.mul(6.1).add(1)).mul(0.6).add(sin(te.mul(19.7)).mul(0.4)).mul(0.022).mul(V).mul(av);
      const x: Node = (cos(th) as Node).mul(r).add(bx).add(t.mul(BRISA)).add(boca.x);
      const y: Node = t.mul(VT).add(V.sub(VT).mul(av)).add(boca.y);
      const z: Node = (sin(th) as Node).mul(r).add(bz).add(boca.z);
      return { p: vec3(x, y, z), V, e };
    };

    const m = this.crudo();
    m.positionNode = Fn(() => {
      const th: Node = positionGeometry.x.mul(Math.PI * 2).toVar();
      const t: Node = positionGeometry.y.toVar();
      const a = va(th, t);
      const p: Node = a.p.toVar();
      const dA: Node = va(th.add(0.07), t).p.sub(p);
      const dT: Node = va(th, t.add(0.02)).p.sub(p);
      vN.assign(normalize(cross(dA, dT).add(vec3(0, 1e-5, 0)) as any) as any);
      vP.assign(vec3(positionGeometry.x, T.sub(t), t.div(capb.x)));
      vY.assign(p.y);
      vV.assign(vec3(BRISA, float(VT).add(a.V.sub(VT).mul(a.e)), 0));
      return p;
    })();

    const at = (fu: number, fv: number, du: number): Node => texture(tela, vec2(vP.x.mul(fu).add(vS.mul(du)), vP.y.mul(fv).add(vS.mul(0.37))));
    const lamina: Node = at(2, 1.05, 0.31).r.mul(0.6).add(at(4, 2.6, 0.17).g.mul(0.5));
    // Las gotas se achican mientras caen: el aire las va partiendo.
    const gotas: Node = mix(at(5, 3.6, 0.23).b, at(9, 6.5, 0.41).b, smoothstep(0.45, 0.8, vP.z)).mul(0.92).add(at(2, 1.05, 0.31).r.mul(0.14));
    const roto: Node = smoothstep(vC.w, vC.w.add(0.5), vP.z);
    const masa: Node = mix(lamina, gotas, roto);
    const corte: Node = mix(vC.y, vC.z, vP.z).add(smoothstep(0.12, 0, vP.y).mul(0.35));
    (m as any).maskNode = masa.greaterThan(corte).and(vP.y.greaterThan(0)).and(vP.y.lessThan(dura)).and(vY.greaterThan(piso));
    m.normalNode = this.arruga(transformNormalToView(vN), masa.mul(0.075));
    const mat: any = dynamicMaterial(m, this.sonda, stage.light);
    // A contraluz una lamina delgada de crudo se ve color miel quemada.
    const sol: Node = transformNormalToView(stage.light.sol);
    const contra: Node = max(dot(sol, positionViewDirection.negate()), 0);
    const fino: Node = smoothstep(corte.add(0.22), corte, masa);
    mat.emissiveNode = vec3(0.16, 0.06, 0.014).mul(contra.mul(contra).mul(contra)).mul(fino).mul(1.6);
    movimientoPropio(mat, vV.mul(this.paso));
    const mesh = new THREE.Mesh(g, mat);
    mesh.name = 'columna';
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  /** Lo que queda en la grama: un charco que crece mientras le llueve encima. */
  private charco(boca: THREE.Vector3, piso: number, tela: THREE.Texture, stage: StageInfo): THREE.Mesh {
    const R = 4;
    const g = new THREE.CircleGeometry(R, 40).rotateX(-Math.PI / 2);
    const T: Node = this.t;
    const q: Node = varying(positionGeometry.xz, 'hQ');
    const m = this.crudo();
    m.side = THREE.FrontSide;
    m.polygonOffset = true;
    m.polygonOffsetFactor = -2;
    m.polygonOffsetUnits = -4;
    m.positionNode = positionGeometry.add(vec3(boca.x + BRISA * 1.5, piso + 0.012, boca.z));
    const r: Node = length(q);
    const n: Node = texture(tela, q.mul(0.13)).r;
    const n2: Node = texture(tela, q.mul(0.41).add(0.3)).g;
    const lleno: Node = float(1).sub(exp(max(T.sub(1.25), 0).mul(-0.62)));
    const seca: Node = smoothstep(CHORRO.dura + 9, CHORRO.dura + 13, T);
    const borde: Node = lleno.mul(3.1).mul(float(1).sub(seca)).mul(n.mul(1.15).add(0.32)).sub(n2.mul(0.35));
    (m as any).maskNode = r.lessThan(borde).and(T.greaterThan(1.25));
    // Mientras cae crudo la cara del charco hierve; despues queda como un espejo.
    const llueve: Node = smoothstep(CHORRO.dura + 3.2, CHORRO.dura + 1.4, T).mul(0.9).add(0.1);
    const ondas: Node = texture(tela, q.mul(0.55).add(vec2(sin(T.mul(9)), cos(T.mul(7))).mul(0.06))).b;
    m.normalNode = this.arruga(transformNormalToView(vec3(0, 1, 0)), ondas.mul(llueve).mul(0.05));
    const mat: any = dynamicMaterial(m, this.sonda, stage.light);
    const mesh = new THREE.Mesh(g, mat);
    mesh.name = 'charco';
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    return mesh;
  }

  /** Normal de la superficie con el relieve de `h` (metros), siempre mirando a la camara. */
  private arruga(n: Node, h: Node): Node {
    return Fn(() => {
      const N: Node = normalize(n as any).toVar() as any;
      N.assign(select(dot(N, positionViewDirection).lessThan(0), N.negate(), N));
      const px: Node = dFdx(positionView).toVar();
      const py: Node = dFdy(positionView).toVar();
      const r1: Node = cross(py, N).toVar();
      const r2: Node = cross(N, px).toVar();
      const det: Node = dot(px, r1).toVar();
      const gr: Node = sign(det).mul(dFdx(h).mul(r1).add(dFdy(h).mul(r2)));
      return normalize(max(abs(det), 1e-9).mul(N).sub(gr) as any);
    })();
  }

  revienta(espera = CHORRO.espera): void {
    this.t.value = -espera;
    this.activo = true;
    this.group.visible = true;
  }

  limpia(): void {
    this.activo = false;
    this.t.value = -1;
    if (this.ensayo <= 0) this.group.visible = false;
  }

  update(dt: number): void {
    if (!this.activo) {
      if (this.ensayo > 0 && --this.ensayo === 0) this.group.visible = false;
      return;
    }
    this.paso.value = Math.min(dt, 0.05);
    this.t.value += dt;
    this.group.children[0].visible = this.t.value < this.fin;
    if (this.t.value > CHORRO.dura + 13.5) this.limpia();
  }
}
