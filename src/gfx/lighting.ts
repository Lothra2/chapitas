// Luz del escenario, en tres capas que suman una sola imagen coherente:
//  1. Sol directo en tiempo real, con sombras.
//  2. Luz rebotada y de cielo: horneada en mapas de luz para lo fijo, y en
//     una rejilla de sondas (armonicos esfericos) para lo que se mueve.
//  3. Reflejos del cielo, apagados donde el mapa de luz dice que no llega.
// El cielo no vuelve a sumar luz difusa encima de lo horneado: eso daria el
// doble de luz ambiente.

import * as THREE from 'three/webgpu';
import {
  texture,
  uv,
  vec3,
  float,
  uniform,
  uniformArray,
  normalWorld,
  normalView,
  positionViewDirection,
  positionWorld,
  cameraWorldMatrix,
  roughness,
  clearcoatRoughness,
  pow4,
  pmremTexture,
  getShIrradianceAt,
  luminance,
} from 'three/tsl';
import { lateConLaMusica } from './noche';

type Node = any;

/** Solo la parte especular del cielo. */
class SpecEnvNode extends (THREE as any).LightingNode {
  static get type(): string {
    return 'ChapitasSpecEnvNode';
  }

  constructor(
    private envTex: THREE.Texture,
    private occ: Node,
    private intensity: Node,
  ) {
    super();
  }

  setup(builder: any): void {
    const radianceAt = (rough: Node, nView: Node): Node => {
      let rv: Node = positionViewDirection.negate().reflect(nView);
      rv = (pow4(rough) as Node).mix(rv, nView).normalize();
      rv = rv.transformDirection(cameraWorldMatrix);
      return pmremTexture(this.envTex, rv, rough).mul(this.occ).mul(this.intensity);
    };
    builder.context.radiance.addAssign(radianceAt(roughness, normalView));
    const cc = builder.context.lightingModel?.clearcoatRadiance;
    if (cc) cc.addAssign(radianceAt(clearcoatRoughness, normalView));
  }
}

export interface StageLight {
  env: THREE.Texture | null;
  envIntensity: Node;
  /** Hacia donde queda el sol. */
  sol: Node;
  /** Mapas de luz por indice de atlas. */
  lightmaps: THREE.Texture[];
  lmScale: number; // PI * Lmax
  /** Radiancia que vale 1 en el mapa. */
  lmMax: number;
  /** Cuanto apaga el reflejo del cielo la falta de luz. De noche hay menos de todo y la vara es otra. */
  oclusion?: number;
}

function toNodeMaterial(src: THREE.Material): THREE.MeshStandardNodeMaterial {
  if ((src as any).isNodeMaterial) return src as THREE.MeshStandardNodeMaterial;
  const phys = (src as any).isMeshPhysicalMaterial;
  const dst: any = phys ? new THREE.MeshPhysicalNodeMaterial() : new THREE.MeshStandardNodeMaterial();
  const s: any = src;
  const keys = [
    'name', 'color', 'map', 'roughness', 'metalness', 'roughnessMap', 'metalnessMap', 'normalMap', 'normalScale',
    'aoMap', 'aoMapIntensity', 'emissive', 'emissiveMap', 'emissiveIntensity', 'alphaMap', 'transparent', 'opacity',
    'alphaTest', 'side', 'depthWrite', 'depthTest', 'vertexColors', 'flatShading', 'envMapIntensity', 'alphaToCoverage',
    'blending', 'visible', 'polygonOffset', 'polygonOffsetFactor', 'polygonOffsetUnits',
  ];
  const physKeys = [
    'clearcoat', 'clearcoatRoughness', 'clearcoatMap', 'clearcoatRoughnessMap', 'clearcoatNormalMap', 'ior', 'sheen',
    'sheenColor', 'sheenRoughness', 'transmission', 'thickness', 'attenuationColor', 'attenuationDistance',
    'specularIntensity', 'specularColor', 'anisotropy', 'anisotropyRotation', 'iridescence',
  ];
  for (const k of keys) if (s[k] !== undefined) dst[k] = s[k];
  if (phys) for (const k of physKeys) if (s[k] !== undefined) dst[k] = s[k];
  dst.userData = { ...s.userData };
  return dst as THREE.MeshStandardNodeMaterial;
}

const lmCache = new Map<string, THREE.MeshStandardNodeMaterial>();

/** Material de algo fijo del escenario: mapa de luz horneado mas reflejo del cielo con oclusion. */
export function staticMaterial(src: THREE.Material, lmIndex: number | null, L: StageLight): THREE.Material {
  const key = src.uuid + ':' + lmIndex;
  const hit = lmCache.get(key);
  if (hit) return hit;
  const mat: any = (src as any).isNodeMaterial ? src.clone() : toNodeMaterial(src);
  if (lmIndex !== null && L.lightmaps[lmIndex]) {
    const lm = texture(L.lightmaps[lmIndex], uv(1)).rgb;
    mat.lightMapNode = lm.mul(L.lmScale);
    if (L.env) {
      // Oclusion especular barata: donde no llega el cielo no se refleja el cielo.
      // Un piso a cielo abierto recibe cerca de 0.155: eso vale reflejo completo.
      const occ = luminance(lm).mul(L.lmMax * (L.oclusion ?? 1 / 0.15)).clamp(0.06, 1.0);
      mat.setupEnvironment = () => new SpecEnvNode(L.env!, occ, L.envIntensity);
    }
  }
  lateConLaMusica(mat, src.name);
  lmCache.set(key, mat);
  return mat;
}

export function clearMaterialCache(): void {
  lmCache.clear();
}

// ----------------------------------------------------------------- sondas

export interface ProbeJson {
  p: number[];
  sh: number[][];
}

/** Rejilla regular de sondas con interpolacion trilineal. */
export class ProbeGrid {
  private xs: number[] = [];
  private ys: number[] = [];
  private zs: number[] = [];
  private data: Float32Array = new Float32Array(27);
  private ok = false;
  /** Luz ambiente de respaldo cuando no hay sondas. */
  fallback = new Float32Array(27);

  constructor(ambient: THREE.Color = new THREE.Color(0.35, 0.4, 0.5)) {
    this.setAmbient(ambient);
  }

  setAmbient(c: THREE.Color): void {
    this.fallback.fill(0);
    // Radiancia constante L: el coeficiente de orden cero es L * 2 * sqrt(pi).
    const k = 3.5449;
    this.fallback[0] = c.r * k;
    this.fallback[1] = c.g * k;
    this.fallback[2] = c.b * k;
  }

  load(probes: ProbeJson[]): void {
    if (!probes || probes.length < 8) return;
    const uniq = (i: number) => [...new Set(probes.map((p) => +p.p[i].toFixed(3)))].sort((a, b) => a - b);
    this.xs = uniq(0);
    this.ys = uniq(1);
    this.zs = uniq(2);
    const nx = this.xs.length;
    const ny = this.ys.length;
    const nz = this.zs.length;
    if (nx * ny * nz !== probes.length) return;
    this.data = new Float32Array(probes.length * 27);
    for (const p of probes) {
      const i = this.xs.indexOf(+p.p[0].toFixed(3));
      const j = this.ys.indexOf(+p.p[1].toFixed(3));
      const k = this.zs.indexOf(+p.p[2].toFixed(3));
      if (i < 0 || j < 0 || k < 0 || !p.sh || p.sh.length < 9) return;
      const o = ((k * ny + j) * nx + i) * 27;
      for (let c = 0; c < 9; c++) for (let ch = 0; ch < 3; ch++) this.data[o + c * 3 + ch] = p.sh[c][ch];
    }
    this.ok = true;
  }

  private static locate(arr: number[], v: number): [number, number, number] {
    const n = arr.length;
    if (n === 1 || v <= arr[0]) return [0, 0, 0];
    if (v >= arr[n - 1]) return [n - 1, n - 1, 0];
    let i = 0;
    while (i < n - 2 && v > arr[i + 1]) i++;
    return [i, i + 1, (v - arr[i]) / (arr[i + 1] - arr[i])];
  }

  /** Escribe los 9 coeficientes interpolados en `out` (27 numeros). */
  sample(x: number, y: number, z: number, out: Float32Array): void {
    if (!this.ok) {
      out.set(this.fallback);
      return;
    }
    const [x0, x1, fx] = ProbeGrid.locate(this.xs, x);
    const [y0, y1, fy] = ProbeGrid.locate(this.ys, y);
    const [z0, z1, fz] = ProbeGrid.locate(this.zs, z);
    const nx = this.xs.length;
    const ny = this.ys.length;
    out.fill(0);
    const acc = (i: number, j: number, k: number, w: number) => {
      if (w <= 0) return;
      const o = ((k * ny + j) * nx + i) * 27;
      for (let c = 0; c < 27; c++) out[c] += this.data[o + c] * w;
    };
    acc(x0, y0, z0, (1 - fx) * (1 - fy) * (1 - fz));
    acc(x1, y0, z0, fx * (1 - fy) * (1 - fz));
    acc(x0, y1, z0, (1 - fx) * fy * (1 - fz));
    acc(x1, y1, z0, fx * fy * (1 - fz));
    acc(x0, y0, z1, (1 - fx) * (1 - fy) * fz);
    acc(x1, y0, z1, fx * (1 - fy) * fz);
    acc(x0, y1, z1, (1 - fx) * fy * fz);
    acc(x1, y1, z1, fx * fy * fz);
  }

  get ready(): boolean {
    return this.ok;
  }
}

/** Luz ambiente de un objeto que se mueve: 9 coeficientes que se actualizan con su posicion. */
export class ProbeLight {
  readonly coeffs: THREE.Vector3[] = [];
  readonly node: Node;
  readonly occ = uniform(1);
  private buf = new Float32Array(27);
  private cur = new Float32Array(27);
  private first = true;

  constructor() {
    for (let i = 0; i < 9; i++) this.coeffs.push(new THREE.Vector3());
    this.node = uniformArray(this.coeffs);
  }

  /** Muestrea la rejilla y suaviza en el tiempo para que no salte al caminar. */
  update(grid: ProbeGrid, x: number, y: number, z: number, dt: number): void {
    grid.sample(x, y, z, this.buf);
    const k = this.first ? 1 : Math.min(1, dt * 6);
    this.first = false;
    for (let i = 0; i < 27; i++) this.cur[i] += (this.buf[i] - this.cur[i]) * k;
    for (let i = 0; i < 9; i++) this.coeffs[i].set(this.cur[i * 3], this.cur[i * 3 + 1], this.cur[i * 3 + 2]);
    // Oclusion para el reflejo: brillo medio de la sonda contra un cielo abierto.
    const lum = (0.2126 * this.cur[0] + 0.7152 * this.cur[1] + 0.0722 * this.cur[2]) / 3.5449;
    this.occ.value = Math.min(1, Math.max(0.12, lum * 2.2));
  }
}

/**
 * El rebote que se usa en cine para que una cara a contraluz se lea: luz del
 * color de la calle que llega desde donde mira la camara. Va atada al brillo de
 * la sonda, asi en la sombra honda tambien es poquita.
 */
export const RELLENO = uniform(0.62);

/**
 * Lo que se le descuenta al margen de la sombra del sol cuando cae sobre la gente, en metros.
 * Un solo mapa cubre la calle entera y el piso pide un margen de varios centimetros. En un
 * cuerpo eso es demasiado: el sol de atras se cuela por el cuello y los pliegues de la ropa.
 */
export const MARGEN = { normal: uniform(0), fondo: uniform(0) };

/** Material de algo que se mueve: luz ambiente de sonda mas reflejo del cielo. */
export function dynamicMaterial(src: THREE.Material, probe: ProbeLight, L: StageLight, relleno = false): THREE.Material {
  const m: any = (src as any).isNodeMaterial ? src.clone() : toNodeMaterial(src);
  let irr: Node = (getShIrradianceAt as any)(normalWorld, probe.node).max(vec3(0));
  if (relleno) {
    const haciaCam: Node = (normalView as any).dot(positionViewDirection as any).clamp(0, 1);
    const media: Node = (probe.node as any).element(0).mul(0.886);
    // Donde el sol ya pega de frente no hace falta.
    const alSol: Node = (normalWorld as any).dot(L.sol as any).clamp(0, 1).mul(0.85).oneMinus();
    irr = irr.add(media.mul(vec3(1.12, 1.0, 0.86)).mul(haciaCam.mul(haciaCam).mul(0.75).add(0.25)).mul(alSol).mul(RELLENO));
  }
  m.lightMapNode = irr;
  if (relleno) m.receivedShadowPositionNode = (positionWorld as any).sub((normalWorld as any).mul(MARGEN.normal)).sub((L.sol as any).mul(MARGEN.fondo));
  if (L.env) m.setupEnvironment = () => new SpecEnvNode(L.env!, probe.occ, L.envIntensity);
  return m;
}

export function applyDynamicLighting(root: THREE.Object3D, probe: ProbeLight, L: StageLight, relleno = false): void {
  const done = new Map<THREE.Material, THREE.Material>();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const conv = (m: THREE.Material): THREE.Material => {
      let r = done.get(m);
      if (!r) {
        r = dynamicMaterial(m, probe, L, relleno);
        done.set(m, r);
      }
      return r;
    };
    mesh.material = Array.isArray(mesh.material) ? mesh.material.map(conv) : conv(mesh.material);
  });
}

export { toNodeMaterial, float };
