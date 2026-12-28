// Las luces que se mueven solas cuando ya no hay sol: los carros que pasan
// lejos, los flashes de la tribuna y todo lo que late con la musica. Es luz
// pintada: ninguna alumbra a nadie. Lo que alumbra viene horneado o es el farol.

import * as THREE from 'three/webgpu';
import { uniform, uniformArray, uv, varying, vec2, vec3, float, floor, fract, exp2, hash, smoothstep, step, mix, materialEmissive } from 'three/tsl';

type Node = any;

/** Una fila de carros que pasa por un sitio: el viaducto, la avenida del fondo. */
export interface RutaJson {
  /** Por donde van las ruedas, de punta a punta: [x, y, z]. */
  puntos: number[][];
  /** Cuantos carros a la vez y a cuantos metros por segundo. */
  n: number;
  vel: number;
  /** Se alejan: se les ven los stops rojos y no los faros. */
  van?: boolean;
  /** Tamano de cada luz en metros y cuanto brilla. */
  tam?: number;
  brillo?: number;
}

/** Camaras que disparan en una tribuna lejana. */
export interface FlashesJson {
  min: number[];
  max: number[];
  /** Cuantos por segundo, mas o menos. */
  cadencia: number;
  tam?: number;
  brillo?: number;
}

export interface NocheJson {
  rutas?: RutaJson[];
  flashes?: FlashesJson[];
}

/** x: el golpe de la musica, 1 cuando cae y se apaga solo. y: un reloj para lo que parpadea. z: cuanto suena. */
export const RITMO = uniform(new THREE.Vector3(0, 0, 0));

let reloj = 0;
/** Una vez por cuadro. `golpe` es por donde va la musica, contado en golpes, o null si no suena nada. */
export function marcaRitmo(dt: number, golpe: number | null): void {
  reloj = (reloj + dt) % 4096;
  const v = RITMO.value as THREE.Vector3;
  v.y = reloj;
  v.z += ((golpe === null ? 0 : 1) - v.z) * Math.min(1, dt * 4);
  const f = golpe === null ? 1 : golpe - Math.floor(golpe);
  v.x = Math.exp(-f * 4.2) * v.z;
}

/** Bombillos prendidos de cada numero del marcador: arriba, los dos de la derecha, abajo, los dos de la izquierda y el del medio. */
const SIETE = [63, 6, 91, 79, 102, 109, 125, 7, 127, 111];
const NUMEROS = uniformArray([0, 63, 0, 63, 6], 'float');

/** El marcador de la cancha, si el lugar tiene uno: carreras de cada quien y la entrada. */
export function ponMarcador(local: number, visita: number, entrada: number): void {
  const a = (NUMEROS as any).array as number[];
  const dos = (n: number, i: number) => {
    const v = Math.max(0, Math.min(99, Math.round(n)));
    a[i] = v > 9 ? SIETE[Math.floor(v / 10)] : 0;
    a[i + 1] = SIETE[v % 10];
  };
  dos(local, 0);
  dos(visita, 2);
  a[4] = SIETE[Math.max(0, Math.round(entrada)) % 10];
}

/** Neones y bombillos de las cornetas: respiran con el golpe. */
const lateSuave = (): Node => float(0.78).add((RITMO as Node).x.mul(0.5));

/**
 * Los materiales del escenario que tienen vida propia, por su nombre:
 *   luz_r_*   prendido que late con la musica
 *   luz_eq*   vumetro del equipo: diez columnas de lucecitas, usa el uv de 0 a 1
 *   luz_led*  numeros de un marcador, siete bombillos por numero: uv = (numero + 0.5, bombillo + 0.5) / 8
 */
export function lateConLaMusica(mat: any, name: string): void {
  if (name.startsWith('luz_led')) {
    // El archivo trae el uv de arriba hacia abajo.
    const p: Node = floor(vec2((uv() as Node).x, (uv() as Node).y.oneMinus()).mul(8));
    const M = NUMEROS as Node;
    const cual: Node = p.x.lessThan(1).select(M.element(0), p.x.lessThan(2).select(M.element(1), p.x.lessThan(3).select(M.element(2), p.x.lessThan(4).select(M.element(3), M.element(4)))));
    const on: Node = fract(floor(cual.div(exp2(p.y)).add(0.001)).mul(0.5)).greaterThan(0.25).select(float(1), float(0.012));
    mat.emissiveNode = (materialEmissive as Node).mul(varying(on) as Node);
    return;
  }
  if (name.startsWith('luz_r_')) mat.emissiveNode = (materialEmissive as Node).mul(lateSuave());
  else if (name.startsWith('luz_eq')) {
    const R = RITMO as Node;
    const p: Node = (uv() as Node).mul(vec2(10, 8));
    const col: Node = floor(p.x);
    const paso: Node = floor(R.y.mul(11));
    const azar: Node = hash(col.mul(17.3).add(paso.mul(3.7)));
    const alto: Node = azar.mul(0.5).add(R.x.mul(0.55)).add(0.08).mul(R.z.mul(0.9).add(0.1));
    const fila: Node = floor(p.y).add(0.5).div(8);
    const c: Node = fract(p);
    const punto: Node = smoothstep(0.08, 0.2, c.x).mul(smoothstep(0.92, 0.8, c.x)).mul(smoothstep(0.1, 0.25, c.y)).mul(smoothstep(0.9, 0.75, c.y));
    const tono: Node = mix(vec3(0.08, 1, 0.22), vec3(1, 0.12, 0.05), smoothstep(0.55, 0.8, fila));
    const on: Node = step(fila, alto).mul(0.96).add(0.04);
    mat.emissiveNode = tono.mul(punto).mul(on).mul((materialEmissive as Node).r);
  }
}

/**
 * Resplandor pegado al piso o alrededor de una lampara: se suma a lo que haya
 * debajo. En el escenario va como material sin luz llamado halo_*, y si se
 * llama halo_r_* late con la musica.
 */
export function halo(src: THREE.Material): THREE.Material {
  const s = src as THREE.MeshBasicMaterial;
  const m: any = new THREE.MeshBasicNodeMaterial();
  m.name = src.name;
  m.map = s.map;
  m.color.copy(s.color);
  m.vertexColors = s.vertexColors;
  m.transparent = true;
  m.blending = THREE.AdditiveBlending;
  m.side = s.side;
  m.depthWrite = false;
  m.fog = false;
  m.polygonOffset = true;
  m.polygonOffsetFactor = -2;
  m.polygonOffsetUnits = -4;
  if (src.name.startsWith('halo_r_')) m.opacityNode = lateSuave().min(1);
  return m;
}

/** Curva por tramos rectos con su largo, para que todos vayan a la misma velocidad. */
class Ruta {
  readonly largo: number;
  private pts: THREE.Vector3[];
  private acum: number[] = [0];
  constructor(p: number[][]) {
    this.pts = p.map((q) => new THREE.Vector3(q[0], q[1], q[2]));
    for (let i = 1; i < this.pts.length; i++) this.acum.push(this.acum[i - 1] + this.pts[i].distanceTo(this.pts[i - 1]));
    this.largo = this.acum[this.acum.length - 1];
  }

  /** Punto a `s` metros del comienzo, y para donde va. */
  en(s: number, p: THREE.Vector3, d: THREE.Vector3): void {
    let i = 1;
    while (i < this.acum.length - 1 && this.acum[i] < s) i++;
    const a = this.pts[i - 1];
    const b = this.pts[i];
    d.copy(b).sub(a).normalize();
    p.copy(a).lerp(b, (s - this.acum[i - 1]) / Math.max(1e-6, this.acum[i] - this.acum[i - 1]));
  }
}

interface Carro {
  r: Ruta;
  s: number;
  v: number;
  tam: number;
}
interface Flash {
  f: FlashesJson;
  t: number;
  p: THREE.Vector3;
}

const DURA = 0.11;

export class LucesDeNoche {
  readonly group = new THREE.Group();
  private mesh: THREE.InstancedMesh | null = null;
  private carros: Carro[] = [];
  private flashes: Flash[] = [];
  private p = new THREE.Vector3();
  private d = new THREE.Vector3();
  private q = new THREE.Vector3();
  private e = new THREE.Vector3();
  private m = new THREE.Matrix4();

  constructor(j: NocheJson, poco = false) {
    this.group.name = 'noche';
    const color: THREE.Color[] = [];
    for (const r of j.rutas ?? []) {
      const ruta = new Ruta(r.puntos);
      const n = Math.max(1, Math.round(r.n * (poco ? 0.6 : 1)));
      const k = r.brillo ?? 6;
      for (let i = 0; i < n; i++) {
        const v = r.vel * (0.86 + Math.random() * 0.28);
        this.carros.push({ r: ruta, s: ((i + Math.random() * 0.75) / n) * ruta.largo, v, tam: r.tam ?? 0.34 });
        // Unos de bombillo amarillo y otros de los blancos nuevos.
        const c = r.van ? new THREE.Color(1, 0.045, 0.02) : Math.random() < 0.72 ? new THREE.Color(1, 0.8, 0.5) : new THREE.Color(0.86, 0.94, 1);
        c.multiplyScalar(k * (0.75 + Math.random() * 0.5));
        color.push(c, c);
      }
    }
    for (const f of j.flashes ?? []) {
      const n = Math.max(1, Math.ceil(f.cadencia * DURA * 3));
      for (let i = 0; i < n; i++) {
        this.flashes.push({ f, t: Math.random() * (n / f.cadencia), p: new THREE.Vector3() });
        color.push(new THREE.Color(0.9, 0.95, 1).multiplyScalar(f.brillo ?? 16));
      }
    }
    if (!color.length) return;
    const mat: any = new THREE.MeshBasicNodeMaterial();
    const c: Node = (uv() as Node).sub(0.5).mul(2);
    const r2: Node = c.dot(c);
    // Un nucleo que quema y un resplandor alrededor.
    mat.opacityNode = r2.oneMinus().max(0).pow(6).add(r2.oneMinus().max(0).pow(2).mul(0.12));
    mat.transparent = true;
    mat.blending = THREE.AdditiveBlending;
    mat.depthWrite = false;
    mat.fog = false;
    const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), mat, color.length);
    color.forEach((x, i) => mesh.setColorAt(i, x));
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.name = 'luces_noche';
    this.mesh = mesh;
    this.group.add(mesh);
  }

  update(dt: number, cam: THREE.Camera): void {
    const mesh = this.mesh;
    if (!mesh) return;
    let i = 0;
    const pon = (x: number, y: number, z: number, tam: number): void => {
      this.m.compose(this.q.set(x, y, z), cam.quaternion, this.e.setScalar(Math.max(1e-4, tam)));
      mesh.setMatrixAt(i++, this.m);
    };
    for (const c of this.carros) {
      c.s += c.v * dt;
      if (c.s > c.r.largo) c.s -= c.r.largo;
      c.r.en(c.s, this.p, this.d);
      // En las puntas aparece y se va de a poquito.
      const orilla = Math.min(1, Math.min(c.s, c.r.largo - c.s) / 6);
      const { x, y, z } = this.p;
      const lx = -this.d.z * 0.62;
      const lz = this.d.x * 0.62;
      const t = c.tam * 3.2 * orilla;
      pon(x + lx, y + 0.68, z + lz, t);
      pon(x - lx, y + 0.68, z - lz, t);
    }
    const cada = this.flashes.length;
    for (const h of this.flashes) {
      h.t -= dt;
      if (h.t < -DURA) {
        const { min, max, cadencia } = h.f;
        h.t = (0.3 + Math.random() * 1.4) * (cada / cadencia) * 0.8;
        h.p.set(min[0] + (max[0] - min[0]) * Math.random(), min[1] + (max[1] - min[1]) * Math.random(), min[2] + (max[2] - min[2]) * Math.random());
      }
      const on = h.t < 0 ? Math.sin((-h.t / DURA) * Math.PI) : 0;
      pon(h.p.x, h.p.y, h.p.z, on * (h.f.tam ?? 0.9) * 3.2);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }
}
