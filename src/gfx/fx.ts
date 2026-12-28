// Lo que se mueve en el aire: la estela de la chapa, el barrido del palo, el
// polvo, las chispas y el papelillo. Las particulas viven en la tarjeta grafica
// (particles.ts); aqui se decide cuantas, de que color y hacia donde.

import * as THREE from 'three/webgpu';
import { attribute, texture, uv, vec4 } from 'three/tsl';
import { Particles, Kind, tiempoDeCaida } from './particles';
import type { Air } from './air';
import { cameraMotionOnly } from './motion';
import { CHORRO, presion, velocidadPara } from './chorro';
import { Contacto } from './contacto';

type Node = any;

class QuadBatch {
  readonly mesh: THREE.Mesh;
  private pos: Float32Array;
  private col: Float32Array;
  private uvs: Float32Array;
  private geo: THREE.BufferGeometry;
  private n = 0;
  constructor(readonly max: number, additive: boolean, tex: THREE.Texture) {
    this.pos = new Float32Array(max * 4 * 3);
    this.col = new Float32Array(max * 4 * 4);
    const uvs = (this.uvs = new Float32Array(max * 4 * 2));
    const idx = new Uint16Array(max * 6);
    for (let i = 0; i < max; i++) {
      uvs.set([0, 0, 1, 0, 1, 1, 0, 1], i * 8);
      const k = i * 4;
      idx.set([k, k + 1, k + 2, k, k + 2, k + 3], i * 6);
    }
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('color', new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2).setUsage(THREE.DynamicDrawUsage));
    this.geo.setIndex(new THREE.BufferAttribute(idx, 1));
    const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const c: Node = attribute('color', 'vec4');
    const t: Node = texture(tex, uv());
    (mat as any).colorNode = vec4(c.rgb.mul(t.rgb), c.a.mul(t.a));
    if (additive) mat.blending = THREE.AdditiveBlending;
    mat.fog = !additive;
    cameraMotionOnly(mat);
    this.mesh = new THREE.Mesh(this.geo, mat);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = additive ? 12 : 10;
  }
  begin(): void {
    this.n = 0;
  }
  quad(c: THREE.Vector3, right: THREE.Vector3, up: THREE.Vector3, s: number, r: number, g: number, b: number, a: number): void {
    if (this.n >= this.max) return;
    const o = this.n * 12;
    const P = this.pos;
    P[o] = c.x - (right.x + up.x) * s;
    P[o + 1] = c.y - (right.y + up.y) * s;
    P[o + 2] = c.z - (right.z + up.z) * s;
    P[o + 3] = c.x + (right.x - up.x) * s;
    P[o + 4] = c.y + (right.y - up.y) * s;
    P[o + 5] = c.z + (right.z - up.z) * s;
    P[o + 6] = c.x + (right.x + up.x) * s;
    P[o + 7] = c.y + (right.y + up.y) * s;
    P[o + 8] = c.z + (right.z + up.z) * s;
    P[o + 9] = c.x - (right.x - up.x) * s;
    P[o + 10] = c.y - (right.y - up.y) * s;
    P[o + 11] = c.z - (right.z - up.z) * s;
    const C = this.col;
    const k = this.n * 16;
    for (let i = 0; i < 4; i++) {
      C[k + i * 4] = r;
      C[k + i * 4 + 1] = g;
      C[k + i * 4 + 2] = b;
      C[k + i * 4 + 3] = a;
    }
    this.n++;
  }
  /** Cuadrilatero libre, para la cinta de la estela. */
  strip(a0: THREE.Vector3, a1: THREE.Vector3, b1: THREE.Vector3, b0: THREE.Vector3, r: number, g: number, b: number, alA: number, alB: number, perfil: number): void {
    if (this.n >= this.max) return;
    const o = this.n * 12;
    // A lo ancho, la mitad izquierda de la textura es la estela y la derecha el barrido del palo.
    const u = this.n * 8;
    const u0 = perfil * 0.5 + 0.004;
    const u1 = perfil * 0.5 + 0.496;
    this.uvs[u] = this.uvs[u + 6] = u0;
    this.uvs[u + 2] = this.uvs[u + 4] = u1;
    const P = this.pos;
    P[o] = a0.x; P[o + 1] = a0.y; P[o + 2] = a0.z;
    P[o + 3] = a1.x; P[o + 4] = a1.y; P[o + 5] = a1.z;
    P[o + 6] = b1.x; P[o + 7] = b1.y; P[o + 8] = b1.z;
    P[o + 9] = b0.x; P[o + 10] = b0.y; P[o + 11] = b0.z;
    const C = this.col;
    const k = this.n * 16;
    const al = [alA, alA, alB, alB];
    for (let i = 0; i < 4; i++) {
      C[k + i * 4] = r;
      C[k + i * 4 + 1] = g;
      C[k + i * 4 + 2] = b;
      C[k + i * 4 + 3] = al[i];
    }
    this.n++;
  }
  end(): void {
    this.geo.setDrawRange(0, this.n * 6);
    this.mesh.visible = this.n > 0;
    (this.geo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('uv') as THREE.BufferAttribute).needsUpdate = true;
  }
}

/** Perfil a lo ancho de las cintas: la estela brilla en el centro, el barrido carga hacia la punta. */
function perfiles(): THREE.DataTexture {
  const N = 128;
  const d = new Uint8Array(N * 4);
  for (let i = 0; i < N; i++) {
    const m = N / 2;
    const x = ((i % m) + 0.5) / m;
    let v: number;
    if (i < m) {
      const e = Math.abs(x * 2 - 1);
      v = Math.exp(-e * e * 26) * 0.75 + Math.pow(Math.max(0, 1 - e), 2) * 0.25;
    } else v = Math.pow(x, 1.6) * Math.min(1, (1 - x) * 14);
    d.set([255, 255, 255, Math.round(v * 255)], i * 4);
  }
  const t = new THREE.DataTexture(d, N, 1);
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

const PAPELILLO: [number, number, number][] = [
  [0.9, 0.72, 0.05],
  [0.05, 0.12, 0.5],
  [0.75, 0.05, 0.05],
  [0.92, 0.9, 0.85],
  [0.05, 0.42, 0.2],
];

/** Segundos que tarda en borrarse la estela de la chapa. */
const ESTELA = 0.5;

/** Un pozo reventado: por donde sale, hace cuanto y cuanto dura. */
interface Brote {
  p: THREE.Vector3;
  t: number;
  /** Velocidad con la que sale a toda presion. */
  v: number;
  /** Fraccion de gota que quedo pendiente del cuadro anterior. */
  resto: number;
  humo: number;
}

export class Fx {
  readonly group = new THREE.Group();
  readonly gpu: Particles;
  /** La sombra pegada a los zapatos de todo el mundo. */
  readonly contacto = new Contacto();
  private ribbon: QuadBatch;
  /** Por donde paso la chapa, cuando y que tan rapido iba. */
  private trail: { p: THREE.Vector3; t: number; k: number }[] = [];
  private trailColor = new THREE.Color(1, 0.9, 0.6);
  private trailOn = false;
  /** Barrido del palo: pares (cerca de la mano, punta) de los ultimos instantes. */
  private sweep: { a: THREE.Vector3; b: THREE.Vector3; t: number }[] = [];
  private time = 0;
  /** Cuanto se marca el barrido del palo. En camara lenta estorba. */
  barrido = 1;
  /** Que tan larga y viva es la estela de la chapa. En camara lenta va cortica. */
  estela = 1;
  /** Marca en el piso donde va a caer la chapa. */
  readonly marker: THREE.Mesh;
  private markerMat: THREE.MeshBasicNodeMaterial;
  private pozos: Brote[] = [];
  /** Altura del piso de esta calle en un punto, para que lo que cae se quede encima. */
  suelo: (x: number, z: number) => number = () => 0;

  constructor(private amount: number, air: Air, clave: THREE.DirectionalLight | THREE.SpotLight) {
    this.gpu = new Particles(air, clave, amount);
    this.ribbon = new QuadBatch(150, true, perfiles());
    this.group.add(this.gpu.group, this.ribbon.mesh, this.contacto.mesh);
    this.group.name = 'fx';

    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g = c.getContext('2d')!;
    g.strokeStyle = '#fff';
    g.lineWidth = 10;
    g.setLineDash([22, 12]);
    g.beginPath();
    g.arc(64, 64, 50, 0, Math.PI * 2);
    g.stroke();
    const mt = new THREE.CanvasTexture(c);
    mt.colorSpace = THREE.SRGBColorSpace;
    this.markerMat = new THREE.MeshBasicNodeMaterial({ map: mt, transparent: true, depthWrite: false, color: 0xffd34d, opacity: 0 });
    this.markerMat.fog = false;
    cameraMotionOnly(this.markerMat);
    this.markerMat.polygonOffset = true;
    this.markerMat.polygonOffsetFactor = -6;
    this.marker = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), this.markerMat);
    this.marker.rotation.x = -Math.PI / 2;
    this.marker.visible = false;
    this.marker.renderOrder = 6;
    this.group.add(this.marker);
  }

  private count(n: number): number {
    return Math.max(1, Math.round(n * Math.min(1.5, this.amount)));
  }

  /** Polvo del asfalto cuando la chapa pica o alguien frena. */
  dust(at: { x: number; y: number; z: number }, strength = 1): void {
    const n = this.count(9 + strength * 14);
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const s = (0.5 + Math.random() * 1.8) * strength;
      this.gpu.spawn({
        kind: Kind.Polvo, x: at.x, y: at.y + 0.02, z: at.z,
        vx: Math.cos(a) * s, vy: 0.3 + Math.random() * 1.1 * strength, vz: Math.sin(a) * s,
        life: 0.7 + Math.random() * 1.1, size: 0.04 + Math.random() * 0.06, grow: 2.4,
        drag: 3.2, grav: -0.12, r: 0.55, g: 0.47, b: 0.38, a: 0.3 + Math.random() * 0.2, spin: (Math.random() - 0.5) * 1.6,
      });
    }
    // Piedritas que saltan.
    for (let i = 0; i < this.count(4 * strength); i++) {
      const a = Math.random() * Math.PI * 2;
      this.gpu.spawn({
        kind: Kind.Papel, x: at.x, y: at.y + 0.02, z: at.z,
        vx: Math.cos(a) * 0.9, vy: 1 + Math.random() * 1.6, vz: Math.sin(a) * 0.9,
        life: 0.5 + Math.random() * 0.3, size: 0.004 + Math.random() * 0.004, drag: 0.4, grav: 9.8,
        r: 0.2, g: 0.18, b: 0.16, a: 1, spin: 20,
      });
    }
  }

  /** Chispazo del palo contra la chapa. */
  spark(at: { x: number; y: number; z: number }, dir: { x: number; y: number; z: number }, quality: number): void {
    const n = this.count(6 + quality * 18);
    const d = Math.hypot(dir.x, dir.y, dir.z) || 1;
    for (let i = 0; i < n; i++) {
      const sp = 2.5 + Math.random() * 9 * (0.5 + quality);
      this.gpu.spawn({
        kind: Kind.Chispa, x: at.x, y: at.y, z: at.z,
        vx: (dir.x / d + (Math.random() - 0.5) * 1.5) * sp, vy: (dir.y / d + (Math.random() - 0.3) * 1.5) * sp, vz: (dir.z / d + (Math.random() - 0.5) * 1.5) * sp,
        life: 0.1 + Math.random() * 0.24, size: 0.0018 + Math.random() * 0.0022, drag: 4.2, grav: 7,
        r: 1, g: 0.85, b: 0.6, a: 0.5 + quality * 0.5,
      });
    }
    // Astillas del palo.
    for (let i = 0; i < this.count(3 + quality * 8); i++) {
      this.gpu.spawn({
        kind: Kind.Papel, x: at.x, y: at.y, z: at.z,
        vx: (Math.random() - 0.5) * 3, vy: 0.6 + Math.random() * 2.4, vz: (Math.random() - 0.7) * 3,
        life: 0.8 + Math.random() * 0.5, size: 0.004 + Math.random() * 0.007, drag: 1.4, grav: 8, r: 0.62, g: 0.42, b: 0.2, a: 1, spin: 26,
      });
    }
    this.gpu.spawn({ kind: Kind.Destello, x: at.x, y: at.y, z: at.z, life: 0.09, size: 0.05 + quality * 0.11, grow: 1.6, r: 1, g: 0.86, b: 0.6, a: 0.45 + quality * 0.45 });
  }

  /** Golpe contra la gavera o una pared: polvo fino del color de lo golpeado. */
  puff(at: { x: number; y: number; z: number }, color: [number, number, number] = [0.6, 0.56, 0.5], strength = 1): void {
    const n = this.count(12 * strength);
    for (let i = 0; i < n; i++) {
      this.gpu.spawn({
        kind: Kind.Polvo, x: at.x, y: at.y, z: at.z,
        vx: (Math.random() - 0.5) * 2, vy: (Math.random() - 0.2) * 1.5, vz: (Math.random() - 0.5) * 2,
        life: 0.4 + Math.random() * 0.6, size: 0.025 + Math.random() * 0.04, grow: 2.6, drag: 3.6, grav: 0.3,
        r: color[0] * 0.7, g: color[1] * 0.7, b: color[2] * 0.7, a: 0.34, spin: (Math.random() - 0.5) * 2,
      });
    }
  }

  /** Papelillo del jonron: sale de las azoteas y cae despacio sobre la calle. */
  confetti(at: { x: number; y: number; z: number }, spread = 3, n = 150): void {
    const k = this.count(n);
    for (let i = 0; i < k; i++) {
      const c = PAPELILLO[i % PAPELILLO.length];
      this.gpu.spawn({
        kind: Kind.Papel,
        x: at.x + (Math.random() - 0.5) * spread, y: at.y + Math.random() * 0.8, z: at.z + (Math.random() - 0.5) * spread,
        vx: (Math.random() - 0.5) * 2.4, vy: 1.2 + Math.random() * 3.4, vz: (Math.random() - 0.5) * 2.4,
        life: 3.6 + Math.random() * 2.6, size: 0.011 + Math.random() * 0.008, drag: 2.1, grav: 2.4,
        r: c[0], g: c[1], b: c[2], a: 1, spin: 5 + Math.random() * 9,
      });
    }
  }

  /** Lo que salta alrededor de la columna de crudo cuando revienta el pozo: gotas sueltas y neblina. */
  chorro(p: { x: number; y: number; z: number }, espera = CHORRO.espera): void {
    this.pozos.push({ p: new THREE.Vector3(p.x, p.y, p.z), t: -espera, v: velocidadPara(CHORRO.alto), resto: 0, humo: 0 });
  }

  private brota(o: Brote, dt: number): void {
    const antes = o.t;
    o.t += dt;
    if (o.t <= 0) return;
    if (antes <= 0) {
      // El primer golpe: tierra, vapor y pedazos.
      this.dust({ x: o.p.x, y: o.p.y - 0.6, z: o.p.z }, 1.6);
      this.puff(o.p, [0.5, 0.46, 0.4], 2.2);
    }
    const q = presion(o.t, CHORRO.dura);
    if (q <= 0.05) return;
    const g = 9.8;
    const k = 0.34;
    const v0 = o.v * q;
    o.resto += dt * 190 * Math.min(1.25, this.amount) * (0.25 + 0.75 * q);
    while (o.resto >= 1) {
      o.resto -= 1;
      const a = Math.random() * Math.PI * 2;
      const vy = v0 * (0.66 + 0.4 * Math.sqrt(Math.random()));
      const h = vy * (0.05 + 0.13 * Math.random() ** 1.5);
      const vx = Math.cos(a) * h + 0.3;
      const vz = Math.sin(a) * h;
      const alcance = (t: number): number => (1 - Math.exp(-k * t)) / k;
      let cae = tiempoDeCaida(o.p.y, vy, k, g, 0);
      const piso = this.suelo(o.p.x + vx * alcance(cae), o.p.z + vz * alcance(cae));
      if (piso > 0.01) cae = tiempoDeCaida(o.p.y, vy, k, g, piso);
      const c = 0.7 + Math.random() * 0.6;
      this.gpu.spawn({
        kind: Kind.Gota, x: o.p.x + Math.cos(a) * 0.05, y: o.p.y, z: o.p.z + Math.sin(a) * 0.05,
        vx, vy, vz, life: cae + 1.6 + Math.random() * 1.6, size: 0.016 + Math.random() ** 2 * 0.036, drag: k, grav: g,
        r: 0.02 * c, g: 0.0145 * c, b: 0.01 * c, a: 0.96, cae,
      });
    }
    // La neblina: lo que se vuelve polvo de crudo y se lo lleva la brisa.
    o.humo += dt * 54 * Math.min(1.2, this.amount) * (0.3 + 0.7 * q);
    while (o.humo >= 1) {
      o.humo -= 1;
      const vy = v0 * (0.45 + Math.random() * 0.58);
      const s = Math.random();
      this.gpu.spawn({
        kind: Kind.Polvo, x: o.p.x + (Math.random() - 0.5) * 0.2, y: o.p.y + Math.random() * 0.5, z: o.p.z + (Math.random() - 0.5) * 0.2,
        vx: (Math.random() - 0.5) * vy * 0.16 + 0.55, vy, vz: (Math.random() - 0.5) * vy * 0.16,
        life: 1.7 + Math.random() * 1.7, size: 0.26 + s * 0.26, grow: 2.2, drag: 0.7, grav: 6.4,
        r: 0.085, g: 0.06, b: 0.04, a: 0.5 + Math.random() * 0.35, spin: (Math.random() - 0.5) * 1.6,
      });
    }
  }

  /** Un instante del palo en pleno swing: deja el barrido que ve el ojo. */
  batSweep(knob: { x: number; y: number; z: number }, dir: { x: number; y: number; z: number }, len: number): void {
    this.sweep.push({
      a: new THREE.Vector3(knob.x + dir.x * len * 0.4, knob.y + dir.y * len * 0.4, knob.z + dir.z * len * 0.4),
      b: new THREE.Vector3(knob.x + dir.x * len, knob.y + dir.y * len, knob.z + dir.z * len),
      t: this.time,
    });
    if (this.sweep.length > 40) this.sweep.shift();
  }

  /** Corte de escena: no queda nada en el aire de lo anterior. */
  limpia(): void {
    this.gpu.borra();
    this.pozos.length = 0;
    this.sweep.length = 0;
    this.trail.length = 0;
    this.trailOn = false;
    this.setMarker(null);
  }

  trailStart(color: number): void {
    this.trail.length = 0;
    this.trailColor.setHex(color);
    this.trailOn = true;
  }

  trailStop(): void {
    this.trailOn = false;
  }

  /** Un punto mas de la estela. `v` son los metros por segundo que lleva la chapa. */
  trailPoint(p: { x: number; y: number; z: number }, v: number): void {
    if (!this.trailOn) return;
    const last = this.trail[this.trail.length - 1];
    if (last && last.p.distanceToSquared(p as THREE.Vector3) < 0.0009) return;
    this.trail.push({ p: new THREE.Vector3(p.x, p.y, p.z), t: this.time, k: Math.min(1, Math.max(0, (v - 3) / 11)) });
    if (this.trail.length > 60) this.trail.shift();
  }

  setMarker(p: { x: number; z: number } | null, alpha = 1): void {
    if (!p) {
      this.marker.visible = false;
      return;
    }
    this.marker.visible = true;
    this.marker.position.set(p.x, 0.012, p.z);
    this.markerMat.opacity = alpha;
  }

  update(dt: number, wallDt: number, cam: THREE.Camera): void {
    this.time += dt;
    for (const o of this.pozos) this.brota(o, dt);
    if (this.pozos.length) this.pozos = this.pozos.filter((o) => o.t < CHORRO.dura);
    if (wallDt > 0) this.gpu.obtura.value += (Math.min(1, Math.max(0.24, dt / wallDt)) - this.gpu.obtura.value) * Math.min(1, wallDt * 20);
    this.gpu.update(dt, wallDt);
    const cp = cam.position;

    // Estela: cinta que mira a la camara.
    this.ribbon.begin();
    const dura = ESTELA * this.estela;
    while (this.trail.length && this.time - this.trail[0].t > dura) this.trail.shift();
    const n = this.trail.length;
    if (n > 2) {
      const c = this.trailColor;
      let prevL: THREE.Vector3 | null = null;
      let prevR: THREE.Vector3 | null = null;
      let prevA = 0;
      for (let i = 0; i < n; i++) {
        const { p, t, k } = this.trail[i];
        const q = this.trail[Math.min(n - 1, i + 1)].p;
        const o = this.trail[Math.max(0, i - 1)].p;
        const tan = q.clone().sub(o);
        const view = p.clone().sub(cp);
        const side = tan.cross(view).normalize();
        const f = Math.max(0, 1 - (this.time - t) / dura);
        const d = view.length();
        const w = (0.006 + 0.016 * f) * Math.max(0.2, Math.min(0.75, d * 0.24), d * 0.17);
        const L = p.clone().addScaledVector(side, w);
        const R = p.clone().addScaledVector(side, -w);
        const a = f * f * (0.45 + 0.55 * this.estela) * k;
        if (prevL && prevR) this.ribbon.strip(prevL, prevR, R, L, c.r, c.g, c.b, prevA, a, 0);
        prevL = L;
        prevR = R;
        prevA = a;
      }
    }
    // Barrido del palo: mas denso en la punta y se apaga en centesimas.
    while (this.sweep.length && this.time - this.sweep[0].t > 0.07) this.sweep.shift();
    for (let i = 1; i < this.sweep.length; i++) {
      const o = this.sweep[i - 1];
      const q = this.sweep[i];
      const a0 = Math.pow(1 - (this.time - o.t) / 0.07, 2) * 0.3 * this.barrido;
      const a1 = Math.pow(1 - (this.time - q.t) / 0.07, 2) * 0.3 * this.barrido;
      this.ribbon.strip(o.a, o.b, q.b, q.a, 0.95, 0.78, 0.5, Math.max(0, a0), Math.max(0, a1), 1);
    }
    this.ribbon.end();
    if (this.marker.visible) this.marker.rotation.z += dt * 1.4;
  }
}
