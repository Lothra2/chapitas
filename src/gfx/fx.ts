// Lo que se mueve en el aire: la estela de la chapa, el polvo, las chispas del
// golpe y las motas que flotan a contraluz. Todo en un par de mallas que se
// rehacen por cuadro, para no pagar una llamada de dibujo por particula.

import * as THREE from 'three/webgpu';
import { attribute, texture, uv, vec4 } from 'three/tsl';

type Node = any;

function softDot(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d')!;
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, 'rgba(255,255,255,1)');
  gr.addColorStop(0.4, 'rgba(255,255,255,0.5)');
  gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

interface P {
  p: THREE.Vector3;
  v: THREE.Vector3;
  life: number;
  max: number;
  size: number;
  grow: number;
  r: number;
  g: number;
  b: number;
  a: number;
  drag: number;
  grav: number;
  add: boolean;
}

class QuadBatch {
  readonly mesh: THREE.Mesh;
  private pos: Float32Array;
  private col: Float32Array;
  private geo: THREE.BufferGeometry;
  private n = 0;
  constructor(readonly max: number, additive: boolean, tex: THREE.Texture) {
    this.pos = new Float32Array(max * 4 * 3);
    this.col = new Float32Array(max * 4 * 4);
    const uvs = new Float32Array(max * 4 * 2);
    const idx = new Uint16Array(max * 6);
    for (let i = 0; i < max; i++) {
      uvs.set([0, 0, 1, 0, 1, 1, 0, 1], i * 8);
      const k = i * 4;
      idx.set([k, k + 1, k + 2, k, k + 2, k + 3], i * 6);
    }
    this.geo = new THREE.BufferGeometry();
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('color', new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.geo.setIndex(new THREE.BufferAttribute(idx, 1));
    const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const c: Node = attribute('color', 'vec4');
    const t: Node = texture(tex, uv());
    (mat as any).colorNode = vec4(c.rgb.mul(t.rgb), c.a.mul(t.a));
    if (additive) mat.blending = THREE.AdditiveBlending;
    mat.fog = !additive;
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
  strip(a0: THREE.Vector3, a1: THREE.Vector3, b1: THREE.Vector3, b0: THREE.Vector3, r: number, g: number, b: number, alA: number, alB: number): void {
    if (this.n >= this.max) return;
    const o = this.n * 12;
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
    (this.geo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.geo.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
  }
}

export class Fx {
  readonly group = new THREE.Group();
  private soft: QuadBatch;
  private glow: QuadBatch;
  private ribbon: QuadBatch;
  private ps: P[] = [];
  private trail: THREE.Vector3[] = [];
  private trailColor = new THREE.Color(1, 0.9, 0.6);
  private trailOn = false;
  private trailFade = 0;
  private motes: { p: THREE.Vector3; ph: number; s: number }[] = [];
  private time = 0;
  /** Marca en el piso donde va a caer la chapa. */
  readonly marker: THREE.Mesh;
  private markerMat: THREE.MeshBasicNodeMaterial;

  constructor(private amount: number) {
    const dot = softDot();
    const white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    white.needsUpdate = true;
    white.colorSpace = THREE.SRGBColorSpace;
    this.soft = new QuadBatch(220, false, dot);
    this.glow = new QuadBatch(200, true, dot);
    this.ribbon = new QuadBatch(90, true, white);
    this.group.add(this.soft.mesh, this.glow.mesh, this.ribbon.mesh);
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
    this.markerMat.polygonOffset = true;
    this.markerMat.polygonOffsetFactor = -6;
    this.marker = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), this.markerMat);
    this.marker.rotation.x = -Math.PI / 2;
    this.marker.visible = false;
    this.marker.renderOrder = 6;
    this.group.add(this.marker);

    // Motas a contraluz alrededor de la zona de juego.
    const n = Math.round(70 * amount);
    for (let i = 0; i < n; i++) {
      this.motes.push({
        p: new THREE.Vector3((Math.random() - 0.5) * 7, 0.3 + Math.random() * 3.6, 5 - Math.random() * 24),
        ph: Math.random() * 20,
        s: 0.006 + Math.random() * 0.012,
      });
    }
  }

  private spawn(p: Partial<P> & { p: THREE.Vector3; v: THREE.Vector3 }): void {
    if (this.ps.length > 380) this.ps.shift();
    this.ps.push({ life: 0, max: 1, size: 0.05, grow: 0, r: 1, g: 1, b: 1, a: 1, drag: 1, grav: 0, add: false, ...p } as P);
  }

  /** Polvo del asfalto cuando la chapa pica o alguien frena. */
  dust(at: { x: number; y: number; z: number }, strength = 1): void {
    const n = Math.round((5 + strength * 7) * this.amount);
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2;
      const s = (0.3 + Math.random() * 0.9) * strength;
      this.spawn({
        p: new THREE.Vector3(at.x, at.y + 0.02, at.z),
        v: new THREE.Vector3(Math.cos(a) * s, 0.25 + Math.random() * 0.7 * strength, Math.sin(a) * s),
        max: 0.7 + Math.random() * 0.7,
        size: 0.035 + Math.random() * 0.05,
        grow: 0.22,
        r: 0.72, g: 0.62, b: 0.5, a: 0.34,
        drag: 2.6,
        grav: -0.2,
      });
    }
  }

  /** Chispazo del palo contra la chapa. */
  spark(at: { x: number; y: number; z: number }, dir: { x: number; y: number; z: number }, quality: number): void {
    const n = Math.round((10 + quality * 26) * this.amount);
    for (let i = 0; i < n; i++) {
      const v = new THREE.Vector3(dir.x + (Math.random() - 0.5) * 1.3, dir.y + (Math.random() - 0.5) * 1.3, dir.z + (Math.random() - 0.5) * 1.3)
        .normalize()
        .multiplyScalar(2 + Math.random() * 7 * (0.5 + quality));
      this.spawn({
        p: new THREE.Vector3(at.x, at.y, at.z),
        v,
        max: 0.16 + Math.random() * 0.3,
        size: 0.012 + Math.random() * 0.02,
        r: 1.0, g: 0.78, b: 0.35, a: 1.6,
        drag: 3.5,
        grav: 5,
        add: true,
      });
    }
    this.spawn({ p: new THREE.Vector3(at.x, at.y, at.z), v: new THREE.Vector3(), max: 0.12, size: 0.16 + quality * 0.3, grow: 2.5, r: 1, g: 0.9, b: 0.65, a: 1.4, add: true });
  }

  /** Golpe contra la gavera o una pared: un anillo de polvo fino. */
  puff(at: { x: number; y: number; z: number }, color: [number, number, number] = [0.9, 0.86, 0.78], strength = 1): void {
    const n = Math.round(9 * this.amount * strength);
    for (let i = 0; i < n; i++) {
      this.spawn({
        p: new THREE.Vector3(at.x, at.y, at.z),
        v: new THREE.Vector3((Math.random() - 0.5) * 1.6, (Math.random() - 0.2) * 1.3, (Math.random() - 0.5) * 1.6),
        max: 0.4 + Math.random() * 0.4,
        size: 0.03 + Math.random() * 0.03,
        grow: 0.3,
        r: color[0], g: color[1], b: color[2], a: 0.4,
        drag: 3,
        grav: 0.6,
      });
    }
  }

  trailStart(color: number): void {
    this.trail.length = 0;
    this.trailColor.setHex(color);
    this.trailOn = true;
    this.trailFade = 1;
  }

  trailStop(): void {
    this.trailOn = false;
  }

  trailPoint(p: { x: number; y: number; z: number }): void {
    if (!this.trailOn) return;
    const last = this.trail[this.trail.length - 1];
    if (last && last.distanceToSquared(p as THREE.Vector3) < 0.0009) return;
    this.trail.push(new THREE.Vector3(p.x, p.y, p.z));
    if (this.trail.length > 44) this.trail.shift();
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

  update(dt: number, cam: THREE.Camera, sunDir: THREE.Vector3): void {
    this.time += dt;
    const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
    const up = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
    this.soft.begin();
    this.glow.begin();
    for (let i = this.ps.length - 1; i >= 0; i--) {
      const p = this.ps[i];
      p.life += dt;
      if (p.life >= p.max) {
        this.ps.splice(i, 1);
        continue;
      }
      const k = Math.exp(-p.drag * dt);
      p.v.multiplyScalar(k);
      p.v.y -= p.grav * dt;
      p.p.addScaledVector(p.v, dt);
      if (p.p.y < 0.01) {
        p.p.y = 0.01;
        p.v.y = Math.abs(p.v.y) * 0.3;
      }
      const t = p.life / p.max;
      const a = p.a * (1 - t) * Math.min(1, t * 12);
      const s = p.size * (1 + p.grow * p.life * 4);
      (p.add ? this.glow : this.soft).quad(p.p, right, up, s, p.r, p.g, p.b, a);
    }
    // Motas: derivan despacio y brillan mas cuando quedan entre la camara y el sol.
    const cp = cam.position;
    const tmp = new THREE.Vector3();
    for (const m of this.motes) {
      m.ph += dt;
      tmp.set(m.p.x + Math.sin(m.ph * 0.31) * 0.25, m.p.y + Math.sin(m.ph * 0.23 + 1) * 0.18, m.p.z + Math.cos(m.ph * 0.19) * 0.25);
      const to = tmp.clone().sub(cp);
      const d = to.length();
      if (d < 0.6) continue;
      const back = Math.max(0, to.normalize().dot(sunDir));
      const a = (0.1 + Math.pow(back, 4) * 0.9) * Math.min(1, 6 / d) * (0.6 + 0.4 * Math.sin(m.ph * 2.3));
      this.glow.quad(tmp, right, up, m.s, 1.0, 0.82, 0.55, a * 0.5);
    }
    this.soft.end();
    this.glow.end();

    // Estela: cinta que mira a la camara.
    this.ribbon.begin();
    if (!this.trailOn) this.trailFade = Math.max(0, this.trailFade - dt * 2.2);
    const n = this.trail.length;
    if (n > 2 && this.trailFade > 0.01) {
      const c = this.trailColor;
      let prevL: THREE.Vector3 | null = null;
      let prevR: THREE.Vector3 | null = null;
      let prevA = 0;
      for (let i = 0; i < n; i++) {
        const p = this.trail[i];
        const q = this.trail[Math.min(n - 1, i + 1)];
        const o = this.trail[Math.max(0, i - 1)];
        const tan = q.clone().sub(o);
        const view = p.clone().sub(cp);
        const side = tan.cross(view).normalize();
        const f = i / (n - 1);
        const d = view.length();
        const w = (0.004 + 0.011 * f) * Math.max(1, d * 0.16);
        const L = p.clone().addScaledVector(side, w);
        const R = p.clone().addScaledVector(side, -w);
        const a = f * f * 0.85 * this.trailFade;
        if (prevL && prevR) this.ribbon.strip(prevL, prevR, R, L, c.r, c.g, c.b, prevA, a);
        prevL = L;
        prevR = R;
        prevA = a;
      }
    }
    this.ribbon.end();
    if (this.marker.visible) this.marker.rotation.z += dt * 1.4;
  }
}
