// Particulas en la tarjeta grafica. El procesador solo anota donde y cuando
// nace cada una; el movimiento (arrastre, gravedad, giro, viento) se resuelve
// en el vertice con la solucion exacta de la caida con roce, asi que mil
// particulas cuestan lo mismo que diez para el telefono.

import * as THREE from 'three/webgpu';
import {
  Fn,
  attribute,
  uniform,
  varying,
  float,
  vec2,
  vec3,
  vec4,
  exp,
  sin,
  cos,
  max,
  min,
  mix,
  abs,
  dot,
  cross,
  normalize,
  length,
  select,
  smoothstep,
  fract,
  positionGeometry,
  cameraWorldMatrix,
  cameraPosition,
  lightShadowMatrix,
  texture,
} from 'three/tsl';
import type { Air } from './air';
import { cameraMotionOnly } from './motion';

type Node = any;

/** Humo de polvo, chispa, papel o hoja, destello, gota de petroleo. */
export const enum Kind {
  Polvo = 0,
  Chispa = 1,
  Papel = 2,
  Destello = 3,
  Gota = 4,
}

export interface Spawn {
  kind: Kind;
  x: number;
  y: number;
  z: number;
  vx?: number;
  vy?: number;
  vz?: number;
  life: number;
  size: number;
  grow?: number;
  drag?: number;
  grav?: number;
  r: number;
  g: number;
  b: number;
  a: number;
  spin?: number;
  /** Segundos que tarda en llegar al piso: ahi se queda pegada como una mancha. */
  cae?: number;
}

/** Cuanto tarda en bajar hasta `piso` algo que sube con roce: la misma cuenta que hace el vertice. */
export function tiempoDeCaida(y0: number, vy: number, k: number, g: number, piso: number): number {
  const vt = -g / k;
  let t = (vy + Math.sqrt(vy * vy + 2 * g * Math.max(0, y0 - piso))) / g;
  for (let i = 0; i < 6; i++) {
    const e = Math.exp(-k * t);
    const y = y0 + vt * t + ((vy - vt) * (1 - e)) / k - piso;
    const v = vt + (vy - vt) * e;
    if (Math.abs(v) < 1e-3) break;
    t = Math.max(0.01, t - y / v);
  }
  return t;
}

function quadGeometry(n: number): THREE.InstancedBufferGeometry {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.instanceCount = n;
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
  return g;
}

/** Ruido suave que se repite, para que el polvo no sea un circulo perfecto. */
function puffTexture(): THREE.CanvasTexture {
  const S = 128;
  const c = document.createElement('canvas');
  c.width = c.height = S;
  const g = c.getContext('2d')!;
  g.fillStyle = '#000';
  g.fillRect(0, 0, S, S);
  g.globalCompositeOperation = 'lighter';
  let s = 9;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < 90; i++) {
    const r = 6 + rnd() * 22;
    const x = rnd() * S;
    const y = rnd() * S;
    for (const [ox, oy] of [[0, 0], [S, 0], [-S, 0], [0, S], [0, -S]]) {
      const gr = g.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, r);
      const a = 0.1 + rnd() * 0.12;
      gr.addColorStop(0, `rgba(255,255,255,${a})`);
      gr.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = gr;
      g.fillRect(0, 0, S, S);
    }
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}

/** Mezcla con el color ya multiplicado: el mismo dibujo sirve para sumar luz o para tapar. */
function premultiplied(m: THREE.NodeMaterial): void {
  m.transparent = true;
  m.depthWrite = false;
  m.fog = false;
  m.blending = THREE.CustomBlending;
  m.blendEquation = THREE.AddEquation;
  m.blendSrc = THREE.OneFactor;
  m.blendDst = THREE.OneMinusSrcAlphaFactor;
  m.blendSrcAlpha = THREE.OneFactor;
  m.blendDstAlpha = THREE.OneMinusSrcAlphaFactor;
  m.side = THREE.DoubleSide;
  cameraMotionOnly(m);
}

const camAxis = (i: number): Node => (cameraWorldMatrix as Node).element(i).xyz;
/** Los tipos de TSL se enredan con vec3 armados por partes. */
const unit = (v: Node): Node => normalize(v as any) as Node;
const camRight = (): Node => camAxis(0);
const camUp = (): Node => camAxis(1);

export class Particles {
  readonly group = new THREE.Group();
  private readonly cap: number;
  private A: THREE.InstancedBufferAttribute;
  private B: THREE.InstancedBufferAttribute;
  private C: THREE.InstancedBufferAttribute;
  private D: THREE.InstancedBufferAttribute;
  private E: THREE.InstancedBufferAttribute;
  private head = 0;
  private dirtyFrom = -1;
  private dirtyTo = -1;
  private now: Node = uniform(0);
  /** Reloj aparte para lo que siempre flota: no se congela con la camara lenta. */
  private wall: Node = uniform(0);
  /** Cuanto se estira una chispa: en camara lenta la foto dura menos y salen cortas. */
  readonly obtura: { value: number } = uniform(1) as Node;
  private motes: THREE.Mesh | null = null;
  private polillas: THREE.Mesh | null = null;

  constructor(private air: Air, private clave: THREE.DirectionalLight | THREE.SpotLight, readonly amount: number) {
    this.cap = Math.max(192, Math.round(1100 * amount));
    const geo = quadGeometry(this.cap);
    const mk = (name: string): THREE.InstancedBufferAttribute => {
      const a = new THREE.InstancedBufferAttribute(new Float32Array(this.cap * 4), 4);
      a.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute(name, a);
      return a;
    };
    this.A = mk('iA');
    this.B = mk('iB');
    this.C = mk('iC');
    this.D = mk('iD');
    this.E = mk('iE');
    for (let i = 0; i < this.cap; i++) (this.A.array as Float32Array)[i * 4 + 3] = -1e6;
    const mesh = new THREE.Mesh(geo, this.burstMaterial());
    mesh.frustumCulled = false;
    mesh.renderOrder = 11;
    mesh.name = 'particulas';
    this.group.add(mesh);
    this.group.name = 'particulas_gpu';
    if (amount >= 0.5) this.buildMotes(Math.round(760 * amount));
    this.buildLeaves(Math.round(26 * Math.min(1, amount + 0.2)));
  }

  private burstMaterial(): THREE.NodeMaterial {
    const m = new THREE.MeshBasicNodeMaterial();
    premultiplied(m);
    const iA: Node = attribute('iA', 'vec4');
    const iB: Node = attribute('iB', 'vec4');
    const iC: Node = attribute('iC', 'vec4');
    const iD: Node = attribute('iD', 'vec4');
    const iE: Node = attribute('iE', 'vec4');
    const corner: Node = positionGeometry.xy;
    // El fogonazo es luz: dura lo mismo aunque el mundo vaya lento.
    const t: Node = select(abs(iE.x.sub(3)).lessThan(0.5), this.wall.sub(iE.w), this.now.sub(iA.w));
    const u: Node = t.div(max(iB.w, 0.001));
    const alive: Node = u.greaterThanEqual(0).and(u.lessThan(1));
    const vN: Node = varying(vec3(0, 1, 0), 'pN');
    // La luz directa se resuelve en el vertice: son motas de centimetros.
    const vE: Node = varying(vec3(0), 'pLuz');
    const vL: Node = varying(vec3(0, 1, 0), 'pDe');
    // La gota que ya cayo es una mancha en el piso.
    const vC: Node = varying(float(0), 'pCayo');

    m.positionNode = Fn(() => {
      const k: Node = max(iC.z, 0.05).toVar();
      const g: Node = vec3(0, iC.w.negate(), 0);
      const vt: Node = g.div(k).toVar();
      const tv: Node = select(iE.w.greaterThan(0), min(t, iE.w), t).toVar();
      const e: Node = exp(k.mul(tv).negate()).toVar();
      const v0: Node = iB.xyz.sub(vt).toVar();
      const p: Node = iA.xyz.add(vt.mul(tv)).add(v0.mul(float(1).sub(e)).div(k)).toVar();
      const v: Node = vt.add(v0.mul(e)).toVar();
      const kind: Node = iE.x;
      const seed: Node = iE.y;
      const size: Node = iC.x.mul(float(1).add(iC.y.mul(t))).toVar();
      const paper: Node = abs(kind.sub(2)).lessThan(0.5);
      const gota: Node = kind.greaterThan(3.5);
      const spark: Node = abs(kind.sub(1)).lessThan(0.5).or(gota);
      const cayo: Node = gota.and(t.greaterThan(iE.w)).toVar();
      vC.assign(select(cayo, float(1), float(0)));
      // El papel revolotea y se posa.
      const flut: Node = vec3(sin(t.mul(5.1).add(seed.mul(40))), 0, cos(t.mul(4.3).add(seed.mul(71)))).mul(0.09).mul(min(t, 1));
      p.assign(select(paper, p.add(flut), p));
      const floorY: Node = select(paper, float(0.012).add(seed.mul(0.01)), select(gota, float(0.01), size.mul(0.3)));
      const landed: Node = p.y.lessThan(floorY);
      p.y.assign(max(p.y, floorY));
      const R: Node = camRight().toVar();
      const U: Node = camUp().toVar();
      // Chispa: se estira en la direccion en que vuela, como en una foto.
      const F: Node = cross(R, U).toVar();
      const vs: Node = v.sub(F.mul(dot(v, F))).toVar();
      const sl: Node = length(vs).toVar();
      const dirS: Node = select(sl.greaterThan(0.05), vs.div(max(sl, 0.001)), U).toVar();
      const sideS: Node = unit(cross(dirS, F));
      const spA: Node = sideS.mul(corner.x.mul(size)).add(dirS.mul(corner.y.mul(size.add(sl.mul(select(gota, float(0.021), float(0.014))).mul(this.obtura as Node)))));
      // La mancha se abre de golpe y no crece mas.
      const abre: Node = size.mul(min(t.sub(iE.w).mul(16), 1).mul(2.4).add(1.6)).mul(seed.mul(0.8).add(0.7));
      const charco: Node = vec3(corner.x.mul(abre), seed.mul(0.012).add(0.008), corner.y.mul(abre).mul(-1));
      // Papel: un cuadrito que da vueltas en tres ejes.
      const ang: Node = select(landed, seed.mul(6.28), iE.z.mul(t).add(seed.mul(6.28))).toVar();
      const ax: Node = select(landed, vec3(cos(ang), 0, sin(ang)), unit(vec3(cos(ang), sin(ang.mul(1.31)).mul(0.8), sin(ang)))).toVar();
      const ay: Node = select(landed, vec3(sin(ang).negate(), 0, cos(ang)), unit(cross(ax, vec3(0.31, 0.9, 0.29)))).toVar();
      const pp: Node = ax.mul(corner.x.mul(size)).add(ay.mul(corner.y.mul(size.mul(1.5))));
      // Polvo: placa que mira a la camara, con su giro propio.
      const ca: Node = cos(seed.mul(6.28).add(t.mul(iE.z)));
      const sa: Node = sin(seed.mul(6.28).add(t.mul(iE.z)));
      const c2: Node = vec2(corner.x.mul(ca).sub(corner.y.mul(sa)), corner.x.mul(sa).add(corner.y.mul(ca)));
      const du: Node = R.mul(c2.x.mul(size)).add(U.mul(c2.y.mul(size)));
      vN.assign(cross(ax, ay));
      const luz = this.air.directa(p);
      vE.assign(luz.E);
      vL.assign(luz.L);
      const off: Node = select(paper, pp, select(cayo, charco, select(spark, spA, du)));
      return select(alive, p.add(off), vec3(0, -1000, 0));
    })();

    const tex = puffTexture();
    const vA: Node = varying(iE, 'pE');
    const vD: Node = varying(iD, 'pD');
    const vU: Node = varying(u, 'pU');
    const vQ: Node = varying(corner, 'pQ');
    const air = this.air;
    m.outputNode = Fn(() => {
      const r: Node = length(vQ).toVar();
      const kind: Node = vA.x;
      const amb: Node = air.sky.mul(0.9);
      const sunL: Node = vE.mul(0.3183);
      // Polvo: borde comido por el ruido y mas transparente al envejecer.
      const n: Node = texture(tex, vQ.mul(0.32).add(vec2(vA.y.mul(7.1), vA.y.mul(3.3)))).r;
      const body: Node = smoothstep(1.0, 0.15, r.add(float(0.5).sub(n).mul(0.9)).add(vU.mul(0.25)));
      const aP: Node = body.mul(vD.w).mul(float(1).sub(vU).pow(1.4)).mul(smoothstep(0, 0.06, vU));
      const cP: Node = vD.xyz.mul(amb.add(sunL.mul(0.55)));
      const outP: Node = vec4(cP.mul(aP), aP);
      // Chispa: del blanco al rojo mientras se enfria.
      const hot: Node = mix(vec3(1, 0.74, 0.34), vec3(1, 0.24, 0.04), smoothstep(0, 0.8, vU));
      const aS: Node = smoothstep(1, 0.1, abs(vQ.x)).mul(smoothstep(1, 0.3, abs(vQ.y))).mul(float(1).sub(vU)).mul(vD.w);
      const outS: Node = vec4(hot.mul(vD.xyz).mul(aS).mul(6.5), 0);
      // Papel: mate, por los dos lados, con algo de luz que lo atraviesa.
      const nl: Node = dot(unit(vN), unit(vL));
      const lamb: Node = max(nl, 0).add(max(nl.negate(), 0).mul(0.55));
      const aL: Node = float(1).sub(smoothstep(0.86, 1, vU)).mul(vD.w);
      const outL: Node = vec4(vD.xyz.mul(amb.add(sunL.mul(lamb))).mul(aL), aL);
      // Destello redondo.
      const fl: Node = exp(r.mul(r).mul(-4.5)).mul(float(1).sub(vU).pow(2)).mul(vD.w).mul(smoothstep(1, 0.7, r));
      const outF: Node = vec4(vD.xyz.mul(fl).mul(5), 0);
      // Petroleo: negro, pero con brillo de cosa mojada. En el aire es una hebra y en el piso un charquito.
      const lomo: Node = smoothstep(0.34, 0.0, abs(vQ.x.add(0.26)));
      const hebra: Node = smoothstep(1, 0.45, abs(vQ.x)).mul(smoothstep(1, 0.25, abs(vQ.y)));
      const mancha: Node = smoothstep(0.98, 0.84, r.add(n.sub(0.5).mul(0.75)));
      const enPiso: Node = vC.greaterThan(0.5);
      const aG: Node = select(enPiso, mancha, hebra).mul(vD.w).mul(float(1).sub(smoothstep(0.8, 1, vU)));
      const moja: Node = select(enPiso, float(0.35), lomo);
      const cG: Node = vD.xyz.mul(amb.add(sunL.mul(0.6))).add(amb.mul(0.085).add(sunL.mul(0.11)).mul(moja));
      const outG: Node = vec4(cG.mul(aG), aG);
      const isP: Node = kind.lessThan(0.5);
      const isS: Node = kind.lessThan(1.5);
      const isL: Node = kind.lessThan(2.5);
      const isF: Node = kind.lessThan(3.5);
      return select(isP, outP, select(isS, outS, select(isL, outL, select(isF, outF, outG))));
    })();
    return m;
  }

  /** Motas de polvo: solo brillan donde de verdad pega el sol. */
  private buildMotes(n: number): void {
    const geo = quadGeometry(n);
    const seeds = new Float32Array(n * 4);
    for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
    geo.setAttribute('iS', new THREE.InstancedBufferAttribute(seeds, 4));
    const m = new THREE.MeshBasicNodeMaterial();
    premultiplied(m);
    const s: Node = attribute('iS', 'vec4');
    const box = vec3(9, 4.6, 17);
    const T: Node = this.wall;
    const centre: Node = varying(vec3(0), 'mC');
    const fade: Node = varying(float(0), 'mF');
    const q: Node = varying(positionGeometry.xy, 'mQ');
    m.positionNode = Fn(() => {
      const drift: Node = vec3(0.045, -0.012, 0.03).mul(T).mul(s.w.add(0.5));
      const wob: Node = vec3(sin(T.mul(0.37).add(s.x.mul(40))), sin(T.mul(0.29).add(s.y.mul(50))), cos(T.mul(0.33).add(s.z.mul(60)))).mul(0.16);
      // La caja de motas va siempre alrededor de la camara, sin que se note.
      const eye: Node = cameraPosition.add(camAxis(2).mul(-6.5));
      const p: Node = eye.add(fract(s.xyz.add(drift.sub(eye).div(box))).sub(0.5).mul(box)).add(wob).toVar();
      const d: Node = length(p.sub(cameraPosition)).toVar();
      centre.assign(p);
      const tw: Node = sin(T.mul(s.w.mul(2.2).add(0.8)).add(s.x.mul(80))).mul(0.4).add(0.6);
      // Las que pasan pegadas al lente salen grandes y tenues, fuera de foco.
      const near: Node = smoothstep(2.6, 0.5, d);
      fade.assign(tw.mul(smoothstep(0.35, 0.9, d)).mul(smoothstep(14, 7, d)).mul(mix(float(0.5), float(0.03), near)).mul(smoothstep(0.0, 0.12, p.y)));
      const size: Node = float(0.0022).add(s.w.mul(0.0032)).mul(d.mul(0.16).add(1)).add(near.mul(0.005));
      return p.add(camRight().mul(positionGeometry.x.mul(size))).add(camUp().mul(positionGeometry.y.mul(size)));
    })();
    const air = this.air;
    const clave = this.clave;
    m.outputNode = Fn(() => {
      const map: any = (clave.shadow as any).map;
      let lit: Node = float(0.6);
      if (map?.depthTexture) {
        const h: Node = lightShadowMatrix(clave).mul(vec4(centre, 1)).toVar();
        const sc: Node = h.xyz.div(max(h.w, 1e-4)).toVar();
        lit = texture(map.depthTexture, vec2(sc.x, sc.y.oneMinus())).compare(sc.z).r;
      }
      const { E, L } = air.directa(centre);
      const mu: Node = dot(unit(centre.sub(cameraPosition)), L);
      const ph: Node = air.phaseM(mu).mul(2.4).add(0.12);
      const r: Node = length(q);
      const a: Node = smoothstep(1, 0.2, r).mul(fade);
      return vec4(min(E.mul(ph).mul(lit).mul(0.42), vec3(0.42)).mul(a), 0);
    })();
    const mesh = new THREE.Mesh(geo, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 12;
    mesh.visible = false; // hasta que exista el mapa de sombras
    mesh.name = 'motas';
    this.motes = mesh;
    this.group.add(mesh);
  }

  /** Las polillas del farol: dan vueltas pegadas a la luz, cada una con su mania. */
  private buildPolillas(n: number): void {
    const geo = quadGeometry(n);
    const seeds = new Float32Array(n * 4);
    for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
    geo.setAttribute('iS', new THREE.InstancedBufferAttribute(seeds, 4));
    const m = new THREE.MeshBasicNodeMaterial();
    premultiplied(m);
    const s: Node = attribute('iS', 'vec4');
    const T: Node = this.wall;
    const q: Node = varying(positionGeometry.xy, 'oQ');
    const vE: Node = varying(vec3(0), 'oLuz');
    const air = this.air;
    m.positionNode = Fn(() => {
      const giro: Node = T.mul(s.w.mul(3.2).add(1.6)).mul(select(s.x.greaterThan(0.5), float(1), float(-1))).add(s.x.mul(97)).toVar();
      const r: Node = s.y.mul(0.46).add(0.1).add(sin(T.mul(2.3).add(s.z.mul(40))).mul(0.09)).toVar();
      const y: Node = sin(T.mul(s.z.mul(1.6).add(0.7)).add(s.x.mul(31))).mul(0.2).sub(0.1);
      const tic: Node = vec3(sin(T.mul(13).add(s.y.mul(50))), sin(T.mul(17).add(s.z.mul(50))), cos(T.mul(11).add(s.w.mul(50)))).mul(0.028);
      const cx: Node = cos(giro).mul(r);
      const cz: Node = sin(giro).mul(r);
      const p: Node = (air.farolP as Node).add(vec3(cx, y, cz)).add(tic).toVar();
      const luz: Node = air.directa(p).E;
      vE.assign(luz.mul(0.05).add((air.farolE as Node).mul(0.012)).min(3.2));
      // Aletea: la placa se abre y se cierra.
      const ala: Node = abs(sin(T.mul(s.w.mul(14).add(41)).add(s.y.mul(9)))).mul(0.8).add(0.2);
      const size: Node = s.z.mul(0.005).add(0.006);
      return p.add(camRight().mul(positionGeometry.x.mul(size).mul(ala))).add(camUp().mul(positionGeometry.y.mul(size).mul(0.75)));
    })();
    m.outputNode = Fn(() => {
      const a: Node = smoothstep(1, 0.55, length(q.mul(vec2(1, float(1.3).sub(abs(q.x).mul(0.5))))));
      return vec4(vE.mul(vec3(0.95, 0.86, 0.7)).mul(a), a.mul(0.8));
    })();
    const mesh = new THREE.Mesh(geo, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 12;
    mesh.name = 'polillas';
    this.polillas = mesh;
    this.group.add(mesh);
  }

  /** Otra calle con otra luz: las motas leen el mapa de sombra nuevo. */
  cambiaClave(luz: THREE.DirectionalLight | THREE.SpotLight): void {
    const farol = (luz as THREE.SpotLight).isSpotLight === true;
    if (farol && !this.polillas) this.buildPolillas(Math.round(15 * Math.min(1, this.amount + 0.4)));
    if (this.polillas) this.polillas.visible = farol;
    if (luz === this.clave) return;
    this.clave = luz;
    if (!this.motes) return;
    const n = (this.motes.geometry as THREE.InstancedBufferGeometry).instanceCount;
    this.motes.removeFromParent();
    this.motes.geometry.dispose();
    (this.motes.material as THREE.Material).dispose();
    this.motes = null;
    this.buildMotes(n);
  }

  /** Hojas secas que la brisa arrastra calle abajo, a tirones. */
  private buildLeaves(n: number): void {
    const geo = quadGeometry(n);
    const seeds = new Float32Array(n * 4);
    for (let i = 0; i < seeds.length; i++) seeds[i] = Math.random();
    geo.setAttribute('iS', new THREE.InstancedBufferAttribute(seeds, 4));
    const m = new THREE.MeshBasicNodeMaterial();
    premultiplied(m);
    const s: Node = attribute('iS', 'vec4');
    const T: Node = this.wall;
    const nrm: Node = varying(vec3(0, 1, 0), 'hN');
    const vE: Node = varying(vec3(0), 'hLuz');
    const vL: Node = varying(vec3(0, 1, 0), 'hDe');
    const q: Node = varying(positionGeometry.xy, 'hQ');
    const tone: Node = varying(s.w, 'hT');
    m.positionNode = Fn(() => {
      const w: Node = s.y.mul(0.35).add(0.35).toVar();
      const ph: Node = s.x.mul(6.28).toVar();
      // Avance por rafagas: la velocidad nunca se hace negativa.
      const run: Node = T.mul(0.55).add(sin(T.mul(w).add(ph)).mul(0.5).div(w)).toVar();
      const gust: Node = cos(T.mul(w).add(ph)).mul(0.5).add(0.5).toVar();
      const z: Node = fract(s.z.sub(run.div(44))).mul(44).sub(36).toVar();
      const side: Node = s.w.mul(2).sub(1);
      const x: Node = side.mul(2.7).add(sin(run.mul(0.9).add(ph)).mul(0.35));
      const hop: Node = gust.pow(3).mul(abs(sin(run.mul(3.2).add(ph)))).mul(0.16);
      const roll: Node = run.mul(4.5).add(ph).toVar();
      const ax: Node = unit(vec3(cos(ph), 0, sin(ph))).toVar();
      const ay: Node = unit(cross(ax, vec3((sin(roll) as Node).mul(gust), float(1.05).sub(gust.mul(0.6)) as Node, (cos(roll) as Node).mul(gust)))).toVar();
      (nrm as Node).assign(cross(ay, ax));
      const c: Node = positionGeometry.xy;
      const size: Node = s.x.mul(0.018).add(0.026);
      const curl: Node = c.x.mul(c.x).mul(0.45);
      const p: Node = vec3(x, hop.add(0.02), z).toVar();
      const luz = this.air.directa(p);
      vE.assign(luz.E);
      vL.assign(luz.L);
      const up: Node = vec3(0, curl.mul(size), 0);
      return p.add(ax.mul(c.x.mul(size).mul(1.7))).add(ay.mul(c.y.mul(size))).add(up);
    })();
    const air = this.air;
    m.outputNode = Fn(() => {
      // Forma de hoja: dos arcos y una nervadura.
      const w: Node = float(1).sub(q.x.mul(q.x)).mul(0.92);
      const inside: Node = smoothstep(0, 0.12, w.sub(abs(q.y)));
      const rib: Node = smoothstep(0.02, 0.1, abs(q.y)).mul(0.3).add(0.7);
      const col: Node = mix(vec3(0.33, 0.17, 0.05), vec3(0.42, 0.34, 0.08), tone).mul(rib);
      const nl: Node = dot(unit(nrm), unit(vL));
      const L: Node = air.sky.mul(0.8).add(vE.mul(0.3183).mul(max(nl, 0).add(max(nl.negate(), 0).mul(0.5)).mul(0.8)));
      return vec4(col.mul(L).mul(inside), inside);
    })();
    const mesh = new THREE.Mesh(geo, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 7;
    mesh.name = 'hojas';
    this.group.add(mesh);
  }

  spawn(o: Spawn): void {
    const i = this.head;
    this.head = (this.head + 1) % this.cap;
    (this.A.array as Float32Array).set([o.x, o.y, o.z, this.now.value], i * 4);
    (this.B.array as Float32Array).set([o.vx ?? 0, o.vy ?? 0, o.vz ?? 0, o.life], i * 4);
    (this.C.array as Float32Array).set([o.size, o.grow ?? 0, o.drag ?? 1, o.grav ?? 0], i * 4);
    (this.D.array as Float32Array).set([o.r, o.g, o.b, o.a], i * 4);
    (this.E.array as Float32Array).set([o.kind, Math.random(), o.spin ?? 0, o.kind === Kind.Destello ? this.wall.value : (o.cae ?? 0)], i * 4);
    if (this.dirtyFrom < 0) this.dirtyFrom = i;
    this.dirtyTo = i;
  }

  /** Corte de escena: adelanta el reloj mas de lo que vive cualquier particula. */
  borra(): void {
    this.now.value += 20;
  }

  update(dt: number, wallDt: number): void {
    this.now.value += dt;
    this.wall.value += wallDt;
    if (this.motes && !this.motes.visible && (this.clave.shadow as any).map?.depthTexture) this.motes.visible = true;
    if (this.dirtyFrom < 0) return;
    // Solo se manda a la tarjeta el pedazo que cambio.
    for (const a of [this.A, this.B, this.C, this.D, this.E]) {
      a.clearUpdateRanges();
      if (this.dirtyTo >= this.dirtyFrom) a.addUpdateRange(this.dirtyFrom * 4, (this.dirtyTo - this.dirtyFrom + 1) * 4);
      else {
        a.addUpdateRange(this.dirtyFrom * 4, (this.cap - this.dirtyFrom) * 4);
        a.addUpdateRange(0, (this.dirtyTo + 1) * 4);
      }
      a.needsUpdate = true;
    }
    this.dirtyFrom = -1;
    this.dirtyTo = -1;
  }
}
