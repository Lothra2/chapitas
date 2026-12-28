// Las cosas del juego: la torre de gaveras, la chapa, el palo y las rayas de
// tiza. Cada una carga su modelo si existe y si no se arma aqui mismo, para
// que el juego nunca dependa de un archivo que falte.

import * as THREE from 'three/webgpu';
import { attribute, texture, uv, vec3, float, uniform, smoothstep, mix, max } from 'three/tsl';
import { GLTFLoader, type GLTFParser } from 'three/addons/loaders/GLTFLoader.js';
import { FIELD, CHAPA_R, PALO_LEN, GaveraGeom } from '../sim/field';
import { strikeWindow } from '../sim/pitches';
import type { StageInfo } from './stage';
import { ProbeLight, applyDynamicLighting } from './lighting';
import { cameraMotionOnly } from './motion';
import { sueltaCopias } from './memoria';
import { binario } from '../core/binario';

type Node = any;

/**
 * Las texturas vienen dentro del modelo. El cargador de three las saca a una
 * direccion blob: y las pide con fetch, y hay paginas que no dejan pedir eso.
 * Aqui se decodifican directo de la memoria.
 */
async function decodifica(datos: ArrayBuffer | Uint8Array<ArrayBuffer>): Promise<THREE.Texture> {
  const blob = new Blob([datos]);
  let img: ImageBitmap | HTMLImageElement;
  try {
    img = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  } catch {
    const url = URL.createObjectURL(blob);
    const el = new Image();
    el.src = url;
    await el.decode();
    URL.revokeObjectURL(url);
    img = el;
  }
  const t = new THREE.Texture(img as unknown as HTMLImageElement);
  t.needsUpdate = true;
  return t;
}

const loader = new GLTFLoader();
loader.register((parser) => {
  // El parser le entrega los bytes completos a quien dice leer KTX2.
  (parser as any).textureLoader = {
    isKTX2Loader: true,
    parse: (datos: ArrayBuffer, ok: (t: THREE.Texture) => void, mal: (e: unknown) => void) => void decodifica(datos).then(ok, mal),
  };
  return { name: 'texturas_en_memoria' } as any;
});

export async function loadGLB(url: string): Promise<{ scene: THREE.Group; animations: THREE.AnimationClip[]; parser: GLTFParser } | null> {
  try {
    const buf = await binario(url);
    if (!buf) return null;
    const g = await loader.parseAsync(buf, url.slice(0, url.lastIndexOf('/') + 1));
    sueltaCopias(g.scene);
    return { scene: g.scene as THREE.Group, animations: g.animations, parser: g.parser };
  } catch (e) {
    console.warn('[props] no cargo', url, e);
    return null;
  }
}

function shadows(o: THREE.Object3D, cast = true, receive = true): void {
  o.traverse((m) => {
    if ((m as THREE.Mesh).isMesh) {
      m.castShadow = cast;
      m.receiveShadow = receive;
    }
  });
}

// ------------------------------------------------------------------ gavera

function crateTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const g = c.getContext('2d')!;
  g.fillStyle = '#e0a51c';
  g.fillRect(0, 0, 512, 256);
  // Desgaste.
  for (let i = 0; i < 900; i++) {
    g.fillStyle = `rgba(${40 + Math.random() * 60},${30 + Math.random() * 40},10,${Math.random() * 0.12})`;
    g.fillRect(Math.random() * 512, Math.random() * 256, 1 + Math.random() * 14, 1 + Math.random() * 2);
  }
  g.fillStyle = '#b3261c';
  g.fillRect(36, 70, 440, 116);
  g.fillStyle = '#f6ead0';
  g.font = '900 78px "Bowlby One", Impact, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText('GUACAMAYA', 256, 132, 410);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** Una gavera plastica de respaldo: 0.48 de ancho, 0.32 de fondo, 0.26 de alto, abierta arriba. */
function proceduralCrate(): THREE.Group {
  const g = new THREE.Group();
  const W = 0.48;
  const D = 0.32;
  const H = 0.26;
  const T = 0.012;
  const tex = crateTexture();
  const side = new THREE.MeshStandardNodeMaterial({ map: tex, roughness: 0.55, metalness: 0 });
  const plain = new THREE.MeshStandardNodeMaterial({ color: 0xd99c18, roughness: 0.6 });
  const dark = new THREE.MeshStandardNodeMaterial({ color: 0x8a6210, roughness: 0.7 });
  const mk = (w: number, h: number, d: number, m: THREE.Material, x: number, y: number, z: number) => {
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    b.position.set(x, y, z);
    g.add(b);
    return b;
  };
  mk(W, T, D, plain, 0, T / 2, 0); // fondo
  mk(W, H, T, side, 0, H / 2, D / 2 - T / 2);
  const back = mk(W, H, T, side, 0, H / 2, -D / 2 + T / 2);
  back.rotation.y = Math.PI;
  mk(T, H, D, plain, W / 2 - T / 2, H / 2, 0);
  mk(T, H, D, plain, -W / 2 + T / 2, H / 2, 0);
  // Divisiones para las botellas: 6 x 4.
  for (let i = 1; i < 6; i++) mk(0.004, H * 0.55, D - 2 * T, dark, -W / 2 + (W / 6) * i, H * 0.275 + T, 0);
  for (let j = 1; j < 4; j++) mk(W - 2 * T, H * 0.55, 0.004, dark, 0, H * 0.275 + T, -D / 2 + (D / 4) * j);
  // Borde reforzado.
  mk(W + 0.008, 0.02, 0.016, plain, 0, H - 0.01, D / 2);
  mk(W + 0.008, 0.02, 0.016, plain, 0, H - 0.01, -D / 2);
  mk(0.016, 0.02, D + 0.008, plain, W / 2, H - 0.01, 0);
  mk(0.016, 0.02, D + 0.008, plain, -W / 2, H - 0.01, 0);
  return g;
}

export interface GaveraView {
  group: THREE.Group;
  /** La de arriba, para sacudirla cuando le pegan. */
  top: THREE.Object3D;
  hit(strength: number): void;
  update(dt: number): void;
}

export async function buildGavera(base: string, stage: StageInfo, probe: ProbeLight): Promise<GaveraView> {
  const glb = await loadGLB(`${base}assets/props/gavera.glb`);
  const mkCrate = (): THREE.Object3D => (glb ? glb.scene.clone(true) : proceduralCrate());
  const geom: GaveraGeom = FIELD.gavera;
  const group = new THREE.Group();
  group.name = 'gavera';
  // Dos acostadas de base, un pelo torcidas, como quedan en la calle.
  const a = mkCrate();
  a.position.set(0, 0, geom.c.z + 0.14);
  a.rotation.y = 0.05;
  const b = mkCrate();
  b.position.set(0.012, 0.26, geom.c.z + 0.135);
  b.rotation.y = -0.07;
  // La de arriba de lado: su boca (la cara abierta, +Y del modelo) mira al pitcher.
  const top = new THREE.Group();
  const c = mkCrate();
  // Modelo: abierta hacia +Y, base en y=0. Se gira para que +Y del modelo apunte a la normal de la boca.
  const n = new THREE.Vector3(geom.an.x, geom.an.y, geom.an.z);
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), n);
  c.quaternion.copy(q);
  // El borde de la boca queda en el plano de la boca: el modelo mide 0.26 de alto.
  c.position.copy(new THREE.Vector3(geom.c.x, geom.c.y, geom.c.z)).addScaledVector(n, -geom.depth);
  top.add(c);
  group.add(a, b, top);
  shadows(group);
  applyDynamicLighting(group, probe, stage.light);

  let shake = 0;
  let phase = 0;
  const view: GaveraView = {
    group,
    top,
    hit(strength: number) {
      shake = Math.min(1, shake + strength);
      phase = 0;
    },
    update(dt: number) {
      if (shake <= 0.001) {
        top.rotation.set(0, 0, 0);
        top.position.set(0, 0, 0);
        return;
      }
      phase += dt * 38;
      shake *= Math.exp(-dt * 7);
      top.rotation.x = Math.sin(phase) * 0.035 * shake;
      top.rotation.z = Math.cos(phase * 0.8) * 0.02 * shake;
      top.position.z = Math.abs(Math.sin(phase * 0.5)) * 0.012 * shake;
    },
  };
  return view;
}

// ------------------------------------------------------------------- chapa

const BRANDS: { bg: string; fg: string; text: string }[] = [
  { bg: '#b3261c', fg: '#f6ead0', text: 'GUACAMAYA' },
  { bg: '#1d4f91', fg: '#f2b233', text: 'CACIQUE' },
  { bg: '#f2b233', fg: '#3a2408', text: 'MOROCHA' },
  { bg: '#1f6b46', fg: '#f6ead0', text: 'ARAGUANEY' },
  { bg: '#ece6d6', fg: '#b3261c', text: 'TURPIAL' },
  { bg: '#26221c', fg: '#e0a51c', text: 'CATIRA' },
];

function capTopTexture(i: number): THREE.CanvasTexture {
  const b = BRANDS[i % BRANDS.length];
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d')!;
  g.fillStyle = b.bg;
  g.fillRect(0, 0, 256, 256);
  g.strokeStyle = b.fg;
  g.lineWidth = 9;
  g.beginPath();
  g.arc(128, 128, 96, 0, Math.PI * 2);
  g.stroke();
  g.fillStyle = b.fg;
  g.font = '900 40px "Bowlby One", Impact, sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(b.text, 128, 132, 168);
  // Rayones.
  for (let k = 0; k < 26; k++) {
    g.strokeStyle = `rgba(255,255,255,${0.05 + Math.random() * 0.12})`;
    g.lineWidth = 1 + Math.random() * 2;
    g.beginPath();
    const x = Math.random() * 256;
    const y = Math.random() * 256;
    g.moveTo(x, y);
    g.lineTo(x + (Math.random() - 0.5) * 80, y + (Math.random() - 0.5) * 80);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

/** Chapa de respaldo: disco con falda de 21 dientes. Eje +Y. */
function proceduralCap(brand: number): THREE.Group {
  const g = new THREE.Group();
  const R = CHAPA_R;
  const H = 0.006;
  const teeth = 21;
  const seg = teeth * 4;
  const pts: number[] = [];
  const idx: number[] = [];
  const uvs: number[] = [];
  // Falda ondulada.
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2;
    const wob = 1 + 0.07 * Math.cos(a * teeth);
    const r0 = R * 0.94;
    const r1 = R * 1.02 * wob;
    pts.push(Math.cos(a) * r0, H / 2, Math.sin(a) * r0, Math.cos(a) * r1, -H / 2, Math.sin(a) * r1);
    uvs.push(i / seg, 1, i / seg, 0);
    if (i < seg) {
      const k = i * 2;
      idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
    }
  }
  const skirtGeo = new THREE.BufferGeometry();
  skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  skirtGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  skirtGeo.setIndex(idx);
  skirtGeo.computeVertexNormals();
  const metal = new THREE.MeshStandardNodeMaterial({ color: 0xc9c4b8, roughness: 0.32, metalness: 1, side: THREE.DoubleSide });
  g.add(new THREE.Mesh(skirtGeo, metal));
  const topMat = new THREE.MeshPhysicalNodeMaterial({
    map: capTopTexture(brand),
    roughness: 0.38,
    metalness: 0.55,
    clearcoat: 0.5,
    clearcoatRoughness: 0.3,
  });
  const top = new THREE.Mesh(new THREE.CircleGeometry(R * 0.95, 28), topMat);
  top.rotation.x = -Math.PI / 2;
  top.position.y = H / 2 + 0.0002;
  g.add(top);
  const underMat = new THREE.MeshStandardNodeMaterial({ color: 0xb9b2a2, roughness: 0.45, metalness: 0.9 });
  const under = new THREE.Mesh(new THREE.CircleGeometry(R * 0.93, 24), underMat);
  under.rotation.x = Math.PI / 2;
  under.position.y = H / 2 - 0.0012;
  g.add(under);
  const liner = new THREE.Mesh(new THREE.CircleGeometry(R * 0.78, 20), new THREE.MeshStandardNodeMaterial({ color: 0xe9e2cf, roughness: 0.8 }));
  liner.rotation.x = Math.PI / 2;
  liner.position.y = H / 2 - 0.0014;
  g.add(liner);
  return g;
}

function glowTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d')!;
  const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, 'rgba(255,255,255,1)');
  gr.addColorStop(0.18, 'rgba(255,250,235,0.75)');
  gr.addColorStop(0.45, 'rgba(255,225,170,0.18)');
  gr.addColorStop(1, 'rgba(255,220,160,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, 128, 128);
  // Cruz del destello.
  g.globalCompositeOperation = 'lighter';
  const streak = (w: number, h: number) => {
    const s = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    s.addColorStop(0, 'rgba(255,255,255,0.9)');
    s.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = s;
    g.save();
    g.translate(64, 64);
    g.scale(w, h);
    g.beginPath();
    g.arc(0, 0, 64, 0, Math.PI * 2);
    g.fill();
    g.restore();
  };
  streak(1, 0.05);
  streak(0.05, 1);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export interface ChapaView {
  group: THREE.Group;
  /** Coloca el disco: posicion, normal del disco, angulo de giro. */
  set(p: { x: number; y: number; z: number }, n: { x: number; y: number; z: number }, spin: number): void;
  /** Ajusta el tamano aparente y el destello segun la distancia a la camara. */
  /** `glow` 1 en el aire. En la mano se deja en 0: solo brilla si el sol le pega de frente. */
  present(cam: THREE.Camera, sunDir: THREE.Vector3, boost: number, glow: number, dt: number): void;
  setBrand(i: number): void;
  /** 0..1: la camara la lleva pegada. Se le baja el espejo para que se vea la chapa y no el sol. */
  cerca: number;
  visible: boolean;
  readonly pos: THREE.Vector3;
}

export async function buildChapa(base: string, stage: StageInfo, probe: ProbeLight): Promise<ChapaView> {
  const glb = await loadGLB(`${base}assets/props/chapa.glb`);
  const group = new THREE.Group();
  group.name = 'chapa';
  const disc = new THREE.Group();
  group.add(disc);
  const variants: THREE.Object3D[] = [];
  if (glb) {
    // Convencion: hijos chapa_hi / chapa_lo, o variantes por marca.
    const his: THREE.Object3D[] = [];
    glb.scene.traverse((o) => {
      if (/chapa_hi/i.test(o.name) || /^chapa_\d/i.test(o.name)) his.push(o);
    });
    if (his.length === 0) his.push(glb.scene);
    for (const h of his) {
      const w = new THREE.Group();
      const cl = h.clone(true);
      cl.position.set(0, 0, 0);
      w.add(cl);
      variants.push(w);
    }
  } else {
    for (let i = 0; i < BRANDS.length; i++) variants.push(proceduralCap(i));
  }
  for (const v of variants) {
    shadows(v, true, false);
    applyDynamicLighting(v, probe, stage.light);
    v.visible = false;
    disc.add(v);
  }
  variants[0].visible = true;
  const latas: { m: THREE.MeshStandardMaterial; r: number }[] = [];
  disc.traverse((o) => {
    for (const m of [(o as THREE.Mesh).material ?? []].flat() as THREE.MeshStandardMaterial[]) if (m.roughness !== undefined && !latas.some((l) => l.m === m)) latas.push({ m, r: m.roughness });
  });
  let mate = 0;

  // Destello: se enciende cuando el disco refleja el sol hacia la camara.
  const glowMat = new THREE.SpriteNodeMaterial({ map: glowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const glowGain = uniform(0);
  (glowMat as any).colorNode = texture(glowMat.map!, uv()).rgb.mul(vec3(1.0, 0.9, 0.7)).mul(glowGain);
  (glowMat as any).opacityNode = texture(glowMat.map!, uv()).a;
  glowMat.fog = false;
  cameraMotionOnly(glowMat);
  const glow = new THREE.Sprite(glowMat);
  glow.renderOrder = 20;
  group.add(glow);

  const up = new THREE.Vector3(0, 1, 0);
  const nrm = new THREE.Vector3();
  const qA = new THREE.Quaternion();
  const qS = new THREE.Quaternion();
  const tmp = new THREE.Vector3();
  const half = new THREE.Vector3();
  let glint = 0;

  const view: ChapaView = {
    group,
    cerca: 0,
    pos: group.position,
    get visible() {
      return group.visible;
    },
    set visible(v: boolean) {
      group.visible = v;
    },
    set(p, n, spin) {
      group.position.set(p.x, p.y, p.z);
      nrm.set(n.x, n.y, n.z).normalize();
      qA.setFromUnitVectors(up, nrm);
      qS.setFromAxisAngle(up, spin);
      disc.quaternion.copy(qA).multiply(qS);
    },
    present(cam, sunDir, boost, glowK, dt) {
      const d = tmp.copy(group.position).sub(cam.position).length();
      // Tamano aparente minimo: lejos se agranda para que se pueda leer.
      const fov = (cam as THREE.PerspectiveCamera).fov ?? 30;
      const k = Math.tan((fov * Math.PI) / 360) * 2;
      const minR = 0.0058 * boost; // fraccion del alto de pantalla
      const s = Math.max(1, (minR * d * k) / CHAPA_R);
      disc.scale.setScalar(Math.min(s, 6));
      // Brillo especular del disco: vector medio entre sol y camara contra la normal.
      tmp.copy(cam.position).sub(group.position).normalize();
      half.copy(tmp).add(sunDir).normalize();
      const spec = Math.pow(Math.abs(half.dot(nrm)), 24) * (1 - 0.85 * view.cerca);
      if (Math.abs(mate - view.cerca) > 0.01) {
        mate = view.cerca;
        for (const l of latas) l.m.roughness = l.r * (1 + 1.5 * mate);
      }
      const target = glowK * 0.22 + spec * (0.25 + glowK * 1.35);
      glint += (target - glint) * Math.min(1, dt * 30);
      glowGain.value = glint * boost;
      const gs = CHAPA_R * disc.scale.x * (3 + glowK * 2 + spec * (3 + glowK * 6));
      glow.scale.set(gs, gs, 1);
    },
    setBrand(i: number) {
      const k = ((i % variants.length) + variants.length) % variants.length;
      variants.forEach((v, j) => (v.visible = j === k));
    },
  };
  return view;
}

// -------------------------------------------------------------------- palo

function woodTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 512;
  const g = c.getContext('2d')!;
  g.fillStyle = '#b98a4e';
  g.fillRect(0, 0, 64, 512);
  for (let i = 0; i < 90; i++) {
    g.strokeStyle = `rgba(${70 + Math.random() * 50},${40 + Math.random() * 30},15,${0.08 + Math.random() * 0.2})`;
    g.lineWidth = 0.6 + Math.random() * 1.6;
    const x = Math.random() * 64;
    g.beginPath();
    g.moveTo(x, 0);
    g.bezierCurveTo(x + 4, 170, x - 4, 340, x + 2, 512);
    g.stroke();
  }
  // Pintura vieja de escoba: una banda roja pelada en la punta.
  g.fillStyle = 'rgba(170,38,28,0.82)';
  g.fillRect(0, 0, 64, 86);
  for (let i = 0; i < 160; i++) {
    g.fillStyle = `rgba(185,138,78,${Math.random() * 0.8})`;
    g.fillRect(Math.random() * 64, Math.random() * 100, 1 + Math.random() * 5, 1 + Math.random() * 9);
  }
  // Tirro en el mango.
  g.fillStyle = 'rgba(232,226,208,0.95)';
  g.fillRect(0, 430, 64, 82);
  for (let y = 432; y < 512; y += 9) {
    g.strokeStyle = 'rgba(120,110,90,0.5)';
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(0, y);
    g.lineTo(64, y + 5);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

export interface PaloView {
  group: THREE.Group;
  /** Pomo y direccion, en mundo. */
  set(knob: { x: number; y: number; z: number }, dir: { x: number; y: number; z: number }): void;
  readonly knob: THREE.Vector3;
  readonly dir: THREE.Vector3;
}

export async function buildPalo(base: string, stage: StageInfo, probe: ProbeLight): Promise<PaloView> {
  const glb = await loadGLB(`${base}assets/props/palo.glb`);
  const group = new THREE.Group();
  group.name = 'palo';
  if (glb) {
    group.add(glb.scene);
  } else {
    const geo = new THREE.CylinderGeometry(0.0125, 0.0135, PALO_LEN, 12, 1);
    geo.translate(0, PALO_LEN / 2, 0);
    const m = new THREE.Mesh(geo, new THREE.MeshStandardNodeMaterial({ map: woodTexture(), roughness: 0.62 }));
    group.add(m);
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.0135, 10, 6), new THREE.MeshStandardNodeMaterial({ color: 0xa3261c, roughness: 0.6 }));
    cap.position.y = PALO_LEN;
    cap.scale.y = 0.5;
    group.add(cap);
  }
  shadows(group, true, false);
  applyDynamicLighting(group, probe, stage.light);
  const up = new THREE.Vector3(0, 1, 0);
  const knob = new THREE.Vector3();
  const dir = new THREE.Vector3(0, 1, 0);
  return {
    group,
    knob,
    dir,
    set(k, d) {
      knob.set(k.x, k.y, k.z);
      dir.set(d.x, d.y, d.z).normalize();
      group.position.copy(knob);
      group.quaternion.setFromUnitVectors(up, dir);
    },
  };
}

// ------------------------------------------------------------------- tiza

function chalkCanvas(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d')!;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = '#f4efe4';
  g.fillStyle = '#f4efe4';
  g.lineCap = 'round';
  g.lineJoin = 'round';
  draw(g);
  // Se come la tiza: huecos y grano, como sobre asfalto.
  const img = g.getImageData(0, 0, w, h);
  let s = 1234567;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < w * h; i++) {
    const a = img.data[i * 4 + 3];
    if (a === 0) continue;
    const n = rnd();
    img.data[i * 4 + 3] = Math.max(0, a * (n < 0.22 ? 0.18 : 0.55 + n * 0.45));
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 16;
  t.generateMipmaps = true;
  return t;
}

function wobblyLine(g: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, width: number, seed: number): void {
  let s = seed;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let pass = 0; pass < 3; pass++) {
    g.lineWidth = width * (0.55 + rnd() * 0.5);
    g.globalAlpha = 0.5 + rnd() * 0.4;
    g.beginPath();
    const n = 14;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      const x = x0 + (x1 - x0) * t + (rnd() - 0.5) * width * 0.9;
      const y = y0 + (y1 - y0) * t + (rnd() - 0.5) * width * 0.9;
      if (i === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
  }
  g.globalAlpha = 1;
}

function decal(tex: THREE.Texture, w: number, d: number, x: number, z: number, rotY = 0, opacity = 0.92): THREE.Mesh {
  const m = new THREE.MeshStandardNodeMaterial({ map: tex, transparent: true, roughness: 1, metalness: 0, depthWrite: false, opacity });
  m.polygonOffset = true;
  m.polygonOffsetFactor = -4;
  m.polygonOffsetUnits = -4;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, d), m);
  mesh.rotation.x = -Math.PI / 2;
  mesh.rotation.z = rotY;
  mesh.position.set(x, 0.006, z);
  mesh.receiveShadow = true;
  mesh.renderOrder = 2;
  return mesh;
}

/** Todo lo que se pinta con tiza en la calle. */
export function buildChalk(stage: StageInfo, probe: ProbeLight): THREE.Group {
  const g = new THREE.Group();
  g.name = 'tiza';
  const half = stage.geom.terreno.media;
  // En una cancha ancha la misma tiza se repite de ida y vuelta: estirada se veria borrosa.
  const repite = (t: THREE.Texture, largo: number, uno: number, eje: 'x' | 'y'): void => {
    const n = Math.max(1, Math.round(largo / uno));
    if (n < 2) return;
    if (eje === 'x') t.wrapS = THREE.MirroredRepeatWrapping;
    else t.wrapT = THREE.MirroredRepeatWrapping;
    t.repeat[eje] = n;
  };

  // Plato: un cuadro torcido con una X, y el cajon del bateador.
  const plate = chalkCanvas(256, 256, (c) => {
    wobblyLine(c, 40, 40, 216, 46, 12, 3);
    wobblyLine(c, 216, 46, 210, 214, 12, 5);
    wobblyLine(c, 210, 214, 44, 210, 12, 7);
    wobblyLine(c, 44, 210, 40, 40, 12, 9);
  });
  g.add(decal(plate, 0.5, 0.5, 0, -0.05));
  const boxTex = chalkCanvas(256, 512, (c) => {
    wobblyLine(c, 30, 30, 226, 30, 9, 11);
    wobblyLine(c, 226, 30, 226, 482, 9, 13);
    wobblyLine(c, 226, 482, 30, 482, 9, 15);
    wobblyLine(c, 30, 482, 30, 30, 9, 17);
  });
  g.add(decal(boxTex, 0.95, 1.7, -0.98, 0.05, 0, 0.75));
  g.add(decal(boxTex, 0.95, 1.7, 0.98, 0.05, 0, 0.5));

  // Rayas de foul: abren desde el plato hasta las fachadas.
  const foulDz = half * 0.85;
  const foulLen = Math.hypot(half, foulDz);
  const foulTex = chalkCanvas(64, 1024, (c) => wobblyLine(c, 32, 10, 32, 1014, 14, 21));
  repite(foulTex, foulLen, 4, 'y');
  for (const sx of [-1, 1]) {
    const m = decal(foulTex, 0.09, foulLen, (sx * half) / 2, -0.3 - foulDz / 2, 0, 0.8);
    // El largo del plano (su +Y) va hacia -Z; se gira sobre su normal para abrir la raya.
    m.rotation.z = -sx * Math.atan2(half, foulDz);
    g.add(m);
  }

  // Raya del pitcher.
  const rub = chalkCanvas(512, 64, (c) => wobblyLine(c, 16, 32, 496, 32, 16, 31));
  g.add(decal(rub, 1.1, 0.12, 0, FIELD.rubberZ, 0, 0.85));

  // Rayas de zona con su letrero.
  const zones: [string, number][] = [
    ['HIT', FIELD.lines.hit],
    ['DOBLE', FIELD.lines.doble],
    ['TRIPLE', FIELD.lines.triple],
    ['JONRÓN', FIELD.lines.jonron],
  ];
  let seed = 41;
  for (const [label, z] of zones) {
    const line = chalkCanvas(2048, 64, (c) => wobblyLine(c, 20, 32, 2028, 32, 15, (seed += 7)));
    repite(line, half * 2, 6, 'x');
    g.add(decal(line, half * 2 - 0.1, 0.13, 0, z, 0, 0.85));
    const txt = chalkCanvas(1024, 256, (c) => {
      c.font = '400 190px "Caveat Brush", "Bowlby One", sans-serif';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      c.globalAlpha = 0.95;
      c.fillText(label, 512, 138, 980);
    });
    // Se lee desde el plato: la base de las letras hacia el bateador.
    const t = decal(txt, 3.4, 0.85, 0.2, z - 0.75, 0, 0.8);
    g.add(t);
  }
  applyDynamicLighting(g, probe, stage.light);
  return g;
}

// --------------------------------------------------------------- miras 3D

export interface Reticles {
  group: THREE.Group;
  /** Marco de la zona de strike en el plano de contacto. */
  zone: THREE.Object3D;
  /** Mira del bateador. */
  pci: THREE.Object3D;
  /** Mira del pitcher sobre la boca de la gavera. */
  aim: THREE.Object3D;
  /** Pista de por donde viene la chapa. */
  hint: THREE.Object3D;
  /** `bien`: la mira esta puesta por donde viene. */
  setPci(x: number, y: number, bien: boolean, pulse: number): void;
  /** El aro que se cierra sobre la mira del bateador: 1 abierto, 0 es ahora, negativo se fue. Nulo no sale. */
  setAro(falta: number | null): void;
  setAim(u: number, v: number, inside: boolean): void;
  setHint(x: number, y: number, a: number): void;
  setZoneOpacity(a: number): void;
  /** La mano del que la va a agarrar y el aro por donde viene la chapa. */
  ataja: {
    /** `falta` va de 1 a 0: el aro de afuera se cierra y al tocar el de adentro, llego. */
    pon(z: number, aro: { x: number; y: number }, mano: { x: number; y: number }, r: number, falta: number, cerca: boolean, a: number): void;
    quita(): void;
  };
}

function ringTexture(kind: 'ring' | 'cross' | 'dot' | 'corner' | 'aro' | 'mano'): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d')!;
  g.strokeStyle = '#fff';
  g.fillStyle = '#fff';
  g.lineCap = 'round';
  if (kind === 'ring') {
    g.lineWidth = 14;
    g.beginPath();
    g.arc(128, 128, 104, 0, Math.PI * 2);
    g.stroke();
    g.lineWidth = 8;
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      g.beginPath();
      g.moveTo(128 + Math.cos(a) * 70, 128 + Math.sin(a) * 70);
      g.lineTo(128 + Math.cos(a) * 104, 128 + Math.sin(a) * 104);
      g.stroke();
    }
    g.beginPath();
    g.arc(128, 128, 9, 0, Math.PI * 2);
    g.fill();
  } else if (kind === 'cross') {
    g.lineWidth = 12;
    g.beginPath();
    g.arc(128, 128, 84, 0, Math.PI * 2);
    g.stroke();
    g.lineWidth = 10;
    g.beginPath();
    g.moveTo(128, 20);
    g.lineTo(128, 96);
    g.moveTo(128, 160);
    g.lineTo(128, 236);
    g.moveTo(20, 128);
    g.lineTo(96, 128);
    g.moveTo(160, 128);
    g.lineTo(236, 128);
    g.stroke();
  } else if (kind === 'aro') {
    // El borde cae justo en 0.92 del cuadro: asi su tamano es una medida de verdad.
    g.lineWidth = 9;
    g.beginPath();
    g.arc(128, 128, 117.8, 0, Math.PI * 2);
    g.stroke();
  } else if (kind === 'mano') {
    // Un anillo de tiza con filo oscuro, para que se lea contra la calle clara y la oscura.
    for (const [w, c] of [
      [30, 'rgba(20,16,12,0.55)'],
      [17, '#fff'],
    ] as const) {
      g.lineWidth = w;
      g.strokeStyle = c;
      g.beginPath();
      g.arc(128, 128, 108, 0, Math.PI * 2);
      g.stroke();
    }
    g.lineWidth = 12;
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2 + Math.PI / 4;
      g.beginPath();
      g.moveTo(128 + Math.cos(a) * 76, 128 + Math.sin(a) * 76);
      g.lineTo(128 + Math.cos(a) * 104, 128 + Math.sin(a) * 104);
      g.stroke();
    }
  } else if (kind === 'dot') {
    const gr = g.createRadialGradient(128, 128, 0, 128, 128, 120);
    gr.addColorStop(0, 'rgba(255,255,255,1)');
    gr.addColorStop(0.35, 'rgba(255,255,255,0.55)');
    gr.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = gr;
    g.fillRect(0, 0, 256, 256);
  } else {
    g.lineWidth = 16;
    g.beginPath();
    g.moveTo(14, 150);
    g.lineTo(14, 14);
    g.lineTo(150, 14);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function hudQuad(tex: THREE.Texture, size: number, color: number, opacity = 1): { mesh: THREE.Mesh; mat: THREE.MeshBasicNodeMaterial } {
  const mat = new THREE.MeshBasicNodeMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, color, opacity });
  mat.fog = false;
  mat.toneMapped = false;
  // Las miras van con el dedo: si contaran su movimiento saldrian barridas, y con ellas el pedazo de calle que tapan.
  cameraMotionOnly(mat);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size), mat);
  mesh.renderOrder = 50;
  return { mesh, mat };
}

export function buildReticles(): Reticles {
  const group = new THREE.Group();
  group.name = 'miras';
  const win = strikeWindow();
  const zc = FIELD.contactZ;

  // Zona: cuatro esquinas de tiza.
  const zone = new THREE.Group();
  const cornerTex = ringTexture('corner');
  const zoneMats: THREE.MeshBasicNodeMaterial[] = [];
  const cs = 0.09;
  const corners: [number, number, number][] = [
    [-1, 1, 0],
    [1, 1, -Math.PI / 2],
    [1, -1, Math.PI],
    [-1, -1, Math.PI / 2],
  ];
  for (const [sx, sy, rot] of corners) {
    const { mesh, mat } = hudQuad(cornerTex, cs, 0xf4efe4, 0.85);
    mesh.position.set(win.cx + sx * (win.hw - cs / 2), win.cy + sy * (win.hh - cs / 2), zc);
    mesh.rotation.z = rot; // el plano ya mira hacia +Z, donde esta la camara del bateador
    zoneMats.push(mat);
    zone.add(mesh);
  }
  group.add(zone);

  const pciQ = hudQuad(ringTexture('ring'), 0.2, 0xffd34d, 0.95);
  pciQ.mesh.position.z = zc;
  pciQ.mesh.renderOrder = 52;
  group.add(pciQ.mesh);

  // El aro de cuando darle: del mismo grueso abierto y cerrado, con filo oscuro para que se lea en cualquier calle.
  const LADO = 0.72;
  const aroR = uniform(0.2);
  const aroA = uniform(0);
  const aroC = uniform(new THREE.Color(0xf4efe4));
  const aroMat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthTest: false, depthWrite: false });
  const raya: Node = uv().sub(0.5).length().mul(LADO).sub(aroR).abs().toVar();
  const tiza: Node = float(1).sub(smoothstep(0.0055, 0.0085, raya));
  aroMat.colorNode = mix(vec3(0.05, 0.035, 0.025), aroC as Node, tiza);
  aroMat.opacityNode = max(tiza, float(1).sub(smoothstep(0.0095, 0.016, raya)).mul(0.5)).mul(aroA);
  aroMat.fog = false;
  aroMat.toneMapped = false;
  cameraMotionOnly(aroMat);
  const aroM = new THREE.Mesh(new THREE.PlaneGeometry(LADO, LADO), aroMat);
  aroM.position.z = zc;
  aroM.renderOrder = 53;
  aroM.visible = false;
  group.add(aroM);

  const hintQ = hudQuad(ringTexture('dot'), 0.16, 0xff5a36, 0);
  hintQ.mesh.position.z = zc;
  hintQ.mesh.renderOrder = 51;
  group.add(hintQ.mesh);

  // Mira del pitcher: sobre el plano de la boca, mirando al pitcher.
  const gv = FIELD.gavera;
  const aimQ = hudQuad(ringTexture('cross'), 0.2, 0xffffff, 0.95);
  const n = new THREE.Vector3(gv.an.x, gv.an.y, gv.an.z);
  aimQ.mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
  aimQ.mesh.renderOrder = 52;
  group.add(aimQ.mesh);

  // Las de agarrarla: miran hacia el fondo, que es donde esta la camara.
  const quieto = new THREE.Group();
  quieto.visible = false;
  const punto = hudQuad(ringTexture('dot'), 1, 0xff5a36, 0.95);
  const borde = hudQuad(ringTexture('aro'), 1 / 0.92, 0xff5a36, 0.95);
  const cierra = hudQuad(ringTexture('aro'), 1 / 0.92, 0xf4efe4, 0.9);
  const palma = hudQuad(ringTexture('mano'), 1 / 0.843, 0xffd34d, 1);
  [punto, borde, cierra, palma].forEach((q, i) => {
    q.mat.side = THREE.DoubleSide;
    q.mesh.renderOrder = 53 + i;
    quieto.add(q.mesh);
  });
  group.add(quieto);
  const ataja: Reticles['ataja'] = {
    pon(z, aro, mano, r, falta, cerca, a) {
      group.visible = true;
      zone.visible = pciQ.mesh.visible = aimQ.mesh.visible = hintQ.mesh.visible = aroM.visible = false;
      quieto.visible = true;
      for (const q of [punto, borde, cierra]) q.mesh.position.set(aro.x, aro.y, z);
      punto.mesh.scale.setScalar(r * 0.62);
      borde.mesh.scale.setScalar(r * 2);
      cierra.mesh.scale.setScalar(r * 2 * (1 + 2.1 * falta));
      palma.mesh.position.set(mano.x, mano.y, z);
      palma.mesh.scale.setScalar(r * 2 * (cerca ? 1.06 : 1));
      palma.mat.color.setHex(cerca ? 0x6fe39b : 0xffd34d);
      for (const q of [punto, borde]) q.mat.color.setHex(cerca ? 0x6fe39b : 0xff5a36);
      punto.mat.opacity = 0.95 * a;
      borde.mat.opacity = 0.9 * a;
      cierra.mat.opacity = (0.35 + 0.55 * (1 - falta)) * a;
      palma.mat.opacity = a;
    },
    quita() {
      if (!quieto.visible) return;
      quieto.visible = false;
      group.visible = false;
    },
  };

  return {
    group,
    zone,
    ataja,
    pci: pciQ.mesh,
    aim: aimQ.mesh,
    hint: hintQ.mesh,
    setPci(x, y, bien, pulse) {
      pciQ.mesh.position.set(x, y, zc);
      pciQ.mesh.scale.setScalar(1 + pulse * 0.25);
      pciQ.mat.color.setHex(bien ? 0x6fe39b : 0xffd34d);
    },
    setAro(falta) {
      // El radio de la mira: ahi es donde cierra.
      const R = 0.0813;
      const v = falta === null || falta > 1.35 ? 0 : falta > 0 ? Math.min(1, (1.35 - falta) * 2.4) * (0.5 + 0.5 * (1 - Math.min(1, falta))) : Math.max(0, 1 + falta / 0.34);
      aroM.visible = v > 0.01;
      if (!aroM.visible) return;
      aroM.position.set(pciQ.mesh.position.x, pciQ.mesh.position.y, zc);
      const ya = Math.abs(falta!) < 0.13;
      aroR.value = R * (1 + 2.5 * Math.max(0, falta!));
      aroA.value = v;
      aroC.value.setHex(ya ? 0x6fe39b : 0xf4efe4);
    },
    setAim(u, v, inside) {
      const p = new THREE.Vector3(gv.c.x, gv.c.y, gv.c.z)
        .addScaledVector(new THREE.Vector3(gv.ax.x, gv.ax.y, gv.ax.z), u * gv.hw)
        .addScaledVector(new THREE.Vector3(gv.au.x, gv.au.y, gv.au.z), v * gv.hh)
        .addScaledVector(n, 0.02);
      aimQ.mesh.position.copy(p);
      aimQ.mat.color.setHex(inside ? 0xffffff : 0xff8a5a);
    },
    setHint(x, y, a) {
      hintQ.mesh.position.set(x, y, zc);
      hintQ.mat.opacity = a;
      hintQ.mesh.visible = a > 0.01;
    },
    setZoneOpacity(a) {
      for (const m of zoneMats) m.opacity = 0.85 * a;
      zone.visible = a > 0.01;
    },
  };
}

export { float, attribute };
export type { Node };
