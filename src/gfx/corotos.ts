// Los corotos de la banca: el cunete de pintura volteado donde se sienta uno, la cava
// con hielo y la botella que anda en la mano. Las marcas son inventadas.

import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import type { StageInfo } from './stage';
import { ProbeLight, applyDynamicLighting } from './lighting';
import { loadGLB } from './props';

/** Alto del cunete: con esto la cadera cae donde caia la del que se sento de verdad. */
export const ALTO_CUNETE = 0.385;

const azar = (semilla: number): (() => number) => {
  let a = semilla * 7919 + 13;
  return () => {
    a = (a * 16807) % 2147483647;
    return a / 2147483647;
  };
};

const sombras = (g: THREE.Object3D): void =>
  g.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) o.castShadow = o.receiveShadow = true;
  });

const lienzo = (w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] => {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')!];
};

/** La etiqueta y los chorreones. El cunete esta volteado, asi que se lee al reves. */
function pintaCunete(r: () => number, color: string): THREE.CanvasTexture {
  const [c, g] = lienzo(1024, 512);
  g.fillStyle = '#ddd8cc';
  g.fillRect(0, 0, 1024, 512);
  for (let i = 0; i < 500; i++) {
    g.fillStyle = `rgba(${110 + r() * 40},${95 + r() * 40},${70 + r() * 30},${r() * 0.09})`;
    const s = 3 + r() * 34;
    g.fillRect(r() * 1024, r() * 512, s, s * (0.15 + r()));
  }
  for (const x0 of [130, 642]) {
    g.save();
    g.translate(x0 + 128, 236);
    g.rotate(Math.PI);
    g.fillStyle = color;
    g.fillRect(-150, -118, 300, 236);
    g.fillStyle = '#f4efe2';
    g.fillRect(-138, -30, 276, 92);
    g.fillStyle = color;
    g.font = '900 62px "Bowlby One", "Arial Black", sans-serif';
    g.textAlign = 'center';
    g.fillText('MORROCOY', 0, 36, 262);
    g.fillStyle = '#f4efe2';
    g.font = '700 30px "Barlow Condensed", Arial, sans-serif';
    g.fillText('PINTURA DE CAUCHO', 0, -72, 262);
    g.fillText('BLANCO HUESO', 0, 98, 262);
    g.restore();
  }
  // Chorreones: caen hacia la boca, que ahora esta abajo.
  for (let i = 0; i < 9; i++) {
    const x = r() * 1024;
    const w = 10 + r() * 34;
    const y1 = 512 - r() * 120;
    const y0 = y1 - 90 - r() * 260;
    g.fillStyle = ['#f3f0e6', '#cfd9d2', '#e9d9a8', color][Math.floor(r() * 4)];
    g.globalAlpha = 0.9;
    g.beginPath();
    g.moveTo(x - w * 0.7, y1);
    g.quadraticCurveTo(x - w * 0.42, (y0 + y1) / 2, x - w * 0.3, y0);
    g.arc(x, y0, w * 0.3, Math.PI, 0);
    g.quadraticCurveTo(x + w * 0.42, (y0 + y1) / 2, x + w * 0.7, y1);
    g.fill();
  }
  g.globalAlpha = 1;
  for (let i = 0; i < 70; i++) {
    g.strokeStyle = `rgba(80,70,55,${0.08 + r() * 0.2})`;
    g.lineWidth = 0.6 + r() * 1.6;
    const x = r() * 1024;
    const y = r() * 512;
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x + (r() - 0.5) * 120, y + (r() - 0.5) * 60);
    g.stroke();
  }
  // Mugre pegada al piso.
  const s = g.createLinearGradient(0, 512, 0, 400);
  s.addColorStop(0, 'rgba(70,56,40,0.65)');
  s.addColorStop(1, 'rgba(70,56,40,0)');
  g.fillStyle = s;
  g.fillRect(0, 400, 1024, 112);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function cunete(semilla: number): THREE.Group {
  const r = azar(semilla);
  const g = new THREE.Group();
  // Perfil de abajo hacia arriba: la boca con su aro y sus nervios, y el fondo de asiento.
  const P: [number, number][] = [
    [0.143, 0], [0.152, 0.001], [0.153, 0.009], [0.147, 0.012], [0.1462, 0.028], [0.1535, 0.031], [0.1535, 0.036], [0.146, 0.039],
    [0.1455, 0.056], [0.1525, 0.059], [0.1525, 0.064], [0.145, 0.067], [0.1435, 0.095], [0.138, 0.2], [0.1325, 0.33], [0.1312, 0.368],
    [0.1285, 0.379], [0.1235, ALTO_CUNETE], [0.1165, ALTO_CUNETE], [0.1145, 0.3785], [0.06, 0.3775], [0.0005, 0.378],
  ];
  const geo = new THREE.LatheGeometry(P.map(([x, y]) => new THREE.Vector2(x, y)), 44);
  const uv = geo.attributes.uv;
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) uv.setY(i, Math.min(0.995, pos.getY(i) / ALTO_CUNETE));
  geo.computeVertexNormals();
  const color = ['#1f6f54', '#b23a2a', '#27528f'][semilla % 3];
  const m = new THREE.MeshStandardNodeMaterial({ map: pintaCunete(r, color), roughness: 0.56, metalness: 0 });
  m.name = 'cunete';
  g.add(new THREE.Mesh(geo, m));
  // El asa de alambre, echada en el piso.
  const asa = new THREE.Mesh(new THREE.TorusGeometry(0.152, 0.0024, 6, 26, Math.PI), new THREE.MeshStandardNodeMaterial({ color: 0x8d8f92, roughness: 0.42, metalness: 0.85 }));
  asa.rotation.set(Math.PI / 2 - 0.05, 0, 0);
  asa.position.y = 0.012;
  g.add(asa);
  g.rotation.y = r() * 6.28;
  return g;
}

/** Anime (poliestireno): blanco, poroso y golpeado en las esquinas. */
function pintaAnime(r: () => number): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const [c, g] = lienzo(256, 256);
  const [d, b] = lienzo(256, 256);
  g.fillStyle = '#e9e8e2';
  g.fillRect(0, 0, 256, 256);
  b.fillStyle = '#808080';
  b.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 1900; i++) {
    const x = r() * 256;
    const y = r() * 256;
    const q = 2.4 + r() * 2.6;
    const k = Math.floor(120 + r() * 60);
    b.fillStyle = `rgb(${k},${k},${k})`;
    b.beginPath();
    b.arc(x, y, q, 0, 6.3);
    b.fill();
    g.fillStyle = `rgba(150,145,130,${r() * 0.1})`;
    g.beginPath();
    g.arc(x, y, q, 0, 6.3);
    g.fill();
  }
  for (let i = 0; i < 26; i++) {
    g.fillStyle = `rgba(120,98,66,${r() * 0.16})`;
    g.beginPath();
    g.ellipse(r() * 256, 200 + r() * 60, 8 + r() * 40, 5 + r() * 16, 0, 0, 6.3);
    g.fill();
  }
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  const bump = new THREE.CanvasTexture(d);
  for (const t of [map, bump]) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = 4;
  }
  return { map, bump };
}

function cava(botella: THREE.Object3D | null, semilla: number): THREE.Group {
  const r = azar(semilla);
  const g = new THREE.Group();
  const { map, bump } = pintaAnime(r);
  const m = new THREE.MeshStandardNodeMaterial({ map, bumpMap: bump, bumpScale: 1.2, roughness: 0.92 });
  m.name = 'cava';
  const W = 0.46;
  const D = 0.32;
  const H = 0.3;
  const e = 0.032;
  const pared = (w: number, h: number, d: number, x: number, y: number, z: number): THREE.Mesh => {
    const p = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 2, 0.007), m);
    p.position.set(x, y, z);
    g.add(p);
    return p;
  };
  pared(W, 0.035, D, 0, 0.0175, 0);
  pared(W, H, e, 0, H / 2, D / 2 - e / 2);
  pared(W, H, e, 0, H / 2, -D / 2 + e / 2);
  pared(e, H, D - 2 * e, W / 2 - e / 2, H / 2, 0);
  pared(e, H, D - 2 * e, -W / 2 + e / 2, H / 2, 0);
  // La tapa recostada de un lado.
  const tapa = pared(W + 0.01, 0.04, D + 0.01, W / 2 + 0.105, 0.155, 0.02);
  tapa.rotation.z = 1.18;
  tapa.rotation.y = 0.06;
  // El hielo y las que quedan adentro.
  const hielo = new THREE.MeshStandardNodeMaterial({ color: 0xdfeaf0, roughness: 0.18, metalness: 0 });
  hielo.name = 'hielo';
  const n = 46;
  const inst = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.023, 0), hielo, n);
  const q = new THREE.Quaternion();
  const M = new THREE.Matrix4();
  for (let i = 0; i < n; i++) {
    q.setFromEuler(new THREE.Euler(r() * 6, r() * 6, r() * 6));
    const s = 0.75 + r() * 0.7;
    M.compose(new THREE.Vector3((r() - 0.5) * (W - 0.11), 0.215 + r() * 0.02, (r() - 0.5) * (D - 0.11)), q, new THREE.Vector3(s, s * 0.8, s));
    inst.setMatrixAt(i, M);
  }
  g.add(inst);
  if (botella) {
    for (let i = 0; i < 5; i++) {
      const b = botella.clone(true);
      b.position.set(-0.15 + (i % 3) * 0.14 + r() * 0.02, 0.135 + r() * 0.02, i < 3 ? -0.055 : 0.06);
      b.rotation.set((r() - 0.5) * 0.5, r() * 6, (r() - 0.5) * 0.5);
      g.add(b);
    }
  }
  return g;
}

export interface Corotos {
  group: THREE.Group;
  /** Botella para llevar en la mano: origen en la base, +Y hacia la boca. */
  botella: THREE.Group | null;
  luzBotella: ProbeLight;
}

/** Asientos en los puestos de sentarse, y una cava por acera. */
export async function buildCorotos(base: string, stage: StageInfo, asientos: { x: number; y: number; z: number }[], cavas: { x: number; y: number; z: number; giro: number }[]): Promise<Corotos> {
  const group = new THREE.Group();
  group.name = 'corotos';
  const glb = await loadGLB(`${base}assets/props/botella.glb`);
  const pone = (o: THREE.Object3D, p: { x: number; y: number; z: number }): void => {
    const luz = new ProbeLight();
    luz.update(stage.probes, p.x, p.y + 0.25, p.z, 1);
    sombras(o);
    applyDynamicLighting(o, luz, stage.light);
    group.add(o);
  };
  asientos.forEach((p, i) => {
    const c = cunete(i + 1);
    c.position.set(p.x, p.y, p.z);
    pone(c, p);
  });
  cavas.forEach((p, i) => {
    const c = cava(glb?.scene ?? null, i + 5);
    c.position.set(p.x, p.y, p.z);
    c.rotation.y = p.giro;
    pone(c, p);
  });
  let botella: THREE.Group | null = null;
  const luzBotella = new ProbeLight();
  if (glb) {
    botella = new THREE.Group();
    botella.name = 'botella_mano';
    botella.add(glb.scene.clone(true));
    botella.visible = false;
    sombras(botella);
    applyDynamicLighting(botella, luzBotella, stage.light);
    group.add(botella);
  }
  return { group, botella, luzBotella };
}
