// Personajes: cargan su modelo y la biblioteca de animaciones capturadas, y
// encima de la animacion suman lo que les da vida en el momento: la mirada que
// sigue la chapa, el parpadeo, los gestos de la cara, la boca al gritar, la
// respiracion y las manos pegadas al palo.

import * as THREE from 'three/webgpu';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { loadGLB } from './props';
import { ProbeLight, ProbeGrid, StageLight, applyDynamicLighting } from './lighting';
import { vistePiel } from './piel';
import { bota } from './memoria';
import { ArmGoal, Hand, HandPose, freeGoal, gripGoal, measureHand, moveArm, poseFingers, setSlope } from './grip';
import { BatterRig } from './batter';
import { PitcherRig } from './pitcher';
import { GenteRig } from './gente';
import type { CuerpoLibre } from './cuerpo';
import { PALO_R, CHAPA_R } from '../sim/field';

export interface ClipMeta {
  name: string;
  duration: number;
  loop: boolean;
  events: Record<string, number>;
  vectors: Record<string, number[]>;
  raw: any;
}

export interface AnimDb {
  clips: Map<string, THREE.AnimationClip>;
  meta: Map<string, ClipMeta>;
  json: any;
  refHips: number;
}

export interface CharAsset {
  name: string;
  scene: THREE.Group;
  hips: number;
  height: number;
}

const EVENT_KEYS = ['t_set', 't_leg_peak', 't_foot_plant', 't_release', 't_end_follow', 't_load', 't_swing_start', 't_contact', 't_recover'];
const VECTOR_KEYS = ['release_pos', 'release_dir', 'contact_pos', 'stride'];

export async function loadAnims(base: string): Promise<AnimDb> {
  const db: AnimDb = { clips: new Map(), meta: new Map(), json: null, refHips: 1.013 };
  try {
    const r = await fetch(`${base}assets/chars/anims.json`, { cache: 'no-cache' });
    if (r.ok && !(r.headers.get('content-type') ?? '').includes('text/html')) db.json = await r.json();
  } catch {
    db.json = null;
  }
  const glb = await loadGLB(`${base}assets/chars/anims.glb`);
  if (glb) {
    for (const c of glb.animations) {
      // Solo interesan rotaciones y la traslacion de la cadera.
      c.tracks = c.tracks.filter((t) => !/\.scale$/.test(t.name) && (!/\.position$/.test(t.name) || /^Hips\./.test(t.name)));
      if (/^(run|walk)/.test(c.name)) stripRootXZ(c);
      db.clips.set(c.name, c);
    }
  }
  const list: any[] = Array.isArray(db.json?.clips) ? db.json.clips : Object.entries(db.json?.clips ?? {}).map(([name, v]: [string, any]) => ({ name, ...v }));
  for (const raw of list) {
    const events: Record<string, number> = {};
    const vectors: Record<string, number[]> = {};
    const ev = raw.events ?? {};
    for (const k of EVENT_KEYS) {
      const v = ev[k] ?? raw[k];
      if (typeof v === 'number') events[k] = v;
    }
    for (const k of VECTOR_KEYS) {
      const v = ev[k] ?? raw[k];
      if (Array.isArray(v) && v.length >= 3) vectors[k] = v;
    }
    db.meta.set(raw.name, {
      name: raw.name,
      duration: raw.duration ?? db.clips.get(raw.name)?.duration ?? 1,
      loop: !!raw.loop,
      events,
      vectors,
      raw,
    });
  }
  for (const [name, c] of db.clips) {
    if (!db.meta.has(name)) db.meta.set(name, { name, duration: c.duration, loop: /idle|run|walk|ready|sit_/.test(name), events: {}, vectors: {}, raw: {} });
  }
  const chars = db.json?.characters ?? {};
  const first = chars.chamo ?? Object.values(chars)[0];
  if (first && typeof (first as any).hips_height === 'number') db.refHips = (first as any).hips_height;
  return db;
}

function stripRootXZ(c: THREE.AnimationClip): void {
  for (const t of c.tracks) {
    if (t.name !== 'Hips.position') continue;
    const v = t.values;
    const x0 = v[0];
    const z0 = v[2];
    for (let i = 0; i < v.length; i += 3) {
      v[i] = x0;
      v[i + 2] = z0;
    }
  }
}

export async function loadCharacter(base: string, name: string, db: AnimDb): Promise<CharAsset | null> {
  const glb = await loadGLB(`${base}assets/chars/${name}.glb`);
  if (!glb) return null;
  const info = db.json?.characters?.[name] ?? {};
  let hips = info.hips_height as number | undefined;
  if (hips === undefined) {
    const h = glb.scene.getObjectByName('Hips');
    glb.scene.updateMatrixWorld(true);
    hips = h ? h.getWorldPosition(new THREE.Vector3()).y : 1;
  }
  return { name, scene: glb.scene, hips, height: info.height ?? 1.78 };
}

// ------------------------------------------------------------------ gestos

export type Expression =
  | 'neutro'
  | 'concentrado'
  | 'esfuerzo'
  | 'sonrisa'
  | 'risa'
  | 'festejo'
  | 'burla'
  | 'grito'
  | 'rabia'
  | 'sorpresa'
  | 'chu'
  | 'pena';

const EXPRESSIONS: Record<Expression, Record<string, number>> = {
  neutro: {},
  concentrado: { browDown: 0.5, squint: 0.4 },
  esfuerzo: { grit: 0.95, browDown: 0.85, squint: 0.65 },
  sonrisa: { smile: 1.08, browUp: 0.24, squint: 0.3 },
  risa: { smile: 1.05, mouthOpen: 0.5, squint: 0.6, browUp: 0.16 },
  festejo: { mouthWide: 0.72, smile: 0.8, squint: 0.35, browUp: 0.45 },
  burla: { smirkL: 0.95, browUp: 0.45, squint: 0.15 },
  grito: { mouthWide: 1, browUp: 0.5 },
  rabia: { frown: 0.8, browDown: 0.95, grit: 0.45 },
  sorpresa: { mouthOpen: 0.65, browUp: 0.95 },
  chu: { mouthO: 1, browDown: 0.35, squint: 0.2 },
  pena: { frown: 0.7, browUp: 0.55, blinkL: 0.25, blinkR: 0.25 },
};

/** Lo que late mientras dura el gesto: el ja ja ja, el grito que sube y baja. */
const LATE: Partial<Record<Expression, { hz: number; rafaga: number; m: Record<string, number> }>> = {
  risa: { hz: 4.7, rafaga: 0.42, m: { mouthOpen: -0.36, squint: 0.18, browUp: 0.1 } },
  festejo: { hz: 1.5, rafaga: 0, m: { mouthWide: -0.38, smile: 0.2 } },
  grito: { hz: 1.9, rafaga: 0, m: { mouthWide: -0.3 } },
};

const TICS: Record<string, number>[] = [
  { browUp: 0.28 },
  { smile: 0.22, squint: 0.12 },
  { smirkL: 0.3 },
  { squint: 0.3, browDown: 0.15 },
  { mouthOpen: 0.12 },
  { mouthO: 0.18 },
  { browDown: 0.25 },
];

const MORPHS = ['blinkL', 'blinkR', 'browUp', 'browDown', 'squint', 'smile', 'smirkL', 'mouthOpen', 'mouthWide', 'mouthO', 'frown', 'grit'];

interface MorphTarget {
  mesh: THREE.Mesh;
  index: number;
}

class Face {
  private targets = new Map<string, MorphTarget[]>();
  private cur = new Map<string, number>();
  private vel = new Map<string, number>();
  private goal: Record<string, number> = {};
  private cual: Expression = 'neutro';
  private reloj = Math.random() * 9;
  private blinkT = 1.5 + Math.random() * 3;
  private blink = 0;
  private blinkPhase = 0;
  private holdT = 0;
  private after: Expression = 'neutro';
  /** Apertura de boca por la voz, 0..1. */
  talk = 0;
  /** Cuanto miran hacia abajo los ojos, 0..1: el parpado baja con ellos. */
  baja = 0;
  /** Lo chiquito que hace una cara sin que nadie se lo pida: una ceja, media sonrisa. */
  private tic: Record<string, number> = {};
  private ticT = Math.random() * 2;
  readonly has: boolean;

  constructor(root: THREE.Object3D) {
    root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh || !m.morphTargetDictionary || !m.morphTargetInfluences) return;
      for (const name of Object.keys(m.morphTargetDictionary)) {
        const list = this.targets.get(name) ?? [];
        list.push({ mesh: m, index: m.morphTargetDictionary[name] });
        this.targets.set(name, list);
      }
    });
    this.has = this.targets.size > 0;
    for (const n of MORPHS) {
      this.cur.set(n, 0);
      this.vel.set(n, 0);
    }
  }

  /** Cambia el gesto. Con `hold`, vuelve a `after` cuando pasa ese tiempo. */
  set(e: Expression, hold = 0, after: Expression = 'neutro'): void {
    this.goal = EXPRESSIONS[e];
    this.cual = e;
    this.holdT = hold;
    this.after = after;
  }

  forceBlink(): void {
    if (this.blinkPhase === 0) this.blinkPhase = 0.0001;
  }

  update(dt: number): void {
    if (!this.has) return;
    if (this.holdT > 0) {
      this.holdT -= dt;
      if (this.holdT <= 0) this.goal = EXPRESSIONS[(this.cual = this.after)];
    }
    this.reloj += dt;
    const L = LATE[this.cual];
    // La risa viene por rafagas, con su pausa para agarrar aire.
    const late = L ? (0.5 - 0.5 * Math.cos(this.reloj * L.hz * Math.PI * 2)) * (L.rafaga ? Math.min(1, Math.max(0, 0.5 + 1.6 * Math.sin(this.reloj * L.rafaga * Math.PI * 2))) : 1) : 0;
    // Parpadeo: cierra rapido, abre mas lento. A veces doble.
    this.blinkT -= dt;
    if (this.blinkT <= 0 && this.blinkPhase === 0) {
      this.blinkPhase = 0.0001;
      this.blinkT = Math.random() < 0.18 ? 0.28 : 2.2 + Math.random() * 3.6;
    }
    if (this.blinkPhase > 0) {
      this.blinkPhase += dt;
      const p = this.blinkPhase;
      this.blink = p < 0.06 ? p / 0.06 : p < 0.1 ? 1 : Math.max(0, 1 - (p - 0.1) / 0.13);
      if (p > 0.24) {
        this.blinkPhase = 0;
        this.blink = 0;
      }
    }
    this.ticT -= dt;
    if (this.ticT <= 0) {
      const quieto = Object.keys(this.tic).length > 0;
      this.tic = quieto ? {} : { ...TICS[Math.floor(Math.random() * TICS.length)] };
      this.ticT = quieto ? 1.1 + Math.random() * 3.4 : 0.35 + Math.random() * 0.9;
    }
    // Resorte un poco subamortiguado: el gesto llega con un rebote minimo, como en la vida.
    const k = 150;
    const d = 19;
    for (const n of MORPHS) {
      let target = Math.max(this.goal[n] ?? 0, this.tic[n] ?? 0);
      if (n === 'mouthOpen') target = Math.max(target, this.talk * 0.85);
      if (n === 'mouthWide') target = Math.max(target, this.talk * 0.3);
      let x = this.cur.get(n)!;
      let v = this.vel.get(n)!;
      v += (k * (target - x) - d * v) * dt;
      x += v * dt;
      this.cur.set(n, x);
      this.vel.set(n, v);
      let out = x;
      if (L?.m[n]) out += L.m[n] * late * Math.min(1, x / Math.max(0.1, this.goal[n] ?? 0.1));
      if (n === 'blinkL' || n === 'blinkR') out = Math.max(out + this.baja * 0.34 * (1 - out), this.blink);
      const list = this.targets.get(n);
      if (list) for (const t of list) t.mesh.morphTargetInfluences![t.index] = Math.min(1.2, Math.max(0, out));
    }
  }
}

// --------------------------------------------------------------------- actor

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _v4 = new THREE.Vector3();
const _q1 = new THREE.Quaternion();
const _q2 = new THREE.Quaternion();
const _q3 = new THREE.Quaternion();
const _m1 = new THREE.Matrix4();

/** Cuanto manda cada pose de los dedos ahora mismo, y a donde va. */
interface FingerMix {
  grip: number;
  pinch: number;
  soft: number;
  want: HandPose;
  speed: number;
}


export interface PlayOpts {
  fade?: number;
  loop?: boolean;
  speed?: number;
  at?: number;
  /** Si no hay ese clip, probar estos. */
  or?: string[];
  /** Quedarse en el ultimo cuadro al terminar. */
  clamp?: boolean;
}

export interface Outfit {
  /** Color de la franela. */
  top?: number;
  /** Tono del pantalon, encima de su propia tela. */
  bottom?: number;
  /** Cuanto se aclara u oscurece la piel, por canal. */
  piel?: [number, number, number];
  /** Proporciones de la cabeza: ancho, alto y fondo. */
  cabeza?: [number, number, number];
}

export class Actor {
  readonly root = new THREE.Group();
  readonly model: THREE.Object3D;
  readonly mixer: THREE.AnimationMixer;
  readonly bones: Record<string, THREE.Bone> = {};
  readonly probe = new ProbeLight();
  readonly face: Face;
  readonly asset: CharAsset;
  private db: AnimDb;
  private actions = new Map<string, THREE.AnimationAction>();
  private current: THREE.AnimationAction | null = null;
  currentName = '';
  readonly hands: { L: Hand | null; R: Hand | null } = { L: null, R: null };
  private mix: { L: FingerMix; R: FingerMix } = {
    L: { grip: 0, pinch: 0, soft: 1, want: 'soft', speed: 10 },
    R: { grip: 0, pinch: 0, soft: 1, want: 'soft', speed: 10 },
  };
  /** Postura de bateo, encima de los clips. */
  readonly rig: BatterRig;
  /** Envio del pitcher, encima de los clips. */
  readonly pitch: PitcherRig;
  /** Todo lo demas que hace una persona: esperar, correr, celebrar, agarrar la chapa. */
  readonly gente: GenteRig;
  private restQ: Record<string, THREE.Quaternion> = {};
  private clean: { b: THREE.Bone; q: THREE.Quaternion }[] = [];
  private hipsBone: THREE.Bone | null = null;
  private hipsClean = new THREE.Vector3();
  /** Hacia donde mira la cabeza, en mundo. Llega con retraso, como de verdad. */
  private gaze = new THREE.Vector3(0, 0, 1);
  private gazeOut = new THREE.Vector3(0, 0, 1);
  private gazeReady = false;
  /** Los ojos no se quedan pegados a un punto: dan saltitos alrededor. */
  private salto = new THREE.Vector3();
  private saltoT = 0;
  /** Gesto de cabeza en curso: decir que no, asentir, buscar aire arriba. */
  private headMove: { kind: 'no' | 'si' | 'arriba' | 'abajo'; t: number; dur: number } | null = null;
  private chest: THREE.Bone | null = null;
  /** Frente del pecho y de la cabeza en el espacio de su hueso, medidos en reposo. */
  private chestF = new THREE.Vector3(0, 0, 1);
  private headF = new THREE.Vector3(0, 0, 1);
  private eyeFL = new THREE.Vector3(0, 0, 1);
  private eyeFR = new THREE.Vector3(0, 0, 1);
  // mirada
  private lookTarget = new THREE.Vector3();
  private lookW = 0;
  private lookGoal = 0;
  private eyeL: THREE.Bone | null = null;
  private eyeR: THREE.Bone | null = null;
  private eyeRestL = new THREE.Quaternion();
  private eyeRestR = new THREE.Quaternion();
  // palo en las manos
  batIK = 0;
  private batIKGoal = 0;
  /** Donde quedo el palo despues de acercarlo a la mano. */
  readonly batKnob = new THREE.Vector3();
  readonly batDir = new THREE.Vector3(0, 1, 0);
  private breath = Math.random() * 6;
  private scaleHips = 1;
  private facingGoal = 0;
  private posGoal = new THREE.Vector3();
  private hasGoal = false;
  timeScale = 1;

  constructor(asset: CharAsset, db: AnimDb, light: StageLight, instance = true) {
    this.asset = asset;
    this.db = db;
    this.model = instance ? cloneSkinned(asset.scene) : asset.scene;
    this.root.add(this.model);
    this.root.name = 'actor_' + asset.name;
    this.model.traverse((o) => {
      if ((o as THREE.Bone).isBone) this.bones[o.name] = o as THREE.Bone;
      const m = o as THREE.SkinnedMesh;
      if (m.isMesh) {
        m.castShadow = !/eyelash|eyebrow|eyes|teeth|tongue/i.test(m.name);
        m.receiveShadow = true;
        m.frustumCulled = false;
        // Cada instancia necesita sus materiales: la luz de sonda es por personaje.
        m.material = Array.isArray(m.material) ? m.material.map((x) => x.clone()) : m.material.clone();
        const mats = Array.isArray(m.material) ? m.material : [m.material];
        for (const mt of mats) {
          const a = mt as any;
          if (/eyelash|eyebrow|hair/i.test(mt.name)) {
            a.alphaTest = Math.max(a.alphaTest ?? 0, 0.35);
            a.transparent = false;
            a.side = THREE.DoubleSide;
            a.alphaToCoverage = true;
          }
        }
      }
    });
    applyDynamicLighting(this.model, this.probe, light, true);
    vistePiel(this.model);
    this.mixer = new THREE.AnimationMixer(this.model);
    this.face = new Face(this.model);
    this.scaleHips = asset.hips / db.refHips;
    this.eyeL = this.bones['LeftEye'] ?? null;
    this.eyeR = this.bones['RightEye'] ?? null;
    if (this.eyeL) this.eyeRestL.copy(this.eyeL.quaternion);
    if (this.eyeR) this.eyeRestR.copy(this.eyeR.quaternion);
    this.model.updateMatrixWorld(true);
    const skins: THREE.SkinnedMesh[] = [];
    this.model.traverse((o) => {
      if ((o as THREE.SkinnedMesh).isSkinnedMesh) skins.push(o as THREE.SkinnedMesh);
    });
    this.hands.L = measureHand(this.bones, 'Left', PALO_R, CHAPA_R, skins);
    this.hands.R = measureHand(this.bones, 'Right', PALO_R, CHAPA_R, skins);
    this.chest = this.bones['Spine2'] ?? this.bones['Spine1'] ?? null;
    // El modelo en reposo mira a +Z: de ahi sale el frente de cada hueso.
    const front = (b: THREE.Bone | null, out: THREE.Vector3): void => {
      if (b) out.set(0, 0, 1).applyQuaternion(b.getWorldQuaternion(new THREE.Quaternion()).invert()).normalize();
    };
    front(this.chest, this.chestF);
    front(this.bones['Head'] ?? null, this.headF);
    front(this.eyeL, this.eyeFL);
    front(this.eyeR, this.eyeFR);
    for (const n of ['Neck', 'Head']) if (this.bones[n]) this.restQ[n] = this.bones[n].getWorldQuaternion(new THREE.Quaternion());
    for (const n in this.bones) this.clean.push({ b: this.bones[n], q: this.bones[n].quaternion.clone() });
    this.hipsBone = this.bones['Hips'] ?? null;
    if (this.hipsBone) this.hipsClean.copy(this.hipsBone.position);
    this.rig = new BatterRig({ bones: this.bones, root: this.root });
    this.pitch = new PitcherRig({ bones: this.bones, root: this.root });
    this.gente = new GenteRig({ bones: this.bones, root: this.root });
    const rh = this.hands.R;
    if (rh) this.pitch.chapa.set(rh.pinchC.dot(rh.f), rh.pinchC.dot(rh.a), rh.pinchC.dot(rh.p));
  }

  // ----------------------------------------------------------- animacion

  has(name: string): boolean {
    return this.db.clips.has(name);
  }

  meta(name: string): ClipMeta | undefined {
    return this.db.meta.get(name);
  }

  private resolve(name: string, or?: string[]): string | null {
    if (this.db.clips.has(name)) return name;
    for (const o of or ?? []) if (this.db.clips.has(o)) return o;
    return null;
  }

  private action(name: string): THREE.AnimationAction {
    let a = this.actions.get(name);
    if (!a) {
      let clip = this.db.clips.get(name)!;
      if (Math.abs(this.scaleHips - 1) > 0.01) {
        clip = clip.clone();
        for (const t of clip.tracks) if (t.name === 'Hips.position') for (let i = 0; i < t.values.length; i++) t.values[i] *= this.scaleHips;
      }
      a = this.mixer.clipAction(clip);
      this.actions.set(name, a);
    }
    return a;
  }

  /** Pasa a un clip con mezcla suave. Devuelve el nombre real que quedo sonando. */
  play(name: string, o: PlayOpts = {}): string | null {
    const real = this.resolve(name, o.or);
    if (!real) return null;
    const meta = this.db.meta.get(real);
    const loop = o.loop ?? meta?.loop ?? false;
    const a = this.action(real);
    const fade = o.fade ?? 0.25;
    if (this.current === a && loop) {
      a.timeScale = o.speed ?? 1;
      a.paused = false;
      return real;
    }
    a.enabled = true;
    a.paused = false;
    a.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
    a.clampWhenFinished = o.clamp ?? !loop;
    a.timeScale = o.speed ?? 1;
    a.reset();
    if (o.at !== undefined) a.time = o.at;
    a.setEffectiveWeight(1);
    if (this.current && this.current !== a && fade > 0) {
      a.play();
      this.current.crossFadeTo(a, fade, false);
    } else {
      if (this.current && this.current !== a) this.current.stop();
      a.play();
    }
    this.current = a;
    this.currentName = real;
    return real;
  }

  /** Deja el clip quieto en un instante, para manejarlo a mano (el impulso del pitcher). */
  scrub(name: string, t: number, fade = 0.2, or?: string[]): string | null {
    const real = this.resolve(name, or);
    if (!real) return null;
    const a = this.action(real);
    if (this.current !== a) {
      a.enabled = true;
      a.setLoop(THREE.LoopOnce, 1);
      a.clampWhenFinished = true;
      a.reset();
      a.setEffectiveWeight(1);
      a.play();
      if (this.current && fade > 0) this.current.crossFadeTo(a, fade, false);
      else if (this.current) this.current.stop();
      this.current = a;
      this.currentName = real;
    }
    a.paused = true;
    a.time = Math.max(0, Math.min(a.getClip().duration - 0.001, t));
    return real;
  }

  /** Suelta un clip pausado para que siga solo. */
  resume(speed = 1): void {
    if (this.current) {
      this.current.paused = false;
      this.current.timeScale = speed;
    }
  }

  get clipTime(): number {
    return this.current ? this.current.time : 0;
  }

  set clipTime(t: number) {
    if (this.current) this.current.time = t;
  }

  get clipDone(): boolean {
    const a = this.current;
    if (!a) return true;
    return a.loop === THREE.LoopOnce && a.time >= a.getClip().duration - 0.02;
  }

  setSpeed(s: number): void {
    if (this.current) this.current.timeScale = s;
  }

  // ------------------------------------------------------------- posicion

  place(x: number, y: number, z: number, facing: number): void {
    this.root.position.set(x, y, z);
    this.root.rotation.y = facing;
    this.posGoal.set(x, y, z);
    this.facingGoal = facing;
    this.hasGoal = false;
  }

  /** Para los que corren: sigue una posicion y un rumbo con suavizado. */
  follow(x: number, y: number, z: number, facing: number): void {
    this.posGoal.set(x, y, z);
    this.facingGoal = facing;
    this.hasGoal = true;
  }

  /** Que nadie mas mueva la raiz: camina por su cuenta. */
  stay(): void {
    this.hasGoal = false;
    this.posGoal.copy(this.root.position);
    this.facingGoal = this.root.rotation.y;
  }

  // -------------------------------------------------------------- mirada

  lookAt(p: { x: number; y: number; z: number } | null, weight = 1): void {
    if (!p) {
      this.lookGoal = 0;
      return;
    }
    this.lookTarget.set(p.x, p.y, p.z);
    this.lookGoal = weight;
  }

  /** Que la cabeza empiece ya mirando a donde toca (cortes de camara). */
  settleGaze(): void {
    this.gazeReady = false;
    this.lookW = this.lookGoal;
  }

  // ---------------------------------------------------------------- palo

  holdBat(knob: THREE.Vector3, dir: THREE.Vector3, weight = 1): void {
    this.batKnob.copy(knob);
    this.batDir.copy(dir);
    this.batIKGoal = weight;
    this.setHand('L', 'grip', 16);
    // La de arriba suelta cuando el swing capturado la suelta.
    const on = this.rig.two > 0.5;
    this.setHand('R', on ? 'grip' : 'soft', on ? 16 : 26);
  }

  /** Suelta el palo. Con keep se lo queda en una mano. */
  releaseBat(keep: 'L' | 'R' | null = null): void {
    this.batIKGoal = 0;
    for (const s of ['L', 'R'] as const) if (this.mix[s].want === 'grip' && s !== keep) this.setHand(s, 'soft', 9);
    if (keep) this.setHand(keep, 'grip', 16);
  }

  /** Que hacen los dedos de una mano: cerrar en el palo, pellizcar la chapa o ir sueltos. */
  setHand(side: 'L' | 'R', pose: HandPose, speed = 10): void {
    this.mix[side].want = pose;
    this.mix[side].speed = speed;
  }

  /** Donde queda un palo sujeto en un solo puno. */
  stickInHand(side: 'L' | 'R', knob: THREE.Vector3, dir: THREE.Vector3): boolean {
    const h = this.hands[side];
    if (!h) return false;
    setSlope(h, 0.55);
    dir.copy(h.gripD).transformDirection(h.hand.matrixWorld);
    knob.copy(h.gripC).applyMatrix4(h.hand.matrixWorld).addScaledVector(dir, -(h.toPinky + 0.03));
    return true;
  }

  /** Le pone (o le quita) una botella en la mano derecha, agarrada por el cuello. */
  botella(si: boolean, alto = 0.15, agarre = 0.106): void {
    const h = this.hands.R;
    if (!si || !h) {
      if (this.gente.boca) this.setHand('R', 'soft', 12);
      this.gente.boca = null;
      return;
    }
    setSlope(h, 0.2);
    const b = h.gripC.clone().addScaledVector(h.gripD, alto - agarre);
    this.gente.boca = new THREE.Vector3(b.dot(h.f), b.dot(h.a), b.dot(h.p));
    this.setHand('R', 'grip', 60);
  }

  /** Donde va la botella: base y direccion de la boca, en mundo. */
  botellaEn(base: THREE.Vector3, dir: THREE.Vector3, agarre = 0.106): void {
    const h = this.hands.R!;
    setSlope(h, 0.2);
    dir.copy(h.gripD).transformDirection(h.hand.matrixWorld);
    base.copy(h.gripC).applyMatrix4(h.hand.matrixWorld).addScaledVector(dir, -agarre);
  }

  /** Los labios, en el espacio del personaje: debajo de los ojos y un poco adelante. */
  private labios(out: THREE.Vector3): void {
    const head = this.bones['Head'];
    if (!head || !this.eyeL || !this.eyeR || !this.restQ['Head']) return;
    const q = head.getWorldQuaternion(_q2).multiply(_q3.copy(this.restQ['Head']).invert());
    this.eyeL.getWorldPosition(out).add(this.eyeR.getWorldPosition(_v1)).multiplyScalar(0.5);
    const k = this.root.scale.x;
    out.add(_v1.set(0, -0.069 * k, 0.026 * k).applyQuaternion(q));
    this.root.worldToLocal(out);
  }

  /** Punto de pellizco de una mano, en mundo. */
  pinchPoint(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    const h = this.hands[side];
    if (!h) return out.copy(this.root.position).setY(this.root.position.y + 1.2);
    return out.copy(h.pinchC).applyMatrix4(h.hand.matrixWorld);
  }

  /** Hacia donde mira la cara de la chapa pellizcada. */
  pinchNormal(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    const h = this.hands[side];
    if (!h) return out.set(0, 1, 0);
    return out.copy(h.pinchN).transformDirection(h.hand.matrixWorld);
  }

  palmPoint(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    const h = this.hands[side];
    if (!h) return out.copy(this.root.position).setY(this.root.position.y + 1.0);
    return out.copy(h.palm).applyMatrix4(h.hand.matrixWorld);
  }

  headPoint(out: THREE.Vector3): THREE.Vector3 {
    const h = this.bones['Head'];
    if (!h) return out.copy(this.root.position).setY(this.root.position.y + 1.65);
    return h.getWorldPosition(out).add(_v4.set(0, 0.09, 0));
  }

  setOutfit(o: Outfit): void {
    this.model.traverse((x) => {
      const m = x as THREE.Mesh;
      if (!m.isMesh) return;
      const mats = Array.isArray(m.material) ? m.material : [m.material];
      for (const mt of mats) {
        const a = mt as any;
        if (o.top !== undefined && /top|shirt|franela/i.test(mt.name + m.name)) a.color?.setHex(o.top);
        if (o.bottom !== undefined && /bottom|short|pant/i.test(mt.name + m.name)) a.color?.setHex(o.bottom);
        if (o.piel && /skin/i.test(mt.name)) a.color?.setRGB(...o.piel);
      }
    });
    if (o.cabeza) this.bones['Head']?.scale.set(...o.cabeza);
  }

  /** Un gesto con la cabeza, encima de lo que este haciendo. */
  gesture(kind: 'no' | 'si' | 'arriba' | 'abajo', dur = 1.1): void {
    this.headMove = { kind, t: 0, dur };
  }

  /** De pie, con las manos libres y sin postura de bateo. */
  stand(): void {
    this.rig.idle();
    this.pitch.idle();
    this.gente.idle();
    this.batIK = this.batIKGoal = 0;
    this.headMove = null;
    this.setHand('L', 'soft', 60);
    this.setHand('R', 'soft', 60);
  }

  // -------------------------------------------------------------- por cuadro

  update(dt: number, grid: ProbeGrid): void {
    const sdt = dt * this.timeScale;
    if (this.hasGoal) {
      const k = Math.min(1, dt * 14);
      this.root.position.lerp(this.posGoal, k);
      let d = this.facingGoal - this.root.rotation.y;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      this.root.rotation.y += d * Math.min(1, dt * 9);
    }
    // Volver a la pose limpia del clip antes de avanzar: el mezclador solo
    // escribe lo que cambia, y sin esto los ajustes se acumularian.
    for (const k of this.clean) k.b.quaternion.copy(k.q);
    if (this.hipsBone) this.hipsBone.position.copy(this.hipsClean);
    this.mixer.update(sdt);
    for (const k of this.clean) k.q.copy(k.b.quaternion);
    if (this.hipsBone) this.hipsClean.copy(this.hipsBone.position);
    this.gente.step(sdt);
    this.breathe(sdt);
    this.root.updateMatrixWorld(true);
    this.updateGaze(sdt);
    for (const r of [this.rig, this.pitch, this.gente]) {
      if (r.w <= 0.001) continue;
      const g = this.gazeOut.clone().applyQuaternion(this.root.getWorldQuaternion(_q1).invert());
      r.apply(g);
      this.root.updateMatrixWorld(true);
    }

    this.batIK += (this.batIKGoal - this.batIK) * Math.min(1, dt * 12);
    if (this.batIK > 0.01) this.solveBat();
    if (this.pitch.w > 0.001) this.solveManos(this.pitch);
    if (this.gente.w > 0.001) {
      if (this.gente.boca) this.labios(this.gente.labios);
      this.solveManos(this.gente);
    }
    this.solveFingers(dt);

    this.lookW += (this.lookGoal - this.lookW) * Math.min(1, dt * 5);
    if (this.lookW > 0.01) this.solveLook(dt);
    else this.restEyes(dt);

    this.face.update(sdt);
    const p = this.root.position;
    this.probe.update(grid, p.x, p.y + 1.0, p.z, dt);
  }

  private breathe(dt: number): void {
    this.breath += dt * 1.35;
    const s = Math.sin(this.breath);
    const sp = this.bones['Spine2'];
    if (sp) {
      _q1.setFromAxisAngle(_v1.set(1, 0, 0), s * 0.012);
      sp.quaternion.multiply(_q1);
    }
    for (const n of ['LeftShoulder', 'RightShoulder']) {
      const b = this.bones[n];
      if (b) {
        _q1.setFromAxisAngle(_v1.set(0, 0, 1), (n[0] === 'L' ? 1 : -1) * s * 0.008);
        b.quaternion.multiply(_q1);
      }
    }
  }

  /** Gira un hueso para que una direccion suya en mundo quede en otra, con peso. */
  private aimBone(bone: THREE.Bone, from: THREE.Vector3, to: THREE.Vector3, w: number): void {
    _q1.setFromUnitVectors(from, to);
    if (w < 1) _q1.slerp(_q2.identity(), 1 - w);
    // delta en mundo -> local: q_local' = parentInv * delta * parent * q_local
    const parent = bone.parent!;
    parent.getWorldQuaternion(_q2);
    _q3.copy(_q2).invert().multiply(_q1).multiply(_q2);
    bone.quaternion.premultiply(_q3);
    bone.updateWorldMatrix(false, true);
  }

  private solveBat(): void {
    const w = this.batIK;
    const L = this.hands.L;
    const R = this.hands.R;
    if (!L || !R) return;
    const scale = this.root.scale.x;
    // Los dos punos pegados, centrados donde la simulacion pone las manos.
    const span = (L.toIndex + R.toPinky) * scale;
    const c = 0.115;
    const pole = _v1;
    const palm = _v2;
    this.acercaPalo(L, R, c, span, scale);
    const P = _v3.copy(this.batKnob).addScaledVector(this.batDir, c - span / 2);
    this.rig.elbow('L', pole);
    gripGoal(L, P, this.batDir, this.rig.palm('L', palm), pole, scale, this.goalA);
    moveArm(L, this.goalA, pole, w, scale);
    const two = this.rig.two;
    this.rig.elbow('R', pole);
    const g = this.goalA;
    if (two > 0.001) {
      P.copy(this.batKnob).addScaledVector(this.batDir, c + span / 2);
      gripGoal(R, P, this.batDir, this.rig.palm('R', palm), pole, scale, g);
    }
    if (two < 0.999) {
      // Solto: la mano sigue sola por donde iba la del profesional.
      const reach = (R.l1 + R.l2) * scale;
      const wrist = new THREE.Vector3();
      const fingers = new THREE.Vector3();
      this.rig.free(wrist, fingers, palm);
      wrist.multiplyScalar(reach).add(R.arm.getWorldPosition(new THREE.Vector3()));
      freeGoal(R, wrist, fingers, palm, this.goalB);
      if (two > 0.001) {
        g.w.lerp(this.goalB.w, 1 - two);
        g.q.slerp(this.goalB.q, 1 - two);
      } else {
        g.w.copy(this.goalB.w);
        g.q.copy(this.goalB.q);
      }
    }
    moveArm(R, g, pole, w, scale);
  }

  /**
   * El palo va donde va la mano. El profesional termina con el brazo estirado y
   * nuestra gente tiene otros largos: si no alcanza, el palo se acerca. Al reves
   * quedaba flotando a un palmo del puno.
   */
  private acercaPalo(L: Hand, R: Hand, c: number, span: number, scale: number): void {
    const two = this.rig.two;
    const pole = _v1;
    const palm = _v2;
    const P = _v3;
    const S = _v4;
    for (let i = 0; i < 3; i++) {
      let falta = 0;
      for (const [h, side, k] of [[L, 'L', 1], [R, 'R', two]] as [Hand, 'L' | 'R', number][]) {
        if (k < 0.02) continue;
        P.copy(this.batKnob).addScaledVector(this.batDir, side === 'L' ? c - span / 2 : c + span / 2);
        this.rig.elbow(side, pole);
        gripGoal(h, P, this.batDir, this.rig.palm(side, palm), pole, scale, this.goalB);
        h.arm.getWorldPosition(S);
        const d = P.copy(this.goalB.w).sub(S);
        const D = d.length();
        const over = (D - (h.l1 + h.l2) * scale * 0.986) * k * this.batIK;
        if (over <= 0.0005) continue;
        this.batKnob.addScaledVector(d, -over / D);
        falta = Math.max(falta, over);
      }
      if (falta < 0.002) break;
    }
  }

  /** Los brazos van a donde iban los de la captura. */
  private solveManos(r: CuerpoLibre): void {
    const scale = this.root.scale.x;
    for (const side of ['L', 'R'] as const) {
      const h = this.hands[side];
      if (!h) continue;
      h.arm.getWorldPosition(_v4);
      r.muneca(side, _v4, _v1);
      r.mano(side, _v2, _v3);
      freeGoal(h, _v1, _v2, _v3, this.goalA);
      moveArm(h, this.goalA, r.elbow(side, _v4), r.w, scale);
    }
  }

  /** El cuerpo queda libre para lo que haga falta, desde donde lo tenia el que mandaba. */
  tomar(): void {
    const g = this.gente;
    if (g.goal > 0) return;
    const de = this.rig.w > 0.05 ? this.rig : this.pitch.w > 0.05 ? this.pitch : null;
    if (de) g.empieza(this.hands, de);
    else g.planta('idle_stand');
    this.rig.idle();
    this.pitch.idle();
    this.batIK = this.batIKGoal = 0;
  }

  /** Vuelve a ser el pitcher, desde como este parado. */
  aLanzar(): void {
    if (this.gente.w < 0.05) return;
    this.pitch.copiar(this.hands, this.gente);
    this.pitch.retomar();
    this.gente.idle();
  }

  private goalA: ArmGoal = { w: new THREE.Vector3(), q: new THREE.Quaternion() };
  private goalB: ArmGoal = { w: new THREE.Vector3(), q: new THREE.Quaternion() };

  private solveFingers(dt: number): void {
    for (const s of ['L', 'R'] as const) {
      const h = this.hands[s];
      if (!h) continue;
      const m = this.mix[s];
      const k = 1 - Math.exp(-dt * m.speed);
      m.grip += ((m.want === 'grip' ? 1 : 0) - m.grip) * k;
      m.pinch += ((m.want === 'pinch' ? 1 : 0) - m.pinch) * k;
      poseFingers(h, 'soft', 0.85);
      poseFingers(h, 'pinch', m.pinch);
      poseFingers(h, 'grip', m.grip);
      h.hand.updateWorldMatrix(false, true);
    }
  }

  /** La cabeza persigue lo que mira con un poco de inercia; los ojos se adelantan. */
  private updateGaze(dt: number): void {
    const head = this.bones['Head'];
    if (!head || !this.chest) return;
    const hp = head.getWorldPosition(_v1);
    const cf = _v4.copy(this.chestF).applyQuaternion(this.chest.getWorldQuaternion(_q2));
    const want = _v2;
    if (this.lookGoal > 0.01) {
      want.copy(this.lookTarget).sub(hp);
      if (want.lengthSq() < 1e-4) want.copy(cf);
      want.normalize();
    } else want.copy(cf);
    // Con un cuerpo de captura el limite lo pone el pecho de verdad (ver Cuerpo.cabeza).
    const libre = Math.max(this.rig.w, this.pitch.w, this.gente.w) > 0.5;
    const flatC = Math.atan2(cf.x, cf.z);
    const yawW = Math.atan2(want.x, want.z);
    let dy = yawW - flatC;
    dy = Math.atan2(Math.sin(dy), Math.cos(dy));
    const lim = 1.36;
    if (!libre && Math.abs(dy) > lim) {
      const y = flatC + Math.sign(dy) * lim;
      const h = Math.hypot(want.x, want.z);
      want.set(Math.sin(y) * h, want.y, Math.cos(y) * h);
    }
    want.y = Math.max(-0.82, Math.min(0.62, want.y));
    want.normalize();
    if (!this.gazeReady) {
      this.gaze.copy(want);
      this.gazeReady = true;
    }
    this.gaze.lerp(want, 1 - Math.exp(-dt * 10));
    if (this.gaze.lengthSq() < 0.01) this.gaze.copy(want);
    this.gaze.normalize();
    this.gazeOut.copy(this.gaze);
    const m = this.headMove;
    if (m) {
      m.t += dt;
      const u = m.t / m.dur;
      if (u >= 1) this.headMove = null;
      else {
        const env = Math.sin(Math.PI * Math.min(1, u)) ** 0.7;
        const right = _v3.set(this.gaze.z, 0, -this.gaze.x).normalize();
        if (m.kind === 'no') this.gazeOut.applyAxisAngle(_v4.set(0, 1, 0), Math.sin(u * Math.PI * 5) * 0.3 * env);
        else if (m.kind === 'si') this.gazeOut.applyAxisAngle(right, (0.5 - 0.5 * Math.cos(u * Math.PI * 4)) * 0.26 * env);
        else this.gazeOut.applyAxisAngle(right, (m.kind === 'abajo' ? 0.55 : -0.5) * env);
      }
    }
  }

  private solveLook(dt: number): void {
    const head = this.bones['Head'];
    const neck = this.bones['Neck'];
    if (!head) return;
    // Con la postura de bateo la cabeza ya quedo puesta; solo faltan los ojos.
    const w = this.lookW * (1 - Math.max(this.rig.w, this.pitch.w, this.gente.w));
    if (w > 0.01 && this.restQ['Head']) {
      const cur = head.getWorldQuaternion(new THREE.Quaternion());
      // La cabeza busca la vertical: nadie mira un pitcheo con la cabeza ladeada.
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cur.clone().multiply(this.restQ['Head'].clone().invert())).lerp(_v3.set(0, 1, 0), 0.6).normalize();
      const x = new THREE.Vector3().crossVectors(up, this.gazeOut).normalize();
      const y = new THREE.Vector3().crossVectors(this.gazeOut, x);
      _m1.makeBasis(x, y, this.gazeOut);
      const look = new THREE.Quaternion().setFromRotationMatrix(_m1);
      const goalH = look.clone().multiply(this.restQ['Head']);
      if (neck && this.restQ['Neck']) {
        const nq = neck.getWorldQuaternion(new THREE.Quaternion());
        nq.slerp(look.clone().multiply(this.restQ['Neck']), 0.4 * w);
        neck.quaternion.copy(neck.parent!.getWorldQuaternion(_q2).invert().multiply(nq));
        neck.updateWorldMatrix(false, true);
      }
      cur.slerp(goalH, w * 0.95);
      head.quaternion.copy(head.parent!.getWorldQuaternion(_q2).invert().multiply(cur));
      head.updateWorldMatrix(false, true);
    }
    this.saltoT -= dt;
    if (this.saltoT <= 0) {
      const k = Math.random() < 0.3 ? 0.055 : 0.02;
      this.salto.set((Math.random() - 0.5) * 2 * k, (Math.random() - 0.5) * k, (Math.random() - 0.5) * 2 * k);
      this.saltoT = 0.25 + Math.random() * 1.3;
    }
    const arriba = _v4.set(0, 1, 0);
    if (this.restQ['Head']) arriba.applyQuaternion(head.getWorldQuaternion(new THREE.Quaternion()).multiply(this.restQ['Head'].clone().invert()));
    let baja = 0;
    // Los ojos terminan el trabajo: llegan primero y mas lejos.
    for (const [eye, rest, front] of [
      [this.eyeL, this.eyeRestL, this.eyeFL],
      [this.eyeR, this.eyeRestR, this.eyeFR],
    ] as [THREE.Bone | null, THREE.Quaternion, THREE.Vector3][]) {
      if (!eye) continue;
      eye.quaternion.copy(rest);
      eye.updateWorldMatrix(true, false);
      const ep = eye.getWorldPosition(new THREE.Vector3());
      const ef = front.clone().applyQuaternion(eye.getWorldQuaternion(new THREE.Quaternion()));
      const et = this.lookTarget.clone().sub(ep).normalize().add(this.salto).normalize();
      const ea = ef.angleTo(et);
      const lim = 0.5;
      // Lo que esta muy atras no se busca con el rabo del ojo.
      const alcanza = 1 - Math.min(1, Math.max(0, (ea - 1.05) / 0.6));
      if (ea > lim) et.copy(ef).lerp(et, lim / ea).normalize();
      baja = Math.max(baja, (-et.dot(arriba) - 0.06) / 0.34);
      // Doblado de la risa no va a estar pendiente de la jugada.
      this.aimBone(eye, ef, et, alcanza * this.lookW * (1 - this.gente.w * (1 - this.gente.atencion) * 0.8));
    }
    this.face.baja += (Math.min(1, Math.max(0, baja)) - this.face.baja) * Math.min(1, dt * 16);
  }

  private restEyes(dt: number): void {
    this.face.baja *= Math.exp(-dt * 8);
    if (this.eyeL) this.eyeL.quaternion.slerp(this.eyeRestL, Math.min(1, dt * 8));
    if (this.eyeR) this.eyeR.quaternion.slerp(this.eyeRestR, Math.min(1, dt * 8));
  }

  /** Sus materiales son propios; la geometria y las texturas son del molde y se quedan. */
  dispose(): void {
    this.mixer.stopAllAction();
    bota(this.root, true);
  }
}

/** Un muneco de palitos para cuando no hay modelo: el juego igual se puede jugar. */
export function makeDummyAsset(): CharAsset {
  const scene = new THREE.Group();
  const mat = new THREE.MeshStandardNodeMaterial({ color: 0xc98a5a, roughness: 0.8 });
  mat.name = 'dummy_top';
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.85, 4, 10), mat);
  body.position.y = 0.95;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.12, 12, 10), mat);
  head.position.y = 1.68;
  scene.add(body, head);
  return { name: 'dummy', scene, hips: 1.013, height: 1.8 };
}
