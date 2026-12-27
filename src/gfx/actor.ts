// Personajes: cargan su modelo y la biblioteca de animaciones capturadas, y
// encima de la animacion suman lo que les da vida en el momento: la mirada que
// sigue la chapa, el parpadeo, los gestos de la cara, la boca al gritar, la
// respiracion y las manos pegadas al palo.

import * as THREE from 'three/webgpu';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { loadGLB } from './props';
import { ProbeLight, ProbeGrid, StageLight, applyDynamicLighting } from './lighting';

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
  sonrisa: { smile: 0.85, browUp: 0.2, squint: 0.2 },
  burla: { smirkL: 0.95, browUp: 0.45, squint: 0.15 },
  grito: { mouthWide: 1, browUp: 0.5 },
  rabia: { frown: 0.8, browDown: 0.95, grit: 0.45 },
  sorpresa: { mouthOpen: 0.65, browUp: 0.95 },
  chu: { mouthO: 1, browDown: 0.35, squint: 0.2 },
  pena: { frown: 0.7, browUp: 0.55, blinkL: 0.25, blinkR: 0.25 },
};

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
  private blinkT = 1.5 + Math.random() * 3;
  private blink = 0;
  private blinkPhase = 0;
  private holdT = 0;
  private after: Expression = 'neutro';
  /** Apertura de boca por la voz, 0..1. */
  talk = 0;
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
      if (this.holdT <= 0) this.goal = EXPRESSIONS[this.after];
    }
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
    // Resorte un poco subamortiguado: el gesto llega con un rebote minimo, como en la vida.
    const k = 150;
    const d = 19;
    for (const n of MORPHS) {
      let target = this.goal[n] ?? 0;
      if (n === 'mouthOpen') target = Math.max(target, this.talk * 0.85);
      if (n === 'mouthWide') target = Math.max(target, this.talk * 0.3);
      let x = this.cur.get(n)!;
      let v = this.vel.get(n)!;
      v += (k * (target - x) - d * v) * dt;
      x += v * dt;
      this.cur.set(n, x);
      this.vel.set(n, v);
      let out = x;
      if (n === 'blinkL' || n === 'blinkR') out = Math.max(out, this.blink);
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

interface HandRig {
  shoulder: THREE.Bone;
  arm: THREE.Bone;
  fore: THREE.Bone;
  hand: THREE.Bone;
  l1: number;
  l2: number;
  /** Base local de la mano: dedos, nudillos (indice a menique) y su cruz. */
  basisInv: THREE.Matrix4;
  /** Punto de pellizco en el espacio de la mano. */
  pinch: THREE.Vector3;
  palm: THREE.Vector3;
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
  top?: number;
  bottom?: number;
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
  private hands: { L?: HandRig; R?: HandRig } = {};
  // mirada
  private lookTarget = new THREE.Vector3();
  private lookW = 0;
  private lookGoal = 0;
  private lookYaw = 0;
  private lookPitch = 0;
  private eyeL: THREE.Bone | null = null;
  private eyeR: THREE.Bone | null = null;
  private eyeRestL = new THREE.Quaternion();
  private eyeRestR = new THREE.Quaternion();
  // palo en las manos
  batIK = 0;
  private batIKGoal = 0;
  private batKnob = new THREE.Vector3();
  private batDir = new THREE.Vector3(0, 1, 0);
  /** Mano de abajo en el palo: la izquierda para un bateador derecho. */
  lefty = false;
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
    applyDynamicLighting(this.model, this.probe, light);
    this.mixer = new THREE.AnimationMixer(this.model);
    this.face = new Face(this.model);
    this.scaleHips = asset.hips / db.refHips;
    this.eyeL = this.bones['LeftEye'] ?? null;
    this.eyeR = this.bones['RightEye'] ?? null;
    if (this.eyeL) this.eyeRestL.copy(this.eyeL.quaternion);
    if (this.eyeR) this.eyeRestR.copy(this.eyeR.quaternion);
    this.model.updateMatrixWorld(true);
    this.hands.L = this.makeHand('Left');
    this.hands.R = this.makeHand('Right');
  }

  private makeHand(side: 'Left' | 'Right'): HandRig | undefined {
    const b = this.bones;
    const shoulder = b[side + 'Shoulder'];
    const arm = b[side + 'Arm'];
    const fore = b[side + 'ForeArm'];
    const hand = b[side + 'Hand'];
    if (!arm || !fore || !hand) return undefined;
    const l1 = fore.position.length();
    const l2 = hand.position.length();
    const loc = (name: string): THREE.Vector3 | null => {
      const o = b[side + 'Hand' + name];
      if (!o) return null;
      return hand.worldToLocal(o.getWorldPosition(new THREE.Vector3()));
    };
    const idx = loc('Index1');
    const mid = loc('Middle1');
    const pky = loc('Pinky1');
    const fingers = (mid ?? new THREE.Vector3(0, 1, 0)).clone().normalize();
    let across = idx && pky ? pky.clone().sub(idx) : new THREE.Vector3(side === 'Left' ? -1 : 1, 0, 0);
    across.addScaledVector(fingers, -across.dot(fingers)).normalize();
    const nrm = new THREE.Vector3().crossVectors(fingers, across);
    const basis = new THREE.Matrix4().makeBasis(fingers, across, nrm);
    const thumbTip = loc('Thumb3');
    const idxTip = loc('Index3');
    const pinch = thumbTip && idxTip ? thumbTip.clone().add(idxTip).multiplyScalar(0.5) : fingers.clone().multiplyScalar(0.1);
    const palm = (mid ?? fingers.clone().multiplyScalar(0.09)).clone().multiplyScalar(0.85);
    return { shoulder, arm, fore, hand, l1, l2, basisInv: basis.clone().transpose(), pinch, palm };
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

  // -------------------------------------------------------------- mirada

  lookAt(p: { x: number; y: number; z: number } | null, weight = 1): void {
    if (!p) {
      this.lookGoal = 0;
      return;
    }
    this.lookTarget.set(p.x, p.y, p.z);
    this.lookGoal = weight;
  }

  // ---------------------------------------------------------------- palo

  holdBat(knob: THREE.Vector3, dir: THREE.Vector3, weight = 1): void {
    this.batKnob.copy(knob);
    this.batDir.copy(dir);
    this.batIKGoal = weight;
  }

  releaseBat(): void {
    this.batIKGoal = 0;
  }

  /** Punto de pellizco de una mano, en mundo. */
  pinchPoint(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    const h = this.hands[side];
    if (!h) return out.copy(this.root.position).setY(this.root.position.y + 1.2);
    return out.copy(h.pinch).applyMatrix4(h.hand.matrixWorld);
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
      }
    });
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
    this.mixer.update(sdt);
    this.breathe(sdt);
    this.root.updateMatrixWorld(true);

    this.batIK += (this.batIKGoal - this.batIK) * Math.min(1, dt * 12);
    if (this.batIK > 0.01) this.solveBat();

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

  private solveArm(h: HandRig, wrist: THREE.Vector3, pole: THREE.Vector3, w: number): void {
    const S = h.arm.getWorldPosition(_v1.clone());
    const toW = wrist.clone().sub(S);
    const scale = this.root.scale.x;
    const l1 = h.l1 * scale;
    const l2 = h.l2 * scale;
    let d = toW.length();
    const max = (l1 + l2) * 0.999;
    const min = Math.abs(l1 - l2) + 0.01;
    d = Math.min(max, Math.max(min, d));
    const dir = toW.normalize();
    const a = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
    const hh = Math.sqrt(Math.max(0, l1 * l1 - a * a));
    const pp = pole.clone().addScaledVector(dir, -pole.dot(dir));
    if (pp.lengthSq() < 1e-6) pp.set(0, -1, 0).addScaledVector(dir, dir.y);
    pp.normalize();
    const E = S.clone().addScaledVector(dir, a).addScaledVector(pp, hh);
    const Wc = S.clone().addScaledVector(dir, d);
    // Brazo.
    const curE = h.fore.getWorldPosition(new THREE.Vector3()).sub(S).normalize();
    this.aimBone(h.arm, curE, E.clone().sub(S).normalize(), w);
    // Antebrazo.
    const e2 = h.fore.getWorldPosition(new THREE.Vector3());
    const curW = h.hand.getWorldPosition(new THREE.Vector3()).sub(e2).normalize();
    this.aimBone(h.fore, curW, Wc.clone().sub(e2).normalize(), w);
  }

  private orientHand(h: HandRig, fingers: THREE.Vector3, across: THREE.Vector3, w: number): void {
    const f = fingers.clone().normalize();
    const a = across.clone().addScaledVector(f, -across.dot(f)).normalize();
    const n = new THREE.Vector3().crossVectors(f, a);
    _m1.makeBasis(f, a, n).multiply(h.basisInv);
    const worldQ = new THREE.Quaternion().setFromRotationMatrix(_m1);
    h.hand.parent!.getWorldQuaternion(_q2);
    const local = _q2.invert().multiply(worldQ);
    h.hand.quaternion.slerp(local, w);
    h.hand.updateWorldMatrix(false, true);
  }

  private solveBat(): void {
    const w = this.batIK;
    const bottom = this.lefty ? this.hands.R : this.hands.L;
    const top = this.lefty ? this.hands.L : this.hands.R;
    if (!bottom || !top) return;
    const fwd = _v2.set(0, 0, 1).applyQuaternion(this.root.quaternion).clone();
    const down = new THREE.Vector3(0, -1, 0);
    const grip = (h: HandRig, along: number, sideSign: number): void => {
      const P = this.batKnob.clone().addScaledVector(this.batDir, along);
      const sh = h.arm.getWorldPosition(new THREE.Vector3());
      const perp = sh.sub(P);
      perp.addScaledVector(this.batDir, -perp.dot(this.batDir));
      if (perp.lengthSq() < 1e-6) perp.set(0, 1, 0);
      perp.normalize();
      const wrist = P.clone().addScaledVector(perp, h.palm.length() * 0.78);
      // Codos hacia abajo y un poco hacia afuera del cuerpo.
      const pole = down.clone().addScaledVector(fwd, -0.25).addScaledVector(_v3.set(1, 0, 0).applyQuaternion(this.root.quaternion), sideSign * 0.35);
      this.solveArm(h, wrist, pole, w);
      // Dedos hacia el palo, nudillos a lo largo del palo con el menique hacia el pomo.
      this.orientHand(h, perp.clone().negate(), this.batDir.clone().negate(), w);
    };
    grip(bottom, 0.055, this.lefty ? -1 : 1);
    grip(top, 0.15, this.lefty ? 1 : -1);
  }

  private solveLook(dt: number): void {
    const head = this.bones['Head'];
    const neck = this.bones['Neck'];
    if (!head) return;
    const hp = head.getWorldPosition(_v1);
    const to = _v2.copy(this.lookTarget).sub(hp);
    if (to.lengthSq() < 1e-4) return;
    to.normalize();
    // Hacia donde mira ahora la cabeza segun la animacion.
    const fwd = _v3.set(0, 0, 1).applyQuaternion(head.getWorldQuaternion(_q1));
    // Limite: la cabeza no gira mas de 70 grados respecto al pecho.
    const chest = (this.bones['Spine2'] ?? head.parent!).getWorldQuaternion(_q2);
    const chestF = _v4.set(0, 0, 1).applyQuaternion(chest);
    const ang = chestF.angleTo(to);
    const maxA = 1.22;
    const tgt = to.clone();
    if (ang > maxA) {
      const axis = new THREE.Vector3().crossVectors(chestF, to).normalize();
      tgt.copy(chestF).applyAxisAngle(axis, maxA);
    }
    const w = this.lookW;
    if (neck) this.aimBone(neck, fwd.clone(), fwd.clone().lerp(tgt, 0.4).normalize(), w);
    const fwd2 = new THREE.Vector3(0, 0, 1).applyQuaternion(head.getWorldQuaternion(_q1));
    this.aimBone(head, fwd2, tgt, w * 0.92);
    // Los ojos terminan el trabajo: llegan primero y mas lejos.
    for (const [eye, rest] of [
      [this.eyeL, this.eyeRestL],
      [this.eyeR, this.eyeRestR],
    ] as [THREE.Bone | null, THREE.Quaternion][]) {
      if (!eye) continue;
      eye.quaternion.copy(rest);
      eye.updateWorldMatrix(true, false);
      const ep = eye.getWorldPosition(new THREE.Vector3());
      const ef = new THREE.Vector3(0, 0, 1).applyQuaternion(eye.getWorldQuaternion(new THREE.Quaternion()));
      const et = this.lookTarget.clone().sub(ep).normalize();
      const ea = ef.angleTo(et);
      const lim = 0.5;
      if (ea > lim) et.copy(ef).lerp(et, lim / ea).normalize();
      this.aimBone(eye, ef, et, w);
    }
    void dt;
    void this.lookYaw;
    void this.lookPitch;
  }

  private restEyes(dt: number): void {
    if (this.eyeL) this.eyeL.quaternion.slerp(this.eyeRestL, Math.min(1, dt * 8));
    if (this.eyeR) this.eyeR.quaternion.slerp(this.eyeRestR, Math.min(1, dt * 8));
  }

  dispose(): void {
    this.mixer.stopAllAction();
    this.root.removeFromParent();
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
