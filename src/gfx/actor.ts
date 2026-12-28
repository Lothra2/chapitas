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
import { ArmGoal, FrenoMano, Hand, HandPose, Muneca, abreCodo, elbowAt, freeGoal, giroMano, gripGoal, leeMuneca, measureHand, mezclaMuneca, mideMuneca, moveArm, muneca, ponMuneca, poseFingers, reposo, setSlope, sigueCodo } from './grip';
import { BatterRig } from './batter';
import { Contorno, FLOJO, Zona, perfiles } from './contorno';
import { Cuidado, Pecho, afloja } from './anatomia';
import type { Contacto } from './contacto';
import { PitcherRig } from './pitcher';
import { GenteRig } from './gente';
import type { CuerpoLibre } from './cuerpo';
import { PALO_LEN, PALO_R, CHAPA_R } from '../sim/field';

/** De que parte del cuerpo hay que cuidar el palo, segun quien lo lleve. */
const TRONCO = new Set<Zona>(['tronco']);
const BRAZOS = new Set<Zona>(['brazoL', 'brazoR']);
const OTRO = new Set<Zona>(['tronco', 'brazoR', 'anteR']);
const PROPIO = new Set<Zona>(['brazoL']);
/** Del pomo al centro de las dos manos. */
const MANOS = 0.115;
/** Aire entre el palo y la ropa. */
const AIRE = 0.003;
/** Lo mas rapido que da vuelta o dobla una mano fuera de un swing o un lanzamiento, en radianes por segundo. */
const GIRO_MANO = 16;

/** Aire que se le deja al palo segun el que iba a tener: nunca cero, y nunca de golpe. */
const COLCHON = 0.028;
const colchon = (libre: number): number => (libre >= COLCHON ? COLCHON : COLCHON * Math.exp((libre - COLCHON) / COLCHON));

const rampa = (x: number): number => {
  const t = Math.min(1, Math.max(0, x));
  return t * t * (3 - 2 * t);
};

/** El palo que se queda en la mano izquierda mientras el cuerpo celebra o reclama. */
interface UnaMano {
  on: boolean;
  /** Hacia la punta, y a que velocidad gira. */
  d: THREE.Vector3;
  gira: THREE.Vector3;
  /** Del pomo a la mano. */
  agarre: number;
  /** Cuanto tiene girado el antebrazo, desde la mano en reposo con el pulgar arriba. */
  lado: number;
  /** Hacia donde miraba la palma al soltar la otra mano, y el giro que hay que perder desde ahi. */
  palma: THREE.Vector3;
  rueda: number;
  /** Lo que el hombro le ayuda al antebrazo cuando ya no gira mas: sube o baja el codo. */
  hombro: number;
  /** Donde iba la mano y a que velocidad: el palo se queda atras. */
  antes: THREE.Vector3;
  vel: THREE.Vector3;
  fresco: boolean;
  /** 0..1: el brazo cuelga al lado en vez de hacer lo de la captura. */
  cuelga: number;
  cuelgaV: number;
  /** Lanzandolo: hace cuanto empezo y a quien se le entrega. */
  tira: { t: number; alto: boolean; sale: Entrega } | null;
  /** Ya lo solto: hace cuanto. El brazo vuelve a lo que diga la captura. */
  cola: number;
  rel: THREE.Vector3;
  sale: Muneca;
}

export type Entrega = (knob: THREE.Vector3, dir: THREE.Vector3, v: THREE.Vector3, w: THREE.Vector3) => void;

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
  // Todo lo que hace la gente sale de las tablas de captura. Los clips del esqueleto
  // solo hacen falta para volver a sacar los lanzamientos propios (tools/pitcheo).
  const glb = import.meta.env.DEV && /[?&]clips=1/.test(location.search) ? await loadGLB(`${base}assets/chars/anims.glb`) : null;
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

  /** Ojos abiertos por un rato: la camara esta en su cara. */
  sinParpadear(t: number): void {
    this.blinkT = Math.max(this.blinkT, t);
    this.blinkPhase = 0;
    this.blink = 0;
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
const _v5 = new THREE.Vector3();
const _v6 = new THREE.Vector3();
const _v7 = new THREE.Vector3();
const _v8 = new THREE.Vector3();
const _v9 = new THREE.Vector3();
const _v10 = new THREE.Vector3();
const _q4 = new THREE.Quaternion();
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
  /** Hacerlo donde quedo parado, sin volver a su sitio. */
  aqui?: boolean;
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
  /** Por donde va la ropa de este cuerpo: el palo no puede entrar ahi. */
  private readonly contorno: Contorno;
  /** Los brazos libres, segun quien mande: que ni la mano ni el codo se metan en el cuerpo. */
  private readonly cuida: { gente: { L: Cuidado; R: Cuidado }; pitch: { L: Cuidado; R: Cuidado }; bate: Cuidado; palo: Cuidado };
  private readonly pecho: { L: Pecho; R: Pecho };
  /** La derecha venia agarrada del palo en el cuadro anterior. */
  private junta = true;
  /** Para pasar una mano del palo al aire y al reves. */
  private readonly munA = muneca();
  private readonly munB = muneca();
  private readonly frenos = { bate: new FrenoMano(), pitch: { L: new FrenoMano(), R: new FrenoMano() }, gente: { L: new FrenoMano(), R: new FrenoMano() } };
  /** Lo que se tuvo que apartar el palo en el cuadro anterior. */
  private desvio = new THREE.Quaternion();
  private readonly una: UnaMano = {
    on: false, d: new THREE.Vector3(0, -1, 0), gira: new THREE.Vector3(), agarre: 0.07, lado: 0, palma: new THREE.Vector3(), rueda: 0, hombro: 0, antes: new THREE.Vector3(), vel: new THREE.Vector3(),
    fresco: true, cuelga: 0, cuelgaV: 0, tira: null, cola: -1, rel: new THREE.Vector3(), sale: muneca(),
  };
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
    this.contorno = new Contorno(perfiles(asset, this.bones, skins), this.bones);
    const cuida = (): Cuidado => new Cuidado(this.contorno, TRONCO);
    this.cuida = { gente: { L: cuida(), R: cuida() }, pitch: { L: cuida(), R: cuida() }, bate: cuida(), palo: cuida() };
    const marco = (): Pecho => ({ fr: new THREE.Vector3(), up: new THREE.Vector3(), af: new THREE.Vector3() });
    this.pecho = { L: marco(), R: marco() };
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
    this.una.on = false;
    this.una.tira = null;
    this.una.cola = -1;
    for (const s of ['L', 'R'] as const) if (this.mix[s].want === 'grip' && s !== keep) this.setHand(s, 'soft', 9);
    if (keep) this.setHand(keep, 'grip', 16);
  }

  /** La de arriba suelta y el palo se queda en la izquierda, desde donde este. */
  cargaPalo(): void {
    const U = this.una;
    // Ya lo lleva ahi: que siga como va.
    if (U.on && U.cola < 0 && !U.tira) return;
    this.releaseBat('L');
    const h = this.hands.L;
    if (!h) return;
    U.on = true;
    U.fresco = true;
    U.d.copy(this.batDir).normalize();
    U.gira.set(0, 0, 0);
    U.agarre = MANOS - ((h.toIndex + (this.hands.R?.toPinky ?? h.toPinky)) * this.root.scale.x) / 2;
    U.cuelga = U.cuelgaV = U.hombro = 0;
    // Como tiene la mano en este momento, antes de que el cuerpo empiece con lo otro.
    const q = h.hand.getWorldQuaternion(new THREE.Quaternion());
    U.palma.copy(h.p).applyQuaternion(q);
    U.lado = giroMano(h, h.arm.getWorldPosition(new THREE.Vector3()), h.fore.getWorldPosition(new THREE.Vector3()), { w: h.hand.getWorldPosition(new THREE.Vector3()), q }, new THREE.Vector3());
  }

  /**
   * Suelta el palo que lleva en una mano. `alto` lo lanza girando hacia afuera; si no,
   * lo deja caer al lado. La fisica lo recibe con el impulso que traia de verdad.
   */
  tiraPalo(alto: boolean, sale: Entrega): void {
    if (!this.una.on) this.cargaPalo();
    this.una.tira = { t: 0, alto, sale };
  }

  /** Que tan lejos esta la mano izquierda de colgar al lado del cuerpo, en largos de brazo. */
  cuelga(): number {
    const h = this.hands.L;
    if (!h || !this.chest) return 0;
    const l = (h.l1 + h.l2) * this.root.scale.x;
    const f = new THREE.Vector3().copy(this.chestF).applyQuaternion(this.chest.getWorldQuaternion(_q4)).setY(0).normalize();
    const d = h.hand.getWorldPosition(new THREE.Vector3()).sub(h.arm.getWorldPosition(_v5));
    d.addScaledVector(f, -0.2 * l).addScaledVector(_v5.set(f.z, 0, -f.x), -0.24 * l);
    d.y += 0.88 * l;
    return d.length() / l;
  }

  /** Vuelve a la postura de bateo desde como este parado, con el palo donde lo tenga. */
  vuelveAlPalo(dur: number, how: 'hombro' | 'piso'): void {
    this.root.updateMatrixWorld(true);
    this.rig.recibe(this.hands, { knob: this.batKnob, dir: this.batDir, vel: this.una.vel, gira: this.una.gira }, dur, how, this.gente);
    this.gente.idle();
    this.una.on = false;
    this.cuida.palo.olvida();
    if (this.hands.R) this.deLosHuesos(this.hands.R, this.cuida.bate, this.frenos.bate);
    this.junta = false;
    if (this.hands.L) this.palmas.L.va.copy(this.hands.L.p).applyQuaternion(this.hands.L.hand.getWorldQuaternion(_q4));
    this.palmas.L.hay = true;
    this.batIK = this.batIKGoal = 1;
  }

  /**
   * Otro oficio toma el brazo tal como esta: la postura ya viene acomodada, asi que lo que
   * haya que apartarlo entra de a poco, y la mano sale girada como la tenia.
   */
  private deLosHuesos(h: Hand, cuida: Cuidado, freno: FrenoMano): void {
    cuida.olvida();
    const at = (b: THREE.Bone): THREE.Vector3 => b.getWorldPosition(new THREE.Vector3());
    freno.olvida();
    freno.cuadro(Infinity);
    freno.lleva(leeMuneca(h, at(h.arm), at(h.fore), { w: at(h.hand), q: h.hand.getWorldQuaternion(new THREE.Quaternion()) }, this.munA));
  }

  /** Los cerro la celebracion, no algo que tengan adentro. */
  private punos = { L: false, R: false };

  /** Que hacen los dedos de una mano: cerrar en el palo, pellizcar la chapa o ir sueltos. */
  setHand(side: 'L' | 'R', pose: HandPose, speed = 10): void {
    this.mix[side].want = pose;
    this.mix[side].speed = speed;
    this.punos[side] = false;
  }

  /** Celebrando se aprietan los punos: solo las manos que no tienen nada. */
  private aprieta(): void {
    const si = this.gente.w > 0.5 && this.gente.puno;
    for (const s of ['L', 'R'] as const) {
      const m = this.mix[s];
      if (si && m.want === 'soft') {
        m.want = 'grip';
        m.speed = 12;
        this.punos[s] = true;
      } else if (!si && this.punos[s]) this.setHand(s, 'soft', 7);
    }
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
    this.una.on = false;
    this.una.tira = null;
    this.una.cola = -1;
    this.desvio.identity();
    this.contorno.olvida();
    this.headMove = null;
    this.setHand('L', 'soft', 60);
    this.setHand('R', 'soft', 60);
  }

  // -------------------------------------------------------------- por cuadro

  /** A cuantos metros esta la camara: de lejos la ropa se mide con menos cuidado. */
  desde(d: number): void {
    this.contorno.flojo = d < 4 ? FLOJO : d < 8 ? 0.007 : 0.014;
  }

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
      r.apply(g, sdt);
      this.root.updateMatrixWorld(true);
    }

    this.batIK += (this.batIKGoal - this.batIK) * Math.min(1, dt * 12);
    const tope = this.topeCodo() * sdt;
    if (this.chest) {
      const fr = _v5.copy(this.chestF).applyQuaternion(this.chest.getWorldQuaternion(_q4)).setY(0).normalize();
      for (const [h, s] of [[this.hands.L, 1], [this.hands.R, -1]] as const) if (h) abreCodo(h, tope, _v6.set(-0.55 * fr.x + 0.5 * s * fr.z, -0.6, -0.55 * fr.z - 0.5 * s * fr.x));
    }
    if (this.batIK > 0.01) this.solveBat(sdt);
    if (this.pitch.w > 0.001) this.solveManos(this.pitch, sdt);
    if (this.gente.w > 0.001) {
      if (this.gente.boca) this.labios(this.gente.labios);
      this.solveManos(this.gente, sdt);
      if (this.una.on) this.solveUna(sdt);
    }
    this.aprieta();
    this.solveFingers(dt);

    this.lookW += (this.lookGoal - this.lookW) * Math.min(1, dt * 5);
    if (this.lookW > 0.01) this.solveLook(dt);
    else this.restEyes(dt);

    this.face.update(sdt);
    const p = this.root.position;
    this.probe.update(grid, p.x, p.y + 1.0, p.z, dt);
    for (const r of [this.rig, this.pitch, this.gente]) if (r.w > 0.001) r.corte = false;
  }

  /**
   * A que prisa puede dar la vuelta un codo, en radianes por segundo. En un swing o un
   * lanzamiento manda la captura y no hay tope: es para los cambios de un gesto a otro.
   */
  private topeCodo(): number {
    for (const r of [this.rig, this.pitch, this.gente]) if (r.w > 0.001 && r.corte) return Infinity;
    if (this.pitch.w > 0.5 || (this.rig.w > 0.5 && this.rig.suelto)) return Infinity;
    return this.rig.w > 0.5 && this.rig.state === 'descanso' ? 8 : 12;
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

  /** Hacia donde mira cada palma sobre el palo, ahora y en el cuadro anterior. */
  private readonly palmas = { L: { va: new THREE.Vector3(), antes: new THREE.Vector3(), hay: false }, R: { va: new THREE.Vector3(), antes: new THREE.Vector3(), hay: false }, tope: Infinity };

  /**
   * La palma que pide la postura, vista a lo largo del palo. Cuando el palo pasa casi en
   * linea con ella no hay un lado bueno y el agarre daba la vuelta de un cuadro al otro:
   * fuera del swing gira con calma, y mientras menos claro este el lado, menos se mueve.
   */
  private palmaEn(side: 'L' | 'R', out: THREE.Vector3): THREE.Vector3 {
    const D = this.batDir;
    const p = this.palmas[side];
    this.rig.palm(side, out);
    out.addScaledVector(D, -out.dot(D));
    const claro = out.length();
    if (p.hay && this.palmas.tope < 50) {
      const o = new THREE.Vector3().copy(p.antes).addScaledVector(D, -p.antes.dot(D));
      if (o.lengthSq() > 1e-3) {
        o.normalize();
        if (claro < 1e-3) out.copy(o);
        out.normalize();
        const paso = this.palmas.tope * Math.min(1, Math.max(0.12, claro / 0.5));
        const x = Math.atan2(new THREE.Vector3().crossVectors(o, out).dot(D), o.dot(out));
        if (Math.abs(x) > paso) out.copy(o).applyAxisAngle(D, Math.sign(x) * paso);
      }
    }
    if (out.lengthSq() > 1e-6) {
      p.va.copy(out.normalize());
      p.hay = true;
    }
    return out;
  }

  private solveBat(dt: number): void {
    const w = this.batIK;
    const L = this.hands.L;
    const R = this.hands.R;
    if (!L || !R) return;
    for (const s of ['L', 'R'] as const) this.palmas[s].antes.copy(this.palmas[s].va);
    if (this.rig.two < 0.02) this.palmas.R.hay = false;
    this.palmas.tope = this.rig.corte || this.rig.suelto ? Infinity : dt * 20;
    const scale = this.root.scale.x;
    // Los dos punos pegados, centrados donde la simulacion pone las manos.
    const span = (L.toIndex + R.toPinky) * scale;
    const c = MANOS;
    this.acercaPalo(L, R, c, span, scale);
    const manda = this.rig.rodeo;
    let vueltas = 1;
    if (this.rig.corte) {
      // Despues de un corte nadie vio de donde venia: que aparezca ya acomodado.
      this.desvio.identity();
      this.contorno.olvida();
      vueltas = 14;
    }
    const k0 = _v9.copy(this.batKnob);
    const d0 = _v10.copy(this.batDir);
    for (let v = 0; v < vueltas; v++) {
      this.batKnob.copy(k0);
      this.batDir.copy(d0);
      if (this.rodea(TRONCO, vueltas > 1 ? 0.04 : dt, manda)) this.acercaPalo(L, R, c, span, scale);
      this.brazosAlPalo(L, R, c, span, scale, w, v ? 0 : dt);
      // Con los brazos en su sitio se ve si el palo quedo encima de uno.
      for (let i = 0; i < 2 && this.rodea(BRAZOS, 0, manda); i++) this.brazosAlPalo(L, R, c, span, scale, w, 0);
    }
  }

  /**
   * Aparta el palo de una parte del cuerpo. Con dt = 0 es otra pasada del mismo cuadro.
   * Lo que se aparta sale de cuanto se metia la postura, y empieza antes de tocar: asi
   * el palo se va arrimando a la ropa en vez de rebotar contra ella.
   */
  private rodea(zonas: Set<Zona>, dt: number, manda: number): boolean {
    const d = this.batDir;
    const antes = _v8.copy(d);
    if (dt > 0) {
      this.d0.copy(d);
      this.h0.copy(this.batKnob).addScaledVector(d, MANOS);
      // Sale de donde quedo en el cuadro anterior: sigue por el mismo lado y no brinca.
      this.desvio.slerp(_q4.identity(), 1 - Math.exp(-dt * 11));
      if (manda > 0.001) d.applyQuaternion(_q4.slerp(this.desvio, manda)).normalize();
    }
    if (manda <= 0.001) {
      this.desvio.identity();
      return false;
    }
    const H = _v6.copy(dt > 0 ? this.h0 : _v5.copy(this.batKnob).addScaledVector(antes, MANOS));
    const H1 = _v7.copy(H);
    // Los brazos cuelgan de las manos: que las empujen no tiene sentido, y cerca de ellas siempre estan.
    const brazos = zonas !== TRONCO;
    const tramo = { desde: brazos ? 0.17 : 0.02, hasta: PALO_LEN - MANOS, radio: PALO_R + AIRE, zonas, quieto: brazos };
    this.contorno.mira(zonas);
    tramo.radio += colchon(-this.contorno.hondo(this.h0, this.d0, tramo));
    this.contorno.despeja(H, d, tramo, dt);
    if (manda < 1) {
      d.lerp(antes, 1 - manda).normalize();
      H.lerp(H1, 1 - manda);
    }
    const movio = d.angleTo(antes) > 0.002 || H.distanceTo(H1) > 0.001;
    this.batKnob.copy(H).addScaledVector(d, -MANOS);
    this.desvio.setFromUnitVectors(this.d0, d);
    return movio;
  }

  private brazosAlPalo(L: Hand, R: Hand, c: number, span: number, scale: number, w: number, dt: number): void {
    const pole = _v1;
    const palm = _v2;
    const P = _v3.copy(this.batKnob).addScaledVector(this.batDir, c - span / 2);
    this.rig.elbow('L', pole);
    sigueCodo(L, P, pole);
    gripGoal(L, P, this.batDir, this.palmaEn('L', palm), pole, scale, this.goalA);
    if (dt > 0 || this.rig.corte) {
      this.miraPecho();
      this.contorno.mira(TRONCO);
    }
    // Trayendo el palo de vuelta el codo pasa por delante, no por dentro de la barriga.
    this.cuida.palo.codo(L, this.goalA, pole, this.pecho.L, scale, dt, this.rig.corte, this.rig.suelto);
    moveArm(L, this.goalA, pole, w, scale);
    const two = this.rig.two;
    const wrist = new THREE.Vector3();
    const fingers = new THREE.Vector3();
    if (two < 0.999) {
      this.rig.free(wrist, fingers, palm);
      wrist.multiplyScalar((R.l1 + R.l2) * scale).add(R.arm.getWorldPosition(new THREE.Vector3()));
    }
    this.rig.elbow('R', pole);
    P.copy(this.batKnob).addScaledVector(this.batDir, c + span / 2);
    // Cada mano se mide con su propio codo: el del que agarra y el del que anda suelto.
    const agarra = new THREE.Vector3().copy(pole);
    const suelto = new THREE.Vector3().copy(pole);
    if (two < 0.999) {
      // Solto: la mano sigue sola por donde iba la del profesional, sin meterse en este cuerpo.
      freeGoal(R, wrist, fingers, palm, this.goalB);
      if (dt > 0) {
        this.miraPecho();
        this.contorno.mira(TRONCO);
      }
      this.cuida.bate.acomoda(R, this.goalB, suelto, this.pecho.R, scale, dt, dt > 0 && (this.rig.corte || this.junta), 0.5);
      afloja(R, this.goalB, suelto, scale);
      pole.lerp(suelto, 1 - two).normalize();
    }
    if (dt > 0) this.junta = two >= 0.999;
    sigueCodo(R, new THREE.Vector3().copy(P).lerp(this.goalB.w, two < 0.999 ? 1 - two : 0), pole);
    const g = this.goalA;
    const S = R.arm.getWorldPosition(new THREE.Vector3());
    const freno = this.frenos.bate;
    if (dt > 0) freno.cuadro(dt * GIRO_MANO);
    if (two >= 0.999) {
      // Agarrada no hay nada que frenar: solo se anota como va, por si suelta.
      gripGoal(R, P, this.batDir, this.palmaEn('R', palm), pole, scale, g);
      freno.olvida();
      freno.cuadro(Infinity);
      freno.lleva(mideMuneca(R, S, g, pole, scale, this.munA));
    } else {
      let m = mideMuneca(R, S, this.goalB, suelto, scale, this.munB);
      g.w.copy(this.goalB.w);
      if (two > 0.001) {
        gripGoal(R, P, this.batDir, this.palmaEn('R', palm), agarra, scale, g);
        m = mezclaMuneca(mideMuneca(R, S, g, agarra, scale, this.munA), m, 1 - two, this.munA);
        g.w.lerp(this.goalB.w, 1 - two);
      }
      freno.lleva(m);
      ponMuneca(R, S, g.w, pole, scale, m, g.q);
    }
    moveArm(R, g, pole, w, scale);
  }

  /**
   * El palo en la mano izquierda. La mano va por donde iba la de la captura, pero un
   * palo pesa: cuelga hacia adelante, se queda atras cuando el brazo arranca, sigue de
   * largo cuando frena, y si topa con el cuerpo resbala por la ropa.
   */
  private solveUna(dt: number): void {
    const h = this.hands.L;
    const U = this.una;
    if (!h) return;
    const scale = this.root.scale.x;
    const L = (h.l1 + h.l2) * scale;
    const S = h.arm.getWorldPosition(new THREE.Vector3());
    const fr = new THREE.Vector3().copy(this.chestF).applyQuaternion(this.chest!.getWorldQuaternion(_q4)).setY(0).normalize();
    const af = new THREE.Vector3(fr.z, 0, -fr.x);
    const W = new THREE.Vector3();
    const dedos = new THREE.Vector3();
    const palma = new THREE.Vector3();
    const codo = new THREE.Vector3();
    this.gente.muneca('L', S, W);
    this.gente.mano('L', dedos, palma);
    this.gente.elbow('L', codo);

    if (U.cola >= 0) {
      // Ya lo solto: el brazo termina el gesto y vuelve a lo suyo.
      U.cola += dt;
      const k = rampa(U.cola / 0.5);
      // Ya el brazo esta puesto donde le toca sin palo: para alla va.
      h.hand.getWorldPosition(this.goalB.w);
      h.hand.getWorldQuaternion(this.goalB.q);
      codo.copy(h.codo.v).applyQuaternion(h.arm.parent!.getWorldQuaternion(_q4));
      mideMuneca(h, S, this.goalB, codo, scale, this.munB);
      const g = this.goalA;
      g.w.copy(S).add(U.rel).addScaledVector(U.vel, 0.09 * (1 - Math.exp(-U.cola / 0.09)));
      if (g.w.distanceTo(S) > L * 0.985) g.w.sub(S).setLength(L * 0.985).add(S);
      g.w.lerp(this.goalB.w, k);
      sigueCodo(h, g.w, codo);
      mezclaMuneca(U.sale, this.munB, k, this.munA);
      ponMuneca(h, S, g.w, codo, scale, this.munA, g.q);
      moveArm(h, g, codo, 1, scale);
      if (k >= 1) U.on = false;
      return;
    }

    // Una mano en la cintura o en la cara, con un palo adentro, no se puede.
    this.contorno.mira(OTRO);
    const pega = 1 - rampa((this.contorno.aire(W, TRONCO) - 0.05) / 0.13);
    const kc = 8.5;
    U.cuelgaV += ((pega - U.cuelga) * kc * kc - 2 * kc * U.cuelgaV) * dt;
    U.cuelga = Math.min(1, Math.max(0, U.cuelga + U.cuelgaV * dt));
    const T = U.tira;
    if (!T) {
      const abajo = _v5.copy(S).addScaledVector(af, 0.24 * L).addScaledVector(fr, 0.2 * L);
      abajo.y -= 0.88 * L;
      W.lerp(abajo, U.cuelga);
    }
    codo.lerp(_v5.copy(fr).multiplyScalar(-0.8).addScaledVector(af, 0.4), U.cuelga).normalize();
    if (Math.abs(U.hombro) > 0.002) codo.applyAxisAngle(_v5.copy(W).sub(S).normalize(), U.hombro);
    sigueCodo(h, W, codo);

    // Hacia donde quiere apuntar: abajo y al frente con el brazo caido, al cielo con el brazo arriba.
    const alto = rampa((W.y - (S.y - 0.6 * L)) / (0.95 * L));
    const quiere = new THREE.Vector3().addScaledVector(fr, 0.6).addScaledVector(af, 0.34);
    quiere.y = -0.72;
    quiere.lerp(_v5.copy(fr).multiplyScalar(0.12).addScaledVector(af, 0.36).setY(0.86), alto).normalize();
    let duro = 1;
    if (T) {
      // Baja, coge impulso y suelta arriba, lejos del cuerpo.
      T.t += dt;
      const a = rampa(T.t / 0.2);
      const b = rampa((T.t - 0.17) / 0.25);
      const lo = new THREE.Vector3().copy(S).addScaledVector(af, 0.3 * L).addScaledVector(fr, 0.32 * L);
      lo.y -= 0.8 * L;
      const hi = new THREE.Vector3().copy(S).addScaledVector(af, 0.56 * L).addScaledVector(fr, 0.68 * L);
      hi.y += (T.alto ? 0.12 : -0.45) * L;
      W.lerp(lo.lerp(hi, T.alto ? b : b * 0.4), a);
      quiere.lerp(_v5.copy(fr).multiplyScalar(0.55).addScaledVector(af, 0.35).setY(-0.75), a).normalize();
      if (T.alto) quiere.lerp(_v5.copy(fr).multiplyScalar(0.55).addScaledVector(af, 0.42).setY(0.72), b).normalize();
      duro = 1 + a;
    }
    if (W.distanceTo(S) > L * 0.985) W.sub(S).setLength(L * 0.985).add(S);

    // El antebrazo manda en lo que puede hacer el palo: la muneca lo abre entre unos
    // topes y el antebrazo lo gira otro tanto, pero nunca queda en linea con el brazo.
    // Todo se mide desde la mano en reposo: `arriba` es para donde le queda el pulgar.
    const a = new THREE.Vector3();
    const arriba = new THREE.Vector3();
    const alado = new THREE.Vector3();
    const quieta = new THREE.Quaternion();
    const marco = (): void => {
      elbowAt(h, S, W, codo, scale, _v5);
      reposo(h, S, _v5, W, a, quieta);
      arriba.copy(h.a).negate().applyQuaternion(quieta);
      arriba.addScaledVector(a, -arriba.dot(a)).normalize();
      alado.crossVectors(a, arriba);
    };
    marco();
    const pone = (v: THREE.Vector3, abre: number, lado: number): THREE.Vector3 => v.copy(a).multiplyScalar(Math.cos(abre)).addScaledVector(arriba, Math.sin(abre) * Math.cos(lado)).addScaledVector(alado, Math.sin(abre) * Math.sin(lado));
    // El pulgar de la captura y el que pide el peso, juntos.
    const pulgar = _v6.crossVectors(palma, dedos);
    pulgar.addScaledVector(a, -pulgar.dot(a)).multiplyScalar(0.45 * (1 - U.cuelga)).addScaledVector(quiere, 0.8).addScaledVector(arriba, 0.3);
    const lq = Math.min(1.35, Math.max(-1.35, Math.atan2(pulgar.dot(alado), pulgar.dot(arriba))));
    pone(quiere, Math.min(1.7, Math.max(0.85, a.angleTo(quiere))), lq);

    // La mano y su aceleracion.
    const acc = new THREE.Vector3();
    if (!U.fresco && dt > 1e-5) {
      const v = _v5.copy(W).sub(U.antes).divideScalar(dt);
      acc.copy(v).sub(U.vel).divideScalar(dt).clampLength(0, 26);
      U.vel.lerp(v, 1 - Math.exp(-dt * 30));
    }
    U.antes.copy(W);

    const n = Math.max(1, Math.ceil(dt / 0.006));
    const e = dt / n;
    const eje = _v6;
    for (let i = 0; i < n; i++) {
      eje.crossVectors(U.d, quiere);
      const s = eje.length();
      const ang = Math.atan2(s, U.d.dot(quiere));
      if (s > 1e-4) U.gira.addScaledVector(eje, (ang / s) * 95 * duro * e);
      U.gira.addScaledVector(eje.crossVectors(U.d, acc), -0.5 * e);
      U.gira.multiplyScalar(Math.exp(-14 * Math.sqrt(duro) * e));
      // Sobre su propio eje no gira.
      U.gira.addScaledVector(U.d, -U.gira.dot(U.d)).clampLength(0, 16);
      const w = U.gira.length();
      if (w > 1e-5) U.d.applyAxisAngle(eje.copy(U.gira).divideScalar(w), w * e).normalize();
    }
    const libre = new THREE.Vector3().copy(U.d);
    // Los topes de la muneca. Si se pasa vuelve con prisa pero sin golpe, y nunca queda
    // en linea con el antebrazo, que ahi la mano no sabria para que lado voltear.
    {
      // Visto a lo largo del antebrazo: cuanto abre el palo y para que lado. De donde este
      // va derecho al sitio mas cercano que da una muneca, aunque pase alineado con el.
      const abre = a.angleTo(U.d);
      const sale = Math.atan2(U.d.dot(alado), U.d.dot(arriba));
      const x = abre * Math.cos(sale);
      const y = abre * Math.sin(sale);
      const lado = Math.min(1.5, Math.max(-1.5, sale));
      const r = Math.min(1.95, Math.max(0.65, Math.abs(sale) > 1.5 ? abre * Math.cos(Math.min(Math.PI / 2, Math.abs(sale) - 1.5)) : abre));
      const dx = r * Math.cos(lado) - x;
      const dy = r * Math.sin(lado) - y;
      const falta = Math.hypot(dx, dy);
      const k = falta > 1e-6 ? Math.min(1, (dt * (6 + 5 * falta)) / falta) : 0;
      pone(U.d, Math.hypot(x + dx * k, y + dy * k), Math.atan2(y + dy * k, x + dx * k)).normalize();
    }
    /** El antebrazo gira hasta que el pulgar queda del lado del palo, sin pasarse de lo que da. */
    const gira = (d: THREE.Vector3): number => {
      const abre = a.angleTo(d);
      const x = Math.min(1.7, Math.max(-1.7, Math.atan2(d.dot(alado), d.dot(arriba))));
      return U.lado + (x - U.lado) * rampa((Math.sin(abre) - 0.2) / 0.35);
    };
    const queria = gira(U.d);
    U.lado += Math.min(dt * 11, Math.max(-dt * 11, queria - U.lado));

    const largo = PALO_LEN - U.agarre;
    const P = new THREE.Vector3();
    const g = this.goalA;
    const mira = new THREE.Vector3();
    const gq = new THREE.Quaternion();
    /**
     * Hacia donde mira la palma con el puno derecho: la mano en reposo, girada con el
     * antebrazo hasta el lado por donde sale el palo, y de ahi inclinada hasta el. Y un
     * poco de lo que hacia en la captura.
     */
    const derecho = (): void => {
      gq.setFromAxisAngle(a, U.lado).multiply(quieta);
      _v5.copy(h.a).negate().applyQuaternion(gq);
      mira.copy(h.p).applyQuaternion(gq).applyQuaternion(_q4.setFromUnitVectors(_v5, U.d));
      mira.addScaledVector(U.d, -mira.dot(U.d)).normalize();
      mira.addScaledVector(_v5.copy(palma).addScaledVector(U.d, -palma.dot(U.d)), 0.3 * (1 - U.cuelga)).normalize();
    };
    /** El puno en el palo. */
    const poner = (): void => {
      // La punta no entra al piso.
      const sube = Math.min(0.97, (this.root.position.y + PALO_R + 0.002 - P.y) / largo);
      if (U.d.y < sube) {
        const k = Math.sqrt(Math.max(0, 1 - sube * sube) / Math.max(1e-6, U.d.x * U.d.x + U.d.z * U.d.z));
        U.d.set(U.d.x * k, sube, U.d.z * k).normalize();
      }
      derecho();
      if (Math.abs(U.rueda) > 0.002) mira.applyAxisAngle(U.d, U.rueda);
      gripGoal(h, P, U.d, mira, codo, scale, g);
    };
    /** El sitio del palo que deja la muneca en W. */
    const enMano = (): void => {
      P.copy(W).addScaledVector(U.d, 0.02);
      for (let i = 0; i < 3; i++) {
        poner();
        P.add(_v5.copy(W).sub(g.w));
      }
    };
    if (U.fresco) {
      // Lo que tenia girada la mano cuando solto la otra.
      const real = _v7.copy(U.palma);
      real.addScaledVector(U.d, -real.dot(U.d)).normalize();
      derecho();
      U.rueda = Math.atan2(_v5.crossVectors(mira, real).dot(U.d), mira.dot(real));
      // El agarre le pone algo de su parte a la mano: se busca el giro que la deja como estaba.
      P.copy(this.batKnob).addScaledVector(U.d, U.agarre);
      for (let i = 0; i < 4; i++) {
        poner();
        _v6.copy(h.p).applyQuaternion(g.q);
        _v6.addScaledVector(U.d, -_v6.dot(U.d)).normalize();
        U.rueda += 0.8 * Math.atan2(_v5.crossVectors(_v6, real).dot(U.d), _v6.dot(real));
      }
      U.fresco = false;
    }
    U.rueda *= Math.exp(-dt * 7);
    enMano();
    const tramo = { desde: 0.02, hasta: largo, radio: PALO_R + AIRE, zonas: OTRO };
    const suelto = colchon(-this.contorno.hondo(P, U.d, tramo));
    const P0 = _v7.copy(P);
    this.contorno.despeja(P, U.d, { ...tramo, radio: tramo.radio + suelto }, dt);
    W.add(_v5.copy(P).sub(P0));
    if (W.distanceTo(S) > L * 0.985) W.sub(S).setLength(L * 0.985).add(S);
    marco();
    enMano();
    moveArm(h, g, codo, 1, scale);
    // Con el brazo ya puesto, que tampoco se le meta a el.
    const propio = { ...tramo, zonas: PROPIO };
    this.contorno.mira(PROPIO);
    const toca = colchon(-this.contorno.hondo(P, U.d, propio));
    if (toca < COLCHON * 0.98) {
      P0.copy(P);
      this.contorno.despeja(P, U.d, { ...propio, radio: propio.radio + toca }, dt);
      if (P.distanceTo(P0) > 0.0005 || U.d.angleTo(libre) > 0.002) {
        W.add(_v5.copy(P).sub(P0));
        marco();
        enMano();
        moveArm(h, g, codo, 1, scale);
      }
    }
    // Hasta donde no llega el antebrazo llega el hombro.
    const pide = gira(U.d) + U.hombro;
    const ayuda = Math.min(1.35, Math.max(-1.35, pide - Math.min(1.15, Math.max(-1.15, pide))));
    U.hombro += Math.min(dt * 6, Math.max(-dt * 6, (ayuda - U.hombro) * (1 - Math.exp(-dt * 14))));
    // Lo que lo freno la ropa se lo quita al giro.
    const topo = _v5.crossVectors(libre, U.d);
    if (topo.lengthSq() > 1e-8 && dt > 1e-5) {
      topo.normalize();
      const contra = U.gira.dot(topo);
      if (contra < 0) U.gira.addScaledVector(topo, -contra);
    }
    this.batDir.copy(U.d);
    this.batKnob.copy(P).addScaledVector(U.d, -U.agarre);

    if (T && T.t > (T.alto ? 0.4 : 0.26)) {
      // Sale con la velocidad de la mano y el giro que llevaba, y un poquito mas de cine.
      const v = new THREE.Vector3().copy(U.vel).clampLength(0, 4);
      if (T.alto) v.multiplyScalar(0.55).addScaledVector(af, 0.75).addScaledVector(fr, 0.55).setY(3.35);
      else v.multiplyScalar(0.3).addScaledVector(af, 0.25).addScaledVector(fr, 0.2);
      const gira = new THREE.Vector3().copy(U.gira);
      if (T.alto) gira.copy(af).negate().addScaledVector(U.d, af.dot(U.d)).normalize().multiplyScalar(8.5);
      const centro = v.clone().add(_v5.crossVectors(gira, _v6.copy(U.d).multiplyScalar(PALO_LEN / 2 - U.agarre)));
      if (T.alto) centro.copy(v);
      T.sale(this.batKnob, this.batDir, centro, gira);
      U.tira = null;
      U.cola = 0;
      U.rel.copy(g.w).sub(S);
      mideMuneca(h, S, g, codo, scale, U.sale);
      U.vel.clampLength(0, 3);
      this.setHand('L', 'soft', 30);
    }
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
        gripGoal(h, P, this.batDir, this.palmaEn(side, palm), pole, scale, this.goalB);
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
  private solveManos(r: CuerpoLibre, dt: number): void {
    const scale = this.root.scale.x;
    const suyo = r === this.pitch ? this.cuida.pitch : this.cuida.gente;
    const frenos = r === this.pitch ? this.frenos.pitch : this.frenos.gente;
    const tira = r === this.pitch && this.pitch.state === 'envio';
    this.miraPecho();
    this.contorno.mira(TRONCO);
    for (const side of ['L', 'R'] as const) {
      const h = this.hands[side];
      if (!h) continue;
      h.arm.getWorldPosition(_v4);
      r.muneca(side, _v4, _v1);
      r.mano(side, _v2, _v3);
      freeGoal(h, _v1, _v2, _v3, this.goalA);
      r.elbow(side, _v4);
      suyo[side].acomoda(h, this.goalA, _v4, this.pecho[side], scale, dt, r.corte, tira ? 1 : 0);
      sigueCodo(h, this.goalA.w, _v4);
      afloja(h, this.goalA, _v4, scale);
      const freno = frenos[side];
      if (r.corte) freno.olvida();
      freno.cuadro(dt * (tira ? 60 : GIRO_MANO));
      h.arm.getWorldPosition(_v5);
      if (freno.lleva(mideMuneca(h, _v5, this.goalA, _v4, scale, this.munA))) ponMuneca(h, _v5, this.goalA.w, _v4, scale, this.munA, this.goalA.q);
      moveArm(h, this.goalA, _v4, r.w, scale);
    }
  }

  /** Deja su sombra de contacto en el piso. */
  pisa(c: Contacto): void {
    for (const s of ['Left', 'Right']) c.zapato(this.bones[s + 'Foot'].getWorldPosition(_v1), this.bones[s + 'ToeBase'].getWorldPosition(_v2));
    c.cuerpo(this.bones['Hips'].getWorldPosition(_v1));
  }

  /** Hacia donde mira el pecho, para saber que es adelante y que es afuera para cada brazo. */
  private miraPecho(): void {
    if (!this.chest) return;
    const { L, R } = this.pecho;
    L.fr.copy(this.chestF).applyQuaternion(this.chest.getWorldQuaternion(_q4)).normalize();
    L.af.copy(this.bones['LeftArm'].getWorldPosition(_v5)).sub(this.bones['RightArm'].getWorldPosition(_v6));
    L.af.addScaledVector(L.fr, -L.af.dot(L.fr)).normalize();
    L.up.crossVectors(L.fr, L.af);
    R.fr.copy(L.fr);
    R.up.copy(L.up);
    R.af.copy(L.af).negate();
  }

  /** El cuerpo queda libre para lo que haga falta, desde donde lo tenia el que mandaba. */
  tomar(): void {
    const g = this.gente;
    if (g.goal > 0) return;
    const de = this.rig.w > 0.05 ? this.rig : this.pitch.w > 0.05 ? this.pitch : null;
    if (de) {
      g.empieza(this.hands, de);
      for (const s of ['L', 'R'] as const) if (this.hands[s]) this.deLosHuesos(this.hands[s]!, this.cuida.gente[s], this.frenos.gente[s]);
    } else g.planta('idle_stand');
    this.rig.idle();
    this.pitch.idle();
    this.batIK = this.batIKGoal = 0;
  }

  /** Vuelve a ser el pitcher, desde como este parado. */
  aLanzar(): void {
    if (this.gente.w < 0.05) return;
    this.pitch.copiar(this.hands, this.gente);
    for (const s of ['L', 'R'] as const) if (this.hands[s]) this.deLosHuesos(this.hands[s]!, this.cuida.pitch[s], this.frenos.pitch[s]);
    this.pitch.retomar();
    this.gente.idle();
  }

  private readonly d0 = new THREE.Vector3();
  private readonly h0 = new THREE.Vector3();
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
    // Cada quien tiene sus propios huesos, y cada juego de huesos su textura.
    this.root.traverse((o) => (o as THREE.SkinnedMesh).isSkinnedMesh && (o as THREE.SkinnedMesh).skeleton.dispose());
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
