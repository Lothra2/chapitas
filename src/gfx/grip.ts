// Las manos. Un agarre se nota falso por tres cosas: el palo flotando o hundido
// en la palma, dedos que no lo abrazan y munecas quebradas.
//
// 1. Se mide la piel de cada mano: cuanta carne hay en la palma y en cada
//    falange. El palo se acuesta sobre esa piel, desde el talon de la mano hasta
//    la base del indice, y cada dedo se dobla hasta tocarlo sin atravesarlo.
// 2. El palo cruza la mano en diagonal y esa diagonal cambia: con las munecas
//    armadas va casi atravesado y con los brazos estirados casi en linea con el
//    antebrazo. Se reparte entre la mano y la muneca como en los profesionales.
// 3. Hacia donde mira cada palma y hacia donde sale cada codo viene de la
//    captura, no de una formula.

import * as THREE from 'three/webgpu';

const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);
const Q = (): THREE.Quaternion => new THREE.Quaternion();
const DEG = Math.PI / 180;
const clamp = (x: number, a: number, b: number): number => Math.min(b, Math.max(a, x));

type PoseKey = 'pinch' | 'soft';

/** Diagonales del palo en la mano para las que se calcula el puno. */
const SLOPES = [12 * DEG, 33 * DEG, 55 * DEG];

const FINGERS = ['Index', 'Middle', 'Ring', 'Pinky'] as const;
/** Al cerrar el puno los dedos se juntan y apuntan todos a la base del pulgar. */
const TOGETHER = [8 * DEG, 1 * DEG, -5 * DEG, -11 * DEG];
const CONVERGE = [0.2, 0.04, -0.12, -0.26];

/** Donde se apoya el pulgar: un punto, hacia donde sale y hacia donde corre el dedo de abajo. */
interface Over {
  at: THREE.Vector3;
  n: THREE.Vector3;
  dir: THREE.Vector3;
}

interface Joint {
  bone: THREE.Bone;
  /** Hueso siguiente en el marco de este (o la punta estimada). */
  tip: THREE.Vector3;
  rest: THREE.Quaternion;
  /** Puno cerrado, para cada diagonal del palo. */
  grip: THREE.Quaternion[];
  pinch: THREE.Quaternion;
  /** Medio cerrado: la mano relajada de alguien que no esta agarrando nada. */
  soft: THREE.Quaternion;
}

/** El palo acostado en la mano, en el espacio local de la mano. */
interface Lay {
  c: THREE.Vector3;
  d: THREE.Vector3;
  toPinky: number;
  toIndex: number;
}

export interface Hand {
  side: 'L' | 'R';
  arm: THREE.Bone;
  fore: THREE.Bone;
  hand: THREE.Bone;
  l1: number;
  l2: number;
  /** Ejes de reposo del brazo y del antebrazo: direccion y bisagra del codo. */
  armInv: THREE.Matrix4;
  foreInv: THREE.Matrix4;
  /** Giro de la mano respecto al antebrazo, en reposo. */
  rest: THREE.Quaternion;
  /** Marco de la mano en su espacio local: dedos, indice a menique, palma. */
  f: THREE.Vector3;
  a: THREE.Vector3;
  p: THREE.Vector3;
  joints: Joint[];
  lay: Lay[];
  /** Diagonal actual del palo, en radianes, y donde queda. */
  slope: number;
  gripC: THREE.Vector3;
  gripD: THREE.Vector3;
  /** Lo que ocupa el puno a lo largo del palo, desde el centro. */
  toPinky: number;
  toIndex: number;
  /** Donde queda la chapa entre el pulgar y el indice, y hacia donde mira su cara. */
  pinchC: THREE.Vector3;
  pinchN: THREE.Vector3;
  palm: THREE.Vector3;
  /**
   * Hacia donde sale el codo, visto desde la clavicula: ahora, en el cuadro anterior, y
   * cuanto puede girar en este. `comodo`, en mundo, es para donde dobla sin forzarse.
   */
  codo: { v: THREE.Vector3; antes: THREE.Vector3; tope: number; comodo: THREE.Vector3 };
  /** Lo que giraba la mano sobre el antebrazo la ultima vez, en radianes: puede pasar un poco de media vuelta. */
  gira: number;
  /** Medidas del ultimo agarre, para revisar: grados y metros. */
  diag: { ext: number; dev: number; slope: number; open: number; miss: number };
}

/** Carne tipica, para cuerpos sin malla que medir. */
const WRAP = [0.0094, 0.0078, 0.0064];
const FLESH = 0.0078;
const THUMB_FLESH = 0.0088;
/** Lo que cede la palma cuando aprieta. */
const SQUEEZE = 0.0055;
/** Lo que queda de carne en cada falange al apretar, sobre lo medido, y sus topes. */
const PRESS: [number, number, number][] = [[0.62, 0.005, 0.009], [0.62, 0.005, 0.0082], [0.74, 0.0045, 0.0068]];

function toHand(hand: THREE.Bone, o: THREE.Object3D): THREE.Vector3 {
  return hand.worldToLocal(o.getWorldPosition(V()));
}

/** Distancia de un punto a un segmento, en un plano. */
function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const t = clamp(((px - ax) * dx + (py - ay) * dy) / Math.max(1e-12, dx * dx + dy * dy), 0, 1);
  return Math.hypot(px - ax - dx * t, py - ay - dy * t);
}

const pct = (x: number[], k: number, none: number): number => {
  if (x.length < 3) return none;
  x.sort((a, b) => a - b);
  return x[Math.min(x.length - 1, Math.floor(x.length * k))];
};

/** Vertices de la piel que dependen de cada hueso de la mano, en el espacio de la mano. */
function skinOf(hand: THREE.Bone, side: string, skins: THREE.SkinnedMesh[]): Map<string, THREE.Vector3[]> {
  const out = new Map<string, THREE.Vector3[]>();
  const inv = hand.matrixWorld.clone().invert();
  for (const m of skins) {
    const si = m.geometry.getAttribute('skinIndex');
    const sw = m.geometry.getAttribute('skinWeight');
    if (!si || !sw) continue;
    const names = m.skeleton.bones.map((b) => (b.name.startsWith(side + 'Hand') ? b.name : ''));
    const mat = inv.clone().multiply(m.matrixWorld);
    for (let i = 0; i < si.count; i++) {
      let bi = 0;
      let bw = -1;
      for (let k = 0; k < 4; k++) {
        const w = sw.getComponent(i, k);
        if (w > bw) {
          bw = w;
          bi = si.getComponent(i, k);
        }
      }
      const n = names[bi];
      if (!n) continue;
      const v = m.getVertexPosition(i, V()).applyMatrix4(mat);
      const list = out.get(n);
      if (list) list.push(v);
      else out.set(n, [v]);
    }
  }
  return out;
}

/** Un dedo listo para doblarse: su base, su plano y sus medidas. */
interface Finger {
  o: THREE.Vector3;
  ax: THREE.Vector3;
  ay: THREE.Vector3;
  len: number[];
  /** Carne del lado de la palma en cada falange. */
  pad: number[];
}

/**
 * Cierra un dedo sobre un palo. Busca los tres dobleces que lo abrazan sin
 * atravesarlo, con la yema volviendo a la palma y con la ultima falange
 * acompanando a la anterior, como hacen los tendones. El palo puede cruzar en
 * diagonal: las distancias se miden mirando el palo de punta.
 */
function curl(F: Finger, c: THREE.Vector3, d: THREE.Vector3, stickR: number, floor: (p: THREE.Vector3) => number): number[] {
  const lim = [96 * DEG, 112 * DEG, 74 * DEG];
  const e1 = V().crossVectors(d, Math.abs(d.x) < 0.8 ? V(1, 0, 0) : V(0, 1, 0)).normalize();
  const e2 = V().crossVectors(d, e1);
  const o = F.o.clone().sub(c);
  const [u0, ux, uy, v0, vx, vy] = [o.dot(e1), F.ax.dot(e1), F.ay.dot(e1), o.dot(e2), F.ax.dot(e2), F.ay.dot(e2)];
  const tip = V();
  const f = (b: number[]): number => {
    let x = 0;
    let y = 0;
    let ang = 0;
    let k = 0;
    let pu = u0;
    let pv = v0;
    for (let i = 0; i < 3; i++) {
      ang += b[i];
      x += Math.cos(ang) * F.len[i];
      y += Math.sin(ang) * F.len[i];
      const nu = u0 + x * ux + y * uy;
      const nv = v0 + x * vx + y * vy;
      const gap = segDist(0, 0, pu, pv, nu, nv) - stickR - F.pad[i];
      k += gap < 0 ? (gap / 0.0014) ** 2 : (gap / 0.006) ** 2 * [0.6, 0.9, 0.8][i];
      pu = nu;
      pv = nv;
    }
    tip.copy(F.o).addScaledVector(F.ax, x).addScaledVector(F.ay, y);
    const lift = floor(tip) - F.pad[2] * 0.8;
    k += lift < 0 ? (lift / 0.0022) ** 2 : (lift / 0.024) ** 2 * 0.5;
    k += ((b[2] - 0.62 * b[1]) / 0.5) ** 2 * 0.5;
    k += ((b[0] - 1.25) / 0.6) ** 2 * 0.12;
    return k;
  };
  let best = [1.1, 1.5, 0.8];
  let bc = f(best);
  for (let i = 0; i <= 8; i++) {
    for (let j = 0; j <= 8; j++) {
      for (let k = 0; k <= 5; k++) {
        const b = [(lim[0] * i) / 8, (lim[1] * j) / 8, (lim[2] * k) / 5];
        const q = f(b);
        if (q < bc) {
          bc = q;
          best = b;
        }
      }
    }
  }
  for (let step = 0.12; step > 0.004; ) {
    let moved = false;
    for (let i = 0; i < 3; i++) {
      for (const sg of [step, -step]) {
        const b = best.slice();
        b[i] = clamp(b[i] + sg, 0, lim[i]);
        const q = f(b);
        if (q < bc - 1e-9) {
          bc = q;
          best = b;
          moved = true;
        }
      }
    }
    if (!moved) step *= 0.5;
  }
  return best;
}

/**
 * Mide la mano de un personaje y calcula sus poses de agarre. Hay que llamarla
 * con el esqueleto en reposo y las matrices al dia.
 */
export function measureHand(bones: Record<string, THREE.Bone>, side: 'Left' | 'Right', stickR: number, capR: number, skins: THREE.SkinnedMesh[] = []): Hand | null {
  const arm = bones[side + 'Arm'];
  const fore = bones[side + 'ForeArm'];
  const hand = bones[side + 'Hand'];
  if (!arm || !fore || !hand) return null;
  const get = (n: string): THREE.Bone | null => bones[`${side}Hand${n}`] ?? null;
  const idx1 = get('Index1');
  const mid1 = get('Middle1');
  const pky1 = get('Pinky1');
  const S = side === 'Left' ? -1 : 1;
  const f = mid1 ? toHand(hand, mid1).normalize() : V(0, 1, 0);
  const a = idx1 && pky1 ? toHand(hand, pky1).sub(toHand(hand, idx1)) : V(-S, 0, 0);
  a.addScaledVector(f, -a.dot(f)).normalize();
  // f x a sale por la palma en la mano derecha y por el dorso en la izquierda.
  const p = V().crossVectors(f, a).multiplyScalar(S);
  const l1 = fore.position.length();
  const l2 = hand.position.length();
  const palmLen = mid1 ? toHand(hand, mid1).length() : 0.1;
  // Bisagra del codo medida en reposo, donde el brazo viene un poco doblado.
  const wS = arm.getWorldPosition(V());
  const wE = fore.getWorldPosition(V());
  const wW = hand.getWorldPosition(V());
  const up1 = wE.clone().sub(wS).normalize();
  const up2 = wW.clone().sub(wE).normalize();
  const hingeW = V().crossVectors(up1, up2);
  if (hingeW.length() < 0.03) hingeW.set(0, 1, 0).multiplyScalar(-S);
  const localBasis = (b: THREE.Bone, dir: THREE.Vector3): THREE.Matrix4 => {
    const q = b.getWorldQuaternion(Q()).invert();
    const d = dir.clone().applyQuaternion(q).normalize();
    const n = hingeW.clone().addScaledVector(dir, -hingeW.dot(dir)).normalize().applyQuaternion(q);
    return new THREE.Matrix4().makeBasis(d, n, V().crossVectors(d, n)).invert();
  };

  const h: Hand = {
    side: side === 'Left' ? 'L' : 'R',
    arm, fore, hand, l1, l2,
    armInv: localBasis(arm, up1),
    foreInv: localBasis(fore, up2),
    rest: hand.quaternion.clone(),
    f, a, p,
    joints: [],
    lay: [],
    slope: 30 * DEG,
    gripC: f.clone().multiplyScalar(palmLen * 0.92).addScaledVector(p, stickR + 0.02),
    gripD: a.clone().negate(),
    toPinky: 0.045, toIndex: 0.045,
    pinchC: f.clone().multiplyScalar(palmLen + 0.05),
    pinchN: p.clone(),
    palm: f.clone().multiplyScalar(palmLen * 0.85),
    codo: { v: V(), antes: V(), tope: Infinity, comodo: V() },
    gira: 0,
    diag: { ext: 0, dev: 0, slope: 0, open: 0, miss: 0 },
  };
  h.lay = SLOPES.map((t) => ({ c: h.gripC.clone(), d: a.clone().multiplyScalar(-Math.cos(t)).addScaledVector(f, Math.sin(t)), toPinky: 0.045, toIndex: 0.045 }));
  if (!idx1 || !mid1 || !pky1) return h;

  // ------------------------------------------------- medidas de la piel
  const skin = skinOf(hand, side, skins);
  const chains: { name: string; b: THREE.Bone[]; pos: THREE.Vector3[]; pad: number[]; back: number[] }[] = [];
  for (const name of FINGERS) {
    const b = [1, 2, 3].map((i) => get(name + i)).filter(Boolean) as THREE.Bone[];
    if (b.length < 3) return h;
    const pos = b.map((x) => toHand(hand, x));
    const last = pos[2].clone().sub(pos[1]).normalize();
    const tipV = (skin.get(b[2].name) ?? []).map((v) => v.clone().sub(pos[2]).dot(last));
    const ln = pct(tipV, 0.985, pos[2].distanceTo(pos[1]) * 0.95);
    pos.push(pos[2].clone().addScaledVector(last, ln * 0.86));
    const thin = name === 'Pinky' ? 0.88 : 1;
    const pad: number[] = [];
    const back: number[] = [];
    for (let i = 0; i < 3; i++) {
      const seg = pos[i + 1].clone().sub(pos[i]);
      const L = seg.length();
      seg.divideScalar(L);
      const up = p.clone().addScaledVector(seg, -p.dot(seg)).normalize();
      const hi: number[] = [];
      const lo: number[] = [];
      for (const v of skin.get(b[i].name) ?? []) {
        const r = v.clone().sub(pos[i]);
        const t = r.dot(seg) / L;
        if (t < 0.2 || t > 0.85) continue;
        hi.push(r.dot(up));
        lo.push(-r.dot(up));
      }
      const [k, mn, mx] = PRESS[i];
      pad.push(clamp(pct(hi, 0.86, (WRAP[i] * thin) / k) * k, mn * thin, mx * thin));
      back.push(clamp(pct(lo, 0.86, FLESH), 0.004, 0.012));
    }
    chains.push({ name, b, pos, pad, back });
  }
  const palmV = (skin.get(side + 'Hand') ?? []).map((v) => ({ f: v.dot(f), a: v.dot(a), p: v.dot(p) })).filter((v) => v.p > 0.003);
  const deep = palmLen * 0.2;
  /** Altura de la piel de la palma en un punto de la mano. */
  const palmH = (pf: number, pa: number): number => {
    let best = -1;
    let w = 0;
    let acc = 0;
    for (const v of palmV) {
      const r2 = (v.f - pf) ** 2 + (v.a - pa) ** 2;
      if (r2 > 0.014 ** 2) continue;
      const k = Math.exp(-r2 / (2 * 0.006 ** 2));
      w += k;
      acc += k * v.p;
      best = Math.max(best, v.p);
    }
    return w > 0.05 ? (acc / w + best) / 2 : deep;
  };
  const floor = (q: THREE.Vector3): number => q.dot(p) - palmH(q.dot(f), q.dot(a));
  /** Hasta donde sube un palo que se acuesta sobre la palma en una zona. */
  const layH = (lf: number, la: number, df: number, da: number, a0: number, a1: number): number => {
    let top = 0;
    for (const v of palmV) {
      if (v.a < a0 || v.a > a1) continue;
      const rf = v.f - lf;
      const ra = v.a - la;
      const off = Math.abs(rf * da - ra * df);
      if (off < stickR * 0.95) top = Math.max(top, v.p + Math.sqrt(stickR * stickR - off * off));
    }
    return top > 0 ? top : deep + stickR;
  };

  const base = chains.map((c) => ({ f: c.pos[0].dot(f), a: c.pos[0].dot(a), p: c.pos[0].dot(p) }));
  const [bI, bM, bR, bP] = base;
  const f0 = bM.f - 0.006 - palmLen * 0.02;
  const aC = (bM.a + bR.a) / 2;
  h.lay = SLOPES.map((t) => {
    // Sobre el plano de la palma: del talon de la mano hacia la base del indice.
    const df = Math.sin(t);
    const da = -Math.cos(t);
    const at = (x: number): number => f0 + ((x - bM.a) / da) * df;
    const hiEdge = Math.min(bI.f, bM.f) - 0.002;
    const hI = layH(Math.min(at(bI.a), hiEdge), bI.a, df, da, bI.a - 0.008, bM.a + 0.003);
    const hP = layH(at(bP.a), bP.a, df, da, bR.a, bP.a + 0.012);
    const run = (bP.a - bI.a) / Math.cos(t);
    const tilt = clamp((hI - hP) / run, -0.24, 0.24);
    const mid = (hI + hP) / 2 - SQUEEZE;
    const d = f.clone().multiplyScalar(df).addScaledVector(a, da).addScaledVector(p, tilt).normalize();
    const c = f.clone().multiplyScalar(at(aC)).addScaledVector(a, aC).addScaledVector(p, mid + (tilt * ((bI.a + bP.a) / 2 - aC)) / da);
    // Los dedos se juntan: el puno ocupa menos que los nudillos abiertos. Y no
    // resbala: el palo pasa siempre por el mismo sitio bajo el medio y el anular.
    return { c, d, toPinky: (bP.a - aC) * 0.86 + 0.0088, toIndex: (aC - bI.a) * 0.86 + 0.0088 };
  });
  setSlope(h, h.slope);
  h.palm = h.gripC.clone();

  // El pulgar limita la pinza: el indice se dobla hasta quedar a su alcance.
  const tb = [1, 2, 3].map((i) => get('Thumb' + i));
  const tp = tb.every(Boolean) ? tb.map((x) => toHand(hand, x!)) : null;
  const thumbReach = tp ? tp[0].distanceTo(tp[1]) + tp[1].distanceTo(tp[2]) * 1.9 : 0.09;

  const setJoint = (bone: THREE.Bone, tip: THREE.Vector3): Joint => {
    const j: Joint = { bone, tip, rest: bone.quaternion.clone(), grip: SLOPES.map(() => bone.quaternion.clone()), pinch: bone.quaternion.clone(), soft: bone.quaternion.clone() };
    h.joints.push(j);
    return j;
  };

  /** Dobla una cadena de falanges para que cada una apunte a donde se le pide (en espacio de la mano). */
  const bend = (js: Joint[], dirs: THREE.Vector3[], into: (j: Joint) => THREE.Quaternion): void => {
    const pq = Q();
    for (let i = 0; i < js.length; i++) {
      const j = js[i];
      // Partir del reposo evita que el dedo gire sobre si mismo.
      const q = pq.clone().multiply(j.rest);
      const cur = j.tip.clone().applyQuaternion(q).normalize();
      const nq = Q().setFromUnitVectors(cur, dirs[i]).multiply(q);
      into(j).copy(pq.clone().invert().multiply(nq));
      pq.copy(nq);
    }
  };
  const solve = (js: Joint[], dirs: THREE.Vector3[], key: PoseKey): void => bend(js, dirs, (j) => j[key]);
  const over: Over[][] = SLOPES.map(() => []);
  /** Dedos ya cerrados: por ahi no puede pasar el pulgar. */
  const block: Capsule[][] = SLOPES.map(() => []);

  for (const c of chains) {
    const js: Joint[] = [];
    for (let i = 0; i < 3; i++) {
      const next = i < 2 ? c.b[i + 1].position.clone() : c.b[2].worldToLocal(hand.localToWorld(c.pos[3].clone()));
      js.push(setJoint(c.b[i], next));
    }
    const J = c.pos;
    const len = [J[1].distanceTo(J[0]), J[2].distanceTo(J[1]), J[3].distanceTo(J[2])];
    // Plano en que se dobla el dedo: contiene su direccion y mira a la palma.
    const flat = J[2].clone().sub(J[0]);
    flat.addScaledVector(p, -flat.dot(p)).normalize();
    const nth = FINGERS.indexOf(c.name as (typeof FINGERS)[number]);
    const plane = (t: number): { ax: THREE.Vector3; ay: THREE.Vector3; n: THREE.Vector3 } => {
      // Al cerrar, los dedos se juntan y buscan cruzar el palo mas derecho.
      const fist = t > 0;
      const g = fist ? t * 0.5 + TOGETHER[nth] : 0;
      const u = f.clone().multiplyScalar(Math.cos(g)).addScaledVector(a, Math.sin(g));
      const ax = fist ? u : flat.clone().lerp(f, 0.86).normalize();
      const down = p.clone().addScaledVector(a, fist ? CONVERGE[nth] : 0);
      const ay = down.addScaledVector(ax, -down.dot(ax)).normalize();
      return { ax, ay, n: V().crossVectors(ax, ay) };
    };
    SLOPES.forEach((t, k) => {
      const { ax, ay, n } = plane(t);
      const F: Finger = { o: J[0], ax, ay, len, pad: c.pad };
      const g = h.lay[k];
      const b = curl(F, g.c, g.d, stickR, floor);
      let ang = 0;
      const dirs = b.map((x) => { ang += x; return ax.clone().multiplyScalar(Math.cos(ang)).addScaledVector(ay, Math.sin(ang)); });
      if (c.name === 'Index' || c.name === 'Middle') {
        // Lomo de la ultima falange: ahi monta el pulgar.
        const P2 = J[0].clone().addScaledVector(dirs[0], len[0]).addScaledVector(dirs[1], len[1]);
        const out = V().crossVectors(dirs[2], n).normalize();
        over[k].push({ at: P2.clone().addScaledVector(dirs[2], len[2] * 0.42).addScaledVector(out, c.back[2]), n: out, dir: dirs[2].clone() });
        const P1 = J[0].clone().addScaledVector(dirs[0], len[0]);
        block[k].push({ a: P1, b: P2, r: c.back[1] }, { a: P2, b: P2.clone().addScaledVector(dirs[2], len[2]), r: c.back[2] });
      }
      bend(js, dirs, (j) => j.grip[k]);
    });
    const { ax, ay, n } = plane(0);
    // Mano suelta: cada dedo un poco mas doblado que el anterior.
    const k = 0.75 + 0.18 * FINGERS.indexOf(c.name as (typeof FINGERS)[number]);
    const sb = [25 * DEG * k, 42 * DEG * k, 26 * DEG * k];
    let acc = 0;
    solve(js, sb.map((b) => { acc += b; return ax.clone().multiplyScalar(Math.cos(acc)).addScaledVector(ay, Math.sin(acc)); }), 'soft');
    // Pinza de la chapa: el indice engancha una cara y los demas se recogen.
    const base0 = c.name === 'Index' ? [44 * DEG, 46 * DEG, 24 * DEG] : c.name === 'Middle' ? [58 * DEG, 66 * DEG, 36 * DEG] : [72 * DEG, 88 * DEG, 52 * DEG];
    const bent = (z: number): THREE.Vector3[] => {
      let sum = 0;
      return base0.map((b) => { sum += b * z; return ax.clone().multiplyScalar(Math.cos(sum)).addScaledVector(ay, Math.sin(sum)); });
    };
    let pd = bent(1);
    if (c.name === 'Index') {
      for (let z = 0.9; z < 1.7; z += 0.05) {
        pd = bent(z);
        const tip = J[0].clone().addScaledVector(pd[0], len[0]).addScaledVector(pd[1], len[1]).addScaledVector(pd[2], len[2] * 0.72);
        // La chapa se apoya en la yema del indice, por el lado de la palma.
        const pad = V().crossVectors(n, pd[2]).normalize();
        h.pinchC = tip.clone().addScaledVector(pad, c.pad[2] + 0.003);
        h.pinchN = pad.clone();
        const opp = h.pinchC.clone().addScaledVector(pad, THUMB_FLESH + 0.002);
        if (!tp || opp.distanceTo(tp[0]) < thumbReach * 0.95) break;
      }
      void capR;
    }
    solve(js, pd, 'pinch');
  }

  // El pulgar.
  const th = [1, 2, 3].map((i) => get('Thumb' + i)).filter(Boolean) as THREE.Bone[];
  if (th.length === 3) {
    const pos = th.map((x) => toHand(hand, x));
    const last = pos[2].clone().sub(pos[1]).normalize();
    const tipV = (skin.get(th[2].name) ?? []).map((v) => v.clone().sub(pos[2]).dot(last));
    pos.push(pos[2].clone().addScaledVector(last, pct(tipV, 0.985, pos[2].distanceTo(pos[1])) * 0.88));
    const js: Joint[] = [];
    for (let i = 0; i < 3; i++) {
      const next = i < 2 ? th[i + 1].position.clone() : th[2].worldToLocal(hand.localToWorld(pos[3].clone()));
      js.push(setJoint(th[i], next));
    }
    const len = [pos[1].distanceTo(pos[0]), pos[2].distanceTo(pos[1]), pos[3].distanceTo(pos[2])];
    const rest = [0, 1, 2].map((i) => pos[i + 1].clone().sub(pos[i]).normalize());
    // Hacia donde mira la yema: el eje mas flaco de la punta, del lado de la palma.
    const T: ThumbRig = { o: pos[0], d: rest, len, n: padNormal(skin.get(th[2].name) ?? [], pos[2], rest[2], a.clone().addScaledVector(p, 1)), pad: [] };
    for (let i = 0; i < 3; i++) {
      const up = T.n.clone().addScaledVector(rest[i], -T.n.dot(rest[i])).normalize();
      const hi: number[] = [];
      for (const v of skin.get(th[i].name) ?? []) {
        const r = v.clone().sub(pos[i]);
        const t = r.dot(rest[i]) / len[i];
        if (t > 0.2 && t < 0.85) hi.push(r.dot(up));
      }
      T.pad.push(clamp(pct(hi, 0.86, THUMB_FLESH / 0.75) * 0.75, 0.006, i ? 0.0095 : 0.014));
    }
    // Agarre: el pulgar abraza el palo por el otro lado y monta la yema sobre el
    // indice, que es lo que tranca el puno.
    over.forEach((ov, k) => {
      const [ix, md] = ov;
      const g = h.lay[k];
      const stick: Capsule = { a: g.c.clone().addScaledVector(g.d, -0.12), b: g.c.clone().addScaledVector(g.d, 0.12), r: stickR };
      const at = ix.at.clone().lerp(md.at, 0.12);
      const nn = ix.n.clone().lerp(md.n, 0.2).normalize();
      const qs = wrapThumb(T, stick, block[k], at, nn);
      const world = js.map((_, i) => js.slice(0, i + 1).reduce((q, j) => q.multiply(j.rest), Q()));
      const pq = Q();
      js.forEach((j, i) => {
        const w = qs[i].clone().multiply(world[i]);
        j.grip[k].copy(pq.invert().multiply(w));
        pq.copy(w);
      });
    });
    // Pinza: la yema del pulgar contra la otra cara de la chapa.
    const face = h.pinchC.clone().addScaledVector(h.pinchN, 0.003);
    const up = p.clone().multiplyScalar(0.9).addScaledVector(f, 0.55);
    solve(js, thumbPad(pos[0], len, rest, face, h.pinchN, up, THUMB_FLESH, 0.6), 'pinch');
    // Suelto: a medio camino entre el reposo y el cierre.
    for (const j of js) j.soft.copy(j.rest).slerp(j.grip[1], 0.36);
  }
  return h;
}

interface Capsule {
  a: THREE.Vector3;
  b: THREE.Vector3;
  r: number;
}

/** El pulgar en reposo: base, direcciones y largos de sus huesos, hacia donde mira la yema y su carne. */
interface ThumbRig {
  o: THREE.Vector3;
  d: THREE.Vector3[];
  len: number[];
  n: THREE.Vector3;
  pad: number[];
}

/** Distancia entre dos segmentos. */
function segSeg(p1: THREE.Vector3, q1_: THREE.Vector3, p2: THREE.Vector3, q2_: THREE.Vector3): number {
  const d1 = q1_.clone().sub(p1);
  const d2 = q2_.clone().sub(p2);
  const r = p1.clone().sub(p2);
  const a = d1.dot(d1);
  const e = d2.dot(d2);
  const f = d2.dot(r);
  const c = d1.dot(r);
  const b = d1.dot(d2);
  const den = a * e - b * b;
  let s = den > 1e-14 ? clamp((b * f - c * e) / den, 0, 1) : 0;
  let t = (b * s + f) / e;
  if (t < 0) {
    t = 0;
    s = clamp(-c / a, 0, 1);
  } else if (t > 1) {
    t = 1;
    s = clamp((b - c) / a, 0, 1);
  }
  return r.addScaledVector(d1, s).addScaledVector(d2, -t).length();
}

/** La punta de un dedo es mas ancha que gruesa: su eje corto dice hacia donde mira la yema. */
function padNormal(skin: THREE.Vector3[], o: THREE.Vector3, d: THREE.Vector3, toward: THREE.Vector3): THREE.Vector3 {
  const ref = toward.clone().addScaledVector(d, -toward.dot(d)).normalize();
  const lat = V().crossVectors(d, ref);
  let xx = 0;
  let xy = 0;
  let yy = 0;
  let mx = 0;
  let my = 0;
  const pts = skin.map((v) => v.clone().sub(o)).filter((v) => v.dot(d) > 0.004).map((v) => [v.dot(ref), v.dot(lat)]);
  if (pts.length < 8) return ref;
  for (const [x, y] of pts) {
    mx += x / pts.length;
    my += y / pts.length;
  }
  for (const [x, y] of pts) {
    xx += (x - mx) ** 2;
    xy += (x - mx) * (y - my);
    yy += (y - my) ** 2;
  }
  const ang = 0.5 * Math.atan2(2 * xy, xx - yy) + Math.PI / 2;
  const n = ref.clone().multiplyScalar(Math.cos(ang)).addScaledVector(lat, Math.sin(ang));
  return n.dot(ref) < 0 ? n.negate() : n;
}

/**
 * Cierra el pulgar sobre un palo: su base se arrima, el nudillo y la punta se
 * doblan hacia la yema y esta termina sobre el lomo del indice. Sin atravesar
 * ni el palo ni los dedos. Devuelve el giro de cada hueso en el espacio de la mano.
 */
function wrapThumb(T: ThumbRig, stick: Capsule, block: Capsule[], at: THREE.Vector3, n: THREE.Vector3): THREE.Quaternion[] {
  const N = T.d.map((d) => T.n.clone().addScaledVector(d, -T.n.dot(d)).normalize());
  const K = T.d.map((d, i) => V().crossVectors(d, N[i]));
  const lim = [[-15, 60], [-35, 35], [-15, 55], [-5, 55], [-8, 72]].map((l) => l.map((x) => x * DEG));
  const turn = (x: number[]): THREE.Quaternion[] => {
    const a = Q().setFromAxisAngle(N[0], x[1]).multiply(Q().setFromAxisAngle(K[0], x[0])).multiply(Q().setFromAxisAngle(T.d[0], x[2]));
    const b = a.clone().multiply(Q().setFromAxisAngle(K[1], x[3]));
    return [a, b, b.clone().multiply(Q().setFromAxisAngle(K[2], x[4]))];
  };
  const hard = (g: number, tol: number): number => (g < 0 ? (g / tol) ** 2 : 0);
  const cost = (x: number[]): number => {
    const q = turn(x);
    const J = [T.o.clone()];
    for (let i = 0; i < 3; i++) J.push(T.d[i].clone().applyQuaternion(q[i]).multiplyScalar(T.len[i]).add(J[i]));
    let k = 0;
    for (let i = 0; i < 3; i++) {
      // La base del metacarpiano esta metida en la palma: solo cuenta su mitad de afuera.
      const A = i ? J[i] : J[0].clone().lerp(J[1], 0.5);
      const g = segSeg(A, J[i + 1], stick.a, stick.b) - stick.r - T.pad[i];
      k += hard(g, 0.0013) + (Math.max(0, g) / [0.02, 0.009, 0.016][i]) ** 2 * [0.3, 0.8, 0.35][i];
      if (i) for (const c of block) k += hard(segSeg(A, J[i + 1], c.a, c.b) - c.r - T.pad[i] * 0.95, 0.0015);
    }
    const pad = N[2].clone().applyQuaternion(q[2]);
    const tip = J[2].clone().lerp(J[3], 0.62).addScaledVector(pad, T.pad[2]);
    k += (tip.distanceTo(at) / 0.0085) ** 2 + (1 + pad.dot(n)) * 0.7;
    k += (x[0] / 0.8) ** 2 * 0.25 + (x[1] / 0.45) ** 2 * 0.3 + ((x[2] - 0.2) / 0.55) ** 2 * 0.35;
    k += ((x[3] - 0.3) / 0.5) ** 2 * 0.3 + ((x[4] - 0.55) / 0.5) ** 2 * 0.3;
    return k;
  };
  const tries: { x: number[]; c: number }[] = [];
  for (const u of [0.1, 0.5, 0.9]) for (const v of [-0.35, 0, 0.35]) for (const r of [0, 0.55]) for (const m of [0.15, 0.6]) for (const i of [0.2, 0.8]) {
    const x = [u, v, r, m, i];
    tries.push({ x, c: cost(x) });
  }
  tries.sort((a, b) => a.c - b.c);
  let best = tries[0];
  for (const t of tries.slice(0, 5)) {
    let cur = t;
    for (let step = 0.2; step > 0.006; ) {
      let moved = false;
      for (let i = 0; i < 5; i++) {
        for (const sg of [step, -step]) {
          const x = cur.x.slice();
          x[i] = clamp(x[i] + sg, lim[i][0], lim[i][1]);
          const c = cost(x);
          if (c < cur.c - 1e-9) {
            cur = { x, c };
            moved = true;
          }
        }
      }
      if (!moved) step *= 0.5;
    }
    if (cur.c < best.c) best = cur;
  }
  return turn(best.x);
}

/** Entre que dos poses de puno cae una diagonal, y a que distancia. */
function between(slope: number): [number, number, number] {
  const t = clamp(slope, SLOPES[0], SLOPES[2]);
  return t <= SLOPES[1] ? [0, 1, (t - SLOPES[0]) / (SLOPES[1] - SLOPES[0])] : [1, 2, (t - SLOPES[1]) / (SLOPES[2] - SLOPES[1])];
}

/** Acuesta el palo en la mano con una diagonal dada. */
export function setSlope(h: Hand, slope: number): void {
  const [i, j, u] = between(slope);
  const A = h.lay[i];
  const B = h.lay[j];
  h.slope = slope;
  h.gripC.copy(A.c).lerp(B.c, u);
  h.gripD.copy(A.d).lerp(B.d, u).normalize();
  h.toPinky = A.toPinky + (B.toPinky - A.toPinky) * u;
  h.toIndex = A.toIndex + (B.toIndex - A.toIndex) * u;
}

/**
 * Pulgar que apoya la yema en un punto: `n` es la normal hacia el lado del
 * pulgar y `dir` hacia donde apunta su ultima falange. Busca la inclinacion que
 * deja sus tres articulaciones dentro de lo que un pulgar puede hacer.
 */
function thumbPad(
  base: THREE.Vector3,
  len: number[],
  rest: THREE.Vector3[],
  at: THREE.Vector3,
  n: THREE.Vector3,
  dir: THREE.Vector3,
  flesh: number,
  along: number,
): THREE.Vector3[] {
  const flat = dir.clone().addScaledVector(n, -dir.dot(n)).normalize();
  const side = V().crossVectors(n, flat);
  let best = Infinity;
  let out = rest;
  for (let ia = -6; ia <= 6; ia++) {
    for (let ib = -2; ib <= 5; ib++) {
      const az = ia * 12 * DEG;
      const el = ib * 11 * DEG;
      // Girar en el plano de apoyo y picar hacia el.
      const t = flat.clone().multiplyScalar(Math.cos(az)).addScaledVector(side, Math.sin(az)).multiplyScalar(Math.cos(el)).addScaledVector(n, -Math.sin(el)).normalize();
      const A = at.clone().addScaledVector(n, flesh * (0.72 + 0.28 * Math.cos(el)));
      const J3 = A.clone().addScaledVector(t, -len[2] * along);
      const d = J3.clone().sub(base);
      const D = d.length();
      d.divideScalar(D);
      const reach = clamp(D, Math.abs(len[0] - len[1]) + 0.004, len[0] + len[1] - 0.0008);
      const x = (len[0] ** 2 - len[1] ** 2 + reach ** 2) / (2 * reach);
      const hh = Math.sqrt(Math.max(0, len[0] ** 2 - x * x));
      // El nudillo del pulgar sale hacia donde ya apunta en reposo.
      const pole = rest[0].clone().addScaledVector(d, -rest[0].dot(d)).normalize();
      for (const tw of [-50, -25, 0, 25, 50]) {
        const q = V().crossVectors(d, pole);
        const J2 = base.clone().addScaledVector(d, x).addScaledVector(pole, hh * Math.cos(tw * DEG)).addScaledVector(q, hh * Math.sin(tw * DEG));
        const d0 = J2.clone().sub(base).normalize();
        const d1 = J3.clone().sub(J2).normalize();
        let c = (Math.max(0, d0.angleTo(rest[0]) - 0.2) / 0.4) ** 2;
        c += (Math.max(0, d1.angleTo(d0) - 0.25) / 0.5) ** 2;
        c += (Math.max(0, t.angleTo(d1) - 0.35) / 0.55) ** 2;
        c += (az / 0.8) ** 2 * 0.25 + (Math.max(0, el - 0.35) / 0.4) ** 2 * 0.3;
        c += (Math.abs(D - reach) / 0.0025) ** 2;
        // La ultima falange se dobla hacia la yema, no hacia el dorso.
        const bendIn = V().crossVectors(d1, t).dot(V().crossVectors(t, n.clone().negate()));
        if (bendIn < 0) c += -bendIn * 3;
        if (c < best) {
          best = c;
          out = [d0, d1, t];
        }
      }
    }
  }
  return out;
}

export type HandPose = 'grip' | 'pinch' | 'soft';

const q1 = Q();
const q2 = Q();
const q3 = Q();
const m1 = new THREE.Matrix4();
const m2 = new THREE.Matrix4();

/** Cierra los dedos. w = 0 deja la mano como venga en la animacion. */
export function poseFingers(h: Hand, pose: HandPose, w: number): void {
  if (w <= 0.001) return;
  const k = Math.min(1, w);
  const [i, j, u] = between(h.slope);
  for (const x of h.joints) {
    if (pose === 'grip') q1.copy(x.grip[i]).slerp(x.grip[j], u);
    else q1.copy(x[pose]);
    x.bone.quaternion.slerp(q1, k);
  }
}

// ---------------------------------------------------------------- brazo

/** Donde queda el codo. Devuelve lo que le falto al brazo para llegar. */
export function elbowAt(h: Hand, S: THREE.Vector3, W: THREE.Vector3, pole: THREE.Vector3, scale: number, out: THREE.Vector3): number {
  const l1 = h.l1 * scale;
  const l2 = h.l2 * scale;
  const dir = W.clone().sub(S);
  const D0 = dir.length();
  dir.divideScalar(Math.max(D0, 1e-6));
  const d = clamp(D0, Math.abs(l1 - l2) + 0.02, (l1 + l2) * 0.9985);
  const a = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
  const hh = Math.sqrt(Math.max(0, l1 * l1 - a * a));
  const pp = pole.clone().addScaledVector(dir, -pole.dot(dir));
  if (pp.lengthSq() < 1e-7) pp.set(0, -1, 0).addScaledVector(dir, dir.y);
  out.copy(S).addScaledVector(dir, a).addScaledVector(pp.normalize(), hh);
  return D0 - d;
}

/**
 * Arranca un cuadro: cuantos radianes puede girar el codo alrededor del brazo (infinito
 * despues de un corte) y hacia donde le queda comodo: atras, abajo y afuera.
 */
export function abreCodo(h: Hand, tope: number, comodo: THREE.Vector3): void {
  h.codo.antes.copy(h.codo.v);
  h.codo.tope = tope;
  h.codo.comodo.copy(comodo);
}

/**
 * El codo gira alrededor de la linea hombro-mano, y cuando el brazo cambia de oficio lo
 * que le piden puede quedar del otro lado. Aqui se le pone un tope a la prisa con que
 * gira, para que llegue pero sin aparecer del otro lado de golpe. Se puede llamar varias
 * veces por cuadro: siempre cuenta desde donde estaba en el anterior.
 */
export function sigueCodo(h: Hand, W: THREE.Vector3, pole: THREE.Vector3): void {
  const g = h.arm.parent!.getWorldQuaternion(Q());
  const d = W.clone().sub(h.arm.getWorldPosition(V())).normalize();
  const n = pole.clone().addScaledVector(d, -pole.dot(d));
  const l = n.length() / Math.max(1e-6, pole.length());
  const o = h.codo.antes.clone().applyQuaternion(g);
  o.addScaledVector(d, -o.dot(d));
  if (h.codo.tope < 50 && o.lengthSq() > 1e-3) {
    o.normalize();
    if (l < 1e-3) n.copy(o);
    n.normalize();
    const x = o.angleTo(n);
    // Si le piden que apunte a lo largo del brazo no hay lado bueno: que casi ni se mueva.
    const paso = h.codo.tope * clamp(l / 0.35, 0.12, 1);
    if (x > paso) {
      let hacia = Math.sign(V().crossVectors(o, n).dot(d) || 1);
      // Un codo no pasa por delante ni por encima de la mano: si por lo mas corto le toca
      // eso, da la vuelta por atras.
      const c = h.codo.comodo.clone().addScaledVector(d, -h.codo.comodo.dot(d));
      if (x > 1.1 && c.lengthSq() > 0.04) {
        const de = (v: THREE.Vector3): number => Math.atan2(V().crossVectors(c, v).dot(d), c.dot(v));
        hacia = Math.sign(de(n) - de(o)) || hacia;
      }
      n.copy(o).applyAxisAngle(d, hacia * paso);
    }
  }
  if (n.lengthSq() < 1e-6) return;
  pole.copy(n.normalize());
  h.codo.v.copy(n).applyQuaternion(g.invert());
}

export interface ArmGoal {
  /** Muneca y giro de la mano, en mundo. */
  w: THREE.Vector3;
  q: THREE.Quaternion;
}

/** Giro que lleva la terna (x, y aprox) local a la del mundo. */
function basisQ(lx: THREE.Vector3, ly: THREE.Vector3, wx: THREE.Vector3, wy: THREE.Vector3, out: THREE.Quaternion): THREE.Quaternion {
  const a = lx.clone().normalize();
  const b = ly.clone().addScaledVector(a, -ly.dot(a)).normalize();
  const A = wx.clone().normalize();
  const B = wy.clone().addScaledVector(A, -wy.dot(A)).normalize();
  m1.makeBasis(a, b, V().crossVectors(a, b));
  m2.makeBasis(A, B, V().crossVectors(A, B));
  return out.setFromRotationMatrix(m2.multiply(m1.transpose()));
}

/**
 * Donde tiene que ir la mano para agarrar el palo. P es el punto del eje donde
 * va el centro del puno, D la direccion hacia la punta y `palm` hacia donde mira
 * la palma en la captura. La diagonal sale del angulo entre antebrazo y palo.
 */
export function gripGoal(h: Hand, P: THREE.Vector3, D: THREE.Vector3, palm: THREE.Vector3, pole: THREE.Vector3, scale: number, out: ArmGoal): void {
  const S = h.arm.getWorldPosition(V());
  const E = V();
  const look = palm.clone();
  const u = V();
  let open = 0;
  let rolled = 0;
  const place = (): void => {
    basisQ(h.gripD, h.p, D, look, out.q);
    out.w.copy(h.gripC).multiplyScalar(-scale).applyQuaternion(out.q).add(P);
    elbowAt(h, S, out.w, pole, scale, E);
    u.copy(out.w).sub(E).normalize();
    open = u.angleTo(D);
  };
  // La muneca dobla lo menos posible: la mano rueda un poco sobre el palo hacia
  // el antebrazo y la diagonal pone parte del resto.
  const side = V();
  const f = V();
  for (let i = 0; i < 4; i++) {
    place();
    f.copy(h.f).applyQuaternion(out.q).addScaledVector(D, -h.f.clone().applyQuaternion(out.q).dot(D)).normalize();
    side.crossVectors(D, f);
    const across = Math.hypot(u.dot(f), u.dot(side));
    const off = across > 0.12 ? Math.atan2(u.dot(side), u.dot(f)) : 0;
    // El desvio total respecto a la captura es lo ya rodado mas lo que falta.
    const goal = clamp((off + rolled) * 0.32, -22 * DEG, 22 * DEG) * clamp((across - 0.12) / 0.3, 0, 1);
    look.applyAxisAngle(D, goal - rolled);
    rolled = goal;
    const best = Math.atan2(u.dot(D), across * Math.cos(off));
    setSlope(h, clamp(30 * DEG + 0.55 * (best - 30 * DEG), SLOPES[0], SLOPES[2]));
  }
  place();
  // Y si aun asi se pasa de lo que da una muneca, rueda lo que falte.
  const ext = (): number => Math.atan2(u.dot(V().copy(h.p).applyQuaternion(out.q)), u.dot(V().copy(h.f).applyQuaternion(out.q)));
  for (let i = 0; i < 3; i++) {
    const e = ext();
    const over = e > 56 * DEG ? e - 56 * DEG : e < -38 * DEG ? e + 38 * DEG : 0;
    if (Math.abs(over) < 0.01) break;
    const probe = 0.08;
    look.applyAxisAngle(D, probe);
    place();
    const slope = (ext() - e) / probe;
    look.applyAxisAngle(D, -probe + clamp(Math.abs(slope) > 0.15 ? -over / slope : 0, -0.5, 0.5));
    place();
  }
  f.copy(h.f).applyQuaternion(out.q);
  const a = h.a.clone().applyQuaternion(out.q);
  h.diag.ext = ext() / DEG;
  h.diag.dev = -Math.atan2(u.dot(a), u.dot(f)) / DEG;
  h.diag.slope = h.slope / DEG;
  h.diag.open = open / DEG;
}

/** Una mano contada desde su antebrazo: cuanto gira sobre el y cuanto se dobla. */
export interface Muneca {
  giro: number;
  dobla: THREE.Quaternion;
}

export const muneca = (): Muneca => ({ giro: 0, dobla: Q() });

/** Lee como esta puesta una mano sobre su antebrazo. */
export function mideMuneca(h: Hand, S: THREE.Vector3, g: ArmGoal, pole: THREE.Vector3, scale: number, out: Muneca): Muneca {
  const E = V();
  elbowAt(h, S, g.w, pole, scale, E);
  return leeMuneca(h, S, E, g, out);
}

/** Lo mismo con el codo ya puesto. */
export function leeMuneca(h: Hand, S: THREE.Vector3, E: THREE.Vector3, g: ArmGoal, out: Muneca): Muneca {
  const u = V();
  const n = Q();
  reposo(h, S, E, g.w, u, n).invert();
  u.applyQuaternion(n);
  const r = n.multiply(g.q);
  const t = 2 * Math.atan2(r.x * u.x + r.y * u.y + r.z * u.z, r.w);
  out.giro = Math.atan2(Math.sin(t), Math.cos(t));
  out.dobla.setFromAxisAngle(u, -out.giro).multiply(r);
  return out;
}

/** La mano puesta asi en el antebrazo que llega a `W`. */
export function ponMuneca(h: Hand, S: THREE.Vector3, W: THREE.Vector3, pole: THREE.Vector3, scale: number, m: Muneca, out: THREE.Quaternion): THREE.Quaternion {
  const E = V();
  const u = V();
  const n = Q();
  elbowAt(h, S, W, pole, scale, E);
  reposo(h, S, E, W, u, n);
  u.applyQuaternion(out.copy(n).invert());
  return out.setFromAxisAngle(u, m.giro).multiply(m.dobla).premultiply(n);
}

/**
 * De una mano a otra girando el antebrazo, que es como lo hace una persona. Mezclando los
 * giros en el mundo, el lado corto cambiaba a medio camino y la mano daba un latigazo.
 */
export function mezclaMuneca(a: Muneca, b: Muneca, k: number, out: Muneca): Muneca {
  out.giro = a.giro + (b.giro - a.giro) * k;
  out.dobla.slerpQuaternions(a.dobla, b.dobla, k);
  return out;
}

/**
 * Una mano gira rapido pero no aparece girada. Si lo que se le pide cambia de lado de un
 * cuadro al otro, va para alla por el camino de una muneca: pasando por el centro.
 */
export class FrenoMano {
  private antes = muneca();
  private va = muneca();
  private hay = false;
  private paso = Infinity;

  olvida(): void {
    this.hay = false;
  }

  /** Empieza el cuadro: de aqui en adelante, y las veces que se resuelva, no gira mas de `paso`. */
  cuadro(paso: number): void {
    this.antes.giro = this.va.giro;
    this.antes.dobla.copy(this.va.dobla);
    this.paso = this.hay ? paso : Infinity;
  }

  /** Lo que se puede de lo que se le pide. Cambia `m`. Devuelve si hubo que frenarla. */
  lleva(m: Muneca): boolean {
    let freno = false;
    if (this.paso < Infinity) {
      const falta = m.giro - this.antes.giro;
      const t = this.antes.dobla.angleTo(m.dobla);
      if (Math.abs(falta) > this.paso) {
        m.giro = this.antes.giro + Math.sign(falta) * this.paso;
        freno = true;
      }
      if (t > this.paso) {
        m.dobla.slerp(this.antes.dobla, 1 - this.paso / t);
        freno = true;
      }
    }
    this.va.giro = m.giro;
    this.va.dobla.copy(m.dobla);
    this.hay = true;
    return freno;
  }
}

/** Donde va la mano cuando no agarra nada: muneca, dedos y palma dados. */
export function freeGoal(h: Hand, wrist: THREE.Vector3, fingers: THREE.Vector3, palm: THREE.Vector3, out: ArmGoal): void {
  out.w.copy(wrist);
  basisQ(h.f, h.p, fingers, palm, out.q);
}

/** Pone un hueso con la direccion y la bisagra que se le piden, en mundo. */
function setFrame(bone: THREE.Bone, inv: THREE.Matrix4, dir: THREE.Vector3, hinge: THREE.Vector3, w: number): void {
  const d = dir.clone().normalize();
  const n = hinge.clone().addScaledVector(d, -hinge.dot(d)).normalize();
  m1.makeBasis(d, n, V().crossVectors(d, n)).multiply(inv);
  const goal = q1.setFromRotationMatrix(m1);
  bone.parent!.getWorldQuaternion(q2);
  bone.quaternion.slerp(q2.invert().multiply(goal), w);
  bone.updateWorldMatrix(false, true);
}

/** La mano sin girar nada sobre el antebrazo, con el codo en `E` y la muneca en `W`. Deja en `u` el eje del antebrazo. */
export function reposo(h: Hand, S: THREE.Vector3, E: THREE.Vector3, W: THREE.Vector3, u: THREE.Vector3, out: THREE.Quaternion): THREE.Quaternion {
  const dir = W.clone().sub(S).normalize();
  const o = E.clone().sub(S);
  o.addScaledVector(dir, -o.dot(dir));
  const n = o.lengthSq() > 1e-8 ? V().crossVectors(o.normalize(), dir) : V(-1, 0, 0);
  u.copy(W).sub(E).normalize();
  n.addScaledVector(u, -n.dot(u)).normalize();
  m1.makeBasis(u, n, V().crossVectors(u, n)).multiply(h.foreInv);
  return out.setFromRotationMatrix(m1).multiply(h.rest);
}

/** Cuanto gira la mano sobre el antebrazo desde su descanso, con el codo en `E`. Deja en `u` el eje del antebrazo. */
export function giroMano(h: Hand, S: THREE.Vector3, E: THREE.Vector3, g: ArmGoal, u: THREE.Vector3): number {
  const delta = g.q.clone().multiply(reposo(h, S, E, g.w, u, q1).invert());
  const tw = 2 * Math.atan2(delta.x * u.x + delta.y * u.y + delta.z * u.z, delta.w);
  return Math.atan2(Math.sin(tw), Math.cos(tw));
}

/** Lleva el brazo entero a su sitio: hombro, codo, muneca y el giro del antebrazo. */
export function moveArm(h: Hand, g: ArmGoal, pole: THREE.Vector3, w: number, scale: number): void {
  const S = h.arm.getWorldPosition(V());
  const E = V();
  h.diag.miss = elbowAt(h, S, g.w, pole, scale, E);
  const dir = g.w.clone().sub(S).normalize();
  const out = E.clone().sub(S);
  out.addScaledVector(dir, -out.dot(dir));
  // brazo x antebrazo apunta siempre a (codo hacia afuera) x (direccion al puno).
  const hinge = out.lengthSq() > 1e-8 ? V().crossVectors(out.normalize(), dir) : V(-1, 0, 0);
  setFrame(h.arm, h.armInv, E.clone().sub(S), hinge, w);
  const e2 = h.fore.getWorldPosition(V());
  const u = g.w.clone().sub(e2).normalize();
  setFrame(h.fore, h.foreInv, u, hinge, w);
  // Parte del giro de la mano lo pone el antebrazo, que es como funciona de verdad.
  const neutral = h.fore.getWorldQuaternion(Q()).multiply(h.rest);
  const delta = g.q.clone().multiply(neutral.invert());
  const tw = 2 * Math.atan2(delta.x * u.x + delta.y * u.y + delta.z * u.z, delta.w);
  let twist = Math.atan2(Math.sin(tw), Math.cos(tw));
  // En un batazo muy alto la mano pasa un pelo de la media vuelta y se devuelve. El antebrazo
  // sigue del mismo lado: cambiarlo de un cuadro a otro es un latigazo.
  const otra = twist - Math.sign(twist) * 2 * Math.PI;
  if (Math.abs(otra) < 4 && Math.abs(otra - h.gira) < Math.abs(twist - h.gira)) twist = otra;
  h.gira = twist;
  q1.setFromAxisAngle(u, Math.sign(twist) * Math.max(0, Math.min(1.9, Math.abs(twist), ((4 - Math.abs(twist)) * 1.9) / 0.6)) * 0.58 * w);
  h.fore.parent!.getWorldQuaternion(q2);
  q3.copy(q2).invert().multiply(q1).multiply(q2);
  h.fore.quaternion.premultiply(q3);
  h.fore.updateWorldMatrix(false, true);
  h.hand.parent!.getWorldQuaternion(q2);
  h.hand.quaternion.slerp(q2.invert().multiply(g.q), w);
  h.hand.updateWorldMatrix(false, true);
}
