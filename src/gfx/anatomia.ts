// Lo que un cuerpo de verdad no hace.
//
// La captura dice por donde iban las manos de otra persona, con otra barriga y otros
// hombros. Puestas en este cuerpo, y sobre todo al pasar de un gesto a otro, la mano
// corta camino por dentro del pecho y el codo se queda a la espalda. Aqui se cuida eso:
//
//  - la mano va de un sitio a otro girando alrededor del hombro, no en linea recta,
//  - el codo se abre para el lado donde no estorba el cuerpo,
//  - si ni asi cabe, el cuerpo empuja la mano hacia afuera,
//  - y la muneca y la cadera giran hasta donde gira una persona.

import * as THREE from 'three/webgpu';
import { clamp, pliega } from './cuerpo';
import type { Contorno, Zona } from './contorno';
import { ArmGoal, Hand, elbowAt, giroMano } from './grip';

const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);

/** Lo mas cerca que llega una muneca de su hombro con el codo cerrado del todo, en largos de brazo. */
export const CERRADO = 0.36;

/** El pecho en el mundo: al frente, hacia arriba y hacia afuera por el lado de este brazo. */
export interface Pecho {
  fr: THREE.Vector3;
  up: THREE.Vector3;
  af: THREE.Vector3;
}

/** Lo que tiene que quedar fuera de la ropa: el eje del hueso con parte de su grueso. */
const CODO = 0.028;
const ANTE = 0.03;
const MUNECA = 0.024;
const NUDILLO = 0.012;

const _E = V();
const _W = V();
const _S = V();
const _d = V();
const _n = V();
const _x = V();
const _k = V();
const _o = V();
const _u = V();
const _e = V();
const _pole = V();
const _r = V();

const _j = V();
const _y = V();

/** Va hasta `meta` con peso y sin pasarse: resorte con el freno justo. */
function muelle(x: THREE.Vector3, v: THREE.Vector3, meta: THREE.Vector3, k: number, dt: number): void {
  const e = Math.exp(-k * dt);
  _y.copy(x).sub(meta);
  _j.copy(v).addScaledVector(_y, k);
  v.addScaledVector(_j, -k * dt).multiplyScalar(e);
  x.copy(meta).addScaledVector(_y.addScaledVector(_j, dt), e);
}

/** El cuidado de un brazo libre. Guarda lo que tuvo que correr la mano y para donde. */
export class Cuidado {
  /** Lo que se aparto la muneca, en el marco del pecho, y a que prisa va. */
  private corre = V();
  private correV = V();
  /** Por donde salio la ultima vez que toco el cuerpo, en el marco del pecho. */
  private sale = V();
  private hace = 9;
  /** Cuanto se abrio el codo de lo que pedia la captura. */
  private giro = 0;
  private giroV = 0;
  /** Lo mas metido que quedo, en metros. Para revisar. */
  hondo = 0;

  constructor(private cuerpo: Contorno, private zonas: Set<Zona>) {}

  olvida(): void {
    this.corre.set(0, 0, 0);
    this.correV.set(0, 0, 0);
    this.giro = this.giroV = 0;
    this.hace = 9;
  }

  private al(v: THREE.Vector3, P: Pecho, out: THREE.Vector3): THREE.Vector3 {
    return out.set(v.dot(P.af), v.dot(P.up), v.dot(P.fr));
  }

  private del(v: THREE.Vector3, P: Pecho, out: THREE.Vector3): THREE.Vector3 {
    const { x, y, z } = v;
    return out.set(0, 0, 0).addScaledVector(P.af, x).addScaledVector(P.up, y).addScaledVector(P.fr, z);
  }

  /** Cuanto estorba el cuerpo con el codo y la muneca ahi. Deja en `_x` y `_n` lo peor y su salida. */
  private estorba(E: THREE.Vector3, W: THREE.Vector3, K: THREE.Vector3, detalle: boolean): number {
    let suma = 0;
    let peor = 0;
    this.palanca = 1;
    for (let i = 0; i < 5; i++) {
      const [q, radio, brazo] = i === 0 ? [_k.copy(E), CODO, 1.7] : i === 1 ? [_k.copy(E).lerp(W, 0.33), ANTE, 1.5] : i === 2 ? [_k.copy(E).lerp(W, 0.68), ANTE, 1.2] : i === 3 ? [_k.copy(W), MUNECA, 1] : [_k.copy(K), NUDILLO, 1];
      const pen = radio + this.cuerpo.dentro(q, this.zonas, detalle ? _o : null);
      if (pen <= 0) continue;
      suma += pen;
      if (detalle && pen > peor) {
        peor = pen;
        this.palanca = brazo;
        _x.copy(q);
        _n.copy(_o);
      }
    }
    this.peor = peor;
    return suma;
  }

  private palanca = 1;
  private peor = 0;

  /** Lo que un hombro no da: el codo muy atras, por detras de la espalda o por encima con la mano abajo. */
  private forzado(E: THREE.Vector3, S: THREE.Vector3, W: THREE.Vector3, P: Pecho): number {
    const u = this.al(_u.copy(E).sub(S).normalize(), P, _u);
    let f = Math.max(0, -0.7 - u.z) * 0.6;
    if (u.z < 0) f += Math.max(0, -0.08 - u.x) * 0.6;
    f += Math.max(0, -0.66 - u.x) * 0.6;
    const baja = clamp(_e.copy(S).sub(W).dot(P.up) / 0.25, 0, 1);
    f += Math.max(0, u.y - 0.12) * 0.12 * baja;
    return f;
  }

  /** El mejor lado para el codo, en radianes desde lo que pedia la captura. */
  private busca(h: Hand, S: THREE.Vector3, W: THREE.Vector3, K: THREE.Vector3, pole: THREE.Vector3, P: Pecho, scale: number, cerca: number): number {
    const d = _d.copy(W).sub(S).normalize();
    const base = _pole.copy(pole).addScaledVector(d, -pole.dot(d));
    if (base.lengthSq() < 1e-6) return this.giro;
    base.normalize();
    let mejor = Infinity;
    let cual = 0;
    const prueba = (g: number): void => {
      elbowAt(h, S, W, _r.copy(base).applyAxisAngle(d, g), scale, _E);
      const c = 9 * this.estorba(_E, W, K, false) + this.forzado(_E, S, W, P) + 0.034 * Math.abs(g) + 0.022 * Math.abs(g - this.giro);
      if (c < mejor) {
        mejor = c;
        cual = g;
      }
    };
    const N = cerca < 3 ? 4 : 12;
    for (let i = -N; i <= N; i++) {
      const g = cerca < 3 ? this.giro + (i / N) * cerca : (i / N) * Math.PI;
      if (Math.abs(g) <= Math.PI + 1e-6) prueba(g);
    }
    const fino = (cerca < 3 ? cerca : Math.PI) / N;
    const c0 = cual;
    prueba(c0 - fino / 2);
    prueba(c0 + fino / 2);
    return cual;
  }

  /**
   * Acomoda la meta de la mano y el lado del codo. `rapido` es 1 en un lanzamiento, donde
   * todo pasa en decimas, y 0 en lo demas.
   */
  acomoda(h: Hand, g: ArmGoal, pole: THREE.Vector3, P: Pecho, scale: number, dt: number, corte: boolean, rapido: number): void {
    if (corte) this.olvida();
    this.hace += dt;
    const S = h.arm.getWorldPosition(_S);
    const L = (h.l1 + h.l2) * scale;
    const W = _W.copy(g.w);
    const largo = (): void => {
      _e.copy(W).sub(S);
      const l = _e.length();
      if (l < CERRADO * L) W.copy(S).addScaledVector(l > 1e-4 ? _e.divideScalar(l) : _e.copy(P.fr), CERRADO * L);
      else if (l > 0.985 * L) W.copy(S).addScaledVector(_e.divideScalar(l), 0.985 * L);
    };
    largo();
    const f = V().copy(h.f).applyQuaternion(g.q).normalize();
    const K = V();
    const W0 = V().copy(W);
    // Primero como lo pide la captura: casi siempre esta bien y no hay que tocar nada.
    elbowAt(h, S, W, pole, scale, _E);
    K.copy(W).addScaledVector(f, 0.085 * scale);
    const libre = this.estorba(_E, W, K, false) < 0.002 && this.forzado(_E, S, W, P) < 0.004;
    let giro = 0;
    if (!libre) {
      for (let i = 0; i < 6; i++) {
        K.copy(W).addScaledVector(f, 0.085 * scale);
        giro = this.busca(h, S, W, K, pole, P, scale, 9);
        const d = _d.copy(W).sub(S).normalize();
        const base = _r.copy(pole).addScaledVector(d, -pole.dot(d)).normalize().applyAxisAngle(d, giro);
        elbowAt(h, S, W, base, scale, _E);
        if (this.estorba(_E, W, K, true) < 0.003 || this.peor < 0.002) break;
        // Sale por donde entro. Recien llegado, por donde le queda mas cerca, un poco al frente.
        const n = this.al(_n, P, _u);
        if (this.hace > 0.2) {
          this.sale.copy(n);
          this.sale.z += this.peor > 0.05 && n.z > -0.5 ? 0.6 : 0.15;
        } else if (n.dot(this.sale) > 0.15) this.sale.lerp(n, 0.12);
        this.sale.normalize();
        this.hace = 0;
        const hacia = this.del(_e.copy(n).multiplyScalar(0.5).add(this.sale).normalize(), P, _e);
        W.addScaledVector(hacia, clamp((this.peor * this.palanca) / Math.max(0.4, hacia.dot(_n)), 0.002, 0.09));
        largo();
      }
    }
    // Lo que hubo que apartarla entra rapido y se va despacio: la ropa empuja, no patea.
    const quiere = this.al(_e.copy(W).sub(W0), P, _u);
    if (corte) {
      this.corre.copy(quiere);
      this.correV.set(0, 0, 0);
    } else if (dt > 1e-5) {
      // Con peso: arranca, llega y se queda, sin un tiron de un cuadro al otro.
      const crece = quiere.length() > this.corre.length();
      muelle(this.corre, this.correV, quiere, crece ? 34 + 50 * rapido : 9, dt);
    }
    this.abre(giro, libre, rapido, dt, corte);
    if (this.corre.lengthSq() < 1e-7 && Math.abs(this.giro) < 1e-3) {
      g.w.copy(W0);
      this.hondo = 0;
      return;
    }
    W.copy(W0).add(this.del(this.corre, P, _e));
    largo();
    g.w.copy(W);
    const d = _d.copy(W).sub(S).normalize();
    pole.addScaledVector(d, -pole.dot(d));
    if (pole.lengthSq() < 1e-6) pole.copy(P.fr).multiplyScalar(-1).addScaledVector(P.af, 0.6);
    pole.normalize().applyAxisAngle(d, this.giro);
  }

  /** El codo se abre con peso hasta donde haga falta. */
  private abre(giro: number, libre: boolean, rapido: number, dt: number, corte: boolean): void {
    if (corte) {
      this.giro = giro;
      this.giroV = 0;
    } else if (dt > 1e-5) {
      const falta = giro - this.giro;
      const k = libre ? 13 : 22 + 30 * rapido;
      const e = Math.exp(-k * dt);
      const x0 = -Math.atan2(Math.sin(falta), Math.cos(falta));
      const j = this.giroV + k * x0;
      const x1 = (x0 + j * dt) * e;
      this.giroV = (this.giroV - k * j * dt) * e;
      this.giro += clamp(x1 - x0, -dt * (18 + 32 * rapido), dt * (18 + 32 * rapido));
    }
  }

  /** Con la mano agarrada de algo la muneca no se mueve: nada mas se abre el codo. Con dt = 0 repite lo del cuadro. */
  codo(h: Hand, g: ArmGoal, pole: THREE.Vector3, P: Pecho, scale: number, dt: number, corte: boolean, quieto: boolean): void {
    if (corte) this.olvida();
    const S = h.arm.getWorldPosition(_S);
    if (dt > 0 || corte) {
      elbowAt(h, S, g.w, pole, scale, _E);
      const K = V().copy(h.f).applyQuaternion(g.q).normalize().multiplyScalar(0.085 * scale).add(g.w);
      const libre = quieto || (this.estorba(_E, g.w, K, false) < 0.002 && this.forzado(_E, S, g.w, P) < 0.004);
      // Mas que eso le tuerce la muneca a la mano que no puede soltar.
      this.abre(libre ? 0 : clamp(this.busca(h, S, g.w, K, pole, P, scale, 9), -0.6, 0.6), libre, 0, dt, corte);
    }
    if (Math.abs(this.giro) < 1e-3) return;
    const d = _d.copy(g.w).sub(S).normalize();
    pole.addScaledVector(d, -pole.dot(d));
    if (pole.lengthSq() < 1e-6) return;
    pole.normalize().applyAxisAngle(d, this.giro);
  }
}

/** Lo que dobla una muneca hacia los lados y adelante, comodo y al tope. */
const DOBLA = [48, 76].map((x) => (x * Math.PI) / 180);
/** Lo que da vuelta la palma con todo y antebrazo. En las tomas buenas nadie pasa de aqui. */
const VUELTA = (98 * Math.PI) / 180;

const _q = new THREE.Quaternion();

/** La mano no se dobla ni gira sobre el antebrazo mas de lo que da. El codo ya esta en su sitio. */
export function afloja(h: Hand, g: ArmGoal, pole: THREE.Vector3, scale: number): void {
  const S = h.arm.getWorldPosition(_S);
  elbowAt(h, S, g.w, pole, scale, _E);
  const u = _u.copy(g.w).sub(_E).normalize();
  const f = _e.copy(h.f).applyQuaternion(g.q).normalize();
  const a = f.angleTo(u);
  const [comodo, tope] = DOBLA;
  if (a > comodo) {
    const b = comodo + (tope - comodo) * (1 - Math.exp(-(a - comodo) / (tope - comodo)));
    const eje = _o.crossVectors(f, u);
    if (eje.lengthSq() > 1e-8) g.q.premultiply(_q.setFromAxisAngle(eje.normalize(), a - b));
  }
  const t = giroMano(h, S, _E, g, _u);
  const t1 = pliega(t, VUELTA);
  if (t1 !== t) g.q.premultiply(_q.setFromAxisAngle(_u, t1 - t));
}
