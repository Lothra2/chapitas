// El director de camara. Cada toma es una posicion, un punto de mira, un
// lente y un foco. Entre tomas se mezcla con una curva suave, y encima va un
// temblor de mano minimo que evita que la imagen se sienta sintetica.

import * as THREE from 'three/webgpu';
import type { Gfx } from './renderer';
import { cutCamera } from './motion';

export interface Shot {
  pos: THREE.Vector3;
  look: THREE.Vector3;
  /** Campo vertical en grados, pensado para 16:9. */
  fov: number;
  /** Distancia de foco y rango nitido, metros. */
  focus?: number;
  range?: number;
  bokeh?: number;
  /** Que parte del desenfoque le toca al fondo. 1 si no se dice. */
  lejos?: number;
  /** Cuanto se abre o se cierra el lente a la luz, en pasos. */
  luz?: number;
}

const REF_ASPECT = 16 / 9;

export function shot(px: number, py: number, pz: number, lx: number, ly: number, lz: number, fov: number, focus?: number, range?: number, bokeh?: number, lejos?: number, luz?: number): Shot {
  return { pos: new THREE.Vector3(px, py, pz), look: new THREE.Vector3(lx, ly, lz), fov, focus, range, bokeh, lejos, luz };
}

export const SHOTS = {
  /** Detras y por encima del pitcher: se le ve el cuerpo entero en el impulso y la
   *  gavera queda siempre libre, por encima de su cabeza. */
  pitcher: shot(0.7, 2.6, -16.6, 0.02, 0.16, 1.0, 28, 10, 60, 0.22, 0.08),
  /** Al soltarla: el lente se cierra sobre la gavera mientras el pitcher cae. */
  pitcherSuelta: shot(0.55, 2.7, -14.6, 0.0, 0.42, 1.2, 16.5, 14, 60, 0.25),
  /** Apuntando: lente largo hacia la gavera, el pitcher de espaldas a un lado y fuera
   *  de foco, y el bateador entero en el medio, que hay que verle la cara. */
  apuntar: shot(0.62, 1.8, -12.3, -0.16, 0.5, 1.25, 15.6, 13.6, 9, 1.5, 0.16),
  /** El valle completo al empezar a fildear: el barrio, la ciudad y el cerro. */
  valle: shot(-0.9, 6.9, -25.5, 0.25, 2.7, 12, 33, 22, 90, 0.3, 0.05),
  /** Detras del bateador y de la gavera: lente largo que agranda la zona. */
  bateador: shot(0.1, 1.55, 4.35, -0.12, 0.94, -10, 23.5, 13.5, 58, 0.24, 0.75),
  /** Lo mismo, cerrado, cuando el pitcher arranca. */
  bateadorFoco: shot(0.08, 1.5, 4.15, -0.12, 0.92, -10, 21.5, 13.5, 50, 0.3, 0.9),
  /** Paso la chapa: el foco se viene al bateador, que es el que tiene algo que decir. */
  bateadorCara: shot(0.3, 1.52, 3.95, -0.34, 1.02, -10, 22, 4.3, 5.4, 0.42, 0.55),
  /** Repeticion: de frente al bateador, a la altura del palo... */
  repeA: shot(2.3, 0.92, -1.95, -0.3, 0.96, -0.05, 29, 3.6, 3.4, 1.0),
  repeA2: shot(2.2, 1.12, -0.85, -0.26, 0.96, -0.1, 28, 3.1, 3.4, 1.0),
  /** ...y desde la calle, bajita, con la chapa pasando por encima. */
  repeB: shot(1.95, 0.55, -16.8, -0.25, 1.75, 0, 20, 17, 60, 0.4),
  /** La boto: de frente al que bateo, entero, con el palo y la calle atras. */
  laBoto: shot(1.35, 0.95, -4.4, -0.72, 1.1, 0.5, 20.5, 5.25, 3.8, 0.9, 0.8, -0.3),
  /** Reventaron el pozo: bajita y de cerca, para que el chorro se vea contra el cielo... */
  pozo: shot(-3.2, 1.2, -29.2, -0.55, 3.9, -40.3, 50, 12, 70, 0.3, 0.15),
  pozo2: shot(-2.7, 1.05, -30.4, -0.6, 4.7, -40.3, 52, 11, 70, 0.3, 0.15),
  /** ...y en la repeticion, desde atras del balancin, con la chapa viniendo de frente. */
  repePozo: shot(-2.9, 2.75, -44.2, -0.75, 3.55, -39.6, 34, 4.4, 5, 1.0),
  /** Menu: la calle entera desde arriba del plato. */
  menu: shot(1.9, 2.3, 6.2, -0.4, 1.3, -14, 34, 16, 60, 0.6),
  /** El cierre: bajita, frente a los que ganaron, dando la vuelta despacio. */
  fiesta: shot(1.5, 0.82, 0.25, 0.0, 1.14, -4.7, 31, 4.9, 3.4, 1.3, 0.8, -0.4),
  fiesta2: shot(-1.35, 1.2, -0.1, 0.05, 1.1, -4.7, 30, 4.7, 3.4, 1.3, 0.8, -0.4),
  /** Con la pizarra puesta abajo: la gente sube en el cuadro. */
  fiestaPizarra: shot(-0.7, 1.3, 0.75, 0.05, 0.42, -4.7, 37, 5.4, 4, 1.1, 0.8, -0.4),
  /** Perder: los tuyos al frente, y los otros gozando atras, fuera de foco. */
  pena: shot(1.0, 1.4, 0.35, -0.12, 1.3, -3.1, 27, 3.6, 2.2, 1.6, 1, -0.45),
  pena2: shot(0.15, 1.52, -0.1, -0.16, 1.3, -3.1, 26, 3.1, 2.2, 1.6, 1, -0.45),
  penaPizarra: shot(0.3, 1.6, 0.55, -0.05, 0.72, -3.1, 35, 3.7, 2.4, 1.4, 1, -0.45),
  /** Vista general alta para cambios de inning. */
  general: shot(2.6, 4.6, 7.5, 0, 0.8, -12, 36, 18, 80, 0.4),
};

function ease(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class CameraDirector {
  private from: Shot;
  private to: Shot;
  private cur: Shot;
  private t = 1;
  private dur = 1;
  /** Seguimiento: la camara mira a este punto con retraso. */
  private follow: THREE.Vector3 | null = null;
  private followPos: THREE.Vector3 | null = null;
  private followLook = new THREE.Vector3();
  private followFov = 30;
  /** El destino se sigue moviendo despues de llegar. */
  private viva = false;
  /** Media vuelta: se reparte por angulo, que si no la mirada pasa por encima de la camara. */
  private vuelta = false;
  private time = 0;
  private kick = 0;
  private kickDir = new THREE.Vector3();
  private push = 0;
  private pushGoal = 0;
  shake = 1;
  /** Autofoco: el lente enfoca este punto, este donde este. */
  enfoca: THREE.Vector3 | null = null;

  constructor(private gfx: Gfx) {
    this.from = cloneShot(SHOTS.menu);
    this.to = cloneShot(SHOTS.menu);
    this.cur = cloneShot(SHOTS.menu);
  }

  /** Va a una toma. dur = 0 es corte. Con `viva` se queda pegada a ella aunque despues cambie. */
  go(s: Shot, dur = 0.9, viva = false): void {
    this.follow = null;
    this.followPos = null;
    this.enfoca = null;
    this.from = cloneShot(this.cur);
    this.to = viva ? s : cloneShot(s);
    this.viva = viva;
    this.dur = Math.max(0.0001, dur);
    this.t = dur <= 0 ? 1 : 0;
    this.vuelta = Math.abs(gira(rumbo(this.from), rumbo(this.to))) > 1.1;
    if (dur <= 0) {
      this.cur = cloneShot(s);
      cutCamera();
    }
  }

  /** Sigue un punto que se mueve (la chapa bateada). */
  track(target: THREE.Vector3, pos: THREE.Vector3 | null, fov: number): void {
    if (!this.follow) this.followLook.copy(this.cur.look);
    this.follow = target;
    this.followPos = pos;
    this.followFov = fov;
  }

  stopTrack(): void {
    this.follow = null;
    this.followPos = null;
  }

  /** Sacudon por un golpe: empuja la camara y se recupera. */
  impact(strength: number, dir?: THREE.Vector3): void {
    this.kick = Math.min(1.4, this.kick + strength);
    if (dir) this.kickDir.copy(dir).normalize();
    else this.kickDir.set(Math.random() - 0.5, Math.random() - 0.5, 0).normalize();
  }

  /** Empuje lento hacia adelante, 0..1: tension. */
  setPush(v: number): void {
    this.pushGoal = v;
  }

  get current(): Shot {
    return this.cur;
  }

  get moving(): boolean {
    return this.t < 1;
  }

  update(dt: number): void {
    this.time += dt;
    const cam = this.gfx.camera;
    if (this.follow) {
      const k = Math.min(1, dt * 6.5);
      this.followLook.lerp(this.follow, k);
      this.cur.look.copy(this.followLook);
      if (this.followPos) this.cur.pos.lerp(this.followPos, Math.min(1, dt * 2.2));
      this.cur.fov += (this.followFov - this.cur.fov) * Math.min(1, dt * 2.5);
      // Mas alla de esto el foco ya no se corre: la calle tiene que seguir leyendose.
      const d = Math.min(20, this.cur.pos.distanceTo(this.followLook));
      this.cur.focus = (this.cur.focus ?? d) + (d - (this.cur.focus ?? d)) * Math.min(1, dt * 4);
      this.cur.range = 60;
      this.cur.bokeh = 0.5;
      this.cur.lejos = 0.7;
      this.cur.luz = 0;
    } else if (this.t < 1 || this.viva) {
      this.t = Math.min(1, this.t + dt / this.dur);
      const e = ease(this.t);
      this.cur.pos.lerpVectors(this.from.pos, this.to.pos, e);
      if (this.vuelta) {
        const a = rumbo(this.from);
        const ang = a + gira(a, rumbo(this.to)) * e;
        const sube = cabeceo(this.from) + (cabeceo(this.to) - cabeceo(this.from)) * e;
        const l = lejos(this.from) + (lejos(this.to) - lejos(this.from)) * e;
        this.cur.look.set(Math.sin(ang) * Math.cos(sube), Math.sin(sube), Math.cos(ang) * Math.cos(sube)).multiplyScalar(l).add(this.cur.pos);
      } else this.cur.look.lerpVectors(this.from.look, this.to.look, e);
      this.cur.fov = this.from.fov + (this.to.fov - this.from.fov) * e;
      this.cur.focus = mixOpt(this.from.focus, this.to.focus, e, 12);
      this.cur.range = mixOpt(this.from.range, this.to.range, e, 30);
      this.cur.bokeh = mixOpt(this.from.bokeh, this.to.bokeh, e, 0.8);
      this.cur.lejos = mixOpt(this.from.lejos, this.to.lejos, e, 1);
      this.cur.luz = mixOpt(this.from.luz, this.to.luz, e, 0);
    }
    this.push += (this.pushGoal - this.push) * Math.min(1, dt * 1.6);

    // Pulso de mano: dos ondas lentas fuera de fase, mas el sacudon.
    const a = 0.0045 * this.shake;
    const hx = (Math.sin(this.time * 0.83) + Math.sin(this.time * 1.97 + 1.3) * 0.5) * a;
    const hy = (Math.sin(this.time * 1.13 + 0.6) + Math.sin(this.time * 2.31 + 2.1) * 0.5) * a;
    this.kick *= Math.exp(-dt * 9);
    const kx = this.kickDir.x * this.kick * 0.06 * Math.cos(this.time * 55);
    const ky = this.kickDir.y * this.kick * 0.06 * Math.cos(this.time * 47);

    cam.position.copy(this.cur.pos);
    const fwd = new THREE.Vector3().subVectors(this.cur.look, this.cur.pos);
    const dist = fwd.length();
    fwd.normalize();
    cam.position.addScaledVector(fwd, this.push * 0.35);
    cam.lookAt(this.cur.look.x + (hx + kx) * dist, this.cur.look.y + (hy + ky) * dist, this.cur.look.z);

    // El lente se define para 16:9. En pantallas mas cuadradas se abre para no
    // perder los lados; en las mas anchas se conserva el alto.
    const aspect = cam.aspect;
    let fov = this.cur.fov * (1 - this.push * 0.05);
    if (aspect < REF_ASPECT) {
      const h = Math.atan(Math.tan((fov * Math.PI) / 360) * REF_ASPECT);
      fov = (Math.atan(Math.tan(h) / aspect) * 360) / Math.PI;
    }
    if (Math.abs(cam.fov - fov) > 0.001) {
      cam.fov = fov;
      cam.updateProjectionMatrix();
    }
    const post = this.gfx.post;
    if (this.enfoca && !this.follow) this.cur.focus = cam.position.distanceTo(this.enfoca);
    post.focus.value = this.cur.focus ?? 12;
    post.focusRange.value = this.cur.range ?? 30;
    const bokeh = this.cur.bokeh ?? 0.8;
    post.bokeh.value = bokeh;
    // En las tomas de juego el fondo se lee como pida el lugar; los retratos siguen con el suyo.
    const juego = Math.max(0, Math.min(1, (1.2 - bokeh) / 0.4));
    post.farBlur.value = (this.cur.lejos ?? 1) * (1 + (this.gfx.fondo - 1) * juego);
    this.gfx.luz = this.cur.luz ?? 0;
  }
}

const lejos = (s: Shot): number => Math.max(0.01, s.pos.distanceTo(s.look));
const rumbo = (s: Shot): number => Math.atan2(s.look.x - s.pos.x, s.look.z - s.pos.z);
const cabeceo = (s: Shot): number => Math.asin(Math.max(-1, Math.min(1, (s.look.y - s.pos.y) / lejos(s))));
/** De un rumbo a otro por el lado corto. */
const gira = (a: number, b: number): number => Math.atan2(Math.sin(b - a), Math.cos(b - a));

function mixOpt(a: number | undefined, b: number | undefined, t: number, def: number): number {
  const x = a ?? def;
  const y = b ?? def;
  return x + (y - x) * t;
}

export function cloneShot(s: Shot): Shot {
  return { pos: s.pos.clone(), look: s.look.clone(), fov: s.fov, focus: s.focus, range: s.range, bokeh: s.bokeh, lejos: s.lejos, luz: s.luz };
}

/** Primer plano de alguien: la camara se planta al frente, un poco de lado. */
/** El golazo repetido: detras de la malla y justo por donde entra, la chapa viene a la cara. */
export function golRepetido(p: { x: number; y: number; z: number }): Shot {
  return shot(p.x * 0.72, Math.max(0.42, p.y * 0.7), p.z - 2.25, p.x * 0.9, Math.max(0.55, p.y), p.z + 1.2, 42, 1.5, 2.4, 0.8, 0.55);
}

export function closeUp(head: THREE.Vector3, facing: number, side = 0.5, dist = 2.1, fov = 17): Shot {
  const f = new THREE.Vector3(Math.sin(facing), 0, Math.cos(facing));
  const r = new THREE.Vector3(Math.cos(facing), 0, -Math.sin(facing));
  const pos = head.clone().addScaledVector(f, dist).addScaledVector(r, side * dist * 0.45);
  pos.y = head.y - 0.06;
  const look = head.clone();
  look.y -= 0.04;
  return { pos, look, fov, focus: dist, range: 2.4, bokeh: 1.8 };
}
