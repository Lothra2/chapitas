// Agarrarla viva: la chapa viene, alguien llega y el tiempo se frena para que quien
// juega le ponga la mano. Aqui vive lo que se ve y como el dedo se vuelve metros; si
// la agarra o no lo decide la simulacion.

import * as THREE from 'three/webgpu';
import { APOYA, type Chance, type PlaySim } from '../sim/play';
import { DT, altoPiso, firstBoxHit } from '../sim/field';
import type { Shot } from '../gfx/camera';
import type { Viewport } from '../core/viewport';
import type { Actor } from '../gfx/actor';
import type { World } from './world';

const D2R = Math.PI / 180;
const mezcla = (a: number, b: number, k: number): number => a + (b - a) * k;

export class Atajada {
  /** La que se esta jugando. */
  private k: Chance | null = null;
  private toma: Shot | null = null;
  private deFrente = false;
  /** Pixeles por metro en el plano de la mano, con su signo. */
  private px = { x: -160, y: -160 };
  /** Segundos de reloj desde que se freno. */
  llevo = 0;
  /** Ya movio la mano. */
  movio = false;
  /** La tiene en el aro: si no la mueve, es suya. */
  puesta = false;
  private quiere = { x: 0, y: 0 };
  private tmp = new THREE.Vector3();
  private aro = { x: 0, y: 0 };

  constructor(
    private w: World,
    private vp: Viewport,
  ) {}

  get viva(): Chance | null {
    return this.k;
  }

  /** Al golpe: la camara sale corriendo a ponerse detras del que la va a buscar. */
  empieza(sim: PlaySim, deFrente: boolean): void {
    const k = sim.chance!;
    this.k = k;
    this.llevo = 0;
    this.movio = false;
    this.puesta = false;
    this.deFrente = deFrente;
    this.quiere.x = sim.mano.x;
    this.quiere.y = sim.mano.y;
    this.toma = deFrente ? this.frente(sim) : this.espalda(sim);
    this.encuadra(sim);
    const falta = (k.desde - sim.tick) * DT;
    // Con algo solido en el camino se corta: el lente no atraviesa carros ni pipotes.
    const viaje = this.choca(this.w.cam.current.pos, this.toma.pos) ? 0 : Math.max(0.34, Math.min(0.95, falta + 0.12));
    this.w.cam.go(this.toma, viaje, true);
  }

  /** Hay algo solido en el camino de la camara. */
  private choca(a: THREE.Vector3, b: THREE.Vector3): boolean {
    const s = this.w.stage.geom;
    for (let i = 3; i < 40; i++) {
      const t = i / 40;
      if (firstBoxHit(s, { x: mezcla(a.x, b.x, t), y: mezcla(a.y, b.y, t), z: mezcla(a.z, b.z, t) }, 0.15)) return true;
    }
    return false;
  }

  /** La camara no se mete en las paredes. */
  private adentro(x: number, aire: number): number {
    const t = this.w.stage.geom.terreno.tope - aire;
    return Math.max(-t, Math.min(t, x));
  }

  /** Hay algo entre la camara y lo que hay que ver. */
  private tapado(c: THREE.Vector3, x: number, y: number, z: number): boolean {
    const s = this.w.stage.geom;
    for (let i = 0; i <= 10; i++) {
      const t = i / 10;
      const p = { x: mezcla(c.x, x, t), y: mezcla(c.y, y, t), z: mezcla(c.z, z, t) };
      if (firstBoxHit(s, p, i < 3 ? 0.28 : 0.06)) return true;
    }
    return false;
  }

  /**
   * Por donde van a andar los demas mientras se la juega. Apenas reaccionan salen a apoyar,
   * asi que mirar solo donde estaban en el golpe deja a uno corriendo contra el lente.
   */
  private andan(sim: PlaySim): { x: number; z: number }[] {
    const k = this.k!;
    const desde = (k.desde - sim.tick) * DT;
    const hasta = (k.tick - sim.tick) * DT + 0.3;
    const out: { x: number; z: number }[] = [];
    for (const f of sim.fielders) {
      if (f.id === k.fielder) continue;
      // El que lanzo se queda donde termino su envio.
      const p = f.isPitcher ? (this.w.pitcher?.root.position ?? f.p) : f.p;
      const dx = f.isPitcher ? 0 : f.target.x - f.p.x;
      const dz = f.isPitcher ? 0 : f.target.z - f.p.z;
      const d = Math.hypot(dx, dz);
      for (let i = 0; i <= 10; i++) {
        const t = mezcla(desde, hasta, i / 10);
        const u = d > 0.01 ? Math.min(1, (Math.max(0, t - f.react - 0.1) * f.speed * APOYA) / d) : 0;
        out.push({ x: p.x + dx * u, z: p.z + dz * u });
        if (d <= 0.01) break;
      }
    }
    return out;
  }

  /** Cuanto le estorban a una camara puesta en `c`: encima de ella, o entre ella y lo que hay que ver. */
  private estorban(gente: { x: number; z: number }[], c: THREE.Vector3, ver: readonly (readonly number[])[]): number {
    let mal = gente.some((q) => Math.hypot(q.x - c.x, q.z - c.z) < 0.78) ? 3 : 0;
    // Ni asomando medio cuerpo por la orilla del cuadro.
    const rumbo = Math.atan2(ver[0][0] - c.x, ver[0][2] - c.z);
    const asoma = gente.some((q) => {
      const a = Math.atan2(q.x - c.x, q.z - c.z) - rumbo;
      return Math.hypot(q.x - c.x, q.z - c.z) < 1.6 && Math.abs(Math.atan2(Math.sin(a), Math.cos(a))) < 0.95;
    });
    if (asoma) mal += 1.2;
    for (const [x, y, z, peso] of ver) {
      const vx = x - c.x;
      const vz = z - c.z;
      const l = vx * vx + vz * vz;
      const cruza = gente.some((q) => {
        const u = ((q.x - c.x) * vx + (q.z - c.z) * vz) / l;
        return u > 0.03 && u < 0.88 && mezcla(c.y, y, u) < 1.85 && Math.hypot(c.x + vx * u - q.x, c.z + vz * u - q.z) < 0.36;
      });
      if (cruza) mal += peso;
    }
    return mal;
  }

  /**
   * Detras y por encima del hombro, del lado por donde viene la chapa. Con el carro o un
   * poste de por medio se corre: gana la primera que deja ver la mano, los pies y el camino.
   */
  private espalda(sim: PlaySim): Shot {
    const k = this.k!;
    const suelo = this.w.stage.geom.terreno;
    const lado = Math.sign(k.x - k.base) || 1;
    const alto = k.y > 0.5 ? 1.5 : 1.42;
    // De lado se mira siempre desde el medio de la calle.
    const calle = k.x > 0 ? -1 : 1;
    const c = new THREE.Vector3();
    const mejor = new THREE.Vector3();
    let menos = Infinity;
    const prueba: [number, number, number][] = [
      // Un paso mas alla de la mano, para que su propio cuerpo no la tape cuando llegue.
      [lado * 0.55, 0, 3.35],
      [lado * 0.55, 0.55, 3.3],
      [lado * 0.3, 0, 3.0],
      [lado * 0.2, 0.7, 3.2],
      [lado * -1.5, 0.1, 3.3],
      [lado * 0.3, 0.1, 2.4],
      [calle * 1.9, 0.1, 2.7],
      [calle * 2.4, 0.1, 2.0],
      [calle * 2.7, 0.1, 1.4],
      [calle * 2.9, 0.1, 0.8],
      // Pegada al carro: de lado y un pelo por delante.
      [calle * 2.9, 0.1, 0.1],
      [calle * 2.8, 0.25, -0.5],
      [0, 1.3, 2.8],
    ];
    const gente = this.andan(sim);
    const ver = [
      // Sobre la acera el piso esta mas alto.
      [k.x, Math.max(altoPiso(k.x, suelo) > 0.03 ? 0.3 : 0.12, k.y), k.z, 3],
      [k.base, 1.1, k.z - 0.4, 2],
      [k.base, 0.3, k.z - 0.4, 1],
      [k.x - k.v.x * 0.25, 0.7, k.z - k.v.z * 0.25, 1],
    ];
    for (const [dx, dy, dz] of prueba) {
      c.set(this.adentro(k.x + dx, 0.2), alto + dy, k.z - dz);
      let mal = this.estorban(gente, c, ver);
      for (const [x, y, z, peso] of ver) if (this.tapado(c, x, y, z)) mal += peso;
      if (mal < menos) {
        menos = mal;
        mejor.copy(c);
      }
      if (mal === 0) break;
    }
    return { pos: mejor, look: new THREE.Vector3(k.x, 1, k.z + 6), fov: 40, focus: 3.4, range: 6, bokeh: 0.42, lejos: 0.3, luz: 0 };
  }

  /** Para el que batea: de cara al que se la quiere quitar. */
  private frente(sim: PlaySim): Shot {
    const k = this.k!;
    const c = new THREE.Vector3();
    const mejor = new THREE.Vector3();
    const lado = Math.sign(k.base - k.x) || 1;
    const gente = this.andan(sim);
    const ver = [
      [k.base, 1.1, k.z - 0.4, 3],
      [k.x, Math.max(0.3, k.y), k.z, 2],
      [k.base, 0.4, k.z - 0.4, 1],
    ];
    let menos = Infinity;
    for (const [dx, dy, dz] of [
      [1.15, 1.05, 3.7],
      [-1.15, 1.05, 3.7],
      [0.5, 1.7, 3.6],
      [1.7, 1.15, 3.1],
      [-1.7, 1.15, 3.1],
      [0.9, 1.1, 2.8],
      [-0.9, 1.1, 2.8],
      [0.2, 2.4, 4.2],
    ]) {
      c.set(this.adentro(k.x + lado * dx, 0.3), dy, k.z + dz);
      let mal = this.estorban(gente, c, ver);
      for (const [x, y, z, peso] of ver) if (this.tapado(c, x, y, z)) mal += peso;
      if (mal < menos) {
        menos = mal;
        mejor.copy(c);
      }
      if (mal === 0) break;
    }
    const look = new THREE.Vector3(mezcla(k.base, k.x, 0.4), 1.1, k.z - 0.3);
    // Mas de cerca hace falta mas lente para que quepa entero.
    const d = mejor.distanceTo(look);
    return { pos: mejor, look, fov: Math.max(36, Math.min(50, (2 * Math.atan(1.24 / d)) / D2R)), focus: d, range: 5, bokeh: 0.6, lejos: 0.8, luz: 0 };
  }

  /**
   * Inclina y abre el lente para que quepan la mano y todo lo que le falta bajar a la chapa.
   * Se hace una sola vez: si el lente la siguiera, el aro se correria en la pantalla justo
   * al final, con el dedo ya puesto.
   */
  private encuadra(sim: PlaySim): void {
    const t = this.toma!;
    const o = this.k!;
    if (this.deFrente) return;
    const c = t.pos;
    const ex = mezcla(o.base, o.x, 0.55) - c.x;
    const ez = o.z - c.z;
    const d = Math.hypot(ex, ez);
    const ang = (y: number, z: number): number => Math.atan2(y - c.y, z);
    // Por el piso hace falta calle debajo del aro, que si no queda cortado.
    const abajo = ang(Math.min(0.42, o.y - 0.6), d);
    let arriba = ang(Math.max(1.5, Math.min(2.3, 1.26 + o.y * 0.8)), d);
    for (const p of sim.caminoMano()) if (p.z > o.z + 0.3) arriba = Math.max(arriba, ang(p.y + 0.25, Math.hypot(p.x - c.x, p.z - c.z)) + 0.05);
    arriba = Math.min(38 * D2R, arriba);
    const fov = Math.max(36 * D2R, Math.min(62 * D2R, arriba - abajo));
    const centro = Math.max(abajo + fov / 2, arriba - fov / 2);
    const L = 8;
    t.look.set(c.x + (ex / d) * L, c.y + Math.tan(centro) * L, c.z + (ez / d) * L);
    t.fov = fov / D2R;
  }

  /** Un cuadro. `real` es el reloj de la pared, no el de la calle. */
  cuadro(sim: PlaySim, real: number, miras: boolean): void {
    const k = this.k;
    if (!k) return;
    const A = this.w.reticles.ataja;
    if (!sim.atajando) return;
    this.llevo += real;
    if (!miras) return;
    const R = sim.cfg.mano!.radio;
    sim.pista(this.aro);
    // Verde es tuya: se prende con la mano bien adentro y se apaga solo si de verdad se sale.
    this.puesta = sim.lejosMano <= (this.puesta ? 1 : 0.94);
    A.pon(k.z, this.aro, sim.mano, R, sim.porLlegar, this.puesta, Math.min(1, this.llevo * 6));
  }

  private mide(): void {
    const cam = this.w.gfx.camera;
    const vp = this.vp;
    const k = this.k!;
    cam.updateMatrixWorld();
    const en = (x: number, y: number): [number, number] => {
      this.tmp.set(x, y, k.z).project(cam);
      return [this.tmp.x * 0.5 * vp.w, -this.tmp.y * 0.5 * vp.h];
    };
    const [x0] = en(k.x - 0.5, 1);
    const [x1] = en(k.x + 0.5, 1);
    const [, y0] = en(k.x, 0.6);
    const [, y1] = en(k.x, 1.6);
    if (Math.abs(x1 - x0) > 30) this.px.x = x1 - x0;
    if (Math.abs(y1 - y0) > 30) this.px.y = y1 - y0;
  }

  /** El dedo se movio tantos pixeles. */
  mueve(sim: PlaySim, dx: number, dy: number): void {
    if (!sim.atajando) return;
    this.mide();
    const q = this.quiere;
    q.x += (dx / this.px.x) * 1.3;
    q.y += (dy / this.px.y) * 1.3;
    this.pide(sim);
  }

  /** El raton esta en este punto de la pantalla. */
  apunta(sim: PlaySim, x: number, y: number): void {
    const k = this.k;
    if (!sim.atajando || !k) return;
    const cam = this.w.gfx.camera;
    const vp = this.vp;
    const d = this.tmp.set((x / vp.w) * 2 - 1, -((y / vp.h) * 2 - 1), 0.5).unproject(cam).sub(cam.position);
    if (Math.abs(d.z) < 1e-4) return;
    const t = (k.z - cam.position.z) / d.z;
    if (t <= 0) return;
    this.quiere.x = cam.position.x + d.x * t;
    this.quiere.y = cam.position.y + d.y * t;
    this.pide(sim);
  }

  private pide(sim: PlaySim): void {
    sim.tope(this.quiere);
    this.movio = true;
    sim.lleva(this.quiere.x, this.quiere.y);
  }

  /** Que le falto, dicho en la calle. */
  porQue(sim: PlaySim): string {
    const c = sim.chapa.p;
    const dx = sim.mano.x - c.x;
    const dy = sim.mano.y - c.y;
    if (!this.movio) return 'Ni la buscaste';
    if (Math.hypot(this.quiere.x - c.x, this.quiere.y - c.y) < sim.cfg.mano!.radio) return 'Llegaste tarde';
    if (Math.abs(dy) > Math.abs(dx)) return dy > 0 ? 'Te pasó por abajo' : 'Te pasó por arriba';
    return 'Te pasó por un lado';
  }

  /** Se le fue: la camara la ve irse desde el otro lado, sin nadie atravesado. */
  vaTras(sim: PlaySim): void {
    const k = this.k;
    if (!k) return;
    const c = new THREE.Vector3();
    const s = k.x > 0 ? -1 : 1;
    for (const [x, y, z] of [
      [1.9, 2.5, 3.9],
      [-1.9, 2.5, 3.9],
      [2.2, 2.9, 5.4],
      [-2.2, 2.9, 5.4],
      [0, 3.7, 4.6],
    ]) {
      c.set(x * s, y, k.z + z);
      const gente = sim.fielders.some((f) => {
        const t = Math.max(0, Math.min(0.75, (c.z - f.p.z) / z));
        return f.id !== k.fielder && Math.hypot(mezcla(c.x, k.x, t) - f.p.x, mezcla(c.z, k.z, t) - f.p.z) < 1.1;
      });
      if (!gente && !this.tapado(c, k.x, 0.6, k.z)) break;
    }
    const p = this.w.chapa.pos;
    this.w.cam.go({ pos: c, look: p.clone(), fov: 38, focus: c.distanceTo(p), range: 40, bokeh: 0.4, lejos: 0.6 }, 0);
    this.w.cam.track(p, c.clone(), 34);
  }

  /** De frente al que la agarro, de la cintura para arriba y con los brazos adentro. */
  retrato(a: Actor): Shot {
    const p = a.root.position;
    const c = new THREE.Vector3();
    for (const [dx, dz] of [
      [0.95, 2.9],
      [-0.95, 2.9],
      [0.6, 2.2],
      [-0.6, 2.2],
      [0, 3.2],
    ]) {
      c.set(this.adentro(p.x + dx, 0.3), 1.42, p.z + dz);
      // Ni pared ni pana atravesado.
      const cruzado = this.w.gente().some((o) => {
        if (o === a) return false;
        const q = o.root.position;
        const t = Math.max(0, Math.min(1, (q.z - p.z) / dz));
        return Math.hypot(mezcla(p.x, c.x, t) - q.x, mezcla(p.z, c.z, t) - q.z) < (t > 0.25 ? 0.62 : 0.3);
      });
      if (!cruzado && !this.tapado(c, p.x, 1.4, p.z)) break;
    }
    const look = new THREE.Vector3(p.x, 1.32, p.z);
    return { pos: c, look, fov: 30, focus: c.distanceTo(look), range: 2.6, bokeh: 1.3, lejos: 0.9, luz: this.w.luzPara(p) };
  }

  termina(): void {
    this.k = null;
    this.toma = null;
    this.w.reticles.ataja.quita();
  }
}
