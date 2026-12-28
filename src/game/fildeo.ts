// Como se ve el que fildea.
//
// La simulacion dice donde esta, para donde va y si la agarro. Aqui se le pone el
// peso: arranca y frena con aceleracion de persona, mira la chapa mientras corre,
// sale a buscarla con la mano un ratico antes de que llegue, sigue de largo despues
// de agarrarla, la ensena y se devuelve trotando a su puesto.

import type { Actor } from '../gfx/actor';
import type { StageGeom } from '../sim/field';
import type { Fielder, PlaySim } from '../sim/play';

/** Algo que no se atraviesa: el carro, un poste. Ya trae el ancho de la persona. */
export interface Estorbo {
  x0: number;
  x1: number;
  z0: number;
  z1: number;
}

export function estorbos(g: StageGeom): Estorbo[] {
  const m = 0.3;
  return g.boxes
    .filter((b) => (b.tag === 'car' || /^poste/.test(b.name ?? '')) && Math.abs(b.c.x) < g.terreno.tope + 0.4)
    .map((b) => ({ x0: b.c.x - b.h.x - m, x1: b.c.x + b.h.x + m, z0: b.c.z - b.h.z - m, z1: b.c.z + b.h.z + m }));
}

const vira = (de: number, a: number, k: number): number => de + Math.atan2(Math.sin(a - de), Math.cos(a - de)) * k;

export class Fildeador {
  private x = 0;
  private z = 0;
  private vx = 0;
  private vz = 0;
  private rumbo = 0;
  private antes = '';
  private t = 0;
  /** Ya reacciono con el cuerpo a lo que paso; que no lo vuelva a poner en guardia. */
  private suelto = 0;
  /** Lo que la mano acompana a la chapa al agarrarla. */
  private cede = { x: 0, y: 0, z: 0 };
  private casa = { x: 0, z: 0 };

  constructor(
    readonly a: Actor,
    casa: { x: number; z: number },
    private obst: Estorbo[],
    /** Hasta donde puede irse de lado sin meterse en una pared. */
    private orilla: number,
  ) {
    this.casa = { x: casa.x, z: casa.z };
    this.lee();
  }

  /** Empieza desde donde este parado el personaje. */
  lee(): void {
    this.x = this.a.root.position.x;
    this.z = this.a.root.position.z;
    this.rumbo = this.a.root.rotation.y;
    this.vx = this.vz = 0;
    this.antes = '';
    this.suelto = 0;
  }

  get corriendo(): boolean {
    return Math.hypot(this.vx, this.vz) > 0.5;
  }

  /** Lo que falta para estar en su puesto. */
  get lejos(): number {
    return Math.hypot(this.casa.x - this.x, this.casa.z - this.z);
  }

  /** Esta haciendo otra cosa (celebra, se lamenta): dejalo quieto un rato. */
  ocupa(s: number): void {
    this.suelto = Math.max(this.suelto, s);
  }

  /**
   * Un cuadro. `f` es su ficha en la simulacion, o null entre jugadas. `agarra` se llama
   * cuando se queda con la chapa, con la mano que la tiene.
   */
  paso(f: Fielder | null, sim: PlaySim | null, dt: number, agarra: (a: Actor, lado: 'L' | 'R') => void): void {
    if (dt <= 0) return;
    this.t += dt;
    this.suelto = Math.max(0, this.suelto - dt);
    const g = this.a.gente;
    const estado = f && sim && (sim.phase === 'en_juego' || (sim.phase === 'listo' && f.state !== 'listo')) ? f.state : 'puesto';
    if (estado !== this.antes) {
      this.t = 0;
      if (estado === 'la_tiene') this.agarro(f!, sim!, agarra);
      else if (estado === 'falla') g.suelta(7);
      else if (this.antes === 'la_tiene') g.suelta(3);
      this.antes = estado;
    }

    // Hacia donde quiere ir y que tan rapido frena.
    let qx = 0;
    let qz = 0;
    let freno = 16;
    if (estado === 'puesto') {
      const dx = this.casa.x - this.x;
      const dz = this.casa.z - this.z;
      const d = Math.hypot(dx, dz);
      const v = this.suelto > 0 || d < 0.12 ? 0 : Math.min(4.1, d / 0.38);
      if (d > 0.01) {
        qx = (dx / d) * v;
        qz = (dz / d) * v;
      }
      freno = 7;
    } else if (estado === 'la_tiene') freno = this.t < 0.14 ? 5 : 9.5;
    else if (estado === 'falla') freno = 10;
    else {
      // Va con la simulacion y corrige lo que traiga de diferencia.
      qx = f!.vel.x + (f!.p.x - this.x) * 5;
      qz = f!.vel.z + (f!.p.z - this.z) * 5;
      if (estado === 'reacciona') freno = 9;
      // En camara lenta se ve todo: ahi no puede quedarse atras de lo que manda el dedo.
      if (estado === 'ataja') {
        qx = f!.vel.x + (f!.p.x - this.x) * 9;
        qz = f!.vel.z + (f!.p.z - this.z) * 9;
        freno = 22;
      }
    }
    const ax = qx - this.vx;
    const az = qz - this.vz;
    const l = Math.hypot(ax, az);
    const k = l > freno * dt ? (freno * dt) / l : 1;
    this.vx += ax * k;
    this.vz += az * k;
    this.x += this.vx * dt;
    this.z += this.vz * dt;
    if (Math.abs(this.x) > this.orilla) {
      this.x = Math.sign(this.x) * this.orilla;
      this.vx = 0;
    }
    for (const o of this.obst) {
      const l = this.x - o.x0;
      const r = o.x1 - this.x;
      const n = this.z - o.z0;
      const s = o.z1 - this.z;
      const m = Math.min(l, r, n, s);
      if (m <= 0) continue;
      // Lo rodea: se sale por el lado mas cercano y sigue resbalando por ahi.
      if (m === l) this.x = o.x0;
      else if (m === r) this.x = o.x1;
      else if (m === n) this.z = o.z0;
      else this.z = o.z1;
      if (m === l || m === r) this.vx = 0;
      else this.vz = 0;
    }

    // Para donde mira el cuerpo: corriendo, hacia donde va; parado, hacia la jugada.
    const v = Math.hypot(this.vx, this.vz);
    const c = sim && sim.chapa.mode !== 'held' ? sim.chapa.p : null;
    if (estado === 'ataja') this.rumbo = vira(this.rumbo, 0, 1 - Math.exp(-dt * 13));
    else if (v > 0.9) this.rumbo = vira(this.rumbo, Math.atan2(this.vx, this.vz), 1 - Math.exp(-dt * (estado === 'puesto' ? 6 : 11)));
    else if (this.suelto <= 0) {
      const m = estado === 'reacciona' ? f!.target : estado !== 'puesto' && c ? c : { x: 0, z: 0 };
      const a = Math.atan2(m.x - this.x, m.z - this.z);
      if (Math.hypot(m.x - this.x, m.z - this.z) > 0.6) this.rumbo = vira(this.rumbo, a, 1 - Math.exp(-dt * (estado === 'reacciona' ? 6 : 4.5)));
    }
    const y = this.a.root.position.y;
    this.a.place(this.x, y * Math.exp(-dt * 8), this.z, this.rumbo);

    this.cuerpo(estado, v, sim);
    if (estado === 'la_tiene') this.acompana(dt);
    else if (f && sim && estado !== 'puesto') this.sale(f, sim);
  }

  /** Correr, quedarse listo o descansar. */
  private cuerpo(estado: string, v: number, sim: PlaySim | null): void {
    const g = this.a.gente;
    if (v > (estado === 'ataja' ? 1.9 : g.corriendo ? 0.45 : 0.85)) {
      if (!g.corriendo) {
        this.a.tomar();
        g.corre(estado === 'puesto' ? 0.4 : 0.22);
      }
      return;
    }
    if (!g.corriendo && (this.suelto > 0 || estado === 'la_tiene')) return;
    // Agachado y pendiente cuando el pitcher arranca; entre lanzamientos, de pie.
    const alerta = estado !== 'puesto' ? estado !== 'la_tiene' : !!sim && sim.phase !== 'listo' && sim.time > sim.tRelease - 1.3;
    const quiere = alerta ? 'fielder_ready' : 'idle_stand';
    if (!g.corriendo && g.haciendo(quiere)) return;
    this.a.tomar();
    g.pide(quiere, { cruce: alerta ? 0.42 : 0.7 });
  }

  /** La mano sale antes de que llegue la chapa. */
  private sale(f: Fielder, sim: PlaySim): void {
    const g = this.a.gente;
    const k0 = sim.chance;
    const e = sim.encuentro(f.id, 0.5);
    // Si la mano la va a llevar quien juega, hasta que le toque el solo corre: estirarse
    // antes seria escoger por el con cual mano.
    if (!e || (k0 && k0.fielder === f.id && k0.lejos < 0 && f.state !== 'ataja')) {
      if (g.alcance.meta) g.suelta(6);
      return;
    }
    if (f.state === 'ataja' && k0) {
      // La mano va exactamente donde la puso el dedo.
      g.busca(e.p, e.v, e.t, k0.x > k0.base ? 'L' : 'R');
      return;
    }
    // Primero corre y despues estira: la mano va a donde quedara la chapa respecto al
    // cuerpo cuando se encuentren, y solo al final apunta al sitio exacto.
    const u = Math.min(1, e.t / 0.3);
    const k = u * u * (3 - 2 * u);
    g.busca({ x: e.p.x + (this.x - e.x) * k, y: e.p.y, z: e.p.z + (this.z - e.z) * k }, e.v, e.t);
  }

  private agarro(f: Fielder, sim: PlaySim, agarra: (a: Actor, lado: 'L' | 'R') => void): void {
    const g = this.a.gente;
    const c = sim.chapa;
    this.a.tomar();
    // Si la simulacion lo resolvio de sorpresa, la mano llega un poco despues.
    if (!g.alcance.meta) g.busca(c.p, { x: 0, y: -1, z: 0 }, 0.12);
    const v = g.alcance.viene;
    const k = c.p.y > 0.5 ? 0.16 : 0.05;
    this.cede = { x: v.x * k, y: v.y * k, z: v.z * k };
    void f;
    agarra(this.a, g.alcance.lado);
  }

  /** La mano cede con el golpe de la chapa y viaja con el cuerpo que sigue de largo. */
  private acompana(dt: number): void {
    const g = this.a.gente;
    if (!g.alcance.meta) return;
    const A = g.alcance;
    A.p.x += this.vx * dt;
    A.p.z += this.vz * dt;
    const k = 1 - Math.exp(-dt * 14);
    for (const e of ['x', 'y', 'z'] as const) {
      A.p[e] += this.cede[e] * k;
      this.cede[e] *= 1 - k;
    }
    if (this.t > (A.p.y > 1.5 ? 0.42 : 0.2)) g.suelta(A.p.y > 1 ? 3.2 : 2.3);
  }
}
