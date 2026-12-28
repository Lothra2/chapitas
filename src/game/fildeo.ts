// Como se ve el que fildea.
//
// La simulacion dice donde esta, para donde va y si la agarro. Aqui se le pone el
// peso: arranca y frena con aceleracion de persona, mira la chapa mientras corre,
// sale a buscarla con la mano un ratico antes de que llegue, sigue de largo despues
// de agarrarla, la ensena y se devuelve trotando a su puesto.

import type { Actor } from '../gfx/actor';
import * as THREE from 'three/webgpu';
import { Paredes } from '../gfx/paredes';
import { Box, Estorbo, rodeo, saca } from '../sim/field';
import type { Encuentro, Fielder, PlaySim } from '../sim/play';

const giro = (de: number, a: number): number => Math.atan2(Math.sin(a - de), Math.cos(a - de));
const vira = (de: number, a: number, k: number): number => de + giro(de, a) * k;
const suave = (u: number): number => {
  const k = Math.max(0, Math.min(1, u));
  return k * k * (3 - 2 * k);
};

/** Con cuantos segundos de anticipacion sale el cuerpo a buscarla. */
const CERCA = 0.5;
/** La rapidez de `suave`. */
const DU = (u: number): number => (u <= 0 || u >= 1 ? 0 : 6 * u * (1 - u));

/** Hasta donde llega la mano de lado sin que el cuerpo se vea estirado de goma, segun el alto. */
const comodo = (y: number): number => (y < 1.5 ? 0.5 : y < 2 ? 0.5 - (y - 1.5) * 0.36 : Math.max(0.12, 0.32 - (y - 2) * 0.6));

/** Lo que hay del medio del cuerpo a una pared, por lo menos: los hombros y los codos. */
const HOLGURA = 0.47;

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
  /** Donde se van a encontrar, y lo que el cuerpo se arrima para que el brazo alcance. */
  private va: Encuentro | null = null;
  private arrima = { x: 0, z: 0 };
  private paredes = new Paredes();
  private aca = new THREE.Vector3();
  private quita = new THREE.Vector3();

  constructor(
    readonly a: Actor,
    casa: { x: number; z: number },
    private obst: readonly Estorbo[],
    /** Hasta donde puede irse de lado. */
    private orilla: number,
    /** Lo que hay en el lugar a la altura del cuerpo. */
    private muros: readonly Box[],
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
    this.preve(estado, f, sim);

    // Hacia donde quiere ir y que tan rapido frena.
    let qx = 0;
    let qz = 0;
    let freno = 16;
    if (estado === 'puesto') {
      const r = rodeo(this.obst, this.x, this.z, this.casa.x, this.casa.z, this.orilla);
      const dx = r.x - this.x;
      const dz = r.z - this.z;
      const d = Math.hypot(dx, dz);
      const v = this.suelto > 0 || r.d < 0.12 ? 0 : Math.min(4.1, r.d / 0.38);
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
      const e = this.va;
      if (e) {
        // Los ultimos pasos los da hacia la chapa: tiene que quedarle a la mano.
        const u = suave(1 - e.t / CERCA);
        const g = 5 + 6 * u;
        qx = f!.vel.x + (f!.p.x + this.arrima.x * u - this.x) * g + (this.arrima.x * DU(1 - e.t / CERCA)) / CERCA;
        qz = f!.vel.z + (f!.p.z + this.arrima.z * u - this.z) * g + (this.arrima.z * DU(1 - e.t / CERCA)) / CERCA;
        freno = 22;
      }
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
    if (this.obst.length) {
      const p = { x: this.x, z: this.z };
      const v = { x: this.vx, z: this.vz };
      saca(this.obst, p, v);
      this.x = p.x;
      this.z = p.z;
      this.vx = v.x;
      this.vz = v.z;
    }

    // La simulacion lo para donde cae la chapa, pegado a la pared si hace falta. El cuerpo necesita su sitio: el brazo llega.
    this.paredes.busca(this.muros, this.x, this.z, 0.7);
    if (this.paredes.n && this.paredes.saca(this.aca.set(this.x, 1, this.z), HOLGURA, this.quita) > 1e-5) {
      const q = this.quita;
      this.x += q.x;
      this.z += q.z;
      const l = q.length();
      const v = (this.vx * q.x + this.vz * q.z) / (l * l);
      if (v < 0) {
        this.vx -= q.x * v;
        this.vz -= q.z * v;
      }
    }

    // Para donde mira el cuerpo: corriendo, hacia donde va; parado, hacia la jugada.
    const v = Math.hypot(this.vx, this.vz);
    const c = sim && sim.chapa.mode !== 'held' ? sim.chapa.p : null;
    if (estado === 'ataja') this.rumbo = vira(this.rumbo, 0, 1 - Math.exp(-dt * 13));
    else if (v > 0.9) {
      let a = Math.atan2(this.vx, this.vz);
      const e = this.va;
      if (e) a = this.encara(a, e.p.x - this.x, e.p.z - this.z, suave(1 - e.t / CERCA));
      this.rumbo = vira(this.rumbo, a, 1 - Math.exp(-dt * (estado === 'puesto' ? 6 : 11)));
    }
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

  /** Donde se van a encontrar y cuanto le falta al brazo para llegar desde donde la simulacion lo para. */
  private preve(estado: string, f: Fielder | null, sim: PlaySim | null): void {
    this.va = null;
    if (!f || !sim || estado === 'puesto' || estado === 'la_tiene' || estado === 'falla' || estado === 'ataja') return;
    const k0 = sim.chance;
    if (k0 && k0.fielder === f.id && k0.lejos < 0) return;
    const e = sim.encuentro(f.id, CERCA);
    if (!e) return;
    this.va = e;
    const dx = e.p.x - e.x;
    const dz = e.p.z - e.z;
    const d = Math.hypot(dx, dz);
    const k = d > 1e-3 ? Math.max(0, 1 - comodo(e.p.y) / d) : 0;
    this.arrima.x = dx * k;
    this.arrima.z = dz * k;
    // Que por arrimarse no se meta en una pared.
    this.arrima.x = Math.max(-this.orilla, Math.min(this.orilla, e.x + this.arrima.x)) - e.x;
  }

  /** Corriendo se mira para donde se va, pero a la chapa que se va a agarrar no se le da la espalda. */
  private encara(rumbo: number, dx: number, dz: number, u: number): number {
    if (u <= 0 || Math.hypot(dx, dz) < 0.05) return rumbo;
    const g = giro(rumbo, Math.atan2(dx, dz));
    const pasa = Math.abs(g) - 0.85;
    return pasa > 0 ? rumbo + Math.sign(g) * pasa * u : rumbo;
  }

  /** La mano sale antes de que llegue la chapa. */
  private sale(f: Fielder, sim: PlaySim): void {
    const g = this.a.gente;
    const k0 = sim.chance;
    const e = f.state === 'ataja' ? sim.encuentro(f.id, CERCA) : this.va;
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
    const k = suave(e.t / 0.3);
    const fx = e.x + this.arrima.x;
    const fz = e.z + this.arrima.z;
    // Con cual mano: la del lado donde le va a quedar cuando ya este ahi, no donde esta ahora.
    const h = this.encara(Math.hypot(e.vx, e.vz) > 0.9 ? Math.atan2(e.vx, e.vz) : this.rumbo, e.p.x - fx, e.p.z - fz, 1);
    const lado = (e.p.x - fx) * Math.cos(h) - (e.p.z - fz) * Math.sin(h);
    g.busca({ x: e.p.x + (this.x - fx) * k, y: e.p.y, z: e.p.z + (this.z - fz) * k }, e.v, e.t, undefined, lado);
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
