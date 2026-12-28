// El intro: diecisiete segundos amarrados a la musica. Todo pasa en la calle de
// verdad, con la gente, la fisica y la luz del juego: la chapa que gira en el
// asfalto, la gavera a contraluz, la mano, los ojos, el envio, y el palo que le da
// justo cuando cae el tema. De ahi salen el titulo y el menu.

import * as THREE from 'three/webgpu';
import type { Gfx } from '../gfx/renderer';
import type { AudioEngine } from '../audio/engine';
import type { UI } from '../ui/ui';
import type { World } from './world';
import type { Actor } from '../gfx/actor';
import { Shot, shot } from '../gfx/camera';
import { PlaySim, SimEvent, defaultFielders, presiente } from '../sim/play';
import { PITCH_BY_ID } from '../sim/pitches';
import type { SwingInput } from '../sim/swing';
import type { Envio } from '../sim/pitcheo';
import { estiloDe } from '../sim/bateo';
import { DIFFICULTY } from '../sim/ai';
import { CUADRA } from '../gfx/pitcher';
import { DT, FIELD } from '../sim/field';
import { LUGARES } from './lugares';

export const TEMA = 'tema_intro';
/** Cuando entra la musica, y en que segundo del intro cae el golpe del tema. */
const M0 = 2.6;
const GOLPE = M0 + 10.7;
/** Un segundo del tema, en el reloj del intro. */
const m = (t: number): number => M0 + t;
/** Sale de la mano cuando la musica se para. */
const SUELTA = m(9.42);
/** Dos golpes despues del batazo cae el titulo, y cuatro mas alla el menu. */
const TITULO = GOLPE + 1.21;
const MENU = GOLPE + 3.75;
/** Donde baila la chapa del comienzo. */
const PISO = new THREE.Vector3(0.24, 0, -2.6);

interface Toma {
  /** Desde que segundo. */
  a: number;
  entra: (s: Shot) => void;
  /** `u` va de 0 a 1 en lo que dura la toma. */
  mueve?: (s: Shot, u: number, dt: number) => void;
}

const suave = (u: number): number => u * u * (3 - 2 * u);

export class Intro {
  activo = false;
  private T = 0;
  private listo = false;
  private i = -1;
  private toma: Shot = shot(0, 1, 4, 0, 1, 0, 30);
  private sim: PlaySim | null = null;
  private evIdx = 0;
  private acc = 0;
  private tc = 0;
  private envio: Envio | null = null;
  private input: SwingInput | null = null;
  private avisos: { t: number; fn: () => void }[] = [];
  private tmp = new THREE.Vector3();
  private tmp2 = new THREE.Vector3();
  private titulado = false;
  private readonly tomas: Toma[];

  constructor(
    private gfx: Gfx,
    private audio: AudioEngine,
    private ui: UI,
    private world: World,
    private alFinal: () => void,
  ) {
    this.tomas = this.guion();
  }

  // ------------------------------------------------------------- el guion

  private guion(): Toma[] {
    const w = this.world;
    const cerca = (a: Actor | null, s: Shot, lado: number, d: number, fov: number, otro: Actor | null): void => {
      if (!a) return;
      const h = a.headPoint(this.tmp);
      const o = otro ? otro.headPoint(this.tmp2) : this.tmp2.set(0, h.y, 0);
      const giro = Math.atan2(o.x - h.x, o.z - h.z) + lado;
      s.pos.set(h.x + Math.sin(giro) * d, h.y - 0.02, h.z + Math.cos(giro) * d);
      s.look.set(h.x, h.y + 0.012, h.z);
      s.fov = fov;
      s.focus = d - 0.09;
      s.range = 1.2;
      s.bokeh = 1.5;
      s.lejos = 1;
      s.luz = 0.2;
    };
    return [
      {
        // La chapa sola, bailando en el asfalto con el sol de frente.
        a: 0,
        entra: (s) => {
          s.pos.set(PISO.x + 0.1, 0.05, PISO.z - 0.36);
          s.look.set(PISO.x, 0.022, PISO.z);
          s.fov = 21;
          s.focus = 0.37;
          s.range = 0.34;
          s.bokeh = 1.7;
          s.lejos = 1;
          s.luz = 0;
          w.hold(null);
          this.gfx.lupaSombra(PISO, 0.5);
        },
        mueve: (s, u) => {
          const e = suave(u);
          s.pos.set(PISO.x + 0.1 - 0.16 * e, 0.05 - 0.012 * e, PISO.z - 0.36 + 0.05 * e);
          s.look.set(PISO.x, 0.022 - 0.008 * e, PISO.z);
          s.focus = s.pos.distanceTo(PISO);
        },
      },
      {
        // La gavera a contraluz: por ahi tiene que entrar.
        a: m(1.32),
        entra: (s) => {
          this.gfx.lupaSombra(null);
          w.chapa.visible = false;
          w.hold(w.pitcher);
          Object.assign(s, { fov: 33, range: 1.8, bokeh: 1.1, lejos: 1, luz: 0 });
        },
        mueve: (s, u) => {
          // Sube desde abajo hasta que el sol se asoma por encima de la gavera.
          const e = suave(u);
          s.pos.set(0.36 - 0.03 * e, 0.24 + 0.24 * e, -0.36 - 0.12 * e);
          s.look.set(0.02, 0.66 + 0.02 * e, 1.2);
          s.focus = s.pos.distanceTo(s.look) - 0.1;
        },
      },
      {
        // La gente, que llego temprano: a lo largo de la acera, con el sol atras.
        a: m(2.53),
        entra: (s) => Object.assign(s, { fov: 30, range: 5, bokeh: 0.9, lejos: 1, luz: 0.3 }),
        mueve: (s, u) => {
          const zs = w.bench.map((a) => a.root.position.z);
          const z0 = zs.length ? Math.min(...zs) : -4;
          const z1 = zs.length ? Math.max(...zs) : 0;
          const lado = Math.sign(w.bench[0]?.root.position.x ?? 1);
          // Donde la gente espera mas lejos del medio, la camara se corre con ella.
          const lejos = w.bench.reduce((n, a) => n + Math.abs(a.root.position.x), 0) / Math.max(1, w.bench.length) - 3.45;
          const corre = w.bench.length && Math.abs(lejos) > 0.2 ? lejos : 0;
          const e = suave(u);
          s.pos.set(lado * (1.55 + 0.25 * e + corre), 1.4, z0 - 2.35 + 0.45 * e);
          s.look.set(lado * (3.3 + corre), 1.36, z0 + (z1 - z0) * 0.5);
          s.focus = Math.hypot(lado * (3.45 + corre) - s.pos.x, z0 + (z1 - z0) * 0.4 - s.pos.z);
        },
      },
      {
        // La mano que la tiene: la chapa salta como una moneda y vuelve a caer en los dedos.
        a: m(3.74),
        entra: (s) => {
          w.pitcher?.pitch.luce(9);
          w.hold(w.pitcher);
          w.pitcher?.face.set('concentrado', 6);
          Object.assign(s, { fov: 22, range: 0.8, bokeh: 1.3, lejos: 1, luz: 0.1 });
        },
        mueve: (s, u) => {
          const p = w.pitcher!.pinchPoint('R', this.tmp);
          const e = suave(u);
          s.pos.set(p.x - 0.3 + 0.14 * e, p.y + 0.1 - 0.03 * e, p.z + 0.66 - 0.06 * e);
          p.y += 0.035 + 0.62 * (w.pitcher?.pitch.vuelo ?? 0);
          s.look.lerp(p, u < 0.03 ? 1 : 0.25);
          s.focus = s.pos.distanceTo(p) - 0.02;
        },
      },
      {
        // Los ojos del que lanza.
        a: m(4.97),
        entra: () => w.pitcher?.face.sinParpadear(1.6),
        mueve: (s, u) => cerca(w.pitcher, s, 0.4 - 0.12 * u, 1.3 - 0.1 * u, 10.5 - 0.6 * u, w.batter),
      },
      {
        // Los del que batea.
        a: m(6.2),
        entra: () => {
          w.batter?.face.set('concentrado', 6);
          w.batter?.face.sinParpadear(1.6);
        },
        mueve: (s, u) => cerca(w.batter, s, -0.36 + 0.12 * u, 1.3 - 0.1 * u, 10.5 - 0.6 * u, w.pitcher),
      },
      {
        // Arranca el impulso, de lado y a ras de la calle.
        a: m(7.48),
        entra: (s) => {
          this.monta();
          Object.assign(s, { fov: 46, range: 2.6, bokeh: 0.9, lejos: 1, luz: 0 });
        },
        mueve: (s, u) => {
          const e = suave(u);
          s.pos.set(2.15 - 0.3 * e, 0.44 - 0.1 * e, -8.35 + 0.25 * e);
          s.look.set(0.04, 1.03, FIELD.rubberZ + 0.2 + 0.3 * e);
          s.focus = s.pos.distanceTo(s.look);
        },
      },
      {
        // Y de frente: viene para aca.
        a: m(8.73),
        entra: (s) => Object.assign(s, { fov: 31, range: 2.4, bokeh: 0.9, lejos: 1, luz: 0.1 }),
        mueve: (s, u) => {
          const p = w.pitcher!.headPoint(this.tmp);
          s.pos.set(0.5 - 0.15 * u, 0.5, -5.55 - 0.15 * u);
          s.look.set(p.x * 0.4, 1.1, p.z);
          s.focus = s.pos.distanceTo(p);
        },
      },
      {
        // Montados en la chapa. La musica se callo.
        a: SUELTA,
        entra: () => {
          this.gfx.post.flash.value = Math.max(this.gfx.post.flash.value, 0.2);
          w.cam.enfoca = w.chapa.pos;
          w.fx.estela = 0.05;
          this.gfx.cine.pon({ frio: 0.7, prisma: 0.008 });
        },
        mueve: (s, u) => this.montado(s, u),
      },
      {
        // El golpe, con todo parado y la camara dandole la vuelta.
        a: GOLPE,
        entra: (s) => {
          w.fx.estela = 0.4;
          Object.assign(s, { fov: 33, focus: 2.9, range: 4, bokeh: 0.55, lejos: 1, luz: 0 });
        },
        mueve: (s, u) => {
          const c = this.sim?.contact?.p ?? { x: 0.05, y: 0.82, z: -0.1 };
          const e = suave(u);
          const az = 0.42 + 1.36 * e;
          const r = 3.15 - 0.5 * e;
          s.pos.set(c.x - 0.25 + Math.sin(az) * r, 1.22 - 0.2 * e, c.z + Math.cos(az) * r);
          s.look.set(c.x - 0.42, 1.0, c.z + 0.16);
          s.focus = r + 0.1;
          this.gfx.cine.hacia(w.chapa.pos);
        },
      },
      {
        // Desde atras del que lanzo, contra el sol: la chapa pasa por encima y cae el titulo.
        a: TITULO,
        entra: (s) => {
          w.fx.estela = 1;
          Object.assign(s, { fov: 46, focus: 13, range: 60, bokeh: 0.4, lejos: 0.4, luz: 0 });
        },
        mueve: (s, u) => {
          const e = 1 - (1 - u) * (1 - u);
          s.pos.set(1.75 - 0.4 * e, 0.8 + 1.1 * e, -12.5 - 1.1 * e);
          s.look.set(-0.2, 2.55 + 0.45 * e, 2);
          s.fov = 46 - 3 * e;
        },
      },
    ];
  }

  /** Lo que suena y lo que sale en letras, cada cosa en su segundo. */
  private partitura(): { t: number; fn: () => void }[] {
    const s = (n: string, o: Parameters<AudioEngine['sfx']>[1] = {}) => (): void => this.audio.sfx(n, o);
    const w = this.world;
    const l = LUGARES[w.lugar];
    const caras = (): void => {
      this.audio.sfx('latido', { gain: 1 });
      this.audio.sfx('cine_golpe', { gain: 0.45, rate: 0.9 });
    };
    return [
      { t: 0.02, fn: s('chapa_gira', { gain: 1 }) },
      { t: 0.7, fn: () => this.ui.letrero('Caracas, 2003', `${l.nombre}, ${l.hora}`) },
      { t: 3.5, fn: () => this.ui.letrero(null) },
      { t: m(1.32), fn: s('cine_golpe', { gain: 0.6 }) },
      { t: m(1.4), fn: s('vidrio', { gain: 0.5 }) },
      {
        t: m(2.15),
        fn: () => {
          // Los que estan sentados se rien ahi mismo; pararse les toma mas de lo que dura la toma.
          for (const a of w.bench) {
            a.face.set(a.gente.sentado ? 'risa' : 'festejo', 2.4);
            if (!a.gente.sentado) w.benchReact(a, 'cheer');
          }
        },
      },
      { t: m(2.53), fn: s('gente_grito', { gain: 0.55 }) },
      { t: m(2.7), fn: () => void this.audio.voice('epa_chamo', { gain: 0.9 }) },
      { t: m(3.74), fn: s('cine_brillo', { gain: 0.5 }) },
      { t: m(4.97), fn: caras },
      { t: m(6.2), fn: caras },
      { t: m(7.48), fn: s('barrido', { gain: 0.45 }) },
      { t: GOLPE - 4, fn: s('cine_subida', { gain: 0.75, variante: 1 }) },
      { t: SUELTA - this.audio.pico('lanzamiento'), fn: s('lanzamiento', { gain: 1 }) },
      { t: SUELTA + 0.02, fn: s('lento_entra', { gain: 0.8 }) },
      { t: SUELTA + 0.18, fn: s('latido', { gain: 1.1 }) },
      { t: SUELTA + 0.78, fn: s('latido', { gain: 1.2 }) },
      { t: GOLPE - 0.62, fn: s('pasa_chapa', { gain: 0.8 }) },
      { t: GOLPE - 0.3, fn: s('swing_fuerte', { gain: 1, rate: 0.72 }) },
      { t: GOLPE, fn: s('hit_clean', { gain: 1.1, wet: 0.7 }) },
      { t: GOLPE, fn: s('cine_golpe', { gain: 1.1 }) },
      { t: GOLPE + 0.14, fn: s('gente_uf', { gain: 0.9 }) },
      { t: TITULO - 0.1, fn: s('lento_sale', { gain: 0.6, offset: 0.33 }) },
      { t: TITULO, fn: s('cine_golpe', { gain: 1, rate: 0.86 }) },
      { t: TITULO + 0.08, fn: s('gente_grito', { gain: 1 }) },
      {
        t: TITULO + 0.12,
        fn: () => {
          w.batterReact('react_jonron', 'lanza');
          w.pitcherReact('lamenta', 'lament');
          for (const a of w.bench) if (!a.gente.sentado) w.benchReact(a, 'cheer');
        },
      },
      { t: TITULO + 0.6, fn: s('gente_aplauso', { gain: 0.8 }) },
      { t: TITULO + 0.7, fn: s('cine_brillo', { gain: 0.8 }) },
    ];
  }

  // ------------------------------------------------------------- arranque

  /** Escoge el batazo. Se puede llamar mientras carga: despues no hay que esperar nada. */
  prepara(): void {
    if (this.listo) return;
    this.listo = true;
    const w = this.world;
    const estilo = estiloDe((w.batter?.root.userData.player?.char as string) ?? 'yo');
    const intenta = (id: string, seed: number, dt: number, dy: number): boolean => {
      const def = PITCH_BY_ID[id];
      const envio = w.envio(def, seed);
      const cfg = {
        stage: w.stage.geom,
        call: { pitchId: id, aimU: 0.1, aimV: 0.15, effort: 1, errU: 0, errV: 0, errSpeed: 0, seed },
        fielders: defaultFielders(0.6, w.stage.geom.terreno),
        batR: DIFFICULTY.normal.batR,
        timingAssist: 0,
        tRelease: envio.dur + CUADRA,
        release: envio.salida,
        estilo,
      };
      const sim = new PlaySim(cfg);
      const input = { tick: sim.idealSwingTick(true) + dt, aimX: sim.launch.cross.x, aimY: sim.launch.cross.y + dy, power: true };
      const p = presiente(cfg, input);
      if (!p.contact || !p.sale) return false;
      sim.queueSwing(input);
      this.sim = sim;
      this.envio = envio;
      this.input = input;
      this.tc = p.t;
      return true;
    };
    // El que ya se sabe que sale bonito, y si algo cambio, el primero que la bote.
    if (intenta('ponsigue', 19, 0, -0.006)) return;
    for (let i = 0; i < 40; i++) if (intenta(i % 2 ? 'ponsigue' : 'guajiro', 20 + i, (i % 3) - 1, i % 4 === 0 ? 0 : -0.008)) return;
  }

  /** Arranca desde el comienzo, o corto: con la chapa ya en el aire. */
  arranca(completo: boolean): void {
    this.prepara();
    if (!this.sim) return this.fin();
    const w = this.world;
    this.activo = true;
    this.titulado = false;
    this.i = -1;
    this.evIdx = 0;
    this.acc = 0;
    // Un respiro antes: mientras se abre la pantalla terminan de decodificarse los sonidos.
    this.T = completo ? -0.35 : SUELTA - 0.02;
    w.reticles.group.visible = false;
    w.cam.stopTrack();
    w.cam.setPush(0);
    w.fx.barrido = 0;
    this.ui.cine(true);
    this.ui.salta(() => this.salta());
    this.avisos = this.partitura().filter((x) => x.t >= this.T - 0.05);
    void this.audio.tema(TEMA, Math.max(0, M0 - this.T), Math.max(0, this.T - M0));
    if (!completo) this.monta(SUELTA - 0.02);
  }

  /** Un toque: primero al batazo, y si ya paso, al menu. */
  salta(): void {
    if (!this.activo) return;
    if (this.T > GOLPE - 0.25) return this.fin();
    this.T = GOLPE - 0.02;
    this.ui.letrero(null);
    this.avisos = this.partitura().filter((x) => x.t >= GOLPE - 0.02);
    this.gfx.lupaSombra(null);
    this.world.hold(null);
    this.monta(GOLPE - 0.02);
    void this.audio.tema(TEMA, 0.02, GOLPE - M0);
  }

  // -------------------------------------------------------------- la jugada

  /** A que segundo de la jugada corresponde cada segundo del intro. */
  private reloj(T: number): number {
    const r = this.sim!.tRelease;
    if (T < SUELTA) return Math.max(0, r - (SUELTA - T));
    if (T < GOLPE) {
      const u = (T - SUELTA) / (GOLPE - SUELTA);
      return r + (this.tc - r) * (1 - Math.pow(1 - u, 1.75));
    }
    if (T < TITULO) return this.tc + ((T - GOLPE) / (TITULO - GOLPE)) * 0.056;
    return this.tc + 0.056 + (T - TITULO);
  }

  /** Todos a sus puestos. Con `T`, llega hasta ese segundo con los cuerpos en movimiento. */
  private monta(T = m(7.48)): void {
    const w = this.world;
    const cfg = this.sim!.cfg;
    this.sim = new PlaySim(cfg);
    this.sim.queueSwing(this.input!);
    this.evIdx = 0;
    this.acc = 0;
    w.despeja();
    w.rebobina(this.envio!, this.sim);
    const meta = this.reloj(T);
    const sim = this.sim;
    while (sim.time < meta - 1.1) sim.step();
    while (sim.time < meta - DT) {
      for (let k = 0; k < 4 && sim.time < meta - DT; k++) sim.step();
      while (this.evIdx < sim.events.length) this.pasa(sim.events[this.evIdx++], true);
      w.syncPlay(sim, 0, 4 * DT);
      w.calienta(4 * DT);
    }
  }

  private pasa(e: SimEvent, mudo = false): void {
    const w = this.world;
    const sim = this.sim!;
    if (e.type === 'suelta') {
      w.letGo(e.p ?? sim.chapa.p);
      w.fx.trailStart(0xfff2c0);
    } else if (e.type === 'swing') {
      if (sim.swing) w.batterSwing(sim.swing, sim.time);
    } else if (e.type === 'contacto') {
      if (mudo) return;
      const p = e.p!;
      this.gfx.cine.golpe(p, 1);
      this.gfx.post.flash.value = 1;
      w.fx.spark(p, { x: sim.chapa.v.x, y: sim.chapa.v.y, z: sim.chapa.v.z }, 1);
      w.fx.puff(p, [0.95, 0.88, 0.74], 0.5);
      w.fx.trailStart(0xfff2c0);
      w.cam.impact(1);
    } else if (e.type === 'impacto' && !mudo && e.impact!.speed > 3) w.fx.puff(e.impact!.p, [0.85, 0.8, 0.74], 0.7);
  }

  private montado(s: Shot, u: number): void {
    const c = this.sim!.chapa;
    const q = this.world.chapa.pos;
    const v = this.tmp.set(c.v.x, c.v.y * 0.7, c.v.z);
    const l = v.length();
    if (l < 1) return;
    v.multiplyScalar(1 / l);
    const llega = Math.exp(-u * 7);
    s.pos.copy(q).addScaledVector(v, -0.3 - 0.5 * llega);
    s.pos.y += 0.058 + 0.07 * llega;
    s.pos.x += 0.055;
    // De ver la gavera a ver al que batea: ahi viene el palo.
    s.look.copy(q).lerp(this.tmp2.set(-0.12, 0.78, 1.1), 0.3);
    s.fov = 41 + 6 * u;
    s.range = 3;
    s.bokeh = 0.8;
    s.lejos = 0.7;
    s.luz = 0;
  }

  // ------------------------------------------------------------ por cuadro

  /** Una vez por cuadro, en vez de la jugada. Devuelve a que paso va el mundo. */
  frame(dt: number): number {
    const w = this.world;
    const antes = this.T;
    this.T += dt;
    // El que manda es el reloj de la musica: si el telefono se traba, la imagen la alcanza.
    const va = this.audio.vaElTema(TEMA);
    if (va !== null) {
      const e = M0 + va - this.T;
      this.T += Math.abs(e) > 0.25 ? e : e * Math.min(1, dt * 5);
    }
    this.T = Math.max(this.T, antes);
    const T = this.T;
    for (let k = 0; k < this.avisos.length; )
      if (this.avisos[k].t <= T) this.avisos.splice(k, 1)[0].fn();
      else k++;
    if (T >= MENU) {
      this.fin();
      return 1;
    }
    let i = Math.max(0, this.i);
    while (i + 1 < this.tomas.length && this.tomas[i + 1].a <= T) i++;
    const corta = i !== this.i;
    this.i = i;
    const t = this.tomas[i];
    const fin = this.tomas[i + 1]?.a ?? MENU;
    const u = Math.min(1, Math.max(0, (T - t.a) / (fin - t.a)));
    if (corta) {
      t.entra(this.toma);
      if (!this.activo) return 1;
    }

    // La jugada, si ya arranco el impulso.
    let paso = 1;
    if (T >= m(7.48) && this.sim) {
      const sim = this.sim;
      const meta = this.reloj(T);
      const habia = sim.time;
      let guard = 0;
      while (sim.time + DT <= meta && guard++ < 90 && sim.phase !== 'listo') sim.step();
      while (this.evIdx < sim.events.length) this.pasa(sim.events[this.evIdx++]);
      this.acc = Math.max(0, Math.min(DT, meta - sim.time));
      paso = dt > 0 ? Math.min(1.2, Math.max(0, (sim.time - habia) / dt)) : 0;
      // Con el reloj casi parado los pasos enteros saltan: se usa el ritmo de verdad.
      if (T > SUELTA && T < TITULO) paso = Math.max(0.02, (this.reloj(T) - this.reloj(T - Math.max(dt, 1e-3))) / Math.max(dt, 1e-3));
      w.syncPlay(sim, this.acc / DT, dt);
    } else w.syncPlay(null, 0, dt);
    if (i === 0) this.baila(T, dt);

    t.mueve?.(this.toma, u, dt);
    if (corta) {
      w.cam.go(this.toma, 0, true);
      if (T >= SUELTA && T < GOLPE) w.cam.enfoca = w.chapa.pos;
    }
    const cerca = T >= SUELTA && T < TITULO ? 1 : 0;
    w.cerca += (cerca - w.cerca) * Math.min(1, dt * 14);
    // Un fogonazo, no una niebla.
    this.gfx.post.flash.value = Math.max(0, this.gfx.post.flash.value - dt * 3.4);
    if (T >= TITULO && !this.titulado) {
      this.titulado = true;
      this.gfx.post.flash.value = Math.max(this.gfx.post.flash.value, 0.75);
      this.gfx.cine.pon({ frio: 0, prisma: 0 });
      this.ui.titulo(true);
      w.cam.impact(0.7);
    }
    return paso;
  }

  /**
   * La chapa bailando como una moneda: gira parada, se va acostando cada vez mas rapido
   * y se queda quieta de golpe. El angulo baja con la raiz cubica del tiempo que le falta.
   */
  private baila(T: number, dt: number): void {
    const cae = 3.15;
    const suelta = 0.55;
    const R = 0.016;
    let a = 1.5;
    let giro = T * 21;
    if (T > suelta) {
      const f = Math.max(0, (cae - T) / (cae - suelta));
      a = 1.5 * Math.pow(f, 0.42);
      giro = suelta * 21 + 21 * (cae - suelta) * 1.32 * (1 - Math.pow(f, 0.74));
    }
    if (T > cae) a = 0;
    const n = this.tmp.set(Math.sin(a) * Math.cos(giro), Math.cos(a), Math.sin(a) * Math.sin(giro));
    const p = this.tmp2.copy(PISO);
    p.y = R * Math.sin(a) + 0.0032 * Math.cos(a);
    this.world.posaChapa(p, n, giro * 0.13, dt);
  }

  // ---------------------------------------------------------------- cierre

  private fin(): void {
    const w = this.world;
    const era = this.activo;
    this.activo = false;
    this.avisos.length = 0;
    this.sim = null;
    this.listo = false;
    this.gfx.lupaSombra(null);
    this.gfx.cine.pon({ frio: 0, prisma: 0, radial: 0 });
    w.fx.barrido = 1;
    w.fx.estela = 1;
    w.cerca = 0;
    w.cam.stopTrack();
    this.ui.letrero(null);
    this.ui.salta(null);
    this.ui.cine(false);
    if (era) this.gfx.post.flash.value = Math.max(this.gfx.post.flash.value, 0.3);
    this.alFinal();
    // El titulo no se borra: se va a su puesto en el menu.
    this.ui.titulo(false);
  }

  /** Para las pruebas: hasta donde va y que toma es. */
  get estado(): { T: number; toma: number; sim: number | null } {
    return { T: this.T, toma: this.i, sim: this.sim?.time ?? null };
  }
}
