// El suspenso: cuando se frena el tiempo, cuando late el corazon y cuando la
// camara se mete en el medio de la jugada. Nada de esto decide nada, y nunca le
// cambia el tiempo a quien esta por batear: el reloj se frena cuando el dedo ya
// hizo lo suyo, cuando ya es tarde para moverlo, o entre un pitcheo y otro.

import * as THREE from 'three/webgpu';
import type { Gfx } from '../gfx/renderer';
import type { AudioEngine } from '../audio/engine';
import type { UI } from '../ui/ui';
import type { World } from './world';
import type { Actor } from '../gfx/actor';
import { Shot, SHOTS, closeUp, shot } from '../gfx/camera';
import { PlaySim, Presagio, presiente } from '../sim/play';
import type { SwingInput } from '../sim/swing';
import { MatchState, batting, fielding } from '../sim/rules';
import { DT, FIELD } from '../sim/field';
import { LUGARES } from './lugares';

/** Que tan grande es este pitcheo, de 0 a 1, y como se le dice. */
export function loQueSeJuega(m: MatchState): { v: number; texto: string } {
  const llenas = m.bases[0] && m.bases[1] && m.bases[2];
  const ultimo = m.inning >= m.cfg.innings;
  const dif = m.score[batting(m)] - m.score[fielding(m)];
  // Abajo del ultimo: el que batea se juega la vida, y el partido se acaba con un out.
  const cierra = ultimo && m.half === 1 && dif <= 0;
  const corren = m.bases.filter(Boolean).length + 1;
  let v = 0;
  if (m.strikes === 2) v += 0.35;
  if (m.balls === 3) v += 0.25;
  if (llenas) v += 0.25;
  else if (m.bases[2]) v += 0.1;
  if (ultimo && Math.abs(dif) <= 1) v += 0.35;
  if (m.outs === 2) v += 0.1;
  v = Math.min(1, v);
  let texto = '';
  if (cierra && m.outs === 2 && m.strikes === 2) texto = 'A un strike del final';
  else if (cierra && corren > -dif && (corren > 1 || m.outs === 2)) texto = 'Si la bota, se acabó';
  else if (cierra && m.outs === 2) texto = 'Último out';
  else if (m.strikes === 2 && m.balls === 3) texto = llenas ? 'Cuenta y bases llenas' : 'Cuenta llena';
  else if (llenas) texto = 'Bases llenas';
  else if (v >= 0.5 && m.strikes === 2) texto = 'A un strike';
  else if (v >= 0.5 && ultimo) texto = 'Último inning';
  return { v, texto };
}

type Escena = 'jonron' | 'batazo' | 'ponche' | 'mirando' | 'chapa';

interface Tramo {
  /** Desde y hasta que segundo de la jugada, contando desde el golpe. */
  a: number;
  b: number;
  /** A que paso corre el reloj. */
  v: number;
}

/** Cuanto se le ve la cara a cada uno en el duelo. */
const CARA = 0.78;

export class Suspenso {
  /** Lo que se juega en este pitcheo. */
  v = 0;
  private texto = '';
  private escena: Escena | null = null;
  private presagio: Presagio | null = null;
  private tramos: Tramo[] = [];
  private lanza = 0;
  /** El reloj frenado un rato de reloj, no de jugada: despues del ultimo out. */
  private rato = 0;
  private ratoV = 1;
  private frenado = false;
  private latidoEn = 0;
  private late = false;
  /** Toma que se mueve sola mientras dura la escena. */
  private toma: Shot | null = null;
  private modo: 'cara' | 'chapa' | 'vuelta' | 'gavera' | 'cruza' | 'gol' | 'pipote' | 'voltea' | null = null;
  private modoT = 0;
  /** Donde se para la camara a ver venir el batazo, si en este lugar se ve de frente. */
  private afuera: THREE.Vector3 | null = null;
  private actor: Actor | null = null;
  private otro: Actor | null = null;
  private lado = 1;
  private punto = new THREE.Vector3();
  private foco = new THREE.Vector3();
  private az0 = 0;
  private r0 = 4;
  private y0 = 1.5;
  private f0 = 22;
  /** Que sigue cuando la camara se suelta. */
  private suelta: (() => void) | null = null;
  private duelos = '';
  private sefue = false;
  private quieta = false;
  private paso = false;
  private franjas = false;
  private tmp = new THREE.Vector3();
  private tmp2 = new THREE.Vector3();

  constructor(
    private gfx: Gfx,
    private audio: AudioEngine,
    private ui: UI,
    private world: World,
  ) {}

  // ------------------------------------------------------- entre pitcheos

  /** Empieza otro pitcheo: se mide lo que se juega. Devuelve si hay que apagar lo anterior. */
  nuevo(m: MatchState): void {
    this.apaga();
    const q = loQueSeJuega(m);
    this.v = q.v;
    this.texto = q.texto;
    this.late = q.v >= 0.5;
    this.latidoEn = 0.35;
    this.ui.momento(this.late || q.texto ? q.texto : '', q.v >= 0.75);
    if (this.late) {
      this.audio.tension(0.35 + 0.35 * q.v);
      if (q.v >= 0.75) this.audio.sfx('cine_subida', { gain: 0.45, variante: 0 });
    }
  }

  /**
   * Los ojos del que lanza y los del que batea, uno contra otro, antes de un pitcheo
   * de los grandes. Una sola vez por turno. Devuelve cuanto dura, cero si no toca.
   */
  duelo(m: MatchState, espera: number): number {
    const clave = `${m.inning}.${m.half}.${m.order[m.half]}.${m.outs}`;
    if (this.v < 0.7 || this.duelos === clave || !this.world.pitcher || !this.world.batter) return 0;
    this.duelos = clave;
    this.cola = [
      { t: espera, fn: () => this.cara(this.world.pitcher!, 1) },
      { t: espera + CARA, fn: () => this.cara(this.world.batter!, -1) },
      { t: espera + CARA * 2, fn: () => this.terminaDuelo() },
    ];
    return espera + CARA * 2;
  }

  private cola: { t: number; fn: () => void }[] = [];

  private terminaDuelo(): void {
    this.toma = null;
    this.modo = null;
    this.actor = null;
    this.barras(false);
    this.gfx.cine.pon({ frio: 0 });
    this.audio.sfx('barrido', { gain: 0.35 });
    this.world.cam.go(SHOTS.bateador, 0);
    this.world.cam.go(SHOTS.bateadorFoco, 2.4);
  }

  private cara(a: Actor, lado: number): void {
    this.modo = 'cara';
    this.modoT = 0;
    this.actor = a;
    this.otro = a === this.world.batter ? this.world.pitcher : this.world.batter;
    this.lado = lado;
    a.face.set('concentrado', 2.5);
    this.toma = closeUp(a.headPoint(this.tmp), a.root.rotation.y, 0, 1.6, 15);
    this.cuadraCara(this.toma);
    this.world.cam.stopTrack();
    this.world.cam.go(this.toma, 0, true);
    this.barras(true);
    this.gfx.cine.pon({ frio: 0.35 });
    this.audio.sfx('cine_golpe', { gain: 0.42, rate: lado > 0 ? 0.92 : 1.05 });
    this.audio.sfx('latido', { gain: 0.9 });
  }

  /** La cara llena el cuadro y la camara se le va metiendo, despacito. */
  private cuadraCara(s: Shot): void {
    const h = this.actor!.headPoint(this.tmp);
    const u = this.modoT / CARA;
    const d = 1.42 - 0.16 * u;
    // Se planta frente a los ojos, no frente al cuerpo: el que batea esta de lado.
    const o = this.otro!.headPoint(this.tmp2);
    const giro = Math.atan2(o.x - h.x, o.z - h.z) + this.lado * (0.44 - 0.1 * u);
    s.pos.set(h.x + Math.sin(giro) * d, h.y - 0.03, h.z + Math.cos(giro) * d);
    s.look.set(h.x, h.y - 0.012, h.z);
    s.fov = 14.5;
    s.focus = d - 0.09;
    s.range = 1.5;
    s.bokeh = 1.5;
    s.lejos = 1;
    s.luz = 0.25;
  }

  // -------------------------------------------------------- la jugada

  /** La maquina ya decidio su swing: se sabe todo desde que sale de la mano. */
  sabeDesdeYa(sim: PlaySim, input: SwingInput | null, m: MatchState): void {
    const p = presiente(sim.cfg, input);
    this.presagio = p;
    this.lanza = p.t;
    if (p.contact) this.preparaGolpe(p, !!sim.cfg.mano);
    else if (m.strikes === 2 && (p.type === 'strike_abanicado' || p.type === 'strike_cantado')) {
      // Se va a ponchar: la camara se monta en la chapa.
      this.escena = 'chapa';
      this.world.fx.barrido = 0;
      this.tramos = [{ a: -0.6 * sim.launch.tToPlate, b: 0.2, v: 0.27 }];
    }
  }

  /** Quien juega acaba de darle al palo. */
  sabeAlSwing(sim: PlaySim, m: MatchState): void {
    const p = presiente(sim.cfg, sim.input);
    this.presagio = p;
    this.lanza = p.t;
    if (p.contact) this.preparaGolpe(p, false);
    else if (m.strikes === 2 || this.v >= 0.6) {
      this.escena = 'ponche';
      this.world.fx.barrido = 0.25;
      this.tramos = [{ a: -0.085, b: 0.035, v: m.strikes === 2 ? 0.17 : 0.3 }];
    }
  }

  private preparaGolpe(p: Presagio, aMano: boolean): void {
    if (p.sale) {
      // La sombra del palo es para verla de golpe, no en camara lenta.
      this.world.fx.barrido = 0;
      this.escena = 'jonron';
      this.tramos = [
        { a: -0.105, b: 0, v: 0.17 },
        { a: 0, b: 0.052, v: 0.066 },
      ];
    } else if (!p.foul && p.contact!.quality > 0.62) {
      this.escena = 'batazo';
      this.tramos = [
        { a: -0.05, b: 0, v: 0.36 },
        { a: 0, b: aMano ? 0.012 : 0.03, v: 0.2 },
      ];
    }
  }

  /** La dejo pasar con la cuenta en el filo: ya no hay nada que hacer, nada mas mirar. */
  private laDejoPasar(): void {
    this.escena = 'mirando';
    this.modo = 'gavera';
    this.modoT = 0;
    this.toma = shot(0.86, 0.94, 0.22, 0.02, 0.7, 0.95, 31, 1.1, 1.6, 0.8, 0.8);
    this.world.cam.stopTrack();
    this.world.cam.go(this.toma, 0, true);
    this.world.fx.estela = 0.3;
    this.barras(true);
    this.entra(0.95);
  }

  /** Va a pasar pegadita, adentro o afuera. La que viene lejos no tiene suspenso. */
  private rozaLaGavera(sim: PlaySim): boolean {
    const c = sim.chapa;
    const g = FIELD.gavera;
    if (c.v.z < 3) return false;
    const t = (g.c.z - c.p.z) / c.v.z;
    const x = c.p.x + c.v.x * t - g.c.x;
    const y = c.p.y + c.v.y * t - 4.4 * t * t - g.c.y;
    return Math.abs(x) < g.hw + 0.16 && Math.abs(y) < g.hh + 0.16;
  }

  /** A que paso va el reloj. `base` es lo que diga el juego. */
  ritmo(sim: PlaySim, base: number, dt: number): number {
    if (this.rato > 0) {
      this.rato -= dt;
      this.frena(this.rato > 0.12 ? 0.6 : 0);
      return Math.min(base, this.ratoV);
    }
    let v = base;
    if (this.escena === 'mirando') {
      const c = sim.chapa;
      const quieto = !sim.outcome && c.mode === 'air' && c.p.z < 1.24;
      if (quieto) v = Math.min(v, 0.085);
      this.frena(quieto ? 1 : 0);
      return v;
    }
    // Una escena y la camara que cruza la calle pueden ir juntas: se frena una sola vez por cuadro.
    let k = -1;
    if (this.escena) {
      const t = sim.time - this.lanza;
      let en = false;
      for (const x of this.tramos)
        if (t >= x.a && t < x.b) {
          v = Math.min(v, x.v);
          en = true;
        }
      k = en ? (this.escena === 'chapa' ? 0.75 : this.escena === 'batazo' ? 0.55 : 1) : 0;
    }
    if (this.modo === 'cruza') {
      const lento = sim.chapa.p.z < -29 && !this.quieta && (!sim.outcome || (sim.tick - sim.outcome.tick) * DT < 0.16);
      v = Math.min(v, lento ? 0.32 : 0.85);
      k = Math.max(k, lento ? 0.7 : 0);
    }
    if (this.modo === 'gol') {
      // Los ultimos metros y lo que tarda la malla en inflarse.
      const lento = sim.outcome ? (sim.tick - sim.outcome.tick) * DT < 0.26 : sim.chapa.p.z < this.punto.z + 4.6;
      v = Math.min(v, lento ? 0.22 : 0.9);
      k = Math.max(k, lento ? 0.8 : 0);
    }
    if (this.modo === 'pipote') {
      // Los ultimos metros y el rato que se quedan bailando.
      const lento = sim.outcome ? (sim.tick - sim.outcome.tick) * DT < 0.2 : sim.chapa.p.z < this.punto.z + 4.2;
      v = Math.min(v, lento ? 0.2 : 0.9);
      k = Math.max(k, lento ? 0.8 : 0);
    }
    if (k >= 0) this.frena(k);
    return v;
  }

  /** El tiempo se frena o se suelta: sonido, color y lente. */
  private frena(k: number): void {
    const en = k > 0;
    if (en && !this.frenado) this.entra(k);
    else if (!en && this.frenado) this.sale();
    if (en) this.audio.lento(k);
  }

  private entra(k: number): void {
    this.frenado = true;
    this.audio.lento(k);
    if (k > 0.5) this.audio.sfx('lento_entra', { gain: 0.35 + 0.45 * k });
    this.gfx.cine.pon({ frio: k * 0.8, prisma: 0.01 * k });
  }

  private sale(): void {
    this.frenado = false;
    this.audio.lento(0);
    this.audio.lazo('zumbido_chapa', 0);
    this.audio.sfx('lento_sale', { gain: 0.5, offset: 0.33 });
    this.gfx.cine.pon({ frio: 0, prisma: 0 });
  }

  /**
   * Le dio. En los grandes la camara le da la vuelta al golpe con todo parado y despues
   * llama a `sigue`, que es la que persigue la chapa. Devuelve cuanto se congela.
   */
  golpe(p: { x: number; y: number; z: number }, q: number, vista: 'pitcher' | 'batter', sigue: () => void, persigue: boolean): number {
    const k = this.escena === 'jonron' ? 1 : this.escena === 'batazo' ? 0.42 + 0.35 * q : 0.12 + 0.3 * q;
    this.gfx.cine.golpe(p, k);
    if (this.escena !== 'jonron' || !persigue) {
      if (this.escena === 'batazo') this.audio.sfx('cine_golpe', { gain: 0.5 });
      sigue();
      return this.escena === 'batazo' ? 0.085 : 0.03;
    }
    this.audio.sfx('cine_golpe', { gain: 1 });
    this.audio.sfx('gente_uf', { gain: 0.7, delay: 0.12 });
    this.punto.set(p.x, p.y, p.z);
    this.suelta = sigue;
    this.barras(true);
    const c = this.world.cam.current;
    const dx = c.pos.x - p.x;
    const dz = c.pos.z - p.z;
    this.az0 = Math.atan2(dx, dz);
    this.r0 = Math.hypot(dx, dz);
    this.y0 = c.pos.y;
    this.f0 = c.fov;
    this.modo = 'vuelta';
    this.modoT = 0;
    this.lado = vista === 'batter' ? 1 : 0;
    this.toma = { pos: c.pos.clone(), look: c.look.clone(), fov: c.fov, focus: this.r0, range: 3, bokeh: 0.9, lejos: 1, luz: 0 };
    this.world.cam.go(this.toma, 0.12, true);
    return 0.1;
  }

  // ------------------------------------------------------------ por cuadro

  /** Una vez por cuadro, antes de correr la jugada. `juega` dice si la mano la lleva quien fildea. */
  update(dt: number, sim: PlaySim | null, o: { fase: string; localBat: boolean; m: MatchState; enLinea: boolean; swung: () => void }): void {
    for (let i = 0; i < this.cola.length; ) {
      this.cola[i].t -= dt;
      if (this.cola[i].t <= 0) this.cola.splice(i, 1)[0].fn();
      else i++;
    }
    this.corazon(dt, sim, o.fase);
    if (!sim || o.fase === 'menu') return;
    const c = sim.chapa;
    // La dejo pasar y ya cruzo el plato.
    if (o.fase === 'vivo' && o.localBat && !o.enLinea && !this.escena && !sim.swing && sim.phase === 'vuelo' && !sim.outcome && c.p.z > 0.12 && (o.m.strikes === 2 || o.m.balls === 3) && this.rozaLaGavera(sim)) {
      o.swung();
      this.laDejoPasar();
    }
    // Se va a ponchar: la camara se monta en la chapa.
    if (this.escena === 'chapa' && !this.modo && sim.phase === 'vuelo' && !sim.outcome && sim.time - this.lanza > this.tramos[0].a) this.montate();
    // Mientras alguien la pueda agarrar con la mano, la camara es del que ataja: un corte ahi
    // le mueve el aro de sitio con el dedo puesto.
    const ajena = !!sim.chance && sim.chance.lejos < 0;
    // El batazo que se va: se le corre al lado cuando pasa la raya, si viene limpia.
    if (this.escena === 'jonron' && !ajena && !this.modo && !this.sefue && sim.phase === 'en_juego' && c.p.z < -23.5 && c.p.y > 2.2 && !sim.outcome && !this.toco(sim)) this.montate('cruza');
    // Pego por alla arriba y sigue viva: la calle no la ve, se le ve en la cara al que la lanzo.
    if (this.escena === 'jonron' && !ajena && !this.modo && !this.sefue && sim.phase === 'en_juego' && !sim.outcome && sim.time - this.lanza > 1.15 && this.world.pitcherViendo && this.toco(sim)) this.voltea();
    // Va derechito al arco: se le espera detras de la malla.
    const va = this.presagio?.premio;
    if (va && this.escena === 'jonron' && !ajena && !this.modo && !this.sefue && sim.phase === 'en_juego' && !sim.outcome) {
      if (va.name === 'arco' && c.p.z < va.p.z + 10) this.esperaElGol(va.p);
      else if (va.name.startsWith('pipote') && c.p.z < va.p.z + 7) this.esperaElPipote(va.p);
    }
    if (!this.sefue && sim.outcome?.type === 'jonron') this.laBoto();
  }

  /** Despues de correr la jugada: la camara se pone donde la chapa esta ahora, no donde estaba. */
  camara(dt: number, sim: PlaySim | null): void {
    this.modoT += dt;
    if (this.modo === 'cara') this.cuadraCara(this.toma!);
    else if (this.modo === 'voltea') this.cuadraVoltea(this.toma!);
    else if (sim) this.mueveToma(dt, sim);
    // De lejos y de frente, un pelo mas grande y con mas brillo.
    const k = (this.afuera && this.modo === 'cruza') || this.modo === 'gol' || this.modo === 'pipote' ? -0.35 : this.modo === 'chapa' || this.modo === 'cruza' || this.modo === 'gavera' ? 1 : 0;
    this.world.cerca += (k - this.world.cerca) * Math.min(1, dt * 12);
  }

  /** La camara estuvo viendo la gavera, el arco o los pipotes de cerca: no hace falta esperar a que la chapa se quede quieta. */
  get yaSeVio(): boolean {
    return this.escena === 'chapa' || this.escena === 'mirando' || this.modo === 'gol' || this.modo === 'pipote';
  }

  /** La camara esta metida en la jugada: nada de avisos en el piso. */
  get encima(): boolean {
    return !!this.modo;
  }

  /** Cruzo la raya: la calle entera se viene abajo. */
  private laBoto(): void {
    this.sefue = true;
    this.gfx.post.flash.value = Math.max(this.gfx.post.flash.value, 0.28);
    this.audio.sfx('gente_grito', { gain: 1 });
    this.audio.sfx('cine_golpe', { gain: 0.55, rate: 0.85 });
    this.audio.sfx('gente_aplauso', { gain: 0.8, delay: 0.7 });
    this.world.gentio?.reacciona(1);
    this.late = false;
  }

  /** El que la lanzo, volteado, viendo a ver si se va. Atras, borroso, el que se la boto. */
  private voltea(): void {
    this.modo = 'voltea';
    this.modoT = 0;
    this.actor = this.world.pitcher;
    this.actor!.face.set('sorpresa', 4);
    this.toma = shot(0, 1.5, -11, 0, 1.5, -9, 21, 2, 1.3, 1, 0.8, 0.2);
    this.cuadraVoltea(this.toma);
    this.world.cam.stopTrack();
    this.world.cam.go(this.toma, 0, true);
    this.barras(true);
    this.audio.sfx('barrido', { gain: 0.45 });
  }

  private cuadraVoltea(s: Shot): void {
    const h = this.actor!.headPoint(this.tmp);
    const d = 2.05 - 0.22 * Math.min(1, this.modoT / 2.5);
    s.pos.set(h.x - 0.25 * d, h.y - 0.14, h.z - d);
    s.look.set(h.x - 0.1 * d, h.y - 0.05, h.z);
    s.focus = d;
  }

  private toco(sim: PlaySim): boolean {
    return sim.events.some((e) => e.type === 'impacto' || e.type === 'premio');
  }

  /** Detras de la malla, por el lado contrario de donde entra. */
  private esperaElGol(p: { x: number; y: number; z: number }): void {
    this.punto.set(p.x, p.y, p.z);
    this.montate('gol');
    this.toma!.pos.set(p.x > 0 ? -1.05 : 1.05, 0.72, p.z - 2.75);
    this.toma!.look.set(p.x * 0.6, 1.25, p.z);
    this.cuadraGol(0);
  }

  private cuadraGol(dt: number): void {
    const S = this.toma!;
    const q = this.world.chapa.pos;
    // Entre la boca del arco y la chapa que viene. Ya adentro, la malla.
    this.tmp.set(this.punto.x * 0.55, 1.12, this.punto.z).lerp(q, q.z > this.punto.z ? 0.42 : 0.3);
    if (dt) S.look.lerp(this.tmp, Math.min(1, dt * 7));
    else S.look.copy(this.tmp);
    S.pos.y = 0.72 - 0.05 * Math.min(2, this.modoT);
    S.fov = 50;
    S.range = 5;
    S.bokeh = 0.55;
    S.lejos = 0.6;
    this.audio.lazo('zumbido_chapa', this.frenado && q.z > this.punto.z ? 0.8 : 0, 0.9);
  }

  /** Al lado de los pipotes y un poco mas aca, donde se lee lo que dicen y se ve entrar la chapa. */
  private esperaElPipote(p: { x: number; y: number; z: number }): void {
    // El medio de los que estan arrimados: suena uno, pero se mueven todos.
    const juntos = Object.entries(this.world.stage.landmarks).filter(([k, l]) => k.startsWith('pipote') && Math.hypot(l.x - p.x, l.z - p.z) < 1.7);
    const n = Math.max(1, juntos.length);
    this.punto.set(juntos.reduce((s, [, l]) => s + l.x / n, 0), Math.max(p.y, ...juntos.map(([, l]) => l.y)), juntos.reduce((s, [, l]) => s + l.z / n, 0));
    this.montate('pipote');
    this.toma!.pos.set(this.punto.x + (this.punto.x > 0 ? -1.45 : 1.45), 0.95, this.punto.z + 3.75);
    this.toma!.fov = 46;
    // El lente se queda en los pipotes: la chapa entra borrosa y se aclara justo cuando pega.
    this.foco.set(this.punto.x, this.punto.y * 0.6, this.punto.z + 0.3);
    this.world.cam.enfoca = this.foco;
    this.cuadraPipote(0);
  }

  private cuadraPipote(dt: number): void {
    const S = this.toma!;
    const q = this.world.chapa.pos;
    this.tmp.set(this.punto.x, this.punto.y * 0.5 + 0.22, this.punto.z).lerp(q, q.z > this.punto.z + 0.6 && q.z < S.pos.z - 0.6 ? 0.14 : 0.06);
    if (dt) S.look.lerp(this.tmp, Math.min(1, dt * 6));
    else S.look.copy(this.tmp);
    S.pos.y -= 0.03 * dt;
    S.range = 5;
    S.bokeh = 0.55;
    S.lejos = 0.7;
    this.audio.lazo('zumbido_chapa', this.frenado && q.z > this.punto.z + 0.5 ? 0.8 : 0, 0.9);
  }

  private montate(modo: 'chapa' | 'cruza' | 'gol' | 'pipote' = 'chapa'): void {
    this.modo = modo;
    this.modoT = 0;
    this.paso = false;
    this.quieta = false;
    this.afuera = modo === 'cruza' && LUGARES[this.world.lugar].deFrente ? new THREE.Vector3() : null;
    // La estela, vista desde atras, seria un tubo que tapa todo. De frente es el camino que trae.
    this.world.fx.estela = this.afuera || modo === 'gol' || modo === 'pipote' ? 0.8 : 0.06;
    this.world.reticles.group.visible = false;
    this.toma = shot(0, 1, -8, 0, 0.7, 1, 40, 0.5, 1.4, 1.2, 0.8);
    this.world.cam.stopTrack();
    this.world.cam.go(this.toma, 0, true);
    this.world.cam.enfoca = this.world.chapa.pos;
    this.barras(true);
    this.gfx.post.flash.value = Math.max(this.gfx.post.flash.value, 0.12);
    this.audio.sfx('barrido', { gain: 0.5 });
  }

  private mueveToma(dt: number, sim: PlaySim): void {
    const S = this.toma;
    if (!S || !this.modo) return;
    const c = sim.chapa;
    const q = this.world.chapa.pos;
    if (this.modo === 'vuelta') {
      // Todo parado y la camara dando la vuelta: de atras del plato al frente del que bateo.
      const u = Math.min(1, this.modoT / 0.95);
      const e = u < 0.5 ? 2 * u * u : 1 - (2 - 2 * u) ** 2 / 2;
      const az = this.az0 + (this.lado ? 1.62 - this.az0 : 0) * e;
      const r = this.r0 + ((this.lado ? 2.75 : this.r0 * 0.96) - this.r0) * e;
      S.pos.set(this.punto.x + Math.sin(az) * r, this.y0 + ((this.lado ? 1.02 : this.y0) - this.y0) * e, this.punto.z + Math.cos(az) * r);
      // Al final caben los dos: el que bateo a un lado y la chapa yendose por el otro.
      const m = Math.min(1, this.modoT / 0.3);
      this.tmp.lerpVectors(this.punto, q, 0.4 - 0.15 * e);
      if (this.lado) {
        this.tmp.x -= 0.5 * e;
        this.tmp.y = this.tmp.y * (1 - e) + 1.0 * e;
        this.tmp.z += 0.26 * e;
      }
      S.look.lerp(this.tmp, m * 0.5);
      S.fov = this.f0 + ((this.lado ? 34 : this.f0 * 0.55) - this.f0) * e;
      S.focus = r + 0.45 * e;
      S.range = 4;
      S.bokeh = 0.5;
      this.gfx.cine.hacia(q);
      if (sim.time - this.lanza > 0.052) this.sueltala();
      return;
    }
    if (this.modo === 'gavera') {
      const u = Math.min(1, this.modoT / 1.2);
      S.pos.set(0.86 - 0.14 * u, 0.94 - 0.07 * u, 0.22 + 0.1 * u);
      // Entre la chapa y la boca de la gavera.
      this.tmp.set(FIELD.gavera.c.x, FIELD.gavera.c.y + 0.02, FIELD.gavera.c.z - 0.1).lerp(q, sim.outcome ? 0.1 : 0.45);
      S.look.lerp(this.tmp, Math.min(1, dt * 9));
      this.world.cam.enfoca = this.world.chapa.pos;
      if (!sim.outcome) this.audio.lazo('zumbido_chapa', 0.7, 0.8);
      return;
    }
    if (this.modo === 'gol') return this.cuadraGol(dt);
    if (this.modo === 'pipote') return this.cuadraPipote(dt);
    if (this.afuera) {
      this.loVeVenir(dt, sim, S, this.afuera);
      return;
    }
    // Pegada detras de la chapa, un pelo arriba y a un lado.
    const cruza = this.modo === 'cruza';
    const v = this.tmp.set(c.v.x, c.v.y * 0.7, c.v.z);
    const rapida = v.length();
    // Si le pego a algo, la camara se queda donde estaba y la mira caer.
    if (cruza && !this.quieta && this.toco(sim)) {
      this.quieta = true;
      this.modoT = 0;
    }
    if (cruza && this.quieta) {
      S.look.lerp(q, Math.min(1, dt * 7));
      S.range = 6;
    } else if (rapida > 1.2 && !(sim.outcome && !cruza)) {
      v.multiplyScalar(1 / rapida);
      const llega = Math.exp(-this.modoT * 4);
      const d = (cruza ? 0.34 : 0.32) + 0.55 * llega;
      const p = this.tmp2.copy(q).addScaledVector(v, -d);
      p.y += (cruza ? 0.085 : 0.062) + 0.08 * llega;
      p.x += 0.06;
      if (!cruza) p.z = Math.min(p.z, FIELD.gavera.c.z - 0.62);
      S.pos.copy(p);
      const meta = cruza ? this.tmp2.copy(q).addScaledVector(v, 6) : this.tmp2.set(0, 0.7, 1.25);
      S.look.lerpVectors(q, meta, cruza ? 0.3 : 0.3);
      S.fov = 40;
      S.range = cruza ? 5 : 3;
      S.bokeh = cruza ? 0.5 : 0.8;
      S.lejos = 0.7;
    } else {
      // Ya pego: se queda viendo, acercandose.
      S.look.lerp(this.tmp2.set(FIELD.gavera.c.x, FIELD.gavera.c.y, FIELD.gavera.c.z), Math.min(1, dt * 5));
      S.fov += (30 - S.fov) * Math.min(1, dt * 1.6);
    }
    if (!sim.outcome || cruza) this.audio.lazo('zumbido_chapa', this.frenado ? 0.75 : 0, 0.9);
    // El palo le pasa por un lado.
    if (!cruza && !this.paso && sim.swing && sim.time - this.lanza > -0.035) {
      this.paso = true;
      this.audio.sfx('pasa_chapa', { gain: 0.9, offset: 0.35, pan: -0.3 });
    }
  }

  /**
   * El batazo visto desde afuera, para donde de noche no hay nada alumbrado detras de la raya: viene de
   * frente, con la cancha prendida atras, y le pasa por encima a la camara, que se queda viendo la fiesta.
   */
  private loVeVenir(dt: number, sim: PlaySim, S: Shot, P: THREE.Vector3): void {
    const c = sim.chapa;
    const q = this.world.chapa.pos;
    const llega = P.lengthSq() === 0;
    if (llega) {
      // En el hueco de la cerca mas cerca de donde le va a pasar, un poquito por debajo y sin meterse detras de la lona.
      const k = this.presagio?.cruce ?? { p: c.p, v: c.v };
      const z = FIELD.lines.jonron - 2.2;
      const t = (z - k.p.z) / Math.min(-4, k.v.z);
      const x = k.p.x + k.v.x * t;
      const hueco = LUGARES[this.world.lugar].deFrente!.reduce((m, h) => (Math.abs(h - x) < Math.abs(m - x) ? h : m));
      P.set(hueco, Math.max(5, Math.min(9, k.p.y + (k.v.y - 4.9 * t) * t - 0.55)), z);
    }
    // La mira va en la cancha y sube nada mas lo que haga falta para que la chapa no se salga del cuadro.
    const cap = this.tmp.copy(q).sub(P).normalize();
    const mira = this.tmp2.set(P.x * 0.25, 1.4, -13).sub(P).normalize();
    const a = mira.angleTo(cap);
    const sube = Math.min(0.62, Math.max(0, a - 0.24)) * Math.max(0, Math.min(1, (q.z - P.z - 0.3) / 1.4));
    if (a > 0.01) mira.lerp(cap, sube / a).normalize();
    mira.multiplyScalar(22).add(P);
    S.pos.set(P.x, P.y - 0.14 * Math.min(2.5, this.modoT), P.z);
    if (llega) S.look.copy(mira);
    else S.look.lerp(mira, Math.min(1, dt * 6));
    S.fov = 42;
    S.range = 40;
    S.bokeh = 0.35;
    S.lejos = 0.5;
    this.audio.lazo('zumbido_chapa', this.frenado && !sim.outcome ? 0.75 : 0, 0.9);
  }

  /** La camara vuelve a ser del juego. */
  private sueltala(): void {
    const f = this.suelta;
    this.suelta = null;
    this.modo = null;
    this.toma = null;
    this.barras(false);
    this.audio.lazo('zumbido_chapa', 0);
    f?.();
  }

  private corazon(dt: number, sim: PlaySim | null, fase: string): void {
    if (!this.late || fase === 'muestra' || fase === 'final' || fase === 'menu') return;
    if (sim?.contact) return;
    this.latidoEn -= dt;
    if (this.latidoEn > 0) return;
    // Con la chapa en el aire se acelera.
    const vuela = sim?.phase === 'vuelo';
    this.latidoEn = (vuela ? 0.5 : 0.98) - 0.3 * this.v * (vuela ? 0.4 : 1);
    this.audio.sfx('latido', { gain: 0.45 + 0.5 * this.v });
    this.gfx.cine.latido.value = 0.35 + 0.5 * this.v;
  }

  // ------------------------------------------------------------ cierre

  /** Cuanto se tarda de mas el golpe por ir en camara lenta, en segundos de reloj. */
  get demora(): number {
    let s = 0;
    for (const k of this.tramos) if (k.a < 0) s += (Math.min(0, k.b) - k.a) * (1 / k.v - 1);
    return Math.min(1.2, s);
  }

  /** Se canto la jugada: de aqui en adelante manda el juego. Dice si la camara estaba metida en la jugada. */
  canta(fin: boolean): boolean {
    const encima = !!this.modo && this.modo !== 'cara';
    this.late = false;
    this.ui.momento('');
    if (encima) this.sueltaCallado();
    if (this.frenado) this.sale();
    this.escena = null;
    this.tramos = [];
    if (fin) {
      this.rato = 1.15;
      this.ratoV = 0.34;
      this.gfx.post.flash.value = 0.5;
      this.audio.sfx('cine_golpe', { gain: 1 });
      this.audio.sfx('gente_grito', { gain: 1, delay: 0.1 });
    }
    return encima;
  }

  private sueltaCallado(): void {
    this.world.fx.estela = 1;
    this.suelta = null;
    this.modo = null;
    this.toma = null;
    this.barras(false);
    this.audio.lazo('zumbido_chapa', 0);
  }

  /** Otra camara se metio (el pozo reventando): esta se aparta. */
  quitate(): void {
    this.sueltaCallado();
    this.sefue = true;
    this.escena = null;
    if (this.frenado) this.sale();
  }

  /** Todo como si nada: otro pitcheo, el menu, un corte. */
  apaga(): void {
    if (this.modo || this.toma) this.sueltaCallado();
    this.world.fx.barrido = 1;
    this.barras(false);
    this.cola.length = 0;
    this.escena = null;
    this.presagio = null;
    this.tramos = [];
    this.rato = 0;
    this.sefue = false;
    this.late = false;
    this.suelta = null;
    this.ui.momento('');
    if (this.frenado) this.sale();
    this.audio.lazo('zumbido_chapa', 0);
    this.gfx.cine.pon({ frio: 0, prisma: 0, radial: 0 });
  }

  private barras(on: boolean): void {
    if (on === this.franjas) return;
    this.franjas = on;
    this.ui.cine(on);
  }

  /** Para las pruebas. */
  get estado(): { v: number; texto: string; escena: string | null; modo: string | null; frenado: boolean } {
    return { v: this.v, texto: this.texto, escena: this.escena, modo: this.modo, frenado: this.frenado };
  }
}
