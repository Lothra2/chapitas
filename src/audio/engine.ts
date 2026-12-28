// Sonido. Lee el manifiesto, carga cada archivo la primera vez que hace falta
// y mezcla: musica, efectos, narrador, gente y ambiente. El narrador y la gente
// van por canales aparte, asi alguien puede gritar mientras cantan el ponche.
// Todo lo que pasa en la calle rebota en las paredes con el mismo eco.

import { deBase64, empacado } from '../core/binario';
import { Cancion, emisoraValida } from './rocola';

export interface PlayOpts {
  gain?: number;
  rate?: number;
  /** -1 izquierda .. 1 derecha */
  pan?: number;
  delay?: number;
  /** Desde que segundo del archivo arranca. */
  offset?: number;
  /** Cuanto eco de calle lleva, 0..1. */
  wet?: number;
  /** Una de las tomas en particular, no la que toque. */
  variante?: number;
}

interface Entry {
  file?: string;
  variants?: string[];
  gain?: number;
  speaker?: string;
  speakers?: string[];
  text?: string;
  event?: string;
  loop?: { start: number; end: number };
  duration?: number;
  cue?: number;
  radioFilter?: { highpass: number; lowpass: number };
  bpm?: number;
  /** El segundo de cada golpe. Si no viene, se cuenta con el bpm. */
  golpes?: number[];
  /** Es una cancion de la rocola: se oye entera una vez, no en bucle. */
  cancion?: { titulo: string; quien: string; genero: string; emisora: string; n?: number };
}

interface Manifest {
  music: Record<string, Entry>;
  sfx: Record<string, Entry>;
  voices: Record<string, Entry>;
  ambience: Record<string, Entry>;
}

interface VoiceItem {
  file: string;
  speaker: string;
  gain: number;
  texto: string;
}

/** Lo ultimo que grito alguien de la calle. */
export interface Grito {
  texto: string;
  /** La voz que se oye. */
  speaker: string;
  /** De parte de quien, si se sabe: el nombre del jugador. */
  de: string;
  dura: number;
}

interface Pedido {
  key: string;
  take: VoiceItem;
  de: string;
  gain: number;
  vence: number;
  resolve: (s: string | null) => void;
}

/** Un canal de voz: dentro de el nadie se pisa. */
interface Canal {
  bus: GainNode;
  cola: Pedido[];
  hasta: number;
  andando: boolean;
}

type Lane = 'narrador' | 'gente';

/** Algo que suena en bucle, con lo que hace falta para saber por donde va. */
interface Sonando {
  name: string;
  src: AudioBufferSourceNode;
  gain: GainNode;
  /** Instante del contexto en que arranco y desde que segundo del archivo. */
  t0: number;
  desde: number;
}

/** Las canciones de aqui en adelante son estreno: van de primeras en la rocola. */
const YA_OIDAS = 10;

/** Donde esta el golpe dentro de cada archivo, para que caiga a tiempo. */
const PICO: Record<string, number> = { swing: 0.11, swing_fuerte: 0.15, lanzamiento: 0.09, lento_sale: 0.45, pasa_chapa: 0.5, barrido: 0.35 };
/** Tramo util de los que empiezan callados. */
const DESDE: Record<string, number> = { alarma_carro: 0.5 };
/** Cuanto eco lleva cada familia si nadie dice otra cosa. */
const ECO: [RegExp, number][] = [
  [/^ui_/, 0],
  [/^(hit_clean|chapa_techo|chapa_carro|alarma)/, 0.5],
  [/^(hit|chapa|palo|zapatos|palma)/, 0.34],
  [/^(atrapada|fildeada)/, 0.26],
  [/^(swing|lanzamiento)/, 0.12],
  [/^poder_/, 0.4],
  [/^gente_/, 0.3],
];
/** Lo que no pasa en la calle sino en la pelicula: se oye limpio aunque el tiempo este frenado. */
const DE_CINE = /^(latido|lento_|cine_|barrido|ui_|zumbido|pasa_chapa|chapa_gira)/;

export class AudioEngine {
  private ctx: AudioContext | null = null;
  private base = '';
  private man: Manifest = { music: {}, sfx: {}, voices: {}, ambience: {} };
  private buffers = new Map<string, Promise<AudioBuffer | null>>();
  /** Los que todavia se estan bajando o decodificando. */
  private enCamino = new Set<string>();
  private master!: GainNode;
  private musicBus!: GainNode;
  private musicDuck!: GainNode;
  private musicFilter!: BiquadFilterNode;
  private sfxBus!: GainNode;
  private ambBus!: GainNode;
  private radioBus!: GainNode;
  /** La musica sale de frente o por las cornetas del carro. */
  private frente!: GainNode;
  private cornetas!: GainNode;
  private enElCarro = false;
  private radioPan: StereoPannerNode | null = null;
  private eco!: GainNode;
  /** Todo lo que suena en la calle pasa por aqui: con el tiempo frenado se oye como debajo del agua. */
  private calle!: BiquadFilterNode;
  /** La musica se hunde con el tiempo. */
  private musicLento!: GainNode;
  /** Los sonidos de la pelicula. */
  private cine!: GainNode;
  private lentoV = 0;
  /** Los que suenan en bucle mientras alguien los pida. */
  private lazos = new Map<string, { src: AudioBufferSourceNode; g: GainNode; p: StereoPannerNode | null }>();
  private pidiendo = new Map<string, { gain: number; rate: number; pan: number }>();
  private gentePan: StereoPannerNode | null = null;
  private analyser!: AnalyserNode;
  private anaBuf: Uint8Array<ArrayBuffer> = new Uint8Array(256);
  private vol = { music: 0.7, sfx: 0.9, voices: 1 };
  private bags = new Map<string, number[]>();
  private voiceIndex = new Map<string, VoiceItem[]>();
  private lanes!: Record<Lane, Canal>;
  private curMusic: Sonando | null = null;
  private wantMusic: string | null = null;
  /** Desde que segundo tiene que arrancar lo que espera por el primer toque. */
  private wantDesde: number | undefined;
  /** La cancion en pausa: se queda decodificada para que vuelva al instante. */
  private enPausa: string | null = null;
  /** Una cancion llego al final sola. */
  alTerminar: ((name: string) => void) | null = null;
  /** Una cancion acaba de arrancar, y desde que segundo. */
  alEmpezar: ((name: string, desde: number) => void) | null = null;
  /** Las ultimas canciones bajadas, sin decodificar: pesan poco y volver a una no gasta datos. */
  private bajadas = new Map<string, Promise<ArrayBuffer | null>>();
  private curAmb: Sonando | null = null;
  private wantAmb: string | null = null;
  private curRadio: Sonando | null = null;
  private wantRadio = false;
  /** El jugador se fue a otra cosa: aqui no suena nada. */
  private fuera = false;
  /** El aparato de sonido quedo muerto. El proximo toque arma uno nuevo. */
  private muerto = false;
  /** Para vigilar que el reloj del sonido camine de verdad. */
  private reloj = { t: -1, ms: 0, reintento: 0 };
  private duckHasta = 0;
  private duckNivel = 1;
  private tensionV = 0;
  /** Quien esta gritando ahora y que tan fuerte, para la boca. */
  speaker = '';
  /** Que grito y de parte de quien. Es otro objeto cada vez. */
  dijo: Grito | null = null;
  level = 0;
  ready = false;
  unlocked = false;

  async init(base: string): Promise<void> {
    this.base = `${base}assets/audio/`;
    try {
      const r = await fetch(this.base + 'manifest.json', { cache: 'no-cache' });
      if (r.ok && !(r.headers.get('content-type') ?? '').includes('text/html')) {
        const j = await r.json();
        this.man = { music: j.music ?? {}, sfx: j.sfx ?? {}, voices: j.voices ?? {}, ambience: j.ambience ?? {} };
      }
    } catch {
      /* sin sonido se juega igual */
    }
    this.indexVoices();
    // En la pagina publicada los sonidos cortos vienen juntos: baja uno solo y ya estan todos.
    if (empacado) this.banco = fetch(this.base + 'cortos.json', { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    this.ready = true;
  }

  private banco: Promise<Record<string, string> | null> | null = null;

  private indexVoices(): void {
    const v = this.man.voices;
    for (const k of Object.keys(v)) {
      const e = v[k];
      const event = e.event ?? k;
      const sp = e.speaker ?? '';
      const files = e.variants && e.variants.length ? e.variants : e.file ? [e.file] : [];
      const list = this.voiceIndex.get(event) ?? [];
      files.forEach((f, i) => list.push({ file: f, speaker: e.speakers?.[i] ?? sp, gain: e.gain ?? 1, texto: e.text ?? '' }));
      this.voiceIndex.set(event, list);
    }
  }

  /**
   * Hay que llamarlo desde un toque: el navegador no deja sonar antes. `firme`
   * dice que el toque ya se solto. En iPhone solo ese cuenta como permiso, el de
   * apoyar el dedo no, y por eso al volver de otra app no arrancaba nada.
   */
  unlock(firme = true): void {
    try {
      if (!this.ctx) this.armar(this.nuevo()!);
      else if (this.muerto && firme) this.renace();
      const ctx = this.ctx!;
      if (ctx.state !== 'running') void ctx.resume().catch(() => {});
      this.unlocked = true;
      if (this.wantMusic && !this.curMusic && !this.amarrada) {
        const n = this.wantMusic;
        this.wantMusic = null;
        void this.music(n, 1.2, this.wantDesde);
      }
      if (this.wantAmb && !this.curAmb) void this.ambience(this.wantAmb);
    } catch {
      /* nada */
    }
  }

  private nuevo(): AudioContext | null {
    const AC = window.AudioContext ?? (window as any).webkitAudioContext;
    if (!AC) return null;
    // En iPhone, que suene aunque este en silencio: el volumen se baja en ajustes.
    try {
      const ses = (navigator as any).audioSession;
      if (ses) ses.type = 'playback';
    } catch {
      /* solo Safari lo tiene */
    }
    return new AC({ latencyHint: 'interactive' });
  }

  /**
   * El telefono le quito el sonido a la pagina (otra app, una llamada, la pantalla
   * apagada) y ese aparato no siempre revive. Se arma otro y todo sigue por donde
   * iba. Los audios ya decodificados sirven igual.
   */
  private renace(): void {
    const viejo = this.ctx;
    const otro = this.nuevo();
    if (!viejo || !otro) return;
    const m = this.curMusic;
    const a = this.curAmb;
    const r = this.curRadio;
    const pos = { m: m ? this.vaPor(m) : 0, a: a ? this.vaPor(a) : 0, r: r ? this.vaPor(r) : 0 };
    const music = m?.name ?? this.wantMusic;
    this.curMusic = this.curAmb = this.curRadio = null;
    this.wantMusic = null;
    for (const c of [this.lanes.narrador, this.lanes.gente]) for (const p of c.cola.splice(0)) p.resolve(null);
    // Lo que el aparato viejo tenia a medio decodificar puede no llegar nunca.
    for (const f of this.enCamino) this.buffers.delete(f);
    this.enCamino.clear();
    this.duckHasta = 0;
    this.speaker = '';
    this.armar(otro);
    this.muerto = false;
    this.musicFilter.frequency.value = this.brillo();
    void viejo.close().catch(() => {});
    if (music) void this.music(music, 0.5, pos.m);
    if (this.wantAmb) void this.ambience(this.wantAmb, 1, pos.a);
    if (this.wantRadio) void this.radio(true, 0.8, pos.r);
  }

  /** Por que segundo del archivo va algo que suena en bucle. */
  private vaPor(s: Sonando): number {
    const t = s.desde + Math.max(0, this.ctx!.currentTime - s.t0);
    if (!s.src.loop) return Math.min(t, s.src.buffer?.duration ?? t);
    const a = s.src.loopStart;
    const b = s.src.loopEnd || s.src.buffer?.duration || 0;
    return b > a && t > b ? a + ((t - a) % (b - a)) : t;
  }

  /** Se fue a otra app o apago la pantalla. */
  salir(): void {
    if (this.fuera) return;
    this.fuera = true;
    void this.ctx?.suspend().catch(() => {});
  }

  /** Volvio. Se intenta seguir de una vez, y si el telefono no deja, el proximo toque lo arregla. */
  volver(): void {
    if (!this.fuera) return;
    this.fuera = false;
    if (!this.ctx) return;
    // En Apple el aparato viejo puede decir que suena y estar mudo: mejor uno nuevo.
    this.muerto = this.apple;
    this.reloj = { t: -1, ms: performance.now(), reintento: performance.now() };
    void this.ctx.resume().catch(() => {});
  }

  private readonly apple = /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

  /** El reloj del sonido tiene que caminar. Si se para, algo le quito el aparato a la pagina. */
  private vigila(): void {
    const ctx = this.ctx;
    if (!ctx || this.fuera) return;
    const ms = performance.now();
    const r = this.reloj;
    if (ctx.currentTime !== r.t) {
      r.t = ctx.currentTime;
      r.ms = ms;
      return;
    }
    if (ms - r.ms < 900) return;
    this.muerto = true;
    if (ms - r.reintento > 1500) {
      r.reintento = ms;
      void ctx.resume().catch(() => {});
    }
  }

  private armar(ctx: AudioContext): void {
    this.ctx = ctx;
    const gain = (v = 1) => {
      const g = ctx.createGain();
      g.gain.value = v;
      return g;
    };
    const pan = () => (ctx.createStereoPanner ? ctx.createStereoPanner() : null);
    this.master = gain();
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -9;
    comp.ratio.value = 3;
    comp.attack.value = 0.004;
    comp.release.value = 0.18;
    // Con el jonron suena todo a la vez: el ultimo tope evita que la corneta truene.
    const tope = ctx.createDynamicsCompressor();
    tope.threshold.value = -3;
    tope.knee.value = 0;
    tope.ratio.value = 20;
    tope.attack.value = 0.001;
    tope.release.value = 0.08;
    // El navegador le devuelve por su cuenta casi 2 dB a lo que comprime.
    this.master.connect(comp).connect(tope).connect(gain(0.82)).connect(ctx.destination);

    this.musicBus = gain();
    this.musicDuck = gain();
    this.musicFilter = ctx.createBiquadFilter();
    this.musicFilter.type = 'lowpass';
    this.musicFilter.frequency.value = 20000;
    this.musicFilter.Q.value = 0.6;
    this.frente = gain(this.enElCarro ? 0 : 1);
    this.musicLento = gain();
    this.musicBus.connect(this.musicFilter).connect(this.musicLento).connect(this.musicDuck).connect(this.frente).connect(this.master);
    this.calle = ctx.createBiquadFilter();
    this.calle.type = 'lowpass';
    this.calle.frequency.value = 20000;
    this.calle.Q.value = 0.8;
    this.calle.connect(this.master);
    this.cine = gain();
    this.cine.connect(this.master);
    this.lazos.clear();
    this.pidiendo.clear();
    this.lentoV = 0;

    // El eco: las dos aceras, la fachada del fondo y la cola corta del callejon.
    const conv = ctx.createConvolver();
    conv.normalize = false;
    conv.buffer = this.callejon(ctx);
    this.eco = gain();
    this.eco.connect(conv).connect(this.calle);

    this.sfxBus = gain();
    this.sfxBus.connect(this.calle);
    this.ambBus = gain();
    this.ambBus.connect(this.calle);

    // La changa del carro: suena por parlante, no por estudio.
    this.radioBus = gain();
    const f = this.man.music['radio_changa']?.radioFilter ?? { highpass: 280, lowpass: 3400 };
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = f.highpass;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = f.lowpass;
    this.radioPan = pan();
    const r1 = this.radioBus.connect(hp).connect(lp);
    (this.radioPan ? r1.connect(this.radioPan) : r1).connect(this.calle);
    const envR = gain(0.3);
    lp.connect(envR).connect(this.eco);
    // La cancion por el carro: cornetas grandes en la maleta, con bajo y sin brillo.
    this.cornetas = gain(this.enElCarro ? 1 : 0);
    const caja = ctx.createBiquadFilter();
    caja.type = 'highpass';
    caja.frequency.value = 95;
    const bajo = ctx.createBiquadFilter();
    bajo.type = 'peaking';
    bajo.frequency.value = 150;
    bajo.Q.value = 0.9;
    bajo.gain.value = 5;
    const tapa = ctx.createBiquadFilter();
    tapa.type = 'lowpass';
    tapa.frequency.value = 2900;
    const c1 = this.musicDuck.connect(this.cornetas).connect(caja).connect(bajo).connect(tapa);
    (this.radioPan ? c1.connect(this.radioPan) : c1).connect(this.calle);
    const envC = gain(0.4);
    tapa.connect(envC).connect(this.eco);

    const canal = (): Canal => ({ bus: gain(), cola: [], hasta: 0, andando: false });
    this.lanes = { narrador: canal(), gente: canal() };
    this.lanes.narrador.bus.connect(this.master);
    this.analyser = ctx.createAnalyser();
    this.analyser.fftSize = 256;
    const gb = this.lanes.gente.bus;
    gb.connect(this.analyser);
    this.gentePan = pan();
    (this.gentePan ? gb.connect(this.gentePan) : gb).connect(this.calle);
    const envG = gain(0.45);
    gb.connect(envG).connect(this.eco);
    this.applyVolumes();
  }

  /** Respuesta al impulso de una calle angosta, hecha a mano. */
  private callejon(ctx: AudioContext): AudioBuffer {
    const sr = ctx.sampleRate;
    const n = Math.floor(sr * 0.85);
    const buf = ctx.createBuffer(2, n, sr);
    let seed = 7;
    const rnd = () => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    };
    // [retardo ms, fuerza izquierda, fuerza derecha]
    const rebotes = [
      [11, 0.5, 0.12],
      [17, 0.14, 0.46],
      [27, 0.3, 0.2],
      [34, 0.16, 0.28],
      [49, 0.2, 0.12],
      [66, 0.1, 0.18],
      [97, 0.15, 0.13],
      [131, 0.07, 0.1],
    ];
    for (let ch = 0; ch < 2; ch++) {
      const d = buf.getChannelData(ch);
      for (const r of rebotes) {
        const i0 = Math.floor((r[0] / 1000) * sr);
        const w = Math.max(2, Math.floor(sr * 0.0004));
        for (let i = 0; i < w; i++) d[i0 + i] += (r[1 + ch] / w) * 2.2 * (1 - i / w);
      }
      // La cola: ruido que se apaga y se oscurece.
      let lp = 0;
      for (let i = 0; i < n; i++) {
        const t = i / sr;
        const k = 0.42 * Math.exp(-t * 2.2);
        lp += ((rnd() * 2 - 1) - lp) * k;
        d[i] += lp * 0.05 * Math.min(1, t / 0.03) * Math.exp(-t * 6.2);
      }
    }
    return buf;
  }

  setVolumes(music: number, sfx: number, voices: number): void {
    this.vol = { music, sfx, voices };
    this.applyVolumes();
  }

  private applyVolumes(): void {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    const v = this.vol;
    this.musicBus.gain.setTargetAtTime(v.music * 0.62, t, 0.05);
    this.radioBus.gain.setTargetAtTime(v.music * 0.8, t, 0.05);
    this.sfxBus.gain.setTargetAtTime(v.sfx, t, 0.05);
    this.cine.gain.setTargetAtTime(v.sfx, t, 0.05);
    this.eco.gain.setTargetAtTime(Math.max(v.sfx, v.voices), t, 0.05);
    this.ambBus.gain.setTargetAtTime(v.sfx * 0.55, t, 0.05);
    this.lanes.narrador.bus.gain.setTargetAtTime(v.voices * 1.1, t, 0.05);
    this.lanes.gente.bus.gain.setTargetAtTime(v.voices, t, 0.05);
  }

  private load(file: string, guarda = false): Promise<AudioBuffer | null> {
    let p = this.buffers.get(file);
    if (!p) {
      p = (async () => {
        if (!this.ctx) return null;
        try {
          const junto = (await this.banco)?.[file];
          if (junto) return await this.ctx.decodeAudioData(deBase64(junto));
          if (guarda) {
            const ab = await this.baja(file);
            // Decodificar se come los datos: se le da una copia.
            return ab ? await this.ctx.decodeAudioData(ab.slice(0)) : null;
          }
          const r = await fetch(this.base + file);
          return r.ok ? await this.ctx.decodeAudioData(await r.arrayBuffer()) : null;
        } catch {
          return null;
        }
      })();
      this.buffers.set(file, p);
      this.enCamino.add(file);
      void p.then((b) => {
        if (this.buffers.get(file) !== p) return;
        this.enCamino.delete(file);
        // Un fallo de red no condena el sonido para siempre.
        if (!b) this.buffers.delete(file);
      });
    }
    return p;
  }

  private baja(file: string): Promise<ArrayBuffer | null> {
    let p = this.bajadas.get(file);
    if (p) this.bajadas.delete(file);
    else {
      p = fetch(this.base + file)
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .catch(() => null);
      const esta = p;
      void p.then((b) => !b && this.bajadas.get(file) === esta && this.bajadas.delete(file));
    }
    this.bajadas.set(file, p);
    // La que suena, la que viene, la tension y la de antes.
    while (this.bajadas.size > 4) this.bajadas.delete(this.bajadas.keys().next().value!);
    return p;
  }

  /** Va bajando una cancion para que la proxima entre sin espera. */
  adelanta(name: string): void {
    const file = this.man.music[name]?.file;
    if (this.ctx && file && !this.bajadas.has(file)) void this.baja(file);
  }

  /** Las canciones de la rocola que trae el manifiesto. */
  canciones(): Cancion[] {
    return Object.entries(this.man.music)
      .flatMap(([id, e]) => (e.cancion ? [{ ...e.cancion, id, emisora: emisoraValida(e.cancion.emisora), estreno: (e.cancion.n ?? 0) >= YA_OIDAS }] : []))
      .sort((a, b) => Number(b.estreno) - Number(a.estreno) || (a.n ?? 99) - (b.n ?? 99));
  }

  /** Por que segundo va una cancion, 0 si no esta sonando. */
  vaLaMusica(name: string): number {
    return this.ctx && this.curMusic?.name === name ? this.vaPor(this.curMusic) : 0;
  }

  /** Pidieron una cancion y todavia no arranca: se esta bajando o decodificando. */
  get leyendo(): boolean {
    return !!this.ctx && !!this.wantMusic && this.curMusic?.name !== this.wantMusic;
  }

  /**
   * Por que golpe va lo que se esta oyendo, con decimales, a paso de cuerpo: si la
   * cancion va muy rapida se cuenta cada dos. null si no hay nada que bailar.
   */
  golpe(): number | null {
    const s = this.curMusic ?? this.curRadio;
    if (!this.ctx || !s || !this.vol.music || s.name === 'tension') return null;
    const e = this.man.music[s.name];
    if (!e?.bpm) return null;
    const t = this.vaPor(s) - ((this.ctx as any).outputLatency || this.ctx.baseLatency || 0);
    const g = e.golpes;
    let n: number;
    if (g && g.length > 8) {
      let i = Math.max(0, Math.min(g.length - 2, Math.floor((t - g[0]) * (e.bpm / 60))));
      while (i > 0 && g[i] > t) i--;
      while (i < g.length - 2 && g[i + 1] <= t) i++;
      n = i + (t - g[i]) / (g[i + 1] - g[i]);
    } else n = (t - (e.loop?.start ?? 0)) * (e.bpm / 60);
    return e.bpm > 125 ? n / 2 : n;
  }

  /** La musica se va a las cornetas del carro o vuelve de frente. */
  porElCarro(on: boolean): void {
    if (this.enElCarro === on) return;
    this.enElCarro = on;
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.frente.gain.setTargetAtTime(on ? 0 : 1, t, on ? 0.25 : 0.4);
    this.cornetas.gain.setTargetAtTime(on ? 1 : 0, t, on ? 0.25 : 0.4);
  }

  /** La chapa cayo adentro de una maleta: al equipo se le va el sonido, carraspea y vuelve. */
  seCorta(seg: number): void {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    const v = this.vol.music * 0.8;
    this.duck(0, seg, 0.02);
    const g = this.radioBus.gain;
    g.cancelScheduledValues(t);
    g.setTargetAtTime(0, t, 0.008);
    g.setValueAtTime(v * 0.6, t + seg - 0.24);
    g.setValueAtTime(0, t + seg - 0.16);
    g.setTargetAtTime(v, t + seg, 0.02);
  }

  /** Carga por adelantado para que el primer golpe no llegue tarde. */
  preload(sfx: string[], voices: string[] = [], stings: string[] = []): void {
    if (!this.ctx) return;
    const files: string[] = [];
    for (const n of sfx) {
      const e = this.man.sfx[n];
      if (e) files.push(...(e.variants ?? (e.file ? [e.file] : [])));
    }
    for (const v of voices) for (const t of this.voiceIndex.get(v) ?? []) files.push(t.file);
    for (const s of stings) {
      const e = this.man.music[s];
      if (e?.file) files.push(e.file);
    }
    // De a cuatro, para no ahogar la red del telefono.
    let i = 0;
    const next = (): void => {
      const f = files[i++];
      if (f) void this.load(f).then(next);
    };
    for (let k = 0; k < 4; k++) next();
  }

  private pick(key: string, n: number): number {
    if (n <= 1) return 0;
    let bag = this.bags.get(key);
    if (!bag || bag.length === 0) {
      bag = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [bag[i], bag[j]] = [bag[j], bag[i]];
      }
      this.bags.set(key, bag);
    }
    return bag.pop()!;
  }

  /** La musica que puede tener puesta un carro en la calle. */
  get discosDeCarro(): string[] {
    return Object.keys(this.man.sfx).filter((n) => n.startsWith('carro_'));
  }

  has(name: string): boolean {
    return !!this.man.sfx[name];
  }

  hasVoice(key: string): boolean {
    return (this.voiceIndex.get(key)?.length ?? 0) > 0;
  }

  /** Segundos desde que arranca el archivo hasta su golpe. */
  pico(name: string): number {
    return PICO[name] ?? 0;
  }

  sfx(name: string, o: PlayOpts = {}): void {
    const ctx = this.ctx;
    const e = this.man.sfx[name];
    if (!ctx || !e) return;
    const files = e.variants && e.variants.length ? e.variants : e.file ? [e.file] : [];
    if (!files.length) return;
    const file = files[o.variante ?? -1] ?? files[this.pick('s:' + name, files.length)];
    const when = ctx.currentTime + (o.delay ?? 0);
    const wet = o.wet ?? ECO.find(([re]) => re.test(name))?.[1] ?? 0.2;
    void this.load(file).then((buf) => {
      if (!buf || this.ctx !== ctx) return;
      // Si tardo en bajar y ya paso el momento, mejor callado que tarde.
      const atraso = ctx.currentTime - when;
      if (atraso > 0.18) return;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = (o.rate ?? 1) * (0.97 + Math.random() * 0.06);
      const g = ctx.createGain();
      g.gain.value = (e.gain ?? 1) * (o.gain ?? 1);
      let node: AudioNode = src.connect(g);
      if (o.pan !== undefined && ctx.createStereoPanner) {
        const p = ctx.createStereoPanner();
        p.pan.value = Math.max(-1, Math.min(1, o.pan));
        node = node.connect(p);
      }
      const cine = DE_CINE.test(name);
      node.connect(cine ? this.cine : this.sfxBus);
      if (wet > 0 && !cine) {
        const s = ctx.createGain();
        s.gain.value = wet;
        node.connect(s).connect(this.eco);
      }
      src.start(Math.max(when, ctx.currentTime), o.offset ?? DESDE[name] ?? 0);
    });
  }

  /**
   * Un sonido que se queda mientras lo pidan, como el zumbido de la chapa girando.
   * En cero se apaga solo.
   */
  lazo(name: string, gain: number, rate = 1, pan = 0): void {
    const ctx = this.ctx;
    const e = this.man.sfx[name];
    if (!ctx || !e) return;
    const file = e.file ?? e.variants?.[0];
    if (!file) return;
    const l = this.lazos.get(name);
    const t = ctx.currentTime;
    // La musica de un carro pesa: al apagarlo se suelta, y el proximo juego trae otros discos.
    const pesa = name.startsWith('carro_');
    if (l) {
      l.g.gain.setTargetAtTime((e.gain ?? 1) * gain, t, 0.05);
      l.src.playbackRate.setTargetAtTime(rate, t, 0.05);
      l.p?.pan.setTargetAtTime(Math.max(-1, Math.min(1, pan)), t, 0.05);
      if (gain <= 0) {
        this.lazos.delete(name);
        this.parar(l.src, 400);
        if (pesa) this.buffers.delete(file);
      }
      return;
    }
    const ya = this.pidiendo.has(name);
    if (gain <= 0) {
      this.pidiendo.delete(name);
      return;
    }
    this.pidiendo.set(name, { gain, rate, pan });
    if (ya) return;
    void this.load(file).then((buf) => {
      const q = this.pidiendo.get(name);
      this.pidiendo.delete(name);
      if (!q && pesa && !this.lazos.has(name)) this.buffers.delete(file);
      if (!buf || !q || this.ctx !== ctx) return;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      if (e.loop) {
        src.loopStart = e.loop.start;
        src.loopEnd = e.loop.end;
      }
      src.playbackRate.value = q.rate;
      const g = ctx.createGain();
      g.gain.value = 0;
      g.gain.setTargetAtTime((e.gain ?? 1) * q.gain, ctx.currentTime, 0.05);
      const p = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
      if (p) p.pan.value = Math.max(-1, Math.min(1, q.pan));
      const n = src.connect(g);
      (p ? n.connect(p) : n).connect(DE_CINE.test(name) ? this.cine : this.sfxBus);
      src.start();
      this.lazos.set(name, { src, g, p });
    });
  }

  /** El tiempo se frena: la calle se oye por debajo del agua y la musica se hunde. 0 es normal, 1 casi parado. */
  lento(k: number): void {
    if (!this.ctx || Math.abs(k - this.lentoV) < 0.02) return;
    const sube = k > this.lentoV;
    this.lentoV = k < 0.02 ? 0 : k;
    const t = this.ctx.currentTime;
    const c = sube ? 0.05 : 0.11;
    this.calle.frequency.setTargetAtTime(20000 * Math.pow(0.024, this.lentoV), t, c);
    this.musicLento.gain.setTargetAtTime(1 - 0.72 * this.lentoV, t, c);
    this.musicFilter.frequency.setTargetAtTime(this.brillo(), t, c);
  }

  /** Baja la musica un rato. Si ya estaba mas abajo, manda la mas honda. */
  private duck(nivel: number, dur: number, vuelve: number): void {
    const ctx = this.ctx!;
    const t = ctx.currentTime;
    if (t < this.duckHasta) nivel = Math.min(nivel, this.duckNivel);
    this.duckNivel = nivel;
    this.duckHasta = Math.max(this.duckHasta, t + dur);
    const g = this.musicDuck.gain;
    g.cancelScheduledValues(t);
    g.setTargetAtTime(nivel, t, 0.045);
    g.setTargetAtTime(1, this.duckHasta, vuelve);
  }

  /**
   * Encola una voz. Devuelve quien la dijo. El narrador y la gente no se
   * estorban, pero dentro de cada canal se espera turno, y lo que espera
   * demasiado se bota: un grito viejo no sirve.
   */
  voice(key: string, o: { speaker?: string; de?: string; gain?: number; urgent?: boolean; espera?: number } = {}): Promise<string | null> {
    return new Promise((resolve) => {
      const all = this.voiceIndex.get(key) ?? [];
      if (!this.ctx || !all.length) return resolve(null);
      let list = all;
      if (o.speaker) {
        const suyas = all.filter((v) => v.speaker === o.speaker);
        // Si pidieron a uno de la calle y no la tiene, que la diga otro de la calle.
        list = suyas.length ? suyas : o.speaker === 'narrador' ? all : all.filter((v) => v.speaker !== 'narrador');
        if (!list.length) list = all;
      }
      const take = list[this.pick('v:' + key + ':' + (o.speaker ?? ''), list.length)];
      const lane = this.lanes[take.speaker === 'narrador' ? 'narrador' : 'gente'];
      if (lane.cola.length >= 2 && !o.urgent) return resolve(null);
      const p: Pedido = { key, take, de: o.de ?? '', gain: o.gain ?? 1, vence: this.ctx.currentTime + (o.espera ?? 1.6), resolve };
      if (o.urgent) lane.cola.unshift(p);
      else lane.cola.push(p);
      void this.pump(lane);
    });
  }

  private async pump(lane: Canal): Promise<void> {
    if (lane.andando) return;
    lane.andando = true;
    const ctx = this.ctx!;
    const gente = lane === this.lanes.gente;
    while (lane.cola.length && this.ctx === ctx) {
      const it = lane.cola.shift()!;
      const buf = await this.load(it.take.file);
      const wait = lane.hasta - ctx.currentTime;
      if (wait > 0) await new Promise((r) => setTimeout(r, wait * 1000));
      if (!buf || this.ctx !== ctx || ctx.currentTime > it.vence) {
        it.resolve(null);
        continue;
      }
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const g = ctx.createGain();
      // La gente se aparta un poco si el narrador esta hablando.
      const cede = gente && ctx.currentTime < this.lanes.narrador.hasta ? 0.62 : 1;
      g.gain.value = it.take.gain * it.gain * cede;
      src.connect(g).connect(lane.bus);
      const t = ctx.currentTime;
      src.start(t);
      lane.hasta = t + buf.duration + 0.08;
      if (gente) {
        this.speaker = it.take.speaker;
        this.dijo = { texto: it.take.texto, speaker: it.take.speaker, de: it.de, dura: buf.duration };
      }
      this.duck(gente ? 0.62 : 0.5, buf.duration, 0.25);
      it.resolve(it.take.speaker);
      await new Promise((r) => setTimeout(r, buf.duration * 1000 + 60));
      if (gente && lane.cola.length === 0) this.speaker = '';
    }
    lane.andando = false;
  }

  /** Cambia la musica con fundido. null la apaga. */
  async music(name: string | null, fade = 1.2, desde?: number, pausa = false): Promise<void> {
    const ctx = this.ctx;
    if (!ctx) {
      this.wantMusic = name;
      this.wantDesde = desde;
      return;
    }
    if (this.enPausa && name && this.man.music[name]?.file !== this.enPausa) {
      this.buffers.delete(this.enPausa);
      this.enPausa = null;
    }
    if (this.curMusic?.name === name || (this.wantMusic === name && name)) return;
    this.wantMusic = name;
    const old = this.curMusic;
    this.curMusic = null;
    if (old) {
      const t = ctx.currentTime;
      old.gain.gain.cancelScheduledValues(t);
      old.gain.gain.setTargetAtTime(0, t, fade / 3);
      this.parar(old.src, fade * 1500);
      // Suelta el audio decodificado de la pista vieja: son decenas de megas.
      const e = this.man.music[old.name];
      if (e?.file && pausa) this.enPausa = e.file;
      else if (e?.file && old.name !== name) this.buffers.delete(e.file);
    }
    if (!name) return;
    const e = this.man.music[name];
    if (!e?.file) return;
    const buf = await this.load(e.file, true);
    if (this.ctx !== ctx || this.wantMusic !== name || this.curMusic) {
      // Ya pidieron otra: la que llego tarde no se queda ocupando memoria.
      const va = this.curMusic as Sonando | null;
      if (this.wantMusic !== name && va?.name !== name) this.buffers.delete(e.file);
      return;
    }
    if (!buf) {
      // No llego: que se pueda volver a pedir.
      this.wantMusic = null;
      return;
    }
    this.enPausa = null;
    this.arranca(name, buf, e, fade, desde);
  }

  /** Viene en camino un tema amarrado a un segundo exacto: nadie mas lo arranca. */
  private amarrada = false;

  /**
   * Un tema amarrado a un instante: el segundo `desde` del archivo suena dentro de `en`
   * segundos. Si tarda en estar listo, entra ya empezado y no corrido. Suena una vez, y
   * lo que venga despues lo releva como a cualquier musica.
   */
  async tema(name: string, en: number, desde = 0): Promise<void> {
    const ctx = this.ctx;
    const e = this.man.music[name];
    if (!ctx || !e?.file) return;
    const t = ctx.currentTime + en;
    void this.music(null, 0.15);
    this.wantMusic = name;
    this.amarrada = true;
    const buf = await this.load(e.file, true);
    if (this.ctx !== ctx || this.wantMusic !== name || this.curMusic) return;
    this.amarrada = false;
    if (!buf) {
      this.wantMusic = null;
      return;
    }
    const ya = ctx.currentTime + 0.02;
    const tarde = Math.max(0, ya - t);
    if (desde + tarde >= buf.duration) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = e.gain ?? 1;
    src.connect(gain).connect(this.musicBus);
    src.start(t + tarde, desde + tarde);
    const va: Sonando = { name, src, gain, t0: t + tarde, desde: desde + tarde };
    this.curMusic = va;
    src.onended = () => {
      if (this.curMusic !== va) return;
      this.curMusic = null;
      this.wantMusic = null;
      this.buffers.delete(e.file!);
      this.alTerminar?.(name);
    };
  }

  /** Por que segundo va el tema amarrado, negativo si todavia no entra. null si no hay reloj que seguir. */
  vaElTema(name: string): number | null {
    const m = this.curMusic;
    if (!this.ctx || this.ctx.state !== 'running' || m?.name !== name) return null;
    return m.desde + (this.ctx.currentTime - m.t0);
  }

  /** Va bajando un tema antes de que se pueda sonar. */
  alista(name: string): void {
    const file = this.man.music[name]?.file;
    if (file && !this.bajadas.has(file)) void this.baja(file);
  }

  /** La misma cancion desde el principio, sin volver a bajarla. */
  reinicia(name: string): boolean {
    const a = this.curMusic;
    const e = this.man.music[name];
    if (!this.ctx || !a?.src.buffer || a.name !== name || !e) return false;
    a.src.onended = null;
    a.gain.gain.cancelScheduledValues(this.ctx.currentTime);
    a.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.03);
    this.parar(a.src, 250);
    this.arranca(name, a.src.buffer, e, 0.05);
    return true;
  }

  private arranca(name: string, buf: AudioBuffer, e: Entry, fade: number, desde?: number): void {
    const va = this.bucle(name, buf, e, this.musicBus, desde);
    this.curMusic = va;
    // Las canciones no entran de a poquito: arrancan con su propio comienzo.
    va.gain.gain.setTargetAtTime(e.gain ?? 1, this.ctx!.currentTime, e.cancion && !desde ? 0.008 : Math.max(0.01, fade / 3));
    if (!e.cancion) return;
    va.src.onended = () => {
      if (this.curMusic !== va) return;
      this.curMusic = null;
      this.wantMusic = null;
      this.buffers.delete(e.file!);
      this.alTerminar?.(name);
    };
    this.alEmpezar?.(name, desde ?? 0);
  }

  private bucle(name: string, buf: AudioBuffer, e: Entry, bus: AudioNode, desde?: number): Sonando {
    const ctx = this.ctx!;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = !e.cancion;
    if (e.loop) {
      src.loopStart = e.loop.start;
      src.loopEnd = e.loop.end;
    }
    const g = ctx.createGain();
    g.gain.value = 0;
    src.connect(g).connect(bus);
    const t0 = ctx.currentTime;
    const pos = desde && desde < buf.duration ? desde : (e.loop?.start ?? 0);
    src.start(t0, pos);
    return { name, src, gain: g, t0, desde: pos };
  }

  private parar(src: AudioBufferSourceNode, ms: number): void {
    setTimeout(() => {
      try {
        src.stop();
      } catch {
        /* ya paro */
      }
    }, ms);
  }

  /** El carro con la changa puesta: se oye entre innings y al final. */
  async radio(on: boolean, gain = 0.8, desde?: number): Promise<void> {
    const ctx = this.ctx;
    this.wantRadio = on;
    if (!ctx) return;
    const e = this.man.music['radio_changa'];
    if (!on) {
      const old = this.curRadio;
      this.curRadio = null;
      if (old) {
        old.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.35);
        this.parar(old.src, 1800);
        if (e?.file) this.buffers.delete(e.file);
      }
      return;
    }
    if (this.curRadio || !e?.file) return;
    const buf = await this.load(e.file);
    if (!buf || this.ctx !== ctx || !this.wantRadio || this.curRadio) return;
    this.curRadio = this.bucle('radio_changa', buf, e, this.radioBus, desde);
    this.curRadio.gain.gain.setTargetAtTime((e.gain ?? 1) * gain, ctx.currentTime, 0.4);
  }

  /** Un golpe musical corto por encima de todo. */
  sting(name: string, gain = 1): void {
    const ctx = this.ctx;
    const e = this.man.music[name] ?? this.man.sfx[name];
    if (!ctx || !e?.file) return;
    const pedido = ctx.currentTime;
    void this.load(e.file).then((buf) => {
      if (!buf || this.ctx !== ctx || ctx.currentTime - pedido > 0.5) return;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const g = ctx.createGain();
      g.gain.value = (e.gain ?? 1) * gain * this.vol.music;
      src.connect(g).connect(this.master);
      src.start();
      this.duck(0.3, Math.min(buf.duration, 4), 0.5);
    });
  }

  /** Hasta donde deja pasar el filtro: 20 kHz abierto, 600 Hz tapado. Una cancion cantada se tapa menos. */
  private brillo(): number {
    const cantada = !!this.man.music[this.curMusic?.name ?? this.wantMusic ?? '']?.cancion;
    const v = cantada ? Math.max(0, this.tensionV - 0.25) * 0.85 : this.tensionV;
    return 20000 * Math.pow(0.03, Math.max(v, this.lentoV * 1.05));
  }

  /** 0 = musica abierta, 1 = tapada y baja: el momento antes del lanzamiento. */
  tension(v: number): void {
    if (!this.ctx || Math.abs(v - this.tensionV) < 0.01) return;
    this.tensionV = v;
    const t = this.ctx.currentTime;
    this.musicFilter.frequency.setTargetAtTime(this.brillo(), t, 0.18);
  }

  async ambience(name: string | null, gain = 1, desde?: number): Promise<void> {
    const ctx = this.ctx;
    this.wantAmb = name;
    if (!ctx) return;
    if (this.curAmb?.name === name) return;
    if (this.curAmb) {
      this.curAmb.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.4);
      this.parar(this.curAmb.src, 1600);
      this.curAmb = null;
    }
    if (!name) return;
    const e = this.man.ambience[name];
    if (!e?.file) return;
    const buf = await this.load(e.file);
    if (!buf || this.ctx !== ctx || this.curAmb || this.wantAmb !== name) return;
    this.curAmb = this.bucle(name, buf, e, this.ambBus, desde);
    this.curAmb.gain.gain.setTargetAtTime((e.gain ?? 1) * gain, ctx.currentTime, 0.8);
  }

  /** De que lado de la pantalla esta el que grita, y el carro del radio. */
  lugar(gente: number, radio: number): void {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    const c = (v: number, tope: number) => Math.max(-tope, Math.min(tope, v));
    this.gentePan?.pan.setTargetAtTime(c(gente, 0.8), t, 0.06);
    // Un radio al lado del plato queda a la izquierda, pero la cancion no se le puede ir entera a un solo oido.
    this.radioPan?.pan.setTargetAtTime(c(radio, 0.36), t, 0.1);
  }

  /** Se llama una vez por cuadro: mide la voz para mover bocas. */
  update(): void {
    this.vigila();
    if (!this.ctx || !this.analyser) {
      this.level = 0;
      return;
    }
    if (this.ctx.currentTime > this.lanes.gente.hasta) {
      this.level *= 0.7;
      return;
    }
    this.analyser.getByteTimeDomainData(this.anaBuf);
    let s = 0;
    for (let i = 0; i < this.anaBuf.length; i++) {
      const x = (this.anaBuf[i] - 128) / 128;
      s += x * x;
    }
    const rms = Math.sqrt(s / this.anaBuf.length);
    const target = Math.min(1, rms * 5.5);
    this.level += (target - this.level) * 0.5;
  }

  get musicNames(): string[] {
    return Object.keys(this.man.music);
  }

  /** Para las pruebas: que esta sonando. */
  get estado(): { musica: string | null; va: number; carro: boolean; radio: boolean; ambiente: string | null; ctx: string } {
    const m = this.curMusic;
    return { musica: m?.name ?? null, va: m ? this.vaPor(m) : 0, carro: this.enElCarro, radio: !!this.curRadio, ambiente: this.curAmb?.name ?? null, ctx: this.ctx?.state ?? 'no' };
  }
}
