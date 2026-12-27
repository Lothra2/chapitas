// Sonido. Lee el manifiesto, carga cada archivo la primera vez que hace falta
// y mezcla tres buses: musica, efectos y voces. Las voces bajan la musica
// mientras suenan y dejan medir su volumen, que es lo que mueve la boca del
// personaje que grita.

export interface PlayOpts {
  gain?: number;
  rate?: number;
  /** -1 izquierda .. 1 derecha */
  pan?: number;
  delay?: number;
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
  text: string;
}

type Ctx = AudioContext;

export class AudioEngine {
  private ctx: Ctx | null = null;
  private base = '';
  private man: Manifest = { music: {}, sfx: {}, voices: {}, ambience: {} };
  private buffers = new Map<string, Promise<AudioBuffer | null>>();
  private master!: GainNode;
  private musicBus!: GainNode;
  private musicDuck!: GainNode;
  private musicFilter!: BiquadFilterNode;
  private sfxBus!: GainNode;
  private voiceBus!: GainNode;
  private ambBus!: GainNode;
  private analyser!: AnalyserNode;
  private anaBuf: Uint8Array<ArrayBuffer> = new Uint8Array(256);
  private vol = { music: 0.7, sfx: 0.9, voices: 1 };
  private bags = new Map<string, number[]>();
  private voiceIndex = new Map<string, VoiceItem[]>();
  private curMusic: { name: string; src: AudioBufferSourceNode; gain: GainNode } | null = null;
  private wantMusic: string | null = null;
  private curAmb: { name: string; src: AudioBufferSourceNode; gain: GainNode } | null = null;
  private voiceBusyUntil = 0;
  private voiceQueue: { key: string; speaker?: string; gain: number; resolve: (s: string | null) => void }[] = [];
  private pumping = false;
  private tensionV = 0;
  /** Quien esta hablando ahora y que tan fuerte, para la boca. */
  speaker = '';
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
    this.ready = true;
  }

  private indexVoices(): void {
    const v = this.man.voices;
    const speakers = new Set<string>();
    for (const k of Object.keys(v)) if (v[k].speaker) speakers.add(v[k].speaker!);
    for (const k of Object.keys(v)) {
      const e = v[k];
      let event = e.event ?? k.replace(/^voz_/, '').replace(/_\d+$/, '');
      const sp = e.speaker ?? '';
      if (!e.event && sp && event.endsWith('_' + sp)) event = event.slice(0, -sp.length - 1);
      const files = e.variants && e.variants.length ? e.variants : e.file ? [e.file] : [];
      const list = this.voiceIndex.get(event) ?? [];
      files.forEach((f, i) => list.push({ file: f, speaker: e.speakers?.[i] ?? sp, gain: e.gain ?? 1, text: e.text ?? '' }));
      this.voiceIndex.set(event, list);
    }
  }

  /** Hay que llamarlo desde un toque: el navegador no deja sonar antes. */
  unlock(): void {
    try {
      if (!this.ctx) {
        const AC = window.AudioContext ?? (window as any).webkitAudioContext;
        if (!AC) return;
        const ctx: Ctx = new AC({ latencyHint: 'interactive' });
        this.ctx = ctx;
        this.master = ctx.createGain();
        const comp = ctx.createDynamicsCompressor();
        comp.threshold.value = -9;
        comp.ratio.value = 3;
        comp.attack.value = 0.004;
        comp.release.value = 0.18;
        this.master.connect(comp).connect(ctx.destination);
        this.musicBus = ctx.createGain();
        this.musicDuck = ctx.createGain();
        this.musicFilter = ctx.createBiquadFilter();
        this.musicFilter.type = 'lowpass';
        this.musicFilter.frequency.value = 20000;
        this.musicFilter.Q.value = 0.6;
        this.musicBus.connect(this.musicFilter).connect(this.musicDuck).connect(this.master);
        this.sfxBus = ctx.createGain();
        this.sfxBus.connect(this.master);
        this.ambBus = ctx.createGain();
        this.ambBus.connect(this.master);
        this.voiceBus = ctx.createGain();
        this.analyser = ctx.createAnalyser();
        this.analyser.fftSize = 256;
        this.voiceBus.connect(this.analyser);
        this.voiceBus.connect(this.master);
        this.applyVolumes();
      }
      if (this.ctx.state !== 'running') void this.ctx.resume().catch(() => {});
      this.unlocked = true;
      if (this.wantMusic && !this.curMusic) {
        const n = this.wantMusic;
        this.wantMusic = null;
        void this.music(n);
      }
    } catch {
      /* nada */
    }
  }

  suspend(on: boolean): void {
    if (!this.ctx) return;
    if (on) void this.ctx.suspend().catch(() => {});
    else void this.ctx.resume().catch(() => {});
  }

  setVolumes(music: number, sfx: number, voices: number): void {
    this.vol = { music, sfx, voices };
    this.applyVolumes();
  }

  private applyVolumes(): void {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.musicBus.gain.setTargetAtTime(this.vol.music * 0.62, t, 0.05);
    this.sfxBus.gain.setTargetAtTime(this.vol.sfx, t, 0.05);
    this.ambBus.gain.setTargetAtTime(this.vol.sfx * 0.55, t, 0.05);
    this.voiceBus.gain.setTargetAtTime(this.vol.voices * 1.1, t, 0.05);
  }

  private load(file: string): Promise<AudioBuffer | null> {
    let p = this.buffers.get(file);
    if (!p) {
      p = (async () => {
        if (!this.ctx) return null;
        try {
          const r = await fetch(this.base + file);
          if (!r.ok) return null;
          const ab = await r.arrayBuffer();
          return await this.ctx.decodeAudioData(ab);
        } catch {
          return null;
        }
      })();
      this.buffers.set(file, p);
    }
    return p;
  }

  /** Carga por adelantado para que el primer golpe no llegue tarde. */
  preload(names: string[]): void {
    if (!this.ctx) return;
    for (const n of names) {
      const e = this.man.sfx[n];
      if (!e) continue;
      for (const f of e.variants ?? (e.file ? [e.file] : [])) void this.load(f);
    }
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

  has(name: string): boolean {
    return !!this.man.sfx[name];
  }

  hasVoice(key: string): boolean {
    return (this.voiceIndex.get(key)?.length ?? 0) > 0;
  }

  sfx(name: string, o: PlayOpts = {}): void {
    const ctx = this.ctx;
    const e = this.man.sfx[name];
    if (!ctx || !e) return;
    const files = e.variants && e.variants.length ? e.variants : e.file ? [e.file] : [];
    if (!files.length) return;
    const file = files[this.pick('s:' + name, files.length)];
    const when = ctx.currentTime + (o.delay ?? 0);
    void this.load(file).then((buf) => {
      if (!buf || !this.ctx) return;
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
      node.connect(this.sfxBus);
      src.start(Math.max(when, ctx.currentTime));
    });
  }

  /**
   * Encola una voz. Las voces no se pisan: si hay una sonando, espera su turno
   * (o se descarta si la cola ya esta larga). Devuelve quien la dijo.
   */
  voice(key: string, o: { speaker?: string; gain?: number; urgent?: boolean } = {}): Promise<string | null> {
    return new Promise((resolve) => {
      if (!this.ctx || !this.hasVoice(key)) return resolve(null);
      if (this.voiceQueue.length >= 2 && !o.urgent) return resolve(null);
      const item = { key, speaker: o.speaker, gain: o.gain ?? 1, resolve };
      if (o.urgent) this.voiceQueue.unshift(item);
      else this.voiceQueue.push(item);
      void this.pump();
    });
  }

  private async pump(): Promise<void> {
    if (this.pumping) return;
    this.pumping = true;
    const ctx = this.ctx!;
    while (this.voiceQueue.length) {
      const it = this.voiceQueue.shift()!;
      const all = this.voiceIndex.get(it.key) ?? [];
      const pool = it.speaker ? all.filter((v) => v.speaker === it.speaker) : all;
      const list = pool.length ? pool : all;
      if (!list.length) {
        it.resolve(null);
        continue;
      }
      const v = list[this.pick('v:' + it.key + ':' + (it.speaker ?? ''), list.length)];
      const buf = await this.load(v.file);
      if (!buf) {
        it.resolve(null);
        continue;
      }
      const wait = this.voiceBusyUntil - ctx.currentTime;
      if (wait > 0) await new Promise((r) => setTimeout(r, wait * 1000));
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const g = ctx.createGain();
      g.gain.value = v.gain * it.gain;
      src.connect(g).connect(this.voiceBus);
      const t = ctx.currentTime;
      src.start(t);
      this.voiceBusyUntil = t + buf.duration + 0.08;
      this.speaker = v.speaker;
      // La musica se agacha mientras hablan.
      this.musicDuck.gain.cancelScheduledValues(t);
      this.musicDuck.gain.setTargetAtTime(0.5, t, 0.04);
      this.musicDuck.gain.setTargetAtTime(1, t + buf.duration, 0.25);
      it.resolve(v.speaker);
      await new Promise((r) => setTimeout(r, buf.duration * 1000 + 60));
      if (this.speaker === v.speaker && this.voiceQueue.length === 0) this.speaker = '';
    }
    this.pumping = false;
  }

  /** Cambia la musica con fundido. null la apaga. */
  async music(name: string | null, fade = 1.2): Promise<void> {
    const ctx = this.ctx;
    if (!ctx) {
      this.wantMusic = name;
      return;
    }
    if (this.curMusic?.name === name) return;
    this.wantMusic = name;
    const old = this.curMusic;
    this.curMusic = null;
    if (old) {
      const t = ctx.currentTime;
      old.gain.gain.cancelScheduledValues(t);
      old.gain.gain.setTargetAtTime(0, t, fade / 3);
      setTimeout(() => {
        try {
          old.src.stop();
        } catch {
          /* ya paro */
        }
      }, fade * 1500);
      // Suelta el audio decodificado de la pista vieja: son decenas de megas.
      const e = this.man.music[old.name];
      if (e?.file) this.buffers.delete(e.file);
    }
    if (!name) return;
    const e = this.man.music[name];
    if (!e?.file) return;
    const buf = await this.load(e.file);
    if (!buf || this.wantMusic !== name || this.curMusic) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    if (e.loop) {
      src.loop = true;
      src.loopStart = e.loop.start;
      src.loopEnd = e.loop.end;
    }
    const g = ctx.createGain();
    g.gain.value = 0;
    src.connect(g).connect(this.musicBus);
    src.start(ctx.currentTime, e.loop ? e.loop.start : 0);
    g.gain.setTargetAtTime(e.gain ?? 1, ctx.currentTime, fade / 3);
    this.curMusic = { name, src, gain: g };
  }

  /** Un golpe musical corto por encima de todo. */
  sting(name: string, gain = 1): void {
    const ctx = this.ctx;
    const e = this.man.music[name] ?? this.man.sfx[name];
    if (!ctx || !e?.file) return;
    void this.load(e.file).then((buf) => {
      if (!buf) return;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const g = ctx.createGain();
      g.gain.value = (e.gain ?? 1) * gain * this.vol.music;
      src.connect(g).connect(this.master);
      src.start();
      const t = ctx.currentTime;
      this.musicDuck.gain.setTargetAtTime(0.35, t, 0.05);
      this.musicDuck.gain.setTargetAtTime(1, t + Math.min(buf.duration, 4), 0.5);
    });
  }

  /** 0 = musica abierta, 1 = tapada y baja: el momento antes del lanzamiento. */
  tension(v: number): void {
    if (!this.ctx || Math.abs(v - this.tensionV) < 0.01) return;
    this.tensionV = v;
    const t = this.ctx.currentTime;
    const f = 20000 * Math.pow(0.03, v); // 20 kHz -> 600 Hz
    this.musicFilter.frequency.setTargetAtTime(f, t, 0.18);
  }

  async ambience(name: string | null, gain = 1): Promise<void> {
    const ctx = this.ctx;
    if (!ctx) return;
    if (this.curAmb?.name === name) return;
    if (this.curAmb) {
      const old = this.curAmb;
      old.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.4);
      setTimeout(() => {
        try {
          old.src.stop();
        } catch {
          /* ya paro */
        }
      }, 1600);
      this.curAmb = null;
    }
    if (!name) return;
    const e = this.man.ambience[name];
    if (!e?.file) return;
    const buf = await this.load(e.file);
    if (!buf || this.curAmb) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    if (e.loop) {
      src.loopStart = e.loop.start;
      src.loopEnd = e.loop.end;
    }
    const g = ctx.createGain();
    g.gain.value = 0;
    src.connect(g).connect(this.ambBus);
    src.start(ctx.currentTime, e.loop ? e.loop.start : 0);
    g.gain.setTargetAtTime((e.gain ?? 1) * gain, ctx.currentTime, 0.8);
    this.curAmb = { name, src, gain: g };
  }

  /** Se llama una vez por cuadro: mide la voz para mover bocas. */
  update(): void {
    if (!this.ctx || !this.analyser) {
      this.level = 0;
      return;
    }
    if (this.ctx.currentTime > this.voiceBusyUntil) {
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
}
