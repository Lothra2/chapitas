// Juego en linea dentro de la pagina publicada en claude.ai. La pagina ofrece un
// cuarto con todos los que la tienen abierta en este momento, y cuartos aparte
// por nombre. Los mensajes sueltos se pueden perder, asi que aqui no se mandan
// mensajes: cada quien publica un buzon con sus ultimas jugadas numeradas y el
// otro lee lo que le falte. Si una actualizacion se pierde, la siguiente la trae.

import type { NetMsg, Transport } from './session';
import { limpia } from './limpieza';

interface Par {
  peer: string;
  sameTab: boolean;
  kind?: string;
  presence: Readonly<Record<string, unknown>>;
}

interface Cambio {
  peers: readonly Par[];
}

export interface Cuarto {
  presence(p: Record<string, unknown>): Promise<void>;
  peers(): readonly Par[];
  onPeers(fn: (c: Cambio) => void, err?: (e: { code: string }) => void): () => void;
  connected(): boolean;
  leave?(): Promise<void>;
}

export interface Lobby extends Cuarto {
  join(name: string): Promise<Cuarto>;
}

let pedido: Promise<Lobby | null> | null = null;

/** Pide el cuarto al abrir la pagina. Fuera de claude.ai, o sin sesion, da null. */
export function buscarLobby(): Promise<Lobby | null> {
  pedido ??= (async () => {
    try {
      const c = (window as unknown as { claude?: { use?: (n: string) => Promise<unknown> } }).claude;
      if (!c?.use) return null;
      return ((await c.use('room')) as Lobby | null) ?? null;
    } catch {
      return null;
    }
  })();
  return pedido;
}

/** Hay pagina que pueda dar un cuarto, aunque todavia no haya contestado. */
export function hayPagina(): boolean {
  return typeof (window as unknown as { claude?: { use?: unknown } }).claude?.use === 'function';
}

/** Las salas que otros tienen abiertas ahora mismo. */
export function salasAbiertas(lobby: Lobby): string[] {
  const out: string[] = [];
  for (const p of lobby.peers()) {
    const s = p.presence.sala;
    if (!p.sameTab && p.kind !== 'agent' && typeof s === 'string' && /^\d{4}$/.test(s) && !out.includes(s)) out.push(s);
  }
  return out.slice(0, 6);
}

export function cuantosHay(lobby: Lobby): number {
  return lobby.peers().filter((p) => !p.sameTab && p.kind !== 'agent').length;
}

interface Sobre {
  /** Numero de orden. */
  s: number;
  m: NetMsg;
  /** Para quien es, si es para uno solo. */
  a?: string;
}

const MAX_BYTES = 3400;
const AUSENTE_MAX = 10;

export class SalaTransport implements Transport {
  onMessage: ((m: NetMsg) => void) | null = null;
  onOpen: (() => void) | null = null;
  onClose: (() => void) | null = null;
  private cuarto: Cuarto | null = null;
  private clave = 'buzon';
  private salida: Sobre[] = [];
  private orden = 0;
  private vez = 0;
  /** Distingue esta partida de una anterior del mismo jugador. */
  private epoca = Math.random().toString(36).slice(2, 9);
  private otro: string | null = null;
  private visto = new Map<string, number>();
  private off: (() => void) | null = null;
  private reloj = 0;
  private ausente = 0;
  private cerrado = false;

  constructor(lobby: Lobby, code: string) {
    void this.entrar(lobby, code);
  }

  private async entrar(lobby: Lobby, code: string): Promise<void> {
    try {
      this.cuarto = await lobby.join('sala-' + code);
    } catch (e) {
      const c = (e as { code?: string } | null)?.code;
      if (c !== 'not_permitted' && c !== 'capability_removed') return this.fin();
      // Sin cuartos aparte se juega en el comun, con la sala escrita en el buzon.
      this.cuarto = lobby;
      this.clave = 'buzon' + code;
    }
    if (this.cerrado) {
      void this.cuarto.leave?.().catch(() => {});
      return;
    }
    this.off = this.cuarto.onPeers(
      (c) => this.leer(c.peers),
      () => this.fin(),
    );
    this.reloj = window.setInterval(() => this.latido(), 1500);
    this.publicar();
    this.onOpen?.();
  }

  private get yo(): string {
    return this.cuarto?.peers().find((p) => p.sameTab)?.peer ?? '';
  }

  private leer(peers: readonly Par[]): void {
    for (const p of peers) {
      if (p.sameTab || p.kind === 'agent') continue;
      const b = p.presence[this.clave] as { e?: unknown; l?: unknown } | undefined;
      if (!b || typeof b.e !== 'string' || !Array.isArray(b.l)) continue;
      const k = p.peer + b.e;
      for (const x of b.l as { s?: unknown; m?: unknown; a?: unknown }[]) {
        if (!x || typeof x.s !== 'number' || x.s <= (this.visto.get(k) ?? 0)) continue;
        // Viene con destinatario y todavia no se quien soy: se deja para la proxima.
        if (typeof x.a === 'string' && !this.yo) break;
        this.visto.set(k, x.s);
        if (typeof x.a === 'string' && x.a !== this.yo) continue;
        const m = limpia(x.m);
        if (!m) continue;
        if (this.otro && p.peer !== this.otro) {
          if (m.t === 'hola') this.meter({ t: 'lleno' }, p.peer);
          continue;
        }
        if (!this.otro && (m.t === 'hola' || m.t === 'dale')) this.otro = p.peer;
        this.onMessage?.(m);
        if (this.cerrado) return;
      }
    }
  }

  /** Mientras el otro siga en el cuarto, la sesion esta viva. */
  private latido(): void {
    if (!this.otro || !this.cuarto) return;
    const esta = this.cuarto.connected() && this.cuarto.peers().some((p) => p.peer === this.otro);
    this.ausente = esta ? 0 : this.ausente + 1.5;
    if (esta) this.onMessage?.({ t: 'ping' });
    else if (this.ausente > AUSENTE_MAX) this.fin();
  }

  private publicar(): void {
    if (this.cerrado) return;
    const buzon = { e: this.epoca, k: ++this.vez, l: this.salida };
    void this.cuarto?.presence({ [this.clave]: buzon }).catch(() => {});
  }

  private meter(m: NetMsg, a?: string): void {
    this.salida.push(a ? { s: ++this.orden, m, a } : { s: ++this.orden, m });
    while (this.salida.length > 12 || (this.salida.length > 1 && JSON.stringify(this.salida).length > MAX_BYTES)) this.salida.shift();
    if (!this.cuarto) return;
    this.publicar();
    // Se repite por si la primera no llego: un swing perdido se nota.
    for (const ms of [130, 380]) window.setTimeout(() => this.publicar(), ms);
  }

  send(m: NetMsg): void {
    if (this.cerrado || m.t === 'ping') return;
    this.meter(m, this.otro ?? undefined);
  }

  private fin(): void {
    if (this.cerrado) return;
    this.close(false);
    this.onClose?.();
  }

  close(callar = true): void {
    if (this.cerrado) return;
    this.cerrado = true;
    clearInterval(this.reloj);
    this.off?.();
    if (callar) this.onClose = null;
    const c = this.cuarto;
    // Un respiro para que el ultimo aviso ("me fui") alcance a salir.
    window.setTimeout(() => {
      void c?.presence({ [this.clave]: null }).catch(() => {});
      void c?.leave?.().catch(() => {});
    }, 700);
  }
}
