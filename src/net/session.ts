// Juego en linea. Cada lado simula la jugada completa con la misma semilla, asi
// que por la red solo viajan decisiones: que se lanzo, cuando se le hizo swing
// y como termino. El resultado de quien batea manda.
//
// Hay tres transportes con la misma forma:
//  - Sala: el cuarto que ofrece la propia pagina publicada (ver sala.ts).
//  - Socket: un relevo que solo reenvia mensajes entre los dos de una sala.
//  - Canal: dos pestanas del mismo navegador. Sirve para probar.

import type { PitchCall } from '../sim/pitches';
import type { SwingInput } from '../sim/swing';
import type { OutcomeType, PasoMano } from '../sim/play';
import type { Innings } from '../sim/rules';
import type { Settings } from '../core/settings';
import type { UI } from '../ui/ui';
import { urlFlags } from '../core/settings';
import { LUGARES, LugarId } from '../game/lugares';
import { limpia } from './limpieza';
import { Lobby, SalaTransport, buscarLobby, cuantosHay, hayPagina, salasAbiertas } from './sala';

export interface NetMsg {
  /**
   * hola y dale: se conocen y arrancan. listo: quien batea ya puede recibir.
   * va: le llego el pitcheo, con eso se mide cuanto tarda la senal. mano: por donde
   * lleva la mano el que la quiere agarrar, y hasta que paso se sabe.
   */
  t: 'hola' | 'dale' | 'listo' | 'pitch' | 'va' | 'swing' | 'mano' | 'result' | 'bye' | 'lleno' | 'ping';
  n?: number;
  call?: PitchCall;
  clipAt?: number;
  input?: SwingInput;
  type?: OutcomeType;
  bases?: 0 | 1 | 2 | 3 | 4;
  swing?: SwingInput | null;
  seed?: number;
  innings?: Innings;
  foulPoncha?: boolean;
  /** Si las que se pueden agarrar vivas las lleva la mano. Lo escoge quien abre la sala. */
  atajar?: Settings['atajar'];
  /** Si la chapa se frena al final: los dos relojes tienen que ir iguales. Lo escoge quien abre la sala. */
  lenta?: boolean;
  /** Donde se juega: lo escoge quien abre la sala. */
  lugar?: LugarId;
  napa?: boolean;
  hasta?: number;
  pasos?: PasoMano[];
  v?: number;
}

const PROTOCOL = 9;

export interface Transport {
  send(m: NetMsg): void;
  close(): void;
  onMessage: ((m: NetMsg) => void) | null;
  onOpen: (() => void) | null;
  onClose: (() => void) | null;
}

export class NetSession {
  onMessage: ((m: NetMsg) => void) | null = null;
  onClose: (() => void) | null = null;
  private closed = false;
  /** Lo que llega antes de que el juego este listo para oirlo. */
  private cola: NetMsg[] = [];
  private beat = 0;
  private lastHeard = performance.now();

  constructor(private tr: Transport) {
    tr.onMessage = (m) => {
      this.lastHeard = performance.now();
      if (m.t === 'ping') return;
      if (this.onMessage) this.onMessage(m);
      else this.cola.push(m);
    };
    tr.onClose = () => this.lost();
    this.beat = window.setInterval(() => {
      this.tr.send({ t: 'ping' });
      if (performance.now() - this.lastHeard > 20000) this.lost();
    }, 4000);
  }

  get viva(): boolean {
    return !this.closed;
  }

  /** Empieza a oir, con lo que se habia quedado esperando de primero. */
  escucha(fn: (m: NetMsg) => void): void {
    this.onMessage = fn;
    for (const m of this.cola.splice(0)) fn(m);
  }

  private lost(): void {
    if (this.closed) return;
    this.closed = true;
    clearInterval(this.beat);
    this.onClose?.();
  }

  send(m: NetMsg): void {
    if (!this.closed) this.tr.send(m);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    clearInterval(this.beat);
    this.tr.close();
  }
}

class ChannelTransport implements Transport {
  onMessage: ((m: NetMsg) => void) | null = null;
  onOpen: (() => void) | null = null;
  onClose: (() => void) | null = null;
  private ch: BroadcastChannel;
  private id = Math.random().toString(36).slice(2);

  constructor(code: string) {
    this.ch = new BroadcastChannel('chapitas-' + code);
    this.ch.onmessage = (e) => {
      const d = e.data as { id: string; m: unknown };
      if (!d || d.id === this.id) return;
      const m = limpia(d.m);
      if (m) this.onMessage?.(m);
    };
    setTimeout(() => this.onOpen?.(), 0);
  }
  send(m: NetMsg): void {
    this.ch.postMessage({ id: this.id, m });
  }
  close(): void {
    this.ch.close();
  }
}

class SocketTransport implements Transport {
  onMessage: ((m: NetMsg) => void) | null = null;
  onOpen: (() => void) | null = null;
  onClose: (() => void) | null = null;
  private ws: WebSocket;
  private queue: string[] = [];

  constructor(url: string, code: string) {
    this.ws = new WebSocket(`${url.replace(/\/$/, '')}/sala/${code}`);
    this.ws.onopen = () => {
      for (const q of this.queue) this.ws.send(q);
      this.queue.length = 0;
      this.onOpen?.();
    };
    this.ws.onmessage = (e) => {
      let m: NetMsg | null = null;
      try {
        m = limpia(JSON.parse(String(e.data)));
      } catch {
        /* basura: se ignora */
      }
      if (m) this.onMessage?.(m);
    };
    this.ws.onclose = () => this.onClose?.();
    this.ws.onerror = () => this.onClose?.();
  }
  send(m: NetMsg): void {
    const s = JSON.stringify(m);
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(s);
    else if (this.ws.readyState === WebSocket.CONNECTING) this.queue.push(s);
  }
  close(): void {
    this.onClose = null;
    try {
      this.ws.close();
    } catch {
      /* ya estaba cerrado */
    }
  }
}

/** Direccion del relevo: la fija el despliegue. Vacia si esta copia no tiene servidor. */
function relayUrl(): string {
  const f = urlFlags();
  if (f.relevo) return f.relevo;
  return (import.meta.env.VITE_RELEVO as string | undefined) ?? '';
}

interface NetCfg {
  innings: Innings;
  foulPoncha: boolean;
  atajar: Settings['atajar'];
  lenta: boolean;
  lugar: LugarId;
}

interface LobbyCb {
  onStart: (net: NetSession, seed: number, localHome: boolean, cfg: NetCfg) => void;
  onBack: () => void;
  onTwo: () => void;
  /** Cambiar el lugar o los innings de la sala que voy a abrir. */
  onReglas: () => void;
}

const SIN_LINEA = (): string =>
  hayPagina()
    ? 'Para jugar en línea, cada quien abre el enlace del juego con su cuenta de Claude. Aquí no hay conexión ahora mismo. Mientras tanto pueden jugar los dos en un mismo teléfono.'
    : 'Esta página no tiene el servidor que hace falta para jugar en línea. Pueden jugar los dos en un mismo teléfono, pasándoselo en cada turno.';

export function openLobby(ui: UI, s: Settings, cb: LobbyCb): void {
  const url = relayUrl();
  let lobby: Lobby | null = null;
  let tr: Transport | null = null;
  let code = '';
  let status = '';
  let seed = 0;
  let abierto = true;
  let offPeers: (() => void) | null = null;
  let vista: ReturnType<UI['lobby']> | null = null;

  const available = () => url !== '' || lobby !== null;

  function makeTransport(c: string): Transport | null {
    try {
      if (url === 'canal') return new ChannelTransport(c);
      if (url) return new SocketTransport(url, c);
      if (lobby) return new SalaTransport(lobby, c);
    } catch {
      return null;
    }
    return null;
  }

  /** Avisa a los demas que hay una sala esperando, para entrar con un toque. */
  const anuncia = (c: string | null) => void lobby?.presence({ sala: c }).catch(() => {});

  const stop = () => {
    anuncia(null);
    if (tr) {
      tr.onClose = null;
      tr.close();
    }
    tr = null;
  };

  const cierra = () => {
    abierto = false;
    offPeers?.();
    offPeers = null;
  };

  const show = () => {
    if (!abierto) return;
    vista = ui.lobby({
      code,
      status,
      canHost: available() && !code,
      note: 'Cada quien en su teléfono. Uno abre la sala y el otro entra.',
      reglas: `${LUGARES[s.lugar].nombre}, ${s.innings} innings`,
      onReglas: () => {
        stop();
        cierra();
        cb.onReglas();
      },
      onHost: host,
      onJoin: join,
      onTwo: () => {
        cierra();
        cb.onTwo();
      },
      onBack: () => {
        stop();
        cierra();
        cb.onBack();
      },
    });
    salas();
  };

  const salas = () => {
    if (!lobby || !vista) return;
    vista.salas(code ? [] : salasAbiertas(lobby), cuantosHay(lobby));
  };

  function begin(localHome: boolean, cfg: NetCfg): void {
    const net = new NetSession(tr!);
    tr = null;
    anuncia(null);
    cierra();
    cb.onStart(net, seed, localHome, cfg);
  }

  function host(): void {
    if (!available()) return;
    stop();
    const r = new Uint32Array(2);
    crypto.getRandomValues(r);
    code = String(1000 + (r[0] % 9000));
    seed = r[1] & 0x7fffffff;
    tr = makeTransport(code);
    if (!tr) {
      code = '';
      status = 'No se pudo abrir la sala.';
      return show();
    }
    status = 'Sala abierta. Esperando a tu pana.';
    tr.onOpen = () => anuncia(code);
    tr.onMessage = (m) => {
      if (m.t !== 'hola') return;
      if (m.v !== PROTOCOL) {
        status = 'Tu pana tiene otra versión del juego. Que recargue la página.';
        return show();
      }
      const cfg = { innings: s.innings, foulPoncha: s.foulPoncha, atajar: s.atajar, lenta: s.lenta, lugar: s.lugar };
      tr!.send({ t: 'dale', seed, ...cfg, v: PROTOCOL });
      begin(true, cfg);
    };
    tr.onClose = () => {
      anuncia(null);
      code = '';
      status = 'Se cerró la conexión.';
      tr = null;
      show();
    };
    show();
  }

  function join(typed: string): void {
    if (!available()) return;
    if (!/^\d{4}$/.test(typed)) {
      status = 'El código es de 4 números.';
      return show();
    }
    stop();
    code = typed;
    tr = makeTransport(code);
    if (!tr) {
      code = '';
      status = 'No se pudo entrar.';
      return show();
    }
    status = 'Entrando a la sala ' + code + '.';
    const knock = window.setTimeout(() => {
      stop();
      code = '';
      status = 'Nadie contestó en esa sala. Revisa el código.';
      show();
    }, 9000);
    tr.onOpen = () => tr?.send({ t: 'hola', v: PROTOCOL });
    tr.onMessage = (m) => {
      if (m.t === 'lleno') {
        clearTimeout(knock);
        stop();
        code = '';
        status = 'Esa sala ya está llena.';
        return show();
      }
      if (m.t !== 'dale') return;
      clearTimeout(knock);
      seed = m.seed ?? 1;
      begin(false, { innings: m.innings ?? 5, foulPoncha: !!m.foulPoncha, atajar: m.atajar ?? 'mano', lenta: m.lenta ?? true, lugar: m.lugar ?? 'lasminas' });
    };
    tr.onClose = () => {
      clearTimeout(knock);
      code = '';
      status = 'No se pudo conectar.';
      tr = null;
      show();
    };
    show();
  }

  if (!url) {
    if (hayPagina()) {
      status = 'Buscando la conexión.';
      const tarde = window.setTimeout(() => {
        if (lobby || !abierto) return;
        status = SIN_LINEA();
        show();
      }, 9000);
      void buscarLobby().then((l) => {
        clearTimeout(tarde);
        if (!abierto) return;
        lobby = l;
        status = l ? '' : SIN_LINEA();
        offPeers =
          l?.onPeers(salas, () => {
            // La pagina ya no puede conectar a este jugador.
            lobby = null;
            if (tr) return;
            code = '';
            status = SIN_LINEA();
            show();
          }) ?? null;
        show();
      });
    } else status = SIN_LINEA();
  }
  show();
}
