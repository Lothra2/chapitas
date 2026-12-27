// Relevo para jugar en linea fuera de claude.ai: un Worker de Cloudflare con una
// sala por codigo. No guarda nada y no entiende el juego, solo le pasa a uno lo
// que mando el otro. Entran dos por sala.
//
// Sirve tambien la pagina del juego (carpeta dist), asi todo vive en un enlace.

const MAX = 4096;

export default {
  async fetch(req, env) {
    const m = new URL(req.url).pathname.match(/^\/sala\/(\d{4})$/);
    if (!m) return env.ASSETS.fetch(req);
    if (req.headers.get('Upgrade') !== 'websocket') return new Response('Aqui solo entran jugadores', { status: 426 });
    return env.SALA.get(env.SALA.idFromName(m[1])).fetch(req);
  },
};

export class Sala {
  constructor(state) {
    this.state = state;
  }

  async fetch() {
    const { 0: cliente, 1: lado } = new WebSocketPair();
    if (this.state.getWebSockets().length >= 2) {
      lado.accept();
      lado.send(JSON.stringify({ t: 'lleno' }));
      lado.close(1000, 'llena');
    } else this.state.acceptWebSocket(lado);
    return new Response(null, { status: 101, webSocket: cliente });
  }

  otros(ws) {
    return this.state.getWebSockets().filter((o) => o !== ws);
  }

  webSocketMessage(ws, msg) {
    if (typeof msg !== 'string' || msg.length > MAX) return;
    for (const o of this.otros(ws)) o.send(msg);
  }

  webSocketClose(ws) {
    for (const o of this.otros(ws)) o.close(1000, 'el otro se fue');
  }
}
