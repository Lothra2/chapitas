// El mismo relevo, para probar en la casa sin instalar nada: node server/local-relay.mjs
// Despues se abre el juego en los dos telefonos con ?relevo=ws://<ip-de-la-compu>:8787

import { createServer } from 'node:http';
import { createHash } from 'node:crypto';

const PORT = Number(process.env.PORT ?? 8787);
const MAX = 4096;
const salas = new Map();

function cuadro(op, data) {
  const n = data.length;
  const cab = n < 126 ? Buffer.from([0x80 | op, n]) : Buffer.from([0x80 | op, 126, n >> 8, n & 255]);
  return Buffer.concat([cab, data]);
}

const texto = (s) => cuadro(1, Buffer.from(s));

createServer((_, res) => res.end('Relevo de Chapitas'))
  .on('upgrade', (req, sock) => {
    const sala = new URL(req.url, 'http://x').pathname.match(/^\/sala\/(\d{4})$/)?.[1];
    const key = req.headers['sec-websocket-key'];
    if (!sala || !key) return sock.destroy();
    const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    sock.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
    const gente = salas.get(sala) ?? new Set();
    if (gente.size >= 2) return sock.end(Buffer.concat([texto(JSON.stringify({ t: 'lleno' })), cuadro(8, Buffer.alloc(0))]));
    salas.set(sala, gente.add(sock));
    let buf = Buffer.alloc(0);

    const irse = () => {
      if (!gente.delete(sock)) return;
      for (const o of gente) o.end(cuadro(8, Buffer.alloc(0)));
      if (!gente.size) salas.delete(sala);
    };

    sock.setNoDelay(true);
    sock.on('data', (d) => {
      buf = Buffer.concat([buf, d]);
      while (buf.length >= 6) {
        const op = buf[0] & 15;
        let n = buf[1] & 127;
        let p = 2;
        if (n === 126) {
          if (buf.length < 8) return;
          n = buf.readUInt16BE(2);
          p = 4;
        }
        if (n > MAX || !(buf[1] & 128)) return sock.destroy();
        if (buf.length < p + 4 + n) return;
        const mask = buf.subarray(p, p + 4);
        const data = Buffer.from(buf.subarray(p + 4, p + 4 + n).map((b, i) => b ^ mask[i & 3]));
        buf = buf.subarray(p + 4 + n);
        if (op === 8) {
          sock.end(cuadro(8, Buffer.alloc(0)));
          return irse();
        }
        if (op === 9) sock.write(cuadro(10, data));
        else if (op === 1) for (const o of gente) if (o !== sock) o.write(cuadro(1, data));
      }
    });
    sock.on('close', irse);
    sock.on('error', irse);
  })
  .listen(PORT, () => console.log('Relevo en ws://localhost:' + PORT));
