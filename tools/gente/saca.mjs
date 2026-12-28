// Saca del juego andando los cuerpos del gentio y donde esta parado cada quien, para que cabe.py los pase contra las paredes.
//   NODE_PATH=$(npm root -g) node tools/gente/saca.mjs http://localhost:5173 lasminas      -> tools/gente/work/lasminas.json
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(import.meta.url)('playwright');
const [, , U, L] = process.argv;
const W = join(dirname(fileURLToPath(import.meta.url)), 'work');
mkdirSync(W, { recursive: true });
const OUT = join(W, `${L}.json`);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 740, height: 342 } })).newPage();
p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto(`${U}/?gl=1&q=ultra&fijo=1&intro=0&lugar=${L}`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 1, null, { timeout: 120000 });
const r = await p.evaluate(() => {
  const c = window.__chapitas; const w = c.world ?? c.game.world; const g = w.gentio;
  const b64 = (a) => { const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength); let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode(...u.subarray(i, i + 32768)); return btoa(s); };
  const tex = [...g.texturas].find((t) => t.image?.data instanceof Uint16Array);
  return {
    ancho: tex.image.width, filas: tex.image.height, huesos: b64(tex.image.data),
    clips: [...g.clips.values()],
    moldes: g.moldes.map((m) => ({ pos: b64(new Float32Array(m.geo.attributes.position.array)), n: m.geo.attributes.position.count, j: b64(new Uint8Array(m.geo.attributes.skinIndex.array)), w: b64(Float32Array.from({ length: m.geo.attributes.skinWeight.count * 4 }, (_, i) => m.geo.attributes.skinWeight.getComponent(i >> 2, i & 3))), idx: b64(new Uint32Array(m.geo.index.array)), zona: b64(new Uint8Array(m.geo.attributes._zona.array)), nz: m.geo.attributes._zona.itemSize, H: m.huesos })),
    gente: g.gente.map((q) => ({ p: q.p.toArray(), rumbo: q.rumbo, tam: q.tam, molde: q.molde, que: q.que, base: q.base, baja: q.baja, paso: q.paso, trago: q.trago, grupo: q.grupo, pareja: q.pareja ? g.gente.indexOf(q.pareja) : -1, guia: q.guia })),
  };
});
writeFileSync(OUT, JSON.stringify(r)); console.log(L, r.gente.length, 'personas', r.ancho, r.filas, r.moldes.map((m) => m.n + ':' + m.nz)); await b.close();
