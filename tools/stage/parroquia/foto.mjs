// foto.webp, the picture of La Parroquia in the menu: a screenshot of the real game.
//   npm run dev, then:  node foto.mjs http://localhost:5173 [out.png] [x,y,z,lookx,looky,lookz,fov] [seconds] [groups that must be there] [group that toasts]
// The menu crops it: phones show the middle 550 of the 800 pixels, the name covers the top third and a sticker the bottom right corner,
// so the open boots, the neon, the friends with their beers and the crates have to read inside that middle, below the name.
// Nobody who plays is in it: only the invented people of the street are next to the beers.
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const [, , U = 'http://localhost:5173', out = 'foto.png', C = '0.9,1.3,3.2,5.15,0.85,-7,26', S = '6.7', GRUPOS = 'l_carro,b_azul,b_negro', BRINDA = 'l_carro'] = process.argv;
const cam = C.split(',').map(Number);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 2 })).newPage();
p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto(`${U}/?gl=1&q=alto&fijo=1&intro=0&obra=1&lugar=parroquia`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 0, null, { timeout: 280000 });
const url = await p.evaluate(async ([cam, s, grupos, brinda]) => {
  const c = window.__chapitas, g = c.game, w = g.world, G = w.gentio, post = c.gfx.post;
  c.gfx.dynamicRes = false;
  const fr = g.frame.bind(g), re = c.gfx.render.bind(c.gfx), V = c.gfx.camera.position.constructor;
  g.frame = () => {};
  c.gfx.render = () => {};
  // A night when the ones we want came.
  for (let i = 1; i < 4000; i++) {
    w.llegaGente(i);
    if (grupos.every((q) => G.vinieron.has(q))) break;
  }
  const fuera = () => {
    for (const a of [w.pitcher, w.batter, ...w.fielders, ...w.bench]) if (a?.root) a.root.visible = false;
    for (const o of [w.gavera?.group, w.palo?.group, w.chapa?.group, w.reticles?.group, w.tiza]) if (o) o.visible = false;
  };
  for (let i = 0; i < s * 60; i++) fr(1 / 60);
  w.fx.limpia();
  w.cam.stopTrack?.();
  // Everybody back to his talk, two bottles together just now.
  for (const q of G.combos) q.falta = 99;
  for (const x of G.gente) {
    if (!x.esta) continue;
    x.b = null;
    x.luego = null;
    if (!x.base.includes(x.a.c.nombre)) x.a = { c: G.clips.get(x.base[0]), t: Math.random() * 3, off: [0, 0, 0] };
  }
  const dos = G.gente.filter((x) => x.esta && x.grupo === brinda && x.trago);
  if (dos.length > 1) G.brindan(dos[0], dos[1]);
  for (let i = 0; i < 52; i++) G.update(1 / 60, null);
  w.cam.go({ pos: new V(cam[0], cam[1], cam[2]), look: new V(cam[3], cam[4], cam[5]), fov: cam[6], focus: 9, range: 200, bokeh: 0.01, lejos: 0 }, 0, true);
  const pinta = () => {
    w.cam.update(1 / 60);
    fuera();
    if (post?.farBlur) post.farBlur.value = 0;
    if (post?.nearBlur) post.nearBlur.value = 0;
    re(16.7);
  };
  for (let i = 0; i < 9; i++) {
    pinta();
    await new Promise((r) => setTimeout(r, 0));
  }
  pinta();
  return c.gfx.renderer.domElement.toDataURL('image/png');
}, [cam, +S, GRUPOS.split(','), BRINDA]);
(await import('node:fs')).writeFileSync(out, Buffer.from(url.split(',')[1], 'base64'));
await b.close();
