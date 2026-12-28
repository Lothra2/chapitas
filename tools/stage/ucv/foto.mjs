// foto.webp, the picture of the Escuela de Petroleo in the menu: a screenshot of the real game without the players.
//   npm run dev, then:  node foto.mjs http://localhost:5173 [out.png] [x,y,z,lookx,looky,lookz,fov]
// The menu crops it: phones show the middle 550 of the 800 pixels, the name covers the top third and a sticker the bottom right corner,
// so the drums, the pump jacks and the letters of the school have to read inside that middle, below the name.
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
const { chromium } = createRequire(import.meta.url)('playwright');
const [, , U = 'http://localhost:5173', out = 'foto.png', C = '0.6,1.35,-6.5,-0.9,2.6,-30,34'] = process.argv;
const cam = C.split(',').map(Number);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 2 })).newPage();
p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto(`${U}/?gl=1&q=alto&fijo=1&intro=0&lugar=ucv`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 0, null, { timeout: 280000 });
const url = await p.evaluate(async (cam) => {
  const c = window.__chapitas, g = c.game, w = g.world, post = c.gfx.post;
  c.gfx.dynamicRes = false;
  const fr = g.frame.bind(g), re = c.gfx.render.bind(c.gfx), V = c.gfx.camera.position.constructor;
  g.frame = () => {};
  c.gfx.render = () => {};
  w.llegaGente(1);
  for (let i = 0; i < 300; i++) fr(1 / 60);
  w.fx.limpia();
  w.cam.stopTrack?.();
  const pinta = () => {
    w.cam.update(1 / 60);
    for (const a of [w.pitcher, w.batter, ...w.fielders, ...w.bench]) if (a?.root) a.root.visible = false;
    for (const o of [w.gavera?.group, w.palo?.group, w.chapa?.group, w.reticles?.group, w.tiza]) if (o) o.visible = false;
    if (post?.farBlur) post.farBlur.value = 0;
    if (post?.nearBlur) post.nearBlur.value = 0;
    re(16.7);
  };
  w.cam.go({ pos: new V(cam[0], cam[1], cam[2]), look: new V(cam[3], cam[4], cam[5]), fov: cam[6], focus: 12, range: 200, bokeh: 0.01, lejos: 0 }, 0, true);
  for (let i = 0; i < 9; i++) {
    pinta();
    await new Promise((r) => setTimeout(r, 0));
  }
  pinta();
  return c.gfx.renderer.domElement.toDataURL('image/png');
}, cam);
writeFileSync(out, Buffer.from(url.split(',')[1], 'base64'));
await b.close();
