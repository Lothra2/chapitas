// foto.webp, the picture of La Parroquia in the menu: a screenshot of the real game.
//   npm run dev, then:  node foto.mjs http://localhost:5173 [out.png] [x,y,z,lookx,looky,lookz,fov] [seconds]
// The menu crops it: phones show the middle 550 of the 800 pixels, the name covers the top third and a sticker the bottom right corner,
// so the open boots, the neon and the towers of the stadium have to read inside that middle, below the name.
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const [, , U = 'http://localhost:5173', out = 'foto.png', C = '0.1,1.35,4.3,4.55,1.38,-15.2,17.4', S = '6.7'] = process.argv;
const cam = C.split(',').map(Number);
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 800, height: 450 }, deviceScaleFactor: 2 })).newPage();
p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto(`${U}/?gl=1&q=alto&fijo=1&intro=0&obra=1&lugar=parroquia`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 0, null, { timeout: 280000 });
const url = await p.evaluate(async ([cam, s]) => {
  const c = window.__chapitas, g = c.game, w = c.world, T = c.gfx.camera;
  c.gfx.dynamicRes = false;
  const fr = g.frame.bind(g), re = c.gfx.render.bind(c.gfx);
  g.frame = () => {};
  c.gfx.render = () => {};
  w.cam.stopTrack?.();
  const up = w.cam.update.bind(w.cam);
  w.cam.update = (...a) => { up(...a); T.position.set(cam[0], cam[1], cam[2]); T.lookAt(cam[3], cam[4], cam[5]); T.fov = cam[6]; T.updateProjectionMatrix(); T.updateMatrixWorld(true); };
  for (const a of [w.pitcher, w.batter, ...(w.fielders ?? []), ...(w.banca ?? [])]) if (a?.root) a.root.visible = false;
  for (const o of [w.gavera?.group, w.palo?.group, w.chapa?.group, w.reticles?.group, w.tiza]) if (o) o.visible = false;
  for (let i = 0; i < s * 60; i++) fr(1 / 60);
  w.fx.limpia();
  for (const a of [w.pitcher, w.batter, ...(w.fielders ?? []), ...(w.banca ?? [])]) if (a?.root) a.root.visible = false;
  for (const o of [w.gavera?.group, w.palo?.group, w.chapa?.group, w.reticles?.group, w.tiza]) if (o) o.visible = false;
  const post = c.gfx.post; if (post?.farBlur) post.farBlur.value = 0;
  for (let i = 0; i < 6; i++) { w.cam.update(1e-5); if (post?.farBlur) post.farBlur.value = 0; if (post?.nearBlur) post.nearBlur.value = 0; re(1 / 60); await new Promise((r) => setTimeout(r, 0)); }
  re(1 / 60);
  return c.gfx.renderer.domElement.toDataURL('image/png');
}, [cam, +S]);
(await import('node:fs')).writeFileSync(out, Buffer.from(url.split(',')[1], 'base64'));
await b.close();
