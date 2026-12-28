// La foto que sale al compartir el enlace: un batazo en Petroleo con el nombre del juego.
//   node tools/iconos/tarjeta.mjs [url] [salida.jpg] [semilla]
// Se saca de la pagina publica, que no trae el personaje privado: esa cara no puede salir aqui.

import { createRequire } from 'node:module';

const { chromium } = createRequire(import.meta.url)('playwright');
const [url = 'https://lothra2.github.io/chapitas', salida = 'public/iconos/tarjeta.jpg', semilla = '3'] = process.argv.slice(2);
const TOMA = (process.env.TOMA ?? '1.35,0.95,-4.4,0.35,1.1,0.5,26').split(',').map(Number);

const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 })).newPage();
p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto(`${url}/?gl=1&q=ultra&fijo=1&intro=0&lugar=${process.env.LUGAR ?? 'ucv'}`);
await p.waitForFunction(() => window.__chapitas && window.__frames > 0, null, { timeout: 90000 });

const nota = await p.evaluate(
  async ([semilla, T, cola]) => {
    const { game: g, gfx } = window.__chapitas;
    const w = g.world;
    if (w.assets.has('yo')) throw new Error('Esta pagina trae el personaje privado: usa la publica.');
    // El nombre, con las mismas letras y la misma chapa del menu. Se copia antes de que el menu se vaya.
    const logo = document.querySelector('.menu .logo').cloneNode(true);
    logo.classList.remove('viene');
    const dibuja = gfx.render.bind(gfx);
    const cuadro = g.frame.bind(g);
    gfx.render = () => {};
    g.frame = () => {};
    let s = semilla * 7919 + 13;
    const azar = () => (s = (s * 16807) % 2147483647) / 2147483647;
    Math.random = azar;
    g.start('cpu', { ...g.settings, lugar: w.lugar, innings: 5, difficulty: 'normal', atajar: 'solos', lenta: false }, { seed: semilla });
    g.clearTimers();
    g.match.half = 1;
    g.match.line = [[0], [0]];
    g.sideKey = '';
    g.phase = 'muestra';
    for (let i = 0; i < 60; i++) cuadro(1 / 60);
    g.nextPitch();
    // Se busca un swing que la saque lejos y se para el mundo justo despues de tocarla.
    for (let k = 0; k < 2400 && !g.sim?.contact; k++) {
      const sim = g.sim;
      if (g.phase === 'vivo' && sim?.phase === 'vuelo' && !g.swung && sim.tick >= sim.idealSwingTick(false) - 4) {
        for (let q = 0; q < 400 && !g.swung; q++) {
          const L = sim.launch.cross;
          const x = L.x + (azar() - 0.5) * 0.05;
          const y = L.y - azar() * 0.04;
          const t = new sim.constructor({ ...sim.cfg, mano: null });
          t.queueSwing({ tick: sim.tick, aimX: x, aimY: y, power: true });
          const o = t.runToEnd();
          if (!t.contact || t.contact.quality < 0.7 || (o.type !== 'jonron' && !(o.type === 'hit' && o.bases > 1))) continue;
          g.pci.x = x;
          g.pci.y = y;
          g.swing(true);
        }
      }
      cuadro(g.swung ? 1 / 240 : 1 / 60);
    }
    for (let i = 0; i < cola; i++) cuadro(1 / 240);

    w.reticles.group.visible = false;
    const V = gfx.camera.position.constructor;
    w.cam.stopTrack();
    w.cam.go({ pos: new V(T[0], T[1], T[2]), look: new V(T[3], T[4], T[5]), fov: T[6], focus: 5, range: 4.5, bokeh: 0.8, lejos: 0.75 }, 0, true);
    w.cam.kick = 0;
    w.cam.update(1e-4);
    // Quieta no lleva barrido, ni imagen regada, ni fogonazo.
    const c = gfx.cine;
    c.limpia();
    c.radial.value = c.prisma.value = c.frio.value = 0;
    gfx.post.flash.value = gfx.post.shutter.value = gfx.post.focusFx.value = 0;
    const r = gfx.renderer;
    for (let i = 0; i < 3; i++) {
      (r._nodes ?? r.nodes).nodeFrame.update();
      gfx.scene.updateMatrixWorld(true);
      gfx.scene.traverse((o) => o.isSkinnedMesh && o.skeleton.update());
      dibuja(0.01);
      await new Promise((listo) => setTimeout(listo, 150));
    }

    const ui = document.querySelector('#ui');
    ui.replaceChildren();
    const caja = document.createElement('div');
    caja.className = 'menu';
    caja.style.cssText = 'display:block;background:linear-gradient(90deg,rgba(20,16,12,.5),rgba(20,16,12,.12) 48%,transparent 62%)';
    logo.style.cssText = 'position:absolute;left:46px;top:296px;transform-origin:0 50%;transform:rotate(-4deg) scale(var(--tam))';
    caja.append(logo);
    ui.append(caja);
    caja.style.setProperty('--tam', String(505 / logo.offsetWidth));
    return { contacto: g.sim?.contact?.quality, ancho: logo.offsetWidth, quien: [...w.assets.keys()].join(',') };
  },
  [+semilla, TOMA, +(process.env.COLA ?? 2)],
);
await p.waitForTimeout(400);
await p.screenshot({ path: salida, type: 'jpeg', quality: 86 });
console.log(salida, JSON.stringify(nota));
await b.close();
