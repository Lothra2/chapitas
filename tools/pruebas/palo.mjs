// El palo no atraviesa a nadie y nadie brinca.
//
// Juega turnos completos en un navegador de verdad, con la piel deformada cuadro a
// cuadro, y cuenta dos cosas desde que el bateador se planta hasta que vuelve a la
// guardia: en cuantos cuadros el eje del palo corta el cuerpo, y cuanto cambia de
// velocidad cada mano y la punta de un cuadro al otro. Un cuerpo real no puede
// cambiar de velocidad de golpe, asi que un salto grande es una pose mal pegada.
// Tambien mira los antebrazos: cuanto gira cada hueso de un cuadro al otro, y en cuantos
// cuadros la mano queda torcida sobre el antebrazo mas de lo que da una persona.
//
//   node tools/pruebas/palo.mjs                     los cuatro, todas las jugadas
//   node tools/pruebas/palo.mjs goleo,gian hit      algunos, algunas
//   VARIAS=1 ...                                    ademas, pitcheos altos y bajos
//
// Monta su propio servidor. Con BASE=http://... usa uno que ya este corriendo.

import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const pide = createRequire(import.meta.url);
let playwright;
try {
  playwright = pide('playwright');
} catch {
  playwright = pide('@playwright/test');
}

const JUGADAS = ['falla', 'hit', 'out', 'jonron', 'toma', 'pelotazo', 'apurado', 'volando'];
const [quienes = 'yo,chamo,goleo,gian', jugadas = JUGADAS.join(',')] = process.argv.slice(2);
/** Lo que se perdona: que el palo apriete la ropa al recostarse (menos de su propio radio), y lo que acelera una mano de verdad. */
const TOPE = { mete: 1.1, mano: 9, punta: 20, giro: 0.55, torcida: 0.06 };
const SITIOS = process.env.VARIAS ? [[0, 0.7], [-0.2, 1.05], [0.24, 0.36], [0.22, 1.05], [-0.2, 0.36]] : [[0, 0.7]];

let servidor = null;
let base = process.env.BASE;
if (!base) {
  servidor = await createServer({ root: fileURLToPath(new URL('../..', import.meta.url)), logLevel: 'error', server: { port: 0, hmr: false } });
  await servidor.listen();
  base = `http://localhost:${servidor.httpServer.address().port}`;
}
const navegador = await playwright.chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const pagina = await (await navegador.newContext({ viewport: { width: 320, height: 160 } })).newPage();
let mal = 0;
pagina.on('pageerror', (e) => {
  mal++;
  console.log('ERROR', e.message);
});
await pagina.goto(`${base}/?gl=1&q=bajo&fijo=1`);
await pagina.waitForFunction(() => window.__chapitas && window.__frames > 1, null, { timeout: 180000 });
await pagina.evaluate(async () => {
  const c = window.__chapitas;
  const g = c.game;
  const w = g.world;
  c.gfx.render = () => {};
  g.settings.seenHelp = true;
  g.start('cpu', { ...g.settings });
  g.clearTimers();
  g.frame = () => {};
  const S = await import('/src/sim/swing.ts');
  const B = await import('/src/sim/bateo.ts');
  const A = await import('/src/gfx/grip.ts');
  const V = w.palo.knob.constructor;
  const LARGO = 1.15;
  /** Despues de las dos manos: alli el palo si toca al que lo agarra. */
  const MANOS = 0.24;

  window.pon = (quien) => {
    for (const bat of [0, 1]) {
      const i = g.teams[bat].roster.findIndex((x) => x.char === quien);
      if (i < 0) continue;
      g.match.half = bat;
      w.setSides(g.teams, bat, i, 0);
      return w.batter.root.userData.player?.char === quien;
    }
    return false;
  };

  /** Una jugada con los tiempos del juego. */
  const prepara = (caso, x, y, semilla) => {
    const bt = w.batter;
    const DT = 1 / 60;
    g.clearTimers();
    w.jugada = null;
    w.simT = null;
    Math.random = () => (semilla = (semilla * 16807) % 2147483647) / 2147483647;
    w.stickMode = 'cuerpo';
    w.plan = null;
    w.rod.active = false;
    w.nuevo = false;
    bt.stand();
    bt.rig.on();
    bt.rig.snap('descanso', 'hombro');
    bt.holdBat(bt.rig.knob, bt.rig.dir, 1);
    bt.batIK = 1;
    const llega = 3;
    const E = { t: 0, llega, swing: false };
    const gesto = { hit: 'react_hit_bat', out: 'react_ponche_bat', jonron: 'react_jonron', pelotazo: 'complain', apurado: 'react_hit_bat', volando: 'react_ponche_bat' }[caso];
    const tira = caso !== 'toma' && caso !== 'pelotazo';
    const arranca = llega - 0.15;
    const reacciona = llega + { falla: 0.55, toma: 0.35, pelotazo: 0.02, jonron: 2.6, out: 1.9, hit: 1.6, apurado: 1.6, volando: 1.9 }[caso];
    const vuelve = reacciona + (caso === 'falla' || caso === 'toma' ? 1.3 : caso === 'jonron' ? 99 : 2.6);
    E.fin = caso === 'jonron' ? reacciona + 3 : vuelve + 3.2;
    E.paso = () => {
      const t0 = E.t;
      E.t += DT;
      const cruza = (z) => t0 < z && E.t >= z;
      if (cruza(1)) w.batterReady();
      if (E.t > llega - 1.3 && E.t < arranca) bt.rig.track(llega - E.t);
      if (tira && cruza(arranca)) {
        const plan = S.planSwing({ tick: 0, aimX: x, aimY: y, power: false }, E.t, 0.02, undefined, B.estiloDe(bt.root.userData.player?.char));
        w.jugada = { contact: caso !== 'falla' ? {} : null, fielders: [], chapa: { mode: 'held' }, phase: 'en_juego' };
        w.batterSwing(plan, E.t);
      }
      if (cruza(llega) && w.jugada?.contact) {
        w.chapa.pos.set(-3, 9, -22);
        w.batterMira();
      }
      if (cruza(reacciona)) {
        if (caso === 'falla' || caso === 'toma') bt.rig.rest(0.95);
        else w.batterReact(gesto, caso === 'jonron' ? 'lanza' : 'mano');
      }
      if (cruza(vuelve)) w.batterIdle();
      // El que lanza a veces no espera: a armarse cuando apenas venia volviendo a agarrar el palo.
      if (cruza(vuelve + ({ apurado: 0.34, volando: 0.06 }[caso] ?? 2.1))) w.batterReady();
      w.mueve(DT);
      bt.timeScale = 1;
      bt.update(DT, w.stage.probes);
      w.attach(DT, DT);
      E.swing = !!w.plan;
    };
    return E;
  };

  const piel = (a) => {
    const out = [];
    a.root.traverse((m) => {
      if (!m.isSkinnedMesh || !m.visible) return;
      const G = m.geometry.attributes;
      const n = G.position.count;
      const [p, si, sw] = [new Float32Array(n * 3), new Uint16Array(n * 4), new Float32Array(n * 4)];
      const v = new V();
      const mano = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        v.fromBufferAttribute(G.position, i).applyMatrix4(m.bindMatrix);
        p.set([v.x, v.y, v.z], i * 3);
        let mayor = -1;
        for (let k = 0; k < 4; k++) {
          si[i * 4 + k] = G.skinIndex.getComponent(i, k);
          sw[i * 4 + k] = G.skinWeight.getComponent(i, k);
          if (sw[i * 4 + k] > mayor) {
            mayor = sw[i * 4 + k];
            mano[i] = +/Hand/.test(m.skeleton.bones[si[i * 4 + k]].name);
          }
        }
      }
      const ix = m.geometry.index ? m.geometry.index.array : Uint32Array.from({ length: n }, (_, i) => i);
      out.push({ m, n, p, si, sw, mano, ix, q: new Float32Array(n * 3), cerca: new Uint8Array(n) });
    });
    return out;
  };

  /** Cuantos centimetros de palo van por dentro del cuerpo. */
  const mete = (Z, knob, dir, desde) => {
    const O = [knob.x, knob.y, knob.z];
    const D = [dir.x, dir.y, dir.z];
    let a0 = Infinity;
    let a1 = -Infinity;
    for (const z of Z) {
      const M = z.m.matrixWorld.clone().multiply(z.m.bindMatrixInverse).elements;
      z.m.skeleton.update();
      const H = z.m.skeleton.boneMatrices;
      for (let i = 0; i < z.n; i++) {
        const [x, y, w] = [z.p[i * 3], z.p[i * 3 + 1], z.p[i * 3 + 2]];
        let [X, Y, W] = [0, 0, 0];
        for (let k = 0; k < 4; k++) {
          const s = z.sw[i * 4 + k];
          if (!s) continue;
          const o = z.si[i * 4 + k] * 16;
          X += s * (H[o] * x + H[o + 4] * y + H[o + 8] * w + H[o + 12]);
          Y += s * (H[o + 1] * x + H[o + 5] * y + H[o + 9] * w + H[o + 13]);
          W += s * (H[o + 2] * x + H[o + 6] * y + H[o + 10] * w + H[o + 14]);
        }
        const q = [M[0] * X + M[4] * Y + M[8] * W + M[12], M[1] * X + M[5] * Y + M[9] * W + M[13], M[2] * X + M[6] * Y + M[10] * W + M[14]];
        z.q.set(q, i * 3);
        const r = [q[0] - O[0], q[1] - O[1], q[2] - O[2]];
        const t = r[0] * D[0] + r[1] * D[1] + r[2] * D[2];
        z.cerca[i] = +(!z.mano[i] && Math.hypot(r[0] - t * D[0], r[1] - t * D[1], r[2] - t * D[2]) < 0.09);
      }
      const P = z.q;
      for (let t = 0; t < z.ix.length; t += 3) {
        if (!z.cerca[z.ix[t]]) continue;
        const [a, b, c] = [z.ix[t] * 3, z.ix[t + 1] * 3, z.ix[t + 2] * 3];
        const e = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]];
        const f = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
        const h = [D[1] * f[2] - D[2] * f[1], D[2] * f[0] - D[0] * f[2], D[0] * f[1] - D[1] * f[0]];
        const det = e[0] * h[0] + e[1] * h[1] + e[2] * h[2];
        if (Math.abs(det) < 1e-12) continue;
        const s = [O[0] - P[a], O[1] - P[a + 1], O[2] - P[a + 2]];
        const u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / det;
        if (u < 0 || u > 1) continue;
        const q = [s[1] * e[2] - s[2] * e[1], s[2] * e[0] - s[0] * e[2], s[0] * e[1] - s[1] * e[0]];
        const v = (D[0] * q[0] + D[1] * q[1] + D[2] * q[2]) / det;
        if (v < 0 || u + v > 1) continue;
        const k = (f[0] * q[0] + f[1] * q[1] + f[2] * q[2]) / det;
        if (k <= desde || k >= LARGO) continue;
        a0 = Math.min(a0, k);
        a1 = Math.max(a1, k);
      }
    }
    return a1 > -Infinity ? Math.max(0.5, (a1 - a0) * 100) : 0;
  };

  window.juega = (caso, x, y, semilla) => {
    const bt = w.batter;
    const Z = piel(bt);
    const E = prepara(caso, x, y, semilla);
    const DT = 1 / 60;
    const R = { cuadros: 0, malos: 0, peor: 0, cuando: 0, saltos: { mano: [0, 0], punta: [0, 0], giro: [0, 0] }, torcida: 0, libres: 0, tuerce: [0, 0] };
    const giros = {};
    const q = bt.root.quaternion.clone();
    const [S0, E0, W0, u0] = [new V(), new V(), new V(), new V()];
    const brazos = () => {
      R.libres++;
      let mal = 0;
      for (const [l, n] of [['L', 'Left'], ['R', 'Right']]) {
        for (const k of ['ForeArm', 'Hand']) {
          const b = bt.bones[n + k].quaternion;
          if (giros[n + k]) {
            const x = giros[n + k].angleTo(b);
            if (x > R.saltos.giro[0]) R.saltos.giro = [+x.toFixed(2), +(E.t - E.llega).toFixed(2)];
          }
          (giros[n + k] ??= b.clone()).copy(b);
        }
        bt.bones[n + 'Arm'].getWorldPosition(S0);
        bt.bones[n + 'ForeArm'].getWorldPosition(E0);
        bt.bones[n + 'Hand'].getWorldPosition(W0);
        const t = A.giroMano(bt.hands[l], S0, E0, { w: W0, q: bt.bones[n + 'Hand'].getWorldQuaternion(q) }, u0);
        if (Math.abs(t) > Math.abs(R.tuerce[0])) R.tuerce = [+t.toFixed(2), +(E.t - E.llega).toFixed(2)];
        if (Math.abs(t) > 2.1) mal = 1;
      }
      R.torcida += mal;
    };
    const antes = {};
    const p = new V();
    const mira = (n, grupo) => {
      const a = (antes[n] ??= {});
      if (a.p) {
        const v = p.clone().sub(a.p).divideScalar(DT);
        if (a.v) {
          const s = v.distanceTo(a.v);
          if (s > R.saltos[grupo][0]) R.saltos[grupo] = [+s.toFixed(1), +(E.t - E.llega).toFixed(2)];
        }
        a.v = v;
      }
      a.p = p.clone();
    };
    let habia = false;
    while (E.t < E.fin) {
      E.paso();
      if (E.t < 0.8) continue;
      // En el swing manda la captura, y alli si se acelera con toda la fuerza.
      if (E.swing || habia !== E.swing) for (const o of [antes, giros]) for (const k in o) delete o[k];
      habia = E.swing;
      if (!E.swing) {
        brazos();
        for (const h of ['LeftHand', 'RightHand']) {
          bt.bones[h].getWorldPosition(p);
          mira(h, 'mano');
        }
        if (w.stickMode === 'suelto') delete antes.punta;
        else {
          p.copy(w.palo.knob).addScaledVector(w.palo.dir, LARGO);
          mira('punta', 'punta');
        }
      }
      const m = mete(Z, w.palo.knob, w.palo.dir, w.stickMode === 'suelto' ? 0 : MANOS);
      R.cuadros++;
      if (m > 0) R.malos++;
      if (m > R.peor) [R.peor, R.cuando] = [+m.toFixed(1), +(E.t - E.llega).toFixed(2)];
    }
    return R;
  };
});

let cuadros = 0;
let malos = 0;
for (const q of quienes.split(',')) {
  if (!(await pagina.evaluate((q) => window.pon(q), q))) {
    console.log(`${q}: no esta en este equipo, se salta`);
    continue;
  }
  for (const c of jugadas.split(','))
    for (const [i, [x, y]] of SITIOS.entries()) {
      if (i && (c === 'toma' || c === 'pelotazo')) continue;
      const r = await pagina.evaluate(([c, x, y, s]) => window.juega(c, x, y, s), [c, x, y, 5 + i * 4]);
      cuadros += r.cuadros;
      malos += r.malos;
      const { mano, punta, giro } = r.saltos;
      const torcida = r.torcida / Math.max(1, r.libres);
      const bien = r.peor <= TOPE.mete && mano[0] <= TOPE.mano && punta[0] <= TOPE.punta && giro[0] <= TOPE.giro && torcida <= TOPE.torcida;
      if (!bien) mal++;
      console.log(`${bien ? ' ok ' : ' MAL'} ${q} ${c}${i ? ` (${x}, ${y})` : ''}: ${r.malos} de ${r.cuadros} cuadros${r.malos ? `, hasta ${r.peor} cm en ${r.cuando} s` : ''}. Saltos: mano ${mano[0]} m/s en ${mano[1]}, punta ${punta[0]} en ${punta[1]}, giro ${giro[0]} en ${giro[1]}. Muneca torcida ${(torcida * 100).toFixed(0)}% (${r.tuerce[0]} en ${r.tuerce[1]})`);
    }
}
console.log(mal ? `\n${mal} jugadas MAL` : `\nTodo bien: ${malos} de ${cuadros} cuadros con el palo dentro de alguien`);
await navegador.close();
await servidor?.close();
process.exit(mal ? 1 : 0);
