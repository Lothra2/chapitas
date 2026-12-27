// Lee los clips pitch_yo_* del esqueleto (hechos desde video con tools/chars) y los pasa a las
// columnas de la captura, una fila por cuadro. Con el servidor de desarrollo andando en 5174:
//   node tools/pitcheo/propio_saca.mjs crudo.json && python3 tools/pitcheo/propio.py crudo.json src/data/propio.ts
import { createRequire } from 'node:module'; import { writeFileSync } from 'node:fs';
const { chromium } = createRequire(import.meta.url)('playwright');
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await (await b.newContext({ viewport: { width: 320, height: 160 } })).newPage(); p.on('pageerror', (e) => console.log('ERR', e.message));
await p.goto('http://localhost:5174/?gl=1&q=bajo&fijo=1&clips=1'); await p.waitForFunction(() => window.__frames > 1, null, { timeout: 120000 });
const r = await p.evaluate(async () => {
  const THREE = await import('/node_modules/three/build/three.webgpu.js').catch(() => null) ?? await import('three/webgpu');
  const c = window.__chapitas; c.gfx.render = () => {}; c.game.paused = true; c.game.frame = () => {};
  const w = c.game.world; const a = [...w.actors.values()].find((x) => x.char === 'chamo' || x.root.userData.player?.char === 'chamo'); if (!a) return { err: [...w.actors.keys()].join() };
  a.mixer.stopAllAction(); a.root.position.set(0, 0, 0); a.root.rotation.set(0, 0, 0); a.root.updateMatrixWorld(true);
  const R = a.pitch; const B = a.bones; const V = a.root.position.constructor; const Qn = a.root.quaternion.constructor; const M4 = a.root.matrix.constructor;
  const esc = a.root.scale.x; const meta = a.db.json.clips.filter((x) => x.name.startsWith('pitch_yo')); const out = { s: R.s, esc, arm: R.arm, char: a.char, clips: {} };
  const inv = () => a.root.matrixWorld.clone().invert(); const pos = (n) => B[n].getWorldPosition(new V()).applyMatrix4(inv());
  // Marco del pecho por la cuerda: de la cintura al medio de los hombros, y de hombro a hombro.
  const marco = () => { const L = pos('LeftArm'), D = pos('RightArm'); const x = L.clone().sub(D).normalize(); const m = L.clone().add(D).multiplyScalar(0.5); const y = m.clone().sub(pos('Spine')); y.addScaledVector(x, -y.dot(x)).normalize(); const z = new V().crossVectors(x, y); return { q: new Qn().setFromRotationMatrix(new M4().makeBasis(x, y, z)), m, L, D }; };
  // reposo: del propio rig
  for (const n in B) { const pa = B[n].parent; void pa; }
  const guarda = {}; for (const n in B) guarda[n] = [B[n].quaternion.clone(), B[n].position.clone()];
  a.skeletonRest?.(); 
  const restQ = R.restQ; // en el marco de la raiz
  // Pone el esqueleto en reposo a partir de restQ (de la raiz hacia las puntas).
  const orden = []; a.root.traverse((o) => { if (o.isBone) orden.push(o); });
  const rq = () => a.root.getWorldQuaternion(new Qn());
  for (const o of orden) { if (!restQ[o.name]) continue; const pq = rq().invert().multiply(o.parent.getWorldQuaternion(new Qn())); o.quaternion.copy(pq.invert().multiply(restQ[o.name])); o.updateMatrixWorld(true); }
  const m0 = marco(); const refHip = pos('LeftUpLeg').add(pos('RightUpLeg')).multiplyScalar(0.5); out.reposo = { cadera: refHip.toArray(), hombros: m0.L.distanceTo(m0.D) / 2 };
  const cen = () => pos('Neck').add(pos('Spine1')).multiplyScalar(0.5); const c0 = cen().applyQuaternion(m0.q.clone().invert()); const s0 = { L: m0.L.clone().applyQuaternion(m0.q.clone().invert()).sub(c0), R: m0.D.clone().applyQuaternion(m0.q.clone().invert()).sub(c0) };
  for (const mt of meta) {
    const clip = a.db.clips.get(mt.name); const mix = new a.mixer.constructor(a.root); const ac = mix.clipAction(clip); ac.play();
    const n = Math.round(clip.duration * 120); const filas = [];
    for (let i = 0; i <= n; i++) {
      const t = Math.min(clip.duration - 1e-4, i / 120); mix.setTime(t); a.root.updateMatrixWorld(true);
      R.copiar(a.hands); const f = Array.from(R.cur);
      const k = marco(); const q = k.q.clone().multiply(m0.q.clone().invert()); f[7] = q.x; f[8] = q.y; f[9] = q.z; f[10] = q.w;
      const ci = cen().applyQuaternion(k.q.clone().invert()); const d = { L: k.L.clone().applyQuaternion(k.q.clone().invert()).sub(ci).sub(s0.L), R: k.D.clone().applyQuaternion(k.q.clone().invert()).sub(ci).sub(s0.R) };
      // del marco de la cuerda al del pecho en reposo
      for (const [z, col] of [['L', 15], ['R', 18]]) { const v = d[z].applyQuaternion(m0.q).divideScalar(R.s); f[col] = v.x; f[col + 1] = v.y; f[col + 2] = v.z; }
      filas.push([t, ...f]);
    }
    mix.stopAllAction(); out.clips[mt.name] = { filas, meta: { ...mt, hand_track: undefined }, dur: clip.duration };
  }
  return out;
});
if (r.err) console.log('no hay chamo:', r.err); else { writeFileSync(process.argv[2] ?? 'crudo.json', JSON.stringify(r)); console.log('s', r.s, 'esc', r.esc, 'brazo', r.arm, r.char, r.reposo, Object.entries(r.clips).map(([k, v]) => `${k} ${v.filas.length} filas ${v.dur.toFixed(2)} s`)); }
await b.close();
