// Banco de pruebas: un personaje solo, con el mismo codigo del juego, para
// revisar de cerca manos, codos, pies y caras. No entra en la version final.

import * as THREE from 'three/webgpu';
import { uniform } from 'three/tsl';
import { loadAnims, loadCharacter, Actor } from '../../src/gfx/actor';
import { ProbeGrid, StageLight } from '../../src/gfx/lighting';
import { stancePose, planSwing, batPose, swingTau } from '../../src/sim/swing';
import { Estilo, estiloDe } from '../../src/sim/bateo';
import { EstiloP, estiloPDe, planear } from '../../src/sim/pitcheo';
import { PITCH_BY_ID } from '../../src/sim/pitches';
import { CUADRA, Parada } from '../../src/gfx/pitcher';
import { cargaGente } from '../../src/gfx/gente';
import { loadGLB } from '../../src/gfx/props';
import { FIELD, PALO_LEN, PALO_R, CHAPA_R, CHAPA_H } from '../../src/sim/field';

export interface View {
  p: [number, number, number];
  t: [number, number, number];
  fov?: number;
  /** Sigue las manos en vez de un punto fijo. */
  hands?: boolean;
  head?: boolean;
  right?: boolean;
  /** Camara en el marco de una mano: (dedos, menique, palma). */
  fist?: 'L' | 'R';
  /** Corte: no dibuja nada mas cerca que esto. */
  near?: number;
}

const q = new URLSearchParams(location.search);
const W = +(q.get('w') ?? innerWidth);
const H = +(q.get('h') ?? innerHeight);

async function main(): Promise<void> {
  const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: q.get('gpu') !== '1' });
  await renderer.init();
  renderer.setPixelRatio(1);
  renderer.setSize(W, H);
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.shadowMap.enabled = true;
  // Se dibuja vista por vista y se copia a un lienzo 2D: asi cada fila puede
  // tener otra pose (los huesos solo se suben una vez por cuadro).
  const out = document.createElement('canvas');
  out.width = W;
  out.height = H;
  document.body.appendChild(out);
  const ink = out.getContext('2d')!;
  renderer.setAnimationLoop(() => {});
  const tick = (): Promise<void> => new Promise((r) => requestAnimationFrame(() => r()));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0.32, 0.35, 0.39);
  const sun = new THREE.DirectionalLight(0xfff0d8, 3.2);
  sun.position.set(3.5, 5, -2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -2;
  sun.shadow.camera.right = sun.shadow.camera.top = 2;
  sun.shadow.bias = -0.0005;
  scene.add(sun, new THREE.HemisphereLight(0xcfe0ff, 0x8a7a66, 1.9));
  const fill = new THREE.DirectionalLight(0xbfd4ff, 0.8);
  fill.position.set(-3, 2, 3);
  scene.add(fill);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardNodeMaterial({ color: 0x77736c, roughness: 1 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor, new THREE.GridHelper(6, 12, 0x444444, 0x666666));

  const light: StageLight = { env: null, envIntensity: uniform(1), lightmaps: [], lmScale: 1 };
  const grid = new ProbeGrid(new THREE.Color(0.28, 0.31, 0.36));
  const db = await loadAnims('/');
  await cargaGente();
  const name = q.get('c') ?? 'chamo';
  const asset = (await loadCharacter('/', name, db)) ?? (await loadCharacter('/', 'rick', db));
  if (!asset) throw new Error('sin personaje');
  const actor = new Actor(asset, db, light);
  scene.add(actor.root);

  const palo = new THREE.Group();
  const stick = new THREE.Mesh(new THREE.CylinderGeometry(PALO_R, PALO_R, PALO_LEN, 16), new THREE.MeshStandardNodeMaterial({ color: 0xb98a4e, roughness: 0.6 }));
  stick.position.y = PALO_LEN / 2;
  stick.castShadow = true;
  palo.add(stick);
  scene.add(palo);
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(CHAPA_R, CHAPA_R * 1.08, CHAPA_H, 21), new THREE.MeshStandardNodeMaterial({ color: 0xd8a520, roughness: 0.35, metalness: 0.6 }));
  cap.visible = false;
  scene.add(cap);
  const bot = (await loadGLB('/assets/props/botella.glb'))!.scene;
  bot.visible = false;
  scene.add(bot);
  const cam = new THREE.PerspectiveCamera(30, 1, 0.02, 60);
  const up = new THREE.Vector3(0, 1, 0);
  const st = { knob: new THREE.Vector3(), dir: new THREE.Vector3(0, 1, 0) };

  const setStick = (k: { x: number; y: number; z: number }, d: { x: number; y: number; z: number }): void => {
    st.knob.set(k.x, k.y, k.z);
    st.dir.set(d.x, d.y, d.z).normalize();
    palo.position.copy(st.knob);
    palo.quaternion.setFromUnitVectors(up, st.dir);
  };

  /** Dibuja una rejilla: una fila por estado, una columna por camara. Acostada, al reves. */
  const sheet = async (_: null, draw: (r: number) => View[], n: number, cols: number, tira = false): Promise<void> => {
    const cw = Math.floor(W / (tira ? n : cols));
    const ch = Math.floor(H / (tira ? cols : n));
    renderer.setSize(cw, ch, false);
    for (let r = 0; r < n; r++) {
      const vs = draw(r);
      await tick();
      await tick();
      for (let c = 0; c < Math.min(cols, vs.length); c++) {
        const v = vs[c];
        cam.fov = v.fov ?? 30;
        cam.near = v.near ?? 0.02;
        cam.aspect = cw / ch;
        cam.updateProjectionMatrix();
        const t = new THREE.Vector3(...v.t);
        const base = new THREE.Vector3();
        if (v.hands) base.copy(st.knob).addScaledVector(st.dir, 0.115);
        if (v.head) actor.headPoint(base);
        if (v.right) actor.pinchPoint('R', base);
        cam.up.set(0, 1, 0);
        if (v.fist) {
          const hd = actor.hands[v.fist]!;
          const ax = (k: THREE.Vector3): THREE.Vector3 => k.clone().transformDirection(hd.hand.matrixWorld);
          const f = ax(hd.f);
          const a = ax(hd.a);
          const p = ax(hd.p);
          base.copy(hd.gripC).applyMatrix4(hd.hand.matrixWorld);
          const mix = (x: number, y: number, z: number): THREE.Vector3 => f.clone().multiplyScalar(x).addScaledVector(a, y).addScaledVector(p, z);
          cam.position.copy(base).add(mix(...v.p));
          cam.up.copy(Math.abs(v.p[0]) > Math.abs(v.p[2]) ? p : f);
          cam.lookAt(base.add(mix(...v.t)));
        } else {
          t.add(base);
          cam.position.set(...v.p).add(base);
          cam.lookAt(t);
        }
        renderer.render(scene, cam);
        ink.drawImage(renderer.domElement, (tira ? r : c) * cw, (tira ? c : r) * ch, cw, ch);
      }
    }
  };

  /** Una fila donde cada columna es otro momento, con la misma camara. */
  const sheetCols = async (draw: (c: number) => View, n: number): Promise<void> => {
    const cw = Math.floor(W / n);
    renderer.setSize(cw, H, false);
    for (let c = 0; c < n; c++) {
      const v = draw(c);
      await tick();
      await tick();
      cam.fov = v.fov ?? 30;
      cam.aspect = cw / H;
      cam.updateProjectionMatrix();
      cam.position.set(...v.p);
      cam.lookAt(...v.t);
      renderer.render(scene, cam);
      ink.drawImage(renderer.domElement, c * cw, 0, cw, H);
    }
  };

  /** Una reja de estados distintos, cada uno con su camara. */
  const reja = async (draw: (i: number) => View, filas: number, cols: number): Promise<void> => {
    const cw = Math.floor(W / cols);
    const ch = Math.floor(H / filas);
    renderer.setSize(cw, ch, false);
    for (let i = 0; i < filas * cols; i++) {
      const v = draw(i);
      await tick();
      await tick();
      cam.fov = v.fov ?? 30;
      cam.aspect = cw / ch;
      cam.up.set(0, 1, 0);
      cam.updateProjectionMatrix();
      cam.position.set(...v.p);
      cam.lookAt(...v.t);
      renderer.render(scene, cam);
      ink.drawImage(renderer.domElement, (i % cols) * cw, Math.floor(i / cols) * ch, cw, ch);
    }
  };

  const settle = (steps = 30): void => {
    for (let i = 0; i < steps; i++) actor.update(1 / 60, grid);
  };

  const api = {
    THREE, actor, db, scene, cam, renderer, grid, sheet, sheetCols, reja, setStick, settle, palo, cap, st, FIELD, stancePose, planSwing, batPose, sun,
    /**
     * Bateador en un momento: 'descanso', 'guardia', 'carga', 'paso' o una fase
     * del swing (1 = contacto). Corre la secuencia entera, como en el juego.
     */
    bat(when: string | number, o: { aimX?: number; aimY?: number; power?: boolean; t?: number; estilo?: Estilo } = {}): void {
      const estilo = o.estilo ?? estiloDe(name);
      actor.rig.estilo(estilo);
      palo.visible = true;
      cap.visible = false;
      const br = FIELD.batterRoot;
      const rig = actor.rig;
      actor.place(br.x, br.y, br.z, Math.PI / 2);
      actor.root.updateMatrixWorld(true);
      if (db.clips.has('idle_stand')) actor.play('idle_stand', { fade: 0 });
      const run = (sec: number, sw: ((t: number) => { pose: any; tau: number; phi: number }) | null = null, left: number | null = null): void => {
        const n = Math.max(1, Math.round(sec * 120));
        for (let i = 1; i <= n; i++) {
          if (left !== null) rig.track(left - (i / n) * sec);
          rig.step(1 / 120, sw ? sw((i / n) * sec) : null);
          setStick(rig.knob, rig.dir);
          actor.holdBat(st.knob, st.dir, 1);
          actor.batIK = 1;
          actor.update(1 / 120, grid);
        }
      };
      rig.snap('descanso', when === 'piso' ? 'piso' : 'hombro');
      actor.lookAt({ x: 0, y: 1.4, z: -9 }, 1);
      actor.settleGaze();
      run(0.3 + (o.t ?? 0));
      if (when === 'descanso' || when === 'piso') return;
      rig.ready();
      run(0.9 + (o.t ?? 0));
      if (when === 'guardia') return;
      // Desde aqui manda el reloj: segundos que faltan para el contacto.
      if (when === 'carga') return run(0.95, null, 1.6);
      if (when === 'patada') return run(1.0, null, 1.6);
      if (when === 'paso') return run(1.3, null, 1.6);
      run(1.45, null, 1.6);
      const plan = planSwing({ tick: 0, aimX: o.aimX ?? 0, aimY: o.aimY ?? 0.7, power: o.power ?? true }, 0, PALO_R, br, estilo);
      rig.swing(batPose(plan, 0), swingTau(plan, 0));
      actor.lookAt({ x: o.aimX ?? 0, y: o.aimY ?? 0.7, z: -0.3 }, 1);
      const phi = +when;
      if (phi > 0) run(phi * plan.T, (t) => ({ pose: batPose(plan, t), tau: swingTau(plan, t), phi: t / plan.T }));
    },
    /** Una toma de gente real en un instante. */
    gente(toma: string, t: number): void {
      palo.visible = cap.visible = false;
      actor.stand();
      actor.releaseBat();
      actor.batIK = 0;
      actor.place(0, 0, 0, 0);
      actor.root.updateMatrixWorld(true);
      const palmas = toma === 'aplaude';
      actor.gente.posar(palmas ? 'para_b' : toma, Math.max(0, t - 0.1));
      if (palmas) actor.gente.aplaude(9);
      bot.visible = toma === 'toma_a';
      actor.botella(bot.visible);
      actor.lookAt({ x: 0.6, y: 1.2, z: 6 }, 1);
      actor.settleGaze();
      for (let i = 0; i < (palmas ? 40 + Math.round(t * 6) : 30); i++) actor.update(palmas ? 1 / 60 : i < 24 ? 1e-4 : 1 / 60, grid);
      if (bot.visible) {
        const d = new THREE.Vector3();
        actor.botellaEn(bot.position, d);
        bot.quaternion.setFromUnitVectors(up, d);
      }
      (window as any).__sorbo = [t, +actor.gente.sorbo.toFixed(2)];
    },
    /** Pitcher en un instante de su clip, con la chapa en la mano. */
    pitch(t: number, clip = 'pitch_a'): void {
      palo.visible = false;
      cap.visible = true;
      actor.releaseBat();
      actor.batIK = 0;
      actor.place(0, 0, 0, 0);
      actor.scrub(clip, t, 0);
      actor.setHand('R', 'pinch', 60);
      actor.lookAt({ x: 0, y: 0.8, z: 9 }, 1);
    },
    /**
     * Pitcher: una postura por su nombre, o un instante del envio en segundos
     * respecto a soltar. Corre todo desde el principio, como en el juego.
     */
    lanza(when: Parada | number, o: { estilo?: EstiloP; id?: string; seed?: number; t?: number } = {}): void {
      palo.visible = false;
      cap.visible = true;
      actor.releaseBat();
      actor.batIK = 0;
      actor.rig.idle();
      actor.place(0, 0, 0, 0);
      actor.root.updateMatrixWorld(true);
      if (db.clips.has('idle_stand')) actor.play('idle_stand', { fade: 0 });
      actor.lookAt({ x: 0, y: 0.8, z: 11.2 }, 1);
      actor.settleGaze();
      const P = actor.pitch;
      P.snap();
      actor.setHand('R', 'pinch', 60);
      const dt = 1 / 90;
      const go = (): void => {
        P.step(dt);
        actor.update(dt, grid);
      };
      if (when === 'suelto' && o.t) {
        // La moneda: se corre el tiempo hasta que la chapa va por el aire.
        P.posar('suelto');
        P.state = 'espera';
        for (let t = 0; t < 6 && !(P.vuelo > 0 && t > o.t); t += dt) go();
        api.syncCap();
        cap.position.y += P.vuelo;
        return;
      }
      if (typeof when === 'string') {
        P.posar(when);
        for (let t = 0; t < 0.3 + (o.t ?? 0); t += dt) go();
        api.syncCap();
        return;
      }
      const plan = planear(o.estilo ?? estiloPDe(name), PITCH_BY_ID[o.id ?? 'guajiro'], o.seed ?? 1);
      P.tirar(plan);
      // Cuadros enteros contados desde el instante que se pide, para caer justo en el.
      for (let i = Math.ceil((plan.dur + CUADRA + when) / dt); i >= 0; i--) {
        const x = when - i * dt;
        P.reloj(x);
        if (x > 0) actor.setHand('R', 'soft', 22);
        go();
        if (x <= 1e-6) api.syncCap();
        else cap.visible = false;
      }
      // Mas alla del final: se devuelve caminando a la raya.
      if (o.t) {
        P.volver(new THREE.Vector3());
        for (let t = 0; t < o.t; t += dt) go();
      }
      const e = plan.salida;
      (window as any).__salida = [cap.position.x - e.x, cap.position.y - e.y, cap.position.z - (e.z - FIELD.rubberZ)].map((v) => +v.toFixed(4));
      (window as any).__plan = { dur: plan.dur, fin: plan.fin, e: plan.e, brazo: plan.brazo, salida: e };
    },
    syncCap(): void {
      actor.pinchPoint('R', cap.position);
      cap.quaternion.setFromUnitVectors(up, actor.pinchNormal('R', new THREE.Vector3()));
    },
  };
  (window as any).lab = api;
  (window as any).__frames = 10;
}

main().catch((e) => {
  (window as any).__err = String(e?.stack ?? e);
  console.error(e);
});
