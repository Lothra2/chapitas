import './ui/style.css';
import { Viewport } from './core/viewport';
import { loadSettings, saveSettings, urlFlags, Tier } from './core/settings';
import { Loop } from './core/loop';
import { Gfx, esApple } from './gfx/renderer';
import { Motor, estaNegro } from './core/motor';
import { UI } from './ui/ui';
import { AudioEngine } from './audio/engine';
import { World } from './game/world';
import { Game } from './game/game';
import { LugarId, lugarValido, marcaDe, porEstrenar } from './game/lugares';

const BASE = import.meta.env.BASE_URL;
/** Ya vio el intro completo. Si el intro cambia, cambia el numero y se vuelve a ver. */
const VISTO = 'chapitas.intro.v1';

async function fontsReady(): Promise<void> {
  // Los rotulos de tiza y de las chapas se dibujan en lienzo: hace falta que
  // las letras ya esten cargadas.
  const faces = ['400 40px "Bowlby One"', '400 40px "Caveat Brush"', '700 20px "Barlow Condensed"', '500 20px "Barlow Condensed"'];
  try {
    await Promise.race([Promise.all(faces.map((f) => document.fonts.load(f, 'CHAPITASñóí¡!'))), new Promise((r) => setTimeout(r, 3500))]);
  } catch {
    /* se usan las letras del sistema */
  }
}

async function start(saved: unknown): Promise<void> {
  const root = document.getElementById('root')!;
  const canvas = document.getElementById('gl') as HTMLCanvasElement;
  const vp = new Viewport(root);
  const settings = loadSettings();
  const flags = urlFlags();
  const ui = new UI(document.getElementById('ui')!, vp);
  ui.loading(0.02, 'Barriendo la calle');
  await fontsReady();

  const gfx = new Gfx(canvas);
  const motor = new Motor();
  // En iPhone y iPad manda WebGL2, el camino mas probado. WebGPU se prende en Ajustes.
  const gl = flags.gl === '1' || settings.motor === 'webgl' || (settings.motor === 'auto' && (motor.soloGl || esApple()));
  await gfx.init({ forceWebGL: gl, tier: (flags.q as Tier | undefined) ?? settings.tier, tope: motor.tope });
  motor.empieza(gfx.info.webgpu, gfx.tier.id);
  window.addEventListener('pagehide', () => motor.firme());
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) motor.firme();
  });
  if (flags.fijo === '1') gfx.dynamicRes = false;
  vp.onResize((s) => gfx.resize(s.w, s.h));

  const audio = new AudioEngine();
  const arma = (lugar: LugarId, antes: World | null = null) => World.create(gfx, BASE, lugar, (p, t) => ui.loading(p, t), antes);
  // A quien ya conoce el juego, un lugar nuevo o reformado le abre la puerta una vez, con el intro completo.
  const estreno = saved || flags.lugar || !settings.seenHelp ? null : porEstrenar(settings.conoce, settings.estreno);
  if (estreno) {
    settings.estreno.push(marcaDe(estreno));
    settings.lugar = estreno.id;
    saveSettings(settings);
  }
  const lugar = lugarValido(flags.lugar ?? (saved as { lugar?: string } | null)?.lugar ?? settings.lugar, flags.obra === '1');
  const [world] = await Promise.all([arma(lugar), audio.init(BASE)]);
  gfx.buildPipeline();

  const game = new Game(gfx, world, ui, audio, vp, settings);
  let tapado = 0;
  game.cargaLugar = async (id, antes) => {
    ui.loading(0.02, 'Recogiendo las gaveras');
    // Dos cuadros para que la pantalla de carga salga antes de ponerse a desarmar.
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const w2 = await arma(id, antes);
    if (gfx.otraClave) gfx.buildPipeline();
    tapado = 3;
    return w2;
  };
  game.debug = flags.dbg === '1';
  game.onMotor = () => motor.olvida();
  const w = window as any;
  w.__chapitas = {
    gfx,
    ui,
    audio,
    game,
    vp,
    get world() {
      return (game as any).world as World;
    },
  };

  // La primera vez el intro se ve completo. Despues entra directo al batazo.
  let conIntro = false;
  const abre = (): void => {
    if (!conIntro) return ui.loadingDone();
    conIntro = false;
    ui.puerta(() => {
      let visto = false;
      try {
        visto = localStorage.getItem(VISTO) === '1';
        localStorage.setItem(VISTO, '1');
      } catch {
        /* sin almacenamiento se ve completo */
      }
      game.arrancaIntro(flags.intro === '1' || !visto || !!estreno);
    });
  };

  let frames = 0;
  const loop = new Loop({
    frame: (dt) => {
      if (game.mudando) return;
      const t0 = performance.now();
      game.frame(dt);
      if (frames === 0 || tapado === 3) gfx.calienta();
      gfx.render(loop.frameMs, loop.crudo);
      gfx.medida.cpu += (performance.now() - t0 - gfx.medida.cpu) * 0.03;
      frames++;
      w.__frames = frames;
      if (frames === 2 || (tapado && !--tapado)) abre();
      if ((frames === 20 || frames === 90) && gfx.info.webgpu && estaNegro(canvas) && motor.negro()) location.reload();
      if (frames === 240) motor.firme();
      if (gfx.ahogado) {
        gfx.ahogado = false;
        motor.lento(gfx.tier.id);
      }
    },
  });

  window.addEventListener('pointerdown', () => gfx.tocado(), { once: true, capture: true });

  let restored = false;
  if (saved && typeof saved === 'object') {
    try {
      restored = game.restore(saved);
    } catch {
      restored = false;
    }
  }
  if (!restored) {
    conIntro = flags.intro !== '0';
    if (conIntro) game.alistaIntro();
    else game.showMenu();
  }
  loop.start();
  w.claude?.hot?.snapshot?.(() => game.snapshot());
}

function fail(e: unknown): void {
  console.error(e);
  (window as any).__err = String((e as Error)?.stack ?? e);
  const ui = document.getElementById('ui');
  if (!ui) return;
  const d = document.createElement('div');
  d.className = 'carga';
  d.innerHTML = '<p style="max-width:80%;text-align:center">El juego no pudo abrir en este equipo. Prueba con otro navegador actualizado (Safari 17 o Chrome).</p>';
  ui.replaceChildren(d);
}

const hot = (window as any).claude?.hot;
const boot = (data: unknown) => start(data).catch(fail);
if (hot?.ready) hot.ready(boot);
else void boot(hot?.data ?? null);
