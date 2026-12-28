// El motor de dibujo: WebGPU cuando el equipo lo tiene y WebGL2 si no, con
// cuatro niveles de calidad. El nivel decide resolucion, sombras y cuanta
// cadena de efectos se monta encima de la escena.

import * as THREE from 'three/webgpu';
import {
  pass,
  mrt,
  output,
  velocity,
  normalView,
  renderOutput,
  uniform,
  screenUV,
  vec2,
  vec3,
  vec4,
  float,
  mix,
  smoothstep,
  dot,
  time,
  fract,
  sin,
  packNormalToRGB,
  unpackRGBToNormal,
  sample,
  builtinAOContext,
  uv,
  length,
  Fn,
  rtt,
  getViewPosition,
  interleavedGradientNoise,
  screenCoordinate,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import type { Tier } from '../core/settings';
import { menor } from '../core/motor';
import { camaraCorto, trackCamera } from './motion';
import { Paso } from '../core/paso';
import { Air, volumen, lensBlur, lensAt, motionTiles, motionResolve, calima } from './air';
import { Cine, porElLente, destello, animo } from './cine';
import { MARGEN } from './lighting';
import { pasada, sueltaPasadas } from './memoria';
import type { StageGeom } from '../sim/field';

type Node = any;

export interface TierSpec {
  id: Tier;
  label: string;
  /** Tope de pixeles por punto CSS. */
  maxDpr: number;
  /** Tope de pixeles totales del cuadro, en millones. */
  maxMp: number;
  shadow: [number, number];
  shadowSoft: boolean;
  msaa: number;
  post: boolean;
  bloom: boolean;
  dof: boolean;
  ao: boolean;
  traa: boolean;
  /** Desenfoque de movimiento por velocidad. */
  motion: boolean;
  /** Luz volumetrica: pasos por rayo y escala. 0 pasos la apaga. */
  volSteps: number;
  volScale: number;
  grain: boolean;
  /** Cuantos personajes de publico y detalle. */
  crowd: number;
  /** Y cuanta gente cabe alrededor, en los lugares que tienen. */
  gentio: number;
  anisotropy: number;
  particles: number;
}

export const TIERS: Record<Tier, TierSpec> = {
  bajo: {
    id: 'bajo', label: 'Bajo', maxDpr: 1, maxMp: 0.75, shadow: [1024, 1024], shadowSoft: false, msaa: 0,
    post: false, bloom: false, dof: false, ao: false, traa: false, motion: false, volSteps: 0, volScale: 0.33, grain: false, crowd: 0, gentio: 8, anisotropy: 2, particles: 0.3,
  },
  medio: {
    id: 'medio', label: 'Medio', maxDpr: 1.5, maxMp: 1.5, shadow: [1024, 2048], shadowSoft: true, msaa: 4,
    post: true, bloom: true, dof: false, ao: false, traa: false, motion: false, volSteps: 12, volScale: 0.33, grain: true, crowd: 2, gentio: 16, anisotropy: 4, particles: 0.6,
  },
  alto: {
    id: 'alto', label: 'Alto', maxDpr: 2.4, maxMp: 2.1, shadow: [2048, 4096], shadowSoft: true, msaa: 4,
    post: true, bloom: true, dof: true, ao: false, traa: false, motion: true, volSteps: 18, volScale: 0.5, grain: true, crowd: 4, gentio: 30, anisotropy: 8, particles: 1,
  },
  ultra: {
    id: 'ultra', label: 'Ultra', maxDpr: 2, maxMp: 4.2, shadow: [4096, 4096], shadowSoft: true, msaa: 0,
    post: true, bloom: true, dof: true, ao: true, traa: true, motion: true, volSteps: 32, volScale: 0.5, grain: true, crowd: 6, gentio: 44, anisotropy: 16, particles: 1.4,
  },
};

export interface GpuInfo {
  webgpu: boolean;
  software: boolean;
  mobile: boolean;
  name: string;
}

export function esApple(): boolean {
  const ua = navigator.userAgent;
  return /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
}

function detectMobile(): boolean {
  const ua = navigator.userAgent;
  const touchMac = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1; // iPad que dice ser Mac
  return /iPhone|iPad|iPod|Android/i.test(ua) || touchMac;
}

export function pickTier(info: GpuInfo): Tier {
  if (info.software) return 'bajo';
  if (info.mobile) {
    const mem = (navigator as any).deviceMemory as number | undefined;
    const big = Math.max(screen.width, screen.height) * (window.devicePixelRatio || 1) >= 2300;
    if (/iPhone|iPad|Macintosh/.test(navigator.userAgent)) return big ? 'alto' : 'medio';
    return mem && mem >= 8 ? 'alto' : 'medio';
  }
  return info.webgpu ? 'ultra' : 'alto';
}

export interface PostControls {
  /** Distancia de foco en metros. */
  focus: { value: number };
  /** Cuanto rango queda nitido alrededor del foco, metros. */
  focusRange: { value: number };
  bokeh: { value: number };
  /** Cuanto se desenfoca lo que queda detras del foco, 0..1. */
  farBlur: { value: number };
  vignette: { value: number };
  /** 0..1: efecto de concentracion del bateador. */
  focusFx: { value: number };
  saturation: { value: number };
  /** Cuanto se marca la curva en S: la tarde nublada pide poco y el sol de las cuatro, bastante. */
  contraste: { value: number };
  bloomStrength: { value: number };
  /** Destello blanco de pantalla (contacto, jonron). */
  flash: { value: number };
  /** Obturador: 1 = todo el recorrido entre dos cuadros. */
  shutter: { value: number };
}

export class Gfx {
  renderer!: THREE.WebGPURenderer;
  pipeline: any = null;
  tier!: TierSpec;
  info!: GpuInfo;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.08, 900);
  readonly post: PostControls = {
    focus: uniform(10) as any,
    focusRange: uniform(6) as any,
    bokeh: uniform(1.2) as any,
    farBlur: uniform(1) as any,
    vignette: uniform(0.32) as any,
    focusFx: uniform(0) as any,
    saturation: uniform(1.06) as any,
    contraste: uniform(0.16) as any,
    bloomStrength: uniform(0.32) as any,
    flash: uniform(0) as any,
    shutter: uniform(0.8) as any,
  };
  /** Lo que le pasa al lente en los momentos grandes. */
  readonly cine = new Cine();
  /** Las casas de este lugar: saben si tapan el sol. */
  geom: StageGeom | null = null;
  /** Aire y luz que manda en el escenario, sol o farol. Los pone el cargador de la calle. */
  air: Air | null = null;
  clave: THREE.DirectionalLight | THREE.SpotLight | null = null;
  /** Se paso del dia a la noche o al reves: hay que volver a montar los efectos. */
  otraClave = false;
  private w = 1280;
  private h = 720;
  /** Escala dinamica de resolucion, 0.55..1. */
  private dyn = 1;
  private paso = new Paso();
  /** Ni con la resolucion en el minimo da la talla. */
  ahogado = false;
  /** Promedios de lo que dura un cuadro y de lo que gasta el procesador en el. */
  readonly medida = { cuadro: 16.7, cpu: 5 };
  private canvas: HTMLCanvasElement;
  dynamicRes = true;
  exposure = 1;
  /** Hacia donde queda el sol. La pupila de la camara se adapta segun lo tenga de frente o de espaldas. */
  sol: THREE.Vector3 | null = null;
  /** Lo que pide la toma encima de eso, en pasos. */
  luz = 0;
  /** Cuanto del desenfoque del fondo se queda mientras se juega: cada lugar tiene algo atras que mostrar. */
  fondo = 1;
  private pasos = 0;
  private mira = new THREE.Vector3();

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(opts: { forceWebGL?: boolean; tier?: Tier | 'auto'; tope?: Tier | null }): Promise<void> {
    const mk = (forceWebGL: boolean) =>
      new THREE.WebGPURenderer({
        canvas: this.canvas,
        antialias: false,
        alpha: false,
        forceWebGL,
        powerPreference: 'high-performance',
      } as any);
    let r = mk(!!opts.forceWebGL);
    try {
      await r.init();
    } catch (e) {
      console.warn('[gfx] WebGPU no arranco, paso a WebGL2', e);
      r = mk(true);
      await r.init();
    }
    this.renderer = r;
    const backend: any = (r as any).backend;
    const webgpu = !!backend?.isWebGPUBackend;
    let name = webgpu ? 'WebGPU' : 'WebGL2';
    let software = false;
    try {
      if (webgpu) {
        const ai = backend.device?.adapterInfo ?? (await (navigator as any).gpu?.requestAdapter())?.info;
        if (ai) {
          name = `WebGPU ${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.description ?? ''}`.trim();
          software = /swiftshader|llvmpipe|software/i.test(name) || ai.isFallbackAdapter === true;
        }
      } else {
        const gl: WebGL2RenderingContext | undefined = backend?.gl;
        const ext = gl?.getExtension('WEBGL_debug_renderer_info');
        const rn = gl && ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
        name = `WebGL2 ${rn}`.trim();
        software = /swiftshader|llvmpipe|software/i.test(rn);
      }
    } catch {
      /* sin datos del adaptador */
    }
    this.info = { webgpu, software, mobile: detectMobile(), name };
    let tierId = opts.tier && opts.tier !== 'auto' ? opts.tier : pickTier(this.info);
    if ((!opts.tier || opts.tier === 'auto') && opts.tope) tierId = menor(tierId, opts.tope);
    this.tier = TIERS[tierId];

    r.toneMapping = THREE.AgXToneMapping;
    r.toneMappingExposure = this.exposure;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    this.scene.add(this.camera);
  }

  /** Como se ve este lugar: el mismo lente, otra copia. */
  copia(o: { contraste?: number; color?: number; fondo?: number } = {}): void {
    this.post.contraste.value = o.contraste ?? 0.16;
    this.post.saturation.value = o.color ?? 1.06;
    this.fondo = o.fondo ?? 1;
  }

  setExposure(e: number): void {
    this.exposure = e;
    this.renderer.toneMappingExposure = e;
  }

  resize(w: number, h: number): void {
    this.w = w;
    this.h = h;
    this.applySize();
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private applySize(): void {
    const t = this.tier;
    const dev = window.devicePixelRatio || 1;
    let dpr = Math.min(dev, t.maxDpr);
    const mp = (this.w * this.h * dpr * dpr) / 1e6;
    if (mp > t.maxMp) dpr *= Math.sqrt(t.maxMp / mp);
    dpr *= this.dyn;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(this.w, this.h, false);
  }

  /** Monta la cadena de efectos segun el nivel. Se llama cuando la escena ya tiene luces. */
  buildPipeline(): void {
    const t = this.tier;
    if (this.pipeline) {
      this.pipeline.dispose?.();
      this.pipeline = null;
      sueltaPasadas();
    }
    if (!t.post) return;
    const { scene, camera, renderer, post } = this;
    const pipeline = new THREE.RenderPipeline(renderer);
    pipeline.outputColorTransform = false;

    const scenePass: Node = pasada(pass(scene, camera, t.msaa > 0 && !t.traa ? { samples: t.msaa } : undefined));
    let hdr: Node;
    let vel: Node = null;

    if (t.traa || t.ao) {
      // Pasada previa: normales, velocidad y profundidad para oclusion y suavizado temporal.
      const pre: Node = pasada(pass(scene, camera, { type: THREE.UnsignedByteType }));
      pre.transparent = false; // el polvo no tiene normales ni tapa la luz
      pre.setMRT(mrt({ output: packNormalToRGB(normalView), velocity }));
      const preNormal = sample((uvn: Node) => unpackRGBToNormal(pre.getTextureNode().sample(uvn)));
      const preDepth = pre.getTextureNode('depth');
      vel = pre.getTextureNode('velocity');
      const vt = pre.getTexture('velocity');
      vt.type = THREE.HalfFloatType;
      vt.format = THREE.RGFormat;
      if (t.ao) {
        const aoPass: Node = pasada(ao(preDepth, preNormal, camera));
        aoPass.resolutionScale = 0.5;
        aoPass.radius.value = 0.35;
        aoPass.thickness.value = 0.6;
        aoPass.samples.value = 12;
        scenePass.contextNode = builtinAOContext(aoPass.getTextureNode().sample(screenUV).r);
      }
      hdr = t.traa ? (pasada(traa(scenePass, preDepth, vel, camera)) as Node).getTextureNode() : scenePass.getTextureNode('output');
    } else {
      if (t.motion) {
        scenePass.setMRT(mrt({ output, velocity }));
        const vt = scenePass.getTexture('velocity');
        vt.type = THREE.HalfFloatType;
        vt.format = THREE.RGFormat;
        vel = scenePass.getTextureNode('velocity');
      }
      hdr = scenePass.getTextureNode('output');
    }

    // Las funciones de abajo se arman tarde: la imagen base queda fija en una constante.
    const src: Node = hdr;
    // Distancia real a la camara de cualquier punto de la pantalla.
    const depth: Node = scenePass.getTextureNode('depth');
    const projInv: Node = uniform(camera.projectionMatrixInverse);
    const distAt = (uvn: Node): Node => length(getViewPosition(uvn, depth.sample(uvn).r, projInv));

    const vol = this.air && this.clave && t.volSteps > 0 ? volumen(depth, camera, this.clave, this.air, { steps: t.volSteps, scale: t.volScale }) : null;
    this.otraClave = false;
    const lens = t.dof ? lensBlur(src, distAt, { focus: post.focus, range: post.focusRange, bokeh: post.bokeh, far: post.farBlur }, t.traa ? 40 : 26) : null;
    const tiles = t.motion && vel ? motionTiles(vel, 24) : null;

    // Una sola pasada a resolucion completa junta movimiento, lente y rayos de sol.
    const cine = this.cine;
    const camW: Node = uniform(camera.matrixWorld);
    const joined: Node = Fn(() => {
      // El asfalto caliente dobla la luz de lo que se ve a ras de piso, lejos.
      const uvn: Node = t.dof ? uv().add(calima(uv(), depth, projInv, camW, cine.calor)).toVar() : uv();
      const c: Node = (tiles ? motionResolve(src, vel, tiles, distAt, post.shutter as Node, t.traa ? 15 : 11, uvn) : src.sample(uvn)).toVar();
      const rgb: Node = c.rgb.toVar();
      if (lens) {
        const l: Node = lensAt(lens, uvn).toVar();
        rgb.assign(mix(rgb, l.rgb, smoothstep(0.02, 0.6, l.a)));
      }
      if (vol) rgb.addAssign(vol.at(uvn, distAt(uvn).min(900)));
      return vec4(rgb, 1);
    })();
    if (t.bloom) {
      const full: Node = pasada(rtt(joined, null, null, { type: THREE.HalfFloatType, depthBuffer: false } as any));
      full.name = 'junta';
      const b: Node = pasada(bloom(full, 0.32, 0.6, 1.0));
      b.strength = post.bloomStrength;
      hdr = porElLente(full, cine, t.traa ? 14 : 9).add(b.rgb).add(destello(cine));
      hdr = vec4(hdr, 1);
    } else hdr = joined;

    // Del rango alto al de pantalla: curva de tono y sRGB.
    let ldr: Node = renderOutput(hdr);
    ldr = grade(ldr, post, cine, t.grain);
    if (!t.traa && t.msaa === 0) ldr = fxaa(ldr);
    pipeline.outputNode = ldr;
    this.pipeline = pipeline;
  }

  /**
   * Exposicion automatica, como la de una camara de verdad: con el sol detras de
   * la camara todo le pega de frente y hay que cerrar; a contraluz se abre un pelo.
   */
  private pupila(dt: number): void {
    let c = 0;
    if (this.sol) {
      this.camera.getWorldDirection(this.mira);
      const h = Math.hypot(this.mira.x, this.mira.z) || 1;
      const s = Math.hypot(this.sol.x, this.sol.z) || 1;
      c = (this.mira.x * this.sol.x + this.mira.z * this.sol.z) / (h * s);
    }
    const quiere = (c > 0 ? 0.14 * c : 0.46 * c) + this.luz;
    this.pasos += (quiere - this.pasos) * (camaraCorto() ? 1 : 1 - Math.exp(-dt * 1.8));
    this.renderer.toneMappingExposure = this.exposure * Math.pow(2, this.pasos);
  }

  /** El jugador ya puso un dedo en la pagina: desde aqui medir el paso sirve. */
  tocado(): void {
    this.paso.arranca();
  }

  /** Dibuja un cuadro y ajusta la resolucion si el equipo no da. */
  render(frameMs: number, crudo = frameMs): void {
    this.medida.cuadro += (crudo - this.medida.cuadro) * 0.03;
    if (this.dynamicRes && !this.info.software) {
      const d = this.paso.mide(crudo);
      if (d !== this.dyn) {
        this.dyn = d;
        this.applySize();
      }
      if (this.paso.ahogado) this.ahogado = true;
    }
    this.pupila(Math.min(0.1, frameMs / 1000));
    const corte = camaraCorto();
    if (corte) this.cine.corta();
    // En el cuadro de un corte no hay recorrido que regar: el obturador va cerrado.
    this.post.shutter.value = corte ? 0 : 0.8;
    this.cine.update(Math.min(0.05, frameMs / 1000), this.camera, this.sol, this.geom);
    trackCamera(this.camera);
    const apaga = this.frio ? this.prendeTodo() : null;
    try {
      if (this.pipeline) this.pipeline.render();
      else this.renderer.render(this.scene, this.camera);
    } finally {
      apaga?.();
    }
  }

  /**
   * Detras de la pantalla de carga: el proximo cuadro pinta todo, tambien lo escondido y lo
   * que queda a la espalda de la camara. Asi ningun dibujo se compila ni se sube a mitad de jugada.
   */
  calienta(): void {
    this.frio = true;
  }

  private frio = false;

  /** Lo que estaba apagado o fuera de cuadro se prende. Devuelve como volver a dejarlo. */
  private prendeTodo(): () => void {
    this.frio = false;
    const ocultos: THREE.Object3D[] = [];
    const sueltos: THREE.Object3D[] = [];
    // Prender una luz cambia todos los materiales: lo que tenga luces adentro se queda como esta.
    const conLuz = (o: THREE.Object3D): boolean => (o as THREE.Light).isLight || o.children.some(conLuz);
    const ve = (o: THREE.Object3D): void => {
      if (!o.visible) {
        if (conLuz(o)) return;
        ocultos.push(o);
        o.visible = true;
      }
      if (o.frustumCulled) {
        sueltos.push(o);
        o.frustumCulled = false;
      }
      o.children.forEach(ve);
    };
    ve(this.scene);
    return () => {
      for (const o of ocultos) o.visible = false;
      for (const o of sueltos) o.frustumCulled = true;
      const s = (this.clave as THREE.DirectionalLight | null)?.shadow;
      if (s) s.needsUpdate = true;
    };
  }

  private sombraEntera: { l: number; r: number; t: number; b: number; bias: number; normal: number; gente: [number, number] } | null = null;

  /**
   * Junta todo el mapa de sombra del sol alrededor de un punto, para una toma muy de
   * cerca: ahi un centimetro de sombra ya se ve cuadrado. Con null vuelve a la calle.
   */
  lupaSombra(p: THREE.Vector3 | null, radio = 0.5): void {
    const sol = this.clave as THREE.DirectionalLight | null;
    if (!sol?.isDirectionalLight) return;
    const c = sol.shadow.camera as THREE.OrthographicCamera;
    const s = sol.shadow;
    const e = this.sombraEntera;
    if (!p) {
      if (!e) return;
      Object.assign(c, { left: e.l, right: e.r, top: e.t, bottom: e.b });
      s.bias = e.bias;
      s.normalBias = e.normal;
      [MARGEN.normal.value, MARGEN.fondo.value] = e.gente;
      this.sombraEntera = null;
    } else {
      this.sombraEntera ??= { l: c.left, r: c.right, t: c.top, b: c.bottom, bias: s.bias, normal: s.normalBias, gente: [MARGEN.normal.value, MARGEN.fondo.value] };
      const q = p.clone().applyMatrix4(c.matrixWorldInverse);
      Object.assign(c, { left: q.x - radio, right: q.x + radio, top: q.y + radio, bottom: q.y - radio });
      s.bias = -0.00002;
      s.normalBias = 0.0012;
      MARGEN.normal.value = MARGEN.fondo.value = 0;
    }
    c.updateProjectionMatrix();
    s.needsUpdate = true;
  }

  get renderScale(): number {
    return this.dyn;
  }

  get pixelSize(): [number, number] {
    const v = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(v);
    return [v.x, v.y];
  }
}

/** Paso 12: el color final. Sombras frias, luces calidas, vineta, grano. */
function grade(c: Node, post: PostControls, cine: Cine, grain: boolean): Node {
  let rgb: Node = c.rgb;
  const lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  // Tinte partido: azul verdoso abajo, mango arriba.
  const shadowTint = vec3(0.94, 1.0, 1.07);
  const lightTint = vec3(1.06, 1.0, 0.93);
  rgb = rgb.mul(mix(shadowTint, lightTint, smoothstep(0.08, 0.72, lum)));
  // Saturacion.
  rgb = mix(vec3(lum), rgb, post.saturation as Node);
  // Contraste suave en S alrededor del gris medio.
  rgb = mix(rgb, rgb.mul(rgb).mul(float(3).sub(rgb.mul(2))), post.contraste as Node);
  // Concentracion del bateador: los bordes pierden color y se cierran.
  const d = screenUV.sub(vec2(0.5)).mul(vec2(1.0, 0.72)).length();
  const fx = post.focusFx as Node;
  const edge = smoothstep(0.22, 0.62, d);
  const l2 = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  rgb = mix(rgb, vec3(l2), edge.mul(fx).mul(0.75));
  rgb = animo(rgb, cine, d);
  // Vineta.
  const vig = smoothstep(0.3, 0.95, d).mul((post.vignette as Node).add(fx.mul(0.4)));
  rgb = rgb.mul(float(1).sub(vig));
  if (grain) {
    // Grano fino, mas visible en los medios que en las luces.
    const n: Node = interleavedGradientNoise(screenCoordinate.xy.add(fract(time.mul(7.13)).mul(311).floor().mul(5.588)));
    const n2: Node = fract(sin(dot(screenUV.add(fract(time)), vec2(12.9898, 78.233))).mul(43758.5453));
    rgb = rgb.add(n.add(n2).sub(1).mul(0.02).mul(float(1).sub(lum.mul(0.6))));
  }
  rgb = mix(rgb, vec3(1.0, 0.97, 0.9), (post.flash as Node).clamp(0, 1));
  return vec4(rgb, c.a);
}

export { THREE };
