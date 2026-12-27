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
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import type { Tier } from '../core/settings';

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
  grain: boolean;
  /** Cuantos personajes de publico y detalle. */
  crowd: number;
  anisotropy: number;
  particles: number;
}

export const TIERS: Record<Tier, TierSpec> = {
  bajo: {
    id: 'bajo', label: 'Bajo', maxDpr: 1, maxMp: 0.75, shadow: [1024, 1024], shadowSoft: false, msaa: 0,
    post: false, bloom: false, dof: false, ao: false, traa: false, grain: false, crowd: 0, anisotropy: 2, particles: 0.3,
  },
  medio: {
    id: 'medio', label: 'Medio', maxDpr: 1.5, maxMp: 1.5, shadow: [1024, 2048], shadowSoft: true, msaa: 4,
    post: true, bloom: true, dof: false, ao: false, traa: false, grain: true, crowd: 2, anisotropy: 4, particles: 0.6,
  },
  alto: {
    id: 'alto', label: 'Alto', maxDpr: 2, maxMp: 2.6, shadow: [2048, 4096], shadowSoft: true, msaa: 4,
    post: true, bloom: true, dof: true, ao: false, traa: false, grain: true, crowd: 4, anisotropy: 8, particles: 1,
  },
  ultra: {
    id: 'ultra', label: 'Ultra', maxDpr: 2, maxMp: 4.2, shadow: [4096, 4096], shadowSoft: true, msaa: 0,
    post: true, bloom: true, dof: true, ao: true, traa: true, grain: true, crowd: 6, anisotropy: 16, particles: 1.4,
  },
};

export interface GpuInfo {
  webgpu: boolean;
  software: boolean;
  mobile: boolean;
  name: string;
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
  vignette: { value: number };
  /** 0..1: efecto de concentracion del bateador. */
  focusFx: { value: number };
  saturation: { value: number };
  bloomStrength: { value: number };
  /** Destello blanco de pantalla (contacto, jonron). */
  flash: { value: number };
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
    vignette: uniform(0.32) as any,
    focusFx: uniform(0) as any,
    saturation: uniform(1.06) as any,
    bloomStrength: uniform(0.32) as any,
    flash: uniform(0) as any,
  };
  private w = 1280;
  private h = 720;
  /** Escala dinamica de resolucion, 0.55..1. */
  private dyn = 1;
  private slowFrames = 0;
  private fastFrames = 0;
  private canvas: HTMLCanvasElement;
  dynamicRes = true;
  exposure = 1;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(opts: { forceWebGL?: boolean; tier?: Tier | 'auto' }): Promise<void> {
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
    const tierId = opts.tier && opts.tier !== 'auto' ? opts.tier : pickTier(this.info);
    this.tier = TIERS[tierId];

    r.toneMapping = THREE.AgXToneMapping;
    r.toneMappingExposure = this.exposure;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.shadowMap.enabled = true;
    r.shadowMap.type = this.tier.shadowSoft ? THREE.PCFSoftShadowMap : THREE.PCFShadowMap;
    this.scene.add(this.camera);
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
    }
    if (!t.post) return;
    const { scene, camera, renderer, post } = this;
    const pipeline = new THREE.RenderPipeline(renderer);
    pipeline.outputColorTransform = false;

    const scenePass: Node = pass(scene, camera, t.msaa > 0 && !t.traa ? { samples: t.msaa } : undefined);
    let hdr: Node;

    if (t.traa || t.ao) {
      // Pasada previa: normales, velocidad y profundidad para oclusion y suavizado temporal.
      const pre: Node = pass(scene, camera, { type: THREE.UnsignedByteType });
      pre.setMRT(mrt({ output: packNormalToRGB(normalView), velocity }));
      const preNormal = sample((uvn: Node) => unpackRGBToNormal(pre.getTextureNode().sample(uvn)));
      const preDepth = pre.getTextureNode('depth');
      const preVel = pre.getTextureNode('velocity');
      const vt = pre.getTexture('velocity');
      vt.type = THREE.HalfFloatType;
      vt.format = THREE.RGFormat;
      if (t.ao) {
        const aoPass: Node = ao(preDepth, preNormal, camera);
        aoPass.resolutionScale = 0.5;
        aoPass.radius.value = 0.35;
        aoPass.thickness.value = 0.6;
        aoPass.samples.value = 12;
        scenePass.contextNode = builtinAOContext(aoPass.getTextureNode().sample(screenUV).r);
      }
      hdr = t.traa ? traa(scenePass, preDepth, preVel, camera) : scenePass.getTextureNode('output');
    } else {
      hdr = scenePass.getTextureNode('output');
    }

    if (t.dof) {
      const viewZ = scenePass.getViewZNode();
      hdr = dof(hdr, viewZ, post.focus as Node, post.focusRange as Node, post.bokeh as Node);
    }
    if (t.bloom) {
      const b: Node = bloom(hdr, 0.32, 0.55, 1.15);
      b.strength = post.bloomStrength;
      hdr = hdr.add(b);
    }

    // Del rango alto al de pantalla: curva de tono y sRGB.
    let ldr: Node = renderOutput(hdr);
    ldr = grade(ldr, post, t.grain);
    if (!t.traa && t.msaa === 0) ldr = fxaa(ldr);
    pipeline.outputNode = ldr;
    this.pipeline = pipeline;
  }

  /** Dibuja un cuadro y ajusta la resolucion si el equipo no da. */
  render(frameMs: number): void {
    if (this.dynamicRes && !this.info.software) this.adapt(frameMs);
    if (this.pipeline) this.pipeline.render();
    else this.renderer.render(this.scene, this.camera);
  }

  private adapt(ms: number): void {
    if (ms > 21) {
      this.slowFrames++;
      this.fastFrames = 0;
    } else if (ms < 14.5) {
      this.fastFrames++;
      this.slowFrames = 0;
    } else {
      this.slowFrames = Math.max(0, this.slowFrames - 1);
      this.fastFrames = Math.max(0, this.fastFrames - 1);
    }
    if (this.slowFrames > 45 && this.dyn > 0.56) {
      this.dyn = Math.max(0.55, this.dyn - 0.08);
      this.slowFrames = 0;
      this.applySize();
    } else if (this.fastFrames > 240 && this.dyn < 1) {
      this.dyn = Math.min(1, this.dyn + 0.05);
      this.fastFrames = 0;
      this.applySize();
    }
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
function grade(c: Node, post: PostControls, grain: boolean): Node {
  let rgb: Node = c.rgb;
  const lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  // Tinte partido: azul verdoso abajo, mango arriba.
  const shadowTint = vec3(0.94, 1.0, 1.07);
  const lightTint = vec3(1.06, 1.0, 0.93);
  rgb = rgb.mul(mix(shadowTint, lightTint, smoothstep(0.08, 0.72, lum)));
  // Saturacion.
  rgb = mix(vec3(lum), rgb, post.saturation as Node);
  // Contraste suave en S alrededor del gris medio.
  rgb = mix(rgb, rgb.mul(rgb).mul(float(3).sub(rgb.mul(2))), 0.16);
  // Concentracion del bateador: los bordes pierden color y se cierran.
  const d = screenUV.sub(vec2(0.5)).mul(vec2(1.0, 0.72)).length();
  const fx = post.focusFx as Node;
  const edge = smoothstep(0.22, 0.62, d);
  const l2 = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  rgb = mix(rgb, vec3(l2), edge.mul(fx).mul(0.75));
  // Vineta.
  const vig = smoothstep(0.3, 0.95, d).mul((post.vignette as Node).add(fx.mul(0.4)));
  rgb = rgb.mul(float(1).sub(vig));
  if (grain) {
    const n = fract(sin(dot(screenUV.add(fract(time)), vec2(12.9898, 78.233))).mul(43758.5453));
    rgb = rgb.add(n.sub(0.5).mul(0.028));
  }
  rgb = mix(rgb, vec3(1.0, 0.97, 0.9), (post.flash as Node).clamp(0, 1));
  return vec4(rgb, c.a);
}

export { THREE };
