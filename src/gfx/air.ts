// El aire de la calle a las cinco de la tarde.
//
// Dispersion de la luz con dos especies, como en la atmosfera de verdad:
//  - Rayleigh (moleculas): dispersa mas el azul, tine de azul lo lejano.
//  - Mie (polvo, humo, humedad): casi gris, muy dirigido hacia adelante, es el
//    resplandor dorado cuando se mira hacia el sol.
// Cada pixel pierde luz por el camino (extincion por canal) y gana la que el
// aire desvia hacia la camara. El camino optico se integra con la altura.
//
// Con luz volumetrica, el tramo cercano del sol no sale de la formula sino de
// recorrer el rayo preguntandole al mapa de sombras si a ese punto le da el
// sol. Por eso los rayos se cortan de verdad en las casas y los cables.

import * as THREE from 'three/webgpu';
import {
  Fn,
  Loop,
  If,
  float,
  vec2,
  vec3,
  vec4,
  uniform,
  uv,
  dot,
  exp,
  abs,
  max,
  min,
  mix,
  select,
  smoothstep,
  length,
  output,
  positionWorld,
  cameraPosition,
  texture,
  textureSize,
  screenCoordinate,
  interleavedGradientNoise,
  getViewPosition,
  lightShadowMatrix,
  vogelDiskSample,
  rtt,
  time,
  sin,
  atan,
  tan,
  sqrt,
} from 'three/tsl';
import { pasada } from './memoria';

type Node = any;

const PI4 = 4 * Math.PI;

/** Hasta que distancia se recorre el rayo. Mas alla manda la formula. */
export const MARCH_FAR = 48;

/** Como es el aire de un lugar, en veces lo de Las Minas a las cinco de la tarde. */
export interface AirOpts {
  /** Polvo, humo y humedad. */
  calima?: number;
  /** Azul de la distancia. */
  azul?: number;
  /** Fuerza de los rayos de luz. */
  rayos?: number;
  /** Que tan hacia adelante desvia la luz el polvo, 0 a 1. */
  g?: number;
  /** El aire caliente que baila encima del asfalto: 1 con sol, 0 de noche si no se dice otra cosa. */
  calor?: number;
}

export class Air {
  readonly sunDir: Node;
  /** Luz del sol que entra al aire. */
  readonly sunE: Node;
  /** Luz del cielo, repartida en todas las direcciones. */
  readonly sky: Node;
  readonly betaR: Node;
  readonly betaM: Node;
  /** Altura a la que la calima baja a un tercio. */
  readonly hM: Node;
  readonly g: Node;
  /** Que parte del aire cercano esta al sol cuando no se recorre el rayo. */
  readonly nearLit: Node;
  /** 1 si el tramo cercano lo pone la luz volumetrica. */
  readonly marched: Node;
  /** Fuerza de los rayos. */
  readonly shafts: Node;
  /** 1 cuando la luz que manda no es el sol sino un farol, que esta ahi mismo. */
  readonly noche: Node = uniform(0);
  readonly farolP: Node = uniform(new THREE.Vector3(0, 5, -4));
  readonly farolD: Node = uniform(new THREE.Vector3(0, -1, 0));
  readonly farolE: Node = uniform(new THREE.Vector3());
  /** Coseno donde se acaba el cono y donde empieza a apagarse. */
  readonly farolCos: Node = uniform(new THREE.Vector2(0.3, 0.6));

  constructor(sunDir: THREE.Vector3, sunColor: THREE.Color, sunIntensity: number, sky: THREE.Color) {
    this.sunDir = uniform(sunDir.clone().normalize());
    this.sunE = uniform(new THREE.Vector3(sunColor.r, sunColor.g, sunColor.b).multiplyScalar(sunIntensity));
    this.sky = uniform(new THREE.Vector3(sky.r, sky.g, sky.b));
    // Los coeficientes reales de Rayleigh, multiplicados: la calle mide 60 m y
    // no 60 km. Lo que importa es la proporcion entre canales.
    this.betaR = uniform(new THREE.Vector3(5.8e-6, 13.5e-6, 33.1e-6).multiplyScalar(11));
    this.betaM = uniform(0.0007);
    this.hM = uniform(42);
    this.g = uniform(0.74);
    this.nearLit = uniform(0.45);
    this.marched = uniform(0);
    this.shafts = uniform(0.6);
  }

  /** Cambia el sol, el cielo y la calima sin rehacer ningun programa: es el mismo aire en otro lugar. */
  pon(sunDir: THREE.Vector3, sunColor: THREE.Color, sunIntensity: number, sky: THREE.Color, o: AirOpts = {}): void {
    this.sunDir.value.copy(sunDir).normalize();
    this.sunE.value.set(sunColor.r, sunColor.g, sunColor.b).multiplyScalar(sunIntensity);
    this.sky.value.set(sky.r, sky.g, sky.b);
    this.betaR.value.set(5.8e-6, 13.5e-6, 33.1e-6).multiplyScalar(11 * (o.azul ?? 1));
    this.betaM.value = 0.0007 * (o.calima ?? 1);
    this.shafts.value = o.rayos ?? 0.6;
    this.g.value = o.g ?? 0.74;
    this.noche.value = 0;
  }

  /** De noche: el sol no esta y la luz sale de un punto, con su cono. */
  ponFarol(angulo: number, penumbra: number, sky: THREE.Color, o: AirOpts = {}): void {
    this.pon(new THREE.Vector3(0, 1, 0), new THREE.Color(0, 0, 0), 0, sky, { rayos: 1, g: 0.42, ...o });
    this.farolCos.value.set(Math.cos(angulo), Math.cos(angulo * (1 - penumbra)));
    this.noche.value = 1;
  }

  mueveFarol(p: THREE.Vector3, dir: THREE.Vector3, color: THREE.Color, cd: number): void {
    this.farolP.value.copy(p);
    this.farolD.value.copy(dir);
    this.farolE.value.set(color.r, color.g, color.b).multiplyScalar(cd);
  }

  /** Cuanto del cono le toca a un punto que ve el farol en la direccion L. */
  cono(L: Node): Node {
    return smoothstep(this.farolCos.x, this.farolCos.y, dot(L.negate(), this.farolD));
  }

  /** Luz directa que le llega a un punto y de donde le llega, sin contar sombras. */
  directa(p: Node): { E: Node; L: Node } {
    const v: Node = this.farolP.sub(p).toVar();
    const d2: Node = dot(v, v).max(0.03).toVar();
    const Lf: Node = v.div(sqrt(d2)).toVar();
    const E: Node = mix(this.sunE, this.farolE.mul(this.cono(Lf)).div(d2), this.noche).toVar();
    const L: Node = select(this.noche.greaterThan(0.5), Lf, this.sunDir).toVar();
    return { E, L };
  }

  /** Funcion de fase de Mie, aproximada por Henyey y Greenstein. */
  phaseM(mu: Node): Node {
    const g = this.g;
    const g2 = g.mul(g);
    return float(1).sub(g2).div(float(PI4).mul(max(float(1).add(g2).sub(g.mul(mu).mul(2)), 1e-4).pow(1.5)));
  }

  phaseR(mu: Node): Node {
    return float(3 / (4 * PI4)).mul(float(1).add(mu.mul(mu)));
  }

  /** Nodo para scene.fogNode: apaga y tine cada superficie segun el aire que hay delante. */
  fogNode(): Node {
    return Fn(() => {
      const V: Node = positionWorld.sub(cameraPosition).toVar();
      const d: Node = length(V).max(0.001).toVar();
      const v: Node = V.div(d);
      const mu: Node = dot(v, this.sunDir);
      // Integral de una densidad que cae con la altura, a lo largo del rayo.
      const column = (H: Node): Node => {
        const k: Node = V.y.div(H).clamp(-6, 40).toVar();
        const f: Node = select(abs(k).lessThan(0.001), float(1).sub(k.mul(0.5)), float(1).sub(exp(k.negate())).div(k));
        return exp(cameraPosition.y.div(H).negate()).mul(f).mul(d);
      };
      const tM: Node = this.betaM.mul(column(this.hM)).toVar();
      const tR: Node = this.betaR.mul(column(float(1800))).toVar();
      const tau: Node = tR.add(tM).toVar();
      const T: Node = exp(tau.negate()).toVar();
      // Lo que dispersa cada especie, con su fase.
      const nearShare: Node = min(d, MARCH_FAR).div(d);
      const lit: Node = mix(float(1), select(this.marched.greaterThan(0.5), float(0), this.nearLit), nearShare);
      const scat: Node = tR.mul(this.phaseR(mu)).add(tM.mul(this.phaseM(mu)));
      const src: Node = scat.mul(this.sunE).mul(lit).add(tau.mul(this.sky));
      const S: Node = src.div(max(tau, 1e-6)).mul(float(1).sub(T)).toVar();
      // El halo del farol cuando no se recorre el rayo: la integral cerrada de
      // una luz puntual en un aire parejo.
      If(this.noche.greaterThan(0.5).and(this.marched.lessThan(0.5)), () => {
        const toL: Node = this.farolP.sub(cameraPosition).toVar();
        const tp: Node = dot(toL, v).toVar();
        const h: Node = length(toL.sub(v.mul(tp))).max(0.12).toVar();
        const ang: Node = atan(d.sub(tp).div(h)).add(atan(tp.div(h)));
        S.addAssign(this.farolE.mul(this.betaM).mul(this.shafts).mul(ang.div(h)).mul(1 / PI4));
      });
      return vec4(output.rgb.mul(T).add(S), output.a);
    })();
  }
}

export interface MarchOpts {
  steps: number;
  scale: number;
}

/** El polvo no es parejo: manchas grandes que derivan con la brisa, y mas espeso abajo. */
const polvo = (p: Node): Node => {
  const w: Node = p.mul(vec3(0.55, 0.8, 0.42)).add(vec3(time.mul(0.11), time.mul(-0.03), time.mul(0.07)));
  const dust: Node = sin(w.x.add(sin(w.z.mul(1.7)))).mul(sin(w.y.mul(1.9).add(w.z))).mul(0.28).add(1);
  return exp(p.y.max(0).mul(-0.11)).mul(dust);
};

/** Le llega luz a un punto, segun el mapa de sombra. Fuera del mapa vale `fuera`. */
const conLuz = (map: any, sm: Node, p: Node, fuera: number): Node => {
  const h: Node = sm.mul(vec4(p, 1)).toVar();
  const sc: Node = h.xyz.div(max(h.w, 1e-4)).toVar();
  const cmp: Node = texture(map.depthTexture, vec2(sc.x, sc.y.oneMinus())).compare(sc.z).r;
  const inside: Node = h.w.greaterThan(0).and(sc.x.greaterThan(0)).and(sc.x.lessThan(1)).and(sc.y.greaterThan(0)).and(sc.y.lessThan(1)).and(sc.z.greaterThan(0)).and(sc.z.lessThan(1));
  return select(inside, cmp, float(fuera));
};

/**
 * Luz volumetrica. Devuelve la textura borrosa con (luz, distancia) y una
 * funcion para sumarla a la imagen sin que se riegue por los bordes. De dia los
 * rayos son del sol. De noche salen del farol, y las muestras se reparten por
 * angulo visto desde el (Kulla y Fajardo): asi el cono sale limpio con pocas.
 */
export function volumen(
  depth: Node,
  camera: THREE.PerspectiveCamera,
  luz: THREE.DirectionalLight | THREE.SpotLight,
  air: Air,
  o: MarchOpts,
): { tex: Node; at: (uvn: Node, dist: Node) => Node } {
  const projInv: Node = uniform(camera.projectionMatrixInverse);
  const camW: Node = uniform(camera.matrixWorld);
  const camP: Node = uniform(new THREE.Vector3()).onRenderUpdate((_: any, self: any) => self.value.setFromMatrixPosition(camera.matrixWorld));
  const deFarol = (luz as THREE.SpotLight).isSpotLight === true;

  const marchFarol: Node = Fn(() => {
    const uvn: Node = uv();
    const dp: Node = depth.sample(uvn).r;
    const wp: Node = camW.mul(vec4(getViewPosition(uvn, dp, projInv), 1)).xyz;
    const ray: Node = wp.sub(camP).toVar();
    const full: Node = length(ray).max(0.01).toVar();
    const dir: Node = ray.div(full).toVar();
    const dist: Node = min(full, MARCH_FAR).toVar();
    const jit: Node = interleavedGradientNoise(screenCoordinate.xy).toVar();
    const acc: Node = float(0).toVar();
    const toL: Node = air.farolP.sub(camP).toVar();
    const tp: Node = dot(toL, dir).toVar();
    const h: Node = length(toL.sub(dir.mul(tp))).max(0.05).toVar();
    const a0: Node = atan(tp.negate().div(h)).toVar();
    const a1: Node = atan(dist.sub(tp).div(h)).toVar();
    const map: any = (luz.shadow as any).map;
    if (map && map.depthTexture) {
      const sm: Node = lightShadowMatrix(luz);
      Loop(o.steps, ({ i }: any) => {
        const t: Node = tp.add(h.mul(tan(mix(a0, a1, float(i).add(jit).div(o.steps))))).clamp(0, dist).toVar();
        const p: Node = camP.add(dir.mul(t)).toVar();
        const L: Node = air.farolP.sub(p).div(length(air.farolP.sub(p)).max(0.02)).toVar();
        acc.addAssign(conLuz(map, sm, p, 1).mul(air.cono(L)).mul(polvo(p)).mul(air.phaseM(dot(dir, L))));
      });
    }
    const k: Node = a1.sub(a0).div(h.mul(o.steps));
    return vec4(acc.mul(k).mul(air.betaM).mul(air.shafts), full.min(900), 0, 1);
  })();

  const marchSol: Node = Fn(() => {
    const uvn: Node = uv();
    const dp: Node = depth.sample(uvn).r;
    const vp: Node = getViewPosition(uvn, dp, projInv);
    const wp: Node = camW.mul(vec4(vp, 1)).xyz;
    const ray: Node = wp.sub(camP).toVar();
    const full: Node = length(ray).max(0.01).toVar();
    const dir: Node = ray.div(full).toVar();
    const dist: Node = min(full, MARCH_FAR).toVar();
    // Pasos mas cortos cerca de la camara: ahi se ven los rayos.
    const jit: Node = interleavedGradientNoise(screenCoordinate.xy).toVar();
    const acc: Node = float(0).toVar();
    const prev: Node = float(0).toVar();
    const map: any = (luz.shadow as any).map;
    if (map && map.depthTexture) {
      const sm: Node = lightShadowMatrix(luz);
      Loop(o.steps, ({ i }: any) => {
        const a: Node = float(i).add(jit).add(0.35).div(o.steps);
        const t: Node = dist.mul(mix(a, a.mul(a), 0.55)).toVar();
        const p: Node = camP.add(dir.mul(t)).toVar();
        acc.addAssign(conLuz(map, sm, p, 0.7).mul(polvo(p)).mul(t.sub(prev)));
        prev.assign(t);
      });
    }
    const mu: Node = dot(dir, air.sunDir);
    const L: Node = acc.mul(air.betaM).mul(air.phaseM(mu)).mul(air.shafts);
    return vec4(L, full.min(900), 0, 1);
  })();
  const raw: Node = pasada(rtt(deFarol ? marchFarol : marchSol, null, null, { resolutionScale: o.scale, type: THREE.HalfFloatType, depthBuffer: false } as any));
  raw.name = 'rayos';

  // Borrado que respeta los bordes de profundidad.
  const blurred: Node = Fn(() => {
    const uvn: Node = uv();
    const c: Node = raw.sample(uvn).toVar();
    const px: Node = vec2(1).div(vec2(textureSize(raw, 0)));
    const sum: Node = c.r.toVar();
    const wsum: Node = float(1).toVar();
    const phi: Node = interleavedGradientNoise(screenCoordinate.xy).mul(6.2831);
    Loop(12, ({ i }: any) => {
      const off: Node = vogelDiskSample(i, 12, phi).mul(3.6).mul(px);
      const s: Node = raw.sample(uvn.add(off)).toVar();
      const w: Node = exp(abs(s.g.sub(c.g)).div(c.g.mul(0.06).add(0.12)).negate());
      sum.addAssign(s.r.mul(w));
      wsum.addAssign(w);
    });
    return vec4(sum.div(wsum), c.g, 0, 1);
  })();
  const tex: Node = pasada(rtt(blurred, null, null, { resolutionScale: o.scale, type: THREE.HalfFloatType, depthBuffer: false } as any));
  tex.name = 'rayos_suaves';

  const at = (uvn: Node, dist: Node): Node => {
    const px: Node = vec2(1).div(vec2(textureSize(tex, 0)));
    const sum: Node = float(0).toVar();
    const ws: Node = float(0).toVar();
    for (const [x, y] of [
      [-0.5, -0.5],
      [0.5, -0.5],
      [-0.5, 0.5],
      [0.5, 0.5],
    ]) {
      const s: Node = tex.sample(uvn.add(vec2(x, y).mul(px))).toVar();
      const w: Node = exp(abs(s.g.sub(dist)).div(dist.mul(0.08).add(0.15)).negate()).add(0.0005);
      sum.addAssign(s.r.mul(w));
      ws.addAssign(w);
    }
    return sum.div(ws).mul(deFarol ? air.farolE : air.sunE);
  };
  return { tex, at };
}

/**
 * El calor que sube del asfalto: lo que se ve a ras de piso y de lejos se dobla un
 * pelo, como en una calle a pleno sol. Devuelve cuanto hay que correr la lectura.
 */
export function calima(uvn: Node, depth: Node, projInv: Node, camW: Node, fuerza: Node): Node {
  return Fn(() => {
    const vp: Node = getViewPosition(uvn, depth.sample(uvn).r, projInv).toVar();
    const lejos: Node = length(vp).toVar();
    const alto: Node = camW.mul(vec4(vp, 1)).y.toVar();
    const k: Node = smoothstep(15, 44, lejos).mul(float(1).sub(smoothstep(70, 130, lejos))).mul(float(1).sub(smoothstep(0.1, 2.6, alto))).mul(fuerza).toVar();
    const off: Node = vec2(0).toVar();
    If(k.greaterThan(0.01), () => {
      const f: Node = uvn.y.mul(210).toVar();
      const t: Node = time;
      const a: Node = sin(f.sub(t.mul(5.1)).add(sin(uvn.x.mul(38).add(t.mul(1.3))).mul(1.7)));
      const b: Node = sin(f.mul(0.57).sub(t.mul(3.7)).add(sin(uvn.x.mul(61).sub(t.mul(0.9))).mul(1.2)));
      off.assign(vec2(a.add(b.mul(0.8)).mul(0.00062), b.mul(0.00042)).mul(k));
    });
    return off;
  })();
}

// ------------------------------------------------------ desenfoque de lente

export interface LensUniforms {
  focus: Node;
  range: Node;
  bokeh: Node;
  /** Que parte del desenfoque le toca a lo que esta detras del foco. */
  far: Node;
}

/** Cuanto se desenfoca un punto segun su distancia, 0..1. */
export function cocAt(dist: Node, u: LensUniforms): Node {
  return abs(dist.sub(u.focus)).div(max(u.range, 0.05)).clamp(0, 1).mul(select(dist.greaterThan(u.focus), u.far, float(1)));
}

/**
 * Desenfoque de lente a media resolucion. Primero se achica la imagen y se
 * guarda la distancia al lado del color, asi cada muestra del circulo cuesta
 * una sola lectura y las motas chiquitas no dejan puntos sueltos. Lo que esta
 * delante y fuera de foco se riega por encima de lo nitido, lo de atras no.
 */
export function lensBlur(color: Node, distAt: (uvn: Node) => Node, u: LensUniforms, taps: number, scale = 0.5): Node {
  const small: Node = Fn(() => {
    const uvn: Node = uv();
    const px: Node = vec2(1).div(vec2(textureSize(color, 0)));
    const sum: Node = vec3(0).toVar();
    const ws: Node = float(0).toVar();
    for (const [x, y] of [
      [-0.5, -0.5],
      [0.5, -0.5],
      [-0.5, 0.5],
      [0.5, 0.5],
    ]) {
      const c: Node = color.sample(uvn.add(vec2(x, y).mul(px).mul(1.5))).rgb.toVar();
      const w: Node = float(1).div(max(c.r, max(c.g, c.b)).add(1));
      sum.addAssign(c.mul(w));
      ws.addAssign(w);
    }
    return vec4(sum.div(ws), distAt(uvn).min(900));
  })();
  const half: Node = pasada(rtt(small, null, null, { resolutionScale: scale, type: THREE.HalfFloatType, depthBuffer: false } as any));
  half.name = 'lente_chica';
  const node: Node = Fn(() => {
    const uvn: Node = uv();
    const size: Node = vec2(textureSize(half, 0));
    const px: Node = vec2(1).div(size);
    // Radio del circulo en puntos de la imagen achicada.
    const R: Node = u.bokeh.mul(size.y).mul(0.0125).toVar();
    const here: Node = half.sample(uvn).toVar();
    const d0: Node = here.a.toVar();
    const c0: Node = cocAt(d0, u).toVar();
    const phi: Node = interleavedGradientNoise(screenCoordinate.xy).mul(6.2831);
    const base: Node = here.rgb.toVar();
    const w0: Node = float(1).div(float(1).add(max(base.r, max(base.g, base.b)))).mul(0.6).toVar();
    const sum: Node = base.mul(w0).toVar();
    const ws: Node = w0.toVar();
    const near: Node = float(0).toVar();
    If(R.greaterThan(0.3), () => {
      Loop(taps, ({ i }: any) => {
        const q: Node = vogelDiskSample(i, taps, phi).toVar();
        const s: Node = half.sample(uvn.add(q.mul(R).mul(px))).toVar();
        const c: Node = cocAt(s.a, u).toVar();
        // Un punto de atras no puede regarse mas que el que lo tapa.
        const front: Node = s.a.lessThan(d0.mul(0.94));
        const reach: Node = select(front, c, min(c, c0.mul(1.6).add(0.02)));
        const r: Node = length(q);
        const w: Node = smoothstep(r.sub(0.22), r.add(0.06), reach).toVar();
        const lum: Node = max(s.r, max(s.g, s.b));
        const k: Node = w.div(lum.add(1));
        sum.addAssign(s.rgb.mul(k));
        ws.addAssign(k);
        near.addAssign(select(front, w, float(0)));
      });
    });
    const cover: Node = near.div(taps).mul(2.2).clamp(0, 1);
    const amount: Node = max(smoothstep(0.06, 0.32, c0), cover).mul(smoothstep(0.3, 0.8, R));
    return vec4(sum.div(ws), amount);
  })();
  const t: Node = pasada(rtt(node, null, null, { resolutionScale: scale, type: THREE.HalfFloatType, depthBuffer: false } as any));
  t.name = 'lente';
  return t;
}

/** Lee el desenfoque promediando vecinos: quita el punteado de las luces chiquitas. */
export function lensAt(tex: Node, uvn: Node): Node {
  const px: Node = vec2(1).div(vec2(textureSize(tex, 0)));
  const s = (x: number, y: number): Node => tex.sample(uvn.add(vec2(x, y).mul(px)));
  return s(-1.25, -0.5).add(s(0.5, -1.25)).add(s(1.25, 0.5)).add(s(-0.5, 1.25)).mul(0.25);
}

// ------------------------------------------------- desenfoque de movimiento

/**
 * Desenfoque de movimiento por reconstruccion (McGuire 2012): la imagen se
 * parte en cuadros, cada uno guarda su velocidad mas alta y la de sus vecinos,
 * y solo ahi se riega el color. Lo quieto queda intacto y no cuesta.
 */
export function motionTiles(vel: Node, tile: number): Node {
  const toUv = vec2(0.5, -0.5);
  const tiles: Node = Fn(() => {
    const uvn: Node = uv();
    const cell: Node = vec2(1).div(vec2(textureSize(vel, 0))).mul(tile);
    const best: Node = vec2(0).toVar();
    const bl: Node = float(0).toVar();
    const N = 6;
    Loop({ start: 0, end: N, type: 'int' } as any, { start: 0, end: N, type: 'int' } as any, ({ i, j }: any) => {
      const o: Node = vec2(float(i), float(j)).add(0.5).div(N).sub(0.5);
      const v: Node = vel.sample(uvn.add(o.mul(cell))).xy.toVar();
      const l: Node = dot(v, v).toVar();
      If(l.greaterThan(bl), () => {
        bl.assign(l);
        best.assign(v);
      });
    });
    return vec4(best.mul(toUv), 0, 1);
  })();
  const optT: any = { resolutionScale: 1 / tile, type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
  const tMax: Node = pasada(rtt(tiles, null, null, optT));
  tMax.name = 'mov_cuadros';
  const neigh: Node = Fn(() => {
    const uvn: Node = uv();
    const px: Node = vec2(1).div(vec2(textureSize(tMax, 0)));
    const best: Node = vec2(0).toVar();
    const bl: Node = float(0).toVar();
    Loop({ start: -1, end: 2, type: 'int' } as any, { start: -1, end: 2, type: 'int' } as any, ({ i, j }: any) => {
      const v: Node = tMax.sample(uvn.add(vec2(float(i), float(j)).mul(px))).xy.toVar();
      const l: Node = dot(v, v).toVar();
      If(l.greaterThan(bl), () => {
        bl.assign(l);
        best.assign(v);
      });
    });
    return vec4(best, 0, 1);
  })();
  const nMax: Node = pasada(rtt(neigh, null, null, optT));
  nMax.name = 'mov_vecinos';
  return nMax;
}

/** Color del pixel con su desenfoque de movimiento. `shutter` 1 = todo el recorrido del cuadro. */
export function motionResolve(color: Node, vel: Node, tiles: Node, distAt: (uvn: Node) => Node, shutter: Node, taps: number, donde: Node = uv()): Node {
  return Fn(() => {
    const uvn: Node = donde;
    const size: Node = vec2(textureSize(color, 0)).toVar();
    const c0: Node = color.sample(uvn).toVar();
    // Se corre un poco la lectura del cuadro vecino para que no se vea la cuadricula.
    const jit: Node = interleavedGradientNoise(screenCoordinate.xy).sub(0.5).toVar();
    const tpx: Node = vec2(1).div(vec2(textureSize(tiles, 0)));
    const vN: Node = tiles.sample(uvn.add(tpx.mul(jit.mul(0.5)))).xy.mul(shutter).toVar();
    const lenN: Node = length(vN.mul(size)).toVar();
    // Tope para que un corte de camara no embarre la pantalla.
    const lim: Node = size.y.mul(0.11);
    vN.mulAssign(min(float(1), lim.div(max(lenN, 0.001))));
    lenN.assign(min(lenN, lim));
    const rgb: Node = c0.rgb.toVar();
    If(lenN.greaterThan(1.2), () => {
      const d0: Node = distAt(uvn).toVar();
      const v0: Node = vel.sample(uvn).xy.mul(vec2(0.5, -0.5)).mul(shutter).mul(size);
      const l0: Node = length(v0).max(0.5).toVar();
      const w0: Node = float(1).div(l0).mul(1.4).toVar();
      const sum: Node = c0.rgb.mul(w0).toVar();
      const ws: Node = w0.toVar();
      Loop(taps, ({ i }: any) => {
        const t: Node = float(i).add(0.5).add(jit).div(taps).sub(0.5).toVar();
        const at: Node = uvn.add(vN.mul(t)).toVar();
        const far: Node = abs(t).mul(lenN).toVar();
        const d: Node = distAt(at).toVar();
        const lv: Node = length(vel.sample(at).xy.mul(vec2(0.5, -0.5)).mul(shutter).mul(size)).max(0.5).toVar();
        const soft: Node = d0.mul(0.03).add(0.05);
        const f: Node = float(1).sub(d.sub(d0).div(soft)).clamp(0, 1); // la muestra va delante
        const b: Node = float(1).sub(d0.sub(d).div(soft)).clamp(0, 1); // la muestra va detras
        const cone = (dist: Node, l: Node): Node => float(1).sub(dist.div(l.mul(0.5))).clamp(0, 1);
        const cyl = (dist: Node, l: Node): Node => float(1).sub(smoothstep(l.mul(0.475), l.mul(0.525), dist));
        const a: Node = f.mul(cone(far, lv)).add(b.mul(cone(far, l0))).add(cyl(far, lv).mul(cyl(far, l0)).mul(2));
        sum.addAssign(color.sample(at).rgb.mul(a));
        ws.addAssign(a);
      });
      rgb.assign(sum.div(ws));
    });
    return vec4(rgb, c0.a);
  })();
}
