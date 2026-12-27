// Lo que le pasa al lente en los momentos grandes: el aire que empuja un batazo,
// los colores que se separan en los bordes, la imagen que se riega hacia el golpe
// y el sol metiendose en el vidrio. Todo va en la pasada final y, cuando no esta
// pasando nada, cuesta una sola lectura.

import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  Loop,
  float,
  vec2,
  vec3,
  uniform,
  uv,
  dot,
  exp,
  abs,
  max,
  mix,
  pow,
  sin,
  atan,
  length,
  smoothstep,
  texture,
  screenCoordinate,
  interleavedGradientNoise,
} from 'three/tsl';
import type { StageGeom } from '../sim/field';

type Node = any;

/** Cuanto tarda en pasar la onda de un batazo, en segundos de reloj. */
const ONDA = 0.62;

export class Cine {
  /** Donde esta el golpe en la pantalla. */
  readonly centro: Node = uniform(new THREE.Vector2(0.5, 0.5));
  readonly aspecto: Node = uniform(16 / 9);
  /** La imagen se riega hacia el golpe. */
  readonly radial: Node = uniform(0);
  /** Los colores se separan hacia los bordes. */
  readonly prisma: Node = uniform(0);
  /** La onda: por donde va (en altos de pantalla), con cuanta fuerza dobla y que tan ancha es. */
  readonly onda: Node = uniform(new THREE.Vector3(0, 0, 0.1));
  /** El corazon: un pulso oscuro en los bordes. */
  readonly latido: Node = uniform(0);
  /** El tiempo frenado: lo de los lados pierde color y se enfria. */
  readonly frio: Node = uniform(0);
  /** El sol en la pantalla, y cuanto se mete en el lente. */
  readonly sol: Node = uniform(new THREE.Vector3(0.5, 1.4, 0));
  readonly solColor: Node = uniform(new THREE.Vector3(1, 0.8, 0.5));
  /** El chispazo del golpe: un rayo acostado, como en los lentes de cine. */
  readonly chispa: Node = uniform(new THREE.Vector3(0.5, 0.5, 0));
  /** El aire caliente que baila encima del asfalto, 0 a 1. */
  readonly calor: Node = uniform(1);
  private sucio: THREE.Texture | null = null;

  private punto = new THREE.Vector3();
  private hay = false;
  private ondaT = 9;
  private ondaK = 0;
  private radialK = 0;
  private prismaK = 0;
  private chispaK = 0;
  /** Lo que se quiere mantener, sin que se apague solo. */
  private sostenido = { radial: 0, prisma: 0, frio: 0 };
  private visible = 0;
  private tmp = new THREE.Vector3();
  private dir = new THREE.Vector3();

  /** Un golpe en ese punto del mundo. `k` de 0 a 1: rolin flojo a jonron. */
  golpe(p: { x: number; y: number; z: number }, k: number): void {
    this.punto.set(p.x, p.y, p.z);
    this.hay = true;
    this.ondaT = 0;
    this.ondaK = 0.028 * k;
    this.radialK = Math.max(this.radialK, 0.12 * k);
    this.prismaK = Math.max(this.prismaK, 0.045 * k);
    this.chispaK = Math.max(this.chispaK, k);
  }

  /** Hacia donde mira todo mientras el tiempo esta frenado. */
  hacia(p: { x: number; y: number; z: number }): void {
    this.punto.set(p.x, p.y, p.z);
    this.hay = true;
  }

  /** Efecto que se queda puesto mientras alguien lo pida. */
  pon(o: { radial?: number; prisma?: number; frio?: number }): void {
    Object.assign(this.sostenido, o);
  }

  limpia(): void {
    this.ondaT = 9;
    this.radialK = this.prismaK = this.chispaK = 0;
    this.sostenido.radial = this.sostenido.prisma = this.sostenido.frio = 0;
    this.latido.value = 0;
    this.hay = false;
  }

  /** Una vez por cuadro, con la camara ya puesta. */
  update(dt: number, cam: THREE.PerspectiveCamera, sol: THREE.Vector3 | null, geom: StageGeom | null): void {
    this.aspecto.value = cam.aspect;
    const c = this.centro.value as THREE.Vector2;
    if (this.hay) {
      const q = this.tmp.copy(this.punto).project(cam);
      if (q.z < 1) c.set(Math.max(-0.2, Math.min(1.2, q.x * 0.5 + 0.5)), Math.max(-0.2, Math.min(1.2, 0.5 - q.y * 0.5)));
    } else c.set(0.5, 0.5);
    this.ondaT += dt;
    const u = Math.min(1, this.ondaT / ONDA);
    this.onda.value.set(0.04 + 1.5 * (1 - (1 - u) * (1 - u)), this.ondaK * (1 - u) * (1 - u), 0.06 + 0.16 * u);
    const cae = Math.exp(-dt * 7);
    this.radialK *= cae;
    this.prismaK *= Math.exp(-dt * 5);
    this.chispaK *= Math.exp(-dt * 8);
    const S = this.sostenido;
    const k = Math.min(1, dt * 9);
    this.radial.value += (Math.max(this.radialK, S.radial) - this.radial.value) * Math.max(k, this.radialK > this.radial.value ? 1 : 0);
    this.prisma.value += (Math.max(this.prismaK, S.prisma) - this.prisma.value) * Math.max(k, this.prismaK > this.prisma.value ? 1 : 0);
    this.frio.value += (S.frio - this.frio.value) * k;
    this.latido.value *= Math.exp(-dt * 6);
    this.chispa.value.set(c.x, c.y, this.chispaK < 0.01 ? 0 : this.chispaK);
    this.miraAlSol(dt, cam, sol, geom);
  }

  /** Donde cae el sol en la pantalla y si alguna casa lo tapa. */
  private miraAlSol(dt: number, cam: THREE.PerspectiveCamera, sol: THREE.Vector3 | null, geom: StageGeom | null): void {
    let ve = 0;
    if (sol) {
      const d = this.dir.copy(sol).normalize();
      const f = cam.getWorldDirection(this.tmp).dot(d);
      if (f > 0.55) {
        const q = this.tmp.copy(cam.position).addScaledVector(d, 400).project(cam);
        const x = q.x * 0.5 + 0.5;
        const y = 0.5 - q.y * 0.5;
        this.sol.value.x = x;
        this.sol.value.y = y;
        // Fuera del cuadro todavia moja el lente, cada vez menos.
        const fuera = Math.max(0, -x, x - 1, -y, y - 1);
        ve = Math.max(0, 1 - fuera / 0.75) ** 2;
        if (ve > 0 && geom) ve *= libre(geom, cam.position, d);
      }
    }
    this.visible += (ve - this.visible) * Math.min(1, dt * 14);
    this.sol.value.z = this.visible < 0.004 ? 0 : this.visible;
  }

  /** Corte de camara: el sol no se apaga de a poquito. */
  corta(): void {
    this.visible = -1;
  }

  /** El vidrio con sus dedos y su polvo: solo se nota cuando le pega la luz. */
  textura(): THREE.Texture {
    if (this.sucio) return this.sucio;
    const W = 512;
    const H = 288;
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    const g = c.getContext('2d')!;
    g.fillStyle = '#000';
    g.fillRect(0, 0, W, H);
    let s = 20031216;
    const r = (): number => ((s = (s * 48271) % 2147483647) / 2147483647);
    g.globalCompositeOperation = 'lighter';
    // Manchas grandes y suaves, de haberlo limpiado con la franela.
    for (let i = 0; i < 46; i++) {
      const x = r() * W;
      const y = r() * H;
      const R = 14 + r() * r() * 80;
      const k = g.createRadialGradient(x, y, 0, x, y, R);
      const a = 0.03 + r() * 0.07;
      k.addColorStop(0, `rgba(255,255,255,${a})`);
      k.addColorStop(0.7, `rgba(255,255,255,${a * 0.6})`);
      k.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = k;
      g.fillRect(x - R, y - R, R * 2, R * 2);
    }
    // Discos fuera de foco: gotas secas.
    for (let i = 0; i < 90; i++) {
      const x = r() * W;
      const y = r() * H;
      const R = 2 + r() * r() * 13;
      g.beginPath();
      g.arc(x, y, R, 0, Math.PI * 2);
      g.fillStyle = `rgba(255,255,255,${0.04 + r() * 0.12})`;
      g.fill();
      if (R > 6) {
        g.strokeStyle = `rgba(255,255,255,${0.06 + r() * 0.1})`;
        g.lineWidth = 0.8;
        g.stroke();
      }
    }
    // Polvo y pelusas.
    for (let i = 0; i < 260; i++) {
      g.fillStyle = `rgba(255,255,255,${0.12 + r() * 0.4})`;
      g.fillRect(r() * W, r() * H, 0.6 + r(), 0.6 + r());
    }
    g.lineCap = 'round';
    for (let i = 0; i < 22; i++) {
      const x = r() * W;
      const y = r() * H;
      g.beginPath();
      g.moveTo(x, y);
      g.quadraticCurveTo(x + (r() - 0.5) * 30, y + (r() - 0.5) * 30, x + (r() - 0.5) * 50, y + (r() - 0.5) * 34);
      g.strokeStyle = `rgba(255,255,255,${0.08 + r() * 0.14})`;
      g.lineWidth = 0.7;
      g.stroke();
    }
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.NoColorSpace;
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.generateMipmaps = false;
    t.name = 'vidrio';
    this.sucio = t;
    return t;
  }
}

/** Que parte del sol se ve desde ahi, 0 a 1, contando solo las casas. */
function libre(geom: StageGeom, o: THREE.Vector3, d: THREE.Vector3): number {
  let n = 0;
  for (const [a, b] of [
    [0, 0],
    [0.007, 0.004],
    [-0.006, 0.007],
  ]) {
    const x = d.x + a * d.z;
    const y = d.y + b;
    const z = d.z - a * d.x;
    let tapa = false;
    for (const q of geom.boxes) {
      const rx = o.x - q.c.x;
      const rz = o.z - q.c.z;
      const ox = rx * q.cos - rz * q.sin;
      const oz = rx * q.sin + rz * q.cos;
      const oy = o.y - q.c.y;
      const dx = x * q.cos - z * q.sin;
      const dz = x * q.sin + z * q.cos;
      let t0 = 0.05;
      let t1 = 300;
      const corta = (p: number, v: number, h: number): boolean => {
        if (Math.abs(v) < 1e-6) return Math.abs(p) > h;
        const i = 1 / v;
        const u = (-h - p) * i;
        const w = (h - p) * i;
        t0 = Math.max(t0, Math.min(u, w));
        t1 = Math.min(t1, Math.max(u, w));
        return t0 > t1;
      };
      if (corta(ox, dx, q.h.x) || corta(oy, y, q.h.y) || corta(oz, dz, q.h.z)) continue;
      tapa = true;
      break;
    }
    if (!tapa) n++;
  }
  return n / 3;
}

/** La imagen vista por el lente: onda de choque, regado hacia el golpe y colores separados. */
export function porElLente(src: Node, c: Cine, taps: number): Node {
  return Fn(() => {
    const asp: Node = vec2(c.aspecto, 1);
    const p: Node = uv().toVar();
    const d: Node = p.sub(c.centro).mul(asp).toVar();
    const r: Node = length(d).max(1e-4).toVar();
    If(c.onda.y.greaterThan(0.0003), () => {
      const x: Node = r.sub(c.onda.x).div(c.onda.z).toVar();
      p.subAssign(d.div(r).mul(x.mul(exp(x.mul(x).negate()))).mul(c.onda.y).div(asp));
    });
    const rgb: Node = src.sample(p).rgb.toVar();
    const k: Node = c.radial.add(c.prisma).toVar();
    If(k.greaterThan(0.0015), () => {
      const j: Node = interleavedGradientNoise(screenCoordinate.xy).toVar();
      const v: Node = c.centro.sub(p).mul(smoothstep(0.03, 0.7, r)).mul(k).toVar();
      const separa: Node = c.prisma.div(k).toVar();
      const sum: Node = vec3(0).toVar();
      const ws: Node = vec3(0).toVar();
      Loop(taps, ({ i }: any) => {
        const t: Node = float(i).add(j).div(taps).toVar();
        const s: Node = src.sample(p.add(v.mul(t.sub(separa.mul(0.5))))).rgb;
        const w: Node = mix(vec3(1), vec3(max(0, float(1).sub(t.mul(2))).add(0.04), float(1).sub(abs(t.mul(2).sub(1))).add(0.04), max(0, t.mul(2).sub(1)).add(0.04)), separa).toVar();
        sum.addAssign(s.mul(w));
        ws.addAssign(w);
      });
      rgb.assign(sum.div(ws));
    });
    return rgb;
  })();
}

/** Lo que la luz fuerte deja en el vidrio: velo, rayo acostado, fantasmas y la mugre del lente. */
export function destello(c: Cine): Node {
  const vidrio: Node = texture(c.textura());
  return Fn(() => {
    const asp: Node = vec2(c.aspecto, 1);
    const p: Node = uv();
    const out: Node = vec3(0).toVar();
    If(c.sol.z.greaterThan(0.002), () => {
      const d: Node = p.sub(c.sol.xy).mul(asp).toVar();
      const r: Node = length(d).toVar();
      const ay: Node = abs(d.y);
      const ax: Node = abs(d.x);
      const s: Node = vec3(0).toVar();
      // El resplandor y las puntas del diafragma.
      s.addAssign(vec3(1, 0.86, 0.62).mul(exp(r.mul(-2.6)).mul(0.16).add(exp(r.mul(-9)).mul(0.5))));
      const an: Node = atan(d.y, d.x);
      const puntas: Node = pow(abs(sin(an.mul(4).add(0.4))), 26).mul(0.6).add(pow(abs(sin(an.mul(7).sub(0.9))), 60).mul(0.4));
      s.addAssign(vec3(1, 0.9, 0.72).mul(puntas).mul(exp(r.mul(-7))).mul(0.55));
      // El rayo acostado.
      s.addAssign(vec3(1, 0.72, 0.4).mul(exp(ay.mul(-150)).mul(exp(ax.mul(-2.1))).mul(0.42)));
      s.addAssign(vec3(0.55, 0.74, 1).mul(exp(ay.mul(-46)).mul(exp(ax.mul(-1.5))).mul(0.05)));
      // Los fantasmas caen en la linea que va del sol al otro lado del centro.
      const eje: Node = vec2(0.5).sub(c.sol.xy).toVar();
      const disco = (k: number, R: number, borde: number, col: Node, f: number): void => {
        const q: Node = length(p.sub(c.sol.xy.add(eje.mul(k))).mul(asp));
        const lleno: Node = smoothstep(R, R * 0.93, q);
        s.addAssign(col.mul(lleno.mul(mix(float(borde), float(1), smoothstep(R * 0.45, R * 0.97, q)))).mul(f));
      };
      disco(0.55, 0.035, 0.7, vec3(1, 0.62, 0.3), 0.05);
      // Ninguno cerca del centro: ahi casi siempre hay alguien, y una mancha en la ropa distrae.
      disco(2.85, 0.075, 0.35, vec3(0.45, 0.85, 0.6), 0.026);
      disco(1.72, 0.024, 0.8, vec3(1, 0.5, 0.35), 0.02);
      disco(2.05, 0.15, 0.2, vec3(0.5, 0.62, 1), 0.022);
      disco(2.5, 0.055, 0.5, vec3(1, 0.75, 0.4), 0.035);
      // Un aro grande con el arcoiris en el borde.
      const q: Node = length(p.sub(c.sol.xy.add(eje.mul(2.3))).mul(asp)).toVar();
      const aro = (R: number): Node => exp(abs(q.sub(R)).mul(-46));
      s.addAssign(vec3(aro(0.47), aro(0.455), aro(0.44)).mul(0.03));
      out.addAssign(s.mul(c.solColor).mul(c.sol.z));
    });
    If(c.chispa.z.greaterThan(0.002), () => {
      const d: Node = p.sub(c.chispa.xy).mul(asp).toVar();
      const f: Node = c.chispa.z.toVar();
      const ay: Node = abs(d.y);
      const ax: Node = abs(d.x);
      const largo: Node = exp(ax.mul(-1.7).div(f.max(0.05)));
      out.addAssign(vec3(0.62, 0.8, 1).mul(exp(ay.mul(-210)).mul(largo)).mul(f).mul(1.9));
      out.addAssign(vec3(1, 0.86, 0.6).mul(exp(ay.mul(-60)).mul(largo).mul(0.22).add(exp(length(d).mul(-13)).mul(0.9))).mul(f));
    });
    // La mugre solo se prende donde hay luz regada.
    const m: Node = vidrio.sample(p).r;
    return out.mul(float(0.82).add(m.mul(2.4)));
  })();
}

/** El color de los momentos grandes, ya en pantalla. */
export function animo(rgb0: Node, c: Cine, d: Node): Node {
  let rgb: Node = rgb0;
  const lum: Node = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  // El tiempo frenado: todo se enfria un pelo, mas hacia los bordes, y se marca un poco mas.
  const lado: Node = smoothstep(0.3, 0.75, d);
  const f: Node = c.frio;
  rgb = mix(rgb, vec3(lum).mul(vec3(0.9, 0.99, 1.1)), lado.mul(0.4).add(0.16).mul(f));
  rgb = mix(rgb, rgb.mul(rgb).mul(float(3).sub(rgb.mul(2))), f.mul(0.2));
  // El corazon: se cierran los bordes, con un pelo de rojo.
  const l: Node = c.latido.mul(smoothstep(0.2, 0.62, d));
  return rgb.mul(vec3(1).sub(vec3(0.42, 0.66, 0.7).mul(l)));
}
