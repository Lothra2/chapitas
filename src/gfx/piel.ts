// La piel y los ojos de los personajes. Dos cosas que un material comun no
// sabe y que a pleno sol delatan a un muneco:
//  - la piel brilla menos que un plastico, y el pelo pintado (cejas, bigote,
//    barba) casi nada: si brilla igual, el sol lo lava y las cejas desaparecen;
//  - el ojo vive metido debajo del parpado: el blanco no es blanco, arriba
//    siempre tiene sombra, y la boca por dentro es oscura.

import * as THREE from 'three/webgpu';
import {
  diffuseColor,
  float,
  luminance,
  materialColor,
  metalness,
  mix,
  normalWorld,
  roughness,
  smoothstep,
  specularColor,
  specularColorBlended,
  specularF90,
  step,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

type Node = any;

/** Cuanto brilla el material, de 0 a 1 sobre lo normal, y cuanta aspereza se le suma. */
function especular(m: any, cuanto: () => Node, aspero: (() => Node) | null): void {
  m.setupSpecular = () => {
    const k: Node = cuanto();
    const f0: Node = vec3(0.04).mul(k);
    (specularColor as Node).assign(f0);
    (specularColorBlended as Node).assign(mix(f0, (diffuseColor as Node).rgb, metalness as Node));
    (specularF90 as Node).assign(k);
    if (aspero) (roughness as Node).assign((roughness as Node).add(aspero()).clamp(0.05, 1));
  };
}

function piel(m: any): void {
  // Pelo pintado sobre la piel: se reconoce por lo oscuro.
  const pelo = (): Node => smoothstep(float(0.05), float(0.014), luminance((diffuseColor as Node).rgb));
  especular(m, () => mix(float(0.62), float(0.14), pelo()), () => pelo().mul(0.25).add(0.04));
}

/** Pelo, ojos, dientes y pestanas comparten un atlas con el mismo orden en todos los personajes. */
function detalle(m: any): void {
  const p: Node = uv();
  const caja = (u0: number, u1: number, v0: number, v1: number): Node =>
    step(float(u0), p.x).mul(step(p.x, float(u1))).mul(step(float(v0), p.y)).mul(step(p.y, float(v1)));
  const ojo = caja(0.5, 0.75, 0.5, 0.75);
  const boca = caja(0.75, 1, 0.5, 0.75).add(caja(0.875, 1, 0.75, 1)).clamp(0, 1);
  // Distancia al centro del iris mas cercano.
  const iris = p.sub(vec2(0.676, 0.573)).length().min(p.sub(vec2(0.5725, 0.6775)).length());
  const blanco = smoothstep(float(0.028), float(0.036), iris);
  // Sombra del parpado: lo que mira hacia arriba queda tapado.
  const tapa = smoothstep(float(-0.1), float(0.62), (normalWorld as Node).y).mul(0.62).oneMinus();
  // El iris va bastante mas oscuro que el blanco: si se parecen, de lejos el ojo es una mancha clara.
  const tonoOjo = mix(vec3(0.62, 0.53, 0.47), vec3(0.5, 0.465, 0.44), blanco).mul(tapa);
  // Al sol el pelo negro sigue siendo negro, igual que la raiz pintada en la piel. La gorra va en
  // el mismo material y se reconoce porque si tiene color.
  const c: Node = (materialColor as Node).rgb;
  const gorra = smoothstep(float(0.05), float(0.12), c.r.max(c.g).max(c.b).sub(c.r.min(c.g).min(c.b)));
  const tono = mix(mix(mix(vec3(0.5, 0.46, 0.43), vec3(1), gorra), tonoOjo, ojo), vec3(0.5, 0.42, 0.4), boca);
  m.colorNode = (materialColor as Node).mul(vec4(tono, 1));
  especular(m, () => mix(float(1), float(0.4), ojo.add(boca).clamp(0, 1)), null);
}

/** Aplica lo de arriba a los materiales que correspondan de un personaje. */
export function vistePiel(root: THREE.Object3D): void {
  const hechos = new Set<THREE.Material>();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      if (hechos.has(m)) continue;
      hechos.add(m);
      if (/skin/i.test(m.name)) piel(m);
      else if (/detail/i.test(m.name)) detalle(m);
    }
  });
}
