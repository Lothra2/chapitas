// Que velocidad escribe en pantalla lo que es transparente. El polvo, las
// chispas y los destellos no se mueven por si solos para el desenfoque: si
// escribieran su propia velocidad, el fondo que se ve detras saldria regado en
// un cuadro. Aqui solo cuentan lo que se mueve la camara.

import * as THREE from 'three/webgpu';
import { mrt, uniform, vec4, positionView, cameraWorldMatrix, cameraProjectionMatrix } from 'three/tsl';

type Node = any;

const before: Node = uniform(new THREE.Matrix4());
const now = new THREE.Matrix4();
let primed = false;

/** Una vez por cuadro, justo antes de dibujar. */
export function trackCamera(cam: THREE.PerspectiveCamera): void {
  cam.updateMatrixWorld();
  if (primed) before.value.copy(now);
  now.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  if (!primed) before.value.copy(now);
  primed = true;
}

/** Olvida el cuadro anterior: un corte de camara no es un movimiento. */
export function cutCamera(): void {
  primed = false;
}

/** Si la camara acaba de cortar y todavia no se ha dibujado. */
export function camaraCorto(): boolean {
  return !primed;
}

/** El material solo aporta el movimiento de la camara al desenfoque. */
export function cameraMotionOnly<T extends THREE.Material>(m: T): T {
  const v: Node = vec4(positionView, 1);
  const a: Node = (cameraProjectionMatrix as Node).mul(v);
  const b: Node = before.mul((cameraWorldMatrix as Node).mul(v));
  (m as any).mrtNode = mrt({ velocity: a.xy.div(a.w).sub(b.xy.div(b.w)) } as any);
  return m;
}

/** Para lo que se mueve en el vertice por su cuenta: `delta` es lo que avanzo en el mundo desde el cuadro anterior. */
export function movimientoPropio<T extends THREE.Material>(m: T, delta: Node): T {
  const v: Node = vec4(positionView, 1);
  const a: Node = (cameraProjectionMatrix as Node).mul(v);
  const b: Node = before.mul((cameraWorldMatrix as Node).mul(v).sub(vec4(delta, 0)));
  (m as any).mrtNode = mrt({ velocity: a.xy.div(a.w).sub(b.xy.div(b.w)) } as any);
  return m;
}
