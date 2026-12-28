// Memoria. Una textura ocupa dos veces: en la tarjeta de video y en el
// navegador, que se queda con la imagen abierta por si acaso. En un telefono eso
// son cientos de megas de sobra, asi que cada copia se suelta apenas sube.
// Tambien vive aqui el que desarma un lugar completo al cambiar de escenario.

import * as THREE from 'three/webgpu';

/** De cada imagen, que texturas faltan por subir. */
const faltan = new WeakMap<object, Set<THREE.Texture>>();

/** Cierra la imagen de una textura cuando todas las que la usan ya subieron. */
export function sueltaCopia(t: THREE.Texture): void {
  const im = t.source.data as unknown;
  if (typeof ImageBitmap === 'undefined' || !(im instanceof ImageBitmap)) return;
  let p = faltan.get(t.source);
  if (!p) faltan.set(t.source, (p = new Set()));
  if (p.has(t)) return;
  p.add(t);
  const pend = p;
  t.onUpdate = () => {
    pend.delete(t);
    t.onUpdate = null;
    // Al terminar el cuadro: la subida ya cerro y nadie mas la esta leyendo.
    if (!pend.size) setTimeout(() => im.close(), 0);
  };
}

export function texturas(m: THREE.Material, on: (t: THREE.Texture) => void): void {
  const o = m as unknown as Record<string, unknown>;
  for (const k of Object.keys(o)) {
    const v = o[k] as (THREE.Texture & { isNode?: boolean }) | null;
    if (v && typeof v === 'object' && v.isTexture) on(v);
  }
}

function materiales(root: THREE.Object3D, on: (m: THREE.Material, mesh: THREE.Mesh) => void): void {
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.material) return;
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) on(m, mesh);
  });
}

export function sueltaCopias(root: THREE.Object3D): void {
  materiales(root, (m) => texturas(m, sueltaCopia));
}

/** Texturas pintadas a mano que cuelgan de los nodos de un material. */
function pintadas(m: THREE.Material, on: (t: THREE.Texture) => void): void {
  const o = m as unknown as Record<string, any>;
  for (const k of Object.keys(o)) {
    const n = o[k];
    if (!n || typeof n !== 'object' || !n.isNode || typeof n.traverse !== 'function') continue;
    n.traverse((x: any) => {
      const t = x.isTextureNode ? (x.value as THREE.Texture | undefined) : undefined;
      if (t && ((t as any).isCanvasTexture || (t as any).isDataTexture)) on(t);
    });
  }
}

/** Saca algo de la escena y libera su geometria, sus materiales y, si no se comparten, sus texturas. */
export function bota(root: THREE.Object3D, compartido = false): void {
  root.removeFromParent();
  const mats = new Set<THREE.Material>();
  const geos = new Set<THREE.BufferGeometry>();
  const texs = new Set<THREE.Texture>();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (mesh.geometry) geos.add(mesh.geometry);
    if ((o as THREE.InstancedMesh).isInstancedMesh) (o as THREE.InstancedMesh).dispose();
  });
  materiales(root, (m) => mats.add(m));
  if (!compartido) {
    for (const m of mats) {
      texturas(m, (t) => texs.add(t));
      pintadas(m, (t) => texs.add(t));
    }
    for (const g of geos) g.dispose();
    for (const t of texs) t.dispose();
  }
  for (const m of mats) m.dispose();
}

/** Las pasadas intermedias de la imagen final. three no las suelta al botar la cadena que las usa. */
const pasadas: { dispose(): void }[] = [];

export function pasada<T>(n: T): T {
  pasadas.push(n as { dispose(): void });
  return n;
}

export function sueltaPasadas(): void {
  for (const n of pasadas.splice(0)) n.dispose();
}
