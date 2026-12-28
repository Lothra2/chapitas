// El escenario: carga la calle horneada (geometria, mapas de luz, cielo,
// sondas y colisiones) y monta el sol, las sombras y el aire. Si los archivos
// no estan, arma una calle de respaldo para que el juego siempre abra.

import * as THREE from 'three/webgpu';
import { vec3, uniform, positionWorld, renderGroup, smoothstep } from 'three/tsl';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import type { Gfx } from './renderer';
import { Air, AirOpts } from './air';
import { ProbeGrid, StageLight, staticMaterial, clearMaterialCache, ProbeJson, RELLENO, MARGEN } from './lighting';
import { Farol, FarolJson, luzDeFarol } from './farol';
import { halo, type NocheJson } from './noche';
import type { HojasJson } from './hojas';
import type { SitioJson } from './gentio';
import type { CervezaJson } from './cervezas';
import { bota, sueltaCopia } from './memoria';
import { StageGeom, defaultStage, stageFromJson, FIELD, StageJson } from '../sim/field';
import { V3, v3 } from '../sim/vec';
import { loadGLB } from './props';
import { binario } from '../core/binario';

type Node = any;

export interface Spot {
  p: V3;
  facing: number;
  /** Hay donde sentarse. */
  sit?: boolean;
  /** El banco ya viene en el escenario: no hace falta traer un cuñete. */
  propio?: boolean;
}

/** Que anda por el cielo de cada lugar. */
export interface VidaJson {
  guacamayas?: boolean;
  papagayos?: boolean;
  zamuros?: boolean;
}

/** Donde se acumula lo menudo. Lo que un lugar no diga va contra el brocal y las casas. */
export interface MenudoJson {
  /** Montoncitos de chapas: [x, z, cuanto se riegan]. */
  chapas?: number[][];
  /** Hileras de monte: [x, alto del piso, desde z, hasta z, peso]. */
  monte?: number[][];
}

export interface StageInfo {
  id: string;
  name: string;
  geom: StageGeom;
  sunDir: THREE.Vector3;
  sunColor: THREE.Color;
  sunIntensity: number;
  exposure: number;
  probes: ProbeGrid;
  light: StageLight;
  spots: Spot[];
  landmarks: Record<string, V3>;
  group: THREE.Group;
  baked: boolean;
  /** La luz de la noche, si aqui es de noche. */
  farol: Farol | null;
  /** De donde le llega la luz a un punto: del sol, o del farol que tenga cerca. */
  luzEn(p: THREE.Vector3): THREE.Vector3;
  vida: VidaJson;
  /** Lo que trae el escenario para mover: los balancines. */
  animados: unknown;
  /** Lo menudo que se riega por codigo: chapas viejas y monte. */
  menudo: MenudoJson;
  /** La luz de las hojas, si el lugar trae copas con su normal hacia afuera. */
  hojas: HojasJson | null;
  /** Las luces que se mueven solas: carros que pasan lejos y camaras en la tribuna. */
  noche: NocheJson;
  /** Donde se para la gente que no juega, los mejores sitios de primeros. */
  gentio: SitioJson[];
  /** Las cervezas que esa gente dejo por ahi. */
  cervezas: CervezaJson[];
  /** Las maletas abiertas con el equipo prendido. */
  cornetas: V3[];
  /** Las cavas con hielo. */
  cavas: V3[];
  /** Lo desarma y suelta su memoria. */
  dispose(): void;
}

interface FullStageJson extends StageJson {
  title?: string;
  vida?: VidaJson;
  animados?: unknown;
  menudo?: MenudoJson;
  hojas?: HojasJson;
  noche?: NocheJson;
  gentio?: SitioJson[];
  cervezas?: CervezaJson[];
  cornetas?: [number, number, number][];
  cavas?: [number, number, number][];
  aire?: AirOpts;
  farol?: FarolJson;
  /** Rebote hacia la camara para que se lean las caras, en veces lo normal. */
  relleno?: number;
  /** `disco` en false: la luz viene de los reflectores, no hay sol que pintar en el cielo ni en el lente. */
  /** `alcance`: cuando la clave es un banco de reflectores, el haz pasa por `centro`, esta completo hasta r0 y se acaba en r1. */
  sun?: { dir_to_sun: number[]; color: number[]; intensity: number; disco?: boolean; alcance?: Alcance };
  sky?: string;
  /** El cielo que se ve, cuando `sky` trae pegada la calle para que las cosas la reflejen. */
  fondo?: string;
  exposure_hint?: number;
  lightmaps?: { files: string[]; Lmax: number; encoding?: string };
  probes?: ProbeJson[];
  /** Radiancia de un piso a cielo abierto: ahi el cielo se refleja completo. */
  piso_abierto?: number;
  /** Hasta donde llegan los que dan sombra y los que la reciben. */
  shadow_hint?: { min: number[]; max: number[] };
  lights?: { p?: number[]; pos?: number[]; position?: number[]; color: number[]; intensity?: number; range?: number; name?: string }[];
  files?: string[];
}


async function cargaCielo(url: string): Promise<THREE.Texture | null> {
  const buf = await binario(url);
  if (!buf) return null;
  const t = new HDRLoader().createDataTexture(buf);
  t.colorSpace = THREE.LinearSRGBColorSpace;
  t.minFilter = THREE.LinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = false;
  t.flipY = true;
  t.needsUpdate = true;
  return t;
}
const texLoader = new THREE.TextureLoader();

async function fetchJson<T>(url: string): Promise<T | null> {
  try {
    const r = await fetch(url, { cache: 'no-cache' });
    if (!r.ok) return null;
    const ct = r.headers.get('content-type') ?? '';
    if (ct.includes('text/html')) return null;
    return (await r.json()) as T;
  } catch {
    return null;
  }
}

/** Mapa de luz. Se decodifica fuera del hilo del juego y suelta su copia al subir. */
async function loadTexture(url: string): Promise<THREE.Texture | null> {
  if (typeof createImageBitmap === 'function') {
    try {
      const r = await fetch(url, { cache: 'no-cache' });
      if (!r.ok) return null;
      const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const t = new THREE.Texture(bmp as unknown as HTMLImageElement);
      t.needsUpdate = true;
      sueltaCopia(t);
      return t;
    } catch {
      /* por el camino de siempre */
    }
  }
  return new Promise((res) => texLoader.load(url, (t) => res(t), undefined, () => res(null)));
}

export async function loadStage(gfx: Gfx, id: string, base: string, onProgress?: (f: number) => void): Promise<StageInfo> {
  const dir = `${base}assets/stage/${id}/`;
  const json = await fetchJson<FullStageJson>(dir + 'stage.json');
  onProgress?.(0.1);
  if (!json) return buildFallback(gfx);
  try {
    return await buildBaked(gfx, id, dir, json, onProgress);
  } catch (e) {
    console.warn('[stage] no se pudo cargar el escenario horneado, uso el de respaldo', e);
    return buildFallback(gfx);
  }
}

async function buildBaked(
  gfx: Gfx,
  id: string,
  dir: string,
  json: FullStageJson,
  onProgress?: (f: number) => void,
): Promise<StageInfo> {
  clearMaterialCache();
  const group = new THREE.Group();
  group.name = 'escenario';

  const sunDir = new THREE.Vector3(...((json.sun?.dir_to_sun ?? [-0.22, 0.3, 0.95]) as [number, number, number])).normalize();
  const sc = json.sun?.color ?? [1, 0.72, 0.45];
  const farol = json.farol ? new Farol(json.farol) : null;
  // De noche el sol no esta: todo lo que se enciende con el queda en cero.
  const sunColor = farol ? new THREE.Color(0, 0, 0) : new THREE.Color(sc[0], sc[1], sc[2]);
  const sunIntensity = farol ? 0 : (json.sun?.intensity ?? 4);

  // Cielo: fondo y luz de reflejo.
  let env: THREE.Texture | null = null;
  let cielo: THREE.Texture | null = null;
  const small = gfx.tier.id === 'bajo' || gfx.tier.id === 'medio';
  const skyFile = json.sky ?? 'sky.hdr';
  const skyUrl = dir + (small ? skyFile.replace('.hdr', '_1k.hdr') : skyFile);
  try {
    env = await cargaCielo(skyUrl);
    if (!env) throw new Error('sin cielo');
  } catch {
    try {
      env = await cargaCielo(dir + skyFile);
    } catch {
      env = null;
    }
  }
  if (env) {
    env.mapping = THREE.EquirectangularReflectionMapping;
    if (json.fondo) cielo = await cargaCielo(dir + json.fondo).catch(() => null);
    if (cielo) cielo.mapping = THREE.EquirectangularReflectionMapping;
    gfx.scene.background = cielo ?? env;
    gfx.scene.environment = env;
  } else {
    const sky = makeSkyTexture(sunDir, sunColor);
    gfx.scene.background = sky;
    gfx.scene.environment = sky;
    env = sky;
  }
  onProgress?.(0.3);

  // Mapas de luz.
  const lightmaps: THREE.Texture[] = [];
  const Lmax = json.lightmaps?.Lmax ?? 1;
  for (const f of json.lightmaps?.files ?? []) {
    const t = await loadTexture(dir + f);
    if (!t) continue;
    t.flipY = false;
    t.colorSpace = json.lightmaps?.encoding === 'srgb' ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.channel = 1;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.anisotropy = 4;
    lightmaps.push(t);
  }
  onProgress?.(0.45);

  const light: StageLight = {
    env,
    envIntensity: uniform(1),
    lightmaps,
    lmScale: Math.PI * Lmax,
    lmMax: Lmax,
    sol: uniform(sunDir),
    oclusion: json.piso_abierto || farol ? 1 / Math.max(0.01, json.piso_abierto ?? 0.02) : undefined,
  };
  const baked = lightmaps.length > 0;

  const files = json.files && json.files.length ? json.files : ['stage.glb'];
  let fi = 0;
  for (const f of files) {
    const g = await loadGLB(dir + f);
    if (!g) throw new Error('no llego ' + f);
    prepareStatic(g.scene, light, gfx, baked);
    group.add(g.scene);
    fi++;
    onProgress?.(0.45 + 0.45 * (fi / files.length));
  }
  gfx.scene.add(group);

  const probes = new ProbeGrid();
  if (json.probes) probes.load(json.probes);

  const geom = stageFromJson(json);
  const { spots, landmarks } = readLandmarks(json);
  const air = gfx.air ?? new Air(sunDir, sunColor, sunIntensity, new THREE.Color());
  if (farol) {
    setupFarol(gfx, farol, group, json.farol!);
    light.sol = (air.farolP as Node).sub(positionWorld).normalize();
  } else setupSun(gfx, sunDir, sunColor, sunIntensity, json.shadow_hint, json.sun?.alcance);
  setupAir(gfx, air, sunDir, sunColor, sunIntensity, skyAverage(cielo ?? env), json.aire, farol);
  RELLENO.value = 0.62 * (json.relleno ?? 1);
  const haySol = !farol && json.sun?.disco !== false;
  const disco = haySol ? addSunDisc(gfx, sunDir, sunColor) : null;
  for (const l of json.lights ?? []) {
    const p = l.p ?? l.pos ?? l.position;
    if (!p) continue;
    const pl = new THREE.PointLight(new THREE.Color(l.color[0], l.color[1], l.color[2]), l.intensity ?? 3, l.range ?? 7, 2);
    pl.position.set(p[0], p[1], p[2]);
    group.add(pl);
  }
  // La exposicion del horneado solo vale con sus mapas de luz puestos.
  const exposure = baked ? (json.exposure_hint ?? 1) : 0.95;
  gfx.setExposure(exposure);
  gfx.sol = haySol ? sunDir : null;
  onProgress?.(1);
  return {
    id,
    name: json.title ?? id,
    geom,
    sunDir,
    sunColor,
    sunIntensity,
    exposure,
    probes,
    light,
    spots,
    landmarks,
    group,
    baked,
    farol,
    luzEn: haciaLaLuz(sunDir, farol),
    vida: json.vida ?? { guacamayas: haySol, papagayos: haySol, zamuros: haySol },
    noche: json.noche ?? {},
    gentio: json.gentio ?? [],
    cervezas: json.cervezas ?? [],
    cornetas: (json.cornetas ?? []).map((c) => v3(c[0], c[1], c[2])),
    cavas: (json.cavas ?? []).map((c) => v3(c[0], c[1], c[2])),
    animados: json.animados,
    menudo: json.menudo ?? {},
    hojas: json.hojas ?? null,
    dispose: () => desarma(gfx, group, disco, [...lightmaps, env, cielo]),
  };
}

function haciaLaLuz(sol: THREE.Vector3, farol: Farol | null): (p: THREE.Vector3) => THREE.Vector3 {
  const v = new THREE.Vector3();
  return farol ? (p) => v.copy(farol.p).sub(p).normalize() : () => sol;
}

function desarma(gfx: Gfx, group: THREE.Group, disco: THREE.Mesh | null, texs: (THREE.Texture | null)[]): void {
  gfx.scene.background = null;
  gfx.scene.environment = null;
  bota(group);
  if (disco) bota(disco);
  for (const t of texs) t?.dispose();
  clearMaterialCache();
}

function prepareStatic(root: THREE.Object3D, light: StageLight, gfx: Gfx, baked: boolean): void {
  const aniso = gfx.tier.anisotropy;
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const name = (mesh.name || '').toLowerCase();
    const far = /backdrop|fondo|matte|lejos|avila|far_/.test(name) || /backdrop|fondo|matte/.test((mesh.parent?.name || '').toLowerCase());
    const lmRaw = mesh.userData?.lm ?? mesh.parent?.userData?.lm;
    const lm = baked && typeof lmRaw === 'number' && mesh.geometry.getAttribute('uv1') ? lmRaw : null;
    const conv = (m: THREE.Material): THREE.Material => {
      for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap'] as const) {
        const t = (m as any)[k] as THREE.Texture | undefined;
        if (t) t.anisotropy = aniso;
      }
      if (far) {
        // El valle ya trae pintada su propia bruma: otra encima lo lava.
        (m as any).fog = (mesh.userData?.fog ?? mesh.parent?.userData?.fog) !== false;
        return m;
      }
      if (m.name.startsWith('halo_')) return halo(m);
      // Sin el resplandor del revelado, un rojo tan fuerte se quema a blanco.
      if (!gfx.tier.post && m.name.startsWith('luz_led')) (m as THREE.MeshStandardMaterial).emissiveIntensity = 0.55;
      // El mapa de oclusion ya esta horneado en el mapa de luz.
      return staticMaterial(m, lm, light);
    };
    mesh.material = Array.isArray(mesh.material) ? mesh.material.map(conv) : conv(mesh.material);
    // Las torres de los reflectores estan delante de su propia luz: su sombra no existe.
    mesh.castShadow = !far && !(mesh.material as any).transparent && !name.startsWith('torres_');
    if (mesh.userData?.decal ?? mesh.parent?.userData?.decal) {
      // Manchas y letreros van pegados a la pared o al piso: un pelo adelante para que no parpadeen.
      const m = mesh.material as THREE.Material;
      m.polygonOffset = true;
      m.polygonOffsetFactor = -1;
      m.polygonOffsetUnits = -2;
      m.depthWrite = false;
    }
    mesh.receiveShadow = !far;
    // El valle va de primero: es una tarima con transparencia y la calle se dibuja encima. El aro de
    // todo el rededor va antes que las ventanas pintadas con detalle, porque three las ordena por el centro.
    if (far) mesh.renderOrder = /_fondo/.test(name) ? -11 : -10;
    mesh.matrixAutoUpdate = false;
    mesh.updateMatrix();
  });
}

function readLandmarks(json: FullStageJson): { spots: Spot[]; landmarks: Record<string, V3> } {
  const spots: Spot[] = [];
  const landmarks: Record<string, V3> = {};
  const add = (name: string, raw: any) => {
    const arr: number[] | undefined = Array.isArray(raw) ? raw : (raw?.p ?? raw?.pos ?? raw?.position);
    if (!arr || arr.length < 3) return;
    const p = v3(arr[0], arr[1], arr[2]);
    landmarks[name] = p;
    if (/^spot_/.test(name)) {
      const facing = typeof raw?.facing === 'number' ? raw.facing : typeof raw?.rotY === 'number' ? raw.rotY : Math.atan2(-p.x, -2 - p.z);
      spots.push({ p, facing, sit: raw?.sit === true, propio: raw?.asiento === 'propio' });
    }
  };
  const lm: any = json.landmarks;
  if (Array.isArray(lm)) for (const l of lm) add(l.name, l);
  else if (lm) for (const k of Object.keys(lm)) add(k, lm[k]);
  return { spots, landmarks };
}

// --------------------------------------------------------------- sol y aire

/** Pasar del sol al farol o al reves: la luz de antes se bota con su mapa y los efectos se vuelven a montar. */
function ponClave(gfx: Gfx, luz: THREE.DirectionalLight | THREE.SpotLight): void {
  const antes = gfx.clave;
  if (antes && antes !== luz) {
    antes.target.removeFromParent();
    antes.removeFromParent();
    antes.dispose();
    gfx.otraClave = true;
  }
  gfx.clave = luz;
  gfx.scene.add(luz);
  gfx.scene.add(luz.target);
}

function setupFarol(gfx: Gfx, farol: Farol, group: THREE.Group, j: FarolJson): void {
  // Cada farol trae su cono: siempre es una luz nueva.
  const luz = luzDeFarol(farol, Math.min(...gfx.tier.shadow));
  farol.amarra(j.nodo ? group.getObjectByName(j.nodo) : null);
  MARGEN.normal.value = MARGEN.fondo.value = 0;
  ponClave(gfx, luz);
}

/**
 * El sol. Es uno solo para todo el juego: al cambiar de lugar se mueve y se
 * vuelve a pintar, asi los rayos y las particulas siguen leyendo el mismo mapa.
 */
interface Alcance {
  centro: number[];
  r0: number;
  r1: number;
}

/** El haz de la clave. El sol alumbra todo; un banco de reflectores, solo el pedazo de mundo al que apunta. */
const HAZ = { centro: uniform(new THREE.Vector3()), hacia: uniform(new THREE.Vector3(0, 1, 0)), borde: uniform(new THREE.Vector2(1e9, 2e9)) };

function colorDeClave(sun: THREE.DirectionalLight): Node {
  for (const u of Object.values(HAZ)) (u as Node).setGroup(renderGroup);
  const color: Node = (uniform(new THREE.Color()) as Node).setGroup(renderGroup).onRenderUpdate((_: any, self: any) => self.value.copy(sun.color).multiplyScalar(sun.intensity));
  const lado: Node = (positionWorld as Node).sub(HAZ.centro).cross(HAZ.hacia);
  return color.mul((smoothstep((HAZ.borde as Node).x, (HAZ.borde as Node).y, lado.dot(lado)) as Node).oneMinus());
}

function setupSun(gfx: Gfx, sunDir: THREE.Vector3, color: THREE.Color, intensity: number, caja?: { min: number[]; max: number[] }, alcance?: Alcance): void {
  const sun = (gfx.clave as THREE.DirectionalLight | null)?.isDirectionalLight ? (gfx.clave as THREE.DirectionalLight) : new THREE.DirectionalLight();
  if (!(sun as Node).colorNode) (sun as Node).colorNode = colorDeClave(sun);
  HAZ.hacia.value.copy(sunDir);
  HAZ.centro.value.fromArray(alcance?.centro ?? [0, 0, 0]);
  HAZ.borde.value.set((alcance?.r0 ?? 3e4) ** 2, (alcance?.r1 ?? 4e4) ** 2);
  sun.color.copy(color);
  sun.intensity = intensity;
  sun.name = 'sol';
  // La caja de sombra se ajusta a la calle vista desde el sol. En Las Minas el sol
  // esta casi alineado con la calle y un solo mapa la cubre con buen detalle.
  const min = caja?.min ?? [-6.2, -0.3, -62];
  const max = caja?.max ?? [6.2, 13.5, 8];
  const center = caja ? new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2) : new THREE.Vector3(0, 3, -27);
  sun.position.copy(center).addScaledVector(sunDir, 120);
  sun.target.position.copy(center);
  sun.castShadow = true;
  ponClave(gfx, sun);
  sun.updateMatrixWorld(true);
  sun.target.updateMatrixWorld(true);

  const cam = sun.shadow.camera as THREE.OrthographicCamera;
  // Con el sol de lado el mapa se voltea hasta que un borde queda paralelo a la calle:
  // si no, la mitad de los puntos se gasta en esquinas vacias.
  if (Math.abs(sunDir.z) < 0.7) cam.up.crossVectors(sunDir, new THREE.Vector3(0, 0, 1)).normalize();
  else cam.up.set(0, 1, 0);
  cam.position.copy(sun.position);
  cam.lookAt(center);
  cam.updateMatrixWorld(true);
  const inv = cam.matrixWorldInverse.clone();
  const box = new THREE.Box3();
  const p = new THREE.Vector3();
  for (const x of [min[0], max[0]])
    for (const y of [min[1], max[1]])
      for (const z of [min[2], max[2]]) {
        p.set(x, y, z).applyMatrix4(inv);
        box.expandByPoint(p);
      }
  cam.left = box.min.x;
  cam.right = box.max.x;
  cam.bottom = box.min.y;
  cam.top = box.max.y;
  cam.near = Math.max(1, -box.max.z - 40);
  cam.far = -box.min.z + 10;
  cam.updateProjectionMatrix();
  const [sw, sh] = gfx.tier.shadow;
  // El lado largo del mapa va con el lado largo de la caja.
  const wide = box.max.x - box.min.x > box.max.y - box.min.y;
  sun.shadow.mapSize.set(wide ? Math.max(sw, sh) : Math.min(sw, sh), wide ? Math.min(sw, sh) : Math.max(sw, sh));
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.035;
  sun.shadow.radius = 2.2;
  // A la gente le basta con lo que mide un punto del mapa.
  const punto = Math.max((cam.right - cam.left) / sun.shadow.mapSize.x, (cam.top - cam.bottom) / sun.shadow.mapSize.y);
  MARGEN.normal.value = Math.max(0, sun.shadow.normalBias - punto * 0.6);
  MARGEN.fondo.value = Math.max(0, -sun.shadow.bias * (cam.far - cam.near) - punto * 0.9);
  sun.shadow.needsUpdate = true;
}

/** Paso 9: aire. Dispersion de la luz por canal, con el sol y el cielo de esta calle. */
function setupAir(gfx: Gfx, air: Air, sunDir: THREE.Vector3, sunColor: THREE.Color, sunIntensity: number, sky: THREE.Color, o?: AirOpts, farol: Farol | null = null): void {
  const nuevo = !gfx.air;
  if (farol) {
    air.ponFarol(farol.angulo, farol.penumbra, sky, o);
    farol.aplica(gfx.clave as THREE.SpotLight, air);
  } else air.pon(sunDir, sunColor, sunIntensity, sky, o);
  gfx.cine.calor.value = o?.calor ?? (farol ? 0 : 1);
  air.marched.value = gfx.tier.post && gfx.tier.volSteps > 0 ? 1 : 0;
  gfx.air = air;
  if (nuevo) gfx.scene.fogNode = air.fogNode();
}

/** Color medio del cielo hacia el horizonte, para la luz que el aire recibe de todos lados. */
function skyAverage(env: THREE.Texture | null): THREE.Color {
  const def = new THREE.Color(0.32, 0.38, 0.5);
  const img = env?.image as { data?: ArrayLike<number>; width: number; height: number } | undefined;
  if (!img?.data || !img.width) return def;
  const half = env!.type === THREE.HalfFloatType;
  const rd = (i: number) => (half ? THREE.DataUtils.fromHalfFloat(img.data![i]) : img.data![i]);
  const ch = Math.round(img.data.length / (img.width * img.height));
  let r = 0;
  let g = 0;
  let b = 0;
  let w = 0;
  const y0 = Math.floor(img.height * 0.22);
  const y1 = Math.floor(img.height * 0.49);
  for (let y = y0; y < y1; y += 4) {
    const wy = Math.sin(((y + 0.5) / img.height) * Math.PI);
    for (let x = 0; x < img.width; x += 8) {
      const i = (y * img.width + x) * ch;
      // Tope para que el sol y las nubes encendidas no manden.
      r += Math.min(2.5, rd(i)) * wy;
      g += Math.min(2.5, rd(i + 1)) * wy;
      b += Math.min(2.5, rd(i + 2)) * wy;
      w += wy;
    }
  }
  return w > 0 ? new THREE.Color(r / w, g / w, b / w) : def;
}

function addSunDisc(gfx: Gfx, sunDir: THREE.Vector3, color: THREE.Color): THREE.Mesh {
  const m = new THREE.MeshBasicNodeMaterial();
  (m as any).colorNode = vec3(color.r, color.g, color.b).mul(260);
  m.fog = false;
  m.depthWrite = false;
  m.toneMapped = true;
  const disc = new THREE.Mesh(new THREE.CircleGeometry(700 * Math.tan(0.6 * (Math.PI / 180)), 24), m);
  disc.position.copy(sunDir).multiplyScalar(700);
  disc.lookAt(0, 0, 0);
  disc.name = 'disco_sol';
  disc.renderOrder = -5;
  gfx.scene.add(disc);
  return disc;
}

/** Cielo de atardecer calculado, para cuando no hay HDR. */
function makeSkyTexture(sunDir: THREE.Vector3, sunColor: THREE.Color): THREE.DataTexture {
  const w = 256;
  const h = 128;
  const data = new Float32Array(w * h * 4);
  const d = new THREE.Vector3();
  for (let y = 0; y < h; y++) {
    const v = (y + 0.5) / h;
    const theta = v * Math.PI;
    for (let x = 0; x < w; x++) {
      const u = (x + 0.5) / w;
      const phi = u * Math.PI * 2 - Math.PI;
      // Convencion de three para mapas equirectangulares.
      d.set(-Math.sin(theta) * Math.cos(phi + Math.PI), Math.cos(theta), Math.sin(theta) * Math.sin(phi + Math.PI));
      d.set(Math.sin(theta) * Math.sin(phi), Math.cos(theta), -Math.sin(theta) * Math.cos(phi)).multiplyScalar(-1);
      d.y = Math.cos(theta);
      const up = Math.max(0, d.y);
      const cs = Math.max(0, d.dot(sunDir));
      const horizon = Math.pow(1 - up, 3);
      let r = 0.16 + 0.5 * horizon;
      let g = 0.26 + 0.36 * horizon;
      let b = 0.5 + 0.12 * horizon;
      const glow = Math.pow(cs, 6) * 1.6 + Math.pow(cs, 60) * 5;
      r += sunColor.r * glow * (0.7 + horizon);
      g += sunColor.g * glow * 0.7 * (0.6 + horizon);
      b += sunColor.b * glow * 0.4;
      if (d.y < 0) {
        const k = Math.min(1, -d.y * 6);
        r = r * (1 - k) + 0.09 * k;
        g = g * (1 - k) + 0.08 * k;
        b = b * (1 - k) + 0.075 * k;
      }
      const i = (y * w + x) * 4;
      data[i] = r * 0.9;
      data[i + 1] = g * 0.9;
      data[i + 2] = b * 0.9;
      data[i + 3] = 1;
    }
  }
  // Medio flotante: en iPhone los flotantes completos no se pueden suavizar.
  const medio = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) medio[i] = THREE.DataUtils.toHalfFloat(Math.min(60000, data[i]));
  const t = new THREE.DataTexture(medio, w, h, THREE.RGBAFormat, THREE.HalfFloatType);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.LinearSRGBColorSpace;
  t.minFilter = THREE.LinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

// ------------------------------------------------------------------ respaldo

function noiseTexture(size: number, base: [number, number, number], vary: number, seed: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d')!;
  const img = g.createImageData(size, size);
  let s = seed;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  for (let i = 0; i < size * size; i++) {
    const n = (rnd() - 0.5) * vary + (rnd() < 0.02 ? -vary * 0.8 : 0);
    img.data[i * 4] = Math.max(0, Math.min(255, base[0] + n));
    img.data[i * 4 + 1] = Math.max(0, Math.min(255, base[1] + n));
    img.data[i * 4 + 2] = Math.max(0, Math.min(255, base[2] + n));
    img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function buildFallback(gfx: Gfx): StageInfo {
  const group = new THREE.Group();
  group.name = 'escenario_respaldo';
  const sunDir = new THREE.Vector3(-0.22, 0.3, 0.95).normalize();
  const sunColor = new THREE.Color(1.0, 0.7, 0.42);
  const sky = makeSkyTexture(sunDir, sunColor);
  gfx.scene.background = sky;
  gfx.scene.environment = sky;

  const asphalt = new THREE.MeshStandardNodeMaterial({ map: noiseTexture(256, [96, 92, 88], 46, 7), roughness: 0.93 });
  asphalt.map!.repeat.set(10, 90);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(7.8, 74), asphalt);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(0, 0, -22);
  ground.receiveShadow = true;
  group.add(ground);
  const hill = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardNodeMaterial({ color: 0x3a3a34, roughness: 1 }));
  hill.rotation.x = -Math.PI / 2;
  hill.position.y = -0.4;
  group.add(hill);

  const side = new THREE.MeshStandardNodeMaterial({ map: noiseTexture(128, [150, 146, 138], 30, 3), roughness: 0.9 });
  for (const sx of [-1, 1]) {
    const walk = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.15, 72), side);
    walk.position.set(sx * 3.45, 0.075, -22);
    walk.castShadow = walk.receiveShadow = true;
    group.add(walk);
  }
  // Casas: bloques de alturas y colores distintos.
  const cols = [0xb5522f, 0x2fa39b, 0xe1b13b, 0xc86a8d, 0xa84a2a, 0x9fb548, 0xb5522f, 0xd9d2c4];
  let s = 11;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const brick = noiseTexture(128, [200, 200, 200], 34, 5);
  for (const sx of [-1, 1]) {
    let z = 12;
    while (z > -58) {
      const w = 4 + rnd() * 4;
      const hgt = 3 + Math.floor(rnd() * 3) * 2.7;
      const depth = 6;
      const mat = new THREE.MeshStandardNodeMaterial({ color: cols[Math.floor(rnd() * cols.length)], map: brick, roughness: 0.88 });
      const b = new THREE.Mesh(new THREE.BoxGeometry(depth, hgt, w - 0.05), mat);
      b.position.set(sx * (3.9 + depth / 2), hgt / 2, z - w / 2);
      b.castShadow = b.receiveShadow = true;
      group.add(b);
      z -= w;
    }
  }
  const end = new THREE.Mesh(new THREE.BoxGeometry(22, 9, 6), new THREE.MeshStandardNodeMaterial({ color: 0xa84a2a, map: brick, roughness: 0.9 }));
  end.position.set(0, 4.5, -61);
  end.castShadow = end.receiveShadow = true;
  group.add(end);
  const car = new THREE.Mesh(new THREE.BoxGeometry(1.7, 1.4, 4.0), new THREE.MeshPhysicalNodeMaterial({ color: 0x7c1f1a, roughness: 0.45, clearcoat: 0.6, clearcoatRoughness: 0.25 }));
  car.position.set(-2.15, 0.7, -17);
  car.castShadow = car.receiveShadow = true;
  group.add(car);
  gfx.scene.add(group);

  const probes = new ProbeGrid(new THREE.Color(0.3, 0.34, 0.44));
  setupSun(gfx, sunDir, sunColor, 4);
  setupAir(gfx, gfx.air ?? new Air(sunDir, sunColor, 4, new THREE.Color()), sunDir, sunColor, 4, new THREE.Color(0.32, 0.38, 0.5));
  const disco = addSunDisc(gfx, sunDir, sunColor);
  gfx.setExposure(0.9);
  gfx.sol = sunDir;
  const spots: Spot[] = [
    { p: v3(3.45, 0.15, -1.5), facing: -1.9 },
    { p: v3(3.4, 0.15, -3.2), facing: -1.7 },
    { p: v3(-3.45, 0.15, -4.5), facing: 1.8 },
    { p: v3(-3.4, 0.15, -6.4), facing: 1.6 },
    { p: v3(3.45, 0.15, -7.5), facing: -1.5 },
    { p: v3(-3.45, 0.15, 1.2), facing: 2.2 },
  ];
  return {
    id: 'respaldo',
    name: 'La calle',
    geom: defaultStage(),
    sunDir,
    sunColor,
    sunIntensity: 4,
    exposure: 0.9,
    probes,
    light: { env: null, envIntensity: uniform(1), lightmaps: [], lmScale: Math.PI, lmMax: 1, sol: uniform(sunDir) },
    spots,
    landmarks: { zapatos_cable: v3(0.4, 5.2, -36), carro: v3(-2.15, 0.7, -17) },
    group,
    baked: false,
    farol: null,
    luzEn: () => sunDir,
    vida: { guacamayas: true, papagayos: true, zamuros: true },
    animados: null,
    menudo: {},
    hojas: null,
    noche: {},
    gentio: [],
    cervezas: [],
    cornetas: [],
    cavas: [],
    dispose: () => desarma(gfx, group, disco, [sky]),
  };
}

export { FIELD };
