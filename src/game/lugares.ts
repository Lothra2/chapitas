// Los lugares donde se juega. Cada uno trae su hora, su gente y su regla de la
// casa: en la calle cada cuadra pone la suya.

import type { PlayerDef } from './world';

export type LugarId = 'lasminas' | 'ucv' | 'parroquia' | 'honor' | 'polar';

export interface Rival {
  name: string;
  short: string;
  css: string;
  top: number;
  roster: PlayerDef[];
}

export interface Lugar {
  id: LugarId;
  nombre: string;
  hora: string;
  /** La regla de la casa, en una linea. */
  regla: string;
  /** Lo que se canta cuando la chapa le da a algo con premio. Si hay varios iguales van numerados: maleta_1, maleta_2. */
  premios: Record<string, string>;
  ambiente: string;
  /** La cancion de esa cuadra: la que viene cuando se juega ahi por primera vez. */
  cancion?: string;
  /** Adonde se pierde la chapa que se va por un lado. */
  perdida: string;
  /** Y la que se embarca arriba, si arriba no hay un techo. */
  techo?: string;
  /** La copia de la pelicula: contraste, color y cuanto se desenfoca el fondo mientras se juega. */
  imagen?: { contraste?: number; color?: number; fondo?: number };
  /** Donde de noche no hay nada alumbrado detras de la raya, el batazo que se va se ve venir desde afuera: por cuales huecos de la cerca (x). */
  deFrente?: number[];
  /**
   * Quien ataja a mano agarra casi todo, y para compensar la maquina batea mejor. Cuanto de eso hace
   * falta aqui: donde llegan menos chapas atajables, menos. Medido para que se anote igual en los dos modos.
   */
  compensa: number;
  rival: Rival;
  /** Acaba de abrir: lleva su calcomania hasta que se juegue ahi una vez. */
  nuevo?: boolean;
  /** Lo volvieron a hacer. El numero sube con cada reforma, y a quien lo jugo antes se le ensena otra vez. */
  reforma?: number;
  /** Ya esta construido. */
  listo: boolean;
}

export const LUGARES: Record<LugarId, Lugar> = {
  lasminas: {
    id: 'lasminas',
    nombre: 'Las Minas',
    hora: 'Baruta, cinco de la tarde',
    regla: 'A los zapatos del cable: jonrón con ñapa, una carrera de más.',
    premios: { zapatos_cable: '¡A los zapatos del cable! Con ñapa' },
    ambiente: 'amb_barrio_tarde',
    cancion: 'caldero',
    perdida: 'se perdió atrás de las casas',
    compensa: 1,
    rival: {
      name: 'Los de Las Minas',
      short: 'Minas',
      css: '#d8432b',
      top: 0xc23a26,
      roster: [
        { name: 'Cabilla', char: 'gian', voice: 'pana3', piel: [0.6, 0.55, 0.52], cabeza: [0.95, 1.035, 1], pantalon: 0x7f858c },
        { name: 'El Menor', char: 'goleo', voice: 'pana2', piel: [1.42, 1.38, 1.3], cabeza: [0.95, 1.02, 0.98], pantalon: 0x6f7470 },
        { name: 'Pichón', char: 'chamo', voice: 'pana1', piel: [0.66, 0.6, 0.57], cabeza: [1.03, 0.975, 1.02], pantalon: 0xb9a07c },
        { name: 'Tuerca', char: 'gian', voice: 'pana3', piel: [1.16, 1.14, 1.12], cabeza: [1.055, 0.975, 1.03] },
      ],
    },
    listo: true,
  },
  ucv: {
    id: 'ucv',
    nombre: 'Escuela de Petróleo',
    hora: 'UCV, cuatro de la tarde',
    regla: 'A los pipotes: doble. Al balancín: jonrón con ñapa.',
    premios: { balancin: '¡Al balancín! Con ñapa', pipote: '¡Le sonó el pipote!' },
    ambiente: 'amb_ucv_tarde',
    cancion: 'le_di_al_balancin',
    perdida: 'se perdió en el jardín',
    // Sol de las cuatro y aire limpio: todo se marca. El balancin tiene que verse desde el plato.
    imagen: { contraste: 0.5, color: 1.16, fondo: 0.3 },
    compensa: 0.9,
    rival: {
      name: 'Los Repitentes',
      short: 'Repit.',
      css: '#2f74d0',
      top: 0x2b62b5,
      roster: [
        { name: 'El Eterno', char: 'gian', voice: 'pana3', piel: [1.08, 1.03, 0.98], cabeza: [1.045, 1.0, 1.04], pantalon: 0x59687f },
        { name: 'Cálculo Tres', char: 'chamo', voice: 'pana1', piel: [0.78, 0.72, 0.68], cabeza: [0.965, 1.03, 0.98], pantalon: 0x8a8f86 },
        { name: 'Preparador', char: 'goleo', voice: 'pana2', piel: [1.26, 1.21, 1.15], cabeza: [1.03, 0.985, 1.02], pantalon: 0xa8946c },
        { name: 'Bombillo', char: 'gian', voice: 'pana3', piel: [0.68, 0.62, 0.58], cabeza: [0.955, 1.045, 0.97], pantalon: 0x6d7c8f },
      ],
    },
    reforma: 2,
    listo: true,
  },
  parroquia: {
    id: 'parroquia',
    nombre: 'La Parroquia',
    hora: 'UCV, viernes en la noche',
    regla: 'En la maleta abierta: doble, caiga como caiga.',
    premios: { maleta: '¡En la maleta! Se le cortó la música' },
    ambiente: 'amb_parroquia_noche',
    cancion: 'viernes_en_la_parroquia',
    perdida: 'se perdió entre los carros',
    // De noche mandan el farol y los neones. Atrás tienen que leerse el parqueadero y las torres del estadio.
    imagen: { contraste: 0.45, color: 1.12, fondo: 0.12 },
    deFrente: [-2.8, 1.2, 4.6],
    compensa: 0.45,
    rival: {
      name: 'Los de la Maleta',
      short: 'Maleta',
      css: '#8a4bd8',
      top: 0x6f3fae,
      roster: [
        { name: 'Corneta', char: 'goleo', voice: 'pana2', piel: [0.7, 0.64, 0.6], cabeza: [1.05, 0.98, 1.03], pantalon: 0x7d8794 },
        { name: 'Voltio', char: 'chamo', voice: 'pana1', piel: [1.22, 1.19, 1.16], cabeza: [0.955, 1.04, 0.98], pantalon: 0x5f6d80 },
        { name: 'El Compadre', char: 'gian', voice: 'pana3', piel: [0.86, 0.8, 0.76], cabeza: [1.06, 0.985, 1.04], pantalon: 0xb7a98d },
        { name: 'Hielito', char: 'goleo', voice: 'pana2', piel: [1.36, 1.33, 1.28], cabeza: [0.96, 1.025, 0.97], pantalon: 0x9aa1a8 },
      ],
    },
    nuevo: true,
    listo: true,
  },
  honor: {
    id: 'honor',
    nombre: 'Cancha de Honor',
    hora: 'UCV, prendiendo las luces',
    regla: 'Al arco del fondo: golazo, jonrón con ñapa.',
    premios: { arco: '¡Golazo! Con ñapa' },
    ambiente: 'amb_honor_noche',
    cancion: 'cancha_de_honor',
    perdida: 'se fue por la banda',
    techo: 'se fue a las gradas',
    imagen: { contraste: 0.4, color: 1.14, fondo: 0.3 },
    deFrente: [-9.4, -3.4, 3.4, 9.4],
    compensa: 0.55,
    rival: {
      name: 'Los Caimaneros',
      short: 'Caimán',
      css: '#3aa655',
      top: 0x2f8f49,
      roster: [
        { name: 'Pivote', char: 'gian', voice: 'pana3', piel: [0.74, 0.68, 0.64], cabeza: [1.04, 1.0, 1.02], pantalon: 0x4f5a66 },
        { name: 'Taquito', char: 'chamo', voice: 'pana1', piel: [1.28, 1.24, 1.2], cabeza: [0.965, 1.035, 0.98], pantalon: 0x8d9298 },
        { name: 'Canillera', char: 'goleo', voice: 'pana2', piel: [0.82, 0.76, 0.72], cabeza: [1.045, 0.98, 1.03], pantalon: 0x6b6f63 },
        { name: 'Palomita', char: 'gian', voice: 'pana3', piel: [1.2, 1.17, 1.13], cabeza: [0.955, 1.02, 0.975], pantalon: 0x9b8a6d },
      ],
    },
    nuevo: true,
    listo: true,
  },
  polar: {
    id: 'polar',
    nombre: 'Callejón Polar',
    hora: 'Baruta, de noche y con un bombillo',
    regla: 'Las paredes están en juego: si la agarran de rebote, es out.',
    premios: {},
    ambiente: 'amb_callejon_noche',
    cancion: 'se_volteo_guille',
    perdida: 'se perdió en un patio',
    compensa: 1,
    rival: {
      name: 'Los del Callejón',
      short: 'Callejón',
      css: '#1f9f96',
      top: 0x1e7f79,
      roster: [
        { name: 'Perolito', char: 'chamo', voice: 'pana1', piel: [0.72, 0.66, 0.62], cabeza: [1.04, 0.98, 1.03], pantalon: 0x77706a },
        { name: 'Chuo', char: 'gian', voice: 'pana3', piel: [1.2, 1.16, 1.12], cabeza: [0.96, 1.03, 0.985], pantalon: 0x64748a },
        { name: 'Sombra', char: 'goleo', voice: 'pana2', piel: [0.58, 0.53, 0.5], cabeza: [0.97, 1.035, 0.99], pantalon: 0x8c8f92 },
        { name: 'Chivo', char: 'chamo', voice: 'pana1', piel: [1.18, 1.15, 1.12], cabeza: [1.02, 1.0, 1.0], pantalon: 0xa39a84 },
      ],
    },
    listo: false,
  },
};

export const ORDEN: LugarId[] = ['lasminas', 'ucv', 'parroquia', 'honor', 'polar'];

/** Los que ya se pueden jugar. */
export const abiertos = (): Lugar[] => ORDEN.map((id) => LUGARES[id]).filter((l) => l.listo);

/** Con que nombre se anota que alguien ya lo conoce: despues de una reforma hay que volver a conocerlo. */
export const marcaDe = (l: Lugar): string => l.id + (l.reforma ?? '');

/** Tiene algo que ensenarle a quien ha jugado en `conoce`. */
export const porConocer = (l: Lugar, conoce: string[]): boolean => (!!l.nuevo || !!l.reforma) && !conoce.includes(marcaDe(l));

/** La calcomania de su tarjeta. Lo renovado solo le dice algo a quien lo jugo como era antes. */
export const calcomaniaDe = (l: Lugar, conoce: string[]): string | null =>
  !porConocer(l, conoce) ? null : l.nuevo ? 'Nuevo' : conoce.includes(l.id) ? 'Renovado' : null;

/** Lo que hay guardado en el navegador puede ser cualquier cosa: aqui solo entran marcas de lugares. */
export const marcasValidas = (x: unknown): string[] =>
  Array.isArray(x) ? x.filter((m): m is string => typeof m === 'string' && ORDEN.some((id) => m === id || m === marcaDe(LUGARES[id]))) : [];

/** El lugar nuevo o reformado que todavia no se le ha ensenado al que ya jugaba: abre el juego una sola vez. */
export const porEstrenar = (conoce: string[], estreno: string[]): Lugar | null =>
  abiertos().find((l) => porConocer(l, conoce) && !estreno.includes(marcaDe(l))) ?? null;

export function esLugar(x: unknown): x is LugarId {
  return typeof x === 'string' && Object.hasOwn(LUGARES, x);
}

/** El pedido si existe y esta listo; si no, Las Minas. `enObra` deja entrar a los que se estan construyendo. */
export function lugarValido(x: unknown, enObra = false): LugarId {
  return esLugar(x) && (LUGARES[x].listo || enObra) ? x : 'lasminas';
}

/** El nombre de un premio sin su numero: cinco maletas abiertas se cantan igual. */
export const premioBase = (name: string): string => name.replace(/_\d+$/, '');

/** Lo que se grita cuando la chapa le da a `name` en ese lugar. */
export const cantoDe = (lugar: LugarId, name: string): string | undefined => LUGARES[lugar].premios[name] ?? LUGARES[lugar].premios[premioBase(name)];
