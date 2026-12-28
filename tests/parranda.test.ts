import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Parranda } from '../src/game/parranda';

const J = JSON.parse(readFileSync('public/assets/stage/parroquia/stage.json', 'utf8'));
const M = JSON.parse(readFileSync('public/assets/audio/manifest.json', 'utf8'));
const p3 = (c: number[]) => ({ x: c[0], y: c[1], z: c[2] });
const DISCOS = Object.keys(M.sfx).filter((n) => n.startsWith('carro_'));

/** Una calle de mentira con un audio que solo anota. */
function calle() {
  const lazos = new Map<string, number>();
  const sfx: string[] = [];
  const audio = {
    discosDeCarro: DISCOS,
    estado: { musica: null as string | null, carro: false },
    lazo: (n: string, g: number) => void (g > 0 ? lazos.set(n, g) : lazos.delete(n)),
    sfx: (n: string) => void sfx.push(n),
  };
  const gentio = { alSonar: null as null | ((q: string, p: object) => void), conTrago: () => ({ que: 'botella', p: p3([1, 1, -8]) }), cerca: () => true };
  const stage = { cornetas: J.cornetas.map(p3), cavas: J.cavas.map(p3), landmarks: { radio: p3(J.landmarks.radio.p) } };
  const oido = p3([0.1, 1.55, 4.35]);
  const pa = new Parranda(audio as never, { gentio, stage } as never, oido, () => 0);
  const pasa = (seg: number, cancion: string | null, volumen = 0.7, bulla = 1, carro = false) => {
    audio.estado = { musica: cancion, carro };
    for (let i = 0; i < seg * 60; i++) pa.update(1 / 60, volumen, bulla);
  };
  return { pa, lazos, sfx, gentio, pasa };
}

describe('la parranda', () => {
  it('prende tres carros con musica distinta, y nunca la que ya toca el juego', () => {
    const vistas = new Set<string>();
    for (let s = 1; s <= 60; s++) {
      const { pa, lazos, pasa } = calle();
      pa.llega(s * 7919);
      pasa(0.3, 'caldero');
      expect(lazos.size).toBe(3);
      expect(lazos.has('carro_caldero')).toBe(false);
      vistas.add([...lazos.keys()].sort().join());
    }
    // De una noche a otra cambia lo que se oye.
    expect(vistas.size).toBeGreaterThan(5);
  });

  it('va por debajo de la cancion del juego, y manda la calle cuando el juego se calla', () => {
    const { pa, lazos, pasa } = calle();
    pa.llega(7);
    const alto = () => Math.max(...lazos.values());
    pasa(5, 'changa_de_la_cuadra');
    const debajo = alto();
    pasa(5, 'changa_de_la_cuadra', 0.7, 1, true);
    const entre = alto();
    pasa(5, null);
    expect(debajo).toBeLessThan(0.75);
    expect(entre).toBeGreaterThan(debajo * 1.3);
    expect(alto()).toBeGreaterThan(entre * 1.6);
  });

  it('sin volumen de musica y en el intro los carros se callan', () => {
    const { pa, lazos, gentio, sfx, pasa } = calle();
    pa.llega(7);
    pasa(1, null);
    expect(lazos.size).toBe(3);
    pasa(1, null, 0);
    expect(lazos.size).toBe(0);
    pasa(1, null);
    expect(lazos.size).toBe(3);
    sfx.length = 0;
    pasa(30, null, 0.7, 0);
    gentio.alSonar!('risa', p3([1, 1, -8]));
    expect([lazos.size, sfx.length]).toEqual([0, 0]);
    pasa(1, null);
    pa.calla();
    expect(lazos.size).toBe(0);
  });

  it('la gente se oye cuando brinda, y no se rien dos grupos seguidito', () => {
    const { pa, gentio, sfx, pasa } = calle();
    pa.llega(7);
    pasa(1, null);
    sfx.length = 0;
    const p = p3([1, 1, -8]);
    for (const q of ['salud', 'brindis', 'risa', 'risa', 'dentro']) gentio.alSonar!(q, p);
    expect(sfx).toEqual(['brindis_salud', 'vidrio', 'risa', 'brindis_dentro']);
    for (const n of sfx) expect(M.sfx[n], n).toBeTruthy();
  });
});

describe('las cervezas y los carros de la Parroquia', () => {
  it('las cervezas quedaron anotadas, y son de los que pueden venir', () => {
    const grupos = new Set(J.gentio.map((g: { grupo?: string }) => g.grupo).filter(Boolean));
    expect(J.cervezas.length).toBeGreaterThan(80);
    for (const [x, y, z, que, , , de] of J.cervezas) {
      expect([0, 1, 2, 3]).toContain(que);
      expect(de === '' || grupos.has(de), de).toBe(true);
      expect(Math.abs(x) < 9 && y >= 0 && y < 2.5 && z > -31 && z < 13).toBe(true);
    }
  });

  it('cada maleta de premio es un carro que puede sonar', () => {
    const m = Object.entries(J.landmarks as Record<string, { p: number[] }>).filter(([k]) => k.startsWith('maleta_'));
    expect(m.length).toBe(8);
    for (const [k, { p }] of m) expect(Math.min(...J.cornetas.map((c: number[]) => Math.hypot(c[0] - p[0], c[2] - p[2]))), k).toBeLessThan(0.3);
  });

  it('la musica de los carros da la vuelta sin huecos y es de las del juego', () => {
    expect(DISCOS.length).toBe(6);
    for (const n of DISCOS) {
      const e = M.sfx[n];
      expect(e.loop.end - e.loop.start).toBeGreaterThan(15);
      expect(e.loop.end).toBeLessThanOrEqual(e.duration);
      expect(M.music[e.cancion] ?? M.music['cancion_' + e.cancion], e.cancion).toBeTruthy();
      expect(existsSync('public/assets/audio/' + e.file)).toBe(true);
    }
  });
});
