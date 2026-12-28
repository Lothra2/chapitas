import { describe, expect, it } from 'vitest';
import { limpia } from '../src/net/limpieza';

describe('Lo que llega por la red', () => {
  it('deja llevar la mano hasta la orilla de la cancha mas ancha', () => {
    const m = limpia({ t: 'mano', n: 3, hasta: 700, pasos: [{ tick: 610, x: -9.42, y: 1.31 }, { tick: 640, x: 9.4, y: 2.1 }] });
    expect(m?.pasos).toEqual([{ tick: 610, x: -9.42, y: 1.31 }, { tick: 640, x: 9.4, y: 2.1 }]);
  });

  it('recorta lo que no puede ser y bota lo que no es un numero', () => {
    expect(limpia({ t: 'mano', n: 3, hasta: 700, pasos: [{ tick: 610, x: 900, y: 90 }] })?.pasos).toEqual([{ tick: 610, x: 14, y: 3 }]);
    expect(limpia({ t: 'mano', n: 3, hasta: 700, pasos: [{ tick: 610, x: NaN, y: 1 }] })).toBeNull();
    expect(limpia({ t: 'otra cosa' })).toBeNull();
  });
});
