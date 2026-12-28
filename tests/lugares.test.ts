import { describe, expect, it } from 'vitest';
import { LUGARES, calcomaniaDe, marcaDe, marcasValidas, porEstrenar } from '../src/game/lugares';

describe('los lugares nuevos y los reformados', () => {
  const conoce = ['lasminas', 'ucv', 'parroquia', 'honor'];
  const abrio = ['parroquia', 'honor'];

  it('a quien jugo la Escuela de Petroleo de antes se le ensena la de ahora, una sola vez', () => {
    const l = porEstrenar(conoce, abrio);
    expect(l?.id).toBe('ucv');
    expect(calcomaniaDe(LUGARES.ucv, conoce)).toBe('Renovado');
    expect(porEstrenar(conoce, [...abrio, marcaDe(l!)])).toBeNull();
    expect(porEstrenar([...conoce, marcaDe(l!)], abrio)).toBeNull();
    expect(calcomaniaDe(LUGARES.ucv, [...conoce, marcaDe(l!)])).toBeNull();
  });

  it('a quien no la habia jugado no se le dice que la renovaron', () => {
    expect(calcomaniaDe(LUGARES.ucv, ['lasminas'])).toBeNull();
    expect(calcomaniaDe(LUGARES.parroquia, ['lasminas'])).toBe('Nuevo');
    expect(calcomaniaDe(LUGARES.lasminas, [])).toBeNull();
  });

  it('de lo guardado en el navegador solo entran marcas de lugares', () => {
    expect(marcasValidas(['ucv', 'ucv2', 'ucv9', 'maracaibo', 7, null, 'honor'])).toEqual(['ucv', 'ucv2', 'honor']);
    expect(marcasValidas('ucv')).toEqual([]);
    expect(marcasValidas(undefined)).toEqual([]);
  });
});
