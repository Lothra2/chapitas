import { describe, expect, it } from 'vitest';
import { Rocola, type Cancion } from '../src/audio/rocola';
import type { AudioEngine } from '../src/audio/engine';

/** Un equipo de sonido de mentira: se acuerda de lo que le pidieron. */
function equipo() {
  const lista: Cancion[] = ['tema', 'viernes', 'cancha', 'caldero'].map((id) => ({ id, titulo: id, quien: '', genero: '', emisora: 'rumba' }));
  const a = {
    suena: null as string | null,
    alTerminar: null as ((n: string) => void) | null,
    alEmpezar: null as ((n: string, desde: number) => void) | null,
    canciones: () => lista,
    music(n: string | null) {
      if (n && n !== a.suena) a.alEmpezar?.(n, 0);
      a.suena = n;
    },
    radio() {},
    porElCarro() {},
    adelanta() {},
    vaLaMusica: () => 0,
    reinicia: () => true,
  };
  return { a, r: new Rocola(a as unknown as AudioEngine) };
}

describe('la cancion de cada lugar', () => {
  it('en un lugar nuevo es la primera del menu, en los de siempre va el tema', () => {
    const uno = equipo();
    uno.r.menu('viernes');
    expect(uno.a.suena).toBe('viernes');
    const otro = equipo();
    otro.r.menu();
    expect(otro.a.suena).toBe('tema');
  });

  it('entra con el primer partido del lugar, y una sola vez', () => {
    const { a, r } = equipo();
    r.menu();
    r.empieza('viernes');
    expect(a.suena).toBe('viernes');
    a.alTerminar!('viernes');
    const va = a.suena;
    expect(va).not.toBe('viernes');
    r.empieza('viernes');
    expect(a.suena).toBe(va);
  });

  it('no le quita la suya a quien la pidio: queda de segunda', () => {
    const { a, r } = equipo();
    r.menu();
    r.toca('caldero');
    r.empieza('cancha');
    expect(a.suena).toBe('caldero');
    a.alTerminar!('caldero');
    expect(a.suena).toBe('cancha');
  });

  it('con la musica parada no la prende', () => {
    const { a, r } = equipo();
    r.menu();
    r.pausa();
    r.empieza('cancha');
    expect(a.suena).toBe(null);
  });
});
