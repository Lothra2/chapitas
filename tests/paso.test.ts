import { describe, expect, test } from 'vitest';
import { Paso } from '../src/core/paso';

/** Un telefono de mentira: cuanto tarda un cuadro segun la escala, en pantalla de 60. */
function corre(p: Paso, seg: number, cuesta: (escala: number, t: number) => number, piso = 1): { escala: number; bajos: number } {
  let t = 0;
  let e = 1;
  let bajos = 0;
  while (t < seg) {
    const ms = Math.max(piso, Math.ceil(cuesta(e, t) / 16.667)) * 16.667;
    e = p.mide(ms + (Math.random() - 0.5) * 0.8);
    if (e < 1) bajos += ms / 1000;
    t += ms / 1000;
  }
  return { escala: e, bajos };
}

describe('la resolucion busca sola lo que el equipo aguanta', () => {
  test('si nadie ha tocado la pagina no se mueve', () => {
    const p = new Paso();
    expect(corre(p, 60, () => 30).bajos).toBe(0);
  });

  test('en ahorro de bateria, a 30 fijos, se queda en el maximo', () => {
    const p = new Paso();
    p.arranca();
    const r = corre(p, 600, () => 9, 2);
    expect(r.escala).toBe(1);
    expect(p.ahogado).toBe(false);
    // Solo se le van unos segundos comprobando que la culpa no era suya.
    expect(r.bajos).toBeLessThan(12);
  });

  test('si lo que pesa es el procesador tampoco baja', () => {
    const p = new Paso();
    p.arranca();
    expect(corre(p, 120, (e) => 24 + 2 * e * e).escala).toBe(1);
    expect(p.ahogado).toBe(false);
  });

  test('si pesa la grafica, encuentra el nivel mas alto que va a 60', () => {
    for (const [plena, espera] of [[15, 1], [19, 0.9], [23, 0.8], [30, 0.7], [40, 0.6]] as const) {
      const p = new Paso();
      p.arranca();
      const f = (e: number): number => 2.5 + (plena - 2.5) * e * e;
      expect(f(espera)).toBeLessThan(16.667);
      expect(corre(p, 40, f).escala).toBeCloseTo(espera, 5);
      expect(p.ahogado).toBe(false);
    }
  });

  test('si ni en el minimo da, avisa para bajar la calidad', () => {
    const p = new Paso();
    p.arranca();
    const r = corre(p, 60, (e) => 12 + 80 * e * e);
    expect(r.escala).toBe(0.5);
    expect(p.ahogado).toBe(true);
  });

  test('cuando se enfria vuelve a subir', () => {
    const p = new Paso();
    p.arranca();
    const r = corre(p, 420, (e, t) => (t < 60 ? 3 + 30 * e * e : 3 + 9 * e * e));
    expect(r.escala).toBe(1);
  });
});
