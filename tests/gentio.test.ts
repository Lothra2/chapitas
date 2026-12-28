import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

// Lo que cabe hacer en cada sitio se mide contra la malla del lugar con tools/gente/cabe.py y queda anotado en
// stage.json. Cada export lo borra: si esto falla, hay que correr saca.mjs y cabe.py --escribe otra vez.
const QUIETO = /^(para|habla|oye|vaso|sienta|baila|suelto)/;

describe('la gente de cada lugar', () => {
  for (const lugar of ['lasminas', 'ucv', 'parroquia', 'honor']) {
    it(`${lugar}: nadie quedo donde no cabe`, () => {
      const { gentio } = JSON.parse(readFileSync(`public/assets/stage/${lugar}/stage.json`, 'utf8')) as { gentio: { que: string; hace?: string[] }[] };
      expect(gentio.length).toBeGreaterThan(10);
      const mal = gentio.map((g, i) => ({ i, ...g })).filter((g) => !g.hace?.some((n) => QUIETO.test(n)));
      expect(mal).toEqual([]);
      // Y casi todos pueden celebrar un batazo.
      expect(gentio.filter((g) => g.hace!.some((n) => /^(feliz|salta|aplaude|salud)/.test(n))).length).toBeGreaterThan(gentio.length * 0.9);
    });
  }
});
