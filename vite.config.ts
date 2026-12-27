import { defineConfig } from 'vitest/config';

// Base relativa: el mismo build sirve en un dominio propio, en una subcarpeta
// o como pagina publicada desde archivos.
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 2500,
    assetsInlineLimit: 0,
  },
  server: { host: true, port: 5173 },
  preview: { host: true, port: 4173 },
  test: { environment: 'node', include: ['tests/**/*.test.ts'] },
});
