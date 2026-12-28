import { existsSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

// Base relativa: el mismo build sirve en un dominio propio, en una subcarpeta
// o como pagina publicada desde archivos.
export default defineConfig({
  base: './',
  // El personaje con la cara del dueno no viene en el repositorio: sin el archivo, ni se pide.
  define: { __YO__: JSON.stringify(existsSync(new URL('./public/assets/chars/yo.glb', import.meta.url))) },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 2500,
    assetsInlineLimit: 0,
  },
  server: { host: true, port: 5173 },
  preview: { host: true, port: 4173 },
  // Hay pruebas que juegan miles de lanzamientos: con la maquina ocupada pasan de los 5 segundos.
  test: { environment: 'node', include: ['tests/**/*.test.ts'], testTimeout: 60000 },
});
