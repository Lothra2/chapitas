import { existsSync } from 'node:fs';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

/**
 * Al compartir el enlace sale con foto y nombre. Las direcciones tienen que ir completas y
 * solo las sabe quien publica: sin SITIO no se pone nada.
 */
function tarjeta(sitio = process.env.SITIO?.replace(/\/+$/, '')): Plugin {
  const dice = 'Béisbol de calle, Caracas 2000 y pico. Se lanza una chapa, se batea con palo de escoba y se juega aquí mismo, sin instalar nada.';
  const meta = (attrs: Record<string, string>) => ({ tag: 'meta', attrs, injectTo: 'head' as const });
  return {
    name: 'tarjeta',
    transformIndexHtml: () =>
      sitio
        ? [
            meta({ name: 'description', content: dice }),
            meta({ property: 'og:type', content: 'website' }),
            meta({ property: 'og:locale', content: 'es_VE' }),
            meta({ property: 'og:site_name', content: 'Chapitas' }),
            meta({ property: 'og:title', content: 'Chapitas' }),
            meta({ property: 'og:description', content: dice }),
            meta({ property: 'og:url', content: `${sitio}/` }),
            meta({ property: 'og:image', content: `${sitio}/iconos/tarjeta.jpg` }),
            meta({ property: 'og:image:width', content: '1200' }),
            meta({ property: 'og:image:height', content: '630' }),
            meta({ property: 'og:image:alt', content: 'Un bateador le pega a una chapa con un palo de escoba, al lado de una gavera' }),
            meta({ name: 'twitter:card', content: 'summary_large_image' }),
          ]
        : [],
  };
}

// Base relativa: el mismo build sirve en un dominio propio, en una subcarpeta
// o como pagina publicada desde archivos.
export default defineConfig({
  base: './',
  plugins: [tarjeta()],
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
