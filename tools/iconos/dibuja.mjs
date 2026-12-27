// Los iconos para instalar el juego: una chapa volando y el palo que la espera.
// Uso: node tools/iconos/dibuja.mjs   (necesita Playwright)
import { createRequire } from 'node:module';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const pide = createRequire(import.meta.url);
let playwright;
try {
  playwright = pide('playwright');
} catch {
  playwright = pide('@playwright/test');
}
const raiz = fileURLToPath(new URL('../..', import.meta.url));
const letra = readFileSync(`${raiz}node_modules/@fontsource/bowlby-one/files/bowlby-one-latin-400-normal.woff2`).toString('base64');

const corona = (cx, cy, r, dientes = 21) => {
  let d = '';
  for (let i = 0; i < dientes * 2; i++) {
    const a = (i / (dientes * 2)) * Math.PI * 2;
    const q = r * (i % 2 ? 0.905 : 1);
    d += `${i ? 'L' : 'M'}${(cx + Math.cos(a) * q).toFixed(1)} ${(cy + Math.sin(a) * q).toFixed(1)}`;
  }
  return d + 'Z';
};

/** `aire` es cuanto se achica el dibujo para que ningun recorte se lo coma. */
const icono = (aire) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="100%" height="100%">
<defs>
<radialGradient id="f" cx="34%" cy="18%" r="105%"><stop offset="0" stop-color="#ffc64d"/><stop offset=".55" stop-color="#e8842f"/><stop offset="1" stop-color="#8f2f1f"/></radialGradient>
<linearGradient id="p" x1="0" x2="1"><stop offset="0" stop-color="#6f4a24"/><stop offset=".45" stop-color="#e2b877"/><stop offset="1" stop-color="#7d5529"/></linearGradient>
<linearGradient id="v" x1="0" x2="1"><stop offset="0" stop-color="#1c5a39"/><stop offset=".45" stop-color="#4fbf80"/><stop offset="1" stop-color="#1c5a39"/></linearGradient>
</defs>
<rect width="512" height="512" fill="url(#f)"/>
<g transform="translate(256 256) scale(${aire}) translate(-256 -256)">
<g fill="none" stroke="#fff3da" stroke-linecap="round" opacity=".55"><path d="M20 96C96 100 150 122 196 158" stroke-width="10"/><path d="M8 168C74 166 118 178 160 202" stroke-width="7"/><path d="M76 34C134 48 180 74 216 112" stroke-width="7"/></g>
<g transform="rotate(38 256 256)"><rect x="231" y="-120" width="50" height="780" rx="20" fill="url(#p)" stroke="#232018" stroke-width="13"/><rect x="237" y="150" width="38" height="500" fill="url(#v)"/><path d="M231 150h50" stroke="#232018" stroke-width="7"/></g>
<g transform="rotate(-13 268 262)">
<path d="${corona(268, 270, 176)}" fill="#232018" opacity=".45" transform="translate(10 20)"/>
<path d="${corona(268, 262, 176)}" fill="#d8432b" stroke="#232018" stroke-width="13" stroke-linejoin="round"/>
<circle cx="268" cy="262" r="129" fill="#f4efe4" stroke="#232018" stroke-width="11"/>
<text x="266" y="311" text-anchor="middle" font-family="Bowlby" font-size="136" letter-spacing="-6" fill="#f2b233" stroke="#232018" stroke-width="20" stroke-linejoin="round" paint-order="stroke">CH</text>
<path d="M146 214a132 132 0 0 1 86-72" fill="none" stroke="#fff" stroke-width="13" stroke-linecap="round" opacity=".8"/>
</g></g></svg>`;

const b = await playwright.chromium.launch();
for (const [nombre, lado, aire] of [['180', 180, 1], ['192', 192, 1], ['512', 512, 1], ['512-recorte', 512, 0.8]]) {
  const p = await b.newPage({ viewport: { width: lado, height: lado }, deviceScaleFactor: 1 });
  await p.setContent(`<style>@font-face{font-family:Bowlby;src:url(data:font/woff2;base64,${letra})}*{margin:0}svg{display:block}</style>${icono(aire)}`);
  await p.evaluate(() => document.fonts.load('40px Bowlby', 'CH').then(() => document.fonts.ready));
  await p.screenshot({ path: `${raiz}public/iconos/${nombre}.png` });
  await p.close();
}
await b.close();
writeFileSync(
  `${raiz}public/manifest.webmanifest`,
  JSON.stringify(
    {
      name: 'Chapitas',
      short_name: 'Chapitas',
      description: 'Béisbol de calle, Caracas 2000 y pico.',
      lang: 'es',
      start_url: './',
      scope: './',
      display: 'fullscreen',
      display_override: ['fullscreen', 'standalone'],
      orientation: 'landscape',
      background_color: '#14100c',
      theme_color: '#14100c',
      icons: [
        { src: 'iconos/192.png', sizes: '192x192', type: 'image/png' },
        { src: 'iconos/512.png', sizes: '512x512', type: 'image/png' },
        { src: 'iconos/512-recorte.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
      ],
    },
    null,
    2,
  ) + '\n',
);
