// Prepara la version para publicar como pagina: copia dist a dist-pagina y
// cambia los binarios (modelos .glb y cielos .hdr) por JSON con base64, que es
// lo que esos sitios le sirven a cualquier visitante. Uso: node tools/empaca.mjs
import { cp, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const raiz = join(dirname(fileURLToPath(import.meta.url)), '..');
const de = join(raiz, 'dist');
const a = join(raiz, 'dist-pagina');

await rm(a, { recursive: true, force: true });
await cp(de, a, { recursive: true });

// Los clips del esqueleto son material de taller: el juego no los pide.
await rm(join(a, 'assets/chars/anims.glb'), { force: true });

let n = 0;
let peso = 0;
for (const f of await readdir(a, { recursive: true })) {
  const p = join(a, f);
  if (!(await stat(p)).isFile()) continue;
  if (/\.(glb|hdr)$/.test(f)) {
    const b = await readFile(p);
    await writeFile(p + '.json', JSON.stringify({ bytes: b.length, base64: b.toString('base64') }));
    await rm(p);
    n++;
    peso += b.length;
  }
}
// Los sonidos cortos van juntos: un solo viaje y suenan al instante.
const son = join(a, 'assets/audio');
const cortos = {};
for (const f of (await readdir(son)).sort()) {
  const p = join(son, f);
  // La musica de los carros baja nada mas en el lugar que la usa.
  if (!f.endsWith('.mp3') || f.startsWith('carro_') || (await stat(p)).size > 250000) continue;
  cortos[f] = (await readFile(p)).toString('base64');
  await rm(p);
}
await writeFile(join(son, 'cortos.json'), JSON.stringify(cortos));

// Instalarlo es cosa de quien tenga su propia direccion: aqui va dentro de otra pagina.
await rm(join(a, 'manifest.webmanifest'), { force: true });
await rm(join(a, 'iconos'), { recursive: true, force: true });

const ix = join(a, 'index.html');
const html = (await readFile(ix, 'utf8')).replace(/\s*<link rel="(manifest|apple-touch-icon)"[^>]*>/g, '');
if (!html.includes('name="empacado"')) await writeFile(ix, html.replace('<meta name="viewport"', '<meta name="empacado" content="1" />\n    <meta name="viewport"'));
console.log(`${n} binarios empacados, ${(peso / 1e6).toFixed(1)} MB, y ${Object.keys(cortos).length} sonidos cortos juntos`);
