// Trae archivos binarios. Hay sitios que solo le sirven modelos y cielos HDR al
// dueño de la pagina, asi que la version para publicar los lleva en base64
// dentro de un JSON. Lo arma tools/empaca.mjs, que deja la marca en index.html.

export const empacado = typeof document !== 'undefined' && !!document.querySelector('meta[name="empacado"]');

export async function binario(url: string): Promise<ArrayBuffer | null> {
  const r = await fetch(empacado ? url + '.json' : url, { cache: 'no-cache' });
  if (!r.ok || (r.headers.get('content-type') ?? '').includes('text/html')) return null;
  if (!empacado) {
    const b = await r.arrayBuffer();
    return b.byteLength < 20 ? null : b;
  }
  return deBase64(((await r.json()) as { base64: string }).base64);
}

export function deBase64(b64: string): ArrayBuffer {
  const de = (Uint8Array as unknown as { fromBase64?: (s: string) => Uint8Array<ArrayBuffer> }).fromBase64;
  if (de) return de.call(Uint8Array, b64).buffer;
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out.buffer;
}
