// Ayudas minimas para armar la interfaz sin libreria.

type Child = Node | string | null | undefined | false;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, unknown> | null = null,
  ...children: (Child | Child[])[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (props) {
    for (const k of Object.keys(props)) {
      const v = props[k];
      if (v === undefined || v === null || v === false) continue;
      if (k === 'class') el.className = String(v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k === 'html') el.innerHTML = String(v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
      else if (k === 'data' && typeof v === 'object') for (const d of Object.keys(v as object)) el.dataset[d] = String((v as Record<string, unknown>)[d]);
      else el.setAttribute(k, String(v));
    }
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c as Node | string);
  }
  return el;
}

export function clear(el: Element): void {
  while (el.firstChild) el.removeChild(el.firstChild);
}

/** Boton que responde al primer contacto, sin esperar el "click". */
export function tap(el: HTMLElement, fn: (e: PointerEvent) => void): HTMLElement {
  el.addEventListener('pointerdown', (e) => {
    if (e.button !== undefined && e.button > 0) return;
    e.preventDefault();
    e.stopPropagation();
    el.classList.add('down');
    fn(e);
  });
  const up = () => el.classList.remove('down');
  el.addEventListener('pointerup', up);
  el.addEventListener('pointercancel', up);
  el.addEventListener('pointerleave', up);
  return el;
}

/**
 * Boton dentro de una lista que se desliza: responde al soltar, y solo si el dedo tambien
 * se apoyo en el. Si no, el toque que abrio la hoja escoge lo que le quedo debajo.
 */
export function suelta(el: HTMLElement, fn: () => void): HTMLElement {
  let apoyo = false;
  el.addEventListener('pointerdown', () => (apoyo = true));
  el.addEventListener('pointercancel', () => (apoyo = false));
  el.addEventListener('click', (e) => {
    // Sin detalle es el teclado o un lector de pantalla.
    const vale = apoyo || !e.detail;
    apoyo = false;
    if (vale) fn();
  });
  return el;
}

/** El dedo sigue siendo de este elemento aunque se salga. En un toque muy corto ya se fue. */
export function sigueDedo(el: HTMLElement, e: PointerEvent): void {
  try {
    el.setPointerCapture(e.pointerId);
  } catch {
    /* ya lo levanto */
  }
}

/** Icono de chapa en SVG: corona de 21 dientes. */
export function capSvg(fill: string, ring = '#232018', inner = ''): string {
  let d = '';
  const n = 21;
  for (let i = 0; i < n * 2; i++) {
    const a = (i / (n * 2)) * Math.PI * 2;
    const r = i % 2 === 0 ? 30 : 27;
    d += `${i === 0 ? 'M' : 'L'}${(32 + Math.cos(a) * r).toFixed(1)} ${(32 + Math.sin(a) * r).toFixed(1)}`;
  }
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><path d="${d}Z" fill="${ring}"/><circle cx="32" cy="32" r="23" fill="${fill}"/>${inner}</svg>`;
}
