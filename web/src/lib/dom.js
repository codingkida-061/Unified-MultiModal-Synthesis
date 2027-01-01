export const $ = (s, r = document) => r.querySelector(s);

/** el('div.name', {title: 'x', onclick: fn}, child, 'text') - text is always set as text. */
export function el(spec, props = {}, ...kids) {
  const [tag, ...cls] = spec.split('.');
  const n = document.createElement(tag || 'div');
  if (cls.length) n.className = cls.join(' ');
  for (const [k, v] of Object.entries(props)) {
    if (k === 'style') Object.assign(n.style, v);
    else if (k.startsWith('on') || k in n) n[k] = v;
    else n.setAttribute(k, v);
  }
  n.append(...kids.flat().filter((c) => c != null && c !== false));
  return n;
}

export function svg(tag, attrs = {}, text) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  return n;
}

/**
 * A 2D canvas kept in normal memory. When the graphics driver restarts, canvases on the
 * graphics card come back empty; these keep their picture.
 */
export const paper = (canvas) => canvas.getContext('2d', { willReadFrequently: true });

const ICONS = {
  prev: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7', save: 'M12 4v11m-5-4.5l5 5 5-5M5 20h14',
  spin: 'M20 12a8 8 0 1 1-2.6-5.9M20 3.5V8h-4.5', find: 'M4 8V5a1 1 0 0 1 1-1h3m8 0h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3M8 12h8',
};
export function icon(name) {
  const s = svg('svg', { viewBox: '0 0 24 24', class: 'icon', 'aria-hidden': 'true' });
  s.append(svg('path', { d: ICONS[name] }));
  return s;
}

/** Row of buttons where one is pressed. */
export function choices(box, items, current, pick) {
  box.replaceChildren(...items.map(([value, label]) => el('button', {
    type: 'button', 'aria-pressed': String(value === current),
    onclick() {
      for (const b of box.children) b.setAttribute('aria-pressed', String(b === this));
      pick(value);
    },
  }, label)));
}

export async function bytes(url) {
  const r = await fetch(url);
  if (!r.ok || (r.headers.get('content-type') || '').includes('text/html')) throw new Error(`${url} is not available`);
  return r.arrayBuffer();
}

let tip;
export function showTip(e, lines) {
  tip ??= document.body.appendChild(el('div.tip', { hidden: true }));
  tip.replaceChildren(...lines.map((l) => el('div', {}, l)));
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, e.clientX + 14))}px`;
  tip.style.top = `${e.clientY - h - 12 < 8 ? e.clientY + 18 : e.clientY - h - 12}px`;
}
export const hideTip = () => { if (tip) tip.hidden = true; };
