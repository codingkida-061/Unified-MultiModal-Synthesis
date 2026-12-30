import { $, el, svg } from './lib/dom.js';
import { SCANS } from './lib/prepare.js';

const N = 192;
// Same order as itertools.combinations in training/export_web.py
const combos = [];
for (let r = 4; r >= 1; r--) {
  const rec = (from, set) => {
    if (set.length === r) return combos.push(set);
    for (let i = from; i < 4; i++) rec(i + 1, [...set, i]);
  };
  rec(0, []);
}
const list = (a) => (a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a.at(-1)}`);
const picture = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });

export async function startExplain(results) {
  const base = new URL('./img/', document.baseURI).href;
  let real, rebuilt, masks, truth;
  try {
    [real, rebuilt, masks, truth] = await Promise.all(['real.webp', 'rebuilt.webp', 'masks.png', 'truth.png'].map((f) => picture(base + f)));
  } catch {
    $('#flow').replaceChildren(el('p.pending', {}, 'These pictures appear once the models have been trained.'));
    return;
  }
  const on = [true, true, false, true];
  const paint = (cv, img, x, y, back) => {
    const g = cv.getContext('2d');
    g.fillStyle = '#000';
    g.fillRect(0, 0, cv.width, cv.height);
    if (back) { g.globalAlpha = 0.75; g.drawImage(back, 3 * N, 0, N, N, 0, 0, cv.width, cv.height); g.globalAlpha = 1; }
    g.drawImage(img, x, y, N, N, 0, 0, cv.width, cv.height);
  };
  const tile = (tag, name, props = {}) => {
    const cv = el('canvas', { width: 264, height: 264 });
    const t = el(`${tag}.tile`, props, cv, el('span', {}, name));
    t.cv = cv;
    return t;
  };
  const ins = SCANS.map((n, i) => tile('button', n, {
    type: 'button', onclick() {
      if (on[i] && on.filter(Boolean).length === 1) { $('#flow-text').textContent = 'At least one scan has to stay.'; return; }
      on[i] = !on[i];
      update();
    },
  }));
  const outs = SCANS.map((n) => tile('div', n));
  $('#flow-in').replaceChildren(...ins);
  $('#flow-out').replaceChildren(...outs);
  ins.forEach((t, i) => paint(t.cv, real, i * N, 0));
  paint($('#flow-truth'), truth, 0, 0, real);

  function update() {
    const have = [0, 1, 2, 3].filter((i) => on[i]);
    const row = combos.findIndex((c) => c.join() === have.join());
    ins.forEach((t, i) => {
      t.classList.toggle('gone', !on[i]);
      t.setAttribute('aria-pressed', String(on[i]));
      t.setAttribute('aria-label', `${SCANS[i]} scan, ${on[i] ? 'available. Click to remove' : 'missing. Click to add'}`);
    });
    outs.forEach((t, i) => {
      t.classList.toggle('made', !on[i]);
      paint(t.cv, on[i] ? real : rebuilt, i * N, on[i] ? 0 : row * N);
      t.lastChild.textContent = on[i] ? SCANS[i] : `${SCANS[i]} rebuilt`;
    });
    paint($('#flow-mask'), masks, 0, row * N, real);
    const gone = SCANS.filter((_, i) => !on[i]);
    const stats = results?.combos.find((c) => c.have.join() === SCANS.filter((_, i) => on[i]).join());
    const score = stats?.filled ?? results?.all_scans;
    $('#flow-text').textContent = (gone.length
      ? `${list(gone)} ${gone.length > 1 ? 'are' : 'is'} rebuilt from ${list(SCANS.filter((_, i) => on[i]))}.`
      : 'All four scans are available, so nothing needs rebuilding.')
      + (score ? ` With this set, the whole-tumor match averages ${Math.round(score.WT * 100)}% on unseen patients.` : '');
    wires();
  }

  function wires() {
    const W = $('#wires'), o = W.getBoundingClientRect();
    const at = (n) => { const r = n.getBoundingClientRect(); return { l: r.left - o.left, r: r.right - o.left, x: (r.left + r.right) / 2 - o.left, y: (r.top + r.bottom) / 2 - o.top, t: r.top - o.top, b: r.bottom - o.top }; };
    const mix = at($('#flow-mix')), net = at($('#flow-net')), end = at($('#flow-mask'));
    const paths = [];
    const link = (x1, y1, x2, y2, cls) => {
      const m = (x1 + x2) / 2, d = `M${x1} ${y1}C${m} ${y1} ${m} ${y2} ${x2} ${y2}`;
      paths.push(svg('path', { d }));
      if (cls) paths.push(svg('path', { d, class: cls }));
    };
    ins.forEach((t, i) => { const p = at(t); link(p.r, p.y, mix.l, mix.y, on[i] && 'live'); });
    outs.forEach((t, i) => { const p = at(t); link(mix.r, mix.y, p.l, p.y, on[i] ? '' : 'live made'); });
    if (net.l > at(outs[0]).r) {
      outs.forEach((t, i) => { const p = at(t); link(p.r, p.y, net.l, net.y, on[i] ? 'live' : 'live made'); });
      link(net.r, net.y, end.l, net.y, 'live');
    }
    W.replaceChildren(...paths);
  }
  const watch = new ResizeObserver(wires);
  watch.observe($('#flow'));
  update();
}
