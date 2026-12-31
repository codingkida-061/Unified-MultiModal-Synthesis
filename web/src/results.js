import { $, el, svg, showTip, hideTip } from './lib/dom.js';
import { SCANS } from './lib/prepare.js';
import runs from './data/notebook-runs.json';

const pct = (v) => `${Math.round(v * 100)}%`;
const REG = [['WT', 'Whole tumor', 'edema'], ['TC', 'Tumor core', 'core'], ['ET', 'Enhancing tumor', 'enhancing']];

/** Line chart with crosshair. series: [{name, color, points: [y...]}], x is 1..n. */
function lineChart({ series, fmt, lo, hi, tall, label, unit = 'Epoch' }) {
  const node = svg('svg', { class: `line${tall ? ' tall' : ''}`, role: 'img', 'aria-label': label });
  const n = Math.max(...series.map((s) => s.points.length));
  const draw = () => {
    const W = node.clientWidth, H = node.clientHeight;
    if (!W) return;
    const L = 38, R = series.length > 1 ? 104 : 44, T = 12, B = 24;
    const X = (i) => L + (n > 1 ? (i / (n - 1)) * (W - L - R) : 0);
    const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
    node.replaceChildren();
    for (let g = 0; g <= 2; g++) {
      const v = lo + ((hi - lo) * g) / 2;
      node.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: Y(v), y2: Y(v) }),
        svg('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end' }, fmt(v)));
    }
    node.append(svg('text', { x: L, y: H - 4 }, `${unit} 1`), svg('text', { x: W - R, y: H - 4, 'text-anchor': 'end' }, String(n)));
    const ends = [];
    for (const s of series) {
      node.append(svg('path', { class: 's', stroke: `var(--${s.color})`, d: s.points.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join('') }));
      const v = s.points.at(-1), x = X(s.points.length - 1);
      node.append(svg('circle', { cx: x, cy: Y(v), r: 4, fill: `var(--${s.color})`, stroke: 'var(--bg)', 'stroke-width': 2 }));
      ends.push({ x: x + 9, y: Y(v) + 4, t: series.length > 1 ? `${s.name} ${fmt(v)}` : fmt(v) });
    }
    ends.sort((a, b) => a.y - b.y);
    ends.forEach((e, i) => { if (i && e.y - ends[i - 1].y < 16) e.y = ends[i - 1].y + 16; node.append(svg('text', { class: 'end', x: e.x, y: e.y }, e.t)); });
    const cross = svg('line', { y1: T, y2: H - B, stroke: 'var(--soft)', visibility: 'hidden' });
    node.append(cross);
    node.onpointermove = (e) => {
      const i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - node.getBoundingClientRect().left - L) / (W - L - R)) * (n - 1))));
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.setAttribute('visibility', 'visible');
      showTip(e, [`${unit} ${i + 1}`, ...series.filter((s) => s.points[i] != null).map((s) => `${series.length > 1 ? `${s.name}: ` : ''}${fmt(s.points[i])}`)]);
    };
    node.onpointerleave = () => { cross.setAttribute('visibility', 'hidden'); hideTip(); };
  };
  new ResizeObserver(draw).observe(node);
  return node;
}

const table = (title, head, rows) => el('details', {}, el('summary', {}, title), el('div.scroll', {},
  el('table', {}, el('thead', {}, el('tr', {}, head.map((h) => el('th', { scope: 'col' }, h)))),
    el('tbody', {}, rows.map((r) => el('tr', {}, r.map((c) => el('td', {}, String(c)))))))));

function scores(r) {
  const what = {
    WT: 'Everything abnormal: swelling, core and enhancing tissue.',
    TC: 'The solid tumor without the swelling around it.',
    ET: 'The active part that takes up contrast dye.',
  };
  return el('div.scores', {}, REG.map(([k, name, cls]) => {
    const strip = el('div.strip', { role: 'img', 'aria-label': `${name} score of each patient` }, r.per_patient.map((p) => el(`i.${cls}`, {
      style: { left: `${p[k] * 100}%` },
      onpointermove: (e) => showTip(e, [p.id, `${name}: ${pct(p[k])}`]), onpointerleave: hideTip,
    })));
    return el('div.score', {}, el('h3', {}, el(`i.${cls}`), name), el('b', {}, pct(r.all_scans[k])), el('p', {}, what[k]),
      strip, el('div.scale', {}, el('span', {}, '0%'), el('span', {}, 'each dot is a patient'), el('span', {}, '100%')));
  }));
}

function missing(r) {
  const lanes = r.combos.map((c) => {
    const f = c.filled.WT, b = c.blank.WT;
    const show = (e) => showTip(e, [`Available: ${c.have.join(', ')}`, `Rebuilt first: ${pct(f)}`, `Left blank: ${pct(b)}`]);
    return el('div.row', { onpointermove: show, onpointerleave: hideTip }, el('span', {}, c.have.join(' + ')),
      el('div.lane', {}, el('u', { style: { left: `${Math.min(f, b) * 100}%`, width: `${Math.abs(f - b) * 100}%` } }),
        el('i.b', { style: { left: `${b * 100}%` } }), el('i.a', { style: { left: `${f * 100}%` } })), el('b', {}, pct(f)));
  });
  const wins = r.combos.filter((c) => c.filled.WT > c.blank.WT).length;
  const mean = (k) => r.combos.reduce((s, c) => s + c[k].WT, 0) / r.combos.length;
  const avgOf = (g, withCe) => { const v = r.combos.filter((c) => c.have.includes('T1CE') === withCe).map((c) => c.filled[g]); return pct(v.reduce((a, b) => a + b, 0) / v.length); };
  return el('div.chart', {}, el('h3', {}, `Rebuilding helps find the whole tumor in ${wins} of ${r.combos.length} missing-scan cases`),
    el('p', {}, `Whole-tumor match for each set of available scans. On average it is ${pct(mean('filled'))} when missing scans are rebuilt and ${pct(mean('blank'))} when they are left blank. The tumor model never trained on blank scans, so that comparison is an easy one to win.`),
    el('p', {}, `T1CE is the scan that matters most. When it is missing, the core match averages ${avgOf('TC', false)} and the enhancing match ${avgOf('ET', false)}, even after rebuilding. When it is there, they average ${avgOf('TC', true)} and ${avgOf('ET', true)}.`),
    el('div.legend', {}, el('span', {}, el('i.a'), 'Missing scans rebuilt'), el('span', {}, el('i.b'), 'Missing scans left blank')),
    el('div.dumb', {}, lanes),
    table('Show the numbers', ['Available', 'Rebuilt WT', 'TC', 'ET', 'Blank WT', 'TC', 'ET'],
      r.combos.map((c) => [c.have.join(' + '), ...['filled', 'blank'].flatMap((k) => REG.map(([g]) => pct(c[k][g])))])));
}

function rebuilt(r) {
  const one = r.combos.filter((c) => c.have.length === 3);
  const rows = SCANS.map((s) => { const c = one.find((x) => !x.have.includes(s)); return [s, c.psnr[s], c.ssim[s]]; });
  const lo = r.combos.filter((c) => c.have.length === 1);
  const avg = (cs, k) => { const v = cs.flatMap((c) => Object.values(c[k])); return v.reduce((a, b) => a + b, 0) / v.length; };
  return el('div.chart', {}, el('h3', {}, 'How close the rebuilt scans are'),
    el('p', {}, `Each scan rebuilt from the other three. Structural similarity runs from 0 to 1, where 1 is identical. With only one scan to work from, it averages ${avg(lo, 'ssim').toFixed(2)}.`),
    el('div.dumb', {}, rows.map(([s, p, q]) => el('div.row', { onpointermove: (e) => showTip(e, [`${s} rebuilt`, `Similarity (SSIM): ${q.toFixed(3)}`, `PSNR: ${p.toFixed(1)} dB`]), onpointerleave: hideTip },
      el('span', {}, s), el('div.lane', {}, el('u', { style: { left: 0, width: `${q * 100}%`, height: '14px', marginTop: '-7px', background: 'var(--edema)', borderRadius: '0 4px 4px 0' } })), el('b', {}, q.toFixed(2))))),
    table('Show the numbers', ['Rebuilt scan', 'SSIM', 'PSNR (dB)'], rows.map(([s, p, q]) => [s, q.toFixed(3), p.toFixed(1)])));
}

export function startResults(r) {
  const body = $('#results-body');
  if (!r) {
    body.replaceChildren(el('div.head', {}, el('h2', {}, 'Results')), el('p.pending', {}, 'The final test scores appear here once the models have been trained.'));
  } else {
    body.replaceChildren(
      el('div.head', {}, el('h2', {}, `Tested on ${r.patients} patients the models had never seen`),
        el('p', {}, 'The score is Dice overlap: 100% means the predicted tumor and the expert outline match exactly, 0% means they do not touch.')),
      scores(r), el('div.duo', {}, missing(r), rebuilt(r)));
  }

  const t = $('#training-body');
  const card = (title, text, chart) => el('div.chart', {}, el('h3', {}, title), el('p', {}, text), chart);
  const db = (v) => v.toFixed(0), two = (v) => v.toFixed(2);
  const kaggle = [
    card('1. Adversarial generator', 'Four critics judged the rebuilt scans. Quality (PSNR) swung between 3 and 15 dB, and the run was stopped after epoch 58.',
      lineChart({ series: [{ color: 'edema', points: runs.gan.map((v) => v[0]) }], lo: 0, hi: 30, fmt: db, label: 'PSNR in decibels per epoch, adversarial generator' })),
    card('2. Generator with VGG guidance', `The critics were replaced by a loss that compares image features. It peaked at ${Math.max(...runs.vgg.map((v) => v[0])).toFixed(1)} dB and became the final design.`,
      lineChart({ series: [{ color: 'edema', points: runs.vgg.map((v) => v[0]) }], lo: 0, hi: 30, fmt: db, label: 'PSNR in decibels per epoch, generator with VGG guidance' })),
    card('3. Tumor or not', 'A 2D U-Net learned a single yes-or-no tumor mask from flat slices. Dice score per epoch.',
      lineChart({ series: [{ color: 'edema', points: runs.binary }], lo: 0, hi: 1, fmt: two, label: 'Dice per epoch, single-class U-Net' })),
    card('4. 3D patches', 'Two 3D U-Nets, on random patches and on patches around the tumor. The second learned faster, but both had only 5 epochs. Lower loss is better.',
      lineChart({ series: [{ name: 'Random', color: 'core', points: runs.random3d }, { name: 'Tumor', color: 'edema', points: runs.focused3d }], lo: 1.5, hi: 2.2, fmt: two, label: 'Loss per epoch, 3D U-Nets' })),
  ];
  const f = runs.final;
  t.replaceChildren(
    el('div.head', {}, el('h2', {}, 'How the models got here'),
      el('p', {}, 'The original Kaggle experiments, with the curves they actually printed. Each point comes from one small batch of training patients, which is why the lines jump around.')),
    el('div.runs', {}, kaggle),
    ...(r ? [el('div.duo', {},
      el('div.chart', {}, el('h3', {}, 'Final tumor model'), el('p', {}, 'The four-class U-Net, retrained so that its scores could be checked fairly. Dice on 20 validation patients after each epoch.'),
        lineChart({ tall: true, series: REG.map(([k, name, color]) => ({ name: name.split(' ')[0], color, points: r.history.seg.map((h) => h[k]) })), lo: 0, hi: 1, fmt: two, label: 'Validation Dice per epoch' })),
      el('div.chart', {}, el('h3', {}, 'Final generator'), el('p', {}, 'The VGG-guided generator, retrained on the same patients. Similarity (SSIM) of scans rebuilt for the validation patients.'),
        lineChart({ tall: true, series: [{ color: 'edema', points: r.history.synth.map((h) => h.SSIM) }], lo: 0, hi: 1, fmt: two, label: 'Validation SSIM per epoch' })))] : []),
    el('div.notes', {}, el('h3', {}, 'What to keep in mind'),
      el('p', {}, `The original run reported ${pct(f.WT)}, ${pct(f.TC)} and ${pct(f.ET)} for whole tumor, core and enhancing tumor. Those were measured on patients it had trained on, so they are not comparable with the test scores above.`),
      el('p', {}, 'The models read the central 96 slices of a scan. A tumor at the very top or bottom of the brain can be missed.'),
      el('p', {}, 'If less than 0.5 ml of enhancing tumor is marked in the whole brain, it is counted as core, because so little is usually a false alarm. A very small real one would be missed.'),
      el('p', {}, 'Rebuilt scans are estimates. The generator can miss or soften real detail, especially contrast enhancement, which only a T1CE scan truly shows.'),
      el('p', {}, 'Every patient in the training data had a tumor and a cleaned-up, aligned scan. Healthy brains and raw hospital scans were never tested.')));
}
