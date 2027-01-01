import { $, el, svg, choices, showTip, hideTip } from './lib/dom.js';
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
    return el('div.score', {}, el('h3', {}, el(`i.${cls}`), name), el('b', {}, pct(r.all_scans[k])), el('p', {}, `${what[k]} Version 1 scored ${pct(r.v1_all_scans[k])}.`),
      strip, el('div.scale', {}, el('span', {}, '0%'), el('span', {}, 'each dot is a patient'), el('span', {}, '100%')));
  }));
}

function missing(r) {
  const all = r.combos.flatMap((c) => REG.map(([g]) => c.filled[g] > c.v1[g]));
  const mean = (k, g, of = r.combos) => of.reduce((s, c) => s + c[k][g], 0) / of.length;
  const noCe = r.combos.filter((c) => !c.have.includes('T1CE')), withCe = r.combos.filter((c) => c.have.includes('T1CE'));
  const lanes = el('div.dumb'), text = el('p'), pick = el('div.seg', { role: 'group', 'aria-label': 'Tumor part shown' });
  const show = (g) => {
    const name = REG.find(([k]) => k === g)[1].toLowerCase();
    text.textContent = `On average, the ${name} match rises from ${pct(mean('v1', g))} to ${pct(mean('filled', g))}. A tumor model trained to work around blank scans, without rebuilding them, reaches ${pct(mean('blank', g))}.`;
    lanes.replaceChildren(...r.combos.map((c) => {
      const f = c.filled[g], b = c.v1[g];
      const tip = (e) => showTip(e, [`Available: ${c.have.join(', ')}`, `Version 2: ${pct(f)}`, `Version 1: ${pct(b)}`, `Trained on blanks: ${pct(c.blank[g])}`]);
      return el('div.row', { onpointermove: tip, onpointerleave: hideTip }, el('span', {}, c.have.join(' + ')),
        el('div.lane', {}, el('u', { style: { left: `${Math.min(f, b) * 100}%`, width: `${Math.abs(f - b) * 100}%` } }),
          el('i.b', { style: { left: `${b * 100}%` } }), el('i.a', { style: { left: `${f * 100}%` } })), el('b', {}, pct(f)));
    }));
  };
  choices(pick, REG.map(([k, name]) => [k, name]), 'WT', show);
  show('WT');
  return el('div.chart', {}, el('h3', {}, `With scans missing, version 2 beats version 1 in ${all.filter(Boolean).length} of ${all.length} comparisons`),
    el('p', {}, `T1CE still matters most. Without it the enhancing match averages ${pct(mean('filled', 'ET', noCe))}; with it, ${pct(mean('filled', 'ET', withCe))}.`),
    pick, text,
    el('div.legend', {}, el('span', {}, el('i.a'), 'Version 2'), el('span', {}, el('i.b'), 'Version 1')),
    lanes,
    table('Show the numbers', ['Available', 'Version 2 WT', 'TC', 'ET', 'Version 1 WT', 'TC', 'ET', 'Trained on blanks WT', 'TC', 'ET'],
      r.combos.map((c) => [c.have.join(' + '), ...['filled', 'v1', 'blank'].flatMap((k) => REG.map(([g]) => pct(c[k][g])))])));
}

const bar = (name, v, color, tip) => el('div.row', { onpointermove: (e) => showTip(e, tip), onpointerleave: hideTip },
  el('span', {}, name), el('div.lane', {}, el('u.bar', { style: { width: `${v * 100}%`, background: `var(--${color})` } })));

function honest(r) {
  const c = r.coverage, name = ['Own range', 'One range for all'];
  const group = (own, one) => el('div.dumb', {}, [[name[0], own, 'edema'], [name[1], one, 'core']].flatMap(([n, v, col]) => {
    const b = bar(n, v, col, [n, `Held the true size: ${pct(v)}`, `Target: ${pct(c.target)}`]);
    b.append(el('b', {}, pct(v)));
    return b;
  }));
  return el('div.chart', {}, el('h3', {}, 'Size ranges that widen when scans are missing'),
    el('p', {}, `The scan lab gives a range for the true tumor size. It is meant to hold for ${pct(c.target)} of patients. The ranges come from how far off the model was on ${c.calibration_patients} separate patients, measured again for each set of scans.`),
    el('p.sub', {}, 'Enhancing tumor when T1CE is missing'), group(c.et_without_t1ce, c.et_without_t1ce_one_range),
    el('p.sub', {}, 'All tumor parts and sets of scans'), group(c.all, c.all_one_range),
    el('p', {}, `How often the range held on the ${r.patients} test patients. “One range for all” uses the error measured with all four scans, which is too sure of itself when a scan is gone.`));
}

function rebuilt(r) {
  const rows = SCANS.map((s) => { const c = r.combos.find((x) => x.have.length === 3 && !x.have.includes(s)); return [s, c.ssim[s], c.tumor_error[s]]; });
  const lone = r.combos.filter((c) => c.have.length === 1).flatMap((c) => Object.values(c.ssim));
  return el('div.chart', {}, el('h3', {}, 'How close the rebuilt scans are'),
    el('p', {}, `Each scan rebuilt from the other three. Structural similarity runs from 0 to 1, where 1 is identical. With only one scan to work from, it averages ${(lone.reduce((a, b) => a + b, 0) / lone.length).toFixed(2)}.`),
    el('div.dumb', {}, rows.map(([s, q, t]) => {
      const b = bar(s, q, 'edema', [`${s} rebuilt`, `Similarity (SSIM): ${q.toFixed(3)}`, `Average error inside the tumor: ${pct(t)} of the brightness scale`]);
      b.append(el('b', {}, q.toFixed(2)));
      return b;
    })),
    table('Show the numbers', ['Rebuilt scan', 'SSIM', 'Error inside the tumor'], rows.map(([s, q, t]) => [s, q.toFixed(3), t.toFixed(3)])));
}

export function startResults(r) {
  const body = $('#results-body');
  if (!r) {
    body.replaceChildren(el('div.head', {}, el('h2', {}, 'Results')), el('p.pending', {}, 'The final test scores appear here once the models have been trained.'));
  } else {
    body.replaceChildren(
      el('div.head', {}, el('h2', {}, `Tested on ${r.patients} patients the models had never seen`),
        el('p', {}, 'The score is Dice overlap: 100% means the predicted tumor and the expert outline match exactly, 0% means they do not touch.')),
      scores(r), el('div.duo', {}, missing(r), el('div.stack', {}, honest(r), rebuilt(r))));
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
      el('div.chart', {}, el('h3', {}, 'Final tumor model, version 2'), el('p', {}, 'A deeper U-Net that also sees the neighbouring slices, and practised on rebuilt scans. Dice on 20 validation patients after each epoch, with all four scans.'),
        lineChart({ tall: true, series: REG.map(([k, name, color]) => ({ name: name.split(' ')[0], color, points: r.history.seg.map((h) => h[k]) })), lo: 0, hi: 1, fmt: two, label: 'Validation Dice per epoch' })),
      el('div.chart', {}, el('h3', {}, 'Final generator, version 2'), el('p', {}, 'The VGG-guided design, now fusing the scans at four scales and paying extra attention to the tumor. Similarity (SSIM) of scans rebuilt for the validation patients.'),
        lineChart({ tall: true, series: [{ color: 'edema', points: r.history.synth.map((h) => h.SSIM) }], lo: 0, hi: 1, fmt: two, label: 'Validation SSIM per epoch' })))] : []),
    el('div.notes', {}, el('h3', {}, 'What to keep in mind'),
      el('p', {}, `The original run reported ${pct(f.WT)}, ${pct(f.TC)} and ${pct(f.ET)} for whole tumor, core and enhancing tumor. Those were measured on patients it had trained on, so they are not comparable with the test scores above.`),
      el('p', {}, 'The models read the central 96 slices of a scan. A tumor at the very top or bottom of the brain can be missed.'),
      el('p', {}, 'If less than 0.5 ml of enhancing tumor is marked in the whole brain, it is counted as core, because so little is usually a false alarm. A very small real one would be missed.'),
      el('p', {}, 'The size ranges hold on average over many patients like those in the dataset. They promise nothing about one patient, and nothing about scans from other sources.'),
      el('p', {}, 'Rebuilt scans are estimates. The generator can miss or soften real detail, especially contrast enhancement, which only a T1CE scan truly shows.'),
      el('p', {}, 'Every patient in the training data had a tumor and a cleaned-up, aligned scan. Healthy brains and raw hospital scans were never tested.')));
}
