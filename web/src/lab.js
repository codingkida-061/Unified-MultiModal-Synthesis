import { $, el, svg, choices, bytes, paper, icon } from './lib/dom.js';
import { readNifti, writeMask, ScanError } from './lib/nifti.js';
import { SCANS, SIZE, windowOf, placeSlice, checkSet } from './lib/prepare.js';
import { REGIONS, volumes, dice, dropTinyEnhancing, perSlice, sizeRange, nextScan } from './lib/measure.js';
import { BrainView, TUMOR, calm } from './scene/brain.js';
import { buildField, toBytes } from './scene/field.js';

const BASE = new URL('./', document.baseURI).href;
const RGB = { 1: [208, 138, 42], 2: [43, 159, 216], 3: [240, 86, 122] };
const FILES = ['t1', 't2', 't1ce', 'flair'];
const wait = () => new Promise((r) => setTimeout(r, 16));

const S = {
  vols: [null, null, null, null], names: ['', '', '', ''], on: [false, false, false, false],
  truth: null, made: [null, null, null, null], mask: null, dropped: 0, usedOn: null, view: 3, real: false,
  k: 48, busy: false, job: 0, tops: [1, 1, 1, 1], madeTops: [1, 1, 1, 1], label: '', odd: false,
};
let brain, worker, box, known = null, trained = false, demo = [];

const dims = () => S.vols.find(Boolean)?.dims;
const spacing = () => S.vols.find(Boolean)?.spacing;
const say = (t, bad = false) => { const n = $('#status'); n.textContent = t; n.classList.toggle('bad', bad); };

export function startLab(results) {
  demo = results?.demo || [];
  trained = !!results;
  known = results;
  try {
    brain = new BrainView($('#lab-brain'), { distance: 2.0, pitch: 0.55, yaw: 0.7 });
    tools3d();
  } catch { $('.mini').hidden = true; }

  choices($('#patients'), demo.map((p, i) => [i, `Patient ${i + 1}`]), 0, loadDemo);
  if (!demo.length) $('#patients').replaceChildren(el('p.status', {}, 'Demo patients are added after training.'));
  $('#files').onchange = (e) => { addFiles([...e.target.files]); e.target.value = ''; };
  const drop = $('#drop'), lab = $('#lab');
  lab.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  lab.addEventListener('dragleave', (e) => { if (!lab.contains(e.relatedTarget)) drop.classList.remove('over'); });
  lab.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); addFiles([...e.dataTransfer.files]); });
  $('#run').onclick = run;
  $('#depth').oninput = (e) => { S.k = +e.target.value; draw(); };
  for (const [id, by] of [['prev', -1], ['next', 1]]) {
    $(`#${id}`).append(icon(id));
    $(`#${id}`).onclick = () => { if (dims()) { S.k = Math.max(0, Math.min(+$('#depth').max, S.k + by)); draw(); } };
  }
  $('#run').prepend(icon('find'));
  $('#slice').addEventListener('contextrestored', draw);
  for (const id of ['#show-pred', '#show-truth', '#opacity']) $(id).oninput = draw;
  slots();
  views();

  const seen = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    seen.disconnect();
    if (demo.length) loadDemo(0);
    else $('#film-empty').textContent = 'Add a scan to begin.';
  }, { rootMargin: '300px' });
  seen.observe(lab);
}

/** Buttons under the 3D brain: named views, slow turning, and how much the tumor shows through. */
function tools3d() {
  const views = $('#look'), spin = $('#spin');
  const still = () => { for (const b of views.children) b.setAttribute('aria-pressed', 'false'); };
  const turning = (on) => { brain.spin = on; spin.setAttribute('aria-pressed', String(on)); brain.wake(); };
  choices(views, [['top', 'Top'], ['side', 'Side'], ['front', 'Front']], null, (v) => { turning(false); brain.look(v); });
  spin.append(icon('spin'));
  spin.onclick = () => { still(); turning(!brain.spin); };
  $('#lab-brain').addEventListener('pointerdown', () => { still(); turning(false); });
  $('#lab-brain').addEventListener('keydown', (e) => { if (e.key.startsWith('Arrow')) { still(); turning(false); } });
  $('#through').oninput = (e) => brain.setThrough(e.target.value / 100);
  if (calm.matches) spin.hidden = true;
}

/** Marks above the slice slider: how much tumor each slice holds. */
function strip() {
  const box = $('#strip'), show = S.mask && !S.busy;
  const rows = show ? perSlice(S.mask, dims(), windowOf(dims())) : [];
  const top = Math.max(1, ...rows.map((r) => r[0] + r[1] + r[2])), H = 26;
  box.replaceChildren();
  box.setAttribute('viewBox', `0 0 ${Math.max(1, rows.length)} ${H}`);
  let first = -1, last = -1;
  rows.forEach(([core, edema, enhancing], k) => {
    let y = H;
    for (const [cls, n] of [['edema', edema], ['core', core], ['enhancing', enhancing]]) {
      const h = (n / top) * H;
      if (h > 0) box.append(svg('rect', { class: cls, x: k + 0.1, y: (y -= h).toFixed(2), width: 0.8, height: h.toFixed(2) }));
    }
    if (core + edema + enhancing) { if (first < 0) first = k; last = k; }
  });
  box.setAttribute('aria-label', first < 0 ? 'No tumor marked yet' : `Tumor marked in slices ${first + 1} to ${last + 1}`);
}

function reset() {
  S.job++;
  S.busy = false;
  Object.assign(S, { truth: null, mask: null, dropped: 0, usedOn: null, made: [null, null, null, null], real: false });
  $('#progress').hidden = true;
  $('.film').classList.remove('busy');
  if (brain) brain.paused = false;
}

async function loadDemo(i) {
  reset();
  const job = S.job, p = demo[i];
  $('#run').disabled = true;
  $('.film').classList.add('loading');
  say('Loading the scans…');
  try {
    const bufs = await Promise.all([...FILES, 'seg'].map((f) => bytes(`${BASE}demo/${p.dir}/${f}.nii.gz`)));
    const vols = [];
    for (const b of bufs) { vols.push(readNifti(b)); await wait(); }
    if (job !== S.job) return;
    const seg = vols.pop();
    S.vols = vols;
    S.names = FILES.map(() => 'BraTS 2019 test patient');
    S.on = [true, true, true, true];
    S.truth = Uint8Array.from(seg.data, (v) => (v === 4 ? 3 : v));
    S.label = `patient-${i + 1}`;
    S.odd = false;
    loaded();
    say(`${p.grade === 'HGG' ? 'High' : 'Low'}-grade tumor. The models never trained on this patient.`);
  } catch (e) {
    if (job === S.job) { say(`Could not load this patient. ${e.message}`, true); $('#film-empty').textContent = 'No scan loaded.'; }
  } finally {
    if (job === S.job) $('.film').classList.remove('loading');
  }
}

function kindOf(name) {
  const n = name.toLowerCase();
  if (/t1[-_ ]?(ce|c|gd|contrast)/.test(n)) return 2;
  if (/flair/.test(n)) return 3;
  if (/t2/.test(n)) return 1;
  if (/t1/.test(n)) return 0;
  return -1;
}

async function addFiles(files) {
  if (!files.length) return;
  const own = S.names.some((n) => n && n !== 'BraTS 2019 test patient');
  reset();
  if (!own) { S.vols = [null, null, null, null]; S.names = ['', '', '', '']; S.on = [false, false, false, false]; }
  for (const b of $('#patients').children) b.setAttribute?.('aria-pressed', 'false');
  const problems = [];
  for (const f of files) {
    if (/seg|mask|label/i.test(f.name)) { problems.push(`${f.name}: skipped, it is a mask rather than a scan.`); continue; }
    say(`Reading ${f.name}…`);
    await wait();
    let c = kindOf(f.name);
    if (c < 0) c = S.vols.findIndex((v) => !v);
    if (c < 0) { problems.push(`${f.name}: could not tell which scan this is. Put T1, T2, T1CE or FLAIR in the name.`); continue; }
    try {
      S.vols[c] = readNifti(await f.arrayBuffer());
      S.names[c] = f.name;
      S.on[c] = true;
    } catch (e) {
      problems.push(`${f.name}: ${e instanceof ScanError ? e.message : 'could not be read.'}`);
    }
  }
  S.label = 'my-scan';
  const clash = S.vols.some(Boolean) ? checkSet(S.vols) : null;
  if (S.vols.some(Boolean) && !clash) {
    loaded();
    const n = S.vols.filter(Boolean).length;
    const d = dims();
    const odd = d[0] < 150 || d[2] < 90 || spacing().some((s) => s < 0.8 || s > 1.25);
    const shifted = S.vols.some((v) => v && below(v.data) > 0.01);
    if (odd) problems.push('These scans do not look like BraTS-style 1 mm volumes, so the result will probably be poor.');
    if (shifted) problems.push('Some brightness values are below zero. The models expect the original brightness, with 0 outside the brain, so the result will probably be poor.');
    S.odd = odd || shifted;
    say([`${n} of 4 scans loaded${n < 4 ? '. The others will be rebuilt' : ''}.`, ...problems].join(' '), problems.length > 0);
  } else {
    slots();
    $('#run').disabled = true;
    say([clash, ...problems].filter(Boolean).join(' '), true);
  }
}

function loaded() {
  $('#film-empty').hidden = true;
  S.tops = S.vols.map((v) => (v ? topOf(v.data) : 1));
  S.view = S.vols[3] ? 3 : S.vols.findIndex(Boolean);
  const w = windowOf(dims());
  $('#depth').max = w.n - 1;
  S.k = Math.min(Math.floor(w.n / 2), w.n - 1);
  $('#truth-wrap').hidden = !S.truth;
  $('#show-truth').checked = false;
  $('#run').disabled = false;
  slots(); views(); findings(); model3d(); strip(); draw();
}

/** Share of values below zero, from a sample. */
function below(data) {
  let n = 0, all = 0;
  for (let i = 0; i < data.length; i += 61, all++) if (data[i] < 0) n++;
  return n / all;
}

function topOf(data) {
  const p = [];
  for (let i = 0; i < data.length; i += 61) if (data[i] > 0) p.push(data[i]);
  p.sort((a, b) => a - b);
  return p[Math.floor(p.length * 0.995)] || 1;
}

function slots() {
  $('#slots').replaceChildren(...SCANS.map((name, c) => {
    const has = !!S.vols[c];
    const note = !has ? 'Missing: will be rebuilt' : S.on[c] ? S.names[c] : 'Switched off: will be rebuilt';
    return el('li', {}, el(`label${has && S.on[c] ? '' : '.off'}`, {},
      el('span', {}, el('b', {}, name), el('small', { title: note }, note)),
      el('input', {
        type: 'checkbox', checked: has && S.on[c], disabled: !has || S.busy, 'aria-label': `Use the ${name} scan`,
        onchange(e) {
          if (!e.target.checked && S.on.filter(Boolean).length === 1) {
            e.target.checked = true;
            return say('Keep at least one scan switched on.', true);
          }
          S.on[c] = e.target.checked;
          slots();
          if (S.mask) say('The scans have changed. Run it again to update the result.');
          draw();
        },
      })));
  }));
}

function views() {
  choices($('#views'), SCANS.map((n, i) => [i, n]), S.view, (v) => { S.view = v; S.real = false; draw(); });
}

// ------------------------------------------------------------------ running the models
function run() {
  if (S.busy || !dims()) return;
  if (!trained) return say('The trained models have not been added to this site yet, so it cannot predict anything.', true);
  const problem = checkSet(S.vols.map((v, c) => (S.on[c] ? v : null)));
  if (problem) return say(problem, true);
  const job = ++S.job, d = dims(), n = d[0] * d[1] * d[2], w = windowOf(d);
  const used = [...S.on];
  S.busy = true;
  S.mask = new Uint8Array(n);
  S.dropped = 0;
  S.usedOn = used;
  S.made = used.map((on) => (on ? null : new Float32Array(n)));
  S.real = false;
  $('#run').disabled = true;
  $('#progress').hidden = false;
  $('#progress i').style.width = '0';
  $('.film').classList.add('busy');
  if (brain) brain.paused = true;              // leave the computer to the models
  findings(); slots(); strip();
  say('Loading the models…');

  if (!worker) worker = new Worker(new URL('./infer.worker.js', import.meta.url), { type: 'module' });
  const rest = () => { $('.film').classList.remove('busy'); if (brain) { brain.paused = false; brain.wake(); } };
  const fail = (m) => {
    S.busy = false; S.mask = null; S.usedOn = null; S.made = [null, null, null, null];
    $('#run').disabled = false; $('#progress').hidden = true;
    worker.terminate(); worker = null;
    rest();
    slots(); findings(); strip(); draw();
    say(`The models could not run. ${m}`, true);
  };
  worker.onerror = (e) => fail(e.message || 'The worker failed to start.');
  worker.onmessage = ({ data: m }) => {
    if (m.id !== job || job !== S.job) return;
    if (m.type === 'error') return fail(m.message);
    if (m.type === 'made' || m.type === 'slices') {
      const marking = m.type === 'slices', done = m.k + m.n, both = !used.every(Boolean);
      for (let b = 0; b < m.n; b++) {
        if (marking) placeSlice(m.mask, b * SIZE * SIZE, S.mask, d, m.k + b);
        else m.made.forEach((s, c) => { if (s) placeSlice(s, b * SIZE * SIZE, S.made[c], d, m.k + b); });
      }
      if (!marking) S.made.forEach((v, c) => { if (v) S.madeTops[c] = topOf(v); });
      S.k = done - 1;
      $('#progress i').style.width = `${((both ? (marking ? w.n : 0) + done : 2 * done) / (2 * w.n)) * 100}%`;
      say(marking ? `Marking the tumor: slice ${done} of ${w.n}` : `Rebuilding the missing scan${used.filter((u) => !u).length > 1 ? 's' : ''}: slice ${done} of ${w.n}`);
      draw();
    }
    if (m.type === 'done') {
      S.busy = false;
      $('#run').disabled = false;
      $('#progress').hidden = true;
      S.k = busiest(w, d);
      S.dropped = dropTinyEnhancing(S.mask, spacing());
      rest();
      slots(); findings(); model3d(); strip(); draw();
      say(`Finished ${w.n} slices in ${m.seconds.toFixed(1)} seconds.`);
    }
  };
  worker.postMessage({ id: job, base: BASE, vols: S.vols.map((v, c) => (used[c] ? { dims: v.dims, data: v.data } : null)) });
}

function busiest(w, d) {
  const area = d[0] * d[1];
  let best = S.k, most = 0;
  for (let k = 0; k < w.n; k++) {
    let n = 0;
    for (let i = (w.z + k) * area, e = i + area; i < e; i++) if (S.mask[i]) n++;
    if (n > most) { most = n; best = k; }
  }
  return best;
}

// ------------------------------------------------------------------ slice view
function draw() {
  const d = dims();
  if (!d) return;
  const [nx, ny] = d, w = windowOf(d), base = (w.z + S.k) * nx * ny;
  $('#depth').value = S.k;
  $('#depth-out').textContent = S.k + 1;
  $('#prev').disabled = S.k === 0;
  $('#next').disabled = S.k === w.n - 1;
  if (brain && box) {
    brain.target = (w.z + S.k + 0.5 - box.lo[2]) / box.dims[2];
    brain.wake();
  }

  const c = S.view, made = S.made[c], canReal = !!(made && S.vols[c]);
  const vb = $('#versions');
  if (vb.hidden === canReal || (canReal && !vb.children.length)) {
    vb.hidden = !canReal;
    if (canReal) choices(vb, [[false, 'Rebuilt'], [true, 'Real']], S.real, (v) => { S.real = v; draw(); });
  }
  if (canReal) [...vb.children].forEach((b, i) => b.setAttribute('aria-pressed', String(S.real === !!i)));
  const src = made && !S.real ? made : S.vols[c]?.data;
  const scale = 255 / (made && !S.real ? S.madeTops : S.tops)[c];
  const tag = $('#film-tag');
  tag.hidden = !(made || !src);
  tag.textContent = made ? (S.real ? `Real ${SCANS[c]}` : `Rebuilt ${SCANS[c]}`) : `${SCANS[c]} is missing. Run to rebuild it.`;

  const img = new ImageData(SIZE, SIZE), px = img.data;
  const op = $('#opacity').value / 100, pred = $('#show-pred').checked && S.mask;
  const truth = $('#show-truth').checked && S.truth;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const X = x + w.x, Y = y + w.y, o = (y * SIZE + x) * 4;
    px[o + 3] = 255;
    if (X < 0 || Y < 0 || X >= nx || Y >= ny) continue;
    const i = base + Y * nx + X;
    let r = src ? Math.min(255, src[i] * scale) : 0, g = r, b = r;
    const col = pred && RGB[S.mask[i]];
    if (col) { r += (col[0] - r) * op; g += (col[1] - g) * op; b += (col[2] - b) * op; }
    if (truth && truth[i] && (!truth[i - 1] || !truth[i + 1] || !truth[i - nx] || !truth[i + nx])) r = g = b = 255;
    px[o] = r; px[o + 1] = g; px[o + 2] = b;
  }
  const cv = $('#slice'), small = draw.buf ??= el('canvas', { width: SIZE, height: SIZE });
  paper(small).putImageData(img, 0, 0);
  const ctx = paper(cv);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(small, 0, 0, cv.width, cv.height);
  cv.setAttribute('aria-label', `${SCANS[c]}, slice ${S.k + 1}${pred ? ', with the predicted tumor coloured' : ''}`);
}

// ------------------------------------------------------------------ 3D view
function model3d() {
  const d = dims();
  if (!brain || !d) return;
  const c = S.vols[0] ? 0 : S.vols.findIndex(Boolean), v = S.vols[c];
  const lo = [...d], hi = [0, 0, 0], cut = S.tops[c] * 0.04;
  for (let k = 0, i = 0; k < d[2]; k++) for (let j = 0; j < d[1]; j++) for (let x = 0; x < d[0]; x++, i++) {
    if (v.data[i] <= cut) continue;
    if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
    if (j < lo[1]) lo[1] = j; if (j > hi[1]) hi[1] = j;
    if (k < lo[2]) lo[2] = k; if (k > hi[2]) hi[2] = k;
  }
  if (hi[0] <= lo[0]) return;
  for (let a = 0; a < 3; a++) { lo[a] = Math.max(0, lo[a] - 2); hi[a] = Math.min(d[a] - 1, hi[a] + 2); }
  const bd = hi.map((h, a) => h - lo[a] + 1), n = bd[0] * bd[1] * bd[2];
  const data = new Float32Array(n), mask = new Uint8Array(n);
  let o = 0;
  for (let k = lo[2]; k <= hi[2]; k++) for (let j = lo[1]; j <= hi[1]; j++) {
    const i = (k * d[1] + j) * d[0] + lo[0];
    data.set(v.data.subarray(i, i + bd[0]), o);
    if (S.mask) mask.set(S.mask.subarray(i, i + bd[0]), o);
    o += bd[0];
  }
  box = { lo, dims: bd };
  brain.setVolume(buildField(toBytes(data), mask, bd), v.spacing);
}

// ------------------------------------------------------------------ findings
function findings() {
  const out = $('#findings');
  $('#through-wrap').hidden = !S.mask || S.busy;
  if (!S.mask || S.busy) {
    out.replaceChildren(el('div.found', {}, el('h3', {}, S.busy ? 'Working through the brain' : 'No result yet'),
      el('p', {}, S.busy ? 'The slice view follows along as each part is finished.'
        : 'Press “Find the tumor” to mark it and measure its size.')));
    return;
  }
  const v = volumes(S.mask, spacing());
  const ml = (x) => `${x < 10 ? x.toFixed(1) : Math.round(x)} ml`;
  const rebuilt = SCANS.filter((_, c) => !S.usedOn[c]);
  const row = (cls, name, val) => el('div', {}, el('dt', {}, cls && el(`i.${cls}`), name), el('dd', {}, val));
  const kids = [
    v.whole > 0
      ? el('div', {}, el('h3', {}, 'Predicted tumor size'), el('p.big', { style: { marginTop: '10px', color: 'var(--ink)' } }, v.whole.toFixed(v.whole < 10 ? 1 : 0), el('small', {}, ' ml')))
      : el('h3', {}, 'No tumor was marked in these slices'),
    v.whole > 0 && el('div.mix', { 'aria-hidden': 'true' }, ['enhancing', 'core', 'edema'].map((k) => el(`i.${k}`, { style: { flexGrow: v[k] } }))),
    el('dl.rows', {}, row('enhancing', 'Enhancing tumor', ml(v.enhancing)), row('core', 'Tumor core', ml(v.core)), row('edema', 'Swelling', ml(v.edema))),
    S.dropped > 0 && el('p', {}, `The model marked ${S.dropped < 0.01 ? 'under 0.01' : S.dropped.toFixed(2)} ml as enhancing. That little is usually a false alarm, so it is counted as core. A very small real one would be missed.`),
    rebuilt.length > 0 && el('p', {}, `${rebuilt.join(', ')} ${rebuilt.length > 1 ? 'were' : 'was'} rebuilt, not measured. Expect a less reliable result.${rebuilt.includes('T1CE') ? ' Without a real T1CE scan, the enhancing size is often wrong.' : ''}`),
    v.whole > 0 && ranges(v, ml, row),
    advice(),
  ];
  if (S.truth) {
    const w = windowOf(dims()), area = dims()[0] * dims()[1];
    const cut = (m) => m.subarray(w.z * area, (w.z + w.n) * area);
    kids.push(el('div', {}, el('h3', {}, 'Match with the expert outline'),
      el('dl.rows', { style: { marginTop: '8px' } }, REGIONS.map((r) => row('', r.name, `${Math.round(dice(cut(S.mask), cut(S.truth), r.test) * 100)}%`)))));
  }
  kids.push(el('div.saves', {},
    el('button.btn.quiet', { type: 'button', onclick: saveMask }, icon('save'), 'Save mask'),
    el('button.btn.quiet', { type: 'button', onclick: savePicture }, icon('save'), 'Save picture')));
  out.replaceChildren(el('div.found', {}, kids));
}

/** The range each true size should fall in, for the scans that were used. */
function ranges(v, ml, row) {
  const limits = known?.ranges?.[SCANS.filter((_, c) => S.usedOn[c]).join('+')];
  if (!limits) return null;
  const head = el('h3', {}, 'How big it may really be');
  if (S.odd) return el('div', {}, head, el('p', {}, 'No range can be given, because these scans are too different from the ones the models were measured on.'));
  const marked = { WT: v.whole, TC: v.core + v.enhancing, ET: v.enhancing };
  const real = S.truth && volumes(S.truth, spacing());
  const expert = real && { WT: real.whole, TC: real.core + real.enhancing, ET: real.enhancing };
  const wide = [];
  const rows = REGIONS.map((r) => {
    const s = sizeRange(marked[r.key], limits[r.key]);
    if (!s) return row('', r.name, 'unknown');
    if (s.wide) wide.push(r.name.toLowerCase());
    return row('', el('span', {}, r.name, expert && el('small', {}, `expert: ${ml(expert[r.key])}`)), `${ml(s.lo).replace(' ml', '')} to ${ml(s.hi)}`);
  });
  return el('div.range-box', {}, head, el('dl.rows', {}, rows),
    el('p', {}, `The true size should fall inside for about 9 in 10 patients like those in the dataset. Tumor core here includes the enhancing part.${wide.length ? ` The range for ${wide.join(' and ')} is too wide to rely on.` : ''}`));
}

/** Which scan to add next, when some were missing. */
function advice() {
  const a = known && nextScan(S.usedOn, known.size_error, SCANS);
  if (!a || S.odd) return null;
  return el('div.next', {}, el('h3', {}, a.useful ? `Most useful scan to add: ${a.scan}` : 'Another scan would change little'),
    el('p', {}, a.useful ? `The size of the ${a.region.toLowerCase()} is now typically off by a factor of ${a.now.toFixed(1)}. With a real ${a.scan} scan that drops to ${a.then.toFixed(1)}.`
      : `Even the best one, ${a.scan}, hardly makes the sizes more reliable.`));
}

function save(blob, name) {
  const a = el('a', { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const saveMask = () => save(new Blob([writeMask(S.mask, dims(), spacing())]), `${S.label}-predicted-mask.nii`);
const savePicture = () => $('#slice').toBlob((b) => save(b, `${S.label}-${SCANS[S.view]}-slice-${S.k + 1}.png`));

export { S as state, TUMOR };
