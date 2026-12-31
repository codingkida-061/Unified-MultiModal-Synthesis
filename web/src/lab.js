import { $, el, choices, bytes } from './lib/dom.js';
import { readNifti, writeMask, ScanError } from './lib/nifti.js';
import { SCANS, SIZE, windowOf, placeSlice, checkSet } from './lib/prepare.js';
import { REGIONS, volumes, dice, dropTinyEnhancing } from './lib/measure.js';
import { BrainView, TUMOR, pack } from './scene/brain.js';

const BASE = new URL('./', document.baseURI).href;
const RGB = { 1: [208, 138, 42], 2: [43, 159, 216], 3: [240, 86, 122] };
const FILES = ['t1', 't2', 't1ce', 'flair'];
const wait = () => new Promise((r) => setTimeout(r, 16));

const S = {
  vols: [null, null, null, null], names: ['', '', '', ''], on: [false, false, false, false],
  truth: null, made: [null, null, null, null], mask: null, dropped: 0, usedOn: null, view: 3, real: false,
  k: 48, busy: false, job: 0, tops: [1, 1, 1, 1], label: '',
};
let brain, worker, box, packed, trained = false, demo = [];

const dims = () => S.vols.find(Boolean)?.dims;
const spacing = () => S.vols.find(Boolean)?.spacing;
const say = (t, bad = false) => { const n = $('#status'); n.textContent = t; n.classList.toggle('bad', bad); };

export function startLab(results) {
  demo = results?.demo || [];
  trained = !!results;
  try {
    brain = new BrainView($('#lab-brain'), { distance: 2.0, pitch: 0.55, yaw: 0.7 });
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

function reset() {
  S.job++;
  S.busy = false;
  Object.assign(S, { truth: null, mask: null, dropped: 0, usedOn: null, made: [null, null, null, null], real: false });
  $('#progress').hidden = true;
}

async function loadDemo(i) {
  reset();
  const job = S.job, p = demo[i];
  $('#run').disabled = true;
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
    loaded();
    say(`${p.grade === 'HGG' ? 'High' : 'Low'}-grade tumor. The models never trained on this patient.`);
  } catch (e) {
    if (job === S.job) { say(`Could not load this patient. ${e.message}`, true); $('#film-empty').textContent = 'No scan loaded.'; }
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
    if (odd) problems.push('These scans do not look like BraTS-style 1 mm volumes, so the result will probably be poor.');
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
  slots(); views(); findings(); model3d(); draw();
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
  findings(); slots();
  say('Loading the models…');

  if (!worker) worker = new Worker(new URL('./infer.worker.js', import.meta.url), { type: 'module' });
  const fail = (m) => {
    S.busy = false; S.mask = null; S.usedOn = null; S.made = [null, null, null, null];
    $('#run').disabled = false; $('#progress').hidden = true;
    worker.terminate(); worker = null;
    slots(); findings(); draw();
    say(`The models could not run. ${m}`, true);
  };
  worker.onerror = (e) => fail(e.message || 'The worker failed to start.');
  worker.onmessage = ({ data: m }) => {
    if (m.id !== job || job !== S.job) return;
    if (m.type === 'error') return fail(m.message);
    if (m.type === 'slices') {
      for (let b = 0; b < m.n; b++) {
        placeSlice(m.mask, b * SIZE * SIZE, S.mask, d, m.k + b);
        m.made?.forEach((s, c) => { if (s) placeSlice(s, b * SIZE * SIZE, S.made[c], d, m.k + b); });
      }
      const done = m.k + m.n;
      S.k = done - 1;
      $('#progress i').style.width = `${(done / w.n) * 100}%`;
      say(`${used.every(Boolean) ? 'Marking' : 'Rebuilding and marking'} slice ${done} of ${w.n}`);
      draw();
    }
    if (m.type === 'done') {
      S.busy = false;
      $('#run').disabled = false;
      $('#progress').hidden = true;
      S.k = busiest(w, d);
      S.dropped = dropTinyEnhancing(S.mask, spacing());
      slots(); findings(); model3d(); draw();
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
  const scale = 255 / (made && !S.real ? 1 : S.tops[c]);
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
  const cv = $('#slice'), small = draw.buf ??= new OffscreenCanvas(SIZE, SIZE);
  small.getContext('2d').putImageData(img, 0, 0);
  const ctx = cv.getContext('2d');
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
  packed = pack(data, mask);
  brain.setVolume(packed, bd, v.spacing);
}

// ------------------------------------------------------------------ findings
function findings() {
  const out = $('#findings');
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
    el('dl.rows', {}, row('enhancing', 'Enhancing tumor', ml(v.enhancing)), row('core', 'Tumor core', ml(v.core)), row('edema', 'Swelling', ml(v.edema))),
    S.dropped > 0 && el('p', {}, `The model marked ${S.dropped < 0.01 ? 'under 0.01' : S.dropped.toFixed(2)} ml as enhancing. That little is usually a false alarm, so it is counted as core. A very small real one would be missed.`),
    rebuilt.length > 0 && el('p', {}, `${rebuilt.join(', ')} ${rebuilt.length > 1 ? 'were' : 'was'} rebuilt, not measured. Expect a less reliable result.${rebuilt.includes('T1CE') ? ' Without a real T1CE scan, the core and enhancing sizes are usually wrong.' : ''}`),
  ];
  if (S.truth) {
    const w = windowOf(dims()), area = dims()[0] * dims()[1];
    const cut = (m) => m.subarray(w.z * area, (w.z + w.n) * area);
    kids.push(el('div', {}, el('h3', {}, 'Match with the expert outline'),
      el('dl.rows', { style: { marginTop: '8px' } }, REGIONS.map((r) => row('', r.name, `${Math.round(dice(cut(S.mask), cut(S.truth), r.test) * 100)}%`)))));
  }
  kids.push(el('div.saves', {},
    el('button.btn.quiet', { type: 'button', onclick: saveMask }, 'Save mask'),
    el('button.btn.quiet', { type: 'button', onclick: savePicture }, 'Save picture')));
  out.replaceChildren(el('div.found', {}, kids));
}

function save(blob, name) {
  const a = el('a', { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const saveMask = () => save(new Blob([writeMask(S.mask, dims(), spacing())]), `${S.label}-predicted-mask.nii`);
const savePicture = () => $('#slice').toBlob((b) => save(b, `${S.label}-${SCANS[S.view]}-slice-${S.k + 1}.png`));

export { S as state, TUMOR };
