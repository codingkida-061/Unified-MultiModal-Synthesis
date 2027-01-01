import { $, bytes } from './lib/dom.js';
import { startResults } from './results.js';
import { startExplain } from './explain.js';
import { startLab } from './lab.js';
import { BrainView } from './scene/brain.js';
import { buildField } from './scene/field.js';
import { gunzipSync } from 'fflate';

const nav = $('#nav');
const solid = () => nav.classList.toggle('solid', scrollY > 40);
addEventListener('scroll', solid, { passive: true });
solid();

// Mark the section being read in the menu.
const links = new Map([...document.querySelectorAll('.nav nav a')].map((a) => [a.hash.slice(1), a]));
const reading = new IntersectionObserver((seen) => {
  for (const e of seen) {
    if (!e.isIntersecting) continue;
    for (const a of links.values()) a.removeAttribute('aria-current');
    links.get(e.target.id)?.setAttribute('aria-current', 'true');
  }
}, { rootMargin: '-45% 0px -50% 0px' });
for (const s of document.querySelectorAll('main > section')) reading.observe(s);

async function hero() {
  const note = $('#hero-note');
  try {
    const view = new BrainView($('#hero-brain'), { yaw: 0.75, pitch: 0.62, distance: 1.82, sweep: true });
    let raw = new Uint8Array(await bytes(new URL('demo/hero.bin.gz', document.baseURI)));
    if (raw[0] === 0x1f && raw[1] === 0x8b) raw = gunzipSync(raw);
    const dims = [192, 216, 152];
    const n = raw.length / 2, scan = new Uint8Array(n), labels = new Uint8Array(n);
    for (let i = 0; i < n; i++) { scan[i] = raw[2 * i]; labels[i] = Math.round(raw[2 * i + 1] / 85); }
    view.setVolume(buildField(scan, labels, dims));
    const cut = $('#hero-cut');
    $('.cut').hidden = false;
    cut.oninput = () => { view.sweep = false; view.target = cut.value / 100; view.wake(); };
    return true;
  } catch (e) {
    console.warn(e);
    note.textContent = 'The 3D brain could not be shown.';
    return false;
  }
}

async function start() {
  const shown = hero();
  let results = null;
  try { results = JSON.parse(new TextDecoder().decode(await bytes(new URL('results.json', document.baseURI)))); } catch { /* not trained yet */ }
  // The export step replaces the brain file with one that holds the model's prediction.
  shown.then((ok) => { if (ok) $('#hero-note').textContent = `A real T1 scan from the BraTS 2019 dataset, with ${results ? 'the model’s prediction' : 'the experts’ tumor outline'} inside. Drag to turn it.`; });
  startResults(results);
  startExplain(results);
  startLab(results);
}
start();
