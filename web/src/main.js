import { $, bytes } from './lib/dom.js';
import { startResults } from './results.js';
import { startExplain } from './explain.js';
import { startLab } from './lab.js';
import { BrainView } from './scene/brain.js';
import { gunzipSync } from 'fflate';

const nav = $('#nav');
const solid = () => nav.classList.toggle('solid', scrollY > 40);
addEventListener('scroll', solid, { passive: true });
solid();

async function hero() {
  const note = $('#hero-note');
  try {
    const view = new BrainView($('#hero-brain'), { yaw: 0.75, pitch: 0.62, distance: 1.82, sweep: true });
    let raw = new Uint8Array(await bytes(new URL('demo/hero.bin.gz', document.baseURI)));
    if (raw[0] === 0x1f && raw[1] === 0x8b) raw = gunzipSync(raw);
    const dims = [192, 216, 152];
    const out = new Uint8Array((raw.length / 2) * 4);
    for (let i = 0, o = 0; i < raw.length; i += 2, o += 4) {
      out[o] = raw[i];
      if (raw[i + 1]) out[o + Math.round(raw[i + 1] / 85)] = 255;
    }
    view.setVolume(out, dims);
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
