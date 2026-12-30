// Runs both networks off the main thread, a few slices at a time.
import * as ort from 'onnxruntime-web/wasm';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { SIZE, sliceToInput, windowOf } from './lib/prepare.js';

// The engine starts its threads by loading its own script again. It has to be a separate
// file: bundled into this worker, each thread would load this worker instead and hang.
ort.env.wasm.wasmPaths = { mjs: new URL(mjsUrl, self.location.href).href, wasm: new URL(wasmUrl, self.location.href).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const AREA = SIZE * SIZE;
const BATCH = 4;
const nets = {};
const load = (name, base) => (nets[name] ??= ort.InferenceSession.create(`${base}models/${name}.onnx`)
  .catch((e) => { delete nets[name]; throw e; }));

/** Fills missing scans in x (batch, 4, SIZE, SIZE) with the generator's version. */
async function fill(gen, x, have, n) {
  const ac = new Float32Array(n * 4);
  for (let b = 0; b < n; b++) for (let c = 0; c < 4; c++) ac[b * 4 + c] = have[c] ? 1 : 0;
  const { out } = await gen.run({
    x: new ort.Tensor('float32', x, [n, 4, SIZE, SIZE]), ac: new ort.Tensor('float32', ac, [n, 4]),
  });
  for (let b = 0; b < n; b++) for (let c = 0; c < 4; c++) {
    if (have[c]) continue;
    const at = (b * 4 + c) * AREA;
    x.set(out.data.subarray(at, at + AREA), at);
  }
  out.dispose();
}

self.onmessage = async ({ data: { id, vols, base } }) => {
  try {
    const have = vols.map(Boolean);
    const dims = vols.find(Boolean).dims;
    const total = windowOf(dims).n;
    const missing = have.some((h) => !h);
    const [seg, gen] = await Promise.all([load('segment', base), missing ? load('generate', base) : null]);
    self.postMessage({ id, type: 'ready', total });
    const t0 = performance.now();
    for (let k = 0; k < total; k += BATCH) {
      const n = Math.min(BATCH, total - k);
      const x = new Float32Array(n * 4 * AREA);
      for (let b = 0; b < n; b++) for (let c = 0; c < 4; c++) {
        if (have[c]) sliceToInput(vols[c], k + b, x, (b * 4 + c) * AREA);
      }
      let made = null;
      if (missing) {
        await fill(gen, x, have, n);
        made = have.map((h, c) => {
          if (h) return null;
          const s = new Float32Array(n * AREA);
          for (let b = 0; b < n; b++) s.set(x.subarray((b * 4 + c) * AREA, (b * 4 + c + 1) * AREA), b * AREA);
          return s;
        });
      }
      const { out } = await seg.run({ x: new ort.Tensor('float32', x, [n, 4, SIZE, SIZE]) });
      const p = out.data;
      const mask = new Uint8Array(n * AREA);
      for (let b = 0; b < n; b++) for (let i = 0; i < AREA; i++) {
        let best = 0;
        for (let c = 1; c < 4; c++) if (p[(b * 4 + c) * AREA + i] > p[(b * 4 + best) * AREA + i]) best = c;
        mask[b * AREA + i] = best;
      }
      out.dispose();
      self.postMessage({ id, type: 'slices', k, n, mask, made },
        [mask.buffer, ...(made || []).filter(Boolean).map((m) => m.buffer)]);
    }
    self.postMessage({ id, type: 'done', seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    self.postMessage({ id, type: 'error', message: String(e?.message || e) });
  }
};
