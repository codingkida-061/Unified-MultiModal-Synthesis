// Runs both networks off the main thread, a few slices at a time.
import * as ort from 'onnxruntime-web/wasm';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import { SIZE, scanToInput, windowOf, withNeighbours } from './lib/prepare.js';

// The engine starts its threads by loading its own script again. It has to be a separate
// file: bundled into this worker, each thread would load this worker instead and hang.
ort.env.wasm.wasmPaths = { mjs: new URL(mjsUrl, self.location.href).href, wasm: new URL(wasmUrl, self.location.href).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const AREA = SIZE * SIZE;
const BATCH = 4;
const nets = {};
const load = (name, base) => (nets[name] ??= ort.InferenceSession.create(`${base}models/${name}.onnx`)
  .catch((e) => { delete nets[name]; throw e; }));

self.onmessage = async ({ data: { id, vols, base } }) => {
  try {
    const have = vols.map(Boolean), missing = have.includes(false);
    const total = windowOf(vols.find(Boolean).dims).n;
    const [seg, gen] = await Promise.all([load('segment', base), missing ? load('generate', base) : null]);
    self.postMessage({ id, type: 'ready', total });
    const t0 = performance.now();
    const planes = vols.map((v, c) => v && scanToInput(v, c));
    const run = async (net, from, k, n) => {
      const ac = Float32Array.from({ length: n * 4 }, (_, i) => +have[i % 4]);
      const { out } = await net.run({
        x: new ort.Tensor('float32', withNeighbours(from, k, n, total), [n, 12, SIZE, SIZE]), ac: new ort.Tensor('float32', ac, [n, 4]),
      });
      return out;
    };

    // First rebuild the missing scans in every slice: the tumor model also looks at the
    // slices next to the one it marks.
    if (missing) {
      const whole = planes.map((p) => p ?? new Float32Array(total * AREA));
      for (let k = 0; k < total; k += BATCH) {
        const n = Math.min(BATCH, total - k), out = await run(gen, planes, k, n);
        const made = have.map((h, c) => {
          if (h) return null;
          const s = new Float32Array(n * AREA);
          for (let b = 0; b < n; b++) s.set(out.data.subarray((b * 4 + c) * AREA, (b * 4 + c + 1) * AREA), b * AREA);
          whole[c].set(s, k * AREA);
          return s;
        });
        out.dispose();
        self.postMessage({ id, type: 'made', k, n, made }, made.filter(Boolean).map((m) => m.buffer));
      }
      whole.forEach((p, c) => { planes[c] = p; });
    }

    for (let k = 0; k < total; k += BATCH) {
      const n = Math.min(BATCH, total - k), out = await run(seg, planes, k, n), p = out.data;
      const mask = new Uint8Array(n * AREA);
      for (let b = 0; b < n; b++) for (let i = 0; i < AREA; i++) {
        let best = 0;
        for (let c = 1; c < 4; c++) if (p[(b * 4 + c) * AREA + i] > p[(b * 4 + best) * AREA + i]) best = c;
        mask[b * AREA + i] = best;
      }
      out.dispose();
      self.postMessage({ id, type: 'slices', k, n, mask }, [mask.buffer]);
    }
    self.postMessage({ id, type: 'done', seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    self.postMessage({ id, type: 'error', message: String(e?.message || e) });
  }
};
