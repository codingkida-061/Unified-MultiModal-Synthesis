import test from 'node:test';
import assert from 'node:assert/strict';
import { gzipSync } from 'fflate';
import { readNifti, reorient, writeMask, ScanError } from '../src/lib/nifti.js';
import { sliceToInput, placeSlice, windowOf, checkSet, SIZE } from '../src/lib/prepare.js';
import { volumes, dice, busiestSlice, dropTinyEnhancing, REGIONS } from '../src/lib/measure.js';

const dims = [6, 5, 4];
const labels = Uint8Array.from({ length: 120 }, (_, i) => i % 4);

test('a written mask reads back the same, with enhancing stored as BraTS label 4', () => {
  const v = readNifti(writeMask(labels, dims, [1, 1, 2]));
  assert.deepEqual(v.dims, dims);
  assert.deepEqual(v.spacing, [1, 1, 2]);
  assert.deepEqual([...v.data], [...labels].map((x) => (x === 3 ? 4 : x)));
});

test('gzip files are detected by content', () => {
  const gz = gzipSync(new Uint8Array(writeMask(labels, dims, [1, 1, 1])));
  assert.equal(readNifti(gz.buffer.slice(gz.byteOffset, gz.byteOffset + gz.length)).data.length, 120);
});

test('wrong and truncated files give a readable error', () => {
  assert.throws(() => readNifti(new ArrayBuffer(10)), ScanError);
  assert.throws(() => readNifti(new ArrayBuffer(4000)), ScanError);
  assert.throws(() => readNifti(writeMask(labels, dims, [1, 1, 1]).slice(0, 400)), /cut short/);
});

test('a scan stored in another orientation comes back in BraTS orientation', () => {
  const data = Float32Array.from({ length: 120 }, (_, i) => i);
  const same = reorient({ dims, spacing: [1, 2, 3], data }, [[-1, 0, 0], [0, -2, 0], [0, 0, 3]]);
  assert.equal(same.data, data);
  const flipped = reorient({ dims, spacing: [1, 2, 3], data }, [[1, 0, 0], [0, 2, 0], [0, 0, 3]]);
  assert.equal(flipped.data[0], 5 + 4 * 6);
  // stored as (z, x, y): i->+z, j->-x, k->-y
  const turned = reorient({ dims, spacing: [3, 1, 2], data }, [[0, -1, 0], [0, 0, -2], [3, 0, 0]]);
  assert.deepEqual(turned.dims, [5, 4, 6]);
  assert.deepEqual(turned.spacing, [1, 2, 3]);
  assert.equal(turned.data[1], 6);
  assert.equal(turned.data[5], 30);
  assert.equal(turned.data[20], 1);
});

test('model input is cropped, transposed and scaled, and results go back in place', () => {
  const d = [240, 240, 155];
  const data = new Float32Array(240 * 240 * 155);
  const w = windowOf(d);
  assert.deepEqual(w, { x: 24, y: 24, z: 29, n: 96 });
  const k = 10, x = 24 + 7, y = 24 + 30;
  const at = (w.z + k) * 57600 + y * 240 + x;
  data[at] = 500;
  data[at + 1] = 250;
  const inp = new Float32Array(SIZE * SIZE);
  sliceToInput({ dims: d, data }, k, inp, 0);
  assert.ok(Math.abs(inp[7 * SIZE + 30] - 1) < 1e-6);
  assert.ok(Math.abs(inp[8 * SIZE + 30] - 0.5) < 1e-6);
  const back = new Float32Array(data.length);
  placeSlice(inp, 0, back, d, k);
  assert.ok(Math.abs(back[at] - 1) < 1e-6);
  assert.equal(back.reduce((s, v) => s + (v > 0), 0), 2);
});

test('an empty slice stays zero instead of dividing by zero', () => {
  const inp = new Float32Array(SIZE * SIZE).fill(9);
  sliceToInput({ dims: [240, 240, 155], data: new Float32Array(240 * 240 * 155) }, 0, inp, 0);
  assert.ok(inp.every((v) => v === 0));
});

test('scan sets are checked before running', () => {
  assert.match(checkSet([null, null]), /at least one/);
  assert.match(checkSet([{ dims: [1, 2, 3] }, { dims: [1, 2, 4] }]), /different sizes/);
  assert.equal(checkSet([null, { dims: [1, 2, 3] }]), null);
});

test('a tiny enhancing volume becomes core, a real one is kept', () => {
  const m = new Uint8Array(2000);
  m.fill(2, 0, 100); m.fill(3, 100, 599);                       // 499 voxels
  const big = m.slice();
  big[599] = 3;                                                 // 500 voxels
  assert.equal(dropTinyEnhancing(m, [1, 1, 1]), 0.499);
  assert.deepEqual([m[99], m[100], m[598], m[599]], [2, 1, 1, 0]);
  assert.equal(dropTinyEnhancing(m, [1, 1, 1]), 0);             // nothing left to change
  assert.equal(dropTinyEnhancing(big, [1, 1, 1]), 0);
  assert.equal(big[100], 3);
  assert.equal(dropTinyEnhancing(big.slice(), [0.5, 1, 1]), 0.25);   // measured in ml, not voxels
});

test('volumes, overlap and busiest slice', () => {
  const m = new Uint8Array(3000);
  m.fill(2, 0, 1000); m.fill(3, 1000, 1500);
  const v = volumes(m, [1, 1, 2]);
  assert.equal(v.edema, 2); assert.equal(v.enhancing, 1); assert.equal(v.whole, 3);
  const [WT, TC, ET] = REGIONS;
  assert.equal(dice(m, m, WT.test), 1);
  assert.equal(dice(m, new Uint8Array(3000), ET.test), 0);
  assert.equal(dice(m.map((x) => (x === 3 ? 1 : x)), m, TC.test), 1);
  assert.equal(busiestSlice(new Uint8Array([0, 0, 1, 0, 1, 1]), [2, 1, 3]), 2);
});
