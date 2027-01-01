import test from 'node:test';
import assert from 'node:assert/strict';
import { gzipSync } from 'fflate';
import { readNifti, reorient, writeMask, ScanError } from '../src/lib/nifti.js';
import { scanToInput, withNeighbours, placeSlice, windowOf, checkSet, SIZE } from '../src/lib/prepare.js';
import { volumes, dice, busiestSlice, dropTinyEnhancing, REGIONS, perSlice, sizeRange, nextScan } from '../src/lib/measure.js';
import { blur, buildField } from '../src/scene/field.js';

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
  data.fill(9000, 0, 2000);                                     // outside the window, so it must not count
  const inp = scanToInput({ dims: d, data }, 0);                 // brain median 375, so T1 reaches 1 at 750
  const here = k * SIZE * SIZE;
  assert.equal(inp.length, 96 * SIZE * SIZE);
  assert.equal(inp[here + 7 * SIZE + 30], 170);
  assert.equal(inp[here + 8 * SIZE + 30], 85);
  assert.equal(scanToInput({ dims: d, data }, 3)[here + 7 * SIZE + 30], 85);      // FLAIR reaches 1 at 1500
  const back = new Float32Array(data.length);
  placeSlice(inp, here, back, d, k);
  assert.equal(back[at], 170);
  assert.equal(back.reduce((s, v) => s + (v > 0), 0), 2);
});

test('an empty scan stays zero, and values below zero count as background', () => {
  assert.ok(scanToInput({ dims: [192, 192, 4], data: new Float32Array(192 * 192 * 4) }, 0).every((v) => v === 0));
  assert.ok(scanToInput({ dims: [192, 192, 4], data: new Float32Array(192 * 192 * 4).fill(-3) }, 0).every((v) => v === 0));
});

test('each slice goes in with its neighbours, and the first and last repeat themselves', () => {
  const area = SIZE * SIZE, bytes = new Uint8Array(5 * area), made = new Float32Array(5 * area);
  for (let k = 0; k < 5; k++) { bytes.fill(51 * k, k * area, (k + 1) * area); made.fill(0.1 * k, k * area, (k + 1) * area); }
  const x = withNeighbours([bytes, null, made, null], 3, 2, 5);
  const layer = (b, c, j) => +x[(b * 12 + c * 3 + j) * area + 777].toFixed(4);
  assert.equal(x.length, 2 * 12 * area);
  assert.deepEqual([0, 1, 2].map((j) => layer(0, 0, j)), [0.4, 0.6, 0.8]);       // slices 2, 3, 4
  assert.deepEqual([0, 1, 2].map((j) => layer(1, 0, j)), [0.6, 0.8, 0.8]);       // slices 3, 4, 4
  assert.deepEqual([0, 1, 2].map((j) => layer(0, 2, j)), [0.2, 0.3, 0.4]);
  assert.deepEqual([0, 1, 2].map((j) => layer(0, 1, j)), [0, 0, 0]);
  assert.equal(withNeighbours([bytes, null, null, null], 0, 1, 5)[777], 0);
});

test('size ranges follow training/ranges.py and flag the ones that are too wide', () => {
  const r = sizeRange(85, [-0.0768, 0.89691]);
  assert.ok(Math.abs(r.lo - 78.64) < 0.01 && Math.abs(r.hi - 209.87) < 0.05, JSON.stringify(r));
  assert.equal(r.wide, false);
  assert.equal(sizeRange(68, [-0.83, 1.67]).wide, true);
  assert.equal(sizeRange(0, [-0.5, 0.7]).lo, 0);
  assert.equal(sizeRange(5, [null, 0.7]), null);
});

test('the next scan to add is the one with the smallest expected size error', () => {
  const names = ['T1', 'T2', 'T1CE', 'FLAIR'];
  const errors = { 'T1+FLAIR': [0.2, 0.6, 0.8], 'T1+T2+FLAIR': [0.2, 0.5, 0.7], 'T1+T1CE+FLAIR': [0.2, 0.3, 0.2], 'T1+T2+T1CE+FLAIR': [0.19, 0.3, 0.2] };
  const a = nextScan([true, false, false, true], errors, names);
  assert.equal(a.scan, 'T1CE'); assert.equal(a.region, 'Enhancing tumor'); assert.equal(a.useful, true);
  assert.ok(Math.abs(a.now - Math.exp(0.8)) < 1e-9 && Math.abs(a.then - Math.exp(0.2)) < 1e-9);
  assert.equal(nextScan([true, false, true, true], errors, names).useful, false);
  assert.equal(nextScan([true, true, true, true], errors, names), null);
  assert.equal(nextScan([false, true, false, false], errors, names), null);      // nothing measured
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

test('blur smooths without shifting, brightening or touching its input', () => {
  const dims = [9, 8, 7], v = new Uint8Array(9 * 8 * 7), mid = (3 * 8 + 4) * 9 + 4;
  v[mid] = 255;
  const b = blur(v, dims);
  assert.equal(v[mid], 255);
  assert.equal(b.indexOf(Math.max(...b)), mid);
  for (const step of [1, 9, 72]) assert.equal(b[mid - step], b[mid + step]);
  assert.deepEqual([...blur(new Uint8Array(504).fill(90), dims)], Array(504).fill(90));
});

test('the 3D field keeps labels apart, boxes the tumor and closes the surface at the border', () => {
  const dims = [30, 28, 26], n = 30 * 28 * 26, scan = new Uint8Array(n).fill(200), labels = new Uint8Array(n);
  const at = (x, y, z) => (z * 28 + y) * 30 + x;
  for (let z = 10; z < 16; z++) for (let y = 8; y < 14; y++) for (let x = 12; x < 20; x++) labels[at(x, y, z)] = x < 16 ? 1 : 3;
  const f = buildField(scan, labels, dims);
  assert.deepEqual(f.box, { lo: [8, 4, 6], dims: [16, 14, 14] });
  const px = (x, y, z) => [...f.soft.subarray(at(x, y, z) * 4, at(x, y, z) * 4 + 4)];
  // Two binomial blurs over 4 x 6 x 6 voxels keep 0.82 * 0.96 * 0.96 of 255 = 193 in the middle.
  const near = (v, want) => assert.ok(Math.abs(v - want) <= 3, `${v} is not close to ${want}`);
  near(px(13, 11, 13)[1], 193); near(px(18, 11, 13)[3], 193);
  assert.ok(px(13, 11, 13)[3] < 40 && px(18, 11, 13)[1] < 40);
  assert.deepEqual(px(2, 2, 2).slice(1), [0, 0, 0]);
  for (const p of [[0, 9, 9], [29, 9, 9], [9, 0, 9], [9, 27, 9], [9, 9, 0], [9, 9, 25]]) assert.equal(px(...p)[0], 0);
  assert.equal(px(9, 9, 9)[0], 200);
  assert.equal(buildField(scan, new Uint8Array(n), dims).box, null);
  assert.equal(buildField(scan, null, dims).box, null);
});

test('tumor per slice counts each part in the slices the models read', () => {
  const dims = [4, 4, 6], mask = new Uint8Array(96);
  mask.set([1, 1, 2, 3], 2 * 16); mask.set([2], 5 * 16); mask.set([3], 0);
  assert.deepEqual(perSlice(mask, dims, { z: 1, n: 4 }), [[0, 0, 0], [2, 1, 1], [0, 0, 0], [0, 0, 0]]);
});
