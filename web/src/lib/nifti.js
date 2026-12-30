// NIfTI-1 reader. Returns every scan in the orientation the models were trained on
// (BraTS: i runs to the patient's left, j to the back, k to the top).
import { gunzipSync } from 'fflate';

const TYPES = {
  2: [Uint8Array, 1, 'getUint8'], 4: [Int16Array, 2, 'getInt16'], 8: [Int32Array, 4, 'getInt32'],
  16: [Float32Array, 4, 'getFloat32'], 64: [Float64Array, 8, 'getFloat64'],
  256: [Int8Array, 1, 'getInt8'], 512: [Uint16Array, 2, 'getUint16'], 768: [Uint32Array, 4, 'getUint32'],
};

export class ScanError extends Error {}

export function readNifti(buffer) {
  let bytes = new Uint8Array(buffer);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    try { bytes = gunzipSync(bytes); } catch { throw new ScanError('The .gz file is damaged or incomplete.'); }
  }
  if (bytes.length < 352) throw new ScanError('This file is too small to be a NIfTI scan.');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const le = dv.getInt32(0, true) === 348;
  if (!le && dv.getInt32(0, false) !== 348) throw new ScanError('This is not a NIfTI-1 file (.nii or .nii.gz).');

  const nd = dv.getInt16(40, le);
  const dims = [1, 2, 3].map((n) => (n <= nd ? dv.getInt16(40 + 2 * n, le) : 1));
  if (nd < 3 || dims.some((d) => d < 2)) throw new ScanError('This file is a single image, not a 3D scan.');
  if (nd > 3 && dv.getInt16(48, le) > 1) throw new ScanError('This file holds several volumes. Export one 3D scan per file.');
  const type = TYPES[dv.getInt16(70, le)];
  if (!type) throw new ScanError('This NIfTI number format is not supported.');

  const [Arr, size, getter] = type;
  const n = dims[0] * dims[1] * dims[2];
  const offset = Math.max(352, Math.round(dv.getFloat32(108, le)));
  if (bytes.length < offset + n * size) throw new ScanError('The scan is cut short. Try exporting it again.');
  let raw;
  if (le || size === 1) {
    raw = new Arr(bytes.slice(offset, offset + n * size).buffer);
  } else {
    raw = new Arr(n);
    for (let i = 0; i < n; i++) raw[i] = dv[getter](offset + i * size, false);
  }

  const slope = dv.getFloat32(112, le);
  const inter = dv.getFloat32(116, le);
  const data = Float32Array.from(raw);
  const scaled = Number.isFinite(slope) && slope !== 0 && !(slope === 1 && inter === 0);
  for (let i = 0; i < n; i++) {
    if (scaled) data[i] = data[i] * slope + inter;
    if (!Number.isFinite(data[i])) data[i] = 0;
  }
  const spacing = [1, 2, 3].map((k) => Math.abs(dv.getFloat32(76 + 4 * k, le)) || 1);
  return reorient({ dims, spacing, data }, affineOf(dv, le, spacing));
}

function affineOf(dv, le, sp) {
  const f = (o) => dv.getFloat32(o, le);
  if (dv.getInt16(254, le) > 0) {
    return [0, 1, 2].map((r) => [0, 1, 2].map((c) => f(280 + 16 * r + 4 * c)));
  }
  if (dv.getInt16(252, le) > 0) {
    const b = f(256), c = f(260), d = f(264);
    const a = Math.sqrt(Math.max(0, 1 - b * b - c * c - d * d));
    const q = f(76) < 0 ? -1 : 1;
    const R = [
      [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
      [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
      [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c],
    ];
    return R.map((row) => [row[0] * sp[0], row[1] * sp[1], row[2] * sp[2] * q]);
  }
  return null; // no orientation stored: assume it already matches
}

// World axes in NIfTI are +x right, +y front, +z up. We want i:-x, j:-y, k:+z.
export function reorient(vol, m) {
  if (!m) return vol;
  const want = [-1, -1, 1];
  const used = new Set();
  const src = [], flip = [];
  for (const axis of [2, 1, 0]) {
    let best = -1;
    for (let c = 0; c < 3; c++) {
      if (!used.has(c) && (best < 0 || Math.abs(m[axis][c]) > Math.abs(m[axis][best]))) best = c;
    }
    if (!m[axis][best]) return vol; // unusable matrix
    used.add(best);
    src[axis] = best;
    flip[axis] = Math.sign(m[axis][best]) !== want[axis];
  }
  if (src.every((s, i) => s === i) && !flip.some(Boolean)) return vol;

  const step = [1, vol.dims[0], vol.dims[0] * vol.dims[1]];
  const dims = src.map((s) => vol.dims[s]);
  const out = new Float32Array(vol.data.length);
  const st = src.map((s, i) => (flip[i] ? -step[s] : step[s]));
  const base = src.reduce((sum, s, i) => sum + (flip[i] ? (vol.dims[s] - 1) * step[s] : 0), 0);
  let o = 0;
  for (let k = 0; k < dims[2]; k++) for (let j = 0; j < dims[1]; j++) {
    let p = base + k * st[2] + j * st[1];
    for (let i = 0; i < dims[0]; i++, p += st[0]) out[o++] = vol.data[p];
  }
  return { dims, spacing: src.map((s) => vol.spacing[s]), data: out };
}

// Writes a predicted mask back out in BraTS orientation and label numbers (enhancing = 4).
export function writeMask(mask, dims, spacing) {
  const buf = new ArrayBuffer(352 + mask.length);
  const dv = new DataView(buf);
  dv.setInt32(0, 348, true);
  dv.setInt16(40, 3, true);
  [...dims, 1, 1, 1, 1].forEach((d, i) => dv.setInt16(42 + 2 * i, d, true));
  dv.setInt16(70, 2, true);
  dv.setInt16(72, 8, true);
  dv.setFloat32(76, 1, true);
  spacing.forEach((s, i) => dv.setFloat32(80 + 4 * i, s, true));
  dv.setFloat32(108, 352, true);
  dv.setFloat32(112, 1, true);
  dv.setUint8(123, 2); // millimetres
  dv.setInt16(254, 1, true);
  dv.setFloat32(280, -spacing[0], true);
  dv.setFloat32(300, -spacing[1], true);
  dv.setFloat32(320, spacing[2], true);
  new Uint8Array(buf, 344, 4).set([0x6e, 0x2b, 0x31, 0]);
  const out = new Uint8Array(buf, 352);
  for (let i = 0; i < mask.length; i++) out[i] = mask[i] === 3 ? 4 : mask[i];
  return buf;
}
