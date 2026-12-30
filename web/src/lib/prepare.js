// Turns scans into model input, exactly as training/prepare_data.py does:
// central 192 x 192 crop, central 96 slices, each slice scaled to 0..1.
export const SIZE = 192;
export const SLICES = 96;
export const SCANS = ['T1', 'T2', 'T1CE', 'FLAIR'];

export function windowOf(dims) {
  return {
    x: Math.floor((dims[0] - SIZE) / 2),
    y: Math.floor((dims[1] - SIZE) / 2),
    z: Math.max(0, Math.floor((dims[2] - SLICES) / 2)),
    n: Math.min(SLICES, dims[2]),
  };
}

// The network sees [x][y] (rows run left-right), so the slice is transposed on the way in.
// Anything outside a smaller scan is filled with zeros.
export function sliceToInput(vol, k, out, at) {
  const [nx, ny] = vol.dims;
  const w = windowOf(vol.dims);
  const base = (w.z + k) * nx * ny;
  let lo = Infinity, hi = -Infinity;
  for (let a = 0; a < SIZE; a++) {
    const x = a + w.x;
    for (let b = 0; b < SIZE; b++) {
      const y = b + w.y;
      const v = x < 0 || y < 0 || x >= nx || y >= ny ? 0 : vol.data[base + y * nx + x];
      out[at + a * SIZE + b] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  const range = hi - lo + 1e-8;
  for (let i = at; i < at + SIZE * SIZE; i++) out[i] = (out[i] - lo) / range;
}

// Puts a [x][y] result back into a full-size volume.
export function placeSlice(src, at, vol, dims, k) {
  const [nx, ny] = dims;
  const w = windowOf(dims);
  const base = (w.z + k) * nx * ny;
  for (let a = 0; a < SIZE; a++) {
    const x = a + w.x;
    if (x < 0 || x >= nx) continue;
    for (let b = 0; b < SIZE; b++) {
      const y = b + w.y;
      if (y >= 0 && y < ny) vol[base + y * nx + x] = src[at + a * SIZE + b];
    }
  }
}

export function checkSet(vols) {
  const have = vols.filter(Boolean);
  if (!have.length) return 'Add at least one scan.';
  const d = have[0].dims;
  if (have.some((v) => v.dims.some((n, i) => n !== d[i]))) {
    return 'These scans have different sizes. They need to be aligned to each other first.';
  }
  return null;
}
