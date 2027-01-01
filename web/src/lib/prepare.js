// Turns scans into model input, exactly as training/prepare2.py does: central 192 x 192
// crop, central 96 slices, and one brightness scale for the whole scan.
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

// Brightness that maps to 1, in multiples of the brain's median inside the window. Same order as SCANS.
const TOP = [2, 4, 4, 4];

/** The middle brightness of everything above zero. */
function median(data) {
  const v = data.filter((x) => x > 0).sort(), h = v.length >> 1;
  return !v.length ? 1 : v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

/**
 * Scan c as bytes, slice after slice. The network sees [x][y] (rows run left-right), so each
 * slice is transposed on the way in. Anything outside a smaller scan is zero.
 */
export function scanToInput(vol, c) {
  const [nx, ny] = vol.dims, w = windowOf(vol.dims), raw = new Float32Array(w.n * SIZE * SIZE);
  for (let k = 0, o = 0; k < w.n; k++) {
    const base = (w.z + k) * nx * ny;
    for (let a = 0; a < SIZE; a++) for (let b = 0; b < SIZE; b++, o++) {
      const x = a + w.x, y = b + w.y;
      if (x < 0 || y < 0 || x >= nx || y >= ny) continue;
      raw[o] = vol.data[base + y * nx + x];
    }
  }
  const scale = 1 / (median(raw) * TOP[c]);
  return Uint8Array.from(raw, (v) => Math.round(Math.max(0, Math.min(1, v * scale)) * 255));
}

/**
 * Model input for slices k .. k + count - 1: every scan with the slices below and above.
 * planes holds all slices of each scan, as bytes (0..255) or as numbers 0..1; null is left at 0.
 */
export function withNeighbours(planes, k, count, total) {
  const area = SIZE * SIZE, x = new Float32Array(count * 12 * area);
  for (let b = 0; b < count; b++) planes.forEach((p, c) => {
    if (!p) return;
    const scale = p instanceof Uint8Array ? 1 / 255 : 1;
    for (let j = 0; j < 3; j++) {
      const from = Math.max(0, Math.min(total - 1, k + b + j - 1)) * area, at = (b * 12 + c * 3 + j) * area;
      for (let i = 0; i < area; i++) x[at + i] = p[from + i] * scale;
    }
  });
  return x;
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
