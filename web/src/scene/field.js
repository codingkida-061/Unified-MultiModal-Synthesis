// Prepares a scan and its labels for the 3D view: the scan as it is, for the cut face, and a
// smoothed copy of scan and labels, for clean surfaces without the scanner's noise.

/** One pass of a 1-4-6-4-1 blur along an axis. Edge voxels repeat. */
function blurAxis(src, dst, [nx, ny, nz], axis) {
  const step = [1, nx, nx * ny][axis], n = [nx, ny, nz][axis];
  const run = (from, count, c) => {
    const a = -Math.min(2, c) * step, b = -Math.min(1, c) * step;
    const d = Math.min(1, n - 1 - c) * step, e = Math.min(2, n - 1 - c) * step;
    for (let i = from, end = from + count; i < end; i++) {
      dst[i] = (src[i + a] + 4 * src[i + b] + 6 * src[i] + 4 * src[i + d] + src[i + e] + 8) >> 4;
    }
  };
  if (axis === 2) for (let k = 0; k < nz; k++) run(k * nx * ny, nx * ny, k);
  else if (axis === 1) for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) run((k * ny + j) * nx, nx, j);
  else {
    for (let r = 0; r < src.length; r += nx) {
      for (const c of [0, 1, nx - 2, nx - 1]) if (c >= 0 && c < nx) run(r + c, 1, c);
      if (nx > 4) run(r + 2, nx - 4, 2);
    }
  }
}

export function blur(src, dims, times = 1) {
  let a = src, b = new Uint8Array(src.length), spare = null;
  for (let t = 0; t < times * 3; t++) {
    blurAxis(a, b, dims, t % 3);
    [a, b] = [b, t ? a : (spare ??= new Uint8Array(src.length))];       // the input is left alone
  }
  return a;
}

/** Scan values -> 0..255, with the brightest half percent clipped. */
export function toBytes(data) {
  const pick = [];
  for (let i = 0; i < data.length; i += 97) if (data[i] > 0) pick.push(data[i]);
  pick.sort((a, b) => a - b);
  const scale = 255 / (pick[Math.floor(pick.length * 0.995)] || 1), out = new Uint8Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = Math.max(0, Math.min(255, data[i] * scale));
  return out;
}

/** Box around all labelled voxels, grown by `pad`: {lo, dims}, or null without a tumor. */
export function labelBox(labels, dims, pad = 4) {
  const [nx, ny, nz] = dims, lo = [nx, ny, nz], hi = [-1, -1, -1];
  for (let k = 0, i = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let x = 0; x < nx; x++, i++) {
    if (!labels[i]) continue;
    if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
    if (j < lo[1]) lo[1] = j; if (j > hi[1]) hi[1] = j;
    if (k < lo[2]) lo[2] = k; if (k > hi[2]) hi[2] = k;
  }
  if (hi[0] < 0) return null;
  const a = lo.map((v) => Math.max(0, v - pad)), b = hi.map((v, d) => Math.min(dims[d] - 1, v + pad));
  return { lo: a, dims: b.map((v, d) => v - a[d] + 1) };
}

/**
 * scan: bytes, labels: 0 none, 1 core, 2 swelling, 3 enhancing.
 * Returns `soft`, RGBA bytes of the smoothed scan, core, swelling and enhancing parts.
 */
export function buildField(scan, labels, dims) {
  const [nx, ny, nz] = dims, soft = new Uint8Array(scan.length * 4);
  const s = blur(scan, dims);
  for (let i = 0, o = 0; i < s.length; i++, o += 4) soft[o] = s[i];
  // An empty outer layer closes the surface where the scan itself is cut off.
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) {
    const row = (k * ny + j) * nx, edge = !k || !j || k === nz - 1 || j === ny - 1;
    if (edge) for (let x = 0; x < nx; x++) soft[(row + x) * 4] = 0;
    else soft[row * 4] = soft[(row + nx - 1) * 4] = 0;
  }
  const box = labels && labelBox(labels, dims);
  if (box) {
    const [bx, by, bz] = box.dims, part = new Uint8Array(bx * by * bz);
    const each = (f) => {
      for (let k = 0, i = 0; k < bz; k++) for (let j = 0; j < by; j++) {
        let at = ((k + box.lo[2]) * ny + j + box.lo[1]) * nx + box.lo[0];
        for (let x = 0; x < bx; x++, i++, at++) f(i, at);
      }
    };
    for (const c of [1, 2, 3]) {
      each((i, at) => { part[i] = labels[at] === c ? 255 : 0; });
      const b = blur(part, box.dims, 2);
      each((i, at) => { soft[at * 4 + c] = b[i]; });
    }
  }
  return { scan, soft, dims, box };
}
