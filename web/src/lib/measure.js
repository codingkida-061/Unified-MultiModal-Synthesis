// Numbers shown next to a prediction. Labels: 1 core, 2 swelling (edema), 3 enhancing.
export const REGIONS = [
  { key: 'WT', name: 'Whole tumor', test: (v) => v > 0 },
  { key: 'TC', name: 'Tumor core', test: (v) => v === 1 || v === 3 },
  { key: 'ET', name: 'Enhancing tumor', test: (v) => v === 3 },
];

// A whole brain with less enhancing tumor than this is taken to have none.
// The same rule as drop_tiny_enhancing in training/models.py, where the number is explained.
// Version 2's own validation patients led to the same limit.
export const MIN_ENHANCING_ML = 0.5;

/** Relabels a too-small enhancing volume as core, in place. Returns how many ml it changed. */
export function dropTinyEnhancing(mask, spacing) {
  const { enhancing } = volumes(mask, spacing);
  if (!enhancing || enhancing >= MIN_ENHANCING_ML) return 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] === 3) mask[i] = 1;
  return enhancing;
}

export function volumes(mask, spacing) {
  const c = [0, 0, 0, 0];
  for (let i = 0; i < mask.length; i++) c[mask[i]]++;
  const ml = (spacing[0] * spacing[1] * spacing[2]) / 1000;
  return { core: c[1] * ml, edema: c[2] * ml, enhancing: c[3] * ml, whole: (c[1] + c[2] + c[3]) * ml };
}

export function dice(pred, truth, test) {
  let both = 0, sum = 0;
  for (let i = 0; i < pred.length; i++) {
    const a = test(pred[i]), b = test(truth[i]);
    if (a && b) both++;
    sum += a + b;
  }
  return sum ? (2 * both) / sum : 1;
}

export function busiestSlice(mask, dims) {
  const area = dims[0] * dims[1];
  let best = Math.floor(dims[2] / 2), most = 0;
  for (let k = 0; k < dims[2]; k++) {
    let n = 0;
    for (let i = k * area; i < (k + 1) * area; i++) if (mask[i]) n++;
    if (n > most) { most = n; best = k; }
  }
  return best;
}

/** Tumor voxels in each slice the models read: [[core, swelling, enhancing], ...]. */
export function perSlice(mask, dims, w) {
  const area = dims[0] * dims[1];
  return Array.from({ length: w.n }, (_, k) => {
    const c = [0, 0, 0, 0], from = (w.z + k) * area;
    for (let i = from; i < from + area; i++) c[mask[i]]++;
    return c.slice(1);
  });
}

/** The range that should hold the true size. limits: [lo, hi] of training/ranges.py. */
export function sizeRange(ml, limits) {
  if (limits?.[0] == null || limits[1] == null) return null;
  const [lo, hi] = limits.map((v) => Math.max(0, (ml + 1) * Math.exp(v) - 1));
  return { lo, hi, wide: limits[1] - limits[0] > Math.log(6) };      // the ends are more than 6 times apart
}

/**
 * Which missing scan would make the sizes most reliable. used: which scans are real,
 * errors: results.size_error, the average |log| size error for WT, TC and ET per set of scans.
 */
export function nextScan(used, errors, names) {
  const key = (u) => names.filter((_, c) => u[c]).join('+'), now = errors?.[key(used)];
  if (!now || used.every(Boolean)) return null;
  const sum = (e) => e[0] + e[1] + e[2];
  let best = null;
  used.forEach((on, c) => {
    if (on) return;
    const then = errors[key(used.map((u, i) => u || i === c))];
    if (!best || sum(then) < sum(best.then)) best = { scan: names[c], then };
  });
  const gain = now.map((v, r) => v - best.then[r]), r = gain.indexOf(Math.max(...gain));
  return { scan: best.scan, useful: (sum(now) - sum(best.then)) / 3 > 0.05, region: REGIONS[r].name, now: Math.exp(now[r]), then: Math.exp(best.then[r]) };
}
