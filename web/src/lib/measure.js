// Numbers shown next to a prediction. Labels: 1 core, 2 swelling (edema), 3 enhancing.
export const REGIONS = [
  { key: 'WT', name: 'Whole tumor', test: (v) => v > 0 },
  { key: 'TC', name: 'Tumor core', test: (v) => v === 1 || v === 3 },
  { key: 'ET', name: 'Enhancing tumor', test: (v) => v === 3 },
];

// A whole brain with less enhancing tumor than this is taken to have none.
// The same rule as drop_tiny_enhancing in training/models.py, where the number is explained.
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
