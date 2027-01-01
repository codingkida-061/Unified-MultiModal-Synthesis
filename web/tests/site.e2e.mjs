// Drives the site like a visitor.  node tests/site.e2e.mjs <url> <part> [reference.bin]
// Parts: full | missing | upload | controls   (independent, so they can run side by side)
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';
import { readNifti } from '../src/lib/nifti.js';

const [url, part, ref] = process.argv.slice(2);
const demo = pathToFileURL(`${process.env.SITE_PUBLIC || fileURLToPath(new URL('../public', import.meta.url))}/demo/patient1/`);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=d3d11', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
await page.goto(url);
await page.locator('#lab').scrollIntoViewIfNeeded();
await page.waitForFunction(() => /never trained/.test(document.querySelector('#status').textContent), null, { timeout: 40000 });

async function run() {
  await page.click('#run');
  await page.waitForFunction(() => /^Finished|could not run/.test(document.querySelector('#status').textContent), null, { timeout: 240000 });
  const text = await page.textContent('#status');
  assert.match(text, /^Finished 96 slices/, text);
  return text;
}
async function savedMask() {
  const [d] = await Promise.all([page.waitForEvent('download'), page.click('text=Save mask')]);
  const b = readFileSync(await d.path());
  return readNifti(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
}
async function compare() {
  const got = await savedMask(), want = readFileSync(ref);
  assert.equal(got.data.length, want.length);
  let same = 0, tumor = 0;
  for (let i = 0; i < want.length; i++) {
    const g = got.data[i] === 4 ? 3 : got.data[i];
    if (g || want[i]) { tumor++; if (g === want[i]) same++; }
  }
  console.log(`  tumor voxels identical to Python: ${same} of ${tumor} (${((100 * same) / tumor).toFixed(3)}%)`);
  assert.ok(tumor > 1000, 'too little tumor marked for a meaningful comparison');
  assert.ok(same / tumor > 0.995, 'browser and Python disagree');
}

/** Mean brightness of an element as it appears on the screen. */
async function brightness(selector) {
  const png = await page.locator(selector).screenshot();
  return page.evaluate(async (b64) => {
    const i = await createImageBitmap(await (await fetch(`data:image/png;base64,${b64}`)).blob());
    const g = new OffscreenCanvas(i.width, i.height).getContext('2d', { willReadFrequently: true });
    g.drawImage(i, 0, 0);
    const d = g.getImageData(0, 0, i.width, i.height).data;
    let s = 0;
    for (let k = 0; k < d.length; k += 4) s += d[k];
    return s / (d.length / 4);
  }, png.toString('base64'));
}
const picture = async (selector) => (await page.locator(selector).screenshot()).toString('base64');

if (part === 'controls') {
  const slice = async () => +(await page.textContent('#depth-out'));
  const at = await slice(), seen = await picture('#slice');
  await page.click('#next'); assert.equal(await slice(), at + 1);
  assert.notEqual(await picture('#slice'), seen, 'the next slice must look different');
  await page.click('#prev'); await page.click('#prev'); assert.equal(await slice(), at - 1);
  await page.fill('#depth', '0'); assert.ok(await page.isDisabled('#prev'));
  await page.fill('#depth', await page.getAttribute('#depth', 'max')); assert.ok(await page.isDisabled('#next'));
  await page.fill('#depth', String(at - 1));
  const views = [];
  for (const v of ['Top', 'Side', 'Front']) {
    await page.click(`#look >> text=${v}`);
    await page.waitForTimeout(1500);
    assert.equal(await page.getAttribute(`#look >> text=${v}`, 'aria-pressed'), 'true');
    views.push(await picture('#lab-brain'));
  }
  assert.equal(new Set(views).size, 3, 'top, side and front must differ');
  assert.equal(await page.getAttribute('#spin', 'aria-pressed'), 'false');
  assert.ok(await page.isHidden('#through-wrap'), 'no tumor yet, so nothing to show through');
  // The browser may restart its graphics process at any time. Every picture has to survive that.
  const before = [await brightness('.film'), await brightness('#lab-brain')];
  await (await browser.newBrowserCDPSession()).send('Browser.crashGpuProcess').catch(() => {});
  await page.waitForTimeout(3500);
  const after = [await brightness('.film'), await brightness('#lab-brain')];
  console.log(`  brightness before ${before.map((v) => v.toFixed(1))} and after a graphics restart ${after.map((v) => v.toFixed(1))}`);
  before.forEach((v, i) => assert.ok(v > 5 && Math.abs(after[i] - v) < 0.1 * v, 'a picture was lost'));
  // Tablet and phone: nothing sticks out, and the 3D view is drawn after a resize and a quick scroll.
  for (const width of [1000, 400]) {
    await page.setViewportSize({ width, height: 850 });
    await page.waitForTimeout(400);
    const out = await page.evaluate(() => {
      const wide = document.documentElement.scrollWidth - innerWidth;
      return [...document.querySelectorAll('#lab .seg')].reduce((m, s) => Math.max(m, s.scrollWidth - s.clientWidth), wide);
    });
    assert.ok(out <= 0, `${out} px stick out at ${width} px`);
    for (const to of ['start', 'end', 'center']) await page.evaluate((block) => document.querySelector('#lab-brain').scrollIntoView({ block, behavior: 'instant' }), to);
    await page.waitForTimeout(700);
    const seen = await brightness('#lab-brain');
    console.log(`  3D view at ${width} px: brightness ${seen.toFixed(1)}`);
    assert.ok(seen > 28, 'the 3D view is empty');
  }
}
if (part === 'full') {
  console.log('  ' + await run());
  await compare();
  assert.match(await page.textContent('#findings'), /Match with the expert outline/);
  assert.match(await page.textContent('.range-box'), /Whole tumorexpert: 83 ml79 to 210 ml/);
  assert.equal(await page.locator('.next').count(), 0, 'no advice when every scan is there');
  assert.ok(await page.locator('#strip rect').count() > 5, 'the slider must show where the tumor is');
  assert.match(await page.getAttribute('#strip', 'aria-label'), /Tumor marked in slices \d+ to \d+/);
  await page.click('#look >> text=Side'); await page.waitForTimeout(1500);
  const solid = await picture('#lab-brain');
  await page.fill('#through', '0'); await page.waitForTimeout(500);
  assert.notEqual(await picture('#lab-brain'), solid, 'the see-through slider must change the 3D view');
}
if (part === 'missing') {
  await page.locator('#slots input').nth(2).setChecked(false);
  assert.match(await page.textContent('#slots'), /Switched off: will be rebuilt/);
  console.log('  ' + await run());
  await compare();
  await page.click('#views >> text=T1CE');
  assert.equal(await page.textContent('#film-tag'), 'Rebuilt T1CE');
  await page.click('#versions >> text=Real');
  assert.equal(await page.textContent('#film-tag'), 'Real T1CE');
  const found = await page.textContent('#findings');
  assert.match(found, /T1CE was rebuilt, not measured/);
  assert.match(found, /Most useful scan to add: T1CE/);
  assert.match(found, /range for tumor core and enhancing tumor is too wide/);
  for (const i of [0, 1]) await page.locator('#slots input').nth(i).setChecked(false);
  await page.locator('#slots input').nth(3).click();
  assert.ok(await page.locator('#slots input').nth(3).isChecked(), 'the last scan must stay on');
}
if (part === 'upload') {
  const file = (n, as) => ({ name: as, mimeType: 'application/gzip', buffer: readFileSync(new URL(n, demo)) });
  await page.setInputFiles('#files', [{ name: 'broken_t1.nii', mimeType: '', buffer: Buffer.alloc(5000, 7) }]);
  await page.waitForFunction(() => /not a NIfTI-1 file/.test(document.querySelector('#status').textContent));
  assert.ok(await page.isDisabled('#run'));
  await page.setInputFiles('#files', [file('flair.nii.gz', 'Case_FLAIR.nii.gz'), file('t1ce.nii.gz', 'case-t1ce.nii.gz')]);
  await page.waitForFunction(() => /2 of 4 scans loaded/.test(document.querySelector('#status').textContent), null, { timeout: 30000 });
  assert.match(await page.textContent('#slots'), /case-t1ce/);
  console.log('  ' + await run());
  assert.match(await page.textContent('#findings'), /T1, T2 were rebuilt/);
  assert.doesNotMatch(await page.textContent('#findings'), /expert outline/);
}
assert.deepEqual(errors, []);
console.log(`PASS ${part}`);
await browser.close();
