// Drives the site like a visitor.  node tests/site.e2e.mjs <url> <part> [reference.bin]
// Parts: full | missing | upload   (independent, so they can run side by side)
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

if (part === 'full') {
  console.log('  ' + await run());
  await compare();
  assert.match(await page.textContent('#findings'), /Match with the expert outline/);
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
  assert.match(await page.textContent('#findings'), /T1CE was rebuilt, not measured/);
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
