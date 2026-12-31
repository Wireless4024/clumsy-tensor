// Run against the served book, not a separate SDK fixture. The changed inputs
// distinguish compiling the editor's contents from rerunning the printed code.
const assert = require('node:assert/strict');
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || 'playwright');

const chapter = new URL('getting-started/first-tensor.html', process.argv[2] || 'http://127.0.0.1:8000/');
const examples = [
  ['clumsy_compute', '[1, 2]', '[1, 1]', '20', '16'],
  ['clumsy_tensor', '5.0', '7.0', '6', '8'],
  ['clumsy_nn', '-1.0', '3.0', '[0.0, 2.0, 5.0]', '[3.0, 2.0, 5.0]'],
];

async function run(block, expected, approve) {
  await block.getByRole('button', { name: 'Run', exact: true }).click();
  if (approve) {
    const consent = block.getByRole('button', { name: 'Download and run' });
    await consent.waitFor();
    approve();
    await consent.click();
  }
  await block.locator('.snippet-status:is(.snippet-ok, .snippet-error)').waitFor({ timeout: 120_000 });
  assert.equal(await block.locator('.snippet-status').innerText(), 'Finished', await block.innerText());
  assert.equal((await block.locator('.snippet-printed').innerText()).trim(), expected);
}

async function check(page) {
  const downloads = [];
  page.on('request', request => {
    if (/\/websandbox\/(sdk|payload)\//.test(request.url())) downloads.push(request.url());
  });

  // Without COOP/COEP the same chapter must be readable, without inert buttons.
  await page.route('**/first-tensor.html', async route => {
    const response = await route.fetch();
    const headers = response.headers();
    delete headers['cross-origin-embedder-policy'];
    delete headers['cross-origin-opener-policy'];
    await route.fulfill({ response, headers });
  }, { times: 1 });
  await page.goto(chapter.href);
  assert.equal(await page.evaluate(() => crossOriginIsolated), false);
  assert.ok(await page.locator('main code.language-rust.runnable').count() >= examples.length);
  assert.equal(await page.locator('.snippet-bar').count(), 0);

  const response = await page.goto(chapter.href);
  assert.equal(await response.headerValue('cross-origin-opener-policy'), 'same-origin');
  assert.equal(await response.headerValue('cross-origin-embedder-policy'), 'require-corp');
  assert.ok(await page.evaluate(() => crossOriginIsolated && typeof SharedArrayBuffer === 'function'));
  assert.ok(await page.locator('main code.language-rust:not(.runnable)').count());
  assert.equal(await page.locator('.snippet code.language-rust:not(.runnable)').count(), 0);

  let approve = () => assert.deepEqual(downloads, [], 'Compiler fetched before consent');
  for (const [name, before, after, original, edited] of examples) {
    const block = page.locator('main .snippet').filter({ has: page.locator('code', {
      hasText: new RegExp(`^use ${name}::`),
    }) });
    await run(block, original, approve);
    approve = null;
    await block.getByRole('button', { name: 'Edit' }).click();
    const editor = block.locator('textarea');
    const source = await editor.inputValue();
    assert.ok(source.includes(before));
    await editor.fill(source.replace(before, after));
    await run(block, edited);
    console.log(`${name}: ${original} → ${edited}`);
  }
  assert.ok(downloads.some(url => url.includes('/payload/')));
}

async function main() {
  const browser = await chromium.launch();
  try {
    console.log(`Chromium ${browser.version()} · ${chapter}`);
    await check(await browser.newPage());
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
