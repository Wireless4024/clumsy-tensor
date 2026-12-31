'use strict';
// Optional real-browser acceptance; see MANUAL_TESTS.md. No frontend build is needed.
// CLUMSY_IMAGE_MODEL adds image chat using a prepared CPU checkpoint with chat assets
// and at least 1024 context tokens. The selected executable must include image-io.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || 'playwright');
const { SchemaDraft } = require('../src/server/schema-form.js');

const workspace = path.resolve(__dirname, '../..');
const root = fs.mkdtempSync(path.join(workspace, 'target/dashboard-browser-'));
const parent = path.join(root, 'models');
const model = path.join(parent, 'small');
fs.mkdirSync(model, { recursive: true });
for (const [file, bytes] of Object.entries(require('./studio.cjs').checkpoint()))
  fs.writeFileSync(path.join(model, file), bytes);

// Minimal dense declarations; a real loader must still accept their shapes.
function weights(shapes, dtype) {
  let bytes = 0;
  const tensors = {};
  for (const [key, shape] of Object.entries(shapes)) {
    const start = bytes;
    bytes += shape.reduce((a, b) => a * b, dtype === 'BF16' ? 2 : 4);
    tensors[key] = { dtype, shape, data_offsets: [start, bytes] };
  }
  const json = JSON.stringify(tensors);
  const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8));
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(header.length));
  return Buffer.concat([length, header, Buffer.alloc(bytes)]);
}

async function setField(page, id, value) {
  const field = page.locator('#' + id);
  await field.evaluate((el) => {
    for (let a = el.parentElement; a; a = a.parentElement) if (a.tagName === 'DETAILS') a.open = true;
  });
  const inherit = page.locator('#' + id + '-inherit');
  if ((await inherit.count()) && (await inherit.isChecked())) await inherit.uncheck();
  const automatic = page.locator('#' + id + '-automatic');
  if ((await automatic.count()) && (await automatic.innerText()) === 'Set a value') await automatic.click();
  await field.fill(value);
}

async function main() {
  const env = { ...process.env };
  delete env.CLUMSY_TRACE_FILE;
  delete env.CLUMSY_PLACEMENT;
  const server = spawn(
    process.env.CLUMSY_INFERENCE_BIN || path.join(workspace, 'target/debug/clumsy-inference'),
    ['serve', '--listen', '127.0.0.1:0', '--profiles-dir', path.join(root, 'profiles')],
    { cwd: workspace, env, stdio: ['ignore', 'ignore', 'pipe'] },
  );
  let log = '',
    browser,
    page;
  server.stderr.on('data', (data) => {
    log += data;
  });
  try {
    const base = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Server did not bind: ${log}`)), 20000);
      server.once('error', (error) => {
        clearTimeout(timer);
        reject(error);
      });
      server.once('exit', (code) => {
        clearTimeout(timer);
        reject(new Error(`Server exited ${code}: ${log}`));
      });
      server.stderr.on('data', () => {
        const address = /dashboard=(http:\/\/127\.0\.0\.1:\d+)\//.exec(log)?.[1];
        if (address) {
          clearTimeout(timer);
          resolve(address);
        }
      });
    });
    const status = async () => (await fetch(`${base}/api/status`)).json();
    // Check generated wire schemas against the real resolver, without acquiring
    // assets or opening a device. Dynamic model admission is a separate step.
    const schemas = await (await fetch(`${base}/api/configuration/schema`)).json();
    assert.equal(schemas.version, 1);
    const cases = [
      ['text', {}, true],
      ['text', { generation: null }, true],
      [
        'text',
        {
          overrides: {
            max_seq_len: null,
            kv_format: null,
            phase_memory: null,
            placement: null,
            weight_streaming: null,
          },
        },
        true,
      ],
      ['text', { overrides: { subfolder: '', phase_memory: { pinned_bytes: 2097153 } } }, true],
      ['text', { generation: { temperature: 0, top_p: 0.0000001 } }, true],
      ['text', { overrides: { device: 'cuda:0' } }, true],
      ['text', { overrides: { device: ' hip(2) ' } }, true],
      ['text', { overrides: { device: 'hip:-1' } }, false],
      ['text', { overrides: { device: null } }, false],
      ['text', { overrides: { lanes: 0 } }, false],
      ['text', { overrides: { max_seq_len: 1 } }, false],
      ['text', { overrides: { phase_memory: { unknown: 1 } } }, false],
      ['text', { overrides: { weight_streaming: { source: 'disk', budget_mib: 1, slots: 1 } } }, false],
      ['text', { generation: { temperature: 0, top_p: 0 } }, false],
      ['text', { generation: { temperature: 0 } }, false],
      ['text', { unexpected: true }, false],
      ['image', {}, true],
      ['image', { overrides: { text_encoder_weights: null, phase_memory: { pinned_bytes: 2097153 } } }, true],
      ['image', { overrides: { max_steps: 2, max_pixels: 1024 } }, true],
      ['image', { profile: '../outside' }, false],
      ['image', { overrides: { device: null } }, false],
      ['image', { overrides: { phase_memory: null } }, false],
      ['image', { overrides: { max_steps: 1 } }, false],
      ['image', { overrides: { max_pixels: 1023 } }, false],
      ['image', { overrides: { max_tokens: 8193 } }, false],
      ['image', { overrides: { unknown: true } }, false],
    ];
    for (const [kind, fields, accepted] of cases) {
      const body = { ...(kind === 'text' ? { model } : { profile: 'schema-contract' }), ...fields };
      const draft = new SchemaDraft(schemas[kind], body);
      if (accepted) assert.deepEqual(draft.value(), body);
      else assert.throws(() => draft.value(), undefined, JSON.stringify(body));
      const result = await fetch(`${base}/api/${kind === 'text' ? 'models' : 'images'}/resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      assert.equal(
        result.ok,
        accepted,
        `${kind} schema/backend disagreement: ${JSON.stringify(body)}: ${await result.text()}`,
      );
    }
    browser = await chromium.launch({ headless: true });
    page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    const { studio } = require('./studio.cjs');
    const { ready, chat, composer, errors, posts, input, nav, button, dialog } = studio(page, base);
    const response = await page.goto(base);
    assert.match(response.headers()['content-security-policy'], /script-src 'self'/);
    await ready();
    const screenshot = (name) => page.screenshot({ path: path.join(root, `${name}.png`) });
    const wait = (fn) => page.waitForFunction(fn);
    const close = async () => {
      await page.keyboard.press('Escape');
      await dialog.waitFor({ state: 'hidden' });
    };
    await screenshot('first-run');
    await button('Appearance').click();
    await button('Iris', dialog).click();
    const logo = page.waitForEvent('download');
    await button('Logo SVG', dialog).click();
    assert.match((await logo).suggestedFilename(), /^Clumsy-iris-.*logo\.svg$/);
    await button('Save theme', dialog).click();
    await dialog.waitFor({ state: 'hidden' });
    await page.keyboard.press('/');
    await composer.and(page.locator(':focus')).waitFor();
    await composer.fill('draft across workspaces');
    await nav('Images');
    await page.locator('[x-ref="lakeSample"]').evaluate((img) => img.decode());
    await input('imagePrompt').fill('Keep this too');
    await nav('Speech');
    await input('script').fill('A separate draft');
    await nav('Chat');
    assert.equal(await composer.inputValue(), 'draft across workspaces');
    await button('Use a local model Open a model file or folder.').click();
    const local = page.locator('#local-source');
    // Fill the mixed completion window without adding any training models.
    for (let i = 0; i < 12; i++) {
      const added = await page.request.post(base + '/api/library', {
        data: { alias: `hint-${i}`, source: path.join(model, 'tokenizer.json'), kind: 'file', download: false },
      });
      assert(added.ok(), await added.text());
    }
    // Substitute only the directory, not the scope or results. Never read the host root.
    await page.route(
      (url) => url.pathname === '/api/sources/complete' && url.searchParams.get('q') === '/',
      (route) => {
        const url = new URL(route.request().url());
        url.searchParams.set('q', root + '/');
        return route.continue({ url: url.href });
      },
    );
    await local.and(page.locator(':focus')).waitFor();
    await local.press('/');
    const suggestions = page.locator('#local-source-suggestions');
    await suggestions.getByText('models', { exact: true }).click();
    assert.equal(await local.inputValue(), parent + '/');
    await local.fill('@');
    await suggestions.getByText('hint-0', { exact: true }).click();
    assert.equal(await local.inputValue(), '@hint-0');
    await local.fill(parent);
    await button('Review model', dialog).click();
    await dialog.getByText('Advanced configuration', { exact: true }).click();
    await wait(() => !!Alpine.$data(document.body).inspection);
    const context = page.locator('#text-overrides-max_seq_len');
    const capacity = page.locator('#text-overrides-max_seq_len-slider');
    assert.equal(await capacity.count(), 0, 'the parent directory alone has no model limit');
    assert(await context.isVisible());
    for (const id of [
      'offline',
      'generation',
      'overrides-spec_type',
      'overrides-tuning',
      'overrides-phase_memory',
      'overrides-weight_streaming',
    ]) {
      assert(await page.locator(`#text-${id}, #text-${id}-inherit`).count(), id);
    }
    await page.locator('#text-offline-inherit').uncheck();
    await page.locator('#text-offline').check();
    const temperature = page.locator('#text-generation-temperature-slider');
    const topP = page.locator('#text-generation-top_p-slider');
    assert(await temperature.isDisabled());
    await page.locator('#text-generation-inherit').uncheck();
    await page.locator('#text-generation-temperature').fill('3.125');
    await page.locator('#text-generation-top_p').fill('0.0000001');
    await button('Check settings', dialog).click();
    await wait(() => !Alpine.$data(document.body).resolving);
    assert.deepEqual(posts.findLast((p) => p.path === '/api/models/resolve').body.generation, {
      temperature: 3.125, top_p: 1e-7,
    });
    await temperature.press('Home');
    assert.equal(await page.locator('#text-generation-temperature').inputValue(), '0');
    await page.locator('#text-generation-top_p').fill('0.875');
    assert.equal(await topP.inputValue(), '0.875');
    await button('Save defaults', dialog).click();
    await dialog.getByText('Defaults saved', { exact: true }).waitFor();
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).advChecked), false);
    assert.equal((await status()).ready, false);
    // The inherited values belong to the parent profile, not the child alias.
    await page.locator('#text-generation-inherit').check();
    await setField(page, 'text-overrides-subfolder', 'small');
    await button('Check settings', dialog).click();
    await capacity.waitFor();
    const caps = await page.evaluate(() => Alpine.$data(document.body).inspection.capabilities);
    assert.equal(await capacity.getAttribute('min'), '2');
    assert.equal(await capacity.getAttribute('max'), String(caps.model_max_seq_len));
    assert.equal(await context.inputValue(), String(caps.default_max_seq_len));
    assert(await capacity.isDisabled());
    const inheritContext = page.locator('#text-overrides-max_seq_len-inherit');
    await inheritContext.uncheck();
    await capacity.press('Home');
    assert.equal(await context.inputValue(), '2');
    await capacity.press('End');
    assert.equal(await context.inputValue(), String(caps.model_max_seq_len));
    await page.locator('#text-overrides-max_seq_len-automatic').click();
    assert(await capacity.isDisabled());
    await inheritContext.check();
    await dialog.locator('.schema-advanced[open] > summary').click();
    const panels = dialog.locator('.schema-section');
    await dialog.evaluate((el) => { el.scrollTop = 0; });
    await screenshot('review-overview');
    for (const language of ['en', 'th']) {
      await page.evaluate((lang) => Alpine.$data(document.body).changeLanguage(lang), language);
      for (const [width, count] of [[1440, 3], [900, 2], [390, 1]]) {
        await page.setViewportSize({ width, height: 960 });
        const anchor = count === 1 ? panels.nth(1) : dialog.locator('.eng-advanced > summary');
        await anchor.evaluate((el) => el.scrollIntoView({ block: 'start' }));
        const columns = await panels.evaluateAll((els) => els.map((el) => el.offsetLeft));
        assert.equal(new Set(columns).size, count, `${language} review at ${width}px`);
        assert(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth));
        await screenshot(`review-${language}-${width}`);
      }
    }
    await page.evaluate(() => Alpine.$data(document.body).changeLanguage('en'));
    await page.setViewportSize({ width: 1440, height: 960 });
    const search = dialog.getByRole('searchbox');
    await search.fill('Host cache bytes');
    await page.locator('#text-overrides-max_host_bytes-inherit').uncheck();
    assert.equal(await dialog.locator('.schema-section:visible').count(), 1);
    await page.locator('#text-overrides-max_host_bytes-inherit').check();
    await search.fill('');
    // A real, as-yet-unloaded checkpoint supplies the routes, including its
    // indivisible embedding/head. A JSON policy can be edited without losing caps.
    const jsonPanel = dialog.getByText('Placement profile · JSON', { exact: true });
    const copyRules = button('Copy visual rules to JSON', dialog);
    await jsonPanel.click();
    const source = dialog.getByRole('combobox', { name: 'Placement source' });
    await source.selectOption('raw');
    const profile = { format: 'clumsy.placement.v1', host_cache_bytes: 32768, staging_bytes: 1048576,
      weight_blocks: { fixed: 32768 }, default_compute: 'cpu', weight_budgets: { cpu: 65536 },
      rules: [{ select: { kind: 'tied_embedding' }, compute: 'cpu', residency: 'resident' }] };
    const checkProfile = async (value) => {
      await dialog.locator('[x-model=advJson]').fill(JSON.stringify(value));
      await button('Check settings', dialog).click();
      await wait(() => !Alpine.$data(document.body).resolving);
    };
    await checkProfile({ ...profile, rules: [{ select: { group: 'lm_head.weight' }, compute: 'cpu' }] });
    assert.match(await page.evaluate(() => Alpine.$data(document.body).checkFailure), /unmatched placement selector/);
    assert(await button('Load for chat', dialog).isDisabled());
    await checkProfile({ ...profile, weight_budgets: { cpu: 1 } });
    assert.match(await page.evaluate(() => Alpine.$data(document.body).checkFailure), /budget/i);
    await checkProfile(profile);
    const plan = await page.evaluate(() => Alpine.$data(document.body).checkedModel);
    assert(plan.visual && plan.tied_embeddings && plan.memory_admission.accepted);
    assert(plan.eligible_devices.includes('cpu'));
    assert.equal((await status()).ready, false);
    await source.selectOption('visual');
    await dialog.locator('[x-ref=placementDetails] > summary').click();
    await button('Check placement', dialog).click();
    await wait(() => Alpine.$data(document.body).advChecked);
    assert.equal(await button('Split across GPUs', dialog).isDisabled(), plan.eligible_devices.length < 3 || plan.layer_count < 2);
    await jsonPanel.click();
    await button('Load for chat', dialog).click();
    await wait(() => Alpine.$data(document.body).server.ready);
    assert.equal(posts.find((p) => p.path === '/api/library').body.subfolder, 'small');
    const load = posts.find((p) => p.path === '/api/models/load').body;
    assert.deepEqual(load, posts.findLast((p) => p.path === '/api/models/resolve').body);
    assert.equal(load.generation, undefined);
    assert.equal(load.overrides.max_seq_len, undefined);
    const loaded = await status();
    assert.deepEqual(loaded.configuration.effective.placement.groups, plan.placement.groups);
    assert.deepEqual(load.overrides.placement.rules[0], profile.rules[0]);
    for (const key of ['weight_blocks', 'weight_budgets', 'host_cache_bytes', 'default_compute', 'staging_bytes'])
      assert.deepEqual(load.overrides.placement[key], profile[key]);
    assert.equal(loaded.model, '@models');
    assert.equal(loaded.configuration.requested.offline, true);
    assert.equal(loaded.configuration.requested.settings.source.subfolder, 'small');
    assert.deepEqual(loaded.configuration.effective.generation, { temperature: 0, top_p: 0.875 });
    assert.equal(await composer.inputValue(), 'draft across workspaces');
    const reply = await chat();
    const first = (await status()).sessions[0].id;
    const snapshot = async () => (await fetch(`${base}/api/sessions/${first}`)).json();
    assert.equal((await snapshot()).messages.at(-1).content, reply);
    assert.equal((await snapshot()).settings.max_output_tokens, 1024);
    await screenshot('chat');
    // Register a second target so the drafter chooser can select a different model.
    const other = path.join(root, 'target-b');
    fs.cpSync(model, other, { recursive: true });
    const registered = await page.request.post(base + '/api/library', {
      data: { alias: 'target-b', source: other, download: false },
    });
    assert(registered.ok(), await registered.text());
    await page.reload();
    await ready();
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).themeName), 'Iris');
    assert.equal(await page.locator('.thread .assistant .bubble').innerText(), reply);
    await button('Conversation settings').click();
    assert(await button('Compact now', dialog).isDisabled());
    await close();
    await button('Reply settings').click();
    assert.equal(await input('options.tokens').inputValue(), '1024');
    const replyTemperature = dialog.getByRole('slider', { name: 'Temperature' });
    const replyTopP = dialog.getByRole('slider', { name: 'Top p' });
    assert.equal(await replyTopP.inputValue(), '0.875');
    assert.equal(await input('options.topP').inputValue(), '');
    await replyTemperature.press('End');
    await replyTopP.press('Home');
    assert.equal(await input('options.temp').inputValue(), '2');
    assert.equal(await input('options.topP').inputValue(), '0.001');
    await button('Reset', dialog).click();
    assert.equal(await input('options.temp').inputValue(), '');
    assert.equal(await input('options.topP').inputValue(), '');
    assert.equal(await replyTemperature.inputValue(), '0');
    assert.equal(await replyTopP.inputValue(), '0.875');
    await screenshot('reply-settings');
    await input('options.tokens').fill('16');
    await button('Apply', dialog).click();
    // A lost response after server commit must not offer the submitted draft again.
    const target = `${base}/api/sessions/${first}/responses`;
    await page.route(
      target,
      async (route) => {
        const committed = await route.fetch();
        assert.equal(committed.status(), 200);
        await committed.body();
        await route.abort();
      },
      { times: 1 },
    );
    await composer.fill('t4');
    await composer.press('Enter');
    await wait(() => {
      const app = Alpine.$data(document.body);
      return app.active.revision === 2 && !app.historyBusy;
    });
    assert.equal(await composer.inputValue(), '');
    assert.equal(await page.locator('.thread .assistant .bubble').count(), 2);
    // Without a commit, reconcile first, then restore the original draft.
    await page.route(target, (route) => route.abort(), { times: 1 });
    const interrupted = page.waitForEvent('requestfailed', (request) => request.url() === target);
    await composer.fill('t5');
    await composer.press('Enter');
    await interrupted;
    await wait(() => !Alpine.$data(document.body).historyBusy);
    assert.equal(await composer.inputValue(), 't5');
    assert.equal((await snapshot()).revision, 2);
    assert.equal(await page.locator('.thread .assistant .bubble').first().innerText(), reply);
    const lose = (route) => route.abort();
    await page.route(`${base}/api/status`, lose);
    await wait(() => !Alpine.$data(document.body).connected);
    assert.equal(await composer.inputValue(), 't5');
    const refreshed = Promise.all(['discovery', 'library'].map((path) => page.waitForResponse(`${base}/api/${path}`)));
    await page.unroute(`${base}/api/status`, lose);
    for (const response of await refreshed) assert(response.ok());
    await ready();
    await page.keyboard.press('Control+Shift+o');
    await input('newInstructions').fill('t7');
    await button('Start chat', dialog).click();
    await wait(() => Alpine.$data(document.body).active.system === 't7');
    const second = await page.evaluate(() => Alpine.$data(document.body).active.id);
    // Hold the POST at the browser boundary so Stop is deterministic even on fast CPUs.
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    await page.route(
      `${base}/api/sessions/${second}/responses`,
      async (route) => {
        await gate;
        await route.abort().catch(() => {});
      },
      { times: 1 },
    );
    await composer.fill('t8');
    await composer.press('Enter');
    await button('Stop generating').click();
    release();
    await wait(() => !Alpine.$data(document.body).historyBusy);
    assert.equal(await composer.inputValue(), 't8');
    await button('Chat history').click();
    const thread = dialog.locator('.thread-item').filter({ hasText: second });
    await thread.locator('.danger').click();
    await button('Delete conversation', dialog).click();
    await dialog.locator('.thread-item').filter({ hasText: first }).locator('.list-item').click();
    await wait(() => Alpine.$data(document.body).active.revision === 2);
    assert.equal(await composer.inputValue(), 't5');
    assert.equal((await status()).sessions.length, 1);
    // Deleting the active conversation left t8 in a chat without a server ID.
    await button('Chat history').click();
    await dialog.getByRole('button', { name: /t8.*Draft/ }).click();
    assert.equal(await composer.inputValue(), 't8');
    await button('Chat history').click();
    await dialog.locator('.thread-item').filter({ hasText: first }).locator('.list-item').click();
    await wait(() => Alpine.$data(document.body).active.revision === 2);
    assert.equal(await composer.inputValue(), 't5');
    // Regeneration uses the saved user message, not the unsent draft.
    const beforeReplay = await snapshot();
    assert.equal(beforeReplay.regeneration.supported, true);
    await button('Reply settings').click();
    await input('options.tokens').fill('16');
    await button('Apply', dialog).click();
    const replay = page.waitForResponse(r => r.url() === target);
    await button('Regenerate reply').click();
    const result = await replay;
    assert.equal(result.status(), 200, await result.text());
    const submitted = result.request().postDataJSON();
    assert.equal(submitted.regenerate_revision, 2);
    assert(!('input' in submitted));
    await wait(() => Alpine.$data(document.body).active.revision === 3 && !Alpine.$data(document.body).historyBusy);
    const afterReplay = await snapshot();
    assert.deepEqual(afterReplay.messages.slice(0, -1), beforeReplay.messages.slice(0, -1));
    assert.equal(afterReplay.messages.at(-1).content, await page.locator('.thread .assistant .bubble').last().innerText());
    assert.equal(await composer.inputValue(), 't5');
    const stale = await page.request.post(target, { data: submitted });
    assert.equal(stale.status(), 409);
    assert.equal((await stale.json()).error.code, 'session_changed');
    assert.deepEqual((await snapshot()).messages, afterReplay.messages);
    // The saved root and its loaded subfolder are distinct direct selections.
    await page.locator('.model-button').click();
    await button('Use a local model Open a model file or folder.', dialog).click();
    await button(parent + ' · main', dialog).click();
    await wait(() => !Alpine.$data(document.body).resolving);
    await dialog.getByText('Advanced configuration', { exact: true }).click();
    await jsonPanel.click();
    assert(await copyRules.isDisabled());
    await setField(page, 'text-overrides-subfolder', 'small');
    await button('Check settings', dialog).click();
    await wait(() => Alpine.$data(document.body).plCount > 0 && !Alpine.$data(document.body).resolving);
    await source.selectOption('raw');
    await dialog.locator('[x-model=advJson]').fill(JSON.stringify(profile));
    await button('Save defaults', dialog).click();
    await dialog.getByText('Defaults saved', { exact: true }).waitFor();
    await source.selectOption('inherit');
    assert(await copyRules.isDisabled());
    await jsonPanel.click();
    await close();
    await nav('Runtime');
    const cpuCard = page.locator('.rt-device.pl-cpu');
    await cpuCard.getByText('System RAM', { exact: true }).waitFor();
    if (process.platform === 'linux') {
      await wait(() => document.querySelector('.rt-device.pl-cpu .rt-usage strong').textContent.endsWith('%'));
      assert(await cpuCard.locator('.rt-bar').isVisible());
    }
    await cpuCard.getByText('Model memory', { exact: true }).click();
    assert.doesNotMatch(await cpuCard.locator('details').innerText(), /—/);
    await button('Pause', page.locator('.rt-heading')).click();
    const noSensors = route => route.fulfill({ json: { devices: { cpu: { utilization_percent: null, used_bytes: null, total_bytes: null } } } });
    await page.route(`${base}/api/hardware`, noSensors);
    const unavailableSample = page.waitForResponse(`${base}/api/hardware`);
    await button('Resume', page.locator('.rt-heading')).click();
    await unavailableSample;
    await cpuCard.locator('.rt-bar').waitFor({ state: 'hidden' });
    assert.equal(await cpuCard.locator('.rt-usage strong').innerText(), '—');
    assert(await cpuCard.locator('.rt-chart').isHidden());
    await page.unroute(`${base}/api/hardware`, noSensors);
    await button('Edit placement').click();
    await wait(() => Alpine.$data(document.body).placementEnabled);
    await dialog.getByText('Advanced configuration', { exact: true }).click();
    await button('Check settings', dialog).click();
    await wait(() => Alpine.$data(document.body).advChecked);
    const placement = posts.findLast((p) => p.path === '/api/models/resolve').body.overrides.placement;
    assert.deepEqual(placement.rules, load.overrides.placement.rules);
    await jsonPanel.click();
    assert(await copyRules.isEnabled());
    await input('placementEnabled').uncheck();
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).advChecked), false);
    await source.selectOption('visual');
    await setField(page, 'text-overrides-revision', 'other');
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).plCount), 0);
    await setField(page, 'text-overrides-revision', 'main');
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).plCount), 0);
    await setField(page, 'text-overrides-subfolder', 'sibling');
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).plCount), 0);
    await jsonPanel.click();
    await close();
    const sidebar = page.locator('nav');
    assert(await button('Fine-tune Coming soon', sidebar).isDisabled());
    await button('Speech', sidebar).press('Tab');
    assert(await button('Model library', sidebar).evaluate((el) => el === document.activeElement));
    await page.keyboard.press('Enter');
    const savedModel = page.locator('.library-row').filter({ hasText: 'target-b' });
    assert(await button('Fine-tune', savedModel).isDisabled());
    await button('Model details and settings', savedModel).click();
    assert(await button('Fine-tune Coming soon', dialog).isDisabled());
    assert(await button('Load settings', dialog).isEnabled());
    await close();
    await button('Fine-tuned').click();
    assert(await button('Fine-tune a model Coming soon').isDisabled());
    await screenshot('fine-tuned');
    await button('Drafters').click();
    const drafterForm = page.locator('.draft-entry');
    const width = JSON.parse(fs.readFileSync(path.join(model, 'config.json'))).hidden_size;
    const mtp = path.join(root, 'draft-mtp');
    fs.mkdirSync(mtp);
    fs.writeFileSync(path.join(mtp, 'model.safetensors'), weights({ 'fc.weight': [width, width * 2], 'norm.weight': [width] }, 'BF16'));
    const adapter = path.join(root, 'test-adapter');
    fs.mkdirSync(adapter);
    fs.writeFileSync(path.join(adapter, 'adapter_config.json'), JSON.stringify({ peft_type: 'LORA', task_type: 'CAUSAL_LM', r: 2, lora_alpha: 4, bias: 'none', target_modules: ['o_proj'] }));
    const module = 'base_model.model.model.layers.0.self_attn.o_proj';
    fs.writeFileSync(path.join(adapter, 'adapter_model.safetensors'), weights({ [`${module}.lora_A.weight`]: [2, width], [`${module}.lora_B.weight`]: [width, 2] }, 'F32'));
    const added = await page.request.post(base + '/api/library', { data: { alias: 'test-adapter', source: adapter, kind: 'adapter', download: false } });
    assert(added.ok(), await added.text());
    // Edit placement must keep temporary choices even on a fresh page
    // without a browser draft and with different saved defaults.
    const defaults = await page.request.post(base + '/api/models/defaults', {
      data: { model: '@target-b', generation: { temperature: 0, top_p: 1 }, overrides: { cache_mode: 'host', spec_type: 'none' } },
    });
    assert(defaults.ok(), await defaults.text());
    for (const dir of [mtp, path.join(workspace, 'clumsy-transformer/tests/fixtures/generated/qwen3_5_dspark')]) {
      await drafterForm.locator('[x-model="draftSource"]').fill(dir);
      await button('Add', drafterForm).click();
      await page.locator('.library-row').getByText(path.basename(dir), { exact: true }).waitFor();
    }
    await page.reload();
    await ready();
    await nav('Model library');
    await button('Drafters').click();
    const donor = page.locator('.library-row').filter({ hasText: 'draft-mtp' });
    assert(await button('Fine-tune', donor).isDisabled());
    await button('Attach', donor).click();
    await dialog.getByRole('combobox', { name: 'Target model', exact: true }).selectOption('target-b');
    await button('Register and review', dialog).click();
    await wait(() => Alpine.$data(document.body).draftId === '@draft-mtp');
    const drafter = dialog.getByRole('combobox', { name: 'Drafter', exact: true });
    assert.equal(await drafter.inputValue(), '@draft-mtp');
    const proposals = dialog.locator('[x-model\\.number="draftTokens"]');
    assert.equal(await proposals.getAttribute('max'), '16');
    await dialog.getByText('Drafter limit: 1').waitFor();
    await dialog.getByText('Advanced configuration', { exact: true }).click();
    await jsonPanel.click();
    assert(await copyRules.isDisabled());
    await setField(page, 'text-overrides-cache_mode', 'resident');
    await drafter.selectOption('@qwen3_5_dspark');
    await button('Check compatibility', dialog).click();
    await wait(() => Alpine.$data(document.body).checkFailure.includes('does not fit the target'));
    assert(await button('Load for chat', dialog).isDisabled());
    assert.equal((await status()).model, '@models');
    await drafter.selectOption('@draft-mtp');
    await dialog.locator('[x-ref=adapterPanel] > summary').click();
    await dialog.getByRole('combobox', { name: 'Adapter for this model' }).selectOption('test-adapter');
    await button('Check settings', dialog).click();
    await wait(() => Alpine.$data(document.body).advChecked);
    const preview = await page.evaluate(() => Alpine.$data(document.body).checkedModel);
    assert.deepEqual(preview.draft, { kind: 'mtp', capacity: 1 });
    assert.equal(preview.adapter.rank, 2);
    const paired = posts.findLast((p) => p.path === '/api/models/resolve').body;
    assert.equal(paired.model, '@target-b');
    assert.equal(paired.overrides.spec_type, 'draft-mtp');
    assert.equal(paired.overrides.spec_draft_model, '@draft-mtp');
    await drafter.selectOption({ label: 'Built-in MTP' });
    await button('Check settings', dialog).click();
    await wait(() => !!Alpine.$data(document.body).checkFailure);
    const builtIn = posts.findLast((p) => p.path === '/api/models/resolve').body.overrides;
    assert.equal(builtIn.spec_type, 'draft-mtp');
    assert.equal(builtIn.spec_draft_model, null);
    await drafter.selectOption('@draft-mtp');
    await proposals.fill('4');
    await proposals.blur();
    await button('Load for chat', dialog).click();
    await wait(() => Alpine.$data(document.body).server.ready && Alpine.$data(document.body).draftAttached);
    const applied = (await status()).configuration;
    assert.deepEqual(applied.effective.draft, preview.draft);
    assert.deepEqual(applied.effective.adapter, preview.adapter);
    assert.equal(applied.requested.settings.spec_draft_n_max, 4);
    await page.reload();
    await ready();
    await nav('Runtime');
    await button('Edit placement').click();
    await wait(() => !Alpine.$data(document.body).resolving);
    await dialog.locator('[x-ref=specPanel] > summary').click();
    assert.equal(await proposals.inputValue(), '4');
    await proposals.fill('5');
    await proposals.blur();
    await dialog.getByText('Advanced configuration', { exact: true }).click();
    await button('Reload with settings', dialog).click();
    await wait(() => Alpine.$data(document.body).server.ready && Alpine.$data(document.body).server.configuration.requested.settings.spec_draft_n_max === 5);
    const reapplied = (await status()).configuration;
    assert.deepEqual(reapplied.requested.settings, { ...applied.requested.settings, spec_draft_n_max: 5 });
    assert.deepEqual(reapplied.effective.draft, preview.draft);
    assert.deepEqual(reapplied.effective.adapter, preview.adapter);
    await nav('Runtime');
    await page.getByText(/MTP · Proposals per step: 1/).filter({ visible: true }).first().waitFor();
    await page.getByText(/Rank 2 · α 4/).filter({ visible: true }).first().waitFor();
    await nav('Images');
    await page.locator('[x-ref=imageSetup] > summary').click();
    await wait(() => !Alpine.$data(document.body).mediaLoading.image);
    for (const field of [
      'cache_dir',
      'model',
      'text_encoder_adapter',
      'decoder_weights',
      'vision_encoder_weights',
      'max_pixels',
      'max_steps',
      'max_tokens',
    ]) {
      assert.equal(await page.locator(`#image-overrides-${field}`).count(), 1, field);
    }
    await page.locator('#image-overrides-model-inherit').uncheck();
    await page.locator('#image-overrides-model').fill('studio-image');
    await page.locator('[x-ref=imageSetup]').getByText('Save profile', { exact: true }).click();
    await wait(() => Alpine.$data(document.body).mediaNote.image === 'Defaults saved');
    const saved = posts.findLast((p) => p.path === '/api/images/defaults').body;
    assert(saved.preset);
    assert.equal(saved.overrides.model, 'studio-image');
    if (process.env.CLUMSY_IMAGE_GENERATION === '1') {
      await button('Local components').click();
      await wait(
        () => Alpine.$data(document.body).imgForm.mode === 'local' && !Alpine.$data(document.body).mediaLoading.image,
      );
      const fixture = (name) => path.join(workspace, 'clumsy-transformer/tests/fixtures/generated', name);
      for (const [field, name] of Object.entries({
        processor: 'qwen3_vl/processor',
        text_encoder: 'qwen3_vl/text_encoder',
        transformer: 'qwen_image21_dit/transformer',
        decoder: 'qwen_image21_vae/vae',
        scheduler: 'qwen_image21_scheduler/scheduler',
      })) {
        await setField(page, 'image-overrides-' + field, fixture(name));
      }
      for (const [field, value] of Object.entries({
        device: 'cpu',
        max_pixels: '4096',
        max_steps: '2',
        phase_memory: '{"pinned_bytes":1048577}',
      })) {
        await setField(page, 'image-overrides-' + field, value);
      }
      await button('Activate profile').click();
      await wait(() => !!Alpine.$data(document.body).mediaActive.image);
      assert.equal((await status()).image_generation.configuration.phase_memory.pinned_bytes, 1048577);
      await input('imagePrompt').fill('lake');
      await input('imageSeed').fill('721');
      const response = page.waitForResponse((r) => r.url().endsWith('/v1/images/generations'), { timeout: 120000 });
      await input('imagePrompt').locator('xpath=ancestor::form').locator('button[type=submit]').click();
      const result = await response;
      assert.equal(result.status(), 200);
      assert.equal(result.request().postDataJSON().size, '64x64');
      const png = Buffer.from((await result.json()).data[0].b64_json, 'base64');
      const downloaded = page.waitForEvent('download');
      await page.getByRole('link', { name: 'Save PNG', exact: true }).click();
      assert.deepEqual(fs.readFileSync(await (await downloaded).path()), png);
      assert.equal(png.readUInt32BE(16), 64);
    }
    await nav('Speech');
    await page.locator('[x-ref=speechSetup] > summary').click();
    const role = async (title, source) => {
      const details = page.locator('[x-ref=speechSetup] details').filter({ hasText: title }).first();
      await details.locator('summary').first().click();
      await button(source, details).click();
    };
    const designer = 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign';
    await role('Design a voice', designer);
    await role('Saved or cloned voices', 'Qwen/Qwen3-TTS-12Hz-0.6B-Base');
    assert.equal(await page.locator('#speech-overrides-designer_source').inputValue(), designer);
    await page.locator('#speech-overrides-adapter-automatic').click();
    await page.locator('#speech-overrides-adapter').fill('/models/custom');
    assert(await button('Activate profile').isDisabled());
    await page.getByText('Remove VoiceDesign when applying a Base adapter.', { exact: true }).waitFor();
    await nav('Chat');
    if (process.env.CLUMSY_IMAGE_MODEL) {
      await nav('Model library');
      await button('Add model').click();
      await button('Use a local model Open a model file or folder.', dialog).click();
      await page.locator('#local-source').fill(path.resolve(process.env.CLUMSY_IMAGE_MODEL));
      await button('Review model', dialog).click();
      await dialog.getByText('Load settings', { exact: true }).click();
      await wait(() => !!Alpine.$data(document.body).inspection);
      await input('vision').check();
      await dialog.getByText('Advanced configuration', { exact: true }).click();
      for (const [field, value] of Object.entries({
        device: 'cpu',
        max_seq_len: '1024',
        lanes: '1',
        prefill_chunk_size: '16',
      })) {
        await setField(page, 'text-overrides-' + field, value);
      }
      await button('Load for chat', dialog).click();
      await page.waitForFunction(() => Alpine.$data(document.body).capabilities?.image_input?.supported, undefined, {
        timeout: 60000,
      });
      assert.equal((await status()).configuration.effective.settings.kv_format, 'bf16');
      await page.keyboard.press('Control+Shift+o');
      await button('Start chat', dialog).click();
      await wait(() => !Alpine.$data(document.body).selecting);
      const png =
        'iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAABx0lEQVR4nAG8AUP+AAAfPg0sSxo5WCdGZTRTckFgf05tjFt6mWiHpnWUs4KhwI+uzQARME8ePVwrSmk4V3ZFZINScZBffp1si6p5mLeGpcSTstGgv94AIkFgL05tPFt6SWiHVnWUY4KhcI+ufZy7iqnIl7bVpMPisdDvADNScUBffk1si1p5mGeGpXSTsoGgv46tzJu62ajH5rXU88LhAABEY4JRcI9efZxriql4l7aFpMOSsdCfvt2sy+q52PfG5QTT8hEAVXSTYoGgb46tfJu6iajHlrXUo8LhsM/uvdz7yukI1/YV5AMiAGaFpHOSsYCfvo2sy5q52KfG5bTT8sHg/87tDNv6GegHJvUUMwB3lrWEo8KRsM+evdyryum41/bF5APS8RDf/h3sCyr5GDcGJUQAiKfGlbTTosHgr87tvNv6yegH1vUU4wIh8A8u/Rw7CilIFzZVAJm416bF5LPS8cDf/s3sC9r5GOcGJfQTMgEgPw4tTBs6WShHZgCqyei31vXE4wLR8A/e/RzrCin4FzYFJEMSMVAfPl0sS2o5WHcAu9r5yOcG1fQT4gEg7w4t/Bs6CShHFjVUI0JhME9uPVx7SmmI8+bjwZ6ODCEAAAAASUVORK5CYII=';
      const choose = () =>
        page
          .locator('[x-ref=file]')
          .setInputFiles({ name: 'colors.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64') });
      await choose();
      await button('Remove attachment').click();
      await choose();
      await wait(() => document.querySelector('.attachment img')?.naturalWidth === 12);
      await button('Reply settings').click();
      await input('options.tokens').fill('16');
      await button('Apply', dialog).click();
      const stream = page.waitForResponse((r) => r.url().endsWith('/responses'));
      await button('Send message').click();
      const result = await stream;
      assert.deepEqual(result.request().postDataJSON().input, [
        { type: 'input_image', image_url: 'data:image/png;base64,' + png },
      ]);
      assert.match(await result.text(), /response\.(?:completed|incomplete)/);
      await wait(() => Alpine.$data(document.body).active.image_input);
      await page.reload();
      await ready();
      await page.locator('img.sent-image').waitFor();
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await wait(() => Alpine.$data(document.body).mobile);
    await button('Toggle sidebar').click();
    await page.locator('.bottom-nav').getByText('Settings', { exact: true }).click();
    await dialog.locator('select:visible').selectOption('th');
    await close();
    await wait(() => document.documentElement.lang === 'th');
    const unavailable = button('ปรับแต่งโมเดล เร็ว ๆ นี้', sidebar);
    assert(await unavailable.isDisabled());
    await unavailable.click({ force: true });
    assert(await unavailable.isVisible(), 'tapping the disabled workspace must not close the drawer');
    await screenshot('thai-sidebar');
    await page.keyboard.press('Escape');
    await button('สร้างคำตอบใหม่').waitFor();
    if (process.env.CLUMSY_IMAGE_MODEL) {
      assert(await button('สร้างคำตอบใหม่').isDisabled());
      await page.getByText('สร้างคำตอบใหม่ไม่ได้ในบทสนทนาที่มีรูปภาพ', { exact: true }).filter({visible:true}).waitFor();
    }
    await screenshot('thai-mobile');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.reload();
    await ready();
    assert.equal(await page.locator('html').getAttribute('lang'), 'th');
    assert.deepEqual(errors, []);
    console.log(`Studio local chat, settings, recovery, workspaces and Thai mobile passed: ${root}`);
  } catch (error) {
    if (page) {
      await page.screenshot({ path: path.join(root, 'failure.png') });
      console.error((await page.locator('body').innerText()).slice(-650));
      console.error(
        await page.evaluate(() => {
          const a = window.Alpine?.$data(document.body);
          return a && [a.error, a.serverError, a.notice, a.mediaNote, a.job?.error];
        }),
      );
    }
    throw error;
  } finally {
    fs.writeFileSync(path.join(root, 'server.log'), log);
    if (browser) await browser.close();
    server.kill('SIGTERM');
    if (server.exitCode === null && server.signalCode === null)
      await new Promise((resolve) => server.once('exit', resolve));
  }
}
main().catch((error) => {
  console.error(error);
  console.error(`Evidence: ${root}`);
  process.exitCode = 1;
});
