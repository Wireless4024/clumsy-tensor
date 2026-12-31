'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

// The same miniature checkpoint exercises both server-local and Hub acquisition.
function checkpoint() {
  const fixture =
    process.env.CLUMSY_DASHBOARD_MODEL ||
    path.resolve(__dirname, '../../clumsy-transformer/tests/fixtures/generated/smollm3');
  const vocab = Object.fromEntries([['[UNK]', 0], ...Array.from({ length: 31 }, (_, i) => [`t${i + 1}`, i + 1])]);
  return {
    'config.json': fs.readFileSync(path.join(fixture, 'config.json')),
    'model.safetensors': fs.readFileSync(path.join(fixture, 'model.safetensors')),
    'tokenizer.json': JSON.stringify({
      version: '1.0',
      truncation: null,
      padding: null,
      added_tokens: [
        { id: 2, content: 't2', single_word: false, lstrip: false, rstrip: false, normalized: false, special: true },
      ],
      normalizer: null,
      pre_tokenizer: { type: 'WhitespaceSplit' },
      post_processor: null,
      decoder: null,
      model: { type: 'WordLevel', vocab, unk_token: '[UNK]' },
    }),
    'chat_template.jinja': '{% for message in messages %}{{ message.content }} {% endfor %}',
  };
}

function studio(page, base) {
  const errors = [],
    posts = [];
  page.setDefaultTimeout(15000);
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (/Alpine|Content Security Policy|Refused to|invalid form control.*not focusable/i.test(message.text()))
      errors.push(message.text());
  });
  page.on('request', (request) => {
    if (!request.url().startsWith(base + '/') && !/^(?:data:|blob:)/.test(request.url())) errors.push(request.url());
    if (request.method() === 'POST' && request.headers()['content-type']?.includes('application/json')) {
      posts.push({ path: new URL(request.url()).pathname, body: request.postDataJSON() });
    }
  });
  const button = (name, parent = page) => parent.getByRole('button', { name, exact: true });
  const dialog = page.getByRole('dialog');
  const nav = (name) => button(name, page.locator('nav')).click();
  const input = (key) => page.locator(`[x-model="${key}"]`);
  const composer = page.locator('[x-ref="draft"]');
  const ready = async () => {
    await page.waitForFunction(
      () => window.Alpine && Alpine.$data(document.body).connected && Alpine.$data(document.body).catalog.profiles,
    );
    assert.deepEqual(errors, []);
  };
  async function chat(text = 't3') {
    await button('Reply settings').click();
    await input('options.tokens').fill('16');
    await input('options.temp').fill('0');
    await button('Apply', dialog).click();
    await composer.fill(text);
    const stream = page.waitForResponse((response) => response.url().endsWith('/responses'));
    await composer.press('Enter');
    const response = await stream;
    assert.match(response.headers()['content-type'], /text\/event-stream/);
    assert.match(await response.text(), /response\.output_text\.delta/);
    await page.waitForFunction(() => {
      const app = Alpine.$data(document.body);
      return app.active.revision > 0 && !app.historyBusy;
    });
    const reply = page.locator('.thread .assistant .bubble').last();
    assert.match(await reply.innerText(), /t\d+/);
    assert(await button('Regenerate reply').isDisabled());
    assert.deepEqual(errors, []);
    return reply.innerText();
  }
  return { button, nav, input, ready, chat, errors, posts, dialog, composer };
}
module.exports = { studio, checkpoint };
