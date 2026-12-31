'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { SourceSuggestions, sourceSearchKey, sourceCompletionUrl } = require('../src/server/source-picker.js');

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const deferred = () => {
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  return { promise, resolve };
};

test('source typing debounces to one bounded request', async () => {
  const calls = [],
    search = new SourceSuggestions(
      async (query, signal) => {
        calls.push({ query, signal });
        return { items: Array.from({ length: 25 }, (_, index) => ({ value: `owner/model-${index}` })) };
      },
      () => {},
      { limit: 8 },
    );
  search.schedule('Qw');
  await pause(80);
  search.schedule('Qwen');
  await pause(250);
  assert.equal(calls.length, 0);
  await pause(90);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].query, 'Qwen');
  assert.equal(search.items.length, 8);
  assert.equal(search.searching, false);
  search.cancel();
});

test('obsolete source responses cannot replace the newer query', async () => {
  const a = deferred(),
    b = deferred(),
    signals = [];
  const search = new SourceSuggestions((query, signal) => {
    signals.push(signal);
    return query === 'first' ? a.promise : b.promise;
  });
  const first = search.search('first');
  search.cancel();
  assert.equal(signals[0].aborted, true);
  const second = search.search('second');
  b.resolve({ items: [{ value: 'owner/second' }] });
  await second;
  a.resolve({ items: [{ value: 'owner/first' }] });
  await first;
  assert.deepEqual(search.items, [{ value: 'owner/second' }]);
  search.reset();
  assert.deepEqual(search.items, []);
});

test('short queries and IME composition do not send requests', async () => {
  const calls = [],
    search = new SourceSuggestions(
      async (query) => {
        calls.push(query);
        return [];
      },
      () => {},
      { minLength: 2 },
    );
  search.schedule('Q');
  assert.equal(search.timer, null);
  search.composing = true;
  search.schedule('Qwen');
  assert.equal(search.timer, null);
  search.composing = false;
  search.schedule('Qwen');
  assert.notEqual(search.timer, null);
  search.cancel();
  await pause(330);
  assert.deepEqual(calls, []);
});

test('Hub cooldown does not prevent local and alias suggestions', async () => {
  const calls = [],
    search = new SourceSuggestions(
      async (query) => {
        calls.push(query);
        if (!query.startsWith('@'))
          throw Object.assign(new Error('Wait before searching.'), { status: 429, retry_after_seconds: 60 });
        return [{ value: '@saved' }];
      },
      () => {},
      { cooldownKey: (query) => sourceSearchKey(query) },
    );
  await search.search('Qwen');
  search.schedule('Qwen3');
  assert.equal(search.timer, null);
  assert.match(search.message, /temporarily limited/);
  search.schedule('@saved', true);
  await pause(0);
  assert.deepEqual(search.items, [{ value: '@saved' }]);
  assert.deepEqual(calls, ['Qwen', '@saved']);
});

test('explicit paths browse files without losing aliases or Hub folders', () => {
  assert.equal(sourceCompletionUrl('/models/q', 'local'), '/api/sources/complete?q=%2Fmodels%2Fq&scope=filesystem');
  assert.equal(sourceCompletionUrl('~/models/', 'all'), '/api/sources/complete?q=~%2Fmodels%2F&scope=filesystem');
  assert.equal(sourceCompletionUrl('@saved/q', 'local'), '/api/sources/complete?q=%40saved%2Fq&scope=local');
  assert.equal(sourceCompletionUrl('@repo', 'all'), '/api/sources/complete?q=%40repo&scope=all');
  assert.equal(
    sourceCompletionUrl('owner/model', 'hub', 'revision/a', 'text/'),
    '/api/sources/complete?q=owner%2Fmodel&scope=hub&revision=revision%2Fa&prefix=text%2F',
  );
});
