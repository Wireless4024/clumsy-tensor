'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { SchemaDraft } = require('../src/server/schema-form.js');

// Exercise the shipped controllers, including their private request owners.
// Browser tests cover the DOM, schema renderer and real server separately.
function studio(fetch, { poll = false } = {}) {
  const context = vm.createContext({
    location: { origin: 'http://localhost' },
    fetch,
    TextEncoder,
    TextDecoder,
    FormData,
    Blob,
    AbortController,
    atob,
    performance,
    setTimeout,
    clearTimeout,
  });
  for (const name of ['../source-picker', 'operations', 'library', 'catalog', 'placement', 'diagnostics', 'conversations', 'media', 'engineering']) {
    const filename = path.join(__dirname, '../src/server/studio', name + '.js');
    vm.runInContext(fs.readFileSync(filename, 'utf8'), context, { filename });
  }
  const app = vm.runInContext(`({readEvents,chatItem})`, context);
  for (const factory of ['Operations', 'LibraryUI', 'Catalog', 'Placement', 'Diagnostics', 'Conversations', 'Media', 'Engineering']) {
    Object.defineProperties(app, Object.getOwnPropertyDescriptors(vm.runInContext(factory + '()', context)));
  }
  return Object.assign(app, {
    connectedState: 'connected',
    library: [],
    candidate: {},
    tr: (s) => s,
    open(key) {
      this.modal = key;
    },
    scroll() {},
    focusChat() {},
    navigate() {},
    ...(poll ? {} : { reconnect() {} }),
    grow() {},
    report(error) {
      throw error;
    },
  });
}

test('device activity, model attribution and missing measurements are independent', async () => {
  let devices = {
    cpu: { utilization_percent: 0, used_bytes: 60, total_bytes: 100 },
    'hip(0)': { utilization_percent: 35, used_bytes: null, total_bytes: null },
  };
  const app = studio(async (path) => {
    assert.equal(path, '/api/hardware');
    return Response.json({ devices });
  });
  app.page = 'Runtime';
  app.discovery = { devices: [{ value: 'cpu' }, { value: 'hip(0)', total_memory_bytes: 500 }] };
  app.server = { device: 'hip(0)', device_memory: { used_bytes: 250, total_bytes: 500 },
    configuration: { effective: { placement: { owner_devices: { 'hip:0': 'hip(0)', 'hip(0)': 'hip(0)' } } } },
    runtime: { cache: { allocated_bytes: 120, kv_bytes_by_device: { cpu: 40, 'hip(0)': 60 } },
      weight_memory: { resident_weight_bytes: { 'hip:0': 101, 'hip(0)': 20 } } } };
  await app.sampleDevice();
  const [cpu, gpu] = app.rtDevices;
  assert.equal(cpu.utilization, '0%');
  assert.equal(cpu.kv, '40 B');
  assert.equal(gpu.utilization, '35%');
  assert.equal(gpu.memoryBar, 'width:50%');
  assert.equal(gpu.weight, '121 B');
  assert.equal(gpu.kv, '60 B');
  assert.match(app.rtTotals, /KV cache: 100 B · Decoder state: 120 B/);
  app.rtToggle();
  devices = {};
  app.server = { device: 'hip(0)', runtime: { cache: { allocated_bytes: 90 } } };
  await app.sampleDevice();
  assert.equal(app.rtDevices[1].kv, '60 B');
  assert.equal(app.rtDevices[1].utilization, '35%');
  await app.rtToggle();
  const missing = app.rtDevices[1];
  assert.equal(missing.utilization, '—');
  assert.equal(missing.trace, '');
  assert.equal(missing.memory, '— / 500 B');
  assert.equal(missing.memoryBar, null);
  assert.equal(missing.kv, '—');
  assert.match(app.rtTotals, /Decoder state: 90 B/);
  app.server = { load: { stage: 'loading_weights', allocated_weight_bytes: { cpu: 27, model: 33 } } };
  assert.equal(app.rtDevices[0].weight, '27 B');
  assert.match(app.rtTotals, /Model weights: 60 B/);
  app.server.load.stage = 'released';
  assert.equal(app.rtDevices[0].weight, '—');
});

test('reconnection cannot put paused or late measurements on a different card at the same ordinal', async () => {
  const late = Promise.withResolvers();
  const sample = (n) => Response.json({ devices: { 'cuda(0)': { utilization_percent: n } } });
  const readings = [sample(20), late.promise, sample(40)];
  const app = studio(() => readings.shift());
  app.page = 'Runtime';
  app.discovery = { devices: [{ value: 'cuda(0)', name: 'Old card' }] };
  app.server = { runtime: { cache: { kv_bytes_by_device: { 'cuda(0)': 60 } } } };
  await app.sampleDevice();
  const pending = app.sampleDevice();
  app.rtToggle();
  app.connectedState = 'lost';
  await app.sampleDevice();
  app.discovery = { devices: [{ value: 'cuda(0)', name: 'New card' }] };
  app.server = {};
  app.connectedState = 'connected';
  await app.sampleDevice();
  assert.equal(app.rtDevices[0].kv, '—');
  assert.equal(app.rtDevices[0].utilization, '—');
  await app.rtToggle();
  late.resolve(sample(90));
  await pending;
  assert.equal(app.rtDevices[0].utilization, '40%');
  assert.deepEqual([...app.history['cuda(0)']], [40]);
});

test('load controls follow status through inventory refusal and sampling yields the transport to inventory', async (t) => {
  const status = { state: 'loading', instance_id: 3, load: { cancel_id: 'attempt3' },
    scheduler: { active: true }, downloads: { jobs: [] }, exports: { jobs: [] } };
  const requests = [];
  let busy = true;
  const app = studio((url) => {
    if (url === '/api/status') return Response.json(status);
    if (url === '/api/models/catalog') return Response.json({});
    requests.push(url);
    if (url === '/api/library') return busy ? new Response(null, { status: 429 }) : Response.json({ items: [], retained: [] });
    return Response.json({ devices: {} });
  }, { poll: true });
  t.after(() => app.disconnect());
  app.page = 'Runtime';
  app.schemas = {};
  app.loaded = { id: 'retired' };
  await app.reconnect();
  assert.equal(app.serverError, 'HTTP 429');
  assert.equal(app.loaded, null);
  assert.equal(app.job.cancelId, 'attempt3');
  Object.assign(status, { state: 'cancelled', load: {} });
  await app.reconnect();
  assert.equal(app.jobTitle, 'Load cancelled');
  busy = false;
  await app.reconnect();
  assert.equal(app.serverError, '');
  assert.deepEqual(requests, Array(3).fill(['/api/library', '/api/hardware']).flat());
});

test('a restarted server reusing an instance number cannot pair the old model with the new cancel button', async () => {
  const requests = [];
  const app = studio((url) => {
    requests.push(url);
    return Response.json({});
  });
  app.library = ['first', 'second'].map((id) => ({ id, name: id, local_path: '/shared' }));
  for (const id of ['first', 'second']) {
    app.server = { state: 'loading', instance_id: 1, model: '@' + id, load: { cancel_id: id + '_1' },
      configuration: { requested: { settings: { source: { id: '/shared' } } } } };
    app.observeText(app.server);
    assert.equal(app.job.model.name, id);
  }
  await app.cancelJob();
  assert.deepEqual(requests, ['/api/models/load/second_1/cancel']);
});

test('visual routes keep the resolved owner ID and its budget across selector spellings', () => {
  const app = studio();
  const eligible_devices = ['cpu', 'cuda(0)'];
  app.discovery = { devices: eligible_devices.map(value => ({ value })) };
  const groups = [{ id: 'model.layers.0', compute: 'cuda:0' }, { id: 'model.layers.1', compute: 'cuda(0)' }];
  const placement = { groups, owner_devices: { cpu: 'cpu', 'cuda:0': 'cuda(0)', 'cuda(0)': 'cuda(0)' } };
  app.setPlan({ visual: true, layer_count: 2, eligible_devices, placement,
    profile: { rules: [], weight_budgets: { 'cuda:0': 4096 } } });
  app.advChoosePlacement('visual');
  assert.equal(app.placementError(), '');
  assert.equal(app.plCanPair, false);
  const edited = app.placementValue();
  assert.equal(edited.rules[0].compute, 'cuda:0');
  assert.equal(edited.weight_budgets[edited.rules[0].compute], 4096);
  app.server = { configuration: { effective: { placement } } };
  assert.equal(app.rtSegments[0].device, 'cuda(0)');
});

test('device support is checked for both GPU ordinal spellings', () => {
  const capabilities = { build: { cuda: true, hip: false } };
  for (const device of ['hip', 'hip(2)', ' hip:2 ']) {
    assert.match(SchemaDraft.deviceError(device, capabilities), /does not include the selected backend/);
  }
  assert.equal(SchemaDraft.deviceError('cuda:1', capabilities), '');
});

test('split UTF-8 frames, truncated streams and tool results use the same conversation representation as history', async () => {
  const { readEvents, chatItem } = studio();
  const frame = new TextEncoder().encode('event: delta\ndata: {"delta":"ก"}\n\n');
  const stream = new ReadableStream({
    start(controller) {
      for (const b of frame) controller.enqueue(Uint8Array.of(b));
      controller.close();
    },
  });
  const deltas = [];
  await readEvents(new Response(stream), (event) => deltas.push(event.delta));
  assert.deepEqual(deltas, ['ก']);
  await assert.rejects(
    readEvents(new Response('data: {}\n'), () => {}),
    /incomplete frame/,
  );
  const reasoning = chatItem({
    type: 'reasoning',
    status: 'incomplete',
    content: [{ type: 'reasoning_text', text: 'first' }],
  });
  assert.equal(reasoning.reasoning, 'first');
  assert.equal(reasoning.incomplete, true);
  const output = chatItem({
    type: 'function_call_output',
    call_id: 'call-1',
    output: [{ type: 'input_text', text: '{"artifact":{"id":"file","title":"Bill"}}' }],
  });
  assert.equal(output.artifacts[0], 'file');
  assert.equal(output.tools[0].result, 'Bill');
  assert.equal(
    chatItem({ type: 'image_generation_call', clumsy: { artifact: { id: 'image' } } }).artifacts[0],
    'image',
  );
});

test('an older response cannot replace a session selected while a refresh was in flight', async () => {
  const late = Promise.withResolvers();
  const session = (id) => Response.json({ id, settings: {}, messages: [], artifacts: [], revision: 1 });
  const app = studio((url) => (url.endsWith('/new') ? session('new') : late.promise));
  const refresh = app.reconcile('old');
  await app.selectChat({ id: 'new' });
  late.resolve(session('old'));
  await refresh;
  assert.equal(app.active.id, 'new');
});

test('a lost response preserves a newer draft and only restores an uncommitted turn after idle', () => {
  const app = studio(),
    session = { id: 's', settings: {}, messages: [], revision: 2 };
  app.adopt(session);
  app.active.draft = 'next';
  app.recovery = { draft: { draft: 'lost' }, revision: 2 };
  app.adopt({ ...session, busy: 'turn' });
  assert.equal(app.active.reconciled, undefined);
  app.adopt(session);
  assert.equal(app.active.draft, 'next');
  assert(app.active.reconciled);
  app.active.draft = '';
  app.restoreRequest();
  assert.equal(app.active.draft, 'lost');
  app.recovery = { draft: { draft: 'sent' }, revision: 2 };
  app.active.draft = '';
  app.adopt({ ...session, revision: 3 });
  assert.equal(app.recovery, null);
  assert.equal(app.active.draft, '');
});

test('library groups keep an explicit adapter type and invalidate incomplete entry points', () => {
  const app = studio();
  Object.assign(app.libDraft, {
    type: 'adapter',
    files: [{ path: 'a' }, { path: 'b' }, { path: 'c' }],
    groups: [{ label: 'LoRA', files: ['a', 'b', 'c'], entrypoint: '', entrypoint_kind: 'directory' }],
  });
  app.libBatch('LoRA');
  assert.equal(app.libDraft.type, 'adapter');
  assert.equal(app.libDraft.entry, '');
  app.libToggle({ path: 'b' });
  assert.equal(app.libDraft.entry, null);
  app.libSetType({ target: { value: 'collection' } });
  assert.equal(app.libDraft.entry, '');
});

test('only the current removal plan can authorize cleanup and changed ownership blocks deletion', async () => {
  const late = Promise.withResolvers(),
    requests = [];
  const plan = { can_delete_files: true, files: [{ action: 'remove', path: 'a' }] };
  const app = studio((url, options) => {
    requests.push(url);
    if (JSON.parse(options.body).alias === 'old') return late.promise;
    return Response.json(requests.length === 2 ? plan : { can_delete_files: false, files: [] });
  });
  app.candidate = { id: 'old' };
  const first = app.libReviewRemoval();
  app.candidate = { id: 'new' };
  await app.libReviewRemoval();
  late.resolve(Response.json({ files: [] }));
  await first;
  assert.equal(app.libEligible.length, 1);
  assert.equal(app.libCleanup, false);
  app.libCleanup = true;
  await assert.rejects(app.remove(), /removal plan changed/);
  assert(requests.every((url) => url === '/api/library/removal-plan'));
  assert(app.libCleanBlocked);
});

test('cancel and retry keep the load continuation on the new download ID and consume it once', async () => {
  const requests = [];
  const app = studio((url) => {
    requests.push(url);
    return Response.json({ id: 'retry' });
  });
  app.startTransfer({ download: 'first', model: { id: 'x' }, body: { model: '@x' }, step: 'download' });
  const attempt = {
    id: 'first',
    state: 'running',
    source: { model: 'repo/x' },
    progress: { assets: [{ name: 'file', completed_bytes: 3, total_bytes: null }] },
  };
  app.server.downloads = { jobs: [attempt] };
  assert.equal(app.progress, null);
  await app.cancelJob();
  attempt.state = 'cancelled';
  await app.observeTransfer();
  assert(app.interrupted);
  await app.recover();
  assert.deepEqual(requests, ['/api/downloads/first/cancel', '/api/downloads/first/retry']);
  assert.equal(app.job.download, 'retry');
  app.server.downloads.jobs.push({ ...attempt, id: 'retry', state: 'succeeded' });
  app.library = [{ id: 'x', saved: true, download: { id: 'retry' } }];
  const loads = [];
  app.loadText = (body) => loads.push(body);
  await Promise.all([app.observeTransfer(), app.observeTransfer()]);
  assert.deepEqual(loads, [{ model: '@x' }]);
});

test('independent download failure cannot hide or retarget an accepted load', async () => {
  const requests = [];
  const app = studio((url) => {
    requests.push(url);
    return Response.json({});
  });
  app.server = {
    state: 'loading', instance_id: 3, model: 'base', load: { cancel_id: 'attempt3' },
    configuration: { requested: { adapter: 'adapter' } },
    downloads: { jobs: [{ id: 'file', state: 'failed', source: { model: 'repo/x' } }] },
  };
  app.observeText(app.server);
  app.startTransfer({ step: 'download', model: { id: 'x' }, download: 'file' });
  await app.observeTransfer();
  assert.equal(app.jobTitle, 'Loading model');
  await app.cancelJob();
  assert.deepEqual(requests, ['/api/models/load/attempt3/cancel']);
  Object.assign(app.server, { state: 'cancelled', load: {} });
  app.observeText(app.server);
  assert.equal(app.jobTitle, 'Load cancelled');
  assert.equal(app.attached({ local_path: 'adapter' }), false);
  app.dismissJob();
  assert.equal(app.jobTitle, 'Download interrupted');
});

test('an explicit transfer or load supersedes terminal notices from the other operation', async () => {
  const model = { id: 'x', saved: true, download: { id: 'file' } };
  const app = studio(() => Response.json({ state: 'loading', instance_id: 2, load: {} }));
  app.library = [model];
  app.server = { state: 'cancelled', downloads: { jobs: [{ id: 'file', state: 'succeeded', source: {} }] } };
  app.loadJob = { step: 'cancelled', instance: 1, model };
  app.startTransfer({ step: 'download', model, download: 'file', body: { model: '@x' } });
  assert.equal(app.jobTitle, 'Downloading model');
  await app.observeTransfer();
  assert.equal(app.loadJob.instance, 2);
  const ready = () => {
    Object.assign(app.server, { state: 'ready', ready: true });
    app.observeText(app.server);
    assert.equal(app.job, null);
  };
  ready();
  app.startTransfer({ step: 'disk', model });
  await app.loadText({ model: '@x' }, model);
  ready();
});

function imageApp(fetch) {
  const app = studio(fetch);
  const configuration = { model: 'image', max_pixels: 4096, max_steps: 2, vision_encoder_weights: 'vision' };
  app.server = {
    scheduler: { active: false, waiting: 0 },
    image_generation: { busy: false, configuration },
    audio_speech: { busy: false },
  };
  app.observeMedia(app.server, {});
  app.imagePrompt = 'lake';
  app.toast = () => {};
  return app;
}

test('profile limits resize invalid defaults but polls preserve valid dimensions, drafts and previous PNGs', async () => {
  const requests = [];
  const app = imageApp((path, options) => {
    requests.push(JSON.parse(options.body));
    return Response.json({ data: [{ b64_json: 'AQ==' }] });
  });
  assert.equal(app.imageDimensions.join('x'), '64x64');
  app.customHeight = 32;
  app.observeMedia(app.server, app.server);
  await app.renderScene();
  assert.equal(requests[0].size, '64x32');
  assert.equal(requests[0].steps, 2);
  app.imageSeed = '9007199254740992';
  await app.renderScene();
  assert.match(app.imageError, /seed/);
  app.customHeight = '';
  app.observeMedia(app.server, app.server);
  assert.equal(app.customHeight, '');
  assert(!app.imageCanRun);
  assert.equal(requests.length, 1);
  assert.match(app.generatedImage.png, /AQ==$/);
});

test('ordered edit uploads include the reused PNG bytes without fetching a data URL', async () => {
  let sent;
  const app = imageApp((path, options) => {
    sent = { path, body: options.body };
    return Response.json({ data: [{ b64_json: 'Ag==' }] });
  });
  app.imageMode = 'edit';
  app.editPrompt = 'change';
  app.addReference('original.png', 'data:image/png;base64,AQ==');
  app.addReference('photo.png', '', new Blob(['photo'], { type: 'image/png' }));
  app.moveReference(1);
  await app.renderScene();
  assert.equal(sent.path, '/v1/images/edits');
  const images = sent.body.getAll('image[]');
  assert.deepEqual(
    images.map((f) => f.name),
    ['photo.png', 'original.png'],
  );
  assert.equal((await images[1].bytes())[0], 1);
  assert.match(app.editedImage.png, /Ag==$/);
});

test('aborting a queued request never cancels a different client during cleanup', async () => {
  const requests = [];
  const app = imageApp((url, { signal }) => {
    requests.push(url);
    return new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason)));
  });
  app.server.scheduler.active = true;
  const request = app.renderScene();
  app.server.image_generation.job = { id: 'foreign', state: 'running' };
  await app.cancelScene();
  await request;
  await app.cancelScene();
  app.observeMedia(app.server, app.server);
  assert(app.imageBusy);
  assert(!app.canCancelMedia('image'));
  app.server.scheduler.active = false;
  app.observeMedia(app.server, app.server);
  assert(!app.imageBusy);
  assert.deepEqual(requests, ['/v1/images/generations']);
});

test('the active speech capabilities and voice compatibility, not the draft role, allow playback', () => {
  const app = studio();
  app.script = 'test';
  app.voice = 'saved';
  app.voiceForm.role = 'base';
  app.server.audio_speech = {
    configuration: { model: 'custom', max_text_bytes: 10 },
    capabilities: { voice_design: false, voices: ['stock'] },
  };
  app.savedSpeakers = [{ id: 'saved', compatible: false, reason: 'different Base' }];
  assert(!app.speechCanRun);
  app.pickValidVoice();
  assert.equal(app.voice, 'stock');
  assert(app.speechCanRun);
  app.speechTab = 'design';
  app.voiceInstructions = 'soft';
  app.voiceLine = 'test';
  assert(!app.speechCanRun);
});
