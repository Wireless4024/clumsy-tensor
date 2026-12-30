"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { modelManager: createModelManager, imageGenerator: createImageGenerator,
  speechGenerator: createSpeechGenerator } = require("../src/server/manager.js");
const { SchemaDraft } = require("../src/server/schema-form.js");
// State-machine tests use a permissive schema. The served schemas are checked
// against backend requests by the real-browser acceptance test.
function modelManager(request) {
  const manager = createModelManager(request);
  manager.schemas = { text: { type: "object" } };
  manager.formDraft = new SchemaDraft(manager.schemas.text, { overrides: {} });
  return manager;
}
function imageGenerator(request, now) {
  const manager = createImageGenerator(request, now);
  manager.filled = true;
  manager.schemas = { image: { type: "object" } };
  manager.formDraft = new SchemaDraft(manager.schemas.image, { profile: "local-image", overrides: {} });
  return manager;
}

function resolved(model, revision = "main") {
  return {
    form_values: { model, generation: { temperature: 0.4, top_p: 0.8 }, overrides: { device: "cpu", max_seq_len: null,
      kv_format: null, lanes: 1, prefill_chunk_size: 8, compaction_max_tokens: 16, revision, subfolder: "" } },
    profile_directory: "/profiles/model", saved: { generation: { temperature: 0.4, top_p: 0.8 } },
    requested: { settings: { source: { id: model, revision, subfolder: "" }, device: "cpu", max_seq_len: null,
      kv_format: null, lanes: 1, prefill_chunk_size: 8, compaction_max_tokens: 16 }, placement: {}, offline: false }
  };
}
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };

test("device capability checks accept either GPU ordinal syntax", () => {
  const manager = modelManager(async () => {});
  manager.inspectionKey = manager.acquisitionKey();
  manager.inspection = { capabilities: { build: { cuda: true, hip: false } } };
  for (const device of ["hip", "hip(2)", " hip:2 "]) {
    manager.formDraft.set(["overrides", "device"], device);
    assert.match(manager.unsupportedReason, /does not include the selected backend/);
  }
  manager.formDraft.set(["overrides", "device"], "cuda:1");
  assert.equal(manager.unsupportedReason, "");
});

test("status events preserve the snapshot and deliver request-start provenance to images", () => {
  const listeners = [], previousWindow = globalThis.window;
  globalThis.window = { addEventListener: (name, listener) => { if (name === "clumsy:status") listeners.push(listener); }, removeEventListener() {} };
  try {
    const text = createModelManager(async () => {}), images = createImageGenerator(async () => {});
    const observed = [];
    text.refreshCatalog = () => {}; images.refreshProfiles = () => {};
    text.observe = (...args) => observed.push(["text", ...args]);
    images.observe = (...args) => observed.push(["images", ...args]);
    text.init(); images.init();
    const status = { state: "idle" };
    for (const listener of listeners) listener({ detail: { status, requestStartedAt: 42 } });
    assert.deepEqual(observed, [["text", status], ["images", status, 42]]);
    text.destroy(); images.destroy();
  } finally {
    if (previousWindow === undefined) delete globalThis.window;
    else globalThis.window = previousWindow;
  }
});

test("image limits fit invalid defaults and preserve valid user geometry between polls", () => {
  const manager = imageGenerator(async () => { throw new Error("unexpected request"); });
  const state = (pixels, steps) => ({ state: "idle", image_generation: { enabled: true, configuration: { max_pixels: pixels, max_steps: steps } } });
  manager.observe(state(4096, 2));
  assert.deepEqual([manager.width, manager.height, manager.steps], ["64", "64", "2"]);
  manager.width = "64"; manager.height = "32";
  manager.observe(state(8192, 5));
  assert.deepEqual([manager.width, manager.height, manager.steps], ["64", "32", "2"]);
  manager.width = "";
  manager.observe(state(8192, 5));
  assert.equal(manager.width, "", "polling must preserve an in-progress edit");
  manager.observe(state(1024, 2));
  assert.deepEqual([manager.width, manager.height, manager.steps], ["32", "32", "2"]);
});

test("a late source preview cannot overwrite the next selection", async () => {
  const first = deferred(), second = deferred();
  const manager = modelManager(async (path, options) => {
    if (path.endsWith("inspect")) return { availability: "available", result: { weight_bytes: 16 } };
    return JSON.parse(options.body).model === "/a/model" ? first.promise : second.promise;
  });
  const a = manager.selectSource({ id: "/a/model" });
  const b = manager.selectSource({ id: "/b/model" });
  second.resolve(resolved("/b/model")); await b;
  manager.formDraft.set(["overrides","max_seq_len"], 128); manager.edited();
  first.resolve(resolved("/a/model")); await a;
  assert.equal(manager.draft.model, "/b/model");
  assert.equal(manager.formDraft.get(["overrides","max_seq_len"]), 128);
  assert.equal(manager.preview.requested.settings.source.id, "/b/model");
});

test("source entry inherits preferences; explicit catalog revisions remain explicit", async () => {
  const requests = [];
  const manager = modelManager(async (path, options) => {
    requests.push([path, JSON.parse(options.body)]);
    if (path.endsWith("inspect")) return { availability: "unavailable" };
    return resolved("owner/model", "saved-revision");
  });
  await manager.selectSource({ id: "owner/model" });
  assert.deepEqual(requests[0][1], { model: "owner/model", overrides: {} });
  assert.equal(manager.source.revision, "saved-revision");
  await manager.selectSource({ id: "owner/model", revision: "tag", subfolder: "text" });
  assert.deepEqual(requests[2][1].overrides, { revision: "tag", subfolder: "text" });
});

test("polling preserves drafts and capabilities belong to the selected source", async () => {
  const manager = modelManager(async () => ({ profiles: [] }));
  manager.draft.model = "/selected/model"; manager.formDraft.set(["overrides","max_seq_len"], 128); manager.edited();
  manager.observe({ instance_id: 3, state: "ready", ready: true, instance_requests: 1,
    configuration: { requested: resolved("/running/model").requested, capabilities: { architecture: "wrong-source" } } });
  assert.equal(manager.formDraft.get(["overrides","max_seq_len"]), 128);
  assert.equal(manager.dirty, true);
  assert.equal(manager.capability, null);
  assert.equal(manager.modelBusy, true);
  assert.equal(manager.downloadBusy, false);
});

test("text inheritance uses saved intent after explicit selection and preview", async () => {
  const manager = modelManager(async (path, options) => {
    if (path.endsWith("inspect")) return { availability: "unavailable" };
    const body = JSON.parse(options.body), preview = resolved(body.model);
    preview.form_values.overrides.max_seq_len = 32;
    Object.assign(preview.form_values.overrides, body.overrides);
    return preview;
  });
  await manager.selectSource({ id: "owner/model", revision: "temporary-revision" });
  manager.formDraft.set(["overrides", "revision"], undefined);
  assert.equal(manager.acquisitionRequest().revision, "main");
  manager.formDraft.set(["overrides", "max_seq_len"], 64);
  manager.formDraft.set(["overrides", "revision"], "preview-revision");
  await manager.resolveDraft();
  assert.equal(manager.preview.form_values.overrides.max_seq_len, 64);
  manager.formDraft.set(["overrides", "max_seq_len"], undefined);
  manager.formDraft.set(["overrides", "revision"], undefined);
  assert.equal(manager.setting(["overrides", "max_seq_len"]), 32);
  assert.equal(manager.acquisitionRequest().revision, "main");
  assert.deepEqual(manager.loadRequest().overrides, {});
});

test("temporary settings preserve omission, explicit resets, and exact numbers", () => {
  const manager = modelManager(async () => { throw new Error("unexpected request"); }); manager.draft.model = "owner/model";
  assert.deepEqual(manager.loadRequest().overrides, {});
  manager.formDraft.set(["overrides","max_seq_len"], null);
  manager.formDraft.set(["overrides","kv_format"], null);
  manager.formDraft.set(["overrides","placement"], null);
  const request = manager.loadRequest();
  assert.equal(request.overrides.max_seq_len, null);
  assert.equal(request.overrides.kv_format, null);
  assert.equal(request.generation, undefined);
  manager.formDraft.set(["generation"], { temperature: 0, top_p: 1 });
  assert.deepEqual(manager.loadRequest().generation, { temperature: 0, top_p: 1 });
  manager.formDraft.set(["overrides","max_seq_len"], 9007199254740992);
  assert.throws(() => manager.loadRequest(), /exactly/);
});

test("phase memory editor preserves zero caps, resets and rejects rounded byte counts", () => {
  const manager = modelManager(async () => { throw new Error("unexpected request"); }); manager.draft.model = "owner/model";
  const policy = { host_bytes: 0, pinned_bytes: null, device_headroom_bytes: 2097153 };
  manager.formDraft.set(["overrides","phase_memory"], policy);
  assert.deepEqual(manager.loadRequest().overrides.phase_memory, policy);
  manager.formDraft.set(["overrides","phase_memory","host_bytes"], 9007199254740992);
  assert.throws(() => manager.loadRequest(), /exactly/);
  manager.formDraft.set(["overrides","phase_memory"], null);
  assert.equal(manager.loadRequest().overrides.phase_memory, null);
  manager.formDraft.set(["overrides","phase_memory"], undefined);
  assert.equal(manager.loadRequest().overrides.phase_memory, undefined);
});

test("Save defaults writes future intent without a model load or a status rewrite", async () => {
  const calls = [];
  const manager = modelManager(async (path, options) => {
    calls.push([path, options && JSON.parse(options.body)]);
    return path.endsWith("catalog") ? { profiles: [] } : resolved("owner/model");
  });
  manager.connected = true; manager.preview = resolved("owner/model"); manager.draft.model = "owner/model";
  manager.formDraft.set(["generation","temperature"], 0.7); manager.formDraft.set(["generation","top_p"], 0.9);
  manager.status = { ready: true, instance_id: 7, configuration: { requested: resolved("owner/model").requested } };
  const live = manager.status;
  await manager.saveDefaults();
  assert.deepEqual(calls.map(([path]) => path), ["/api/models/defaults", "/api/models/resolve", "/api/models/catalog"]);
  assert.deepEqual(calls[0][1].generation, { temperature: 0.7, top_p: 0.9 });
  assert.equal(manager.status, live);
  assert.equal(manager.reloadPending, true);
});

test("an inspection of an older draft cannot certify edited acquisition paths", async () => {
  const done = deferred(); const manager = modelManager(async () => done.promise);
  manager.draft.model = "owner/model";
  const check = manager.inspect();
  manager.formDraft.set(["cache_dir"], "/another-cache"); manager.edited();
  done.resolve({ availability: "available", capabilities: { architecture: "old" } }); await check;
  assert.equal(manager.inspection, null);
  assert.equal(manager.capability, null);
  assert.equal(manager.availability, "Model files not checked yet");
});

test("text save refreshes inherited defaults before a second save", async () => {
  let saved = { temperature: 0.4, top_p: 0.8 };
  const snapshot = () => {
    const value = resolved("owner/model");
    value.saved.generation = saved; value.form_values.generation = saved;
    return value;
  };
  const manager = modelManager(async (path, options) => {
    if (path.endsWith("catalog")) return { profiles: [] };
    if (path.endsWith("defaults")) saved = JSON.parse(options.body).generation;
    return snapshot();
  });
  manager.connected = true; manager.draft.model = "owner/model";
  manager.preview = snapshot(); manager.fill(manager.preview);
  manager.formDraft.set(["generation"], { temperature: 0.6, top_p: 0.9 });
  await manager.saveDefaults();
  manager.formDraft.set(["generation"], undefined);
  assert.deepEqual(manager.setting(["generation"]), { temperature: 0.6, top_p: 0.9 });
  await manager.saveDefaults();
  assert.deepEqual(saved, { temperature: 0.6, top_p: 0.9 });
});

test("successful preparation refreshes availability only for the matching acquisition", async () => {
  const inspections = [];
  const manager = modelManager(async (path, options) => {
    if (path.endsWith("catalog")) return { profiles: [] };
    inspections.push(JSON.parse(options.body));
    return { availability: "available", result: { weight_bytes: 16 } };
  });
  manager.draft.model = "owner/model";
  manager.inspection = { availability: "unavailable" }; manager.inspectionKey = manager.acquisitionKey();
  const source = { model: "owner/model", revision: "main", subfolder: "", chat_assets: null, cache_dir: null };
  manager.observe({ downloads: { jobs: [{ id: 1, source, state: "running" }] } });
  assert.equal(inspections.length, 0);
  const complete = { downloads: { jobs: [{ id: 1, source, state: "succeeded" }] } };
  manager.observe(complete); await Promise.resolve();
  assert.equal(inspections.length, 1);
  assert.match(manager.availability, /^Files available/);
  manager.observe(complete);
  manager.formDraft.set(["cache_dir"], "/another-cache"); manager.edited();
  manager.observe({ downloads: { jobs: [{ id: 2, source, state: "succeeded" }] } });
  assert.equal(inspections.length, 1);
  assert.equal(manager.availability, "Model files not checked yet");
});

test("an adapter belongs to the acquisition and separates it from its base", async () => {
  const manager = modelManager(async () => ({ profiles: [] }));
  manager.draft.model = "owner/model";
  const base = { model: "owner/model", revision: "main", subfolder: "", chat_assets: null, cache_dir: null };
  assert.equal(manager.acquisitionRequest().adapter, undefined);
  assert.equal(manager.acquisitionRequest().adapter_revision, undefined);
  assert.equal(manager.matchesAcquisition(base), true);
  manager.formDraft.set(["adapter"], "someone/adapter"); manager.edited();
  assert.equal(manager.acquisitionRequest().adapter, "someone/adapter");
  assert.equal(manager.acquisitionRequest().adapter_revision, undefined);
  assert.equal(manager.loadRequest().adapter, "someone/adapter");
  assert.equal(manager.matchesAcquisition(base), false);
  const adapted = { ...base, adapter: "someone/adapter", adapter_revision: "main" };
  assert.equal(manager.matchesAcquisition(adapted), true);
  assert.equal(manager.matchesAcquisition({ ...adapted, adapter_revision: "trained" }), false);
  manager.formDraft.set(["adapter_revision"], "trained"); manager.edited();
  assert.equal(manager.acquisitionRequest().adapter_revision, "trained");
  assert.equal(manager.matchesAcquisition(adapted), false);
});

test("the selected adapter follows the server's resolved download through failure and retry", async () => {
  const source = { model: "owner/model", revision: "main", adapter: "someone/adapter", adapter_revision: "release" };
  const job = { id: "first", state: "running", source };
  const retry = { ...job, id: "retry", source: { ...source, revision: "acquired-commit" } };
  const preview = resolved(source.model);
  Object.assign(preview.requested, { adapter: source.adapter, adapter_revision: source.adapter_revision });
  const manager = modelManager(async (path, options) => {
    if (path === "/api/downloads") {
      const sent = JSON.parse(options.body);
      assert.equal(sent.adapter, "@lora");
      assert.equal(sent.adapter_revision, undefined);
      return job;
    }
    if (path === "/api/downloads/first/retry") return retry;
    if (path === "/api/models/resolve") return JSON.parse(options.body).adapter ? preview : resolved(source.model);
    return { profiles: [] };
  });
  manager.connected = true; manager.draft.model = source.model;
  manager.formDraft.set(["adapter"], "@lora"); manager.edited();
  await manager.download();
  assert.equal(manager.selectedDownload?.id, job.id);
  // Retry pins the revision the interrupted download already resolved.
  const failed = { ...job, state: "failed", progress: { revision: retry.source.revision }, error: "Interrupted" };
  manager.observe({ downloads: { jobs: [failed] } });
  assert.equal(manager.canRetrySelectedDownload, true);
  await manager.jobAction(manager.selectedDownloadJob, "retry");
  assert.equal(manager.selectedDownload?.id, "retry");
  await manager.resolveDraft();
  assert.equal(manager.preview, preview);
  assert.equal(manager.selectedDownloadJob?.id, "retry");
  assert.equal(manager.canRetrySelectedDownload, false);
  manager.loadAttempt = { instance: 1, revision: manager.revision };
  manager.observe({ instance_id: 1, configuration: preview, downloads: { jobs: [failed, retry] } });
  assert.equal(manager.sameSource, true);
  assert.equal(manager.selectedDownload?.id, "retry");
  manager.formDraft.set(["adapter_revision"], "main"); manager.edited();
  assert.equal(manager.selectedDownload, undefined);
});

test("a draft of the live adapted model keeps its adapter, and without it is another source", async () => {
  const requests = [];
  // Like the server, resolution reports both the canonical requested identity and form values.
  const manager = modelManager(async (path, options) => {
    const body = options?.body && JSON.parse(options.body);
    if (body) requests.push([path, body]);
    if (path.endsWith("inspect")) return { availability: "available" };
    const preview = resolved(body.model);
    Object.assign(preview.form_values, { adapter: body.adapter ?? null, adapter_revision: body.adapter_revision ?? null });
    Object.assign(preview.requested, { adapter: body.adapter ?? null, adapter_revision: body.adapter_revision ?? null });
    return preview;
  });
  const requested = { ...resolved("owner/model").requested, adapter: "someone/adapter", adapter_revision: "trained" };
  manager.status = { ready: true, state: "ready", instance_id: 1, configuration: { requested } };
  const adapted = { model: "owner/model", overrides: {}, adapter: "someone/adapter", adapter_revision: "trained" };
  const live = (loadLabel = "Reload model") => {
    assert.equal(manager.loadRequest().adapter, "someone/adapter");
    assert.equal(manager.loadRequest().adapter_revision, "trained");
    assert.equal(manager.sameSource, true);
    assert.equal(manager.loadLabel, loadLabel);
    assert.equal(manager.matchesAcquisition(manager.liveAcquisition), true);
  };
  await manager.selectSource({ id: "owner/model" });
  // The seeded adapter is an explicit choice, so what an unset field would inherit is resolved without it.
  assert.deepEqual(requests.slice(0, 2), [["/api/models/resolve", adapted],
    ["/api/models/resolve", { model: "owner/model", overrides: {} }]]);
  assert.equal(manager.formDraft.get(["adapter"], true), null);
  live();
  // Another revision of the same adapter is not the model that is loaded.
  manager.formDraft.set(["adapter_revision"], "main"); manager.edited();
  assert.equal(manager.sameSource, false);
  assert.equal(manager.loadLabel, "Load model");
  manager.formDraft.set(["adapter_revision"], "trained"); manager.edited();
  live("Apply and reload");
  // Leaving the adapter unset inherits none: the request, the label and the acquisition all name the base.
  // The seeded revision stays in the draft and goes nowhere without its adapter.
  manager.formDraft.set(["adapter"], undefined); manager.edited();
  assert.equal(manager.formDraft.get(["adapter_revision"]), "trained");
  assert.deepEqual(manager.loadRequest(), { model: "owner/model", overrides: {} });
  assert.deepEqual(manager.acquisitionRequest(),
    { model: "owner/model", revision: "main", subfolder: "", offline: false });
  assert.equal(manager.sameSource, false);
  assert.equal(manager.loadLabel, "Load model");
  assert.equal(manager.matchesAcquisition(manager.liveAcquisition), false);
  // Clearing the adapter selects the base, which is not the model that is loaded.
  manager.formDraft.set(["adapter"], null); manager.edited();
  assert.deepEqual(manager.loadRequest(), { model: "owner/model", overrides: {}, adapter: null });
  assert.equal(manager.sameSource, false);
  assert.equal(manager.loadLabel, "Load model");
  // Another source does not take the live model's adapter.
  await manager.selectSource({ id: "owner/other" });
  assert.equal(manager.loadRequest().adapter, undefined);
  assert.equal(manager.jobName({ source: { model: "owner/model", adapter: "someone/adapter" } }), "owner/model + someone/adapter");
  assert.equal(manager.jobName({ source: { model: "owner/model" } }), "owner/model");
});

test("a pre-download inspection cannot replace a newer availability result", async () => {
  const first = deferred(), second = deferred(); let calls = 0;
  const manager = modelManager(async () => ++calls === 1 ? first.promise : second.promise);
  manager.draft.model = "owner/model";
  const before = manager.inspect(), after = manager.inspect();
  second.resolve({ availability: "available", result: { weight_bytes: 16 } }); await after;
  first.resolve({ availability: "unavailable" }); await before;
  assert.match(manager.availability, /^Files available/);
  assert.equal(manager.inspecting, false);
});

test("owned acquisition refreshes an inherited cache but not an explicit different cache", async () => {
  let inspections = 0;
  const manager = modelManager(async path => {
    if (path.endsWith("catalog")) return { profiles: [] };
    if (path === "/api/library") return { items: [] };
    inspections++;
    return { availability: "available", result: { weight_bytes: 16 } };
  });
  manager.draft.model = "owner/model";
  const source = { model: "owner/model", revision: "main", subfolder: "", cache_dir: "/profiles/model-cache/one/hub" };
  manager.observe({ downloads: { jobs: [{ id: 1, source, owned_cache: true, state: "succeeded" }] } });
  await Promise.resolve();
  assert.equal(inspections, 1);
  manager.formDraft.set(["cache_dir"], "/external/cache"); manager.edited();
  manager.observe({ downloads: { jobs: [{ id: 2, source, owned_cache: true, state: "succeeded" }] } });
  assert.equal(inspections, 1);
});

test("complete split inventory permits explicit model loading", async () => {
  const calls = [], model = "owner/model/tiny-00002-of-00002.gguf";
  const manager = modelManager(async (path, options) => {
    calls.push([path, options]);
    if (path.endsWith("resolve")) return resolved(model);
    if (path.endsWith("inspect")) return { availability: "available", result: { files: ["part1", "part2"] } };
    if (path.endsWith("/load")) return { state: "loading", model, instance_id: 9 };
    throw new Error(`unexpected request ${path}`);
  });
  manager.connected = true;
  await manager.selectSource({ id: model });
  assert.match(manager.availability, /2 GGUF parts · complete file set/);
  assert.equal(manager.unsupportedReason, "");
  await manager.loadModel();
  const loads = calls.filter(([path]) => path.endsWith("/load"));
  assert.equal(loads.length, 1);
  assert.equal(JSON.parse(loads[0][1].body).model, model);
  assert.equal(manager.acquisitionRequest().model, model);
});

test("ready loads refresh catalog, availability and saved facts without replacing the draft", async () => {
  const known = []; let prepared = false;
  const manager = modelManager(async (path, options) => {
    if (path.endsWith("catalog")) return { profiles: known.map(id => ({ sources: [{ source: { id, revision: "main", subfolder: "" } }] })) };
    if (path.endsWith("inspect")) return prepared ? { availability: "available", capabilities: { architecture: "Smol" } }
      : { availability: "unavailable", capabilities: null };
    const preview = resolved(JSON.parse(options.body).model); preview.saved = { settings: null, generation: null };
    return preview;
  });
  await manager.selectSource({ id: "owner/a" });
  manager.formDraft.set(["overrides","max_seq_len"], 48); manager.edited();
  const config = resolved("owner/a"); config.capabilities = { architecture: "Smol" };
  config.saved.settings = { max_seq_len: 32 }; known.push("owner/a"); prepared = true;
  manager.observe({ ready: true, state: "ready", instance_id: 1, configuration: config });
  assert.equal(manager.capability?.architecture, "Smol");
  await Promise.resolve();
  assert.equal(manager.inspection.availability, "available");
  assert.equal(manager.preview.saved.settings.max_seq_len, 32);
  assert.equal(manager.formDraft.get(["overrides","max_seq_len"]), 48);
  await manager.selectSource({ id: "owner/b" }); known.push("owner/b");
  manager.observe({ ready: true, state: "ready", instance_id: 2, configuration: resolved("owner/b") });
  await Promise.resolve();
  assert.equal(manager.options.some(option => option.source.id === "owner/a"), true);
});

test("loading temporary settings preserves unsaved state and distinguishes applied values", async () => {
  const config = resolved("owner/model");
  const manager = modelManager(async path => {
    if (path.endsWith("catalog")) return { profiles: [] };
    if (path.endsWith("inspect")) return { availability: "available" };
    if (path.endsWith("load")) return { ready: false, state: "loading", instance_id: 2, configuration: config };
    return config;
  });
  manager.connected = true; manager.draft.model = "owner/model"; manager.preview = config; manager.fill(config);
  manager.status = { ready: true, state: "ready", instance_id: 1, configuration: config };
  manager.formDraft.set(["overrides","max_seq_len"], 48); manager.edited();
  await manager.loadModel();
  assert.equal(manager.dirty, true);
  manager.observe({ ready: true, state: "ready", instance_id: 2, configuration: config });
  assert.match(manager.applyHint, /active.*not explicitly saved/i);
  await manager.saveDefaults();
  assert.equal(manager.reloadPending, false);
  manager.formDraft.set(["overrides","max_seq_len"], 64); manager.edited();
  assert.match(manager.applyHint, /reload/i);
  await manager.loadModel();
  manager.observe({ ready: false, state: "error", instance_id: 2, configuration: config });
  assert.equal(manager.dirty, true);
});

test("valid small compaction and top-p values remain loadable", () => {
  const manager = modelManager(async () => { throw new Error("unexpected request"); });
  manager.draft.model = "owner/model"; manager.formDraft.set(["overrides","compaction_max_tokens"], 8);
  manager.formDraft.set(["generation","temperature"], 0.5); manager.formDraft.set(["generation","top_p"], 0.0000001);
  const request = manager.loadRequest();
  assert.equal(request.overrides.compaction_max_tokens, 8);
  assert.equal(request.generation.top_p, 0.0000001);
});

test("reconnecting preserves defaults saved after the live instance snapshot", async () => {
  const old = resolved("owner/model"); old.saved.settings = { max_seq_len: 32 };
  const saved = resolved("owner/model"); saved.saved.settings = { max_seq_len: 48 };
  const manager = modelManager(async path => path.endsWith("catalog") ? { profiles: [] }
    : path.endsWith("inspect") ? { availability: "available" } : saved);
  manager.draft.model = "owner/model"; manager.preview = old; manager.fill(old);
  const live = { ready: true, state: "ready", instance_id: 1, configuration: old };
  manager.observe(live);
  manager.formDraft.set(["overrides","max_seq_len"], 48); manager.edited(); await manager.saveDefaults();
  assert.equal(manager.preview.saved.settings.max_seq_len, 48);
  assert.equal(manager.reloadPending, true);
  // The chat transport also marks its shared status object unready on failure.
  manager.connected = false; live.ready = false;
  manager.observe({ ...live, ready: true }); await Promise.resolve();
  assert.equal(manager.preview.saved.settings.max_seq_len, 48);
  assert.equal(manager.formDraft.get(["overrides","max_seq_len"]), 48);
  assert.equal(manager.dirty, false);
  assert.equal(manager.reloadPending, true);
});

const imageState = (job = null, busy = false) => ({ state: "idle", ready: false,
  image_generation: { enabled: true, busy, job, configuration: { model: "images", max_pixels: 8192, max_steps: 1000 } } });

test("native image sizes survive reconciliation and reach generation unchanged", async () => {
  const calls = [];
  const manager = imageGenerator(async (path, options) => {
    const body = JSON.parse(options.body);
    calls.push([path, body.size]);
    return { data: [{ b64_json: "cG5n" }], size: body.size,
      clumsy: { seed: "42", steps: 2, request_id: `image_${calls.length}` } };
  });
  const state = imageState();
  state.image_generation.configuration.max_pixels = 4300800;
  for (const [width, height] of [[2048,2048], [2400,1792], [1792,2400], [2528,1696],
    [1696,2528], [2752,1536], [1536,2752]]) {
    Object.assign(manager, { prompt: "A red cube.", width: String(width), height: String(height), steps: "2" });
    manager.generationLimits = null;
    manager.observe(state);
    assert.deepEqual([manager.width, manager.height], [String(width), String(height)]);
    await manager.generate();
    assert.equal(manager.error, "");
    assert.deepEqual(calls.at(-1), ["/api/openai/v1/images/generations", `${width}x${height}`]);
  }
  assert.equal(calls.length, 7);
  for (const [width, height] of [[2784,32], [2080,2080], [2048,2049]]) {
    Object.assign(manager, { width: String(width), height: String(height) });
    await manager.generate();
    assert.ok(manager.error);
  }
  assert.equal(calls.length, 7, "invalid geometry must not reach the provider");
});

test("image requests work while chat is idle and keep generation drafts across polls", async () => {
  const calls = [], reply = { data: [{ b64_json: "cG5n" }], size: "64x32", clumsy: { seed: "42", steps: 2, request_id: "image_42" } };
  const manager = imageGenerator(async (path, options) => { calls.push([path, JSON.parse(options.body)]); return reply; });
  manager.observe(imageState());
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", seed: "42", steps: "2" });
  manager.formDraft.set(["overrides","processor"], "/edited/path");
  manager.observe(imageState());
  assert.equal(manager.formDraft.get(["overrides","processor"]), "/edited/path");
  assert.equal(manager.canGenerate, true);
  await manager.generate();
  assert.equal(calls[0][0], "/api/openai/v1/images/generations");
  assert.equal(calls[0][1].size, "64x32");
  assert.equal(calls[0][1].seed, 42);
  assert.equal(manager.resultSource, "data:image/png;base64,cG5n");
  assert.equal(manager.resultName, "qwen-image-42.png");
  assert.equal(manager.prompt, "A red cube.");
  manager.observe(imageState({ id: "image_42", state: "running", phase: "denoising" }, true));
  assert.equal(manager.busy, false, "an earlier poll cannot regress a completed image response");
  assert.equal(manager.progress, "Image generated");
});

test("image form rejects geometry and unsafe seeds before sending", async () => {
  let calls = 0;
  const manager = imageGenerator(async () => { ++calls; });
  manager.observe(imageState());
  Object.assign(manager, { prompt: "A red cube.", width: "33", height: "32", steps: "2" });
  await manager.generate();
  assert.match(manager.error, /multiples of 32/);
  manager.width = "64"; manager.seed = "9007199254740992";
  await manager.generate();
  assert.match(manager.error, /Seed/);
  manager.seed = "1.5";
  await manager.generate();
  assert.match(manager.error, /whole number/);
  assert.equal(calls, 0);
});

test("image pending and cancellation preserve exclusive controls through cleanup", async () => {
  const calls = [];
  let signal;
  const manager = imageGenerator((path, options) => {
    calls.push(path);
    signal = options.signal;
    return new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
    });
  });
  manager.observe(imageState());
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "2" });
  const first = manager.generate();
  manager.observe(imageState()); // A poll started before admission cannot enable resubmission.
  await manager.generate();
  assert.equal(calls.length, 1);
  manager.observe(imageState({ id: "image_7", state: "running", phase: "denoising", completed_steps: 1, total_steps: 2 }, true));
  await manager.cancel();
  assert.equal(signal.aborted, true);
  assert.equal(manager.canGenerate, false);
  await manager.configure();
  assert.equal(calls.length, 1);
  await first;
  assert.equal(manager.error, "Cancellation requested.");
  assert.notEqual(manager.progress, "Image request cancelled", "aborting HTTP does not certify worker cleanup");
  assert.equal(manager.canGenerate, false, "the last busy snapshot still holds controls");
  manager.observe(imageState({ id: "image_7", state: "cancelling", phase: "denoising" }, true));
  assert.match(manager.progress, /waiting for device cleanup/);
  assert.equal(manager.canGenerate, false);
  manager.observe(imageState({ id: "image_7", state: "cancelled" }));
  assert.equal(manager.progress, "Image request cancelled");
  assert.equal(manager.canGenerate, true);
});

test("a reconnected dashboard can cancel the observed job without a local request", async () => {
  const calls = [];
  const manager = imageGenerator(async path => { calls.push(path); return { state: "cancelling" }; });
  manager.observe(imageState({ id: "image_7", state: "running", phase: "denoising" }, true));
  assert.equal(manager.pending, "");
  await manager.cancel();
  assert.deepEqual(calls, ["/api/images/image_7/cancel"]);
  assert.match(manager.progress, /cleanup/);
  assert.equal(manager.canCancel, false);
});

test("image generation queues behind text while configuration waits for the FIFO", () => {
  const manager = imageGenerator(async () => { throw new Error("unexpected request"); });
  for (const state of ["loading", "ready", "releasing", "released", "reloading"]) {
    manager.observe({ ...imageState(), state, ready: state === "ready", scheduler: { active: false, waiting: 0 } });
    assert.equal(manager.canGenerate, true, state);
    assert.equal(manager.blocked, false, state);
  }
  manager.observe({ ...imageState(), state: "ready", scheduler: { active: true, waiting: 1 } });
  assert.equal(manager.canGenerate, true);
  assert.equal(manager.blocked, true, "configuration cannot change an admitted request's components");
  assert.match(manager.hint, /FIFO/);
  for (const state of ["unloading", "stopping"]) {
    manager.observe({ ...imageState(), state });
    assert.equal(manager.canGenerate, false, state);
  }
  manager.observe(imageState());
  manager.connected = false;
  assert.equal(manager.canGenerate, false);
  manager.observe({ state: "idle", image_generation: { enabled: false } });
  assert.equal(manager.canGenerate, false);
  assert.match(manager.hint, /image-io/);
});

test("image configuration preserves an existing pinned-memory budget", async () => {
  let submitted;
  const next = imageState();
  const config = { model: "images", processor: "/p", text_encoder: "/e", transformer: "/t", decoder: "/v", scheduler: "/s",
    device: "cpu", max_pixels: 8192, max_steps: 100, max_tokens: 128, max_prefix_cache_bytes: 268435456,
    workspace_bytes: 0, max_attention_score_bytes: 67108864,
    phase_memory: { host_bytes: 2097153, pinned_bytes: 1048577, device_headroom_bytes: 4194305 } };
  next.image_generation.configuration = config;
  const preview = { profile: "local-image", profile_directory: "/profiles/images/local-image", form_values: { profile: "local-image", overrides: config }, requested: { settings: config } };
  const manager = imageGenerator(async (path, options) => {
    if (path === "/api/images/load") { submitted = JSON.parse(options.body); return preview; }
    if (path === "/api/images/resolve") return preview;
    if (path === "/api/status") return next;
    return { image_profiles: [] };
  });
  manager.observe(next); manager.preview = preview;
  manager.fill(preview, { profile: "local-image", overrides: config });
  manager.formDraft.set(["overrides","decoder"], "/another-vae");
  await manager.configure();
  assert.equal(manager.error, "");
  assert.deepEqual(submitted.overrides.phase_memory, config.phase_memory);
});

test("a supported image recipe configures with the selected cache and preserves recipe intent", async () => {
  const calls = [];
  const settings = { cache_dir: "/saved/cache" };
  const preview = { profile: "stock-image", requested: { recipe: { id: "stock", repositories: [] }, settings },
    form_values: { profile: "stock-image", overrides: settings }, readiness: { runnable: true } };
  const manager = imageGenerator(async (route, options) => {
    if (options) calls.push([route, JSON.parse(options.body)]);
    if (route === "/api/status") return imageState();
    if (route.endsWith("catalog")) return { image_profiles: [] };
    if (route === "/api/presets/inspect") return { availability: "downloaded" };
    return preview;
  });
  manager.observe(imageState()); manager.preview = preview;
  manager.fill(preview, { profile: "stock-image", preset: "stock", overrides: {} });
  await manager.inspectPreset();
  assert.equal(calls.at(-1)[1].cache_dir, "/saved/cache");
  assert.equal(manager.acquisitionStatus, "Model files are available");
  manager.formDraft.set(["overrides", "cache_dir"], "/chosen/cache");
  await manager.inspectPreset();
  assert.equal(calls.at(-1)[1].cache_dir, "/chosen/cache");
  manager.formDraft.set(["overrides", "cache_dir"], null);
  await manager.inspectPreset();
  assert.equal(calls.at(-1)[1].cache_dir, null);
  assert.equal(manager.canConfigure, true);
  await manager.configure();
  assert.deepEqual(calls.find(([route]) => route === "/api/images/load")[1],
    { profile: "stock-image", preset: "stock", overrides: { cache_dir: null } });
  assert.equal(manager.error, "");
  preview.readiness.runnable = false;
  assert.equal(manager.canConfigure, false);
  assert.equal(manager.acquisitionStatus, "Model files found · loader unavailable");
});

function imageRecipePreview(cache_dir) {
  return { profile: "stock-image", requested: { recipe: { id: "stock", repositories: [] }, settings: { cache_dir } },
    form_values: { profile: "stock-image", overrides: { cache_dir } }, readiness: { runnable: true } };
}

test("image file checks show progress and the next action", async () => {
  const done = deferred(); let fail = false;
  const manager = imageGenerator(async () => {
    if (fail) throw new Error("cache check unavailable");
    return done.promise;
  });
  manager.observe(imageState()); manager.preview = imageRecipePreview(null);
  manager.fill(manager.preview, { profile: "stock-image", overrides: {} });
  manager.inspection = { availability: "downloaded" }; manager.inspectionCache = null;
  const check = manager.inspectPreset();
  assert.equal(manager.inspecting, true);
  assert.equal(manager.acquisitionStatus, "Checking model files…");
  assert.equal(manager.canConfigure, false);
  done.resolve({ availability: "downloaded", assets: [{}, {}] }); await check;
  assert.equal(manager.inspecting, false);
  assert.match(manager.message, /File check complete/);
  assert.match(manager.setupHint, /Use this model/);
  assert.equal(manager.canConfigure, true);
  fail = true;
  await manager.inspectPreset();
  assert.equal(manager.inspecting, false);
  assert.equal(manager.error, "cache check unavailable");
  assert.equal(manager.acquisitionStatus, "Cached availability unchecked");
});

test("an obsolete image file check cannot replace a newer check", async () => {
  const first = deferred(), second = deferred(); let count = 0;
  const manager = imageGenerator(async () => ++count === 1 ? first.promise : second.promise);
  manager.preview = imageRecipePreview(null);
  manager.fill(manager.preview, { profile: "stock-image", overrides: {} });
  const a = manager.inspectPreset(), b = manager.inspectPreset();
  second.resolve({ availability: "downloaded" }); await b;
  first.resolve({ availability: "missing" }); await a;
  assert.equal(manager.inspection.availability, "downloaded");
  assert.equal(manager.inspecting, false);
  assert.match(manager.message, /File check complete/);
});

test("using an image model opens its playground only after activation succeeds", async () => {
  const loaded = deferred(), opened = []; let fail = false;
  const preview = imageRecipePreview(null);
  preview.form_values.overrides.device = "cuda(0)";
  const manager = imageGenerator(async route => {
    if (route === "/api/images/load") {
      if (fail) throw new Error("missing decoder");
      return loaded.promise;
    }
    if (route === "/api/images/resolve") return preview;
    if (route === "/api/status") return imageState();
    return { image_profiles: [] };
  });
  manager.observe(imageState()); manager.preview = preview;
  manager.fill(preview, { profile: "stock-image", overrides: {} });
  manager.openPlayground = kind => opened.push(kind);
  assert.equal(manager.selectedDevice, "cuda(0)");
  const use = manager.useModel();
  assert.deepEqual(opened, []);
  loaded.resolve(preview); await use;
  assert.equal(manager.error, "");
  assert.deepEqual(opened, ["images"]);
  fail = true;
  await manager.useModel();
  assert.equal(manager.error, "missing decoder");
  assert.deepEqual(opened, ["images"]);
});

test("image acquisition inherits the saved cache after a temporary configuration", async () => {
  const calls = [], saved = "/saved/cache", temporary = "/temporary/cache";
  const manager = imageGenerator(async (route, options) => {
    const body = options ? JSON.parse(options.body) : undefined;
    if (body) calls.push([route, body]);
    if (route === "/api/status") return imageState();
    if (route.endsWith("catalog")) return { image_profiles: [] };
    if (route === "/api/images/resolve") return imageRecipePreview(saved);
    if (route === "/api/images/load") return imageRecipePreview(Object.hasOwn(body.overrides, "cache_dir") ? body.overrides.cache_dir : saved);
    if (route === "/api/presets/inspect") return { availability: "downloaded" };
    if (route === "/api/presets/download") return { id: "cached-download", state: "succeeded" };
    throw new Error(`Unexpected route: ${route}`);
  });
  manager.observe(imageState()); manager.preview = imageRecipePreview(saved);
  manager.fill(manager.preview, { profile: "stock-image", preset: "stock", overrides: { cache_dir: temporary } });
  await manager.configure();
  assert.equal(manager.error, "");
  assert.equal(manager.preview.requested.settings.cache_dir, temporary);
  assert.equal(manager.formDraft.get(["overrides", "cache_dir"], true), saved);
  manager.formDraft.set(["overrides", "cache_dir"], undefined);
  await manager.inspectPreset();
  assert.deepEqual(calls.at(-1), ["/api/presets/inspect", { preset: "stock", profile: "stock-image", cache_dir: saved }]);
  await manager.downloadPreset();
  assert.deepEqual(calls.at(-1), ["/api/presets/download", { preset: "stock", profile: "stock-image", cache_dir: saved }]);
  await manager.configure();
  assert.equal(manager.error, "");
  assert.deepEqual(calls.filter(([route]) => route === "/api/images/load").at(-1)[1],
    { profile: "stock-image", preset: "stock", overrides: {} });
  assert.equal(manager.preview.requested.settings.cache_dir, saved);
});

test("image availability belongs to the inspected cache, including inherited and automatic choices", async () => {
  const saved = "/saved/cache";
  const manager = imageGenerator(async (route, options) => {
    assert.equal(route, "/api/presets/inspect");
    return { availability: JSON.parse(options.body).cache_dir === saved ? "downloaded" : "missing" };
  });
  manager.preview = imageRecipePreview(saved);
  manager.fill(manager.preview, { profile: "stock-image", overrides: {} });
  await manager.inspectPreset();
  assert.equal(manager.acquisitionStatus, "Model files are available");
  manager.formDraft.set(["overrides", "max_steps"], 2);
  assert.equal(manager.acquisitionStatus, "Model files are available", "generation settings do not change cache availability");
  manager.formDraft.set(["overrides", "cache_dir"], "/empty/cache");
  assert.equal(manager.acquisitionStatus, "Cached availability unchecked");
  await manager.inspectPreset();
  assert.equal(manager.acquisitionStatus, "Required files are not all cached");
  manager.formDraft.set(["overrides", "cache_dir"], null);
  assert.equal(manager.acquisitionStatus, "Cached availability unchecked");
  await manager.inspectPreset();
  assert.equal(manager.acquisitionStatus, "Required files are not all cached");
  manager.formDraft.set(["overrides", "cache_dir"], undefined);
  assert.equal(manager.acquisitionStatus, "Cached availability unchecked");
  await manager.inspectPreset();
  assert.equal(manager.acquisitionStatus, "Model files are available");
});

test("image inheritance retains a temporary local source over saved recipe preferences", async () => {
  const manager = imageGenerator(async (route, options) => {
    if (route === "/api/status") return imageState();
    if (route.endsWith("catalog")) return { image_profiles: [] };
    const body = JSON.parse(options.body);
    // The saved recipe uses 5 steps. Explicit local selection resets to 100;
    // temporary overrides can configure 2 without rewriting either default.
    const steps = body.overrides?.max_steps ?? (body.preset === null ? 100 : 5);
    return { profile: "local-image", requested: { settings: { max_steps: steps } },
      form_values: { profile: "local-image", overrides: { max_steps: steps } } };
  });
  manager.observe(imageState()); manager.preview = { profile: "local-image" };
  manager.formDraft.values = { profile: "local-image", preset: null, overrides: { max_steps: 2 } };
  await manager.configure();
  assert.equal(manager.error, "");
  assert.equal(manager.formDraft.get(["overrides", "max_steps"]), 2);
  manager.formDraft.set(["overrides", "max_steps"], undefined);
  assert.equal(manager.formDraft.get(["overrides", "max_steps"], true), 100);
  assert.equal(manager.formDraft.value().preset, null);
});

test("a queued image reports waiting and cancellation aborts its own HTTP request", async () => {
  let signal;
  const manager = imageGenerator((_path, options) => new Promise((_resolve, reject) => {
    signal = options.signal;
    signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
  }));
  manager.observe({ ...imageState({ id: "previous", state: "succeeded" }), state: "ready",
    scheduler: { active: true, waiting: 0 } });
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "2" });
  const pending = manager.generate();
  assert.equal(manager.progress, "Waiting for its turn");
  assert.equal(manager.canCancel, true);
  await manager.cancel();
  await pending;
  assert.equal(signal.aborted, true);
  assert.equal(manager.error, "Cancellation requested.");
  assert.equal(manager.pending, "");
  assert.equal(manager.canCancel, false);
});

test("model management waits for image FIFO tickets before the image worker starts", () => {
  const manager = modelManager(async () => ({}));
  manager.observe({ state: "released", ready: false, instance_requests: 0,
    image_generation: { busy: false }, scheduler: { active: false, waiting: 1 } });
  assert.equal(manager.modelBusy, true);
  manager.observe({ state: "released", ready: false, instance_requests: 0,
    image_generation: { busy: false }, scheduler: { active: false, waiting: 0 } });
  assert.equal(manager.modelBusy, false);
});

test("queued image cancellation keeps another client's active job untouched", async () => {
  for (const state of ["running", "cancelling"]) {
    let signal, clock = 0;
    const calls = [];
    const manager = imageGenerator((path, options) => {
      calls.push(path);
      if (path.endsWith("/cancel")) return Promise.resolve({ state: "cancelling" });
      signal = options.signal;
      return new Promise((_resolve, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
      });
    }, () => ++clock);
    manager.observe({ ...imageState(), state: "ready", scheduler: { active: true, waiting: 1 } });
    Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "2" });
    const pending = manager.generate();
    manager.observe({ ...imageState({ id: "other-client", state }, true), state: "released",
      scheduler: { active: true, waiting: 1 } });
    await manager.cancel();
    const abortedOwnRequest = signal.aborted;
    manager.abortPending?.(); // Release the stub even when the regression fails.
    await pending;
    assert.equal(abortedOwnRequest, true, state);
    assert.equal(manager.error, "Cancellation requested.");
    assert.equal(manager.canGenerate, false, "another client's active worker still holds generation controls");
    assert.equal(manager.canCancel, false, "an already requested local cancellation cannot become a global cancellation");
    await manager.cancel();
    assert.deepEqual(calls, ["/api/openai/v1/images/generations"]);
    assert.equal(manager.image.job.id, "other-client");
    assert.equal(manager.image.job.state, state);
    manager.observe(imageState()); // Missing scheduler state does not certify idle.
    manager.observe(imageState({ id: "other-client", state }, true));
    assert.equal(manager.canCancel, false);
    // Text may remain active after the image worker releases. A new queued
    // request must still expose cancellation of its own HTTP owner.
    manager.observe({ ...imageState(), state: "ready", scheduler: { active: true, waiting: 0 } });
    const next = manager.generate();
    assert.equal(manager.canCancel, true);
    await manager.cancel(); await next;
    assert.deepEqual(calls, ["/api/openai/v1/images/generations", "/api/openai/v1/images/generations"]);
    // Once an idle snapshot has ended the local abort intent, ordinary
    // reconnected-dashboard cancellation is available for a later job.
    manager.observe({ ...imageState(), scheduler: { active: false, waiting: 0 } }, clock + 1);
    manager.observe(imageState({ id: "later-job", state: "running" }, true));
    assert.equal(manager.canCancel, true);
  }
});

test("an idle poll started before local abort cannot enable cancellation of another client's job", async () => {
  const calls = [], oldIdle = deferred(); let clock = 20;
  const manager = imageGenerator((path, options) => {
    calls.push(path);
    if (path.endsWith("/cancel")) return Promise.resolve({ state: "cancelling" });
    return new Promise((_resolve, reject) => {
      options.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
    });
  }, () => clock);
  const idle = { ...imageState(), scheduler: { active: false, waiting: 0 } };
  const other = { ...imageState({ id: "other-client", state: "running" }, true), scheduler: { active: true, waiting: 0 } };
  manager.observe(idle, 0);
  // The network poll has started and sampled idle, but its response is held.
  const oldDelivery = oldIdle.promise.then(snapshot => manager.observe(snapshot, 10));
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "2" });
  const pending = manager.generate();
  await manager.cancel(); await pending;
  assert.equal(manager.error, "Cancellation requested.");
  oldIdle.resolve(idle); await oldDelivery;
  manager.observe(other, 30);
  await manager.cancel();
  assert.deepEqual(calls, ["/api/openai/v1/images/generations"], "the late idle response must not turn a repeated click into another client's cancellation");
  for (const startedAt of [undefined, null, NaN, Infinity, 10, 20]) {
    manager.observe(idle, startedAt);
    manager.observe(other, 30);
    assert.equal(manager.canCancel, false, `unproven or non-newer idle observation: ${startedAt}`);
  }
  clock = 40;
  manager.observe(idle, clock);
  manager.observe(other, 41);
  assert.equal(manager.canCancel, true, "a poll started after the local abort can certify idle");
  await manager.cancel();
  assert.deepEqual(calls, ["/api/openai/v1/images/generations", "/api/images/other-client/cancel"]);
});

test("an invalid new image attempt cannot clear a prior local abort intent", async () => {
  const calls = [];
  const manager = imageGenerator((path, options) => {
    calls.push(path);
    if (path.endsWith("/cancel")) return Promise.resolve({ state: "cancelling" });
    return new Promise((_resolve, reject) => {
      options.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
    });
  }, () => 20);
  const idle = { ...imageState(), scheduler: { active: false, waiting: 0 } };
  manager.observe(idle, 0);
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "2" });
  const pending = manager.generate();
  await manager.cancel(); await pending;
  manager.observe(idle); // Unknown freshness cannot end the prior abort intent.
  manager.steps = "1";
  await manager.generate();
  assert.match(manager.error, /Steps/);
  assert.deepEqual(calls, ["/api/openai/v1/images/generations"], "the invalid attempt issued no new request");
  manager.observe({ ...imageState({ id: "other-client", state: "running" }, true), scheduler: { active: true, waiting: 0 } }, 30);
  await manager.cancel();
  assert.deepEqual(calls, ["/api/openai/v1/images/generations"], "an invalid attempt must not grant cancellation of another client's job");
});

test("invalid image edits keep the existing PNG without sending a request", async () => {
  let calls = 0;
  const manager = imageGenerator(async () => { ++calls; });
  const next = imageState(); next.image_generation.configuration.max_steps = 100;
  manager.observe(next);
  const previous = { data: [{ b64_json: "saved-png" }], size: "64x32", clumsy: { seed: "1", steps: 2, request_id: "previous" } };
  Object.assign(manager, { prompt: "A red cube.", width: "64", height: "32", steps: "101", result: previous });
  await manager.generate();
  assert.equal(calls, 0);
  assert.match(manager.error, /Steps/);
  assert.equal(manager.result, previous);
  assert.equal(manager.resultSource, "data:image/png;base64,saved-png");
});

function speechProfile(profile) {
  const settings = { source: `/models/${profile}`, model: profile, device: "cpu", max_text_bytes: 16384 };
  return { profile, profile_directory: `/profiles/speech/${profile}`, requested: { settings },
    form_values: { profile, overrides: settings } };
}
function speechState(profile = "zeta") {
  const resolved = speechProfile(profile);
  return { state: "idle", scheduler: { active: false, waiting: 0 }, audio_speech: {
    enabled: true, busy: false, profile, profile_directory: resolved.profile_directory,
    configuration: resolved.requested.settings,
    capabilities: { voice_design: true, voices: [], identity: { source: profile, revision: "base" },
      designer_identity: { source: "designer", revision: "design" } }
  } };
}
function speechManager(resolve = async profile => speechProfile(profile)) {
  const manager = createSpeechGenerator(async (path, options) => {
    if (path === "/api/speech/profiles") return { profiles: [{ profile: "alpha" }, { profile: "zeta" }] };
    if (path === "/api/speech/resolve") return resolve(JSON.parse(options.body).profile);
    if (path === "/api/speech/voices") return { voices: [] };
    if (path === "/api/speech/configuration" || path === "/api/status") return speechState();
    throw new Error(`Unexpected speech request: ${path}`);
  });
  manager.schemas = { speech: { type: "object" } };
  manager.openPlayground = () => {};
  return manager;
}
const settleSpeech = () => new Promise(resolve => setImmediate(resolve));

test("reapplying identical speech settings invalidates the server-retained preview in the UI", async () => {
  const manager = speechManager();
  manager.observe(speechState());
  await settleSpeech();
  const url = URL.createObjectURL(new Blob(["preview"]));
  try {
    manager.designed = { previewId: "accepted-preview", url };
    assert.equal(manager.canSaveVoice, true);
    await manager.configure();
    assert.equal(manager.error, "");
    assert.equal(manager.canSaveVoice, false, "successful configuration expires the server preview even with identical settings");
    assert.equal(manager.designed?.previewId, undefined);
  } finally { URL.revokeObjectURL(url); }
});

test("initial speech editor adopts the active profile for either catalog/status order", async t => {
  for (const order of ["status first", "catalog resolved first", "catalog resolving first"]) {
    await t.test(order, async () => {
      const waiting = deferred();
      const manager = speechManager(profile => profile === "alpha" && order === "catalog resolving first"
        ? waiting.promise : speechProfile(profile));
      if (order === "status first") {
        manager.observe(speechState());
        await manager.refreshProfiles();
      } else {
        const loading = manager.refreshProfiles();
        await settleSpeech();
        assert.equal(manager.profile, "alpha");
        manager.observe(speechState());
        waiting.resolve(speechProfile("alpha"));
        await loading;
      }
      await settleSpeech();
      assert.equal(manager.profileChoice, "zeta");
      assert.equal(manager.preview.profile, "zeta");
      assert.deepEqual(manager.formDraft.value(), { profile: "zeta", overrides: {} },
        "resolved native settings stay inherited instead of becoming browser overrides");
    });
  }
});

test("initial active speech status preserves an explicit profile selection", async () => {
  const manager = speechManager();
  await manager.refreshProfiles();
  manager.profileChoice = "alpha";
  manager.chooseProfile();
  await settleSpeech();
  manager.observe(speechState());
  await settleSpeech();
  assert.equal(manager.profileChoice, "alpha");
  assert.equal(manager.preview.profile, "alpha");
});
