"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const { modelManager, imageGenerator, speechGenerator } = require("../src/server/manager.js");
const { SchemaDraft } = require("../src/server/schema-form.js");
const { SourceSuggestions, sourceSearchKey } = require("../src/server/source-picker.js");

const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };

test("source typing debounces to one bounded request", async () => {
  const calls = [], search = new SourceSuggestions(async (query, signal) => {
    calls.push({query, signal}); return {items: Array.from({length: 25}, (_, index) => ({value: `owner/model-${index}`}))};
  }, () => {}, {limit: 8});
  search.schedule("Qw"); await pause(80); search.schedule("Qwen"); await pause(250);
  assert.equal(calls.length, 0); await pause(90);
  assert.equal(calls.length, 1); assert.equal(calls[0].query, "Qwen");
  assert.equal(search.items.length, 8); assert.equal(search.searching, false); search.cancel();
});

test("obsolete source responses cannot replace the newer query", async () => {
  const a = deferred(), b = deferred(), signals = [];
  const search = new SourceSuggestions((query, signal) => { signals.push(signal); return query === "first" ? a.promise : b.promise; });
  const first = search.search("first"); search.cancel(); assert.equal(signals[0].aborted, true);
  const second = search.search("second"); b.resolve({items: [{value: "owner/second"}]}); await second;
  a.resolve({items: [{value: "owner/first"}]}); await first;
  assert.deepEqual(search.items, [{value: "owner/second"}]); search.reset(); assert.deepEqual(search.items, []);
});

test("short queries and IME composition do not send requests", async () => {
  const calls = [], search = new SourceSuggestions(async query => { calls.push(query); return []; }, () => {}, {minLength: 2});
  search.schedule("Q"); assert.equal(search.timer, null);
  search.composing = true; search.schedule("Qwen"); assert.equal(search.timer, null);
  search.composing = false; search.schedule("Qwen"); assert.notEqual(search.timer, null);
  search.cancel(); await pause(330); assert.deepEqual(calls, []);
});

test("Hub cooldown does not prevent local and alias suggestions", async () => {
  const calls = [], search = new SourceSuggestions(async query => {
    calls.push(query); if (!query.startsWith("@")) throw Object.assign(new Error("Wait before searching."), {status: 429, retry_after_seconds: 60});
    return [{value: "@saved"}];
  }, () => {}, {cooldownKey: query => sourceSearchKey(query)});
  await search.search("Qwen"); search.schedule("Qwen3"); assert.equal(search.timer, null); assert.match(search.message, /temporarily limited/);
  search.schedule("@saved", true); await pause(0); assert.deepEqual(search.items, [{value: "@saved"}]); assert.deepEqual(calls, ["Qwen", "@saved"]);
});

test("source completion keeps explicit Hub and server scopes", async () => {
  const calls = [], manager = modelManager(async (url, options) => { calls.push({url, signal: options.signal}); return {items: []}; });
  const controller = new AbortController(); await manager.complete("/models/q", "local", controller.signal);
  await manager.complete("owner/model/weights", "hub", controller.signal, "revision/a");
  assert.equal(calls[0].url, "/api/sources/complete?q=%2Fmodels%2Fq&scope=local");
  assert.equal(calls[1].url, "/api/sources/complete?q=owner%2Fmodel%2Fweights&scope=hub&revision=revision%2Fa");
  assert.equal(calls[0].signal, controller.signal);
});

function sourcePickerManager(t, request) {
  const previous = global.SourcePicker;
  global.SourcePicker = class { constructor(input, load, options) { Object.assign(this, { input, load, options }); } };
  t.after(() => { if (previous === undefined) delete global.SourcePicker; else global.SourcePicker = previous; });
  const manager = modelManager(request);
  manager.schemas = { text: { type: "object" } };
  manager.$refs = { sourceInput: {}, adapterInput: {}, modelInput: { value: "", addEventListener() {} } };
  manager.mountSourceControls();
  return manager;
}

test("Text model URL completion keeps its revision through resolve and acquisition", async t => {
  const calls = [], manager = sourcePickerManager(t, async (path, options) => {
    const body = options?.body && JSON.parse(options.body); calls.push({ path, body });
    return path === "/api/models/resolve" ? { form_values: body, requested: {} } : { availability: "available" };
  });
  const hint = { value: "owner/repo/nested/model.gguf", source: "owner/repo", file: "nested/model.gguf", subfolder: null, revision: "release", kind: "file" };
  manager.$refs.modelInput.value = hint.value; manager.modelPicker.options.onSelect(hint); await pause(0);
  assert.deepEqual(calls[0], { path: "/api/models/resolve", body: { model: hint.value, overrides: { revision: "release" } } });
  assert.deepEqual(calls.find(call => call.path === "/api/models/inspect").body, { model: hint.value, revision: "release", subfolder: "", offline: false });
  assert.equal(manager.loadRequest().overrides.revision, "release");
});

test("Text model folder browsing retains revision and clears it on an unrelated source", async t => {
  const calls = [], manager = sourcePickerManager(t, async path => { calls.push(path); return { items: [] }; });
  const hint = { value: "owner/repo/text/", source: "owner/repo", subfolder: "text", revision: "release", kind: "directory" };
  manager.$refs.modelInput.value = hint.value; manager.modelPicker.options.onSelect(hint);
  manager.modelPicker.options.onInput?.("owner/repo/text/model");
  await manager.modelPicker.load("owner/repo/text/model", new AbortController().signal);
  assert.match(calls[0], /&revision=release$/);
  manager.modelPicker.options.onInput?.("other/model");
  await manager.modelPicker.load("other/model", new AbortController().signal);
  assert.equal(calls[1], "/api/sources/complete?q=other%2Fmodel&scope=all");
});

test("Text model selection preserves saved sources, folder roots and Library alias ownership", async t => {
  const manager = sourcePickerManager(t, async () => ({ items: [] })), selected = [];
  manager.selectSource = source => { selected.push(source); };
  for (const [hint, expected] of [
    [{ value: "owner/repo", saved_source: { id: "owner/repo", revision: "saved", subfolder: "text" } }, { id: "owner/repo", revision: "saved", subfolder: "text" }],
    [{ value: "owner/repo/text/", source: "owner/repo", subfolder: "text", revision: "release", kind: "directory" }, { id: "owner/repo", revision: "release", subfolder: "text" }],
    [{ value: "@text", source: "owner/repo", subfolder: "text", revision: "pinned", kind: "alias" }, { id: "@text" }]
  ]) {
    manager.$refs.modelInput.value = hint.value; manager.modelPicker.options.onSelect(hint);
    if (hint.kind === "directory") manager.useTypedModel();
    assert.deepEqual(selected.pop(), expected);
  }
});

test("adapter URLs omit untouched revision while explicit conflicts reach the owner", async t => {
  const calls = [], manager = sourcePickerManager(t, async (path, options) => {
    const body = options?.body && JSON.parse(options.body); calls.push({ path, body });
    if (body?.adapter_revision === "main") throw new Error("adapter revision conflicts with the URL revision");
    return { form_values: body, requested: {} };
  });
  manager.draft.model = "owner/base"; manager.formDraft = new SchemaDraft({ type: "object" }, { model: manager.draft.model, overrides: {} });
  manager.attachAdapter = true; manager.adapterInput = "https://huggingface.co/owner/adapter/tree/release/peft"; manager.editAdapter();
  assert.equal(manager.loadRequest().adapter_revision, undefined);
  assert.equal(manager.acquisitionRequest().adapter_revision, undefined);
  await manager.resolveDraft();
  assert.equal(calls[0].body.adapter, manager.adapterInput); assert.equal(calls[0].body.adapter_revision, undefined);
  manager.adapterRevision = "main"; manager.adapterRevisionTouched = true; manager.editAdapter();
  await manager.resolveDraft();
  assert.equal(calls.at(-1).body.adapter_revision, "main"); assert.match(manager.error, /conflicts with the URL revision/);
});

test("adapter folder suggestions preserve automatic revision without overriding an explicit one", async t => {
  const calls = [], manager = sourcePickerManager(t, async path => { calls.push(path); return { items: [] }; });
  manager.draft.model = "owner/base"; manager.formDraft = new SchemaDraft({ type: "object" }, { overrides: {} }); manager.attachAdapter = true;
  const hint = { value: "owner/adapter/peft/", source: "owner/adapter", subfolder: "peft", revision: "release", kind: "directory" };
  manager.adapterInput = hint.value; manager.adapterPicker.options.onSelect(hint);
  assert.equal(manager.loadRequest().adapter_revision, "release");
  manager.adapterInput += "adapter"; manager.editAdapterSource?.();
  await manager.adapterPicker.load(manager.adapterInput, new AbortController().signal); assert.match(calls[0], /&revision=release$/);
  manager.adapterInput = "other/adapter"; manager.editAdapterSource?.(); assert.equal(manager.adapterRevision, "");
  manager.adapterRevision = "saved"; manager.adapterRevisionTouched = true; manager.adapterPicker.options.onSelect(hint);
  assert.equal(manager.loadRequest().adapter_revision, "saved");
});

test("running state stays distinct from a different selected source", () => {
  const manager = modelManager(async () => ({ profiles: [] }));
  manager.draft.model = "owner/b"; manager.formDraft = new SchemaDraft({ type: "object" }, {}, { overrides: { device: "cpu", max_seq_len: 8192 } });
  manager.connected = true; manager.status = { ready: true, state: "ready", model: "owner/a", device: "cuda(0)", configuration: { requested: { settings: { source: { id: "owner/a" } } } } };
  assert.equal(manager.runningName, "owner/a"); assert.equal(manager.runningState, "Ready"); assert.equal(manager.runningDevice, "cuda(0)");
  assert.equal(manager.selectedDevice, "cpu"); assert.equal(manager.selectedContext, "8,192 tokens");
  assert.equal(manager.canOpenSelectedChat, false); assert.match(manager.operationDetail, /replaces the current chat model/);
  manager.draft.model = "owner/a"; assert.equal(manager.canOpenSelectedChat, true);
  manager.status.ready = false; manager.status.state = "released";
  assert.equal(manager.canOpenSelectedChat, true); assert.match(manager.runningState, /resumes on request/);
  manager.connected = false; assert.equal(manager.canOpenSelectedChat, false); assert.match(manager.loadDisabledReason, /server connection/);
});

test("visible navigation focuses immediately and stale hidden tabs cannot override it", t => {
  const previousDocument = global.document, focused = [], callbacks = [];
  global.document = { getElementById: id => ({ focus() { focused.push(id); } }) };
  t.after(() => { if (previousDocument === undefined) delete global.document; else global.document = previousDocument; });
  const manager = modelManager(async () => ({}));
  manager.$nextTick = callback => callbacks.push(callback);
  const drain = () => { while (callbacks.length) callbacks.shift()(); };
  manager.openPlayground("chat");
  assert.deepEqual(focused, ["chat-tab"]);
  assert.equal(callbacks.length, 0);
  manager.showManagement("runtime"); drain();
  assert.deepEqual(focused, ["chat-tab"]);
  focused.length = 0;
  manager.openManagement("model"); manager.openPlayground("speech"); drain();
  assert.deepEqual(focused, ["speech-playground-tab"]);
  focused.length = 0;
  manager.openManagement("images"); manager.showManagement("runtime"); drain();
  assert.deepEqual(focused, []);
  manager.openManagement("model"); drain();
  assert.deepEqual(focused, ["model-tab"]);
});

test("same-source editor refresh keeps its form owner while new selections replace it", t => {
  const types = require("../src/server/schema-form.js"), original = types.SchemaForm;
  types.SchemaForm = class {
    constructor(element, schema, values, resolved) { this.element = element; this.draft = new SchemaDraft(schema, values, resolved); }
    setResolved(resolved) { this.draft.resolved = types.copyJson(resolved); }
    setCapabilities() {}
  };
  t.after(() => { types.SchemaForm = original; });
  for (const [create, type, ref, identity] of [
    [modelManager, "text", "schema", { model: "owner/model" }],
    [imageGenerator, "image", "imageSchema", { profile: "images" }],
    [speechGenerator, "speech", "speechSchema", { profile: "speech" }]
  ]) {
    const controller = create(async () => ({}));
    controller.schemas = { [type]: { type: "object" } }; controller.$refs = { [ref]: {} };
    if (type === "text") controller.draft.model = identity.model;
    const preview = { requested: {}, form_values: { overrides: { device: "cpu" } } };
    controller.fill(preview, { ...identity, overrides: { device: "cpu" } });
    const form = controller.form, draft = controller.formDraft;
    controller.fill(preview, { ...identity, overrides: {} }, { overrides: { device: "cuda(0)" } });
    assert.equal(controller.form, form, type);
    assert.equal(controller.formDraft, draft, type);
    assert.deepEqual(controller.formDraft.values.overrides, {}, type);
    assert.equal(controller.formDraft.get(["overrides", "device"], true), "cuda(0)", type);
    controller.formDraft = null; // selectSource/selectProfile invalidates ownership before resolving.
    controller.fill(preview, { ...identity, overrides: {} });
    assert.notEqual(controller.form, form, type);
    assert.notEqual(controller.formDraft, draft, type);
  }
});

test("selected download keeps terminal errors and retries the newest matching attempt", async () => {
  const source = { model: "owner/model", revision: "main", subfolder: "", offline: false };
  const running = { id: "attempt-1", source, state: "running", progress: { stage: "downloading", assets: [] } };
  const retry = { ...running, id: "attempt-2" }, calls = [];
  const manager = modelManager(async path => {
    calls.push(path);
    if (path === "/api/downloads") return running;
    if (path === "/api/downloads/attempt-1/retry") return retry;
    if (path === "/api/models/inspect") return { availability: "available", result: {} };
    return { profiles: [] };
  });
  manager.connected = true; manager.draft.model = source.model; manager.tab = "model";
  await manager.download();
  assert.equal(manager.operationTitle, "Downloading model files");
  assert.equal(manager.message, "");
  const failed = { ...running, state: "failed", error: "Required weights are missing." };
  manager.observe({ downloads: { jobs: [failed] } });
  assert.equal(manager.selectedDownload, undefined);
  assert.equal(manager.operationTitle, "Download failed");
  assert.equal(manager.operationDetail, failed.error);
  assert.equal(manager.canRetrySelectedDownload, true);
  assert.equal(manager.tab, "model");
  await manager.jobAction(manager.selectedDownloadJob, "retry");
  assert.equal(calls.includes("/api/downloads/attempt-1/retry"), true);
  assert.equal(manager.selectedDownloadJob.id, retry.id);
  assert.equal(manager.operationTitle, "Downloading model files");
  assert.equal(manager.canRetrySelectedDownload, false);
  manager.observe({ downloads: { jobs: [failed, { ...retry, state: "succeeded" }] } });
  assert.equal(manager.selectedDownloadJob.id, retry.id);
  assert.equal(manager.operationTitle, "Model files downloaded");
  assert.equal(manager.canRetrySelectedDownload, false);
  assert.equal(manager.message, "");
  manager.draft.model = "owner/other";
  assert.equal(manager.selectedDownloadJob, undefined);
  assert.equal(manager.canRetrySelectedDownload, false);
});

test("cancelled acquisition stays retryable only for its source and revision", () => {
  const manager = modelManager(async () => ({}));
  manager.draft.model = "owner/model";
  manager.jobs = [{ id: "cancelled", source: { model: "owner/model", revision: "main" }, state: "cancelled" }];
  assert.equal(manager.operationTitle, "Download cancelled");
  assert.match(manager.operationDetail, /Existing files are kept/);
  assert.equal(manager.canRetrySelectedDownload, true);
  manager.formDraft = new SchemaDraft({ type: "object" }, { overrides: { revision: "different" } });
  assert.equal(manager.selectedDownloadJob, undefined);
  assert.equal(manager.canRetrySelectedDownload, false);
});

function libraryManager(request) {
  const manager = modelManager(request);
  manager.$refs = {addDialog: {close() {}}};
  manager.sourceInput = "owner/checkpoint"; manager.aliasInput = "My checkpoint"; manager.aliasTouched = true;
  return manager;
}
const checkpointLocation = (revision = "main") => ({source: "owner/checkpoint", revision, subfolder: null, file: null});
const checkpointInspection = () => ({source: "owner/checkpoint", revision: "pinned-commit", requested_revision: "main", subfolder: "",
  files: [{path: "config.json", bytes: 100, kind: "config", group: "", cached: true},
    {path: "model.safetensors", bytes: 900, kind: "weights", group: "", cached: false}],
  groups: [{id: "checkpoint", label: "Root checkpoint", files: ["config.json", "model.safetensors"], entrypoint: "", entrypoint_kind: "directory", suggested: true}],
  selected_files: ["config.json", "model.safetensors"], entrypoint: "", entrypoint_kind: "directory", requires_selection: false,
  reason: "Canonical checkpoint files were selected.", total_bytes: 1000, truncated: false});

test("library review acquires nothing until selected files are submitted with a pinned revision", async () => {
  const calls = [], job = {id: "download-1", state: "running", progress: {stage: "downloading"}};
  const manager = libraryManager(async (url, options) => {
    calls.push({url, body: options?.body && JSON.parse(options.body)});
    if (url === "/api/sources/normalize") return checkpointLocation();
    if (url === "/api/library/inspect") return checkpointInspection();
    return options?.method === "POST" ? {entry: {id: "My checkpoint"}, job} : {items: []};
  });
  assert.equal(manager.addLabel, "Review files"); await manager.addSource();
  assert.deepEqual(calls, [{url: "/api/sources/normalize", body: {source: "owner/checkpoint"}}, {url: "/api/library/inspect", body: {source: "owner/checkpoint", revision: "main"}}]);
  assert.equal(manager.selectionReady, true); assert.match(manager.selectionSummary, /2 selected files/);
  await manager.addSource();
  assert.deepEqual(calls[2], {url: "/api/library", body: {alias: "My checkpoint", source: "owner/checkpoint", revision: "pinned-commit", files: ["config.json", "model.safetensors"], entrypoint: "", download: true}});
  assert.equal(manager.notification.id, job.id); assert.equal(manager.notification.title, "Downloading: My checkpoint");
  manager.jobs = [{...job, state: "failed", error: "Connection interrupted."}]; manager.updateNotification();
  assert.equal(manager.notification.title, "Download failed: My checkpoint"); assert.equal(manager.notification.detail, "Connection interrupted.");
});

test("variant groups bind an alias to the chosen file and incomplete groups cannot retain a folder binding", async () => {
  const manager = libraryManager(async url => url === "/api/sources/normalize" ? checkpointLocation() : checkpointInspection()); await manager.inspectSource();
  manager.toggleInspectedFile(manager.currentInspection.files[1], false);
  assert.equal(manager.selectionReady, false); assert.equal(manager.sourceEntrypoint, "__choose__");
  manager.selectFileGroup(manager.currentInspection.groups[0]); assert.equal(manager.selectionReady, true);
  const variants = [{path: "model-q4.gguf", bytes: 400, kind: "weights", group: "", cached: false}, {path: "model-q8.gguf", bytes: 800, kind: "weights", group: "", cached: false}];
  manager.sourceInspection = {...checkpointInspection(), files: variants, groups: variants.map(file => ({id: file.path, label: file.path, files: [file.path], entrypoint: file.path, entrypoint_kind: "file"})), selected_files: [], entrypoint: null};
  manager.selectedFiles = []; manager.sourceEntrypoint = "__choose__";
  manager.selectFileGroup(manager.currentInspection.groups[1]);
  assert.deepEqual(manager.selectedFiles, ["model-q8.gguf"]); assert.equal(manager.sourceEntrypoint, "model-q8.gguf");
  manager.fileQuery = "q4"; assert.deepEqual(manager.visibleInspectedFiles.map(file => file.path), ["model-q4.gguf"]);
  assert.deepEqual(manager.selectedFiles, ["model-q8.gguf"], "filtering does not alter the selection");
});

test("exact GGUF and server sources bypass repository review with truthful download intent", async () => {
  for (const local of [false, true]) {
    const calls = [], manager = libraryManager(async (url, options) => {
      calls.push({url, body: options?.body && JSON.parse(options.body)});
      if (url === "/api/sources/normalize") return {source: "owner/repo", revision: "release", subfolder: null, file: "model-q4.gguf"};
      return options ? {entry: {id: "chosen"}, job: null} : {items: []};
    });
    manager.sourceKind = local ? "local" : "hub"; manager.sourceInput = local ? "/models/checkpoint" : "owner/repo/model-q4.gguf";
    manager.aliasInput = "chosen"; manager.sourceRevision = "release";
    await manager.addSource();
    assert.deepEqual(calls[local ? 0 : 1], {url: "/api/library", body: {alias: "chosen", source: local ? manager.sourceInput : "owner/repo", revision: "release", ...(!local && {file: "model-q4.gguf"}), download: !local}});
    assert.equal(calls.some(call => call.url === "/api/library/inspect"), false);
  }
});

test("changing revision and cancelling an inspection rejects obsolete metadata", async () => {
  const first = deferred(), second = deferred(), calls = [];
  const manager = libraryManager((url, options) => {
    calls.push({url, body: JSON.parse(options.body), signal: options.signal});
    if (url === "/api/library/inspect") return {...checkpointInspection(), revision: "release-commit"};
    return calls.length === 1 ? first.promise : second.promise;
  });
  manager.sourceSelection = {value: "owner/checkpoint", source: "owner/checkpoint", revision: "main"};
  const pendingFirst = manager.inspectSource();
  manager.sourceRevision = "release"; manager.invalidateSourceInspection(); assert.equal(calls[0].signal.aborted, true);
  const pendingSecond = manager.inspectSource(); assert.equal(calls[1].body.revision, "release");
  second.resolve(checkpointLocation("release")); await pendingSecond;
  first.resolve(checkpointLocation()); await pendingFirst;
  assert.equal(manager.currentInspection.revision, "release-commit"); manager.closeAdd(); assert.equal(manager.currentInspection, null);
});

test("register-only selection does not start a download and current availability wins over a stale successful job", async () => {
  const posts = [], manager = libraryManager(async (url, options) => {
    if (url === "/api/sources/normalize") return checkpointLocation();
    if (url === "/api/library/inspect") return checkpointInspection();
    if (options) {posts.push(JSON.parse(options.body)); return {entry: {id: "My checkpoint"}, job: null};}
    return {items: []};
  });
  manager.downloadNow = false; await manager.addSource(); await manager.addSource();
  assert.equal(posts[0].download, false); assert.equal(manager.notification, null); assert.doesNotMatch(manager.message, /already available/);
  const entry = {availability: "incomplete", download: {id: "old", state: "succeeded"}};
  assert.equal(manager.libraryReady(entry), false); assert.equal(manager.libraryState(entry), "Incomplete");
  assert.equal(manager.libraryReady({...entry, availability: "downloaded"}), true);
});

test("canonical aliases match live model and adapter identity without changing the user's draft", () => {
  const manager = modelManager(async () => ({}));
  manager.draft.model = "@base";
  manager.formDraft = new SchemaDraft({type: "object"}, {model: "@base", overrides: {}, adapter: "@lora", adapter_revision: "main"});
  manager.canonical = {key: manager.acquisitionKey(), requested: {settings: {source: {id: "/cache/base", revision: "main", subfolder: ""}}, adapter: "/cache/lora", adapter_revision: "main"}};
  manager.status = {configuration: {requested: manager.canonical.requested}};
  assert.equal(manager.sameSource, true); assert.equal(manager.matchesAcquisition(manager.liveAcquisition), true);
  assert.equal(manager.acquisitionRequest().model, "@base"); assert.equal(manager.acquisitionRequest().adapter, "@lora");
  manager.formDraft.set(["adapter"], "@other"); assert.equal(manager.sameSource, false); assert.equal(manager.matchesAcquisition(manager.liveAcquisition), false);
  manager.formDraft.set(["adapter"], "@lora"); manager.formDraft.set(["overrides", "revision"], "different");
  assert.equal(manager.sameSource, false, "an old resolution cannot match a changed acquisition");
});

test("the adapter checkbox includes or removes the source and its revision together", () => {
  const manager = modelManager(async () => ({})); manager.draft.model = "base";
  manager.formDraft = new SchemaDraft({type: "object"}, {model: "base", overrides: {device: "cpu"}});
  manager.adapterInput = "@lora"; manager.adapterRevision = "release"; manager.toggleAdapter({target: {checked: true}});
  assert.deepEqual(manager.loadRequest(), {model: "base", overrides: {device: "cpu"}, adapter: "@lora", adapter_revision: "release"});
  manager.toggleAdapter({target: {checked: false}}); assert.deepEqual(manager.loadRequest(), {model: "base", overrides: {device: "cpu"}});
  manager.adapterInput = ""; manager.toggleAdapter({target: {checked: true}}); assert.throws(() => manager.loadRequest(), /Choose a PEFT LoRA adapter source/);
});

test("task and format search use discovery data and speech choices write the declared source field", async () => {
  const role = {id: "design", label: "Designer", description: "Reusable voice", source_field: "designer_source", requires: ["base"], examples: ["owner/designer"]};
  const family = {id: "future-family", label: "Future speech", model_type: null, architectures: [], tasks: ["speech"], roles: [role], requirements: [], examples: ["owner/base"]};
  const discovery = {families: [family], quantization_formats: [{id: "owner-grid", name: "wire", label: "Owner FP8", grid_policy: "Row32", gguf_import: false, required_feature: null}]};
  const manager = modelManager(async () => ({})); manager.discovery = discovery; manager.showFamilies("speech"); manager.familyQuery = "owner/base";
  assert.equal(manager.filteredFamilies.length, 1); manager.familyTask = "text"; assert.equal(manager.filteredFamilies.length, 0);
  manager.formatQuery = "row32"; assert.equal(manager.filteredFormats[0].id, "owner-grid");
  const speech = speechGenerator(async () => {throw new Error("Choosing a source must not load a model.");}); speech.discovery = discovery;
  speech.formDraft = new SchemaDraft({type: "object"}, {profile: "voice", overrides: {source: "@base"}}); speech.openSettings = () => {};
  await speech.useRoleSource(speech.sourceRoles[0], "@designer");
  assert.deepEqual(speech.formDraft.values.overrides, {source: "@base", designer_source: "@designer"}); assert.equal(speech.profileTouched, true);
});

test("pending Library additions keep their dialog source until the mutation finishes", () => {
  const manager = libraryManager(async () => ({})), opened = [], scheduled = [];
  manager.$refs.addDialog.showModal = () => opened.push(manager.sourceInput);
  manager.$nextTick = callback => scheduled.push(callback);
  manager.pending = "library";
  manager.showAdd(); manager.addExample("owner/next-model");
  assert.equal(manager.sourceInput, "owner/checkpoint"); assert.equal(manager.aliasInput, "My checkpoint");
  assert.equal(scheduled.length, 0);
  manager.pending = ""; manager.addExample("owner/next-model");
  while (scheduled.length) scheduled.shift()();
  assert.deepEqual(opened, ["owner/next-model"]); assert.equal(manager.aliasInput, "next-model");
});

test("a Library source shortcut cannot replace a draft while text defaults are saving", async () => {
  const saved = deferred();
  const previewFor = model => ({profile_directory: `/profiles/${model}`, requested: {settings: {source: {id: model, revision: "main", subfolder: ""}}},
    form_values: {model, overrides: {device: "cpu"}, generation: {temperature: 0.4, top_p: 0.8}}});
  const manager = modelManager(async (url, options) => {
    if (url === "/api/models/defaults") return saved.promise;
    if (url === "/api/models/resolve") return previewFor(JSON.parse(options.body).model);
    if (url === "/api/models/inspect") return {availability: "available"};
    if (url === "/api/models/catalog") return {profiles: []};
    throw new Error(`Unexpected request: ${url}`);
  });
  manager.schemas = {text: {type: "object"}}; manager.connected = true; manager.draft.model = "owner/current";
  manager.preview = previewFor(manager.draft.model); manager.fill(manager.preview);
  const saving = manager.saveDefaults(); assert.equal(manager.pending, "save");
  manager.useLibrary({id: "next", availability: "local"}, "text"); await pause(0);
  const during = manager.draft.model;
  saved.resolve(previewFor("owner/current")); await saving;
  assert.equal(during, "owner/current", "a pending save owns its source draft");
  assert.equal(manager.draft.model, "owner/current");
  assert.equal(manager.preview.requested.settings.source.id, "owner/current");
  assert.equal(manager.canonicalAcquisition().model, "owner/current");
  manager.useLibrary({id: "next", availability: "local"}, "text"); await pause(0);
  assert.equal(manager.draft.model, "@next", "the shortcut works once the pending action finishes");
});

test("speech role shortcuts leave drafts owned by pending save and configure actions", async t => {
  for (const operation of ["saveDefaults", "configure"]) await t.test(operation, async () => {
    const held = deferred(), role = {label: "Designer", source_field: "designer_source"};
    const body = {profile: "voice", overrides: {source: "@base", designer_source: "@prior"}};
    const preview = {profile_directory: "/profiles/voice", requested: {settings: {...body.overrides}}, form_values: body};
    const status = {state: "idle", audio_speech: {enabled: true, busy: false, profile: "voice", configuration: {model: "voice", device: "cpu"}}};
    const mutation = operation === "saveDefaults" ? "/api/speech/defaults" : "/api/speech/configuration";
    const speech = speechGenerator(async url => {
      if (url === mutation) return held.promise;
      if (url === "/api/speech/resolve") return preview;
      if (url === "/api/status") return status;
      throw new Error(`Unexpected request: ${url}`);
    });
    speech.schemas = {speech: {type: "object"}}; speech.connected = true; speech.status = status; speech.speech = status.audio_speech;
    speech.profile = "voice"; speech.preview = preview; speech.fill(preview, body);
    speech.refreshProfiles = async () => {}; speech.refreshVoices = async () => {}; speech.openSettings = () => {}; speech.openPlayground = () => {};
    const pending = speech[operation](); assert.equal(speech.busy, true);
    await speech.useRoleSource(role, "@next-designer");
    const during = speech.formDraft.get(["overrides", "designer_source"]);
    held.resolve(operation === "saveDefaults" ? preview : {}); await pending;
    assert.equal(during, "@prior", "the busy editor cannot accept a role shortcut");
    assert.equal(speech.formDraft.get(["overrides", "designer_source"], true), "@prior");
    await speech.useRoleSource(role, "@next-designer");
    assert.equal(speech.formDraft.get(["overrides", "designer_source"]), "@next-designer");
  });
});

test("inspected folder additions retain the reviewed subfolder with their pinned file selection", async () => {
  const calls = [], inspection = checkpointInspection();
  inspection.subfolder = "encoder"; inspection.entrypoint = "encoder";
  inspection.files = inspection.files.map(file => ({...file, path: `encoder/${file.path}`, group: "encoder"}));
  inspection.selected_files = inspection.files.map(file => file.path);
  inspection.groups = [{id: "encoder", label: "Encoder checkpoint", files: inspection.selected_files, entrypoint: "encoder", entrypoint_kind: "directory"}];
  const manager = libraryManager(async (url, options) => {
    calls.push({url, body: options?.body && JSON.parse(options.body)});
    if (url === "/api/sources/normalize") return {...checkpointLocation(), subfolder: "encoder"};
    if (url === "/api/library/inspect") return inspection;
    return options?.method === "POST" ? {entry: {id: "encoder"}, job: null} : {items: []};
  });
  manager.sourceInput = "owner/checkpoint/encoder/";
  manager.sourceSelection = {value: manager.sourceInput, source: "owner/checkpoint", subfolder: "encoder"};
  manager.aliasInput = "encoder";
  await manager.addSource(); await manager.addSource();
  assert.deepEqual(calls[0].body, {source: "owner/checkpoint/encoder/"});
  assert.deepEqual(calls[1].body, {source: "owner/checkpoint", revision: "main", subfolder: "encoder"});
  assert.deepEqual(calls[2].body, {alias: "encoder", source: "owner/checkpoint", revision: "pinned-commit", subfolder: "encoder",
    files: ["encoder/config.json", "encoder/model.safetensors"], entrypoint: "encoder", download: true});
});

test("pasted Hub file URLs use server normalization and preserve their embedded revision", async () => {
  const calls = [], url = "https://huggingface.co/owner/repo/blob/release/model-q4.gguf?download=true";
  const source = "https://hf.co/models/owner/repo";
  const manager = libraryManager(async (path, options) => {
    const body = options?.body && JSON.parse(options.body); calls.push({path, body});
    if (path === "/api/sources/normalize") return {source, revision: "release", subfolder: "", file: "model-q4.gguf"};
    if (path === "/api/library/inspect") throw new Error("An exact GGUF should skip the chooser.");
    return options ? {entry: {id: "My checkpoint"}, job: null} : {items: []};
  });
  manager.sourceInput = url; manager.aliasTouched = false; await manager.addSource();
  assert.deepEqual(calls[0], {path: "/api/sources/normalize", body: {source: url}});
  assert.deepEqual(calls[1].body, {alias: "model-q4.gguf", source, revision: "release", subfolder: "", file: "model-q4.gguf", download: true});
  assert.equal(manager.sourceRevision, "release");
  manager.selectSourceHint({value: "owner/other/folder/", source: "owner/other", revision: "refs/pr/7", subfolder: "folder"});
  assert.deepEqual(manager.sourceBody(), {source: "owner/other", revision: "refs/pr/7", subfolder: "folder"});
});

test("a rejected URL conflict stays visible without starting an acquisition", async () => {
  const calls = [], manager = libraryManager(async path => {calls.push(path); throw new Error("URL revision conflicts with explicit revision.");});
  manager.sourceInput = "https://huggingface.co/owner/repo/tree/release"; manager.sourceRevision = "main";
  await manager.addSource();
  assert.deepEqual(calls, ["/api/sources/normalize"]); assert.match(manager.addError, /conflicts/); assert.equal(manager.pending, "");
});

test("asset collections retain an explicit root and selected files without choosing a model entrypoint", async () => {
  const bodies = [], files = [{path:"vae/model.safetensors",bytes:20,kind:"weights"},{path:"custom-00001-of-00002.gguf",bytes:30,kind:"weights"}];
  const manager = libraryManager(async (path, options) => {
    if (path === "/api/sources/normalize") return checkpointLocation();
    if (path === "/api/library/inspect") return {...checkpointInspection(), files, groups: [], entrypoint: null, selected_files: [], requires_selection: true};
    if (options) { bodies.push(JSON.parse(options.body)); return {entry: {id: "My checkpoint"}, job: null}; }
    return {items: []};
  });
  manager.sourceBinding = "directory"; await manager.addSource();
  for (const file of files) manager.toggleInspectedFile(file, true);
  assert.equal(manager.sourceEntrypoint, ""); assert.equal(manager.selectionReady, true);
  await manager.addSource();
  assert.deepEqual(bodies[0], {alias:"My checkpoint",source:"owner/checkpoint",revision:"pinned-commit",files:files.map(file=>file.path),entrypoint:"",download:true,kind:"directory"});
  assert.match(manager.libraryAliasHint({id:"image-assets",asset_type:"assets"}), /@image-assets\/path\/to\/file/);
});

function encodingFixture() {
  return {enabled:true,container:"safetensors",formats:[
    {id:"q8_0",label:"Q8_0",available:true,default_tiers:null},
    {id:"iq4_xs",label:"IQ4_XS",available:true,default_tiers:["iq4_xs","q5_k","q6_k"]},
    {id:"q4_k",label:"Q4_K",available:true,default_tiers:["q4_k","q5_k","q6_k"]},
    {id:"q5_k",label:"Q5_K",available:true,default_tiers:["q5_k","q6_k","q8_0"]},
    {id:"q6_k",label:"Q6_K",available:true,default_tiers:["q6_k","q8_0","q8_0"]}
  ],presets:[{id:"uniform",label:"Uniform"},{id:"balanced",label:"Balanced",description:"Progressive depth thirds"}]};
}
function libraryDialogs(manager) {
  manager.$nextTick = callback => callback();
  for (const key of ["exportDialog","exportDetailDialog","removeDialog","restoreDialog"]) manager.$refs[key] = {
    open:false, showModal() {this.open=true;}, close() {this.open=false;}
  };
  manager.encoding = encodingFixture();
  return manager;
}

test("without direct encoders the Library offers an unchanged copy and reports it as copying", async () => {
  const discovery = encodingFixture();
  for (const format of discovery.formats) format.available = false;
  const manager = libraryDialogs(libraryManager(async path => {
    if (path === "/api/library/encoding") return discovery;
    if (path === "/api/library/exports") return { job: { id: "copy", state: "running", encoding: null } };
    return { items: [] };
  }));
  await manager.refreshEncoding();
  manager.showExport({ id: "base", availability: "local" });
  assert.equal(manager.exportFormat, "copy");
  await manager.startExport();
  assert.equal(manager.exportNotice.title, "Copying: base-copy");
  assert.equal(manager.libraryState({ conversion: manager.exportJobs[0] }), "Copying");
});

test("IQ4_XS shares the balanced depth policy and explicit tier/layer choices reach one new alias", async () => {
  const bodies = [], manager = libraryDialogs(libraryManager(async (path, options) => {
    if (path === "/api/library/exports") {
      const body = JSON.parse(options.body); bodies.push(body);
      return {job:{id:"export-1",alias:body.alias,source:body.source,state:"running",encoding:body.encoding,progress:{stage:"loading"}}};
    }
    return {items:[]};
  }));
  manager.showExport({id:"base",availability:"local"});
  manager.exportFormat = "iq4_xs"; manager.changeExportFormat(); manager.exportPreset = "balanced"; manager.changeExportPreset();
  assert.match(manager.exportRecipeSummary, /Early third: IQ4_XS · Middle third: Q5_K · Final third: Q6_K/);
  manager.exportAllLayers = false; manager.exportLayers = "0-2, 2, 7, 9-10";
  manager.exportCustomTiers = true; manager.exportMiddle = "q6_k"; manager.exportLate = "q8_0";
  await manager.startExport();
  assert.deepEqual(bodies[0], {source:"@base",alias:"base-iq4_xs-balanced",encoding:{format:"iq4_xs",preset:"balanced",layers:[0,1,2,7,9,10],tier_formats:["iq4_xs","q6_k","q8_0"]}});
  assert.equal(manager.exportNotice.title, "Quantizing: base-iq4_xs-balanced"); assert.equal(manager.$refs.exportDialog.open, false);
  manager.exportFormat = "q8_0"; manager.changeExportFormat(); assert.equal(manager.exportPreset, "uniform");
});

test("quantization validates new aliases and layer ranges before mutation and owns the pending dialog", async () => {
  const pending = deferred(), calls = [], manager = libraryDialogs(libraryManager(async (path, options) => {
    calls.push(path); return options ? pending.promise : {items:[]};
  }));
  manager.library = [{id:"base",availability:"local"}]; manager.showExport(manager.library[0]);
  manager.exportAlias = "base"; await manager.startExport(); assert.match(manager.exportError, /already exists/);
  manager.exportAlias = "new"; manager.exportAllLayers = false; manager.exportLayers = "7-2";
  await manager.startExport(); assert.match(manager.exportError, /ascending/); assert.deepEqual(calls, []);
  manager.exportLayers = "0-2"; const exporting = manager.startExport();
  assert.equal(manager.pending, "export"); let prevented = false; manager.cancelExportDialog({preventDefault(){prevented=true;}});
  manager.closeExport(); assert.equal(prevented, true); assert.equal(manager.$refs.exportDialog.open, true);
  assert.equal(manager.showExport({id:"other",availability:"local"}), false); assert.equal(manager.exportSource, "@base");
  await manager.startExport(); assert.deepEqual(calls, ["/api/library/exports"]);
  pending.resolve({job:{id:"job",alias:"new",source:"@base",state:"running",progress:{stage:"loading"}}}); await exporting;
});

test("conversion cancellation remains cancelling and stale detail responses cannot replace a newer job", async () => {
  const first = deferred(), second = deferred(), manager = libraryDialogs(libraryManager(async (path, options) => {
    if (path.endsWith("/cancel")) return {job:{id:"second",alias:"b",state:"cancelling",progress:{stage:"writing"}}};
    return path.endsWith("/first") ? first.promise : second.promise;
  }));
  manager.showExportDetail({id:"first",alias:"a",state:"running"}); manager.showExportDetail({id:"second",alias:"b",state:"running"});
  second.resolve({id:"second",alias:"b",state:"running",progress:{stage:"writing",total_tensors:5,completed_tensors:2,plan:{quantized_tensors:2,payload_bytes:42,tensors:[{name:"layers.3.value",role:"attention_value",layer:3,target_encoding:"Q6_K",reason:"late tier"}]}}});
  await pause(0); first.resolve({id:"first",alias:"a",state:"failed"}); await pause(0);
  assert.equal(manager.exportDetail.alias,"b"); assert.equal(manager.exportProgress(manager.exportDetail),0.4);
  assert.match(manager.exportPlanSummary, /2 tensors planned for encoding/);
  manager.exportPlanQuery="late"; assert.equal(manager.visibleExportPlan.length,1);
  manager.exportJobs=[manager.exportDetail]; await manager.cancelExport(manager.exportDetail);
  assert.equal(manager.exportJobs[0].state,"cancelling"); assert.equal(manager.exportDetail.state,"cancelling"); assert.match(manager.exportProgressText(manager.exportDetail),/safe boundary/);
  assert.match(manager.exportPlanSummary, /2 tensors planned for encoding/);
});

test("removal asks the backend about cache references and defaults to keeping files", async () => {
  const posts=[], manager=libraryDialogs(libraryManager(async(path,options)=>{
    const body=options?.body&&JSON.parse(options.body);
    if(path==="/api/library/removal-plan") return {can_delete_files:true,removal_reason:"Only unreferenced cache files.",reclaimable_bytes:512,shared_files:1,files:[{path:"weights",bytes:512,action:"remove",reason:"unused"}]};
    if(path==="/api/library/remove") {posts.push(body);return {success:true,files_removed:body.remove_files};}
    return {items:[],retained:[]};
  }));
  manager.showRemove({id:"hub-copy",availability:"downloaded",can_delete_files:false}); await pause(0);
  assert.equal(manager.removeFiles,false); assert.equal(manager.canRemoveFiles,true,"fresh reference plan is authoritative");
  await manager.removeLibrary(); assert.deepEqual(posts[0],{alias:"hub-copy",remove_files:false});
  manager.showRemove({id:"hub-copy",availability:"downloaded"}); await pause(0); manager.removeFiles=true;
  await manager.removeLibrary(); assert.deepEqual(posts[1],{alias:"hub-copy",remove_files:true});
});

test("live export summaries update an open tensor plan without regressing an accepted cancellation", () => {
  const manager=libraryDialogs(libraryManager(async()=>({}))),plan={tensors:[],quantized_tensors:8,payload_bytes:100};
  manager.connected=true;manager.lastInstance=null;manager.refreshLibrary=()=>{};manager.refreshCatalog=()=>{};manager.refreshExportDetail=()=>{};
  manager.$refs.exportDetailDialog.open=true;manager.exportDetailId="job";
  manager.exportDetail={id:"job",state:"running",progress:{completed_tensors:1,plan}};
  manager.exportJobs=[{id:"job",state:"cancelling",progress:{completed_tensors:1}}];
  manager.observe({state:"idle",instance_id:null,exports:{jobs:[{id:"job",state:"running",progress:{completed_tensors:2,total_tensors:8}}]}});
  assert.equal(manager.exportJobs[0].state,"cancelling");assert.equal(manager.exportDetail.state,"cancelling");
  assert.equal(manager.exportDetail.progress.completed_tensors,2);assert.equal(manager.exportDetail.progress.plan,plan);
  manager.observe({state:"idle",instance_id:null,exports:{jobs:[{id:"job",state:"succeeded",progress:{completed_tensors:8,total_tensors:8}}]}});
  assert.equal(manager.exportDetail.state,"succeeded");
});

test("late removal plans cannot grant file cleanup to another alias and retained files can be restored", async () => {
  const old=deferred(), calls=[], manager=libraryDialogs(libraryManager(async(path,options)=>{
    const body=options?.body&&JSON.parse(options.body); calls.push({path,body});
    if(path==="/api/library/removal-plan") return body.alias==="old"?old.promise:{can_delete_files:false,removal_reason:"Existing server files.",files:[],reclaimable_bytes:0,shared_files:0};
    return options?{success:true}:{items:[],retained:[]};
  }));
  manager.showRemove({id:"old",availability:"local"}); manager.showRemove({id:"external",availability:"local"}); await pause(0);
  old.resolve({can_delete_files:true,reclaimable_bytes:10}); await pause(0);
  assert.equal(manager.canRemoveFiles,false); assert.match(manager.removalSummary,/Existing/);
  manager.showRestore({key:"managed-1",alias:"old",local_path:"/managed/model.safetensors"}); manager.restoreAlias="restored";
  await manager.restoreLibrary(); assert.deepEqual(calls.find(call=>call.path==="/api/library/restore").body,{key:"managed-1",alias:"restored"});
});
