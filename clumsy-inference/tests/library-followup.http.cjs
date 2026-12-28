"use strict";
// Synthetic CPU export acceptance. All remote data is served by library.http.cjs
// on loopback; this module never uses an external Hub or an existing user model.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const json = value => Buffer.from(JSON.stringify(value));

function checkpointFiles() {
  const hidden = 256, intermediate = 512, layers = 6, vocabSize = 32;
  const tensors = new Map();
  const tensor = (name, shape, norm = false) => {
    const bytes = Buffer.alloc(shape.reduce((size, extent) => size * extent, 1) * 2);
    for (let offset = 0; offset < bytes.length; offset += 2) {
      bytes.writeUInt16LE(norm ? 0x3f80 : 0x3b80 + (offset / 2 % 11), offset);
    }
    tensors.set(name, { shape, bytes });
  };
  tensor("model.embed_tokens.weight", [vocabSize, hidden]);
  tensor("model.norm.weight", [hidden], true);
  for (let layer = 0; layer < layers; layer++) {
    const prefix = `model.layers.${layer}.`;
    for (const role of ["q", "k", "v", "o"]) {
      tensor(`${prefix}self_attn.${role}_proj.weight`, [role === "k" || role === "v" ? hidden / 2 : hidden, hidden]);
    }
    for (const role of ["gate", "up", "down"]) {
      tensor(`${prefix}mlp.${role}_proj.weight`, role === "down" ? [hidden, intermediate] : [intermediate, hidden]);
    }
    tensor(`${prefix}input_layernorm.weight`, [hidden], true);
    tensor(`${prefix}post_attention_layernorm.weight`, [hidden], true);
  }
  const header = {}, payload = [];
  let offset = 0;
  for (const [name, tensor] of tensors) {
    header[name] = { dtype: "BF16", shape: tensor.shape, data_offsets: [offset, offset + tensor.bytes.length] };
    offset += tensor.bytes.length; payload.push(tensor.bytes);
  }
  const rawHeader = json(header), paddedHeader = Buffer.alloc(Math.ceil(rawHeader.length / 8) * 8, 32);
  rawHeader.copy(paddedHeader);
  const length = Buffer.alloc(8); length.writeBigUInt64LE(BigInt(paddedHeader.length));
  const vocab = Object.fromEntries(Array.from({ length: vocabSize }, (_, id) => [id === 0 ? "[UNK]" : `t${id}`, id]));
  return {
    "config.json": json({ model_type: "smollm3", architectures: ["SmolLM3ForCausalLM"], hidden_size: hidden,
      intermediate_size: intermediate, num_hidden_layers: layers, num_attention_heads: 4, num_key_value_heads: 2,
      vocab_size: vocabSize, max_position_embeddings: 128, rms_norm_eps: 0.000001, rope_theta: 10000,
      hidden_act: "silu", tie_word_embeddings: true, attention_bias: false, mlp_bias: false,
      use_sliding_window: false, sliding_window: null, rope_scaling: null, no_rope_layer_interval: 4,
      no_rope_layers: Array.from({ length: layers }, (_, i) => (i + 1) % 4 === 0 ? 0 : 1),
      layer_types: Array(layers).fill("full_attention"), bos_token_id: 1, eos_token_id: 2, pad_token_id: 0, torch_dtype: "bfloat16" }),
    "model.safetensors": Buffer.concat([length, paddedHeader, ...payload]),
    "tokenizer.json": json({ version: "1.0", truncation: null, padding: null,
      added_tokens: [{ id: 2, content: "t2", single_word: false, lstrip: false, rstrip: false, normalized: false, special: true }],
      normalizer: null, pre_tokenizer: { type: "WhitespaceSplit" }, post_processor: null, decoder: null,
      model: { type: "WordLevel", vocab, unk_token: "[UNK]" } }),
    "chat_template.jinja": "{% for message in messages %}{{ message.content }} {% endfor %}",
    "README.md": "This generated fixture is for export tests only."
  };
}

function archive(filename, base, selected = null, source = null) {
  const bytes = fs.readFileSync(filename), size = Number(bytes.readBigUInt64LE());
  assert(size > 0 && size < 4 * 1024 * 1024);
  const header = JSON.parse(bytes.subarray(8, 8 + size).toString());
  const sourceSize = source ? Number(source.readBigUInt64LE()) : 0;
  const sourceHeader = source ? JSON.parse(source.subarray(8, 8 + sourceSize).toString()) : null;
  const state = JSON.parse(header.__metadata__["clumsy.state.v1"]);
  const recipe = JSON.parse(state.metadata["clumsy.encoding.recipe.v1"]);
  assert.equal(recipe.recipe.recipe_id, "clumsy.projection.balanced.v1");
  assert.deepEqual(recipe.resolved_tier_formats, [base, "q5_k", "q6_k"]);
  assert.deepEqual(recipe.selection.layers, selected);
  let encoded = 0, protectedCount = 0;
  for (const tensor of state.state) {
    const layer = /^model\.layers\.(\d+)\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.weight$/.exec(tensor.name);
    if (layer && (!selected || selected.includes(Number(layer[1])))) {
      const format = [base, "q5_k", "q6_k"][Math.floor(Number(layer[1]) / 2)];
      assert.equal(tensor.encoding, `ggml.${format}.v1`, `${tensor.name} actual stored encoding`);
      const physical = header[tensor.name];
      assert.equal(physical.dtype, "U8", `${tensor.name} stores encoded bytes`);
      const elements = tensor.shape.reduce((product, extent) => product * extent, 1);
      const encodedBytes = elements / 256 * { q4_k: 144, q5_k: 176, q6_k: 210, iq4_xs: 136 }[format];
      assert.equal(physical.data_offsets[1] - physical.data_offsets[0], encodedBytes, `${tensor.name} physical block size`);
      encoded++;
    } else {
      assert.equal(tensor.encoding, undefined, `${tensor.name} must remain dense`); protectedCount++;
      if (sourceHeader) {
        const original = sourceHeader[tensor.name], physical = header[tensor.name];
        assert(original, `${tensor.name} has a source tensor`);
        assert.equal(physical.dtype, "BF16");
        assert(bytes.subarray(8 + size + physical.data_offsets[0], 8 + size + physical.data_offsets[1])
          .equals(source.subarray(8 + sourceSize + original.data_offsets[0], 8 + sourceSize + original.data_offsets[1])),
        `${tensor.name} protected or unselected payload is unchanged`);
      }
    }
  }
  assert.equal(encoded, (selected?.length ?? 6) * 7);
  assert(protectedCount >= 14);
  return { bytes: fs.statSync(filename).size, encoded, protectedCount, recipe };
}

async function run({ api, inspect, add, finish, complete, base, root, cache, commit, requests, checks, originalWeights, browser }) {
  const beforeNormalize = requests.length;
  const repository = "https://hf.co/models/fixture/encoding";
  for (const [source, expected] of [
    ["https://huggingface.co/fixture/encoding", { source: repository, revision: "main", subfolder: null, file: null }],
    [`https://huggingface.co/fixture/encoding/tree/${commit}/weights`, { source: repository, revision: commit, subfolder: "weights", file: null }],
    [`https://huggingface.co/fixture/encoding/blob/${commit}/model.safetensors?download=true#weights`, { source: repository, revision: commit, subfolder: "", file: "model.safetensors" }]
  ]) assert.deepEqual(await api("/api/sources/normalize", { source }), expected);
  await api("/api/sources/normalize", { source: `https://huggingface.co/fixture/encoding/tree/${commit}`, revision: "main" }, 400);
  assert.equal(requests.length, beforeNormalize, "location normalization is metadata-only and local");
  checks.push("pasted repository/folder/file URLs normalize without network and retain embedded revisions");

  const companionFiles = ["model-Q4_K-00001-of-00002.gguf", "shared-ngram.gguf"];
  const collection = await finish(await add({ alias: "companions", source: "https://huggingface.co/fixture/custom-companions",
    kind: "directory", files: companionFiles, download: true }));
  assert.equal(collection.entrypoint, "");
  const hints = await complete("@companions/", "local");
  assert.deepEqual(hints.items.map(item => item.value).sort(), companionFiles.map(file => `@companions/${file}`).sort());
  const component = await api("/api/images/resolve", { profile: "fixture-image", overrides: {
    transformer_weights: "@companions/model-Q4_K-00001-of-00002.gguf" } });
  assert.equal(component.form_values.overrides.transformer_weights, path.join(collection.local_path, companionFiles[0]));
  await api("/api/images/resolve", { profile: "fixture-image", overrides: { transformer_weights: "@companions/vae.safetensors" } }, 400);
  checks.push("custom GGUF companions form an explicit collection with selected-member-only alias completion");

  const dense = await finish(await add({ alias: "bf16", source: `https://huggingface.co/fixture/encoding/tree/${commit}`, download: true }));
  await add({ alias: "bf16-copy", source: "fixture/encoding", revision: commit, download: false }, 200);
  const densePath = path.join(dense.local_path, "model.safetensors");
  assert(fs.readFileSync(densePath).equals(originalWeights));
  const formats = await api("/api/library/encoding");
  assert.equal(formats.enabled, true);
  assert.deepEqual(formats.formats.find(format => format.id === "iq4_xs").default_tiers, ["iq4_xs", "q5_k", "q6_k"]);
  const exportJob = async (alias, format, layers = null) => {
    const accepted = await api("/api/library/exports", { source: "@bf16", alias,
      encoding: { format, preset: "balanced", layers, tier_formats: null } }, 202);
    const start = Date.now(); await api("/health", undefined, 503);
    assert(Date.now() - start < 2000, "the HTTP listener remains responsive while export uses its worker");
    const deadline = Date.now() + 60000;
    let job;
    do { job = await api(`/api/library/exports/${accepted.job.id}`); if (!["running", "cancelling"].includes(job.state)) break; await pause(20); } while (Date.now() < deadline);
    assert.equal(job.state, "succeeded", JSON.stringify(job));
    assert.equal(job.progress.stage, "published");
    assert(job.progress.plan.tensors.some(tensor => tensor.newly_quantized));
    const entry = (await api("/api/library")).items.find(item => item.id === alias);
    assert(entry?.local_path?.endsWith(".safetensors"));
    const stored = archive(entry.local_path, format, layers, originalWeights);
    assert(stored.bytes < originalWeights.length);
    return { job, entry, stored };
  };
  const balanced = await exportJob("balanced", "q4_k");
  const iq = await exportJob("iq-subset", "iq4_xs", [0, 2, 4]);
  assert(fs.readFileSync(densePath).equals(originalWeights), "export leaves the BF16 source unchanged");
  const summaries = (await api("/api/status")).exports.jobs;
  assert(summaries.every(job => job.progress.plan === undefined), "routine status does not serialize full tensor plans");
  await api("/api/library/exports", { source: "@bf16", alias: "balanced", encoding: { format: "q4_k", preset: "balanced" } }, 400);
  const beforeInvalid = requests.length;
  await api("/api/library/exports", { source: "@bf16", alias: "bad-format", encoding: { format: "imaginary", preset: "uniform" } }, 400);
  assert.equal(requests.length, beforeInvalid);
  checks.push("real BF16-to-native Q4/Q5/Q6 and IQ4_XS subset exports store the chosen encodings; source and protected weights survive");

  const cancellation = await api("/api/library/exports", { source: "@bf16", alias: "cancelled-copy", encoding: { format: "q8_0", preset: "uniform" } }, 202);
  await api(`/api/library/exports/${cancellation.job.id}/cancel`, {});
  let cancelled;
  for (let attempt = 0; attempt < 2000; attempt++) {
    cancelled = await api(`/api/library/exports/${cancellation.job.id}`);
    if (!["running", "cancelling"].includes(cancelled.state)) break;
    await pause(10);
  }
  assert(["cancelled", "succeeded"].includes(cancelled.state), JSON.stringify(cancelled));
  const cancelledEntry = (await api("/api/library")).items.find(item => item.id === "cancelled-copy");
  if (cancelled.state === "cancelled") assert.equal(cancelledEntry.local_path, null, "cancelled output never publishes a partial bundle");
  else assert.equal(cancelled.progress.stage, "published", "an atomic publication may win an immediate cancellation race");
  await api("/api/library/remove", { alias: "cancelled-copy", remove_files: true });
  checks.push("HTTP cancellation retires its worker without publishing a partial file");

  if (browser) await browserReview(base, root);

  const shared = await api("/api/library/removal-plan", { alias: "bf16-copy" });
  assert.equal(shared.files.find(file => file.path.endsWith("model.safetensors")).action, "keep");
  const kept = await api("/api/library/remove", { alias: "bf16-copy", remove_files: true });
  assert.equal(kept.files_removed, false); assert(fs.existsSync(densePath));
  const unshared = await api("/api/library/removal-plan", { alias: "bf16" });
  assert.equal(unshared.can_delete_files, true);
  assert(unshared.reclaimable_bytes >= originalWeights.length);
  const removed = await api("/api/library/remove", { alias: "bf16", remove_files: true });
  assert(removed.reclaimed_bytes >= originalWeights.length);
  assert(!fs.existsSync(densePath));
  assert(fs.existsSync(balanced.entry.local_path)); assert(fs.existsSync(iq.entry.local_path));
  const inspected = await api("/api/models/inspect", { model: "@balanced", offline: true });
  assert.equal(inspected.availability, "available", JSON.stringify(inspected));
  archive(balanced.entry.local_path, "q4_k", null, originalWeights);
  checks.push("shared alias references keep BF16 files, then unused snapshot entries/blobs are reclaimed without breaking native output");

  await api("/api/library/remove", { alias: "iq-subset", remove_files: false });
  const retained = (await api("/api/library")).retained.find(item => item.alias === "iq-subset");
  assert(retained); assert(fs.existsSync(iq.entry.local_path));
  await api("/api/library/restore", { key: retained.key, alias: "iq-restored" });
  assert((await api("/api/library")).items.some(item => item.id === "iq-restored"));
  await api("/api/library/remove", { alias: "iq-restored", remove_files: true });
  assert(!fs.existsSync(iq.entry.local_path)); assert(fs.existsSync(balanced.entry.local_path));
  const external = path.join(root, "external.safetensors"); fs.writeFileSync(external, "existing server asset");
  await api("/api/library", { alias: "external", source: external, kind: "file", download: false });
  await api("/api/library/remove", { alias: "external", remove_files: false });
  assert.equal(fs.readFileSync(external, "utf8"), "existing server asset");
  checks.push("alias-only removal keeps external files and retains managed output for restore and later selective deletion");
  fs.writeFileSync(path.join(root, "encoding-evidence.json"), JSON.stringify({ balanced: balanced.stored, iq: iq.stored,
    cancellation: cancelled.state, shared, unshared, removed }, null, 2));
  return { restartAlias: "balanced", nativePath: balanced.entry.local_path };
}

async function browserReview(base, root) {
  const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.setDefaultTimeout(12000);
  const errors = [], remote = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (/Alpine|Content Security Policy|Refused to|invalid form control.*not focusable/i.test(message.text())) errors.push(message.text()); });
  page.on("request", request => { if (!request.url().startsWith(base) && !/^(?:data:|blob:)/.test(request.url())) remote.push(request.url()); });
  try {
    const response = await page.goto(base);
    assert(!response.headers()["content-security-policy"].includes("unsafe-"));
    await page.waitForFunction(() => window.Alpine && Alpine.$data(document.body).connected && !Alpine.$data(document.body).libraryLoading);
    const card = alias => page.locator("#library-panel .library-card").filter({ has: page.getByRole("heading", { name: alias, exact: true }) });
    await card("bf16").getByRole("button", { name: "Quantize…", exact: true }).click();
    await page.locator("#export-format").selectOption("iq4_xs"); await page.locator("#export-policy").selectOption("balanced");
    const dialog = page.locator("#library-export-dialog");
    assert.match(await dialog.locator(".encoding-summary").innerText(), /IQ4_XS.*Q5_K.*Q6_K/);
    await page.screenshot({ path: path.join(root, "compiled-encoding-desktop.png") });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({ path: path.join(root, "compiled-encoding-mobile.png") });
    await dialog.getByRole("button", { name: "Cancel", exact: true }).click();
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.locator(".export-job").filter({ has: page.getByRole("heading", { name: "balanced", exact: true }) })
      .getByRole("button", { name: "Tensor plan and details", exact: true }).click();
    const details = page.locator("#library-export-details");
    await details.locator("tbody tr").first().waitFor();
    assert.match(await details.innerText(), /balanced layer band/);
    await page.screenshot({ path: path.join(root, "compiled-tensor-plan.png") });
    await details.getByRole("button", { name: "Close", exact: true }).click();
    await card("bf16-copy").getByRole("button", { name: "Remove…", exact: true }).click();
    const remove = page.locator("#library-remove-dialog");
    await page.waitForFunction(() => Alpine.$data(document.body).removePlan && !Alpine.$data(document.body).removePlanLoading);
    assert.equal(await page.locator("#remove-library-files").isChecked(), false);
    await remove.locator(".removal-plan summary").click();
    assert.match(await remove.innerText(), /Keep/);
    await page.screenshot({ path: path.join(root, "compiled-cache-removal.png") });
    await remove.getByRole("button", { name: "Cancel", exact: true }).click();
    assert.deepEqual(errors, []); assert.deepEqual(remote, []);
    fs.writeFileSync(path.join(root, "compiled-browser-result.json"), JSON.stringify({ browser: browser.version(), errors, remote }, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(root, "compiled-browser-failure.png"), fullPage: true });
    fs.writeFileSync(path.join(root, "compiled-browser-failure.json"), JSON.stringify({ error: error.message, errors, remote }, null, 2));
    throw error;
  } finally { await browser.close(); }
}

async function reopen({ root, workspace, env, alias, nativePath }) {
  const server = spawn(process.env.CLUMSY_INFERENCE_BIN || path.join(workspace, "target/debug/clumsy-inference"),
    ["serve", "--listen", "127.0.0.1:0", "--profiles-dir", path.join(root, "profiles")],
    { cwd: workspace, env, stdio: ["ignore", "ignore", "pipe"] });
  let log = ""; server.stderr.on("data", chunk => { log += chunk; });
  const exited = once(server, "exit");
  try {
    const base = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error(`Restart did not bind: ${log}`)), 20000);
      server.once("error", error => { clearTimeout(timeout); reject(error); });
      server.once("exit", code => { clearTimeout(timeout); reject(new Error(`Restart exited ${code}: ${log}`)); });
      server.stderr.on("data", () => { const base = /dashboard=(http:\/\/127\.0\.0\.1:\d+)\//.exec(log)?.[1]; if (base) { clearTimeout(timeout); resolve(base); } });
    });
    const library = await (await fetch(base + "/api/library")).json();
    assert.equal(library.items.find(item => item.id === alias)?.local_path, nativePath);
    const response = await fetch(base + "/api/models/inspect", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "@" + alias, offline: true }) });
    const inspected = await response.json(); assert.equal(response.status, 200, JSON.stringify(inspected));
    assert.equal(inspected.availability, "available", JSON.stringify(inspected));
  } finally {
    if (server.exitCode === null && server.signalCode === null) server.kill("SIGTERM");
    const timeout = setTimeout(() => { if (server.exitCode === null && server.signalCode === null) server.kill("SIGKILL"); }, 5000);
    try { await exited; } finally { clearTimeout(timeout); }
    fs.writeFileSync(path.join(root, "restart.log"), log);
  }
}

module.exports = { checkpointFiles, archive, run, reopen };
