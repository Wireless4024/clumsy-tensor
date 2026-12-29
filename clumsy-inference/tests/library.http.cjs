"use strict";
// Focused HTTP acceptance for the Library owner. The only upstream is this
// process's loopback mock. --followup-only adds small generated BF16 and GGUF models
// to exercise native export and cache cleanup through the real HTTP handlers.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { modelManager } = require("../src/server/manager.js");

const workspace = path.resolve(__dirname, "../..");
const root = fs.mkdtempSync(path.join(workspace, "target/library-http-"));
const cache = path.join(root, "hub-cache");
const commit = "a".repeat(40), laterCommit = "b".repeat(40);
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const jsonBytes = value => Buffer.from(JSON.stringify(value));
const requests = [], mockErrors = [], checks = [];
const repos = new Map();
let nextOid = 1;

function repository(name, entries) {
  const id = `fixture/${name}`;
  const files = new Map(Object.entries(entries).map(([filename, value]) => [filename, {
    bytes: Buffer.isBuffer(value) ? value : Buffer.from(value),
    oid: (nextOid++).toString(16).padStart(40, "0")
  }]));
  const repo = { id, current: commit, versions: new Map([[commit, files]]) };
  repos.set(id, repo); return repo;
}
const configuration = jsonBytes({ model_type: "smollm3", architectures: ["SmolLM3ForCausalLM"] });
const standard = repository("standard", {
  "config.json": configuration, "model.safetensors": "fixture weights; acquisition only",
  "tokenizer.json": "{}", "chat_template.jinja": "{{ messages }}", "README.md": "not acquired"
});
const adapterShards = {
  "adapter_config.json": "{}", "adapter_model.safetensors.index.json": jsonBytes({ weight_map: { a: "part.safetensors" } }),
  "part.safetensors": "adapter shard"
};
repository("adapter-shards", adapterShards);
repository("adapter-both", { ...adapterShards, "adapter_model.safetensors": "plain adapter" });
repository("sharded", {
  "config.json": configuration,
  "model.safetensors.index.json": jsonBytes({ weight_map: { a: "part-1.safetensors", b: "part-2.safetensors" } }),
  "part-1.safetensors": "first synthetic shard", "part-2.safetensors": "second synthetic shard",
  "tokenizer.json": "{}", "README.md": "not acquired"
});
repository("variants", {
  "model-Q8_0.gguf": "synthetic Q8 file", "model-Q4_K_M.gguf": "synthetic Q4 file",
  "split-Q8_0-00001-of-00002.gguf": "synthetic first split",
  "split-Q8_0-00002-of-00002.gguf": "synthetic second split",
  "README.md": "not acquired"
});
repository("nested", { "weights/a.gguf": "synthetic nested file" });
repository("components", {
  "text_encoder/config.json": "{}", "text_encoder/model.safetensors": "synthetic encoder",
  "vae/config.json": "{}", "vae/diffusion_pytorch_model.safetensors": "synthetic decoder",
  "README.md": "not acquired"
});
repository("speech", {
  "config.json": "{}", "model.safetensors": "synthetic voice",
  "speech_tokenizer/config.json": "{}", "speech_tokenizer/model.safetensors": "synthetic codec"
});
repository("invalid-index", {
  "config.json": configuration,
  "model.safetensors.index.json": jsonBytes({ weight_map: { tensor: "../outside.safetensors" } }),
  "model.safetensors": "must not bypass invalid index"
});
const guiRepo = repository("gui-choices", {
  "gui-Q8_0.gguf": Buffer.alloc(2048, 8), "gui-Q4_K_M.gguf": Buffer.alloc(1024, 4),
  "gui-Q6_K.gguf": "unselected variant", "README.md": "not acquired"
});
guiRepo.versions.get(commit).get("gui-Q8_0.gguf").delay = 1200;
const followup = process.argv.includes("--followup-only") ? require("./library-followup.http.cjs") : null;
if (followup) {
  repository("encoding", followup.checkpointFiles());
  repository("custom-companions", {
    "model-Q4_K-00001-of-00002.gguf": "synthetic first part",
    "shared-ngram.gguf": "synthetic custom companion",
    "vae.safetensors": "synthetic independent component",
    "README.md": "unselected"
  });
}

function fileEntry(filename, file) {
  return { type: "file", path: filename, size: file.bytes.length, oid: file.oid, lfs: null };
}
function tree(files, folder, recursive) {
  const prefix = folder ? `${folder}/` : "", entries = new Map();
  for (const [filename, file] of files) {
    if (!filename.startsWith(prefix)) continue;
    const relative = filename.slice(prefix.length), parts = relative.split("/");
    if (recursive || parts.length === 1) entries.set(filename, fileEntry(filename, file));
    for (let index = 1; index < parts.length; index++) {
      const directory = prefix + parts.slice(0, index).join("/");
      entries.set(directory, { type: "directory", path: directory, oid: commit });
      if (!recursive) break;
    }
  }
  return [...entries.values()].sort((left, right) => left.path.localeCompare(right.path));
}
function sendJson(response, status, value) {
  const bytes = jsonBytes(value);
  response.writeHead(status, { "Content-Type": "application/json", "Content-Length": bytes.length }); response.end(bytes);
}
async function body(request) {
  const chunks = []; for await (const chunk of request) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString());
}
const mock = http.createServer(async (request, response) => {
  const url = new URL(request.url, "http://localhost");
  const record = { method: request.method, path: url.pathname, query: url.search }; requests.push(record);
  try {
    assert.equal(request.headers.authorization, "Bearer library-fixture-token");
    if (url.pathname === "/api/models") {
      const query = url.searchParams.get("search") || "";
      sendJson(response, 200, [...repos.keys()].filter(id => id.includes(query)).map(id => ({ id, pipeline_tag: "text-generation" })));
      return;
    }
    const api = /^\/api\/models\/([^/]+\/[^/]+)(?:\/(revision|tree|paths-info)\/([^/]+)(?:\/(.*))?)?$/.exec(url.pathname);
    if (api) {
      const repo = repos.get(decodeURIComponent(api[1]));
      if (!repo) return sendJson(response, 404, { error: "fixture repository missing" });
      const revision = decodeURIComponent(api[3] || "main"), pinned = revision === "main" ? repo.current : revision;
      const files = repo.versions.get(pinned);
      if (!files) return sendJson(response, 404, { error: "fixture revision missing" });
      if (!api[2] || api[2] === "revision") {
        sendJson(response, 200, { id: repo.id, sha: pinned, siblings: [...files.keys()].map(rfilename => ({ rfilename })) });
      } else if (api[2] === "tree") {
        assert.equal(request.method, "GET");
        sendJson(response, 200, tree(files, decodeURIComponent(api[4] || ""), url.searchParams.get("recursive") === "true"));
      } else {
        assert.equal(request.method, "POST");
        const input = await body(request); record.files = input.paths;
        sendJson(response, 200, input.paths.filter(filename => files.has(filename)).map(filename => fileEntry(filename, files.get(filename))));
      }
      return;
    }
    const asset = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(url.pathname);
    if (asset) {
      const repo = repos.get(decodeURIComponent(asset[1]));
      const revision = decodeURIComponent(asset[2]), pinned = revision === "main" ? repo?.current : revision;
      const filename = asset[3].split("/").map(decodeURIComponent).join("/");
      const file = repo?.versions.get(pinned)?.get(filename);
      if (!file) return sendJson(response, 404, { error: "fixture file missing" });
      assert(["GET", "HEAD"].includes(request.method));
      record.repo = repo.id; record.file = filename; record.revision = pinned;
      if (request.method === "GET" && file.failOnce) {
        file.failOnce = false;
        return sendJson(response, 503, { error: "temporary transfer failure" });
      }
      if (request.method === "GET" && file.shortOnce) {
        file.shortOnce = false;
        const short = file.bytes.subarray(0, 3);
        response.writeHead(200, { "Content-Length": short.length, "ETag": `"${file.oid}"`, "X-Repo-Commit": pinned });
        return response.end(short);
      }
      response.writeHead(200, { "Content-Type": filename.endsWith(".json") ? "application/json" : "application/octet-stream",
        "Content-Length": file.bytes.length, "ETag": `"${file.oid}"`, "X-Repo-Commit": pinned });
      if (request.method === "GET" && file.delay) {
        response.write(file.bytes.subarray(0, 16));
        const timer = setTimeout(() => response.end(file.bytes.subarray(16)), file.delay);
        response.once("close", () => clearTimeout(timer));
      } else response.end(request.method === "HEAD" ? undefined : file.bytes);
      return;
    }
    throw new Error(`Unexpected mock route: ${request.method} ${url.pathname}`);
  } catch (error) {
    mockErrors.push(error.message); if (!response.headersSent) sendJson(response, 500, { error: "mock protocol failure" }); else response.destroy();
  }
});

function payloads(repo, start = 0) {
  return requests.slice(start).filter(request => request.method === "GET" && request.repo === repo && /\.(?:safetensors|gguf|bin)$/.test(request.file)).map(request => request.file).sort();
}
function knownSnapshot(repo, revision = commit) {
  return path.join(cache, `models--${repo.replaceAll("/", "--")}`, "snapshots", revision);
}
function localAdapter() {
  const directory = path.join(root, "local-adapter"); fs.mkdirSync(directory);
  fs.writeFileSync(path.join(directory, "adapter_config.json"), "{}");
  fs.writeFileSync(path.join(directory, "adapter_model.safetensors"), "synthetic factors");
  return directory;
}

async function browserAcceptance(base, adapterPath) {
  const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.setDefaultTimeout(12000);
  const errors = [], remote = [], inspections = [], additions = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (/Alpine|Content Security Policy|Refused to|invalid form control.*not focusable/i.test(message.text())) errors.push(message.text());
  });
  page.on("request", request => {
    if (!request.url().startsWith(base) && !/^(?:data:|blob:)/.test(request.url())) remote.push(request.url());
    if (request.method() !== "POST") return;
    if (request.url() === `${base}/api/library/inspect`) inspections.push(request.postDataJSON());
    if (request.url() === `${base}/api/library`) additions.push(request.postDataJSON());
  });
  const card = alias => page.locator(".library-card").filter({ has: page.getByRole("heading", { name: alias, exact: true }) });
  const openAdd = async () => {
    await page.locator("#management-tab").click(); await page.locator("#library-tab").click();
    await page.locator("#library-panel .library-heading").getByRole("button", { name: "Add model", exact: true }).click();
    assert.equal(await page.locator("#download-on-add").isChecked(), true);
  };
  const cached = async alias => {
    await page.waitForFunction(alias => {
      const item = Alpine.$data(document.body).library.find(item => item.id === alias);
      return item && Alpine.$data(document.body).libraryState(item) === "Cached";
    }, alias);
    assert.equal(await card(alias).locator(".badge").innerText(), "Cached");
  };
  try {
    const response = await page.goto(base);
    assert(!response.headers()["content-security-policy"].includes("unsafe-"));
    await page.waitForFunction(() => window.Alpine && Alpine.$data(document.body).connected && !Alpine.$data(document.body).libraryLoading);
    assert.equal(await page.locator("#library-tab").getAttribute("aria-selected"), "true");

    await openAdd();
    const searchStart = requests.length;
    await page.locator("#model-source").pressSequentially("fixture/gui", { delay: 15 });
    await page.locator("#model-source-suggestions").getByRole("option").filter({ hasText: "fixture/gui-choices" }).waitFor();
    const searches = requests.slice(searchStart).filter(request => request.path === "/api/models");
    assert.equal(searches.length, 1, "one typing pause makes one upstream repository search");
    await page.locator("#model-source").press("ArrowDown"); await page.locator("#model-source").press("Enter");
    assert.equal(await page.locator("#model-source").inputValue(), "fixture/gui-choices");
    await page.locator("#model-alias").fill("gui-q8");
    assert.equal(await page.locator("#add-model-submit").innerText(), "Review files");
    await pause(350); await page.locator("#add-model-submit").click();
    await page.locator(".file-inspector").waitFor({ state: "visible" });
    assert.deepEqual(payloads(guiRepo.id), []);
    assert.equal(await page.locator(".file-choice input:checked").count(), 0);
    await page.locator(".file-groups button").filter({ hasText: "gui-Q8_0.gguf" }).click();
    assert.equal(await page.locator("#source-entrypoint").inputValue(), "gui-Q8_0.gguf");
    await page.locator("#file-search").fill("Q4");
    assert.equal(await page.locator(".file-choice").count(), 1);
    assert.equal(await page.locator(".file-choice input:checked").count(), 0, "filtering files preserves the hidden selected Q8 file");
    await page.locator("#file-search").fill("");
    assert.equal(await page.locator(".file-choice input:checked").count(), 1);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({ path: path.join(root, "library-file-chooser-mobile.png"), fullPage: true });
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.screenshot({ path: path.join(root, "library-file-chooser.png"), fullPage: true });
    await pause(350); await page.locator("#add-model-submit").click();
    await page.getByRole("status").filter({ hasText: "Downloading: gui-q8" }).waitFor({ state: "visible" });
    await page.screenshot({ path: path.join(root, "library-downloading.png"), fullPage: true });
    await cached("gui-q8");
    assert.deepEqual(additions.at(-1).files, ["gui-Q8_0.gguf"]);
    assert.equal(additions.at(-1).entrypoint, "gui-Q8_0.gguf"); assert.equal(additions.at(-1).revision, commit);
    assert.deepEqual(payloads(guiRepo.id), ["gui-Q8_0.gguf"]);

    await openAdd();
    await page.locator("#model-source").fill("fixture/gui-choices/");
    const q4 = page.locator("#model-source-suggestions").getByRole("option").filter({ hasText: "gui-Q4_K_M.gguf" });
    await q4.waitFor(); await q4.click();
    assert.equal(await page.locator("#model-source").inputValue(), "fixture/gui-choices/gui-Q4_K_M.gguf");
    await page.locator("#model-alias").fill("gui-exact");
    assert.equal(await page.locator(".file-inspector").isVisible(), false);
    assert.equal(await page.locator("#add-model-submit").innerText(), "Add and download");
    const inspectionsBeforeExact = inspections.length;
    await pause(350); await page.locator("#add-model-submit").click(); await cached("gui-exact");
    assert.equal(inspections.length, inspectionsBeforeExact, "an exact GGUF skips the browser inspection step");
    assert.deepEqual(payloads(guiRepo.id), ["gui-Q4_K_M.gguf", "gui-Q8_0.gguf"]);

    for (const [alias, folder] of [["gui-encoder", "text_encoder"], ["gui-vae", "vae"]]) {
      await openAdd(); await page.locator("#model-source").fill("fixture/components");
      await page.locator("#model-alias").fill(alias);
      await pause(350); await page.locator("#add-model-submit").click();
      await page.locator(".file-inspector").waitFor({ state: "visible" });
      await page.locator(".file-groups button").filter({ hasText: `${folder} checkpoint` }).click();
      assert.equal(await page.locator("#source-entrypoint").inputValue(), folder);
      assert.equal(await page.locator(".file-choice input:checked").count(), 2);
      await pause(350); await page.locator("#add-model-submit").click(); await cached(alias);
      assert.equal(additions.at(-1).entrypoint, folder);
      assert(additions.at(-1).files.every(filename => filename.startsWith(folder + "/")));
    }
    await page.screenshot({ path: path.join(root, "library-cached.png"), fullPage: true });

    await openAdd();
    const input = page.locator("#model-source"), options = page.locator("#model-source-suggestions").getByRole("option");
    await input.fill(`https://hf.co/fixture/components/tree/${commit}`);
    await options.filter({ hasText: "text_encoder" }).click();
    await options.filter({ hasText: "config.json" }).waitFor();
    const folderUrl = await input.inputValue();
    await input.pressSequentially("Mo");
    await options.filter({ hasText: "model.safetensors" }).waitFor();
    assert.equal(await options.count(), 1);
    const ime = await page.context().newCDPSession(page);
    await ime.send("Input.imeSetComposition", { text: "d", selectionStart: 1, selectionEnd: 1 });
    await ime.send("Input.insertText", { text: "d" });
    await ime.detach();
    assert.equal(await input.inputValue(), folderUrl + "Mod");
    await options.filter({ hasText: "model.safetensors" }).waitFor();
    await options.click();
    assert.equal(await input.inputValue(), `https://hf.co/models/fixture/components/blob/${commit}/text_encoder/model.safetensors`);
    await input.fill(`https://hf.co/fixture/components/tree/${commit}`);
    await options.filter({ hasText: "text_encoder" }).click();
    await options.filter({ hasText: "config.json" }).waitFor();
    const nextQuery = page.waitForResponse(response => response.url().startsWith(`${base}/api/sources/complete?`));
    await input.fill(folderUrl + "nested");
    const replaced = new URL((await nextQuery).url()).searchParams;
    assert.equal(replaced.get("q"), folderUrl + "nested");
    assert.equal(replaced.has("prefix"), false);
    await page.locator("#add-model-dialog").getByRole("button", { name: "Cancel" }).click();
    checks.push("selected URL folders support typed and composed prefixes; replacing the URL browses the new folder");

    await openAdd();
    await page.getByRole("button", { name: "Server path", exact: true }).click();
    const noHubStart = requests.length;
    await page.locator("#model-source").fill(path.join(root, "local-a"));
    const directoryChoice = page.locator("#model-source-suggestions").getByRole("option")
      .filter({ has: page.locator("strong").filter({ hasText: /^local-adapter$/ }) });
    await directoryChoice.waitFor(); await directoryChoice.click();
    await page.locator("#model-alias").fill("gui-local");
    await page.locator("#add-model-submit").click();
    await card("gui-local").waitFor(); assert.equal(await card("gui-local").locator(".badge").innerText(), "On server");
    assert.equal(requests.length, noHubStart);
    assert.equal(additions.at(-1).download, false);
    assert.equal(additions.at(-1).source.replace(/\/$/, ""), adapterPath);
    await page.locator("#model-tab").click();
    await page.locator("#model-picker").fill("@gui-");
    await page.locator("#model-picker-suggestions").getByRole("option").filter({ hasText: "gui-encoder" }).waitFor();
    assert.match(await page.locator("#model-picker-suggestions").innerText(), /Cached|downloaded/);
    await page.locator("#model-picker").press("Escape");

    await page.locator("#families-tab").click();
    await page.locator("#family-task").selectOption("speech"); await page.locator("#family-search").fill("qwen3");
    assert.equal(await page.locator(".family-card").count(), 1);
    assert.match(await page.locator(".family-card").innerText(), /Qwen3-TTS/);
    assert.match(await page.locator(".family-card").innerText(), /VoiceDesign/);
    await page.locator(".format-catalog > summary").click(); await page.locator("#format-search").fill("q8_0");
    assert.equal(await page.locator(".format-table tbody tr").count(), 1);
    assert.match(await page.locator(".format-table tbody").innerText(), /Available/);
    await page.screenshot({ path: path.join(root, "library-family-formats.png"), fullPage: true });
    await page.locator("#speech-tab").click();
    await page.locator(".speech-role-grid article").filter({ hasText: "Design a voice" }).waitFor();
    const beforeRoleAdds = additions.length;
    await page.locator(".speech-role-grid").getByRole("button", { name: "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", exact: true }).click();
    assert.equal(await page.locator("#speech-overrides-designer_source").inputValue(), "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign");
    await page.locator(".speech-role-grid").getByRole("button", { name: "Qwen/Qwen3-TTS-12Hz-0.6B-Base", exact: true }).click();
    assert.equal(await page.locator("#speech-overrides-source").inputValue(), "Qwen/Qwen3-TTS-12Hz-0.6B-Base");
    assert.equal(await page.locator("#speech-overrides-designer_source").inputValue(), "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign");
    assert.equal(additions.length, beforeRoleAdds, "choosing a role changes the draft without acquiring files");
    await page.screenshot({ path: path.join(root, "library-speech-roles.png"), fullPage: true });
    assert.deepEqual(remote, [], "the served dashboard must only contact its own origin");
    assert.deepEqual(errors, [], "the embedded bindings must run under the actual CSP");
    checks.push("real Chromium Library review/select/download/cache, exact-file shortcut, component aliases and autocomplete");
    checks.push("real Chromium searchable family/quantization catalog, speech-role fields and mobile chooser layout");
    fs.writeFileSync(path.join(root, "browser-result.json"), JSON.stringify({ browser: browser.version(), inspections, additions, errors, remote }, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(root, "library-browser-failure.png"), fullPage: true });
    fs.writeFileSync(path.join(root, "browser-failure.json"), JSON.stringify({ error: error.message, errors, remote, inspections, additions,
      state: await page.evaluate(() => { const owner = window.Alpine?.$data(document.body); return owner && {
        sourceInput: owner.sourceInput, addError: owner.addError, pending: owner.pending, tab: owner.tab,
        selection: owner.selectedFiles, entrypoint: owner.sourceEntrypoint, libraryError: owner.libraryError
      }; }) }, null, 2));
    throw error;
  } finally { await browser.close(); }
}

async function main() {
  await new Promise(resolve => mock.listen(0, "127.0.0.1", resolve));
  const env = { ...process.env, HF_ENDPOINT: `http://127.0.0.1:${mock.address().port}`, HF_TOKEN: "library-fixture-token",
    HF_HOME: path.join(root, "hf-home"), HF_HUB_CACHE: cache, NO_PROXY: "127.0.0.1,localhost", no_proxy: "127.0.0.1,localhost" };
  for (const key of ["CLUMSY_TRACE_FILE", "CLUMSY_PLACEMENT", "CLUMSY_INFERENCE_API_KEY", "HF_HUB_OFFLINE", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]) delete env[key];
  const server = spawn(path.resolve(process.env.CLUMSY_INFERENCE_BIN || path.join(workspace, "target/debug/clumsy-inference")),
    ["serve", "--listen", "127.0.0.1:0", "--profiles-dir", path.join(root, "profiles")],
    { cwd: root, env, stdio: ["ignore", "ignore", "pipe"] });
  let log = ""; server.stderr.on("data", chunk => { log += chunk; });
  const exited = once(server, "exit");
  let base;
  try {
    base = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Server did not bind: ${log}`)), 20000);
      server.once("error", error => { clearTimeout(timer); reject(error); });
      server.once("exit", code => { clearTimeout(timer); reject(new Error(`Server exited ${code}: ${log}`)); });
      server.stderr.on("data", () => {
        const address = /dashboard=(http:\/\/127\.0\.0\.1:\d+)\//.exec(log)?.[1];
        if (address) { clearTimeout(timer); resolve(address); }
      });
    });
    async function api(endpoint, value, expected = 200) {
      const response = await fetch(base + endpoint, value === undefined ? undefined : {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value)
      });
      const text = await response.text(); let result;
      try { result = JSON.parse(text); } catch { throw new Error(`${endpoint}: expected JSON, got ${response.status}: ${text}`); }
      assert.equal(response.status, expected, `${endpoint}: ${text}`); return result;
    }
    // Respect the same request spacing as the interactive picker. This does not
    // retry or conceal a 429, and never contacts an external Hub.
    async function inspect(source, extra = {}, expected = 200) {
      await pause(350); return api("/api/library/inspect", { source, ...extra }, expected);
    }
    async function add(value, expected = 202) {
      await pause(350); return api("/api/library", value, expected);
    }
    async function terminalJob(result) {
      const deadline = Date.now() + 12000;
      let job;
      do {
        job = await api(`/api/downloads/${encodeURIComponent(result.job.id)}`);
        if (!["running", "cancelling"].includes(job.state)) break;
        await pause(25);
      } while (Date.now() < deadline);
      return job;
    }
    async function finish(result) {
      if (!result.job) return result.entry;
      const job = await terminalJob(result);
      assert.equal(job.state, "succeeded", JSON.stringify(job));
      assert.equal(job.progress.revision, job.result.resolved_revision);
      assert.deepEqual(job.progress.assets.map(asset => asset.name).sort(), [...result.entry.files].sort());
      const entry = (await api("/api/library")).items.find(item => item.id === result.entry.id);
      assert(entry, "completed acquisition remains in the Library");
      assert.equal(entry.availability, "downloaded"); assert.equal(entry.can_delete_files, true);
      assert.equal(entry.storage, "shared_hf_cache"); return entry;
    }
    async function complete(query, scope = "all", revision = "main") {
      return api(`/api/sources/complete?q=${encodeURIComponent(query)}&scope=${scope}&revision=${encodeURIComponent(revision)}`);
    }

    if (followup) {
      const result = await followup.run({ api, inspect, add, finish, complete, base, root, cache, commit,
        requests, checks, originalWeights: repos.get("fixture/encoding").versions.get(commit).get("model.safetensors").bytes,
        browser: process.argv.includes("--browser") });
      server.kill("SIGTERM");
      const timeout = setTimeout(() => { if (server.exitCode === null && server.signalCode === null) server.kill("SIGKILL"); }, 5000);
      try { await exited; } finally { clearTimeout(timeout); }
      await followup.reopen({ root, workspace, env, alias: result.restartAlias, nativePath: result.nativePath });
      checks.push("completed native alias survives restart after its BF16 source cache is removed");
      assert.deepEqual(mockErrors, []);
      const summary = { result: "passed", mode: "followup-only", root, checks, requests: requests.length };
      fs.writeFileSync(path.join(root, "result.json"), JSON.stringify(summary, null, 2));
      console.log(JSON.stringify(summary, null, 2)); return;
    }

    if (process.argv.includes("--browser-only")) {
      await browserAcceptance(base, localAdapter());
      const state = await api("/api/status");
      assert.equal(state.instance_id, null); assert.equal(state.ready, false);
      assert.equal(state.downloads.jobs.some(job => ["running", "cancelling"].includes(job.state)), false);
      assert.deepEqual(mockErrors, []);
      const summary = { result: "passed", mode: "browser-only", root, checks, requests: requests.length };
      fs.writeFileSync(path.join(root, "result.json"), JSON.stringify(summary, null, 2));
      console.log(JSON.stringify(summary, null, 2)); return;
    }

    const idle = await api("/api/status");
    assert.equal(idle.instance_id, null); assert.equal(idle.ready, false);
    const discovery = await api("/api/discovery");
    assert(discovery.devices.some(device => device.value === discovery.default_device));
    assert(discovery.families.some(family => family.id === "qwen3-tts"));
    assert(discovery.quantization_formats.length > 0);
    checks.push("compiled discovery route and owner catalogs");

    const standardPlan = await inspect(standard.id);
    assert.equal(standardPlan.revision, commit); assert.equal(standardPlan.requires_selection, false);
    assert.equal(standardPlan.entrypoint, "");
    assert.deepEqual([...standardPlan.selected_files].sort(), ["chat_template.jinja", "config.json", "model.safetensors", "tokenizer.json"]);
    assert.deepEqual(payloads(standard.id), [], "inspection must not acquire weights");
    const registered = await add({ alias: "chat", source: standard.id, download: false }, 200);
    assert.equal(registered.job, null); assert.equal(registered.entry.availability, "registered");
    assert.deepEqual(payloads(standard.id), []);
    await api("/api/models/resolve", { model: "@chat" }, 400);
    assert.equal((await complete("@chat", "library")).items.find(item => item.value === "@chat").cached, false);
    standard.versions.get(commit).get("model.safetensors").failOnce = true;
    const chat = await finish(await add({ alias: "chat", source: standard.id, download: true }));
    assert.equal(chat.local_path, knownSnapshot(standard.id));
    assert.deepEqual(payloads(standard.id), ["model.safetensors", "model.safetensors"],
      "the same Library job retries a transient GET failure");
    assert.equal(fs.existsSync(path.join(chat.local_path, "README.md")), false);
    const noRepeat = requests.length;
    const cached = await add({ alias: "chat", source: standard.id, download: true }, 200);
    assert.equal(cached.job, null); assert.deepEqual(payloads(standard.id, noRepeat), []);
    assert.equal((await complete("@chat", "library")).items.find(item => item.value === "@chat").cached, true);
    const cacheOnlyStart = requests.length;
    const cacheOnlyAlias = await add({ alias: "chat-cached", source: `https://hf.co/${standard.id}/tree/${commit}`, download: false }, 200);
    assert.equal(cacheOnlyAlias.entry.requested_revision, commit);
    await add({ alias: "chat-cached", source: standard.id, revision: "main", download: false }, 409);
    await add({ alias: "chat-cached", source: standard.id, download: true }, 200);
    assert.equal(requests.length, cacheOnlyStart, "a pinned URL shares the branch inspection and rechecks disk locally");
    assert.equal(cacheOnlyAlias.job, null); assert.equal(cacheOnlyAlias.entry.availability, "downloaded");
    assert.equal(cacheOnlyAlias.entry.local_path, chat.local_path);
    assert.deepEqual(payloads(standard.id, cacheOnlyStart), [], "registering a complete cached selection needs no tensor transfer or job");
    const cachedPlan = await inspect(standard.id);
    assert.equal(cachedPlan.requested_revision, "main");
    assert(cachedPlan.files.filter(file => file.selected).every(file => file.cached), "reusing inspection metadata must refresh its file cache hints");
    assert.equal(cachedPlan.files.find(file => file.path === "README.md").cached, false);
    checks.push("canonical selection, registration without transfer, tracked download and idempotent cache reuse");

    const shardedPlan = await inspect("fixture/sharded");
    assert.equal(shardedPlan.requires_selection, false);
    assert.deepEqual([...shardedPlan.selected_files].sort(), ["config.json", "model.safetensors.index.json", "part-1.safetensors", "part-2.safetensors", "tokenizer.json"]);
    const sharded = await finish(await add({ alias: "sharded", source: "fixture/sharded", download: true }));
    assert.deepEqual(payloads("fixture/sharded"), ["part-1.safetensors", "part-2.safetensors"]);
    const evicted = path.join(sharded.local_path, "part-2.safetensors");
    fs.unlinkSync(fs.realpathSync(evicted));
    const missing = (await api("/api/library")).items.find(item => item.id === "sharded");
    assert.notEqual(missing.availability, "downloaded", "one present snapshot directory does not prove complete files");
    assert.equal((await complete("@sharded", "library")).items.find(item => item.value === "@sharded").cached, false);
    await api("/api/models/resolve", { model: "@sharded" }, 400);
    const repairStart = requests.length;
    await finish(await add({ alias: "sharded", source: "fixture/sharded", download: true }));
    assert.deepEqual(payloads("fixture/sharded", repairStart), ["part-2.safetensors"]);
    checks.push("shared index parser, required shards and complete-cache detection after eviction");

    const variants = await inspect("fixture/variants");
    assert.equal(variants.requires_selection, true); assert.equal(variants.selected_files.length, 0);
    assert(variants.groups.some(group => group.files.length === 2));
    const unselected = await add({ alias: "undecided", source: "fixture/variants", download: true }, 409);
    assert.equal(unselected.error.code, "library_selection_required");
    const q8 = await finish(await add({ alias: "q8", source: "fixture/variants", files: ["model-Q8_0.gguf"], entrypoint: "model-Q8_0.gguf", download: true }));
    assert(q8.local_path.endsWith("/model-Q8_0.gguf"));
    assert.deepEqual(payloads("fixture/variants"), ["model-Q8_0.gguf"]);
    await add({ alias: "q8", source: "fixture/variants", files: ["model-Q4_K_M.gguf"], entrypoint: "model-Q4_K_M.gguf", download: true }, 409);
    const q4 = { alias: "q4", source: "fixture/variants/model-Q4_K_M.gguf", download: true };
    const weight = repos.get("fixture/variants").versions.get(commit).get("model-Q4_K_M.gguf");
    weight.shortOnce = true;
    const failed = await terminalJob(await add(q4));
    assert.equal(failed.state, "failed", JSON.stringify(failed));
    assert.match(failed.error, /download size mismatch/);
    assert.equal(fs.existsSync(path.join(cache, "models--fixture--variants", "blobs", weight.oid)), false);
    const exact = await finish(await add(q4));
    checks.push("short Library GET is rejected before cache publication and a fresh job can retry");
    assert(exact.local_path.endsWith("/model-Q4_K_M.gguf"));
    const split = await finish(await add({ alias: "split", source: "fixture/variants/split-Q8_0-00002-of-00002.gguf", download: true }));
    assert(split.local_path.endsWith("/split-Q8_0-00002-of-00002.gguf"));
    assert.deepEqual(payloads("fixture/variants"), ["model-Q4_K_M.gguf", "model-Q4_K_M.gguf", "model-Q8_0.gguf", "split-Q8_0-00001-of-00002.gguf", "split-Q8_0-00002-of-00002.gguf"]);
    await add({ alias: "partial-split", source: "fixture/variants", files: ["split-Q8_0-00001-of-00002.gguf"], entrypoint: "split-Q8_0-00001-of-00002.gguf", download: true }, 400);
    await add({ alias: "ambiguous", source: "fixture/variants", files: ["model-Q8_0.gguf", "model-Q4_K_M.gguf"], entrypoint: "", download: false }, 400);
    checks.push("explicit GGUF selection, exact-file shortcuts, numbered siblings and immutable alias bindings");

    const nested = { alias: "nested", source: "fixture/nested", subfolder: "weights", files: ["weights/a.gguf"], entrypoint: "weights/a.gguf", download: false };
    await add(nested, 200);
    for (const location of ["blob/main/weights/a.gguf", "tree/main"]) {
      const form = modelManager(async (url, options) => {
        const body = JSON.parse(options.body);
        if (url !== "/api/library") return api(url, body);
        const rejected = await api(url, body, 409);
        throw new Error(rejected.error.code);
      });
      form.aliasInput = nested.alias; form.aliasTouched = true; form.downloadNow = false;
      form.sourceInput = `https://hf.co/${nested.source}/${location}`;
      await pause(350); await form.addSource();
      if (form.currentInspection) {
        form.selectedFiles = nested.files; form.sourceEntrypoint = nested.entrypoint;
        await form.addSource();
      }
      assert.equal(form.addError, "library_alias_exists", location);
    }
    checks.push("dashboard exact and reviewed URL roots cannot replay a nested alias");

    const components = await inspect("fixture/components");
    assert.equal(components.requires_selection, true); assert.equal(components.groups.length, 2);
    const encoderFiles = ["text_encoder/config.json", "text_encoder/model.safetensors"];
    const decoderFiles = ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"];
    const encoder = await finish(await add({ alias: "encoder", source: "fixture/components", files: encoderFiles, entrypoint: "text_encoder", download: true }));
    assert.deepEqual(payloads("fixture/components"), ["text_encoder/model.safetensors"]);
    const decoder = await finish(await add({ alias: "vae", source: "fixture/components", files: decoderFiles, entrypoint: "vae", download: true }));
    assert.equal(encoder.source, decoder.source); assert.notEqual(encoder.local_path, decoder.local_path);
    assert.equal(path.dirname(encoder.local_path), path.dirname(decoder.local_path));
    assert.deepEqual(payloads("fixture/components"), ["text_encoder/model.safetensors", "vae/diffusion_pytorch_model.safetensors"]);
    const speech = await inspect("fixture/speech");
    assert.equal(speech.requires_selection, true, "nested speech codec must not be omitted by a root-only automatic choice");
    assert.equal(speech.groups.length, 2);
    checks.push("independent component aliases share one snapshot and nested codecs require selection");

    const shards = await inspect("fixture/adapter-shards");
    assert(shards.requires_selection); assert.deepEqual(shards.groups, []);
    const shardedAdapter = { alias: "raw-adapter", source: shards.source, files: Object.keys(adapterShards), entrypoint: "" };
    await add({ ...shardedAdapter, kind: "adapter", download: true }, 400);
    const index = "adapter_model.safetensors.index.json";
    for (const kind of ["model", "adapter"]) {
      await add({ ...shardedAdapter, kind, entrypoint: index, download: true }, 400);
    }
    assert.deepEqual(payloads(shards.source), []);
    await add({ alias: "adapter-index", source: shards.source, files: [index], kind: "file", download: false }, 200);
    await finish(await add({ ...shardedAdapter, kind: "directory", download: true }));
    const both = await inspect("fixture/adapter-both");
    assert.deepEqual(both.groups.map(group => group.files), [["adapter_config.json", "adapter_model.safetensors"]]);
    checks.push("only plain adapters are checkpoints; sharded adapters remain available as assets");

    const adapterPath = localAdapter();
    const beforeLocal = requests.length;
    const adapter = await api("/api/library", { alias: "adapter", source: adapterPath, download: false }, 200);
    assert.equal(adapter.entry.availability, "local"); assert.equal(adapter.entry.local_path, adapterPath);
    const text = await api("/api/models/resolve", { model: "@chat", adapter: "@adapter", chat_assets: "@chat",
      overrides: { cache_mode: "resident", spec_type: "auto", spec_draft_model: "@chat" } });
    assert.equal(text.form_values.model, chat.local_path); assert.equal(text.form_values.adapter, adapterPath);
    assert.equal(text.form_values.chat_assets, chat.local_path); assert.equal(text.form_values.overrides.spec_draft_model, chat.local_path);
    assert.equal(text.form_values.served_model_name, "@chat+@adapter");
    const image = await api("/api/images/resolve", { profile: "alias-image", overrides: {
      processor: "@encoder", text_encoder: "@encoder", transformer: "@encoder", decoder: "@vae", scheduler: "@vae",
      text_encoder_weights: "@encoder/model.safetensors", decoder_weights: "@vae/diffusion_pytorch_model.safetensors",
      text_encoder_adapter: "@adapter", denoiser_adapter: { path: "@adapter", strength: 0.5 }
    } });
    assert.equal(image.form_values.overrides.text_encoder, encoder.local_path);
    assert.equal(image.form_values.overrides.decoder, decoder.local_path);
    assert.equal(image.form_values.overrides.text_encoder_weights, path.join(encoder.local_path, "model.safetensors"));
    assert.equal(image.form_values.overrides.denoiser_adapter.path, adapterPath);
    const voice = await api("/api/speech/resolve", { profile: "alias-speech", overrides: { source: "@chat", designer_source: "@encoder", adapter: "@adapter" } });
    assert.equal(voice.form_values.overrides.source, chat.local_path);
    assert.equal(voice.form_values.overrides.designer_source, encoder.local_path);
    assert.equal(voice.form_values.overrides.adapter, adapterPath);
    assert.equal(requests.length, beforeLocal, "alias previews and local registration do not contact the Hub");
    const children = await complete("@encoder/", "local");
    assert(children.items.some(item => item.value === "@encoder/model.safetensors"));
    const local = await complete(path.join(root, "local-a"), "filesystem");
    assert(local.items.some(item => item.value === adapterPath + "/"));
    checks.push("alias expansion in text/image/speech/adapters and server-path completion without network");

    await pause(350);
    const hubFiles = await complete("fixture/components/text_encoder/", "hub", commit);
    assert(hubFiles.items.some(item => item.file === "text_encoder/model.safetensors" && item.cached === true));
    await pause(350);
    const hubRepos = await complete("fixture", "hub");
    assert(hubRepos.items.some(item => item.value === "fixture/standard"));
    checks.push("repository and org/repo/file completion with acquired-file cache hints");

    const shadow = path.join(root, standard.id);
    fs.mkdirSync(shadow, { recursive: true });
    const bare = await add({ alias: "bare", source: standard.id, download: false }, 200);
    assert.equal(bare.entry.local_path, shadow);
    const manager = modelManager((url, options) => api(url, options?.body && JSON.parse(options.body)));
    manager.$refs = { addDialog: { close() {} } };
    manager.sourceInput = `https://hf.co/${standard.id}/tree/main`;
    manager.aliasInput = "pinned"; manager.aliasTouched = true;
    await manager.addSource();
    assert.equal(manager.currentInspection?.revision, commit, manager.addError);
    standard.versions.set(laterCommit, new Map([["other.gguf", { bytes: Buffer.from("new revision"), oid: "c".repeat(40) }]]));
    standard.current = laterCommit;
    await manager.addSource();
    assert.equal(manager.addError, "");
    const pinned = manager.library.find(item => item.id === "pinned");
    assert.equal(pinned.local_path, chat.local_path); assert.equal(pinned.revision, commit);
    assert.equal(pinned.requested_revision, commit);
    checks.push("dashboard URL keeps its inspected pin despite a moving branch and a same-named local directory");
    await inspect("fixture/invalid-index", {}, 400);
    assert.deepEqual(payloads("fixture/invalid-index"), []);
    await add({ alias: "bad-path", source: "fixture/variants", files: ["../escape.gguf"], entrypoint: "../escape.gguf", download: false }, 400);
    await add({ alias: "bad-entry", source: "fixture/components", files: encoderFiles, entrypoint: "missing", download: false }, 400);
    await api("/api/models/resolve", { model: "@encoder/../outside" }, 400);
    await api("/api/models/resolve", { model: "@does-not-exist" }, 400);
    checks.push("invalid indexes/paths/bindings fail before transfer");

    const finalStatus = await api("/api/status");
    assert.equal(finalStatus.instance_id, null); assert.equal(finalStatus.ready, false);
    assert.equal(finalStatus.downloads.jobs.some(job => ["running", "cancelling"].includes(job.state)), false);
    const advertised = await api("/models");
    assert.equal(JSON.stringify(advertised).includes("\"q8\""), false, "generic Library assets must not be advertised as chat models");
    assert.deepEqual(mockErrors, []);
    checks.push("acquisition remains independent of model loading and chat advertising");
    fs.writeFileSync(path.join(root, "http-result.json"), JSON.stringify({ result: "passed", checks, requests: requests.length }, null, 2));
    if (process.argv.includes("--browser")) await browserAcceptance(base, adapterPath);
    const summary = { result: "passed", root, checks, requests: requests.length,
      payload_requests: requests.filter(request => request.method === "GET" && request.file && /\.(?:safetensors|gguf|bin)$/.test(request.file)).length };
    fs.writeFileSync(path.join(root, "result.json"), JSON.stringify(summary, null, 2));
    console.log(JSON.stringify(summary, null, 2));
  } finally {
    if (server.exitCode === null && server.signalCode === null) server.kill("SIGTERM");
    const terminate = setTimeout(() => { if (server.exitCode === null && server.signalCode === null) server.kill("SIGKILL"); }, 5000);
    try { await exited; } finally { clearTimeout(terminate); }
    mock.closeAllConnections(); await new Promise(resolve => mock.close(resolve));
    fs.writeFileSync(path.join(root, "server.log"), log);
    fs.writeFileSync(path.join(root, "requests.json"), JSON.stringify(requests, null, 2));
    fs.writeFileSync(path.join(root, "mock-errors.json"), JSON.stringify(mockErrors, null, 2));
  }
}
main().catch(error => { console.error(error); console.error(`Evidence: ${root}`); process.exitCode = 1; });
