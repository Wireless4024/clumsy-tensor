"use strict";
// Real browser + native fixture acceptance. Model metadata and numerical responses are never mocked.
// CLUMSY_TTS_VOICES_REFERENCE is the prepared seeded Base/VoiceDesign reference directory.
// See MANUAL_TESTS.md; CLUMSY_DEVICE defaults to cpu and CLUMSY_PLAYWRIGHT is reusable.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");

const workspace = path.resolve(__dirname, "../..");
const target = path.join(workspace, "target");
fs.mkdirSync(target, { recursive: true });
const root = fs.mkdtempSync(path.join(target, "speech-voices-browser-"));
const profiles = path.join(root, "profiles");
const profileId = "voice-browser", voiceId = "browser-narrator", alias = "voices-fixture";
const device = process.env.CLUMSY_DEVICE || "cpu";
const jobTimeout = Number(process.env.CLUMSY_TTS_TIMEOUT_MS || 300000);
const origins = new Set(), errors = [], remote = [], posted = [], processes = [];
let browser, page, current;

function linkOrCopy(source, destination) {
  try { fs.linkSync(source, destination); }
  catch (error) {
    if (error.code !== "EXDEV" && error.code !== "EPERM") throw error;
    fs.copyFileSync(source, destination);
  }
}
function bundle(reference, kind, codec, name = kind) {
  const source = path.join(reference, kind, "model");
  const destination = path.join(root, name);
  assert(fs.existsSync(path.join(source, "config.json")), `missing prepared ${kind} model: ${source}`);
  fs.mkdirSync(destination);
  for (const entry of fs.readdirSync(source, { withFileTypes: true })) {
    if (entry.isFile()) linkOrCopy(path.join(source, entry.name), path.join(destination, entry.name));
  }
  assert(fs.existsSync(path.join(destination, "model.safetensors")), "fixture needs generator weights");
  fs.symlinkSync(codec, path.join(destination, "speech_tokenizer"), "dir");
  return destination;
}
async function startServer() {
  const env = { ...process.env };
  delete env.CLUMSY_TRACE_FILE; delete env.CLUMSY_PLACEMENT;
  const child = spawn(process.env.CLUMSY_INFERENCE_BIN || path.join(workspace, "target/debug/clumsy-inference"),
    ["serve", "--listen", "127.0.0.1:0", "--profiles-dir", profiles],
    { cwd: workspace, env, stdio: ["ignore", "ignore", "pipe"] });
  const record = { child, log: "", number: processes.length + 1 };
  processes.push(record);
  child.stderr.on("data", data => { record.log += data; });
  const base = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Server did not bind: ${record.log}`)), 20000);
    child.once("error", error => { clearTimeout(timer); reject(error); });
    child.once("exit", code => { clearTimeout(timer); reject(new Error(`Server exited ${code}: ${record.log}`)); });
    const check = () => {
      const address = /dashboard=(http:\/\/127\.0\.0\.1:\d+)\//.exec(record.log)?.[1];
      if (address) { clearTimeout(timer); resolve(address); }
    };
    child.stderr.on("data", check); check();
  });
  record.base = base; origins.add(base); current = record;
  return record;
}
async function stopServer(record) {
  if (!record) return;
  const child = record.child;
  if (child.exitCode === null && child.signalCode === null) {
    child.kill("SIGTERM");
    await new Promise(resolve => {
      if (child.exitCode !== null || child.signalCode !== null) return resolve();
      const timer = setTimeout(() => child.kill("SIGKILL"), 10000);
      child.once("exit", () => { clearTimeout(timer); resolve(); });
    });
  }
  fs.writeFileSync(path.join(root, `server-${record.number}.log`), record.log);
}
async function jsonRequest(method, route, body) {
  const response = await fetch(current.base + route, {
    method, headers: { "Content-Type": "application/json" },
    ...(body === undefined ? {} : { body: JSON.stringify(body) })
  });
  const value = await response.json();
  return { code: response.status, value };
}
async function status() {
  const result = await jsonRequest("GET", "/api/status");
  assert.equal(result.code, 200, JSON.stringify(result.value));
  return result.value;
}
async function waitStatus(predicate, description, timeout = jobTimeout) {
  const deadline = Date.now() + timeout;
  let value;
  while (Date.now() < deadline) {
    value = await status();
    if (predicate(value)) return value;
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  throw new Error(`Timed out waiting for ${description}: ${JSON.stringify(value)}`);
}
function idle(value) {
  return value.audio_speech?.busy === false && value.scheduler?.active === false && value.scheduler?.waiting === 0;
}
async function idleWithoutOutput() {
  return waitStatus(value => idle(value) && value.speech_output?.managed_bytes === 0, "speech cleanup and output release");
}
async function openPage() {
  page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
  page.setDefaultTimeout(20000);
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (/Alpine|Content Security Policy|Refused to/.test(message.text())) errors.push(message.text());
  });
  page.on("request", request => {
    const url = request.url();
    if (![...origins].some(origin => url.startsWith(origin + "/") || url.startsWith("blob:" + origin + "/"))
      && !url.startsWith("data:")) remote.push(url);
    if (request.method() === "POST" && ["/v1/audio/speech", "/api/speech/design", "/api/speech/voices", "/api/speech/configuration"].some(route => url === current.base + route)) {
      posted.push({ route: new URL(url).pathname, body: request.postDataJSON(), headers: request.headers() });
    }
  });
  const response = await page.goto(current.base);
  const csp = response.headers()["content-security-policy"];
  assert(!csp.includes("unsafe-"), "speech must use the served strict CSP");
  assert(csp.includes("media-src 'self' blob:"), "WAV object URLs need the explicit media CSP");
  await page.waitForFunction(() => window.Alpine && Alpine.$data(document.body).connected);
  await page.locator("#management-tab").click();
  await page.locator("#speech-tab").click();
  await page.waitForFunction(() => {
    const speech = Alpine.$data(document.querySelector("#speech-panel"));
    return speech.schemas?.speech && speech.preview && !speech.resolving;
  });
}
async function speechState(predicate) {
  await page.waitForFunction(predicate, undefined, { timeout: jobTimeout });
}
async function field(name, value) {
  const selector = "#speech-overrides-" + name;
  const advanced = page.locator("#speech-advanced");
  if (await page.locator(selector).evaluate(element => Boolean(element.closest(".schema-advanced")))
    && !await advanced.evaluate(element => element.open)) await advanced.locator("summary").first().click();
  const inherit = page.locator(selector + "-inherit");
  if (await inherit.count() && await inherit.isChecked()) await inherit.uncheck();
  const automatic = page.locator(selector + "-automatic");
  if (await automatic.count() && await automatic.innerText() === "Set a value") await automatic.click();
  if (typeof value === "boolean") await page.locator(selector).setChecked(value);
  else await page.locator(selector).fill(String(value));
}
async function configureFromUi() {
  const response = page.waitForResponse(response =>
    response.url() === current.base + "/api/speech/configuration" && response.request().method() === "POST",
    { timeout: jobTimeout });
  await page.locator("#speech-configure").click();
  const result = await response;
  assert.equal(result.status(), 200, await result.text());
  await speechState(() => {
    const speech = Alpine.$data(document.querySelector("#speech-panel"));
    return speech.configured && !speech.busy && speech.capabilities.voice_design;
  });
  assert.equal(await page.locator("#speech-playground-tab").getAttribute("aria-selected"), "true");
}
async function reloadActiveProfile(order) {
  // Delay one real response to exercise both initialization orders. Resolution
  // and numerical requests still reach the native server without mocks.
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const pending = new Set(), url = current.base + (order === "catalog-first" ? "/api/status" : "/api/speech/profiles");
  const handler = route => {
    const work = gate.then(() => route.continue());
    pending.add(work);
    return work.finally(() => pending.delete(work));
  };
  await page.route(url, handler);
  try {
    await page.reload();
    if (order === "catalog-first") {
      await speechState(() => {
        const speech = window.Alpine?.$data(document.querySelector("#speech-panel"));
        return speech?.preview?.profile === "aaa-inactive" && !speech.resolving;
      });
      release();
    }
    await speechState(() => {
      const speech = window.Alpine?.$data(document.querySelector("#speech-panel"));
      return speech?.configured && speech.preview?.profile === "voice-browser" && !speech.resolving;
    });
    const editor = await page.evaluate(() => {
      const speech = Alpine.$data(document.querySelector("#speech-panel"));
      return { error: speech.error, profile: speech.preview?.profile,
        body: speech.form?.value(), liveBudget: speech.speech?.configuration?.weight_budget };
    });
    assert.equal(editor.error, "");
    assert.equal(editor.profile, profileId);
    assert.equal(Number.isSafeInteger(editor.liveBudget), false, "exercise the native u64 budget boundary");
    assert.deepEqual(editor.body, { profile: profileId, overrides: {} },
      "a hard reload must resolve saved intent without resubmitting native u64 defaults");
  } finally {
    release();
    await Promise.all([...pending]);
    await page.unroute(url, handler);
  }
  await page.locator("#management-tab").click();
  await page.locator("#speech-tab").click();
  const saved = page.waitForResponse(response =>
    response.url() === current.base + "/api/speech/defaults" && response.request().method() === "POST");
  await page.locator("#save-speech-defaults").click();
  const response = await saved;
  assert.equal(response.status(), 200, await response.text());
  assert.deepEqual(response.request().postDataJSON(), { profile: profileId, overrides: {} });
  await speechState(() => !Alpine.$data(document.querySelector("#speech-panel")).busy);
  await page.locator("#speech-playground-tab").click();
}
function assertWav(bytes) {
  assert(bytes.length > 56 && bytes.length <= 56 + 3 * 1920 * 4, `unexpected WAV size: ${bytes.length}`);
  assert.equal(bytes.toString("ascii", 0, 4), "RIFF");
  assert.equal(bytes.readUInt32LE(4), bytes.length - 8);
  assert.equal(bytes.toString("ascii", 8, 16), "WAVEfmt ");
  assert.equal(bytes.readUInt16LE(20), 3, "native IEEE F32 WAV");
  assert.equal(bytes.readUInt16LE(22), 1);
  assert.equal(bytes.readUInt32LE(24), 24000);
  assert.equal(bytes.readUInt32LE(52), bytes.length - 56);
  const samples = (bytes.length - 56) / 4;
  assert.equal(samples % 1920, 0);
  for (let offset = 56; offset < bytes.length; offset += 4) {
    const sample = bytes.readFloatLE(offset);
    assert(Number.isFinite(sample) && Math.abs(sample) <= 1);
  }
  return samples;
}
async function audioBytes(label) {
  // Inspect the exported Blob through the same download control users use.
  const pending = page.waitForEvent("download");
  await page.getByRole("link", { name: label, exact: true }).click();
  const download = await pending;
  assert.equal(await download.failure(), null);
  return fs.readFileSync(await download.path());
}
async function playAudio(selector, samples) {
  const result = await page.locator(selector).evaluate(async element => {
    const ended = new Promise((resolve, reject) => {
      element.addEventListener("ended", resolve, { once: true });
      element.addEventListener("error", () => reject(new Error(element.error?.message || "audio decode failed")), { once: true });
    });
    await element.play();
    let timer;
    try {
      await Promise.race([ended, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("audio playback did not finish")), 20000);
      })]);
    } finally { clearTimeout(timer); }
    return { duration: element.duration, ended: element.ended, time: element.currentTime, error: element.error?.code || null };
  });
  assert.equal(result.error, null);
  assert.equal(result.ended, true, "browser decoded and played the fixture WAV");
  assert(result.time > 0);
  assert(Math.abs(result.duration - samples / 24000) < 0.02);
}
async function generateSpeech(input, outputName) {
  await page.locator("#speech-input").fill(input);
  await page.locator("#speech-voice").selectOption(voiceId);
  await page.locator("#speech-seed").fill("721");
  const response = page.waitForResponse(response =>
    response.url() === current.base + "/v1/audio/speech" && response.request().method() === "POST",
    { timeout: jobTimeout });
  await page.locator("#speech-start").click();
  const result = await response;
  assert.equal(result.status(), 200, result.status() === 200 ? "" : await result.text());
  assert.equal(result.headers()["content-type"], "audio/wav");
  const wav = await audioBytes("Download WAV"), samples = assertWav(wav);
  fs.writeFileSync(path.join(root, outputName), wav);
  await page.locator("#speech-audio").waitFor({ state: "visible" });
  await playAudio("#speech-audio", samples);
  await idleWithoutOutput();
  const actual = posted.filter(item => item.route === "/v1/audio/speech").at(-1);
  assert.deepEqual(actual.body, { model: alias, voice: voiceId, input, response_format: "wav" });
  assert.equal(JSON.parse(actual.headers["x-clumsy-options"]).language, "english");
  assert.equal(JSON.parse(actual.headers["x-clumsy-options"]).seed, 721);
}
async function rejectsWithoutJob(body, message) {
  const before = await idleWithoutOutput();
  const result = await jsonRequest("POST", "/v1/audio/speech", body);
  assert.equal(result.code, 400, message + ": " + JSON.stringify(result.value));
  const after = await status();
  assert.equal(after.audio_speech.job?.id, before.audio_speech.job?.id, message + " must not start a numerical job");
  assert.equal(after.audio_speech.busy, false);
  assert.equal(after.scheduler.active, false);
  assert.equal(after.speech_output.managed_bytes, 0);
  return result.value;
}

async function main() {
  const reference = process.env.CLUMSY_TTS_VOICES_REFERENCE;
  assert(reference, "Set CLUMSY_TTS_VOICES_REFERENCE to the prepared generator-reference directory.");
  const codec = path.join(workspace, "clumsy-transformer/tests/fixtures/generated/qwen3_tts_synthesis/model/speech_tokenizer");
  assert(fs.existsSync(path.join(codec, "model.safetensors")), "Generate the existing seeded qwen3_tts_synthesis codec fixture first.");
  const baseModel = bundle(path.resolve(reference), "base", codec);
  const designModel = bundle(path.resolve(reference), "voice_design", codec);
  try {
    await startServer();
    browser = await chromium.launch({ headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
    await openPage();
    await page.locator("#speech-profile-id").fill(profileId);
    await page.locator("#speech-panel").getByRole("button", { name: "Open / create profile", exact: true }).click();
    await speechState(() => {
      const speech = Alpine.$data(document.querySelector("#speech-panel"));
      return speech.preview?.profile === "voice-browser" && !speech.resolving;
    });
    await field("source", baseModel);
    await field("designer_source", designModel);
    await field("model", alias);
    await field("device", device);
    await field("offline", true);
    await field("max_frames", 3);
    await configureFromUi();
    const firstConfig = (await status()).audio_speech;
    assert.equal(firstConfig.capabilities.model_type, "base");
    assert.equal(firstConfig.capabilities.voice_design, true);
    assert.equal(firstConfig.configuration.source, baseModel);
    assert.equal(firstConfig.configuration.designer_source, designModel);
    assert.equal(firstConfig.configuration.model, alias);
    const savedProfilePath = path.join(profiles, "speech", profileId, "speech.json");
    const initialSettings = JSON.parse(fs.readFileSync(savedProfilePath)).settings;
    assert.equal(initialSettings.source, baseModel);
    assert.equal(initialSettings.designer_source, designModel);
    assert.equal(initialSettings.max_frames, 3);
    const inactive = await jsonRequest("POST", "/api/speech/defaults", {
      profile: "aaa-inactive", overrides: { source: baseModel, designer_source: designModel,
        model: "inactive-voices", device, offline: true, max_frames: 3 }
    });
    assert.equal(inactive.code, 200, JSON.stringify(inactive.value));
    await reloadActiveProfile("status-first");
    await reloadActiveProfile("catalog-first");

    await page.locator("#speech-language").selectOption("english");
    await page.locator("#speech-seed").fill("721");
    const description = "A warm, clear narrator.", previewInput = "Hello. This is a voice preview.";
    await page.locator("#voice-description").fill(description);
    await page.locator("#voice-preview-input").fill(previewInput);
    const designResponse = page.waitForResponse(response =>
      response.url() === current.base + "/api/speech/design" && response.request().method() === "POST",
      { timeout: jobTimeout });
    await page.locator("#voice-design-start").click();
    const designed = await designResponse;
    assert.equal(designed.status(), 200, designed.status() === 200 ? "" : await designed.text());
    let previewId = designed.headers()["x-clumsy-preview-id"];
    assert(previewId, "design must return the retained preview identifier");
    let previewWav = await audioBytes("Download preview WAV");
    const previewSamples = assertWav(previewWav);
    fs.writeFileSync(path.join(root, "design-preview-before-reconfigure.wav"), previewWav);
    await page.locator("#voice-design-audio").waitFor({ state: "visible" });
    await playAudio("#voice-design-audio", previewSamples);
    const afterPreview = await waitStatus(idle, "completed voice preview");
    assert(afterPreview.speech_output.managed_bytes >= previewWav.length, "the retained preview keeps its output lease");
    await page.screenshot({ path: path.join(root, "voice-preview.png"), fullPage: true });

    await page.locator("#management-tab").click();
    await page.locator("#speech-tab").click();
    await configureFromUi();
    await speechState(() => {
      const speech = Alpine.$data(document.querySelector("#speech-panel"));
      return !speech.busy && !speech.canSaveVoice && speech.designed === null;
    });
    assert.equal(await page.locator("#voice-save").count(), 0, "reapplying identical settings expires the old preview");
    await idleWithoutOutput();
    const discardedPreview = previewId;
    const replacementResponse = page.waitForResponse(response =>
      response.url() === current.base + "/api/speech/design" && response.request().method() === "POST",
      { timeout: jobTimeout });
    await page.locator("#voice-design-start").click();
    const replacement = await replacementResponse;
    assert.equal(replacement.status(), 200, replacement.status() === 200 ? "" : await replacement.text());
    previewId = replacement.headers()["x-clumsy-preview-id"];
    assert(previewId && previewId !== discardedPreview);
    previewWav = await audioBytes("Download preview WAV");
    assertWav(previewWav);
    fs.writeFileSync(path.join(root, "design-preview.wav"), previewWav);
    await waitStatus(idle, "replacement voice preview");

    await page.locator("#voice-name").fill("Browser narrator");
    await page.locator("#voice-id").fill(voiceId);
    const saveResponse = page.waitForResponse(response =>
      response.url() === current.base + "/api/speech/voices" && response.request().method() === "POST",
      { timeout: jobTimeout });
    await page.locator("#voice-save").click();
    const saved = await saveResponse;
    assert.equal(saved.status(), 201, await saved.text());
    const manifest = await saved.json();
    assert.equal(manifest.id, voiceId);
    assert.equal(manifest.name, "Browser narrator");
    assert.equal(manifest.description, description);
    assert.equal(manifest.input, previewInput);
    assert.equal(manifest.language, "english");
    assert.equal(manifest.seed, 721);
    assert.equal(manifest.mode, "x_vector_only");
    assert.equal(manifest.preparation_version, 1);
    assert.equal(manifest.embedding_dtype, "F32");
    assert.deepEqual(manifest.base, firstConfig.capabilities.identity);
    assert.deepEqual(manifest.designer, firstConfig.capabilities.designer_identity);
    const voiceDirectory = path.join(profiles, "speech", profileId, "voices", voiceId);
    assert.deepEqual(fs.readdirSync(voiceDirectory).sort(), ["prompt.safetensors", "reference.wav", "voice.json"]);
    assert.deepEqual(fs.readFileSync(path.join(voiceDirectory, "reference.wav")), previewWav, "saved reference preserves accepted preview samples");
    assert.deepEqual(JSON.parse(fs.readFileSync(path.join(voiceDirectory, "voice.json"))), manifest);
    const prompt = fs.readFileSync(path.join(voiceDirectory, "prompt.safetensors"));
    assert(prompt.length > 8 && prompt.length <= 65536);
    const headerLength = Number(prompt.readBigUInt64LE(0));
    assert(headerLength > 0 && headerLength + 8 < prompt.length);
    const promptHeader = JSON.parse(prompt.subarray(8, 8 + headerLength));
    assert.deepEqual(Object.keys(promptHeader), ["speaker_embedding"]);
    assert.equal(promptHeader.speaker_embedding.dtype, "F32");
    assert.deepEqual(promptHeader.speaker_embedding.shape, [manifest.embedding_size]);
    assert.equal(promptHeader.speaker_embedding.data_offsets[1] - promptHeader.speaker_embedding.data_offsets[0], manifest.embedding_size * 4);
    await idleWithoutOutput();
    await speechState(() => {
      const speech = Alpine.$data(document.querySelector("#speech-panel"));
      return !speech.busy && speech.voiceChoice === "browser-narrator"
        && speech.voices.some(voice => voice.id === "browser-narrator" && voice.compatible);
    });
    assert.equal(await page.locator("#voice-save").isDisabled(), true, "saved preview token is consumed");
    await generateSpeech("This is new text in the saved voice.", "saved-voice-speech.wav");
    await page.screenshot({ path: path.join(root, "saved-voice-speech.png"), fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({ path: path.join(root, "speech-mobile.png"), fullPage: true });

    await page.close(); page = null;
    await stopServer(current); current = null;
    await startServer();
    await openPage();
    assert.equal((await status()).audio_speech.configuration, null, "restart requires explicit profile selection");
    await page.locator("#speech-profile-picker").selectOption(profileId);
    await speechState(() => {
      const speech = Alpine.$data(document.querySelector("#speech-panel"));
      return speech.preview?.profile === "voice-browser" && !speech.resolving;
    });
    await configureFromUi();
    const reopen = posted.filter(item => item.route === "/api/speech/configuration").at(-1).body;
    assert.deepEqual(reopen, { profile: profileId, overrides: {} }, "reopen uses the saved profile without copying or changing its source");
    const restarted = (await status()).audio_speech;
    assert.deepEqual(restarted.capabilities.identity, manifest.base);
    const revised = await jsonRequest("POST", "/api/speech/configuration", {
      profile: profileId, overrides: { revision: "different-base-revision" }
    });
    assert.equal(revised.code, 200, JSON.stringify(revised.value));
    assert.deepEqual(revised.value.capabilities.identity, manifest.base);
    const voices = await jsonRequest("GET", "/api/speech/voices");
    assert.equal(voices.value.voices.find(voice => voice.id === voiceId)?.compatible, true);
    await speechState(() => Alpine.$data(document.querySelector("#speech-panel")).voices.some(
      voice => voice.id === "browser-narrator" && voice.compatible));
    await generateSpeech("The saved voice also works after restart.", "restarted-voice-speech.wav");
    await page.screenshot({ path: path.join(root, "restarted-voice.png"), fullPage: true });

    const normal = { model: alias, voice: voiceId, input: "A short check.", response_format: "wav" };
    const unknown = await rejectsWithoutJob({ ...normal, voice: "unknown-voice" }, "unknown voice");
    assert.equal(unknown.error.param, "voice");
    const wrongAlias = await rejectsWithoutJob({ ...normal, model: "gpt-4o-mini-tts" }, "wrong model alias");
    assert.equal(wrongAlias.error.param, "model");
    const changed = await jsonRequest("POST", "/api/speech/configuration", {
      profile: profileId, overrides: { source: bundle(path.resolve(reference), "base", codec, "other-base") }
    });
    assert.equal(changed.code, 200, JSON.stringify(changed.value));
    assert.notDeepEqual(changed.value.capabilities.identity, manifest.base);
    const listed = await jsonRequest("GET", "/api/speech/voices");
    const incompatible = listed.value.voices.find(voice => voice.id === voiceId);
    assert.equal(incompatible.compatible, false);
    assert.match(incompatible.reason, /different Base source or revision/);
    const mismatch = await rejectsWithoutJob(normal, "mismatched local Base source");
    assert.equal(mismatch.error.param, "voice");
    await speechState(() => Alpine.$data(document.querySelector("#speech-panel")).voices.some(
      voice => voice.id === "browser-narrator" && voice.compatible === false));
    await page.waitForFunction(() => document.querySelector('#speech-voice option[value="browser-narrator"]')?.disabled);
    assert.equal(await page.locator(`#speech-voice option[value="${voiceId}"]`).evaluate(option => option.disabled), true);
    const restored = await jsonRequest("POST", "/api/speech/configuration", { profile: profileId, overrides: {} });
    assert.equal(restored.code, 200, JSON.stringify(restored.value));
    assert.deepEqual(restored.value.capabilities.identity, manifest.base);
    const savedSettings = JSON.parse(fs.readFileSync(savedProfilePath)).settings;
    assert.equal(savedSettings.revision, initialSettings.revision);
    assert.equal(savedSettings.source, initialSettings.source);
    await idleWithoutOutput();
    assert.deepEqual(remote, [], "the UI must use only local runtime assets and its own Blob audio");
    assert.deepEqual(errors, [], "browser bindings and audio playback must obey the served CSP");
    const result = { result: "passed", browser: browser.version(), device, root,
      fixture: "seeded tiny models; this checks integration, not trained voice quality",
      checks: ["UI explicit Base/VoiceDesign configuration", "both catalog/status initialization orders", "hard reload and native u64 defaults",
        "same-profile reconfiguration expires a preview", "seeded actual native design",
        "browser WAV decoding and playback", "atomic named voice save and preserved reference",
        "portable single-key F32 prompt", "ordinary model/input/voice speech request",
        "saved-voice playback", "mobile layout", "restart and saved profile reuse",
        "unknown voice and model alias early rejection", "local voice survives Hub revision override",
        "different local Base source rejection",
        "compatible voice restored without changing defaults", "strict CSP and local assets"] };
    fs.writeFileSync(path.join(root, "result.json"), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result, null, 2));
  } catch (error) {
    if (page) {
      await page.screenshot({ path: path.join(root, "failure.png"), fullPage: true }).catch(() => {});
      console.error("Browser errors:", errors);
      console.error("Speech state:", await page.evaluate(() => {
        const speech = window.Alpine?.$data(document.querySelector("#speech-panel"));
        return speech && { pending: speech.pending, error: speech.error, message: speech.message,
          profile: speech.profile, configuration: speech.speech?.configuration, job: speech.speech?.job,
          voices: speech.voices, voiceChoice: speech.voiceChoice, form: speech.formDraft?.values,
          options: [...document.querySelectorAll("#speech-voice option")].map(option => ({
            value: option.value, text: option.textContent, disabled: option.disabled, html: option.outerHTML
          })) };
      }).catch(() => null));
    }
    throw error;
  } finally {
    if (browser) await browser.close();
    for (const record of processes) await stopServer(record);
    fs.writeFileSync(path.join(root, "processes.json"), JSON.stringify(processes.map(record => ({
      pid: record.child.pid, exitCode: record.child.exitCode, signalCode: record.child.signalCode,
      exited: !fs.existsSync(`/proc/${record.child.pid}`)
    })), null, 2));
  }
}
main().catch(error => { console.error(error); console.error(`Evidence: ${root}`); process.exitCode = 1; });
