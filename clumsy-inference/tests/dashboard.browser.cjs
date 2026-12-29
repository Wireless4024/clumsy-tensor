"use strict";
// Optional real-browser acceptance; see MANUAL_TESTS.md. No frontend build is needed.
// CLUMSY_IMAGE_MODEL adds image chat using a prepared CPU checkpoint with chat assets
// and at least 1024 context tokens. The selected executable must include image-io.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");
const { SchemaDraft } = require("../src/server/schema-form.js");

const workspace = path.resolve(__dirname, "../..");
const root = fs.mkdtempSync(path.join(workspace, "target/dashboard-browser-"));
const model = path.join(root, "model"), pendingModel = path.join(root, "pending-model");
fs.mkdirSync(model); fs.mkdirSync(pendingModel);
const modelFixture = process.env.CLUMSY_DASHBOARD_MODEL || path.join(workspace, "clumsy-transformer/tests/fixtures/generated/smollm3");
for (const name of ["config.json", "model.safetensors"]) {
  fs.copyFileSync(path.join(modelFixture, name), path.join(model, name));
}
const vocab = Object.fromEntries([["[UNK]", 0], ...Array.from({ length: 31 }, (_, index) => [`t${index + 1}`, index + 1])]);
fs.writeFileSync(path.join(model, "tokenizer.json"), JSON.stringify({ version: "1.0", truncation: null, padding: null,
  added_tokens: [{ id: 2, content: "t2", single_word: false, lstrip: false, rstrip: false, normalized: false, special: true }],
  normalizer: null, pre_tokenizer: { type: "WhitespaceSplit" }, post_processor: null, decoder: null,
  model: { type: "WordLevel", vocab, unk_token: "[UNK]" } }));
fs.writeFileSync(path.join(model, "chat_template.jinja"), "{% for message in messages %}{{ message.content }} {% endfor %}");
for (const name of ["config.json", "tokenizer.json", "chat_template.jinja"]) fs.copyFileSync(path.join(model, name), path.join(pendingModel, name));

async function main() {
  const env = { ...process.env }; delete env.CLUMSY_TRACE_FILE; delete env.CLUMSY_PLACEMENT;
  const server = spawn(process.env.CLUMSY_INFERENCE_BIN || path.join(workspace, "target/debug/clumsy-inference"),
    ["serve", "--listen", "127.0.0.1:0", "--profiles-dir", path.join(root, "profiles")],
    { cwd: workspace, env, stdio: ["ignore", "ignore", "pipe"] });
  let log = "", browser, page;
  const routeCleanup = [];
  let finishToolTransitions = () => {};
  const errors = [], remote = [], bodies = [], sessionWrites = [];
  server.stderr.on("data", data => { log += data; });
  try {
    const base = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Server did not bind: ${log}`)), 20000);
      server.once("error", error => { clearTimeout(timer); reject(error); });
      server.once("exit", code => { clearTimeout(timer); reject(new Error(`Server exited ${code}: ${log}`)); });
      server.stderr.on("data", () => {
        const address = /dashboard=(http:\/\/127\.0\.0\.1:\d+)\//.exec(log)?.[1];
        if (address) { clearTimeout(timer); resolve(address); }
      });
    });
    const status = async () => (await fetch(`${base}/api/status`)).json();
    // Check generated wire schemas against the real resolver, without acquiring
    // assets or opening a device. Dynamic model admission is a separate step.
    const schemas = await (await fetch(`${base}/api/configuration/schema`)).json();
    assert.equal(schemas.version, 1);
    const cases = [
      ["text", {}, true],
      ["text", { generation: null }, true],
      ["text", { overrides: { max_seq_len: null, kv_format: null, phase_memory: null, placement: null, weight_streaming: null } }, true],
      ["text", { overrides: { subfolder: "", phase_memory: { pinned_bytes: 2097153 } } }, true],
      ["text", { generation: { temperature: 0, top_p: 0.0000001 } }, true],
      ["text", { overrides: { device: "cuda:0" } }, true],
      ["text", { overrides: { device: " hip(2) " } }, true],
      ["text", { overrides: { device: "hip:-1" } }, false],
      ["text", { overrides: { device: null } }, false],
      ["text", { overrides: { lanes: 0 } }, false],
      ["text", { overrides: { max_seq_len: 1 } }, false],
      ["text", { overrides: { phase_memory: { unknown: 1 } } }, false],
      ["text", { overrides: { weight_streaming: { source: "disk", budget_mib: 1, slots: 1 } } }, false],
      ["text", { generation: { temperature: 0, top_p: 0 } }, false],
      ["text", { generation: { temperature: 0 } }, false],
      ["text", { unexpected: true }, false],
      ["image", {}, true],
      ["image", { overrides: { text_encoder_weights: null, phase_memory: { pinned_bytes: 2097153 } } }, true],
      ["image", { overrides: { max_steps: 2, max_pixels: 1024 } }, true],
      ["image", { profile: "../outside" }, false],
      ["image", { overrides: { device: null } }, false],
      ["image", { overrides: { phase_memory: null } }, false],
      ["image", { overrides: { max_steps: 1 } }, false],
      ["image", { overrides: { max_pixels: 1023 } }, false],
      ["image", { overrides: { max_tokens: 8193 } }, false],
      ["image", { overrides: { unknown: true } }, false],
    ];
    for (const [kind, fields, accepted] of process.argv.includes("--source-dialog-only") ? [] : cases) {
      const body = { ...(kind === "text" ? { model } : { profile: "schema-contract" }), ...fields };
      const draft = new SchemaDraft(schemas[kind], body);
      if (accepted) assert.deepEqual(draft.value(), body);
      else assert.throws(() => draft.value(), undefined, JSON.stringify(body));
      const result = await fetch(`${base}/api/${kind === "text" ? "models" : "images"}/resolve`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
      });
      assert.equal(result.ok, accepted, `${kind} schema/backend disagreement: ${JSON.stringify(body)}: ${await result.text()}`);
    }
    browser = await chromium.launch({ headless: true });
    page = await browser.newPage({ viewport: { width: 2560, height: 1440 } });
    page.setDefaultTimeout(10000);
    async function management(tab = "model") {
      await page.locator("#management-tab").click();
      await page.locator(`#${tab}-tab`).click();
    }
    async function playground(tab = "chat") {
      await page.locator(tab === "images" ? "#image-playground-tab" : tab === "speech" ? "#speech-playground-tab" : "#chat-tab").click();
    }
    async function editor(kind) {
      await management(kind === "text" ? "model" : "images");
      if (kind === "text" && await page.locator("#edit-model-settings").isVisible()) await page.locator("#edit-model-settings").click();
      return page.locator(kind === "text" ? "#text-configuration" : "#image-configuration");
    }
    async function loadFailure(error) {
      assert.equal(await page.locator("#management-tab").getAttribute("aria-selected"), "true");
      const popup = page.locator("#management-error");
      assert.equal(await popup.isVisible(), false, "a background load failure must not open a dialog");
      assert.equal(await page.locator("#model-load-error").isVisible(), true);
      assert.equal(await page.locator("#model-load-error").textContent(), error);
      assert.equal(await page.evaluate(() => Alpine.$data(document.body).message), "");
      assert.equal(await page.getByRole("button", { name: "Retry selected model", exact: true }).isEnabled(), true);
      await page.waitForResponse(`${base}/api/status`);
      await page.waitForResponse(`${base}/api/status`);
      assert.equal(await popup.isVisible(), false, "polling must not steal focus for a persistent failure");
      assert.equal(await page.locator("#model-load-error").textContent(), error);
    }
    async function setField(kind, field, value, mode = "value") {
      await editor(kind);
      const advanced = page.locator(`#${kind}-advanced`);
      const fieldControl = page.locator(`#${kind}-${field.startsWith("generation-") ? "generation" : field}-inherit`);
      const target = await fieldControl.count() ? fieldControl : page.locator(`#${kind}-${field}`);
      const inAdvanced = await target.count() && await target.evaluate(element => Boolean(element.closest(".schema-advanced")));
      if (inAdvanced && !await advanced.evaluate(element => element.open)) await advanced.locator("summary").first().click();
      if (field.startsWith("generation-")) {
        const group = page.locator("#" + kind + "-generation-inherit");
        if (await group.isChecked()) await group.uncheck();
        const automatic = page.locator(`#${kind}-generation-automatic`);
        if (await automatic.count() && await automatic.innerText() === "Set a value") await automatic.click();
      }
      const selector = "#" + kind + "-" + field, control = page.locator(selector + "-inherit");
      if (mode === "inherit") { await control.check(); return; }
      const automatic = page.locator(selector + "-automatic");
      if (mode === "null") {
        if (await automatic.innerText() !== "Set a value") await automatic.click();
        assert.equal(await automatic.innerText(), "Set a value", "the owner-specific reset action must select null");
        return;
      }
      if (await control.count() && await control.isChecked()) await control.uncheck();
      if (await automatic.count() && await automatic.innerText() === "Set a value") await automatic.click();
      if (mode === "value") {
        if (typeof value === "boolean") await page.locator(selector).setChecked(value);
        else await page.locator(selector).fill(value);
      }
    }

    async function rejectsHiddenComposerSetting(selector, value) {
      const panel = page.locator("#reply-settings-dialog"), input = page.locator(selector);
      if (!await panel.evaluate(element => element.open)) await page.locator("#open-reply-settings").click();
      const previous = await input.inputValue(), prompt = await page.locator("#prompt").inputValue();
      await input.fill(value);
      assert.equal(await input.evaluate(element => element.validity.valid), false);
      await page.keyboard.press("Escape");
      await page.locator("#prompt").fill("t1");
      const writes = sessionWrites.length;
      await page.locator("#send").click();
      await page.waitForFunction(selector => document.activeElement === document.querySelector(selector), selector);
      assert.equal(await panel.evaluate(element => element.open), true, "invalid reply settings must be revealed");
      assert.equal(await input.isVisible(), true);
      assert.equal(await input.evaluate(element => element.validity.valid), false);
      assert.equal(await page.locator("#prompt").inputValue(), "t1", "validation preserves the unsent message");
      assert.equal(sessionWrites.length, writes, "invalid settings must not create a conversation or send a response");
      await input.fill(previous);
      await page.locator("#close-reply-settings").click();
      await page.locator("#prompt").fill(prompt);
    }

    async function editReply(selector, method, value) {
      await page.locator("#open-reply-settings").click();
      await page.locator(selector)[method](value);
      // Escape can preserve a temporarily invalid draft; Send must still validate it.
      await page.keyboard.press("Escape");
    }

    async function temporaryRoute(url, handler) {
      let stopping = false, removed = false;
      const pending = new Set();
      const wrapped = route => {
        if (stopping) return route.continue();
        const handling = Promise.resolve().then(() => handler(route));
        pending.add(handling);
        return handling.finally(() => pending.delete(handling));
      };
      await page.route(url, wrapped);
      const remove = async () => {
        if (removed) return;
        // Keep interception installed until its in-flight fetches finish.
        // New polls pass through while the existing handlers drain.
        stopping = true;
        await Promise.all(pending);
        await page.unroute(url, wrapped);
        removed = true;
      };
      routeCleanup.push(remove);
      return remove;
    }
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (/Alpine|Content Security Policy|Refused to|invalid form control.*not focusable/i.test(message.text())) errors.push(message.text()); });
    page.on("request", request => {
      if (!request.url().startsWith(base) && !request.url().startsWith(`blob:${base}/`) && !/^data:image\/(?:png|jpeg|webp);base64,/.test(request.url())) remote.push(request.url());
      if (request.method() === "POST" && /\/sessions\/[^/]+\/responses$/.test(request.url())) bodies.push(request.postDataJSON());
      if (request.method() === "POST" && /\/api\/sessions(?:\/|$)/.test(request.url())) sessionWrites.push(request.url());
    });
    const response = await page.goto(base);
    assert(!response.headers()["content-security-policy"].includes("unsafe-"));
    await page.waitForFunction(() => window.Alpine && Alpine.$data(document.body).connected);
    assert.equal(await page.evaluate(() => Alpine.version), "3.17.5");
    const reasoningHistory = await page.evaluate(() => {
      const rows = [
        {type:"reasoning",status:"completed",content:[{type:"reasoning_text",text:"Compare two choices.\n"},{type:"reasoning_text",text:"Use the shorter route."}]},
        {type:"reasoning",status:"incomplete",content:[{type:"reasoning_text",text:"Unfinished thought."}]},
        {type:"message",role:"assistant",content:[{type:"output_text",text:"Ready."}]}
      ].map(item => renderItem(item));
      const result = rows.map(({article}) => ({label:article.querySelector(".message-role")?.textContent,
        text:article.querySelector(".message-text")?.textContent, tool:article.classList.contains("tool")}));
      for (const {article} of rows) article.remove();
      return result;
    });
    assert.deepEqual(reasoningHistory, [
      {label:"Reasoning",text:"Compare two choices.\nUse the shorter route.",tool:false},
      {label:"Reasoning · incomplete",text:"Unfinished thought.",tool:false},
      {label:"Assistant",text:"Ready.",tool:false}
    ]);
    if (process.argv.includes("--reasoning-history-only")) {
      assert.deepEqual(errors, []); assert.deepEqual(remote, []);
      console.log(`Reasoning history renderer passed. Evidence: ${root}`);
      return;
    }
    if (process.argv.includes("--source-dialog-only")) {
      await management();
      const dialog = page.locator("#add-model-dialog"), input = page.locator("#model-source");
      const remove = await temporaryRoute(`${base}/api/sources/complete?*`, route => route.fulfill({
        status: 200, contentType: "application/json", body: JSON.stringify({items: [{value: "example/model", label: "Example model", kind: "repository"}]})
      }));
      for (const viewport of [{width:1440,height:1000},{width:390,height:844}]) {
        await page.setViewportSize(viewport);
        await page.getByRole("button", {name:"Add model",exact:true}).click();
        await dialog.waitFor({state:"visible"});
        assert.equal(await input.evaluate(element => element === document.activeElement), true);
        assert.equal(await input.getAttribute("aria-expanded"), "false");
        await page.keyboard.press("Escape");
        assert.equal(await dialog.evaluate(element => element.open), false, "empty suggestions must not consume native dialog Escape");
        await page.getByRole("button", {name:"Add model",exact:true}).click();
        await dialog.waitFor({state:"visible"});
        await input.fill("example");
        await page.locator("#model-source-suggestions-0").waitFor();
        await page.keyboard.press("Escape");
        assert.equal(await input.getAttribute("aria-expanded"), "false");
        assert.equal(await dialog.evaluate(element => element.open), true, "visible suggestions own the first Escape");
        await page.keyboard.press("Escape");
        assert.equal(await dialog.evaluate(element => element.open), false);

        let releaseAdd;
        const addGate = new Promise(resolve => { releaseAdd = resolve; });
        const removeAdd = await temporaryRoute(`${base}/api/library`, async route => {
          if (route.request().method() !== "POST") return route.continue();
          await addGate;
          await route.fulfill({status:200,contentType:"application/json",body:JSON.stringify({entry:{id:"pending-source"},job:null})});
        });
        try {
          await page.getByRole("button", {name:"Add model",exact:true}).click();
          await dialog.waitFor({state:"visible"});
          await dialog.getByRole("button", {name:"Server path",exact:true}).click();
          await input.fill(model);
          await page.locator("#model-alias").fill("pending-source");
          await page.locator("#add-model-submit").click();
          await page.waitForFunction(() => Alpine.$data(document.body).pending === "library");
          assert.equal(await input.isDisabled(), true, "pending registration freezes its captured source");
          assert.equal(await page.locator("#model-alias").isDisabled(), true, "pending registration freezes its alias");
          assert.equal(await dialog.getByRole("button", {name:"Server path",exact:true}).isDisabled(), true);
          await page.keyboard.press("Escape");
          assert.equal(await dialog.evaluate(element => element.open), true, "Escape must preserve the pending registration dialog");
          assert.equal(await dialog.getByRole("button", {name:"Cancel",exact:true}).isDisabled(), true);
        } finally { releaseAdd(); await removeAdd(); }
        await page.waitForFunction(() => Alpine.$data(document.body).pending === "");
        assert.equal(await dialog.evaluate(element => element.open), false, "successful registration closes its own dialog");
        await management();
      }
      await remove();
      assert.deepEqual(errors, []); assert.deepEqual(remote, []);
      console.log(JSON.stringify({result:"passed",browser:browser.version(),root,checks:["empty source dialog Escape","visible suggestions own first Escape","second Escape closes dialog","pending registration owns dialog","desktop and mobile"]},null,2));
      return;
    }
    assert.equal(await page.locator("#send").isDisabled(), true);
    assert.equal(await page.locator("#management-tab").getAttribute("aria-selected"), "true");
    assert.equal(await page.locator("#library-tab").getAttribute("aria-selected"), "true");
    assert.equal(await page.locator("#composer").isVisible(), false);
    await page.locator("#management-tab").focus();
    await page.keyboard.press("Home");
    assert.equal(await page.locator("#chat-tab").evaluate(element => element === document.activeElement), true);
    await page.locator("#prompt").fill("Keep this unsent chat draft.");
    await page.locator("#chat-tab").focus();
    await page.keyboard.press("End");
    assert.equal(await page.locator("#runtime-tab").evaluate(element => element === document.activeElement), true);
    await page.locator("#image-playground-tab").click();
    await page.locator("#generation-prompt").fill("Keep this unsent image draft.");
    await management();
    assert.equal(await page.locator("#generation-prompt").isVisible(), false);
    await playground("images");
    assert.equal(await page.locator("#generation-prompt").inputValue(), "Keep this unsent image draft.");
    assert.equal(await page.locator("#generation-form").count(), 1);
    await playground();
    assert.equal(await page.locator("#prompt").inputValue(), "Keep this unsent chat draft.");
    await page.locator("#prompt").fill("");
    await management();
    await page.locator("#model-tab").focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await page.locator("#images-tab").evaluate(element => element === document.activeElement), true);
    await page.keyboard.press("End");
    assert.equal(await page.locator("#families-tab").evaluate(element => element === document.activeElement), true);
    await page.keyboard.press("Home");
    assert.equal(await page.locator("#library-tab").evaluate(element => element === document.activeElement), true);
    await management();
    // Exercise the actual combobox and CSP with a controlled discovery response.
    // Discovery must not select a source, download files, or load a model.
    const hubQueries = [], beforeDiscovery = (await status()).instance_id;
    const stopHub = await temporaryRoute(`${base}/api/sources/complete?*`, async route => {
      const url = new URL(route.request().url()), query = url.searchParams.get("q");
      if (url.searchParams.get("scope") !== "hub") return route.continue();
      hubQueries.push(query);
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ query,
        items: [{ value: "example/text-model", description: "Text generation", kind: "repository" }, { value: "example/another-model", description: "Transformers", kind: "repository" }], truncated: false }) });
    });
    await page.getByRole("button", { name: "Add model", exact: true }).click();
    await page.locator("#model-source").pressSequentially("example", { delay: 15 });
    await page.locator("#model-source-suggestions-0").waitFor();
    assert.deepEqual(hubQueries, ["example"], "one pause in typing makes one bounded search");
    assert.equal(await page.locator("#model-source").getAttribute("aria-expanded"), "true");
    await page.locator("#model-source").press("ArrowDown");
    assert.equal(await page.locator("#model-source").getAttribute("aria-activedescendant"), "model-source-suggestions-0");
    await page.locator("#model-source").press("Enter");
    assert.equal(await page.locator("#model-source").inputValue(), "example/text-model");
    assert.equal(await page.locator("#add-model-dialog").evaluate(element => element.open), true);
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).draft.model), "");
    assert.equal((await status()).instance_id, beforeDiscovery);
    assert.equal((await status()).downloads.jobs.length, 0);
    await page.getByRole("button", { name: "Server path", exact: true }).click();
    await page.locator("#model-source").fill("/models/local-only");
    // A status poll takes longer than the debounce without a test-only timer.
    await page.waitForResponse(`${base}/api/status`);
    await page.waitForResponse(`${base}/api/status`);
    assert.deepEqual(hubQueries, ["example"], "server paths never trigger discovery");
    await page.locator("#add-model-dialog").getByRole("button", { name: "Cancel", exact: true }).click();
    await stopHub();
    // Execute the new API through the actual embedded UI while text is idle.
    if (process.env.CLUMSY_IMAGE_GENERATION === "1") {
      let imageRequests = 0;
      page.on("request", request => {
        if (request.method() === "POST" && request.url() === `${base}/api/openai/v1/images/generations`) ++imageRequests;
      });
      await management("images");
      await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).image?.enabled);
      const recipe = (await (await fetch(`${base}/api/models/catalog`)).json()).presets[0];
      await page.locator("#image-preset").selectOption(recipe.recipe.id);
      await page.waitForFunction(id => {
        const images = Alpine.$data(document.querySelector("#images-panel"));
        return images.preview?.requested?.recipe?.id === id && !images.resolving;
      }, recipe.recipe.id);
      const missing = await page.evaluate(() => Alpine.$data(document.querySelector("#images-panel")).missingFiles);
      assert.equal(await page.locator("#generation-open").isDisabled(), !recipe.readiness.runnable || missing);
      assert.equal(await page.locator("#generation-open").textContent(), "Use this model");
      assert.equal(await page.locator("#image-selected-device").textContent(), "cpu");
      let finishCheck;
      const checkGate = new Promise(resolve => { finishCheck = resolve; });
      const removeCheckGate = await temporaryRoute(`${base}/api/presets/inspect`, async route => {
        const response = await route.fetch();
        await checkGate;
        await route.fulfill({ response });
      });
      const checked = page.waitForResponse(`${base}/api/presets/inspect`);
      try {
        await page.locator("#inspect-image-files").click();
        await page.locator("#images-panel").getByText("Checking model files…", { exact: true }).waitFor({ state: "visible" });
        assert.equal(await page.locator("#inspect-image-files").isDisabled(), true);
        assert.equal(await page.locator("#generation-open").isDisabled(), true);
      } finally { finishCheck(); }
      await checked;
      await page.locator("#images-panel").getByText(/File check complete/).waitFor({ state: "visible" });
      await removeCheckGate();
      assert.equal((await status()).image_generation.configuration, null, "checking files does not activate the model");
      await setField("image", "overrides-cache_dir", path.join(root, "empty-image-cache"));
      await page.locator("#images-panel").getByText("Cached availability unchecked", { exact: true }).waitFor({ state: "visible" });
      const inspection = page.waitForResponse(`${base}/api/presets/inspect`);
      await page.locator("#inspect-image-files").click();
      assert.notEqual((await (await inspection).json()).availability, "downloaded");
      await page.locator("#images-panel").getByText(/File check complete\. Download the missing model files/).waitFor({ state: "visible" });
      assert.equal(await page.locator("#generation-open").isDisabled(), true);
      assert.equal(await page.locator("#download-preset").isEnabled(), true);
      assert.equal((await status()).image_generation.configuration, null);
      await page.locator("#image-profile-id").fill("browser-image");
      await page.getByRole("button", { name: "Open / create profile", exact: true }).click();
      await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).preview?.profile === "browser-image");
      const fixture = name => path.join(workspace, "clumsy-transformer/tests/fixtures/generated", name);
      for (const [id, name] of [
        ["overrides-processor","qwen3_vl/processor"], ["overrides-text_encoder","qwen3_vl/text_encoder"],
        ["overrides-transformer","qwen_image21_dit/transformer"], ["overrides-decoder","qwen_image21_vae/vae"],
        ["overrides-scheduler","qwen_image21_scheduler/scheduler"]
      ]) await setField("image", id, fixture(name));
      await setField("image", "overrides-device", "cpu");
      await setField("image", "overrides-max_pixels", "4096");
      await setField("image", "overrides-max_steps", "2");

      await setField("image", "overrides-phase_memory", '{"pinned_bytes":1048577}');
      await page.locator("#generation-open").click();
      await page.waitForFunction(() => {
        const images = Alpine.$data(document.querySelector("#images-panel"));
        return images.configured && !images.pending;
      });
      await page.locator("#generation-prompt").waitFor({ state: "visible" });
      assert.match(await page.locator(".active-image").textContent(), /cpu/);
      assert.equal((await status()).ready, false);
      assert.equal((await status()).image_generation.configuration.phase_memory.pinned_bytes, 1048577);
      assert.equal(await page.locator("#generation-width").inputValue(), "64");
      assert.equal(await page.locator("#generation-height").inputValue(), "64");
      assert.equal(await page.locator("#generation-steps").inputValue(), "2");
      assert.equal((await status()).image_generation.profile, "browser-image");
      await setField("image", "overrides-max_steps", null, "inherit");
      assert.equal(await page.locator("#image-overrides-max_steps").inputValue(), "2");
      await page.locator("#image-overrides-max_steps-inherit").uncheck();
      assert.equal(await page.locator("#image-overrides-max_steps").inputValue(), "2");
      await page.reload();
      await management("images");
      await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).preview?.profile === "browser-image");
      assert.equal(await page.locator("#image-profile-id").inputValue(), "browser-image");
      await page.locator("#image-profile-id").fill("../invalid");
      await page.getByRole("button", { name: "Open / create profile", exact: true }).click();
      await page.waitForFunction(() => {
        const manager = Alpine.$data(document.querySelector("#images-panel"));
        return !manager.resolving && !!manager.error;
      });
      assert.equal(await page.locator("#generation-open").isDisabled(), true);
      assert.equal(await page.locator("#save-image-defaults").isDisabled(), true);
      await page.locator("#image-profile-choice").selectOption("browser-image");
      await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).preview?.profile === "browser-image");
      assert.equal(await page.locator("#send").isDisabled(), true);
      await playground("images");
      await page.locator("#generation-prompt").fill("A red cube.");
      await page.locator("#generation-width").fill("64");
      await page.locator("#generation-height").fill("32");
      await page.locator("#generation-steps").fill("2");
      await page.locator("#generation-seed").fill("2026");
      // A poll begun before Cancel can return idle after our fetch aborts.
      // Its real request-start metadata must not enable cancellation of a
      // different client's subsequent job. All image requests here are mocked.
      {
        const idle = await status(), globalCancels = [];
        let phase = "held", reportHeld, releaseHeld, reportGeneration, releaseGeneration;
        const heldStarted = new Promise(resolve => { reportHeld = resolve; });
        const heldGate = new Promise(resolve => { releaseHeld = resolve; });
        const generationStarted = new Promise(resolve => { reportGeneration = resolve; });
        const generationGate = new Promise(resolve => { releaseGeneration = resolve; });
        async function gateStarted(promise, label) {
          let timer;
          try { await Promise.race([promise, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${label} did not start`)), 10000); })]); }
          finally { clearTimeout(timer); }
        }
        const removeStatus = await temporaryRoute(`${base}/api/status`, async route => {
          const requestedPhase = phase;
          const busy = requestedPhase === "other" || requestedPhase.startsWith("later");
          const snapshot = { ...idle, scheduler: { ...idle.scheduler, active: busy, waiting: 0 },
            image_generation: { ...idle.image_generation, busy, job: busy ? {
              id: requestedPhase === "other" ? "other-client-ui" : "later-client-ui",
              state: requestedPhase === "later-cancelling" ? "cancelling" : "running",
              phase: "denoising", completed_steps: 0, total_steps: 2
            } : null } };
          if (requestedPhase === "held") { reportHeld(); await heldGate; }
          await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(snapshot) });
        });
        const removeGeneration = await temporaryRoute(`${base}/api/openai/v1/images/generations`, async route => {
          reportGeneration(); await generationGate;
          await route.abort("aborted");
        });
        const removeCancel = await temporaryRoute(`${base}/api/images/*/cancel`, async route => {
          globalCancels.push(route.request().url()); phase = "later-cancelling";
          await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ state: "cancelling" }) });
        });
        try {
          await gateStarted(heldStarted, "Pre-generation idle poll");
          await page.locator("#generation-start").click();
          await gateStarted(generationStarted, "Intercepted image request");
          await page.locator("#generation-cancel").click();
          await page.waitForFunction(() => {
            const images = Alpine.$data(document.querySelector("#images-panel"));
            return images.pending === "" && images.error === "Cancellation requested.";
          });
          releaseGeneration();
          phase = "other"; releaseHeld();
          await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).image?.job?.id === "other-client-ui");
          assert.equal(await page.locator("#generation-cancel").isDisabled(), true);
          await page.evaluate(() => Alpine.$data(document.querySelector("#images-panel")).cancel());
          assert.deepEqual(globalCancels, [], "a repeated local Cancel must not target the other client's job");
          phase = "idle";
          await page.waitForFunction(() => {
            const images = Alpine.$data(document.querySelector("#images-panel"));
            return !images.image?.busy && !images.abortRequested;
          });
          phase = "later";
          await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).image?.job?.id === "later-client-ui");
          assert.equal(await page.locator("#generation-cancel").isEnabled(), true);
          const cancellation = page.waitForResponse(`${base}/api/images/later-client-ui/cancel`);
          await page.locator("#generation-cancel").click();
          assert.equal((await cancellation).status(), 200);
          await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).image?.job?.state === "cancelling");
          assert.deepEqual(globalCancels, [`${base}/api/images/later-client-ui/cancel`]);
        } finally {
          releaseHeld(); releaseGeneration();
          await removeGeneration(); await removeCancel(); await removeStatus();
        }
        await page.waitForFunction(() => !Alpine.$data(document.querySelector("#images-panel")).image?.busy);
      }
      const requestsBeforeImage = imageRequests;
      // Hold a real CPU response to exercise navigation while its browser owner
      // is pending. The request and PNG must survive the hidden Playground.
      let releaseImage;
      const imageGate = new Promise(resolve => { releaseImage = resolve; });
      const removeImageGate = await temporaryRoute(`${base}/api/openai/v1/images/generations`, async route => {
        const response = await route.fetch();
        await imageGate;
        await route.fulfill({ response });
      });
      try {
        await page.locator("#generation-start").click();
        await management("images");
        assert.equal(await page.evaluate(() => Alpine.$data(document.querySelector("#images-panel")).pending), "generate");
        assert.equal(await page.locator("#generation-prompt").inputValue(), "A red cube.");
      } finally { releaseImage(); }
      await page.waitForFunction(() => document.querySelector("#generation-preview")?.naturalWidth === 64);
      await removeImageGate();
      await playground("images");
      assert.equal(await page.locator("#generation-preview").evaluate(image => image.naturalHeight), 32);
      assert.match(await page.locator("#generation-result figcaption").textContent(), /seed 2026/);
      const imageDownload = page.waitForEvent("download");
      await page.locator("#generation-download").click();
      const downloaded = await imageDownload;
      assert.equal(downloaded.suggestedFilename(), "qwen-image-2026.png");
      const pngPath = path.join(root, "generated.png");
      await downloaded.saveAs(pngPath);
      const png = fs.readFileSync(pngPath);
      assert.deepEqual(png.subarray(0,8), Buffer.from([137,80,78,71,13,10,26,10]));
      assert.equal(png.readUInt32BE(16),64);
      assert.equal(png.readUInt32BE(20),32);
      await page.locator("#generation-result").scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(root, "image-generation.png"), fullPage: true });
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.locator("#generation-download").scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(root, "image-generation-mobile.png"), fullPage: true });
      await page.setViewportSize({ width: 1600, height: 1000 });
      await page.waitForFunction(() => !Alpine.$data(document.querySelector("#images-panel")).busy);
      const previousPng = await page.locator("#generation-preview").getAttribute("src");
      await page.locator("#generation-steps").fill("101");
      await page.locator("#generation-start").click();
      await page.waitForFunction(() => Alpine.$data(document.querySelector("#images-panel")).error.startsWith("Steps"));
      assert.equal(imageRequests, requestsBeforeImage + 1, "invalid local input must not send another request");
      assert.equal(await page.locator("#generation-preview").getAttribute("src"), previousPng);
      assert.equal(await page.locator("#generation-download").getAttribute("href"), previousPng);
      const errorDialog = page.locator("#management-error");
      assert.equal(await errorDialog.isVisible(), true);
      assert.match(await errorDialog.getByRole("alert").textContent(), /Steps/);
      await errorDialog.getByRole("button", { name: "Close", exact: true }).click();
      await management("images");
      await page.locator("#generation-close").click();
      await page.waitForFunction(() => !Alpine.$data(document.querySelector("#images-panel")).configured);
      await management("model");
    }
    async function selectSource(source) {
      await management();
      await page.locator("#model-picker").fill(source);
      await page.getByRole("button", { name: "Use source", exact: true }).click();
      await page.waitForFunction(source => {
        const manager = Alpine.$data(document.body);
        return manager.draft.model === source && !manager.resolving && !manager.inspecting && manager.inspection;
      }, source);
    }
    await selectSource(model);
    assert.equal(await page.locator("#edit-model-settings").isVisible(), true);
    assert.equal(await page.locator("#text-configuration form").isVisible(), false, "the default setup shows a summary before customization");
    assert.equal(await page.locator('#text-configuration select[id$="-mode"]').count(), 0);
    await page.setViewportSize({ width: 1440, height: 1000 });
    const summaryMetrics = await page.evaluate(() => ({ pageHeight: document.documentElement.scrollHeight,
      visibleFields: [...document.querySelectorAll("input,select,textarea")].filter(element => element.getClientRects().length && getComputedStyle(element).visibility !== "hidden").length }));
    fs.writeFileSync(path.join(root, "model-summary-metrics.json"), JSON.stringify(summaryMetrics, null, 2));
    await page.screenshot({ path: path.join(root, "model-summary.png"), fullPage: true });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.screenshot({ path: path.join(root, "model-summary-mobile.png"), fullPage: true });
    await page.setViewportSize({ width: 2560, height: 1440 });
    const cudaCompiled = await page.evaluate(() => Alpine.$data(document.body).inspection.capabilities.build.cuda);
    assert.equal(typeof cudaCompiled, "boolean", "inspection must report this build's CUDA support");
    await editor("text");
    const configurationWidth = await page.locator("#text-configuration").evaluate(element => element.getBoundingClientRect().width);
    const setupWidth = await page.locator("#model-panel .management-grid").evaluate(element => element.getBoundingClientRect().width);
    assert(configurationWidth > setupWidth * 0.6, "configuration should use most of the model setup area");
    assert.equal(await page.locator("#text-overrides-device").inputValue(), "cpu");
    await page.locator("#text-overrides-device-inherit").uncheck();
    await page.locator("#text-overrides-device").focus();
    await page.locator("#text-overrides-device-suggestions-0").waitFor();
    const discoveredDevices = (await (await fetch(`${base}/api/discovery`)).json()).devices;
    assert.equal(await page.locator("#text-overrides-device-suggestions [role=option]").count(), discoveredDevices.length);
    assert.match(await page.locator("#text-overrides-device-suggestions").innerText(), /CPU/);
    await page.keyboard.press("Escape");
    await page.locator("#text-overrides-device-inherit").check();
    assert.match(await page.locator(".availability-row").innerText(), /Files available/);
    await setField("text", "overrides-max_seq_len", "32");
    await setField("text", "generation-temperature", "0.2");
    await setField("text", "generation-top_p", "0.0000001");
    await playground();
    await management();
    assert.equal(await page.locator("#text-overrides-max_seq_len").inputValue(), "32");
    assert.equal(await page.locator("#text-generation-temperature").inputValue(), "0.2");

    await setField("text", "overrides-compaction_max_tokens", "8");

    await setField("text", "overrides-max_seq_len", "1");
    await page.locator("#load-model").click();
    assert.equal(await page.locator("#text-configuration").isVisible(), true);
    await page.waitForFunction(() => document.activeElement === document.querySelector("#text-overrides-max_seq_len"));
    await page.locator("#text-overrides-max_seq_len").fill("32");
    await page.locator("#load-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.ready);
    let first = await status();
    await page.locator("#open-chat").waitFor({ state: "visible" });
    await page.locator("#open-chat").click();
    assert.equal(await page.locator("#chat-tab").getAttribute("aria-selected"), "true");
    assert.equal(await page.locator("#send").isEnabled(), true);
    assert.equal(await page.locator(".reply-settings").evaluate(element => element.open), false);
    assert.equal(await page.locator("#output-limit").inputValue(), "1024");
    await rejectsHiddenComposerSetting("#output-limit", "8");
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.screenshot({ path: path.join(root, "chat-ready.png"), fullPage: true });
    await page.setViewportSize({ width: 2560, height: 1440 });
    await management();
    await page.waitForFunction(() => Alpine.$data(document.body).formDraft.get(["generation"], true)?.temperature === 0);
    // Image generation also allocates a shared request identity. The ordinary
    // browser recipe still covers instance zero; the image recipe covers reuse.
    assert.equal(first.instance_id, process.env.CLUMSY_IMAGE_GENERATION === "1" ? 1 : 0);
    assert.equal(await page.locator("#unload-model").isDisabled(), false);
    await page.locator("#unload-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.state === "idle");
    assert.equal(await page.locator("#unload-model").isDisabled(), true);
    await page.locator("#load-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.ready);
    first = await status();
    assert.notEqual(first.instance_id, 0);
    assert.equal(first.max_seq_len, 32);
    assert.deepEqual(first.configuration.effective.generation, { temperature: 0.2, top_p: 0.0000001 });
    assert.deepEqual(first.configuration.saved.generation, { temperature: 0, top_p: 1 });

    await setField("text", "overrides-max_seq_len", "64");
    await setField("text", "overrides-revision", "preview-only");
    await page.getByRole("button", { name: "Check settings", exact: true }).click();
    await page.waitForFunction(() => Alpine.$data(document.body).message.startsWith("Settings checked") && !Alpine.$data(document.body).resolving);
    await page.locator("#text-overrides-max_seq_len-inherit").check();
    await page.locator("#text-overrides-revision-inherit").check();
    assert.equal(await page.locator("#text-overrides-max_seq_len").inputValue(), "32");
    assert.equal(await page.locator("#text-overrides-revision").inputValue(), "main");
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).acquisitionRequest().revision), "main");
    await setField("text", "served_model_name", "");
    await page.getByRole("button", { name: "Check settings", exact: true }).click();
    await page.locator("#management-error").waitFor({ state: "visible" });
    assert.match(await page.locator("#management-error").getByRole("alert").textContent(), /model ID must be nonblank/i);
    await page.locator("#management-error").getByRole("button", { name: "Close", exact: true }).click();
    await page.locator("#text-served_model_name-inherit").check();

    await setField("text", "overrides-phase_memory", '{"host_bytes":0}');
    await page.locator("#load-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.state === "error");
    const deniedMemory = await status();
    assert.equal(deniedMemory.load.memory_admission.accepted, false);
    assert.equal(deniedMemory.load.completed_groups, 0);
    assert.deepEqual(deniedMemory.load.allocated_weight_bytes, {});
    await loadFailure(deniedMemory.load.error);
    await management("runtime");
    assert.equal(await page.locator("#model-load-error").isVisible(), true);
    await page.locator("#memory-admission summary").click();
    assert.match(await page.locator("#memory-admission").innerText(), /Rejected/);
    assert.match(await page.locator("#memory-admission").innerText(), /host_shortfall_bytes/);
    await page.screenshot({ path: path.join(root, "memory-rejection.png"), fullPage: true });
    await management("model");
    await setField("text", "overrides-phase_memory", null, "null");
    await page.locator("#load-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.ready);
    first = await status();
    assert.equal(first.load.memory_admission.accepted, true);
    assert.equal(first.configuration.effective.settings.phase_memory.host_bytes, null);
    await page.locator("#model-load-error").waitFor({ state: "hidden" });
    await management("runtime");
    assert.match(await page.locator("#memory-admission").innerText(), /device capacity unmeasured/);
    await page.screenshot({ path: path.join(root, "memory-admission.png"), fullPage: true });
    await management("model");
    // A valid request can fail later in numerical loading, without a memory
    // admission error or recent request metric to explain it in Runtime.
    const configPath = path.join(model, "config.json"), originalConfig = fs.readFileSync(configPath);
    const mismatch = JSON.parse(originalConfig); mismatch.intermediate_size += 8;
    fs.writeFileSync(configPath, JSON.stringify(mismatch));
    try {
      const accepted = page.waitForResponse(`${base}/api/models/load`);
      await page.locator("#load-model").click();
      assert.equal((await accepted).status(), 202);
      await page.waitForFunction(() => Alpine.$data(document.body).status?.state === "error");
      const failed = await status();
      assert.match(failed.load.error, /dtype\/shape mismatch/);
      assert.deepEqual(failed.runtime.recent, []);
      await loadFailure(failed.load.error);
      await page.screenshot({ path: path.join(root, "load-error-management.png"), fullPage: true });
    } finally { fs.writeFileSync(configPath, originalConfig); }
    await page.locator("#load-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.ready);
    await page.locator("#model-load-error").waitFor({ state: "hidden" });
    first = await status();
    // A later poll must not overwrite an edited form or pretend it is admitted.
    await setField("text", "overrides-max_seq_len", "48");
    await setField("text", "generation-temperature", "0.6");
    await setField("text", "generation-top_p", "0.8");
    await page.waitForResponse(`${base}/api/status`);
    assert.equal(await page.locator("#text-overrides-max_seq_len").inputValue(), "48");
    await page.locator("#load-model").click();
    await page.waitForFunction(id => {
      const manager = Alpine.$data(document.body);
      return manager.status?.ready && manager.status.instance_id !== id;
    }, first.instance_id);
    const temporary = await status();
    assert.equal(temporary.max_seq_len, 48);
    assert.equal(temporary.configuration.saved.settings.max_seq_len, 32);
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).dirty), true);
    assert.match(await page.evaluate(() => Alpine.$data(document.body).applyHint), /active.*not explicitly saved/i);
    await editor("text");
    await page.locator("#save-defaults").click();
    await page.waitForFunction(() => {
      const manager = Alpine.$data(document.body);
      return manager.message.startsWith("Defaults saved") && !manager.pending;
    });
    const unchanged = await status();
    assert.equal(unchanged.instance_id, temporary.instance_id);
    assert.deepEqual(unchanged.configuration.effective, temporary.configuration.effective);
    assert.equal(await page.evaluate(() => Alpine.$data(document.body).reloadPending), false);
    assert.equal(JSON.parse(fs.readFileSync(path.join(root, "profiles/model/settings.json"))).max_seq_len, 48);
    assert.deepEqual(JSON.parse(fs.readFileSync(path.join(root, "profiles/model/generation_config.json"))), { temperature: 0.6, top_p: 0.8 });
    for (const generation of [undefined, null]) {
      const resolved = await fetch(`${base}/api/models/resolve`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model, generation })
      });
      assert.equal(resolved.ok, true);
      assert.deepEqual((await resolved.json()).form_values.generation, { temperature: 0.6, top_p: 0.8 },
        "omitted and null generation settings both use the saved sampling values");
    }
    await page.locator("#text-generation-inherit").check();
    await setField("text", "overrides-subfolder", "");
    await page.locator("#save-defaults").click();
    await page.waitForFunction(() => Alpine.$data(document.body).message.startsWith("Defaults saved") && !Alpine.$data(document.body).pending);
    assert.deepEqual(JSON.parse(fs.readFileSync(path.join(root, "profiles/model/generation_config.json"))), { temperature: 0.6, top_p: 0.8 });
    await page.screenshot({ path: path.join(root, "desktop.png"), fullPage: true });
    await page.locator("#load-model").click();
    await page.waitForFunction(id => {
      const state = Alpine.$data(document.body).status;
      return state?.ready && state.instance_id !== id;
    }, unchanged.instance_id);
    assert.equal((await status()).max_seq_len, 48);

    await playground();
    await page.locator("#open-reply-settings").click();
    await page.locator("#reply-temperature").fill("0");
    await page.locator("#reply-top-p").fill("0.0000001");
    assert.equal(await page.locator("#composer").evaluate(form => form.checkValidity()), true);
    await page.locator("#reply-top-p").fill("1");
    await page.locator("#reply-seed").fill("7");
    await page.locator("#output-limit").fill("16");
    await page.locator("#close-reply-settings").click();
    await page.locator("#prompt").fill("t1");
    await page.locator("#send").click();
    await page.waitForFunction(() => document.querySelectorAll(".message").length === 2 && !document.querySelector(".message.partial") && !document.querySelector("#send").disabled);
    assert.equal(bodies.length, 1);
    assert.equal(bodies[0].max_output_tokens, 16);
    assert.equal(bodies[0].temperature, 0); assert.equal(bodies[0].top_p, 1); assert.equal(bodies[0].seed, 7);
    // Exercise the real rendering layer with enough content to scroll. Incoming
    // text follows the bottom across hidden tabs, but preserves reading history.
    const scrollSession = await page.locator("#session-caption").innerText();
    await page.evaluate(() => message("assistant", "A long response.\n".repeat(120)));
    const atChatEnd = () => { const chat = document.querySelector("#chat"); return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 2; };
    await page.waitForFunction(atChatEnd);
    await management();
    await page.evaluate(() => appendTextDelta(document.querySelector("#chat .message:last-child .message-text"), "More streamed text.\n".repeat(120)));
    await playground();
    await page.waitForFunction(atChatEnd);
    await page.locator("#chat").evaluate(chat => chat.scrollTo({ top: 0, behavior: "instant" }));
    await page.waitForFunction(() => !chatFollowing);
    await management();
    await page.evaluate(() => appendTextDelta(document.querySelector("#chat .message:last-child .message-text"), "Another streamed paragraph.\n".repeat(120)));
    await playground();
    assert.equal(await page.locator("#chat").evaluate(chat => chat.scrollTop), 0);
    await page.locator(`.session-select[title="${scrollSession}"]`).click();
    await page.waitForFunction(() => document.querySelectorAll(".message").length === 2);
    if (process.env.CLUMSY_IMAGE_GENERATION === "1") {
      const before = await status();
      await management("images");
      await page.locator("#generation-open").click();
      await page.waitForFunction(() => {
        const images = Alpine.$data(document.querySelector("#images-panel"));
        return images.configured && !images.pending;
      });
      assert.equal((await status()).instance_id, before.instance_id);
      await playground("images");
      await page.locator("#generation-steps").fill("2");
      await page.locator("#generation-start").click();
      await page.waitForFunction(() => {
        const images = Alpine.$data(document.querySelector("#images-panel"));
        return Alpine.$data(document.body).status?.state === "released" && !images.busy && images.result;
      });
      const suspended = await status();
      assert.equal(suspended.instance_id, before.instance_id);
      assert.equal(suspended.worker_generation, before.worker_generation);
      assert(suspended.host_cache_bytes > 0);
      assert.equal(await page.locator("#send").isDisabled(), false);
      await page.context().setOffline(true);
      await page.waitForFunction(() => document.querySelector("#stage").textContent === "Disconnected");
      assert.equal(await page.locator("#send").isDisabled(), true);
      await page.context().setOffline(false);
      await page.waitForFunction(() => !document.querySelector("#send").disabled);
      await playground();
      await page.locator("#prompt").fill("t4");
      await page.locator("#send").click();
      await page.waitForFunction(() => document.querySelectorAll(".message").length === 4
        && !document.querySelector(".message.partial") && !document.querySelector("#send").disabled);
      const restored = await status();
      assert.equal(restored.instance_id, before.instance_id);
      assert.equal(restored.worker_generation, before.worker_generation + 1);
      assert(restored.host_cache_bytes > 0);
      assert(restored.host_cache_bytes <= restored.host_cache.capacity_bytes);
      await page.screenshot({ path: path.join(root, "fifo-text-image-text.png"), fullPage: true });
      await management("images");
      await page.locator("#generation-close").click();
      await page.waitForFunction(() => !Alpine.$data(document.querySelector("#images-panel")).configured);
      await management("model");
    }
    // Compare retained content across visible/hidden tabs; innerText includes
    // layout and text-transform only while the chat is rendered.
    const conversation = await page.locator("#chat").textContent();
    const original = await status();

    // An ordinary load must refresh an earlier unavailable inspection and retain
    // the previous source in the catalog without an explicit Save or Download.
    await selectSource(pendingModel);
    assert.match(await page.locator(".availability-row").innerText(), /unavailable/);
    fs.copyFileSync(path.join(model, "model.safetensors"), path.join(pendingModel, "model.safetensors"));
    await page.locator("#load-model").click();
    await page.waitForFunction(id => {
      const manager = Alpine.$data(document.body);
      return manager.status?.ready && manager.status.instance_id !== id && manager.availability.startsWith("Files available")
        && manager.preview?.saved?.settings;
    }, original.instance_id);
    const loaded = await status();
    await page.waitForFunction(source => Alpine.$data(document.body).profiles.some(profile =>
      (profile.sources || []).some(hint => hint.source.id === source)), pendingModel);
    assert.equal(await page.evaluate(source => Alpine.$data(document.body).options.some(option => option.source.id === source), model), true);

    // Retry a real failed preparation while the other source keeps serving.
    fs.unlinkSync(path.join(model, "model.safetensors"));
    await selectSource(model);
    assert.equal((await status()).instance_id, loaded.instance_id);
    await page.locator("#download-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).jobs.some(job => job.state === "failed"));
    const failed = await page.evaluate(() => Alpine.$data(document.body).jobs.find(job => job.state === "failed").id);
    fs.copyFileSync(path.join(pendingModel, "model.safetensors"), path.join(model, "model.safetensors"));
    await page.getByRole("button", { name: "Retry download", exact: true }).click();
    await page.waitForFunction(() => Alpine.$data(document.body).jobs.some(job => job.state === "succeeded"));
    await page.waitForFunction(() => Alpine.$data(document.body).availability.startsWith("Files available"));
    const completed = await page.evaluate(() => Alpine.$data(document.body).jobs.find(job => job.state === "succeeded").id);
    assert.notEqual(completed, failed);
    assert.equal((await status()).instance_id, loaded.instance_id);
    assert.equal(await page.locator("#chat").textContent(), conversation);
    await management();
    await page.locator("#unload-model").click();
    await page.waitForFunction(() => Alpine.$data(document.body).status?.state === "idle");
    await page.waitForFunction(() => document.querySelector("#send").disabled);
    assert.equal(await page.locator("#send").isDisabled(), true);
    assert.equal(await page.locator("#chat").textContent(), conversation);

    if (process.env.CLUMSY_IMAGE_MODEL) {
      const textSession = await page.locator("#session-caption").innerText();
      const textHistory = await (await fetch(`${base}/api/sessions/${encodeURIComponent(textSession)}`)).json();
      const imageModel = path.resolve(process.env.CLUMSY_IMAGE_MODEL);
      await selectSource(imageModel);

      await setField("text", "images", true);
      assert.deepEqual(await page.locator("#text-overrides-kv_format-choices option").evaluateAll(options => options.map(option => option.value)), ["bf16"]);
      await setField("text", "overrides-device", "cpu");
      await setField("text", "overrides-max_seq_len", "1024");
      await setField("text", "overrides-lanes", "1");
      await setField("text", "overrides-prefill_chunk_size", "16");
      await setField("text", "generation-temperature", "0");
      await setField("text", "generation-top_p", "1");
    await page.locator("#load-model").click();
      await page.waitForFunction(source => {
        const loaded = Alpine.$data(document.body).status;
        return loaded?.ready && loaded.configuration?.requested?.settings?.source?.id === source
          && loaded.configuration?.capabilities?.image_input?.supported;
      }, imageModel, { timeout: 60000 });
      assert.equal((await status()).configuration.effective.settings.kv_format, "bf16");
      assert.equal(await page.locator("#attach-image").isDisabled(), true, "attachments belong to the initial turn");
      await playground();
      await page.locator("#new-session").click();
      await page.getByRole("button", { name: "Create chat", exact: true }).click();
      await page.waitForFunction(() => !document.querySelector("#new-dialog").open && !document.querySelector("#attach-image").disabled);
      const imageSession = await page.locator("#session-caption").innerText();
      const sessionPath = `/api/sessions/${encodeURIComponent(imageSession)}`;
      const history = async () => (await fetch(`${base}${sessionPath}`)).json();
      // Twelve pixels per side satisfy both tiny fixture processors without resizing.
      const png = "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAMCAIAAADZF8uwAAABx0lEQVR4nAG8AUP+AAAfPg0sSxo5WCdGZTRTckFgf05tjFt6mWiHpnWUs4KhwI+uzQARME8ePVwrSmk4V3ZFZINScZBffp1si6p5mLeGpcSTstGgv94AIkFgL05tPFt6SWiHVnWUY4KhcI+ufZy7iqnIl7bVpMPisdDvADNScUBffk1si1p5mGeGpXSTsoGgv46tzJu62ajH5rXU88LhAABEY4JRcI9efZxriql4l7aFpMOSsdCfvt2sy+q52PfG5QTT8hEAVXSTYoGgb46tfJu6iajHlrXUo8LhsM/uvdz7yukI1/YV5AMiAGaFpHOSsYCfvo2sy5q52KfG5bTT8sHg/87tDNv6GegHJvUUMwB3lrWEo8KRsM+evdyryum41/bF5APS8RDf/h3sCyr5GDcGJUQAiKfGlbTTosHgr87tvNv6yegH1vUU4wIh8A8u/Rw7CilIFzZVAJm416bF5LPS8cDf/s3sC9r5GOcGJfQTMgEgPw4tTBs6WShHZgCqyei31vXE4wLR8A/e/RzrCin4FzYFJEMSMVAfPl0sS2o5WHcAu9r5yOcG1fQT4gEg7w4t/Bs6CShHFjVUI0JhME9uPVx7SmmI8+bjwZ6ODCEAAAAASUVORK5CYII=";
      const picture = { name: "colors.png", mimeType: "image/png", buffer: Buffer.from(png, "base64") };
      const choosePicture = async (file = picture) => {
        await page.locator("#image-file").setInputFiles(file);
        await page.waitForFunction(name => document.querySelector("#image-name").textContent === name
          && !document.querySelector("#image-preview").hidden && document.querySelector("#image-size").textContent !== "Reading image…", file.name);
      };
      await choosePicture();
      await page.waitForFunction(() => document.querySelector("#image-thumbnail").naturalWidth === 12);
      await page.locator("#remove-image").click();
      assert.equal(await page.locator("#image-preview").isHidden(), true);

      // Delay native FileReader delivery: a removed read must not replace the
      // next attachment even if its callback arrives after the newer callback.
      await page.evaluate(() => {
        const NativeReader = window.FileReader;
        window.imageReadTest = { NativeReader, readers: [] };
        window.FileReader = class {
          constructor() { this.reader = new NativeReader(); window.imageReadTest.readers.push(this); }
          readAsDataURL(file) {
            this.reader.onload = () => { this.result = this.reader.result; this.loaded = true; };
            this.reader.onerror = () => this.onerror?.(); this.reader.readAsDataURL(file);
          }
          abort() { this.reader.abort(); }
        };
      });
      try {
        await page.locator("#image-file").setInputFiles({ ...picture, name: "old-read.png" });
        await page.waitForFunction(() => window.imageReadTest.readers[0]?.loaded);
        await page.locator("#remove-image").click();
        await page.locator("#image-file").setInputFiles(picture);
        await page.waitForFunction(() => window.imageReadTest.readers[1]?.loaded);
        await page.evaluate(() => {
          window.imageReadTest.readers[1].onload(); window.imageReadTest.readers[0].onload();
        });
        assert.equal(await page.locator("#image-name").innerText(), picture.name);
      } finally {
        await page.evaluate(() => { window.FileReader = window.imageReadTest.NativeReader; delete window.imageReadTest; });
      }
      await page.locator("#remove-image").click();
      const requestsBeforeLimits = bodies.length;
      const imageLimit = (await status()).configuration.capabilities.image_input.max_encoded_bytes;
      await page.locator("#image-file").setInputFiles({ name: "too-large.png", mimeType: "image/png", buffer: Buffer.alloc(imageLimit + 1) });
      assert.match(await page.locator("#notice").innerText(), /up to/);
      await page.locator("#image-file").setInputFiles({ name: "unsupported.svg", mimeType: "image/svg+xml", buffer: Buffer.from("<svg/>") });
      assert.match(await page.locator("#notice").innerText(), /PNG, JPEG or WebP/);
      assert.equal(await page.locator("#image-preview").isHidden(), true);
      assert.equal(bodies.length, requestsBeforeLimits, "client validation must not submit a turn");

      // The real server rejects malformed pixels; the unchanged committed
      // revision permits restoring both the image and the accompanying text.
      await choosePicture({ name: "invalid.png", mimeType: "image/png", buffer: Buffer.from("not a PNG") });
      await page.locator("#prompt").fill("Keep this prompt for retry.");
      await page.locator("#send").click();
      await page.waitForFunction(() => !document.querySelector("#send").disabled
        && !document.querySelector("#image-preview").hidden && document.querySelector("#image-name").textContent === "invalid.png");
      assert.equal(await page.locator("#prompt").inputValue(), "Keep this prompt for retry.");
      assert.equal((await history()).revision, 0);
      assert.deepEqual((await history()).messages, []);
      assert.equal(bodies.at(-1).input[0].type, "input_text");
      assert.equal(bodies.at(-1).input[1].type, "input_image");

      // Text and attachment edits have independent ownership. Hold the real
      // rejection until revised text is entered, then recover only the image.
      const retryUrl = `${base}/api/sessions/${imageSession}/responses`;
      let releaseRetry, capturedRetry;
      const retryRelease = new Promise(resolve => { releaseRetry = resolve; });
      const retryCaptured = new Promise(resolve => { capturedRetry = resolve; });
      const holdRetry = async route => {
        const response = await route.fetch();
        capturedRetry();
        await retryRelease;
        await route.fulfill({ response });
      };
      await page.route(retryUrl, holdRetry);
      try {
        await page.locator("#send").click();
        await retryCaptured;
        await page.locator("#prompt").fill("Revised text while the image request is pending.");
        releaseRetry();
        await page.waitForFunction(() => !document.querySelector("#send").disabled);
        assert.equal(await page.locator("#prompt").inputValue(), "Revised text while the image request is pending.");
        assert.equal(await page.locator("#image-preview").isHidden(), false, "failed image must survive an independent text edit");
        assert.equal(await page.locator("#image-name").innerText(), "invalid.png");
        assert.equal((await history()).revision, 0);
      } finally {
        releaseRetry();
        await page.unroute(retryUrl, holdRetry);
      }
      await page.locator("#remove-image").click();
      await page.locator("#prompt").fill("");

      await choosePicture();
      await page.setViewportSize({ width: 390, height: 844 });
      await page.screenshot({ path: path.join(root, "image-attachment-mobile.png"), fullPage: true });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.setViewportSize({ width: 1600, height: 1000 });
      const imageRequest = bodies.length;
      await page.locator("#send").click();
      await page.waitForFunction(() => document.querySelectorAll(".message").length === 2
        && !document.querySelector(".message.partial") && !document.querySelector("#send").disabled, null, { timeout: 60000 });
      assert.equal(bodies[imageRequest].input.length, 1, "an image-only first turn must be submitted");
      assert.equal(bodies[imageRequest].input[0].type, "input_image");
      assert.equal((await history()).revision, 1);
      assert.equal(await page.locator("#image-preview").isHidden(), true);
      assert.equal(await page.locator("#attach-image").isDisabled(), true);
      assert.equal(await page.locator("#compact").isDisabled(), true);
      await page.reload();
      await page.waitForFunction(() => document.querySelectorAll(".message").length === 2
        && document.querySelector(".message-image")?.naturalWidth === 12 && !document.querySelector("#send").disabled);
      await playground();
      assert.equal(await page.locator(".message-image").getAttribute("src"), `data:image/png;base64,${png}`);
      assert(!(await page.locator("#chat").innerText()).includes("[object Object]"));
      await page.screenshot({ path: path.join(root, "image-desktop.png"), fullPage: true });
      await page.locator("#prompt").fill("What color is on the left?");
      await page.locator("#send").click();
      await page.waitForFunction(() => document.querySelectorAll(".message").length === 4
        && !document.querySelector(".message.partial") && !document.querySelector("#send").disabled, null, { timeout: 60000 });
      assert.equal(bodies.at(-1).input, "What color is on the left?", "follow-ups retain the string wire format");
      assert.equal((await history()).revision, 2);
      const metrics = (await status()).runtime.recent.find(item => item.session_id === imageSession);
      assert(metrics.cached_tokens > 0, "the text follow-up must reuse its committed image context");
      assert.equal(metrics.vision_passes, 0, "the text follow-up must reuse the encoded image");
      assert.equal(await page.evaluate(() => Object.values(localStorage).some(value => value.includes("data:image/"))), false);
      await page.setViewportSize({ width: 390, height: 844 });
      await page.screenshot({ path: path.join(root, "image-mobile.png"), fullPage: true });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      await page.setViewportSize({ width: 1600, height: 1000 });

      // A per-reply tool choice must not strand a supported image follow-up.
      const imageToolCapability = async route => {
        const response = await route.fetch(), value = await response.json();
        value.configuration.capabilities.tools = {supported:true,protocol:"qwen3_xml"};
        await route.fulfill({response,json:value});
      };
      const removeImageToolCapability = await temporaryRoute(`${base}/api/status`, imageToolCapability);
      await playground();
      await page.locator(`.session-select[title="${textSession}"]`).click();
      await page.waitForFunction(() => !document.querySelector("#allow-artifacts").disabled);
      await editReply("#allow-artifacts", "check");
      await page.locator(`.session-select[title="${imageSession}"]`).click();
      await page.waitForFunction(() => document.querySelector(".message-image") && document.querySelector("#allow-artifacts").disabled);
      assert.equal(await page.locator("#allow-artifacts").isChecked(), false, "image sessions must clear an incompatible tool selection");
      assert.equal(await page.locator("#send").isDisabled(), false);
      const imageBeforeTools = await history();
      await page.locator("#prompt").fill("Name another color."); await page.locator("#send").click();
      await page.waitForFunction(() => document.querySelectorAll(".message").length === 6 && !document.querySelector("#send").disabled);
      assert.deepEqual((await history()).messages[0], imageBeforeTools.messages[0]);
      assert.deepEqual(bodies.at(-1).tools, []);
      await removeImageToolCapability();

      await selectSource(model);
      if (await page.locator("#text-images").isChecked()) {

        await setField("text", "images", false);
      }
    await page.locator("#load-model").click();
      await page.waitForFunction(() => {
        const loaded = Alpine.$data(document.body).status;
        return loaded?.ready && !loaded.configuration?.capabilities?.image_input?.supported && document.querySelector("#send").disabled;
      });
      assert.equal(await page.locator(".message-image").count(), 1, "model changes retain image history");
      assert.equal(await page.locator("#attach-image").isDisabled(), true);
      await playground();
      await page.locator(`.session-select[title="${textSession}"]`).click();
      await page.waitForFunction(() => !document.querySelector("#send").disabled);
      assert.equal(await page.locator(".message-image").count(), 0);
      assert.deepEqual((await (await fetch(`${base}/api/sessions/${encodeURIComponent(textSession)}`)).json()).messages, textHistory.messages);
      page.once("dialog", dialog => dialog.accept());
      await page.locator(".session-row").filter({ has: page.locator(`.session-select[title="${imageSession}"]`) }).locator(".session-delete").click();
      await page.waitForFunction(id => !Array.from(document.querySelectorAll(".session-select")).some(button => button.title === id), imageSession);
    }

    // Scripted transport isolates UI ordering/download/recovery from the tiny
    // random checkpoint. Native checks qualify actual worker release/reload.
    if (!(await status()).ready) {
      await selectSource(model);
    await page.locator("#load-model").click();
      await page.waitForFunction(() => Alpine.$data(document.body).status?.ready);
    }
    assert.equal(await page.locator("#allow-artifacts").isDisabled(), true);
    const toolSession = await (await fetch(`${base}/api/sessions`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({auto_compact:false,max_output_tokens:512}) })).json();
    toolSession.artifacts = []; toolSession.artifacts_revision = 0; toolSession.tool_history = false;
    const toolArtifacts = new Map(); let toolTurn = 0, toolsSupported = true, toolsProtocol = true;
    let residencyPhase = null, toolBusy = false, resumeRelease, resumeTool, resumeRestore;
    const releaseGate = new Promise(resolve => { resumeRelease = resolve; });
    const toolGate = new Promise(resolve => { resumeTool = resolve; });
    const restoreGate = new Promise(resolve => { resumeRestore = resolve; });
    finishToolTransitions = () => { resumeRelease(); resumeTool(); resumeRestore(); };
    const plainToolRequests = [];
    const toolStatusRoute = async route => {
      const response = await route.fetch(), value = await response.json();
      value.configuration.capabilities.tools = { supported:toolsSupported,protocol:toolsProtocol ? "qwen3_xml" : null,max_tool_calls:8,
        reason:toolsSupported ? null : toolsProtocol ? "Artifact tools require fully resident weights." : "The loaded template cannot use the tool protocol.",
        residency:{default:"resident",release_replay:toolsSupported,continuation:"transcript_replay"} };
      if (residencyPhase) {
        value.state = residencyPhase; value.ready = false; value.instance_requests = toolBusy ? 1 : 0;
        value.load.stage = residencyPhase === "error" ? "failed" : residencyPhase;
        value.load.error = residencyPhase === "error" ? "Fixture restoration failed" : null;
        value.runtime.cache = null; value.runtime.weight_memory = null;
        if (["released", "error"].includes(residencyPhase)) { value.device = null; value.device_memory = null; }
        value.runtime.recent.unshift({session_id:toolSession.id,phase:toolBusy ? residencyPhase === "reloading" ? "reloading_model" : "unloading_model" : "failed"});
      }
      value.artifacts_revision = toolSession.artifacts_revision;
      const session = value.sessions.find(item => item.id === toolSession.id);
      if (session) { session.revision = toolSession.revision; session.busy = toolBusy ? "resp_browser_2" : null; }
      await route.fulfill({ response, json:value });
    };
    const toolSessionUrl = `${base}/api/sessions/${encodeURIComponent(toolSession.id)}`;
    const toolSessionRoute = route => route.fulfill({ status:200,contentType:"application/json",body:JSON.stringify(toolSession) });
    const artifactRoute = route => {
      const id = new URL(route.request().url()).pathname.split("/").pop();
      return route.fulfill({ status:200,contentType:"application/json",body:JSON.stringify(toolArtifacts.get(id)) });
    };
    const toolResponseRoute = async route => {
      const input = route.request().postDataJSON();
      if (!input.tools?.length) {
        plainToolRequests.push(input);
        if (toolSession.tool_history) {
          const answer = {type:"message",id:"msg_browser_history",role:"assistant",status:"completed",content:[{type:"output_text",text:"The retained note is still available.",annotations:[],logprobs:[]}]};
          toolSession.messages.push({role:"user",content:input.input},{role:"assistant",content:answer.content[0].text});
          ++toolSession.revision;
          const events = [{type:"response.created",response:{id:"resp_browser_history"}},
            {type:"response.output_text.delta",item_id:answer.id,output_index:0,delta:answer.content[0].text},
            {type:"response.output_item.done",output_index:0,item:answer},
            {type:"response.completed",response:{id:"resp_browser_history",status:"completed",output:[answer]}}];
          await route.fulfill({status:200,contentType:"text/event-stream",body:events.map((event,sequence_number)=>`event: ${event.type}\ndata: ${JSON.stringify({...event,sequence_number})}\n\n`).join("")});
          return;
        }
        const response = await route.fetch();
        Object.assign(toolSession, await (await fetch(toolSessionUrl)).json());
        await route.fulfill({response}); return;
      }
      ++toolTurn;
      assert.deepEqual(input.tools, [{type:"text_artifact"}]); assert.equal(input.max_tool_calls, 2);
      assert.equal(input.tool_residency, toolTurn === 1 ? "resident" : "release_replay");
      if (toolTurn === 2) {
        toolBusy = true; residencyPhase = "releasing"; await releaseGate;
        residencyPhase = "released"; await toolGate;
      }
      const artifact = {id:`artifact_browser_${toolTurn}`,response_id:`resp_browser_${toolTurn}`,call_id:`call_browser_${toolTurn}`,session_id:toolSession.id,
        title:toolTurn === 1 ? "Literal text note" : "Retained after failure", media_type:"text/plain;charset=utf-8",text:"  007\n<script>globalThis.unexpected=true</script>\n"};
      toolArtifacts.set(artifact.id, artifact);
      const { text, ...descriptor } = artifact; toolSession.artifacts.push({...descriptor,bytes:Buffer.byteLength(text)}); ++toolSession.artifacts_revision;
      const call = {type:"function_call",id:`fc_browser_${toolTurn}`,call_id:artifact.call_id,name:"text_artifact",arguments:JSON.stringify({title:artifact.title,text}),status:"completed"};
      const result = {type:"function_call_output",id:`fco_browser_${toolTurn}`,call_id:artifact.call_id,output:JSON.stringify({ok:true,artifact}),status:"completed"};
      const answer = {type:"message",id:`msg_browser_${toolTurn}`,role:"assistant",status:"completed",content:[{type:"output_text",text:"The note is ready.",annotations:[],logprobs:[]}]};
      const events = [{type:"response.created",response:{id:artifact.response_id}}, {type:"clumsy.phase",phase:"generating"},
        {type:"response.output_item.done",output_index:0,item:call},{type:"clumsy.phase",phase:"running_tool"},
        {type:"response.output_item.done",output_index:1,item:result}];
      if (toolTurn === 1) {
        toolSession.messages.push({role:"user",content:input.input},call,result,{role:"assistant",content:"The note is ready."});
        ++toolSession.revision; toolSession.tool_history = true;
        events.push({type:"response.output_text.delta",item_id:answer.id,output_index:2,delta:"The note is ready."},
          {type:"response.output_item.done",output_index:2,item:answer},
          {type:"response.completed",response:{id:artifact.response_id,status:"completed",output:[call,result,answer]}});
      } else {
        residencyPhase = "reloading"; await restoreGate;
        events.push({type:"clumsy.phase",phase:"reloading_model"},
          {type:"response.failed",response:{id:artifact.response_id,status:"failed",error:{code:"model_restore_failed",message:"Fixture restoration failed"},output:[call,result]}});
        toolBusy = false; residencyPhase = "error";
      }
      await route.fulfill({status:200,contentType:"text/event-stream",body:events.map((event,sequence_number)=>`event: ${event.type}\ndata: ${JSON.stringify({...event,sequence_number})}\n\n`).join("")});
    };
    const removeToolStatus = await temporaryRoute(`${base}/api/status`, toolStatusRoute);
    await page.route(toolSessionUrl, toolSessionRoute);
    await page.route(`${base}/api/artifacts/*`, artifactRoute);
    const removeToolResponse = await temporaryRoute(`${toolSessionUrl}/responses`, toolResponseRoute);
    await page.setViewportSize({width:1600,height:1000});
    await playground();
    await page.locator(`.session-select[title="${toolSession.id}"]`).click();
    await page.waitForFunction(() => !document.querySelector("#allow-artifacts").disabled);
    await editReply("#allow-artifacts", "check");
    await rejectsHiddenComposerSetting("#tool-limit", "0");
    await editReply("#tool-limit", "fill", "");
    await editReply("#allow-artifacts", "uncheck");
    await page.locator("#prompt").fill("t1");
    const inactiveLimitResponse = page.waitForResponse(`${toolSessionUrl}/responses`);
    await page.locator("#send").click();
    const inactiveLimitStatus = (await inactiveLimitResponse).status();
    await page.waitForFunction(() => document.querySelector("#stop").hidden);
    assert.equal(plainToolRequests.at(-1).max_tool_calls, undefined, "inactive invalid call limits must be omitted");
    assert.equal(plainToolRequests.at(-1).tool_residency, undefined, "inactive residency policy must be omitted");
    assert.equal(inactiveLimitStatus, 200);

    await editReply("#allow-artifacts", "check");
    assert.equal(await page.locator("#release-model").isChecked(), false, "resident is the default");
    toolsSupported = false; toolsProtocol = false;
    await page.waitForFunction(() => Alpine.$data(document.body).status?.configuration?.capabilities?.tools?.supported === false && document.querySelector("#allow-artifacts").disabled);
    assert.equal(await page.locator("#allow-artifacts").isChecked(), false, "incompatible model capabilities must clear a stale tool choice");
    assert.equal(await page.locator("#send").isDisabled(), false);
    await page.locator("#prompt").fill("t1");
    const ordinaryResponse = page.waitForResponse(`${toolSessionUrl}/responses`);
    await page.locator("#send").click();
    assert.equal((await ordinaryResponse).status(), 200);
    await page.waitForFunction(() => document.querySelector("#stop").hidden);
    toolsSupported = true; toolsProtocol = true;
    await page.waitForFunction(() => !document.querySelector("#allow-artifacts").disabled);
    await editReply("#allow-artifacts", "check");
    assert.equal(await page.locator("#attach-image").isDisabled(), true);
    await editReply("#tool-limit", "fill", "2");
    await page.locator("#prompt").fill("Create a text artifact."); await page.locator("#send").click();
    await page.waitForFunction(() => document.querySelectorAll(".message.tool").length === 2 && document.querySelector("#stop").hidden);
    assert.match(await page.locator("#chat").innerText(), /The note is ready/);
    assert.equal(await page.evaluate(() => globalThis.unexpected), undefined);
    const downloadPromise = page.waitForEvent("download");
    await page.locator(".message.tool .artifact-card").getByRole("button", {name:"Download",exact:true}).click();
    const download = await downloadPromise; assert.equal(download.suggestedFilename(), "artifact_browser_1.txt");
    const downloaded = path.join(root,"tool-artifact.txt"); await download.saveAs(downloaded);
    assert.equal(fs.readFileSync(downloaded,"utf8"), toolArtifacts.get("artifact_browser_1").text);
    await editReply("#release-model", "check");
    await page.locator("#prompt").fill("Create another artifact."); await page.locator("#send").click();
    for (const [phase, resume] of [["releasing", resumeRelease], ["released", resumeTool], ["reloading", resumeRestore]]) {
      await page.waitForFunction(expected => Alpine.$data(document.body).status?.state === expected, phase);
      assert.equal(await page.locator("#allow-artifacts").isChecked(), true, "transient unready state preserves the selected tools");
      assert.equal(await page.locator("#release-model").isChecked(), true);
      assert.equal(await page.locator("#send").isDisabled(), true);
      assert.equal(await page.locator("#load-model").isDisabled(), true, "management cannot replace a suspended logical response");
      assert.equal(await page.locator("#stop").isHidden(), false);
      assert.match(await page.locator("#chat .assistant.partial").innerText(), /Waiting for a reply/);
      if (phase === "released") assert.equal(await page.locator("#weight-bytes").innerText(), "0 B");
      if (phase === "reloading") assert.equal(toolArtifacts.size, 2, "artifact is published before restoration");
      resume();
    }
    await page.waitForFunction(() => document.querySelector("#stop").hidden && document.querySelectorAll("#artifact-list .artifact-card").length === 2);
    await page.waitForFunction(() => Alpine.$data(document.body).status?.state === "error" && Alpine.$data(document.body).status?.instance_requests === 0);
    assert.equal(await page.locator("#send").isDisabled(), true, "failed restoration requires an explicit load before another turn");
    assert.equal(await page.locator("#load-model").isDisabled(), false);
    assert.equal(await page.locator("#load-model").innerText(), "Retry load");
    assert.equal(await page.locator("#weight-bytes").innerText(), "0 B", "failed restoration has no live weight owner");
    assert.match(await page.locator("#notice").innerText(), /Fixture restoration failed/);
    assert.doesNotMatch(await page.locator("#chat").innerText(), /Waiting for a reply/);
    assert.equal(await page.locator(".message.tool").count(), 2, "failed continuation rolls back transcript items");
    assert.equal(await page.locator("#prompt").inputValue(), "Create another artifact.");
    assert.equal(await page.locator("#chat-tab").getAttribute("aria-selected"), "true", "a background restoration failure preserves the active workspace");
    assert.equal(await page.locator("#management-error").isVisible(), false);
    await management();
    assert.equal(await page.locator("#model-load-error").textContent(), "Fixture restoration failed");
    await page.reload();
    await page.waitForFunction(() => document.querySelectorAll("#artifact-list .artifact-card").length === 2);
    assert.equal(await page.locator("#compact").isDisabled(), true);
    assert.equal(await page.locator("#management-error").isVisible(), false);
    assert.equal(await page.locator("#model-load-error").textContent(), "Fixture restoration failed");
    await playground();
    await page.locator("#artifacts > summary").click();
    await page.locator("#artifact-list .artifact-card").last().getByRole("button", {name:"View text",exact:true}).click();
    await page.waitForFunction(expected => {
      const text = document.querySelector("#artifact-list .artifact-card:last-child pre");
      return text && !text.hidden && text.textContent === expected;
    }, toolArtifacts.get("artifact_browser_2").text);
    assert.equal(await page.locator("#artifact-list .artifact-card").last().locator("pre").textContent(), toolArtifacts.get("artifact_browser_2").text);
    await page.screenshot({path:path.join(root,"tools-desktop.png"),fullPage:true});
    for (const viewport of [{width:1280,height:650},{width:390,height:844}]) {
      await page.setViewportSize(viewport);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      for (const selector of ["#allow-artifacts", "#release-model", "#send"]) {
        if (selector !== "#send") await page.locator("#open-reply-settings").click();
        await page.locator(selector).scrollIntoViewIfNeeded();
        const control = await page.locator(selector).evaluate(button => {
          const bounds = button.getBoundingClientRect();
          const hit = document.elementFromPoint(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
          return {reachable:button.contains(hit), hit:hit?.outerHTML, bounds:bounds.toJSON()};
        });
        assert.equal(control.reachable, true, `${selector} must remain reachable with expanded artifacts at ${viewport.width}x${viewport.height}: ${JSON.stringify(control)}`);
        if (selector !== "#send") await page.keyboard.press("Escape");
      }
    }
    await page.screenshot({path:path.join(root,"tools-mobile.png"),fullPage:true});
    // A new placement can forbid artifact execution while keeping the protocol
    // needed to continue an already retained tool conversation.
    residencyPhase = null; toolsSupported = false; toolsProtocol = true;
    await page.setViewportSize({width:1600,height:1000});
    await page.reload();
    await page.waitForFunction(() => {
      const value = Alpine.$data(document.body).status;
      return value?.ready && value.configuration?.capabilities?.tools?.supported === false
        && value.configuration.capabilities.tools.protocol === "qwen3_xml"
        && document.querySelectorAll(".message.tool").length === 2;
    });
    assert.equal(await page.locator("#allow-artifacts").isDisabled(), true);
    assert.equal(await page.locator("#allow-artifacts").isChecked(), false);
    assert.equal(await page.locator("#send").isDisabled(), false, "protocol-only history must remain usable without new tool execution");
    await playground();
    await page.locator("#prompt").fill("Discuss the retained artifact.");
    const historyResponse = page.waitForResponse(`${toolSessionUrl}/responses`);
    await page.locator("#send").click();
    assert.equal((await historyResponse).status(), 200);
    await page.waitForFunction(() => document.querySelector("#stop").hidden && document.querySelector("#chat").textContent.includes("The retained note is still available."));
    assert.equal(Boolean(plainToolRequests.at(-1).tools?.length), false);
    assert.equal(plainToolRequests.at(-1).tool_residency, undefined);
    assert.equal(toolArtifacts.size, 2, "replay does not execute another artifact call");
    await page.screenshot({path:path.join(root,"tools-history-only.png"),fullPage:true});
    toolsProtocol = false;
    await page.waitForFunction(() => Alpine.$data(document.body).status?.configuration?.capabilities?.tools?.protocol === null);
    assert.equal(await page.locator("#send").isDisabled(), true, "an incompatible tokenizer still cannot replay tool history");
    await removeToolStatus(); await page.unroute(toolSessionUrl,toolSessionRoute);
    await page.unroute(`${base}/api/artifacts/*`,artifactRoute); await removeToolResponse();
    await page.reload(); await page.waitForFunction(() => window.Alpine && Alpine.$data(document.body).connected);

    // Native dialog focus/Escape and the same controls on a narrow viewport.
    await page.setViewportSize({ width: 390, height: 844 });
    await management("model");
    await page.screenshot({ path: path.join(root, "mobile.png"), fullPage: true });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.getByRole("button", { name: "Add model", exact: true }).click();
    await page.locator("#add-model-dialog").waitFor({state:"visible"});
    assert.equal(await page.locator("#model-source").evaluate(element => element === document.activeElement), true);
    await page.keyboard.press("Escape");
    assert.equal(await page.locator("#add-model-dialog").evaluate(element => element.open), false);
    assert.deepEqual(remote, [], "dashboard must not fetch runtime CDN assets");
    assert.deepEqual(errors, [], "browser must initialize and execute bindings under the served CSP");
    console.log(JSON.stringify({ result: "passed", browser: browser.version(), root, schema_cases: cases.length,
      checks: ["generated schema/backend agreement", "save/inherit/save sampling", "explicit empty subfolder", "strict CSP/local assets", "idle/source/inspect", "Library-first workspace tabs", "persistent drafts across pages", "hidden chat follow/reading position", "keyboard tabs", "discovered device choices", "valid numeric boundaries", "Advanced reply dialog and hidden validation", "draft polling", "temporary load remains unsaved", "save without reload", "reload", "memory rejection and retry", "SSE sampling", "load metadata/catalog", "download failure/retry while serving", "unload/history", "mobile layout/dialog", "tool selection and ordered items", "literal artifact download", "artifact retention after failed continuation", "tool history reopen and mobile layout", "release/reload controls and phases", "retained artifact after restoration failure", "protocol-only tool history",
        ...(process.env.CLUMSY_IMAGE_GENERATION === "1" ? ["named image profile reload", "failed profile selection", "valid initial image limits", "visible generation error dialog", "idle image configuration", "exact pinned-memory budget", "real image API generation", "RGBA PNG preview/download", "image generation mobile layout", "invalid image edits retain PNG", "FIFO text/image/text handoff", "suspended text reconnect and on-demand restore"] : []),
        ...(process.env.CLUMSY_IMAGE_MODEL ? ["image load option", "upload/preview/remove", "stale file read", "image input limits", "failed image retry", "image-only SSE", "retained image history", "cached text follow-up", "image mobile layout", "text-only model rejection", "image session deletion"] : [])] }, null, 2));
  } catch (error) {
    if (page) {
      await page.screenshot({ path: path.join(root, "failure.png"), fullPage: true });
      console.error("Browser errors:", errors);
      console.error("Manager state:", await page.evaluate(() => {
        const manager = window.Alpine?.$data(document.body);
        return manager && { draft: manager.draft, pending: manager.pending, error: manager.error, message: manager.message,
          capability: manager.capability, settings: manager.formDraft?.values };
      }));
      console.error("Device choices:", await page.locator("#text-overrides-device-suggestions [role=option]").allTextContents());
    }
    throw error;
  } finally {
    try {
      finishToolTransitions();
      for (const remove of routeCleanup) await remove();
    } finally {
      fs.writeFileSync(path.join(root, "server.log"), log);
      if (browser) await browser.close();
      server.kill("SIGTERM");
      await new Promise(resolve => {
        if (server.exitCode != null || server.signalCode != null) return resolve();
        const timer = setTimeout(() => server.kill("SIGKILL"), 3000);
        server.once("exit", () => { clearTimeout(timer); resolve(); });
      });
      fs.writeFileSync(path.join(root, "process.json"), JSON.stringify({pid:server.pid,
        exitCode:server.exitCode,signalCode:server.signalCode,exited:!fs.existsSync(`/proc/${server.pid}`)}, null, 2));
    }
  }
}
main().catch(error => { console.error(error); console.error(`Evidence: ${root}`); process.exitCode = 1; });
