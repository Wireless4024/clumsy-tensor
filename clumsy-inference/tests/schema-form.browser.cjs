"use strict";

// Focused DOM acceptance: no server, model, Hub request, or numerical backend.
// CLUMSY_CONFIGURATION_SCHEMA can supply the server's /api/configuration/schema
// response to exercise the same contract with generated owner annotations.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.CLUMSY_PLAYWRIGHT || "playwright");
const { SchemaDraft } = require("../src/server/schema-form.js");

const automatic = { meaning: "reset", action: "Use automatic", placeholder: "Automatic", description: "Automatic for this load; the inherited setting is not used." };
const clear = { meaning: "reset", action: "Clear value", placeholder: "Not set", description: "Cleared for this load; the inherited setting is not used." };
const unset = { meaning: "unset", action: "Leave unset", placeholder: "Not set", description: "Unset for this load. This setting is not saved with model preferences." };
const fixtureSchema = {
  type: "object", additionalProperties: false, required: ["model"],
  properties: {
    model: { type: "string", "x-hidden": true },
    images: { type: "boolean", title: "Image input" },
    adapter: { type: ["string", "null"], title: "LoRA adapter", "x-null": unset },
    overrides: {
      type: "object", additionalProperties: false, "x-group": true,
      properties: {
        device: { type: "string", title: "Device", "x-widget": "device" },
        max_seq_len: { type: ["integer", "null"], title: "Context capacity", minimum: 2, "x-null": automatic, "x-automatic": "default_max_seq_len" },
        kv_format: { type: ["string", "null"], title: "KV format", "x-widget": "kv", "x-null": automatic, "x-automatic": "default_kv_format" },
        cache_mode: { type: "string", title: "KV preservation", enum: ["resident", "host", "disk"] },
        max_host_bytes: { type: ["integer", "null"], title: "Host cache bytes", minimum: 0, "x-null": automatic },
        subfolder: { type: "string", title: "Subfolder" },
        weight_block_mib: { type: "integer", minimum: 0, title: "Weight block size", "x-unit": "MiB" }
      }
    },
    generation: {
      title: "Generation defaults", anyOf: [{ $ref: "#/$defs/Generation" }, { type: "null" }],
      "x-null": { meaning: "inherit", description: "Uses the inherited setting, just like leaving this setting out." }
    }
  },
  $defs: {
    Generation: {
      type: "object", additionalProperties: false, required: ["temperature", "top_p"],
      properties: {
        temperature: { type: "number", minimum: 0, title: "Temperature" },
        top_p: { type: "number", exclusiveMinimum: 0, maximum: 1, title: "Top p" }
      }
    }
  }
};
const fixtureImageSchema = {
  type: "object", properties: {
    profile: { type: "string", "x-hidden": true },
    overrides: { type: "object", "x-group": true, properties: {
      denoiser_adapter: { anyOf: [{ $ref: "#/$defs/DenoiserAdapter" }, { type: "null" }], "x-null": clear }
    } }
  },
  $defs: {
    DenoiserAdapter: { type: "object", properties: { path: { type: "string" }, strength: { type: "number" } }, required: ["path", "strength"] }
  }
};
const schemas = process.env.CLUMSY_CONFIGURATION_SCHEMA
  ? JSON.parse(fs.readFileSync(process.env.CLUMSY_CONFIGURATION_SCHEMA, "utf8"))
  : { text: fixtureSchema, image: fixtureImageSchema };
const schema = schemas.text;
assert.equal(schema.properties.generation["x-null"].meaning, "inherit", "text generation null inherits saved sampling");
assert.equal(schema.properties.adapter["x-null"].meaning, "unset", "text adapter is request-only");
for (const kind of ["text", "image", "speech"]) {
  if (!schemas[kind]) continue;
  const draft = new SchemaDraft(schemas[kind]);
  const inspect = (raw, name) => {
    const field = draft.shape(raw);
    if (field["x-hidden"]) return;
    if (draft.nullable(raw)) {
      assert.ok(["inherit", "unset", "reset"].includes(field["x-null"]?.meaning), `${name}: nullable settings declare their owner semantics`);
      assert.ok(field["x-null"].description, `${name}: explains the effect of null`);
      if (field["x-null"].meaning === "inherit") assert.equal(field["x-null"].action, undefined, `${name}: inheritance is not a reset action`);
      else assert.ok(field["x-null"].action, `${name}: names the supported null action`);
    }
    if (field["x-widget"] !== "json") {
      for (const [key, property] of Object.entries(field.properties || {})) inspect(property, `${name}.${key}`);
    }
  };
  inspect(schemas[kind], kind);
}
const inherited = {
  model: "owner/model", images: false,
  overrides: { device: "cpu", max_seq_len: 32768, max_host_bytes: 0, subfolder: "", weight_block_mib: 16 },
  generation: { temperature: 0, top_p: 1 }
};
const common = ["overrides.device", "overrides.max_seq_len", "images"];

async function main() {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  try {
    await page.setContent('<form><div id="fields"></div><button type="submit">Submit</button></form>');
    await page.addScriptTag({ path: path.resolve(__dirname, "../src/server/schema-form.js") });
    await page.evaluate(({ schema, inherited, common }) => {
      window.editor = new SchemaForm(document.getElementById("fields"), schema,
        { model: "owner/model", overrides: {} }, inherited, () => {}, "text", { common });
    }, { schema, inherited, common });
    const value = () => page.evaluate(() => window.editor.value());

    assert.deepEqual(await value(), { model: "owner/model", overrides: {} });
    assert.equal(await page.locator("select").count(), 0, "inheritance does not need mode dropdowns");
    assert.equal(await page.locator("#text-advanced").getAttribute("open"), null);
    assert.equal(await page.locator("#text-overrides-device").isVisible(), true);
    assert.equal(await page.locator("#text-overrides-subfolder").isVisible(), false);
    assert.equal(await page.locator("#text-overrides-max_seq_len").inputValue(), "32768");
    assert.equal(await page.locator("#text-overrides-max_seq_len-inherit").getAttribute("aria-describedby"), "text-overrides-max_seq_len-value-note");
    assert.equal(await page.locator('label.schema-boolean[for="text-images"]').innerText(), "Enabled");
    assert.equal(await page.locator("#text-images-value-note").innerText(), "Inherited value: off.");
    assert.equal(await page.getByRole("checkbox", { name: schema.properties.images.title, exact: true }).getAttribute("id"), "text-images");

    await page.locator("#text-overrides-max_seq_len-inherit").uncheck();
    assert.equal(await page.evaluate(() => document.activeElement.id), "text-overrides-max_seq_len-inherit");
    await page.locator("#text-overrides-max_seq_len").fill("1024");
    assert.deepEqual((await value()).overrides, { max_seq_len: 1024 });
    await page.locator("#text-overrides-max_seq_len-inherit").check();
    assert.deepEqual((await value()).overrides, {});
    assert.equal(await page.locator("#text-overrides-max_seq_len").isDisabled(), true);
    assert.equal(await page.locator("#text-overrides-max_seq_len").inputValue(), "32768");

    await page.locator("#text-overrides-max_seq_len-automatic").click();
    assert.deepEqual((await value()).overrides, { max_seq_len: null });
    assert.equal(await page.locator("#text-overrides-max_seq_len-inherit").isChecked(), false);
    assert.equal(await page.locator("#text-overrides-max_seq_len").isDisabled(), true);
    assert.equal(await page.locator("#text-overrides-max_seq_len-automatic").innerText(), "Set a value");
    await page.locator("#text-overrides-max_seq_len-automatic").click();
    assert.deepEqual((await value()).overrides, { max_seq_len: 32768 });

    await page.locator("#text-advanced > summary").click();
    await page.locator("#text-generation-inherit").uncheck();
    assert.deepEqual((await value()).generation, { temperature: 0, top_p: 1 });
    await page.locator("#text-generation-temperature").fill("0.5");
    assert.deepEqual((await value()).generation, { temperature: 0.5, top_p: 1 });
    assert.equal(await page.locator("#text-generation-automatic").count(), 0, "nullability does not imply a generation reset");
    await page.locator("#text-generation-inherit").check();
    assert.equal((await value()).generation, undefined);
    assert.equal(await page.locator("#text-generation-temperature").isDisabled(), true);
    await page.locator("#text-generation-inherit").uncheck();
    await page.locator("#text-generation-top_p").fill("0");
    await page.locator("#text-advanced > summary").click();
    await assert.rejects(value, /highlighted configuration fields/);
    assert.equal(await page.locator("#text-advanced").evaluate(detail => detail.open), true);
    assert.equal(await page.evaluate(() => document.activeElement.id), "text-generation-top_p", "validation focuses the invalid input, not its containing fieldset");
    await page.locator("#text-generation-inherit").check();

    await page.locator("#text-overrides-max_host_bytes-inherit").uncheck();
    await page.locator("#text-overrides-subfolder-inherit").uncheck();
    await page.locator("#text-images-inherit").uncheck();
    assert.equal((await value()).overrides.max_host_bytes, 0);
    assert.equal((await value()).overrides.subfolder, "");
    assert.equal((await value()).images, false);
    await page.locator('label.schema-boolean[for="text-images"]').click();
    assert.equal((await value()).images, true, "the visible Enabled label toggles the explicit boolean value");
    await page.locator("#text-images").uncheck();
    await page.locator("#text-overrides-subfolder").fill("custom-folder");
    await page.locator("#text-overrides-subfolder").evaluate(input => input.setSelectionRange(2, 5));
    await page.evaluate(inherited => window.editor.setResolved(inherited), inherited);
    assert.equal(await page.evaluate(() => document.activeElement.id), "text-overrides-subfolder");
    assert.deepEqual(await page.locator("#text-overrides-subfolder").evaluate(input => [input.selectionStart, input.selectionEnd]), [2, 5]);
    assert.equal((await value()).overrides.subfolder, "custom-folder");
    assert.equal(await page.locator("#text-advanced").evaluate(detail => detail.open), true);

    await page.locator("#text-overrides-weight_block_mib-inherit").uncheck();
    await page.locator("#text-overrides-weight_block_mib").fill("9007199254740992");
    await page.evaluate(inherited => window.editor.setResolved(inherited), inherited);
    assert.equal(await page.locator("#text-overrides-weight_block_mib").inputValue(), "9007199254740992");
    assert.equal(await page.locator("#text-overrides-weight_block_mib").evaluate(input => input.validity.valid), false);
    await page.locator("#text-advanced > summary").click();
    assert.equal(await page.locator("#text-advanced").evaluate(detail => detail.open), false);
    assert.equal(await page.evaluate(() => document.querySelector("form").reportValidity()), false);
    assert.equal(await page.locator("#text-advanced").evaluate(detail => detail.open), true);
    assert.equal(await page.evaluate(() => document.activeElement.id), "text-overrides-weight_block_mib");
    await assert.rejects(value, /highlighted configuration fields/);
    await page.locator("#text-overrides-weight_block_mib").fill("2097153");
    assert.equal((await value()).overrides.weight_block_mib, 2097153);

    await page.locator("#text-overrides-weight_block_mib").fill("9007199254740992");
    await page.evaluate(({ schema, inherited, common }) => {
      window.editor = new SchemaForm(document.getElementById("fields"), schema,
        { model: "owner/another", overrides: {} }, inherited, () => {}, "text", { common });
    }, { schema, inherited, common });
    assert.deepEqual(await value(), { model: "owner/another", overrides: {} }, "a new source does not inherit unfinished input from the previous form");
    assert.equal(await page.locator("#text-overrides-weight_block_mib").inputValue(), "16");

    const savedSampling = { ...inherited, generation: { temperature: 0.6, top_p: 0.8 } };
    await page.evaluate(({ schema, inherited, common }) => {
      window.editor = new SchemaForm(document.getElementById("fields"), schema,
        { model: "owner/model", overrides: {}, generation: null }, inherited, () => {}, "text", { common });
    }, { schema, inherited: savedSampling, common });
    await page.locator("#text-advanced > summary").click();
    assert.equal((await value()).generation, null, "accepted null payload is preserved without inventing a backend reset");
    assert.equal(await page.locator("#text-generation-inherit").isChecked(), true);
    assert.equal(await page.locator("#text-generation-automatic").count(), 0);
    assert.equal(await page.locator("#text-generation-temperature").isDisabled(), true);
    assert.equal(await page.locator("#text-generation-temperature").inputValue(), "0.6");
    assert.equal(await page.locator("#text-generation-top_p").inputValue(), "0.8");
    assert.match(await page.locator("#text-generation-value-note").innerText(), /inherited setting/);
    assert.equal(await page.locator(".schema-override-count").count(), 0, "null-as-inherit is not counted as a custom override");
    await page.locator("#text-overrides-max_host_bytes-inherit").uncheck();
    assert.equal((await value()).generation, null, "editing another field preserves the accepted generation null payload");
    await page.evaluate(inherited => window.editor.setResolved(inherited), savedSampling);
    assert.equal(await page.locator("#text-generation-inherit").isChecked(), true);
    assert.equal(await page.locator("#text-generation-temperature").inputValue(), "0.6");
    await page.locator("#text-generation-inherit").uncheck();
    assert.deepEqual((await value()).generation, { temperature: 0.6, top_p: 0.8 });
    await page.locator("#text-generation-inherit").check();
    assert.equal((await value()).generation, undefined);
    await page.locator("#text-adapter-automatic").click();
    assert.equal((await value()).adapter, null);
    assert.match(await page.locator("#text-adapter-value-note").innerText(), /not saved with model preferences/);
    assert.equal(await page.locator("#text-adapter").getAttribute("placeholder"), "Not set");

    await page.evaluate(schema => {
      window.editor = new SchemaForm(document.getElementById("fields"), schema,
        { profile: "fixture", overrides: {} },
        { profile: "fixture", overrides: { denoiser_adapter: { path: "/fixture/adapter.safetensors", strength: 0 } } },
        () => {}, "image", { common: ["overrides.denoiser_adapter"] });
    }, schemas.image);
    assert.equal(await page.locator("#image-overrides-denoiser_adapter-automatic").innerText(), "Clear value");
    await page.locator("#image-overrides-denoiser_adapter-inherit").uncheck();
    assert.deepEqual((await value()).overrides.denoiser_adapter, { path: "/fixture/adapter.safetensors", strength: 0 });
    await page.locator("#image-overrides-denoiser_adapter-automatic").click();
    assert.equal((await value()).overrides.denoiser_adapter, null);
    assert.equal(await page.locator("#image-overrides-denoiser_adapter-inherit").isChecked(), false);
    assert.equal(await page.locator("#image-overrides-denoiser_adapter-path").count(), 0, "a cleared optional group does not show stale inherited children");
    await page.locator("#image-overrides-denoiser_adapter-inherit").check();
    assert.equal((await value()).overrides.denoiser_adapter, undefined);
    assert.equal(await page.locator("#image-overrides-denoiser_adapter-path").isDisabled(), true);

    const automaticInherited = { model: "owner/model", images: false,
      overrides: { max_seq_len: null, kv_format: null, max_host_bytes: null, cache_mode: "host" } };
    await page.evaluate(({ schema, inherited }) => {
      window.editor = new SchemaForm(document.getElementById("fields"), schema,
        { model: "owner/model", overrides: {} }, inherited, () => {}, "automatic");
    }, { schema, inherited: automaticInherited });
    await page.locator("#automatic-overrides-max_host_bytes-inherit").uncheck();
    assert.equal((await value()).overrides.max_host_bytes, null, "an unknown automatic budget stays explicit Automatic when inheritance is disabled");
    assert.equal(await page.locator("#automatic-overrides-max_host_bytes").isDisabled(), true);
    assert.equal(await page.locator("#automatic-overrides-max_host_bytes").getAttribute("placeholder"), "Automatic");
    assert.equal(await page.locator("#automatic-overrides-max_host_bytes-automatic").innerText(), "Set a value");
    await page.locator("#automatic-overrides-max_host_bytes-automatic").click();
    assert.equal(await page.locator("#automatic-overrides-max_host_bytes").isDisabled(), false, "explicit entry remains available for an unknown automatic value");
    await page.locator("#automatic-overrides-max_host_bytes").fill("0");
    assert.equal((await value()).overrides.max_host_bytes, 0);
    await page.locator("#automatic-overrides-max_host_bytes-inherit").check();
    await page.locator("#automatic-overrides-cache_mode-inherit").uncheck();
    assert.equal((await value()).overrides.cache_mode, "host", "an inherited enum value seeds its editor");

    await page.evaluate(() => window.editor.setCapabilities({ model_max_seq_len: 131072, default_max_seq_len: 4096,
      default_kv_format: "q8_0", default_image_kv_format: "bf16" }));
    const capacity = page.locator("#automatic-overrides-max_seq_len-slider");
    assert.equal(await capacity.getAttribute("max"), "131072", "the automatic capacity is not the model limit");
    assert.equal(await page.locator("#automatic-overrides-max_seq_len").inputValue(), "4096");
    assert.equal(await page.locator("#automatic-overrides-kv_format").inputValue(), "q8_0");
    assert.equal((await value()).overrides.max_seq_len, undefined, "a resolved automatic hint does not become a saved override");
    await page.locator("#automatic-overrides-max_seq_len-inherit").uncheck();
    assert.equal((await value()).overrides.max_seq_len, 4096);
    await capacity.press("End");
    assert.equal((await value()).overrides.max_seq_len, 131072);
    await page.locator("#automatic-overrides-max_seq_len-automatic").click();
    assert.equal((await value()).overrides.max_seq_len, null, "Use automatic still submits reset intent");
    assert.equal(await page.locator("#automatic-overrides-max_seq_len").inputValue(), "4096");
    await page.locator("#automatic-overrides-max_seq_len-inherit").check();
    await page.evaluate(() => window.editor.setCapabilities({ default_max_seq_len: 2048,
      default_kv_format: "q8_0", default_image_kv_format: "bf16" }));
    assert.equal(await page.locator("#automatic-overrides-max_seq_len").inputValue(), "2048", "the model owner's smaller limit refreshes an inherited hint");
    assert.equal((await value()).overrides.max_seq_len, undefined);
    await page.locator("#automatic-overrides-max_seq_len-inherit").uncheck();
    assert.equal((await value()).overrides.max_seq_len, 2048);
    await page.locator("#automatic-overrides-kv_format-inherit").uncheck();
    assert.equal((await value()).overrides.kv_format, "q8_0");
    await page.locator("#automatic-overrides-kv_format-inherit").check();
    await page.locator("#automatic-images-inherit").uncheck();
    await page.locator("#automatic-images").check();
    assert.equal(await page.locator("#automatic-overrides-kv_format").inputValue(), "bf16", "image input uses the owner's BF16 automatic value");
    await page.locator("#automatic-overrides-kv_format-inherit").uncheck();
    assert.equal((await value()).overrides.kv_format, "bf16");
    await page.evaluate(() => window.editor.setCapabilities({ model_max_seq_len: 1024, default_max_seq_len: 1024 }));
    assert.equal(await page.locator("#automatic-overrides-max_seq_len").evaluate(el => el.validity.rangeOverflow), true);
    await page.evaluate(() => window.editor.setCapabilities(null));
    assert.equal(await capacity.count(), 0);
    assert.equal((await value()).overrides.max_seq_len, 2048, "capability refresh preserves explicit values");
    assert.equal((await value()).overrides.kv_format, "bf16");

    await page.evaluate(() => {
      window.editor = new SchemaForm(document.getElementById("fields"),
        { type: "object", properties: { unspecified: { type: ["string", "null"] } } },
        {}, {}, () => {}, "plain");
    });
    assert.equal(await page.locator("#plain-unspecified-automatic").count(), 0, "nullable schemas without owner metadata do not promise a reset");

    await page.addScriptTag({ path: path.resolve(__dirname, "../src/server/source-picker.js") });
    await page.evaluate(() => {
      window.pendingSources = [];
      window.editor = new SchemaForm(document.getElementById("fields"),
        { type: "object", properties: {
          source: { type: "string", "x-widget": "source" },
          device: { type: "string", "x-widget": "device" }
        } }, { source: "owner/model", device: "cpu" }, {}, () => {}, "refresh", {
          request: (url, { signal }) => new Promise(resolve => window.pendingSources.push({ url, signal, resolve })),
          discovery: { devices: [{ value: "cpu", name: "CPU" }, { value: "cuda(0)", name: "GPU" }] }
        });
      window.editor.setCapabilities({ default_max_seq_len: 4096, build: { cpu: true, cuda: true } });
    });
    await page.locator("#refresh-source").focus();
    await page.waitForFunction(() => window.pendingSources.length > 0);
    const pending = await page.evaluate(() => {
      // Status polling supplies newly parsed objects even when the facts are unchanged.
      for (let tick = 0; tick < 2; tick++) window.editor.setCapabilities({ default_max_seq_len: 4096, build: { cpu: true, cuda: true } });
      return { requests: window.pendingSources.length, aborted: window.pendingSources[0].signal.aborted };
    });
    assert.deepEqual(pending, { requests: 1, aborted: false }, "unchanged status capabilities do not abort or restart an active source lookup");
    await page.evaluate(() => window.pendingSources[0].resolve({ items: [
      { value: "owner/model-a" }, { value: "owner/model-b" }
    ] }));
    await page.waitForFunction(() => document.querySelectorAll("#refresh-source-suggestions [role=option]").length === 2);
    await page.locator("#refresh-source").press("ArrowDown");
    await page.locator("#refresh-source").press("ArrowDown");
    await page.evaluate(() => window.editor.setCapabilities({ default_max_seq_len: 4096, build: { cpu: true, cuda: true } }));
    assert.equal(await page.locator("#refresh-source").getAttribute("aria-activedescendant"), "refresh-source-suggestions-1", "status refresh preserves the keyboard-selected source suggestion");
    await page.locator("#refresh-source").press("Enter");
    assert.equal((await value()).source, "owner/model-b");
    await page.locator("#refresh-device").focus();
    await page.waitForFunction(() => document.querySelectorAll("#refresh-device-suggestions [role=option]").length === 2);
    await page.locator("#refresh-device").press("ArrowDown");
    await page.locator("#refresh-device").press("ArrowDown");
    await page.evaluate(() => window.editor.setCapabilities({ default_max_seq_len: 4096, build: { cpu: true, cuda: true } }));
    assert.equal(await page.locator("#refresh-device").getAttribute("aria-activedescendant"), "refresh-device-suggestions-1", "status refresh preserves the selected device suggestion");
    await page.locator("#refresh-device").press("Enter");
    assert.equal((await value()).device, "cuda(0)");
    assert.deepEqual(errors, []);
    console.log(`SCHEMA_FORM_BROWSER_PASS ${process.env.CLUMSY_CONFIGURATION_SCHEMA ? "generated owner schemas" : "fixture schemas"}: inherited/custom/automatic/clear/unset, supplied-null generation inheritance, parent groups, zero/false/empty, owner-derived automatic hints, unknown automatic budgets, focus, invalid disclosure, refresh preservation, source replacement, live source/device autocomplete during status refresh`);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
