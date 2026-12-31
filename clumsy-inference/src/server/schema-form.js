"use strict";

// API state is JSON. Reading it through Alpine can produce reactive proxies,
// which structuredClone deliberately rejects; JSON copying also handles those.
function copyJson(value) { return value === undefined ? undefined : JSON.parse(JSON.stringify(value)); }

// Convenient drag ranges, not validation limits. The number input owns the
// exact value, including temperatures above 2 and very small positive top p.
const samplingRanges = {
  temperature: { min: 0, max: 2, step: 0.01 },
  top_p: { min: 0.001, max: 1, step: 0.001 },
};

// A draft stores only explicit intent. Resolved values are display hints, never
// silently copied into overrides when a different setting changes.
class SchemaDraft {
  static deviceError(device, capabilities) {
    const backend = device?.trim().split(/[:(]/, 1)[0];
    return capabilities?.build?.[backend] === false ? "This executable does not include the selected backend." : "";
  }
  constructor(schema, values = {}, resolved = {}) {
    this.schema = schema; this.values = copyJson(values); this.resolved = copyJson(resolved);
  }
  deref(schema) {
    if (!schema?.$ref) return schema || {};
    const target = schema.$ref.split("/").slice(1).reduce((value, key) => value[key.replace(/~1/g, "/").replace(/~0/g, "~")], this.schema);
    return { ...this.deref(target), ...schema, $ref: undefined };
  }
  shape(schema) {
    schema = this.deref(schema);
    const choices = schema.anyOf || schema.oneOf;
    if (choices) {
      const nonnull = choices.map(item => this.deref(item)).filter(item => item.type !== "null");
      if (nonnull.length === 1) return { ...nonnull[0], ...Object.fromEntries(Object.entries(schema).filter(([key]) => !["anyOf", "oneOf"].includes(key))) };
    }
    return schema;
  }
  nullable(schema) {
    schema = this.deref(schema);
    return schema.type === "null" || Array.isArray(schema.type) && schema.type.includes("null")
      || (schema.anyOf || schema.oneOf || []).some(item => this.nullable(item));
  }
  get(path, resolved = false) { return path.reduce((value, key) => value?.[key], resolved ? this.resolved : this.values); }
  set(path, value) {
    let target = this.values;
    for (const key of path.slice(0, -1)) {
      if (!target[key] || typeof target[key] !== "object") target[key] = {};
      target = target[key];
    }
    if (value === undefined) delete target[path.at(-1)]; else target[path.at(-1)] = value;
  }
  validate(value = this.values, raw = this.schema, path = "configuration") {
    const schema = this.deref(raw), fail = message => { throw new Error(`${path}: ${message}`); };
    if (schema === false) fail("value is not allowed");
    for (const branch of schema.allOf || []) this.validate(value, branch, path);
    const choices = schema.anyOf || schema.oneOf;
    if (choices) {
      const matches = choices.filter(branch => { try { this.validate(value, branch, path); return true; } catch { return false; } });
      if (!matches.length || schema.oneOf && matches.length !== 1) fail("value does not match an accepted configuration shape");
    }
    const types = Array.isArray(schema.type) ? schema.type : schema.type ? [schema.type] : [];
    const matches = type => type === "null" ? value === null : type === "array" ? Array.isArray(value)
      : type === "object" ? value !== null && typeof value === "object" && !Array.isArray(value)
      : type === "integer" ? Number.isSafeInteger(value) : type === "number" ? typeof value === "number" && Number.isFinite(value)
      : typeof value === type;
    if (types.length && !types.some(matches)) fail(`expected ${types.join(" or ")}`);
    if (schema.const !== undefined && value !== schema.const) fail(`expected ${JSON.stringify(schema.const)}`);
    if (schema.enum && !schema.enum.includes(value)) fail("choose one of the listed values");
    if (typeof value === "number") {
      if (!Number.isFinite(value) || Number.isInteger(value) && !Number.isSafeInteger(value)) fail("number cannot be represented exactly by this browser");
      if (schema.minimum !== undefined && value < schema.minimum || schema.maximum !== undefined && value > schema.maximum
        || schema.exclusiveMinimum !== undefined && value <= schema.exclusiveMinimum || schema.exclusiveMaximum !== undefined && value >= schema.exclusiveMaximum) fail("number is outside the accepted range");
    }
    if (typeof value === "string") {
      const length = [...value].length;
      if (schema.minLength !== undefined && length < schema.minLength || schema.maxLength !== undefined && length > schema.maxLength) fail("text length is outside the accepted range");
      if (schema.pattern && !new RegExp(schema.pattern, "u").test(value)) fail("text does not match the expected format");
    }
    if (value !== null && typeof value === "object") {
      if (Array.isArray(value)) { for (const item of value) this.validate(item, schema.items || {}, path); }
      else {
        for (const key of schema.required || []) if (!Object.hasOwn(value, key)) fail(`${key} is required`);
        for (const [key, item] of Object.entries(value)) {
          if (schema.additionalProperties === false && !Object.hasOwn(schema.properties || {}, key)) fail(`unknown field ${key}`);
          this.validate(item, schema.properties?.[key] ?? (typeof schema.additionalProperties === "object" ? schema.additionalProperties : {}), `${path}.${key}`);
        }
      }
    }
    return value;
  }
  value() { this.validate(); return copyJson(this.values); }
}

// The renderer builds ordinary DOM nodes. Server annotations are text/data;
// they never become Alpine expressions, HTML, or executable JavaScript.
class SchemaForm {
  constructor(element, schema, values, resolved, changed = () => {}, prefix = "config", options = {}) {
    this.element = element; this.draft = new SchemaDraft(schema, values, resolved);
    this.changed = changed; this.prefix = prefix; this.capabilities = null; this.options = options; this.discovery = options.discovery;
    this.render(false);
  }
  setResolved(resolved) { this.draft.resolved = copyJson(resolved); this.render(); }
  setCapabilities(capabilities) {
    if (JSON.stringify(this.capabilities) === JSON.stringify(capabilities)) return;
    this.capabilities = copyJson(capabilities); this.render();
  }
  setDiscovery(discovery) { this.discovery = discovery; for (const picker of this.pickers || []) picker.refresh(); }
  destroy() { for (const picker of this.pickers || []) picker.destroy(); }
  value() {
    const invalid = this.element.querySelector("input:invalid, textarea:invalid, select:invalid");
    if (invalid) {
      this.reveal(invalid); invalid.reportValidity?.();
      throw new Error("Complete the highlighted configuration fields.");
    }
    const value = this.draft.value();
    const error = SchemaDraft.deviceError(value.overrides?.device, this.capabilities);
    if (error) throw new Error(error);
    const kv = value.overrides?.kv_format;
    if (this.imageInput() && kv && kv !== "bf16") throw new Error("Image input requires automatic or BF16 KV.");
    const fact = this.capabilities?.kv_formats?.find(item => item.format === (kv?.startsWith("turboquant:") ? "turboquant:K:V" : kv));
    if (fact?.allowed === false) throw new Error(fact.reason || "This model does not support the selected KV format.");
    return value;
  }
  tr(text) { return this.options.tr?.(text) ?? text; }
  node(tag, text, className) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = this.tr(text);
    if (className) node.className = className;
    return node;
  }
  reveal(input) {
    for (let parent = input.parentElement; parent; parent = parent.parentElement) {
      if (parent.matches(".schema-field, .schema-group, .schema-section")) parent.hidden = false;
      if (parent.tagName === "DETAILS") parent.open = true;
    }
  }
  isInherited(schema, value) {
    return value === undefined || value === null && schema["x-null"]?.meaning === "inherit";
  }
  imageInput() { return this.draft.get(["images"]) ?? this.draft.get(["images"], true) ?? false; }
  automaticValue(schema) {
    const key = schema["x-automatic"];
    if (!key) return undefined;
    return this.capabilities?.[schema["x-widget"] === "kv" && this.imageInput() ? "default_image_kv_format" : key];
  }
  render(preserve = true) {
    const active = document.activeElement;
    const focus = preserve && this.element.contains(active) ? {
      id: active.id, start: active.selectionStart, end: active.selectionEnd
    } : null;
    const disclosures = new Map();
    const unfinished = new Map();
    if (preserve) {
      for (const detail of this.element.querySelectorAll("details[id]")) disclosures.set(detail.id, detail.open);
      for (const input of this.element.querySelectorAll("input, textarea, select")) {
        if (!input.disabled && input.validity && !input.validity.valid) {
          // Let the browser re-evaluate native validity against the new model's limits.
          const error = input.validity.customError ? input.validationMessage : "";
          unfinished.set(input.id, { value: input.value, checked: input.checked, error });
        }
      }
    }
    this.destroy(); this.element.replaceChildren(); this.lists = []; this.pickers = [];
    if (this.options.sections || this.options.common) this.grouped();
    else this.object(this.element, this.draft.schema, [], false);
    this.refreshChoices();
    for (const detail of this.element.querySelectorAll("details[id]")) {
      if (disclosures.has(detail.id)) detail.open = disclosures.get(detail.id);
    }
    if (this.query) this.filter(this.query);
    for (const input of this.element.querySelectorAll("input, textarea, select")) {
      const previous = unfinished.get(input.id);
      if (previous && !input.disabled) {
        input.value = previous.value; input.checked = previous.checked;
        input.setCustomValidity(previous.error);
      }
    }
    if (focus?.id) {
      const input = document.getElementById(focus.id);
      if (input && this.element.contains(input) && !input.disabled) {
        input.focus({ preventScroll: true });
        if (focus.start != null && input.setSelectionRange) input.setSelectionRange(focus.start, focus.end);
      }
    }
  }
  grouped() {
    const fields = [];
    const collect = (raw, path) => {
      const schema = this.draft.shape(raw);
      for (const [key, property] of Object.entries(schema.properties || {})) {
        const shape = this.draft.shape(property), child = [...path, key];
        if (shape["x-hidden"] || this.options.hidden?.includes(child.join("."))) continue;
        if (shape.type === "object" && shape.properties && shape["x-group"] && shape["x-widget"] !== "json") collect(property, child);
        else fields.push({ raw: property, path: child, key: child.join("."), required: (schema.required || []).includes(key) });
      }
    };
    collect(this.draft.schema, []);
    if (!this.options.sections) return this.section(this.element, fields, this.prefix, this.options.common);
    const sections = this.options.sections.map(({ title, common, advanced }) => {
      const panel = this.node("section", null, "schema-section");
      panel.append(this.node("h3", title));
      this.element.append(panel);
      return { panel, common, advanced, fields: [] };
    });
    // The last section catches unlisted fields, including new server options.
    for (const field of fields) {
      const section = sections.find(s => !s.advanced || s.common.includes(field.key) || s.advanced.includes(field.key));
      section.fields.push(field);
    }
    sections.forEach(({ panel, fields, common }, i) => this.section(panel, fields, `${this.prefix}-${i}`, common));
  }
  section(parent, fields, prefix, keys) {
    const selected = new Set(), common = this.node("div", null, "schema-common-fields");
    for (const key of keys) {
      for (const field of fields) {
        if ((field.key === key || field.key.startsWith(key + ".")) && !selected.has(field.key)) {
          this.field(common, field.raw, field.path, field.required, false); selected.add(field.key);
        }
      }
    }
    if (selected.size) parent.append(common);
    const advanced = fields.filter(field => !selected.has(field.key));
    if (!advanced.length) return;
    const disclosure = this.node("details", null, "schema-advanced");
    disclosure.id = prefix + "-advanced";
    const summary = this.node("summary", "Advanced settings");
    const custom = advanced.filter(field => !this.isInherited(this.draft.shape(field.raw), this.draft.get(field.path))).length;
    if (custom) summary.append(this.node("span", custom + " " + this.tr(custom === 1 ? "override" : "overrides"), "schema-override-count"));
    disclosure.append(summary);
    const contents = this.node("div", null, "schema-advanced-fields");
    for (const field of advanced) this.field(contents, field.raw, field.path, field.required, false);
    disclosure.append(contents); parent.append(disclosure);
  }
  filter(query) {
    this.query = query.toLowerCase();
    for (const section of this.element.querySelectorAll(".schema-section")) {
      const matchesSection = section.querySelector("h3").textContent.toLowerCase().includes(this.query);
      const fields = section.querySelectorAll(":is(.schema-common-fields,.schema-advanced-fields) > *");
      for (const field of fields) field.hidden = !matchesSection && !field.textContent.toLowerCase().includes(this.query);
      section.hidden = !Array.from(fields).some(field => !field.hidden);
      const advanced = section.querySelector("details");
      if (advanced && query && advanced.querySelector(".schema-advanced-fields > :not([hidden])")) advanced.open = true;
    }
  }
  number(parent, input, path, title) {
    const context = path.join(".") === "overrides.max_seq_len";
    let range;
    if (context && this.capabilities?.model_max_seq_len >= Number(input.min)) {
      input.max = Math.min(this.capabilities.model_max_seq_len, input.max || Infinity);
      range = { min: input.min, max: input.max, step: input.step };
    } else if (path[0] === "generation") range = samplingRanges[path[1]];
    if (!range) return parent.append(input);

    const pair = this.node("div", null, "number-slider");
    const slider = this.node("input");
    slider.type = "range"; slider.id = input.id + "-slider"; slider.disabled = input.disabled;
    slider.setAttribute("aria-label", this.tr(title));
    Object.assign(slider, range, { value: input.value });
    input.addEventListener("input", () => { slider.value = input.value; });
    slider.addEventListener("input", () => {
      input.value = slider.value;
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    pair.append(slider, input); parent.append(pair);
    if (context) {
      const limit = this.tr("Model limit: {max}").replace("{max}", input.max);
      const automatic = this.capabilities.default_max_seq_len;
      parent.append(this.node("small", automatic == null ? limit : `${limit} · ${this.tr("Automatic")}: ${automatic}`));
    }
  }
  object(parent, raw, path, disabled) {
    const schema = this.draft.shape(raw);
    for (const [key, property] of Object.entries(schema.properties || {})) {
      const shape = this.draft.shape(property);
      if (shape["x-hidden"]) continue;
      this.field(parent, property, [...path, key], (schema.required || []).includes(key), disabled);
    }
  }
  field(parent, raw, path, required, disabled) {
    const schema = this.draft.shape(raw);
    const title = schema.title || (path[0] === "generation" && path.length === 1 ? "Sampling defaults"
      : path.at(-1).replaceAll("_", " ").replace(/^./, c => c.toUpperCase()));
    const explicit = this.draft.get(path), inherited = this.draft.get(path, true);
    const automaticValue = this.automaticValue(schema), inheritedValue = inherited ?? automaticValue;
    const nullMeaning = schema["x-null"];
    const object = schema.type === "object" && schema.properties && schema["x-widget"] !== "json";
    const flatten = object && schema["x-group"];
    const wrapper = this.node(object ? "fieldset" : "div", null, object ? "schema-group" : "schema-field");
    parent.append(wrapper);
    const id = `${this.prefix}-${path.join("-")}`, heading = this.node(object ? "legend" : "label", title);
    if (!object) heading.htmlFor = id;
    wrapper.append(heading);
    const mode = required || flatten ? "value" : this.isInherited(schema, explicit) ? "inherit" : explicit === null ? "null" : "value";
    if (!required && !flatten) {
      const controls = this.node("div", null, "schema-controls");
      const inherit = this.node("label", null, "schema-inherit");
      const control = this.node("input"); control.type = "checkbox"; control.id = `${id}-inherit`;
      control.setAttribute("aria-label", this.tr("Use inherited value for {field}").replace("{field}", this.tr(title))); control.disabled = disabled;
      control.checked = mode === "inherit";
      if (mode !== "value") control.setAttribute("aria-describedby", `${id}-value-note`);
      const initial = (mode === "null" ? automaticValue ?? inherited : inheritedValue) ?? schema.default;
      const fallback = () => copyJson(initial ?? (object ? {} : schema.type === "boolean" ? false : ""));
      control.addEventListener("change", () => {
        // Unknown automatic values (for example a model-dependent byte budget)
        // remain explicit null. An empty numeric value would invalidate the form.
        const automatic = initial == null && this.draft.nullable(raw) && nullMeaning && nullMeaning.meaning !== "inherit";
        this.draft.set(path, control.checked ? undefined : automatic ? null : fallback());
        this.changed(); this.render();
      });
      inherit.append(control, this.node("span", "Use inherited value")); controls.append(inherit);
      if (this.draft.nullable(raw) && nullMeaning?.meaning !== "inherit" && (nullMeaning?.action || mode === "null")) {
        const action = mode === "null" ? "Set a value" : nullMeaning.action;
        const automatic = this.node("button", action, "button subtle small schema-automatic");
        automatic.type = "button"; automatic.id = `${id}-automatic`; automatic.disabled = disabled;
        automatic.setAttribute("aria-label", this.tr("{action} for {field}").replace("{action}", this.tr(action)).replace("{field}", this.tr(title)));
        automatic.addEventListener("click", () => {
          this.draft.set(path, mode === "null" ? fallback() : null);
          this.changed(); this.render();
        });
        controls.append(automatic);
      }
      wrapper.append(controls);
    }
    const inactive = disabled || mode !== "value";
    if (object) {
      if (mode !== "null") this.object(wrapper, schema, path, inactive);
    } else {
      const types = Array.isArray(schema.type) ? schema.type.filter(type => type !== "null") : [schema.type];
      const type = types.length === 1 ? types[0] : undefined;
      const json = schema["x-widget"] === "json" || !["string", "integer", "number", "boolean"].includes(type);
      const input = this.node(json ? "textarea" : "input"); input.id = id; input.disabled = inactive;
      if (json) { input.rows = 4; input.spellcheck = false; }
      else input.type = type === "boolean" ? "checkbox" : type === "integer" || type === "number" ? "number" : "text";
      const shown = this.isInherited(schema, explicit) ? inheritedValue : explicit === null ? automaticValue : explicit;
      if (type === "boolean") input.checked = Boolean(shown);
      else input.value = shown == null ? "" : json ? JSON.stringify(shown, null, 2) : String(shown);
      if (shown == null) input.placeholder = this.tr(mode === "null" ? nullMeaning?.placeholder || "Not set" : "Automatic or not set");
      if (schema.minimum != null) input.min = schema.minimum;
      if (schema.maximum != null) input.max = Math.min(schema.maximum, Number.MAX_SAFE_INTEGER);
      if (type === "number" || type === "integer") input.step = type === "integer" ? "1" : "any";
      if (!json && type !== "boolean") input.required = !inactive && (type !== "string" || schema.minLength > 0);
      if (schema.pattern && !json) input.pattern = schema.pattern;
      input.addEventListener("invalid", () => this.reveal(input));
      input.addEventListener("input", () => {
        input.setCustomValidity("");
        try {
          const value = json ? JSON.parse(input.value) : type === "boolean" ? input.checked
            : type === "number" || type === "integer" ? input.value === "" ? undefined : Number(input.value) : input.value;
          this.draft.validate(value, raw, title); this.draft.set(path, value);
          if (path.length === 1 && path[0] === "images") this.render();
          else this.refreshChoices();
        } catch (error) { input.setCustomValidity(error.message); }
        this.changed();
      });
      if (schema["x-widget"] === "kv") {
        const list = this.node("datalist"); list.id = `${id}-choices`; input.setAttribute("list", list.id);
        wrapper.append(list); this.lists.push({ list, widget: schema["x-widget"] });
      }
      if (type === "boolean") {
        heading.id = `${id}-label`; input.setAttribute("aria-labelledby", heading.id);
        const valueLabel = this.node("label", null, "checkbox schema-boolean"); valueLabel.htmlFor = id;
        valueLabel.append(input, this.node("span", "Enabled")); wrapper.append(valueLabel);
      } else if (input.type === "number") this.number(wrapper, input, path, title);
      else wrapper.append(input);
      if (typeof SourcePicker !== "undefined" && ["source", "device"].includes(schema["x-widget"])) {
        const device = schema["x-widget"] === "device";
        const request = device ? async query => (this.discovery?.devices || []).filter(item =>
          !query || [item.value, item.name, item.description].join(" ").toLowerCase().includes(query.toLowerCase()))
          : (query, signal, prefix) => (this.options.request || api)(sourceCompletionUrl(query, schema["x-source-scope"] || "all",
            path[0] === "adapter" ? this.draft.get(["adapter_revision"]) :
              this.draft.get(["overrides", "revision"]) || this.draft.get(["overrides", "revision"], true), prefix), { signal });
        this.pickers.push(new SourcePicker(input, request, { tr:this.options.tr, label: device ? "Available devices" : "Model sources", allOnFocus: device, delay: device ? 0 : 300,
          cooldownKey: query => sourceSearchKey(query, schema["x-source-scope"] || "all") }));
      }
      if (schema["x-unit"]) wrapper.append(this.node("small", this.tr("Unit: {unit}. Values are preserved exactly.").replace("{unit}", schema["x-unit"]), "footnote"));
    }
    if (mode === "inherit" || mode === "null") {
      const display = inheritedValue == null ? "automatic or not set" : typeof inheritedValue === "boolean" ? (inheritedValue ? "on" : "off")
        : typeof inheritedValue === "object" ? "inherited settings" : inheritedValue === "" ? "an empty value" : String(inheritedValue);
      const format = inherited == null && automaticValue != null ? "Inherited automatic value: {value}."
        : typeof inheritedValue === "boolean" ? "Inherited value: {value}." : "Using {value}.";
      const shown = typeof inheritedValue === "string" && inheritedValue !== "" ? display : this.tr(display);
      let message = mode === "null" ? this.tr(nullMeaning?.description || "Not set for this load.")
        : this.tr(format).replace("{value}", () => shown);
      if (mode === "inherit" && nullMeaning?.meaning === "inherit" && nullMeaning.description) message += ` ${this.tr(nullMeaning.description)}`;
      const note = this.node("small", message, "schema-value-note");
      note.id = `${id}-value-note`; wrapper.append(note);
    }
    if (schema.description) wrapper.append(this.node("small", schema.description, "footnote"));
  }
  refreshChoices() {
    for (const { list, widget } of this.lists || []) {
      list.replaceChildren();
      const values = ["bf16", "q8_0", "fp8", "turboquant:6:4"].filter(value => (!this.imageInput() || value === "bf16")
          && this.capabilities?.kv_formats?.find(item => item.format === (value.startsWith("turboquant:") ? "turboquant:K:V" : value))?.allowed !== false);
      for (const value of values) { const option = this.node("option"); option.value = value; list.append(option); }
    }
  }
}
if (typeof module !== "undefined") module.exports = { SchemaDraft, SchemaForm, copyJson };
