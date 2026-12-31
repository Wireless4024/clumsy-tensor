"use strict";

function filesystemSource(query) { return /^(?:[./~\\]|[a-z]:[\\/])/i.test(query); }
function localSource(query) { return query.startsWith("@") || filesystemSource(query); }
function sourceSearchKey(query, scope = "all") { return scope === "all" && localSource(query) ? "local" : scope; }

function sourceCompletionUrl(query, scope, revision, prefix) {
  // Mixed searches put aliases first. Don't let them exhaust the bounded
  // result list when the user has explicitly started a filesystem path.
  if ((scope === "local" || scope === "all") && filesystemSource(query)) scope = "filesystem";
  let url = `/api/sources/complete?q=${encodeURIComponent(query)}&scope=${encodeURIComponent(scope)}`;
  if (revision) url += `&revision=${encodeURIComponent(revision)}`;
  if (prefix) url += `&prefix=${encodeURIComponent(prefix)}`;
  return url;
}

// One request owner for all described autocomplete controls. A result may fill
// an input; downloading, saving and loading remain explicit form actions.
class SourceSuggestions {
  constructor(request, changed = () => {}, options = {}) {
    this.request = request; this.changed = changed; this.options = options;
    this.items = []; this.query = ""; this.message = ""; this.searching = false;
    this.revision = 0; this.timer = null; this.controller = null; this.cooldowns = new Map(); this.composing = false;
  }
  cancel() {
    ++this.revision;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null; this.controller?.abort(); this.controller = null; this.searching = false;
  }
  reset() { this.cancel(); this.items = []; this.message = ""; this.changed(); }
  schedule(query, immediate = false) {
    this.cancel(); this.query = query.trim(); this.items = []; this.message = "";
    if (this.composing || this.query.length < (this.options.minLength ?? 0)) { this.changed(); return; }
    if (Date.now() < (this.cooldowns.get(this.options.cooldownKey?.(this.query) || "default") || 0)) { this.message = "Search is temporarily limited. You can still enter an exact source."; this.changed(); return; }
    const revision = this.revision;
    if (immediate) this.search(this.query, revision);
    else this.timer = setTimeout(() => { this.timer = null; this.search(this.query, revision); }, this.options.delay ?? 300);
    this.changed();
  }
  async search(query, revision = this.revision) {
    if (revision !== this.revision) return;
    const cooldownKey = this.options.cooldownKey?.(query) || "default";
    const controller = new AbortController(); this.controller = controller; this.searching = true; this.changed();
    try {
      const result = await this.request(query, controller.signal);
      if (revision !== this.revision) return;
      this.items = (Array.isArray(result) ? result : result.items || []).slice(0, this.options.limit ?? 20);
      this.message = this.items.length ? "" : "No suggestions. You can enter an exact value.";
    } catch (error) {
      if (revision !== this.revision || error.name === "AbortError") return;
      this.items = []; this.message = error.message || "Suggestions are unavailable. You can enter an exact value.";
      if (error.status === 429) this.cooldowns.set(cooldownKey, Date.now() + Math.max(1, Number(error.retry_after_seconds) || 60) * 1000);
    } finally {
      if (revision === this.revision) { this.searching = false; this.controller = null; this.changed(); }
    }
  }
}

class SourcePicker {
  constructor(input, request, options = {}) {
    this.input = input; this.options = options; this.index = -1; this.open = false; this.committing = false;
    this.wrapper = document.createElement("div"); this.wrapper.className = "source-combobox";
    input.before(this.wrapper); this.wrapper.append(input);
    this.popup = document.createElement("div"); this.popup.className = "source-picker-popup"; this.popup.hidden = true;
    this.list = document.createElement("ul"); this.list.className = "source-picker-list"; this.list.id = input.id + "-suggestions";
    this.list.setAttribute("role", "listbox");
    this.status = document.createElement("p"); this.status.className = "source-picker-status"; this.status.setAttribute("role", "status");
    this.popup.append(this.list, this.status); this.wrapper.append(this.popup);
    input.autocomplete = "off"; input.setAttribute("role", "combobox"); input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-controls", this.list.id); input.setAttribute("aria-expanded", "false");
    // The selected URL is an editable range, not a property of a search.
    // Editing within it (including pasting over it) starts a fresh location;
    // composing a child name after it may cancel searches without losing it.
    this.directoryUrl = "";
    this.onBeforeInput = () => { if (input.selectionStart < this.directoryUrl.length) this.directoryUrl = ""; };
    this.search = new SourceSuggestions((query, signal) => {
      if (!query.startsWith(this.directoryUrl)) this.directoryUrl = "";
      const parent = this.directoryUrl || query;
      return request(parent, signal, query.slice(parent.length));
    }, () => this.render(), options);
    this.onInput = () => { if (!this.committing) { this.index = -1; this.open = true; options.onInput?.(input.value); this.search.schedule(input.value); } };
    this.onFocus = () => { this.open = true; this.index = -1; this.search.schedule(options.allOnFocus ? "" : input.value, true); };
    this.onBlur = event => { if (!this.wrapper.contains(event.relatedTarget)) this.close(); };
    this.onKey = event => this.keydown(event);
    this.onCompositionStart = () => { this.search.composing = true; this.search.reset(); };
    this.onCompositionEnd = () => { this.search.composing = false; this.onInput(); };
    for (const [event, callback] of this.listeners = [["beforeinput", this.onBeforeInput], ["input", this.onInput], ["focus", this.onFocus], ["blur", this.onBlur],
      ["keydown", this.onKey], ["compositionstart", this.onCompositionStart], ["compositionend", this.onCompositionEnd]]) input.addEventListener(event, callback);
  }
  close() { this.open = false; this.index = -1; this.search.cancel(); this.render(); }
  reset() { this.open = false; this.index = -1; this.directoryUrl = ""; this.search.reset(); }
  refresh() { if (this.open) this.search.schedule(this.options.allOnFocus ? "" : this.input.value, true); }
  destroy() { this.search.cancel(); for (const [event, callback] of this.listeners) this.input.removeEventListener(event, callback); }
  select(item) {
    if (!item || item.disabled) return;
    this.directoryUrl = item.kind === "directory" && item.subfolder && item.value.includes("://") ? item.value : "";
    this.committing = true; this.input.value = item.value; this.input.dispatchEvent(new Event("input", { bubbles: true })); this.committing = false;
    this.options.onSelect?.(item); this.close(); this.input.focus();
    if (item.kind === "directory" && item.value.endsWith("/")) { this.open = true; this.search.schedule(item.value); }
  }
  keydown(event) {
    if (event.isComposing || this.search.composing) return;
    if (event.key === "Escape" && this.open) {
      const visible = !this.popup.hidden;
      this.close();
      if (visible) { event.preventDefault(); event.stopPropagation(); }
      return;
    }
    if (["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      if (!this.open) { this.onFocus(); return; }
      const items = this.search.items; if (!items.length) return;
      this.index = event.key === "ArrowDown" ? (this.index + 1) % items.length : (this.index <= 0 ? items.length - 1 : this.index - 1);
      this.render(); this.list.children[this.index]?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter" && this.open && this.index >= 0) { event.preventDefault(); this.select(this.search.items[this.index]); }
  }
  render() {
    const tr = this.options.tr || (text => text);
    this.list.setAttribute("aria-label", tr(this.options.label || "Suggestions"));
    this.list.replaceChildren();
    for (const [index, item] of this.search.items.entries()) {
      const row = document.createElement("li"); row.id = `${this.list.id}-${index}`; row.setAttribute("role", "option");
      row.setAttribute("aria-selected", String(index === this.index)); row.setAttribute("aria-disabled", String(Boolean(item.disabled)));
      const name = document.createElement("strong"); name.textContent = item.label || item.value; row.append(name);
      if (item.description) { const description = document.createElement("span"); description.textContent = item.description; row.append(description); }
      if (item.cached === true) { const cached = document.createElement("small"); cached.className = "source-cached"; cached.textContent = tr(item.cache_status === "metadata" ? "Config cached" : "Cached"); row.append(cached); }
      row.addEventListener("mousedown", event => event.preventDefault()); row.addEventListener("click", () => this.select(item)); this.list.append(row);
    }
    this.status.textContent = tr(this.search.searching ? "Finding suggestions…" : this.search.message);
    this.status.hidden = !this.status.textContent;
    this.popup.hidden = !this.open || (!this.search.items.length && !this.status.textContent);
    this.input.setAttribute("aria-expanded", String(!this.popup.hidden));
    if (!this.popup.hidden && this.index >= 0) this.input.setAttribute("aria-activedescendant", `${this.list.id}-${this.index}`);
    else this.input.removeAttribute("aria-activedescendant");
  }
}
if (typeof module !== "undefined") module.exports = { SourceSuggestions, SourcePicker, sourceSearchKey, sourceCompletionUrl };
