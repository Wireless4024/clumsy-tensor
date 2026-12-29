"use strict";

const sourceKey = source => JSON.stringify([source.id, source.revision || "main", source.subfolder || ""]);
const matchingSourceHint = (hint, value) => hint && (hint.value === value || hint.kind === "directory" && hint.value.endsWith("/") && value.startsWith(hint.value)) ? hint : null;
const SchemaTypes = typeof module !== "undefined" ? require("./schema-form.js") : { SchemaDraft, SchemaForm, copyJson };
const completionUrl = typeof module !== "undefined" ? require("./source-picker.js").sourceCompletionUrl : sourceCompletionUrl;
const emptyDraft = () => ({ model: "" });
let sourceDiscovery = null;
function managementError(message) {
  if (typeof document === "undefined") return;
  const dialog = document.getElementById("management-error");
  if (!dialog) return;
  dialog.querySelector("p").textContent = message;
  if (!dialog.open) dialog.showModal();
}

// The editor owns a draft, never the live model. Async responses are tagged with
// its revision so a previous source or request cannot replace a newer edit.
// Dirty records edits since source selection or explicit saving.
function modelManager(request = api) {
  return {
    status: null, connected: false, profiles: [], jobs: [], downloadSelection: null, draft: emptyDraft(), preview: null,
    schemas: null, form: null, formDraft: null,
    choice: "", page: "management", tab: "library", playground: "chat", pending: "", resolving: false, inspecting: false, settingsOpen: false,
    error: "", message: "", catalogError: "", dirty: false, reloadPending: false,
    inspection: null, inspectionKey: "", revision: 0, catalogRevision: 0, inspectionRevision: 0, canonical: null,
    sourceInput: "", sourceKind: "hub", sourceSelection: null, sourcePicker: null, sourceRevision: "", sourceRevisionTouched: false, sourceBinding: "auto", aliasInput: "", aliasTouched: false, downloadNow: true, addError: "",
    sourceInspection: null, inspectionSourceKey: "", inspectingSource: false, sourceInspectRevision: 0, sourceInspectAbort: null, selectedFiles: [], sourceEntrypoint: "__choose__", fileQuery: "",
    library: [], retained: [], libraryQuery: "", libraryError: "", libraryLoading: false, libraryRevision: 0,
    encoding: null, encodingLoading: false, encodingError: "", exportJobs: [], exportSignature: "", exportNotice: null,
    exportSource: "", exportPicker: null, exportAlias: "", exportAliasTouched: false, exportFormat: "q8_0", exportPreset: "uniform",
    exportAllLayers: true, exportLayers: "", exportCustomTiers: false, exportMiddle: "", exportLate: "", exportError: "",
    exportDetail: null, exportDetailId: "", exportDetailLoading: false, exportDetailError: "", exportPlanQuery: "", exportDetailRevision: 0,
    removeItem: null, removeFiles: false, removeError: "", removePlan: null, removePlanLoading: false, removePlanError: "", removePlanRevision: 0,
    restoreItem: null, restoreAlias: "", restoreError: "",
    discovery: null, discoveryError: "", familyQuery: "", familyTask: "all", formatQuery: "", notification: null,
    modelInput: "", modelPicker: null, modelHint: null, adapterPicker: null, adapterHint: null, attachAdapter: false, adapterInput: "", adapterRevision: "", adapterRevisionTouched: false,
    lastInstance: null, lastReady: false, downloadSignature: "", appliedRevision: null, loadAttempt: null, loadFailure: "",

    init() {
      this.onStatus = event => this.observe(event.detail.status);
      this.onOffline = () => { this.connected = false; };
      window.addEventListener("clumsy:status", this.onStatus);
      window.addEventListener("clumsy:offline", this.onOffline);
      this.onTab = event => {
        this.page = "management"; this.tab = event.detail;
        this.$nextTick(() => document.getElementById(`${this.tab}-tab`)?.focus());
      };
      window.addEventListener("clumsy:manager-tab", this.onTab);
      this.onLibraryAdd = () => this.showAdd(); this.onFamilies = event => this.showFamilies(event.detail);
      window.addEventListener("clumsy:library-add", this.onLibraryAdd); window.addEventListener("clumsy:families", this.onFamilies);
      this.refreshCatalog(); this.refreshLibrary(); this.refreshDiscovery(); this.$nextTick?.(() => this.mountSourceControls());
      if (typeof state !== "undefined" && state) this.observe(state);
    },
    destroy() {
      this.sourceInspectAbort?.abort(); this.sourcePicker?.destroy(); this.modelPicker?.destroy(); this.adapterPicker?.destroy(); this.exportPicker?.destroy(); this.form?.destroy?.();
      window.removeEventListener("clumsy:status", this.onStatus);
      window.removeEventListener("clumsy:offline", this.onOffline);
      window.removeEventListener("clumsy:manager-tab", this.onTab);
      window.removeEventListener("clumsy:library-add", this.onLibraryAdd); window.removeEventListener("clumsy:families", this.onFamilies);
    },
    observe(next) {
      // The chat transport can mark its shared status object unready while offline.
      const reconnecting = !this.connected;
      const becameReady = next.ready && (!this.lastReady || this.lastInstance !== next.instance_id);
      this.lastReady = Boolean(next.ready);
      this.status = next; this.connected = true;
      const failure = next.load?.error;
      const failureKey = failure ? JSON.stringify([next.instance_id, failure]) : "";
      if (failureKey && failureKey !== this.loadFailure) {
        this.message = "";
      }
      this.loadFailure = failureKey;
      this.jobs = [...(next.downloads?.jobs || [])].reverse();
      this.exportJobs = [...(next.exports?.jobs || [])].reverse().map(job => {
        const previous = this.exportJobs.find(previous => previous.id === job.id);
        if (previous && !this.jobActive(previous) && this.jobActive(job)) return previous;
        return previous?.state === "cancelling" && job.state === "running" ? { ...job, state: "cancelling" } : job;
      });
      const exportSignature = JSON.stringify(this.exportJobs.map(job => [job.id, job.state]));
      const exportsChanged = exportSignature !== this.exportSignature;
      this.exportSignature = exportSignature;
      if (this.lastInstance !== next.instance_id) { this.reloadPending = false; this.appliedRevision = null; }
      this.lastInstance = next.instance_id;
      const signature = JSON.stringify(this.jobs.map(job => [job.id, job.state]));
      const downloadsChanged = signature !== this.downloadSignature;
      let refreshInspection = false;
      if (downloadsChanged) {
        const previous = new Map(JSON.parse(this.downloadSignature || "[]"));
        this.downloadSignature = signature;
        refreshInspection = this.jobs.some(job => job.state === "succeeded" && previous.get(job.id) !== "succeeded" && this.matchesDownload(job));
      }
      if (becameReady || reconnecting || downloadsChanged) this.refreshCatalog();
      if (reconnecting || downloadsChanged || exportsChanged) this.refreshLibrary();
      this.updateNotification();
      this.updateExportNotice();
      if (this.exportDetailId && this.$refs?.exportDetailDialog?.open && !this.exportDetailLoading) {
        const job = this.exportJobs.find(job => job.id === this.exportDetailId);
        if (job && this.exportDetail) this.exportDetail = { ...this.exportDetail, ...job,
          progress: { ...job.progress, plan: this.exportDetail.progress?.plan } };
        if (job && (exportsChanged || !this.exportDetail?.progress?.plan && this.jobActive(job))) this.refreshExportDetail();
      }
      if (this.loadAttempt && this.loadAttempt.instance === next.instance_id && this.loadAttempt.revision === this.revision && next.configuration?.requested) {
        this.canonical = { key: this.acquisitionKey(), requested: next.configuration.requested };
      }
      if (becameReady && this.loadAttempt && this.loadAttempt.instance === next.instance_id) {
        this.appliedRevision = this.loadAttempt.revision; this.loadAttempt = null;
        if (this.appliedRevision === this.revision) this.reloadPending = false;
      }
      if ((becameReady || reconnecting) && next.ready && this.matchesAcquisition(this.liveAcquisition)) {
        if (becameReady && this.preview) this.preview = { ...this.preview, saved: next.configuration.saved };
        this.refreshInheritance();
        refreshInspection = true;
      }
      if (refreshInspection) this.inspect();
      this.form?.setCapabilities(this.capability);
      const source = next.configuration?.requested?.settings?.source;
      if (!this.draft.model && source) this.selectSource(source, false);
    },
    get memoryReport() { return this.status?.runtime?.memory_admission || this.status?.load?.memory_admission; },
    get memorySummary() {
      const report = this.memoryReport;
      if (!report) return "No check yet";
      if (!report.accepted) return "Rejected";
      return report.phases.some(phase => phase.devices.some(device => device.shortfall_bytes == null)) ? "Policy checked · device capacity unmeasured" : "Admitted at last check";
    },
    get memoryText() { return this.memoryReport ? JSON.stringify(this.memoryReport, null, 2) : ""; },
    setting(path) { const value = this.formDraft?.get(path); return value === undefined ? this.formDraft?.get(path, true) : value; },
    get source() { return { id: this.draft.model, revision: this.setting(["overrides","revision"]) || "main", subfolder: this.setting(["overrides","subfolder"]) || "" }; },
    get liveSource() { return this.status?.configuration?.requested?.settings?.source; },
    get liveAcquisition() {
      const source = this.liveSource, requested = this.status?.configuration?.requested;
      return source && { model: source.id, revision: source.revision || "main", subfolder: source.subfolder || "",
        chat_assets: requested.chat_assets, cache_dir: requested.cache_dir,
        adapter: requested.adapter, adapter_revision: requested.adapter && (requested.adapter_revision || "main") };
    },
    // An adapted model is not its base: the draft is the live model only with
    // the live adapter at the live adapter revision.
    get sameSource() {
      const live = this.status?.configuration?.requested, current = this.canonicalAcquisition(), adapter = current.adapter || "";
      return Boolean(this.liveSource && sourceKey(this.liveSource) === sourceKey({ id: current.model, revision: current.revision, subfolder: current.subfolder })
        && (live.adapter || "") === adapter
        && (!adapter || (live.adapter_revision || "main") === (current.adapter_revision || "main")));
    },
    get options() {
      const found = new Map();
      const add = source => {
        if (!source?.id) return;
        const key = sourceKey(source);
        const name = source.id.split(/[\\/]/).filter(Boolean).pop() || source.id;
        const suffix = source.subfolder ? ` / ${source.subfolder}` : "";
        found.set(key, { key, source, label: `${name} · ${source.id}${source.revision && source.revision !== "main" ? ` @ ${source.revision}` : ""}${suffix}` });
      };
      for (const profile of this.profiles) for (const hint of profile.sources || []) add(hint.source);
      add(this.liveSource); add(this.source);
      return [...found.values()];
    },
    get profileErrors() {
      return this.profiles.flatMap(profile => (profile.errors || [profile.error]).filter(Boolean)
        .map(error => `${profile.profile_key || profile.profile_directory}: ${error}`));
    },
    get modelBusy() {
      return !this.connected || Boolean(this.pending) || ["loading", "unloading", "releasing", "reloading", "stopping"].includes(this.status?.state)
        || (this.status?.instance_requests || 0) > 0 || Boolean(this.status?.image_generation?.busy)
        || Boolean(this.status?.scheduler?.active || this.status?.scheduler?.waiting);
    },
    get modelNavigationSelected() { return this.page === "management" && ["library", "families", "model", "images", "speech"].includes(this.tab); },
    get managementTitle() { return { model: "Models", images: "Image setup", speech: "Speech setup", downloads: "Downloads", runtime: "Runtime" }[this.tab] || "Models"; },
    get managementDescription() {
      return { library: "Download, name and reuse model sources across your workspace.", families: "Find supported tasks, architectures and source variants.", model: "Choose a model, load it, and start a conversation.", images: "Prepare the model used to generate and edit images.",
        speech: "Choose a speech model and prepare reusable voices.", downloads: "Follow file downloads without interrupting your model.",
        runtime: "Inspect active work, memory and detailed model state." }[this.tab] || "";
    },
    get playgroundTitle() { return { chat: "Chat", images: "Images", speech: "Speech" }[this.playground]; },
    get serverOrigin() { return typeof location === "undefined" ? "" : location.origin; },
    get runningName() { return this.status?.model || this.liveSource?.id || "No chat model"; },
    get runningState() {
      if (!this.connected) return "Reconnecting";
      if (this.status?.ready) return "Ready";
      return { idle: "Not loaded", loading: "Loading", releasing: "Pausing for other work", released: "Paused · resumes on request",
        reloading: "Resuming", unloading: "Unloading", stopping: "Stopping", error: "Load failed" }[this.status?.state] || "Not loaded";
    },
    get runningDevice() { return this.status?.device || ""; },
    get selectedDevice() { return this.setting(["overrides", "device"]) || "Automatic"; },
    get selectedContext() {
      const value = this.setting(["overrides", "max_seq_len"]);
      return value == null ? "Model default" : `${Number(value).toLocaleString()} tokens`;
    },
    get needsReload() { return this.reloadPending || this.dirty && this.appliedRevision !== this.revision; },
    get canOpenSelectedChat() { return this.connected && this.sameSource && Boolean(this.status?.ready || this.status?.state === "released") && !this.needsReload; },
    get selectedDownloadJob() { return this.jobs.find(job => this.matchesDownload(job)); },
    get selectedDownload() { return this.jobs.find(job => this.jobActive(job) && this.matchesDownload(job)); },
    get canRetrySelectedDownload() { return ["failed", "cancelled"].includes(this.selectedDownloadJob?.state); },
    get selectedLoading() { return this.sameSource && ["loading", "reloading", "releasing", "unloading", "stopping"].includes(this.status?.state); },
    get operationTitle() {
      if (this.selectedDownload) return this.selectedDownload.state === "cancelling" ? "Cancelling download" : "Downloading model files";
      if (this.selectedLoading) return this.runningState;
      if (this.sameSource && this.status?.load?.error) return "Model could not load";
      if (this.canOpenSelectedChat) return this.status?.state === "released" ? "Your model resumes when you send a message" : "Ready to chat";
      if (this.selectedDownloadJob) {
        const terminal = { failed: "Download failed", cancelled: "Download cancelled", succeeded: "Model files downloaded" }[this.selectedDownloadJob.state];
        if (terminal) return terminal;
      }
      return this.draft.model ? "Model selected" : "Choose your first model";
    },
    get operationDetail() {
      const job = this.selectedDownload;
      if (job) return (job.progress?.stage || "Preparing files").replaceAll("_", " ");
      if (this.selectedLoading) {
        const load = this.status.load || {};
        const stage = (load.stage || "Preparing model").replaceAll("_", " ");
        return load.total_groups ? `${stage} · ${load.completed_groups} of ${load.total_groups} weight groups` : stage;
      }
      if (this.canOpenSelectedChat) return this.status?.state === "released" ? "Conversation text is retained. Reloading may take a moment." : "Send a message to start a conversation.";
      const finished = this.selectedDownloadJob;
      if (finished?.state === "failed") return finished.error || "The model files could not be prepared. Check the source and retry the download.";
      if (finished?.state === "cancelled") return "The download was cancelled. Existing files are kept; retry when you are ready.";
      if (finished?.state === "succeeded") return "Download completed. Load the model to prepare it for chat.";
      if (this.draft.model && this.liveSource && !this.sameSource) return "Loading this model replaces the current chat model. Conversation text is retained.";
      return "Inherited settings are ready to use. Customize them only when needed.";
    },
    get operationDeterminate() { return this.selectedDownload ? (this.selectedDownload.progress?.assets || []).some(asset => asset.total_bytes > 0) : (this.status?.load?.total_groups || 0) > 0; },
    get operationProgress() {
      if (this.selectedDownload) return this.jobProgress(this.selectedDownload);
      const load = this.status?.load;
      return load?.total_groups ? Math.min(1, load.completed_groups / load.total_groups) : 0;
    },
    get loadDisabledReason() {
      if (!this.connected) return "Waiting for the server connection. Your settings are kept.";
      if (this.pending) return "Wait for the current action to finish.";
      if (this.resolving) return "Checking this model’s saved settings…";
      if (!this.draft.model) return "Choose a saved model or add a model to get started.";
      if (this.unsupportedReason) return this.unsupportedReason;
      if (this.selectedLoading || ["loading", "reloading", "unloading", "releasing", "stopping"].includes(this.status?.state)) return "Wait for the current model operation to finish.";
      if (this.modelBusy) return "Inference is active or queued. You can change models when it finishes.";
      return "";
    },
    get downloadBusy() { return !this.connected || Boolean(this.pending) || this.jobs.some(job => this.jobActive(job)); },
    get loadLabel() {
      if (this.sameSource && this.status?.state === "error") return "Retry load";
      if (this.sameSource && this.status?.state === "released") return "Reload model";
      return this.sameSource && this.status?.ready ? this.needsReload ? "Apply and reload" : "Reload model" : "Load model";
    },
    get applyHint() {
      if (this.dirty) {
        if (this.sameSource && this.status?.ready) return this.appliedRevision === this.revision
          ? "Draft settings are active. These edits are not explicitly saved; Save defaults persists them."
          : "Unsaved draft. Reload to apply it; Save defaults persists it for future loads.";
        return "Unsaved draft. Load uses these values; Save defaults persists them.";
      }
      if (this.sameSource && this.status?.ready && this.reloadPending) return "Saved defaults changed. Reload to apply them to this model.";
      return "Choosing a source does not change the running model.";
    },
    get capability() {
      const inspected = this.inspectionKey === this.acquisitionKey() ? this.inspection?.capabilities : null;
      return inspected || (this.matchesAcquisition(this.liveAcquisition) ? this.status?.configuration?.capabilities : null);
    },
    get capabilityNote() {
      const caps = this.capability;
      if (!caps) return "Check model files for architecture support. Device and memory checks happen when loading.";
      return `${caps.architecture} · model context ${caps.model_max_seq_len.toLocaleString()}. Choices reflect this build; loading still checks the device and memory.`;
    },
    get unsupportedReason() {
      const device = this.setting(["overrides","device"]);
      if (device && this.capability?.build?.[device.split("(")[0]] === false) return "This executable does not include the selected backend.";
      return "";
    },
    get canSave() { return Boolean(this.preview?.profile_directory) && !this.pending && this.connected; },
    get availability() {
      if (this.inspecting) return "Checking cached files…";
      if (this.inspectionKey !== this.acquisitionKey()) return "Model files not checked yet";
      if (this.inspection?.availability === "available") return `Files available · ${this.acquisitionSummary(this.inspection.result)}`;
      return "Required files unavailable or invalid";
    },
    acquisitionSummary(result) {
      if (result?.readiness) return result.readiness.reason;
      if (Array.isArray(result?.files)) return `${result.files.length} GGUF parts · complete file set`;
      return `${this.formatBytes(result?.weight_bytes)} tensor payload`;
    },
    get inspectionError() { return this.inspectionKey === this.acquisitionKey() ? this.inspection?.error || "" : ""; },
    get savedText() { return JSON.stringify(this.preview?.saved || null, null, 2); },
    get requestedText() { return JSON.stringify(this.preview?.requested || null, null, 2); },
    get effectiveText() { return JSON.stringify(this.status?.configuration?.effective || null, null, 2); },
    get loadedSummary() {
      const config = this.status?.configuration?.effective;
      if (!config) return this.status?.state === "loading" ? "Model loading…" : "No chat model loaded";
      const settings = config.settings;
      return `${this.status.model} · ${settings.device} · ${settings.max_seq_len} context · ${settings.kv_format} KV`;
    },
    async refreshCatalog() {
      const version = ++this.catalogRevision;
      try {
        const catalog = await request("/api/models/catalog");
        if (version !== this.catalogRevision) return;
        this.profiles = catalog.profiles; this.catalogError = "";
      } catch (error) { if (version === this.catalogRevision) this.catalogError = error.message; }
    },
    moveTab(event) {
      const tabs = [...event.currentTarget.querySelectorAll('[role="tab"]')];
      const current = tabs.indexOf(event.target.closest('[role="tab"]'));
      if (current < 0) return;
      const index = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
        : ["ArrowRight", "ArrowDown"].includes(event.key) ? (current + 1) % tabs.length
        : ["ArrowLeft", "ArrowUp"].includes(event.key) ? (current + tabs.length - 1) % tabs.length : null;
      if (index == null) return;
      event.preventDefault(); tabs[index].click(); tabs[index].focus();
    },
    showModels() { this.page = "management"; this.tab = "library"; },
    showManagement(kind) { this.page = "management"; this.tab = kind; },
    openManagement(kind) {
      const tab = typeof kind === "string" ? kind : this.playground === "chat" ? "model" : this.playground;
      this.page = "management"; this.tab = tab;
      this.$nextTick(() => {
        if (this.page === "management" && this.tab === tab) document.getElementById(`${tab}-tab`).focus();
      });
    },
    openPlayground(kind) {
      this.page = "playground"; this.playground = kind;
      // Workspace tabs remain visible across pages, so focus needs no deferred render.
      document.getElementById(kind === "images" ? "image-playground-tab" : kind === "speech" ? "speech-playground-tab" : "chat-tab").focus();
    },
    async selectSource(source, activate = true) {
      const version = ++this.revision;
      this.draft = { model: source.id }; this.formDraft = null; this.canonical = null; this.downloadSelection = null;
      this.choice = sourceKey(this.source); this.preview = null; this.inspection = null; this.inspectionKey = "";
      this.dirty = false; this.reloadPending = false; this.appliedRevision = null; this.loadAttempt = null; this.settingsOpen = false;
      this.error = ""; this.message = ""; if (activate) this.tab = "model"; this.resolving = true; this.modelInput = source.id;
      this.modelHint = { value: source.id, saved_source: source, revision: source.revision };
      this.attachAdapter = false; this.adapterInput = ""; this.adapterRevision = ""; this.adapterRevisionTouched = false; this.adapterHint = null;
      try {
        this.schemas ||= await request("/api/configuration/schema");
        const overrides = {};
        if (source.revision != null) overrides.revision = source.revision;
        if (source.subfolder != null) overrides.subfolder = source.subfolder;
        const values = { model: source.id, overrides };
        // Saved preferences never hold an adapter. A draft of the live source starts
        // with the live one, so reloading it does not swap in the base.
        const live = this.liveSource && sourceKey(this.liveSource) === sourceKey(source) && this.status.configuration.requested;
        if (live?.adapter) { Object.assign(values, { adapter: live.adapter, adapter_revision: live.adapter_revision || "main" }); this.adapterRevisionTouched = true; }
        const preview = await request("/api/models/resolve", this.post(values));
        // The preview shows what an unset field inherits only when the draft starts with no explicit choice.
        const explicit = Object.keys(overrides).length || live?.adapter;
        const inherited = explicit ? await this.inheritedValues(source.id) : preview.form_values;
        if (version !== this.revision) return;
        this.preview = preview; this.fill(preview, values, inherited); this.resolving = false;
        await this.inspect();
      } catch (error) { if (version === this.revision) this.error = error.message; }
      finally { if (version === this.revision) this.resolving = false; }
    },
    fill(preview, values = this.formDraft?.values || { model: this.draft.model, overrides: {} }, inherited = preview.form_values) {
      const resolved = SchemaTypes.copyJson(inherited || {});
      if (this.form && this.formDraft === this.form.draft) {
        // Validation and saving refresh the same draft. Source selection clears
        // formDraft, so only a new source replaces the editor and its UI state.
        this.formDraft.values = SchemaTypes.copyJson(values);
        this.form.setResolved(resolved);
      } else {
        this.form?.destroy?.();
        this.formDraft = new SchemaTypes.SchemaDraft(this.schemas.text, values, resolved);
        if (this.$refs?.schema) {
          this.form = new SchemaTypes.SchemaForm(this.$refs.schema, this.schemas.text, values, resolved, () => this.edited(), "text",
            { common: ["overrides.device", "overrides.max_seq_len", "images"], hidden: ["adapter", "adapter_revision"], discovery: this.discovery, request });
          this.formDraft = this.form.draft;
        }
      }
      this.form?.setCapabilities(this.capability);
      this.attachAdapter = Boolean(this.setting(["adapter"])); this.adapterInput = this.setting(["adapter"]) || "";
      this.adapterRevision = values.adapter_revision || "";
      this.canonical = { key: this.acquisitionKey(), requested: preview.requested };
      this.choice = sourceKey(this.source);
    },
    async inheritedValues(model = this.draft.model) {
      // A merged preview includes explicit overrides. Only an override-free
      // resolution describes what omitting a field will actually inherit.
      try { return (await request("/api/models/resolve", this.post({ model, overrides: {} }))).form_values || {}; }
      // Explicit overrides can repair an invalid inherited configuration.
      // Keep those requests usable without displaying a guessed fallback.
      catch { return {}; }
    },
    async refreshInheritance() {
      const revision = this.revision, draft = this.formDraft;
      if (!draft) return;
      const inherited = await this.inheritedValues();
      if (revision !== this.revision || draft !== this.formDraft) return;
      draft.resolved = SchemaTypes.copyJson(inherited);
      this.form?.setResolved(inherited);
    },
    edited() { ++this.revision; this.resolving = false; this.inspecting = false; this.dirty = true; this.message = ""; this.choice = sourceKey(this.source); },
    showAdd() {
      if (this.pending === "library") return false;
      this.invalidateSourceInspection(); this.sourcePicker?.reset(); this.sourceInput = ""; this.sourceKind = "hub"; this.sourceSelection = null;
      if (this.sourcePicker) this.sourcePicker.search.options.minLength = 2;
      this.sourceRevision = ""; this.sourceRevisionTouched = false; this.sourceBinding = "auto"; this.aliasInput = ""; this.aliasTouched = false; this.downloadNow = true; this.addError = "";
      // Autofocus reads the DOM value. Flush the cleared source (or the source
      // supplied by addExample) before the picker starts a focus search.
      this.$nextTick(() => this.$refs.addDialog.showModal());
      return true;
    },
    cancelAdd(event) { if (this.pending === "library") event.preventDefault(); },
    closeAdd() { this.invalidateSourceInspection(); this.sourcePicker?.reset(); this.$refs.addDialog.close(); },
    openSettings() {
      this.page = "management"; this.tab = "model";
      this.settingsOpen = true;
      this.$nextTick(() => {
        this.$refs.settings.scrollIntoView({ block: "start" });
        this.$refs.schema.querySelector("input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary")?.focus({ preventScroll: true });
      });
    },

    complete(query, scope, signal, revision, prefix) { return request(completionUrl(query, scope, revision, prefix), { signal }); },
    mountSourceControls() {
      if (typeof SourcePicker === "undefined" || !this.$refs) return;
      this.sourcePicker = new SourcePicker(this.$refs.sourceInput, (query, signal, prefix) => this.complete(query, this.sourceKind, signal, this.sourceRevision, prefix), {
        label: "Model source suggestions", minLength: 2, cooldownKey: () => this.sourceKind,
        onInput: value => { this.sourceInput = value; this.sourceSelection = null; if (!this.sourceRevisionTouched) this.sourceRevision = ""; this.invalidateSourceInspection(); this.suggestAlias(); },
        onSelect: item => this.selectSourceHint(item)
      });
      this.modelPicker = new SourcePicker(this.$refs.modelInput, async (query, signal, prefix) => {
        const result = await this.complete(query, "all", signal, matchingSourceHint(this.modelHint, query)?.revision, prefix);
        const items = [...(result.items || [])], seen = new Set(items.map(item => item.value));
        for (const item of this.options) if (!seen.has(item.source.id) && (!query || item.label.toLowerCase().includes(query.toLowerCase()))) {
          items.push({ value: item.source.id, label: item.label, description: "Saved model source", kind: "model", saved_source: item.source });
        }
        return { items };
      }, { label: "Text model sources", cooldownKey: query => sourceSearchKey(query),
        onInput: value => { this.modelHint = matchingSourceHint(this.modelHint, value); },
        onSelect: item => { this.modelHint = item; if (item.kind !== "directory" || !item.value.endsWith("/")) this.useTypedModel(); }
      });
      this.$refs.modelInput.addEventListener("keydown", event => {
        if (event.key === "Enter" && !event.defaultPrevented && !event.isComposing) { event.preventDefault(); this.useTypedModel(); }
      });
      this.adapterPicker = new SourcePicker(this.$refs.adapterInput, (query, signal, prefix) => this.complete(query, "all", signal, this.adapterRevision, prefix), {
        label: "PEFT adapter sources", cooldownKey: query => sourceSearchKey(query), onSelect: item => {
          this.adapterHint = item;
          if (!this.adapterRevisionTouched) this.adapterRevision = item.value.startsWith("@") ? "" : item.revision || "";
          this.editAdapter();
        }
      });
      if (this.$refs.exportSource) this.exportPicker = new SourcePicker(this.$refs.exportSource,
        async (query, signal) => {
          const result = await this.complete(query, query.startsWith("@") ? "local" : "library", signal);
          return { ...result, items: (result.items || []).filter(item => item.value.startsWith("@"))
            .map(item => ({ ...item, disabled: item.cached === false })) };
        }, {
          label: "Library sources to export", minLength: 1,
          onInput: value => { this.exportSource = value; this.suggestExportAlias(); },
          onSelect: item => { this.exportSource = item.value; this.suggestExportAlias(); }
        });
    },
    selectSourceHint(item) {
      this.sourceInput = item.value; this.sourceSelection = item;
      if (item.revision) this.sourceRevision = item.revision;
      this.invalidateSourceInspection(); this.suggestAlias();
    },
    setSourceKind(kind) {
      this.sourceKind = kind; this.sourceSelection = null; this.invalidateSourceInspection(); this.sourcePicker?.reset();
      if (this.sourcePicker) this.sourcePicker.search.options.minLength = kind === "hub" ? 2 : 1;
      this.$refs?.sourceInput?.focus();
    },
    suggestAlias(value = this.sourceInput) {
      if (!this.aliasTouched) this.aliasInput = value.replace(/[\\/]$/, "").split(/[\\/]/).pop()?.replace(/^@/, "") || "";
    },
    get selectedSource() { return this.sourceSelection?.value === this.sourceInput.trim() ? this.sourceSelection : null; },
    get sourceInspectionKey() { return JSON.stringify([this.sourceInput.trim(), this.sourceRevision, this.selectedSource]); },
    get currentInspection() { return this.inspectionSourceKey === this.sourceInspectionKey ? this.sourceInspection : null; },
    get exactGguf() { return this.sourceBinding !== "directory" && /\.gguf$/i.test(this.selectedSource?.file || ""); },
    get addScope() {
      if (this.sourceKind === "local") return "Register files already on this server; no download is needed.";
      if (this.exactGguf) return "Download this exact GGUF file. Other variants in the repository are not selected.";
      if (this.currentInspection) return this.selectionSummary;
      return "Clumsy checks repository metadata first, then shows the checkpoint files or variants to choose.";
    },
    get addLabel() {
      if (this.inspectingSource) return "Checking files…";
      if (this.sourceKind === "hub" && !this.exactGguf && !this.currentInspection) return "Review files";
      return this.sourceKind === "hub" && this.downloadNow ? "Add and download" : "Add to library";
    },
    invalidateSourceInspection() {
      ++this.sourceInspectRevision; this.sourceInspectAbort?.abort(); this.sourceInspectAbort = null; this.inspectingSource = false;
      this.sourceInspection = null; this.inspectionSourceKey = ""; this.selectedFiles = []; this.sourceEntrypoint = "__choose__"; this.fileQuery = "";
    },
    resetSourceReview() { this.invalidateSourceInspection(); this.sourcePicker?.reset(); },
    sourceRevisionEdited() { this.sourceRevisionTouched = true; this.resetSourceReview(); },
    sourceBody(inspection) {
      const selected = this.selectedSource, body = { source: selected?.source || this.sourceInput.trim() };
      const revision = inspection?.revision || this.sourceRevision || selected?.revision;
      if (revision) body.revision = revision;
      if (selected?.subfolder != null) body.subfolder = selected.subfolder;
      if (inspection) { body.files = this.selectedFiles; body.entrypoint = this.sourceEntrypoint; }
      else if (selected?.file) body.file = selected.file;
      return body;
    },
    async inspectSource(skipExactFile = false) {
      if (!this.sourceInput.trim()) return;
      const revision = ++this.sourceInspectRevision, initialKey = this.sourceInspectionKey;
      this.sourceInspectAbort?.abort(); const controller = new AbortController(); this.sourceInspectAbort = controller;
      this.inspectingSource = true; this.addError = "";
      try {
        const input = { source: this.sourceInput.trim(), revision: this.sourceRevision || undefined };
        const normalized = await request("/api/sources/normalize", { ...this.post(input), signal: controller.signal });
        if (revision !== this.sourceInspectRevision || initialKey !== this.sourceInspectionKey) return false;
        this.sourceRevision = normalized.revision; this.sourceSelection = { ...normalized, value: input.source };
        this.suggestAlias(normalized.file || normalized.subfolder || normalized.source); this.sourcePicker?.reset();
        const key = this.sourceInspectionKey;
        if (skipExactFile && this.exactGguf) return true;
        const result = await request("/api/library/inspect", { ...this.post(this.sourceBody()), signal: controller.signal });
        if (revision !== this.sourceInspectRevision || key !== this.sourceInspectionKey) return;
        this.sourceInspection = result; this.inspectionSourceKey = key;
        this.selectedFiles = [...(result.selected_files || [])]; this.sourceEntrypoint = result.entrypoint ?? "__choose__";
        this.changeSourceBinding();
        this.$nextTick?.(() => this.$refs?.fileReview?.focus());
      } catch (error) { if (revision === this.sourceInspectRevision && error.name !== "AbortError") this.addError = error.message; }
      finally { if (revision === this.sourceInspectRevision) { this.inspectingSource = false; this.sourceInspectAbort = null; } }
    },
    changeSourceBinding() {
      if (this.sourceBinding === "directory") this.sourceEntrypoint = this.currentInspection?.subfolder || "";
      else if (!this.entrypointChoices.some(item => item.value === this.sourceEntrypoint)) this.sourceEntrypoint = this.selectedFiles.length === 1 ? this.selectedFiles[0] : "__choose__";
      this.addError = "";
    },
    selectFileGroup(group) {
      this.selectedFiles = [...group.files]; this.sourceEntrypoint = group.entrypoint;
      if (this.sourceBinding !== "directory") this.sourceBinding = group.entrypoint_kind === "file" ? "file" : "model";
      this.changeSourceBinding();
    },
    get sourceFileGroups() { return this.currentInspection?.groups || []; },
    fileGroupSelected(group) { return (this.sourceBinding === "directory" || this.sourceEntrypoint === group.entrypoint) && group.files.length === this.selectedFiles.length && group.files.every(path => this.selectedFiles.includes(path)); },
    toggleInspectedFile(file, selected) {
      this.selectedFiles = selected ? [...new Set([...this.selectedFiles, file.path])] : this.selectedFiles.filter(path => path !== file.path);
      if (!this.entrypointChoices.some(item => item.value === this.sourceEntrypoint)) this.sourceEntrypoint = "__choose__";
      if (selected && this.sourceEntrypoint === "__choose__" && this.selectedFiles.length === 1 && /\.gguf$/i.test(file.path)) this.sourceEntrypoint = file.path;
    },
    get visibleInspectedFiles() { const query = this.fileQuery.trim().toLowerCase(); return (this.currentInspection?.files || []).filter(file => !query || [file.path, file.kind, file.group].join(" ").toLowerCase().includes(query)); },
    get selectedFileRows() { return (this.currentInspection?.files || []).filter(file => this.selectedFiles.includes(file.path)); },
    get selectionSummary() {
      const rows = this.selectedFileRows, bytes = rows.reduce((sum, file) => sum + (file.bytes || 0), 0);
      return `${rows.length} selected file${rows.length === 1 ? "" : "s"} · ${rows.some(file => file.bytes == null) ? "at least " : ""}${this.formatBytes(bytes)}`;
    },
    get entrypointChoices() {
      if (this.sourceBinding === "directory") return [{ value: this.currentInspection?.subfolder || "", label: this.currentInspection?.subfolder || "Repository root" }];
      const choices = new Map();
      for (const group of this.currentInspection?.groups || []) if ((this.sourceBinding !== "file" || group.entrypoint_kind === "file") && group.files.every(file => this.selectedFiles.includes(file))) choices.set(group.entrypoint, { value: group.entrypoint, label: `${group.label} · ${group.entrypoint || "repository root"}` });
      for (const file of this.selectedFileRows) choices.set(file.path, { value: file.path, label: file.path });
      return [...choices.values()];
    },
    get selectionReady() { return !this.currentInspection || this.selectedFiles.length > 0 && this.entrypointChoices.some(item => item.value === this.sourceEntrypoint); },
    async addSource() {
      if (this.pending || this.inspectingSource || !this.sourceInput.trim() || !this.aliasInput.trim()) return;
      if (this.sourceKind === "hub" && !this.currentInspection && !await this.inspectSource(true)) return;
      if (!this.selectionReady) { this.addError = "Select the files to download and the checkpoint or component this alias should open."; return; }
      const body = { alias: this.aliasInput.trim(), ...this.sourceBody(this.currentInspection), download: this.sourceKind === "hub" && this.downloadNow };
      if (this.sourceBinding !== "auto") body.kind = this.sourceBinding;
      this.pending = "library"; this.addError = "";
      try {
        const result = await request("/api/library", this.post(body));
        this.closeAdd(); this.page = "management"; this.tab = "library";
        if (result.job) this.noticeDownload(result.job, result.entry?.id || body.alias);
        else this.message = `${result.entry?.id || body.alias} added to the library${body.download ? "; files are already available." : "."}`;
        await this.refreshLibrary();
      } catch (error) { this.addError = error.message; }
      finally { this.pending = ""; }
    },
    async refreshLibrary() {
      const revision = ++this.libraryRevision; this.libraryLoading = true;
      try { const result = await request("/api/library"); if (revision === this.libraryRevision) { this.library = result.items || []; this.retained = result.retained || []; this.libraryError = ""; } }
      catch (error) { if (revision === this.libraryRevision) this.libraryError = error.message; }
      finally { if (revision === this.libraryRevision) this.libraryLoading = false; }
    },
    async refreshDiscovery() {
      try {
        this.discovery = await request("/api/discovery"); sourceDiscovery = this.discovery; this.discoveryError = "";
        this.form?.setDiscovery?.(this.discovery);
        if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent("clumsy:discovery", { detail: this.discovery }));
      } catch (error) { this.discoveryError = error.message; }
    },
    get filteredLibrary() { const query = this.libraryQuery.trim().toLowerCase(); return this.library.filter(item => !query || [item.id, item.source, item.description].join(" ").toLowerCase().includes(query)); },
    libraryConversion(item) {
      const id = item.conversion?.id || (item.exported && item.download?.id);
      return this.exportJobs.find(job => job.id === id) || item.conversion || (item.exported ? item.download : null);
    },
    libraryJob(item) { return this.libraryConversion(item) || this.jobs.find(job => job.id === item.download?.id) || item.download; },
    libraryReady(item) { return ["downloaded", "local"].includes(item.availability); },
    libraryActive(item) { const job = this.libraryJob(item); return job && this.jobActive(job); },
    libraryState(item) {
      const job = this.libraryJob(item);
      if (job && ["running", "cancelling", "failed", "cancelled"].includes(job.state)) {
        if (this.libraryConversion(item)) return this.exportState(job);
        return { running: "Downloading", cancelling: "Cancelling", failed: "Download failed", cancelled: "Cancelled" }[job.state];
      }
      return { local: "On server", downloaded: "Cached", downloading: "Downloading", converting: "Exporting", incomplete: "Incomplete", registered: "Not downloaded" }[item.availability] || item.availability;
    },
    libraryProgress(item) { const job = this.libraryJob(item); return this.libraryConversion(item) ? this.exportProgress(job) : job ? this.jobProgress(job) : 0; },
    libraryProgressText(item) { const job = this.libraryJob(item); return job?.error || (this.libraryActive(item) ? job.progress?.stage || "Preparing files…" : ""); },
    libraryAssetLabel(item) { return item.kind === "model" || item.kind === "adapter" ? "Checkpoint" : item.kind === "directory" || item.asset_type === "assets" ? "Asset collection" : "Asset"; },
    libraryAliasHint(item) { return this.libraryAssetLabel(item) === "Asset collection" ? `Select one component with @${item.id}/path/to/file.` : ""; },
    get exportBusy() { return this.exportJobs.some(job => this.jobActive(job)); },
    get exportFormats() { return (this.encoding?.formats || []).filter(format => format.available); },
    get copyUnchanged() { return this.exportFormat === "copy"; },
    get selectedExportFormat() { return this.exportFormats.find(format => format.id === this.exportFormat); },
    get selectedExportPreset() { return this.encoding?.presets?.find(preset => preset.id === this.exportPreset); },
    get exportBalancedAvailable() { return Boolean(this.selectedExportFormat?.default_tiers); },
    get exportTierFormats() {
      return this.exportCustomTiers ? [this.exportFormat, this.exportMiddle, this.exportLate]
        : this.selectedExportFormat?.default_tiers || [];
    },
    encodingLabel(format) { return this.encoding?.formats?.find(item => item.id === format)?.label || format || "Unchanged"; },
    get exportRecipeSummary() {
      if (this.copyUnchanged) return "Copy text model weights in their original encodings, without vision components. GGUF requires a complete text model with embedded chat assets.";
      if (this.exportPreset === "uniform") return `${this.encodingLabel(this.exportFormat)} for eligible projections in selected layers.`;
      const tiers = this.exportTierFormats.map(format => this.encodingLabel(format));
      return tiers.length === 3 ? `Early third: ${tiers[0]} · Middle third: ${tiers[1]} · Final third: ${tiers[2]}. Layer positions use the original model depth.` : "Select a base encoding with a balanced policy.";
    },
    async refreshEncoding() {
      if (this.encodingLoading) return;
      this.encodingLoading = true; this.encodingError = "";
      try {
        this.encoding = await request("/api/library/encoding");
        if (!this.copyUnchanged && !this.selectedExportFormat) this.exportFormat = this.exportFormats[0]?.id || "copy";
        this.changeExportFormat();
      } catch (error) { this.encodingError = error.message; }
      finally { this.encodingLoading = false; }
    },
    showExport(item) {
      if (this.pending || !this.libraryReady(item)) return false;
      this.exportSource = "@" + item.id; this.exportAliasTouched = false; this.exportError = "";
      this.exportAllLayers = true; this.exportLayers = ""; this.exportCustomTiers = false;
      this.changeExportFormat(); this.exportPicker?.reset();
      this.$nextTick?.(() => {
        if (this.$refs.exportAdvanced) this.$refs.exportAdvanced.open = false;
        this.$refs.exportDialog.showModal(); this.$refs.exportDialog.scrollTop = 0;
        this.$refs.exportHeading?.focus({ preventScroll: true });
      });
      if (!this.encoding || this.encodingError) this.refreshEncoding();
      return true;
    },
    closeExport() { if (this.pending === "export") return; this.exportPicker?.reset(); this.$refs.exportDialog.close(); },
    cancelExportDialog(event) { if (this.pending === "export") event.preventDefault(); },
    changeExportFormat() {
      if (this.exportPreset === "balanced" && !this.exportBalancedAvailable) this.exportPreset = "uniform";
      const tiers = this.selectedExportFormat?.default_tiers || [];
      this.exportMiddle = tiers[1] || this.exportFormat; this.exportLate = tiers[2] || this.exportFormat;
      this.suggestExportAlias();
    },
    changeExportPreset() { this.exportCustomTiers = false; this.suggestExportAlias(); },
    suggestExportAlias() {
      if (!this.exportAliasTouched) this.exportAlias = `${this.exportSource.replace(/^@/, "").replace(/\/$/, "")}-${this.exportFormat}${this.exportPreset === "balanced" ? "-balanced" : ""}`;
    },
    selectedExportLayers() {
      if (this.exportAllLayers) return null;
      const layers = new Set();
      if (!this.exportLayers.trim()) throw new Error("Enter the zero-based layers to encode, such as 0-7, 12, 16-23.");
      for (const part of this.exportLayers.split(",")) {
        const match = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(part.trim());
        if (!match) throw new Error("Use layer numbers or inclusive ranges separated by commas, such as 0-7, 12.");
        const first = Number(match[1]), last = Number(match[2] || match[1]);
        if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first > last || last - first >= 4096) throw new Error("Use ascending layer ranges and at most 4096 selected layers.");
        for (let layer = first; layer <= last; layer++) layers.add(layer);
        if (layers.size > 4096) throw new Error("Select at most 4096 layers.");
      }
      return [...layers].sort((left, right) => left - right);
    },
    async startExport() {
      if (this.pending || this.exportBusy || this.encodingLoading || !this.encoding?.enabled) return;
      this.exportError = "";
      let body;
      try {
        const source = this.exportSource.trim(), alias = this.exportAlias.trim();
        if (!source.startsWith("@") || source.length < 2) throw new Error("Choose a ready Library alias or @alias/path to a checkpoint.");
        if (!alias || alias.startsWith("@")) throw new Error("Enter a new alias without the @ prefix.");
        if (this.library.some(item => item.id === alias)) throw new Error("That alias already exists. Choose a new output alias.");
        body = { source, alias };
        if (!this.copyUnchanged) {
          if (!this.selectedExportFormat || this.exportPreset === "balanced" && !this.exportBalancedAvailable) throw new Error("Choose an available encoding and tensor policy.");
          body.encoding = { format: this.exportFormat, preset: this.exportPreset,
            layers: this.selectedExportLayers(), tier_formats: this.exportPreset === "balanced" && this.exportCustomTiers ? this.exportTierFormats : null };
        }
      } catch (error) { this.exportError = error.message; return; }
      this.pending = "export";
      try {
        const result = await request("/api/library/exports", this.post(body));
        this.exportJobs = [result.job, ...this.exportJobs.filter(job => job.id !== result.job.id)];
        this.exportNotice = { id: result.job.id, label: body.alias }; this.updateExportNotice();
        this.exportPicker?.reset(); this.$refs.exportDialog.close(); this.page = "management"; this.tab = "library";
        await this.refreshLibrary();
      } catch (error) { this.exportError = error.message; }
      finally { this.pending = ""; }
    },
    exportState(job) { return ({ running: job?.encoding ? "Quantizing" : "Copying", cancelling: "Cancelling", succeeded: "Ready", failed: "Export failed", cancelled: "Cancelled" })[job?.state] || job?.state || ""; },
    exportProgress(job) {
      const progress = job?.progress;
      return job?.state === "succeeded" ? 1 : progress?.total_tensors ? Math.min(1, (progress.completed_tensors || 0) / progress.total_tensors) : 0;
    },
    exportProgressText(job) {
      if (job?.error) return job.error;
      if (job?.state === "cancelling") return "Stopping at the next safe boundary. The current tensor may need to finish.";
      const progress = job?.progress || {}, stage = (progress.stage || "preparing").replaceAll("_", " ");
      return progress.total_tensors ? `${progress.completed_tensors || 0} / ${progress.total_tensors} tensors · ${this.formatBytes(progress.completed_bytes || 0)} written${progress.current_tensor ? " · " + progress.current_tensor : ""}` : stage;
    },
    exportJobRecipe(job) {
      const encoding = job?.encoding;
      if (!encoding) return "Copy unchanged · Text model weights";
      return `${this.encodingLabel(encoding.format)} · ${encoding.preset === "balanced" ? "Balanced depth tiers" : "Uniform"}${encoding.layers ? ` · ${encoding.layers.length} selected layers` : " · All layers"}`;
    },
    updateExportNotice() {
      if (!this.exportNotice) return;
      const job = this.exportJobs.find(job => job.id === this.exportNotice.id);
      if (job) this.exportNotice = { ...this.exportNotice, title: `${this.exportState(job)}: ${this.exportNotice.label}`, detail: this.exportProgressText(job) };
    },
    async cancelExport(job) {
      if (this.pending || !this.jobActive(job) || job.state === "cancelling") return;
      this.pending = "cancel-export";
      try {
        const result = await request(`/api/library/exports/${encodeURIComponent(job.id)}/cancel`, this.post({}));
        this.exportJobs = this.exportJobs.map(current => current.id === job.id ? result.job : current);
        if (this.exportDetailId === job.id && this.exportDetail) this.exportDetail = { ...this.exportDetail, state: result.job.state };
        this.updateExportNotice();
      } catch (error) { this.libraryError = error.message; this.exportDetailError = error.message; }
      finally { this.pending = ""; }
    },
    showExportDetail(job) {
      if (!job) return;
      this.exportDetailId = job.id; this.exportDetail = job; this.exportDetailError = ""; this.exportPlanQuery = "";
      this.$nextTick?.(() => this.$refs.exportDetailDialog.showModal()); this.refreshExportDetail();
    },
    async refreshExportDetail() {
      const id = this.exportDetailId; if (!id) return;
      const revision = ++this.exportDetailRevision; this.exportDetailLoading = true;
      try {
        const result = await request(`/api/library/exports/${encodeURIComponent(id)}`);
        if (revision === this.exportDetailRevision && id === this.exportDetailId) {
          const detail = result.job || result, observed = this.exportJobs.find(job => job.id === id);
          const newerPhase = observed && (!this.jobActive(observed) && this.jobActive(detail)
            || observed.state === "cancelling" && detail.state === "running");
          this.exportDetail = newerPhase ? { ...detail, ...observed, progress: { ...observed.progress, plan: detail.progress?.plan } } : detail;
          this.exportDetailError = "";
        }
      } catch (error) { if (revision === this.exportDetailRevision) this.exportDetailError = error.message; }
      finally { if (revision === this.exportDetailRevision) this.exportDetailLoading = false; }
    },
    closeExportDetail() { ++this.exportDetailRevision; this.exportDetailId = ""; this.exportDetailLoading = false; this.$refs.exportDetailDialog.close(); },
    get visibleExportPlan() {
      const query = this.exportPlanQuery.trim().toLowerCase();
      return (this.exportDetail?.progress?.plan?.tensors || []).filter(tensor => !query || [tensor.name, tensor.role, tensor.layer, tensor.target_encoding, tensor.reason].join(" ").toLowerCase().includes(query)).slice(0, 200);
    },
    get exportPlanSummary() {
      const plan = this.exportDetail?.progress?.plan;
      return plan ? `${plan.quantized_tensors} tensors planned for encoding · ${this.formatBytes(plan.payload_bytes)} planned tensor payload · Showing ${this.visibleExportPlan.length} of ${plan.tensors.length} decisions; filter to find a tensor.` : "The tensor plan appears after the source is loaded. No tensor data is sent to the browser.";
    },
    showRemove(item) {
      if (this.pending || this.libraryActive(item)) return;
      this.removeItem = item; this.removeFiles = false; this.removeError = ""; this.removePlan = null; this.removePlanError = "";
      this.$nextTick?.(() => this.$refs.removeDialog.showModal()); this.refreshRemovalPlan();
    },
    get canRemoveFiles() { return !this.removePlanLoading && Boolean(this.removePlan?.can_delete_files); },
    get removalSummary() {
      if (this.removePlanLoading) return "Checking files and references…";
      if (!this.removePlan) return "File cleanup is unavailable until references have been checked. You can still remove the alias and keep its files.";
      return this.removePlan.removal_reason || `${this.formatBytes(this.removePlan.reclaimable_bytes || 0)} can be reclaimed; ${this.removePlan.shared_files || 0} shared files will be kept.`;
    },
    async refreshRemovalPlan() {
      const alias = this.removeItem?.id; if (!alias) return;
      const revision = ++this.removePlanRevision; this.removePlanLoading = true; this.removePlanError = ""; this.removeFiles = false;
      try {
        const plan = await request("/api/library/removal-plan", this.post({ alias }));
        if (revision === this.removePlanRevision && this.removeItem?.id === alias) this.removePlan = plan;
      } catch (error) { if (revision === this.removePlanRevision) this.removePlanError = error.message; }
      finally { if (revision === this.removePlanRevision) this.removePlanLoading = false; }
    },
    removalClosed() { ++this.removePlanRevision; this.removePlanLoading = false; },
    closeRemove() { if (this.pending !== "remove-library") { this.removalClosed(); this.$refs.removeDialog.close(); } },
    cancelRemove(event) { if (this.pending === "remove-library") event.preventDefault(); },
    async removeLibrary() {
      if (this.pending || !this.removeItem) return;
      if (this.removeFiles && !this.canRemoveFiles) { this.removeError = "File cleanup is unavailable. Uncheck it to remove only the alias."; return; }
      const alias = this.removeItem.id, remove_files = this.removeFiles;
      this.pending = "remove-library"; this.removeError = "";
      try {
        const result = await request("/api/library/remove", this.post({ alias, remove_files: Boolean(remove_files) }));
        this.$refs.removeDialog.close();
        this.message = result.files_removed ? `${alias} and its unused managed files were removed.` : `${alias} was removed. Its files were kept${result.retained_path ? " at " + result.retained_path : ""}.`;
        await this.refreshLibrary();
      } catch (error) { this.removeError = error.message; }
      finally { this.pending = ""; }
    },
    showRestore(item) {
      if (this.pending) return;
      this.restoreItem = item; this.restoreAlias = item.alias; this.restoreError = "";
      this.$nextTick?.(() => this.$refs.restoreDialog.showModal());
    },
    closeRestore() { if (this.pending !== "restore-library") this.$refs.restoreDialog.close(); },
    cancelRestore(event) { if (this.pending === "restore-library") event.preventDefault(); },
    async restoreLibrary() {
      if (this.pending || !this.restoreItem || !this.restoreAlias.trim()) return;
      this.pending = "restore-library"; this.restoreError = "";
      try {
        await request("/api/library/restore", this.post({ key: this.restoreItem.key, alias: this.restoreAlias.trim() }));
        this.$refs.restoreDialog.close(); this.message = `${this.restoreAlias.trim()} restored to the Library.`; await this.refreshLibrary();
      } catch (error) { this.restoreError = error.message; }
      finally { this.pending = ""; }
    },
    async downloadLibrary(item) {
      if (this.downloadBusy) return;
      await this.perform("download", async () => {
        const result = await request("/api/library", this.post({ alias: item.id, source: item.source, download: true }));
        if (result.job) this.noticeDownload(result.job, item.id); await this.refreshLibrary();
      });
    },
    noticeDownload(job, label) { this.jobs = [job, ...this.jobs.filter(item => item.id !== job.id)]; this.notification = { id: job.id, label, title: `Downloading ${label}`, detail: job.progress?.stage || "Preparing model files…" }; this.updateNotification(); },
    updateNotification() {
      if (!this.notification) return;
      const job = this.jobs.find(item => item.id === this.notification.id); if (!job) return;
      const state = { running: "Downloading", cancelling: "Cancelling", succeeded: "Downloaded", failed: "Download failed", cancelled: "Download cancelled" }[job.state] || job.state;
      this.notification = { ...this.notification, title: `${state}: ${this.notification.label}`, detail: job.error || job.progress?.stage || "" };
    },
    useLibrary(item, task) {
      const source = "@" + item.id;
      if (task === "text") { if (this.pending) return; this.page = "management"; this.selectSource({ id: source }); }
      else { this.openManagement(task === "image" ? "images" : "speech"); this.message = `${source} is available in the source autocomplete fields. Select the component or speech role it belongs to.`; }
    },
    useTypedModel() {
      const id = (this.$refs?.modelInput?.value ?? this.modelInput).trim(); if (!id) return;
      const hint = matchingSourceHint(this.modelHint, id);
      if (hint?.saved_source?.id === id) return this.selectSource(hint.saved_source);
      const source = { id };
      if (hint && !id.startsWith("@")) {
        if (hint.revision != null) source.revision = hint.revision;
        if (hint.value === id && hint.source && hint.subfolder != null) { source.id = hint.source; source.subfolder = hint.subfolder; }
      }
      return this.selectSource(source);
    },
    focusModelSource() { this.page = "management"; this.tab = "model"; this.$nextTick?.(() => this.$refs.modelInput.focus()); },
    get adapterEnabled() { return this.attachAdapter; },
    toggleAdapter(event) { this.attachAdapter = event.target.checked; this.editAdapter(); },
    editAdapterSource() {
      this.adapterHint = matchingSourceHint(this.adapterHint, this.adapterInput.trim());
      if (!this.adapterRevisionTouched) this.adapterRevision = this.adapterInput.trim().startsWith("@") ? "" : this.adapterHint?.revision || "";
      this.editAdapter();
    },
    editAdapter() {
      if (!this.formDraft) return;
      this.formDraft.set(["adapter"], this.attachAdapter ? this.adapterInput.trim() : undefined);
      this.formDraft.set(["adapter_revision"], this.attachAdapter ? this.adapterRevision.trim() || undefined : undefined);
      this.edited();
    },
    showFamilies(task = "all") { this.page = "management"; this.tab = "families"; this.familyTask = task; this.familyQuery = ""; },
    get familyTasks() { return [...new Set((this.discovery?.families || []).flatMap(family => family.tasks))].sort(); },
    taskLabel(task) { return ({ text: "Text generation", image: "Image generation", speech: "Speech synthesis", transcription: "Speech transcription", embedding: "Embeddings", component: "Model components" })[task] || task; },
    get filteredFamilies() {
      const query = this.familyQuery.trim().toLowerCase();
      return (this.discovery?.families || []).filter(family => (this.familyTask === "all" || family.tasks.includes(this.familyTask))
        && (!query || [family.label, family.id, family.model_type, ...family.architectures, ...family.tasks, ...family.requirements, ...family.examples,
          ...family.roles.flatMap(role => [role.id, role.label, role.description, ...role.examples])].join(" ").toLowerCase().includes(query)));
    },
    get filteredFormats() { const query = this.formatQuery.trim().toLowerCase(); return (this.discovery?.quantization_formats || []).filter(format => !query || [format.id, format.label, format.name, format.grid_policy].join(" ").toLowerCase().includes(query)); },
    formatImport(format) { return format.gguf_import ? "Available" : format.required_feature ? `Requires ${format.required_feature}` : "No GGUF type mapping"; },
    addExample(source) { if (this.showAdd()) { this.sourceInput = source; this.suggestAlias(); } },
    post(value) { return { method: "POST", body: JSON.stringify(value) }; },
    loadRequest() {
      if (!this.draft.model || !this.formDraft) throw new Error("Choose a model source first.");
      if (this.attachAdapter && !this.adapterInput.trim()) {
        this.$refs?.adapterInput?.focus(); throw new Error("Choose a PEFT LoRA adapter source, or turn off Attach a PEFT LoRA adapter.");
      }
      this.formDraft.values.model = this.draft.model;
      const value = this.form ? this.form.value() : this.formDraft.value();
      // A revision belongs to its adapter: with none set, the request names the base.
      if (!value.adapter) delete value.adapter_revision;
      return value;
    },
    acquisitionRequest() {
      const result = { model: this.draft.model, revision: this.source.revision, subfolder: this.source.subfolder,
        offline: this.setting(["offline"]) || false };
      for (const key of ["chat_assets","cache_dir","adapter"]) if (this.setting([key])) result[key] = this.setting([key]);
      // The source owner resolves an untouched adapter revision from its URL or main.
      if (result.adapter && this.setting(["adapter_revision"])) result.adapter_revision = this.setting(["adapter_revision"]);
      return result;
    },
    acquisitionKey() { return JSON.stringify(this.acquisitionRequest()); },
    canonicalAcquisition() {
      const current = this.acquisitionRequest();
      const requested = this.canonical?.key === JSON.stringify(current) ? this.canonical.requested : null;
      const source = requested?.settings?.source;
      if (!source) {
        // Compare a plain adapter to its default revision without sending a
        // revision that would override one embedded in a URL or library alias.
        if (current.adapter && !current.adapter_revision) current.adapter_revision = "main";
        return current;
      }
      return { ...current, model: source.id, revision: source.revision || "main", subfolder: source.subfolder || "",
        chat_assets: requested.chat_assets, cache_dir: requested.cache_dir, adapter: requested.adapter,
        adapter_revision: requested.adapter ? requested.adapter_revision || "main" : undefined };
    },
    matchesDownload(job) {
      // A retry can be pinned to a commit while validation and the live
      // configuration still describe the branch requested by the same draft.
      const selected = this.downloadSelection;
      const current = selected && selected.key === this.acquisitionKey() ? selected.source : this.canonicalAcquisition();
      return this.matchesAcquisition(job.source, job.owned_cache, current);
    },
    matchesAcquisition(source, ownedCache = false, current = this.canonicalAcquisition()) {
      return Boolean(source) && ["model", "revision", "subfolder", "chat_assets", "cache_dir", "adapter", "adapter_revision"]
        .every(key => key === "cache_dir" && ownedCache && !current.cache_dir
          || (source[key] || "") === (current[key] || ""));
    },
    async resolveDraft() {
      const version = this.revision; this.resolving = true; this.error = "";
      try {
        const result = await request("/api/models/resolve", this.post(this.loadRequest()));
        const inherited = await this.inheritedValues();
        if (version === this.revision) { this.preview = result; this.fill(result, undefined, inherited); this.message = "Settings checked. The device and available memory are checked when the model loads."; }
      } catch (error) { if (version === this.revision) { this.error = error.message; managementError(this.error); } }
      finally { if (version === this.revision) this.resolving = false; }
    },
    async inspect() {
      if (!this.draft.model) return;
      const version = this.revision, inspection = ++this.inspectionRevision, key = this.acquisitionKey(); this.inspecting = true;
      try {
        const result = await request("/api/models/inspect", this.post(this.acquisitionRequest()));
        if (version === this.revision && inspection === this.inspectionRevision) { this.inspection = result; this.inspectionKey = key; this.form?.setCapabilities(this.capability); }
      } catch (error) { if (version === this.revision && inspection === this.inspectionRevision) this.error = error.message; }
      finally { if (version === this.revision && inspection === this.inspectionRevision) this.inspecting = false; }
    },
    validForm() {
      const form = this.$refs?.settings;
      if (!form || form.checkValidity()) return true;
      this.page = "management"; this.tab = "model"; this.settingsOpen = true;
      this.$nextTick(() => form.reportValidity());
      return false;
    },
    async loadModel() {
      if (this.modelBusy || this.resolving || this.unsupportedReason || !this.validForm()) return;
      const revision = this.revision;
      await this.perform("load", async () => {
        const result = await request("/api/models/load", this.post(this.loadRequest()));
        this.loadAttempt = { instance: result.instance_id, revision };
        this.message = ""; this.observe(result);
      });
    },
    async unloadModel() {
      if (this.modelBusy) return;
      await this.perform("unload", async () => {
        this.observe(await request("/api/models/unload", this.post({})));
        this.message = "Model unloaded. Conversation text is retained.";
      });
    },
    async saveDefaults() {
      if (!this.canSave || !this.validForm()) return;
      await this.perform("save", async () => {
        const body = this.loadRequest();
        body.generation ||= this.formDraft.get(["generation"], true);
        if (!body.generation) throw new Error("Set temperature and top p before saving defaults.");
        this.preview = await request("/api/models/defaults", this.post(body));
        this.fill(this.preview, undefined, await this.inheritedValues());
        this.dirty = false; this.reloadPending = this.sameSource && this.appliedRevision !== this.revision;
        this.message = "Defaults saved for future loads. The running model is unchanged.";
        await this.refreshCatalog();
      });
    },
    acceptDownload(job, key) {
      if (key && key === this.acquisitionKey()) this.downloadSelection = { key, source: job.source };
      this.jobs = [job, ...this.jobs.filter(item => item.id !== job.id)];
    },
    async download() {
      if (this.downloadBusy || !this.draft.model) return;
      await this.perform("download", async () => {
        const selection = this.acquisitionRequest(), key = JSON.stringify(selection);
        const job = await request("/api/downloads", this.post(selection));
        this.acceptDownload(job, key);
        await this.refreshCatalog();
      });
    },
    async jobAction(job, action) {
      if (this.pending || !this.connected) return;
      await this.perform(action, async () => {
        const key = action === "retry" && this.selectedDownloadJob?.id === job.id ? this.acquisitionKey() : null;
        const result = await request(`/api/downloads/${encodeURIComponent(job.id)}/${action}`, this.post({}));
        this.acceptDownload(result, key);
      });
    },
    async perform(name, operation) {
      if (this.pending) return;
      this.pending = name; this.error = ""; this.message = "";
      try { await operation(); } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    jobName(job) {
      const source = job.source;
      return source?.preset?.name || (source?.adapter ? `${source.model} + ${source.adapter}` : source?.model) || "Download";
    },
    jobActive(job) { return job.state === "running" || job.state === "cancelling"; },
    jobProgress(job) {
      if (job.state === "succeeded") return 1;
      const assets = job.progress?.assets || [];
      const total = assets.reduce((sum, asset) => sum + (asset.total_bytes || 0), 0);
      const done = assets.reduce((sum, asset) => sum + (asset.completed_bytes || 0), 0);
      return total ? Math.min(1, done / total) : job.state === "succeeded" ? 1 : 0;
    },
    formatBytes(value) {
      return value == null ? "unknown size" : value >= 1073741824 ? `${(value / 1073741824).toFixed(2)} GiB`
        : value >= 1048576 ? `${(value / 1048576).toFixed(1)} MiB` : `${Number(value).toLocaleString()} B`;
    }
  };
}

function imageGenerator(request = api, now = () => performance.now()) {
  return {
    connected: false, status: null, image: null, pending: "", error: "", result: null, filled: false, abortPending: null, abortRequestedAt: null,
    schemas: null, form: null, formDraft: null, preview: null, profile: "local-image", profileInput: "local-image", profileChoice: "", presetChoice: "",
    profiles: [], presets: [], revision: 0, resolving: false, message: "", inspection: null, inspectionCache: undefined,
    inspecting: false, inspectionRevision: 0, downloadState: "",
    prompt: "", width: "1024", height: "1024", seed: "", steps: "40", generationLimits: null,
    discovery: sourceDiscovery,
    init() {
      this.onStatus = event => this.observe(event.detail.status, event.detail.requestStartedAt);
      this.onOffline = () => { this.connected = false; };
      window.addEventListener("clumsy:status", this.onStatus);
      window.addEventListener("clumsy:offline", this.onOffline);
      this.onDiscovery = event => { this.discovery = event.detail; this.form?.setDiscovery?.(this.discovery); };
      window.addEventListener("clumsy:discovery", this.onDiscovery);
      this.refreshProfiles();
      if (typeof state !== "undefined" && state) this.observe(state);
    },
    destroy() {
      this.form?.destroy?.(); window.removeEventListener("clumsy:discovery", this.onDiscovery);
      window.removeEventListener("clumsy:status", this.onStatus);
      window.removeEventListener("clumsy:offline", this.onOffline);
    },
    observe(next, requestStartedAt) {
      this.status = next; this.connected = true;
      const incoming = next.image_generation;
      // A poll begun during generation can arrive after its completed response.
      const completed = this.result?.clumsy?.request_id;
      const stale = completed && incoming?.job?.id === completed && incoming.busy;
      this.image = stale ? { ...incoming, busy: false, job: this.image.job } : incoming;
      if (this.abortRequested && Number.isFinite(requestStartedAt) && requestStartedAt > this.abortRequestedAt
        && incoming?.busy === false && next.scheduler?.active === false && next.scheduler?.waiting === 0) this.abortRequestedAt = null;
      const config = this.image?.configuration;
      if (config && !this.filled) {
        this.filled = true;
        this.selectProfile(incoming.profile || "local-image", undefined, incoming.profile_directory ? undefined : config);
      }
      // Fit invalid defaults when active limits change, without rewriting edits
      // on every status poll or discarding a valid custom aspect ratio.
      if (!config) this.generationLimits = null;
      else if (!this.generationLimits || this.generationLimits.pixels !== config.max_pixels || this.generationLimits.steps !== config.max_steps) {
        this.generationLimits = { pixels: config.max_pixels, steps: config.max_steps };
        const width = Number(this.width), height = Number(this.height), steps = Number(this.steps);
        if (![width, height].every(n => Number.isInteger(n) && n >= 32 && n <= 2752 && n % 32 === 0) || width * height > config.max_pixels) {
          const side = Math.min(1024, Math.floor(Math.sqrt(config.max_pixels) / 32) * 32);
          this.width = String(side); this.height = String(side);
        }
        if (!Number.isInteger(steps) || steps < 2 || steps > config.max_steps) this.steps = String(Math.min(40, config.max_steps));
      }
      const job = this.downloadJob;
      if (job?.state === "succeeded" && this.downloadState !== job.id) {
        this.downloadState = job.id; this.refreshProfiles(); this.inspectPreset();
      }
    },
    async refreshProfiles() {
      try {
        const result = await request("/api/models/catalog");
        this.profiles = result.image_profiles || []; this.presets = result.presets || [];
        if (!this.formDraft && !this.resolving) {
          const first = this.profiles.find(item => item.profile === this.profile) || this.profiles[0];
          await this.selectProfile(first?.profile || this.profile);
        }
      } catch (error) { this.error = error.message; }
    },
    async selectProfile(id, preset, config) {
      const version = ++this.revision;
      this.profile = id; this.profileInput = id; this.profileChoice = id; this.resolving = true; this.error = ""; this.message = ""; this.inspection = null;
      ++this.inspectionRevision; this.inspecting = false;
      this.preview = null; this.formDraft = null; this.form?.element.replaceChildren(); this.form = null;
      const body = { profile: id, overrides: config || {} };
      if (preset !== undefined) body.preset = preset;
      try {
        this.schemas ||= await request("/api/configuration/schema");
        const preview = await request("/api/images/resolve", this.post(body));
        const inherited = config ? (await request("/api/images/resolve", this.post({ ...body, overrides: {} }))).form_values : preview.form_values;
        if (version !== this.revision) return;
        this.preview = preview; this.presetChoice = preview.requested.recipe?.id || "";
        this.fill(preview, body, inherited);
        if (preview.requested.recipe) await this.inspectPreset();
      } catch (error) { if (version === this.revision) this.error = error.message; }
      finally { if (version === this.revision) this.resolving = false; }
    },
    fill(preview, body = this.formDraft?.values || { profile: this.profile, overrides: {} }, inherited = preview.form_values) {
      if (this.form && this.formDraft === this.form.draft) {
        this.formDraft.values = SchemaTypes.copyJson(body);
        this.form.setResolved(inherited);
        return;
      }
      this.form?.destroy?.();
      this.formDraft = new SchemaTypes.SchemaDraft(this.schemas.image, body, inherited);
      if (this.$refs?.imageSchema) {
        this.form = new SchemaTypes.SchemaForm(this.$refs.imageSchema, this.schemas.image, body, inherited, () => {
          ++this.revision; this.resolving = false; this.message = "";
        }, "image", { discovery: this.discovery, request, common: preview.requested?.recipe
          ? ["overrides.device", "overrides.max_pixels", "overrides.max_steps"]
          : ["overrides.device", "overrides.processor", "overrides.text_encoder", "overrides.transformer", "overrides.decoder", "overrides.scheduler"] });
        this.formDraft = this.form.draft;
      }
    },
    chooseProfile() { if (this.profileChoice) this.selectProfile(this.profileChoice); },
    openSettings() {
      this.$refs.imageSchema.scrollIntoView({ block: "start" });
      this.$refs.imageSchema.querySelector("select, input, textarea")?.focus({ preventScroll: true });
    },
    presetLabel(item) { return item.recipe.name + " · " + (item.download_bytes / 1e9).toFixed(2) + " GB"; },
    useProfileId() { this.selectProfile(this.profileInput.trim()); },
    choosePreset() {
      if (!this.presetChoice) { this.selectProfile("local-image", null); return; }
      const saved = this.profiles.find(item => item.profile === this.presetChoice && item.saved?.recipe?.id === this.presetChoice);
      this.selectProfile(this.presetChoice, saved ? undefined : this.presetChoice);
    },
    get recipe() { return this.preview?.requested?.recipe; },
    get recipeText() { return this.recipe ? JSON.stringify(this.recipe.repositories, null, 2) : ""; },
    get readiness() { return this.preview?.readiness?.reason || ""; },
    get profileLocation() { return this.preview?.profile_directory || "Profiles disabled for this server"; },
    get downloadJob() { return [...(this.status?.downloads?.jobs || [])].reverse().find(job => job.source?.preset?.id === this.recipe?.id); },
    get downloadActive() { return ["running","cancelling"].includes(this.downloadJob?.state); },
    get downloadBusy() { return Boolean(this.pending) || (this.status?.downloads?.jobs || []).some(job => ["running","cancelling"].includes(job.state)); },
    get cacheDirectory() {
      const explicit = this.formDraft?.get(["overrides", "cache_dir"]);
      return explicit === undefined ? this.formDraft?.get(["overrides", "cache_dir"], true) : explicit;
    },
    get selectedDevice() {
      const explicit = this.formDraft?.get(["overrides", "device"]);
      return explicit === undefined ? this.formDraft?.get(["overrides", "device"], true) : explicit;
    },
    get inspectedCache() { return this.inspectionCache === this.cacheDirectory ? this.inspection : null; },
    get missingFiles() { return this.inspectedCache?.availability === "missing"; },
    get inspectionProblem() { return this.inspectedCache?.error || ""; },
    get setupHint() {
      if (this.inspecting) return "Checking the selected cache for this model's files.";
      if (this.pending === "configure") return "Preparing the selected profile for image generation…";
      if (!this.preview) return this.resolving ? "Reading the selected profile…" : "Choose a model or a saved profile to get started.";
      if (this.recipe && !this.preview.readiness?.runnable) return this.readiness || "This executable cannot run the selected image model.";
      if (!this.connected) return "Reconnect to the server to use this model.";
      if (!this.image?.enabled) return "This executable does not include image generation.";
      if (this.blocked || this.imageBusy) return "Wait for the current request and cleanup to finish before changing image models.";
      if (this.downloadActive) return "Wait for the download to finish, then choose Use this model.";
      if (this.missingFiles) return "Download the missing model files, then choose Use this model.";
      return "Choose Use this model to apply this selection and open the image playground.";
    },
    get acquisitionStatus() {
      if (this.inspecting) return "Checking model files…";
      const job = this.downloadJob;
      if (this.downloadActive) return job.state === "cancelling" ? "Cancelling download…" : "Downloading · " + (job.progress?.assets?.filter(asset => asset.state === "ready").length || 0) + " files ready";
      if (job?.state === "failed") return job.error || "Download failed";
      if (!this.inspectedCache) return "Cached availability unchecked";
      if (this.inspectedCache.availability !== "downloaded") return "Required files are not all cached";
      return this.preview?.readiness?.runnable ? "Model files are available" : "Model files found · loader unavailable";
    },
    presetRequest() {
      this.formDraft?.value();
      return { preset: this.recipe.id, profile: this.preview.profile, cache_dir: this.cacheDirectory };
    },
    async inspectPreset() {
      if (!this.recipe) return;
      const revision = this.revision, inspection = ++this.inspectionRevision;
      this.inspecting = true; this.inspection = null; this.error = ""; this.message = "";
      try {
        const body = this.presetRequest();
        const result = await request("/api/presets/inspect", this.post(body));
        if (revision === this.revision && inspection === this.inspectionRevision) {
          this.inspection = result; this.inspectionCache = body.cache_dir;
          this.message = result.availability === "downloaded" ? "File check complete. All model files are available."
            : "File check complete. Download the missing model files to continue.";
        }
      } catch (error) {
        if (revision === this.revision && inspection === this.inspectionRevision) { this.error = error.message; managementError(this.error); }
      } finally { if (inspection === this.inspectionRevision) this.inspecting = false; }
    },
    async downloadPreset() {
      if (!this.recipe || this.downloadBusy) return;
      this.pending = "download"; this.error = "";
      try {
        const job = await request("/api/presets/download", this.post(this.presetRequest()));
        this.status = { ...this.status, downloads: { ...this.status?.downloads, jobs: [...(this.status?.downloads?.jobs || []), job] } };
        this.message = "Download accepted. Progress and cancellation are in Downloads.";
      } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    openLibraryAdd() { window.dispatchEvent(new CustomEvent("clumsy:library-add")); },
    browseFamilies() { window.dispatchEvent(new CustomEvent("clumsy:families", { detail: "image" })); },
    showDownloads() { window.dispatchEvent(new CustomEvent("clumsy:manager-tab", { detail: "downloads" })); },
    showManagement() { window.dispatchEvent(new CustomEvent("clumsy:manager-tab", { detail: "images" })); },
    async saveDefaults() {
      if (this.busy || !this.preview?.profile_directory) return;
      this.pending = "save"; this.error = "";
      try {
        const body = this.form ? this.form.value() : this.formDraft.value();
        this.preview = await request("/api/images/defaults", this.post(body));
        this.fill(this.preview, { profile: this.preview.profile, overrides: {} }); this.message = "Image defaults saved."; await this.refreshProfiles();
      } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    get imageBusy() { return Boolean(this.image?.busy); },
    get busy() { return Boolean(this.pending) || this.imageBusy || this.resolving || this.inspecting; },
    get available() { return this.connected && this.image?.enabled && !["unloading", "stopping"].includes(this.status?.state); },
    get blocked() { return !this.available || Boolean(this.status?.scheduler?.active || this.status?.scheduler?.waiting); },
    get configured() { return Boolean(this.image?.configuration); },
    get activeProfile() { return this.configured ? `${this.image.profile || "Local configuration"} · ${this.image.configuration.model} · ${this.image.configuration.device || "device unavailable"}` : "No image profile configured"; },
    get canGenerate() { return this.available && !this.busy && this.configured; },
    get canConfigure() { return !this.blocked && !this.busy && Boolean(this.preview) && (!this.recipe || this.preview.readiness?.runnable && !this.missingFiles); },
    // A local fetch may be queued behind another client's job. Its abort only
    // suppresses repeat clicks. Only a poll started after that abort can certify
    // idle; a delayed older response says nothing about its cleanup.
    get abortRequested() { return this.abortRequestedAt !== null; },
    get canCancel() { return !this.abortRequested && Boolean((this.pending === "generate" && this.abortPending) || (this.image?.busy && this.image?.job?.state === "running")); },
    get hint() {
      if (!this.image?.enabled) return "Image generation requires an executable built with image-io.";
      if (!this.connected) return "Reconnect to the server to generate images.";
      if (!this.available) return "Wait for model cleanup or server shutdown.";
      return this.configured ? "FIFO on one GPU. Chat can continue on another GPU. Image components load one at a time." : "Choose a saved local profile or download a preset.";
    },
    get progress() {
      if (this.pending === "generate" && !this.imageBusy) return "Waiting for its turn";
      const job = this.image?.job;
      if (!job) return "Ready for an image request";
      if (job.state === "cancelling") return "Cancelling… waiting for device cleanup";
      if (job.state === "succeeded") return "Image generated";
      if (job.state === "cancelled") return "Image request cancelled";
      if (job.state === "failed") return job.error?.error?.message || "Image generation failed";
      return job.phase === "denoising" ? `Denoising · step ${job.completed_steps} of ${job.total_steps}`
        : ({ preparing: "Preparing image device", opening: "Opening components", initializing: "Creating initial noise", vision: "Encoding reference features", conditioning: "Encoding prompt",
          reference_encoding: "Encoding reference latents", decoding: "Decoding image", encoding: "Encoding PNG" }[job.phase] || "Generating image");
    },
    get completedSteps() { return this.image?.job?.completed_steps || 0; },
    get totalSteps() { return this.image?.job?.total_steps || 1; },
    get resultSource() { return this.result ? `data:image/png;base64,${this.result.data[0].b64_json}` : ""; },
    get resultName() { return this.result ? `qwen-image-${this.result.clumsy.seed}.png` : "qwen-image.png"; },
    get resultSummary() { return this.result ? `${this.result.size} · ${this.result.clumsy.steps} steps · seed ${this.result.clumsy.seed}` : ""; },
    integer(value, label, min, max = Number.MAX_SAFE_INTEGER) {
      if (!/^\d+$/.test(String(value))) throw new Error(`${label} must be a whole number.`);
      const n = Number(value);
      if (!Number.isSafeInteger(n) || n < min || n > max) throw new Error(`${label} must be between ${min} and ${max}.`);
      return n;
    },
    post(value) { return { method: "POST", body: JSON.stringify(value) }; },
    async useModel() {
      if (await this.configure()) this.openPlayground("images");
    },
    async configure() {
      if (!this.canConfigure) return false;
      this.pending = "configure"; this.error = ""; this.message = "";
      try {
        const body = this.form ? this.form.value() : this.formDraft.value();
        this.preview = await request("/api/images/load", this.post(body));
        const inherited = await request("/api/images/resolve", this.post({ ...body, overrides: {} }));
        this.fill(this.preview, undefined, inherited.form_values);
        const statusStartedAt = now();
        this.filled = true; this.observe(await request("/api/status"), statusStartedAt); this.message = "Model is ready. Components load when you generate.";
        await this.refreshProfiles();
        return true;
      } catch (error) { this.error = error.message; managementError(this.error); return false; }
      finally { this.pending = ""; }
    },
    async clear() {
      if (this.blocked || this.busy) return;
      this.pending = "clear"; this.error = "";
      try { this.image = await request("/api/images/configuration", { method: "DELETE" }); }
      catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    async generate() {
      if (!this.canGenerate) return;
      this.pending = "generate"; this.error = "";
      const controller = new AbortController();
      this.abortPending = () => { this.abortRequestedAt ??= now(); controller.abort(); };
      try {
        const width = this.integer(this.width, "Width", 32, 2752), height = this.integer(this.height, "Height", 32, 2752);
        const config = this.image.configuration;
        if (width % 32 || height % 32 || width * height > config.max_pixels) throw new Error("Dimensions must be multiples of 32 within the configured pixel limit.");
        if (!this.prompt.trim()) throw new Error("Enter an image prompt.");
        const payload = { model: config.model, prompt: this.prompt, n: 1, size: `${width}x${height}`,
          output_format: "png", response_format: "b64_json", steps: this.integer(this.steps, "Steps", 2, config.max_steps) };
        if (this.seed !== "") payload.seed = this.integer(this.seed, "Seed", 0);
        this.abortRequestedAt = null;
        this.result = null;
        this.result = await request("/api/openai/v1/images/generations", { ...this.post(payload), signal: controller.signal });
        this.image = { ...this.image, busy: false, job: { id: this.result.clumsy.request_id,
          state: "succeeded", phase: "finished", completed_steps: this.result.clumsy.steps, total_steps: this.result.clumsy.steps } };
      } catch (error) {
        this.error = error.name === "AbortError" ? "Cancellation requested." : error.message;
        if (error.name !== "AbortError") managementError(this.error);
      }
      finally { this.pending = ""; this.abortPending = null; }
    },
    async cancel() {
      if (!this.canCancel) return;
      if (this.pending === "generate") { this.abortPending(); return; }
      const id = this.image.job.id;
      this.image.job = { ...this.image.job, state: "cancelling" };
      try { await request(`/api/images/${encodeURIComponent(id)}/cancel`, this.post({})); }
      catch (error) { this.error = error.message; managementError(this.error); }
    }
  };
}



// Speech previews remain local object URLs; replacing a preview releases its Blob.
async function speechAudio(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options,
    headers: { "Content-Type": "application/json", ...options.headers } });
  if (!response.ok) {
    let value;
    try { value = await response.json(); } catch { /* A closed response may not contain JSON. */ }
    throw new Error(value?.error?.message || `HTTP ${response.status}`);
  }
  if (!response.headers.get("content-type")?.startsWith("audio/wav")) throw new Error("Expected a WAV response.");
  const blob = await response.blob();
  if (!blob.size || blob.size > 2304056) throw new Error("Speech output exceeds its supported WAV limit.");
  return { blob, previewId: response.headers.get("x-clumsy-preview-id"),
    requestId: response.headers.get("x-request-id"), seed: response.headers.get("x-clumsy-seed"),
    finish: response.headers.get("x-clumsy-finish-reason") };
}
function speechGenerator(request = api, requestAudio = speechAudio, now = () => performance.now()) {
  return {
    status: null, speech: null, connected: false, pending: "", error: "", message: "",
    schemas: null, form: null, formDraft: null, preview: null,
    profiles: [], profile: "qwen-voices", profileInput: "qwen-voices", profileChoice: "",
    revision: 0, resolving: false, profileTouched: false, voicesRevision: 0, configurationKey: "", voices: [],
    designInput: "Hello. It is good to meet you.", instructions: "", language: "english", seed: "",
    voiceName: "", voiceId: "", voiceChoice: "", input: "", designed: null, spoken: null,
    abortPending: null, abortRequestedAt: null,
    discovery: sourceDiscovery,
    init() {
      this.onStatus = event => this.observe(event.detail.status, event.detail.requestStartedAt);
      this.onOffline = () => { this.connected = false; };
      window.addEventListener("clumsy:status", this.onStatus);
      window.addEventListener("clumsy:offline", this.onOffline);
      this.onDiscovery = event => { this.discovery = event.detail; this.form?.setDiscovery?.(this.discovery); };
      window.addEventListener("clumsy:discovery", this.onDiscovery);
      this.refreshProfiles();
      if (typeof state !== "undefined" && state) this.observe(state);
    },
    destroy() {
      this.form?.destroy?.(); window.removeEventListener("clumsy:discovery", this.onDiscovery);
      window.removeEventListener("clumsy:status", this.onStatus);
      window.removeEventListener("clumsy:offline", this.onOffline);
      this.abortPending?.();
      this.release("designed"); this.release("spoken");
    },
    release(kind) {
      if (this[kind]?.url) URL.revokeObjectURL(this[kind].url);
      this[kind] = null;
    },
    observe(next, requestStartedAt) {
      this.status = next; this.connected = true; this.speech = next.audio_speech;
      if (this.abortRequestedAt !== null && Number.isFinite(requestStartedAt) && requestStartedAt > this.abortRequestedAt
        && this.speech?.busy === false && next.scheduler?.active === false && next.scheduler?.waiting === 0) this.abortRequestedAt = null;
      const key = JSON.stringify([this.speech?.profile, this.speech?.configuration, this.speech?.capabilities?.identity, this.speech?.capabilities?.designer_identity]);
      if (key !== this.configurationKey) {
        this.configurationKey = key;
        this.release("designed"); this.release("spoken"); this.voiceChoice = ""; this.voices = [];
        this.refreshVoices();
      }
      const activeProfile = this.speech?.configuration && (this.speech.profile || this.profile);
      if (activeProfile && !this.profileTouched
        && (this.profile !== activeProfile || !this.formDraft && !this.resolving)) {
        // Active status supersedes an automatic catalog choice, including an
        // outstanding resolve, until the user selects or edits a profile.
        // Resolve saved intent; live u64 defaults are display values, not
        // explicit browser overrides that can round-trip through a JS Number.
        this.selectProfile(activeProfile, true);
      }
      this.form?.setCapabilities(next.capabilities);
    },
    post(value) { return { method: "POST", body: JSON.stringify(value) }; },
    async refreshProfiles() {
      try {
        const result = await request("/api/speech/profiles");
        this.profiles = result.profiles || [];
        if (!this.formDraft && !this.resolving) {
          const id = this.profileTouched ? this.profile
            : this.speech?.profile || this.profiles.find(item => !item.error)?.profile || this.profile;
          await this.selectProfile(id, true);
        }
      } catch (error) { this.error = error.message; }
    },
    async selectProfile(id, automatic = false) {
      if (!automatic) this.profileTouched = true;
      const version = ++this.revision;
      this.profile = id; this.profileInput = id; this.profileChoice = id; this.resolving = true;
      this.error = ""; this.message = ""; this.preview = null; this.formDraft = null;
      this.form?.destroy?.(); this.form?.element.replaceChildren(); this.form = null;
      try {
        this.schemas ||= await request("/api/configuration/schema");
        const body = { profile: id, overrides: {} };
        const preview = await request("/api/speech/resolve", this.post(body));
        const inherited = preview.form_values;
        if (version !== this.revision) return;
        this.preview = preview; this.fill(preview, body, inherited);
      } catch (error) { if (version === this.revision) this.error = error.message; }
      finally { if (version === this.revision) this.resolving = false; }
    },
    fill(preview, body = { profile: this.profile, overrides: {} }, inherited = preview.form_values) {
      if (this.form && this.formDraft === this.form.draft) {
        this.formDraft.values = SchemaTypes.copyJson(body);
        this.form.setResolved(inherited);
        return;
      }
      this.form?.destroy?.();
      this.formDraft = new SchemaTypes.SchemaDraft(this.schemas.speech, body, inherited);
      if (this.$refs?.speechSchema) {
        this.form = new SchemaTypes.SchemaForm(this.$refs.speechSchema, this.schemas.speech, body, inherited, () => {
          this.profileTouched = true; ++this.revision; this.resolving = false; this.message = "";
        }, "speech", { discovery: this.discovery, request, common: ["overrides.source", "overrides.device", "overrides.model", "overrides.designer_source"] });
        this.formDraft = this.form.draft;
      }
    },
    chooseProfile() { if (this.profileChoice) this.selectProfile(this.profileChoice); },
    useProfileId() { this.selectProfile(this.profileInput.trim()); },
    openSettings() {
      this.$refs.speechSchema.scrollIntoView({ block: "start" });
      this.$refs.speechSchema.querySelector("select, input, textarea")?.focus({ preventScroll: true });
    },
    openLibraryAdd() { window.dispatchEvent(new CustomEvent("clumsy:library-add")); },
    browseFamilies() { window.dispatchEvent(new CustomEvent("clumsy:families", { detail: "speech" })); },
    get sourceRoles() { return (this.discovery?.families || []).filter(family => family.tasks.includes("speech")).flatMap(family => family.roles.map(role => ({ ...role, key: family.id + ":" + role.id }))); },
    async useRoleSource(role, source) {
      if (this.busy) return;
      if (!this.formDraft) await this.selectProfile(this.profile);
      if (this.busy || !this.formDraft) return;
      this.formDraft.set(["overrides", role.source_field], source); this.form?.render();
      this.profileTouched = true; ++this.revision; this.message = `${role.label} selected. Check the source requirements before using this profile.`;
      this.openSettings();
    },
    showManagement() { window.dispatchEvent(new CustomEvent("clumsy:manager-tab", { detail: "speech" })); },
    async saveDefaults() {
      if (this.busy || !this.preview?.profile_directory) return;
      this.profileTouched = true;
      this.pending = "defaults"; this.error = ""; this.message = "";
      try {
        const body = this.form ? this.form.value() : this.formDraft.value();
        this.preview = await request("/api/speech/defaults", this.post(body));
        this.fill(this.preview);
        this.message = "Speech defaults saved."; await this.refreshProfiles();
      } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    async configure() {
      if (!this.canConfigure) return;
      this.profileTouched = true;
      this.pending = "configure"; this.error = ""; this.message = "";
      try {
        const body = this.form ? this.form.value() : this.formDraft.value();
        await request("/api/speech/configuration", this.post(body));
        this.release("designed");
        const inherited = await request("/api/speech/resolve", this.post({ profile: body.profile, overrides: {} }));
        this.preview = await request("/api/speech/resolve", this.post(body));
        this.fill(this.preview, body, inherited.form_values);
        const startedAt = now(); this.observe(await request("/api/status"), startedAt);
        this.message = "Speech profile is ready. Models load when you generate.";
        await this.refreshProfiles(); await this.refreshVoices(); this.openPlayground("speech");
      } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    async clear() {
      if (this.busy || this.blocked || !this.configured) return;
      this.pending = "clear"; this.error = "";
      try {
        await request("/api/speech/configuration", { method: "DELETE" });
        const startedAt = now(); this.observe(await request("/api/status"), startedAt);
      } catch (error) { this.error = error.message; managementError(this.error); }
      finally { this.pending = ""; }
    },
    async refreshVoices() {
      const version = ++this.voicesRevision, key = this.configurationKey;
      if (!this.configured) { this.voices = []; return; }
      try {
        const result = await request("/api/speech/voices");
        if (version !== this.voicesRevision || key !== this.configurationKey) return;
        this.voices = result.voices || [];
        if (!this.voiceOptions.some(item => item.id === this.voiceChoice && item.compatible)) {
          this.voiceChoice = this.voiceOptions.find(item => item.compatible)?.id || "";
        }
      } catch (error) {
        if (version === this.voicesRevision && key === this.configurationKey) this.error = error.message;
      }
    },
    get configured() { return Boolean(this.speech?.configuration); },
    get languages() { return this.capabilities.languages || ["english"]; },
    get capabilities() { return this.speech?.capabilities || {}; },
    get available() { return this.connected && this.speech?.enabled && !["unloading", "stopping"].includes(this.status?.state); },
    get speechBusy() { return Boolean(this.speech?.busy); },
    get busy() { return Boolean(this.pending) || this.speechBusy || this.resolving || this.abortRequestedAt !== null; },
    get blocked() { return !this.available || Boolean(this.status?.scheduler?.active || this.status?.scheduler?.waiting); },
    get canConfigure() { return !this.blocked && !this.busy && Boolean(this.preview); },
    get canDesign() { return this.available && !this.busy && this.configured && this.capabilities.voice_design === true; },
    get canSaveVoice() { return this.available && !this.busy && Boolean(this.designed?.previewId && this.speech?.profile_directory); },
    get canSpeak() { return this.available && !this.busy && this.configured && this.voiceOptions.some(item => item.id === this.voiceChoice && item.compatible); },
    get canCancel() { return this.abortRequestedAt === null && Boolean(this.abortPending || this.speechBusy && this.speech?.job?.state === "running"); },
    get profileLocation() { return this.preview?.profile_directory || "Profile saving is disabled for this server"; },
    get activeProfile() { return this.configured ? `${this.speech.profile || "Speech"} · ${this.speech.configuration.model} · ${this.speech.configuration.device}` : "No speech profile configured"; },
    get sourceSummary() { return this.preview?.requested?.settings?.source || "Enter an explicit Base or CustomVoice source in Configuration."; },
    get designerSummary() { return this.preview?.requested?.settings?.designer_source || "Add a VoiceDesign source to create voices."; },
    get voiceOptions() {
      const choices = new Map((this.capabilities.voices || []).map(id => [id, { id, name: id, compatible: true, stock: true }]));
      for (const voice of this.voices) choices.set(voice.id, voice);
      return [...choices.values()];
    },
    voiceLabel(voice) { return `${voice.name || voice.id}${voice.name && voice.name !== voice.id ? " · " + voice.id : ""}${voice.compatible ? "" : " · unavailable"}`; },
    get chosenVoice() { return this.voiceOptions.find(voice => voice.id === this.voiceChoice); },
    get chosenVoiceInfo() {
      const voice = this.chosenVoice;
      return voice ? voice.error || voice.reason || (voice.stock ? "Stock CustomVoice speaker" : "Saved speaker embedding · x_vector_only") : "Choose a stock speaker or a compatible saved voice.";
    },
    get hint() {
      if (!this.speech?.enabled) return "Speech requires an executable built with audio-io.";
      if (!this.connected) return "Reconnect to the server to generate speech.";
      if (!this.configured) return "Configure a speech profile in Management.";
      return this.capabilities.voice_design ? "Describe a voice, listen to a preview, then save the one you want to reuse." : "Use a stock speaker, or configure explicit Base and VoiceDesign sources to create saved voices.";
    },
    get progress() {
      if (this.pending === "configure") return "Resolving speech model metadata and required files…";
      if (this.abortRequestedAt !== null) return "Cancelling… waiting for cleanup";
      const job = this.speech?.job;
      if (this.pending && ["design", "save", "speak"].includes(this.pending) && !this.speechBusy) return "Waiting for its turn";
      if (!job) return "Ready for speech";
      if (job.state === "failed") return job.error?.error?.message || job.error?.message || "Speech request failed";
      if (job.state === "cancelled") return "Speech request cancelled";
      if (job.state === "cancelling") return "Cancelling… waiting for cleanup";
      if (!this.speechBusy) return this.message || "Ready for speech";
      return ({ suspending_text: "Suspending text model", opening: "Opening speech model", generation: "Generating speech",
        generating: "Generating speech", decoding: "Decoding audio", preparing: "Preparing saved voice", speaker: "Preparing saved voice",
        saving: "Saving voice" })[job.phase] || "Working on speech";
    },
    get designSummary() { return this.designed ? `24 kHz WAV · seed ${this.designed.seed || "recorded by server"}${this.designed.finish === "length" ? " · duration limit reached" : ""}` : ""; },
    get speechSummary() { return this.spoken ? `24 kHz WAV · ${this.spoken.voice}${this.spoken.finish === "length" ? " · duration limit reached" : ""}` : ""; },
    get apiExample() { return JSON.stringify({ model: this.speech?.configuration?.model || "", voice: this.voiceChoice, input: "Speak using this voice.", response_format: "wav" }, null, 2); },
    checkedText(value, label, maximum) {
      if (!value.trim() || new TextEncoder().encode(value).length > maximum) throw new Error(`${label} must contain 1–${maximum} UTF-8 bytes.`);
      return value;
    },
    seedValue() {
      if (this.seed === "") return undefined;
      if (!/^\d+$/.test(String(this.seed))) throw new Error("Seed must be a nonnegative whole number.");
      const value = Number(this.seed);
      if (!Number.isSafeInteger(value)) throw new Error("Seed is outside the browser's exact integer range.");
      return value;
    },
    async design() {
      if (!this.canDesign) return;
      this.pending = "design"; this.error = ""; this.message = "";
      const controller = new AbortController(), key = this.configurationKey;
      this.abortPending = () => { this.abortRequestedAt ??= now(); controller.abort(); };
      try {
        const payload = { input: this.checkedText(this.designInput, "Preview text", this.speech.configuration.max_text_bytes),
          instructions: this.checkedText(this.instructions, "Voice description", 4096),
          language: this.language, seed: this.seedValue() };
        this.release("designed"); this.abortRequestedAt = null;
        const result = await requestAudio("/api/speech/design", { ...this.post(payload), signal: controller.signal });
        if (!result.previewId) throw new Error("The server did not retain a saveable voice preview.");
        if (key !== this.configurationKey) throw new Error("The speech profile changed; generate another preview before saving.");
        this.designed = { ...result, blob: undefined, url: URL.createObjectURL(result.blob), description: payload.instructions,
          input: payload.input, language: payload.language };
        this.message = "Preview ready. Listen, then name and save this voice.";
      } catch (error) {
        this.error = error.name === "AbortError" ? "Cancellation requested." : error.message;
        if (error.name !== "AbortError") managementError(this.error);
      } finally { this.pending = ""; this.abortPending = null; }
    },
    async saveVoice() {
      if (!this.canSaveVoice) return;
      this.pending = "save"; this.error = ""; this.message = "";
      const controller = new AbortController(), key = this.configurationKey;
      this.abortPending = () => { this.abortRequestedAt ??= now(); controller.abort(); };
      try {
        const id = this.voiceId.trim();
        if (id.length > 64 || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(id)) throw new Error("Voice ID needs 1–64 lowercase letters/digits separated by hyphens.");
        const payload = { preview_id: this.designed.previewId, id, name: this.checkedText(this.voiceName, "Voice name", 128) };
        this.abortRequestedAt = null;
        const saved = await request("/api/speech/voices", { ...this.post(payload), signal: controller.signal });
        if (key !== this.configurationKey) throw new Error("The speech profile changed. Refresh its saved voices.");
        this.designed = { ...this.designed, previewId: null };
        await this.refreshVoices(); this.voiceChoice = saved.id;
        this.message = `Saved ${saved.name}. Enter new text to use this voice.`;
      } catch (error) {
        this.error = error.name === "AbortError" ? "Cancellation requested. Refresh saved voices after cleanup." : error.message;
        if (error.name !== "AbortError") managementError(this.error);
      } finally { this.pending = ""; this.abortPending = null; }
    },
    async speak() {
      if (!this.canSpeak) return;
      this.pending = "speak"; this.error = ""; this.message = "";
      const controller = new AbortController(), key = this.configurationKey;
      this.abortPending = () => { this.abortRequestedAt ??= now(); controller.abort(); };
      try {
        const voice = this.voiceChoice;
        const payload = { model: this.speech.configuration.model, voice,
          input: this.checkedText(this.input, "Speech text", this.speech.configuration.max_text_bytes), response_format: "wav" };
        const controls = { language: this.language, seed: this.seedValue() };
        this.release("spoken"); this.abortRequestedAt = null;
        const result = await requestAudio("/v1/audio/speech", { ...this.post(payload),
          headers: { "X-Clumsy-Options": JSON.stringify(controls) }, signal: controller.signal });
        if (key !== this.configurationKey) throw new Error("The speech profile changed while the response arrived.");
        this.spoken = { ...result, blob: undefined, url: URL.createObjectURL(result.blob), voice };
      } catch (error) {
        this.error = error.name === "AbortError" ? "Cancellation requested." : error.message;
        if (error.name !== "AbortError") managementError(this.error);
      } finally { this.pending = ""; this.abortPending = null; }
    },
    async cancel() {
      if (!this.canCancel) return;
      if (this.abortPending) { this.abortPending(); return; }
      const id = this.speech.job.id;
      this.abortRequestedAt = now();
      this.speech.job = { ...this.speech.job, state: "cancelling" };
      try { await request(`/api/speech/${encodeURIComponent(id)}/cancel`, this.post({})); }
      catch (error) { this.error = error.message; managementError(this.error); this.abortRequestedAt = null; }
    }
  };
}

if (typeof module !== "undefined") module.exports = { modelManager, imageGenerator, speechGenerator, speechAudio };
else document.addEventListener("alpine:init", () => {
  Alpine.data("modelManager", () => modelManager());
  Alpine.data("imageGenerator", () => imageGenerator());
  Alpine.data("speechGenerator", () => speechGenerator());
});
