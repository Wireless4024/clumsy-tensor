'use strict';

const post = (body = {}, signal) => ({ method: 'POST', body: JSON.stringify(body), signal });
// Completion and manifest inspection share hub_search::REQUEST_SPACING.
// A click immediately after an autocomplete must not rate-limit itself.
let nextSearch = 0;
async function checked(path, options = {}) {
  if (
    path === '/api/library/inspect' ||
    (path.startsWith('/api/sources/complete?') && /[?&]scope=(hub|all)(&|$)/.test(path))
  ) {
    while (nextSearch > performance.now())
      await new Promise((resolve) => setTimeout(resolve, nextSearch - performance.now()));
    options.signal?.throwIfAborted();
    nextSearch = performance.now() + 320;
  }
  const headers = options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' };
  const response = await fetch(path, { cache: 'no-store', headers, ...options });
  if (!response.ok) {
    const value = await response.json().catch(() => null);
    const error = new Error(value?.error?.message || `HTTP ${response.status}`);
    error.status = response.status;
    error.retry_after_seconds = value?.error?.retry_after_seconds || Number(response.headers.get('Retry-After'));
    throw error;
  }
  return response;
}
async function api(path, options) {
  return (await checked(path, options)).json();
}
const jsonText = (value) => (value == null ? '—' : JSON.stringify(value, null, 2));
const running = (job) => ['running', 'cancelling'].includes(job?.state);
const percentOf = (done, total) => (done == null || !total ? null : Math.min(100, Math.floor((100 * done) / total)));
const totalBytes = (files) =>
  files.length && files.every((f) => f.bytes != null) ? files.reduce((n, f) => n + f.bytes, 0) : null;

// A downloaded alias already selects the pinned revision and entry point.
// Compare the remaining resolved settings, including placement and sampling.
const loadPolicy = ({ generation, overrides }) => {
  const { revision, subfolder, ...settings } = overrides;
  return JSON.stringify([generation, settings]);
};

const loadingJob = (status, model) => ({
  step: 'loading', model, instance: status.instance_id, served: status.model, cancelId: status.load.cancel_id,
});

// One status owner. A write invalidates in-flight observations, never a user's draft.
const Operations = () => {
  let poll,
    version = 0,
    inventoryKey,
    catalogVersion = 0,
    pickers = [];
  return {
    server: {},
    connectedState: 'retry',
    serverError: '',
    endpoint: location.origin,
    schemas: null,
    discovery: { devices: [], families: [] },
    catalog: {},
    encoding: {},
    pending: false,
    // Downloads have their own controls in Downloads. Keep the load visible
    // here even if a separate transfer starts or fails while it is running.
    loadJob: null,
    transferJob: null,
    get job() {
      return this.loadJob || this.transferJob;
    },
    attemptFilter: 'All',
    attemptSearch: '',
    transferStatus: ['All', 'Running', 'Completed', 'Failed', 'Cancelled'],
    get connected() {
      return this.connectedState === 'connected';
    },
    get serverLabel() {
      return this.tr(this.connected ? 'Connected' : this.connectedState === 'lost' ? 'Disconnected' : 'Reconnecting…');
    },
    get residence() {
      return this.server.state;
    },
    get runtimeLocked() {
      return !this.server.ready;
    },
    get busy() {
      return (
        !this.connected ||
        this.pending ||
        this.working ||
        this.historyBusy ||
        this.mediaBusy ||
        this.server.instance_requests > 0 ||
        this.server.scheduler?.active ||
        !!this.server.scheduler?.waiting
      );
    },
    get working() {
      return ['loading', 'cancelling', 'reloading', 'unloading', 'releasing', 'stopping'].includes(this.residence);
    },
    get canCancelJob() {
      return this.connected && !this.pending && (this.isDownload || !!this.job?.cancelId);
    },
    get interrupted() {
      return this.job?.step === 'failed' || this.job?.step === 'cancelled';
    },
    get onDisk() {
      return this.job?.step === 'disk';
    },
    get isDownload() {
      return this.job?.step === 'download';
    },
    get jobTitle() {
      return (
        {
          download: 'Downloading model',
          loading: this.residence === 'cancelling' ? 'Cancelling… waiting for cleanup' : 'Loading model',
          cancelled: 'Load cancelled',
          disk: 'Downloaded to disk',
          failed: this.job?.download ? 'Download interrupted' : 'Load failed',
        }[this.job?.step] || ''
      );
    },
    get jobDetail() {
      if (this.isDownload) return this.percent + ' · ' + this.tr('You can switch tabs while you wait.');
      if (this.job?.step === 'cancelled') return this.tr('No model loaded. Downloaded files are still on disk.');
      if (this.residence === 'cancelling') return this.tr('Wait for cleanup before loading another model.');
      if (this.working) return [this.server.load?.stage, this.percent, this.tr('You can switch tabs while you wait.')].join(' · ');
      return this.job?.error || this.tr('Files are on disk. Load the model into memory to start chatting.');
    },
    get recoveryLabel() {
      return this.interrupted && this.job.download ? 'Retry download' : 'Review model';
    },
    get dismissLabel() {
      return this.onDisk ? 'Later' : 'Dismiss';
    },
    get progress() {
      const load = this.server.load;
      return this.isDownload
        ? (this.attempts.find((t) => t.id === this.job.download)?.percent ?? null)
        : percentOf(load?.completed_groups, load?.total_groups);
    },
    styleMap(css) {
      if (typeof css !== 'string') return css || {};
      const [key, value] = css.split(':');
      return { [key]: value };
    },
    report(error) {
      if (this.modal) this.error = this.tr(error.message);
      else this.toast(error.message);
    },
    async action(operation) {
      if (this.pending) return;
      this.pending = true;
      this.error = '';
      ++version;
      try {
        await operation();
      } catch (error) {
        this.report(error);
      } finally {
        this.pending = false;
        await this.reconnect();
      }
    },
    connect() {
      for (const [id, scope] of [
        ['local-source', 'local'],
        ['export-checkpoint', 'local'],
        ['hub-source', 'hub'],
        ['advanced-source', 'all'],
      ]) {
        const complete = (query, signal, prefix) =>
          api(sourceCompletionUrl(query, scope, id === 'advanced-source' ? this.libRevision : '', prefix), { signal });
        pickers.push(
          new SourcePicker(document.getElementById(id), complete, {
            minLength: scope === 'local' ? 1 : 2,
            cooldownKey: (q) => sourceSearchKey(q, scope),
            tr: (s) => this.tr(s),
          }),
        );
      }
      this.reconnect();
    },
    disconnect() {
      ++version;
      clearTimeout(poll);
      for (const p of pickers) p.destroy();
    },
    async reconnect() {
      clearTimeout(poll);
      const ticket = ++version,
        selected = this.active.id;
      let next;
      try {
        next = await api('/api/status');
        if (ticket !== version) return;
        const fresh = !this.connected;
        if (fresh) {
          const [schemas, discovery, encoding] = await Promise.all(
            ['configuration/schema', 'discovery', 'library/encoding'].map((k) => api('/api/' + k)),
          );
          if (ticket !== version) return;
          Object.assign(this, { schemas, discovery, encoding });
        }
        this.connectedState = 'connected';
        this.serverError = '';
        const previous = this.server;
        this.server = next;
        // Load controls follow status even when inventory is slow or refused.
        this.observeText(next);
        this.observeMedia(next, previous);
        if (this.exInspectId && running(this.exDetail) && this.exTab === 'plan') this.fetchPlan();
        const key = JSON.stringify([
          next.instance_id,
          next.state,
          ...[...next.downloads.jobs, ...next.exports.jobs].map((j) => [j.id, j.state]),
        ]);
        if (key !== inventoryKey) {
          await Promise.all([this.refreshLibrary(), this.refreshCatalog()]);
          await this.refreshMedia();
          if (ticket !== version) return;
          inventoryKey = key;
        }
        // A slow catalog or inventory response must not evict a newer selection.
        if (selected === this.active.id) await this.observeSession(next);
        if (ticket === version) await this.observeTransfer();
      } catch (error) {
        if (ticket !== version) return;
        if (!next || !this.connected) {
          this.connectedState = 'lost';
          inventoryKey = undefined;
        }
        this.serverError = error.message;
      } finally {
        if (ticket === version) {
          // Inventory and sensors can share a single transport permit. Sample
          // last, even on inventory failure, so readings don't silently freeze.
          this.sampleDevice();
          poll = setTimeout(() => this.reconnect(), 1000);
        }
      }
    },
    async refreshCatalog() {
      const ticket = ++catalogVersion,
        catalog = await api('/api/models/catalog');
      if (ticket === catalogVersion) this.catalog = catalog;
    },
    observeText(s) {
      // Instance numbers can repeat after restart. Only the opaque cancel
      // token can associate a cancellable load with a submitted selection.
      const job = this.loadJob;
      const sameLoad = job && job.instance === s.instance_id && job.served === s.model &&
        (!s.load.cancel_id || job.cancelId === s.load.cancel_id);
      const selection = sameLoad ? job.model : !s.load.cancel_id && this.loaded;
      const source = s.configuration?.requested?.settings?.source;
      const record = this.library.find(
        (m) => m.local_path === source?.id && ('@' + m.id === s.model || m.id === selection?.id),
      );
      const model = record || {
        source: source?.id,
        name: s.model,
        kind: 'model',
        saved: true,
        direct: true,
        origin: source?.kind,
        revision: source?.revision,
        subfolder: source?.subfolder,
      };
      this.loaded = source && (s.ready || ['released', 'releasing', 'reloading'].includes(s.state)) ? model : null;
      if (this.working) this.loadJob = loadingJob(s, sameLoad ? job.model : model);
      else if (job?.step === 'loading' || job?.step === 'cancelled') {
        if (!sameLoad) this.loadJob = null;
        else if (s.state === 'cancelled') this.loadJob = { ...job, step: 'cancelled', cancelId: null };
        else this.loadJob = s.load.error ? { model: job.model, step: 'failed', error: s.load.error } : null;
        if (!this.job && this.modal === 'progress') this.close();
      }
    },
    // A new user selection supersedes notices, never another active operation.
    startTransfer(job) {
      if (this.loadJob?.step !== 'loading') this.loadJob = null;
      this.transferJob = job;
    },
    async loadText(body, model, expectedPolicy) {
      if (expectedPolicy) {
        const { form_values } = await api('/api/models/resolve', post(body));
        if (form_values.overrides.subfolder || loadPolicy(form_values) !== expectedPolicy) {
          return this.review({ ...model, profileChanged: true });
        }
      }
      const s = await api('/api/models/load', post(body));
      if (this.transferJob?.step !== 'download') this.transferJob = null;
      this.loadJob = loadingJob(s, model);
      this.server = s;
      this.observeText(s);
      this.navigate('Chat');
    },
    unload() {
      return this.action(async () => {
        this.server = await api('/api/models/unload', post());
        this.loaded = null;
        this.loadJob = null;
        this.close();
      });
    },
    get attempts() {
      return (this.server.downloads?.jobs || []).map((job) => {
        const files = (job.progress?.assets || []).map((f) => ({
          path: f.name,
          bytes: f.total_bytes,
          received: f.completed_bytes,
          state: f.state,
          percent: percentOf(f.completed_bytes, f.total_bytes),
        }));
        const bytes = totalBytes(files),
          received = files.length ? files.reduce((n, f) => n + f.received, 0) : null;
        const source = job.source,
          model = this.library.find((m) => m.download?.id === job.id);
        return {
          ...job,
          files,
          bytes,
          received,
          percent: percentOf(received, bytes),
          modelId: model?.id,
          status: job.state === 'succeeded' ? 'completed' : running(job) ? 'running' : job.state,
          type: source.preset ? 'package' : 'model',
          name: source.preset?.name || job.model || source.model,
          source: source.model || source.preset?.id,
          revision: source.revision || '',
        };
      });
    },
    get transferCount() {
      return this.attempts.filter(running).length;
    },
    get downloadBadge() {
      return this.transferCount;
    },
    get visibleAttempts() {
      const q = this.attemptSearch.toLowerCase();
      return this.attempts.filter(
        (t) =>
          (this.attemptFilter === 'All' || this.attemptFilter.toLowerCase() === t.status) &&
          [t.name, t.source, t.id, ...t.files.map((f) => f.path)].join(' ').toLowerCase().includes(q),
      );
    },
    acquiring(m) {
      return m?.id && this.attempts.find((t) => running(t) && t.modelId === m.id);
    },
    showExports() {
      this.navigate('Model library');
      this.showGroup('exports');
      this.exTab = 'jobs';
    },
    showDownloads() {
      this.attemptFilter = 'All';
      this.attemptSearch = '';
      this.navigate('Downloads');
    },
    openResult(id) {
      this.navigate('Model library');
      this.showGroup('models');
      this.filter = id;
    },
    attemptTime(t) {
      return t.progress?.stage || '—';
    },
    attemptStage(t) {
      return this.tr(
        {
          succeeded: 'Completed',
          cancelled: 'Cancelled',
          failed: 'Failed',
          cancelling: 'Cancelling',
          running: 'Downloading',
        }[t.state],
      );
    },
    attemptMeter(t) {
      return [
        t.state,
        this.libBytes(t.received) + ' / ' + this.libBytes(t.bytes),
        t.percent == null ? '' : t.percent + '%',
      ]
        .filter(Boolean)
        .join(' · ');
    },
    attemptRecord(t) {
      return this.library.find((m) => m.id === t.modelId);
    },
    canLoadAttempt(t) {
      const m = this.attemptRecord(t);
      return m?.kind === 'model' && m.saved;
    },
    attemptLoad(t) {
      this.review(this.attemptRecord(t));
    },
    retryBlocked() {
      return !this.connected || !!this.transferCount || this.pending;
    },
    cancelAttempt(t) {
      return this.action(() => api(`/api/downloads/${encodeURIComponent(t.id)}/cancel`, post()));
    },
    retryAttempt(t) {
      return this.action(async () => {
        const job = await api(`/api/downloads/${encodeURIComponent(t.id)}/retry`, post());
        if (this.transferJob?.download === t.id) this.startTransfer({ ...this.transferJob, step: 'download', download: job.id });
      });
    },
    cancelJob() {
      if (this.isDownload) return this.cancelAttempt({ id: this.job.download });
      const id = this.job?.cancelId;
      if (id) return this.action(() => api(`/api/models/load/${encodeURIComponent(id)}/cancel`, post()));
    },
    dismissJob() {
      if (this.loadJob) this.loadJob = null;
      else this.transferJob = null;
      if (this.modal === 'progress') this.close();
    },
    recover() {
      if (this.job.download && this.interrupted) return this.retryAttempt({ id: this.job.download });
      const model = this.job.model;
      this.dismissJob();
      this.review(model);
    },
    async observeTransfer() {
      if (this.transferJob?.step !== 'download' || this.pending) return;
      const { download, body, model, expectedPolicy } = this.transferJob;
      const t = this.attempts.find((t) => t.id === download);
      if (running(t)) return;
      const record = model.direct
        ? { ...model, saved: true }
        : this.library.find((m) => m.id === model.id && m.download?.id === download);
      if (!t || t.state !== 'succeeded') {
        this.transferJob = { ...this.transferJob, step: 'failed', error: t?.error || this.tr(t ? 'Cancelled' : 'Unavailable') };
        return;
      }
      // Consume the continuation before awaiting. Never re-submit a load after a lost acknowledgement.
      this.transferJob = { model: record || model, step: 'disk' };
      if (body && !this.loadJob && !this.busy && record?.saved) {
        this.transferJob = null;
        await this.action(async () => {
          try {
            await this.loadText(body, record, expectedPolicy);
          } catch (error) {
            this.loadJob = { model: record, step: 'failed', error: error.message };
          }
        });
      }
    },
  };
};
