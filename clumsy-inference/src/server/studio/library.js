'use strict';

const sourceName = (s) => s.split(/[\\/]/).filter(Boolean).at(-1) || s;
const aliasIssue = (alias, list) =>
  !/^[A-Za-z0-9][\w.-]{0,79}$/.test(alias)
    ? 'Start with a letter or number. Use letters, numbers, dots, dashes or underscores.'
    : list.some((m) => m.id === alias)
      ? 'That name is already in your library.'
      : '';
const modelRef = (m) => (m.id ? '@' + m.id : m.source);
const resource = (entry) => ({
  ...entry,
  alias: entry.id,
  name: entry.id,
  family: sourceName(entry.source),
  origin: entry.scope === 'local' ? 'local' : 'hub',
  revision: entry.requested_revision,
  resolvedRevision: entry.revision,
  kind: entry.drafter?.donor_only ? 'drafter' : { directory: 'collection', file: 'asset' }[entry.kind] || entry.kind,
  saved: ['local', 'downloaded'].includes(entry.availability),
  incomplete: entry.availability === 'incomplete',
});

// Normalization interprets Hub URLs; the server chooses groups and pins the revision.
async function hubManifest(source, revision, signal) {
  const normalized = await api('/api/sources/normalize', post({ source, revision: revision || undefined }, signal));
  const manifest = await api('/api/library/inspect', post(normalized, signal));
  // The inventory reports the bare repository ID. Preserve the normalized
  // URL so an identically named server directory cannot shadow the choice.
  return { ...manifest, source: normalized.source };
}
const LibraryUI = () => {
  const empty = () => ({
    files: [],
    groups: [],
    selected: [],
    query: '',
    folder: '',
    alias: '',
    type: 'auto',
    entry: '',
    fetch: true,
  });
  let probe,
    inventory = 0,
    planVersion = 0,
    plannedAlias;
  return {
    libraryTitles: {
      sourceLibrary: 'Advanced source',
      retainedReview: 'Review retained files',
      bindAsset: 'Attach a library asset',
    },
    libDraft: empty(),
    libInput: '',
    libRevision: '',
    libScanning: false,
    libIssue: '',
    libTask: '',
    libQuery: '',
    libFormatFilter: '',
    libView: 'families',
    retained: [],
    libRetained: null,
    libCleanup: false,
    libRestore: '',
    libBindType: 'adapter',
    libBindParent: '',
    libBindName: '',
    libFileFilter: '',
    libRemoveIssue: '',
    removal: null,
    async refreshLibrary() {
      const ticket = ++inventory,
        result = await api('/api/library');
      if (ticket !== inventory) return;
      this.library = result.items.map(resource);
      this.retained = result.retained.map((r) => ({ id: r.key, record: { ...r, name: r.alias } }));
    },
    get libInventory() {
      return ['models', 'drafters', 'tuned'].includes(this.group);
    },
    libBytes(n) {
      if (!Number.isFinite(n)) return '—';
      const scale = n < 1e3 ? 0 : Math.min(4, Math.floor(Math.log10(n) / 3));
      return Number((n / 1000 ** scale).toFixed(scale ? 2 : 0)) + ' ' + ['B', 'KB', 'MB', 'GB', 'TB'][scale];
    },
    size(m) {
      return this.libBytes(m?.bytes);
    },
    filesOf(m) {
      const assets = m.download?.progress?.assets || [];
      return (m.files?.length ? m.files : m.local_path ? [m.local_path] : []).map((path) => {
        const asset = assets.find((a) => a.name === path);
        return {
          path,
          bytes: asset?.total_bytes,
          cached: m.saved ? true : asset?.state === 'ready' ? true : null,
          local: m.storage === 'local',
        };
      });
    },
    libKind(m) {
      return this.tr(
        {
          model: 'Model checkpoint',
          collection: 'Asset collection',
          asset: 'Individual asset',
          adapter: 'LoRA adapter',
          drafter: 'Drafter',
        }[m.kind] || 'Model',
      );
    },
    libDetails(m) {
      const d = m.drafter;
      return [this.libKind(m), d && `${d.kind} → ${d.targets.join(', ')} · 1–${d.ceiling}`, m.source, m.storage].filter(Boolean).join(' · ');
    },
    libState(m) {
      return this.tr(
        this.acquiring(m)
          ? 'Downloading'
          : m.availability === 'converting'
            ? 'Exporting'
            : m.availability === 'registered'
              ? 'Registered · files required'
              : this.status(m),
      );
    },
    libQuickLabel(m) {
      return this.tr(
        this.acquiring(m)
          ? 'View progress'
          : !m.saved
            ? 'Download missing files'
            : this.isExtra(m)
              ? 'Attach'
              : m.kind === 'model'
                ? this.modelAction(m)
                : 'Inspect files',
      );
    },
    libQuick(m) {
      if (this.acquiring(m)) return this.showDownloads();
      if (!m.saved) return this.libDownload(m);
      if (m.kind === 'model' || this.isExtra(m)) return this.useModel(m);
      this.inspect(m);
    },
    libDownload(m) {
      return this.action(async () => {
        const result = await api('/api/library', post({ alias: m.id, source: m.source, download: true }));
        await this.refreshLibrary();
        if (result.job) this.showDownloads();
        else this.toast('Downloaded');
      });
    },
    sourcePicker(value = '') {
      this.libExample(value);
      this.open('sourceLibrary', this.modal);
    },
    libReset() {
      probe?.abort();
      this.libDraft = empty();
      this.libIssue = '';
      this.libScanning = false;
    },
    libExample(value) {
      this.libInput = value;
      this.libRevision = '';
      this.libReset();
    },
    get libSuggestions() {
      return this.discovery.families.filter((f) => f.examples.length).map((f) => [f.label, f.examples[0]]);
    },
    get libRemote() {
      return !localSource(this.libInput.trim());
    },
    async libScan() {
      this.libReset();
      this.libScanning = true;
      const source = this.libInput.trim(),
        controller = (probe = new AbortController());
      try {
        const draft = empty();
        if (this.libRemote) {
          const result = await hubManifest(source, this.libRevision, controller.signal);
          if (controller.signal.aborted) return;
          Object.assign(draft, {
            source: result.source,
            resolved: result.revision,
            subfolder: result.subfolder,
            files: result.files,
            groups: result.groups,
            selected: result.selected_files,
            entry: result.entrypoint,
            partial: result.truncated,
          });
          this.libIssue = result.reason;
        } else draft.source = source;
        draft.alias = this.uniqueAlias(sourceName(draft.entry || draft.source));
        draft.ready = true;
        this.libDraft = draft;
      } catch (error) {
        if (!controller.signal.aborted) this.libIssue = error.message;
      } finally {
        if (!controller.signal.aborted) this.libScanning = false;
      }
    },
    get libFolders() {
      const d = this.libDraft;
      if (d.query) return [];
      return [
        ...new Set(
          d.files
            .filter((f) => f.path.startsWith(d.folder))
            .map((f) => f.path.slice(d.folder.length).split('/'))
            .filter((parts) => parts.length > 1)
            .map((parts) => parts[0]),
        ),
      ];
    },
    get libListed() {
      const d = this.libDraft,
        q = d.query.toLowerCase();
      return d.files.filter((a) =>
        q
          ? [a.path, a.group, a.kind].join(' ').toLowerCase().includes(q)
          : a.path.startsWith(d.folder) && !a.path.slice(d.folder.length).includes('/'),
      );
    },
    libPath(dir, up = false) {
      const d = this.libDraft;
      d.folder = up ? d.folder.replace(/[^/]+\/$/, '') : d.folder + dir + '/';
    },
    get libBatches() {
      return this.libDraft.groups.map((g) => g.label);
    },
    libBatch(label) {
      const d = this.libDraft,
        g = d.groups.find((g) => g.label === label);
      d.selected = g ? [...g.files] : d.files.map((a) => a.path);
      d.entry = g?.entrypoint;
      // Groups select files. The server infers the kind unless the user chose one.
      this.fixEntry();
    },
    libSelected(a) {
      return this.libDraft.selected.includes(a.path);
    },
    libToggle(a) {
      const d = this.libDraft;
      d.selected = this.libSelected(a) ? d.selected.filter((p) => p !== a.path) : [...d.selected, a.path];
      this.fixEntry();
    },
    get libChosen() {
      const chosen = new Set(this.libDraft.selected);
      return this.libDraft.files.filter((a) => chosen.has(a.path));
    },
    get libBytesLine() {
      return this.libChosen.length + ' · ' + this.libBytes(totalBytes(this.libChosen));
    },
    get libMissing() {
      return this.libChosen.some((a) => !a.cached);
    },
    get libEntries() {
      const d = this.libDraft;
      if (d.type === 'collection') return [d.subfolder || ''];
      const chosen = new Set(d.selected);
      const groups = d.groups.filter(
        (g) => (d.type !== 'asset' || g.entrypoint_kind === 'file') && g.files.every((p) => chosen.has(p)),
      );
      return [...new Set([...groups.map((g) => g.entrypoint), ...d.selected])];
    },
    fixEntry() {
      const d = this.libDraft;
      if (!this.libEntries.includes(d.entry)) d.entry = this.libEntries.length === 1 ? this.libEntries[0] : null;
    },
    libSetType(e) {
      this.libDraft.type = e.target.value;
      this.fixEntry();
    },
    get libValidation() {
      const d = this.libDraft;
      if (this.pending || !this.connected || !d.ready) return this.tr('Unavailable');
      if (this.libRemote && (!d.selected.length || !this.libEntries.includes(d.entry)))
        return this.tr('Select files and an entry point.');
      return this.tr(aliasIssue(d.alias, this.library));
    },
    libSave() {
      if (this.libValidation) return;
      return this.action(async () => {
        const d = this.libDraft,
          body = { source: d.source, alias: d.alias, download: this.libMissing && d.fetch };
        if (d.type !== 'auto') body.kind = { collection: 'directory', asset: 'file' }[d.type] || d.type;
        if (this.libRemote)
          Object.assign(body, { revision: d.resolved, subfolder: d.subfolder, files: d.selected, entrypoint: d.entry });
        const result = await api('/api/library', post(body));
        await this.refreshLibrary();
        if (result.job) this.showDownloads();
        else this.openResult(body.alias);
      });
    },
    inspect(m) {
      this.candidate = m;
      this.libFileFilter = '';
      this.open('info', this.modal);
    },
    get libInspectedFiles() {
      return this.filesOf(this.candidate).filter((a) =>
        a.path.toLowerCase().includes(this.libFileFilter.toLowerCase()),
      );
    },
    get libReferences() {
      return this.library
        .filter((m) => m.id !== this.candidate.id && m.local_path && m.local_path === this.candidate.local_path)
        .map((m) => '@' + m.id);
    },
    get libBlockRemoval() {
      const m = this.candidate;
      if (!m.id) return this.tr('No library alias.');
      if (!this.connected || this.acquiring(m) || running(m.conversion) || this.isActive(m) || this.attached(m))
        return this.tr('Unload this model or finish the current operation first.');
      return '';
    },
    get removeText() {
      return this.tr('Remove alias') + ' · @' + this.candidate.id;
    },
    async libReviewRemoval() {
      const ticket = ++planVersion;
      plannedAlias = this.candidate.id;
      this.libCleanup = false;
      this.libRetained = null;
      this.removal = null;
      this.libRemoveIssue = '';
      this.open('remove', 'info');
      try {
        const plan = await api('/api/library/removal-plan', post({ alias: this.candidate.id }));
        if (ticket === planVersion && this.candidate.id === plannedAlias) {
          this.removal = plan;
          this.libRemoveIssue = plan.removal_reason;
        }
      } catch (error) {
        if (ticket === planVersion) this.libRemoveIssue = error.message;
      }
    },
    libRetainCaption(r) {
      return r.record.local_path;
    },
    libReviewRetained(r) {
      ++planVersion;
      this.libRetained = r;
      this.removal = null;
      this.libCleanup = false;
      this.libRemoveIssue = '';
      this.libRestore = r.record.alias;
      this.open('retainedReview');
    },
    get libRestoreIssue() {
      return this.tr(aliasIssue(this.libRestore, this.library));
    },
    libRecoverAlias() {
      return this.action(async () => {
        await api('/api/library/restore', post({ key: this.libRetained.id, alias: this.libRestore }));
        await this.refreshLibrary();
        this.openResult(this.libRestore);
      });
    },
    get libCleaning() {
      return this.pending;
    },
    get libPlan() {
      return (this.removal?.files || []).map((a) => ({ ...a, deleting: this.libCleanup && a.action === 'remove' }));
    },
    get libEligible() {
      return this.removal?.can_delete_files ? this.libPlan.filter((a) => a.action === 'remove') : [];
    },
    get libReclaim() {
      return this.libBytes(this.removal?.reclaimable_bytes);
    },
    get libRemoveLabel() {
      return this.tr(this.libCleanup ? 'Delete unused files' : 'Remove alias');
    },
    get libCleanBlocked() {
      return (
        this.pending ||
        !this.removal ||
        plannedAlias !== this.candidate.id ||
        !!this.libBlockRemoval ||
        !!this.libRetained ||
        (this.libCleanup && !this.libEligible.length)
      );
    },
    remove() {
      if (this.libCleanBlocked) return;
      return this.action(async () => {
        const alias = this.candidate.id,
          remove_files = this.libCleanup;
        const current = await api('/api/library/removal-plan', post({ alias }));
        if (
          this.modal !== 'remove' ||
          alias !== plannedAlias ||
          alias !== this.candidate.id ||
          JSON.stringify(current) !== JSON.stringify(this.removal)
        ) {
          this.libCleanup = false;
          this.removal = null;
          throw new Error(this.tr('The removal plan changed. Review it again.'));
        }
        const result = await api('/api/library/remove', post({ alias, remove_files }));
        this.close();
        this.filter = '';
        await this.refreshLibrary();
        this.toast(result.retained_path || this.tr('Removed'));
      });
    },
    libTaskName(task) {
      return task
        .split(',')
        .map((t) =>
          this.tr(
            {
              text: 'Text generation',
              image: 'Image generation',
              speech: 'Speech synthesis',
              transcription: 'Speech transcription',
              embedding: 'Embeddings',
              component: 'Model components',
            }[t] || t,
          ),
        )
        .join(', ');
    },
    get libTasks() {
      return [...new Set(this.discovery.families.flatMap((f) => f.tasks))].map((value) => ({
        value,
        label: this.libTaskName(value),
      }));
    },
    get libFamilyMatches() {
      return this.discovery.families
        .filter(
          (f) =>
            (!this.libTask || f.tasks.includes(this.libTask)) &&
            [f.label, f.id, f.architectures, f.tasks, this.libTaskName(f.tasks.join(','))]
              .join(' ')
              .toLowerCase()
              .includes(this.libQuery.toLowerCase()),
        )
        .map((f) => ({
          ...f,
          task: f.tasks.join(','),
          reason: f.unavailable_reason,
          architecture: f.architectures.join(', ') || f.model_type,
          requirements: f.requirements.join(' '),
          formats: f.model_type,
          feature: f.unavailable_reason || this.libCapability(f.available),
          notes: f.capabilities
            ? Object.entries(f.capabilities)
                .map(([k, v]) => `${k}: ${v}`)
                .join(' · ')
            : f.roles.map((r) => r.label).join(' · '),
        }));
    },
    get libFormatMatches() {
      return (this.discovery.quantization_formats || []).filter(
        (f) =>
          (!this.libFormatFilter || f[this.libFormatFilter]) &&
          [f.name, f.label, f.grid_policy, f.required_feature]
            .join(' ')
            .toLowerCase()
            .includes(this.libQuery.toLowerCase()),
      );
    },
    libCatalog(view) {
      this.libQuery = '';
      this.libView = view;
    },
    libCapability(ok) {
      return this.tr(ok ? 'Available' : 'Unavailable');
    },
    libFeature(f) {
      return f.required_feature || this.tr('Core build');
    },
    libGrid(f) {
      return f.grid_policy || this.tr(f.header_bytes ? 'One scale per tensor' : 'Fixed block');
    },
    libType(f) {
      return f.gguf_type != null ? 'GGML · GGUF #' + f.gguf_type : '—';
    },
    libGeometry(f) {
      return (
        f.block_values +
        ' ' +
        this.tr('values') +
        ' / ' +
        f.block_bytes +
        ' B · ' +
        this.tr('Header') +
        ' ' +
        f.header_bytes +
        ' B'
      );
    },
    libNotes(f) {
      return this.tr(
        !f.decoder_available
          ? 'Enable the required feature to decode these weights.'
          : !f.codec_encode
            ? 'Decode only. This build has no matching encoder.'
            : !f.gguf_import
              ? 'Native encoding only. GGUF import is unavailable.'
              : 'Check row alignment and model support before converting.',
      );
    },
  };
};
