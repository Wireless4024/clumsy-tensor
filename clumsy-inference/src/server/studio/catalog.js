'use strict';

// Registration, acquisition and admission are separate operations. A failed
// load leaves the acquired alias available for review and another attempt.
const Catalog = () => {
  const drafts = new Map();
  // Scope settings drafts to the registered source, even if an alias is reused.
  const sourceKey = (m) => JSON.stringify([m.id, m.source, m.resolvedRevision || m.revision, m.subfolder, m.entrypoint]);
  const differences = (before, after) =>
    Object.entries(after).filter(([key, value]) => JSON.stringify(before[key]) !== JSON.stringify(value));
  let revision = 0,
    form,
    inspected,
    observation = 0;
  return {
    group: 'models',
    resolving: false,
    inspection: null,
    preview: null,
    checkedModel: null,
    failedCheck: null,
    get checkFailure() {
      return this.failedCheck?.placement === this.placementKey ? this.failedCheck.message : '';
    },
    overrides: {},
    checkedPlacement: null,
    advQuery: '',
    advMessage: '',
    get placementKey() {
      return this.advPlaceMode + ':' + (this.advRaw ? this.advJson : this.placementEnabled ? this.plJSON : '');
    },
    get advChecked() {
      return this.checkedPlacement !== null && this.checkedPlacement === this.placementKey;
    },
    phases: ['Load', 'Prefill', 'Decode'].map((name) => ({ name, value: '' })),
    advViews: [
      { id: 'saved', label: 'Saved preferences' },
      { id: 'overrides', label: 'Overrides' },
      { id: 'requested', label: 'Requested configuration' },
      { id: 'effective', label: 'Effective after loading' },
      { id: 'changes', label: 'Differences' },
    ],
    get chatModels() {
      return this.library.filter(
        (m) => m.kind === 'model' || (m.kind === 'asset' && /\.gguf$/i.test(m.file || m.entrypoint || m.source)),
      );
    },
    get trainingSources() {
      return [
        ...this.chatModels.filter((m) => m.saved && !this.drafters.some((d) => d.id === m.id)),
        ...this.drafters.filter((m) => m.saved),
      ].map((m) => ({ ...m, layers: this.layerCount(m) }));
    },
    get collection() {
      return this.isDraftTab
        ? this.drafters
        : this.group === 'tuned'
          ? this.library.filter((m) => m.kind === 'adapter')
          : this.library;
    },
    get filtered() {
      return this.collection.filter((m) =>
        [m.name, m.source, '@' + m.id, m.kind, m.target]
          .join(' ')
          .toLowerCase()
          .includes(this.filter.trim().toLowerCase()),
      );
    },
    showGroup(id) {
      this.group = id;
      this.filter = '';
    },
    isActive(m) {
      const active = this.loaded;
      if (!active || !m?.source) return false;
      if (active.id) return m.id === active.id;
      return (
        (!m.id || modelRef(m) === this.server.model) &&
        m.origin === active.origin &&
        m.source === active.source &&
        m.revision === active.revision &&
        m.subfolder === active.subfolder
      );
    },
    get reviewingActive() {
      const active = this.server.configuration?.requested?.settings?.source;
      if (!active || !this.loaded || !this.preview || !this.overrides.model) return false;
      if (this.candidate.id && !this.isActive(this.candidate)) return false;
      // Resolve supplies the canonical base (including alias expansion). Edits
      // override inherited selectors immediately, even before Check settings.
      const source = this.preview.requested.settings.source,
        { revision, subfolder } = this.acquisitionFields();
      return (
        source.kind === active.kind &&
        source.id === active.id &&
        revision === active.revision &&
        subfolder === active.subfolder
      );
    },
    uniqueAlias(name) {
      const root =
        name
          .toLowerCase()
          .replace(/[^a-z0-9_.-]+/g, '-')
          .replace(/^[^a-z0-9]+/, '')
          .slice(0, 68) || 'model';
      let alias = root;
      for (let i = 2; this.library.some((m) => m.alias === alias); i++) alias = root + '-' + i;
      return alias;
    },
    get hubEnabled() {
      return !!this.schemas?.hub_enabled;
    },
    get results() {
      return this.discovery.families
        .filter((f) => f.available && f.tasks.includes('text'))
        .flatMap((f) => f.examples.map((name) => ({ name, note: f.label })))
        .filter((m) => m.name.toLowerCase().includes(this.query.toLowerCase()));
    },
    get savedModels() {
      return (this.catalog.profiles || []).flatMap((p) =>
        p.sources.map(({ source: s, location_available, availability }) => ({
          source: s.id,
          origin: s.kind,
          revision: s.revision,
          subfolder: s.subfolder,
          key: JSON.stringify(s),
          direct: true,
          saved: s.kind === 'local' ? location_available : availability === 'available',
          name: [s.id, s.revision, s.subfolder].filter(Boolean).join(' · '),
          kind: 'model',
        })),
      );
    },
    get needsAlias() {
      return !this.candidate.id && !this.directSource;
    },
    get directSource() {
      const m = this.candidate,
        b = this.overrides,
        o = b.overrides || {};
      if (m.direct) return true;
      if (m.origin !== 'hub' || m.id) return false;
      // A manifest pins one set of files in the library cache. A custom cache
      // or a different revision must instead use the model acquisition API.
      return !!(
        b.cache_dir ||
        b.chat_assets ||
        b.adapter ||
        b.offline ||
        o.revision !== m.revision ||
        (o.subfolder || '') !== m.subfolder
      );
    },
    directReview() {
      const source = this.query.trim();
      return this.review({ source, name: sourceName(source), origin: 'hub', direct: true }, 'hub');
    },
    get files() {
      return this.candidate.files || this.inspection?.progress?.assets?.map((a) => a.name) || [];
    },
    catalogSize(m) {
      return this.size(m);
    },
    recommend() {
      this.query = 'Qwen/Qwen3.5-0.8B';
      return this.hubReview();
    },
    pathReview() {
      const source = this.path.trim();
      if (!source) return;
      const existing = this.library.find((m) => modelRef(m) === source || m.local_path === source);
      return this.review(
        existing || { source, name: sourceName(source), saved: true, origin: 'local', direct: source.startsWith('@') },
        'local',
      );
    },
    pickRepo(m) {
      this.query = m.name;
      return this.hubReview();
    },
    async hubReview() {
      const q = this.query.trim(),
        modal = this.modal;
      if (!q || this.resolving || !this.hubEnabled) return;
      this.resolving = true;
      this.error = '';
      try {
        const manifest = await hubManifest(q);
        if (this.modal !== modal || q !== this.query.trim()) return;
        const variants = manifest.groups
          .filter((g) => g.entrypoint_kind === 'file')
          .map((g) => ({
            ...g,
            note: g.entrypoint,
            bytes: totalBytes(manifest.files.filter((f) => g.files.includes(f.path))),
          }));
        this.repository = { ...manifest, name: manifest.source, variants };
        if (manifest.requires_selection) {
          if (variants.length) this.open('variants', 'hub');
          else {
            this.sourcePicker(q);
            await this.libScan();
          }
        } else await this.pickVariant({ files: manifest.selected_files, entrypoint: manifest.entrypoint });
      } catch (error) {
        if (this.modal === modal) this.report(error);
      } finally {
        this.resolving = false;
      }
    },
    pickVariant(v) {
      const { source, revision, subfolder } = this.repository;
      const selected = this.repository.files.filter((f) => v.files.includes(f.path));
      return this.review(
        {
          source,
          revision,
          subfolder,
          files: v.files,
          entrypoint: v.entrypoint,
          origin: 'hub',
          name: sourceName(v.entrypoint || source),
          bytes: totalBytes(selected),
          saved: selected.length > 0 && selected.every((f) => f.cached),
        },
        this.modal,
      );
    },
    get reviewReason() {
      if (this.resolving) return this.tr('Loading…');
      if (!this.connected || this.pending || this.acquiring(this.candidate) || (this.autoLoad && this.busy))
        return this.tr('Finish the current operation first.');
      if (this.autoLoad && !this.preview) return this.tr('Check settings');
      if (this.autoLoad && this.checkFailure) return this.checkFailure;
      if (!this.candidate.saved && this.overrides.offline && !this.directSource)
        return this.tr('Offline loading cannot download missing files.');
      if (this.overrides.offline && !this.autoLoad) return this.tr('Offline loading cannot download missing files.');
      if (this.autoLoad && this.overrides.adapter && this.inspection?.capabilities?.adapters === false)
        return this.tr('This model does not support adapters.');
      if (this.autoLoad && this.advError()) return this.advError();
      return '';
    },
    get reviewBlocked() {
      return !!this.reviewReason;
    },
    get inspectionNote() {
      return this.inspection?.error || this.inspection?.capabilities?.architecture || '';
    },
    async review(m, back = '', editPlacement = false) {
      const ticket = ++revision;
      const key = sourceKey(m);
      this.candidate = { kind: 'model', family: m.name, cached: m.saved, ...m, key };
      this.alias = m.id || this.uniqueAlias(m.name);
      this.overrides = {};
      this.autoLoad = true;
      this.preview = null;
      this.inspection = null;
      this.resolving = true;
      this.advMessage = '';
      this.advQuery = '';
      this.$refs.loadDetails.open = false;
      this.$refs.advDetails.open = !!m.profileChanged;
      this.$refs.files.open = false;
      this.draftChooser = false;
      this.resetPlacement();
      this.open('review', back);
      const model = m.id && !m.saved && m.origin === 'hub' ? 'https://huggingface.co/' + m.source : modelRef(m);
      const draft = editPlacement ? { ...this.server.configuration.form_values, model } : drafts.get(key);
      let values = draft?.model === model ? copyJson(draft) : { model, overrides: {} };
      if (editPlacement) {
        // The active snapshot is not a wire patch. Packing belongs to the
        // exact placement profile; an unset proposal count cannot be sent.
        delete values.overrides.weight_block_mib;
        if (values.overrides.spec_draft_n_max === null) delete values.overrides.spec_draft_n_max;
      }
      if (values.overrides.placement !== undefined) {
        const placement = values.overrides.placement;
        delete values.overrides.placement;
        this.advPlaceMode = placement === null ? 'auto' : 'raw';
        if (placement !== null) this.advJson = jsonText(placement);
      }
      if ((!m.id || !m.saved) && m.revision && draft?.model !== model)
        Object.assign(values.overrides, { revision: m.resolvedRevision || m.revision, subfolder: m.subfolder || '' });
      if (this.isActive(m) && draft?.model !== model) {
        const live = this.server.configuration.requested;
        if (m.direct && live.served_model_name) values.served_model_name = live.served_model_name;
        if (live.adapter) Object.assign(values, { adapter: live.adapter, adapter_revision: live.adapter_revision });
      }
      try {
        const preview = await api('/api/models/resolve', post({ model }));
        if (ticket !== revision) return;
        this.preview = preview;
        if (editPlacement) {
          // Keep inherited settings inherited, but never replace temporary
          // choices with a browser draft or newly saved defaults.
          const { overrides, ...fields } = values;
          values = {
            ...Object.fromEntries(differences(preview.form_values, fields)),
            model,
            overrides: Object.fromEntries(differences(preview.form_values.overrides, overrides)),
          };
        }
        this.mountText(values, preview.form_values);
        await this.inspectText();
        if (editPlacement && ticket === revision && this.reviewingActive && await this.checkModel(this.loadRequest()) && this.plCount) {
          this.advChoosePlacement('visual');
        }
      } catch (error) {
        if (ticket === revision) {
          if (!this.preview) this.mountText(values, {});
          this.report(error);
        }
      } finally {
        if (ticket === revision) this.resolving = false;
      }
    },
    translateText() {
      form?.render();
    },
    mountText(values, inherited) {
      form?.destroy();
      form = new SchemaForm(
        this.$refs.textFields,
        this.schemas.text,
        values,
        inherited,
        () => this.textEdited(),
        'text',
        {
          sections: [
            {
              title: 'Model & loading',
              common: ['overrides.device', 'offline', 'images'],
              advanced: [
                'overrides.revision', 'overrides.subfolder', 'overrides.spec_type', 'overrides.spec_draft_model',
                'overrides.spec_draft_n_max', 'adapter', 'adapter_revision', 'cache_dir', 'chat_assets', 'served_model_name',
              ],
            },
            {
              title: 'Generation',
              common: ['overrides.max_seq_len', 'generation'],
              advanced: [
                'overrides.compaction_max_tokens', 'overrides.lanes', 'overrides.max_batch_tokens',
                'overrides.max_queued_tokens', 'overrides.prefill_chunk_size', 'overrides.tuning',
              ],
            },
            { title: 'Hardware & memory', common: ['overrides.kv_format', 'overrides.cache_mode'] },
          ],
          hidden: ['overrides.placement'],
          discovery: this.discovery,
          tr: (s) => this.tr(s),
        },
      );
      form.setCapabilities(this.inspection?.capabilities);
      form.filter(this.advQuery);
      this.textEdited();
    },
    textEdited() {
      this.checkedPlacement = null;
      this.checkedModel = null;
      this.failedCheck = null;
      this.advMessage = '';
      this.overrides = copyJson(form.draft.values);
      const o = this.overrides.overrides;
      const source = JSON.stringify([this.acquisitionFields(), this.overrides.images, o?.device,
        o?.weight_streaming, o?.spec_type, o?.spec_draft_model, o?.weight_block_mib]);
      if (this.plSource !== source) this.clearPlan();
      this.plSource = source;
      drafts.set(this.candidate.key, this.overrides);
      if (inspected !== JSON.stringify(this.acquisitionFields())) {
        this.inspection = null;
        form.setCapabilities(null);
        if (this.directSource && this.candidate.origin === 'hub') this.candidate.saved = false;
        else if (!this.candidate.id && this.candidate.files) this.candidate.saved = this.candidate.cached;
      }
      this.device =
        this.overrides.overrides?.device ||
        form.draft.resolved.overrides?.device ||
        this.discovery.default_device ||
        'auto';
      this.vision = form.imageInput();
      if (this.overrides.offline) this.autoLoad = true;
      this.syncExtras();
    },
    editSettings(values) {
      if (!form) return;
      for (const [key, value] of Object.entries(values)) form.draft.set(key.split('.'), value);
      form.render();
      this.textEdited();
    },
    advSimple(key, e) {
      this.editSettings(
        key === 'vision'
          ? { images: e.target.checked }
          : { 'overrides.device': e.target.value === 'auto' ? undefined : e.target.value },
      );
    },
    advTuning(mode) {
      this.editSettings({ 'overrides.tuning': { ...form.draft.resolved.overrides?.tuning, mode } });
    },
    filterFields(q) {
      form?.filter(q);
    },
    get advOverrideCount() {
      return (
        Object.keys(this.overrides.overrides || {}).length +
        Object.keys(this.overrides).filter((k) => !['overrides', 'model'].includes(k)).length
      );
    },
    get advCanSave() {
      return this.connected && !this.pending && !this.resolving && !!this.preview?.profile_directory;
    },
    advRestore() {
      this.resetPlacement();
      this.mountText({ model: this.overrides.model, overrides: {} }, form.draft.resolved);
    },
    advError() {
      return this.placementError();
    },
    loadRequest() {
      const issue = this.advError();
      if (issue) throw new Error(issue);
      const body = form.value();
      body.overrides ||= {};
      if (!body.adapter) delete body.adapter_revision;
      if (this.advRaw) body.overrides.placement = JSON.parse(this.advJson);
      else if (this.placementEnabled) body.overrides.placement = this.placementValue();
      else if (this.advPlaceMode === 'auto') body.overrides.placement = null;
      return body;
    },
    advInspect(key) {
      const effective = this.reviewingActive ? this.server.configuration?.effective : null;
      if (key === 'changes') {
        const before = effective?.settings || this.preview?.saved?.settings || {},
          after = this.preview?.requested?.settings || {};
        return jsonText(Object.fromEntries(differences(before, after).map(([k, v]) => [k, [before[k], v]])));
      }
      return jsonText(key === 'effective' ? effective : key === 'overrides' ? this.overrides : this.preview?.[key]);
    },
    async inspectText() {
      const ticket = ++observation,
        owner = revision,
        body = this.acquisitionFields();
      const result = await api('/api/models/inspect', post(body));
      if (
        ticket !== observation ||
        owner !== revision ||
        JSON.stringify(body) !== JSON.stringify(this.acquisitionFields())
      )
        return;
      inspected = JSON.stringify(body);
      this.inspection = result;
      form.setCapabilities(result.capabilities);
      if (!this.candidate.bytes) this.candidate.bytes = result.result?.weight_bytes;
      if (this.directSource) this.candidate.saved = result.availability === 'available';
    },
    advValidate() {
      return this.resolveText(false);
    },
    async checkModel(body) {
      const ticket = revision, draft = this.overrides, placement = this.placementKey;
      const current = () => ticket === revision && draft === this.overrides && placement === this.placementKey;
      try {
        const result = await api('/api/models/preview', post(body));
        if (!current()) return false;
        this.setPlan(result);
        if (result.memory_error) throw new Error(result.memory_error + ' ' + this.tr('Current free memory includes no credit for unloading an active model.'));
        this.checkedModel = result;
        this.failedCheck = null;
        return true;
      } catch (error) {
        if (!current()) return false;
        this.checkedModel = null;
        this.failedCheck = { placement, message: error.message };
        throw error;
      }
    },
    advSave() {
      return this.resolveText(true);
    },
    advApply() {
      return this.commit();
    },
    async resolveText(save) {
      if (this.resolving) return;
      const ticket = revision,
        draft = this.overrides,
        placement = this.placementKey;
      this.error = '';
      this.checkedPlacement = null;
      this.advMessage = '';
      this.resolving = true;
      try {
        const body = this.loadRequest();
        if (save) {
          body.generation ||= form.draft.resolved.generation;
          if (!body.generation) throw new Error(this.tr('Set temperature and top p before saving defaults.'));
          if (this.placementEnabled && !(await this.checkModel(body))) return;
        }
        const result = await api('/api/models/' + (save ? 'defaults' : 'resolve'), post(body));
        if (ticket !== revision || draft !== this.overrides) return;
        this.preview = result;
        if (save) {
          const base = await api('/api/models/resolve', post({ model: body.model }));
          if (ticket !== revision || draft !== this.overrides) return;
          form.setResolved(base.form_values);
          // A plan checked against the previous inherited profile is no longer
          // an editing base, even if the form later switches back to inherit.
          if (!this.placementEnabled) this.clearPlan();
          this.advMessage = 'Defaults saved';
          await this.refreshCatalog();
        }
        await this.inspectText();
        if (save || ticket !== revision || draft !== this.overrides || placement !== this.placementKey) return;
        if ((this.inspection?.availability === 'available' || this.needsModelCheck(body, result.form_values)) && !(await this.checkModel(body))) return;
        this.checkedPlacement = placement;
      } catch (error) {
        if (ticket === revision && draft === this.overrides && placement === this.placementKey) this.report(error);
      } finally {
        if (ticket === revision) this.resolving = false;
      }
    },
    saveOnly() {
      return this.commit(false);
    },
    needsModelCheck(body, resolved) {
      if (this.placementEnabled || (this.advRaw && this.inspection?.availability === 'available')) return true;
      const o = resolved.overrides;
      return this.candidate.saved && (!body.adapter || localSource(body.adapter)) &&
        (body.adapter || o.spec_draft_model || o.spec_type?.startsWith('draft-'));
    },
    commit(load = true) {
      if (load !== false && this.reviewBlocked) return;
      return this.action(async () => {
        let m = this.candidate;
        const alias = this.alias.trim(),
          direct = this.directSource,
          request = load !== false && (direct || this.autoLoad) ? this.loadRequest() : null;
        const body = this.autoLoad ? request : null;
        const acquisition = this.acquisitionFields();
        if (this.needsAlias && aliasIssue(alias, this.library))
          throw new Error(this.tr(aliasIssue(alias, this.library)));
        // A local subfolder alias expands to the child path, but the reviewed
        // profile belongs to the parent basename. Keep that request for loading
        // and use the library name only for the default public model ID.
        const localFolder = this.needsAlias && m.origin === 'local' && acquisition.subfolder;
        if (body && localFolder) body.served_model_name ??= '@' + alias + (body.adapter ? '+' + body.adapter : '');
        const ticket = revision, draft = this.overrides, placement = this.placementKey;
        const reviewed = body && (await api('/api/models/resolve', post(body))).form_values;
        if (ticket !== revision || draft !== this.overrides || placement !== this.placementKey) return;
        if (body && this.needsModelCheck(body, reviewed) && !(await this.checkModel(body))) return;
        if (direct) {
          m = { ...m, direct: true };
          if (!m.saved && m.origin === 'hub' && !request.offline) {
            const job = await api('/api/downloads', post(acquisition));
            this.startTransfer({ step: 'download', model: m, download: job.id, body });
            this.navigate('Chat');
            return;
          }
          if (body) await this.loadText(body, m);
          else {
            this.startTransfer({ model: m, step: 'disk' });
            this.navigate('Chat');
          }
          return;
        }
        let expectedPolicy;
        if (!m.id || !m.saved) {
          const registration = { alias, source: m.source, download: !m.saved && load !== false };
          if (!m.id && m.origin === 'local') {
            registration.revision = acquisition.revision;
            registration.subfolder = acquisition.subfolder;
          }
          if (!m.id && m.origin === 'hub')
            Object.assign(registration, {
              files: m.files,
              revision: m.revision,
              subfolder: m.subfolder,
              entrypoint: m.entrypoint,
            });
          const result = await api('/api/library', post(registration));
          m = body && localFolder
            ? { ...m, direct: true, revision: acquisition.revision, subfolder: acquisition.subfolder }
            : resource(result.entry);
          this.candidate = m;
          if (body) {
            body.model = modelRef(m);
            // A Hub alias pins the revision and entry point. Local root aliases
            // still need an explicit empty subfolder to clear a saved choice.
            if (m.origin === 'hub') {
              expectedPolicy = loadPolicy(reviewed);
              delete body.overrides.revision;
              delete body.overrides.subfolder;
            }
            drafts.set(sourceKey(m), body);
          }
          await this.refreshLibrary();
          if (result.job) {
            this.startTransfer({ step: 'download', model: m, download: result.job.id, body, expectedPolicy });
            this.navigate('Chat');
            return;
          }
        }
        if (body) {
          try {
            await this.loadText(body, m, expectedPolicy);
          } catch (error) {
            this.loadJob = { model: m, step: 'failed', error: error.message };
            this.navigate('Chat');
          }
        } else this.openResult(m.id);
      });
    },
    acquisitionFields() {
      const b = this.overrides,
        o = b.overrides || {},
        saved = form.draft.resolved.overrides || {};
      return {
        model: b.model,
        revision: o.revision ?? saved.revision,
        subfolder: o.subfolder ?? saved.subfolder,
        offline: b.offline || false,
        adapter: b.adapter,
        adapter_revision: b.adapter ? b.adapter_revision : undefined,
        chat_assets: b.chat_assets,
        cache_dir: b.cache_dir,
      };
    },

    draftSource: '',
    draftIssue: '',
    draftChooser: false,
    draftId: 'inherit',
    draftTokens: null,
    adapterId: '',
    draftAlias: '',
    get isDraftTab() {
      return this.group === 'drafters';
    },
    get drafters() {
      return this.library.filter((m) => m.drafter).map((m) => ({ ...m, kind: 'drafter' }));
    },
    get draftTransfer() {
      return this.attempts.find((t) => t.modelId === this.draftAlias && running(t));
    },
    get draftProgress() {
      return this.draftTransfer?.percent;
    },
    get draftStatus() {
      return this.draftTransfer ? this.attemptMeter(this.draftTransfer) : '';
    },
    get draftBlocked() {
      return !!this.draftTransfer;
    },
    get draftAction() {
      return this.tr(localSource(this.draftSource) ? 'Add' : 'Download');
    },
    get draftAttached() {
      return !!this.rtDrafter;
    },
    get matchingDrafters() {
      return this.drafters.filter((m) => m.saved && !this.isActiveCandidate(m));
    },
    matchesFamily(m) {
      const type = this.inspection?.capabilities?.model_type;
      return !type || m.drafter.targets.includes(type);
    },
    get matchingAdapters() {
      return this.inspection?.capabilities?.adapters === false
        ? []
        : this.library.filter((m) => m.kind === 'adapter' && m.saved && !this.isActiveCandidate(m));
    },
    isActiveCandidate(m) {
      return m.id === this.candidate.id;
    },
    get chosenDraft() {
      return !['inherit', 'none'].includes(this.draftId);
    },
    get chosenAdapter() {
      return this.overrides.adapter;
    },
    get customAdapter() {
      return !!this.adapterId && !this.matchingAdapters.some((m) => '@' + m.id === this.chosenAdapter);
    },
    get customDraft() {
      return !['inherit', 'none', 'auto', 'draft-mtp'].includes(this.draftId) &&
        !this.matchingDrafters.some((m) => modelRef(m) === this.draftId);
    },
    get componentSummary() {
      const checked = this.checkedModel;
      if (!checked) return this.inspection?.error || this.tr('Download the files to check compatibility.');
      return this.tr('Drafter') + ': ' + this.draftLabel(checked.draft) + ' · ' +
        this.tr('LoRA adapter') + ': ' + this.adapterLabel(checked.adapter);
    },
    get draftSummary() {
      return this.tr(this.draftId === 'inherit' ? 'Inherit' : this.draftId);
    },
    get draftLimit() {
      return this.schemas?.text.$defs.Overrides.properties.spec_draft_n_max.maximum;
    },
    get donorLimit() {
      return this.matchingDrafters.find((m) => modelRef(m) === this.draftId)?.drafter.ceiling;
    },
    draftLabel(draft) {
      if (!draft?.capacity) return this.tr('Off');
      return (draft.kind === 'dspark' ? 'DSpark' : 'MTP') + ' · ' + this.tr('Proposals per step') + ': ' + draft.capacity;
    },
    adapterLabel(adapter) {
      return adapter ? `${adapter.source} · ${this.tr('Rank')} ${adapter.rank} · α ${adapter.alpha} · ${this.tr('Modules')} ${adapter.modules}` : this.tr('Off');
    },
    syncExtras() {
      const o = this.overrides.overrides || {};
      this.draftId = o.spec_draft_model || o.spec_type || 'inherit';
      this.draftTokens = o.spec_draft_n_max ?? '';
      this.adapterId = this.overrides.adapter?.replace(/^@/, '') || '';
    },
    pickDrafter(id) {
      const external = this.matchingDrafters.find((m) => modelRef(m) === id);
      this.editSettings({
        'overrides.spec_type': external ? external.drafter.kind : id === 'inherit' ? undefined : id,
        'overrides.spec_draft_model': external ? modelRef(external) : id === 'inherit' ? undefined : null,
        'overrides.spec_draft_n_max': undefined,
      });
    },
    setDraftTokens(v) {
      this.editSettings({ 'overrides.spec_draft_n_max': v ? Number(v) : undefined });
    },
    pickAdapter(id) {
      this.editSettings({ adapter: id ? '@' + id : undefined, adapter_revision: undefined });
    },
    toggleDraftChooser() {
      this.draftChooser = !this.draftChooser;
    },
    draftExample() {
      this.draftSource = 'rasyosef/Qwen3.5-2B-DSpark-v2';
    },
    cancelDraft() {
      return this.cancelAttempt(this.draftTransfer);
    },
    getDrafter() {
      return this.action(async () => {
        const review = this.modal === 'review' ? this.candidate : null;
        const source = this.draftSource.trim(),
          alias = this.uniqueAlias(sourceName(source));
        const result = await api('/api/library', post({ source, alias, download: !localSource(source) }));
        this.draftAlias = result.entry.id;
        await this.refreshLibrary();
        if (result.job) return;
        const item = this.drafters.find((m) => m.id === result.entry.id);
        if (!item) this.draftIssue = 'No supported drafter was found in these files.';
        else if (this.modal === 'review' && this.candidate === review) this.pickDrafter(modelRef(item));
      });
    },
    isExtra(m) {
      return ['adapter', 'drafter'].includes(m.kind);
    },
    attached(m) {
      if (!this.server.ready) return false;
      const c = this.server.configuration?.effective;
      return !!m.local_path && (c?.adapter?.source === m.local_path || (this.draftAttached && c?.settings.spec_draft_model === m.local_path));
    },
    attachExtra(m) {
      this.attachLibrary(m, m.kind);
    },
    attachLibrary(m, type) {
      this.candidate = m;
      this.libBindType = type;
      this.libBindName = m.alias;
      this.libBindParent = this.libBindTargets[0]?.id || '';
      this.open('bindAsset', 'info');
    },
    get libBindTargets() {
      return this.chatModels.filter((m) => m.saved && m.id !== this.candidate.id);
    },
    get libBindError() {
      return !this.candidate.saved || !this.libBindTargets.some((m) => m.id === this.libBindParent)
        ? this.tr('Download a checkpoint to start chatting.')
        : '';
    },
    async libBind() {
      if (this.libBindError) return;
      const asset = this.candidate, target = this.libBindTargets.find((m) => m.id === this.libBindParent);
      const { id } = asset;
      await this.review(target);
      if (this.candidate.id !== target.id || this.modal !== 'review') return;
      if (this.libBindType === 'adapter') {
        this.pickAdapter(id);
        this.$refs.adapterPanel.open = true;
      } else {
        this.pickDrafter(modelRef(asset));
        this.$refs.specPanel.open = true;
      }
    },
  };
};
