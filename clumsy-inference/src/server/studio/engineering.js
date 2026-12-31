'use strict';

// Tensor decisions exist only after the server has inspected the actual checkpoint.
const Engineering = () => {
  const maxSelectedLayers = 65536; // library_exports::start limits an explicit selection.
  function parseRanges(str, depth) {
    const found = new Set();
    for (const part of str.split(',')) {
      const pair = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(part.trim());
      if (!pair) return [];
      const a = Number(pair[1]),
        b = Number(pair[2] ?? pair[1]);
      if (a > b || b >= depth || b - a >= maxSelectedLayers) return [];
      for (let n = a; n <= b; n++) {
        found.add(n);
        if (found.size > maxSelectedLayers) return [];
      }
    }
    return [...found].sort((a, b) => a - b);
  }
  function ranges(nums) {
    const output = [];
    for (const n of nums) {
      const last = output.at(-1);
      if (last && n === last[1] + 1) last[1] = n;
      else output.push([n, n]);
    }
    return output.map(([a, b]) => (a === b ? String(a) : a + '-' + b)).join(', ');
  }
  const humanBytes = (n) => {
    if (n == null || !Number.isFinite(n)) return '—';
    const rank = n <= 0 ? 0 : Math.min(4, Math.floor(Math.log(n) / Math.log(1024)));
    return (n / 1024 ** rank).toFixed(rank === 0 ? 0 : 2) + ' ' + ['B', 'KiB', 'MiB', 'GiB', 'TiB'][rank];
  };
  let detail = 0;
  return {
    exTab: 'setup',
    exSource: '',
    exPoint: '',
    exAlias: '',
    exTypedAlias: false,
    exDetail: null,
    exCodec: 'copy',
    exPolicy: 'uniform',
    exMiddle: '',
    exLate: '',
    exRanges: '',
    exAll: true,
    exFind: '',
    exDecision: 'all',
    exPage: 0,
    exInspectId: '',
    exNote: '',
    get exSources() {
      return this.library.filter((m) => m.kind !== 'adapter');
    },
    get exModel() {
      return this.exSources.find((m) => m.id === this.exSource) || (!this.exSource ? this.exSources[0] : null);
    },
    get exModelId() {
      return this.exModel?.id || '';
    },
    get exCollection() {
      return this.exModel?.kind === 'collection';
    },
    get exMissing() {
      return (
        !!this.exModel &&
        (!this.exModel.saved || this.exFiles.some((a) => a.path === this.exCheckpoint && a.cached === false))
      );
    },
    get exTransferring() {
      return !!this.exModel && !!this.acquiring?.(this.exModel);
    },
    exAcquire() {
      if (this.exMissing && this.connected && !this.exTransferring) this.libDownload(this.exModel);
    },
    exSetAlias(e) {
      this.exAlias = e.target.value;
      this.exTypedAlias = true;
      this.exNote = '';
    },
    get exCanBalance() {
      return !!this.exActive?.tiers;
    },
    get exDescription() {
      if (this.exEncodingReason) return this.tr(this.exEncodingReason);
      if (this.exCopy) return this.tr('Keep each original weight encoding.');
      const p = this.encoding.presets?.find((p) => p.id === this.exPolicy);
      return [p?.description, p?.differences, p?.model_types?.join(', ')].join(' · ');
    },
    get exSourceText() {
      return this.exModel ? '@' + this.exModel.id + (this.exCheckpoint ? '/' + this.exCheckpoint : '') : '';
    },
    get exRangeText() {
      return this.exAll ? ranges(this.exLayerList) : this.exRanges;
    },
    exSetRanges(e) {
      this.exAll = false;
      this.exRanges = e.target.value;
    },
    get exRAM() {
      return '—';
    },
    get exOutput() {
      return this.exBytes(this.exDetail?.progress?.plan?.payload_bytes);
    },
    get exPlanTitle() {
      return this.exDetail?.alias || this.tr('Unavailable');
    },
    exSearch(e) {
      this.exPage = 0;
      this.exFind = e.target.value;
    },
    exFilter(e) {
      this.exPage = 0;
      this.exDecision = e.target.value;
    },
    exPrevious() {
      this.exPage = Math.max(0, this.exTable.page - 1);
    },
    exNext() {
      this.exPage = Math.min(this.exTable.pages - 1, this.exTable.page + 1);
    },
    exLast() {
      this.exPage = this.exTable.pages - 1;
    },
    get exFiles() {
      const m = this.exModel;
      if (!m || m.kind !== 'collection') return [];
      return this.filesOf(m).filter((a) => /\.(gguf|safetensors|safetensors\.index\.json)$/i.test(a.path));
    },
    get exCheckpoint() {
      if (this.exModel?.kind !== 'collection') return '';
      return this.exFiles.find((f) => f.path === this.exPoint)?.path || this.exFiles[0]?.path || '';
    },
    get exDepth() {
      return this.layerCount(this.exModel);
    },
    get exLayerList() {
      return Array.from({ length: this.exDepth }, (_, n) => n);
    },
    get exSelected() {
      return this.exAll || this.exCopy
        ? this.exLayerList
        : parseRanges(this.exRanges, this.exDepth || Number.MAX_SAFE_INTEGER);
    },
    get exSourceBytes() {
      return this.exFiles.find((a) => a.path === this.exCheckpoint)?.bytes;
    },
    get exEncodingReason() {
      const m = this.exModel;
      const path = this.exCollection ? this.exCheckpoint : m?.file || m?.entrypoint || m?.local_path || m?.source;
      return /\.gguf$/i.test(path) ? 'GGUF weights can only be copied unchanged.' : '';
    },
    get exCodecs() {
      const reason = this.exEncodingReason;
      return (this.encoding.formats || []).map((c) => ({
        ...c,
        disabled: reason || (c.available ? '' : 'No direct encoder in this build.'),
        tiers: c.default_tiers,
      }));
    },
    get exActive() {
      return this.exCodecs.find((c) => c.id === this.exCodec);
    },
    get exTiers() {
      const split1 = Math.ceil(this.exDepth / 3),
        split2 = Math.ceil((this.exDepth * 2) / 3);
      return [
        { id: 'early', label: 'Early', from: 0, to: split1 - 1, code: this.exCodec },
        { id: 'middle', label: 'Middle', from: split1, to: split2 - 1, code: this.exMiddle },
        { id: 'late', label: 'Late', from: split2, to: this.exDepth - 1, code: this.exLate },
      ].filter((v) => !this.exDepth || v.to >= v.from);
    },
    get exCopy() {
      return this.exCodec === 'copy';
    },
    get exBusy() {
      return this.exportJobs.some((j) => j.status === 'running');
    },
    get exRunning() {
      return this.exportJobs.filter((j) => j.status === 'running').length;
    },
    openExport(m) {
      const target = m || this.exSources[0];
      this.navigate('Model library');
      this.showGroup('exports');
      if (target) this.exChangeSource(target.id);
      this.exTab = 'setup';
    },
    exChangeSource(id) {
      this.exSource = id;
      this.exPoint = this.exModel?.entrypoint || '';
      this.exAll = true;
      this.exRanges = '';
      this.exTypedAlias = false;
      this.exNote = '';
      this.exSetCodec('copy');
    },
    exChangePoint(value) {
      this.exPoint = value;
      this.exSetCodec('copy');
    },
    exSetCodec(value) {
      this.exCodec = value;
      const defaults = this.exActive?.tiers;
      if (!defaults) this.exPolicy = 'uniform';
      this.exMiddle = defaults?.[1] || '';
      this.exLate = defaults?.[2] || '';
      this.exSuggest();
    },
    exSuggest() {
      if (this.exTypedAlias) return;
      const m = this.exModel;
      const initial =
        (m?.alias || 'model').slice(0, 50) +
        '-' +
        this.exCodec.toLowerCase() +
        (this.exPolicy === 'balanced' ? '-balanced' : '');
      let a = initial;
      for (let i = 2; this.exTaken(a); i++) a = initial + '-' + i;
      this.exAlias = a;
    },
    exTaken(a) {
      return (
        a === this.exModel?.alias ||
        this.library.some((m) => m.alias === a) ||
        this.exportJobs.some((j) => j.alias === a && j.status === 'running')
      );
    },
    exLabel(m) {
      return '@' + m.alias + ' · ' + m.name + (m.saved ? '' : ' · ' + this.tr('Missing files'));
    },
    exChoosePolicy(p) {
      this.exPolicy = p;
      this.exSuggest();
    },
    exToggle(n) {
      const selected = this.exSelected;
      this.exRanges = ranges(
        selected.includes(n) ? selected.filter((v) => v !== n) : [...selected, n].sort((a, b) => a - b),
      );
      this.exAll = false;
    },
    exBulk(value) {
      this.exAll = value === 'all';
      this.exRanges = ranges(
        this.exLayerList.filter(
          (n) => value === 'all' || (value === 'even' && n % 2 === 0) || (value === 'last' && n >= this.exDepth - 4),
        ),
      );
    },
    exChangeTier(id, value) {
      if (id === 'middle') this.exMiddle = value;
      else if (id === 'late') this.exLate = value;
      else this.exSetCodec(value);
    },
    exTierName(tier) {
      return this.exDepth ? this.tr(tier.label) + ' · ' + tier.from + '–' + tier.to : this.tr(tier.label);
    },
    get exAliasValue() {
      return this.exAlias.trim().replace(/^@/, '');
    },
    get exError() {
      if (!this.connected || this.pending || this.exBusy) return this.tr('Finish the current operation first.');
      if (!this.encoding.enabled) return this.encoding.disabled_reason || this.tr('Unavailable');
      if (!this.exModel || this.exMissing || (this.exCollection && !this.exCheckpoint))
        return this.tr('Select an available checkpoint.');
      if (!this.exCopy && (!this.exActive || this.exActive.disabled))
        return this.tr(this.exActive?.disabled || 'No direct encoder in this build.');
      if (!this.exCopy && !this.exAll && !this.exSelected.length)
        return this.tr('Choose valid layers. Numbering starts at 0.');
      return this.tr(aliasIssue(this.exAliasValue, this.library));
    },
    get exSummary() {
      return this.encoding.memory_note || '';
    },
    exBytes: humanBytes,
    get exportJobs() {
      return (this.server.exports?.jobs || []).map((j) => ({
        ...j,
        modelId: j.alias,
        stage: j.progress.stage,
        status: running(j) ? 'running' : j.state === 'succeeded' ? 'completed' : j.state,
        plan: { ...j.encoding, layers: j.encoding?.layers?.join(', ') || this.tr('All layers') },
        progress: percentOf(j.progress.completed_tensors, j.progress.total_tensors),
        stats: j.progress,
      }));
    },
    exInspect(id) {
      this.exInspectId = id;
      this.exFind = '';
      this.exDecision = 'all';
      this.exPage = 0;
      this.exDetail = null;
      this.exShowTab('plan');
      return this.fetchPlan();
    },
    async fetchPlan() {
      const id = this.exInspectId,
        ticket = ++detail;
      if (!id) return;
      try {
        const job = await api('/api/library/exports/' + encodeURIComponent(id));
        if (ticket === detail) this.exDetail = job;
      } catch (error) {
        this.report(error);
      }
    },
    get exTable() {
      const q = this.exFind.trim().toLowerCase();
      const rows = (this.exDetail?.progress?.plan?.tensors || [])
        .map((t) => ({
          ...t,
          source: t.source_encoding || t.dtype,
          target: t.target_encoding || '—',
          decision: t.newly_quantized ? 'Encode' : t.output_bytes ? 'Preserve' : 'Skip',
        }))
        .filter(
          (t) =>
            (this.exDecision === 'all' || t.decision === this.exDecision) &&
            [t.name, t.role, t.layer, t.source, t.target, t.reason].join(' ').toLowerCase().includes(q),
        );
      const pages = Math.max(1, Math.ceil(rows.length / 100)),
        page = Math.min(this.exPage, pages - 1);
      return { pages, page, count: rows.length, rows: rows.slice(page * 100, page * 100 + 100) };
    },
    get exTableText() {
      const t = this.exTable;
      return `${t.page + 1} / ${t.pages} · ${t.count}`;
    },
    exShowTab(tab) {
      this.exTab = tab;
      this.exNote = '';
    },
    exStart() {
      if (this.exError) return;
      const body = { source: this.exSourceText, alias: this.exAliasValue };
      if (!this.exCopy)
        body.encoding = {
          format: this.exCodec,
          preset: this.exPolicy,
          layers: this.exAll ? null : this.exSelected,
          tier_formats: this.exPolicy === 'balanced' ? [this.exCodec, this.exMiddle, this.exLate] : null,
        };
      return this.exLaunch(body);
    },
    exLaunch(body) {
      return this.action(async () => {
        await api('/api/library/exports', post(body));
        this.exShowTab('jobs');
      });
    },
    exRetry(task) {
      return this.exLaunch({ source: task.source, alias: task.alias, encoding: task.encoding });
    },
    exCancel(task) {
      return this.action(() => api(`/api/library/exports/${encodeURIComponent(task.id)}/cancel`, post()));
    },
    exHasResult(task) {
      return (
        task.status === 'completed' && this.library.some((m) => m.id === task.alias && m.conversion?.id === task.id)
      );
    },
    exRecipe(plan) {
      return [plan.format || this.tr('Copy unchanged'), plan.preset, plan.tier_formats?.join(' → ')]
        .filter(Boolean)
        .join(' · ');
    },
    exJobProgress(task) {
      const p = task.stats;
      return [p.completed_tensors + ' / ' + p.total_tensors, humanBytes(p.completed_bytes), p.current_tensor]
        .filter(Boolean)
        .join(' · ');
    },
    exJobWhen(task) {
      return task.id;
    },
    exJobTitle(task) {
      return task.source + ' → @' + task.alias;
    },
  };
};
