'use strict';

const Diagnostics = () => ({
  groupSearch: '',
  groupPage: 0,
  rtSnapshot: null,
  sampling: null,
  hardware: {},
  history: {},
  get na() {
    return this.tr('Unavailable');
  },
  get unreported() {
    return !this.connected;
  },
  get rtConfig() {
    return jsonText(this.server.configuration?.effective);
  },
  get rtLabel() {
    return this.connected
      ? this.tr(this.server.ready ? 'Ready to chat' : this.residence || 'Loading…')
      : this.serverLabel;
  },
  get rtModel() {
    return this.server.state === 'cancelled' ? this.tr('No model loaded') : this.server.model || this.tr('No model loaded');
  },
  get rtAdapter() {
    const adapter = this.server.ready && this.server.configuration?.effective?.adapter;
    return adapter ? this.adapterLabel(adapter) : null;
  },
  get rtDrafter() {
    const c = this.server.ready && this.server.configuration?.effective;
    return c?.draft?.capacity ? [this.draftLabel(c.draft), c.settings.spec_draft_model].filter(Boolean).join(' · ') : null;
  },
  get rtPaused() {
    return this.rtSnapshot !== null;
  },
  get rtRate() {
    return this.tr(this.rtPaused ? 'Resume' : 'Pause');
  },
  rtToggle() {
    this.rtSnapshot = this.rtPaused ? null : this.rtStatus;
    if (!this.rtPaused) return this.sampleDevice();
  },
  async sampleDevice() {
    if (this.connected && this.rtPaused) return;
    if (!this.connected || this.page !== 'Runtime') {
      // The next server can reuse a selector for a different physical card.
      if (this.rtPaused) this.rtSnapshot = {};
      if (Object.keys(this.history).length) {
        this.hardware = {};
        this.history = {};
      }
      return;
    }
    // Sensor I/O must never hold up lifecycle polling or mark a healthy
    // inference connection as lost.
    const inventory = this.discovery;
    if (this.sampling === inventory) return;
    this.sampling = inventory;
    const sample = await api('/api/hardware').catch(() => null);
    if (this.discovery !== inventory) return;
    this.sampling = null;
    if (this.rtPaused || this.page !== 'Runtime' || !this.connected) return;
    this.hardware = sample?.devices || {};
    for (const { value } of inventory.devices) {
      const n = this.hardware[value]?.utilization_percent;
      this.history[value] = n == null ? [] : [...(this.history[value] || []).slice(-29), n];
    }
  },
  get rtStatus() {
    return this.rtSnapshot || (this.connected ? this.server : {});
  },
  get rtWeights() {
    const s = this.rtStatus;
    // The load report survives worker release. Only use its allocation
    // counters while the current attempt is actually materializing weights.
    const allocating = ['loading_weights', 'reading_adapter', 'allocating_cache'].includes(s.load?.stage);
    return s.runtime?.weight_memory?.resident_weight_bytes ?? (allocating ? s.load.allocated_weight_bytes : null);
  },
  get rtTotals() {
    const sum = (values) => {
      const bytes = Object.values(values || {});
      return bytes.length ? this.libBytes(bytes.reduce((a, b) => a + b)) : '—';
    };
    const cache = this.rtStatus.runtime?.cache;
    return [this.tr('All devices'), this.tr('Model weights') + ': ' + sum(this.rtWeights),
      this.tr('KV cache') + ': ' + sum(cache?.kv_bytes_by_device),
      this.tr('Decoder state') + ': ' + this.libBytes(cache?.allocated_bytes)].join(' · ');
  },
  get rtDevices() {
    const s = this.rtStatus,
      owners = s.configuration?.effective?.placement?.owner_devices,
      b = (n) => this.libBytes(n);
    const weights = {};
    for (const [owner, bytes] of Object.entries(this.rtWeights || {})) {
      const id = owners?.[owner] ?? owner;
      weights[id] = (weights[id] ?? 0) + bytes;
    }
    return this.plDeviceOptions.map((d, i) => {
      const active = d.id === s.device,
        reading = this.hardware[d.id],
        busy = reading?.utilization_percent,
        mem = reading?.used_bytes == null && active && s.device_memory ? s.device_memory : reading,
        total = mem?.total_bytes ?? d.total_memory_bytes;
      const used = mem?.used_bytes,
        history = this.history[d.id] || [],
        ratio = percentOf(used, mem?.total_bytes);
      return {
        ...d,
        active,
        color: d.id === 'cpu' ? 'pl-cpu' : i % 2 ? 'pl-gpu2' : 'pl-gpu',
        trace: history.map((n, j) => `${j ? 'L' : 'M'}${j * 8} ${44 - 0.4 * n}`).join(' '),
        utilization: busy == null ? '—' : Number(busy.toFixed(1)) + '%',
        memoryTitle: this.tr(d.id === 'cpu' ? 'System RAM' : 'GPU memory'),
        memory: b(used) + ' / ' + b(total),
        memoryBar: ratio == null ? null : `width:${ratio}%`,
        free: ratio == null ? '—' : b(total - used) + ' ' + this.tr(d.id === 'cpu' ? 'Available' : 'Free'),
        layerText: s.state,
        weight: b(weights[d.id]),
        kv: b(s.runtime?.cache?.kv_bytes_by_device?.[d.id]),
      };
    });
  },
  stats(entries) {
    return Object.entries(entries).map(([label, value]) => ({ label: this.tr(label), value: value ?? '—' }));
  },
  get execution() {
    const s = this.server;
    return this.stats({
      Lanes: `${s.runtime?.active_lanes ?? '—'} / ${s.lanes ?? '—'}`,
      Queue: s.scheduler?.waiting,
      Policy: s.scheduler?.policy,
      Context: s.max_seq_len,
      Capacity: s.scheduler?.capacity,
      'Active request': s.scheduler?.active,
    });
  },
  get latest() {
    return this.server.runtime?.recent?.[0];
  },
  get generationStats() {
    const m = this.latest || {},
      ms = (n) => (n == null ? '—' : n.toFixed(1) + ' ms');
    return this.stats({
      Phase: m.phase,
      'Tokens / second': m.decode_tokens_per_second?.toFixed(2),
      'Time to first token': ms(m.ttft_ms),
      Total: ms(m.total_ms),
      Queue: ms(m.queue_ms),
      Input: m.input_tokens,
      Output: m.output_tokens,
      'Cached tokens': m.cached_tokens,
      'Tool calls': m.tool_calls,
    });
  },
  get cacheStats() {
    const c = this.server.runtime?.cache || {};
    return this.stats({
      Mode: c.mode,
      'Decoder state': this.libBytes(c.allocated_bytes),
      'Live blocks': c.live_blocks,
      'Cached blocks': c.cached_blocks,
      Capacity: c.capacity_blocks,
      'Host cache': this.libBytes(this.server.host_cache_bytes),
      Transferred: this.libBytes(c.transfer_bytes),
    });
  },
  get lastLoad() {
    return this.server.load?.stage !== 'idle' && this.server.load
      ? { ...this.server.load, name: this.server.model }
      : null;
  },
  get loadReport() {
    const l = this.lastLoad;
    if (!l) return { rows: [], assets: [] };
    const groups = l.weights.filter((g) => g.name.toLowerCase().includes(this.groupSearch.toLowerCase()));
    const pages = Math.max(1, Math.ceil(groups.length / 50)),
      page = Math.min(this.groupPage, pages - 1);
    return {
      ...l,
      percent: percentOf(l.completed_groups, l.total_groups),
      pages,
      page,
      count: `${l.completed_groups} / ${l.total_groups}`,
      rows: groups.slice(50 * page, 50 * page + 50).map((g) => ({ ...g, path: g.name, size: this.libBytes(g.bytes) })),
      assets: l.assets.map((a) => ({
        ...a,
        path: a.name,
        size: this.libBytes(a.completed_bytes) + ' / ' + this.libBytes(a.total_bytes),
      })),
    };
  },
  get admission() {
    return this.server.runtime?.memory_admission || this.server.load?.memory_admission;
  },
  get admissionLabel() {
    return this.admission ? this.tr(this.admission.accepted ? 'Accepted' : 'Rejected') : this.na;
  },
  get admissionRows() {
    const report = this.admission;
    const row = (title, n, cap, short) => ({
      title,
      required: this.libBytes(n),
      available: this.libBytes(cap),
      short: this.libBytes(short),
      rejected: short > 0,
    });
    return (report?.phases || []).flatMap((p) => [
      row(p.name + ' · Host', p.host_bytes, report.policy.host_bytes, p.host_shortfall_bytes),
      row(p.name + ' · Pinned', p.pinned_bytes, report.policy.pinned_bytes, p.pinned_shortfall_bytes),
      ...p.devices.map((d) =>
        row(p.name + ' · ' + d.device, d.additional_bytes, d.budget_bytes ?? d.free_bytes, d.shortfall_bytes),
      ),
    ]);
  },
  get runtimeDetail() {
    return jsonText({ scheduler: this.server.scheduler, runtime: this.server.runtime, load: this.server.load });
  },
});
