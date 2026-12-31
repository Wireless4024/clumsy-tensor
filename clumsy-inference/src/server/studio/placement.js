'use strict';

// Use exact group IDs. A depth inferred from a family name would silently
// assign the wrong layers on smaller checkpoints and on tied heads.
const Placement = () => {
  const layer = (g) => g.id.match(/(?:^|\.)layers\.(\d+)$/);
  const ordered = (groups) => groups.filter(layer).sort((a, b) => +layer(a)[1] - +layer(b)[1]);
  const bands = (layers) => {
    const ranges = [];
    layers.forEach(({ compute }, to) => {
      if (ranges.at(-1)?.owner === compute) ranges.at(-1).to = to;
      else ranges.push({ to, owner: compute });
    });
    return ranges;
  };
  const color = (id, devices) =>
    id === 'cpu'
      ? 'pl-cpu'
      : devices.filter((d) => d.id !== 'cpu').findIndex((d) => d.id === id) % 2 === 1
        ? 'pl-gpu2'
        : 'pl-gpu';
  const segments = (ranges, count, devices) =>
    ranges.map((r, i) => {
      const from = i ? ranges[i - 1].to + 1 : 0;
      return {
        id: i,
        label: from === r.to ? from : `${from}–${r.to}`,
        device: r.owner,
        css: color(r.owner, devices),
        width: `width:${((r.to - from + 1) * 100) / count}%`,
      };
    });
  return {
    placementEnabled: false,
    plPlan: null,
    plSource: '',
    plMode: 'inherit',
    plRaw: '',
    plRanges: [],
    plGroups: {},
    advPlaceMode: 'inherit',
    advJson: '',
    get activeGroups() {
      const active = this.server.configuration?.effective?.placement;
      return (active?.groups || []).map((g) => ({ ...g, compute: active.owner_devices[g.compute] }));
    },
    get layers() {
      return ordered(this.activeGroups);
    },
    layerCount(m) {
      return this.isActive(m) ? this.layers.length : 0;
    },
    get plDeviceOptions() {
      return this.discovery.devices.map((d) => ({ ...d, id: d.value, title: d.label, selector: d.value }));
    },
    deviceCaption(d) {
      return d ? d.label + (d.total_memory_bytes ? ' · ' + this.libBytes(d.total_memory_bytes) : '') : '—';
    },
    get deviceName() {
      return this.server.device || '—';
    },
    get plCount() {
      if (!this.plPlan?.visual || (!this.placementEnabled && (this.plMode !== this.advPlaceMode ||
        (this.advRaw && this.advJson !== this.plRaw)))) return 0;
      return this.plPlan.layer_count;
    },
    get plOptions() {
      const owners = Object.entries(this.plPlan?.placement?.owner_devices || {});
      return this.plDeviceOptions.filter((d) => this.plPlan?.eligible_devices.includes(d.id)).flatMap((d) => {
        const matches = owners.filter(([, device]) => device === d.id);
        return matches.length ? matches.map(([id]) => ({ ...d, id, title: id === d.id ? d.title : `${d.title} · ${id}` })) : [d];
      });
    },
    get plAccelerators() {
      // Separate execution owners on one card are not a two-GPU split.
      return this.plOptions.filter((d, i, all) => d.selector !== 'cpu' && all.findIndex((o) => o.selector === d.selector) === i);
    },
    get plInfo() {
      const plan = this.plPlan;
      if (!plan || (!this.plCount && plan.visual)) return this.tr('Check settings with local files to see device choices.');
      const tied = plan.tied_embeddings ? ' · ' + this.tr('Tied to embedding') : '';
      const summary = `${this.tr('Layers')} 0–${plan.layer_count - 1}${tied} · ${plan.eligible_devices.join(', ')}`;
      return plan.visual ? summary : summary + ' · ' + this.tr('No visual split for this model or residency policy.');
    },
    get fixedRoutes() {
      if (!this.plPlan || this.plPlan.visual) return [];
      return (this.plPlan.placement?.groups || []).map((g) => ({
        id: g.id, device: this.plPlan.placement.owner_devices[g.compute],
      }));
    },
    get plMemory() {
      const report = this.plPlan?.memory_admission;
      if (!report) return '';
      return this.tr(report.verified_fit ? 'Declared memory fits now.' : 'No known shortfall. Some capacity is unverified.');
    },
    get plTied() {
      return this.plPlan?.tied_embeddings;
    },
    get plGroupsList() {
      return (this.plPlan?.placement?.groups || [])
        .filter((g) => !layer(g))
        .map((g) => ({ ...g, title: g.kind, path: g.id, owner: this.plGroups[g.id] }));
    },
    get plSummary() {
      if (this.placementEnabled) return this.plOwners.join(' + ');
      return this.tr(this.advRaw ? 'Custom JSON' : this.advPlaceMode === 'inherit' ? 'Inherit saved placement' : 'Default device');
    },
    get plOwners() {
      return [...new Set([...this.plRanges.map((r) => r.owner), ...Object.values(this.plGroups)])];
    },
    get plCanHost() {
      return this.plCount > 0 && this.plOptions.some((d) => d.id === 'cpu') && this.plOptions.length > 1;
    },
    get plCanPair() {
      return this.plCount > 1 && this.plAccelerators.length > 1;
    },
    resetPlacement() {
      this.advPlaceMode = 'inherit';
      this.placementEnabled = false;
      this.advJson = '';
      this.clearPlan();
    },
    clearPlan() {
      if (this.placementEnabled) this.advUseVisual();
      this.plPlan = null;
      this.plRanges = [];
      this.plGroups = {};
    },
    setPlan(plan) {
      const groups = plan.placement?.groups || [];
      const layers = ordered(groups);
      if (plan.visual && (layers.length !== plan.layer_count || layers.some((g, i) => Number(layer(g)[1]) !== i)))
        throw new Error(this.tr('Assign every layer to a device.'));
      if (this.placementEnabled) {
        if (!plan.visual) throw new Error(this.tr('No visual split for this model or residency policy.'));
      } else {
        this.plMode = this.advPlaceMode;
        this.plRaw = this.advJson;
        this.plRanges = bands(layers);
        this.plGroups = Object.fromEntries(groups.filter((g) => !layer(g)).map((g) => [g.id, g.compute]));
      }
      this.plPlan = plan;
    },
    plQuick(mode) {
      this.placementEnabled = true;
      this.advPlaceMode = 'visual';
      const [a, b] = this.plAccelerators;
      const last = mode === 'host' ? a : b;
      this.plRanges = mode === 'host' ? [] : [{ to: Math.floor(this.plCount / 2) - 1, owner: a.id }];
      this.plRanges.push({ to: this.plCount - 1, owner: last.id });
      for (const g of this.plGroupsList)
        this.plGroups[g.id] = /embed/.test(g.kind) && mode !== 'split' ? 'cpu' : last.id;
    },
    plFrom(i) {
      return (this.plRanges[i - 1]?.to ?? -1) + 1;
    },
    plMax(i) {
      return (this.plRanges[i + 1]?.to ?? this.plCount) - 1;
    },
    plCanSplit(i) {
      return this.plRanges[i]?.to > this.plFrom(i);
    },
    plEnd(i, e) {
      const r = this.plRanges[i];
      if (!r || i === this.plRanges.length - 1) return;
      const n = e.target.valueAsNumber;
      if (Number.isInteger(n)) r.to = Math.max(this.plFrom(i), Math.min(this.plMax(i), n));
      e.target.value = r.to;
    },
    plSplit(i) {
      if (!this.plCanSplit(i)) return;
      const r = this.plRanges[i],
        owner = this.plOptions.find((d) => d.id !== r.owner)?.id || r.owner;
      this.plRanges.splice(i, 1, { to: Math.floor((this.plFrom(i) + r.to) / 2), owner: r.owner }, { to: r.to, owner });
    },
    plMerge(i) {
      if (this.plRanges.length < 2) return;
      const [r] = this.plRanges.splice(i, 1);
      if (i === this.plRanges.length) this.plRanges[i - 1].to = r.to;
    },
    plRoute(i, e) {
      this.plRanges[i].owner = e.target.value;
    },
    plGroup(id, e) {
      this.plGroups[id] = e.target.value;
    },
    get plSegments() {
      return segments(this.plRanges, this.plCount, this.plOptions);
    },
    get rtSegments() {
      return segments(bands(this.layers), this.layers.length, this.plDeviceOptions);
    },
    get rtGroups() {
      return this.activeGroups
        .filter((g) => !layer(g))
        .map((g) => ({ ...g, title: g.id, device: g.compute, linked: g.kind === 'tied_embedding' }));
    },
    get plAssignments() {
      return [
        ...this.plGroupsList,
        ...ordered(this.plPlan?.placement?.groups || []).map((g, i) => ({ ...g, owner: this.plRanges.find((r) => r.to >= i)?.owner })),
      ];
    },
    get plDevices() {
      return this.plOwners.map((id) => ({
        id,
        label: id,
        css: color(id, this.plOptions),
        amount: this.libBytes(this.plAssignments.filter((g) => g.owner === id).reduce((n, g) => n + g.weight_bytes, 0)),
      }));
    },
    placementError() {
      if (this.advRaw) {
        try {
          JSON.parse(this.advJson);
        } catch (error) {
          return error.message;
        }
      }
      if (
        this.placementEnabled &&
        (!this.plCount || this.plRanges.at(-1)?.to !== this.plCount - 1 ||
          this.plAssignments.some((g) => !this.plOptions.some((d) => d.id === g.owner)))
      )
        return this.tr('Assign every layer to a device.');
      return '';
    },
    placementValue() {
      const profile = this.plPlan.profile;
      // Exact group rules take precedence. Keep kind/prefix policy and every
      // non-routing field, including block layouts that have no MiB equivalent.
      return {
        ...profile,
        rules: [
          ...profile.rules.filter((r) => !r.select.group),
          ...this.plAssignments.map((g) => ({ select: { group: g.id }, compute: g.owner, residency: 'resident' })),
        ],
      };
    },
    get plJSON() {
      return this.plCount ? jsonText(this.placementValue()) : '';
    },
    plExport() {
      if (!this.plCount) return;
      const link = document.createElement('a');
      link.href = 'data:application/json;charset=utf-8,' + encodeURIComponent(this.plJSON);
      link.download = 'placement.json';
      link.click();
    },
    get advRaw() {
      return this.advPlaceMode === 'raw';
    },
    get advSavedProfile() {
      return this.preview?.saved?.placement;
    },
    get advSavedJSON() {
      return jsonText(this.advSavedProfile);
    },
    get advHasProfile() {
      return this.advRaw || (this.advPlaceMode === 'inherit' && !!this.advSavedProfile);
    },
    advChoosePlacement(mode) {
      if (mode === 'raw' && this.placementEnabled) this.advJson = this.plJSON;
      else if (mode === 'raw' && !this.advJson)
        this.advJson = jsonText(this.preview?.requested.placement || { format: 'clumsy.placement.v1', rules: [] });
      if (mode === 'visual' && !this.plCount) return;
      this.advPlaceMode = mode;
      this.placementEnabled = mode === 'visual';
    },
    placementMode(event) {
      this.advChoosePlacement(event.target.checked ? 'visual' : this.plMode);
    },
    advUseVisual() {
      if (!this.plCount) return;
      this.advJson = this.plJSON;
      this.advChoosePlacement('raw');
    },
    rtConfigure() {
      this.review(this.loaded, '', true);
      this.$nextTick(() => {
        this.$refs.placementDetails.open = true;
        this.$refs.placementDetails.querySelector('summary').focus();
      });
    },
  };
};
