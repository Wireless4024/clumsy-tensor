/* Client-only fine-tuning planner. Inspect a bounded sample and retain no raw dataset. */
const Training = () => {
  const trainingExamples = [
    ['Order 184 has shipped. Classify the request: “When will it arrive?”', 'shipping'],
    ['Classify the request: “Please cancel the order.”', 'cancellation'],
    ['Classify the request: “Please send a receipt.”', 'billing'],
  ].map(([question, answer]) => ({
    messages: [
      { role: 'system', content: 'Reply with one support category.' },
      { role: 'user', content: question },
      { role: 'assistant', content: answer },
    ],
  }));
  const sample = trainingExamples.map((row) => JSON.stringify(row)).join('\n') + '\n';
  const download = (name, text, type) => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([text], { type }));
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  };
  const group = (numbers) => {
    const runs = [];
    for (const n of numbers) {
      const prev = runs.at(-1);
      if (prev && n === prev[1] + 1) prev[1] = n;
      else runs.push([n, n]);
    }
    return runs.map(([a, b]) => (a === b ? String(a) : a + '-' + b)).join(', ');
  };
  const hasContent = (item) =>
    typeof item?.content === 'string' ? !!item.content.trim() : Array.isArray(item?.content) && item.content.length > 0;
  const previewText = (item) => (typeof item.content === 'string' ? item.content.slice(0, 180) : '[' + item.role + ']');
  const numberOK = (n) => Number.isInteger(+n) && +n > 0;
  const limit = 1024 * 1024;
  let readId = 0;
  return {
    // Keep the planner closed until the inference server can run training jobs.
    trainingAvailable: false,
    trainStep: 0,
    trainSourceId: '',
    trainReading: false,
    trainDataset: null,
    trainError: '',
    trainFormat: 'jsonl',
    trainMedia: 'image',
    trainPromptKey: 'prompt',
    trainAnswerKey: 'response',
    trainAssetKey: 'image',
    trainDragging: false,
    trainMethod: 'LoRA',
    trainRank: '16',
    trainAlpha: '32',
    trainRange: null,
    trainScope: 'Matrices',
    trainProjects: ['mlp.down_proj'],
    trainAlias: '',
    trainAutoName: '',
    trainEpochs: '3',
    trainBatch: '2',
    trainRate: '0.0001',
    trainLayerCount: null,
    trainingBusy: false,
    trainPercent: '—',
    trainStages: ['Source & data', 'Training', 'Review'],
    trainMethods: [
      { id: 'SFT', detail: 'Train the full model.' },
      { id: 'Full rank', detail: 'Update selected weights.' },
      { id: 'LoRA', detail: 'Attach low-rank factors.' },
    ],
    trainTargets: ['mlp.down_proj', 'mlp.up_proj', 'mlp.gate_proj', 'self_attn.o_proj'],
    trainUseSource(id) {
      this.trainSourceId = String(id);
      this.trainLayerCount = null;
      if (!this.trainDataset && !this.trainReading && this.trainIsDrafter) {
        this.trainFormat = 'parquet';
        this.trainMedia = 'text';
        this.trainPromptKey = 'text';
        this.trainError = '';
      }
      this.trainRange = null;
      this.trainAlias = '';
    },
    beginFineTune(id) {
      if (!this.trainingBusy) {
        this.trainUseSource(id);
        this.trainStep = 0;
      }
      this.navigate('Fine-tune');
    },
    get trainBase() {
      const list = this.trainingSources || [];
      return list.find((s) => String(s.id) === this.trainSourceId) || (!this.trainSourceId && list[0]) || null;
    },
    trainIsSelected(m) {
      return String(this.trainBase?.id) === String(m.id);
    },
    get trainSourceName() {
      return this.trainBase?.name || '—';
    },
    get trainFileName() {
      return this.trainDataset?.name || '—';
    },
    get trainFrozenTarget() {
      return this.trainBase?.target || this.tr('Matching target model');
    },
    get trainTargetText() {
      return this.tr('Frozen target') + ' · ' + this.trainFrozenTarget;
    },
    get trainProjectionSummary() {
      return this.trainProjects.join(', ');
    },
    get trainBatchSummary() {
      return this.trainEpochs + ' / ' + this.trainBatch;
    },
    trainLabel(m) {
      return [this.tr(m.kind === 'drafter' ? 'Drafter' : 'Model'), m.name, m.format, m.precision]
        .filter(Boolean)
        .join(' · ');
    },
    get trainDepth() {
      return (
        this.trainBase?.layers ||
        (Number.isInteger(this.trainLayerCount) && this.trainLayerCount > 0 && this.trainLayerCount <= 4096
          ? this.trainLayerCount
          : 0)
      );
    },
    get trainIsDrafter() {
      return this.trainBase?.kind === 'drafter';
    },
    get trainBaseLine() {
      const m = this.trainBase;
      return m
        ? [m.format, m.precision, m.layers ? m.layers + ' ' + this.tr(m.layers === 1 ? 'layer' : 'layers') : '']
            .filter(Boolean)
            .join(' · ')
        : '';
    },
    trainChange(event) {
      this.trainUseSource(event.target.value);
    },
    trainDatasetType(event) {
      if (this.trainFormat === event.currentTarget.value) return;
      this.trainFormat = event.currentTarget.value;
      this.clearTrainingFile();
    },
    trainMediaChange(event) {
      this.trainMedia = event.target.value;
      this.trainAssetKey = this.trainMedia;
      this.trainPromptKey = this.trainMedia === 'text' ? 'text' : 'prompt';
    },
    get trainAccept() {
      return this.trainFormat === 'jsonl' ? '.jsonl,.ndjson' : '.parquet';
    },
    clearTrainingFile() {
      readId++;
      this.trainReading = false;
      this.trainError = '';
      this.trainDataset = null;
      this.trainDragging = false;
    },
    pickTrainingFile() {
      this.$refs.trainingFile.click();
    },
    onTrainingFile(event) {
      const file = event.target.files[0];
      event.target.value = '';
      if (file) this.readTrainingFile(file);
    },
    dropTrainingFile(event) {
      this.trainDragging = false;
      const file = event.dataTransfer.files[0];
      if (file) this.readTrainingFile(file);
    },
    useTrainingSample() {
      this.readTrainingFile(new File([sample], 'support-sample.jsonl'), true);
    },
    downloadTrainingExample() {
      download('support-sample.jsonl', sample, 'application/x-ndjson');
    },
    async readTrainingFile(file, demo = false) {
      this.clearTrainingFile();
      const current = readId,
        t = (msg) => this.tr(msg);
      if (!file.size) {
        this.trainError = t('The file is empty. Choose another file.');
        return;
      }
      if (this.trainFormat === 'parquet') {
        if (!/\.parquet$/i.test(file.name)) {
          this.trainError = t('Choose a .parquet file.');
          return;
        }
        this.trainDataset = { name: file.name, size: file.size, format: 'parquet', demo };
        return;
      }
      if (!/\.(?:jsonl|ndjson)$/i.test(file.name)) {
        this.trainError = t('Choose a .jsonl file with one conversation per line.');
        return;
      }
      this.trainReading = true;
      try {
        const raw = await file.slice(0, limit).text();
        if (current !== readId) return;
        const rows = raw.replace(/^\uFEFF/, '').split(/\r?\n/, 51);
        if (file.size > limit && rows.length <= 50) rows.pop();
        let user = '',
          assistant = '',
          checked = 0;
        for (let i = 0; i < Math.min(50, rows.length); i++) {
          const line = rows[i].trim();
          if (!line) continue;
          let record;
          const fail = (msg) => {
            this.trainError = t('Line') + ' ' + (i + 1) + ' · ' + t(msg);
          };
          try {
            record = JSON.parse(line);
          } catch {
            fail('Invalid JSON. Check quotes and commas.');
            return;
          }
          const msgs = record?.messages;
          if (!Array.isArray(msgs) || !msgs.length) {
            fail('Expected a messages array.');
            return;
          }
          if (msgs.some((m) => m?.role === 'assistant' && m.weight !== undefined && ![0, 1].includes(m.weight))) {
            fail('Assistant weights must be 0 or 1.');
            return;
          }
          const u = msgs.findIndex((m) => m?.role === 'user' && hasContent(m));
          const a = msgs.find(
            (m, index) =>
              index > u &&
              m?.role === 'assistant' &&
              m.weight !== 0 &&
              (hasContent(m) || m.tool_calls?.length || m.function_call),
          );
          if (u < 0 || !a) {
            fail('Include a user prompt followed by an assistant reply.');
            return;
          }
          if (!checked) {
            user = previewText(msgs[u]);
            assistant = previewText(a);
          }
          checked++;
        }
        if (!checked) {
          this.trainError = t('No complete chat example in the first MiB.');
          return;
        }
        this.trainDataset = { name: file.name, format: 'jsonl', size: file.size, checked, user, assistant, demo };
      } catch {
        if (current === readId) this.trainError = t('Could not read the file. Select it again.');
      } finally {
        if (current === readId) this.trainReading = false;
      }
    },
    get trainFileCaption() {
      const d = this.trainDataset;
      if (!d) return '';
      const size = d.size
        ? d.size >= 1048576
          ? (d.size / 1048576).toFixed(1) + ' MiB'
          : Math.ceil(d.size / 1024) + ' KiB'
        : '';
      const summary = d.format === 'jsonl' ? this.tr('Examples checked') + ' · ' + d.checked : this.tr('Metadata only');
      return [d.demo ? this.tr('Sample') : '', size, summary].filter(Boolean).join(' · ');
    },
    get trainMappingsValid() {
      if (this.trainFormat === 'parquet' && this.trainMedia === 'text') return !!this.trainPromptKey.trim();
      const names = [this.trainPromptKey, this.trainAnswerKey, this.trainAssetKey].map((s) => s.trim());
      return this.trainFormat !== 'parquet' || (names.every(Boolean) && new Set(names).size === 3);
    },
    get trainDataReady() {
      return !!(this.trainBase && this.trainDataset && !this.trainReading && this.trainMappingsValid);
    },
    get trainLayerList() {
      return Array.from({ length: this.trainDepth }, (_, i) => i);
    },
    get trainRangeValue() {
      return this.trainRange ?? group(this.trainLayerList.slice(-4));
    },
    get trainSelected() {
      if (this.trainMethod === 'SFT') return this.trainLayerList;
      const found = new Set();
      for (const part of this.trainRangeValue.split(',')) {
        const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
        if (!match) return [];
        const start = Number(match[1]),
          end = Number(match[2] ?? match[1]);
        if (start > end || end >= this.trainDepth) return [];
        for (let i = start; i <= end; i++) found.add(i);
      }
      return [...found].sort((a, b) => a - b);
    },
    trainRangeEdit(event) {
      this.trainRange = event.target.value;
    },
    trainBulk(mode) {
      const all = this.trainLayerList;
      this.trainRange = group(
        mode === 'all' ? all : mode === 'even' ? all.filter((n) => n % 2 === 0) : mode === 'last' ? all.slice(-4) : [],
      );
    },
    toggleTrainLayer(n) {
      const list = this.trainSelected;
      this.trainRange = group(list.includes(n) ? list.filter((x) => x !== n) : [...list, n].sort((a, b) => a - b));
    },
    trainLayerActive(n) {
      return this.trainSelected.includes(n);
    },
    trainLayerLabel(n) {
      return this.tr('Layer') + ' ' + n;
    },
    get trainCount() {
      return this.trainSelected.length + ' / ' + this.trainDepth;
    },
    get trainLayerSummary() {
      return this.trainMethod === 'SFT' ? this.tr('All layers') : group(this.trainSelected);
    },
    trainSelectMethod(method) {
      if (method === this.trainMethod) return;
      this.trainMethod = method;
      this.trainRate = method === 'LoRA' ? '0.0001' : '0.00002';
    },
    trainHasProject(key) {
      return this.trainProjects.includes(key);
    },
    trainToggleProject(key) {
      this.trainProjects = this.trainHasProject(key)
        ? this.trainProjects.filter((v) => v !== key)
        : [...this.trainProjects, key];
    },
    get trainSettingsError() {
      if (!this.trainSelected.length) return this.tr('Choose valid layers. Numbering starts at 0.');
      if (this.trainMethod === 'LoRA' && !this.trainProjects.length) return this.tr('Choose at least one projection.');
      if (
        this.trainMethod === 'LoRA' &&
        (!numberOK(this.trainRank) || !(+this.trainAlpha > 0) || !Number.isFinite(+this.trainAlpha))
      )
        return this.tr('Rank must be a positive integer. Alpha must be positive.');
      if (
        !numberOK(this.trainEpochs) ||
        !numberOK(this.trainBatch) ||
        !(+this.trainRate > 0) ||
        !Number.isFinite(+this.trainRate)
      )
        return this.tr('Use whole positive epochs and batch size, and a positive learning rate.');
      return '';
    },
    get trainMethodTitle() {
      return this.tr(this.trainMethod);
    },
    get trainMethodSummary() {
      if (this.trainMethod === 'LoRA')
        return 'LoRA · ' + this.tr('Rank') + ' ' + this.trainRank + ' · ' + this.tr('Alpha') + ' ' + this.trainAlpha;
      if (this.trainMethod === 'Full rank')
        return this.trainMethodTitle + ' · ' + this.tr(this.trainScope === 'All' ? 'All weights' : 'Matrices only');
      return 'SFT · ' + this.tr('All layers');
    },
    trainMakeName() {
      const source = this.trainBase?.alias || this.trainBase?.name || 'local';
      const slug = (source + '-' + this.trainMethod.replace(' ', '-'))
        .toLowerCase()
        .replace(/[^a-z0-9_.-]/g, '-')
        .replace(/^[^a-z0-9]+/, '')
        .slice(0, 62);
      let name = slug;
      for (let i = 2; (this.library || []).some((m) => m.alias === name); i++) name = slug + '-' + i;
      return name;
    },
    get trainNameError() {
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$/.test(this.trainAlias))
        return this.tr('Start with a letter or number. Use letters, numbers, dots, dashes or underscores.');
      if ((this.library || []).some((m) => m.alias === this.trainAlias))
        return this.tr('That name is already in your library.');
      return '';
    },
    trainStageAllowed(i) {
      return !this.trainingBusy && (i === 0 || (this.trainDataReady && (i === 1 || !this.trainSettingsError)));
    },
    trainGo(i) {
      if (!this.trainStageAllowed(i)) return;
      if (i > 0 && !this.trainSourceId) this.trainSourceId = String(this.trainBase.id);
      if (i === 2 && (!this.trainAlias || this.trainAlias === this.trainAutoName)) {
        this.trainAutoName = this.trainAlias = this.trainMakeName();
      }
      this.trainStep = i;
      this.trainFocus();
    },
    trainFocus() {
      this.$nextTick(() => {
        const el = this.$refs.trainingTitle;
        if (el && this.page === 'Fine-tune') {
          el.focus({ preventScroll: true });
          const wrap = el.closest('.work');
          if (wrap) wrap.scrollTop = 0;
        }
      });
    },
    trainConfig() {
      const lora = this.trainMethod === 'LoRA',
        parquet = this.trainFormat === 'parquet';
      return {
        base: { ...this.trainBase },
        alias: this.trainAlias,
        method: this.trainMethod,
        layers: this.trainSelected.slice(),
        weightKinds: this.trainMethod === 'Full rank' ? this.trainScope : 'All',
        rank: lora ? +this.trainRank : 0,
        alpha: lora ? +this.trainAlpha : 0,
        projections: lora ? [...this.trainProjects] : [],
        epochs: +this.trainEpochs,
        batchSize: +this.trainBatch,
        learningRate: +this.trainRate,
        dataset: {
          format: this.trainFormat,
          name: this.trainDataset.name,
          sample: this.trainDataset.demo,
          ...(parquet
            ? {
                media: this.trainMedia,
                columns:
                  this.trainMedia === 'text'
                    ? { text: this.trainPromptKey.trim() }
                    : {
                        prompt: this.trainPromptKey.trim(),
                        answer: this.trainAnswerKey.trim(),
                        asset: this.trainAssetKey.trim(),
                      },
              }
            : {}),
        },
      };
    },
    trainExport() {
      if (!this.trainDataReady || this.trainSettingsError || this.trainNameError) return;
      const { base, ...plan } = this.trainConfig();
      const { name, alias, kind, format, precision, target } = base;
      download(
        this.trainAlias + '.plan.json',
        JSON.stringify({ preview: true, base: { name, alias, kind, format, precision, target }, ...plan }, null, 2) +
          '\n',
        'application/json',
      );
    },
    trainNewRun() {
      this.trainAlias = '';
      this.trainGo(0);
    },
  };
};
