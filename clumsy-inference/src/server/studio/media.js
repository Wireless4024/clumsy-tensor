'use strict';

const Media = () => {
  const data = {
    sizes: ['16:9 · 1024x576', '1:1 · 512x512', '1:1 · 1024x1024', '4:5 · 768x960', '9:16 · 576x1024'].map((s) => ({
      value: s.split(' · ')[1],
      title: s.replace('x', ' × '),
    })),
    imageLimits: {
      promptBytes: 32000,
      maxFileMiB: 32,
      maxDecodedMiB: 32,
      maxSourceSide: 8192,
      types: ['image/jpeg', 'image/png', 'image/webp'],
    },
    looks: [
      { id: 'warm', name: 'Golden hour', prompt: 'Give the scene a warm golden glow. Keep the composition.' },
      { id: 'cool', name: 'Cool evening', prompt: 'Shift the scene to a cool evening with deep blue shadows.' },
      { id: 'mono', name: 'Monochrome', prompt: 'Convert the image to crisp black and white.' },
    ],
    voiceIdeas: [
      {
        title: 'Warm narrator',
        description: 'A warm adult narrator with clear diction, a relaxed pace and short pauses.',
      },
      { title: 'Bright host', description: 'An upbeat host with a bright tone and lively, conversational rhythm.' },
      { title: 'Calm guide', description: 'A steady, reassuring voice with a low register and gentle phrasing.' },
    ],
  };
  const components = [
    ['transformer_weights', 'Denoiser weights', '/models/diffusion_models/denoiser.gguf'],
    ['transformer', 'Denoiser configuration', '/models/qwen/transformer/config.json'],
    ['text_encoder_weights', 'Text encoder weights', '/models/text_encoders/encoder.gguf'],
    ['text_encoder', 'Text encoder configuration', '/models/qwen/text_encoder/config.json'],
    ['decoder_weights', 'VAE weights', '/models/vae/vae.safetensors'],
    ['decoder', 'VAE configuration', '/models/qwen/vae/config.json'],
    ['vision_encoder_weights', 'Vision encoder weights', '/models/qwen/text_encoder/vision.safetensors'],
    ['processor', 'Processor and tokenizer', '/models/qwen/processor/'],
    ['scheduler', 'Scheduler', '/models/qwen/scheduler/scheduler_config.json'],
    ['text_encoder_adapter', 'Text encoder PEFT', ''],
    ['denoiser_adapter', 'Denoiser LoRA', '/models/loras/style.safetensors'],
  ].map(([key, label, path]) => ({ key, label, path }));

  const speech = { instructionBytes: 4096, idLength: 64, nameBytes: 128 };
  const input = data.imageLimits;
  const pos = (n, min, max) => Number.isInteger(+n) && +n >= min && +n <= max;
  const url = (k) => (k === 'image' ? '/api/images' : '/api/speech');
  const bytes = (s) => new TextEncoder().encode(s).length;
  const seed = (n) => {
    if (n === '') return undefined;
    if (!pos(n, 0, Number.MAX_SAFE_INTEGER)) throw new Error('Invalid seed');
    return +n;
  };
  const forms = {},
    revision = { image: 0, speech: 0 },
    requests = {};
  let voices = 0,
    inspection = 0,
    initialized = false;
  return {
    imgForm: { name: 'local-image', mode: 'local', recipe: '', device: 'auto' },
    voiceForm: { name: 'local-speech', device: 'auto', role: 'stock' },
    mediaEditing: { image: '', speech: '' },
    mediaDefaults: { image: '—', speech: '—' },
    mediaNote: { image: '', speech: '' },
    mediaPreview: { image: null, speech: null },
    mediaDraft: { image: {}, speech: {} },
    mediaLoading: { image: false, speech: false },
    cancelling: { image: false, speech: false },
    speechProfiles: [],
    mediaRef: '',
    mediaTarget: '',
    assignKind: '',
    presetInspection: null,
    translateMedia() {
      for (const form of Object.values(forms)) form.render();
    },
    get mediaActive() {
      return { image: this.server.image_generation?.configuration, speech: this.server.audio_speech?.configuration };
    },
    get mediaProfiles() {
      const models = (list) => (list || []).map((p) => ({ ...p, name: p.profile }));
      return { image: models(this.catalog.image_profiles), speech: models(this.speechProfiles) };
    },
    get mediaDeviceOptions() {
      return this.plDeviceOptions;
    },
    get mediaAliases() {
      return this.library.filter((m) => m.saved).map(modelRef);
    },
    mediaName(k) {
      return this.mediaActive[k]?.model || this.tr('No active profile');
    },
    mediaRecord(k) {
      return k === 'image' ? this.imgForm : this.voiceForm;
    },
    mediaRunning(k) {
      return k === 'image' ? this.imageBusy : this.speechBusy;
    },
    mediaIssue(k, save = false) {
      if (!this.schemas?.[k] || (!save && !this.schemas[k + '_enabled']))
        return this.tr('Unavailable') + ' · ' + (k === 'image' ? 'image-io' : 'audio-io');
      if (this.mediaLoading[k]) return this.tr('Loading…');
      if (
        !this.mediaRecord(k).name.trim() ||
        !this.mediaPreview[k] ||
        this.mediaRecord(k).name.trim() !== forms[k]?.draft.values.profile
      )
        return this.tr('Name this profile');
      if (k === 'speech' && this.mediaDraft.speech.adapter && this.mediaDraft.speech.designer_source)
        return this.tr('Remove VoiceDesign when applying a Base adapter.');
      if (!save && k === 'image' && this.mediaPreview.image.readiness?.runnable === false)
        return this.mediaPreview.image.readiness.reason;
      return '';
    },
    canActivateMedia(k) {
      return this.connected && !this.busy && !this.mediaRunning(k) && !this.mediaIssue(k);
    },
    canStoreMedia(k) {
      return this.connected && !this.pending && !this.mediaIssue(k, true) && !!this.mediaPreview[k].profile_directory;
    },
    openMediaSetup(k) {
      this.navigate(k === 'image' ? 'Images' : 'Speech');
      this.$nextTick(() => {
        const el = this.$refs[k + 'Setup'];
        el.open = true;
        el.scrollIntoView({ block: 'start' });
      });
    },
    useMediaAsset(m, k) {
      this.mediaRef = modelRef(m);
      this.assignKind = k;
      this.mediaTarget = k === 'image' ? 'transformer_weights' : 'stock';
      this.openMediaSetup(k);
    },
    mediaAssigning(k) {
      return this.assignKind === k;
    },
    assignMedia() {
      const k = this.assignKind,
        key = this.mediaTarget;
      if (k === 'speech')
        this.useRole(
          { id: key === 'designer' ? 'voice_design' : key === 'stock' ? 'custom_voice' : 'base' },
          this.mediaRef,
        );
      else
        this.setMediaFields(k, {
          [key]: key === 'denoiser_adapter' ? { path: this.mediaRef, strength: 1 } : this.mediaRef,
        });
      this.assignKind = '';
    },
    async refreshMedia() {
      if (this.schemas.speech_enabled) this.speechProfiles = (await api('/api/speech/profiles')).profiles;
      if (initialized) return;
      initialized = true;
      for (const k of ['image', 'speech']) {
        if (!this.schemas[k]) continue;
        let preferred;
        try {
          preferred = localStorage.getItem('clumsy.studio.' + k);
        } catch {}
        const choices = this.mediaProfiles[k];
        const chosen = choices.find((p) => p.name === preferred);
        if (chosen) this.mediaDefaults[k] = preferred;
        const active = k === 'image' ? this.server.image_generation : this.server.audio_speech;
        const profile = active.profile || chosen?.name || choices.find((p) => !p.error)?.name || '';
        this.selectMedia(
          k,
          profile,
          !profile && k === 'image' && !active.configuration ? this.mediaRecipes[0]?.id : undefined,
          k === 'image' && !active.profile_directory && active.configuration ? active.configuration : {},
        );
      }
    },
    observeMedia(s, previous) {
      // Until a fresh idle observation, the visible job might belong to a
      // different client ahead of our aborted HTTP request in the FIFO.
      if (!s.scheduler.active && !s.scheduler.waiting) {
        if (!requests.image && !s.image_generation.busy) this.cancelling.image = false;
        if (!requests.speech && !s.audio_speech.busy) this.cancelling.speech = false;
      }
      const config = s.image_generation?.configuration,
        old = previous.image_generation?.configuration;
      if (config && (old?.max_pixels !== config.max_pixels || old?.max_steps !== config.max_steps)) {
        const [w, h] = this.imageDimensions;
        if (![w, h].every((n) => pos(n, 32, 2752) && n % 32 === 0) || w * h > config.max_pixels) {
          this.customWidth = this.customHeight = Math.min(1024, Math.floor(Math.sqrt(config.max_pixels) / 32) * 32);
          this.imageSize = 'custom';
        }
        if (!pos(this.imageSteps, 2, config.max_steps)) this.imageSteps = Math.min(40, config.max_steps);
      }
      if (JSON.stringify(s.audio_speech?.configuration) !== JSON.stringify(previous.audio_speech?.configuration)) {
        ++voices;
        this.releaseAudio();
        this.savedSpeakers = [];
        this.speechLang = this.speechLanguages[0] || 'auto';
        this.pickValidVoice();
        if (s.audio_speech?.configuration) this.refreshVoices();
      }
      if (
        this.imageJob?.state === 'succeeded' &&
        previous.downloads?.jobs?.some((j) => j.id === this.imageJob.id && running(j))
      )
        this.checkImageFiles();
    },
    async selectMedia(k, name, preset, overrides = {}) {
      if (!this.schemas?.[k]) return;
      const ticket = ++revision[k],
        record = this.mediaRecord(k);
      forms[k]?.destroy();
      delete forms[k];
      this.$refs[k + 'Fields'].replaceChildren();
      if (k === 'image') {
        ++inspection;
        this.presetInspection = null;
      }
      this.mediaLoading[k] = true;
      this.mediaEditing[k] = name;
      this.mediaNote[k] = '';
      this.mediaPreview[k] = null;
      const profile = name || 'local-' + k;
      record.name = profile;
      const base = { profile };
      if (preset !== undefined) base.preset = preset;
      try {
        const result = await api(url(k) + '/resolve', post(base));
        if (ticket !== revision[k]) return;
        this.mediaPreview[k] = result;
        if (k === 'image') {
          this.presetInspection = null;
          record.recipe = result.requested.recipe?.id || this.mediaRecipes[0]?.id || '';
          record.mode = result.requested.recipe ? 'recipe' : 'local';
        }
        const common =
          k === 'image'
            ? ['overrides.model', 'overrides.cache_dir', ...components.map((c) => 'overrides.' + c.key)]
            : [
                'overrides.source',
                'overrides.designer_source',
                'overrides.adapter',
                'overrides.model',
                'overrides.max_frames',
              ];
        forms[k] = new SchemaForm(
          this.$refs[k + 'Fields'],
          this.schemas[k],
          { ...base, overrides },
          result.form_values,
          () => this.mediaEdited(k),
          k,
          { common, discovery: this.discovery, tr: (s) => this.tr(s) },
        );
        this.mediaEdited(k);
        if (k === 'image' && record.mode === 'recipe') await this.checkImageFiles();
        if (k === 'speech')
          record.role =
            this.mediaDraft.speech.adapter ||
            this.mediaDraft.speech.designer_source ||
            /-base$/i.test(this.mediaDraft.speech.source)
              ? 'base'
              : 'stock';
      } catch (error) {
        if (ticket === revision[k]) this.mediaNote[k] = error.message;
      } finally {
        if (ticket === revision[k]) this.mediaLoading[k] = false;
      }
    },
    renameMedia(k) {
      const record = this.mediaRecord(k),
        name = record.name.trim();
      if (!name || !forms[k] || name === forms[k].draft.values.profile) return;
      const draft = forms[k].draft.values;
      return this.selectMedia(k, name, draft.preset, copyJson(draft.overrides));
    },
    mediaEdited(k) {
      const d = forms[k].draft,
        values = d.values.overrides;
      const next = { ...d.resolved.overrides, ...values };
      if (k === 'image' && next.cache_dir !== this.mediaDraft.image.cache_dir) {
        ++inspection;
        this.presetInspection = null;
      }
      this.mediaRecord(k).device = values.device || 'auto';
      this.mediaDraft[k] = next;
      this.mediaNote[k] = '';
    },
    setMediaFields(k, fields) {
      const f = forms[k];
      if (!f) return;
      for (const [key, value] of Object.entries(fields)) f.draft.set(['overrides', key], value);
      f.render();
      this.mediaEdited(k);
    },
    mediaDeviceChanged(k, e) {
      this.setMediaFields(k, { device: e.target.value === 'auto' ? undefined : e.target.value });
    },
    storeMedia(k, prefer = false) {
      return this.action(async () => {
        if (this.mediaIssue(k, true)) throw new Error(this.mediaIssue(k, true));
        const body = forms[k].value();
        await api(url(k) + '/defaults', post(body));
        if (prefer) {
          localStorage.setItem('clumsy.studio.' + k, body.profile);
          this.mediaDefaults[k] = body.profile;
        }
        await Promise.all([this.refreshCatalog(), this.refreshMedia(), this.selectMedia(k, body.profile)]);
        this.mediaNote[k] = 'Defaults saved';
      });
    },
    activateMedia(k) {
      return this.action(async () => {
        await api(url(k) + (k === 'image' ? '/load' : '/configuration'), post(forms[k].value()));
        if (k === 'speech') {
          this.releaseAudio();
          this.refreshVoices();
        }
        this.mediaNote[k] = 'Active';
        this.$refs[k + 'Setup'].open = false;
      });
    },
    clearMedia(k) {
      return this.action(async () => {
        await api(url(k) + '/configuration', { method: 'DELETE' });
        this.mediaNote[k] = '';
        if (k === 'speech') {
          this.releaseAudio();
          this.refreshVoices();
        }
      });
    },
    get mediaRecipes() {
      return (this.catalog.presets || []).map((p) => p.recipe);
    },
    get imgRecipe() {
      return this.mediaRecipes.find((p) => p.id === this.imgForm.recipe) || { repositories: [] };
    },
    imageFields: components,
    get imageFiles() {
      return this.imgRecipe.repositories.flatMap((r) => r.files);
    },
    get imageJob() {
      return this.server.downloads?.jobs.findLast((j) => j.source?.preset?.id === this.imgForm.recipe);
    },
    get imageAcquisition() {
      return running(this.imageJob) ? 'running' : '';
    },
    get imageFilesReady() {
      return this.presetInspection?.availability === 'downloaded';
    },
    get imageFileLabel() {
      return this.presetInspection?.error || this.tr(this.imageFilesReady ? 'Downloaded' : 'Check files');
    },
    cachedMedia(repo, file) {
      return (
        this.imageFilesReady ||
        this.presetInspection?.progress?.assets.some(
          (a) => a.name === `${repo.repository}@${repo.revision}/${file.path}` && a.state === 'ready',
        )
      );
    },
    mediaBytes(n) {
      return this.libBytes(n);
    },
    setImageRecipe(e) {
      return this.selectMedia('image', this.imgForm.name, e.target.value);
    },
    switchRecipe(use) {
      return this.selectMedia('image', this.imgForm.name, use ? this.imgForm.recipe : null);
    },
    fillComponents() {
      const values = {};
      for (const c of components)
        if (c.path && c.key !== 'denoiser_adapter' && !this.mediaDraft.image[c.key]) values[c.key] = c.path;
      this.setMediaFields('image', values);
    },
    presetRequest() {
      const { profile } = forms.image.value();
      return { profile, preset: this.imgForm.recipe, cache_dir: this.mediaDraft.image.cache_dir };
    },
    async checkImageFiles() {
      const ticket = ++inspection;
      this.presetInspection = null;
      try {
        if (this.imgForm.mode === 'local') {
          await api('/api/images/resolve', post(forms.image.value()));
          this.mediaNote.image = 'Settings checked. Local files are checked on activation.';
          return;
        }
        const result = await api('/api/presets/inspect', post(this.presetRequest()));
        if (ticket === inspection) this.presetInspection = result;
      } catch (error) {
        if (ticket === inspection) this.mediaNote.image = error.message;
      }
    },
    downloadImageFiles() {
      return this.action(async () => {
        await api('/api/presets/download', post(this.presetRequest()));
        this.showDownloads();
      });
    },
    get imageCaps() {
      const c = this.mediaActive.image;
      return {
        align: 32,
        side: 2752,
        minSteps: 2,
        steps: c?.max_steps ?? '—',
        pixels: c?.max_pixels ?? '—',
        referenceLimit: c?.vision_encoder_weights ? 4 : 0,
      };
    },
    get imageTitle() {
      return this.mediaName('image');
    },
    get imageBusy() {
      return this.rendering || this.cancelling.image || !!this.server.image_generation?.busy;
    },
    get speechBusy() {
      return this.speaking || this.cancelling.speech || !!this.server.audio_speech?.busy;
    },
    get mediaBusy() {
      return this.pending || this.speechBusy || this.imageBusy;
    },
    get imageHelp() {
      return this.mediaBusy
        ? this.tr('Wait for the current job to finish.')
        : this.mediaActive.image?.model || this.tr('Configure');
    },
    get imageProgress() {
      return this.server.image_generation?.busy ? this.server.image_generation.job?.completed_steps : null;
    },
    get imageTotal() {
      return this.server.image_generation?.job?.total_steps || this.imageSteps;
    },
    get imageProgressLabel() {
      return this.cancelling.image
        ? this.tr('Cancelling… waiting for cleanup')
        : this.imageProgress == null
          ? this.tr('Waiting for the image worker…')
          : [this.server.image_generation.job.phase, this.imageProgress, '/', this.imageTotal].join(' ');
    },
    imageMode: 'generate',
    editPrompt: '',
    references: [],
    refSerial: 0,
    imageSize: data.sizes[0].value,
    imageSteps: 40,
    imageSeed: '',
    imageError: '',
    customWidth: 1024,
    customHeight: 576,
    readingImage: false,
    showBefore: false,
    generatedImage: null,
    editedImage: null,
    look: data.looks[0].id,
    looks: data.looks,
    imageSizes: data.sizes,
    get editingImage() {
      return this.imageMode === 'edit';
    },
    get referenceLimit() {
      return this.imageCaps.referenceLimit;
    },
    get referenceCount() {
      return this.references.length + ' / ' + this.referenceLimit;
    },
    get referenceHint() {
      if (!this.referenceLimit) return this.tr('Editing needs a vision encoder. Activate an editing recipe above.');
      return this.tr(
        'Up to {count} ordered PNG, JPEG or WebP files, {size} MiB each. Files are sent when you apply the edit.',
      )
        .replace('{count}', this.referenceLimit)
        .replace('{size}', input.maxFileMiB);
    },
    mediaErrorText(message) {
      const values = {
        count: this.referenceLimit,
        size: input.maxFileMiB,
        prompt: input.promptBytes,
        instructions: speech.instructionBytes,
        name: speech.nameBytes,
      };
      return this.tr(message).replace(/[{](count|size|prompt|instructions|name)[}]/g, (_, key) =>
        values[key].toLocaleString(),
      );
    },
    referenceLabel(ref, i) {
      return i + 1 + ' · ' + ref.name;
    },
    get imageDimensions() {
      return this.imageSize === 'custom'
        ? [+this.customWidth, +this.customHeight]
        : this.imageSize.split('x').map(Number);
    },
    get imageLimitsLabel() {
      const c = this.imageCaps;
      return (
        this.tr('Alignment') +
        ' ' +
        c.align +
        ' px · ' +
        this.tr('Max side') +
        ' ' +
        c.side +
        ' px · ' +
        c.pixels.toLocaleString() +
        ' ' +
        this.tr('pixels max') +
        ' · ' +
        this.tr('Steps') +
        ' ' +
        (c.fixed ? c.fixed + ' ' + this.tr('fixed') : c.minSteps + '–' + c.steps)
      );
    },
    get imageRequestIssue() {
      const c = this.imageCaps,
        [w, h] = this.imageDimensions;
      if (!this.connected) return this.tr('Reconnect to run this operation.');
      if (!this.mediaActive.image) return this.tr('Activate an image profile above.');
      if (this.editingImage && !c.referenceLimit)
        return this.tr('Editing needs a vision encoder. Activate an editing recipe above.');
      if (!pos(w, c.align, c.side) || !pos(h, c.align, c.side) || w % c.align || h % c.align)
        return this.tr('Choose dimensions aligned to the model limits.');
      if (w * h > c.pixels) return this.tr('This size exceeds the profile pixel limit.');
      if (!pos(this.imageSteps, c.minSteps, c.steps)) return this.tr('Check the step limit for this recipe.');
      return '';
    },
    get imageCanRun() {
      return (
        !this.mediaBusy &&
        !this.readingImage &&
        !this.imageRequestIssue &&
        (this.editingImage
          ? !!this.references.length && this.references.length <= this.referenceLimit && !!this.editPrompt.trim()
          : !!this.imagePrompt.trim())
      );
    },
    get resultDetails() {
      const r = this.mediaResult;
      return r ? [r.model, r.profile, r.device, r.refs + ' ' + this.tr('Reference images')].join(' · ') : '';
    },
    samplePrompt() {
      this.imagePrompt = this.tr('A warm cabin above a mountain lake at dusk, in detailed pixel art.');
      this.$refs.imageDraft.focus();
    },
    applyLook(style) {
      const prior = this.looks.some((l) => this.tr(l.prompt) === this.editPrompt || l.prompt === this.editPrompt);
      if (!this.editPrompt.trim() || prior) this.editPrompt = this.tr(style.prompt);
      this.look = style.id;
    },
    addReference(name, url, file) {
      this.references.push({ id: ++this.refSerial, name, url, file });
    },
    sampleReference() {
      if (this.references.length >= this.referenceLimit) return;
      this.addReference(this.tr('Sample lake'), this.$refs.lakeSample.src);
      this.imageError = '';
      this.applyLook(this.looks.find((l) => l.id === this.look));
    },
    moveReference(i) {
      if (i > 0) this.references.splice(i - 1, 2, this.references[i], this.references[i - 1]);
    },
    removeReference(i) {
      this.references.splice(i, 1);
      this.imageError = '';
    },
    browseReferences() {
      this.$refs.imageFiles.click();
    },
    dropReferences(e) {
      this.importReferences(Array.from(e.dataTransfer.files));
    },
    readReferences(e) {
      const batch = Array.from(e.target.files);
      e.target.value = '';
      this.importReferences(batch);
    },
    async importReferences(files) {
      if (this.readingImage || this.rendering || !files.length) return;
      this.imageError = '';
      if (this.references.length + files.length > this.referenceLimit) {
        this.imageError = 'Choose no more than {count} images in total.';
        return;
      }
      const limit = input.maxFileMiB * 1024 ** 2;
      if (files.some((f) => !input.types.includes(f.type) || !f.size || f.size > limit)) {
        this.imageError = 'Use a PNG, JPEG or WebP file up to {size} MiB.';
        return;
      }
      this.readingImage = true;
      const batch = [];
      try {
        for (const f of files) {
          const url = await fileData(f);
          batch.push({ name: f.name, url, file: f });
          const img = new Image();
          img.src = url;
          await img.decode();
          if (
            img.naturalWidth > input.maxSourceSide ||
            img.naturalHeight > input.maxSourceSide ||
            img.naturalWidth * img.naturalHeight * 4 > input.maxDecodedMiB * 1024 ** 2
          ) {
            this.imageError = 'Image too large. Reduce its dimensions or use the sample.';
            break;
          }
        }
        if (!this.imageError) batch.forEach((ref) => this.addReference(ref.name, ref.url, ref.file));
      } catch {
        this.imageError = 'This image could not be read. Choose another file.';
      } finally {
        this.readingImage = false;
      }
    },
    get mediaResult() {
      return this.editingImage ? this.editedImage : this.generatedImage;
    },
    get resultTitle() {
      return this.mediaResult?.prompt || '';
    },
    get resultInfo() {
      const r = this.mediaResult;
      if (!r) return '';
      return (
        r.size.replace('x', ' × ') + ' · ' + this.tr('Seed') + ' ' + r.seed + ' · ' + this.tr('Steps') + ' ' + r.steps
      );
    },
    get pictureSource() {
      const r = this.mediaResult;
      return r && (this.editingImage && this.showBefore ? r.before : r.png);
    },
    get pictureDownload() {
      return this.mediaResult?.png || null;
    },
    get pngAvailable() {
      return !!this.pictureDownload && !(this.editingImage && this.showBefore);
    },
    editGenerated() {
      if (!this.generatedImage || this.rendering || this.readingImage || !this.referenceLimit) return;
      this.imageMode = 'edit';
      if (this.references.length >= this.referenceLimit) {
        this.imageError = 'Remove a reference before adding the generated image.';
        return;
      }
      const url = this.generatedImage.png || this.generatedImage.before;
      this.references.unshift({ id: ++this.refSerial, name: this.tr('Generated image'), url });
      this.imageError = '';
      this.applyLook(this.looks.find((l) => l.id === this.look));
      this.$nextTick(() => this.$refs.editDraft.focus());
    },

    canCancelMedia(k) {
      const job = (k === 'image' ? this.server.image_generation : this.server.audio_speech)?.job;
      return !this.cancelling[k] && (!!requests[k] || job?.state === 'running');
    },
    async cancelMedia(k) {
      if (!this.canCancelMedia(k)) return;
      this.cancelling[k] = true;
      if (requests[k]) {
        requests[k].abort();
        return;
      }
      const job = (k === 'image' ? this.server.image_generation : this.server.audio_speech).job;
      try {
        await api(url(k) + '/' + encodeURIComponent(job.id) + '/cancel', post());
      } catch (error) {
        this.cancelling[k] = false;
        this.report(error);
      } finally {
        this.reconnect();
      }
    },
    cancelScene() {
      return this.cancelMedia('image');
    },
    async renderScene() {
      if (!this.imageCanRun) return;
      const editing = this.editingImage,
        c = this.mediaActive.image,
        refs = editing ? [...this.references] : [];
      const prompt = editing ? this.editPrompt : this.imagePrompt;
      if (bytes(prompt) > input.promptBytes) {
        this.imageError = 'Shorten the prompt to {prompt} UTF-8 bytes.';
        return;
      }
      this.rendering = true;
      this.imageError = '';
      const { signal } = (requests.image = new AbortController());
      try {
        const params = {
          model: c.model,
          prompt,
          size: this.imageDimensions.join('x'),
          steps: +this.imageSteps,
          n: 1,
          output_format: 'png',
          response_format: 'b64_json',
        };
        if (this.imageSeed !== '') params.seed = seed(this.imageSeed);
        let options = post(params, signal);
        if (editing) {
          const body = new FormData();
          for (const [key, value] of Object.entries(params)) body.append(key, String(value));
          for (const ref of refs) {
            // connect-src self forbids fetching a generated data URL. Keep the
            // original PNG bytes instead of re-encoding it through a canvas.
            const blob =
              ref.file ||
              (ref.url.startsWith('data:image/png;base64,')
                ? new Blob([Uint8Array.from(atob(ref.url.split(',')[1]), (c) => c.charCodeAt(0))], {
                    type: 'image/png',
                  })
                : await (await checked(ref.url, { signal })).blob());
            body.append('image[]', blob, ref.name);
          }
          options = { method: 'POST', body, signal };
        }
        const r = await api('/v1/images/' + (editing ? 'edits' : 'generations'), options);
        const result = {
          ...params,
          ...r.clumsy,
          device: c.device,
          refs: refs.length,
          before: refs[0]?.url,
          png: 'data:image/png;base64,' + r.data[0].b64_json,
        };
        this.showBefore = false;
        if (editing) this.editedImage = result;
        else this.generatedImage = result;
        if (this.page === 'Images') this.$nextTick(() => this.$refs.pictureResult.scrollIntoView({ block: 'nearest' }));
        else this.toast('Image preview ready.');
      } catch (error) {
        this.imageError = error.name === 'AbortError' ? 'Cancellation requested.' : error.message;
      } finally {
        requests.image = null;
        this.rendering = false;
        this.reconnect();
      }
    },
    get speechRoles() {
      return this.discovery.families.filter((f) => f.tasks.includes('speech')).flatMap((f) => f.roles);
    },
    changeRole(role) {
      this.voiceForm.role = role;
      this.setMediaFields('speech', { source: '', adapter: null, designer_source: null });
    },
    useRole(role, source) {
      if (role.id === 'voice_design') {
        this.voiceForm.role = 'base';
        this.setMediaFields('speech', { designer_source: source, adapter: null });
      } else {
        const stock = role.id === 'custom_voice';
        this.voiceForm.role = stock ? 'stock' : 'base';
        this.setMediaFields('speech', stock ? { source, designer_source: null, adapter: null } : { source });
      }
    },
    speechTab: 'speak',
    speechLang: 'auto',
    speechSeed: '',
    speechError: '',
    voiceIdeas: data.voiceIdeas,
    speakerName: '',
    speakerId: '',
    typedSpeakerId: false,
    saveVoiceError: '',
    voiceLine: '',
    voiceInstructions: '',
    savedSpeakers: [],
    designedClip: null,
    spokenClip: null,
    refreshingVoices: false,
    voiceRefreshed: false,
    mediaAudioError: false,
    get speechLimits() {
      return {
        ...speech,
        characters:
          this.mediaActive.speech?.max_text_bytes ??
          this.schemas?.speech?.$defs.Settings.properties.max_text_bytes.maximum,
      };
    },
    get speechFamily() {
      return this.mediaName('speech');
    },
    get speechCapabilities() {
      return this.server.audio_speech?.capabilities || {};
    },
    get profileLabel() {
      return this.speechCapabilities.model_type || this.tr('No active profile');
    },
    get speechLanguages() {
      return this.speechCapabilities.languages || ['auto'];
    },
    get stockVoices() {
      return (this.speechCapabilities.voices || []).filter((id) => !this.savedSpeakers.some((v) => v.id === id));
    },
    get stockAvailable() {
      return this.stockVoices.length > 0;
    },
    get speakerDescription() {
      return this.selectedSpeaker?.description || this.selectedSpeaker?.reason || '';
    },
    speakerCompatible(v) {
      return !!v.compatible;
    },
    voiceCompatibility(v) {
      return v.error || v.reason || this.tr(v.compatible ? 'Compatible' : 'Unavailable');
    },
    get voiceStorage() {
      return !!this.server.audio_speech?.profile_directory;
    },
    get voiceSignature() {
      return JSON.stringify([
        this.mediaActive.speech,
        this.voiceInstructions,
        this.voiceLine,
        this.speechLang,
        this.speechSeed,
      ]);
    },
    get canSaveVoice() {
      return (
        this.connected && this.voiceStorage && !this.speechBusy && !this.staleVoice && !!this.designedClip?.previewId
      );
    },
    get canNameVoice() {
      return !!this.speakerName.trim() && !!this.speakerId.trim();
    },
    get clipMetadata() {
      const c = this.selectedClip;
      return c ? [c.model, c.language, c.seed, c.finish, 'WAV'].filter(Boolean).join(' · ') : '';
    },
    get speechModel() {
      return this.mediaActive.speech?.model;
    },
    get voiceClientID() {
      return this.voice;
    },
    get speechAPI() {
      return location.origin + '/v1';
    },
    get speechPayload() {
      return (
        'POST ' +
        this.speechAPI +
        '/audio/speech\nContent-Type: application/json\n\n' +
        jsonText({ model: this.speechModel, voice: this.voice, input: this.script, response_format: 'wav' })
      );
    },
    get voiceProgressLabel() {
      return this.cancelling.speech
        ? this.tr('Cancelling… waiting for cleanup')
        : this.server.audio_speech?.job?.phase || this.tr('Waiting for the speech worker…');
    },
    get speechHelp() {
      return this.mediaBusy ? this.tr('Wait for the current job to finish.') : this.profileLabel;
    },
    get speechRequestIssue() {
      if (!this.connected) return this.tr('Reconnect to run this operation.');
      if (!this.mediaActive.speech) return this.tr('Activate a speech profile above.');
      if (this.designing && bytes(this.voiceInstructions) > speech.instructionBytes)
        return this.tr('Maximum size') + ' · ' + speech.instructionBytes + ' B';
      if (this.designing && !this.speechCapabilities.voice_design)
        return this.tr('Use Base without an adapter and add VoiceDesign.');
      if (!this.designing && !this.stockVoices.includes(this.voice) && !this.selectedSpeaker?.compatible)
        return this.tr('Choose a compatible voice.');
      if (bytes(this.designing ? this.voiceLine : this.script) > this.speechLimits.characters)
        return this.tr('Maximum size') + ' · ' + this.speechLimits.characters + ' B';
      return '';
    },
    get designing() {
      return this.speechTab === 'design';
    },
    get selectedSpeaker() {
      return this.savedSpeakers.find((v) => v.id === this.voice);
    },
    speakerLabel(v) {
      return v.name + ' · ' + v.id;
    },
    pickValidVoice() {
      const compatible = this.selectedSpeaker
        ? this.speakerCompatible(this.selectedSpeaker)
        : this.stockAvailable && this.stockVoices.includes(this.voice);
      if (!compatible)
        this.voice = this.stockAvailable
          ? this.stockVoices[0]
          : this.savedSpeakers.find((v) => this.speakerCompatible(v))?.id || '';
    },
    selectSpeaker(v) {
      if (!this.speakerCompatible(v) || this.speaking) return;
      this.speechMode('speak');
      this.voice = v.id;
      this.$nextTick(() => this.$refs.speechInput.focus());
    },
    get speechCanRun() {
      return (
        !this.mediaBusy &&
        !this.speechRequestIssue &&
        (this.designing
          ? !!this.voiceInstructions.trim() && !!this.voiceLine.trim()
          : !!this.script.trim() && !!this.voice)
      );
    },
    get staleVoice() {
      return !!this.designedClip && this.designedClip.signature !== this.voiceSignature;
    },
    get selectedClip() {
      return this.designing ? this.designedClip : this.spokenClip;
    },
    get hasPlayback() {
      return !!this.selectedClip;
    },
    get clipLabel() {
      return this.designing ? this.tr('Voice preview') : this.spokenClip?.name || '';
    },
    get playbackLine() {
      return this.selectedClip?.line || '';
    },
    get playbackSource() {
      return this.selectedClip?.audio || null;
    },
    get playLabel() {
      return this.playing ? this.tr('Pause preview') : this.tr('Play preview');
    },
    get playTime() {
      return this.duration ? this.elapsed.toFixed(1) + ' / ' + this.duration.toFixed(1) + ' s' : '—';
    },
    get bars() {
      return this.selectedClip?.bars || [];
    },
    syncPlayer(event) {
      const element = event.currentTarget;
      if (Number.isFinite(element.duration)) this.duration = element.duration;
      this.elapsed = element.currentTime;
      this.playing = !element.paused;
      this.mediaAudioError = false;
    },
    pause() {
      this.$refs?.mediaAudio?.pause();
      this.playing = false;
    },
    play() {
      if (this.playing) {
        this.pause();
        return;
      }
      this.$refs?.mediaAudio?.play().catch(() => {
        this.mediaAudioError = true;
      });
    },
    resetPlayback() {
      this.pause();
      this.elapsed = 0;
      const player = this.$refs?.mediaAudio;
      if (player && player.readyState) player.currentTime = 0;
    },
    speechMode(kind) {
      if (this.speaking) return;
      this.resetPlayback();
      this.speechTab = kind;
      this.speechError = '';
      this.saveVoiceError = '';
    },
    renameVoice(event) {
      this.saveVoiceError = '';
      this.speakerName = event.target.value;
      if (!this.typedSpeakerId) {
        const slug = this.speakerName
          .toLowerCase()
          .trim()
          .replace(/[^a-z0-9]+/g, '-')
          .slice(0, speech.idLength)
          .replace(/^-|-$/g, '');
        this.speakerId = slug || (this.speakerName.trim() ? 'voice-' + (this.savedSpeakers.length + 1) : '');
      }
    },
    changeVoiceId(event) {
      this.saveVoiceError = '';
      this.speakerId = event.target.value;
      this.typedSpeakerId = !!this.speakerId;
    },

    async refreshVoices() {
      const ticket = ++voices;
      if (!this.mediaActive.speech) return;
      this.refreshingVoices = true;
      try {
        const { voices: list } = await api('/api/speech/voices');
        if (ticket !== voices || !this.mediaActive.speech) return;
        this.savedSpeakers = list;
        this.voiceRefreshed = true;
        this.pickValidVoice();
      } catch (error) {
        if (ticket === voices) this.speechError = error.message;
      } finally {
        this.refreshingVoices = false;
      }
    },
    releaseAudio() {
      this.resetPlayback();
      for (const key of ['designedClip', 'spokenClip']) {
        if (this[key]) URL.revokeObjectURL(this[key].audio);
        this[key] = null;
      }
    },
    cancelVoice() {
      return this.cancelMedia('speech');
    },
    async runSpeech() {
      if (!this.speechCanRun) return;
      const design = this.designing,
        key = design ? 'designedClip' : 'spokenClip',
        signature = this.voiceSignature;
      const input = design ? this.voiceLine : this.script,
        language = this.speechLang,
        model = this.speechModel,
        voice = this.voice;
      this.speechError = '';
      this.saveVoiceError = '';
      this.mediaAudioError = false;
      this.speaking = true;
      this.resetPlayback();
      const { signal } = (requests.speech = new AbortController());
      try {
        const controls = { language, seed: seed(this.speechSeed) };
        const response = design
          ? await checked(
              '/api/speech/design',
              post({ input, instructions: this.voiceInstructions, ...controls }, signal),
            )
          : await checked('/v1/audio/speech', {
              ...post({ input, model, voice, response_format: 'wav' }, signal),
              headers: { 'Content-Type': 'application/json', 'X-Clumsy-Options': JSON.stringify(controls) },
            });
        if (!response.headers.get('content-type')?.startsWith('audio/wav')) throw new Error('Expected WAV');
        const blob = await response.blob();
        if (!blob.size || blob.size > this.server.speech_output.max_bytes_per_response)
          throw new Error('Invalid WAV size');
        // Keep only the peaks, not another decoded copy of the entire WAV.
        const audio = await new OfflineAudioContext(1, 1, 24000).decodeAudioData(await blob.arrayBuffer());
        const samples = audio.getChannelData(0),
          step = Math.ceil(samples.length / 68);
        const bars = Array.from({ length: 68 }, (_, i) => {
          let peak = 0;
          for (const value of samples.subarray(i * step, (i + 1) * step)) peak = Math.max(peak, Math.abs(value));
          return { i, height: 'height:' + Math.min(40, 3 + peak * 37) + 'px' };
        });
        if (signature !== this.voiceSignature) throw new Error('The speech profile changed.');
        if (this[key]) URL.revokeObjectURL(this[key].audio);
        this[key] = {
          signature,
          line: input,
          model,
          name: voice,
          language,
          bars,
          audio: URL.createObjectURL(blob),
          previewId: response.headers.get('x-clumsy-preview-id'),
          seed: response.headers.get('x-clumsy-seed'),
          finish: response.headers.get('x-clumsy-finish-reason'),
        };
        if (this.page === 'Speech') this.$nextTick(() => this.$refs.voiceResult.scrollIntoView({ block: 'nearest' }));
      } catch (error) {
        this.speechError = error.name === 'AbortError' ? 'Cancellation requested.' : error.message;
      } finally {
        requests.speech = null;
        this.speaking = false;
        this.reconnect();
      }
    },
    async saveDesignedVoice() {
      if (!this.canNameVoice || !this.canSaveVoice) return;
      const id = this.speakerId.trim(),
        name = this.speakerName.trim(),
        clip = this.designedClip;
      if (bytes(name) > speech.nameBytes) {
        this.saveVoiceError = 'Shorten the voice name to {name} UTF-8 bytes.';
        return;
      }
      if (id.length > speech.idLength || !/^[a-z0-9]+(-[a-z0-9]+)*$/.test(id)) {
        this.saveVoiceError = 'Use lowercase letters, digits and single hyphens in the voice ID.';
        return;
      }
      this.speaking = true;
      this.saveVoiceError = '';
      const { signal } = (requests.speech = new AbortController());
      try {
        const saved = await api('/api/speech/voices', post({ id, name, preview_id: clip.previewId }, signal));
        clip.previewId = null;
        await this.refreshVoices();
        this.voice = saved.id;
        this.speechTab = 'speak';
        this.resetPlayback();
        this.typedSpeakerId = false;
        this.speakerName = '';
        this.speakerId = '';
        this.toast('Voice saved and selected.');
      } catch (error) {
        this.saveVoiceError = error.message;
      } finally {
        requests.speech = null;
        this.speaking = false;
        this.reconnect();
      }
    },
  };
};
