'use strict';

document.addEventListener('alpine:init', () => {
  const names = {
    connection: 'Server connection',
    createChat: 'New chat',
    deleteChat: 'Delete conversation',
    context: 'Conversation settings',
    artifact: 'Artifact preview',
    deleteArtifact: 'Remove artifact',
    appearance: 'Appearance',
    guide: 'Which model should I use?',
    picker: 'Choose a model',
    sources: 'Add a model',
    variants: 'Choose a GGUF version',
    local: 'Use a local model',
    hub: 'Download a model',
    review: 'Review model',
    info: 'Model details',
    remove: 'Remove from library?',
    progress: 'Model activity',
    history: 'Chat history',
    attach: 'Attach an image',
    reply: 'Reply settings',
    help: 'Help & shortcuts',
    settings: 'Settings',
  };
  const starters = [
    'Write a friendly payment reminder for invoice 1042, due last Friday.',
    'How do I calculate the percentage change from 120 to 150 in a spreadsheet?',
    'Turn these notes into a checklist: confirm budget, book venue, send invites.',
  ];
  Alpine.data('clumsy', () =>
    studioComponent({
      page: 'Chat',
      compact: false,
      mobile: false,
      drawer: false,
      modal: '',
      backTo: '',
      error: '',
      notice: '',
      announcement: '',
      query: '',
      path: '',
      filter: '',
      repository: { variants: [] },
      candidate: {},
      alias: '',
      device: 'auto',
      autoLoad: true,
      vision: false,
      library: [],
      loaded: null,
      imagePrompt: '',
      rendering: false,
      speaking: false,
      playing: false,
      elapsed: 0,
      duration: 0,
      metrics: false,
      enterSends: true,
      script: '',
      voice: '',
      init() {
        this.initLanguage();
        this.paintTheme();
        this.resize();
        this.connect();
      },
      destroy() {
        this.disconnect();
        this.releaseAudio();
      },
      resize() {
        this.mobile = window.innerWidth <= 760;
        if (!this.mobile) this.drawer = false;
        this.grow();
      },
      get shellClass() {
        return this.mobile ? (this.drawer ? 'nav-open' : '') : this.compact ? 'collapsed' : '';
      },
      get navHidden() {
        return this.mobile ? !this.drawer : this.compact;
      },
      toggleNav() {
        if (!this.mobile) this.compact = !this.compact;
        else {
          this.drawer = !this.drawer;
          this.$nextTick(() => (this.drawer ? this.$refs.closeNav : this.$refs.nav).focus());
        }
      },
      current(page) {
        return this.page === page ? 'page' : null;
      },
      navigate(page) {
        if (page === 'Fine-tune' && !this.trainingAvailable) return;
        this.close();
        this.drawer = false;
        this.page = page;
        if (page === 'Runtime') this.sampleDevice();
        if (page === 'Model library' && this.connected) this.refreshLibrary().catch((error) => this.report(error));
        if (page !== 'Speech') this.pause();
        this.$nextTick(() => {
          document.querySelector('main').focus({ preventScroll: true });
          document.querySelector('.work').scrollTop = 0;
          if (page === 'Chat') {
            this.grow();
            if (this.following) this.scroll();
          }
        });
      },
      keys(e) {
        if (this.modal || e.defaultPrevented || e.isComposing) return;
        if (this.drawer) {
          if (e.key === 'Escape') this.toggleNav();
          if (e.key === 'Tab') {
            const buttons = [...document.querySelectorAll('aside button')];
            if (e.shiftKey && e.target === buttons[0]) {
              e.preventDefault();
              buttons.at(-1).focus();
            } else if (!e.shiftKey && e.target === buttons.at(-1)) {
              e.preventDefault();
              buttons[0].focus();
            }
          }
          return;
        }
        if (e.key === 'Escape' && this.canStop) this.stop();
        if (e.shiftKey && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
          e.preventDefault();
          this.newChat();
          return;
        }
        if (/^(TEXTAREA|INPUT|SELECT)$/.test(e.target.tagName) || e.ctrlKey || e.altKey || e.metaKey) return;
        if (e.key === '?') {
          e.preventDefault();
          this.open('help');
        }
        if (e.key === '/' && this.page === 'Chat') {
          e.preventDefault();
          this.focusChat();
        }
      },
      get dialogTitle() {
        return this.libraryTitles[this.modal] || names[this.modal] || '';
      },
      open(type, back = '') {
        this.error = '';
        this.notice = '';
        this.modal = type;
        this.backTo = back;
        this.$nextTick(() => {
          const d = this.$refs.modal;
          if (!this.modal) return;
          if (!d.open) d.showModal();
          d.scrollTop = 0;
          const first = [...d.querySelectorAll('[data-focus]')].find((el) => el.offsetHeight);
          (first || d.querySelector('h2')).focus({ preventScroll: true });
        });
      },
      close() {
        if (this.modal === 'appearance') this.restoreAppearance();
        if (this.$refs.modal.open) this.$refs.modal.close();
        this.modal = '';
        this.backTo = '';
        this.error = '';
      },
      back() {
        this.open(this.backTo, this.backTo === 'variants' ? 'hub' : '');
      },
      outside(e) {
        const r = e.target.getBoundingClientRect();
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) this.close();
      },
      toast(text) {
        clearTimeout(this.toastTimer);
        this.notice = this.tr(text);
        this.toastTimer = setTimeout(() => {
          this.notice = '';
        }, 3500);
      },
      plCaption(d) {
        return d.title + (d.selector === 'cpu' ? '' : ' · ' + d.selector.split('(')[0].toUpperCase());
      },
      get dialogClass() {
        if (this.modal === 'appearance') return 'theme-dialog';
        if (this.modal === 'review') return 'model-dialog';
        return ['sourceLibrary', 'retainedReview', 'info', 'remove', 'bindAsset'].includes(this.modal) ? 'review-dialog' : '';
      },

      get chatSelectionHint() {
        return this.chatModels.some((m) => m.saved)
          ? 'Your files are on disk. Load a model to start chatting.'
          : 'Download a checkpoint to start chatting.';
      },
      openAdvanced() {
        if (!this.loaded) {
          this.open('picker', 'settings');
          return;
        }
        this.review(this.loaded);
        this.$nextTick(() => {
          this.$refs.advDetails.open = true;
          this.$refs.advDetails.querySelector('summary').focus();
        });
      },

      get searchTitle() {
        return this.query.trim() ? 'Search results' : 'Suggested for chat';
      },
      chooseSource(type) {
        this.query = '';
        this.path = '';
        this.open(type, ['sources', 'picker', 'guide'].includes(this.modal) ? this.modal : '');
      },
      get reviewState() {
        if (this.overrides.offline && !this.candidate.saved) return 'Offline';
        if (!this.candidate.saved) return 'Hugging Face · Download required';
        return this.candidate.origin === 'local' ? 'Local files · No copy needed' : 'Downloaded · On disk';
      },
      get reviewAction() {
        if (this.overrides.offline) return 'Load for chat';
        if (!this.candidate.saved) return this.autoLoad ? 'Download & load' : 'Download only';
        return this.reviewingActive ? 'Reload model' : 'Load for chat';
      },
      get percent() {
        return this.progress == null ? '—' : this.progress + '%';
      },
      get jobClass() {
        return this.interrupted ? 'warn' : this.onDisk ? 'ok' : '';
      },
      get jobName() {
        return this.job?.model?.name || '';
      },
      get activity() {
        return this.tr(this.jobTitle) + ' · ' + this.jobName + (this.isDownload ? ' · ' + this.percent : '');
      },
      ownsJob(m) {
        return !!m?.id && this.job?.model.id === m.id;
      },
      transferring(m) {
        return this.acquiring(m);
      },
      status(m) {
        if (this.acquiring(m)) return 'Downloading';
        if (this.isActive(m) && this.runtimeLocked) return this.rtLabel;
        if (this.attached(m)) return 'Attached';
        if (this.ownsJob(m)) return this.jobTitle;
        if (this.isActive(m)) return 'Ready to chat';
        if (!m.saved) return m.incomplete ? 'Download incomplete' : 'Download required';
        return m.origin === 'local' ? 'On disk' : 'Downloaded';
      },
      dotFor(m) {
        return this.isActive(m) || this.attached(m) ? 'led' : this.ownsJob(m) || !m.saved ? 'led amber' : 'led muted';
      },
      modelAction(m) {
        if (this.ownsJob(m) && !this.onDisk) return this.interrupted ? 'Resolve' : 'View progress';
        return this.isActive(m) ? 'Open chat' : m.saved ? 'Load' : 'Download';
      },
      useModel(m) {
        if (this.acquiring(m)) {
          this.showDownloads();
          return;
        }
        if (this.isExtra(m)) {
          this.attachExtra(m);
          return;
        }
        if (this.ownsJob(m) && !this.onDisk) {
          this.open('progress');
          return;
        }
        if (this.isActive(m)) {
          this.navigate('Chat');
          this.focusChat();
          return;
        }
        this.review(m, this.modal);
      },
      get modelLabel() {
        return this.job ? this.jobTitle : this.loaded?.name || 'No model loaded';
      },
      get compactModelLabel() {
        if (!this.mobile) return this.modelLabel;
        if (!this.job) return this.loaded?.name || 'No model';
        return this.isDownload ? this.percent : this.interrupted ? 'Needs help' : this.onDisk ? 'On disk' : 'Loading…';
      },
      get stateDot() {
        return !this.connected || this.runtimeLocked || this.job ? 'led amber' : this.loaded ? 'led' : 'led muted';
      },
      modelMenu() {
        this.open(this.job ? 'progress' : 'picker');
      },
      get detailStatus() {
        return this.tr(this.status(this.candidate)) + (this.isActive(this.candidate) ? ' · ' + this.deviceName : '');
      },
      get configureLabel() {
        return this.candidate.saved ? 'Load settings' : 'Download';
      },
      configure() {
        this.review(this.candidate, 'info');
        this.$refs.loadDetails.open = true;
      },
      // Chat: drafts belong to conversations, never to a model or page.
      get showMessages() {
        return this.active.messages.length > 0;
      },
      get readyText() {
        if (!this.connected || this.runtimeLocked) return this.rtLabel;
        return (this.loaded?.name || '') + ' · ' + this.tr('Ready to chat');
      },
      get footnote() {
        return 'Your conversations stay on this machine';
      },
      prefill(i) {
        this.active.draft = this.tr(starters[i]);
        this.focusChat();
      },
      get sendKey() {
        return this.enterSends ? 'Enter' : 'Ctrl + Enter';
      },
      get replyLabel() {
        return !this.toolPrefs.artifacts &&
          Object.entries(replyDefaults(this.active.settings?.max_output_tokens)).every(
            ([key, v]) => v === this.reply[key],
          )
          ? 'Reply settings'
          : 'Custom reply';
      },
      grow() {
        this.$nextTick(() => {
          const t = this.$refs.draft;
          if (!t || this.page !== 'Chat') return;
          t.style.height = 'auto';
          t.style.height = Math.min(t.scrollHeight, 150) + 'px';
        });
      },
      focusChat() {
        this.grow();
        this.$nextTick(() => this.$refs.draft.focus({ preventScroll: true }));
      },
      enter(e) {
        if (e.isComposing || e.shiftKey || (!this.enterSends && !e.ctrlKey && !e.metaKey)) return;
        e.preventDefault();
        if (!this.generating) this.send();
      },
      scroll() {
        this.$nextTick(() => {
          const log = this.$refs.log;
          log.scrollTop = log.scrollHeight;
        });
      },
      lastAnswer(i) {
        return i === this.active.messages.length - 1;
      },
      async copy(item) {
        try {
          await navigator.clipboard.writeText(item.text);
          this.toast('Answer copied.');
        } catch {
          this.toast('Select the reply text to copy it in this browser.');
        }
      },

      lit(bar) {
        return bar.i < (this.elapsed / this.duration) * this.bars.length ? 'lit' : '';
      },
    }),
  );
});
