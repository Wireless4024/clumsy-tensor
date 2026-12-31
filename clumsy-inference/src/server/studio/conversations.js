'use strict';

const sessionPath = (id) => '/api/sessions/' + encodeURIComponent(id);
const artifactPath = (id) => '/api/artifacts/' + encodeURIComponent(id);
const blankChat = () => ({ id: null, messages: [], artifacts: [], auto: true, draft: '', image: '', filename: '' });
const studioReplyLimit = 1024;
const replyDefaults = (tokens = studioReplyLimit) => ({ tokens: String(tokens), temp: '', topP: '', seed: '' });
const toolDefaults = () => ({ artifacts: false, limit: 2, resident: true });
function fileData(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}
function chatItem(item, id) {
  const message = { id, role: item.role || 'assistant', text: '', artifacts: [] };
  if (typeof item.content === 'string') message.text = item.content;
  else
    for (const part of item.content || []) {
      if (part.type === 'reasoning_text') message.reasoning = (message.reasoning || '') + part.text;
      if (['input_text', 'output_text'].includes(part.type)) message.text += part.text;
      if (part.type === 'input_image' && /^data:image\/(png|jpeg|webp);base64,/.test(part.image_url))
        message.image = part.image_url;
    }
  message.incomplete = item.type === 'reasoning' && item.status === 'incomplete';
  if (item.type === 'function_call') message.tools = [{ name: item.name, args: item.arguments, call: true }];
  if (['function_call_output', 'image_generation_call'].includes(item.type)) {
    let result;
    if (item.type === 'image_generation_call') result = { artifact: item.clumsy?.artifact, error: item.error };
    else {
      const text = Array.isArray(item.output) ? item.output.find((p) => p.type === 'input_text')?.text : item.output;
      try {
        result = JSON.parse(text);
      } catch {
        result = { error: { message: text } };
      }
    }
    if (result?.artifact) message.artifacts.push(result.artifact.id);
    message.tools = [
      {
        name: item.call_id || item.clumsy?.call_id,
        result: result?.artifact?.title,
        error: result?.error?.message || result?.error,
      },
    ];
  }
  return message;
}

const Conversations = () => {
  const drafts = new Map();
  let selection = 0,
    controller,
    restore = true,
    attachment = 0;
  const keep = (c) => ({ draft: c.draft, image: c.image, filename: c.filename });
  const persist = (id) => {
    try {
      if (id) localStorage.setItem('clumsy.session', id);
      else localStorage.removeItem('clumsy.session');
    } catch {}
  };
  return {
    active: blankChat(),
    unsent: [],
    reply: replyDefaults(),
    options: replyDefaults(),
    newInstructions: '',
    newAuto: true,
    selectedThread: null,
    selectedArtifact: null,
    artifactReturn: '',
    following: true,
    reading: false,
    replyPhase: '',
    toolOptions: toolDefaults(),
    toolPrefs: toolDefaults(),
    generating: false,
    compacting: false,
    refreshing: false,
    selecting: false,
    recovery: null,
    chatNote: '',
    get sessions() {
      return this.server.sessions || [];
    },
    get historyBusy() {
      return this.generating || this.compacting || this.selecting || !!this.active.interrupted;
    },
    get canStop() {
      return this.generating || this.compacting || !!this.active.externalBusy;
    },
    get hasDraft() {
      return !!(this.active.draft.trim() || this.active.image);
    },
    get canChat() {
      return (
        this.connected &&
        (this.server.ready || ['released', 'reloading', 'releasing', 'loading'].includes(this.residence))
      );
    },
    get capabilities() {
      return this.server.configuration?.capabilities;
    },
    get toolMax() {
      return this.capabilities?.tools?.max_tool_calls ?? 8;
    },
    get releaseReplay() {
      return !!this.capabilities?.tools?.residency?.release_replay;
    },
    get releaseHelp() {
      return this.releaseReplay
        ? this.tr('Turn this off to release the model, then resume and replay the conversation.')
        : this.capabilities?.tools?.residency?.reason || this.tr('Unavailable');
    },
    get toolReason() {
      if (this.active.image || this.active.image_input) return 'Tools are unavailable with an image attachment.';
      const tools = this.capabilities?.tools;
      return tools?.supported ? '' : tools?.reason || 'Load a model to enable tools.';
    },
    get currentToolsAllowed() {
      return !this.toolReason;
    },
    get supportsCompact() {
      return !!this.server.compaction?.supported;
    },
    get compactionReason() {
      if (!this.canChat) return 'Load an active chat model to compact context.';
      if (!this.supportsCompact) return this.server.compaction?.reason || 'Unavailable';
      if (this.active.image_input || this.active.tool_history)
        return 'Handover requires a text-only chat without tools.';
      if (this.historyBusy || this.active.externalBusy) return 'Wait for a committed response.';
      return this.active.messages.length ? '' : 'Complete a turn before compacting.';
    },
    get regenerateReason() {
      if (!this.active.regeneration?.supported) return this.active.regeneration?.reason || 'Unavailable';
      if (!this.connected || !(this.server.ready || this.residence === 'released')) return 'Load a model to regenerate a reply.';
      if (this.historyBusy || this.active.externalBusy || this.refreshing || this.recovery) return 'Wait for a committed response.';
      if (this.toolPrefs.artifacts) return 'Turn off artifact tools to regenerate a reply.';
      return '';
    },
    get chatLock() {
      if (!this.connected) return 'Reconnect to continue. Your draft is here.';
      if (this.generating) return this.replyPhase;
      if (this.compacting) return 'Compacting context…';
      if (this.active.externalBusy) return 'Another client is writing. Refresh conversations when it finishes.';
      if (this.active.interrupted)
        return 'The response was interrupted. Check the saved conversation before sending again.';
      if (this.reading || this.selecting) return 'Loading…';
      if (this.active.image_input || this.active.image) {
        if (!this.capabilities?.image_input?.supported) return this.attachHelp;
        if (this.active.image && (this.showMessages || this.active.summary))
          return 'Attach one PNG, JPEG or WebP to the first message in a new chat.';
      }
      if (this.active.tool_history && this.capabilities?.tools?.protocol !== 'qwen3_xml')
        return this.toolReason || 'Unavailable';
      if (this.toolPrefs.artifacts && this.toolReason) return this.toolReason;
      return '';
    },
    trackScroll() {
      const log = this.$refs.log;
      if (log.clientHeight) this.following = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    },
    chatTitle(c) {
      return c?.title || this.sessions.find((s) => s.id === c?.id)?.title || c?.draft || this.tr('New chat');
    },
    sessionLine(c) {
      return [
        c.id,
        this.tr(c.busy || c.externalBusy ? 'Busy' : c.id ? 'Saved' : 'Draft'),
        c.id === this.active.id ? this.tr('Selected') : '',
      ]
        .filter(Boolean)
        .join(' · ');
    },
    get selectedTitle() {
      return this.chatTitle(this.selectedThread);
    },
    newChat() {
      this.newInstructions = '';
      this.newAuto = this.supportsCompact;
      this.open('createChat', this.modal === 'history' ? 'history' : '');
    },
    async createChat() {
      if (this.historyBusy) return;
      this.selecting = true;
      ++selection;
      try {
        const c = await api(
          '/api/sessions',
          post({ instructions: this.newInstructions, auto_compact: this.newAuto, max_output_tokens: studioReplyLimit }),
        );
        this.adopt(c);
        this.navigate('Chat');
        this.focusChat();
        this.reconnect();
      } catch (error) {
        this.report(error);
      } finally {
        this.selecting = false;
      }
    },
    parkDraft() {
      if (!this.hasDraft) return;
      // A first message has no server session to return to in History yet.
      if (this.active.id) drafts.set(this.active.id, keep(this.active));
      else this.unsent.push(keep(this.active));
    },
    resumeDraft(index) {
      if (this.historyBusy) return;
      const [draft] = this.unsent.splice(index, 1);
      this.parkDraft();
      this.forgetChat(draft);
      this.navigate('Chat');
      this.focusChat();
    },
    adopt(c) {
      const changed = this.active.id !== c.id;
      if (changed) {
        ++attachment;
        this.reading = false;
        this.following = true;
        this.chatNote = '';
        this.recovery = null;
        this.parkDraft();
        this.active = { ...blankChat(), ...drafts.get(c.id) };
        drafts.delete(c.id);
        this.reply = replyDefaults(c.settings.max_output_tokens);
        this.toolPrefs = toolDefaults();
        persist(c.id);
      }
      const previous = this.active;
      const messages = c.messages.map((item, i) => chatItem(item, c.id + ':' + i));
      this.active = {
        ...previous,
        ...c,
        messages,
        auto: c.settings.auto_compact,
        system: c.settings.instructions,
        truncated: c.summary_truncated,
        externalBusy: !!c.busy,
        interrupted: false,
      };
      if (this.recovery && !c.busy && c.revision >= this.recovery.revision) {
        if (c.revision === this.recovery.revision) {
          if (!this.hasDraft) this.restoreRequest();
          else this.active.reconciled = true;
        } else this.recovery = null;
      }
      if (this.following) this.scroll();
    },
    async selectChat(c) {
      if (this.historyBusy) return;
      this.selecting = true;
      ++selection;
      try {
        this.adopt(await api(sessionPath(c.id)));
        this.navigate('Chat');
        this.focusChat();
      } catch (error) {
        this.report(error);
      } finally {
        this.selecting = false;
      }
    },
    forgetChat(draft = keep(this.active)) {
      persist(null);
      ++selection;
      ++attachment;
      this.reading = false;
      this.active = { ...blankChat(), ...draft };
      this.reply = replyDefaults();
      this.toolPrefs = toolDefaults();
      this.recovery = null;
      this.chatNote = '';
    },
    askDelete(c) {
      this.selectedThread = c;
      this.open('deleteChat', 'history');
    },
    async deleteThread() {
      if (this.historyBusy) return;
      const id = this.selectedThread.id;
      this.selecting = true;
      ++selection;
      try {
        await api(sessionPath(id), { method: 'DELETE' });
        drafts.delete(id);
        if (this.active.id === id) this.forgetChat();
        this.open('history');
        this.reconnect();
      } catch (error) {
        this.report(error);
      } finally {
        this.selecting = false;
      }
    },
    refreshClients() {
      return this.reconnect();
    },
    async observeSession(s) {
      if (this.selecting || this.generating || this.compacting) return;
      let id = this.active.id;
      if (restore) {
        restore = false;
        try {
          id ||= localStorage.getItem('clumsy.session');
        } catch {}
      }
      if (!id) return;
      const entry = s.sessions.find((c) => c.id === id);
      if (!entry) {
        if (this.active.id) this.forgetChat();
        return;
      }
      if (
        this.active.interrupted ||
        (this.recovery && !entry.busy) ||
        entry.revision !== this.active.revision ||
        !!entry.busy !== this.active.externalBusy ||
        s.artifacts_revision !== this.active.artifacts_revision
      )
        await this.reconcile(id);
    },
    async reconcile(id) {
      if (typeof id !== 'string') id = this.active.id;
      if (!id) return;
      const ticket = ++selection;
      this.refreshing = true;
      try {
        const c = await api(sessionPath(id));
        if (ticket === selection) this.adopt(c);
      } catch (error) {
        if (ticket === selection) this.report(error);
      } finally {
        this.refreshing = false;
      }
    },
    async compactNow() {
      if (this.compactionReason) return;
      ++selection;
      this.compacting = true;
      controller = new AbortController();
      this.close();
      try {
        const { compaction: r } = await api(sessionPath(this.active.id) + '/compact', post({}, controller.signal));
        this.chatNote = `${r.before_tokens} → ${r.after_tokens} · ${this.tr('Cached tokens')} ${r.cached_input_tokens}`;
      } catch (error) {
        this.report(error);
      } finally {
        controller = null;
        await this.reconcile();
        this.compacting = false;
        this.reconnect();
      }
    },
    get contextSummary() {
      return this.active.summary || this.tr('No handover summary yet.');
    },
    get contextCount() {
      return this.active.compactions || 0;
    },
    get allArtifacts() {
      return this.active.artifacts.map((a) => ({
        ...a,
        name: a.title || a.id,
        kind: a.media_type === 'image/png' ? 'image' : 'text',
      }));
    },
    messageArtifacts(item) {
      return this.allArtifacts.filter((a) => item.artifacts?.includes(a.id));
    },
    artifact(a, from = '') {
      this.selectedArtifact = { ...a };
      this.artifactReturn = from;
      this.open('artifact', from);
      this.retryArtifact();
    },
    get artifactView() {
      return this.selectedArtifact || {};
    },
    get artifactURL() {
      const a = this.selectedArtifact;
      if (!a || a.failed || a.pending) return null;
      return a.kind === 'image' ? a.url : 'data:text/plain;charset=utf-8,' + encodeURIComponent(a.text || '');
    },
    async retryArtifact() {
      const a = this.selectedArtifact;
      a.pending = true;
      try {
        if (a.kind === 'image') a.url = artifactPath(a.id) + '/content';
        else a.text = (await api(artifactPath(a.id))).text;
        a.failed = false;
      } catch {
        a.failed = true;
      } finally {
        a.pending = false;
      }
    },
    removeArtifact() {
      return this.action(async () => {
        await api(artifactPath(this.selectedArtifact.id), { method: 'DELETE' });
        this.open('context');
        await this.reconcile();
      });
    },
    replyOptions() {
      this.options = { ...this.reply };
      this.toolOptions = { ...this.toolPrefs, artifacts: this.currentToolsAllowed && this.toolPrefs.artifacts };
      this.open('reply');
    },
    replySlider(input, key, value) {
      const current = value === '' ? this.server.configuration?.effective?.generation?.[key] : value;
      Object.assign(input, samplingRanges[key], { value: current ?? '' });
    },
    resetOptions() {
      this.options = replyDefaults(this.active.settings?.max_output_tokens);
      this.toolOptions = toolDefaults();
    },
    applyReply() {
      if (this.options.topP !== '' && +this.options.topP <= 0) {
        this.error = 'Top p must be greater than zero.';
        return;
      }
      this.reply = { ...this.options };
      this.toolPrefs = { ...this.toolOptions };
      this.close();
      this.focusChat();
    },
    get attachHelp() {
      if (this.toolPrefs.artifacts || this.active.tool_history)
        return 'Tools are unavailable with an image attachment.';
      const c = this.capabilities?.image_input;
      return c?.supported
        ? 'Attach one PNG, JPEG or WebP to the first message in a new chat.'
        : c?.reason || 'Load a model with image input.';
    },
    get attachButton() {
      return !this.loaded ? 'Choose model' : !this.capabilities?.image_input?.supported ? 'Load settings' : 'New chat';
    },
    attachAction() {
      if (!this.loaded) this.modelMenu();
      else if (!this.capabilities?.image_input?.supported) this.review(this.loaded);
      else this.newChat();
    },
    pickImage() {
      if (
        !this.capabilities?.image_input?.supported ||
        this.showMessages ||
        this.active.summary ||
        this.toolPrefs.artifacts
      )
        this.open('attach');
      else this.$refs.file.click();
    },
    async attach(event) {
      const file = event.target.files[0];
      event.target.value = '';
      if (!file) return;
      const c = this.capabilities?.image_input;
      if (!c?.supported || !c.formats.includes(file.type)) return this.toast('Choose a PNG, JPEG or WebP.');
      if (!file.size || file.size > c.max_encoded_bytes)
        return this.toast(this.tr('Maximum size') + ' · ' + this.libBytes(c.max_encoded_bytes));
      const ticket = ++attachment,
        instance = this.server.instance_id;
      this.reading = true;
      try {
        const image = await fileData(file);
        if (ticket === attachment && instance === this.server.instance_id) {
          this.active.image = image;
          this.active.filename = file.name;
          this.focusChat();
        }
      } catch (error) {
        this.report(error);
      } finally {
        if (ticket === attachment) this.reading = false;
      }
    },
    clearImage() {
      ++attachment;
      this.reading = false;
      this.active.image = '';
      this.active.filename = '';
    },
    restoreRequest() {
      if (this.recovery && !this.hasDraft) {
        Object.assign(this.active, this.recovery.draft);
        this.active.reconciled = false;
        this.recovery = null;
        this.grow();
      }
    },
    get sendLabel() {
      return this.chatLock || (this.canChat ? 'Send message' : 'Choose a model to send');
    },
    async stop() {
      // Disconnect only our own request. An unqualified session cancel could
      // hit a different writer after a stale revision or a just-finished turn.
      if (controller) return controller.abort();
      if (!this.active.id || !this.active.externalBusy) return;
      try {
        await api(sessionPath(this.active.id) + '/cancel', post());
      } catch (error) {
        this.report(error);
      }
    },
    regenerate() {
      if (!this.regenerateReason) return this.submitReply(true);
    },
    send() {
      if (!this.hasDraft || this.chatLock) return;
      if (!this.canChat) {
        this.modelMenu();
        return;
      }
      return this.submitReply(false);
    },
    async submitReply(regenerate) {
      const draft = regenerate ? null : keep(this.active),
        options = this.reply,
        tools = this.toolPrefs;
      const body = {
        stream: !regenerate,
        max_output_tokens: Number(options.tokens || this.active.settings?.max_output_tokens || studioReplyLimit),
        tools: [],
      };
      for (const [key, field] of [
        ['temperature', 'temp'],
        ['top_p', 'topP'],
        ['seed', 'seed'],
      ])
        if (options[field] !== '') body[key] = Number(options[field]);
      if (tools.artifacts)
        Object.assign(body, {
          tools: [{ type: 'text_artifact' }],
          max_tool_calls: tools.limit,
          tool_residency: tools.resident || !this.releaseReplay ? 'resident' : 'release_replay',
        });
      ++selection;
      this.generating = true;
      this.replyPhase = 'Waiting for a reply…';
      this.chatNote = '';
      this.following = true;
      controller = new AbortController();
      let complete = false,
        metrics,
        finish;
      try {
        if (!this.active.id) {
          const session = await api(
            '/api/sessions',
            post({ max_output_tokens: studioReplyLimit, auto_compact: this.active.auto }, controller.signal),
          );
          Object.assign(this.active, session);
          persist(session.id);
        }
        const c = this.active;
        const url = sessionPath(c.id) + '/responses';
        if (regenerate) {
          // Keep the saved reply visible until the server publishes its replacement.
          body.regenerate_revision = c.revision;
          const result = await api(url, post(body, controller.signal));
          complete = true;
          finish = result.incomplete_details?.reason;
          metrics = result.clumsy.metrics;
          return;
        }
        body.input = draft.image
          ? [
              ...(draft.draft ? [{ type: 'input_text', text: draft.draft }] : []),
              { type: 'input_image', image_url: draft.image },
            ]
          : draft.draft;
        this.recovery = { draft, revision: c.revision };
        c.draft = '';
        this.clearImage();
        this.grow();
        c.messages.push(chatItem({ role: 'user', content: body.input }, 'outgoing'));
        this.scroll();
        const response = await checked(url, post(body, controller.signal));
        const items = new Map();
        await readEvents(response, (event) => {
          const put = (id, value) => {
            if (!items.has(id)) items.set(id, c.messages.length);
            const index = items.get(id);
            c.messages[index] = value;
            return c.messages[index];
          };
          if (event.type === 'response.output_text.delta') {
            const id = event.item_id;
            const msg = items.has(id)
              ? c.messages[items.get(id)]
              : put(id, { id, role: 'assistant', text: '', typing: true, name: this.server.model });
            msg.text += event.delta;
          } else if (event.type === 'response.output_item.done') {
            const item = event.item;
            put(item.id, chatItem(item, item.id));
          } else if (event.type === 'clumsy.phase') this.replyPhase = event.phase.replaceAll('_', ' ');
          else if (event.type === 'clumsy.metrics') metrics = event.metrics;
          else if (['error', 'response.failed'].includes(event.type))
            throw new Error(event.message || event.response?.error?.message || 'Generation failed');
          else if (['response.completed', 'response.incomplete'].includes(event.type)) {
            complete = true;
            finish = event.response.incomplete_details?.reason;
            for (const item of event.response.output) put(item.id, chatItem(item, item.id));
          }
          if (this.following) this.scroll();
        });
        if (!complete) throw new Error('Interrupted response');
      } catch (error) {
        this.chatNote = error.name === 'AbortError' ? 'Stopped' : error.message;
      } finally {
        controller = null;
        if (complete) {
          this.recovery = null;
          this.reply = replyDefaults(this.active.settings?.max_output_tokens);
          this.toolPrefs = toolDefaults();
        }
        // Do not offer a retry until the server has settled the turn. A lost
        // completion frame is not evidence of an uncommitted request.
        if (this.active.id) {
          this.active.interrupted = true;
          await this.reconcile();
        }
        const last = this.active.messages.at(-1);
        if (complete && last && (!regenerate || this.active.revision === body.regenerate_revision + 1)) {
          last.name = this.server.model;
          last.finish = finish;
          last.metrics = metrics
            ? `${metrics.output_tokens} · ${metrics.decode_tokens_per_second?.toFixed(1) ?? '—'} tok/s`
            : '';
        }
        this.generating = false;
        this.reconnect();
      }
    },
  };
};
async function readEvents(response, receive) {
  const reader = response.body.getReader(),
    decoder = new TextDecoder();
  let pending = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      let boundary;
      while ((boundary = pending.indexOf('\n\n')) >= 0) {
        const frame = pending.slice(0, boundary);
        pending = pending.slice(boundary + 2);
        const data = frame
          .split('\n')
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
          .join('\n');
        if (data) receive(JSON.parse(data));
      }
      if (done) break;
    }
    if (pending.trim()) throw new Error('The event stream ended in an incomplete frame.');
  } finally {
    reader.releaseLock();
  }
}
