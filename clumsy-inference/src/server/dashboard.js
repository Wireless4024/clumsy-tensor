"use strict";
const $ = id => document.getElementById(id);
let state = null, selected = null, current = null, active = null, controller = null;
let connected = false;
let sessionSignature = "", observedRevision = null;
let selectionVersion = 0, selecting = false, loadError = null;
let attachment = null, attachmentRead = null, attachmentVersion = 0, promptVersion = 0, draftRecovery = null;
let chatFollowing = true, chatScrollPending = false;
const imageFormats = ["image/png", "image/jpeg", "image/webp"];
const bytes = value => value == null ? "—" : value >= 1073741824 ? `${(value / 1073741824).toFixed(2)} GiB` : value >= 1048576 ? `${(value / 1048576).toFixed(1)} MiB` : `${Number(value).toLocaleString()} B`;
const duration = ms => ms == null ? "—" : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
const number = value => value == null ? "—" : Number(value).toLocaleString();
function scrollChatToEnd() {
  const chat = $("chat");
  // A hidden playground has no scroll extent. Apply its requested scroll when
  // layout returns, without moving a conversation merely because tabs changed.
  chatScrollPending = !chat.clientHeight;
  if (!chatScrollPending) chat.scrollTop = chat.scrollHeight;
}
function appendTextDelta(content, delta) {
  const chat = $("chat"), atBottom = chat.clientHeight ? chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80 : chatFollowing;
  content.textContent += delta;
  if (atBottom) scrollChatToEnd();
}
$("chat").addEventListener("scroll", () => {
  const chat = $("chat");
  if (chat.clientHeight) chatFollowing = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
});
new ResizeObserver(() => {
  if (chatScrollPending && $("chat").clientHeight) scrollChatToEnd();
}).observe($("chat"));
function notice(text = "") { $("notice").textContent = text; $("notice").hidden = !text; }
async function api(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options, headers: { "Content-Type": "application/json", ...options.headers } });
  const value = await response.json();
  if (!response.ok) {
    const error = new Error(value.error?.message || `HTTP ${response.status}`);
    error.status = response.status; error.code = value.error?.code; error.param = value.error?.param;
    error.retry_after_seconds = value.error?.retry_after_seconds || Number(response.headers.get("Retry-After")) || undefined;
    throw error;
  }
  return value;
}
function hasImage(session = current) {
  return Boolean(session?.messages?.some(item => Array.isArray(item.content) && item.content.some(part => part.type === "input_image")));
}
function imageCapability() { return state?.configuration?.capabilities?.image_input; }
function hasTools() { return Boolean(current?.tool_history || current?.messages?.some(item => item.type === "function_call")); }
function canRequestText() { return connected && Boolean(state?.ready || ["loading", "releasing", "released", "reloading"].includes(state?.state)); }
function toolUnavailable(history = false) {
  if (!canRequestText()) return "Load a compatible model to create text artifacts.";
  const capability = state.configuration?.capabilities?.tools;
  if (history ? capability?.protocol !== "qwen3_xml" : !capability?.supported) return capability?.reason || "The loaded model cannot use this tool protocol.";
  if (hasImage() || attachment || attachmentRead) return "Text artifacts are available in text-only conversations.";
  return "";
}
function imageUnavailable() {
  if (!canRequestText()) return "Load a model with image input to attach an image.";
  const capability = imageCapability();
  return capability?.supported ? "" : capability?.reason || "Image input is unavailable for the loaded model.";
}
function attachmentUnavailable() {
  if ($("allow-artifacts").checked || hasTools()) return "Use a text-only conversation for tool calls.";
  const reason = imageUnavailable();
  if (reason) return reason;
  if (current?.messages?.length || current?.summary) return hasImage()
    ? "Ask a follow-up about this image, or start a new conversation to attach another."
    : "An image can be attached to the first message of a new conversation.";
  return "";
}
function renderAttachment() {
  const value = attachmentRead || attachment;
  $("image-preview").hidden = !value;
  $("image-thumbnail").hidden = !attachment;
  if (attachment) $("image-thumbnail").src = attachment.url;
  else $("image-thumbnail").removeAttribute("src");
  $("image-name").textContent = value?.name || "";
  $("image-name").title = value?.name || "";
  $("image-size").textContent = value ? attachmentRead ? "Reading image…" : bytes(value.size) : "";
}
function setAttachment(value = null) {
  ++attachmentVersion;
  const reading = attachmentRead; attachmentRead = null;
  if (reading) reading.reader.abort();
  attachment = value; $("image-file").value = "";
  renderAttachment(); controls();
}
function restoreDraft(draft) {
  if (promptVersion === draft.promptVersion && !$("prompt").value) $("prompt").value = draft.text;
  if (draft.image && attachmentVersion === draft.attachmentVersion && !attachment) setAttachment(draft.image);
}
function recoverDraft(session) {
  const draft = draftRecovery;
  // A lost response can race a committed turn. Wait for ownership to settle
  // before making its attachment available to submit again.
  if (!draft || session.id !== draft.session || session.busy || session.revision < draft.revision) return;
  draftRecovery = null;
  if (session.revision === draft.revision && (!draft.image || !hasImage(session))) restoreDraft(draft);
}
function readAttachment(file) {
  if (!file || active || selecting || current?.busy || draftRecovery) return;
  const reason = attachmentUnavailable();
  if (reason) return notice(reason);
  const capability = imageCapability();
  const type = file.type || ({ png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp" })[file.name.split(".").pop().toLowerCase()];
  if (!imageFormats.includes(type) || !capability.formats.includes(type)) return notice("Choose a PNG, JPEG or WebP image.");
  if (!file.size || file.size > capability.max_encoded_bytes) return notice(`Choose an image up to ${bytes(capability.max_encoded_bytes)}.`);
  setAttachment();
  const version = attachmentVersion, session = selected, instance = state.instance_id, reader = new FileReader();
  attachmentRead = { reader, name: file.name, size: file.size }; renderAttachment(); controls(); notice();
  const currentRead = () => version === attachmentVersion && session === selected && instance === state?.instance_id;
  reader.onload = () => {
    if (!currentRead()) return;
    attachmentRead = null;
    const reason = attachmentUnavailable();
    const result = reader.result;
    if (reason) notice(reason);
    else if (typeof result !== "string" || !result.includes(";base64,")) notice("The image could not be read. Choose it again.");
    else attachment = { name: file.name, size: file.size, type, url: `data:${type};base64,${result.slice(result.indexOf(";base64,") + 8)}` };
    renderAttachment(); controls();
  };
  reader.onerror = () => {
    if (!currentRead()) return;
    attachmentRead = null; renderAttachment(); controls(); notice("The image could not be read. Choose it again.");
  };
  try { reader.readAsDataURL(file); } catch (_) { reader.onerror(); }
}
function message(role, value, partial = false) {
  $("empty")?.remove();
  const article = document.createElement("article"); article.className = `message ${role}${partial ? " partial" : ""}`;
  const label = document.createElement("div"); label.className = "message-role"; label.textContent = role === "user" ? "You" : "Assistant";
  const content = document.createElement("div"); content.className = "message-text";
  if (typeof value === "string") content.textContent = value;
  else if (Array.isArray(value)) {
    content.classList.add("message-parts");
    for (const part of value) {
      if (part.type === "input_text" || part.type === "output_text") {
        const text = document.createElement("span"); text.className = "message-part-text"; text.textContent = part.text; content.append(text);
      } else if (part.type === "input_image" && /^data:image\/(?:png|jpeg|webp);base64,/.test(part.image_url)) {
        const image = document.createElement("img"); image.className = "message-image"; image.alt = "Attached image"; image.src = part.image_url; content.append(image);
      }
    }
  }
  article.append(label, content); $("chat").append(article); scrollChatToEnd();
  return { article, content };
}
function controls() {
  const busy = Boolean(active || selecting || current?.busy);
  const toolReason = toolUnavailable();
  if (toolReason) $("allow-artifacts").checked = false;
  const imageReason = attachmentUnavailable();
  const unsupportedHistory = (hasImage() && imageUnavailable()) || (hasTools() && toolUnavailable(true));
  $("send").disabled = !canRequestText() || busy || Boolean(attachmentRead || draftRecovery || unsupportedHistory || (attachment && imageReason));
  const sendReason = unsupportedHistory || (attachment && imageReason) || (draftRecovery ? "Checking whether the previous turn was saved."
    : !connected ? "Reconnecting to the server. Your message is kept."
    : !canRequestText() ? "Choose and load a chat model to send a message."
    : attachmentRead ? "Reading the attached image…"
    : busy ? "A response is in progress. Stop it or wait before sending another message."
    : state?.state === "released" ? "Sending a message resumes the text model. Reloading may take a moment."
    : ["loading", "reloading", "releasing"].includes(state?.state) ? "The model is preparing. Your message will wait until it is ready."
    : state?.scheduler?.active ? "Another request is running. Your message may need to wait for the device." : "");
  $("send").title = sendReason;
  if ($("chat-action-reason")) { $("chat-action-reason").textContent = sendReason; $("chat-action-reason").hidden = !sendReason; }
  $("allow-artifacts").disabled = !canRequestText() || busy || Boolean(toolReason);
  $("tool-limit").disabled = !canRequestText() || busy || Boolean(toolReason) || !$("allow-artifacts").checked;
  const residency = state?.configuration?.capabilities?.tools?.residency;
  if (!$("allow-artifacts").checked || !residency?.release_replay) $("release-model").checked = false;
  $("release-model").disabled = $("tool-limit").disabled || !residency?.release_replay;
  $("release-model").title = residency?.release_replay ? "Reloads the model and replays the conversation after each tool." : residency?.reason || "Release and replay is unavailable for this model.";
  $("tool-support").textContent = toolReason || "Plain text up to 16 KiB · Calls share the reply’s output budget";
  $("stop").hidden = !busy;
  $("compact").disabled = !canRequestText() || !state?.compaction?.supported || busy || Boolean(draftRecovery) || hasImage() || hasTools() || !current?.messages?.length;
  $("compact").title = hasTools() ? "Tool history is retained without compaction." : hasImage() ? "Image conversations do not support compaction." : state?.compaction?.reason || "Create a handover for the next context";
  $("new-session").disabled = Boolean(active || draftRecovery);
  $("attach-image").disabled = $("image-file").disabled = busy || Boolean(attachmentRead || draftRecovery || imageReason);
  $("attach-image").title = imageReason;
  $("image-file").accept = (imageCapability()?.formats || imageFormats).filter(type => imageFormats.includes(type)).join(",");
  $("remove-image").disabled = busy || Boolean(draftRecovery);
  $("image-support").textContent = imageReason || `PNG, JPEG or WebP · Up to ${bytes(imageCapability().max_encoded_bytes)} · First message only`;
  $("session-caption").textContent = selected || "New conversation";
  $("session-caption").title = selected || "";
  $("auto-label").textContent = hasTools() ? "Tool history · handover unavailable" : hasImage() ? "Image conversation · handover unavailable" : state?.compaction && !state.compaction.supported ? "Compaction unsupported for this context" : (current?.settings?.auto_compact ?? state?.compaction?.supported) ? "Automatic handover on" : "Automatic handover off";
  $("auto-label").title = hasTools() ? "Tool history is retained without compaction." : hasImage() ? "Image conversations do not support compaction." : state?.compaction?.reason || "";
  $("auto-compact").disabled = !state?.compaction?.supported;
  $("auto-compact").title = state?.compaction?.reason || (state?.compaction ? "Compact automatically before the context fills" : "Compaction support is determined after model loading");
  if (state?.compaction && !state.compaction.supported) $("auto-compact").checked = false;
  if (state) listSessions(state.sessions);
}
function showHandover() {
  $("handover").replaceChildren(); $("handover").hidden = !current?.summary;
  if (!current?.summary) return;
  const details = document.createElement("details"), title = document.createElement("summary"), text = document.createElement("p");
  title.textContent = `Context compacted · ${current.compactions} handover${current.compactions === 1 ? "" : "s"}${current.summary_truncated ? " · summary hit its token limit" : ""} · view lossy summary`;
  text.textContent = current.summary; details.append(title, text); $("handover").append(details);
}
function artifactCard(parent, artifact, removable = false) {
  const card = document.createElement("div"); card.className = "artifact-card"; card.dataset.artifactId = artifact.id;
  const image = artifact.media_type === "image/png", contentUrl = `/api/artifacts/${encodeURIComponent(artifact.id)}/content`;
  const title = document.createElement("strong"); title.textContent = artifact.title || (image ? "Generated image" : artifact.id);
  const text = document.createElement(image ? "img" : "pre"); text.hidden = image || typeof artifact.text !== "string";
  if (image) {
    text.className = "message-image"; text.alt = title.textContent;
    text.addEventListener("error", () => notice("Image artifact could not be loaded."));
  } else text.textContent = artifact.text || "";
  let loaded = artifact;
  const load = async () => {
    if (image) { text.src = contentUrl; text.hidden = false; return loaded; }
    if (typeof loaded.text !== "string") loaded = await api(`/api/artifacts/${encodeURIComponent(artifact.id)}`);
    text.textContent = loaded.text; text.hidden = false; return loaded;
  };
  const open = document.createElement("button"); open.type = "button"; open.className = "button subtle"; open.textContent = image ? "View image" : "View text";
  open.addEventListener("click", () => load().catch(error => notice(error.message)));
  const download = document.createElement("button"); download.type = "button"; download.className = "button subtle"; download.textContent = "Download";
  download.addEventListener("click", async () => {
    try {
      let blob;
      if (image) {
        const response = await fetch(contentUrl, { cache:"no-store" });
        if (!response.ok) { const value = await response.json(); throw new Error(value.error?.message || `HTTP ${response.status}`); }
        blob = await response.blob();
      } else { const value = await load(); blob = new Blob([value.text], { type:"text/plain;charset=utf-8" }); }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a"); link.href = url; link.download = `${artifact.id}.${image ? "png" : "txt"}`; document.body.append(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (error) { notice(error.message); }
  });
  card.append(title, open, download, text);
  if (removable) {
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "button subtle"; remove.textContent = "Remove from store";
    remove.addEventListener("click", async () => { try {
      await api(`/api/artifacts/${encodeURIComponent(artifact.id)}`, { method:"DELETE" });
      if (selected) await selectSession(selected, false, true);
    } catch (error) { notice(error.message); } });
    card.append(remove);
  }
  parent.append(card);
  if (image && !removable) load().catch(error => notice(error.message));
}
function showArtifacts() {
  $("artifact-list").replaceChildren(); $("artifacts").hidden = !current?.artifacts?.length;
  for (const artifact of current?.artifacts || []) artifactCard($("artifact-list"), artifact, true);
}
function renderItem(item, published = false) {
  if (!item.type || item.type === "message") return message(item.role, item.content);
  if (item.type === "reasoning") {
    const rendered = message("reasoning", (item.content || []).filter(part => part.type === "reasoning_text").map(part => part.text).join(""));
    rendered.article.querySelector(".message-role").textContent = item.status === "incomplete" ? "Reasoning · incomplete" : "Reasoning";
    return rendered;
  }
  const article = document.createElement("article"); article.className = "message tool";
  const label = document.createElement("div"); label.className = "message-role";
  if (item.type === "function_call") {
    label.textContent = `Tool call · ${item.name}`;
    const text = document.createElement("div"); text.className = "message-text";
    try { text.textContent = JSON.parse(item.arguments).title || item.name; } catch (_) { text.textContent = item.name; }
    article.append(label, text);
  } else if (item.type === "function_call_output" || item.type === "image_generation_call") {
    const callId = item.call_id || item.clumsy?.call_id;
    const previous = callId && Array.from($("chat").querySelectorAll("[data-tool-result-call-id]")).find(value => value.dataset.toolResultCallId === callId);
    if (previous) return { article:previous };
    if (callId) article.dataset.toolResultCallId = callId;
    let result;
    if (item.type === "image_generation_call") result = { ok:item.status === "completed", artifact:item.clumsy?.artifact, error:item.error };
    else {
      const output = Array.isArray(item.output) ? item.output.find(part => part.type === "input_text")?.text : item.output;
      try { result = JSON.parse(output); } catch (_) { result = { ok:false, error:{message:"Unreadable tool result"} }; }
    }
    label.textContent = result.ok ? "Tool completed" : "Tool failed"; article.append(label);
    if (result.artifact) {
      artifactCard(article, result.artifact);
      if (published && current && !(current.artifacts || []).some(artifact => artifact.id === result.artifact.id)) {
        current.artifacts = [...(current.artifacts || []), result.artifact]; showArtifacts();
      }
    } else { const text = document.createElement("div"); text.className = "message-text"; text.textContent = result.error?.message || "Tool returned no artifact."; article.append(text); }
  }
  $("empty")?.remove(); $("chat").append(article); return { article };
}
async function selectSession(id, redraw = true, refresh = false, allowActive = false) {
  const version = refresh ? selectionVersion : ++selectionVersion;
  if (!refresh) {
    selecting = true;
    if (id !== selected && !active) { draftRecovery = null; setAttachment(); }
    controls();
  }
  let session;
  try { session = await api(`/api/sessions/${encodeURIComponent(id)}`); }
  catch (error) { if (version === selectionVersion) { selecting = false; controls(); throw error; } return; }
  if (version !== selectionVersion || (refresh && (id !== selected || (active && !allowActive)))) return;
  selecting = false;
  selected = id; current = session; observedRevision = session.revision;
  recoverDraft(session);
  try { localStorage.setItem("clumsy.session", id); } catch (_) {}
  if (redraw) {
    $("chat").replaceChildren();
    for (const item of session.messages) renderItem(item);
    if (!session.messages.length) {
      const empty = document.createElement("div"); empty.className = "empty-state"; empty.id = "empty";
      const heading = document.createElement("h2"), text = document.createElement("p");
      heading.textContent = session.summary ? "A fresh context, with a handover." : "Ready when you are.";
      text.textContent = session.summary ? "Your original instructions and conversation summary are retained." : "Messages sent over stdin appear in this same session.";
      empty.append(heading, text); $("chat").append(empty);
    }
    $("output-limit").value = session.settings.max_output_tokens;
  }
  showHandover(); showArtifacts(); sessionSignature = ""; controls();
}
function clearSession() {
  ++selectionVersion; selecting = false; selected = null; current = null; observedRevision = null;
  draftRecovery = null; setAttachment();
  $("output-limit").value = $("output-limit").defaultValue;
  $("chat").replaceChildren(); showHandover(); showArtifacts(); metrics(null);
  try { localStorage.removeItem("clumsy.session"); } catch (_) {}
  controls();
}
async function createSession(settings) {
  const session = await api("/api/sessions", { method: "POST", body: JSON.stringify(settings) });
  await selectSession(session.id); await refresh(); return session.id;
}
function listSessions(sessions) {
  const signature = JSON.stringify([selected, Boolean(active), sessions]); if (signature === sessionSignature) return; sessionSignature = signature;
  $("sessions").replaceChildren();
  for (const session of sessions) {
    const row = document.createElement("div"); row.className = `session-row${session.id === selected ? " active" : ""}`;
    const button = document.createElement("button"); button.className = "session-select"; button.textContent = `${session.busy ? "• " : ""}${session.title}`; button.title = session.id;
    button.disabled = Boolean(active);
    button.addEventListener("click", () => selectSession(session.id).catch(error => notice(error.message)));
    const remove = document.createElement("button"); remove.className = "session-delete"; remove.textContent = "×"; remove.title = "Delete session"; remove.setAttribute("aria-label", `Delete ${session.title}`); remove.disabled = Boolean(active || session.busy);
    remove.addEventListener("click", async () => {
      if (!confirm("Delete this in-memory conversation?")) return;
      try {
        await api(`/api/sessions/${encodeURIComponent(session.id)}`, { method: "DELETE" });
        if (selected === session.id) clearSession();
        await refresh(); controls();
      } catch (error) { notice(error.message); }
    });
    row.append(button, remove); $("sessions").append(row);
  }
}
function metrics(value) {
  value ||= {};
  $("tps").textContent = value.decode_tokens_per_second == null ? "—" : value.decode_tokens_per_second.toFixed(1);
  $("ttft").textContent = duration(value.ttft_ms); $("elapsed").textContent = duration(value.total_ms);
  $("token-count").textContent = `${number(value.input_tokens)} / ${number(value.output_tokens)}`;
  $("cached").textContent = number(value.cached_tokens); $("phase").textContent = value.error || value.phase || "Waiting";
}
function inventory(id, entries, weights = false) {
  const target = $(id); target.replaceChildren();
  for (const item of entries || []) {
    const row = document.createElement("div"); row.className = "inventory-row";
    const name = document.createElement("span"); name.className = "inventory-name"; name.textContent = item.name;
    const detail = document.createElement("div"); detail.className = "inventory-detail";
    const label = document.createElement("span"); label.textContent = item.state; if (item.state === "ready") label.className = "ready";
    const size = document.createElement("span"); size.textContent = weights ? `${bytes(item.bytes)} · ${item.device}` : item.total_bytes != null ? `${bytes(item.completed_bytes)} / ${bytes(item.total_bytes)}` : "";
    detail.append(label, size); row.append(name, detail); target.append(row);
  }
}
let refreshing = false;
async function refresh() {
  if (refreshing) return; refreshing = true;
  const version = selectionVersion;
  try {
    const requestStartedAt = performance.now();
    const next = await api("/api/status");
    window.dispatchEvent(new CustomEvent("clumsy:status", { detail: { status: next, requestStartedAt } }));
    // A snapshot requested before a selection/create must not clear that session.
    if (version !== selectionVersion) return;
    if (attachmentRead && state?.instance_id !== next.instance_id) setAttachment();
    state = next;
    connected = true;
    $("stage").textContent = "Connected";
    $("status-dot").className = "dot ready";
    $("model").textContent = state.model || "No model loaded"; $("device").textContent = state.device || (state.state === "loading" ? "opening" : "—");
    $("lanes").textContent = `${state.runtime.active_lanes} / ${state.lanes}`;
    $("queued").textContent = state.scheduler?.waiting ?? state.runtime.queued_requests; $("context").textContent = `${number(state.max_seq_len)} tokens`;
    const memory = state.device_memory; $("memory-main").replaceChildren();
    const total = document.createElement("small");
    if (memory) { $("memory-main").append(`${bytes(memory.used_bytes)} `); total.textContent = `/ ${bytes(memory.total_bytes)}`; $("memory-bar").value = memory.used_bytes / memory.total_bytes; }
    else { $("memory-main").append("— "); total.textContent = state.device ? "unavailable on this backend" : state.state === "loading" ? "waiting for device" : "no loaded device"; $("memory-bar").value = 0; }
    $("memory-main").append(total);
    const loadingWeights = ["loading", "reloading"].includes(state.state) ? state.load.allocated_weight_bytes : null;
    const weight = state.runtime.weight_memory?.resident_weight_bytes || loadingWeights || {};
    $("weight-bytes").textContent = bytes(Object.values(weight).reduce((a, b) => a + Number(b), 0));
    const cache = state.runtime.cache;
    $("kv-bytes").textContent = bytes(cache?.allocated_bytes); $("host-bytes").textContent = bytes(state.host_cache_bytes);
    $("kv-blocks").textContent = cache ? `${number(cache.live_blocks)} / ${number(cache.cached_blocks)}` : "—";
    $("load-count").textContent = `${state.load.completed_groups} / ${state.load.total_groups}`;
    $("load-bar").value = state.load.total_groups ? state.load.completed_groups / state.load.total_groups : 0;
    inventory("assets", state.load.assets); inventory("weights", state.load.weights, true);
    const latest = selected ? state.runtime.recent.find(item => item.session_id === selected) : state.runtime.recent[0]; metrics(latest);
    listSessions(state.sessions); controls();
    if (state.load.error) notice(state.load.error);
    else if (loadError && $("notice").textContent === loadError) notice();
    loadError = state.load.error;
    if (selected && !active && !selecting) {
      const entry = state.sessions.find(item => item.id === selected);
      if (entry && (draftRecovery?.session === selected || entry.revision !== observedRevision || Boolean(entry.busy) !== Boolean(current?.busy) || state.artifacts_revision !== current?.artifacts_revision)) await selectSession(selected, true, true);
      else if (!entry) clearSession();
    }
  } catch (error) {
    connected = false;
    window.dispatchEvent(new Event("clumsy:offline"));
    if (version !== selectionVersion) return;
    $("stage").textContent = "Disconnected"; $("status-dot").className = "dot failed";
    if (state) state.ready = false; controls(); notice(`Server connection: ${error.message}`);
  } finally { refreshing = false; }
}
async function readEvents(response, receive) {
  const reader = response.body.getReader(), decoder = new TextDecoder(); let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read(); pending += decoder.decode(value, { stream: !done });
      let boundary;
      while ((boundary = pending.indexOf("\n\n")) >= 0) {
        const frame = pending.slice(0, boundary); pending = pending.slice(boundary + 2);
        const data = frame.split("\n").filter(line => line.startsWith("data:")).map(line => line.slice(5).trimStart()).join("\n");
        if (data) receive(JSON.parse(data));
      }
      if (done) break;
    }
    if (pending.trim()) throw new Error("The event stream ended in an incomplete frame.");
  } finally { reader.releaseLock(); }
}
function replySampling() {
  const sampling = {};
  for (const [field, id] of [["temperature", "reply-temperature"], ["top_p", "reply-top-p"], ["seed", "reply-seed"]]) {
    const text = $(id).value;
    if (text === "") continue;
    const value = Number(text);
    if (!Number.isFinite(value) || value < 0 || (field === "top_p" && (value <= 0 || value > 1)) || (field === "seed" && !Number.isSafeInteger(value)))
      throw new Error("Sampling requires temperature ≥ 0, top p in (0, 1], and a nonnegative safe integer seed.");
    sampling[field] = value;
  }
  return sampling;
}
function openReplySettings() {
  const dialog = $("reply-settings-dialog"); if (!dialog.open) dialog.showModal();
}
function closeReplySettings() {
  const invalid = $("reply-settings-dialog").querySelector("input:invalid, select:invalid, textarea:invalid");
  if (invalid) { invalid.reportValidity(); return; }
  $("reply-settings-dialog").close();
}
$("open-reply-settings").addEventListener("click", openReplySettings);
$("close-reply-settings").addEventListener("click", closeReplySettings);
$("reply-settings-dialog").addEventListener("keydown", event => {
  if (event.key === "Enter" && event.target.tagName === "INPUT" && !event.isComposing) {
    event.preventDefault(); closeReplySettings();
  }
});
// Native validation precedes submit. Open the settings dialog before the browser
// focuses an invalid field; a failed check never consumes the unsent message.
$("composer").addEventListener("invalid", event => {
  if ($("reply-settings-dialog").contains(event.target)) openReplySettings();
  for (let parent = event.target.parentElement; parent && parent !== event.currentTarget; parent = parent.parentElement) {
    if (parent.tagName === "DETAILS") parent.open = true;
  }
}, true);
$("composer").addEventListener("submit", async event => {
  event.preventDefault(); const input = $("prompt").value, image = attachment;
  if ((!input.trim() && !image) || active || selecting || current?.busy || attachmentRead || draftRecovery || !canRequestText()) return;
  const imageReason = image ? attachmentUnavailable() : hasImage() ? imageUnavailable() : "";
  if (imageReason) return notice(imageReason);
  const toolReason = $("allow-artifacts").checked ? toolUnavailable() : hasTools() ? toolUnavailable(true) : "";
  if (toolReason) return notice(toolReason);
  const max_tool_calls = Number($("tool-limit").value);
  if ($("allow-artifacts").checked && (!Number.isInteger(max_tool_calls) || max_tool_calls < 1 || max_tool_calls > 8)) return notice("Maximum tool calls must be between 1 and 8.");
  const tools = $("allow-artifacts").checked ? [{ type:"text_artifact" }] : [];
  const tool_residency = $("release-model").checked ? "release_replay" : "resident";
  const max_output_tokens = Number($("output-limit").value); if (!Number.isInteger(max_output_tokens) || max_output_tokens < 16) return notice("Max output must be at least 16 tokens.");
  let sampling; try { sampling = replySampling(); } catch (error) { return notice(error.message); }
  notice(); ++selectionVersion; selecting = false; active = { kind: "message" };
  setAttachment(); $("prompt").value = "";
  const draft = { text: input, image, promptVersion, attachmentVersion };
  const content = image ? [...(input ? [{ type: "input_text", text: input }] : []), { type: "input_image", image_url: image.url }] : input;
  controls(); const rendered = new Map(); let pendingReply, completed = false, requestSent = false, previousRevision = observedRevision, operationSession = selected;
  try {
    if (!selected) await createSession({ max_output_tokens });
    operationSession = selected;
    previousRevision = observedRevision;
    message("user", content);
    pendingReply = message("assistant", current.messages.length
      ? "Waiting for a reply…" : "Waiting for a reply… The first response can take longer.", true).article;
    controller = new AbortController();
    requestSent = true;
    const response = await fetch(`/api/sessions/${encodeURIComponent(operationSession)}/responses`, { method: "POST", signal: controller.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ input: content, stream: true, max_output_tokens, tools, ...(tools.length ? {max_tool_calls, tool_residency} : {}), ...sampling }) });
    if (!response.ok) { const value = await response.json(); throw new Error(value.error?.message || `HTTP ${response.status}`); }
    await readEvents(response, value => {
      if (!rendered.size && (value.type === "response.output_text.delta" || value.type === "response.output_item.done")) pendingReply.remove();
      if (value.type === "response.output_text.delta") {
        if (!rendered.has(value.item_id)) rendered.set(value.item_id, message("assistant", "", true));
        const assistant = rendered.get(value.item_id);
        appendTextDelta(assistant.content, value.delta);
      } else if (value.type === "response.output_item.done") {
        const item = value.item, previous = rendered.get(item.id);
        if (!previous) rendered.set(item.id, renderItem(item, true));
        else if (item.type === "message") { previous.content.textContent = item.content[0].text; previous.article.classList.remove("partial"); }
      } else if (value.type === "clumsy.phase") { $("phase").textContent = value.phase.replaceAll("_", " "); }
      else if (value.type === "clumsy.metrics") metrics(value.metrics);
      else if (value.type === "error" || value.type === "response.failed") throw new Error(value.message || value.response?.error?.message || "Generation failed");
      else if (value.type === "response.completed" || value.type === "response.incomplete") {
        completed = true;
        for (const item of value.response.output) if (!rendered.has(item.id)) rendered.set(item.id, renderItem(item, true));
        if (value.type === "response.incomplete") { const note = document.createElement("div"); note.className = "message-note"; note.textContent = value.response.incomplete_details?.reason === "max_tool_calls" ? "Tool-call limit reached; this turn is saved." : "Output limit reached; this turn is saved."; $("chat").append(note); }
      }
    });
    if (!completed) throw new Error("The stream ended before a completion event; the turn may not have been saved.");
  } catch (error) {
    notice(error.name === "AbortError" ? "Stopped. Refreshing the committed conversation." : error.message);
  } finally {
    pendingReply?.remove();
    if (!completed) {
      if (requestSent) draftRecovery = { ...draft, session: operationSession, revision: previousRevision };
      else restoreDraft(draft);
    }
    for (const item of rendered.values()) item.article.classList.remove("partial"); active = null; controller = null;
    if (operationSession) { try {
      await selectSession(operationSession, !completed, true);
    } catch (error) { notice(error.message); } }
    controls(); await refresh();
  }
});
$("attach-image").addEventListener("click", () => $("image-file").click());
$("allow-artifacts").addEventListener("change", controls);
$("image-file").addEventListener("change", () => {
  const file = $("image-file").files[0]; $("image-file").value = ""; readAttachment(file);
});
$("remove-image").addEventListener("click", () => setAttachment());
$("prompt").addEventListener("input", () => { ++promptVersion; });
$("prompt").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (!$("send").disabled) $("composer").requestSubmit(); } });
$("stop").addEventListener("click", async () => {
  controller?.abort(); if (!selected) return;
  try { await api(`/api/sessions/${encodeURIComponent(selected)}/cancel`, { method: "POST" }); } catch (error) { notice(error.message); }
});
$("compact").addEventListener("click", async () => {
  if (!selected || active) return; ++selectionVersion; const operationSession = selected; active = { kind: "compact" }; controls(); notice("Creating a handover from the existing conversation prefix…");
  controller = new AbortController();
  try {
    const result = await api(`/api/sessions/${encodeURIComponent(operationSession)}/compact`, { method: "POST", body: "{}", signal: controller.signal });
    await selectSession(operationSession, true, true, true); const report = result.compaction;
    notice(`Handover saved: ${report.before_tokens} → ${report.after_tokens} context tokens. Reused ${report.cached_input_tokens} input tokens; released ${report.evicted_cached_blocks} obsolete cached blocks.`);
    metrics(result.clumsy?.metrics);
  } catch (error) { notice(error.name === "AbortError" ? "Compaction stopped. Refreshing the committed conversation." : error.message); }
  finally { active = null; controller = null; controls(); await refresh(); }
});
$("new-session").addEventListener("click", () => { $("auto-compact").checked = state?.compaction?.supported ?? true; controls(); $("new-dialog").showModal(); });
$("close-dialog").addEventListener("click", () => $("new-dialog").close());
$("new-form").addEventListener("submit", async event => {
  event.preventDefault(); if (active) return;
  try { await createSession({ instructions: $("instructions").value, max_output_tokens: Number($("output-limit").defaultValue), auto_compact: $("auto-compact").checked }); $("new-dialog").close(); notice(); }
  catch (error) { $("new-dialog").close(); notice(error.message); }
});
(async () => {
  await refresh(); let saved = null; try { saved = localStorage.getItem("clumsy.session"); } catch (_) {}
  if (saved && state?.sessions.some(session => session.id === saved)) { try { await selectSession(saved); } catch (_) {} }
  setInterval(refresh, 1000);
})();
