---
name: connect-openwebui
description: >-
  Install and connect Open WebUI to Clumsy's local Responses and Images APIs.
  Use for an isolated pip trial, uploaded-image chat, ordered-reference image
  editing, conversation and image storage, client connection settings, FIFO
  switching, explicit model download/load/unload, cancellation checks, and diagnosing Open WebUI transport or
  configuration mismatches.
---

# Connect Open WebUI to Clumsy

Use the selected checkout and its `AGENTS.md`. Follow the
[Open WebUI guide](../../../docs/src/inference/openwebui.md) for the pinned
installation, launch environment, connection settings and supported scope.
Keep setup facts in that guide; do not duplicate the configuration here.

## Establish the two services

1. Inspect existing listeners, the selected Clumsy executable, its model alias
   and `/api/status`. Preserve other services, saved model preferences and
   existing Open WebUI accounts, connections and conversations.
2. Reuse a compatible Python 3.11/3.12 venv or create one in the requested
   scratchpad. Install the pinned Open WebUI release only when authorized.
   Preinstall CPU PyTorch for this external-inference client; keep GPU inference
   in Clumsy. Check the installed versions and `pip check`.
3. Choose `DATA_DIR` explicitly and keep the launch directory stable for
   `.webui_secret_key`. Treat the database and uploads as user data, separate
   from disposable Python packages. Use no-auth mode only for a fresh isolated
   loopback trial; preserve the mode of existing account data. For a protected
   Clumsy connection, configure the key on the WebUI backend, not a browser
   direct connection. For remote users follow the [admin trust and HTTPS setup](../../../deploy/openwebui/README.md#remote-access-and-the-admin-trust-boundary).
4. Start Clumsy with a real supported chat checkpoint. For uploaded-image chat,
   load its paired visual component with `--images --kv-format bf16` and verify
   `configuration.capabilities.image_input.supported` in `/api/status`.
   Configure prepared Qwen Image components separately through the management
   API when image generation is wanted. Enable editing only with a matching
   dense BF16 visual source selected by `vision_encoder_weights`, its full
   Qwen3-VL configuration and processor, and a complete BF16 VAE containing both
   encoder and decoder. A decoder-only generation artifact is insufficient.
   Keep output and rounded reference areas, prompt expansion, steps and memory
   limits consistent with the server configuration. Include visual features,
   reference latents and expanded prefix K/V; chat vision does not enable editing.
5. Start Open WebUI with provider `llama.cpp`, API type Responses and legacy
   function calling. Omit fixed `model_ids` for dynamic discovery. Keep the
   provider's model actions explicit; selecting a chat ID does not autoload it.
   Keep stateful Responses, arbitrary native tools, prompt rewriting and
   automatic model-selected image tools disabled. For an edit-capable server,
   enable the global Image Editing switch and the connection's Edit capability,
   select its explicit default edit model, and set Edit Image Size to `256x256`
   for the first real trial. Use a dense DiT source for the first reference
   diagnostic when available; evaluate quantized sources separately. Open WebUI
   0.13.4 forwards neither steps nor seed for OpenAI edits, so allow the server's
   checkpoint default (40 for base, 8 for Turbo) and use the direct API for a seeded request.
   Apply the guide's external-inference flags to avoid local embedding or speech
   model downloads. Inspect persisted admin settings before changing environment
   variables: existing database values take precedence. Enable the chat model's
   Vision capability only for an image-enabled Clumsy load. Saved per-model
   metadata overrides global defaults, including `vision: false`.

## Verify the consumer

For Whisper or Qwen3-ASR, first read the guide's
[speech boundary](../../../docs/src/inference/openwebui.md#speech-transcription-boundary).
Trace the pinned recorder MIME and preprocessing before treating a resampling
change as microphone support. An actual external STT forwarding-function check
establishes multipart WAV compatibility only; browser, authentication and codec
conversion require their own live verification. Keep TTS output at its native
rate and normalize at the shared recognition ingress. Resolve the recognition
backend from checkpoint metadata, independently of its served alias. Verify
language detection, forced language and context prompts against the selected
backend's advertised capabilities.

Exercise the actual browser with the configured services:

- In Admin Settings → Models → Actions → Manage, select the Clumsy
  connection. Enter an explicit source and confirm completion through Clumsy's
  Downloads view or native job API. Check cancellation through those native
  controls before retrying; closing an SSE observer is not a cancel action.
  Use **Load Model** before chat and **Unload Model** afterward; verify wrong-ID
  requests cannot unload another model. Restart Clumsy with the same profile
  root and verify registration survives without automatic loading. Stock 0.13.4
  may show early completion, incomplete progress/cancellation, an incorrect
  provider Delete action and media aliases in chat. Record these as upstream
  quirks and select the exact text ID; do not require a client-side fix.
  Native registration follows numerical admission and profile saving: a first
  source/admission failure creates no registry/profile state. Explicit downloads
  register at acquisition start, including attempts that later fail or cancel.
  On restart, confirm the last unfinished acquisition is `interrupted`; restart
  it explicitly through `POST /models` with the same ID. Completed files are
  reused, while unfinished files restart from byte zero. Only a resolved revision
  already recorded before interruption is guaranteed to survive that restart.
- After first-run authentication, check for the **What's New** dialog before
  testing page controls. If it appears, choose **Okay, Let's Go!** and wait for
  the dialog to close.
- Send text and a follow-up that depends on earlier conversation content.
- For vision, use the actual **+ → Upload Files** control in a new chat. Attach
  one image in its first user message, ask a text-only follow-up, reload, and ask
  another image-dependent question. Confirm the upload and saved file reference
  survive; assess caption accuracy separately from transport and persistence.
- Inspect the provider payload for a PNG/JPEG/WebP data URL with `detail: "auto"`.
  Clumsy also accepts absent or null detail; `low`/`high` presets, remote URLs,
  file IDs and new images in later turns are unsupported. Open WebUI resolves
  its own stored files before calling Responses. Full-history follow-ups repeat
  visual encoding and prefill; do not claim retained image features or KV reuse.
- Try a second or later attachment, confirm the error is visible, then recover
  with a new valid chat. Preserve the existing conversation and uploaded files.
- Generate one image in chat, confirm its dimensions and download, then reload the
  conversation to establish that Open WebUI retained the file.
- For editing, open `/playground/images`, choose **Add Image**, attach a file,
  enter an edit instruction and choose **Run**. For a multiple-reference check,
  attach each file separately and wait for its thumbnail before adding the next;
  simultaneous FileReader completion can reorder a multi-select. Verify reference
  order in both thumbnails and the request, and select enough combined prefix
  capacity. The server accepts 1–4 references; the same run still returns one image.
  Inspect the provider's
  multipart `/v1/images/edits` request and returned PNG. Check output dimensions
  and the visible edit separately from transport; do not claim reference parity,
  trained quality or performance from a successful round trip. Preserve the
  existing numerical diagnostics and report the actual trial outcome.
  Download the result before leaving: the playground grid clears on reload.
  A retrievable saved output file does not imply persisted playground history.
- On a shared GPU observe Clumsy release text for the image and restore it on
  the next turn. On separate GPUs check that plain chat continues during a
  direct image job. Do not infer numerical KV reuse from a successful reply.
- Stop active text, queued text behind a same-device image, and an active chat image. Use
  separate chats for the queued text and active image because Open WebUI's Stop
  action is scoped to a chat. Confirm cleanup drains and the other chat continues.
- Try a bounded invalid image size, verify a visible error, restore the valid
  setting and send another request. Keep the user's prior configuration intact.
- Check that excess references, mixed multipart image-field names and masks
  produce visible errors, then retry within the count and combined resource limits. The Images
  playground has no Stop control in the pinned release; cancel an active edit
  through Clumsy's job control and wait for `busy: false`. Do not assume closing
  the playground cancels its backend request.

Use the Images playground for direct generation or editing without a post-image
chat reply. Treat a chat model's caption separately from the provider's image result.
For an integration failure, capture the actual HTTP payload/status and inspect
the installed release's converter before changing Clumsy's accepted fields.
If attachments are unavailable, check both saved client Vision metadata and the
loaded server capability. If uploads disappear after reload, inspect the
conversation's file references and the selected `DATA_DIR`. An unknown `detail`
field with the default `auto` value can identify an older Clumsy executable;
confirm the running build before broadening accepted parameters.
Match the documented Responses or Chat subset; an OpenAI-compatible label does
not establish support for arbitrary tools, multipart edit fields or Ollama
model-management. The guide uses Responses for reasoning/server tools. Match the
installed release's separate `edit_size` and default edit model settings;
`IMAGE_CONNECTIONS` and `IMAGE_EDIT_DEFAULT_MODEL` are configuration API fields,
not environment variables. Preserve existing connections when updating them.

## Diagnose at the owner

Read [Responses parsing](../../../clumsy-inference/src/server/openai.rs),
[explicit model management](../../../clumsy-inference/src/server/models.rs),
[acquisition](../../../clumsy-inference/src/server/catalog.rs),
[Chat conversion](../../../clumsy-inference/src/server/chat_completions.rs),
[image generation](../../../clumsy-inference/src/server/image_generation.rs),
[routes](../../../clumsy-inference/src/server/routes.rs) or
[FIFO residency](../../../clumsy-inference/src/server/residency.rs) for the
failing Clumsy layer. Inspect the matching installed Open WebUI router,
middleware and connection configuration for the consumer side. Follow
[build-and-verify](../build-and-verify/SKILL.md) and the repository review rules
if a code change is necessary.

Finish with the tested release, working URLs and launch commands, retained data
location, verified capabilities and remaining limitations. Report which services
remain running. New managed Hub downloads report `can_remove: true`; use the
documented `DELETE /models?model=...` query contract and verify the complete owned allocation
is removed only after its model, media and acquisition owners release it. Existing
external records, local files, explicit shared caches and no-profile acquisitions
remain protected. Check shared aliases, interrupted deletion retry and late native
job retry; a removed attempt must not recreate its old allocation. Preserve profile
preferences and caller files. Keep the stock client's incorrect Delete action as
an upstream quirk rather than patching or vendoring the client.

For split GGUF, select any numbered member and verify all companions at one pinned
revision. File completion reports `files_only`, `can_load: false` and chat disabled;
attempting a split load must preserve a healthy selection. Use a supported
monolithic GGUF for the real load/chat/unload loop. Never infer a complete or
loadable installation from one GGUF filename or a successful metadata request.
