# Open WebUI as a separate client

Run this Compose project on the **UI host**, independently of the
[inference server](../inference/README.md). The pinned standard Open WebUI image
needs no GPU. It stores conversations, uploads and its document index in its
own `data` volume. Clumsy runs the models; the UI does not load them for you.

1. Start Clumsy and load a chat model. From the UI host, check `/v1/models`
   for the model you intend to use. Use `curl -fsS http://127.0.0.1:8000/v1/models`
   for the default no-key server or the [authenticated curl example](../../docs/src/inference/serving.md#optional-http-bearer-key)
   for a protected one. If inference runs on a different machine, keep it on
   loopback and first open a tunnel from the UI host in another terminal:

   ```sh
   ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 USER@GPU_HOST
   ```

2. From the repository root on the Linux UI host, start the single-user project.
   Its name, `clumsy-webui-local-admin`, keeps its volume separate from the
   `openwebui` account-mode project. Do not reuse an account project's name with
   `-p` or `COMPOSE_PROJECT_NAME`. If the old UI still uses port 8080, set
   `OPENWEBUI_PORT` to a free port before starting:

   ```sh
   docker compose -f deploy/openwebui/compose.yaml up -d
   ```

   The UI uses host networking to reach that loopback address, **not** a service
   name on the inference project's network. It binds its own listener to
   `127.0.0.1:8080`. Set `OPENWEBUI_PORT` if that port is occupied. To seed a
   different inference endpoint on first launch, set `CLUMSY_API_BASE_URL` to a
   URL reachable from the UI host, including `/v1`.

   For a protected Clumsy server, supply the **same** `CLUMSY_INFERENCE_API_KEY`
   in the UI host's environment before starting Compose. Generate it once
   (for example with `openssl rand -hex 32`); do not generate a second key on
   the UI host. Avoid `;`, which WebUI treats as a separator between upstream
   keys. Leave it unset on both hosts for trusted local no-key use.

3. Open the UI at its configured port: `http://127.0.0.1:8080` by default, or
   `http://127.0.0.1:18080` if you set `OPENWEBUI_PORT=18080`. On the fresh
   instance, WebUI opens as the local administrator without a signup or password.
   Select the loaded Clumsy model and send a short message.

**This default is for a trusted, single-user host.** Anyone who can reach the
UI has administrator access. Keep it on loopback and do not publish it through
a shared proxy or public port forward. Adding the Clumsy key does **not** add
a WebUI login.

For separate accounts, start an independent account-mode project with a fresh
volume and a free port, then create its first administrator in the browser:

```sh
WEBUI_AUTH=true OPENWEBUI_PORT=8081 docker compose -p webui-accounts \
  -f deploy/openwebui/compose.yaml up -d
```

Use `http://127.0.0.1:8081` for that example. Keep the same settings on subsequent
launches; do not switch an existing account database into no-login mode.

`docker compose -f deploy/openwebui/compose.yaml down` stops the UI and retains
its data. To use an existing WebUI instead, leave this project stopped and
configure its server-managed connection in Admin Settings: the Clumsy `/v1` URL,
Bearer with the Clumsy key (or None for a no-key server), `llama.cpp` provider,
Responses API, and dynamic model discovery. Chat, speech input/output, image
generation/editing and document embeddings have separate key settings. Compose
seeds them on first launch; when enabling or rotating a key, update the saved
connections that point to Clumsy. Do not delete accounts or conversations. For non-Linux hosts without
host networking, or more client features, see the
[Open WebUI guide](../../docs/src/inference/openwebui.md).

## Remote access and the admin trust boundary

The WebUI backend sends the Clumsy key on behalf of signed-in users. They do
not need the key to chat. **WebUI administrators can retrieve it** in Admin
Settings, and anyone holding it has full access to Clumsy's HTTP API, including
model management. Grant admin only to people you trust with that access.
Protect the WebUI data volume and backups; do not share rendered Compose
configuration or logs containing credentials.

For personal remote use, prefer an SSH tunnel to the loopback UI. For example,
run `ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 USER@UI_HOST` on your own machine
and open `http://127.0.0.1:8080` there. If a shared UI must be reachable over a
public network:

1. Start the **account-mode** project above on loopback. Create the first
   administrator privately, then disable open signups in Admin Settings and
   provision only the intended users. Never expose the no-login project.
2. Publish **only an HTTPS reverse proxy** to the account-mode UI (in the
   example, `127.0.0.1:8081`), with a trusted certificate and WebSocket support.
   Do not publish either raw HTTP listener. From outside the host, verify the
   UI requires login and neither the WebUI port nor Clumsy port `8000` is reachable directly.
3. Enable the Clumsy bearer key and keep inference on loopback. If the UI and
   inference run on different hosts, use the SSH tunnel above between them.
   A bearer key authenticates the request; it does not encrypt the connection.

## What the connection covers

On first launch the client points the following providers at `CLUMSY_API_BASE_URL`
(`http://127.0.0.1:8000/v1` by default). A connected provider still needs a
matching model configured in **Clumsy** before it can serve requests:

| In WebUI | In Clumsy |
|---|---|
| Chat, model discovery, explicit download/load/unload | Load a chat checkpoint. The `llama.cpp` provider exposes the management actions; Responses carries the conversation. Picking a model is not the same as loading it. |
| Microphone / speech-to-text | [Configure a recognizer](../../docs/src/inference/audio-transcription.md#configure-the-server) as `whisper`, or set `AUDIO_STT_MODEL` to its alias. The client forwards WAV or WebM/Opus as multipart audio. |
| Read Aloud | [Configure a speech profile](../../docs/src/inference/audio-speech.md#configure-a-server) as `qwen3-tts` with preset voice `ryan`, or set `AUDIO_TTS_MODEL` and `AUDIO_TTS_VOICE` to the configured alias and compatible voice. |
| Playground → Images: generation and editing | In Clumsy **Management → Image models**, select `qwen-image-2.1-q8-gguf-edit`, download the files (22.04 GB if uncached), then **Use this model**. Both WebUI operations use its `qwen-image-2.1` alias. For [other pipelines](../../docs/src/inference/image-generation.md), set `CLUMSY_IMAGE_MODEL`; generation alone does not supply the visual encoder and full VAE required for edits. |
| Upload and query documents | [Configure the embedding model](../../docs/src/inference/embeddings.md#configure-the-q8-preset) as `qwen3-embedding-0.6b` or set `RAG_EMBEDDING_MODEL`. WebUI indexes the returned vectors in Chroma; the selected chat model answers. There is no Clumsy reranking endpoint. |

Use **the inference port (8000 here)** for the guides' `/api/...` configuration
requests, not the WebUI port. To see what is actually selected after a restart:

```sh
curl -fsS http://127.0.0.1:8000/api/status | jq '{
  chat: .model, asr: .audio_transcription.configuration, tts: .audio_speech.configuration,
  images: .image_generation.configuration, embeddings: .embeddings.configuration
}'
```

A `null` configuration means the server has no active provider for that feature;
changing its WebUI alias won't load weights. For failed Hub downloads on nested
Docker, see the [inference network override](../inference/README.md#if-model-downloads-fail-inside-a-nested-docker-engine).

For **uploaded-image chat**, enable Vision only on a chat model loaded with its
visual weights. For **function calling**, enable Native and streaming on a
compatible workspace model. These are per-model capabilities, not global server
switches. See [model settings and tools](../../docs/src/inference/openwebui.md#configure-an-existing-installation).
Use Clumsy directly for server-specific actions such as configuring pipelines,
designing voices, cancelling a download, compacting Responses history, or streaming
speech progressively. WebUI's Read Aloud buffers each response. With this image
and audio bypass enabled it serves Clumsy's WAV bytes with an MP3 filename/type.

For an **existing volume**, WebUI keeps saved settings in preference to environment
defaults. Match **Admin Settings → Audio**, **Images** (both Generate and Edit),
and **Documents** to the table above rather than deleting the volume. In Images,
pin the image alias on the connection; leave the chat connection's model list
empty for discovery. When upgrading from slim, set the **Documents** embedding
engine to OpenAI and its URL/model to the Clumsy settings **before** recreating
WebUI. Once the standard image is running, disable **Bypass Embedding and
Retrieval** and hybrid search. Reindex existing collections if their embedding
model changed. Do not delete the volume.
