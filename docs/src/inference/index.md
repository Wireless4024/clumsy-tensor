# Start using Clumsy Inference

Clumsy Inference runs models on your machine. Use its browser dashboard for chat,
image generation and speech, or connect an OpenAI-compatible client.

**Already running?** Go to [add a model](#2-add-a-model) or
[choose a task](using-models.md). For a container, start with [Run with Docker](docker.md).

## 1. Start the server

If you downloaded `clumsy-inference.zst`, [verify and decompress it](../getting-started/installation.md#binary-release)
first. The executable includes its GPU kernels; you don't need separate CUDA
or HIP archives. Open a terminal in the folder containing `clumsy-inference`:

```sh
chmod +x ./clumsy-inference && ./clumsy-inference serve
```

If `clumsy-inference` is already on your command path, use this instead:

```sh
clumsy-inference serve
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) on the same machine.
Clumsy Studio opens in **Chat**; you choose which model to use next. Starting this way
does not download a model or open a numerical execution device.

If you are building the executable yourself, see
[source installation](../getting-started/installation.md#inference-cli).
The executable needs the backend and media features for the tasks you choose;
**Model library → Build support** shows what this server build offers.

## 2. Add a model

Choose a source in **Chat**:

- **Use a local model**: enter the full path to a file or folder on the server
  and choose **Review model**. Type `/` to start browsing server directories.
  In Docker use the path *inside* the container.
- **Download a model**: enter `Qwen/Qwen3.5-0.8B` for a small first model, or
  paste a Hugging Face repository or file URL. Choose **Review source**. If
  offered several GGUF versions, pick one. Studio keeps split parts together.

Check the source and library name. For example, `my-chat` can be used as
`@my-chat` in other settings. For more control over files and revisions, see
[Model library](model-library.md#select-repository-files).

## 3. Load it and chat

1. Keep the inherited settings for a first run. Choose **Load for chat** for
   local files or **Download & load** for a new download.
2. Watch the activity in Chat. **Downloaded** means the files are on disk;
   loading checks compatibility and available memory. **Downloads** shows
   individual files, cancellation and retry. If the downloaded alias has different
   defaults, Studio shows its settings for review before loading. If you unchecked
   **Load for chat after download**, select the model in **Model library** to load it later.
   **Cancel load** stops an accepted load without deleting the files. Wait for
   cleanup before trying again. A retired model is not restored.
3. Once the model is ready, send a short message. The answer appears as it is
   generated. You can switch workspaces without losing the draft.

**First run on NVIDIA:** If the terminal says `loading kernel modules from PTX`,
your first reply may take a few minutes while the NVIDIA driver
[compiles and caches the kernels](../backends/cuda.md#first-load-of-a-ptx-image).
This is normal. No rebuild or restart is needed.

CPU inference can be slow. If loading fails, read the error on the model page;
check the source, supported family and device before retrying. A GPU appearing
in the list does not guarantee that the model fits its memory.

Open **Advanced configuration** in the review dialog to edit settings. **Use inherited value** keeps
the saved or default value shown in a field; uncheck it to edit that value.
**Save defaults** changes future loads; apply a load/reload to change the running
text model. Reply controls are under **Reply settings** beside Send.
When you select a local subfolder, the first load uses the parent folder’s
profile you reviewed. Opening the registered `@alias` later selects the child
path directly, which can have its own defaults.

## 4. Choose another task

| I want to… | Next step |
| --- | --- |
| Ask about a picture | [Enable image input for chat](using-models.md#chat-about-an-image) |
| Generate or edit an image | [Set up an image model](using-models.md#generate-or-edit-images) |
| Speak text aloud or design a voice | [Set up speech](using-models.md#speak-text-aloud) |
| Turn a recording into text | [Transcribe audio](using-models.md#transcribe-a-recording) |
| Use embeddings for document search | [Configure embeddings](using-models.md#embed-text-for-search) |
| Connect another app | [OpenAI clients](openai-clients.md) or [Open WebUI](openwebui.md) |
| Change memory, profiles, adapters or API behavior | [Reference](reference.md) |

Each task recipe says which model sources it needs and where to use them.
**Model library → Build support** is the searchable catalog for this build;
a repository found on Hugging Face is not automatically a supported model.

### Example: chat on NVIDIA, generate a picture on AMD

1. In Chat, choose **Use a local model**, enter the full path of a local
   Qwen3.5-9B Q4_K_M GGUF and choose **Review model**. Select your NVIDIA card
   in **Load settings → Device**, then choose **Load for chat**.
2. Open **Images → Configure** and choose the **Qwen Image 2.1 Turbo · Q4_K_M GGUF**
   recipe. Choose **Download missing files** if needed (about 19 GB). Select the
   AMD card and choose **Activate profile**.
3. In **Chat**, ask: “Remember the project code MAPLE-732. Give me four tips
   for organizing a small shop.”
4. In **Images**, enter “An orange ceramic mug on a blue table in morning
   sunlight” and choose **Generate image**. Return to the same chat and ask:
   “What was the project code?”

On different GPUs you can keep chatting while the picture is being made.
On one GPU the requests take turns and Clumsy reloads the chat model when
it's needed. There's no need to press **Reload model** or start a new
conversation. See [how switching works](image-generation.md#shared-fifo-residency).

## Check, stop and come back

To check whether the service is reachable:

```sh
curl --fail http://127.0.0.1:8000/api/status
```

An idle server can be working normally while `/health` returns `503`:
that endpoint checks whether a text model is ready.

Stop the terminal server with **Ctrl-C**. Downloaded files and saved profiles
remain. Start the server again, select the model or saved media profile, and
load/configure it to resume. Docker users should keep their [state volume](docker.md#keep-your-models-and-settings).

If the server reports a Rust panic, restart it with backtraces enabled and
repeat the action that triggered it:

```sh
RUST_BACKTRACE=1 ./clumsy-inference serve
```

The [Docker image](docker.md#start-one-container) already enables backtraces.
Check the terminal or container logs for private details before sharing them.

These steps use the default local dashboard with `CLUMSY_INFERENCE_API_KEY` unset.
If you enabled a bearer key, use an authenticated client; the dashboard has no
login form. See [authenticated access](serving.md#optional-http-bearer-key).
