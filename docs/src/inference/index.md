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
The dashboard starts empty; you choose which model to use next. Starting this way
does not download a model or open a numerical execution device.

If you are building the executable yourself, see
[source installation](../getting-started/installation.md#inference-cli).
The executable needs the backend and media features for the tasks you choose;
**Models → Supported families** shows what this server build offers.

## 2. Add a model

For a small first chat model:

1. Open **Models → Library → Add model**.
2. Choose **Hugging Face**, enter `Qwen/Qwen3.5-0.8B`, and give it the alias `my-chat`.
3. Keep **Download now** checked. Choose **Review files**, review the suggested
   checkpoint files, then **Add and download**.
4. Wait for the download to finish. Progress and errors appear in the notification
   and **Downloads** page.

You can paste a Hugging Face repository or file URL instead of typing an ID.
For a repository with multiple GGUF variants, choose the files for the variant
you want. See [file selection](model-library.md#select-repository-files) for split
files and component collections.

Already have the files? Choose **Server path** and register their path. This means
the server's filesystem; inside Docker it means a path mounted into the container.
It does not mean a file on the computer running your browser.

The alias is now available as `@my-chat` in source fields. **Downloading makes
files available; it does not load the model.**

## 3. Load it and chat

1. On the Library item, choose **Use for text**. This opens **Text models**.
2. Check the selected device. New profiles prefer an available CUDA device,
   then HIP, then CPU; saved settings take precedence. Device suggestions show
   the hardware this build can use.
3. Leave settings inherited for a first run, then choose **Load model**.
4. Wait for the model to become ready, choose **Open chat**, and send a short message.

**First run on NVIDIA:** If the terminal says `loading kernel modules from PTX`,
your first reply may take a few minutes while the NVIDIA driver
[compiles and caches the kernels](../backends/cuda.md#first-load-of-a-ptx-image).
This is normal. No rebuild or restart is needed.

CPU inference can be slow. If loading fails, read the error on the model page;
check the source, supported family and device before retrying. A GPU appearing
in the list does not guarantee that the model fits its memory.

Open **Load settings → Customize** to edit settings. **Use inherited value** keeps
the saved or default value shown in a field; uncheck it to edit that value.
**Save defaults** changes future loads; apply a load/reload to change the running
text model. Reply controls are under **Advanced settings** beside Send.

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
**Models → Supported families** is the searchable catalog for this build;
a repository found on Hugging Face is not automatically a supported model.

### Example: chat on NVIDIA, generate a picture on AMD

1. In **Models → Text models**, paste the full path of a local Qwen3.5-9B
   Q4_K_M GGUF into **Model source**. Choose **Use source**, check that
   **Device** shows your NVIDIA card, then choose **Load model**.
2. Once the model is ready, open **Models → Image models**. Choose
   **Qwen Image 2.1 Turbo · Q4_K_M GGUF**. If needed, choose **Download model
   files** (about 19 GB). Under **Edit configuration**, uncheck **Use inherited
   value** for **Device** and select the AMD card. Choose **Use this model**.
3. In **Chat**, ask: “Remember the project code MAPLE-732. Give me four tips
   for organizing a small shop.”
4. In **Images**, enter “An orange ceramic mug on a blue table in morning
   sunlight” and choose **Generate PNG**. Return to the same chat and ask:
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
