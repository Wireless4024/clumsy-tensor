# Use a model for your task

Start the [server and Library](index.md) first. You can use image or speech tasks
without loading a chat model. Dashboard source fields accept Library aliases such as
`@my-model`, supported Hub sources, or paths on the server.

For other model choices, open **Model library → Build support** and filter by task.
That catalog describes the current build and lists source requirements. The
examples below are starting points, not an exhaustive compatibility table.

## Text chat and adapters

Follow [the first chat](index.md#3-load-it-and-chat) with a supported text source.
To switch models, choose another source in **Model library**, then load it.
Downloads and conversations remain when you change the selected text model.

For a PEFT LoRA, acquire the adapter directory, including its configuration and
weights, through the Library. Review the base model, open **LoRA adapter** and
select the adapter alias, or specify its source in **Advanced configuration**.
The adapter must match the base and the [supported LoRA contract](serving.md#serve-a-lora-adapter).

A full-rank Clumsy export is a complete checkpoint: use it as the model source.
The Library's **Export / Quantize** tab can copy or quantize weights under a new alias;
see [encoding choices and memory needs](model-library.md#export-to-a-new-alias).

## Chat about an image

Use a supported Qwen3.5 or causal Gemma4 E2B source with its paired visual assets.
The server must be built with `image-io`.

1. Review a supported source from Chat or **Model library**.
2. Under **Load settings**, turn on **Enable image attachments**.
3. Load or reload the model.
4. Open Chat, start a new conversation, and use the attachment button beside Send.
5. Attach one PNG, JPEG or WebP, optionally add a question, and send it. Continue with text
   questions in the same conversation.

This is the image-input chat workflow. To create a new picture, use the image
generator below. See [image chat limits](images.md) for supported checkpoints and
attachment bounds.

## Generate or edit images

Start with a built-in Qwen Image 2.1 recipe. It supplies the component sources
and settings together, so you do not have to assemble the model by hand.

1. Open **Images → Configure** and choose a **Built-in recipe**.
2. Choose **Download missing files** and wait for the files to arrive.
3. Check the device, then choose **Activate profile**.
4. Under **Generate**, enter a prompt, choose the size and select **Generate image**.
   Choose **Save PNG** to download the result.

For edits, activate an editing recipe and choose **Edit**. Add one to four
references in order or reuse a generated image. Describe the change, choose
**Apply edit** and compare the result with the first reference. See [reference
limits](image-generation.md#edit-reference-images). A generation-only recipe
cannot serve edits.

These are large, multi-component downloads. Check the reported sizes and choose
a device with room for the recipe; downloaded bytes are not a VRAM estimate.
Components load when a generation request runs.

For your own files, acquire them in the Library and choose their aliases in the
image configuration. A collection can supply a file such as
`@image-assets/vae/model.safetensors`. If you already use ComfyUI, follow the
[component and folder mapping](image-generation.md#reuse-files-from-comfyui).
See [image settings and API](image-generation.md) when you need custom components,
resolution controls or programmatic generation.

## Speak text aloud

Use a **CustomVoice** checkpoint for the shortest path to stock speakers, for
example `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`. The server needs `audio-io`.

1. Add the checkpoint to the Library. Include the root checkpoint files and the
   nested `speech_tokenizer/` configuration and weights, then wait for the download.
2. Open **Speech → Configure** and enter a profile name such as `my-voices`.
3. Choose the source alias and device. Set a served model alias, for example
   `my-speech`, then choose **Activate profile**.
4. Under **Speak**, select a stock voice and language, enter a
   short sentence, and choose **Generate speech**. Play or download the WAV result.

The Library alias identifies files; the served model name is what an API client
sends. The Speech page shows a client example with the exact model and voice IDs.
Keep the first request short; current speech output is bounded to 24 seconds.

### Design and save a voice

For this workflow, configure **Base** as the main speech source and **VoiceDesign**
as the separate designer source. One starting pair is
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` plus `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`.
Acquire both with their required assets, select them in the speech profile and
choose **Activate profile**.

Under **Voice design**, describe the voice and enter preview text, then choose **Generate preview**.
Listen, enter a **Voice name** (such as `Warm narrator`) and **Voice ID**
(such as `warm-narrator`), then choose **Save and use voice**. Select that saved voice for
later speech. A VoiceDesign
checkpoint alone is not the main speech source, and saved voices are tied to
compatible Base models. See [speech and voice reference](audio-speech.md) for
languages, model variants and voice limits.

## Transcribe a recording

Transcription uses the CLI or API; the dashboard's **Speech** page produces speech.
For a short English recording, run the installed executable:

```sh
clumsy-inference transcribe --model openai/whisper-tiny.en \
  --audio ./speech.wav --device cpu --output text
```

For Qwen3-ASR language detection:

```sh
clumsy-inference transcribe --model Qwen/Qwen3-ASR-0.6B-hf \
  --audio ./speech.wav --device cpu --output text
```

These commands accept a local WAV or WebM/Opus recording up to 30 seconds. They
download missing checkpoint assets and exit after transcription. In a GPU-capable
build, replace `cpu` with your supported device selector.

To transcribe through the running server, configure a separate audio source and
send the recording to `/v1/audio/transcriptions`; follow the
[transcription setup and request](audio-transcription.md#configure-the-server).
Open WebUI can use that endpoint for its [microphone](openwebui.md#connect-the-microphone).

## Embed text for search

Embeddings are configured through the API. With the server running, this uses the
Qwen3 Embedding Q8 preset on CPU:

```sh
curl --fail http://127.0.0.1:8000/api/embeddings/configuration \
  -H 'Content-Type: application/json' \
  -d '{"profile":"qwen3-embedding","overrides":{"device":"cpu"}}'

curl --fail http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["A passage to search."]}'
```

The preset acquires its assets during configuration; weights load on the first
request. A client such as Open WebUI handles document parsing, storage and search.
See [embedding configuration](embeddings.md) for local sources, GPU setup, adapters
and request limits.

## Use another client

For OpenAI-compatible clients, start with the base URL
`http://127.0.0.1:8000/api/openai/v1` and select the exact served model ID.
Listing a model does not load or configure it. Follow the
[client examples](openai-clients.md) or [Open WebUI setup](openwebui.md), which
also covers image, microphone and speech connections.
