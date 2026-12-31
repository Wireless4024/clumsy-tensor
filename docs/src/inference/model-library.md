# Model library and guided setup

Open **Model library** in Clumsy Studio to acquire files and give them names.
Use those names in Chat, Images, Speech and adapter settings. A library item describes files; loading or configuring a model
is a separate action owned by its task page.

## Add a source

For a chat model, **Add model** takes you through local files or a Hub download.
For explicit file selection, choose **Advanced source**, enter a Hub source or
absolute server path and choose **Inspect**. Review the files and give the alias a name.
For example, `my-chat` is referenced in configuration as `@my-chat`. The prefix
makes library references explicit; an ordinary path or repository ID keeps its
usual meaning.

Hub suggestions begin after two characters and a 300 ms typing pause. Type
`org/repo/` to browse folders and files, then continue typing to narrow the list.
You can also paste a `https://huggingface.co/org/repo` URL, a `tree` folder URL,
or a `blob`/`resolve` file URL. The source owner extracts its repository, revision
and path; download query strings and page fragments do not become filenames.
Use a URL to select the Hub even when the server has a directory named
`org/repo`. A bare `org/repo` checks the server path first.
An untouched Revision field uses the URL's revision, or `main` for a plain
repository. An explicitly conflicting revision is rejected.
The browser sends requests to the Clumsy server, which uses its startup Hub
endpoint and credentials. Server-path suggestions refer to the server's filesystem,
including its home directory when using `~/`. They do not refer to the browser's
computer. Explicit paths such as `/` and `~/` browse files and directories
without competing with matching aliases. Use `@` to look up an alias.
Alias and local-file completion work independently of Hub rate limits.
When completing a child name, the picker ignores case in the typed prefix and
keeps the original spelling in the suggestion. Parent paths still need to match.

For missing Hub files, leave **Download missing files now** checked and choose
**Register and download**, or uncheck it and choose **Register alias**. Download
registered files later from the library. **Downloads** reports progress and
terminal errors. Existing server paths are registered without copying their files.
Unlike search, file downloads use the Hub client's bounded retries for transient
failures such as HTTP 429 or 503. Retrying an incomplete file starts at byte zero.

Generic Library acquisitions use the ordinary shared Hugging Face cache. Distinct
aliases can share the same snapshot and cached blobs. The Library records exactly
which files each alias acquired; [selected-file removal](#remove-an-alias-or-its-files)
can reclaim unused cached weights without deleting the whole cache. Existing
text-specific owned downloads retain their own allocation/removal contract.

## Select repository files

Repository inspection reads a bounded file listing and small configuration/index
metadata before acquiring weights. A conventional checkpoint can suggest its
configuration, sidecars and canonical safetensors file or indexed shards. The
index is parsed by the same owner that validates safetensors loading.
Adapter directory discovery looks for `adapter_model.safetensors` alongside
`adapter_config.json`. You can also select a single `.safetensors` file by
another name with the configuration beside it.
An adapter index and its shards can be downloaded as an asset collection, not
loaded as an adapter.

A repository containing several independent weight groups opens a file chooser.
Review file sizes, choose the checkpoint or component files you need, and select
the path the alias should open. This is useful for GGUF quantization variants,
split GGUF checkpoints, diffusion components, vision encoders and speech codecs.
A multi-component repository may require several groups; a root `config.json`
does not imply that nested components are optional.

Choose **Individual asset** for one file entrypoint, **Asset collection** for a set of files,
or a checkpoint entrypoint for the ordinary model flow. A collection opens its
selected directory or the repository root; `@image-assets/vae/model.safetensors`
selects one captured file beneath it. Completion only shows captured members,
even if another alias has cached additional files in the same snapshot.
For a single-file setting such as image weights, select the file suggestion.
You can also add the same repository with separate aliases such as
`@image-encoder` and `@image-vae`; both reuse cached files.

Collections do not infer loader relationships from filenames. They can acquire
an unusual GGUF companion layout or unrelated transformer/VAE files exactly as
selected. Selecting an ordinary GGUF file entrypoint still requires its standard
numbered split set. Acquisition does not add model-family support or rename a
custom companion into a loadable split.

In the Chat download flow, an exact `org/repo/path/model.gguf` source or corresponding Hub file URL skips variant selection. A standard numbered
GGUF part identifies its sibling set; the normal loader still verifies the
physical headers and tensor inventory. Selecting a filename does not prove that
the model architecture is supported. Filename discovery and Library acquisition
also work without GGML decoding in the build; loading GGUF weights requires the
`ggml` feature.

Cache badges describe known file availability. A partial snapshot is not a
complete selection. Loading performs the model-specific configuration, tensor,
adapter and memory checks even when every selected file is cached.

## Use aliases in task settings

| Setting | What to select |
| --- | --- |
| Text model source | A model directory, a supported standalone checkpoint or a GGUF entrypoint |
| Text PEFT adapter | An acquired LoRA directory with the adapter configuration and factors |
| Image component | The appropriate processor, encoder, transformer, decoder or scheduler directory |
| Separate image weights | The file matching that component's configuration |
| Speech source | A supported Base or CustomVoice model with its required codec assets |
| Speech designer source | A supported VoiceDesign model used alongside a Base source |

Source fields accept `@alias` or an explicit source/path. The autocomplete shows
aliases with availability and source descriptions. Directory aliases can also be
used to browse their children. Cache-directory and output-storage fields retain
their ordinary filesystem meaning.

For image setup, start with a pinned image recipe when possible. The image page
also maps common ComfyUI folder roles to the corresponding Clumsy component and
weight fields. Those folder roles do not imply encoding compatibility; see the
[image component guide](image-generation.md).

## Export to a new alias

Choose **Export / Quantize**, select an available source and enter a new output alias.
For a collection, use **Checkpoint in collection** to select a member or type
`@alias/path`. Paths start at the alias entry point, not the repository root.
The result is a native safetensors bundle containing text model weights, model
configuration and chat assets. The source files remain unchanged. Library
exports omit vision components. For supported multimodal models, use the
[CLI with `export --images`](serving.md#export-a-portable-model) to include them.

Under **Base encoding**, choose **Copy unchanged** to keep the original weight
encodings. For GGUF this is the only option: use a `ggml` build and a complete
text model with a supported embedded tokenizer and chat template. The Library
does not write GGUF or accept a separate chat assets directory.

To quantize instead, choose a base codec and a **Tensor policy**:

- **Uniform** applies the base codec to eligible dense BF16 projections.
- **Balanced** increases precision across the early, middle and late thirds of
  the model. For 40 layers, the bands are indices 0–13, 14–26 and 27–39. Q4_K
  defaults to Q4_K → Q5_K → Q6_K; IQ4_XS uses IQ4_XS → Q5_K → Q6_K. Q5_K uses
  Q5_K → Q6_K → Q8_0, and Q6_K uses Q6_K → Q8_0 → Q8_0. Q8_0 offers Uniform.

Advanced settings can change the three Balanced codecs. The first must match
the base format and nominal bits per weight cannot decrease. **All layers** can
be unchecked to select zero-based layers or ranges in the GUI. Other layers are
retained; selecting a subset does not renumber the original layer bands.

Tensor names are interpreted by the model owner to identify projection roles.
Embeddings, output heads, normalization, bias and other protected state remain
unchanged. The current native encoding policy covers the existing SmolLM3,
Qwen3.5 text and Gemma4 text export families. Already encoded selected tensors
are not requantized, and incompatible row geometry fails with the tensor name.
Build availability comes from the actual direct encoders. See
[native export](serving.md#export-a-portable-model) for the command-line flow.

Export loads the full source into CPU RAM, plus scratch for the current tensor;
the copy buffer is not a RAM limit. The server owns one conversion at a time on
a separate worker thread. Progress includes loading/writing stages and the
current tensor. The detailed plan shows the actual per-tensor role, layer,
source and destination encoding, byte counts and reason. Cancellation takes
effect between loading stages/tensors and before publication. A completed atomic
publication remains successful even if cancellation arrives afterward.

The versioned Balanced recipe is Clumsy's progressive-layer policy. It is not
named `Q4_K_M` and does not claim to reproduce llama.cpp's architecture-specific
recipes or guarantee better perplexity for every model. The chosen policy and
resolved tier formats are embedded in the native output.

## Remove an alias or its files

**Remove from library** opens a preview. **Delete unused managed files** starts unchecked. Leaving it
unchecked removes the alias and keeps its files. Managed native outputs without
an alias remain in **Retained files**, where **Restore alias** makes them usable
again. Registered external server paths always retain their original files.

For shared Hub sources, the preview lists the captured snapshot files, explains
which references keep them, and estimates reclaimable payload bytes. Checking
the option removes only eligible selected files. Another alias or registered
model can protect a selected file. Another cached revision can keep its backing
blob even when this snapshot's pointer is removed, so a removed pointer does not
always reclaim weight bytes. Unrelated components, revisions and native exports
remain intact.

Registered model or adapter file entrypoints without a complete manifest retain
their containing component folder, including required configuration files and split
shards. Files in unrelated components remain eligible for cleanup.

This supports downloading a BF16 source, creating a quantized alias, then removing
the original cached weights. First wait for conversion to finish and unload any
model using the original source. Active operations and configured media sources
are checked again before removal. Cleanup uses the SDK's blob locks and rechecks
snapshot references; avoid concurrent writes from another application to that
shared cache, since its live readers are not tracked by Clumsy.

Removal intent is persisted before unlinking. If shutdown, a held lock or a
filesystem failure interrupts cleanup, the alias remains marked incomplete and
the same removal action retries the remaining work. It cannot be rebound or
silently downloaded again while removal is pending.

Use **Drafters** to add a local head or download one using the same library
aliases. `GET /api/library` adds `drafter` to recognized local candidates:
`kind` (`draft-mtp` or `draft-dspark`), target model types in `targets`,
proposal `ceiling`, and `donor_only`. A Qwen checkpoint with an MTP head
can serve both roles. These header hints are not a compatibility guarantee:
select **Attach** and [check the exact load](serving.md#inspect-model-configuration).

Review a chat model and open **LoRA adapter** to attach an adapter for this load.
Use it for the supported Linear LoRA/rsLoRA adapter contract; an arbitrary PEFT
method is not automatically supported. Clumsy full-rank exports are complete
checkpoints: select the exported checkpoint as the model source. They are not
attached as an overlay to another model. See [LoRA training and dense export](../training/lora.md)
and the [serving adapter contract](serving.md).

## Supported families and quantization

**Model library → Build support** is searchable by family, architecture and task. The task
pages open it with their relevant filter. Text architecture identities come from
the actual Auto registry; task-specific families publish descriptions beside their
implementation. The public `clumsy_transformer::catalog::families()` iterator and
`GET /api/discovery` expose these facts without loading a checkpoint.

The catalog distinguishes a standalone task from a model component and identifies
required server features. An available family describes this build's support; it
does not certify every repository, revision or hardware configuration.

The quantization catalog is generated from
`clumsy_compute::QuantizedFormat::ALL`. Codec geometry, compiled BF16 decoding and GGUF
import are separate facts. A repository filename may name a mixed quantization
preset rather than one tensor encoding. See the [quantized-model guide](../models/quantized-models.md)
and the linked capability tables for the supported registry and container mapping.

## Configure speech

Open **Speech → Configure** and choose the source role that matches the operation:

| Goal | Main source | Additional source |
| --- | --- | --- |
| Speak with stock named voices | Qwen3-TTS CustomVoice | None |
| Speak with prepared model-bound voices | Qwen3-TTS Base | A compatible saved voice |
| Design a voice and save it | Qwen3-TTS Base | Qwen3-TTS 1.7B VoiceDesign in the designer field |

VoiceDesign is not a replacement for the main Base or CustomVoice field. The
guided role descriptions and example sources come from the family owner. Acquire
the chosen sources in the Library, select their aliases, then configure the speech
profile. The **Speech** page uses that active profile for design and synthesis.
See [speech output](audio-speech.md) for codec, language, voice and model-size limits.

## Device selection

The server enumerates devices before accepting requests, without creating an
execution context or loading kernels. A new profile prefers the first discovered
CUDA device, then HIP, then CPU. A saved setting or explicit override takes
precedence. This preference is deterministic, not a benchmark or a memory-fit test.

Device suggestions include the selector, hardware name, target and total memory
where the driver reports them. They do not report free VRAM. Runtime memory use
and admission remain separate checks. A build without a backend cannot offer it
merely because a physical GPU is installed.

## Management endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /api/discovery` | Startup device inventory, preferred device, model family/role descriptions and quantization metadata |
| `GET /api/library` | Recorded sources, alias bindings, availability and acquisition status |
| `POST /api/library/inspect` | Bounded repository metadata and file/group suggestions, without weight acquisition |
| `POST /api/library` | Register an alias and optionally start its selected-file acquisition |
| `GET /api/sources/complete` | Complete aliases, local server paths or Hub repository paths |
| `POST /api/sources/normalize` | Normalize a copied Hub location without network access |
| `GET /api/library/encoding` | Available direct encoders, policies, tiers and export requirements |
| `GET` / `POST /api/library/exports` | Observe or start an export to a new alias. For an unchanged copy, omit `encoding` or set it to `null`, e.g. `{"source":"@model","alias":"model-copy"}` |
| `GET /api/library/exports/{id}` | Conversion status and detailed tensor plan |
| `POST /api/library/exports/{id}/cancel` | Request cancellation before publication |
| `POST /api/library/removal-plan` | Preview selected-file retention and reclaimable bytes |
| `POST /api/library/remove` | Remove an alias, optionally deleting eligible unused files |
| `POST /api/library/restore` | Restore a retained managed allocation under an alias |

For Hub locations, use the normalized `source` with its separate `revision`,
`subfolder` and `file` fields. A pasted URL returns a repository URL, not a
bare ID. Preserve `subfolder: ""` (explicit root) separately from `null`
(no folder specified). When registering reviewed files, keep this source and send the
inspection's pinned `revision` so later branch changes cannot move the selection.
To narrow the children of a selected Hub tree URL, send that URL as `q` to
`/api/sources/complete` and the text typed after it as `prefix`.

For example, register existing server files and preview the alias as a text model:

```sh
curl --fail http://127.0.0.1:8000/api/library \
  -H 'Content-Type: application/json' \
  -d '{"alias":"my-chat","source":"/models/my-checkpoint","download":false}'

curl --fail http://127.0.0.1:8000/api/models/resolve \
  -H 'Content-Type: application/json' \
  -d '{"model":"@my-chat"}'

curl --fail --get http://127.0.0.1:8000/api/sources/complete \
  --data-urlencode 'q=@my' --data-urlencode 'scope=library'
```

The text-specific [inspection and download endpoints](serving.md#discover-and-prepare-models)
continue to prepare chat assets through their loader. Library acquisition can
store image, speech or adapter assets without advertising them as chat models in
the OpenAI model list.
