# clumsy-inference

Run local chat, image generation, transcription, speech synthesis and embeddings.
Use Clumsy Studio in your browser or connect an OpenAI-compatible client.

**[Read the online inference guide](https://wireless4024.github.io/clumsy-tensor/inference/index.html)**
to start the released server, add a model and open your first chat.
For the code in this checkout, see the [local guide](../docs/src/inference/index.md).
To pull the public image, follow the [Docker instructions](../docs/src/inference/docker.md).

## Start

With the executable installed:

```sh
clumsy-inference serve
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The server starts empty;
choose **Use a local model** or **Download a model** in Chat. Review the
source, then load it for chat. **Model library** lets you prepare files without
loading them. The guide walks
through a first conversation and explains the difference between downloading
files and loading a model.

## Choose a guide

| Goal | Guide |
| --- | --- |
| First chat or a container launch | [Start here](../docs/src/inference/index.md) |
| Image chat, image generation, speech, transcription or embeddings | [Use models](../docs/src/inference/using-models.md) |
| Connect another application | [OpenAI clients](../docs/src/inference/openai-clients.md), [Open WebUI](../docs/src/inference/openwebui.md) |
| Profiles, memory, aliases, adapters or API details | [Reference](../docs/src/inference/reference.md) |
| Check support in this executable | **Model library → Build support** in the dashboard |

## Build or contribute

For source builds, follow [installation](../docs/src/getting-started/installation.md#inference-cli)
and select the [features](../docs/src/getting-started/features.md#transformer-and-inference)
for your backend and media tasks. [Current limitations](../docs/src/inference/limitations.md)
distinguishes available features from model/backend qualification.

Developers can use [manual checks](MANUAL_TESTS.md) and
[execution diagnostics](../docs/src/inference/execution.md).
See [third-party notices](THIRD_PARTY_NOTICES.md) before redistributing a build.
