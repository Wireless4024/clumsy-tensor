# Runtime and dashboard dependencies

The serving implementation uses separately compiled Rust crates through their
public APIs. Original Clumsy application code remains `MIT OR Apache-2.0`.
These Rust dependencies retain their own terms; no source from the packages in
this table is vendored into the inference crate.

| Dependency | Use | Declared license |
| --- | --- | --- |
| [Hyper 1.12.0](https://crates.io/crates/hyper/1.12.0) | HTTP/1 protocol engine with Clumsy-owned socket and timer bridges | MIT |
| [Tokio 1.53.3](https://crates.io/crates/tokio/1.53.3) | Outer current-thread runtime for nested Clumsy execution and optional Hub transport; bounded MPSC, one-shot replies and notifications | MIT |
| [futures-util 0.3.34](https://crates.io/crates/futures-util/0.3.34) | Future combinators and selection | MIT OR Apache-2.0 |
| [async-openai 0.43.0](https://github.com/64bit/async-openai/tree/async-openai-v0.43.0) | Development-only stock SDK examples and HTTP compatibility tests through public typed APIs; no SDK source copied or forked | MIT |
| [Multer 3.1.0](https://crates.io/crates/multer/3.1.0) | Bounded multipart image and audio parsing | MIT |

The Clumsy runtime supplies the local executor, TCP readiness, timers and Unix
signal notification. Its separately compiled polling, socket and signal
registration dependencies are identified in the
[runtime's notices](../clumsy-runtime/THIRD-PARTY-LICENSES). The plain
HTTP server does not configure a TLS transport. Optional HF Hub downloads use
the transformer's Hub dependency directly in the outer Tokio runtime, with their
own transport dependency graph and internal transfer workers. The workspace uses
a modified Apache-2.0 `hf-hub 1.0.0` package to keep Xet progress tasks owned by
their transfer futures; its source, backport and full license are recorded in
the [vendored package notices](../vendor/hf-hub/THIRD_PARTY_NOTICES.md).

The crate versions named here are the ones `Cargo.lock` records. A manifest
accepts compatible later releases unless it pins one with `=`. Binary distribution should account for the notices
in the actual resolved dependency graph, including optional Hub/TLS dependencies.
This table identifies these integration dependencies, not a complete audit of
every optional application bundle.

## Avoiding the two MPL dependencies

With the default inference features and no overrides, Logforth's text layout
and the Hub's Xet runtime use registry `colored 3.1.1` (MPL-2.0). Xet also
reaches registry `option-ext 0.2.0` (MPL-2.0) through `dirs-sys`.

**Building a fork of this repository?** Keep the root `Cargo.toml`, `Cargo.lock`
and `vendor/` together and build with `--locked`; no extra setup is needed.
The workspace uses an [independent terminal formatter](../vendor/terminal-color/README.md)
in place of registry `colored`, and a [patched `dirs-sys`](../vendor/dirs-sys/THIRD_PARTY_NOTICES.md)
that does not depend on `option-ext`. Both are `MIT OR Apache-2.0`.

**Using Clumsy as a dependency in another workspace?** Cargo only honors
[patches from the consuming workspace root](https://doc.rust-lang.org/cargo/reference/overriding-dependencies.html#the-patch-section).
Add these entries to **your root `Cargo.toml`**, replacing `<commit>` with the
same full Git SHA containing both replacements. Neither crate needs to be
published to crates.io.

```toml
[patch.crates-io]
colored = { git = "https://github.com/Wireless4024/clumsy-tensor.git", rev = "<commit>" }
dirs-sys = { git = "https://github.com/Wireless4024/clumsy-tensor.git", rev = "<commit>" }
```

For a local checkout, use `path = "../clumsy-tensor/vendor/terminal-color"` and
`path = "../clumsy-tensor/vendor/dirs-sys"` respectively, **instead of** `git`
and `rev`. Adjust the paths relative to your root manifest.

Refresh your application's lockfile with `cargo update -p colored -p dirs-sys`.
Run `cargo tree --locked` with the features and target you ship. Check that
`colored v3.1.1+clumsy` and `dirs-sys v0.5.0` come from the selected Git
revision or local paths, that no registry `colored` remains, and that
`option-ext` is absent. Commit the verified application lockfile. The color
adapter implements the surface used by Xet and Logforth, not the entire
registry API; check any other `colored` callers in your workspace too.

## RGBA reference-image resizing

The reference aspect/area calculation in `src/server/image_generation/edit.rs`
adapts `calculate_dimensions` from Hugging Face Diffusers revision
`d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`,
[`pipeline_qwenimage21.py`](https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py).
Its notice is Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights
reserved., under Apache-2.0. The local file retains that notice. Changes are
explicit output-area sizing, checked side/pixel caps and ordered bounded multipart
upload validation. The complete license is included in [LICENSE-APACHE](LICENSE-APACHE).

`src/server/image_generation/edit/resize.rs` adapts the RGBA8 Lanczos path from
Pillow **13.0.0**, commit `293218ad059d994baf1777d882911bed6a49704a`:

- [Resample.c](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/src/libImaging/Resample.c)
- [Convert.c](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/src/libImaging/Convert.c)
- [ImagingUtils.h](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/src/libImaging/ImagingUtils.h)
- [Image.py](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/src/PIL/Image.py)

Pillow is MIT-CMU licensed. Its complete license and copyright notices are
included in [LICENSE-PILLOW](LICENSE-PILLOW); the Rust adapter retains the
relevant file notices. Changes are bounded Rust slice processing, checked
geometry and allocation, and a single full-image RGBA8 Lanczos entry point.
It preserves premultiplication, coefficient rounding, conditional axis order,
per-axis byte clipping and unpremultiplication. Other modes, filters, crop boxes
and `reducing_gap` are not implemented. The package license expression includes
this separately licensed adaptation.

`tests/fixture_generators/pillow13_rgba_resize.py` is an original driver calling
Pillow's public API. The small JSON golden cases contain generated pixel data
and actual Pillow results; they cover alpha, both axis orders, up/downscaling,
single-axis resizing and the unchanged-size path.

## Native WebM/Opus ingress

The optional `audio-io` feature links these unmodified dependencies through their
public APIs:

| Dependency | Use | License |
| --- | --- | --- |
| [webm-iterable 0.7.1](https://crates.io/crates/webm-iterable/0.7.1) and [ebml-iterable 0.7.1](https://crates.io/crates/ebml-iterable/0.7.1) | Bounded EBML/Matroska tag iteration | MIT |
| [opus 0.4.0](https://crates.io/crates/opus/0.4.0) | Safe libopus encoder/decoder bindings | MIT OR Apache-2.0 |
| [opusic-sys 0.7.7](https://crates.io/crates/opusic-sys/0.7.7) and its bundled libopus 1.6.1 | Native codec implementation, built with CMake and a C compiler | BSD-3-Clause |

Complete notices for these codec/container components, using the MIT option for
the Rust opus binding, are retained in
[LICENSE-AUDIO-DEPENDENCIES](LICENSE-AUDIO-DEPENDENCIES). Binary distributors must
include the corresponding dependency notices; the source-package license
expression does not replace the linked codec's terms. The build uses the
dependency's ordinary bundled codec configuration, without its optional
DRED/OSCE features.

`src/audio_input/webm.rs` is original integration code implementing the
[Matroska A_OPUS mapping](https://www.matroska.org/technical/codec_specs.html#a_opus),
[EBML framing](https://www.rfc-editor.org/rfc/rfc8794.html) and
[Opus identification header](https://www.rfc-editor.org/rfc/rfc7845.html#section-5.1).
It does not copy the dependencies' block/lacing helpers or codec implementation.
Its unit recordings are generated through libopus and WebmWriter public APIs.

## WAV ingress resampling

`src/audio_input/resample.rs` adapts the Hann-windowed sinc coefficient and
zero-padded convolution algorithm from TorchAudio **v2.9.1**:
[`functional.py`](https://github.com/pytorch/audio/blob/v2.9.1/src/torchaudio/functional/functional.py),
functions `_get_sinc_resample_kernel`, `_apply_sinc_resample_kernel` and `resample`.
TorchAudio is BSD-2-Clause, Copyright (c) 2017 Facebook Inc. (Soumith Chintala).
All rights reserved. The complete notice, conditions and disclaimer are included
in [LICENSE-TORCHAUDIO](LICENSE-TORCHAUDIO).

The Rust adaptation uses compact per-phase support, bounded mono 8–48 kHz
ingress, F64 coefficient/accumulation arithmetic, integer ceiling output length,
a bit-preserving 16 kHz bypass and explicit normalized-output saturation.
`tests/fixture_generators/torchaudio_resample.py` executes the unchanged donor
functions through their original AST nodes; `tests/data/torchaudio_resample.json`
records actual F64 CPU results for exact F32 inputs. The test driver sets F64
as the donor's default scalar dtype to avoid rounding the output length before
ceiling. Coprime dense donor allocations are excluded from the golden suite;
separate Rust tests cover their exact counts and bounded processing.

The shared `src/audio_input.rs` ingress supplies both Whisper and Qwen3-ASR.
Backend selection and request orchestration call the public APIs of the
separately compiled `clumsy-transformer` package; its model/processor and
optional speech-fixture provenance is recorded in its
[third-party notices](../clumsy-transformer/THIRD_PARTY_NOTICES.md).
The extraction preserves the TorchAudio notice and license above.

## Clumsy Studio artwork

The inline SVG sprite in [Studio](src/server/studio/index.html) is from the
Clumsy Studio design (Lucide, including icons derived from Feather). The
[ISC and MIT notices](src/server/vendor/Lucide-LICENSE.txt) are also served
at `/vendor/Lucide-LICENSE.txt` and linked from Help. Studio uses system fonts.

The [sample lake image](src/server/studio/assets/lake.webp) was generated
with ChatGPT and supplied with the Studio design.

## Embedded Alpine CSP build

The dashboard includes the unmodified `dist/cdn.min.js` payload from
[`@alpinejs/csp` 3.17.5](https://registry.npmjs.org/@alpinejs/csp/-/csp-3.17.5.tgz),
published from Alpine commit `8d3d9a2f98385d4c879f4b5be080a0221279ed4d`
([tag v3.17.5](https://github.com/alpinejs/alpine/tree/v3.17.5)). Its local destination
is [src/server/vendor/alpine-csp-3.17.5.min.js](src/server/vendor/alpine-csp-3.17.5.min.js).
It is served from the binary at `/vendor/alpine-csp-3.17.5.min.js`; browsers do not
contact a CDN. The CSP evaluator supports the existing self-only script policy
without adding `unsafe-eval`. Original dashboard components are separate files.

The published payload bundles `@vue/shared` and `@vue/reactivity` **3.5.41**, as
identified by its retained bundled-license comments. Alpine and these Vue portions
are MIT-licensed. Complete upstream license texts from
[Alpine v3.17.5](https://github.com/alpinejs/alpine/blob/v3.17.5/LICENSE.md) and
[Vue v3.5.41](https://github.com/vuejs/core/blob/v3.5.41/LICENSE) are retained in
[src/server/vendor/licenses.txt](src/server/vendor/licenses.txt). The executable
also embeds and serves these texts at `/vendor/licenses.txt`, so the required
notices accompany the bundled browser code. The crate license expression includes
the separately licensed MIT portions; original Clumsy code retains its dual license.
