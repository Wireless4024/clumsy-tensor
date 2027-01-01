# Running tests

Start with plain Cargo and the package that owns the changed behavior. Run from
the workspace root:

```sh
cargo fmt --all --check
cargo clippy --locked -p clumsy-nn --all-targets -- -D warnings
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-nn --test layers
```

Use `--lib` for unit tests or `--test <target>` for a named integration test;
select a function with `-- --exact <name>`. Drop the target selector to run the
package's ordinary suite. Use `cargo test --doc -p <package>` for doctests alone;
`--all-targets` links examples and benches and does not run doctests. For library
documentation, use `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p <package>`.

The checkout's Cargo configuration defaults `RUST_MIN_STACK` to 16 MiB for
Rust test threads without overriding an existing setting. On Windows the
executable's main-thread stack is separate; see [Windows setup](../getting-started/windows.md).
Use libtest's default thread count for ordinary CPU tests. Follow an explicit
thread limit when a native or manual recipe calls for one.

Use the features of the configuration you changed, not a workspace feature union.
For example, check the core-only compute library in isolation (workspace feature
unification can enable `alloc` and `std`):

```sh
cargo check --locked -p clumsy-compute --no-default-features --lib
```

For backend, serialization or other optional interfaces, select the owner's
relevant features on the same check. Reuse the same feature set and profile
across checks where possible. Don't enumerate feature combinations, wrap Cargo,
or schedule rustc: Cargo already owns that work, and each added feature
combination can leave another build graph on disk.

## Cross-architecture Clippy

For an integration check without running the GPU suites, use the fixed lint
matrix. `--all-targets` alone checks a package's build targets (including tests
and examples), not every CPU or GPU architecture.

```sh
cargo xtask clippy --list
cargo xtask clippy
cargo xtask clippy --case clippy-wasm32
cargo xtask clippy --case clippy-macos
cargo xtask clippy --case clippy-amdgcn-wave32
```

Each case uses `cargo clippy --locked --keep-going` with `-D warnings`. The host
checks cover the workspace's default members, then the driver through Transformer
with no backend, CUDA, HIP and combined features. The combined case also enables
WGPU, GGML, tracing and driver profiling. The kernel checks select `clumsy-compute`
and every kernel family as libraries, not host tests: generic AArch64 Linux,
the workspace NVPTX target, AMD wave32 and wave64, and the Rust SPIR-V donor.
Linting the donor does not verify lowered shaders or run kernels.

`clippy-wasm32` lints the [interactive book](documentation.md#interactive-book)'s
Compute, Tensor and NN libraries together for `wasm32-unknown-unknown`. It uses
the pinned nightly's `rust-src`, no default features and `fast-cpu-compile`.
This catches warnings hidden by native-only callers. It does not run a browser
or replace the `wasm32-book` release build.

`clippy-macos` checks the Apple Silicon build of `clumsy-bench` with WGPU and
no default features. It lints the runtime, GPU driver, WGPU backend and Tensor
libraries explicitly, so a warning in a dependency cannot slip past the example.
Install the target with `rustup target add aarch64-apple-darwin`. On a non-Apple
host, the check uses [the cross build's C headers and compiler](../getting-started/cross-compiling.md#macos)
for zstd: provide `clang` or set `CC_aarch64_apple_darwin`. Clippy does not link
the executable, check macOS imports or run Metal.

Use the [pinned toolchain](../getting-started/installation.md#rust-toolchain)
with Clippy, `rust-src` and the NVPTX target. No GPU is needed. Independent
architectures share the CPU budget (`CARGO_BUILD_JOBS` can lower it) and use
separate directories under `target/clippy/`. All selected cases report before
the command exits. `CLIPPY_FAIL` includes the case and its diagnostics;
`CLIPPY_UNVERIFIED` identifies an unavailable target prerequisite. Either makes
the command fail. Use the name in the report with `--case` for a focused rerun.

## Async forwarders

The workspace denies `clippy::redundant_async_block` for redundant async
**blocks**. To inspect `async fn` bodies and `async |…|` or `async move |…|`
closures, run the advisory scanner from the workspace root:

```sh
python3 tools/scan-async-forwarders.py                # Changed Rust files, including new files
python3 tools/scan-async-forwarders.py clumsy-nn/src  # Or a specific file or directory
```

The scanner uses the pinned `rust-analyzer` syntax tree without expanding
macros or evaluating `cfg`. A `warning[tail-await]` means the entire body is
`expr.await` or `return expr.await;`, including closures without braces.
An earlier await in the same body, even in an argument or method chain,
rules it out. Awaits in nested functions, closures or async blocks belong to
those bodies instead.
Findings do not fail the command. Before returning the future directly, check
whether constructing it at call time rather than first poll would run side
effects early or leave it borrowing a callback's local inputs.

Compilation, not the number of warnings, checks recursion depth. For example,
to check the shared decoder and training paths with tracing enabled:

```sh
cargo check --locked -p clumsy-transformer -p clumsy-nn \
  --features ggml,fastrace,parquet,image-io \
  --example wikitext_train --test multimodal --test qwen3_5 --test moe
```

## Faults on a gang

After a change to the launcher or the lifeline of a
[gang](../runtime/gangs.md), hurt one from outside and hold each ending
against the guide:

```sh
cargo xtask gang-fault host                   # every fault, members started by the launcher
cargo xtask gang-fault host --started-by run  # the same, members started by one shell
cargo xtask gang-fault netns                  # across two network namespaces: sudo and ip
cargo xtask gang-fault netns cut-link         # one fault
cargo xtask gang-fault containers             # across two containers: Docker, sudo and ip
cargo xtask gang-fault containers --wire eno1,eno2  # the same, over the cable between two ports
cargo xtask gang-fault slurm                  # as one Slurm step over two nodes: Slurm and munge under /usr
cargo xtask gang-fault guests --kernel FILE   # across two guests under KVM: QEMU, busybox, mke2fs and a kernel image
```

Each table takes about a minute once the launcher is built, and about two
over a cable, whose ports take seconds to agree before each fault. The
[guide](../runtime/gangs.md#hurt-a-gang-on-purpose) says what every fault
does and how its job has to end. It is a focused check on one Linux machine,
and no case of the release suite.

## Pre-release checks and manual tagging

Run the fixed release suite when a release candidate is selected for
qualification, **before** manual tagging. It is not a per-change, commit or
review gate. During development, use focused Cargo checks for the affected
behavior. No tag or clean worktree is needed to diagnose a release failure.

```sh
cargo xtask test --list
cargo xtask test                    # lint matrix first, then build, runtime and SDK cases
cargo xtask test --case cpu-default # one case on its runner, or a focused rerun
```

The first case runs the same [Clippy matrix](#cross-architecture-clippy) as
`cargo xtask clippy`. A failed or incomplete matrix stops the suite before
expensive builds. The remaining cases run in order and stop at the first
failure. `--case` runs only the named case, not the preceding checks.

The two `cpu-ggml-trace` targets share one Cargo invocation so Cargo can compile
them in parallel. Cargo still runs the two test binaries in sequence, and
each must pass its one exact test.

A CUDA or HIP case asks the driver for its backend's devices, takes the first one
that is not integrated with the host processor, and shows only that card to
the tests, which open device zero. A device its driver reports as integrated
is never chosen; only HIP reports that. When a backend has no such card, the
case prints `RELEASE_TEST_UNVERIFIED` instead of failing, with the reason: the
driver could not list devices (and its error), it listed only integrated
ones, or it listed none. The suite then ends with `RELEASE_SUITE_UNVERIFIED`,
naming the cases; that is not a suite pass.
`RELEASE_TEST_DEVICE` names the card each CUDA or HIP device case ran on.
On a CUDA card from `sm_80` to `sm_88`, `cuda-math` runs without the tests that
need `sm_89` and is reported unverified when the rest pass: an image for an
older processor
[does not export](../features/clumsy-kernels.md#kv-cache-and-encoded-attention)
FP8 attention or the larger FP8 matrix tiles. Among the targets this case runs,
a CUDA device test that calls them carries `cuda_sm89_` in its name, which is
what the suite skips, and the `fp8_attention` target has no other CUDA device
test. Below `sm_80` the case does not run and is reported unverified: its
`mma_gemm` tests need the native TF32 and F16 matrix tiles, which start at
`sm_80`.

Device cases never read a caller's image directory; a run builds the images
it loads, each backend into its own fresh store under
`target/kernels/release-test/`. A run leaves its stores in place; delete that
directory to reclaim the space. CUDA's built-in kernels are compiled with the
test. The first CUDA case of a run also assembles every family with
`cargo xtask cuda --all-families --ggml --sm <target> --ptx <level> --release --out-dir <store>`
for the chosen card's target, at the PTX level of the workspace's NVPTX
`target-feature` flag, and every CUDA case is given that store. A test that
takes an image directory runs those cubins; a test that opens the card
without one runs the built-in kernels.
HIP's built-in kernels are code objects the host build embeds from an image
store, so the first HIP case of a run publishes them for the chosen card's
processor with
`cargo xtask amdgpu --gfx <processor> --all-families --ggml --out-dir <store>`.
The HIP cases embed from that store, run those kernels and ignore
`CLUMSY_AMDGPU_<FAMILY>` selectors.

`spirv-artifacts` builds every family with `cargo xtask spirv --locked --verify --store <store>`.
`wgpu-pipelines` embeds that same verified store, building and verifying it first
when run alone. It chooses the first hardware Vulkan adapter with SPIR-V
passthrough (integrated or discrete). Without one the case is unverified.
`WGPU_PIPELINE_EXCLUDED` identifies records outside the adapter's grants;
`WGPU_PIPELINES` counts compiled and excluded records per family. A driver
error, missing family or zero pipelines compiled overall fails the case.
Subgroup admission can run a lane-order probe. The case does not dispatch the
published kernels, compare numerical results or qualify WGSL.

If the backends live on different machines, run the named cases separately
on the appropriate runners. Missing prerequisites are not passes. Fix failures
and commit the fixes, then run the final checks on clean checkouts of the same
candidate commit. Keep the case results with its SHA (`git rev-parse HEAD`) and
the checkout's active compiler (`rustc --version --verbose`). Only after all
required cases pass, manually tag that exact commit. `xtask test` does not read,
create, move or push tags.

| Case | Scope and prerequisites |
| --- | --- |
| `clippy` | All [host and cross-architecture lint cases](#cross-architecture-clippy). |
| `cpu-default` | Default Transformer → NN → Tensor model loading and forward on CPU. Prepare the small model fixtures with `cargo xtask fixture` first. |
| `cpu-ggml-trace` | CPU GGML decode/matmul against the tracked reference and `fastrace` span assertions. No model fixture setup required. |
| `wasm32-book` | Build `clumsy-tensor` and `clumsy-nn` together in release mode for `wasm32-unknown-unknown`, with `fast-cpu-compile` and no default features. The pinned nightly builds `std` from `rust-src`. This checks library compilation only: no browser, GPU or playground compiler required. |
| `spirv-artifacts` | [Post-build validation](../backends/spirv.md#verify-the-published-spir-v) of all published SPIR-V records. Requires the [shader toolchain](../backends/spirv.md#prerequisites), not a GPU. |
| `wgpu-pipelines` | Create a [WGPU](../backends/wgpu.md) pipeline for every compatible SPIR-V record, including fallbacks. Requires the same toolchain and a Vulkan 1.2 or newer hardware adapter with passthrough. |
| `cuda-cublaslt` | Native Tensor vendor GEMM and custom fallback on the CUDA card. Requires cuBLASLt with its `cublasLt.h` and libclang for the generated bindings, and `ptxas` for the cubin directory the run builds. |
| `cuda-families` | [Native family qualification](#native-family-qualification) on the CUDA card. |
| `cuda-math` | The `cuda_` device tests of the Tensor math targets: pointwise, reductions, indexing, normalization, spatial, packed, attention, GEMM and AdamW, plus the CUDA-only `division`, `jvp_extrema` and `unary_shortcuts` targets. |
| `hip-hipblaslt` | Native Tensor vendor GEMM and custom fallback on the HIP card. Requires hipBLASLt and the AMDGPU image toolchain. |
| `hip-families` | [Native family qualification](#native-family-qualification) on the HIP card. |
| `hip-math` | The `hip_` device tests of the shared Tensor math targets, without the three CUDA-only ones. |
| `cuda-vendor-sdk` | Driver build with `cublaslt,vendor-header,vendor-library`. Requires libclang and the prefetched managed CUDA SDK payloads. No GPU dispatch. |
| `hip-vendor-sdk` | Driver build with `hipblaslt,vendor-header,vendor-library`. Requires libclang, the managed ROCm selection and prefetched payloads. No GPU dispatch. |

The SDK cases build offline and ignore installed SDK roots for the selected
backend. To populate a cold cache and run the check in one command:

```sh
CLUMSY_VENDOR_ACCEPT_LICENSES=1 cargo xtask test --case cuda-vendor-sdk --prefetch-vendor
CLUMSY_VENDOR_ACCEPT_LICENSES=1 CLUMSY_ROCM_ARCH=gfx120X-all \
  cargo xtask test --case hip-vendor-sdk --prefetch-vendor
```

For each selected SDK case, prefetch builds the driver once with managed
acquisition permitted by the existing [resolver policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-vendor/README.md#prefetch-offline-builds-and-relocation),
then checks the same driver offline. Both passes use Cargo's selected target,
the driver's cache (or `CLUMSY_VENDOR_CACHE`), and the same manifest and features.
Neither accepts an installed SDK in place of the managed payload. The flag does
not override offline settings or grant download permission. With a warm cache,
omit the flag and license variable to run only the offline check; keep the same
target, cache and ROCm architecture or manifest.

The release command does not prepare model fixtures or clean other build artifacts. It runs explicit Cargo
commands; run other focused checks directly when the release changes an
optional path outside these cases.

## Pre-commit hook

```sh
git config core.hooksPath tools/githooks
```

The optional hook checks staged whitespace and working-tree formatting. Run
strict Clippy and affected tests directly; the hook does not build packages.

## Runtime-neutral async tests

Use `clumsy_compute_macros::test` for async tests that can run on the calling thread:

```rust
use clumsy_compute_macros::test;

#[test]
async fn local_work() -> Result<(), std::io::Error> {
    let value = async { Ok::<_, std::io::Error>(42) }.await?;
    assert_eq!(value, 42);
    Ok(())
}
```

The test crate needs `clumsy-compute-macros` and, for async bodies, `clumsy-runtime`
as dependencies, normally dev-dependencies. A crate that already depends on
`clumsy-tensor` can use `#[clumsy_tensor::test]` and `#[clumsy_tensor::main]`
instead; they run through `clumsy_tensor::block_on` and need no other dependency. The attribute wraps async bodies in
`clumsy_runtime::run`; synchronous tests pass through unchanged. The main attribute
uses the same owned local runtime entry point. Local `!Send` futures remain
supported.

Ordinary Rust test signatures, `Result`, `cfg`, `ignore`, and `should_panic`
semantics remain in effect. The attribute takes no arguments and inserts no awaits.
Use it at a top-level entry point; code already inside a runtime should await its
APIs directly. `block_on` also creates the owned runtime. A passing default
macro test does not establish which I/O backend ran. Use an explicit
`Runtime::builder().backend(Backend::IoUring).build()` for native qualification
and `Backend::Poll` for fallback coverage. Native-only tests are ignored with a
host requirement and must be run explicitly; unavailable io_uring is not a pass.

## Generated binary fixtures

Prepare fixtures **once**, then run tests. Tests never invoke Python or download
models. Repeating setup reuses completed inputs. Ordinary `cargo test` ignores
external-reference consumers and needs no Python.

On Ubuntu 24.04, install the system prerequisites and a separate Python environment:

```sh
sudo apt-get update
sudo apt-get install python3.12 python3.12-venv build-essential ca-certificates git
bash tools/install-test-references.sh cuda
cargo xtask fixture
```

Use `cpu` instead of `cuda` if no NVIDIA GPU is available. CPU setup prepares
GGML and NumPy inputs and seeded HF checkpoints for inference tests. It cannot produce
CUDA numerical answers: transformer parity and FP8 reference tests need those
answers prepared on a CUDA machine, even when Rust consumes them on CPU.
Setup reports that missing surface rather than substituting CPU answers.

**Python requirements:** Python **3.12 or newer**; the inspected/tested interpreter
is **3.12.3**. The pinned NumPy requires at least 3.12. The installer needs Bash,
`python3`, and its `venv`/pip support; it uses binary wheels, not source builds.
The default environment is `.venv-test-references`, which xtask finds automatically.
It never changes system Python, `PATH`, or shell profiles. An existing environment
can be selected with the optional `CLUMSY_TEST_PYTHON=/path/to/python` override.
The installer refuses an existing destination; it does not reinstall on test runs.

| Producer | Required software |
| --- | --- |
| `clumsy-compute/tests/fixture.py` | Python standard library and a C11 compiler with `_Float16` (the Ubuntu `build-essential` package suffices). Downloads two hash-checked files from the pinned llama.cpp revision, compiles the upstream C encoder/decoder and saves exact reference bytes. No PyTorch, GPU or model download. Optional positional argument: existing pinned llama.cpp checkout. |
| `clumsy-nn/tests/fixture.py` | `numpy==2.5.5`; default recipe writes NPY v1/v3 interoperability inputs. |
| `clumsy-tensor/tests/fixture.py` | `torch==2.13.0+cu130`, `safetensors==0.8.0`, `transformers==5.20.1`, Git and an NVIDIA CUDA GPU. Produces tensor/block FP8 arithmetic references. |
| `clumsy-transformer/tests/fixture.py` | `torch==2.13.0+cpu` or `2.13.0+cu130`, `numpy==2.5.5`, `safetensors==0.8.0`, `transformers==5.20.1`; CUDA BF16/FlashAttention references require an NVIDIA GPU supporting BF16 and FlashAttention (Ampere or newer). Default checkpoints are tiny, seeded and local; no pretrained weights are downloaded. |
| Optional model downloads | `huggingface_hub==2.4.0`, included in the base installer. |

The optional `qwen3-5-peft` transformer recipe needs `peft==0.22.0`, one of the
installer's requirements. An environment that lacks the package can add it
from binary wheels and recheck its dependencies:

```sh
.venv-test-references/bin/python -m pip install --only-binary=:all: 'peft==0.22.0'
.venv-test-references/bin/python -m pip check
```

The optional `image-processors` transformer recipe also needs Pillow 13.0.0 and
torchvision 0.28.0 with the matching Torch CPU/CUDA build; see its
[installation and execution commands](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#native-image-processor-checks).
The separate `clumsy-tensor/tests/bicubic_reference.py` driver needs Torch and
safetensors, without Transformers or image-codec packages.

The optional `qwen3-tts-codec` transformer recipe needs a **separate Transformers
4.57.3 environment** with tokenizers 0.22.2, huggingface-hub 0.36.0 and requests,
alongside the Torch/NumPy/safetensors producer. It imports unchanged pinned Qwen
decoder sources, saves nondegenerate seeded weights, and checks native F32
waveforms at 24 kHz. Its strict CPU/CUDA element gate is not the CPU BF16 text
perplexity allowance. See the [codec commands and optional stock checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-codec-f32).
Do not downgrade the main reference environment to run this recipe. The entry
point generates CPU answers and CUDA answers when CUDA is available; hold the
shared device lock once around its Python process. Backend-specific helper
commands in the recipe allow explicit CPU-only setup.

The optional `qwen3-tts-custom-voice` and `qwen3-tts-synthesis` recipes use that
same isolated environment plus the donor's audio import dependencies. They
download pinned source/tokenizer assets and generate tiny seeded weights, never
trained weights. Synthesis includes CustomVoice fixture preparation. See the
[CustomVoice, synthesis and sampling commands](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-customvoice-and-synthesis)
for environment setup, explicit backend selection and the retained stock failures.

The CUDA environment uses PyTorch's **cu130** wheel index and needs an NVIDIA driver
compatible with CUDA 13.0. The Python wheels provide their CUDA runtime; a separate
CUDA toolkit is not needed for these Python recipes. Clumsy's native image build
has its own [CUDA prerequisites](../backends/cuda.md). Direct base pins are in
`tools/test-reference-requirements.txt` and the installer; transitive dependencies
and wheel hashes are not locked.

Each owning crate has one entry point and keeps numerical helpers in
`tests/fixture_generators/`. Outputs live in its ignored `tests/fixtures/generated/`
directory, outside build cleanup. Inference reuses the transformer-owned inputs.
To work on just one crate:

```sh
.venv-test-references/bin/python clumsy-nn/tests/fixture.py
cargo test --locked -p clumsy-nn --no-default-features --test npy -- --ignored
```

For model consumers, see `clumsy-transformer/MANUAL_TESTS.md` and
`clumsy-inference/MANUAL_TESTS.md` in the checkout. GGML encode/decode and FP8
tensor/block references have focused Cargo commands:

```sh
cargo test --locked -p clumsy-compute --test ggml -- --include-ignored
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-tensor --no-default-features \
  --test fp8_reference -- --include-ignored
```

Default generated recipes use fixed owning-crate directories. Missing inputs fail the
selected test. To regenerate after changing a recipe or reference version, remove
only that crate's `tests/fixtures/generated/` directory and rerun its entry point.

**Full models are opt-in.** Pass the model URL, or an existing local model directory
(including an HF cache snapshot), instead of configuring checkpoint/reference paths:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py https://huggingface.co/Qwen/Qwen3.5-0.8B
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py https://huggingface.co/HuggingFaceTB/SmolLM3-3B
.venv-test-references/bin/python clumsy-nn/tests/fixture.py https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF
```

Models retain their Hub repository/file structure under the owning generated
directory. Local overrides are linked, not copied or modified. Transformer
fixture setup downloads only when the checkpoint is absent. Reuse the same
source offline; setup refuses a Hub request over a local link or a switch to a
different checkpoint for an existing fixture. If an existing download directory
has no recorded Hub origin, pass its local path instead. Treat the selected weights as
immutable: replacing or editing them requires a new fixture. Full HF references
run on CUDA and require memory for the actual model. The GGUF recipe downloads
only the IQ2_S and IQ3_S files; it does not load a 27B model in Python.
Full-model tests are registered as ignored `external_` tests. Select the desired
target explicitly with `--ignored external_`; ordinary `cargo test` does not run them.
No source editing or per-model environment configuration is required for those
standard full-model recipes. Opt-in speech tests document explicit local
checkpoint/reference paths in their own recipes so large cached audio weights
do not need to be copied into fixture directories.

**Optional extended FP8 fixtures** need additional packages, separately from the
small default recipes:

```sh
.venv-test-references/bin/python -m pip install -r tools/test-reference-fp8-requirements.txt
.venv-test-references/bin/python clumsy-tensor/tests/fixture.py fp8
.venv-test-references/bin/python clumsy-nn/tests/fixture.py fp8
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py fp8
```

These require the CUDA base environment, `compressed-tensors==0.20.0`,
`kernels==0.17.3`, `triton==3.7.1`, and `accelerate>=1.1.0` (Transformers' declared
minimum for `device_map`; no tested Accelerate pin is claimed). HF FP8 export
requires compute capability **8.9 or newer**. The tensorwide reference also loads
the HF kernel snapshot `03ae31933313f38fae2b050dbe2731024386c369`; a cold kernel
cache may require network access. These recipes do not download pretrained models
or train on a corpus. Their `external_` Rust checks keep the existing numerical
contracts and are excluded from broad suites.

## Manual-only expensive checks

`#[ignore]` is not a manual-only boundary: `--ignored` and `--include-ignored`
can select such tests. Expensive numerical sweeps, timing probes,
accuracy-characterization runs and known failing qualifications keep their
implementations but have their registration attributes commented out. Neither `--ignored` nor
`--include-ignored` can select these unregistered functions.

Known failing qualifications retain their assertions and a specific reason beside
each entry point. Keep passing controls registered, including separate reference
checks when only a combined check's consistency assertion fails. The
[transformer inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#manual-only-failing-qualifications)
lists the non-text model failures and distinguishes numerical drift, exact-code
differences and incomplete independent traces. Disabling registration does not
qualify the model or turn the recorded failure into a pass.

The per-crate inventories own each manual check's inputs and purpose:

- `clumsy-compute/MANUAL_TESTS.md`: arbitrary-precision reference matrices.
- `clumsy-tensor/MANUAL_TESTS.md`: costly numerical/timing checks, and external FP8 references.
- `clumsy-nn/MANUAL_TESTS.md`: external MXFP8 producers and full GGUF checkpoints; generated NumPy suite.
- `clumsy-transformer/MANUAL_TESTS.md`: full-model and external FP8 qualifications; generated tiny-model suites.
  It keeps the recipes that architectures share; each architecture's own recipes are in
  `clumsy-transformer/manual-tests/`, in a file named after its source module.
- `clumsy-inference/MANUAL_TESTS.md`: generated server/engine/rolling suite.
- `clumsy-misc/MANUAL_TESTS.md`: slow compression/streaming qualifications.

Find the owning source in the crate's inventory. Integration checks live under
`<package>/tests/`; library checks live in the owning module's test code and use
`--lib` with the fully qualified function name. To run a manual check,
deliberately uncomment only its `#[test]` or
`#[clumsy_compute_macros::test]` attribute, then select the exact function in a
release build. If the recipe passes `--ignored`, also restore that function's
commented `#[ignore = "..."]` attribute. Restore both comments after the run.
For the two compute reference matrices, the registration is
passed by the `decimal512` invocation of the local `width!` macro. For example,
after re-enabling the respective registrations:

```sh
cargo test --release --locked -p clumsy-compute --no-default-features \
  --features serde,std,alloc --test big_decimal_special \
  -- --exact decimal512::arb_rounding --nocapture
cargo test --release --locked -p clumsy-tensor --no-default-features \
  --test big_decimal_special -- --exact cpu512 --nocapture
```

Confirm the named test actually ran; an exact filter matching zero tests is not
verification. Comment the registration back out after the focused run. Keep
costly or manually approved probes out of automatic registration and list them
in the owning crate's inventory. Ordinary bounded CPU and hardware-gated GPU
correctness tests remain registered.

Reference checks require [fixture setup](#generated-binary-fixtures) even when
their execution is bounded.

## Higher-order numerical policy

`higher_order_smooth` and `higher_order_unary` retain analytic first-, second-
and third-order checks under both math policies, with unchanged tolerances.
Both policies also check exact scalar-versus-recorded edge parity for `Powf`
and `Powi` with exponents 0 and 1: the derivative returns zero or the incoming
seed without arithmetic. The remaining exact edge comparisons run with
`clumsy-compute/strict-math` because default scalar arithmetic may reassociate
across intermediates that the recorded graph materializes, changing overflow,
underflow or nonfinite results. For focused CPU checks of both policies:

```sh
cargo test --locked -p clumsy-tensor --no-default-features \
  --test higher_order_smooth --test higher_order_unary
cargo test --locked -p clumsy-tensor --no-default-features \
  --features clumsy-compute/strict-math \
  --test higher_order_smooth --test higher_order_unary
```

## Native qualification

Use Cargo's default profile and one backend at a time unless testing transfers between them.
A run on a card is a correctness check, not release qualification. Match the target to the attached
[CUDA](../backends/cuda.md) or [HIP](../backends/hip.md) device and ensure the
runner loads the matching kernel images. For example, run the Tensor and NN
checks that exercise configured activations, model execution and training replay on CUDA:

```sh
CLUMSY_DEVICE='cuda(0)' cargo test --locked -p clumsy-tensor \
  --features cuda --test activation_unswitch \
  -- --ignored --exact cuda_configured_activations_and_views --test-threads=1
CLUMSY_DEVICE='cuda(0)' cargo test --locked -p clumsy-nn \
  --features cuda --test cuda --test native_training_replay -- --ignored --test-threads=1
```

To also check training replay from `cuda(0)` to `hip(0)` and gradients back to
CUDA, point `CLUMSY_KERNEL_IMAGES` at a store with matching images for both
devices. Run the test alone: unrelated CUDA teardown can invalidate capture.

```sh
CLUMSY_DEVICE_LOCK=wait cargo test --locked -p clumsy-nn --no-default-features \
  --features cuda,hip,fast-cpu-compile --test native_training_replay -- \
  --ignored --exact cuda_combined_and_split_training_replay_match_eager_steps --test-threads=1 --show-output
```

Use the owner's named targets for shared dispatch, completion, and other backend
contracts. A host compile check does not count as device execution. For the
isolated external-image path, disable the owner's `built-in` default and select
the relevant features and image; don't run it in a combined built-in build.
For [driver profiling](profiling.md), select the backend and `profiling` on
`clumsy-gpu-driver`. For Tensor operation spans, also select Tensor's `fastrace`.
Neither requires SDK headers or is needed for ordinary backend tests.

### Native family qualification

`clumsy-kernels/tests/families.rs` dispatches each family's fixtures through the
production module owners, compares against CPU or independent reference results,
checks guard bytes and launch admission, and enforces an exercised-entry floor.
CUDA loads built-in PTX, or a cubin assembled from it when using `bundle`. HIP
loads code objects published by `cargo xtask amdgpu --gfx <gfx> --all-families`;
run that before building the HIP test. Decimal Tensor kernels are host-only.

```sh
cargo test --locked -p clumsy-kernels --features cuda \
  --test families -- --ignored --test-threads=1
cargo test --locked -p clumsy-kernels --features hip \
  --test families -- --ignored --test-threads=1
```

When changing the local CUDA build dependency itself, test it with its workspace
owner so the workspace lockfile selects the patched dependency:

```sh
cargo test --locked -p clumsy-kernels -p cudaforge --features clumsy-kernels/cuda
```

## Model reference comparisons

### Non-text BF16 and F32 references

Non-text model boundaries use the shared comparison in
[`clumsy-transformer/tests/support/numerics.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/support/numerics.rs).
The original tensor shape and physical dtype must match, and every value must
be finite before numerical differences are measured. Widening a BF16 tensor
for reporting does not turn it into an F32 reference comparison. A declared
source-precision boundary can also select the BF16 budget for an F32 result,
as described below.

For a BF16 reference, machine epsilon at one is `1/128`. The nominal element
budget uses twice that value and a scale derived from **all** reference
magnitudes, including zeros. For a nonempty tensor with `N` elements:

```text
magnitudes = sort(abs(reference))
quantile_index = floor(3 * (N - 1) / 4)
scale = min(sqrt(mean(reference^2)), magnitudes[quantile_index])
nominal[i] = (abs(reference[i]) + scale) / 64
allowed_outliers = max(1, floor(N / 1000))
```

The selected magnitude is the lower 75th percentile. Every nonempty tensor
permits at least one nominal overrun, including tensors shorter than 1,000
elements. An empty tensor has scale and allowed-outlier count zero. A BF16
comparison passes only when **all three** conditions hold:

- At most `allowed_outliers` elements exceed their nominal allowance.
- Every element satisfies `abs(actual[i] - reference[i]) <= 2 * nominal[i]`.
- Relative L2 error, `norm(actual - reference) / norm(reference)`, is at most
  **1%**.

The nominal relative tolerance is `1/64` (**1.5625%**), and its absolute
allowance is `scale/64`. The bounded tail permits a rare small overrun; the hard
element limit and relative-L2 limit still constrain local and tensor-wide
errors. Zeros participate in the percentile: when the selected magnitude is
zero, the absolute allowance is zero. An all-zero reference requires exact zero
output even though a nonempty tensor has an outlier-count allowance.

The percentile cap limits the influence of rare large reference values while
retaining an absolute allowance for ordinary half-zero ReLU outputs. It is a
distribution-based scale, not a guarantee that small features are protected
when large values dominate the reference population.

Genuine F32 reference comparisons retain the original F32 predicate
`abs(actual-reference) <= 3e-5 + 3e-5*abs(reference)`, with no nominal outliers
or additional BF16 allowance. Physical storage and semantic source precision
are separate: `Budget::Bf16DerivedReference` applies the BF16 policy only to an
explicitly identified BF16 rounding boundary subsequently widened or scaled in
F32. It requires matching physical F32 tensors and measures their **original
uncast values**. The declared Gemma `image.<index>.pool` observations in
[`tests/vision.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/vision.rs)
and [`tests/image_pretrained.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/image_pretrained.rs)
use this budget. Other F32 boundaries are not automatically reclassified by the
dtype of an earlier operation.

Pure-text model gates and the existing CPU **1% perplexity** rule remain
unchanged; perplexity does not qualify a hidden-state or speaker-embedding
tensor. Exact and same-implementation checks also have separate contracts.
`Budget::SameImplementation` retains the prior `3e-5` absolute and relative
element bounds even for BF16, with no bounded-tail allowance.
`Budget::Exact` requires equal finite values. Exact token IDs, masks, positions,
scheduling, transport and component-composition checks keep their owning
assertions.

Each comparison reports nominal `outside` count against `allowed_outliers`,
`hard_outside`, maximum absolute error, relative L2 and the worst indexed
discrepancy, including actual, reference, error, nominal and hard allowances.
`PASS(bounded_tail)` identifies a passing tensor with nominal overruns;
failure labels distinguish the hard-error, tail-count and relative-L2
conditions. A relative-L2-only failure can correctly report zero nominal
overruns and must not invent an element failure count. BF16 code-step distances
remain diagnostic rather than a separate acceptance rule. Historical counts
from the former `3e-5` BF16 gate do not determine pass or fail under this policy;
rerun the owning comparison with the selected reference and backend.

### Text-model reference gates

The Qwen3.5 test (`clumsy-transformer/tests/qwen3_5.rs`) compares saved PyTorch
BF16 logits and layer states. Native backends must match every element at the
test's strict tolerance. The CPU oracle rounds BF16 differently from PyTorch, so
a few percent of its logits miss that tolerance by design: the CPU test prints
the element-wise result as an `HF_DIAGNOSTIC` line and gates on perplexity
instead. On CPU the reference tokens' perplexity from Clumsy's logits must stay
within one percent of the perplexity the saved HF logits give. A CPU `HF_DIAGNOSTIC`
line is not a failure, and a tighter CPU element bound is not a goal;
non-finite values fail on every backend. Each `HF_PPL` line reports the number
of scored rows. Labels cross cached-step boundaries, and the full prompt's last
row uses a held-out continuation from the fixture, not a model prediction. The
tiny fixture checks schedule mechanics; the optional trained Qwen3.5-0.8B
fixture scores a tokenized sentence against same-weight HF CUDA answers.
The optional [PEFT adapter check](../training/lora.md#load-a-peft-adapter)
applies the logit gates to the tiny checkpoint with an adapter PEFT saved; its
reference holds no layer states.

For a trained CUDA cached chunk with multiple new tokens, the element-wise
reference runs HF with PyTorch Flash SDPA's lower-right causal mask. Each query
sees the prefix and new tokens up to its own position, just as in paged
attention. All logits and cache states in the chunk must match **that one
execution** at the usual `atol=rtol=3e-5`. Independently, the test uses stock
HF logits for every schedule: CUDA perplexity must stay within 1% and the top
token must agree at every position where HF leads its runner-up by at least
0.1 logits.

This is kernel-matched numerical parity, not a claim that every equivalent
SDPA implementation rounds identically. On the `5 + 1 + 2` Qwen3.5-0.8B
prompt, stock HF's materialized mask and the Flash causal mask differed by one
BF16 ULP in one layer-19 attention value on the final ` of`. The difference
propagated into later states without changing the next token, ` Paris`.

Every backend also prints `HF_KLD` lines: the per-position KL divergence of
Clumsy's token distributions from the saved HF logits', summarized as mean,
median, 99th percentile, maximum with its position, and the top-token agreement
over positions where the reference's top token leads by a margin (nearest-rank
percentiles). The KL values are diagnostic: a maximum far above the median
can reveal a damaged position that a perplexity average hides.

## Cleaning build artifacts

Preview or remove standard Cargo build directories throughout this checkout:

```bash
cargo xtask clean --dry-run
cargo xtask clean
```

This removes the root `target/` and nested `target/` directories beside a
`Cargo.toml`, including standalone examples and excluded vendor crates. It does
not recurse into build directories, follow symlinks, enter `.git`, or clean
sibling worktrees. A directory you have no permission to list is reported and
skipped. Custom paths configured with `CARGO_TARGET_DIR`,
`build.target-dir`, or `--target-dir` are not discovered; custom outputs already
inside a selected `target/` are removed with it.

Stop builds and runs first. The entire selected directories are removed,
including generated kernels, test logs, and saved benchmark evidence. Preserve
any evidence you still need before running the destructive command.

Different feature sets, profiles and targets leave separate Cargo build units
on disk. Prune units no build has used recently, keeping images and evidence:

```bash
cargo xtask clean --stale-units 3 --dry-run
cargo xtask clean --stale-units 3
```

A unit's age is the newest write among its `fingerprint/` files; units without
any are kept. `.cargo/config.toml` enables `-Z mtime-on-use`, so every build in
this checkout touches the fingerprint of each unit it reuses and the age is a
real last use. A build run without that flag (another configuration, or stable
Cargo) records only compilation, and a dependency nobody recompiled then looks
as old as its last compile: pruning it is safe, but it rebuilds on the next use.
