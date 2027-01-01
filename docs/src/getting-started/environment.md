# Environment variables

Environment variables are read by particular entry points. Setting a name does
not make every executable or Tensor operation consult it. Runtime settings,
compile-time settings and fixture controls are listed separately below.
See [example/test controls](../development/environment-tests.md) for the remaining
CLUMSY-prefixed qualification variables.

## Which startup path reads what?

| Entry point | Device/images | Placement | KV format |
| --- | --- | --- | --- |
| `Device::from_env()` | `CLUMSY_DEVICE`, `CLUMSY_DEVICE_LIST`, `CLUMSY_KERNEL_IMAGES` | None | None |
| `DeviceSelector::open_with_env_images()` | Explicit selector; `CLUMSY_KERNEL_IMAGES` for CUDA/HIP | None | None |
| `Device::cuda/hip`, selector `open()`, native parsing | Explicit selector; embedded/default images | None | None |
| Dynamic `Device` parsing or `Device::dynamic(name, args)` | Explicit linked provider; arguments passed to its initializer | None | None |
| `clumsy-inference serve` | `--device`, then saved device, then the first listed device in CUDA, HIP, CPU order; no device env lookup. The text owner ignores `CLUMSY_KERNEL_IMAGES`; image, speech, transcription and embedding workers read it through `open_with_env_images()` | `--placement`, then `CLUMSY_PLACEMENT`, then saved policy | `--kv-format`, then saved format; no KV env lookup |
| `Placement::from_profile()` | Explicit supplied owner | Explicit profile, no implicit lookup | None |
| Transformer library loading | Explicit device/options | Explicit `ModelLoadOptions::placement` or `placement_profile` | Explicit `kv_format` or format default |
| `smollm3_decode` example | `Device::from_env()` | Its own model path | `KvFormat::from_env()` |

The server's lack of external-image and KV-format environment integration is
recorded in [current limitations](../inference/limitations.md#backend-and-execution).

`Device::from_env()` also reads [`CLUMSY_AUTO_TRANSFER`](#application-and-model-settings)
before it opens the owner. The other rows read it only where they call that helper.

Default CUDA and HIP constructors also read `CLUMSY_GPU_COMPLETION` once at
owner creation, including the GPU startup paths above and serving. Existing
owners and their clones keep their selected policy. Explicit `*_with_options`
constructors bypass this completion lookup; CPU and dynamic execution ignore it.
Dynamic providers own their completion policy. Placement
retains the supplied default owner, while additional owners created from
placement selectors each use their own initialization defaults. Use
`Placement::new` with explicit owners when selecting different policies
programmatically.

## Queue GPU jobs across checkouts

The device lock is an optional development aid for checkouts and test or benchmark
jobs sharing GPUs on one machine. It defaults to `off`. Normal workloads leave
it off and may share a device; it is neither a deployment requirement nor a
cluster reservation mechanism. Cluster admission belongs to the launcher.

For participating development jobs,
`CLUMSY_DEVICE=cuda:0 CLUMSY_DEVICE_LOCK=wait cargo run …` allows compilation to
overlap while device use waits. When a CUDA/HIP or bundled WGPU execution owner opens, it takes a blocking OS file lock
**before loading or initializing the driver**. `fail` tries once and returns an
error if another process holds it; unset or `off` does neither. No utilization
polling or strict FIFO ordering is involved. Independent owners in the same
process share the reservation. The last owner releases it after draining work
and closing; process exit also closes the file. Leave the file in place.

Use the same path for the same card across all participating processes. The
default is `/tmp/clumsy-cuda-0.lock` on Unix for CUDA ordinal 0 (likewise for
other ordinals and HIP); Windows uses the system temporary directory returned
for the process. With different ordinal mappings, temporary directories, or an
existing coordination lock, set `CLUMSY_DEVICE_LOCK_PATH` to the **same absolute
file path** on a shared local filesystem. The override names one reservation;
use it for jobs targeting that one GPU. For Linux tools without Clumsy device
initialization, `flock /tmp/clumsy-cuda-0.lock command args…` participates too.
Do not wrap a lock-enabled child with `flock` on the same file.

Third-party providers can reuse `clumsy_gpu_driver::DeviceReservation`; the
generic Dynamic SDK does not impose a reservation or assume a physical device
identity.

CPU execution and explicit device discovery are not queued. Discovery queries
the driver, so do not run an inventory probe before opening a queued device.
The lock cannot exclude programs that do not take it or guarantee free memory.

Multi-card development jobs must open cards in the same order. Each owner takes
one card's file lock when it opens: two processes that retain their first owner
and then open the other's card in opposite order under `wait` can block each
other. This is a caveat inferred from per-owner lock acquisition; it has not
been reproduced. There is no atomic reservation of several cards.

### Share a Vulkan card with CUDA or HIP tests

**Give WGPU the native job's lock file.** On Unix, `wait` alone uses
`/tmp/clumsy-wgpu-N.lock`, not the CUDA or HIP file, even if both indices are
zero. WGPU reserves before enumerating adapters, so start with a known mapping.
The file coordinates jobs; it does not select a GPU.

For example, on a Linux host with one card per Vulkan driver, use **one** of
these pairs in a fresh test shell. Adjust the driver manifest and native ordinal
for your machine. If the other job uses a custom path, use that exact path instead.

```sh
# NVIDIA, shared with cuda:0
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export CLUMSY_DEVICE_LOCK_PATH=/tmp/clumsy-cuda-0.lock
```

```sh
# AMD, shared with hip:0
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json
export CLUMSY_DEVICE_LOCK_PATH=/tmp/clumsy-hip-0.lock
```

Keep these settings for the check and the subsequent WGPU tests:

```sh
export CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_DEVICE_LOCK=wait
cargo test --locked -p clumsy-wgpu-backend --lib -- \
  --ignored --exact device::tests::native_shared_device_lock --nocapture
```

The check waits for the file, opens WGPU, prints `WGPU_DEVICE_LOCK` with
the path and `clumsy_wgpu_backend::adapter_info`, and checks that a separate
`flock` process gets a conflict. Compare the Vulkan adapter name and PCI bus ID
with the native card before timing. A driver can expose several cards; the same
adapter number under a different driver can name a different card. If the PCI
address is unavailable and the mapping is ambiguous, resolve it with the other
job's owner before running. Repeat the check when the mapping changes.

## Application and model settings

| Variable | Values/default | Reader and effect |
| --- | --- | --- |
| `CLUMSY_DEVICE` | Default `cpu`; native `cuda:N` / `hip:N` or parenthesized ordinals; bare native name means ordinal 0. With `dynamic`, linked `name(arguments)`. A quoted semicolon-separated list tries candidates in order | Explicit `Device::from_env()`; [startup selection](devices.md#select-from-the-environment) stops at the first successful open; CPU fallback must be explicit; dynamic argument text is passed unchanged |
| `CLUMSY_DEVICE_LIST` | Exact `1` enables | That helper lists CPU and enabled native backends and exits before device construction |
| `CLUMSY_AUTO_TRANSFER` | Exact `1` arms; unset or `0` leaves the setting as it is; any other value fails | Explicit `transfer::auto_transfer_from_env()`, which `Device::from_env()` calls before opening the owner; permits [automatic input transfers](../runtime/transfers.md#automatic-input-transfers) on the calling thread only. Other threads keep their own setting, and Tensor operations never read the variable |
| `CLUMSY_DEVICE_LOCK` | `off` (default), `wait`, `fail`; normal workloads leave it off | Optional [single-machine development coordination](#queue-gpu-jobs-across-checkouts) before CUDA/HIP and bundled WGPU owner initialization |
| `CLUMSY_DEVICE_LOCK_PATH` | Optional absolute lock-file path for participating development jobs | Use an agreed file for the physical GPU if jobs use different device numbering or temporary directories |
| `CLUMSY_KERNEL_IMAGES` | Directory of prebuilt images | Environment-aware CUDA/HIP startup; CPU/dynamic ignore it; explicit invalid selections fail |
| `CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR` | Optional directory; unset or empty means memory only | Reuse [native autotuning winners](../kernels/autotune.md#compatibility-and-persistence) across processes with matching GPU properties and kernel images |
| `CLUMSY_KERNEL_AUTOTUNE_EFFORT` | `0` heuristic, `1` plans, `2` parameters, `9` the longest search; unset leaves the caller's default; any other value fails | Explicit `TuningLevel::from_env()`, which the inference CLI calls for every command but `serve`; it reads the [autotuning effort](../kernels/autotune.md#scope-and-bypass) and installs no Tensor scope by itself |
| `CLUMSY_GPU_COMPLETION` | `cooperative` (default) or `blocking` | Default CUDA/HIP owner construction reads once; explicit completion options bypass it; CPU/dynamic ignore it; invalid values fail |
| `CLUMSY_GPU_POLL_GAP_NS` | Unsigned nanoseconds; unset or `0` repolls pending GPU events immediately; other values fail runtime construction | `clumsy_runtime::run`, `block_on`, `nested` and `Runtime::new` read it once per runtime; `Runtime::builder()` ignores it. Minimum gap between shared passes over pending CUDA/HIP events; see [GPU completion](../runtime/completion.md#cudahip-event-completion) |
| `CLUMSY_RUNTIME_DETACHED_PANIC` | Exact `1` enables; otherwise the runtime continues. The spawn site is printed either way | A panic while polling a `spawn_detached` or `spawn_local_detached` task resumes on the thread driving the runtime; see the [runtime guide](../runtime/index.md#start-from-synchronous-code) |
| `CLUMSY_PLACEMENT` | Default empty; group-prefix placement specification | Inference startup; `--placement` wins even when empty. Library callers supply a profile explicitly. |
| `CLUMSY_KV_CACHE_TYPE` | `bf16`, `fp8`, `q8_0`, `turboquant:K:V`; widths 1–8 | Explicit environment-aware examples/helpers; `KvFormat::from_env()` defaults to Q8_0 with `ggml`, BF16 otherwise; checkpoint PPL defaults to BF16 |
| `CLUMSY_GRAPH_CAPTURE` | `0/false` or `1/true`; absent permits replay | See [native replay eligibility](../models/decoding.md#native-decode-replay). `0` or `false` disables replay even when explicitly requested. |
| `RUST_LOG` | Log directives | CLI `--log-filter` wins; default `warn,clumsy_inference=info,clumsy_transformer=info,clumsy_kernels::cuda=info` |
| `CLUMSY_TRACE_FILE` | Fresh JSON Lines file path; absent disables JSONL output | `TraceProbe::from_env`, used by the Tensor trace client, inference, `smollm3_decode` and `pytorch_parity --bench` with `fastrace`; empty paths, existing destinations and missing parent directories fail. Inference requires its `fastrace` build feature; the variable alone enables tracing |
| `CLUMSY_TRACE_PERFETTO` | Fresh `.pftrace` path in an existing directory; off when absent | Tensor's `trace_probe` example only. Retains the recording in memory and writes a [finished Perfetto trace](../development/profiling.md#open-a-trace-in-perfetto) at the end, with or without JSONL. |
| `CLUMSY_TRACE_GPU` | `off` (default), `activity` or `counters` | With `clumsy-gpu-driver/profiling` on Linux x86-64, request [CUPTI or ROCprofiler-SDK timelines](../development/profiling.md#record-gpu-activity) before device discovery. `counters` also requests device-wide cycle samples. The application supplies its fastrace reporter. |
| `CLUMSY_GANG_SPANS` | Directory, made when absent; unset or empty writes nothing | `clumsy_runtime::gang::report_spans_from_env`, which `clumsy-gang` and the examples `gang_paces` and `mesh_mlp` call when built with `fastrace`: each process writes [its spans](../runtime/gangs.md#follow-a-job-across-its-processes) to a new file there. The file of a program of `clumsy-runtime` stays empty unless the build also has `fastrace-enable`; an example of `clumsy-tensor` collects with `fastrace` alone |
| `HF_TOKEN` | Optional Hub credential | Ordinary Hub-client authentication; the loader also allows its token-file configuration |
| `CLUMSY_INFERENCE_API_KEY` | Unset by default; nonempty ASCII token without whitespace | `clumsy-inference serve` checks the [bearer key](../inference/serving.md#optional-http-bearer-key) on every HTTP request |
| `XDG_CONFIG_HOME` | `$HOME/.config` when absent/empty | Inference profiles under `clumsy-inference/profiles`; `--profiles-dir` overrides and `--no-profile` disables discovery |

Model constructors do not implicitly read placement or KV settings. Graph capture
is a separate documented loader control and still requires supported resident,
single-device execution. Invalid capture values fail. No environment variable
substitutes for the server's weight-budget/source CLI options.
See [feature selection](features.md), [KV formats](../tensors/turboquant.md), and
[logging](../inference/execution.md#logging-and-optional-tracing).

`CLUMSY_TRACE_FILE` does not enable tracing in arbitrary library consumers.
Applications opt into that lookup with `TraceProbe::from_env`; `TraceProbe::new`
does not read the environment. Inference can combine the file with
`--trace-summary` and `--trace`. The file streams records delivered to the
reporter independently of summary capacity, with per-batch flushes and no fsync.
See [JSON Lines tracing](../development/profiling.md#stream-raw-records-to-json-lines)
for commands, schema, partial-recording limits and error handling.

GPU completion controls waiting on that owner. Both settings retain transfer,
prefetch and loading APIs, the ordinary file runtime, and the packing default.
They do not change native context scheduling or allocation flags. See
[GPU completion](../runtime/completion.md) for explicit `DeviceOptions` examples.

Examples from the repository root:
[device.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/device.rs) and
[smollm3_decode.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/examples/smollm3_decode.rs).
The model example uses the [selected reference Python](../development/testing.md#generated-binary-fixtures).

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example device

CLUMSY_DEVICE_LIST=1 cargo run --locked -p clumsy-tensor \
  --no-default-features --example device

.venv-test-references/bin/python clumsy-transformer/tests/fixture.py
CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=turboquant:6:4 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4
```

Hub cache/revision/offline configuration is explicit in `PretrainedOptions` or
`--cache-dir`, `--revision`, `--subfolder`, `--offline`. Do not assume that a
Hub SDK variable is a separately implemented Clumsy setting.

## Runtime libraries and native allocation

| Variable | Meaning |
| --- | --- |
| `CLUMSY_CUDA_LIBRARY`, `CLUMSY_HIP_LIBRARY` | Exact CUDA/HIP runtime library file |
| `CLUMSY_CUBLASLT_LIBRARY`, `CLUMSY_HIPBLASLT_LIBRARY` | Exact optional vendor GEMM library |
| `CLUMSY_VENDOR_ROOT` | Nonempty absolute relocation root for a managed vendor bundle |
| `CLUMSY_MEMPOOL_RETAIN` | Exact `0` opts out; absent/other values request default native pool retention |
| `CLUMSY_HIP_FORCE_STREAM_ORDERED` | Unset/`0`: synchronous HIP allocation; `1`: experimental stream-ordered allocation; other values fail |

An exact library override takes precedence and does not fall back when invalid.
Otherwise a selected managed/external vendor record precedes SDK-root and system
candidates. Library APIs are cached on first use; configure them before creating
owners.

Managed relocation validates bundle identity and selected files. It cannot
relocate an explicit external SDK record without a managed identity.

### Memory-pool retention

Memory-pool retention best-effort sets the supported native default pool's release
threshold to `u64::MAX`. It does not preallocate, impose a weight budget, select
an allocator or guarantee an attribute update. It affects the shared native
default pool and is not restored when an owner drops.
The HIP stream-ordered override is separate and does not qualify known pool-churn
issues; see [HIP allocation policy](../development/troubleshooting.md#hip-allocation-policy).

## Visibility and SDK roots

| Input | Owner/use |
| --- | --- |
| `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` | NVIDIA visibility/ordinal interpretation |
| `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` | AMD visibility/ordinal interpretation |
| `CUDA_HOME`, `CUDA_PATH`, `CUDA_ROOT`, `CUDA_TOOLKIT_ROOT_DIR` | CUDA SDK roots, in header/tool/bitcode precedence order |
| `ROCM_HOME`, `ROCM_PATH`, `HIP_PATH` | ROCm SDK roots, in header/tool/bitcode precedence order |

Returned device ordinals already reflect native visibility. Clumsy does not apply
a second visibility mask. Some HIP configurations use CUDA visibility as a fallback;
configure each backend's intended visibility before initialization.

Header/tool and device-bitcode selection use the first nonempty SDK root and treat that explicit
choice strictly. Generic runtime-library lookup tries supplied roots and then
conventional/system candidates. Ordinary fallbacks are `/usr/local/cuda` and
`/opt/rocm`. The bitcode readers below also accept exact file/directory overrides.

Header lookup alone searches further when no root variable is set. It tries the
roots below in order and takes the first that holds the header, under either
`include/` or `targets/x86_64-linux/include/`.

| SDK | Roots tried, in order |
| --- | --- |
| CUDA | `/usr/local/cuda`; the SDK that holds `nvcc` on `PATH`; the newest `/usr/local/cuda-<version>`; `/opt/cuda`; `/usr` |
| ROCm | `/opt/rocm`; the SDK that holds `hipcc` or `hipconfig` on `PATH`; the newest `/opt/rocm-<version>`; `/usr` |

On a Windows host the newest version directory under
`%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA` or `%ProgramFiles%\AMD\ROCm`
comes last. That branch has not been run on Windows; the [Windows guide](windows.md)
sets `CUDA_PATH` and `HIP_PATH` instead. A tool on `PATH` is located, never
executed, and a symbolic link to it is not resolved. Cargo prints a warning that names
the root when the search settles on anything but the first entry, and a failed
search lists every path it tried. A detected root is kept until the header it
supplied changes or a root variable is set: set the variable, or run
`cargo clean -p clumsy-gpu-driver` (with `--release` for a release build), to search again. An SDK installed anywhere else, inside a
Python environment for example, is not found: set its root variable. The
search covers only the headers of `cublaslt` and `vendor-header`. It is implemented in
[environment.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/src/environment.rs).

CUDA, HIP and hipBLASLt bindings on Linux and Windows x86-64 use checked-in ABI
declarations, and optional `vendor-header` regenerates them. cuBLASLt bindings
are generated from `cublasLt.h` in every build that enables `cublaslt`. Both
generators need libclang.
`LIBCLANG_PATH` and `TABLEGEN_230_PREFIX` configure the corresponding
build dependencies. Headers, runtime libraries and kernel images are different
inputs. See [installation](installation.md), [Windows](windows.md), and
[backend guides](devices.md).

## Compile-time numerical configuration

These values are baked into a build; changing them after compilation does not
change an executable's math policy.

| Variable | Meaning and precedence |
| --- | --- |
| `CLUMSY_CONFIG` | Absolute path to JSON5 configuration; absent means source defaults, without implicit neighboring-file discovery |
| `CLUMSY_CONFIG_SET` | Comma-separated `dotted.path=value` scalar overrides, applied after the JSON5 file |
| `CLUMSY_CONFIG_GENERATE` | Absolute UTF-8 directory receiving expanded configuration-consumer catalogs |

Inline values accept JSON5 scalars or bare strings. Duplicate keys, empty
components/values, arrays/objects and traversal through nonobjects fail.
Catalog generation records defaults and allowed choices; it does not select
behavior or dump effective overrides. Use [build-time configuration](../kernels/build-configuration.md)
for available policy paths and examples.

## Source revision of the inference executable

`clumsy-inference --version` names the source revision the executable was built
from, such as `0.1.0 (adfb6b9ad121, 2026-12-19)`, and the `command_started` log
line repeats the revision. The build takes it from the first source that has it:

| Source | Used for | Gives |
| --- | --- | --- |
| `CLUMSY_BUILD_REVISION` and `CLUMSY_BUILD_DATE` | A build with no Git directory, such as the [inference Dockerfile](../development/distribution.md#release-assets-come-from-the-dockerfile) | Both values, exactly as set |
| `.cargo_vcs_info.json` in the package | A package that `cargo package` made from a checkout | The commit, and `-dirty` when it was packaged from a changed tree |
| Git, when it tracks the package | `cargo build` in a checkout | The commit, its date, and `-dirty` when tracked files differ from the commit |

With none of them the executable reports `unknown revision`. In a checkout the
`-dirty` mark is read when Git last moved `HEAD` or rewrote its index, so an edit
Git has not seen yet may still build as a clean revision.

## Device bitcode and embedded images

These are build-time selectors, distinct from runtime `CLUMSY_KERNEL_IMAGES`.
SDK root aliases skip empty values. Exact `CLUMSY_LIBDEVICE` and
`CLUMSY_ROCM_BITCODE` overrides take precedence whenever set, including empty values.

| Variable | Reader/default |
| --- | --- |
| `CLUMSY_LIBDEVICE` | Exact CUDA device bitcode for NVPTX `vendor-math`; otherwise `nvvm/libdevice/libdevice.10.bc` under the first nonempty [CUDA SDK root](#visibility-and-sdk-roots), default `/usr/local/cuda` |
| `CLUMSY_CUDA_PORTABLE_MATH` | Build time: `1` disables NVPTX vendor math and the libdevice link without disabling HIP OCML. Unset or `0` follows the `vendor-math` feature. |
| `CLUMSY_CUDA_PORTABLE` | Build time: `1` selects portable CUDA math, PTX-only CUDA bundles and host-driver JIT. Rejects explicit NVIDIA SDK inputs and CUDA SDK-dependent features; HIP OCML remains available. Unset or `0` keeps ordinary builds. See [per-SM archives](../kernels/build-configuration.md) and the [dual-backend release note](../development/distribution.md#distributing-one-binary-for-nvidia-and-amd). |
| `CLUMSY_ROCM_BITCODE` | ROCm bitcode directory for AMD allocation/vendor math; otherwise `amdgcn/bitcode` under the first nonempty [ROCm SDK root](#visibility-and-sdk-roots), default `/opt/rocm` |
| `CLUMSY_AMDGPU_<FAMILY>` | Exact core-family HSACO for HIP `built-in`, with its receipt; replaces that processor's image in the store |
| `CLUMSY_AMDGPU_MISC` | Extension package image file or directory; separate from core families |
| `CLUMSY_KERNEL_BUNDLE` | Image store for HIP images, CUDA distribution archives (`<module>.cuda.tar.zst`, embedded in place of that family's current PTX) and the shader archives of the WGPU variants; default `target/kernels/images` (`target/kernels/vendor-math/images` for CUDA and HIP builds with `vendor-math`; shader archives keep the default) |
| `CLUMSY_BUNDLE_SMS` | Comma-separated SM targets, e.g. `89,90` or `sm_89`; sorted/deduplicated |

Core family names are `UNARY DATA NN OPTIM REDUCE INDEXING CONV BINARY TERNARY TRANSFORMER`.
`GGML` is also available when the `ggml` feature is enabled. For example,
`CLUMSY_AMDGPU_UNARY` selects the unary image, and `CLUMSY_AMDGPU_GGML` selects
the optional GGML image.
There is no core ARITY image slot. Prefixes alone are not
variable names.

`vendor-math` uses the separate `target/kernels/vendor-math/` tree.
A HIP `built-in` build that is supplied an image of any required family fails
when a required family's image or the receipt beside it is missing. Supplied none, it embeds nothing and
images load at run time. The chosen store supplies every available processor for each family,
independently of `bundle`; per-family overrides replace only their own processor. An extension package
that embeds a HIP image fails the same way when the image is missing, at its
override or at its conventional path; explicit invalid files or store
directories fail.

With ordinary bundling, current PTX is assembled for `CLUMSY_BUNDLE_SMS`; absent/empty
means no bundled cubins and runtime PTX compilation. Loose CUDA cubins in the
image store are ignored in favor of current PTX, while a family's CUDA
distribution archive there is embedded in its place; HIP code objects are
embedded. Normal packaging does not automatically choose the local GPU.
A [registry package](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/builtin/README.md#registry-packages)
has no current PTX. Use [download-kernels](installation.md#gpu-kernels-for-a-registry-package)
to embed release archives or `CLUMSY_KERNEL_BUNDLE` to supply them locally.
See [kernel build selection](../kernels/build-configuration.md).

## Authoring tool executables

| Variable | Default / scope |
| --- | --- |
| `CLUMSY_XTASK` | Prebuilt flag-query executable for diagnostic scripts using `tools/device_rustflags.py`; default is the checkout's `target/release/xtask` (`xtask.exe` on Windows). Relative paths resolve from the checkout root, without a PATH search; an empty value uses the default |
| `PTXAS` | CUDA assembler override. `cargo xtask cuda` otherwise uses `ptxas` on PATH; host bundling and runtime PTX compilation otherwise use an explicitly selected CUDA SDK's `bin/ptxas`, or PATH when no SDK is selected |
| `CLUMSY_PTXAS_JOBS` | Runtime CUDA PTX assembly only. Default `4`; positive values cap either ptxas split compilation or concurrent module workers. `0` uses Rust's available parallelism (`1` if unavailable). Invalid values warn and use `4`. |
| `LLVM_CONFIG` | LLVM tools/SDK for AMD pass plugins, the AMD wave32 intrinsic probe and SPIR-V compilation; default `llvm-config-23` |
| `CXX` | AMD and SPIR-V pass-plugin C++ compiler; default `clang++` |
| `PYTORCH_ROCM_ARCH` | Fallback for artifact `amdgpu --gfx`; explicit option wins |
| `CUDAFORGE_HOME` | Runtime PTX assembler cache-root override; rejected by the vendored global builder cache, even when empty. Leave unset for shared defaults |
| `CARGO_HOME` | Cudaforge cache is under `CARGO_HOME/cudaforge`; without it, `HOME/.cargo/cudaforge` |

The runtime PTX assembler adapter accepts `CUDAFORGE_HOME` as its cache root and
appends `clumsy-cubins-v1`. It passes this directory directly to `BuildCache::load`.
The separate global builder cache in the vendored Cudaforge implementation panics
if `CUDAFORGE_HOME` is set, including an empty setting. Leave it unset to use the
shared defaults under `CARGO_HOME/cudaforge`, or `HOME/.cargo/cudaforge` when
`CARGO_HOME` is absent. The assembler cache remains separate from the NVIDIA
driver cache controlled by `CUDA_CACHE_PATH`.

Both `cargo xtask amdgpu` and the installed `clumsy-kernels-artifact amdgpu` command accept
`PYTORCH_ROCM_ARCH` when `--gfx` is absent. Author tools also honor their documented
`CARGO`/`RUSTC` executables and explicit toolchain selection. Cargo-generated
`OUT_DIR`, `TARGET`, feature and artifact-dependency variables are build
protocol, not application knobs.

## Managed vendor acquisition

These settings select build-time vendor assets; they do not switch an already
compiled backend. See the package's acquisition policy before enabling downloads.

| Variable | Meaning |
| --- | --- |
| `CLUMSY_VENDOR_CACHE` | Nonempty absolute cache root; default selected Cargo target root's `clumsy-vendor` |
| `CLUMSY_VENDOR_MANIFEST` | Nonempty absolute explicit SDK manifest |
| `CLUMSY_CUDA_VERSION`, `CLUMSY_ROCM_VERSION` | Managed release selectors; defaults come from the source's pinned profiles |
| `CLUMSY_ROCM_ARCH` | Required managed ROCm archive architecture label when no installed SDK/explicit manifest supplies it; not GPU autodetection |
| `CLUMSY_ROCM_SHA256` | Digest for a non-pinned ROCm archive; explicit manifests carry their own hashes |
| `CLUMSY_VENDOR_OFFLINE` | `0/1/false/true`, default false; combined with `CARGO_NET_OFFLINE` |
| `CLUMSY_VENDOR_ACCEPT_LICENSES` | Same Boolean syntax, default false; acknowledgement for new remote vendor downloads |

Explicit SDK roots conflict with managed version/manifest selectors.
Cached/local acquisitions do not need a repeated download acknowledgement.
`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` and `NO_PROXY` are forwarded
acquisition inputs.

## Native debugging controls

`CUDA_LAUNCH_BLOCKING`, `HIP_LAUNCH_BLOCKING`, `AMD_SERIALIZE_KERNEL` and
`AMD_SERIALIZE_COPY` belong to native runtimes. They do not select Clumsy's
`CompletionMode` or alter its HIP allocation policy.
`AMD_LOG_LEVEL`, `AMD_LOG_MASK`, `CUDA_CACHE_PATH` and CUDA module-loading
settings are also native controls. Configure them before runtime initialization.

Source owners: `clumsy-tensor/src/device/discovery.rs`, `clumsy-tensor/src/transfer.rs`,
`clumsy-transformer/src/decoder/state.rs`, `clumsy-transformer/src/model.rs`,
`clumsy-inference/src/{server,observability}.rs`,
`clumsy-runtime/src/{blocking,task}.rs`,
`clumsy-gpu-driver/src/{sys,resource,hip,vendor,environment}.rs`,
`clumsy-compute{,-macros}/build.rs`, `clumsy-kernels/build/`,
and `clumsy-vendor/src/`.
