# Building inference archives

This is the maintainer workflow for creating a Linux inference archive.
For a first build from source, start with [installation](../getting-started/installation.md)
and [serving a model](../inference/serving.md).

## Release assets come from the Dockerfile

The files attached to a Clumsy release come from the `release-files` export of the
[inference Dockerfile](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/Dockerfile),
built from the repository root at the released commit:

```sh
docker build -f clumsy-inference/Dockerfile --target release-files \
  --build-arg CLUMSY_BUILD_REVISION="$(git rev-parse --short=12 HEAD)" \
  --build-arg CLUMSY_BUILD_DATE="$(git show -s --format=%cs HEAD)" \
  --output type=local,dest=release-files .
```

The export holds the `clumsy-inference` executable, `kernels/` with one
`<family>.<backend>.tar.zst` archive and its receipt for every kernel family on
CUDA and HIP, and `notices/`. The executable embeds the same archives, and so
does the Docker image.

The two build arguments [name the commit](../getting-started/environment.md#source-revision-of-the-inference-executable)
in the executable, because the build context carries no Git directory. They
are part of the executable's bytes: a build without them reports an unknown
revision and hashes differently, while the kernel archives are the same either
way. A released executable prints both values with `clumsy-inference --version`.
The command names the commit as given, so run it from a tree whose tracked files
match that commit; the dry run below marks a tree that differs `-dirty` itself.

The [release dry run](https://github.com/Wireless4024/clumsy-tensor/blob/main/deploy/inference/README.md#local-release-dry-run)
with no target overrides runs that build and packs the export into four downloads:
[`clumsy-inference.zst`](../getting-started/installation.md#binary-release),
`cuda.tar` and `hip.tar` holding each backend's archives and receipts, and
`notice.zip`. Only the standalone executable is compressed at this step. The
image runs the original executable. To reuse the kernels, unpack the tar files
you need into one directory and name that directory in
`CLUMSY_KERNEL_BUNDLE` or `CLUMSY_KERNEL_IMAGES`.

**The recipe is the provenance.** The builder is Ubuntu with the pinned Rust
toolchain, LLVM 23 and the ROCm device libraries. It holds no NVIDIA SDK, so no
step of it can assemble a cubin or link `libdevice`: CUDA kernels leave it as
Rust/LLVM PTX, for the [reason given below](#distributing-one-binary-for-nvidia-and-amd).
The driver compiles that PTX on a card's
[first load](../backends/cuda.md#first-load-of-a-ptx-image), which takes minutes.
Its build context excludes every `target/` directory, where image stores live,
so nothing built elsewhere enters. A file is a release asset because this
recipe built it, not because it was inspected for SDK material afterwards. An
archive or executable built any other way is a test input and is never
attached, whichever flags produced it. That includes one built in a development
container that has the CUDA Toolkit installed.

**Reproduce the release.** Start the dry run from a clean tree at the released
commit with the same `zstd` version. Compare the printed SHA-256 checksums
with those of the downloads, not the unpacked executable. Each receipt
also records its archive's digest as `archive_sha256`. The commit pins the
sources, every crate (`Cargo.lock`) and the compiler (`rust-toolchain.toml`),
and neither the archive writer nor the packing step stores timestamps or owners. The base image and APT
packages are resolved when the builder is created.

**The distribution uses the Fast numerical policy.** The recipe sets
`clumsy.numerical.policy=Fast` for the host and both kernel builds.
[Fast](../kernels/build-configuration.md#numerical-algorithm-policy) selects a
dedicated fast algorithm where one exists. That changes the order of
operations, not the arithmetic: it is not an approximation. The distribution
ships without vendor math libraries, and the fast variants offset that. These
kernels also run under a host built with the default policy. A build from
source keeps the default PyTorch operation order.

## Publishing the crates

The crates of a release are uploaded from an export of the released commit,
never from a checkout. The release is `clumsy-tensor`, `clumsy-nn` and
`clumsy-transformer` with every workspace crate they depend on outside
dev-dependencies, less the CUDA carrier `clumsy-kernels-builtin`.
`clumsy-inference`, `clumsy-misc`, `clumsy-gymnasium`,
`clumsy-reinforcement-learning`, the examples and the build tooling are not
uploaded. Set `$packages` to the package names and `$downloads` to the directory
printed by the [full release build](#release-assets-come-from-the-dockerfile) for
this tag, without target overrides. Prepare the export and get the upload order:

```sh
mkdir -p "$export"
git archive "$tag" | tar -x -C "$export"
tools/prepare-publication.py --kernel-assets "$downloads" "$export" $packages > order.txt
```

[`tools/prepare-publication.py`](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/prepare-publication.py)
explains each change it makes: it marks the named packages publishable, removes
the CUDA carrier, the development lock file and the dev-dependencies that would
make a loop, and prints the packages with every dependency before its user.
For `clumsy-kernels` it hashes the **local** `cuda.tar` and `hip.tar` before
publication and writes their versioned SHA-256 pins into the export's
`clumsy-kernels/build/release.sha256`. Use those exact files for the release.
Consumers trust the pins in the crate, not a checksum served with the download.
Only the pins go to crates.io, not the archives.

Upload one package at a time, in that order, from the export:

```sh
cargo publish -p "$package"
```

- **One at a time.** The workspace declares its own crates as registry
  dependencies and patches them to local paths. Cargo's check before an upload
  builds the package against the registry, so each dependency has to be there
  first; a single command for the whole set cannot find them.
- **Kernel families need `--features std`** for that check. They are `no_std`
  libraries unless `std` is on, and do not build alone without it. This applies
  to `clumsy-kernels-binary`, `-conv`, `-data`, `-ggml`, `-indexing`, `-nn`,
  `-optim`, `-reduce`, `-ternary`, `-transformer` and `-unary`.
- **crates.io limits new crate names** to five at once and then one every ten
  minutes. A refused upload names the time the next one is accepted, and
  nothing was uploaded for it.
- **An upload cannot be undone.** A version can be yanked, never replaced. Run
  `cargo publish --dry-run` for the first package before the real one.

The packages hold no version-control record, because an export has no Git
directory. They build no GPU kernel images either:
[GPU kernels for a registry package](../getting-started/installation.md#gpu-kernels-for-a-registry-package)
says how a consumer supplies them.

## Distributing one binary for NVIDIA and AMD

If your fork ships one binary for NVIDIA GPUs **and for AMD-only systems**,
review the terms of the CUDA Toolkit version used by your builder. For example,
the [CUDA Toolkit 13.3.1 Supplement §2.1](https://docs.nvidia.com/cuda/archive/13.3.1/eula/index.html#license-scope)
limits use of the SDK to developing applications for systems with NVIDIA GPUs.
[§2.2](https://docs.nvidia.com/cuda/archive/13.3.1/eula/index.html#distribution)
separately identifies which SDK components may be distributed. Leaving `nvcc`
out of the release does not undo use of `ptxas` to assemble a cubin or remove
`libdevice` code already linked into a kernel.

Clumsy's inference Dockerfile takes the conservative route: set
`CLUMSY_CUDA_PORTABLE=1` when **building the CUDA kernels and the host binary**.
It packages Rust/LLVM PTX for the user's NVIDIA driver to compile at run time;
HIP still uses ROCm. For a non-Docker build, follow the
[PTX-only archive instructions](../kernels/build-configuration.md#distribution-archives).
This is Clumsy's packaging choice, not a requirement that forks ship only
portable binaries, or a finding that any particular release is legally cleared.

**Separate binaries are another option.** Publish a CUDA build intended for
systems with NVIDIA GPUs and a HIP build made without the NVIDIA SDK. Users
need only the build for their hardware, but the distributor ships the common
server code twice. For scale, one Linux inference executable that embeds the
[full default bundle](../inference/docker.md#choose-an-image) measured:

| Build | Exact size | Approximate size |
| --- | ---: | ---: |
| Unstripped, with debug information | 1,487,583,552 bytes | 1.49 GB (1.39 GiB) |
| Release, without debug information | 395,288,160 bytes | 395 MB (377 MiB) |
| Fully stripped | 317,984,128 bytes | 318 MB (303 MiB) |

| Backend | Architectures | Kernel families | Compiled images |
| --- | ---: | ---: | ---: |
| CUDA, portable PTX | 11 | 11 | 121 |
| HIP, native AMD code objects | 28 | 11 | 308 |
| Both | 39 | 11 for each backend | 429 |

The compressed kernel payloads are **140.56 MB (134.04 MiB)** of every size
above, not an addition to it, and debug information is about 1.09 GB of the
unstripped executable. Measure each single-backend build before quoting its
download size.

**Downloading a library at run time is a separate decision.** For example, a
user installing `libcublasLt.so` directly from NVIDIA is different from your
updater serving a copy from your own server. Neither changes the fact that
Clumsy's `cublaslt` feature uses the SDK header `cublasLt.h` at build time.
Download timing alone does not establish whether a release is permitted.
Review the exact package terms, who supplies the file and the applicable law;
seek qualified legal advice if your distribution depends on that distinction.
For questions about the agreement or distribution terms that do not fit your
release, [CUDA Toolkit 13.3.1 Supplement §2.5 (Licensing)](https://docs.nvidia.com/cuda/archive/13.3.1/eula/index.html#licensing)
lists NVIDIA’s contact: <nvidia-compute-license-questions@nvidia.com>.

## Building with `xtask dist`

Build from a clean Git checkout on native `x86_64-unknown-linux-gnu` with GNU
`tar`, `sha256sum` and `readelf`. Install the pinned toolchain's `rust-docs`
and `rust-src` components for the runtime notices. The archive builder reads
workspace metadata offline, which can need dependencies beyond the selected
binary. Prepare a cold cache from the workspace root while online:

```sh
rustup component add rust-docs rust-src
cargo fetch --locked --target x86_64-unknown-linux-gnu
```

Choose a build below. The GPU example uses the vendor toolkits; it is not
the portable recipe.

```sh
cargo xtask dist inference --cpu-only
cargo xtask dist inference --features cuda,hip --cuda-sm 89 --hip-gfx gfx1201 \
  --cuda-notices /path/to/matching/CUDA-EULA.txt \
  --rocm-notices /path/to/matching/rocm-device-libs/LICENSE.TXT --jobs 4
```

The default CPU baseline is `x86-64-v3`; `--avx512` selects `x86-64-v4`. Both override the
checkout's `target-cpu=native` setting without passing host CPU flags to CUDA
artifact dependencies. The archive name and `build.json` identify the CPU
requirement. Model downloading and logging are enabled, including in CPU-only
archives. Local model directories work without a Hub download. Archives are
built without the `ggml`, `audio-io` and `image-io` features: GGUF checkpoints
and Q8_0 KV are unavailable, the KV default is BF16, and the transcription,
speech and image endpoints answer that the executable lacks their feature.

CPU, CUDA and HIP backends are selected by default;
`--cpu-only` omits GPU backends, and `--features` chooses a subset. The initial
GPU targets are `--cuda-sm 89 --cuda-ptx 8.8` and `--hip-gfx gfx1201`. Change these
explicit options for another target, then qualify that target on actual hardware;
compilation does not establish support for a wider architecture range.

## Device images and prerequisites

GPU archives enable the built-in catalogue. The command uses the existing image
builders and embeds their output in the executable:

- CUDA artifact dependencies supply current PTX; the bundle owner assembles a
  cubin for the selected SM. Install the pinned toolchain's
  `nvptx64-nvidia-cuda` target, `llvm-bitcode-linker` and `llvm-tools` components,
  and a compatible CUDA toolkit. The [CUDA build](../backends/cuda.md#toolchain-and-images)
  uses the toolchain's `llvm-as`; the bitcode linker uses `llvm-link`, `opt` and `llc`.
  `--cuda-ptx` must be accepted by the compiler and assembler. The workspace
  configuration enables its own PTX level and the compiler emits the highest one
  left enabled, so the build turns off every higher level by name and fails if a
  module declares another level than the one requested. Any level the processor
  accepts builds the whole catalogue; the level decides which FP8 paths are
  [instructions and which are software](../kernels/architecture.md#select-kernels-by-instruction-capability).
- HIP uses `xtask amdgpu --all-families --clean` for the selected
  processor. Rust sources, matching LLVM development tools and ROCm device
  libraries are required. Only that processor's rebuilt images enter the archive,
  not unrelated images left in the workspace image store.

The archive uses built-in math on both GPUs; it does not link CUDA libdevice
or HIP OCML for math. This does not remove toolkit or runtime dependencies
(for example, HIP device allocation uses OCKL). Supply the complete
notices from the actual selected SDK with `--cuda-notices` and `--rocm-notices`;
these are required for the corresponding backend. For example, a Debian CUDA
installation may provide its EULA in `/usr/share/doc/libnvvm-<version>/copyright`,
and ROCm may provide `/opt/rocm/share/doc/rocm-device-libs/LICENSE.TXT`. Check that
these match the selected [SDK roots](../getting-started/environment.md#visibility-and-sdk-roots)
and any exact `CLUMSY_LIBDEVICE` or `CLUMSY_ROCM_BITCODE` overrides. The archive
retains the files under `licenses/`. The `device_library_notice_inputs` pairs
in `build.json` give the backend and the path relative to the archive root,
not the builder's local SDK path.
Source-package SPDX expressions do not license the linked SDK components.

## Archive contents and verification

The command uses `cargo build --locked --release`, not `cargo package`, so local
path dependencies need not be published. It creates a `.tar.gz` and SHA-256 file
under a new `target/dist/<run>/` directory, with host build caches in
`target/dist-build/` and device build outputs under `target/kernels/`.
Before reporting `DIST_PASS`, it unpacks the archive and runs its CPU checkpoint
self-test. The build machine must support the selected CPU baseline. This gate
checks transfers and weight save/load, **not model generation or GPU arithmetic**.

For inference qualification, extract the archive and use its executable:

```sh
./bin/clumsy-inference devices
./bin/clumsy-inference serve /path/to/model --device cpu
./bin/clumsy-inference serve /path/to/model --device 'cuda(0)'
./bin/clumsy-inference serve /path/to/model --device 'hip(0)'
```

Use one backend at a time. Confirm `/health` readiness and an actual generated
response as described in [serving](../inference/serving.md); listing devices or
loading weights is not a generation test. The model needs its tokenizer and chat
template as well as config and weights. A Hub model ID may replace the local path.

The archive contains `bin/clumsy-inference`, target/build information, ELF
shared-library requirements, device-library and Rust runtime notices, and
source snapshots of the Cargo-reported packages, including build-only dependencies.
For local packages (including vendored path dependencies), `git ls-files` selects
the paths and the checkout supplies their contents. Untracked files and ignored
fixtures stay out. File links such as `LICENSE-MIT` must resolve to tracked files
in the checkout and are copied as ordinary files. External packages retain their
source trees, including nested and source-header notices.

A few upstream crates omit license texts from their published packages.
`xtask/dist-licenses.json` records the version-specific, pinned upstream
supplements. The source snapshots are not a standalone rebuildable or
publishable workspace.

Recipients do not need Rust or LLVM. They do need compatible system libraries
and drivers for their selected GPU backends. This is not a static binary, and no vendor host runtime
libraries are bundled. Keep the accompanying sources and notices when
redistributing the archive.
