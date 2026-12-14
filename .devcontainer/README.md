# Development containers

Use a local devcontainer on a host with enough CPU and memory for regular
development, compilation and larger example runs. Small Codespaces are
convenient for reading code, editing and lightweight checks; their available CPU
can make builds and larger workloads slow.
See the [Codespaces resource limits](../docs/src/getting-started/devcontainers.md#small-codespaces).

Open [devcontainer.json](devcontainer.json), select one Dockerfile and uncomment
the GPU flags in `runArgs` only for devices available on your host. The default
is `Dockerfile`: Ubuntu 24.04, the pinned Rust toolchain and the LLVM 23 host SDK,
with CPU execution and `ubuntu` as the development user. All device flags are
commented. NVIDIA-only, AMDGPU-only and combined SDK images remain selectable.

See the [development-container guide](../docs/src/getting-started/devcontainers.md)
for RustRover, host builds, smoke checks, optional SSH, Codespaces prebuilds and
later GHCR images. Build from the repository root so the shared setup and
`rust-toolchain.toml` are in the build context.

For Codespaces, use the CPU default and enable repository prebuilds through
**Settings → Codespaces → Set up prebuild**. The guide's
[prebuild setup](../docs/src/getting-started/devcontainers.md#codespaces-prebuilds)
covers branch/configuration selection and refresh triggers. Selecting a Dockerfile
does not enable a GitHub-side prebuild by itself.

## Optional test-reference environment

The editor enables `INSTALL_TEST_REFERENCES`; plain Docker builds default it to
`false`. When enabled, the image installs `/opt/clumsy-test-references` and selects
it through `CLUMSY_TEST_PYTHON`, without changing Python's `PATH`. NVIDIA/full use
CUDA PyTorch; CPU/AMDGPU use CPU PyTorch. See the
[container options](../docs/src/getting-started/devcontainers.md#optional-test-reference-environment)
or the [portable setup and test workflow](../docs/src/development/testing.md#generated-binary-fixtures).

## Release builds while editing

The [workspace release profile](../Cargo.toml) uses `opt-level = 2` and
`lto = "off"` to reduce compiler work. These defaults also apply outside the
container, including host release distributions. Runtime speed and binary size
can differ from O3/LTO builds; use explicit settings for performance comparisons.

All variants default to `CARGO_PROFILE_RELEASE_INCREMENTAL=true`, including
login/SSH sessions. Cargo can reuse intermediate work when rebuilding workspace
crates after edits. The first release build still compiles dependencies; enabling
this setting in an existing checkout can also require a rebuild before that cache
is available.

The cache uses additional disk space under `target/`. For an existing terminal,
run `export CARGO_PROFILE_RELEASE_INCREMENTAL=true` to opt in immediately, or
rebuild the container to get the image default. Set it to `false` to disable it
for a session or command; `CARGO_INCREMENTAL=0` also takes precedence. See the
[release build guide](../docs/src/getting-started/devcontainers.md#release-builds-while-editing)
for a CPU example, cache guidance and performance comparisons.

For edit/build cycles, opt into [`fast-cpu-compile`](../docs/src/getting-started/devcontainers.md#faster-cpu-compilation)
to reduce compiler work on selected CPU kernel workers. It is off by default,
works with incremental builds and outside the container, and can substantially
slow CPU execution. Omit it for normal runtime benchmarks.

## Known limitations

- **Host tools and GPU compilation:** all images include LLVM 23, libclang and
  Polly for build-script analysis and intrinsic generation. GPU SDKs and Rust's
  device-build tools are supplied by the selected native variants. See the
  [LLVM/TableGen check](../docs/src/getting-started/devcontainers.md#cpu-editor-analysis).
- **GPU source navigation:** the default editor target is the host CPU. Installing
  host generation tools does not activate NVPTX/AMDGPU branches in rust-analyzer.
  See the guide's
  [editor target boundary](../docs/src/getting-started/devcontainers.md#generated-intrinsics-and-editor-targets).
- **Storage:** native variants carry large vendor SDKs. Check the Docker host's
  available storage before selecting them. Prebuilds move setup earlier but keep
  the installed image's storage footprint.
- **Codespaces browser access:** forwarding port 8000 does not establish dashboard
  compatibility with the remote HTTPS URL. The inference server currently accepts
  localhost or literal-IP Host values and matching HTTP origins. Browser-only
  Codespaces access is unqualified; use a localhost forwarding route for the
  local-server workflow.

The [limitations and checks](../docs/src/getting-started/devcontainers.md#known-limitations)
explain these boundaries and how to verify them in a fresh editor or Codespaces session.
