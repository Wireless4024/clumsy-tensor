# Development containers

Use a local devcontainer on a host with enough CPU and memory for regular
development, compiling workspace crates and running larger examples. The
container uses the host's available resources, including a GPU when configured.
Small GitHub Codespaces are useful for browsing, editing and lightweight checks,
but compiling and running larger CPU examples can be slow on a small machine. See
[Small Codespaces](#small-codespaces) before choosing one for a larger workload.

Open the local checkout in RustRover or a Dev Containers-compatible editor and use
[the checked-in configuration](https://github.com/Wireless4024/clumsy-tensor/blob/main/.devcontainer/devcontainer.json). It builds
an Ubuntu 24.04 CPU environment by default, with the pinned Rust toolchain and
LLVM 23 host tools for intrinsic generation and editor support.
The development user is **ubuntu**, with its normal `/home/ubuntu` home and
passwordless sudo. GPU passthrough is opt-in; the default starts on a CPU host.

Once the editor connects, open a terminal at the checkout root and
[run `hello_tensor`](first-tensor.md). Check for `HELLO_TENSOR_PASS` before
trying a GPU build or changing compiler settings.

## Choose a variant in the editor

In `.devcontainer/devcontainer.json`, keep one `build.dockerfile` line active and
uncomment the matching individual flags inside `runArgs`. Each optional flag
already has its comma; the active `--init` stays last, so no punctuation edits
are needed. The choices are:

| Dockerfile | Included tools | GPU `runArgs` |
| --- | --- | --- |
| [Dockerfile](https://github.com/Wireless4024/clumsy-tensor/blob/main/.devcontainer/Dockerfile) **(default)** | Ubuntu 24.04, pinned Rust, LLVM 23 SDK and shared host tools | Leave the GPU lines commented for CPU execution and host source analysis |
| [Dockerfile.nvidia](https://github.com/Wireless4024/clumsy-tensor/blob/main/.devcontainer/Dockerfile.nvidia) | CPU tools plus CUDA 13.3.1 base and `cuda-nvcc-13-3` for `ptxas` and libdevice | Uncomment `--gpus=all` |
| [Dockerfile.amdgpu](https://github.com/Wireless4024/clumsy-tensor/blob/main/.devcontainer/Dockerfile.amdgpu) | CPU tools plus ROCm 7.2.4 HIP runtime, `rocminfo` and device bitcode | Uncomment `--device=/dev/kfd` and `--device=/dev/dri` |
| [Dockerfile.full](https://github.com/Wireless4024/clumsy-tensor/blob/main/.devcontainer/Dockerfile.full) | CUDA development image plus ROCm development tools, including `hipcc`, cuBLASLt, hipBLASLt and `rocprofv3` | Enable only the devices available on your host; leave commented for compiler-only work |

Choose a single-vendor image to build and run Clumsy's Rust kernels, including
[vendor math](../backends/vendor-math.md). Choose `full` for both backends or
for the optional `cublaslt` and `hipblaslt` GEMM paths. Those BLAS libraries
are separate from the bitcode used by `vendor-math` and take much more space.

For example, NVIDIA development selects:

```jsonc
"build": {
  "dockerfile": "Dockerfile.nvidia",
  "context": "..",
  "args": { "INSTALL_TEST_REFERENCES": "false" }
},
"runArgs": [
  "--gpus=all",
  "--init"
]
```

Rebuild the development container after changing the selection. Building a GPU
image does not require a GPU. Leave GPU flags commented for compiler-only work; a
combined image does not require both vendors' hardware to be present.

The native variants currently target Linux x86_64. NVIDIA execution needs the
host driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
AMD execution needs the host's AMDGPU driver and the selected device nodes;
see [AMD's container instructions](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/how-to/docker.html).
Drivers stay on the host. Installing an SDK in an image does not expose a GPU.

The startup entrypoint adds `ubuntu` to groups matching the actual passed device
nodes, then runs the container command as `ubuntu`. Keep `containerUser: "root"`
for this short setup step and `remoteUser: "ubuntu"` for the editor.
`updateRemoteUserUID` lets the editor match local checkout ownership. Plain
Docker users can set `USER_UID` and `USER_GID` build arguments instead.

Normal execution does not request privileged mode, host networking, or additional
capabilities. Debuggers and profilers may need extra permissions; add only those
required by the [CUDA debugging](../development/cuda-debugging.md) or
[HIP debugging](../development/hip-debugging.md) workflow. The old development
machine's broad capabilities, private mounts and personal setup scripts are not
part of these images.

Docker's default profile denies a process the calls that place a page on a
memory node, and the call that tells which node a page is on. `CAP_SYS_NICE`
allows the first and not the second. The tests of page placement, of CPU
domains that place their memory and of a gang kept to memory nodes ask the
kernel first: where it refuses, they check that the refusal is told as one and
check nothing about where a page went. Such a container therefore cannot show
that a placement works; a host that allows the calls can.

## Process lifetime

The default command is one `sleep infinity` process to keep the editor's container
available. It does not repeatedly fork. Exited children become zombies when their
parent has not collected their status; replacing sleep with another idle command
does not provide that collection.

The configuration retains Docker's `--init`, which supplies the container's PID 1
and reaps adopted children. The image also includes [Tini](https://github.com/krallin/tini):
when started directly without `--init`, the entrypoint detects that it is PID 1
and re-enters beneath Tini with process-group signal forwarding. When the runtime
already supplies an init, that fallback is skipped. Custom commands and the
optional SSH daemon use the same startup path.

An init can reap orphaned children, but cannot collect a zombie still owned by
another living parent. If a process appears as `<defunct>`, inspect its `STAT` and
`PPID` with `ps -eo pid,ppid,stat,comm` before attributing it to the idle command.
Changing these files takes effect in a rebuilt container, not the current one.

## What the image prepares

All variants install the nightly selected by the repository's
`rust-toolchain.toml`, including Rust source, rust-analyzer, Clippy, rustfmt and
`llvm-tools` for BF16 conversion builds.
They do not set `RUSTUP_TOOLCHAIN`, so the mounted checkout continues to select
its own toolchain. Rebuild after updating the pin to install its components in
the image as well.

System packages use [apt-fast](https://github.com/ilikenwf/apt-fast) for parallel
downloads, including the larger LLVM and ROCm package groups. The shared installer
reuses apt-fast when the base already provides it; otherwise it bootstraps it from
the signed Ubuntu 24.04 PPA with a repository-specific keyring. Package-index
updates and the small bootstrap still use `apt-get`. Downloads run without an
interactive prompt, and APT still resolves dependencies and installs the packages.
This can reduce download time when the connection and mirrors benefit from
parallel requests; unpacking, package configuration and Rust installation are
separate steps. Rebuild the image to pick up installer changes.

All variants also provide:

- The matching LLVM 23 development set, libclang, Polly and compression libraries.
  `TABLEGEN_230_PREFIX`, `LIBCLANG_PATH` and `LLVM_CONFIG` select this SDK.
  The full image keeps ROCm's own LLVM separate.
- CMake, GDB and the MPFR reference library.

The native variants install Rust's `llvm-bitcode-linker`. CUDA builds use the
NVPTX target and NVIDIA's assembler. AMD builds rebuild `core` and `alloc` and
link ROCm device bitcode with LLVM 23. The AMD-only image installs
`hip-runtime-amd` and `rocm-device-libs` on Ubuntu, not a second C++ toolchain.

Rust builds with `hip` use Clumsy's checked-in bindings by default. For HIP C++,
[HIP profiling](../development/hip-debugging.md) or regenerating the HIP bindings
with `hip,vendor-header`, select `full` and rebuild. To regenerate the hipBLASLt
bindings too (`hipblaslt,vendor-header`), install `hipblaslt-dev` in `full`.

For [CUDA profiling](../development/cuda-debugging.md), the `profiling` feature
needs NVTX headers; NVIDIA's `cuda-nvtx-13-3` package supplies them. Install the
profiler for your target separately. Selecting a GPU image does not grant
profiling permissions.

The Docker build installs tools only. Source is mounted by the editor or
`docker run`; no model downloads, Cargo dependency builds or kernel catalogue
compilation happen during image construction or container creation.
The root [.dockerignore](https://github.com/Wireless4024/clumsy-tensor/blob/main/.dockerignore) allows only the container
bootstrap files and the toolchain pin into this development build context.
It excludes local credentials, model data, `target/` and Git history.

## Optional test-reference environment

Python references are off by default in the editor and all four Dockerfiles.
For fixture generation or PyTorch comparisons, set `build.args.INSTALL_TEST_REFERENCES`
to `"true"` in `devcontainer.json` and rebuild, or pass it to Docker:

```sh
docker build -f .devcontainer/Dockerfile.nvidia \
  --build-arg INSTALL_TEST_REFERENCES=true -t clumsy-dev:nvidia .
```

The image calls the [portable installer](../development/testing.md#generated-binary-fixtures)
with destination `/opt/clumsy-test-references`. Entrypoint commands and login/SSH
shells select it through `CLUMSY_TEST_PYTHON`, preserving an explicit override.
Python's `PATH` and system packages are unchanged. With installation disabled,
no interpreter is selected. For `docker exec`, use a login shell (`bash -lc`)
or pass `-e CLUMSY_TEST_PYTHON=/opt/clumsy-test-references/bin/python` explicitly.

| Variant | PyTorch reference backend |
| --- | --- |
| CPU, AMDGPU | CPU |
| NVIDIA, full | CUDA wheel; also supports CPU execution |

CUDA generation also requires a host driver and `--gpus=all`; a wheel does not
expose a GPU. CPU PyTorch is not a ROCm reference. In a CUDA-enabled login shell:

```sh
"$CLUMSY_TEST_PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Installation and import checks happen during image construction without a GPU.
Rebuild to apply setup changes; existing containers are unaffected. For package
requirements, existing-interpreter overrides and direct generator/Cargo use, see
the [testing guide](../development/testing.md#generated-binary-fixtures).

## Release builds while editing

The [workspace release profile](https://github.com/Wireless4024/clumsy-tensor/blob/main/Cargo.toml)
uses `opt-level = 2` and `lto = "off"` for normal `--release` builds, including
host release distributions. These defaults apply inside and outside the container.
Cargo's `lto = false` still allows local ThinLTO between code-generation units;
`"off"` skips that extra optimization pass. This trades some optimization
opportunities for less compiler work, so runtime speed and binary size can differ.
Dedicated native-device builders retain their explicit target compiler settings.

Every container variant also sets `CARGO_PROFILE_RELEASE_INCREMENTAL=true`.
Login and SSH sessions get the same default, while preserving an explicit value
such as `false`. Outside the container, incremental release compilation remains
opt-in.

[Cargo's incremental compilation](https://doc.rust-lang.org/cargo/reference/profiles.html#incremental)
saves intermediate work for workspace crates and path dependencies, so later
edits can reuse it. It does not skip the first dependency build or remove the
[resource limits of a small Codespace](#small-codespaces). Switching this setting
can rebuild affected crates once before the new cache is useful.

In a newly rebuilt container, your existing `cargo run --release` command picks
up the default. To use it in an already-open terminal without a container
rebuild, export it before your next run:

```sh
export CARGO_PROFILE_RELEASE_INCREMENTAL=true
CLUMSY_DEVICE=cpu cargo run --locked --release -j 2 -p clumsy-tensor \
  --no-default-features --example paged_kv
```

Source: [paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs).
Let an in-progress build finish; changing a shell variable only affects commands
started afterward.

The cache lives under `target/` and takes extra disk space. Keep it between edits
to get the benefit, and monitor free space on smaller Codespaces. `cargo clean`
removes build outputs and their incremental caches, so use it when you need to
reclaim that space, with no builds running; the next build will be cold again.

Incremental compilation can change code-generation partitioning, so disable it
when comparing against normal release performance settings:

```sh
CARGO_PROFILE_RELEASE_INCREMENTAL=false CLUMSY_DEVICE=cpu \
  cargo run --locked --release -j 2 -p clumsy-tensor \
  --no-default-features --example paged_kv
```

Source: [paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs).
For a whole shell session, use `export CARGO_PROFILE_RELEASE_INCREMENTAL=false`.
Cargo's global `CARGO_INCREMENTAL` override takes precedence: `0` forces it off
and `1` forces it on. See the
[environment-variable reference](https://doc.rust-lang.org/cargo/reference/environment-variables.html)
and [code-generation units](https://doc.rust-lang.org/cargo/reference/profiles.html#codegen-units).

For a runtime-performance comparison using O3 and local ThinLTO, choose those
settings explicitly for the command:

```sh
CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=3 \
  CARGO_PROFILE_RELEASE_LTO=false CLUMSY_DEVICE=cpu \
  cargo run --locked --release -j 2 -p clumsy-tensor \
  --no-default-features --example paged_kv
```

Source: [paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs).
Changing profile settings rebuilds affected crates. Record the chosen settings
with performance results; see [Cargo's LTO settings](https://doc.rust-lang.org/cargo/reference/profiles.html#lto).

### Faster CPU compilation

For edit/build cycles where execution speed matters less, opt into
`fast-cpu-compile`. It reduces compiler optimization on selected expensive CPU
kernel workers and can substantially slow CPU execution. It is off by default,
works outside the container too, and can be combined with incremental builds.
It does not skip external dependency compilation or model downloads.

Build the inference executable with the feature:

```sh
cargo build --locked --release -p clumsy-inference --features fast-cpu-compile
```

Source: [CLI entry point](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/main.rs)
and [serving implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-inference/src/server.rs).
To run that configuration with `cargo run`, include `--features fast-cpu-compile`
before Cargo's `--`, then pass the usual server arguments. Cargo builds the
features requested by each invocation.

To try that feature on the [paged attention example](../tensors/paged-attention.md):

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-tensor \
  --no-default-features --features fast-cpu-compile --example paged_kv
```

Source: [paged_kv.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/paged_kv.rs).
The same kernel algorithms and exports remain available, and native GPU targets
retain their normal compiler hint policy. Omit this feature for normal CPU
runtime benchmarks, including the profile comparisons above. Cargo combines
dependency features, so see [feature unification](features.md#fast-cpu-compilation)
when another package also depends on Clumsy.

## Known limitations

### Small Codespaces

Small Codespaces are best suited to reading the source, editing examples and
lightweight checks. A cold release build can take tens of minutes even with
`CLUMSY_DEVICE=cpu`: CPU commands still compile the host tensor and kernel crates
before execution. Build time depends on the machine, compiler settings and cache
state. Scientific training can also run slowly on a small CPU host. Model inference
can have a long wait for the first token and slow output afterward, even for a
short prompt. CPU execution remains an unoptimized correctness path; a model that
loads and answers correctly can still be too slow for interactive chat.

Prefer a local devcontainer on a machine with enough CPU and memory for repeated
builds and substantial example runs. Even [the first CPU example](first-tensor.md)
has to compile its dependencies once.

[Incremental release compilation](#release-builds-while-editing) can reuse work
after edits, while [Codespaces prebuilds](#codespaces-prebuilds) prepare the tools
before the environment opens. The current container configuration does not
precompile Cargo dependencies, so the first build still performs that work.

### CPU editor analysis

The default CPU image (`Dockerfile`) includes the LLVM 23 development SDK,
libclang and Polly. The enabled rust-analyzer extension normally runs workspace
Cargo checks for diagnostics and build-script analysis. The workspace includes
`clumsy-gpu-intrinsics`, whose TableGen build dependency needs this host SDK even
when the editor is analyzing CPU code. See
[rust-analyzer's configuration](https://rust-analyzer.github.io/book/configuration.html)
and the [LLVM host prerequisites](installation.md#llvm-23-build-host).

`TABLEGEN_230_PREFIX=/usr/lib/llvm-23`, `LIBCLANG_PATH=/usr/lib/llvm-23/lib` and
`LLVM_CONFIG=/usr/lib/llvm-23/bin/llvm-config` select the host SDK. Keep the CPU
Dockerfile selected for this workflow. Rebuild the container after changing its
bootstrap files; reloading the editor alone does not install tools.

**How to check:** from the checkout in the rebuilt container, run:

```sh
"$LLVM_CONFIG" --version
cargo check --locked -j 2 -p clumsy-gpu-intrinsics
```

Then restart rust-analyzer and inspect initial analysis and checks after saving
for LLVM/TableGen failures. This checks host generation; the CPU image does not
include CUDA/ROCm SDKs or activate device-target editor branches.

### Generated intrinsics and editor targets

Build-script generation and target selection are separate. All images
provide the host tools that generate `generated-nvvm.rs` and
`generated-amdgpu.rs` in Cargo's `OUT_DIR`. The editor still analyzes the host
CPU target by default. Shared functions such as `exp_f32` resolve to their CPU
implementation in that view, including when navigation starts inside an inactive
GPU branch.

The `clumsy-compute` dependency on `clumsy-gpu-intrinsics`, the `nvvm` module and
the generated `ex2_approx_f` wrapper are gated to their device target. Successful
generation does not make those APIs active on the CPU. Rust-analyzer's
`cargo.target` selects the analysis target; `check.targets` only selects diagnostic
build targets. See its [configuration reference](https://rust-analyzer.github.io/book/configuration.html).

For an NVPTX view, the analysis target is `nvptx64-nvidia-cuda`; AMDGPU uses
`amdgcn-amd-amdhsa`. A device-specific editor profile also needs scoped Cargo
commands for build-script analysis and checks, so host applications are not built
for a GPU target. Such profiles are not preconfigured or qualified here. Use the
[CUDA](../backends/cuda.md) or [HIP](../backends/hip.md) workflow for native build
qualification; installing the full image does not establish GPU execution or
simultaneous navigation across every target.

### Codespaces dashboard access

The configuration forwards port 8000, but the inference server validates headers
before routing any request, including the dashboard, assets and health endpoint.
`Host` must name `localhost` or a literal IP address. A supplied `Origin` must use
HTTP and have the same authority, including port, as `Host`. Other DNS hosts
receive `421 invalid_host`; a rejected origin receives `403 foreign_origin`.
These are the current [local-server restrictions](../inference/serving.md).

GitHub's browser forwarding uses an HTTPS URL such as
`https://CODESPACENAME-PORT.app.github.dev`. Those host/origin values cannot pass
the server's validation unchanged. The live Codespaces proxy behavior has not
been qualified, so automatic forwarding alone is not evidence that browser-only
dashboard access or chat works. See
[GitHub's forwarding guide](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace).

For the local-server workflow, use VS Code desktop's localhost forwarding or a
localhost TCP tunnel, and open the resulting `http://127.0.0.1:PORT/` address.
The browser and API requests must use that same local origin. An explicit server
configuration for remote forwarded hosts and HTTPS origins is not implemented.

**How to check:** compare local access with the actual Codespaces browser URL,
inspect the headers reaching the service and any `invalid_host`/`foreign_origin`
response, then exercise both dashboard loading and a streamed chat POST. A
successful health request alone does not check the browser-origin path. Keep the
local forwarding route documented until browser-only access is qualified.

## Build and smoke-test on your host

Run from the repository root. Choose one build command:

```sh
docker build -f .devcontainer/Dockerfile -t clumsy-dev:cpu .
docker build -f .devcontainer/Dockerfile.nvidia -t clumsy-dev:nvidia .
docker build -f .devcontainer/Dockerfile.amdgpu -t clumsy-dev:amdgpu .
docker build -f .devcontainer/Dockerfile.full -t clumsy-dev:full .
```

For a plain Docker bind mount on Linux, optionally add
`--build-arg USER_UID="$(id -u)" --build-arg USER_GID="$(id -g)"`.
The account remains named `ubuntu`. Use a non-root host UID.

Start with a CPU check, even when the eventual target is a GPU. This writes Cargo
outputs into the mounted checkout, where they can be reused:

```sh
docker run --rm --init \
  --mount "type=bind,src=$PWD,dst=/workspaces/clumsy-tensor" \
  clumsy-dev:cpu bash -lc '
    cd /workspaces/clumsy-tensor
    set -e
    test "$(id -un)" = ubuntu
    rustc -vV
    CLUMSY_DEVICE=cpu cargo run --locked -j 2 -p clumsy-tensor \
      --no-default-features --example hello_tensor
  '
```

Look for `HELLO_TENSOR_PASS`. In an IDE terminal, use the
[same example](first-tensor.md) directly, without starting another container.

For any image, including the CPU default, check the host LLVM/TableGen setup
without launching GPU work:

```sh
"$LLVM_CONFIG" --version
cargo check --locked -j 2 -p clumsy-gpu-intrinsics
```

To test kernel compilation without a GPU, run the command for your image
(both in `full`). These compile a single `f32` exponential with vendor math,
including the CUDA assembler or AMD linker step:

```sh
cargo xtask cuda --family unary --sm 89 --ptx 8.8 --features kernel-exp,dtype-f32,vendor-math
cargo xtask amdgpu --family unary --gfx gfx1201 --wave 32 --features kernel-exp,dtype-f32 --vendor-math
```

With a native image, check device visibility with `nvidia-smi` or `rocminfo` in a
container started with the appropriate `runArgs`. Check that the GPU is idle
before running the [CUDA](../backends/cuda.md) or [HIP](../backends/hip.md) native
smoke workloads.
A driver listing or a successful host compile does not establish kernel execution.

`ROCM_VERSION` selects AMD's package repository in both AMDGPU and full builds.
`BASE_IMAGE` can override the base. The NVIDIA-only image expects NVIDIA's
APT repository and `CUDA_VERSION`; the full image expects the CUDA development
tools preinstalled. Keep overrides compatible with
Ubuntu 24.04 and the project's [LLVM 23 requirement](installation.md#llvm-23-build-host).
APT packages are resolved when building; the Dockerfiles are version selections,
not immutable package snapshots. Validate an actual image before publishing it.

### `InvalidDefaultArgInFrom` during an editor build

The CPU Dockerfile supplies `ARG BASE_IMAGE=ubuntu:24.04` before `FROM`.
[BuildKit checks that image arguments have valid defaults](https://docs.docker.com/reference/build-checks/invalid-default-arg-in-from/),
even when the build command supplies an override.

If this warning appears, inspect the Dockerfile named by the full build log.
Some editor versions generate an additional UID-update Dockerfile containing
`ARG BASE_IMAGE` without a default; this is a
[known Dev Containers warning](https://github.com/devcontainers/cli/issues/1229).
If the log identifies that generated file, update the IDE or Dev Containers
implementation that generated it. RustRover has its own implementation, so
updating an unrelated npm CLI may not affect its build. Keep UID mapping enabled
for checkout ownership; changing this repository's valid default does not repair
a separately generated Dockerfile. The warning alone does not establish that the
image build or container startup failed.

## Optional SSH for a host-built container

SSH is installed but **does not start by default**. The optional
`clumsy-sshd` command starts it in the foreground on container port **2222**.
Only the `ubuntu` user can log in, using a supplied public key. Password and root
login are disabled. No client keys, server host keys or credentials are baked
into the image.

The supplied public key must belong to the client that will connect, such as
your current development container. Keep the corresponding private key on that
client. On the Docker host, set an absolute path to its public-key file, then run:

```sh
CLUMSY_SSH_PUBLIC_KEY=/absolute/path/to/client_key.pub

docker run -d --init --name clumsy-dev-ssh \
  --publish 127.0.0.1:2222:2222 \
  --mount "type=bind,src=$PWD,dst=/workspaces/clumsy-tensor" \
  --mount "type=bind,src=$CLUMSY_SSH_PUBLIC_KEY,dst=/run/clumsy-ssh/authorized_keys,readonly" \
  --mount "type=volume,src=clumsy-dev-ssh-hostkeys,dst=/var/lib/clumsy-ssh" \
  clumsy-dev:cpu clumsy-sshd
```

Replace the image and add GPU flags when testing a native variant. The normal
entrypoint still prepares device groups before launching SSH.
The named volume preserves the server's identity when the container is recreated.

Get the server fingerprint through the trusted host terminal:

```sh
docker exec clumsy-dev-ssh ssh-keygen -lf /var/lib/clumsy-ssh/ssh_host_ed25519_key.pub
```

Connect from that host, check the displayed fingerprint against it, and save the
accepted host key:

```sh
ssh -p 2222 -i /path/to/client_key -o IdentitiesOnly=yes ubuntu@127.0.0.1
```

For automated smoke commands after the host key is trusted, retain host checking:

```sh
ssh -p 2222 -i /path/to/client_key \
  -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes \
  ubuntu@127.0.0.1 \
  'bash -lc "cd /workspaces/clumsy-tensor && cargo --version"'
```

Use `bash -lc` for remote commands: SSH starts with a fresh environment, and
`/etc/profile.d/clumsy-dev.sh` restores Rust and the installed SDK paths.

### Connecting from another container

A host publication on `127.0.0.1` is for host-local access. It is not a general
route from a separate bridged container.

When both containers use the same Docker daemon, put them on a shared
user-defined network. Run these commands on the host, replacing
`CURRENT_CONTAINER` with the existing client's container name:

```sh
docker network create clumsy-dev
docker network connect clumsy-dev CURRENT_CONTAINER
docker network connect clumsy-dev clumsy-dev-ssh
```

The client can then connect to `ubuntu@clumsy-dev-ssh` on port 2222 without a
published port. Verify the same host fingerprint for this hostname.
[User-defined Docker bridges](https://docs.docker.com/engine/network/drivers/bridge/)
provide container-name DNS. If the two containers use different daemons, publish
the SSH port on a specific host address reachable from the client instead;
see [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/).
A `host.docker.internal` alias alone does not make a loopback-only bind reachable.

### Add SSH to an editor-managed container

Uncomment `2222` in `forwardPorts` for editor-managed SSH forwarding; port `8000`
remains enabled for inference. Forwarding does not start the SSH daemon.
Keep the selected GPU `runArgs` and add the desired `--publish` option if access
through the Docker host is needed instead.
Add these mounts to `devcontainer.json`, using a public-key path available on
the Docker host:

```jsonc
"mounts": [
  "source=${localEnv:CLUMSY_SSH_PUBLIC_KEY},target=/run/clumsy-ssh/authorized_keys,type=bind,readonly",
  "source=clumsy-dev-ssh-hostkeys,target=/var/lib/clumsy-ssh,type=volume"
]
```

The editor must inherit `CLUMSY_SSH_PUBLIC_KEY`, or replace it with the absolute
host path. Rebuild the container to apply mounts and port changes. Then start
the optional service from the host:

```sh
docker exec -d --user root CONTAINER_NAME /usr/local/bin/clumsy-sshd
```

This is separate from RustRover's own SSH connection to a remote Docker host.

## Codespaces prebuilds

Use the default `Dockerfile` with the GPU `runArgs` left commented. Its CPU and
LLVM host tools support the first examples, intrinsic generation and editor
analysis without downloading CUDA or ROCm SDKs. Select a native variant only
when its compilation tools are needed and enough storage is available; GPU
execution still needs suitable hardware and drivers. GitHub documents that GPU
machine types are [not generally available in Codespaces](https://docs.github.com/en/codespaces/developing-in-a-codespace/getting-started-with-github-codespaces-for-machine-learning).

[Codespaces prebuilds](https://docs.github.com/en/codespaces/prebuilding-your-codespaces/about-github-codespaces-prebuilds)
prepare a repository, branch and devcontainer configuration in advance. They
move image/toolchain setup ahead of opening the environment; the installed image
still occupies storage and its snapshot must be transferred. Prebuilds do not
reduce a native image's SDK footprint. The configuration does not
download models or warm Cargo/kernel builds, so the first Cargo check still
builds its dependencies and generated bindings.

Once the configuration is on the intended GitHub branch, a repository admin can
enable a prebuild through **Settings → Codespaces → Set up prebuild**:

1. Select the branch (normally `main`) and `.devcontainer/devcontainer.json`.
2. Start with **Every push**, one useful region and one retained template version.
   Add regions or history when needed. Prebuilds consume Actions resources and
   storage per region/version.
3. Create the configuration and inspect its generated Actions run. No handwritten
   workflow or GHCR publication is required for this path.
4. Wait for **Prebuild ready** for that branch/configuration/region, then open a
   fresh codespace and run the host LLVM check and CPU example above. Also check
   initial rust-analyzer analysis and save-triggered diagnostics.

See [GitHub's configuration steps](https://docs.github.com/en/codespaces/prebuilding-your-codespaces/configuring-prebuilds)
for permissions and trigger options. **On configuration change** watches the
devcontainer JSON and its selected Dockerfile; do not rely on it to refresh a
change confined to `rust-toolchain.toml` or `.devcontainer/scripts/`. With that
trigger, manually refresh the prebuild for those changes, or use **Every push**.

GitHub creates and manages the prebuild workflow after repository setup. Merely
selecting a Dockerfile in Git does not enable it. Prebuilds run
`onCreateCommand` and `updateContentCommand`, but not `postCreateCommand`; use the
appropriate hook if dependency preparation is added later. There are no such
warm-up hooks in this configuration.

### Later GHCR images

Published container images can share the prepared toolchain across Codespaces,
RustRover and plain Docker. Publish separate CPU, NVIDIA, AMDGPU and full tags
after their host smoke checks pass. This is separate from repository prebuilds.

For a future published image, replace the whole `build` block with `image`;
keep the selected device flags and user/workspace settings. For example, a
proposed release tag would be
`ghcr.io/wireless4024/clumsy-tensor-dev:0.1.0-cpu`. This is a naming proposal,
not an already-published image.

Prefer release/toolchain-specific tags and record the tested digest when
publishing. Refresh the images when the pinned nightly or SDK baseline changes.
The Dockerfiles contain no checkout, model weights or compiled Clumsy binaries;
publication still needs the licenses/notices for the actual SDK and system
components shipped. No registry publication workflow is enabled by this setup.
