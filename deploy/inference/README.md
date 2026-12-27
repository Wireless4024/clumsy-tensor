# Standalone inference server

For a short container launch and the first model workflow, start with the
[inference user guide](../../docs/src/inference/index.md) and
[Docker quick start](../../docs/src/inference/docker.md). This deployment
reference covers image builds, Compose, state and publication.

The default Linux x86-64-v3 image supports both CUDA and HIP hosts.
The builder compiles the server and the selected kernels without needing a GPU.
The final image uses plain Ubuntu. NVIDIA Container Toolkit supplies `libcuda`
from the host; no CUDA compatibility driver or toolkit is baked in. For AMD,
the image carries the ROCm 7.2.4 HIP and HSA runtime libraries, their profiler
registration dependency, and COMGR (HIP needs it even for precompiled kernels).
An AMD host needs working kernel drivers and device nodes, not a ROCm SDK.
Neither model weights nor Open WebUI are included. To add a client on this
machine or another one, see the [independent Open WebUI project](../openwebui/README.md).
Build locally from the **repository root** (no registry release is assumed):

```sh
docker build -f clumsy-inference/Dockerfile -t clumsy-inference:local .
cd deploy/inference
```

The Docker builder selects the [Fast numerical policy](../../docs/src/kernels/build-configuration.md)
for the host and both kernel builds. Starting the server needs no policy flag.
The [Dockerfile](../../clumsy-inference/Dockerfile) lists the default targets:
11 CUDA architectures from `sm_75` through `sm_120` and 28 HIP wave32 processors
from `gfx1010` through `gfx1310`, including integrated GPUs. These are build
targets, not a guarantee of runtime or driver support on every card.

The builder compiles and packages CUDA first, then HIP, then builds the
inference executable. Within each backend, the requested targets
[share the builder's CPU budget](../../docs/src/kernels/build-configuration.md#distribution-archives).
For a smaller local build, select just the processors you need from the repository root:

```sh
docker build -f clumsy-inference/Dockerfile \
  --build-arg CLUMSY_BUNDLE_SMS=sm89:ptx88 \
  --build-arg CLUMSY_BUNDLE_GFX=gfx1201 \
  -t clumsy-inference:local .
```

Set either build argument to `none` to skip that backend's kernel build and
omit it from the executable. Leave an argument unset for the full target list.
For NVIDIA only, use `CLUMSY_BUNDLE_GFX=none` (no ROCm runtime in the image).
For AMD only, use `CLUMSY_BUNDLE_SMS=none`. Select at least one backend.

Each CUDA pair sets the GPU target **and** PTX ISA of that target's own Rust
compilation. A bare SM uses `CLUMSY_BUNDLE_PTX` (default `8.8`). The loader
selects the highest bundled SM not newer than the device; its driver must
understand that member's PTX ISA. No cubins are shipped. HIP bundles a wave32
code object for each listed processor and requires an **exact** `gfx` match;
one target per RDNA generation does not cover every chip in that generation.

The Compose files all run that same image. If you already have it in a private
registry, set `CLUMSY_INFERENCE_IMAGE` to that reference on the server instead
of building there. Select **one** launch command:

```sh
# No GPU passthrough
docker compose up -d

# NVIDIA: host driver and NVIDIA Container Toolkit configured for Docker
docker compose -f compose.yaml -f compose.cuda.yaml up -d

# AMD: select the render node belonging to the gfx1201 GPU on this host
export CLUMSY_RENDER_DEVICE=/dev/dri/renderD128
export CLUMSY_RENDER_GID=$(stat -c %g "$CLUMSY_RENDER_DEVICE")
export CLUMSY_KFD_GID=$(stat -c %g /dev/kfd)
docker compose -f compose.yaml -f compose.hip.yaml up -d
```

Check `curl -fsS http://127.0.0.1:8000/api/status` or open the dashboard at
`http://127.0.0.1:8000/`. The server starts without a model; select a model
and its device in the dashboard. `/health` returns `503` until a model is
ready.

Those dashboard and curl examples assume `CLUMSY_INFERENCE_API_KEY` is unset.
To protect the API, export the operator-generated key before `docker compose up -d`;
Compose passes it to the server at runtime. An explicitly empty key fails startup.
See [how to call a protected server](../../docs/src/inference/serving.md#optional-http-bearer-key).
Do not commit the key or share rendered Compose configuration containing it.
For a shared WebUI, see [remote access and the admin trust boundary](../openwebui/README.md#remote-access-and-the-admin-trust-boundary).

Neither mode provides TLS. Keep the loopback port mapping. To use
it from a different machine, forward it with `ssh -L 8000:127.0.0.1:8000 HOST`
rather than opening the management API to the network. See the
[user guide](../../docs/src/inference/index.md) for loading models and
the [binary release notes](../../docs/src/getting-started/installation.md#binary-release)
before redistributing a build.

### What persists when the container is replaced?

[Compose](compose.yaml) mounts one named volume, `state`, at `/var/lib/clumsy`,
the server user's `HOME`. The default paths below are all inside that mount;
you do not need separate volumes for them.

| On disk | Default path inside the container |
|---|---|
| Dashboard download of a new Hub model ID (no cache override) | `/var/lib/clumsy/.config/clumsy-inference/profiles/model-cache/<generated-key>/hub` |
| Shared Hugging Face Hub cache (when no per-model cache is selected) | `/var/lib/clumsy/.cache/huggingface/hub` |
| Saved Clumsy inference profiles | `/var/lib/clumsy/.config/clumsy-inference/profiles` |
| [NVIDIA driver JIT cache](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-cache-path), when used | `/var/lib/clumsy/.nv/ComputeCache` |

If you override `HF_HUB_CACHE`, `--profiles-dir` or `CUDA_CACHE_PATH`, keep
the new path under `/var/lib/clumsy` or mount it separately. A server started
directly on the host uses its host paths, not the Compose volume.

From `deploy/inference`, print the actual volume name without starting a container:

```sh
docker compose config --format json | jq -r '.volumes.state.name'
```

With the default project name this prints `inference_state`. If you launched
with `-p`, use the same project name here and on the next `up`. Plain
`docker compose down` keeps the volume; **`docker compose down -v` deletes it**,
including the downloads and saved profiles.

### If model downloads fail inside a nested Docker engine

If the host can reach the Hub but the inference container cannot resolve it
**or** connect to it over HTTPS, check the Docker bridge's outbound networking.
Setting `dns:` alone cannot repair a missing NAT route. On a trusted Linux host
you can run just inference on the host network instead. From `deploy/inference`,
append `-f compose.host.yaml` **last** to the same project's launch command:

```sh
# AMD example; keep the device/group settings and project name used above.
docker compose -f compose.yaml -f compose.hip.yaml -f compose.host.yaml up -d
```

The override removes port publishing and binds Clumsy itself to `127.0.0.1:8000`.
Do not replace that listener with `0.0.0.0` on the host network. This mode shares
the host's network namespace; use the ordinary bridge where it works. Applying
it recreates the server, so finish active jobs first. The same project's `state`
volume is reused; select/configure models again after restart. For a custom
startup command, retain its model arguments **and** use the loopback listener.

## Local release dry run

From the repository root on Linux x86-64-v3, use Docker with Buildx Bake,
Python 3.11+ and the `zstd` command:

```sh
python3 deploy/inference/release.py
```

With no arguments this builds all release targets. For quicker **local checks**,
`--sms` and `--gfx` supply the Dockerfile's `CLUMSY_BUNDLE_SMS` and
`CLUMSY_BUNDLE_GFX` arguments to both the image and the export:

```sh
python3 deploy/inference/release.py --sms sm89:ptx88 --gfx none  # NVIDIA only
python3 deploy/inference/release.py --sms none --gfx gfx1201    # AMD only
```

This builds an untagged local image and exports the files from the same Docker
build. It prints the Zstd version, image ID, a new directory under `target/dist/`,
the compressed executable's byte count and SHA-256 checksums for each file.
It does not push an image, tag a commit or create a GitHub release.
It passes the checkout's commit and commit date to the build, so
`clumsy-inference --version` names them, with `-dirty` when tracked files differ
from that commit.

| File | Contents |
| --- | --- |
| `clumsy-inference.zst` | The Linux executable with function names but no debug sections, compressed with `zstd --single-thread -19 --long=27` |
| `cuda.tar`, `hip.tar` | One collection per enabled backend, with the original per-family kernel archives and receipts checked against the embedded bytes and receipt hashes |
| `notice.zip` | The image's Clumsy and applicable ROCm notices plus `Cargo.lock` |

The dry run [decompresses the download](../../docs/src/getting-started/installation.md#binary-release),
compares the restored executable byte for byte with both the export and the
runtime image, then runs its `--version` before saving the downloads.

The collections store their members uncompressed, in name order and with a
fixed timestamp, so the same export always packs to the same bytes. The kernel
archives inside the tar files are already compressed.

The executable already contains the selected kernels. The tar files are for
people reusing those kernels, not extra installation steps. The standalone
executable needs compatible host drivers and libraries; it does not include
the container's ROCm runtime. Only the image sets `RUST_BACKTRACE=1` by
default; see [local panic diagnostics](../../docs/src/inference/index.md#check-stop-and-come-back).

The ZIP is a starting point for review, **not** the full source-backed
distribution inventory. Complete the checks below before distributing either
the image or the downloads.

## Before publishing to GHCR

The default server binary embeds CUDA and HIP kernels built with Clumsy's own math.
Neither build enables `vendor-math`, so the kernels do not link CUDA `libdevice`
or HIP OCML. HIP kernels link ROCm's OCKL and its configuration bitcode only
when `clumsy-compute/alloc` is enabled. The Dockerfile leaves that feature off
but retains the notice from the builder's `rocm-device-libs` package.

The runtime image does not ship the CUDA SDK or the NVIDIA driver; CUDA
deployments use the host driver. For AMD, the image carries:

| Shipped material | Where to find its terms inside the image |
|---|---|
| `rocm-device-libs` package notice | `/usr/share/doc/clumsy-inference/licenses/rocm-device-libs.txt` |
| Four ROCm userspace libraries | `/opt/rocm/share/doc/{hip,hsa-rocr,rocprofiler-register,amd_comgr}/` |

Before a public push:

1. Complete the [binary distribution inventory](../../docs/src/development/distribution.md)
   for the actual image and its build features. Include the Rust runtime,
   linked crates, embedded kernels, copied shared libraries, and Ubuntu packages;
   retain applicable notices and satisfy any corresponding-source obligations.
   A default-feature archive or the top-level Cargo license is not a substitute.
2. Review the terms for the build toolchains and the intended distribution.
   [CUDA Toolkit 13.3.1 EULA, CUDA Supplement §2.1](https://docs.nvidia.com/cuda/archive/13.3.1/eula/index.html#license-scope)
   limits the SDK's **development use** to applications for systems with NVIDIA GPUs.
   That is distinct from §2.2 on distributing SDK components: leaving `nvcc`
   out of the final layer does not change which tools built the binary. This
   distinction motivates an SDK-free CUDA build for a server that can also run
   on AMD-only systems. It is not a finding that the combined binary is prohibited,
   or that choosing portable PTX clears the image for redistribution.
3. The local build leaves `org.opencontainers.image.licenses` unset. If setting
   it for a release, use the reviewed SPDX expression for the **image**, not the
   source repository's license. Keep the complete notices available in the image.

### NVIDIA SDK input checklist

Use this list when changing the Docker recipe or selecting release features.
Inspect the **builder and its inputs**, not just `ldd` in the final image.

| Input or path | What the portable build must exclude |
| --- | --- |
| `nvidia/cuda` build stage and `cuda-nvcc-*` package | Use Ubuntu plus Rust/LLVM. Installing that package brings in CUDA tools even when the build never invokes `nvcc`. |
| `ptxas` and prebuilt `.cubin` files | The ordinary bundler assembles PTX for `CLUMSY_BUNDLE_SMS`. Portable archives must contain per-target PTX, not cubins from the current build, a cache, or an older image store. |
| NVIDIA `libdevice.10.bc` | Do not link it into kernels. Dropping the `.bc` file from the final layer would not remove code already linked from it. |
| `cublaslt`, `vendor-header`, `vendor-library`, CUDA `profiling` | Respectively require `cublasLt.h`, regenerate declarations from SDK headers such as `cuda.h`, acquire vendor SDK material, or compile against NVTX headers. Keep these features off for the portable image. |
| SDK binaries copied from another stage | Do not ship `libcublasLt.so`, `libcudart.so`, a CUDA stub/compatibility driver, or inspection tools such as `nvdisasm`. None is needed to pass Clumsy PTX to the host driver. |

**Not removed:** PTX emitted by Rust/LLVM, Clumsy's checked-in CUDA driver ABI
declarations (see [provenance and notices](../../clumsy-gpu-driver/THIRD_PARTY_NOTICES.md#nvidia)),
and the **user's NVIDIA driver and its PTX JIT at run time**. The latter is a host
dependency, not a build input or a file shipped in the image. This is an SDK
input inventory, not a certification that no NVIDIA-origin material exists.

From the repository root, after review, build a **local** release candidate:

```sh
docker build -f clumsy-inference/Dockerfile \
  --label "org.opencontainers.image.licenses=${IMAGE_LICENSES:?set the reviewed SPDX expression}" \
  -t clumsy-inference:release-candidate .
docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.licenses"}}' clumsy-inference:release-candidate
```
