# Run with Docker

This starts the same dashboard as `clumsy-inference serve`. Model downloads and
settings live in a persistent volume; you select models after opening the browser.

## Choose an image

The public 0.1.0 image for Linux x86-64-v3 is **about 190 MB compressed**.
It includes NVIDIA CUDA PTX from SM 75 through SM 120 and AMD HIP wave32
kernels for discrete and integrated GPUs. You download model weights separately.

Pull the image from GitHub Container Registry without signing in:

```sh
CLUMSY_INFERENCE_IMAGE=ghcr.io/wireless4024/clumsy-inference:0.1.0
docker pull "$CLUMSY_INFERENCE_IMAGE"
```

Or build locally from the repository root:

```sh
docker build -f clumsy-inference/Dockerfile -t clumsy-inference:local .
CLUMSY_INFERENCE_IMAGE=clumsy-inference:local
```

By default the builder packages CUDA, then HIP, before building the executable.
Each backend [shares the available CPUs across targets](../kernels/build-configuration.md#distribution-archives).
For a smaller build, see [other GPU targets](#other-gpu-targets).

## Start one container

Choose one command below. They publish the dashboard only on the host's loopback
address and use the same named volume.

### CPU

```sh
docker run --rm --name clumsy-inference \
  -p 127.0.0.1:8000:8000 \
  -v clumsy-inference-data:/var/lib/clumsy \
  "$CLUMSY_INFERENCE_IMAGE"
```

### NVIDIA

Configure the host's NVIDIA driver and NVIDIA Container Toolkit for Docker first.

```sh
docker run --rm --name clumsy-inference --gpus all \
  -p 127.0.0.1:8000:8000 \
  -v clumsy-inference-data:/var/lib/clumsy \
  "$CLUMSY_INFERENCE_IMAGE"
```

The first request on a card waits while the NVIDIA driver compiles the bundled
PTX, [from a couple of minutes to about seven](../backends/cuda.md#first-load-of-a-ptx-image).
The driver's cache lives in the named volume, so later starts skip that wait.

### AMD

Choose the render node for your AMD GPU; `renderD128` is an example, not an
automatic GPU selection. The host needs working AMD kernel drivers.

```sh
CLUMSY_RENDER_DEVICE=/dev/dri/renderD128
docker run --rm --name clumsy-inference \
  --device /dev/kfd --device "$CLUMSY_RENDER_DEVICE" \
  --user "1000:$(stat -c %g /dev/kfd)" \
  --group-add "$(stat -c %g "$CLUMSY_RENDER_DEVICE")" \
  -p 127.0.0.1:8000:8000 \
  -v clumsy-inference-data:/var/lib/clumsy \
  "$CLUMSY_INFERENCE_IMAGE"
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and continue with
[add a model](index.md#2-add-a-model). No text model is required to open the
dashboard or configure an image/speech task. Use `/api/status` to check the idle
service; `/health` is only successful when a text model is ready.

The image enables Rust panic backtraces by default. The panic message can
identify the source file and line where the panic occurred. Stack frames
retain function names but omit file and line numbers. Check the container logs
and remove private details before sharing them. To disable backtraces,
add `-e RUST_BACKTRACE=0` before the image name in `docker run`.

## Keep your models and settings

The named volume `clumsy-inference-data` stores the container's home directory,
including downloaded files and saved profiles. Reuse it on later starts. Stop
with **Ctrl-C**, or from another terminal:

```sh
docker stop clumsy-inference
```

`--rm` removes the stopped container, while the named volume remains.

To use a model directory already on the host, add
`-v /absolute/host/models:/models:ro` before the image name in the launch command.
Choose **Server path** in the Library and use `/models/...` inside the container.

## Other GPU targets

For a local build, select just the targets you need. For example, to build for
an NVIDIA SM 89 device and an AMD `gfx1201` device:

```sh
docker build -f clumsy-inference/Dockerfile \
  --build-arg CLUMSY_BUNDLE_SMS=sm89:ptx88 \
  --build-arg CLUMSY_BUNDLE_GFX=gfx1201 \
  -t clumsy-inference:local .
```

To build for **NVIDIA only**, replace `gfx1201` with `none`. For **AMD only**,
replace `sm89:ptx88` with `none` instead. Set `none` explicitly: omitting a
build argument selects that backend's full target list. The disabled backend's
kernels are not built, and images without HIP omit the ROCm runtime.

HIP needs an exact bundled `gfx` match. CUDA chooses a compatible bundled SM,
and the host driver must understand that member's PTX version. GPU passthrough
alone does not add missing model kernels to an image.

The repository also provides `deploy/inference/compose.yaml` and CUDA/HIP
overrides for Compose users. Their deployment README covers Compose-specific
state, custom networks and image publication.
