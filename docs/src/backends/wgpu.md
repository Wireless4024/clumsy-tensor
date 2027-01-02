# WGPU provider

`clumsy-wgpu-backend` is a separate execution provider for native Vulkan,
Metal on Apple platforms, and [browser WebGPU](#browser-webgpu). It implements the public
[backend SDK](dynamic.md), keeps its concrete
device/buffer/module/dispatch types inside the provider, and launches the
embedded shader entries of the built-in kernel families. It registers no
module of its own.

Tensor reaches it through `Device::Dynamic`, ordinary dynamic storage and the
ordinary kernel interface. Linking the provider does not change
CPU/CUDA/HIP device selection or their concrete dispatch paths.

## Enable and select

Tensor's `wgpu` feature includes `dynamic` and anchors the provider with its
platform defaults: SPIR-V on native targets, also WGSL on Apple, and WGSL alone
on `wasm32`.
The provider embeds the shader entries that `cargo xtask spirv` builds into the
image store, so build them once first; without them the build still succeeds
and the first shader operation fails naming that command. This applies to every
consumer below. On native hosts the small device example uses ordinary Tensor Add:

```sh
cargo xtask spirv --locked
CLUMSY_DEVICE='wgpu(adapter=0)' cargo run --release --locked \
  -p clumsy-tensor --no-default-features --features wgpu --example device
```

Add [`--verify`](spirv.md#verify-the-published-spir-v) to the shader build to
validate every published SPIR-V record without a device. The separate
[`wgpu-pipelines` release case](../development/testing.md#pre-release-checks-and-manual-tagging)
also asks a Vulkan driver to compile every record the adapter supports, including
fallbacks. Normal applications still compile only the selected record on demand.

On native hosts an application can instead enable only Tensor's `dynamic` feature, add
`clumsy-wgpu-backend` separately and choose exactly which archives to embed.
Set `default-features = false` and `features = ["wgsl"]`, `["spirv"]` or
`["spirv", "wgsl"]` on the provider. Other dependencies can still add formats.
Retain the provider with:

```rust,ignore
extern crate clumsy_wgpu_backend as _;
```

The [external consumer example](https://github.com/Wireless4024/clumsy-tensor/tree/main/tools/wgpu-backend-example)
uses that dependency arrangement:

```sh
CLUMSY_DEVICE='wgpu(adapter=0)' cargo run --release --locked \
  -p wgpu-backend-example
```

Both forms also support `Device::dynamic("wgpu", "adapter=0")?`. Reuse or clone
the initialized owner for tensors that share work. A second initialization is a
different execution owner even when it selects the same adapter.

WGPU adapter indices need not match CUDA/HIP ordinals. For development on a
shared machine, [select the physical card and its lock together](../getting-started/environment.md#share-a-vulkan-card-with-cuda-or-hip-tests).
Normal workloads leave locking off.

### Browser WebGPU

Enable Tensor's `wgpu` feature on `wasm32-unknown-unknown` and call
`Device::webgpu().await?` in a dedicated Web Worker. The browser chooses the
adapter. There is no linker registry, adapter ordinal, or synchronous device
opening. The provider requests no optional features and uses only translated
WGSL entries. The native operation tables below are **not** a browser support list.

Build a static site for [Tensor operations and gradients](../features/clumsy-tensor.md#browser-operation-coverage)
and [tiny SmolLM3](#smollm3-in-a-browser-worker). Use the
[shader prerequisites](spirv.md#prerequisites), `wasm-bindgen` CLI matching
`Cargo.lock` and the [reference Python](../development/testing.md#generated-binary-fixtures)
for `clumsy-transformer`. The builder selects just the inline F32 matrix
product from `nn`, not the BF16 cooperative matrix entry. No GPU, pretrained
weights or inference server are needed to build. From the workspace root:

```sh
py=${CLUMSY_TEST_PYTHON:-.venv-test-references/bin/python}
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 "$py" clumsy-tensor/examples/browser_webgpu/build.py
python3 -m http.server --bind 127.0.0.1 --directory target/browser-example/site 8000
```

The [builder](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_webgpu/build.py)
builds the selected exports together, checks for WGSL in the receipts, embeds
them in one `wasm32-unknown-unknown` example and generates a local reference
fixture. Set `CARGO_BUILD_JOBS` to limit build parallelism. Serve the contents
of `site/` together over loopback or HTTPS, with `application/wasm` for the
binary. This single-worker example doesn't need shared memory or cross-origin
isolation. Python plays no part in execution beyond serving files.

Open `http://127.0.0.1:8000/browser_webgpu.html` with worker WebGPU enabled.
Expect `WEBGPU_FILL_PASS WEBGPU_DRAIN_PASS WEBGPU_SILU_PASS WEBGPU_AUTOGRAD_PASS F64_SQR_CPU_FALLBACK_PASS`
and a report from the actual `GPUDevice`. The check requires
`isFallbackAdapter: false`; the browser may hide the adapter's name.
Append `?cpu` to run the same operation and gradient checks in the same WASM
without requesting an adapter. Expect `CPU_AUTOGRAD_PASS`.
Use [the model links](#smollm3-in-a-browser-worker) for prefill, decoding and
training or [time repeated inference](#browser-qualification).

The
[example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_webgpu.rs)
first checks the SDK's 24-byte U32 fill packet, both guards around a 65-word
fill starting four bytes into a view at byte eight, and three overlapping
runtime sessions draining after cancelling their explicit waits.

It then calls `Tensor::apply` on a contiguous F32 view with a nonzero origin
and automatic CPU transfers disabled. Readback is explicit. Since `apply`
allocates exactly the result, the example replays the same generated entry
into a guarded destination and checks every result bit and both guards.
For 22,289 inputs it checks both SiLU variants:

- **Accurate:** within 4 ULP of a separate exponential formula on the same
  device for finite inputs, including the tails. Reference zeros must stay
  zero and `−∞` must give `−0`.
- **Native:** absolute error divided by `max(1, abs(x))` at most `2⁻¹⁰`
  against the host formula outside the underflow tails. Both variants must
  preserve `+∞`. The portable shader reports dropped NaNs without failing.

The worker then checks first-order gradients with automatic transfers still
off. It also checks that masked IDs are ignored and the first out-of-bounds
ID is reported even when a later ballot finds another error. It tests fallback
separately: WGSL cannot square F64 values, so only the
untracked call with explicit transfer permission may run on the CPU and return
its result to WebGPU. This does not count as GPU arithmetic.

On wasm32, Tensor reserves part of each 32-bit address for the resource
number. With two or three resources (inputs, outputs and scratch combined),
each view's byte origin plus length must be **below 1 GiB**. More resources
leave fewer offset bits. The device limits below still apply.

#### SmolLM3 in a browser worker

Use the page above with `?smollm3` for hardware WebGPU or `?smollm3&cpu`
for WASM without an adapter. Both load `smollm3.safetensors` from the site.
Expect `SMOLLM3_PASS prefill=3 decode=3 gradients=38 updates=38`, the loss
falling from about 3.45 to 3.18, maximum absolute errors and the device.
Only static files cross the network. The [Tensor example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_webgpu/smollm3.rs)
uses a fixed four-layer SmolLM3 with seeded weights widened from BF16 to F32,
not SmolLM3-3B or the [native BF16 training path](#one-bf16-smollm3-step).

- Prefill three tokens, then feed three known continuation tokens one at a
  time, reusing each layer's keys and values. Compare all 32 logits at every
  position against independent Hugging Face runs on fresh prefixes.
- Start again with all six tokens. Train on the last three next-token labels
  with mean cross-entropy. Check logits, loss and every parameter gradient,
  including the shared embedding and output weight. Apply SGD at `1/32` using
  the worker's gradients, then check every weight, fresh logits and loss.

The builder uses PyTorch CPU and Transformers eager attention. To reproduce
the CUDA training reference from the [device checks](../features/clumsy-tensor.md#browser-operation-coverage),
run `"$py" clumsy-transformer/tests/fixture_generators/smollm3.py --browser-fixture target/browser-example/seed --device cuda:0 --output target/browser-example/site/smollm3.safetensors`
instead of using the bundled CPU reference.
The bound is `t + t * abs(reference)` with `t = 3e-5` for logits, losses and
gradients and `1e-6` for updated weights. The worker also checks the F32 SGD
calculation exactly against its own gradients. Neither mode enables automatic
transfers. The host prepares token IDs, labels, rotary factors and the causal
mask, and reads back validation status and results for comparison.

#### Browser qualification

Open `browser_webgpu.html?smollm3&bench` or add `&cpu` to time the same
checked inference in a single CPU worker. The worker reports elapsed
milliseconds with `performance.now()`:

- **Init**: worker time origin through WASM loading and instantiation.
- **First checked**: from the same origin, including init, fixture fetch,
  device and weight setup, first-use compilation and the first verified
  sequence. Neither measurement includes launching the browser.
- **Steady**: median and range of 11 more sequences after three warmups
  (including the first). Each starts with an empty KV cache on the same
  device and weights, prefills three tokens, decodes three known tokens and
  reads back and checks all 192 logits. The training step runs once afterward,
  outside the timers. This is wall time, not GPU kernel time or tokens/s.

One fresh headless Chrome 145.0.7632.6 launch per mode on Linux, AMD Ryzen 9
9950X3D2, uncompressed loopback HTTP. Both loaded the same 99.1 MiB WASM
and 113,808-byte fixture. These are **dev profile** results for the example
as built (`wgpu` and [fast-cpu-compile](../getting-started/features.md#fast-cpu-compilation),
`wasm-bindgen` 0.2.129 without the name section), not optimized model timings.

| Mode | Init (ms) | First checked (ms) | Steady (ms) | WASM memory, init → after training |
| --- | ---: | ---: | ---: | ---: |
| CPU, WebGPU disabled | 204.3 | 290.6 | 16.1 (14.4–18.4) | 2.375 → 2.75 MiB |
| WebGPU, GeForce RTX 4080 | 207.2 | 1918.5 | 378.6 (368.8–483.0) | 2.375 → 133 MiB |

CPU was faster on this tiny graph. Chrome used `--disable-gpu --disable-features=WebGPU`
for CPU and `--enable-gpu --use-angle=vulkan --enable-features=Vulkan --disable-vulkan-surface`
for GPU. The device reported NVIDIA Lovelace, not a fallback; Chrome identified
the RTX 4080 via ANGLE/Vulkan. Other browsers and adapters are untested.

Memory is `wasm.memory.buffer.byteLength`, not download size, process memory,
peak live allocations or VRAM. WASM32 addresses at most 4 GiB of linear memory;
the browser may deny growth earlier. The tested `GPUDevice` granted 2 GiB per
buffer and storage binding, 10 storage buffers per shader stage, 48 KiB of
workgroup storage and 1024 invocations per workgroup. These are limits, not
available memory. The [view offset bounds](#browser-webgpu) still apply.

### Device limits

Initialization requests the largest one-dimensional workgroup within both the
adapter's X and total-invocation limits and the shader build profile, up to 1024
invocations. It requests the adapter's full workgroup storage and per-stage
storage buffer limits. Count one binding for the packet as well as the views.
Storage buffers can use the adapter's buffer and storage-binding limits up to
2 GiB. A whole allocation including word padding must fit both limits, and
each shader access must end below 2 GiB.
Other limits retain their portable defaults. This policy also
applies with `features=none`; optional arithmetic features are a separate choice.
Each record must fit the opened device's grant. A 16 KiB device can still run
smaller records. Larger ones are skipped during selection, not submitted to the
driver. WGSL uses the storage requirement of the record it translates.
For example, Q8_0's 64×32 MMQ needs 23.5 KiB. A 32 KiB grant covers that
tile; at 16 KiB, Tensor decodes the weight for the matrix product and can
still use MMVQ for short inputs. Include the decoders and dense shaders for
the fallback. These checks do not predict [compiler limits](spirv.md#entry-records).

### Apple platforms

With the default features on a Mac the provider opens Vulkan and Metal with the same selector and
takes whichever the machine offers:

- **With [MoltenVK](https://github.com/KhronosGroup/MoltenVK):** the GPU's
  Vulkan adapter, when it reports Vulkan 1.2 or newer, replaces its Metal one
  and receives each entry's SPIR-V as built. MoltenVK then translates it for
  Metal.
- **Without it:** no Vulkan adapter exists, so the provider opens Metal. Metal
  takes no SPIR-V; the Apple defaults embed the WGSL translations and the provider
  loads each entry's, where it has one.

WGPU finds MoltenVK by loading `libvulkan.dylib` through the dynamic loader's
ordinary search. A directory on `DYLD_LIBRARY_PATH` in which that name links
to `libMoltenVK.dylib` is enough:

```sh
DYLD_LIBRARY_PATH=/path/to/moltenvk CLUMSY_DEVICE='wgpu(adapter=0)' ./wgpu-backend-example
```

The provider neither ships nor installs MoltenVK, and has no selector that
keeps Metal while MoltenVK is on that path. The adapter ordinal, and so the
default lock key, counts Vulkan adapters in a process that finds a Vulkan 1.2
or newer MoltenVK and Metal ones in a process that does not. Development jobs
using the optional lock must agree on the physical-card mapping across these APIs.
Both routes are qualified only
through binaries that
[Cross-compiling](../getting-started/cross-compiling.md#macos) builds on Linux,
after `cargo xtask spirv` has built the shader entries there.
See [Check Metal operation coverage](#check-metal-operation-coverage) to
distinguish a native WGSL run from a MoltenVK run on the same Mac.

## Supported execution

Strided casts and pointwise operations that outgrow their inline axes use
device copies. Tensor expands broadcast views to the output shape before
packing them. Budget up to one dense temporary per non-contiguous input;
neither the packing nor the operation requires an implicit CPU transfer.
The copy and the contiguous operation both need runnable shader records.

| Surface | Current contract |
| --- | --- |
| Device | Native Vulkan discrete or integrated adapter. On [Apple platforms](#apple-platforms), MoltenVK's Vulkan adapter when it reports Vulkan 1.2 or newer, otherwise the Metal one. Software, virtual and other adapter types are rejected. |
| Arithmetic baseline | Baseline records use U32/F32 arithmetic and can [convert packed values in software](spirv.md#current-profile-and-numerical-policy), including BF16 RMSNorm and F16 or BF16 Add, Sub and Mul. Not every entry has a baseline record: for example, F64 softmax requires native Float64. The first record of those F16 entries, and of the data family's casts to or from F16, computes in 16-bit floats, where the device grants them and the float controls that define them. A build under the default [`--int64 software`](spirv.md#entry-records) policy computes 64-bit integers, index products included, as pairs of U32 words in every record. Under `--int64 native`, the first record of a strided unary entry, and of an `_inline_grid_stride1` entry of the binary and ternary families, divides its element indices through a 64-bit product, and may test its packet's axes tag as one 64-bit value, where the device grants 64-bit integers. Reduction entries including F32 sums, softmax and RMSNorm can use hardware shuffles within [logical subgroups](spirv.md#logical-and-hardware-subgroups) where each group of 32 consecutive invocations occupies 32 aligned hardware lanes in order. The first record of an entry that computes in 32-bit floats declares that they keep the sign of zero, NaNs and infinities, and runs where the driver honors that; a first record asks for all that applies to it at once. A Vulkan 1.2 or newer adapter is opened with shader passthrough and the optional shader features it offers (16 and 64-bit integers, 16 and 64-bit floats, and [BF16 cooperative matrices](spirv.md#bf16-cooperative-matrices) for matching devices). `features=none` declines those and [pass timestamps](#prepared-kernel-timing). |
| Shader form | Vulkan 1.2 or newer prefers embedded SPIR-V: the first [record](spirv.md#entry-records) whose requirements the device grants. Without passthrough or without SPIR-V, the provider needs WGSL and offers only translated entries. It never changes format to retry a rejected entry. |
| Transfers | Owned exact-byte upload, write and readback, including odd physical extents and byte regions. |
| Tensor binary | `add`, `sub`, `mul` and `div` of F16, BF16, F32 or F64; `maximum`, `minimum` and the comparisons `eq`, `ne`, `lt`, `le`, `gt`, `ge` (a U8 result) of F16, BF16, F32, F64, U8, U16, U32 or I64; U8 `bitand` and `bitor`; and BF16 `add` with an F32 right operand. Strided and broadcast operands use inline indexing for up to six normalized axes with 32-bit extents and strides and fewer than 2^31 elements, then device packing for external axes. Nonzero logical origins and read-only input aliases such as `x.add(&x)` are included. [In-place accumulation](../tensors/ownership.md) of BF16/F32/F64 uses the initialized destination for disjoint flat and inline sources. |
| Tensor unary | `Tensor::apply` of a built-in operation whose entry for the input's dtype and layout is [published](spirv.md#build-the-existing-kernel-example), with any logical origin: the contiguous entry on a contiguous input, the strided one on a layout that fits six axes of 32-bit extents and strides once [normalized](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/prepared_axes.rs) (singleton axes dropped, neighbours that are contiguous in memory merged), with permuted, stepped and repeated axes included. External axes use the packed path above. On the adapters they were run on (an NVIDIA card on its own driver and an AMD card on Mesa's RADV), the F32 entries for sign, ceiling, floor, `Round` in every mode, clamping, addition, subtraction and multiplication operations matched the CPU's values for the tested inputs in both layouts and the ported error functions and `DerivativeExp::Libm` stayed within 4 ULP; the [numerical policy](spirv.md#current-profile-and-numerical-policy) states what a device leaves undefined. Division and the others evaluate the device's native shader math, whose accuracy is the platform's. The BF16 entries cover the F32 list without the cosine, sine, `Log10`, `Log1p` and the derivative recipes. Each computes as the CPU's does: negation, the absolute value and the sign act on the stored bits, ReLU and clamping select among stored values, the identity copies one, and the others widen a value to F32, apply the F32 operation and round the result once to BF16. On the NVIDIA card every one matched the CPU bit for bit on the tested values in both layouts and both records, and on the AMD card all but two did, SiLU, with one tested value on the neighbouring BF16 value, and GELU, whose far negative tail differed by less than 1e-6 as its F32 entry's does. F64, F16, integer and raw FP8 entries use the same dispatch. Entries with 64-bit arithmetic, including Full F16 affine, need the declared Float64 controls. Capture is the same as on other owners. [First-order unary gradients](../features/clumsy-tensor.md#backends) use the saved input, output and configuration. Tensor checks the requested backward entry before recording and packs strided inputs and seeds on the device. F32 `neg`, `div_scalar` (`UDiv`) and `rsqrt` keep their composed derivatives. A forward entry alone does not admit a tracked input. |
| Tensor selection and FMA | `Tensor::where_cond` with a U8, U16, U32 or I64 mask over F32, F64, F16, BF16, U8, U16, U32 or I64 values; `Tensor::clamp` with three same-type F32, F64, F16 or BF16 tensors; `Fma` of F32, F64, F8E4M3FN or F8E5M2 through `operation::invoke`. All take permuted and broadcast inputs, nonzero origins and read-only input aliases. Inline traversal takes up to six non-singleton axes with each extent, the element count and each input span below 2^31 elements. Larger layouts use device packing within the copy limits. Selection copies the chosen bits. FMA uses the shader's `fma`, whose [rounding is the device's](spirv.md#current-profile-and-numerical-policy). |
| [First-order pointwise gradients](../features/clumsy-tensor.md#backends) | F32, F64 and BF16 arithmetic, extrema, selection and tensor clamp; F32, F64 and raw FP8 FMA. Equal-shape multiplication, ordered division's right operand and tensor clamp write directly to gradient destinations. Broadcast gradients sum back to the operand shape in F32 or F64. BF16 and raw FP8 gradients use F32 reductions. F64 arithmetic requires the adapter's Float64 controls. F16 binary and tensor selection operations are forward only. |
| Tensor casts | All 216 nonidentity pairs in the first two rows of [Casts](../features/clumsy-tensor.md#casts), with any logical origin. Strided sources pack on the device. An entry computing in F64 requires native Float64. For [tracked casts](../features/clumsy-tensor.md#shape-movement-and-casts), a conversion from the result cotangent to the input gradient dtype also needs its own entry. |
| Tensor sum and mean | `sum(dims, keepdim)`, `operation::reduction::sum_to_shape` and their mean counterparts on F32 and F64 values. Nonempty reductions require fewer than 2^31 elements and 32-bit extents and strides. Full sums carry at most six axes after [sorting by stride and merging](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/prepare.rs); large inputs use a second launch to fold partials. Sums with multiple outputs use a separate axes table, not the six-axis packet. Backward broadcasts the incoming gradient, dividing it by the count first for means. The reverse of a broadcast sums back to the input shape. A 32-invocation workgroup reduces each retained coordinate, including on stepped, permuted and repeated views. Rounding follows the entry's tree. Empty sums give positive zero for each output. Means divide by the count on the device; zero over zero gives NaN only where the division record [keeps NaNs](spirv.md#current-profile-and-numerical-policy). |
| Tensor extrema | `min` and `max` reduce F32 and F64 values over an axis, to a shape or to a scalar. Backward splits the gradient equally among tied winners. Async `argmin` and `argmax` take F32, F64 or BF16, keep the axis and return untracked U32 logical indices even on strided views. Strict math selects the first NaN or the first tied winner. `max_with_index` uses that strict choice and `gather`, so only the selected element receives the gradient. It refuses an empty axis; ordinary empty extrema give positive infinity for `min`, negative infinity for `max` and zero for indices. Nonempty reductions need 512 invocations per workgroup, 32-bit axis metadata and fewer than 2^31 elements. F64 requires SPIR-V; F32 and BF16 entries also have WGSL translations. The source end offset, output size and metadata size must each be below 2^31 bytes. |
| Explicit index selection | `operation::reduction::extreme_index_on_owner` accepts the same WGPU inputs as `argmin` and `argmax`. Passing `true` selects strict tie and NaN handling regardless of the build default. It never moves the reduction to the CPU. |
| Convolution | [Ordinary and transposed 1D and 2D](../tensors/convolution.md) on one owner, including groups and strided views. Vulkan SPIR-V supports [eight forward types and first-order floating input and weight gradients](../features/clumsy-tensor.md#convolution-family). |
| Pooling | Vulkan SPIR-V runs [average and max pooling](../tensors/pooling.md) on strided NCHW views with the same eight forward types as convolution. Both support F32/F64 gradients and JVPs. Max also supports F16 with F32 gradients and BF16 with F32 or BF16 gradients. |
| Columns and resize | Vulkan SPIR-V runs [fold and unfold](../tensors/image-columns.md) in 1D and 2D and [nearest, bilinear and antialiased bicubic resize](../tensors/resizing.md) on strided views. See [forward types](../features/clumsy-tensor.md#convolution-family). All support F32/F64 gradients and JVPs. U8/U32 bilinear requires Float64. |
| Scan and triangular solve | F32 `cumsum` and `operation::linalg::solve_lower_unit` pack strided inputs on the device. The [row scan](../features/clumsy-kernels.md#reduction-shader-builds) uses 512 invocations per group without a partition pass. Tracked nonempty scans require the reverse entry. The [unit-lower solve](../features/clumsy-tensor.md#matmul-routes) uses 256 invocations and 16 KiB of workgroup storage and supports both first-order gradients. Each input and output must fit the [buffer limits](#device-limits). |
| [Spectral transforms](../tensors/spectral.md) | Vulkan SPIR-V runs F32 RFFT and STFT directly on strided views. Complex magnitude and power require shader Float64. Forward only. |
| Tensor softmax | `softmax(axis)` accepts F32, F64 or BF16 with fewer than 2^31 values. Use `-1` for the last axis. Tensor moves the selected axis last, packs rows on the device within the copy limits below and restores axis order. F32 and widened BF16 rows through width 2,048 and F64 rows through 1,024 need 128 invocations per workgroup; wider rows need 1,024. Backward uses stored probabilities. For BF16 it rounds products to the seed dtype before summing in F32. Empty outputs need no softmax launch. Decimal softmax is CPU only. |
| Tensor cross-entropy | [Class-index loss](../training/normalization-and-loss.md#cross-entropy-from-logits) accepts fewer than 2^31 F32 or F64 logits. Tensor packs the class axis last and validates the labels on-device. Nonempty tracked logits require the matching backward entry. Mean uses checked `index_select` to count supervised rows and divides by that count. |
| Tensor LayerNorm | `layer_norm(input, weight, bias, eps)` normalizes the last dimension of F32, F64 or BF16 inputs with matching weight and bias vectors and fewer than 2^31 input values. Tensor packs views on-device. BF16 uses F32 working values, rounding once after the affine transform. For F32 working values with widths divisible by four and 16-byte aligned origins, a 128-invocation workgroup computes a row and its statistics together. Other rows use 512 invocations for moments and 256 for affine. Backward supports all three inputs and uses the forward mean and reciprocal standard deviation. Empty results need no normalization launch. |
| Tensor RMSNorm | `rms_norm(input, weight, eps)` accepts matching BF16, F32 or F64 values, fewer than 2^31 in all. Tensor packs views on-device. The regular entry uses 32 invocations; BF16 and F32 rows of at least 128 values can use the [256-invocation entry](spirv.md#work-items-and-workgroup-values). Empty outputs need no launch. BF16 accumulates in F32 and rounds the normalized value to BF16 **before** scaling. Input and weight gradients preserve that boundary, with F32 sums and the requested BF16 or F32 destinations. |
| Tensor unit-offset RMSNorm | `rms_norm_unit_offset` applies `weight + 1` in F32 and rounds only the product to the input dtype. Contiguous BF16 operands on one device can use one [workgroup pass](spirv.md#work-items-and-workgroup-values) for rows of at least 128 values. Shorter rows, tracked operands, capture and other layouts use the ordinary casts, scalar add and F32 `rms_norm`. |
| Tensor matmul | `matmul` and `linalg::gemm` on matching dense F32, BF16, F16, F8E4M3FN or F8E5M2 operands. The [NN shaders](../features/clumsy-kernels.md#additional-nn-matrix-shader-builds) accumulate in F32 even when TF32 is permitted. They decline F16 accumulation. The device may [round a multiply-add once or twice](spirv.md#current-profile-and-numerical-policy). An empty contraction gives zeros; an empty output launches nothing. The entries accept nonzero origins, 32-bit matrix dimensions and strides, and separate batch metadata. Pitched and transposed views that fit run directly, without expanding broadcasts. For [F32 and BF16 gradients](../features/clumsy-tensor.md#matmul-routes), budget for packing strided narrow views, casting saved operands to F32, transposed products and broadcast reductions. Encoded products are forward only; budget for the decoded weight and any casts unless a packed product qualifies. Check the [WGSL limits](spirv.md#entry-records) for each entry. |
| Tensor FP8 | [Scaled FP8 encoding, import and decode](../features/clumsy-tensor.md#quantized-storage) keep the codes on the device. Scale fitting and reconstruction use F32 even on adapters with native F16. Encoding packs non-contiguous inputs on the device and requires input and encoded sizes below 2^31 bytes. Decode accepts contiguous or inline views. Both the grid encoders and the F32 maximum reduction for `Fp8Scale::AbsMax` have WGSL translations. The latter needs 512 invocations per workgroup. |
| Tensor GGML | With the `ggml` feature and [GGML shaders](../features/clumsy-kernels.md#ggml-shader-entries), all thirteen formats support [packed SPIR-V or WGSL inference](../tensors/quantization.md#wgpu-ggml-inference) under `Fast` and decode to F32, F16 or BF16. For decoding, non-contiguous views can carry up to six axes with 32-bit dimensions and strides. Value indices must stay below 2^31. [Encode Q8_0](../features/clumsy-tensor.md#quantized-storage) from any of those three types with `data` also loaded. Non-contiguous inputs pack on the device. Input and encoded sizes must stay below 2^31 bytes. |
| Tensor fill and copy | `TensorMut::full` and `fill`, and copies (`TensorMut::copy`, `set`, `set_region`, `set_rows`, row gathers and concatenation), for dense scalars of 8, 16, 24, 32 and 64 bits. Rebuild the `data` family for full-width 64-bit fill values. A strided copy carries up to four axes inline, then uses a read-only table of dimensions and strides. Both must fit 32 bits in storage words. U24 adds an inner byte axis and counts strides in bytes. Each launch declares exactly the bytes it writes. |
| Tensor random numbers | [Uniform and normal fills, dropout and mask replay](../features/clumsy-tensor.md#random-numbers) use the data family on the selected device. First-order dropout gradients replay in F32 or F64. F64 needs an optional shader record. |
| AdamW | [Dense F32 and BNB8](#first-order-training) update the parameter and moments in place on one owner. BNB8 requires Vulkan SPIR-V and nine storage bindings. |
| Tensor sorting | [Row sorting](../tensors/sorting.md) on U8, U16, U32, I64, F16 and BF16. BF16 backward scatters through the saved permutation with F32 or BF16 cotangents. |
| Tensor indexing | [Selection, gather and updates](../features/clumsy-tensor.md#sorting-indexing-and-loss), including dense `clumsy-nn` embedding lookup and weight gradients with its `wgpu` feature. Use same-owner inputs with fewer than 2^31 logical elements per tensor and per axis. Bounds checking reads back one U64 status per 1,024 IDs, not the table or the IDs. Updates preserve source order. Tracked calls check the required [value gradient](../tensors/indexing.md#value-gradients) shaders before dispatch. |
| Rotary and attention | The cached [`rotary_split_half`](../features/clumsy-tensor.md#split-half-rotary) kernel supports BF16 forward and F32 input gradients with frozen factors. [Dense and paged attention](../features/clumsy-tensor.md#paged-attention) support grouped heads and first-order BF16 attention gradients on Vulkan SPIR-V. F32 paged attention runs QK, softmax and AV forward only. KV append accepts independent K/V strides. With `ggml`, SPIR-V and WGSL support Q8_0 KV append and streaming inference from BF16 projections. |
| Kernel entries | An embedded family entry with a shader form and an `admit` predicate, through `Operation::Kernel`, with the packet Tensor's `Kernel` binding callback builds. Tensor refuses an entry without them before binding its packet. Each device extracts the module's archive once and compiles only the entries it uses. Later launches reuse the pipelines. |
| Prepared kernel work | Retained typed pipeline, bindings and resources; replay enqueues without provider, module or resource rediscovery. |
| Unsupported operations | Capability errors for semantic operations, of which the provider implements none, a binary operation without a published entry for its dtypes, a selection, FMA or cast without a published entry for its dtypes, a dequantize of another format or reconstruction than the listed ones or of a view past six axes, 32-bit extents and strides or a value index of 2^31 or more in its storage, a unary operation without a published entry, fills and copies without a matching data entry, packing or copying outside shader addressing limits, a sum outside the index limits above, decimal softmax, softmax or normalization of 2^31 or more values, a matrix product outside the [matmul routes](../features/clumsy-tensor.md#matmul-routes) and packet limits above, and attention outside the [supported projection and gradient types](../features/clumsy-tensor.md#paged-attention). A declined operation without a tracked input is the CPU's to compute when [implicit transfers are permitted](../runtime/transfers.md#automatic-input-transfers), which lists the operations that take that last resort and those that keep the refusal. An F64 sum requires a compatible Float64 record; decimal sums are not supported. Other reduction shaders may be published without a corresponding Tensor route. The provider answers a kernel launch from its module's embedded entry table, without loading or compiling the module, so Tensor refuses an entry the module does not publish where it [asks the provider](dynamic.md#semantic-operations-and-kernel-entries). Ordinary launches report incompatible entries at preparation. Tracked matmul checks the required backward entries against device limits before recording, including the 512-invocation workgroup required for a full sum. |

Check each [shader record](spirv.md#entry-records) against the device's
capabilities. For example, in a build with `--int64 native` the strided unary entries can use 64-bit
[index division](spirv.md#multiply-high-and-number-extrema) while storing F32
values in U32 words. Float64 is a separate capability: an entry that
computes in F64 loads only where the device grants it. The selected
[row entries](../features/clumsy-kernels.md#reduction-shader-builds) and any
casts, copies, pointwise operations and reductions used by backward must fit
the device. First-order BF16 row gradients accept BF16 or F32 seeds. A
requested F32 gradient selects an F32 seed even when another leaf asks for BF16.

The reduce family's sums, softmax and RMSNorm use
[logical subgroups](spirv.md#logical-and-hardware-subgroups). A record can
use hardware shuffles or exchange values through
[workgroup memory](spirv.md#workgroup-memory-and-barriers). For full sums
and RMSNorm the provider [selected](#shader-ownership-and-extension) the
first record on both adapters above, after its subgroup order check, and
the last record on the same adapters opened without optional features.

For wide RMSNorm the device's summation order, contraction and reciprocal
root can move the scale by a few F32 values. On the adapters above in both
records, tested scales were at most two F32 values from the CPU's and the
results at most four. Rows with identical scales gave the CPU's bits. A
BF16 rounding before scaling can move the product by two BF16 values;
the largest tested case differed in at most 42 of 8,960,000 values.
These are Vulkan SPIR-V results. See the separate
[Metal results](../features/clumsy-tensor.md#native-metal-operation-coverage) for WGSL.

The nn family's matrix product uses [work-items](spirv.md#work-items-and-workgroup-values)
without requiring subgroups.

Byte transfer of a physical format does not establish arithmetic or decoding
support for that format.
Native shader math is retained; the provider does not add a numerical policy.
On Metal, WGPU compiles shaders with Metal's default fast-math setting, and
MoltenVK by default does the same to a module that restricts no float
behavior, which every portable record is. The first record of a float entry
restricts it and has not run on a Mac. The
[Metal special-value checks](../features/clumsy-tensor.md#native-metal-operation-coverage)
do not establish the behavior of other operations or of MoltenVK.

### Check Metal operation coverage

Build the shaders and the Tensor test on Linux with the
[shader tools](spirv.md#prerequisites) and [macOS cross toolchain](../getting-started/cross-compiling.md#macos).
Use the same store for both steps. Building whole families here includes
the copies, casts and gradient entries that a filtered forward-only bundle
can miss. For example, tracking the input of BF16 `conv1d` with F32 gradients
also requires `clumsy_conv_input_backward_bf16_f32`.

```sh
export CLUMSY_KERNEL_BUNDLE="$PWD/target/metal-shaders"
cargo xtask spirv --locked --verify --family unary,binary,ternary,data,reduce,nn,conv \
  --store "$CLUMSY_KERNEL_BUNDLE"
cargo xtask cross macos -- -p clumsy-tensor --no-default-features --features wgpu \
  --test wgpu_backend --message-format=json-render-diagnostics |
  jq -r 'select(.reason == "compiler-artifact" and .target.name == "wgpu_backend" and .executable) | .executable'
```

Copy the printed executable to the Mac as `wgpu_backend`. The Apple defaults
embed both archives; the Mac needs neither the store nor LLVM. Run without
[MoltenVK](#apple-platforms) on the loader path:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_AUTO_TRANSFER=0 \
  RUST_MIN_STACK=16777216 ./wgpu_backend --ignored --test-threads=1 --nocapture \
  unary::float unary::narrow pointwise::boundaries registered_wgpu_add_ \
  wgpu_published_ wgpu_selection_ wgpu_fused_multiply_add_ wgpu_casts_ \
  wgpu_cached_rotary_ wgpu_strided_unary_ wgpu_fill_and_copy_ wgpu_random_constructors_ \
  wgpu_wide_pointwise_ wgpu_byte_kernels_ wgpu_narrow_float_ wgpu_fp8_ \
  wgpu_grouped_causal_conv1d_ wgpu_unit_lower_solve_ wgpu_extrema_ \
  wgpu_axis_reductions_ wgpu_sums_ wgpu_softmax_ wgpu_layer_norm_ wgpu_rms_norm_ \
  wgpu_f32_products_preserve_ wgpu_f32_matmul_backward_ wgpu_narrow_matmul_ wgpu_bf16_products_run_
```

Expect 37 passing tests and `WGPU_TENSOR_ADAPTER` lines with `backend: Metal`
and no `PASSTHROUGH_SHADERS`. The printed archive hashes identify embedded
bytes, not which shader form ran. The filtered archives used on the M4
contained 1,071 WGSL translations across seven families. The tests cover
the [operations exercised](../features/clumsy-tensor.md#native-metal-operation-coverage),
not every entry.

Across those translations the largest requirements were a 1,024 × 1 × 1
workgroup, 16 KiB of workgroup storage and seven storage bindings including
the packet. These are shader requirements, not [device limits](#device-limits).
A separate `clumsy-bench` probe on the M4 reported grants of 1,024 invocations
per workgroup and 2 GiB per storage binding. Nine translations exceeded the
[guaranteed space for WGSL function variables](spirv.md#entry-records).
Other implementations can refuse them even when the workgroup fits.

The
[FP8 conversion unit test](../getting-started/cross-compiling.md#tensor-unit-tests-on-macos)
is separate. On an RTX 4080 (NVIDIA 620.85.02), both unary groups and that
unit test also passed with Vulkan SPIR-V passthrough, not WGSL.

### Check SPIR-V operation coverage

Build the full catalogue without entry filters. The inventory tests need no
adapter. They compare each family's generated inventory under `target/kernels/spirv`
with its receipt, embedded SPIR-V archive and operation cases. A new family or
unclassified entry fails the check. Alternatives, blocked signatures, exclusions
and unavailable packets are reported separately from exercised operations.
For `nn`, use [SPIR-V Tools with BF16 support](spirv.md#prerequisites)
for both `SPIRV_OPT` and `SPIRV_VAL`, even if you only run F32 cases.

```sh
cargo xtask spirv --locked --verify --store "$CLUMSY_KERNEL_BUNDLE"
cargo test --locked -p clumsy-tensor --no-default-features --features wgpu,ggml \
  --test wgpu_backend -- --include-ignored inventory --test-threads=1 --nocapture
```

Compare public operations and first-order gradients with the CPU on Vulkan:

```sh
CLUMSY_AUTO_TRANSFER=0 CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' \
  cargo test --locked -p clumsy-tensor --no-default-features --features wgpu,ggml \
  --test wgpu_backend --test rng --test indexing --test adamw --test spectral \
  --test portable_backward_matrix_triangular --lib -- --ignored unary:: pointwise:: reduce:: data:: \
  indexing:: wgpu_indexing conv:: wgpu_grouped_causal_conv1d optim:: wgpu_adamw_updates_offset_gradients_and_moments \
  nn:: wgpu_spectral_contract wgpu_triangular_adjoint wgpu_unit_lower_solve wgpu_cached_rotary \
  wgpu_dense_attention wgpu_paged_attention ggml::q8_0_encode wgpu_dequantize_decodes_ggml \
  wgpu_ggml_reconstruction wgpu_bf16_products_decode_ggml \
  wgpu_fill_ wgpu_copy_ wgpu_random_constructors wgpu_all_six_fills wgpu_fp8_ wgpu_e5_to_e4 \
  --skip inventory --skip filtered_ --skip no_float64 --test-threads=1 --nocapture
CLUMSY_AUTO_TRANSFER=0 CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' \
  cargo test --locked -p clumsy-tensor --no-default-features --features wgpu,ggml \
  --test q8_paged -- --exact q8_pages_match_codec_and_decoded_attention
CLUMSY_AUTO_TRANSFER=0 CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' \
  cargo test --locked -p clumsy-nn --no-default-features --features wgpu \
  --test layers --test bnb8 -- --ignored --exact wgpu_embedding_uses_the_selected_owner wgpu_bnb8
```

For packed GGML, set `CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast` when
building the shaders and Tensor. Run the `wgpu_backend` tests matching
`ggml::packed_` with `--ignored`. On a device that fits all stages,
`ggml::packed_products` compares all thirteen formats to the matching CPU
recipes. `ggml::packed_and_decoded_views` checks the granted storage for the
Q8_0 tile and exercises BF16 fallback if that tile does not fit or the bundle
omits `clumsy_ggml_mmvq_q8_0_2x2`.

Run `optim::filtered_bnb8` separately with `data` and a diagnostic `optim`
archive built with `--entry clumsy_adamw_f32`. Both nonempty BNB8 updates
must fail preflight, while empty updates need no optimizer entry.

For `nn::filtered_adjoint` use the supporting families above and build `nn`
with only `--entry clumsy_solve_lower_unit_f32 --entry clumsy_rotary64_head256_bf16`.
The RHS gradient still works, the matrix gradient is refused before the solve,
and tracked rotary must use its ordinary operations.

`pointwise::matrix` needs ordered Full division. `unary::double`, the pointwise
matrix and the F64 arithmetic in reduction, data, indexing and convolution cases require native Float64 and its
float controls. `unary::mixed_precision_affine` and `data::mixed_precision_cast`
also need independent 16- and 64-bit denormal modes. The RTX 4080 supports
both tests; the RX 9070 XT on RADV ties these modes. A refusal is not numerical
coverage. Run `reduce::no_float64`, `indexing::no_float64`, `conv::no_float64`,
`conv::spatial_no_float64`, `nn::no_float64` and `wgpu_random_constructors_and_dropout_share_full_width_streams`
separately with `CLUMSY_DEVICE='wgpu(adapter=0,features=none)'` to test refusal.

`pointwise::filtered_binary` instead requires a diagnostic binary bundle with
only the contiguous and `inline_grid_stride1` F32 Mul and Div entries, and the
contiguous and `inline_strided` BF16/F32/F64 `add_assign` entries, alongside
`data`. With no ordinary Add, accumulation must use the direct writers. With
no direct Mul or Div backward entry, those gradients must use the composed
operations. An execution failure is not permission to retry.

For `reduce::filtered_scan_and_mask`, add a `reduce` bundle containing only
`clumsy_cumsum_rows_f32`, `clumsy_extreme_max_v1_f32`, `clumsy_extreme_mask_rows_f32`
and `clumsy_sum_to_f32` to that diagnostic store. A nonempty `cumsum` can
then run untracked but must refuse tracked inputs. Without `Equal`, the
maximum gradient must use the row mask kernel to share gradients across ties.

For `reduce::filtered_loss`, use a separate `reduce` bundle with only
`clumsy_class_validate_u8` and `clumsy_cross_entropy_u8_f32`. Untracked loss
must run, but tracking logits must fail without `clumsy_cross_entropy_backward_u8_f32`.

For `data::filtered_backward`, publish just `clumsy_dropout_bf16` and
`clumsy_cast_f32_bf16` in a separate `data` bundle. Both run untracked, but
tracking needs F32 dropout replay and a BF16 to F32 cast, respectively.

For `indexing::filtered_backward`, use a separate store with `clumsy_cast_bf16_f32`
as its only `data` entry and the `indexing` entries below. This omits the U32
adjoint, the U16 validator and the F32 to BF16 cast for a
mixed-precision additive base. Untracked reads and base-only addition still work.

```text
clumsy_validate_indices_u32   clumsy_index_select_u32_f32
clumsy_index_add_u32_f32      clumsy_scatter_u32_f32
clumsy_index_select_u16_f32   clumsy_index_backward_u16_f32
clumsy_validate_indices_u8    clumsy_index_add_u8_bf16
clumsy_index_backward_u8_f32
```

For `conv::filtered_backward`, use a separate store with `data`, `binary` and
only these four `conv` entries. This permits an input-only F32 gradient and
a weight-only F32 gradient for BF16 values. Requesting the missing adjoint
must fail at the tracked forward, even if its result would be empty.

```text
clumsy_conv1d_f32            clumsy_conv_input_backward_f32
clumsy_conv_transpose2d_bf16 clumsy_conv_weight_backward_bf16_f32
```

For `conv::filtered_pooling`, keep `data` and `binary` and use only these five
`conv` entries. The saved F32 adjoint also works with BF16 values. Tracked
averages, replayed maxima and BF16 gradient destinations must be refused.

```text
clumsy_avg_pool2d_f32              clumsy_max_pool2d_f32
clumsy_max_pool2d_with_winners_f32 clumsy_max_pool2d_with_winners_bf16
clumsy_max_pool2d_saved_backward_f32
```

For `conv::filtered_spatial`, keep `data` and `binary` and use these four
`conv` entries on an adapter with Float64. Each works without tracking but
lacks its matching adjoint. Bicubic must refuse even its first axis.

```text
clumsy_im2col_f32              clumsy_col2im_f64
clumsy_upsample_nearest2d_f32  clumsy_upsample_bilinear2d_f32
```

## First-order training

Train a two-layer F32 classifier for one step on Vulkan SPIR-V. Build the
[shader store](#enable-and-select) first, then disable automatic transfers:

```sh
CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_AUTO_TRANSFER=0 \
  cargo test --locked -p clumsy-nn --no-default-features --features wgpu \
  --test adamw_training -- --ignored --exact wgpu_accumulated_classifier_adamw --nocapture
```

The classifier projects two inputs to four hidden units, applies SiLU and
produces three logits. Two microbatches of three rows accumulate summed
cross-entropy gradients into one `GradStore`. One label is ignored. The test
checks the loss, all four parameter gradients, updated weights and biases,
and both dense AdamW moments against a single six-row CPU batch. It prints
the loss, device memory domain and embedded shader digests.

For an analytical check, substitute `wgpu_accumulated_linear_adamw` to run
linear regression with squared error. Both tests use `MomentPolicy::Dense`
and read back results explicitly. Neither qualifies higher-order derivatives
or transformer training.

The [automatic policy](../training/optimizers.md#bnb8-moments-and-master-weights)
can select BNB8 for F32 and BF16 parameters. Use `optim` and `data` on a Vulkan
adapter that supports [the launch and binding limits](../features/clumsy-kernels.md#optimizer-shader-builds).
The step keeps both moments encoded on the device, optionally updates an F32
master and reads back one status byte per block. A numerical error can follow
partial writes: restore the complete checkpoint before continuing.

### One BF16 SmolLM3 step

Run a single supervised fine-tuning step on Vulkan SPIR-V. Prepare the
[generated fixtures](../development/testing.md#generated-binary-fixtures) with
`cargo xtask fixture` on a CUDA machine with BF16 FlashAttention. The test uses
those saved answers, not a live CUDA device. Build the [shader store](#enable-and-select)
with the [BF16 paged attention entries](../features/clumsy-tensor.md#paged-attention).

```sh
CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_AUTO_TRANSFER=0 \
  cargo test --locked -p clumsy-transformer --no-default-features --features clumsy-nn/wgpu \
  --test smollm3_training -- --ignored --exact bf16_sft_matches_hf_cuda_loss_gradients_and_adamw_step --nocapture
```

The tiny four-layer model uses BF16 RMSNorm and paged attention with four query
heads and two KV heads. It sees all six tokens; the first three labels are
masked. The test compares logits, F32 loss and all 38 BF16 parameter gradients
with Hugging Face on CUDA at `3e-5 + 3e-5 * abs(expected)`.

AdamW uses `MomentPolicy::Dense` and `MasterWeights::Working`. One step updates
F32 masters and both moments on the same device and publishes BF16 weights.
The test reads back all four tensors per parameter and compares them with
PyTorch CUDA at `1e-6 + 1e-6 * abs(expected)`. It prints the device, loss and
embedded SPIR-V archive digests. This is a first-order check on a seeded model,
not a training run on SmolLM3-3B or a check of compressed optimizer state.

## Qwen3.5 text inference

Run the local Hugging Face **Qwen3.5-0.8B** BF16 safetensors checkpoint on a
Vulkan adapter with SPIR-V passthrough. Use the [shader store](#enable-and-select)
at build time. The tied embedding alone needs a 485 MiB storage binding. Keep
the weights resident in individual typed buffers: the default packed byte
blocks cannot expose BF16 regions on this provider. `auto_decode` selects BF16 KV.

For [Q8_0 KV](../tensors/turboquant.md) in a text inference application, enable
`ggml` and set `ModelLoadOptions::kv_format` to `Some(KvFormat::Q8_0)`.
Include the `data` and [NN shaders](../features/clumsy-kernels.md#attention-and-recurrent-shader-builds).
This compresses the attention history, not DeltaNet state or temporary matrices
from [weight decoding](../tensors/quantization.md#wgpu-ggml-inference).

```sh
export CLUMSY_DEVICE='wgpu(adapter=0)' CLUMSY_AUTO_TRANSFER=0
export CLUMSY_QWEN_MODEL=/path/to/Qwen3.5-0.8B
cargo run --locked -p clumsy-transformer --no-default-features \
  --features clumsy-nn/wgpu,unpacked-weights --example auto_decode -- \
  "$CLUMSY_QWEN_MODEL" 'What is the capital of France?' '19 December 2026' 12
```

The example prints a reply and the finish reason. On both an RTX 4080 and an
Apple M4 with [MoltenVK](#apple-platforms) 1.4.2, the reply began “The capital
of France is **Paris**.” Greedy selection uses strict
on-device indices, including for the checkpoint's multi-token prediction head.
Tokenization and reading back the chosen IDs are host work.

With `clumsy.numerical.policy=Fast`, the `transformer` shaders can fuse
DeltaNet four-tap convolution with history update, SiLU with Q/K/V splitting,
and decay with update gate preparation. The [128-wide stages](../features/clumsy-kernels.md#attention-and-recurrent-shader-builds)
also cover query/key normalization, a single-token state update and gated output
normalization. All six require contiguous, untracked operands outside capture.
If the device declines a particular entry, that stage uses ordinary operations.
Eight storage bindings suffice for the norms but not the state update. The
fused reductions can round differently from separate operations.

To check these stages without a checkpoint, build **both** shaders and host
with `CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast`. Use only `transformer`
and `data` in the store to rule out a pass through ordinary arithmetic:

```sh
CLUMSY_CONFIG_SET=clumsy.numerical.policy=Fast CLUMSY_AUTO_TRANSFER=0 \
  CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='wgpu(adapter=0)' \
  cargo test --locked -p clumsy-transformer --no-default-features --features clumsy-nn/wgpu \
  --lib -- --ignored --exact gated_delta::tests::shader_delta_projections \
  gated_delta::tests::shader_delta_inference --test-threads=1 --nocapture
```

With `unary`, `binary`, `ternary` and `reduce` also present, run
`gated_delta::tests::shader_delta_eager` to check first-order gradients through
ordinary SiLU/QKV splitting and query/key normalization, and compare gated
output normalization with ordinary operations on the same device.

To check a five-token prefill and three cached steps, run:

```sh
cargo test --locked -p clumsy-transformer --no-default-features \
  --features clumsy-nn/wgpu,unpacked-weights --test qwen3_5 -- \
  --ignored --exact external_qwen35_resident_cached_decode --nocapture
```

This checks logits, KV prefixes, convolution and recurrent state, strict token
selection and exact replay after reset. It explicitly reads back values for
comparison. It does not test the direct Metal backend, training or inference-server
residency switching.

For the separate [Hugging Face numerical comparison](../development/testing.md#text-model-reference-gates),
prepare the [trained CUDA fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#optional-full-checkpoints)
from the same checkpoint, then replace `external_qwen35_resident_cached_decode`
above with `external_full_qwen35_checkpoint`. On WGPU this uses resident weights
and compares with stock HF CUDA. **Strict parity fails on both tested GPUs**:
the top tokens agreed for fresh, cached and single-token inputs, but logits
and layer states differed beyond `atol=rtol=3e-5`.

## Addressing, access and completion

The provider binds the complete root allocation and writes each checked view's
physical byte origin into the kernel's packet. A byte region therefore does not
need to satisfy WGPU's storage-binding offset alignment by itself. The visible
buffer extent stays exact while the provider pads its physical allocation to
word boundaries. Unaligned writes use the provider's built-in byte copy, which
needs no store, so neighboring bytes remain intact and writes stay queue-ordered.

Compute's `buffer` and `buffer_mut` roots lower to distinct LLVM storage access
types. Read-only packed loads use ordinary word loads; writable partial stores
use masked atomics. The artifact receipt records each binding's final access,
and the provider builds its bind group layout from that record: passthrough
SPIR-V reaches the driver unvalidated, so nothing is reflected at run time. It allows
read-only aliases and rejects a writable view that shares a root with another
view. Before submission it checks access grants and view origins, that each
resource of a kernel launch ends below 2^31 bytes of its root buffer, and that
the entry can rebuild the packet. A kernel's accesses inside its resources are
the caller's contract.

Native device opening remains synchronous. Allocation, loading and preparation are
awaited through the SDK; prepared replay enqueues synchronously.
Native opening uses `clumsy_runtime::block_on_bare`, which preserves enclosing runtime
context without setting up another scheduler or I/O driver.
Native adapter creation and pipeline compilation remain synchronous WGPU calls
on the execution thread, and shared GPU
admission in `wait` mode uses a blocking file lock. An async signature does not
preempt these cold operations.

Native devices preserve order across prepared dispatches. By default they
batch up to four ordinary `run()` dispatches, or up to 32 on Vulkan 1.2+ with
NVIDIA's proprietary driver or RADV. You can [set the Vulkan limit at build
time](../kernels/build-configuration.md#vulkan-submission-batches).
On SPIR-V devices, ordinary dispatches in a batch share a compute pass.
Each dispatch sampled by the tracer gets its own pass so its timestamps
measure only that kernel. A readback, overwrite, explicit timing, synchronization
or teardown submits earlier work first. Use
`device.synchronize().await` to finish an otherwise short chain; `run()` alone
does not imply that the GPU has started. Submission errors can surface at that
later boundary. If teardown first reports the error, normal Clumsy runtime
exit panics rather than returning a successful result. Cancellation and
final release outside the runtime log an unreported failure instead.

On SPIR-V devices, small word-aligned uploads to fresh buffers can share the
next submission. The queue copies the bytes before its encoded commands; none
of the earlier commands can reference a new buffer. This avoids waiting for
unrelated work when supplying shape and stride tables. A batch stages at most
4 KiB of fresh uploads in total. Other uploads still submit and wait.

On Vulkan devices with SPIR-V passthrough, each queue can keep up to 32 MiB
of idle storage for reuse by same-size allocations across submission batches.
Synchronizing the device releases these idle buffers. The device also keeps up
to 256 read-only argument buffers across synchronizations, matching the exact
packet bytes after applying view offsets. Budget up to 1 MiB each for these
buffer contents and their host keys, separately from live tensors, work in
flight and memory reserved by the allocator.

Readback and synchronization return owned local futures. Native futures poll WGPU without
blocking on the execution thread and cooperatively reschedule while pending. Tensor
continues to hold its normal Storage guards while awaiting transfers; prepared
kernel work retains input read and output write guards until dropped. Encoded
work retains its device resources through queue completion.

The browser submits each pass immediately. Queue completion and staging maps
wake the worker through WebGPU callbacks. Use `clumsy_runtime::nested(...).await`
to let the event loop drive both the work and the final drain. Cancellation
cannot wait synchronously: WebGPU keeps submitted resources alive without
borrowing WASM memory. Synchronous pass timing is native-only.

On native hosts the runtime [teardown registry](../runtime/resources.md#runtime-owned-teardown)
retains native completion ownership independently of cancelled futures. Normal
nested exit drains cooperatively; synchronous runtime exit or cancellation uses
a blocking safety drain. A returned live device remains usable. Without a Clumsy
runtime, final-owner Drop supplies the drain. Native destruction stays on the
execution thread and releases admission last; completed cleanup skips a repeated
wait. The backend has no private completion thread. Active polling can consume a
CPU core, while still giving other runnable tasks a turn.

### Prepared kernel timing

Warm up a prepared kernel with `run()` before calling `time(n)`. This synchronous
call returns a `DeviceTiming` for `n` dispatches in **one compute pass**;
`mean_us()` divides that interval by `n`. The GPU timestamps include pass
overhead and ordering between dispatches, not host submission, query resolution
or readback. Ordinary `run()` needs no timestamp queries unless sampled by
[`fastrace`](../development/profiling.md#wgpu-passes), which defers collection
until a queue completion boundary instead of waiting after every pass.

With the default `features=all`, the provider requests `TIMESTAMP_QUERY` if
offered, independently of shader support. Without it, including `features=none`,
timing reports unsupported without dispatching. Empty batches and invalid or
unresolved intervals are errors, not host-clock estimates. If the timestamps
are equal, try a larger batch.

To measure BF16 matmul, RMSNorm and causal attention, select the Vulkan adapter
with `CLUMSY_DEVICE` and keep the [shared card's lock settings](../getting-started/environment.md#share-a-vulkan-card-with-cuda-or-hip-tests)
in the test shell. Point `CLUMSY_KERNEL_BUNDLE` at a [SPIR-V store](spirv.md)
with the `nn` and `reduce` families and run:

```sh
CLUMSY_DEVICE_LOCK=wait CLUMSY_AUTO_TRANSFER=0 \
  cargo test --locked --no-default-features -p clumsy-tensor --features wgpu \
  --test wgpu_backend -- --ignored --exact timing::prepared_bf16_device_timing --nocapture
```

The test reports first and cached module loads, then first and cached
preparation (pipeline plus bindings). Cold means first use on this owner,
not a cleared driver cache. Warm samples report the GPU mean separately from
wall time for a batch of ordinary `run()` calls and the subsequent drain.
The drain includes outstanding GPU work; don't add it to the GPU mean.

### BF16 RMSNorm tuning

Use [`do_tuning(TuningLevel::Plans, …)`](../kernels/autotune.md) around the
first forward pass to compare two grids for multirow BF16 RMSNorm on SPIR-V.
Both run the same admitted `reduce` shader. The ordinary grid launches one
workgroup per row up to the device cap; the second uses half as many groups,
rounded up, and strides over the rows. Neither changes the reduction within a
row. Higher efforts have the same two choices.

Search uses pass timestamps during preparation, not replay. Without timestamps
or at the default `Heuristic` effort, preparation reuses a compatible winner or
keeps the ordinary grid without measuring. `without_tuning` skips the cache
and always keeps the ordinary grid. Single-workgroup launches, WGSL and other
operations keep their ordinary dispatch.

## Shader ownership and extension

The packaged shaders are generated from the existing Rust kernel families using the
[linked LLVM artifact path](spirv.md). The small shader entries reconstruct the
existing Args/Global values from resource roots and the explicit scalar packet.
They preserve byte-addressed views and reuse the existing algorithms.

`cargo xtask spirv` builds each family's entries in parallel and publishes
separate SPIR-V and WGSL archives per module with a shared receipt to the
image store. `clumsy-kernels` embeds the [selected archives](../kernels/build-configuration.md)
as the module's WGPU variant, in the same catalogue
registration that carries its CUDA and HIP images; the provider registers no
module itself and extracts an archive when its module loads. Consumers never
run LLVM. A WGSL-only bundle needs just the receipt and the `.wgsl.tar.zst`
per published module. It retains the translated entries' bindings, workgroup
widths and storage sizes, not the SPIR-V capability tables.
The
[provider README](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-wgpu-backend)
records the commands and the archive layout. An external module packages its
archives with `ModuleBuilder::shaders` and `ShaderFormats::{Spirv, Wgsl, Both}`. Attaching shaders to a variant is
unsafe: the driver receives the SPIR-V unvalidated. The provider trusts each
record's version, capabilities, extensions, execution modes, matrix shape and
[workgroup storage requirement](spirv.md#workgroup-memory-and-barriers).
The author must keep these accurate and uphold the module's validity, declared
bindings, algorithm, byte bounds and initialization contract.

Adding another operation starts with a `#[kernel]` export whose packet has a
`ShaderArg` form: `cargo xtask spirv` discovers it from source, and
`shader_exclude = "reason"` keeps an export out of the shader profile. An
entry that declares an `admit` predicate launches through Tensor's binding
callback, so the provider builds no packet of its own.
A record that declares an optional capability loads only on a device that
grants the matching feature, and one that declares a float-controls execution
mode only where the Vulkan driver reports that it honors the mode for that
float width; the provider reads those properties from Vulkan, since WGPU keeps
none.

Packed signed dot products (`SPV_KHR_integer_dot_product`) require
`shaderIntegerDotProduct` and, before Vulkan 1.3, the enabled device extension
`VK_KHR_shader_integer_dot_product`. The operands are packed words, so no
`shaderInt8` feature is needed. With `features=none` or without this grant,
[GGML MMQ](../features/clumsy-kernels.md#ggml-shader-entries) uses its portable record.

A [BF16 cooperative matrix](spirv.md#bf16-cooperative-matrices) needs
WGPU's experimental cooperative matrix feature, `VK_KHR_cooperative_matrix`,
the Vulkan memory model and `VK_KHR_shader_bfloat16` enabled on the same
logical device. The provider checks the exact compute-stage subgroup tile,
operand and result types, non-saturating accumulation and all other declared
capabilities. Only such records may declare the corresponding three SPIR-V
extensions. They use whole hardware subgroups and need no lane-order probe.

A record using logical subgroup operations computes in
[32-lane logical subgroups](spirv.md#logical-and-hardware-subgroups). The driver
must report each declared operation for compute shaders and a minimum hardware
subgroup size that is a positive multiple of 32. The provider checks subgroup
order once per device and workgroup size. In two workgroups of a built-in
SPIR-V module, every invocation checks that its hardware lane and workgroup
index agree modulo 32, that all 32 lanes of its logical subgroup are present
and that the first lane has the invocation's workgroup index rounded down to
a multiple of 32. The check is a probe:
its one pipeline stands for the records of that workgroup size, which Vulkan
does not promise to lay out alike. It uses the ballot and shuffle operations
itself, so a device without them runs no such record, and `features=none`
declines these records with the other optional ones.
A device that refuses a record takes the entry's next one, and an entry
none of whose records it grants is refused with each reason. The
[provider README](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-wgpu-backend)
lists the features it requests. Such a record still needs native qualification.
