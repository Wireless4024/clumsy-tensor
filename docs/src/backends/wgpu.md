# WGPU provider

`clumsy-wgpu-backend` is a separate registered execution provider for native
Vulkan and, on Apple platforms, Metal. It implements the public
[backend SDK](dynamic.md), keeps its concrete
device/buffer/module/dispatch types inside the provider, and launches the
embedded shader entries of the built-in kernel families. It registers no
module of its own.

Tensor reaches it through `Device::Dynamic`, ordinary dynamic storage and the
ordinary kernel interface. Linking the provider does not change
CPU/CUDA/HIP device selection or their concrete dispatch paths.

## Enable and select

Tensor's `wgpu` feature includes `dynamic` and anchors the provider registration.
The provider embeds the shader entries that `cargo xtask spirv` builds into the
image store, so build them once first; without them the build still succeeds
and the first shader operation fails naming that command. This applies to every
consumer below. The existing small device example uses ordinary Tensor Add:

```sh
cargo xtask spirv --locked
CLUMSY_DEVICE='wgpu(adapter=0)' cargo run --release --locked \
  -p clumsy-tensor --no-default-features --features wgpu --example device
```

An application can instead enable only Tensor's `dynamic` feature, add
`clumsy-wgpu-backend` separately and retain it with:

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

WGPU adapter indices need not match CUDA/HIP ordinals. Development jobs sharing
a machine can use the optional [device lock](../getting-started/environment.md#queue-gpu-jobs-across-checkouts),
with an agreed file for the physical card. Normal workloads leave it off.

### Device limits

Initialization requests the largest one-dimensional workgroup within both the
adapter's X and total-invocation limits and the shader build profile, up to 1024
invocations. It requests the adapter's full workgroup storage limit.
Other limits retain their portable defaults. This policy also
applies with `features=none`; optional arithmetic features are a separate choice.
Each record must fit the opened device's grant. A 16 KiB device can still run
smaller records. Larger ones are skipped during selection, not submitted to the
driver. WGSL uses the storage requirement of the record it translates.

### Apple platforms

On a Mac the provider opens Vulkan and Metal, with the same selector, and
takes whichever the machine offers:

- **With [MoltenVK](https://github.com/KhronosGroup/MoltenVK):** the GPU's
  Vulkan adapter, when it reports Vulkan 1.2 or newer, replaces its Metal one
  and receives each entry's SPIR-V as built. MoltenVK then translates it for
  Metal.
- **Without it:** no Vulkan adapter exists, so the provider opens Metal. Metal
  takes no SPIR-V; an Apple build always embeds the WGSL translations and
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

## Supported execution

| Surface | Current contract |
| --- | --- |
| Device | Native Vulkan hardware adapter. On [Apple platforms](#apple-platforms), MoltenVK's Vulkan adapter when it reports Vulkan 1.2 or newer, otherwise the Metal one. Software adapters are rejected. |
| Arithmetic baseline | U32/F32 arithmetic in the portable record, the last one of each embedded entry that [has it](spirv.md#entry-records), over U32/F32 storage and, for the binary family's F16 and BF16 Add, Sub and Mul, the unary family's BF16 entries, the reduce family's BF16 RMSNorm and the nn family's BF16 matrix product, packed values [converted in software](spirv.md#current-profile-and-numerical-policy). The first record of those F16 entries, and of the data family's casts to or from F16, computes in 16-bit floats, where the device grants them and the float controls that define them. A build under the default [`--int64 software`](spirv.md#entry-records) policy computes 64-bit integers, index products included, as pairs of U32 words in every record. Under `--int64 native`, the first record of a strided unary entry, and of an `_inline_grid_stride1` entry of the binary and ternary families, divides its element indices through a 64-bit product, and may test its packet's axes tag as one 64-bit value, where the device grants 64-bit integers. The first record of the reduce family's full sum, and of its RMSNorm, uses hardware shuffles within [logical subgroups](spirv.md#logical-and-hardware-subgroups) where each group of 32 consecutive invocations occupies 32 aligned hardware lanes in order. The first record of an entry that computes in 32-bit floats declares that they keep the sign of zero, NaNs and infinities, and runs where the driver honors that; a first record asks for all that applies to it at once. A Vulkan 1.2 or newer adapter is opened with shader passthrough and the optional shader features it offers (16 and 64-bit integers, 16 and 64-bit floats); no other optional device feature is requested. The `features=none` device argument declines them. |
| Shader form | SPIR-V handed to a Vulkan 1.2 or newer driver as built: of each entry, the first [record](spirv.md#entry-records) whose declared requirements the device grants. Other adapters load the WGSL translation of each entry that has one; Apple targets always embed the translations and the `spirv-wgsl` feature adds them elsewhere. An entry the device's form cannot run is refused with the reason, with no fallback to the other form. |
| Transfers | Owned exact-byte upload, write and readback, including odd physical extents and byte regions. |
| Tensor binary | Every operation and dtype the binary family exports: `add`, `sub`, `mul` and `div` of F16, BF16, F32 or F64; `maximum`, `minimum` and the comparisons `eq`, `ne`, `lt`, `le`, `gt`, `ge` (a U8 result) of F16, BF16, F32, F64, U8, U16, U32 or I64; U8 `bitand` and `bitor`; and BF16 `add` with an F32 right operand. Each goes through its binary family entry: the contiguous one on same-shape contiguous operands, and the one that indexes through the packet's inline axes on strided or broadcast operands whose layouts the packet carries inline: at most six axes once normalized, 32-bit extents and strides, and fewer than 2^31 elements. Nonzero logical origins and read-only input aliases such as `x.add(&x)` are included. An entry whose record declares 64-bit floats loads only where the device grants them. On the adapters they were run on, F32 sums, differences, products and comparisons matched the CPU bit for bit for the tested values; F32 division is the device's native shader division, within 1 ULP there. F16 and BF16 `add`, `sub` and `mul` have run as kernel launches, not through Tensor, and the other operations and dtypes have not been run here. A layout the packet cannot carry, and an operation or dtype without a published entry, are refused as unsupported before an operand moves to the device. |
| Tensor unary | `Tensor::apply` of a built-in operation whose entry for the input's dtype and layout is [published](spirv.md#build-the-existing-kernel-example), with any logical origin: the contiguous entry on a contiguous input, the strided one on a layout that fits six axes of 32-bit extents and strides once [normalized](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/prepared_axes.rs) (singleton axes dropped, neighbours that are contiguous in memory merged), with permuted, stepped and repeated axes included. On the adapters they were run on (an NVIDIA card on its own driver and an AMD card on Mesa's RADV), the F32 entries for sign, ceiling, floor, `Round` in every mode, clamping, addition, subtraction and multiplication operations matched the CPU's values for the tested inputs in both layouts and the ported error functions and `DerivativeExp::Libm` stayed within 4 ULP; the [numerical policy](spirv.md#current-profile-and-numerical-policy) states what a device leaves undefined. Division and the others evaluate the device's native shader math, whose accuracy is the platform's. The BF16 entries cover the F32 list without the cosine, sine, `Log10`, `Log1p` and the derivative recipes. Each computes as the CPU's does: negation, the absolute value and the sign act on the stored bits, ReLU and clamping select among stored values, the identity copies one, and the others widen a value to F32, apply the F32 operation and round the result once to BF16. On the NVIDIA card every one matched the CPU bit for bit on the tested values in both layouts and both records, and on the AMD card all but two did, SiLU, with one tested value on the neighbouring BF16 value, and GELU, whose far negative tail differed by less than 1e-6 as its F32 entry's does. The unary family's F64, F16, integer and FP8 entries launch the same way; they have not been run through Tensor here, and one whose record declares 64-bit floats loads only where the device grants them. Capture is the one every owner uses. A tracked input is refused before the launch: no backward entry is published. |
| Tensor selection and FMA | `Tensor::where_cond` with a U8, U16, U32 or I64 mask over F32, F64, F16, BF16, U8, U16, U32 or I64 values, and `Fma` of F32, F64, F8E4M3FN or F8E5M2 through `operation::invoke`, each through its ternary family entry: the contiguous one for equal contiguous shapes and for one element broadcast across ranks, otherwise the one that indexes axes the packet carries inline, which takes permuted and broadcast inputs: at most six axes that are not singletons, with each extent, the element count and each input's span below 2^31 elements. Nonzero logical origins and read-only input aliases such as `m.where_cond(&x, &x)` are included. An entry whose record declares 64-bit floats loads only where the device grants them. A selection whose mask or values are on another owner asks the device before any of them moves, under the usual auto-transfer permission. Selection copies the chosen bits. F32 FMA is the shader's `fma`, whose [rounding is the device's](spirv.md#current-profile-and-numerical-policy): on the adapters above it rounded once and matched the CPU on the tested values under both policies. Only U8, U16 and U32 masks over F32, F16, BF16, U8, U16 or U32 values and F32 FMA have been run through Tensor here. A tracked input records its gradient as on any owner, and `backward` then runs that gradient's operations on the device, each within this table's limits: a tracked operand broadcast to the output needs a reduction to its shape. Where that shape is one element the reduction is the F32 [sum](#supported-execution) of every element, which is also where a BF16 selection's gradient is summed, and it has not been run through `backward` here. Any other that reduces elements keeps an axis, which no module publishes, and `backward` fails there unless [implicit transfers are permitted](../runtime/transfers.md#automatic-input-transfers). A layout the packet cannot carry is refused as unsupported before an operand moves to the device. |
| Tensor casts | `Tensor::to_dtype` between any two of U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32, F64, F8E4M3FN, F8E5M2 and F4E2M1FN, from F16, BF16, F32 or F64 to F8E8M0FNU, and from F8E8M0FNU to F32 or F64, from a contiguous source, with any logical origin, through the data family's cast entries. An entry whose record declares 64-bit floats loads only where the device grants them. On the adapters above every pair among U8, I8, U16, I16, U32, I32, F16, BF16 and F32 matched the CPU bit for bit on the tested values, including values outside the target's range and integers that round into a half; the other pairs have not been run through Tensor here. A source that is not contiguous is refused as unsupported; copy it first. |
| Tensor sum | `Tensor::sum_all`, and a `sum`, `sum_keepdim` or `sum_to_shape` that reduces every axis, of an F32 tensor, through the reduce family's full sum entry, whose packet carries its axes inline: any logical origin, at most six axes once [sorted by stride and merged](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/src/prepare.rs), 32-bit extents and strides and fewer than 2^31 elements, with stepped, permuted and repeated axes included. A workgroup folds one part of the source, at most 256 values to an invocation, into one partial sum, and a second launch folds the partial sums; a source that fits one part is one launch. The additions follow the entry's tree, not the CPU's order, so the two results can differ in rounding. `mean_all`, and a `mean` or `mean_keepdim` over every axis, is that sum divided on the device by the count. A sum over no elements, whichever axes it keeps, gives positive zero for each output it has, through the data family's fill, as on the CPU. A mean over no elements divides that zero by zero on the device, which is promised to be a NaN only where the division's record [keeps NaNs](spirv.md#current-profile-and-numerical-policy); the adapters above gave one with and without the optional features. On the adapters above each record gave the exact sum of integer-valued data in every tested layout, positive zero for every output of the empty sums tested, and a mean within 1 ULP of the CPU's quotient; a source of more parts than one dispatch has workgroups, over a billion elements, has not been run. The entry's WGSL translation is published and has not run on any adapter. |
| Tensor RMSNorm | `rms_norm` of BF16 or F32 values under a weight of the same type, through the reduce family's [workgroup entries](spirv.md#work-items-and-workgroup-values): rows of at least 128 values and fewer than 2^31 values in all. A workgroup of 256 invocations normalizes one row, and a launch of fewer workgroups than rows strides over them. A source or weight that is not dense is first copied dense on the device, within the copies' limits. The squares are summed in F32 in the entry's order, which matches the CPU partition at the same packet offset and worker width, and a BF16 normalized value rounds to BF16 before the weight multiply, as on every owner. A device's F32 working values can still differ from the CPU's in their last places, which now and then rounds a normalized value to the neighbouring BF16 value, whose product with the weight then rounds at most two BF16 values from the CPU's. On the adapters above, as opened and without the optional features, every tested BF16 shape gave the CPU's bits but for 4 of 5,760 values in one, one BF16 value away, and at most 42 of 8,960,000 in another, at most two away. An F32 result has no coarser rounding to absorb that. A row's scale, the reciprocal root of its mean square, comes from a sum whose order and contraction, and a mean, square root and reciprocal whose accuracy, are the device's, and a scale some F32 values from the CPU's moves that row's results at most four times as many through the two multiplies, each rounded once in the entry's order. On the adapters above, in both records, a row's scale lay at most two F32 values from the CPU's and its results at most four, and every row whose scale matched gave the CPU's bits. `layer_norm`, F64 values, shorter rows, an input of no values and a tracked input have no entry. The entries' WGSL translations are published and have not run on any adapter. |
| Tensor matmul | `Tensor::matmul` of two BF16 operands, batched or not, and `matmul_with` under any policy, since none changes a BF16 product, through the nn family's entry, whose packet carries its batch axes inline: any logical origin, 32-bit dimensions and strides, at most four batch axes once [simplified](spirv.md#work-items-and-workgroup-values), and an output and operand extents below 2^31 bytes. One product of dense row-major operands takes the [staged tile](spirv.md#work-items-and-workgroup-values), a workgroup of 256 invocations to each 64 by 128 tile of the output, and so does a contiguous stack of rows against one such matrix, such as `[batch, sequence, hidden]` activations against a `[hidden, out]` weight, which is one product with more rows. The tile also reads a dense transposed right operand, the `[out, in]` weight `clumsy_nn::Linear` multiplies by, when the output covers at least one whole tile: 64 rows, counting folded ones, by 128 columns. Any other batch, a transposed operand under a smaller output, and a stepped or pitched operand take the reference worker, one output element to an invocation. Each output element is a fused multiply-add over the contraction in order, in F32, rounded once to BF16, which is what the CPU computes: on the adapters above both workers matched it bit for bit in every tested shape and batch, with and without the optional features, as did an empty contraction, which is zeros. An empty output launches nothing. A fused multiply-add is the device's to [round once or twice](spirv.md#current-profile-and-numerical-policy), so another driver may differ in rounding. With the `ggml` feature, a BF16 activation against GGML weights reconstructed as BF16, in any GGML format, decodes the weight view once through the dequantize entries of the row below and takes this same product over the dense values, as every device does when no entry multiplies the weight as stored; on the adapters above it matched the CPU bit for bit. The dense copy lives only for the product. Inference only: a tracked input is refused, since the product's backward needs products that have no entry. Any other product is refused before an operand moves, or computed by the CPU when [implicit transfers are permitted](../runtime/transfers.md#automatic-input-transfers): an F32 activation against any of these weights and a weight reconstructed as F32 then stay encoded on their way there. The entry's WGSL translation is published, past a [limit WGSL only guarantees up to](spirv.md#entry-records), and has not run on any adapter. |
| Tensor dequantize | `Tensor::dequantize` to F32, F16 or BF16: with the `ggml` feature, of GGML weights in every GGML format, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, through the ggml family's dequantize entries, and of the scaled and block-scaled FP8 formats through the data family's, the ones the native devices run. The IQ codebooks are [constants of the shader](spirv.md#constant-tables), so a weight carries nothing extra. A view's axes travel inline in the packet: any logical origin and at most six axes of 32-bit extents and strides, narrowed and permuted views included; a view past those limits, or one with a value index of 2^31 or more in its storage, is refused as unsupported. A contiguous view of whole blocks decodes one block to an invocation and any other view one value to an invocation. On the adapters above a BF16 reconstruction of whole weights, whole rows, a run of values that starts and ends inside a block, columns cut inside a block and a transposed view matched the CPU bit for bit in all thirteen GGML formats, with and without the optional features. The F32 and F16 reconstructions and the FP8 formats have not been run through Tensor here. A format whose decoders the build leaves out, a GGML one without the `ggml` feature, is refused, and the CPU of the same build has no decoder for it either. The entries' WGSL translation is published, for IQ1_S, IQ1_M and IQ2_S past the [limits WGSL only guarantees up to](spirv.md#entry-records), and has not run on any adapter. |
| Tensor fill and copy | `TensorMut::full` and `fill`, and copies (`TensorMut::copy`, `set`, `set_region`, `set_rows`, row gathers and concatenation), for every dense scalar of 8, 16, 24, 32 or 64 bits. A 64-bit fill launches only when the upper 32 bits of its value are zero, such as `0.0` or a non-negative integer below 2^32; any other value is refused. The 64-bit fills and copies have not been run through Tensor here. A copy takes a source whose layout fits four axes of 32-bit extents and strides, strided ones included; U24 spends one of the four on its bytes, and its strides must fit 32 bits when counted in bytes. Each launch declares exactly the bytes it writes. |
| Kernel entries | Any embedded family entry (unary, data, nn, optim, reduce, indexing, conv, binary, ternary, ggml or transformer) through `Operation::Kernel`, with the packet Tensor's `Kernel` binding callback builds. A device compiles a module on its first load and every later launch shares those pipelines. |
| Prepared kernel work | Retained typed pipeline, bindings and resources; replay submits without provider, module or resource rediscovery. |
| Unsupported operations | Capability errors for semantic operations, of which the provider implements none, a binary operation without a published entry for its dtypes, a selection, FMA or cast without a published entry for its dtypes, a cast of a source that is not contiguous, a dequantize of a format whose decoders the build leaves out or of a view past six axes, 32-bit extents and strides or a value index of 2^31 or more in its storage, a unary operation without a published entry for its input's dtype and layout or on a layout that normalizes to more than six axes or past 32-bit extents and strides, fills and copies of composite element types, copies of a layout outside four axes of 32-bit extents and strides, a sum of elements that keeps an axis or covers a layout past six axes, 32-bit extents and strides or 2^31 elements, an RMSNorm of F64 values, of no values, of rows under 128 values, of 2^31 values or more or of a tracked input, a `layer_norm`, a matrix product that has a tracked input, an encoded operand other than GGML weights reconstructed as BF16 under a BF16 activation, another dtype than BF16, keeps more than four batch axes or has a dimension, stride or extent the entry's packet cannot hold, dense `sdpa` attention, which no entry computes, and Dynamic timing. A declined operation without a tracked input is the CPU's to compute when [implicit transfers are permitted](../runtime/transfers.md#automatic-input-transfers), which lists the operations that take that last resort and those that keep the refusal. An F64 sum is refused by Tensor as an unsupported backend, which is not a capability error, and a decimal one as a capability error; the other dtypes have no sum on any owner. The reduce module publishes no entry for the other reductions. The provider answers a kernel launch from its module's embedded entry table, without loading or compiling the module, so Tensor refuses an entry the module does not publish where it [asks the provider](dynamic.md#semantic-operations-and-kernel-entries). An entry the table holds in no form the device runs is declined with the reason when its launch is prepared. |

Only the first record of the binary family's F16 Add, Sub and Mul and of the
data family's casts to or from F16 computes in 16-bit floats and integers, and,
in a build with `--int64 native`, only the first record of a strided unary
entry or of an `_inline_grid_stride1` entry of the binary and ternary
families in 64-bit integers: its
[index division](spirv.md#multiply-high-and-number-extrema), with its values
and U32 storage words like the record after it. Both records
of the strided unary entries gave the CPU's bits for the exact operations on
the adapters they were run on. The portable record of an embedded entry, the 8 and 16-bit
fills and copies included, declares the baseline alone and moves its storage
through U32 words; the arithmetic baseline row [above](#supported-execution) says what a
first record may ask. An entry that computes in F64, such as F64 arithmetic
and FMA and the casts between F32 and F64, declares `Float64` and loads only
where the device grants 64-bit floats. A Vulkan 1.2 or newer device is opened
with that feature where its adapter offers it, and no such entry has run
through Tensor on the adapters above. Four embedded entries cooperate across a
workgroup, through
[workgroup memory](spirv.md#workgroup-memory-and-barriers) and its
barrier: the reduce family's full sum and its two RMSNorm entries, which compute in
[logical subgroups](spirv.md#logical-and-hardware-subgroups), and the nn family's matrix product on
[work-items](spirv.md#work-items-and-workgroup-values), which asks nothing of
subgroups. Of the sum and the RMSNorm, the provider [selected](#shader-ownership-and-extension) the first
record on both adapters above, after its subgroup order check, and the last record on
the same adapters opened without optional features; Tensor's sums and
RMSNorm ran in both. Browser
WebGPU and other WGPU native backends are not enabled by this provider. Byte transfer of a physical
format does not establish arithmetic or decoding support for that format.
Native shader math is retained; the provider does not add a numerical policy.
On Metal, WGPU compiles shaders with Metal's default fast-math setting, and
MoltenVK by default does the same to a module that restricts no float
behavior, which every portable record is. The first record of a float entry
restricts it and has not run on a Mac. Results for NaN, infinity and subnormal
inputs are therefore not established on a Mac by either route.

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

Device opening remains synchronous. Allocation, loading and preparation are
awaited through the SDK; prepared replay still submits synchronously.
Opening uses `clumsy_runtime::block_on_bare`, which preserves enclosing runtime
context without setting up another scheduler or I/O driver.
Native adapter creation and pipeline compilation remain synchronous WGPU calls
on the execution thread, and shared GPU
admission in `wait` mode uses a blocking file lock. An async signature does not
preempt these cold operations.

Readback and synchronization return owned local futures. They poll WGPU without
blocking on the execution thread and cooperatively reschedule while pending. Tensor
continues to hold its normal Storage guards while awaiting transfers; prepared
kernel work retains input read and output write guards until dropped. A submitted
dispatch retains its device resources through native queue completion.

The runtime [teardown registry](../runtime/resources.md#runtime-owned-teardown)
retains native completion ownership independently of cancelled futures. Normal
nested exit drains cooperatively; synchronous runtime exit or cancellation uses
a blocking safety drain. A returned live device remains usable. Without a Clumsy
runtime, final-owner Drop supplies the drain. Native destruction stays on the
execution thread and releases admission last; completed cleanup skips a repeated
wait. The backend has no private completion thread. Active polling can consume a
CPU core, while still giving other runnable tasks a turn.

## Shader ownership and extension

The packaged shaders are generated from the existing Rust kernel families using the
[linked LLVM artifact path](spirv.md). The small shader entries reconstruct the
existing Args/Global values from resource roots and the explicit scalar packet.
They preserve byte-addressed views and reuse the existing algorithms.

`cargo xtask spirv` builds each family's entries in parallel and publishes
one compressed archive per module to the image store. `clumsy-kernels` embeds
those archives as the module's WGPU variant, in the same catalogue
registration that carries its CUDA and HIP images; the provider registers no
module itself and extracts an archive when its module loads. Consumers never
run LLVM. On Vulkan 1.2 or newer the provider loads the SPIR-V itself, with no
WGPU translation in between. Adapters that cannot take it load the WGSL
translations, embedded for every Apple target and elsewhere by the
`spirv-wgsl` feature, and refuse an entry that has none.
The
[provider README](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-wgpu-backend)
records the commands and the archive layout. An external module packages its
archives with the same `ModuleBuilder`. Attaching shaders to a variant is
unsafe: the driver receives the SPIR-V unvalidated. The provider trusts each
record's version, capabilities, extensions, execution modes and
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
none. A record that declares subgroup operations computes in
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
