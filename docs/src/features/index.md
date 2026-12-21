# Capability tables

What each crate supports today, in one place: one page per crate, one row per
operation and one cell per element type. Other chapters explain why a
capability behaves the way it does; these pages only say whether it exists and
how it is computed.

Everything listed is available since **0.1**. Nothing here is a stable-API
promise before 1.0.

| Crate | Page | Lists |
| --- | --- | --- |
| `clumsy-compute` | [Clumsy's Compute](clumsy-compute.md) | Operations by element type, math routing, build settings, conversions, packed values, SIMD packets, size limits, `SubgroupValue`, shared memory and atomics, matrix atoms, instruction gates and allocation; written by hand |
| `clumsy-kernels` | [Clumsy's Kernels](clumsy-kernels.md) | Shader storage and standalone shader entries by family, accumulation and gradient-destination entries, selection adjoints, and native dense and packed GEMM route conditions and scalar fallback boundaries; written by hand |
| `clumsy-gpu-intrinsics` | [Clumsy's GPU Intrinsics](clumsy-gpu-intrinsics.md) | Every bound LLVM intrinsic with its signature and processor gate, the HIP capability constants and what happens below a gate; the binding tables are generated from the selection lists |
| `clumsy-gpu-driver` | [Clumsy's GPU Driver](clumsy-gpu-driver.md) | Cargo features, CUDA against HIP by capability, error classification and platforms; written by hand |
| `clumsy-tensor` | [Clumsy's Tensor](clumsy-tensor.md) | Element types, operations by backend, differentiation by operation and mode, mixed precision, optimizers, loss, matmul routes, spectral, random numbers, quantized storage, paged attention, devices, transfers, pools, capture, tuning, distributed values and Cargo features; written by hand |
| `clumsy-kernels-conv` | [Convolution entries](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/conv/CAPABILITIES.md) | Convolution, pooling and resize entries by dtype parameters; generated beside the export macros |
| `clumsy-kernels-optim` | [Optimizer entries](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/optim/CAPABILITIES.md) | Optimizer entries by parameter storage; generated beside the export macros |

The other kernel families have no page yet. Until they do, a capability
missing from these pages is undocumented, not unsupported.

## Reading a cell

| Cell | Meaning |
| --- | --- |
| Native | The target computes in the element's own format. |
| Native: *gate* | Native where the gate holds and Emulated everywhere else. The page that uses a gate defines it. |
| Emulated | The value is widened exactly to F32, computed there and rounded once to storage. A cell names the working type when it is not F32. |
| Exact | A sign-bit edit, a comparison or a selection of a stored value. Nothing is rounded. |
| Routed | An F32 or F64 math function whose implementation depends on the target and the chosen variant. The page's routing table lists each route. |
| Software | Multi-limb arithmetic written in Rust. No target has the format. |
| as *operation* | The cell of that operation in the same column. |
| — | Not implemented. The call does not compile. |

"Native" names the arithmetic path the source selects. LLVM still decides how
many machine instructions that path becomes. Tables about a target instead of
an element type use plain words such as Yes, No or the name of a mechanism,
and say underneath what they mean.

## Targets and gates

| Name | Compiled for |
| --- | --- |
| CPU | The host |
| CUDA | `nvptx64` |
| HIP | `amdgpu` |
| SPIR-V | The shader artifacts the WGPU provider runs |

A gate such as `sm_80+` or `gfx1200` is a compile-time fact about the image
that was built. It is not a runtime query, and running an image on a newer
card does not turn a gate on.

## Keeping these pages current

The hand-written pages are checked by nobody but their readers. A change that
adds, removes or re-routes a capability updates the crate's page in the same
commit: a new operation, another element type, a moved gate, a different math
leaf. Where a page and the source disagree, the source is right and the page
is due an edit.

New support tables belong on these pages. Other chapters link here instead of
keeping a second table that can drift.
