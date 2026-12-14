# Clumsy's GPU Intrinsics

Which LLVM intrinsics `clumsy-gpu-intrinsics` binds, and the processor each
declaration compiles for. Everything on this page is available since **0.1**.

The two binding tables are generated from the crate's own selection lists, the
same records its Rust declarations are rendered from, and a host test fails
when they drift from what is exported. The rest of the page is written by hand.

## Scope

| Target | What the crate provides |
| --- | --- |
| CUDA | The `nvvm` module of generated bindings |
| HIP | The `amdgpu` module: generated bindings, the capability constants below and `read_steady_counter` |
| CPU, SPIR-V | Nothing. The crate is empty there: no stub and no software version of an intrinsic |

A binding is an `unsafe fn` over primitive integers, floats and fixed arrays, plus a raw
pointer for the matrix loads.
An immediate operand is a const generic. The crate has no Cargo features, no
numerical types and no policy: the wrappers, rounding rules and CPU paths that
use these leaves belong to [`clumsy-compute`](clumsy-compute.md).

Not bound here, although a kernel can reach them through `clumsy-compute`:
atomics and fences, the asynchronous copy itself (only its completion calls
are bound), `tanh.approx`, shared-memory address spaces and every shader
instruction.

## Reading a gate

A gate is the `cfg` on the declaration. Below it the function does not exist,
so a call is a compile error.

A declaration is not availability. The selection lists carry a processor and
nothing else, which leaves two things to the caller:

- **PTX level on CUDA.** A gate never names one. The FP8 conversions also need
  PTX 8.1, and the FP8 matrix forms need PTX 8.4, or 8.7 with an F16
  accumulator.
- **Processor on HIP.** Every HIP binding is declared for any `amdgpu` image.
  For half arithmetic, the OCP FP8 conversions and the matrix instructions
  the crate publishes constants instead. The other processor-specific
  bindings, such as `perm`,
  have none: the caller has to know its target.

| Constant in `amdgpu` | Value |
| --- | --- |
| `FP16_NATIVE` | The image is built for a reviewed processor with 16-bit instructions |
| `FP8_NATIVE_CONVERSION` | The processor has the OCP FP8 conversions |
| `HALF_WMMA_NATIVE`, `I8_WMMA_NATIVE`, `FP8_WMMA_NATIVE` | The gfx12 matrix instructions, in an image built explicitly for wave32 |
| `I8_WMMA_WORDS` | 2 or 4: the operand form of the integer matrix instruction that LLVM's assembler accepts for an explicit wave32 image. 0 when it accepts neither |
| `BF16_MATRIX_KIND` | 0 no matrix instruction, 1 gfx11 wave32, 2 gfx12 wave32, 3 the wave64 MFMA form |

The processor lists and PTX levels behind these are in the compute page's
[instruction gates](clumsy-compute.md#instruction-gates). Two CUDA gates are
stricter or looser than the instruction: `idp4a_s_s` is gated `sm_70+` because
the compiler exposes no lower processor feature, and the `match_any_sync` and
`match_all_sync` bindings are declared for every processor although their
instruction needs `sm_70`. On the pinned toolchain both are moot, because an
`nvptx64` build already reports `sm_70`.

## When a binding is not available

| Situation | Outcome |
| --- | --- |
| Any binding on the CPU or in a shader | Compile error: the module does not exist |
| A CUDA binding below its gate | Compile error: the function does not exist |
| An immediate outside its range, where the binding checks it | Compile error from a constant assertion |
| A CUDA binding at too low a PTX level, or a HIP binding on a processor without the instruction | Not caught by this crate. The Rust compiles; what LLVM or the assembler then does has not been characterized |
| A broken instruction contract, such as a lane that does not take part | Undefined behaviour. Every binding is `unsafe` and documents its contract |

{{#include ../../../clumsy-gpu-intrinsics/CAPABILITIES.md}}

`amdgpu::read_steady_counter` is not in the HIP table. It is written by hand,
binds the generic `llvm.readsteadycounter` and is the crate's only safe
function.

## Regenerating the tables

The tables live in the crate's
[`CAPABILITIES.md`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-intrinsics/CAPABILITIES.md)
and a host test fails when they no longer match the selection lists:

```sh
cargo test --locked -p clumsy-gpu-intrinsics --test codegen document_is_current
```

Prefix the command with `CLUMSY_UPDATE_CAPABILITIES=1` to rewrite the file
after an intended change. The [GPU intrinsics](../kernels/intrinsics.md)
chapter explains how the bindings are generated.
