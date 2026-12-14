---
name: add-gpu-intrinsic-lowering
description: >-
  Extend Clumsy GPU intrinsic bindings, compute adapters or AMDGPU/SPIR-V LLVM passes.
  Use for a missing GPU primitive, an intrinsic ABI or effect bug, or a change to
  address-space and subgroup lowering.
---

# Add GPU intrinsic support at its owner

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Establish the required signature, semantics and target support,
then select the owner below. Use the
[intrinsic guide](../../../docs/src/kernels/intrinsics.md) for the abstraction
boundary and the [intrinsic crate](../../../clumsy-gpu-intrinsics/README.md) for
generated-binding inputs, prerequisites and validation.

## Select the owner

| Change | Owner |
| --- | --- |
| Select a raw NVVM/AMDGPU leaf or extend supported types/effects | [codegen.rs](../../../clumsy-gpu-intrinsics/codegen.rs) |
| Inspect LLVM records and their provenance | [TableGen inputs](../../../clumsy-gpu-intrinsics/tablegen/) and [manifest](../../../clumsy-gpu-intrinsics/tablegen/manifest.json) |
| Change generated module wiring | [build.rs](../../../clumsy-gpu-intrinsics/build.rs) and [lib.rs](../../../clumsy-gpu-intrinsics/src/lib.rs) |
| Add reviewed AMD hardware/encoding eligibility | [capabilities.rs](../../../clumsy-rustflags/src/capabilities.rs) |
| Change how device build scripts read the processor or features from rustflags | [clumsy-rustflags](../../../clumsy-rustflags/src/lib.rs) |
| Expose a portable primitive | [compute execution](../../../clumsy-compute/src/execution.rs), [workgroup synchronization](../../../clumsy-compute/src/workgroup.rs), [memory](../../../clumsy-compute/src/memory.rs), [subgroup](../../../clumsy-compute/src/subgroup.rs) or the owning math operation |
| Change NVPTX or AMDGPU scoped atomic or fence lowering | [atomic leaf generator](../../../clumsy-compute/build/atomic_ir.rs), [selector codes](../../../clumsy-compute/src/memory/atomic/codes.rs) and [atomic adapters](../../../clumsy-compute/src/memory/atomic.rs); check with `tools/build-atomics.py` and `tools/build-atomics-amdgpu.py`, then run `check-atomics-cuda`/`check-atomics-hip` on the images; AMD LDS atomics are covered by `tools/build-cooperative-amdgpu.py` and `check-cooperative-hip` |
| Change the NVPTX L2 prefetch or hinted `cp.async` leaves | [compute NVPTX LLVM](../../../clumsy-compute/llvm/clumsy_nvptx.ll) and [device adapters](../../../clumsy-compute/src/memory/device.rs); check with `clumsy-compute/tests/check_hint_leaves.py` (needs the CUDA toolkit's `ptxas` and `cuobjdump` on PATH) |
| Lower AMD shared/global address spaces or LDS fence markers | [amdgpu.cpp](../../../clumsy-kernels/artifact/src/hsa/amdgpu.cpp), [hsa.rs](../../../clumsy-kernels/artifact/src/hsa.rs) and [artifact guide](../../../clumsy-kernels/artifact/README.md) |
| Add a native shader leaf or packed-storage helper | [compute shader LLVM](../../../clumsy-compute/llvm/clumsy_spirv.ll), [compute build.rs](../../../clumsy-compute/build.rs), [shader adapters](../../../clumsy-compute/src/spirv.rs) and [shader math](../../../clumsy-compute/src/math/spirv.rs) |
| Lower shader resource origins, GEP/byte accesses or donor pointer representation | [SPIR-V pass](../../../clumsy-kernels/artifact/src/spirv/lowering.cpp), [artifact driver](../../../clumsy-kernels/artifact/src/spirv.rs) and [shader guide](../../../docs/src/backends/spirv.md) |

Distinguish a raw target binding from a portable operation. A new NVVM leaf
does not supply CPU or HIP semantics. A new AMD shared-memory marker
may belong in the LLVM pass instead of the intrinsic selection table.

## Follow a complete existing path

Use `int_nvvm_div_rn_f` in `SELECTED`, the emitted `nvvm::div_rn_f` API, and
[compute division](../../../clumsy-compute/src/division.rs) as a small precedent.
For AMD arithmetic, inspect [sqrt.rs](../../../clumsy-compute/src/ops/sqrt.rs).
For LDS synchronization, follow `workgroup::shared_barrier` through its release and
acquire markers into `lowerLdsFence`; distinguish ordering fences from a block
rendezvous and preserve the compiler-visible convergent barrier.

For SPIR-V, follow the existing `spirv::buffer` root and native F32 tanh leaf.
Keep canonical `.ll` helpers in Compute and declare them through its build
script's device-library list. Let the artifact driver consume the matching JSON
manifest from Cargo metadata; do not duplicate helper source in the driver or
parse generated Rust IR. Preserve the WASM32 donor layout until pointer-bearing
arguments disappear. Use the LLVM pass for address-space and byte legalization,
and retain explicit rejection of unsupported live types and cooperative calls.

1. Read the resolved LLVM record, including overloads, immediate operands,
   pointer address spaces, aggregate/vector ABI, memory effects and convergence.
2. For generated NVVM/AMDGPU bindings, extend `SELECTED` or `AMDGPU_SELECTED`
   and the relevant validation/type owner. Let TableGen provide signatures and
   properties; avoid a second handwritten signature catalogue. For shader
   leaves, extend the Compute-owned linked LLVM module and its matched adapter.
3. Retain primitive public arguments and the existing private ABI adapters.
   Preserve immediate-operand const generics and reject unsupported shapes.
   Do not assume a returned LLVM pointer uses Rust's ordinary address space.
4. Follow [instruction capability selection](../../../docs/src/kernels/architecture.md#select-kernels-by-instruction-capability)
   when mapping compiler target flags and wave sizes. Check active-lane assumptions and encoding differences such as
   AMD FNUZ versus OCP FP8.
5. Wire the compute caller at its existing abstraction. Preserve shared
   algorithms and explicit unsupported cases. Do not add a silent CPU fallback
   to a native GPU operation.
6. If importing new TableGen or implementation material, follow
   [third-party attribution](../../../CONTRIBUTING.md#third-party-material-and-proprietary-redistribution)
   and record the actual donor revision and notices.

Cargo regenerates bindings into `OUT_DIR`; edit the generator inputs, not
`generated-nvvm.rs` or `generated-amdgpu.rs` under `target/`.

## Validate the actual lowering

After installing the documented LLVM 23 host prerequisites:

```sh
cargo test --locked -p clumsy-gpu-intrinsics --test codegen
```

For an eligibility change, also run `cargo test --locked -p clumsy-rustflags`,
which holds the capability table's tests. Before the atomic and cooperative
fixture builders listed above, prepare their prebuilt xtask flag query using
[build-and-verify](../build-and-verify/SKILL.md#establish-the-build-surface).
The scripts append their fixture-specific options to the common policy.

Extend the nearest [codegen regression](../../../clumsy-gpu-intrinsics/tests/codegen.rs)
for the signature, effects or rejected ABI. Compile an actual consumer and
inspect its emitted IR/device code. Use
[build-and-verify](../build-and-verify/SKILL.md) for focused artifacts and native
execution; generator output alone does not establish native behavior.

For AMD pass changes, verify the transformed address spaces/fences and plugin
ABI. Report compilation, native execution and performance separately.

For shader changes, use the [prebuilt-artifact checks](../../../docs/src/backends/spirv.md#validate-prebuilt-artifacts):
inspect the transformed LLVM and emitted SPIR-V/WGSL, run the relevant LLVM
rejection checks, then qualify existing kernel-family entries on hardware under
the shared external device lock. Keep native shader math as the reference
policy; do not infer optional F16/F64 support from Rust type availability.
