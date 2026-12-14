# Source provenance

The workspace [attribution inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/NOTICE.md)
links the package-local source mappings and retained license texts. Original
Clumsy code uses MIT OR Apache-2.0; separately identified material retains its
own terms. Paper citations, API influences and oracle outputs are recorded
separately from copied or adapted implementation source.

## Attribution inventory

Package-local notices identify adapted implementation source, generated tables,
reference fixtures and separately licensed build dependencies. Keep those notices
with the source they describe. Numerical reference outputs and paper citations
are distinct from the origin of implementation code.

The accurate sigmoid and SiLU variants use the published mathematical definitions
and the existing attributed math primitives. The
[activation inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/THIRD_PARTY_NOTICES.md#formula-based-accurate-activations)
records those references and the independent numerical-oracle method.

## Remaining donor-revision gaps

| Owner | Evidence still needed |
| --- | --- |
| Zstandard adaptations in `clumsy-misc-kernels` | The historical donor revision is unrecorded. The inventory maps the source files and local changes, retains the upstream BSD notice, and identifies v1.5.7 only as a comparison reference. |
| bitsandbytes codebook work in `clumsy-kernels-optim` | The historical donor revision is unrecorded. Keep that uncertainty distinct from the inspected comparison version and the retained upstream MIT notice. |

These revision gaps are already described by their package inventories. Neither
should be filled with an inferred commit or a claim based only on similar output. Former
`kernel-support` path comments are migration clues, not upstream identities;
existing ATen mappings remain applicable where already documented.

The [distribution checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/NOTICE.md#source-packages-and-linked-distributions)
apply to the resolved dependencies, embedded kernels and vendor payloads of a
binary release. Squashing history does not replace applicable source notices
or establish an undocumented donor revision.

## CudaForge fork

Base: published `cudaforge` 0.1.6 (`https://github.com/guoqingbao/cudaforge`).
Fork package version: `0.1.6`, with publishing disabled. Matching the published
version allows the workspace-root `[patch.crates-io]` to select the local fork.

Fork purpose: provide a profile-independent global CUDA library cache with typed artifact output, declared-input identity (dynamic source sets, watched paths, per-source NVCC arguments, target, NVCC contents, and explicit host-compiler contents), exclusive publication locking, input revalidation around compilation, and interruption-safe directory publication. An explicit `NVCC_CCBIN` must resolve to the compiler executable for exact fingerprinting.

Clumsy declares the published `cudaforge = "=0.1.6"` dependency. Development
inside this workspace patches it to `vendor/cudaforge`; downstream workspaces
use the published crate unless they supply their own patch. Production callers
must therefore use the upstream API, not fork-only additions. The current
CUDA adapter uses the shared `BuildCache` API.

Preserve the relevant repository and vendor licenses when redistributing source
or artifacts. The workspace package license is `MIT OR Apache-2.0`; vendored
packages retain their own license files. This guide does not replace those files.
