# Native API provenance and notices

Clumsy's independently written Rust loader and resource-management code is
licensed under `MIT OR Apache-2.0`. Vendor material retains its original terms.
This record covers the selected ABI declarations and the optional NVTX build.

The source-package expression is `(MIT OR Apache-2.0) AND MIT`, preserving the
MIT notices for the AMD-derived declarations independently of the license chosen
for original Clumsy code. [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE) accompany the original code. The NVIDIA API
reference notices below are not a grant to redistribute NVIDIA SDK material;
the distinction between curated interface facts and SDK payloads remains.

The declarations under `src/sys/abi/` curate native type names, numeric values,
function signatures and data layouts for interoperability. They were compared
with the installed reference SDKs listed in [abi-provenance.json](abi-provenance.json).
That file records the principal source headers, their SHA256 hashes, the mapped
Rust modules, reference versions and retained notice hashes. No vendor C
implementation bodies, complete SDK headers or runtime binaries are bundled by
this change. Absence of implementation bodies is not a general claim that
adapted material is exempt from its upstream notices.

## AMD

The HIP, hipBLASLt and hipBLAS-common interface declarations are adapted from
AMD headers supplied with ROCm 7.2.4. The actual source copyright and MIT
permission notices are retained, including their original years and wording:

- [HIP runtime, common and library types](licenses/amd-hip-runtime-api-notice.txt)
- [HIP driver types](licenses/amd-driver-types-notice.txt)
- [hipBLASLt API and types](licenses/amd-hipblaslt-notice.txt)
- [hipBLAS-common](licenses/amd-hipblas-common-notice.txt)

The matching header-to-notice mapping is in the provenance record. These notices
do not license the entire ROCm runtime closure; each separately acquired
component and its included third-party material retains its own terms.

The strided-batch layout attributes and setter in `src/sys/abi/hipblaslt.rs`
and `src/sys/abi/hipblaslt_functions.rs` were additionally checked against
[`library/include/hipblaslt/hipblaslt.h` at `rocm-7.2.4`](https://github.com/ROCm/hipBLASLt/blob/rocm-7.2.4/library/include/hipblaslt/hipblaslt.h).
The retained hipBLASLt MIT notice above covers these curated declarations.

Two dynamically loaded interfaces sit outside `src/sys/abi/`:

- [ROCr topology](src/sys/rocr.rs) uses HSA agent handles, attribute values
  and query signatures from `hsa/hsa.h` and `hsa/hsa_ext_amd.h`.
  [DMA-BUF export](src/hip/dma_buf.rs) uses the latter header's export and
  close signatures.
- [Profiling](src/profiling.rs) uses the mark and range signatures from the
  ROCprofiler SDK's `roctx.h`, not the legacy ROCtracer implementation.

These Rust declarations describe the interfaces used by the loader. The HSA
runtime and ROCprofiler SDK are separate [distribution inputs](../tools/vendor-dependencies.md);
the HIP header notices above do not cover those libraries.

## NVIDIA

CUDA driver interface facts were checked against the installed CUDA 13.3
reference header. Its API-source notice is retained as provenance:

- [CUDA driver API notice](licenses/nvidia-cuda-notice.txt)

No cuBLASLt declaration is part of this source package. Whether NVIDIA's terms
allow publishing declarations derived from `cublasLt.h` is unclear, and only
NVIDIA's lawyers can settle it. The `cublaslt` feature therefore generates its
bindings in every build from the `cublasLt.h` of the SDK the user installed or
acquired, into the local build output. Treat the header and anything generated
from it under the NVIDIA terms that came with that SDK. The
[dependency and license audit](../tools/vendor-dependencies.md#decision) records
why the CUDA driver declarations are handled differently.

The [CUDA license agreement and supplement](https://docs.nvidia.com/cuda/eula/index.html)
and the terms accompanying a particular vendor package govern that package.
This record does not relicense an SDK, authorize republishing an entire header
tree, or replace the license/notice payload of a redistributed binary archive.
It also does not place independently written Clumsy loader code under NVIDIA's
SDK license.

The [CUDA 13.3.1 Supplement §2.1](https://docs.nvidia.com/cuda/archive/13.3.1/eula/index.html#license-scope)
addresses using the SDK to develop applications for systems with NVIDIA GPUs;
§2.2 separately addresses distribution of SDK components. The inference image
also targets AMD-only hosts, so its portable CUDA build avoids using the SDK
in the builder, not just copying it into the final image. See the
[SDK input checklist](../deploy/inference/README.md#nvidia-sdk-input-checklist).

## NVTX profiling implementation

With both `profiling` and `cuda`, `build.rs` compiles
[src/profiling/nvtx.c](src/profiling/nvtx.c) with `NVTX_EXPORT_API`. The included
NVTX3 headers supply implementation code to the resulting static library; this
is separate from the curated ABI declarations and does not require `vendor-header`.

The inspected reference is the `nvtx3` C-header tree supplied by NVIDIA's
`cuda-nvtx-13-3` package, version `13.3.29-1`. Its core headers identify
Copyright (c) 2009-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved,
and `Apache-2.0 WITH LLVM-exception`. Their notice and the full license from
the header's public license URL are retained in
[licenses/nvidia-nvtx3-notice.txt](licenses/nvidia-nvtx3-notice.txt).

Header selection is `NVTX_INCLUDE_DIR`, then the managed vendor bundle when
enabled, then the selected CUDA installation. An override can therefore change
the implementation and notices in a particular build. Account for the actual
headers when distributing that build, including the license's object-code
exceptions. The source package ships Clumsy's C bridge, not the NVTX header tree;
this dependency record does not change the bridge's original-source license.

## Installed headers and managed downloads

`vendor-header` reads the SDK selected by the user and generates local build
output. It performs no downloads. If generated SDK bindings or vendor payloads
are redistributed, retain the applicable original notices and qualify those
materials separately.

The optional `vendor-library` acquisition tool preserves each archive's LICENSE,
NOTICE, copyright and third-party notice payload with a component/version/source
receipt before marking its cache entry ready. Complete archive payloads are
retained, with recognized notice files additionally indexed and copied. A release containing vendor files
must carry the notices for the exact files shipped. The current provenance
record covers the selected declarations; it is not an audited runtime bundle.
Repository-only background is in `tools/vendor-dependencies.md`; that design
record is not part of this standalone source package.
