# Native dependency acquisition and licensing

## Decision

CUDA, HIP and hipBLASLt use selected x86-64 ABI declarations by
default on Linux and Windows. Opt-in `vendor-header` replaces them with
bindings from the installed SDK; it performs no downloads. cuBLASLt bindings
are always generated from the installed `cublasLt.h`. CUDA profiling still
needs NVTX3 headers. See
[native setup](../clumsy-gpu-driver/README.md#native-setup) for the implemented
feature contract, installation links and conformance command.

Keep Clumsy's own source under `MIT OR Apache-2.0`, retain the original notices
and terms of separately acquired components. Optional `vendor-library` now
acquires matching headers and runtimes through `clumsy-vendor`; `vendor-header`
remains an independent binding choice. See the [implemented acquisition guide](../clumsy-vendor/README.md).
The component guidance below retains the SDK-specific licensing boundaries.
The [managed acquisition guide](vendor-library.md) describes the cache contract.

The [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), sections 1.1.6,
1.1.1–1.1.2 and 1.2, permits OSI-licensed applications subject to its terms,
requires acceptance before downloading, installing or using the SDK, and gives
separate distribution conditions.
An official download is not permission to relicense the payload. Attachment A
names `cuda.h`, selected numeric headers, cuBLASLt libraries and
`libdevice.10.bc`; it does not name every header/tool used here. In particular,
do not assume `cublasLt.h`, `ptxas` or `nvdisasm` can be republished in our crate.
User-side acquisition and redistribution inside our release are separate cases.
For the dual-backend inference image, see the [CUDA Supplement §2.1 development-use
rationale and SDK input checklist](../deploy/inference/README.md#before-publishing-to-ghcr);
the absence of SDK tools in the *runtime* layer does not establish their absence
from the build.

This is a component-specific engineering review of published terms, not legal
clearance for every possible binary bundle. Exact package notices remain part
of release qualification.

## Actual consumers

The source owners are `clumsy-gpu-driver/build.rs`, its runtime loaders and
profiling modules, `clumsy-compute/build.rs`, `vendor/tblgen/build.rs` and
`xtask/src/{main,amdgpu}.rs`.
The GPU host APIs use selected declarations or bindgen output and are loaded dynamically. The output is
opt-in, except for cuBLASLt, which is generated in every build. Merely
building their Rust wrappers does not statically link the vendor runtime.

| Component | Current use | Acquisition boundary |
|---|---|---|
| `cuda.h` | CUDA driver ABI generation with `vendor-header` | Header profile; installed `libcuda.so.1` and GPU driver remain runtime prerequisites. |
| `cublasLt.h` and its includes | `cublaslt` | Header profile; optional cuBLASLt runtime acquired separately. |
| `nvtx3/nvToolsExt.h` | Optional CUDA profiling C bridge | Upstream header-only NVTX; bridge links system `dl` on Linux. |
| `hip/hip_runtime_api.h` and AMD detail headers | HIP driver ABI with `vendor-header` | Matching HIP/CLR development payloads; runtime is `libamdhip64.so`. |
| `hipblaslt/hipblaslt.h` | `hipblaslt,vendor-header` | Include hipBLAS-common and generated version/export headers as well as HIP. |
| SDK ROCTX annotation ABI | Optional HIP profiling | Manually declared ABI; no header needed by the normal Rust build. Runtime is separate. |
| `libdevice.10.bc` | CUDA `vendor-math` | Device bitcode profile, with NVIDIA terms. No direct NVVM shared-library dependency is implied. |
| `ocml.bc`, `ockl.bc`, `oclc_*.bc` | AMD `vendor-math` | Device bitcode profile, exact version and target configuration. |
| LLVM TableGen files | Intrinsic schema | Already vendored with `LICENSE-LLVM` and checksums. |
| LLVM 23 development libraries and headers | Host TableGen binding and AMD lowering plugin | Build-tool profile; includes libclang and a C++20 compiler requirement. |
| WGPU 30.0.1 and Naga 30.0.2 | Optional `clumsy-wgpu-backend` runtime and shader validation | Cargo dependencies under `MIT OR Apache-2.0`; the provider enables native Vulkan, Metal on Apple platforms, and WGSL. It requires an installed Vulkan driver, or on Apple platforms the system Metal frameworks, which WGPU reaches through `wgpu-core-deps-apple` and `raw-window-metal` (`MIT OR Apache-2.0`), `objc2`, `objc2-encode`, `objc2-foundation` and `block2` (`MIT`), and the `objc2` framework bindings (`Zlib OR Apache-2.0 OR MIT`). An Apple build also carries WGPU's Vulkan backend, which loads MoltenVK (`Apache-2.0`) at run time when the user has installed it; Clumsy neither links nor redistributes that library. LLVM/SPIR-V tools are author-side shader regeneration dependencies, not consumer build dependencies. |
| `ptxas`, `nvdisasm` | CUDA artifact assembly/inspection | Build tools, separate from headers. |
| `tar` | Native and shader kernel archive containers | Rust Cargo dependency under `MIT OR Apache-2.0`. |
| Oniguruma and Zstandard | Cargo native dependencies; Zstandard encodes and decodes native and shader kernel archives | Their Rust sys crates build bundled C sources, requiring a C compiler for the target; preserve underlying C-library notices. Kernel archives use the workspace `libzstd` alias for `zstd` 0.13.5. |
| Nsight Compute / Compute Sanitizer | Developer profiling/qualification | Developer tools, not ordinary runtime dependencies. |

The dormant `vendor/cudaforge` cuSPARSELt helper is behind its own disabled
feature and has no active consumer in this integration. No direct NVRTC, NVML
or cuDNN consumer was found in the GPU integration. Optional benchmark/reference
tools have their own requirements; they should not inflate a normal header profile.

The workspace's Linux all-features Cargo metadata was inspected offline with
`--filter-platform x86_64-unknown-linux-gnu`. Native sys-crate entries include
`clang-sys`, `onig_sys` and `zstd-sys`. A Cargo `links` key is not itself proof
of an external native library: `rayon-core` also uses one for package uniqueness.
Custom LLVM links and dynamically loaded vendor libraries need the separate
source inventory above.

The bundled C license files were also checked: Oniguruma uses BSD-2-Clause,
despite the Rust `onig_sys` crate's MIT label; Zstandard offers BSD-3-Clause
as the applicable permissive option. Preserve those underlying notices when
shipping their native code. The sys crates already compile these bundled
sources, so another SDK download is unnecessary for them.

## NVIDIA: small pinned header packages

The installed assembler identifies CUDA 13.3, `ptxas 13.3.73`; the installed
cuBLASLt file is `libcublasLt.so.13.6.0.2`. cuBLAS version 130600 is a component
version, not a CUDA Toolkit version. NVIDIA's
[13.3.1 component manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.1.json)
contains this component combination.

NVIDIA's [component archive documentation](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables)
publishes official URLs, checksums and license locations. That is a viable
long-term acquisition source. Full cuBLAS archives are large, however, so
header acquisition should prefer qualified development payloads when possible.

The official NVIDIA channel currently lists these candidate Linux x86-64
packages. The NVIDIA channel's
[linux-64 index](https://conda.anaconda.org/nvidia/linux-64/) and
[noarch index](https://conda.anaconda.org/nvidia/noarch/) provide their hashes.
The package metadata was verified; the archives themselves have not been
downloaded or qualified as a self-contained header bundle in this work.

| Payload | Exact package | Approximate download |
|---|---|---:|
| cuBLAS headers | `linux-64/libcublas-dev-13.6.0.2-h2ef3463_0.conda` | 88 KB |
| CUDA runtime headers | `noarch/cuda-cudart-dev_linux-64-13.3.29-h74be60c_0.conda` | 388 KB |
| CUDA CRT headers | `noarch/cuda-crt-dev_linux-64-13.3.73-0.conda` | 103 KB |
| CCCL headers | `noarch/cuda-cccl_linux-64-13.3.3.4.1-0.conda` | 1.4 MB |

Candidate SHA256 pins, in the same order:

```text
e5ca0eaf07ac8e7d91f17a5991aa3d12a8de2c95a8969b9515faf8ab100f4b18
ebe454868ee45c1b8942b4b635547faeaaddf4d43ce93a65774a2f310b42176c
4cb9a8daedda92b1b6712f6106638a04ce4555a9c015606b69e372b52a4ba056
4fc81a828aa2d98d7cccce02a15111462d5236a6505eef69991a350cb6853738
```

A compiler dependency scan of the installed headers confirms that `cuda.h`
has no additional SDK include in the selected C mode. `cublasLt.h` reaches
`cublas_api.h`, runtime/driver types, `crt/host_defines.h`, numeric headers,
and `nv/target` plus `nv/detail/*`. Thus copying just `cublasLt.h` is insufficient.
CCCL's directory layout must be preserved and its include roots supplied.
Verify where the selected archive places `cuda.h`; do not add the separate
driver-stub package speculatively.

The [CCCL license](https://github.com/NVIDIA/cccl/blob/main/LICENSE) contains
separate Apache/LLVM-exception, BSD and other component notices. The
[NVTX license](https://github.com/NVIDIA/NVTX/blob/release-v3/LICENSE.txt)
is Apache-2.0 with LLVM exceptions; NVTX can be pinned directly from upstream.

### Hosting terms and package lifecycle

[Anaconda.org terms](https://www.anaconda.com/legal/terms/anaconda-org), section 2,
exempt third-party channels from Anaconda-maintained-channel payment restrictions.
Hosting terms still apply, and section 4 preserves each package author's license.
Extracting a `.conda` archive without Conda does not bypass either layer.

The [NVIDIA channel migration notice](https://www.anaconda.com/guides/nvidia-channel-migration)
says CUDA updates on the standalone channel stopped after August 7, 2026;
existing packages remain available, while new CUDA releases continue through
`main` and `conda-forge`. These pins are candidates for a qualified profile,
not a promise that future releases will use the same channel.
Never silently switch to `main`/`defaults`, introduce a paid repository, or
operate a public mirror/proxy as part of version fallback. Direct NVIDIA
archives avoid that additional hosting choice, while retaining vendor terms.

## AMD: headers, runtime closure and notices

For package-based SDK installations, header owners include `hip-dev`,
`hipblaslt-dev` and `hipblas-common-dev`. Prefer complete official development
packages over collecting individual source files: export/version headers are
generated and the AMD HIP detail tree is needed. The hipBLASLt headers also
require configured system C++ headers and a C++17-capable parser, separately
from the downloaded AMD include tree.

[ROCm's versioned license documentation](https://rocm.docs.amd.com/en/docs-7.2.4/about/license.html)
explicitly assigns licenses per component and warns about additional third-party
terms. The top-level documentation repository's MIT license is not a blanket
license for all SDK files.

| Component | Inspected license/provenance |
|---|---|
| HIP and CLR headers | MIT; retain the matching public and AMD implementation trees. |
| hipBLASLt and hipBLAS-common | MIT, with each package's complete notice payload. |
| rocRoller | [MIT](https://github.com/ROCm/rocRoller/blob/develop_deprecated/LICENSE.md). |
| Legacy ROCtracer ROCTX | [MIT](https://github.com/ROCm/roctracer/blob/amd-staging_deprecated/LICENSE); distinct from SDK ROCTX. |
| ROCprofiler-register | [MIT](https://github.com/ROCm/rocprofiler-register/blob/amd-staging_deprecated/LICENSE). |
| ROCprofiler-SDK / SDK ROCTX | [MIT](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.2.4/license.html). |
| HSA runtime | [University of Illinois/NCSA](https://github.com/ROCm/ROCR-Runtime/blob/amd-staging_deprecated/LICENSE.txt). |
| OCML/OCKL/configuration bitcode | [University of Illinois/NCSA](https://github.com/ROCm/llvm-project/blob/amd-staging/amd/device-libs/LICENSE.TXT). Retain notices with distributed bitcode and linked artifacts. |
| COMGR | Installed `/opt/rocm/share/doc/amd_comgr/LICENSE.txt` declares Apache-2.0 with LLVM exceptions and retains a legacy NCSA section, matching the [upstream structure](https://github.com/ROCm/llvm-project/blob/amd-staging/amd/comgr/LICENSE.txt). Do not use the component table's shorter NCSA label alone. |

Actual installed ELF dependency inspection establishes this runtime chain:

| Library | Observed dependencies |
|---|---|
| hipBLASLt | Legacy ROCTX, rocRoller and HIP |
| rocRoller | COMGR and HIP |
| HIP | Profiler-register and the HSA runtime |
| HSA runtime | ELF, DRM/AMDGPU, NUMA and system C/C++ libraries |

This list explains why two downloaded `.so` files are insufficient. A runtime
profile must also include matching GPU kernel/data resources and account for
libraries opened later with `dlopen`. ELF `DT_NEEDED` cannot identify every
statically incorporated component or runtime-loaded resource.

AMD's [TheRock artifact installation](https://github.com/ROCm/TheRock/blob/main/docs/development/installing_artifacts.md)
and [Python packaging design](https://github.com/ROCm/TheRock/blob/main/docs/packaging/python_packaging.md)
describe component and GPU-family selection. They are promising acquisition
backends. AMD explicitly documents [Core SDK 7.14.1 API/ABI compatibility with
legacy ROCm 7.2](https://rocm.docs.amd.com/en/docs-7.14.1/about/transition-guide-TheRock.html#paths-and-linking).
The built-in managed profile selects Core SDK 7.14.1. Its selected archive,
headers and GPU resources form one compatibility profile; other releases and
GPU families require their own ABI and runtime checks.

## Build tools and system libraries

The selected ABI path removes manual CUDA/ROCm header installation for the
covered host APIs. Managed acquisition also supplies headers for
the opt-in generated path. Neither change removes the Rust nightly, LLVM 23
development, libclang and C++20
requirements of intrinsic generation and AMD artifact building.
These can have a separate pinned toolchain bootstrap, with their own notices
and OS/ABI constraints. They should not be hidden inside a header feature.

Keep host GPU drivers, glibc, libstdc++, libgcc, NUMA,
ELF and DRM libraries as platform prerequisites initially. These are not all
MIT/Apache: examples include LGPL libraries and GNU runtime libraries with
exceptions. Such dependencies do not automatically relicense Clumsy's own
source, but redistribution has its own conditions. Dynamic linking alone does
not discharge every notice, source or relinking obligation. See the
[GCC runtime license](https://gcc.gnu.org/onlinedocs/libstdc++/manual/license.html),
[LGPL 2.1](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html), and
[LGPLv3](https://www.gnu.org/licenses/lgpl-3.0.html).

The installed DRM/AMDGPU package copyright files contain multiple MIT/X11-style
notices. Their complete package contents have not been qualified for a bundled
runtime; keeping these libraries as platform prerequisites avoids claiming an
unperformed distribution audit.

## Shared-library acquisition and source licensing

Downloading the required `.so` files into an application's dependency cache can
coexist with Clumsy's MIT/Apache source license. The downloaded binaries retain
their own licenses. Shipping those files in a Clumsy release is redistribution
and needs a separate, component-specific qualification.

NVIDIA's [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) Attachment A
lists `libcudart.so` and `libcublasLt.so`, with the documented filename
variations. Sections 1.1.1–1.1.2 and the Linux/FreeBSD supplement impose
conditions on redistribution; preserving a LICENSE file alone is not the whole
obligation. Retain the exact selected archive's license and third-party notices.
The driver-library row also lists `libcuda.so`; keeping the system driver external
is a deployment policy, not a claim that every redistribution is prohibited.
A userspace driver `.so` alone does not install a working GPU driver. NVIDIA's
[forward-compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)
restricts compatibility packages to documented device/driver combinations.

AMD's component licenses permit many runtime components under MIT or other
permissive terms, but HIP/hipBLASLt do not make every transitive dependency MIT.
The component and ELF inventory above remains necessary. A useful runtime
profile must include required kernel/data resources and later-loaded libraries,
not merely the two top-level shared objects. Host drivers and system libraries
remain explicit prerequisites in the initial design.

Use a separately selected acquisition operation for headers, runtimes and build
tools. It can download matching headers and libraries together when requested,
without coupling their acquisition to Cargo's ABI-selection feature.

## Acquisition contract

The crate's [ABI provenance and notice bundle](../clumsy-gpu-driver/THIRD_PARTY_NOTICES.md)
covers the selected declaration sources. Optional acquisition separately retains
the actual downloaded archives and their notices. Attribution must use that
archive's own contents, rather than treating this source index as a complete
runtime-package notice manifest.

### Feature and version interface

`vendor-library` implements matched header/runtime acquisition;
`vendor-header` independently selects binding generation.
Existing backend and component features determine what the resolver acquires.

| Additional features | Acquisition | Rust declarations |
|---|---|---|
| Neither | Installed libraries / explicitly provisioned SDK | Selected ABI; cuBLASLt generated from that SDK |
| `vendor-header` | Explicitly provisioned SDK; no download | Generate from that SDK |
| `vendor-library` | Matching headers, userspace libraries, dependencies and GPU resources | Selected ABI; cuBLASLt generated from the bundle's header |
| Both | Same matching bundle | Generate from its headers |

Neither new selection enables CUDA, HIP, vendor GEMM, profiling or compiler
tools by itself. `vendor-library` does not imply bindgen/libclang.
The NVTX bridge's header requirement remains separate.

| Environment variable | Meaning |
|---|---|
| `CLUMSY_CUDA_VERSION` | Exact Toolkit release label; resolve its distinct component versions. |
| `CLUMSY_ROCM_VERSION` | Exact ROCm release/profile label. |
| `CLUMSY_ROCM_ARCH` / `CLUMSY_ROCM_SHA256` | Explicit AMD GPU family and digest override for another archive. |
| `CLUMSY_VENDOR_MANIFEST` | Local declarative acquisition manifest: URLs or local archives, SHA256, layout, dependencies, resources and notices. |
| `CLUMSY_VENDOR_CACHE` | Optional verified-cache location. |
| `CLUMSY_VENDOR_OFFLINE` | Require cached or explicit local archives; no network fallback. |
| `CLUMSY_VENDOR_ACCEPT_LICENSES` | Explicit permission for downloads under the selected vendor terms. |
| `CLUMSY_VENDOR_ROOT` | Relocate matching artifact and bundle directories at runtime. |

Keep `CUDA_HOME` / `ROCM_HOME` and their existing aliases for externally
provisioned installations, and exact `CLUMSY_*_LIBRARY` overrides for runtime
selection. Version selectors apply to managed acquisition. An explicit SDK root
and a managed version/manifest selection produce a clear conflict, not a mixed
bundle. An external manifest must identify the selected versions; conflicting
version overrides must be rejected. The manifest is data, not a shell script.

Use pinned defaults, never implicit `latest`. NVIDIA's [per-release redistribution
manifest](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#parsing-redistrib-json)
provides component versions, platform URLs and hashes, so a generic reader can
resolve additional releases while that schema remains supported. AMD's package
names, layouts and GPU resources belong in a release profile. An external
manifest lets users update those facts or use a mirror without a Clumsy release.
Persist the resolved component set and hashes, not just the requested version.
Track all selectors with Cargo's environment/file change notifications.

Resolve one SDK record per backend with release, target, include roots, exact
runtime paths, dependency/resource directories and receipt. Both header
generation and managed runtime lookup must use that record. The current
installed-SDK path resolves headers and runtime libraries separately: a root
variable is strict for headers, without one the header search and the runtime
lookup each walk their own list of roots. Simply appending a cache directory
would preserve that mismatch.
When a managed component fails to load, report that component instead of silently
switching to another installed release. Exact library overrides remain explicit
and must be identified as overrides rather than receipt-qualified payloads.

Deployment must support relocating the matching bundle through an explicit root
and relative component paths, rather than depending only on an absolute build
cache path. Preserve relative library/resource layout and qualify transitive
loading: opening one `.so` by absolute path does not resolve every dependency.
GPU target selection must be explicit or come from the existing build target;
cross-builds cannot assume that the build host's GPU is the deployment target.

The compatibility promise is acquisition without a crate update when the
consumed ABI/API remains compatible. Do not reject a release solely because its
number is absent from a compiled list. Conversely, a manifest or version override
cannot repair missing symbols or changed wrapper assumptions. `vendor-header`
can regenerate declarations when the source API still matches; it cannot enable
its optional Cargo dependency after feature resolution or adapt arbitrary APIs.
Preserve exact versioned symbols and structure/resource contracts, including
CUDA's [per-function ABI rules](https://docs.nvidia.com/cuda/cuda-driver-api/version-mixing-rules.html).
The selected CUDA table has such adapters for the two symbols an older driver
lacks: `cuEventElapsedTime_v2` falls back to `cuEventElapsedTime`, and without
`cuFuncGetParamInfo` the kernel parameter check is skipped. Every other selected
symbol is required, as is HIP's `hipGetDevicePropertiesR0600`. Supporting an older
API without one of those needs its own explicit capability/fallback adapter.

### Acquisition and qualification

1. Acquire only the enabled backend/component profiles. `vendor-library` can
   fetch matching headers and userspace runtimes together; `vendor-header` alone
   remains a local binding-generation choice without network access.
2. Resolve one explicit SDK or managed profile, then reuse its verified cache or
   download it when permitted. Keep include and runtime paths as distinct fields
   in the same resolved record.
3. Use a checked-in or explicitly supplied manifest with original URLs, SHA256,
   expected archive members, include roots and retained license paths. Avoid
   a network lookup for "latest" during ordinary Cargo builds.
4. Before automatic acquisition, present applicable vendor and hosting terms
   and record any required acknowledgement. This local acknowledgement
   mechanism uses `CLUMSY_VENDOR_ACCEPT_LICENSES`; Cargo feature unification or
   `--all-features` is not evidence of user acceptance.
5. Provide a prefetch operation and deterministic offline behavior. Lock cache
   population, verify hashes before extraction, reject escaping paths/symlinks,
   skip package scripts, and publish only complete extractions atomically.
6. When `vendor-header` is enabled, generate bindings into `OUT_DIR` using the
   resolved include roots. Otherwise retain the selected ABI, except for
   cuBLASLt, which is generated the same way in every build. Preserve original
   notices, including those in nested dependencies.
7. Give optional runtime libraries, device bitcode and build tools separate
   profiles. Do not install drivers or modify the system library search path
   as an incidental Cargo build side effect.

For every acquired archive, write a receipt containing the component, exact
version, platform/architecture, acquisition profile and its manifest digest and
provenance and requested source URLs,
archive SHA256 and verification result, and the extracted file inventory or its
content-manifest hash. Include each retained notice's original archive path and
SHA256, the applicable license identifier or vendor-specific license reference,
vendor/hosting terms, any required acknowledgement, and modification status.
Keep ABI validation and redistribution qualification as separate status fields.

Copy original LICENSE/NOTICE/copyright/third-party files byte-for-byte into a
component-specific directory alongside the payload. Do not mark a cache entry
complete until these files and its receipt exist. A release bundling payloads
must carry the relevant notice directory and a manifest of what was actually
shipped. A package metadata license label or a link to today's vendor webpage
does not replace the selected archive's notice payload.

Package qualification uses only the acquired include trees, generated-ABI
comparison and CUDA/HIP runtime tests. The built-in NVIDIA profile is CUDA
13.3.1. The AMD profile is the complete ROCm 7.14.1 `gfx120X-all` tarball, whose
SHA256 was measured from the official HTTPS acquisition and pinned by Clumsy;
it is not described as an AMD-published or signed checksum. Acquisition keeps
ABI validation and redistribution qualification separate.
