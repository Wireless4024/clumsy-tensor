# Clumsy's Vendor Libraries

Clumsy's acquisition code is `MIT OR Apache-2.0`. Downloaded SDK headers,
libraries, tools and notices retain their original licenses and EULAs. They are
stored in the build cache, not included in Clumsy's source distribution.

`vendor-library` is an optional build dependency of `clumsy-gpu-driver`, forwarded
by Tensor, kernels, NN, Transformer and tensor-benchmark. It does not select a
backend. `vendor-header` independently chooses generated bindings; using both
features generates bindings from the acquired headers. The selected ABI remains
the default for CUDA, HIP and hipBLASLt. cuBLASLt bindings are always generated,
from the acquired `cublasLt.h` when this feature supplies it. CUDA profiling
uses NVTX3.

## Normal use

Review the selected vendor terms, then explicitly permit acquisition:

```sh
CLUMSY_VENDOR_ACCEPT_LICENSES=1 \
  cargo build -p clumsy-tensor --no-default-features \
  --features cublaslt,vendor-library

CLUMSY_VENDOR_ACCEPT_LICENSES=1 CLUMSY_ROCM_ARCH=gfx120X-all \
  cargo build -p clumsy-tensor --no-default-features \
  --features hipblaslt,vendor-library
```

`CLUMSY_VENDOR_ACCEPT_LICENSES=1` records the caller's acquisition choice; it is
not legal clearance for redistribution. Cargo feature unification and
`--all-features` alone do not permit network acquisition. Cached payloads and
explicit local archives can be used without a new network acknowledgement.

Explicit `CUDA_HOME` / `ROCM_HOME` roots (and the driver's existing aliases)
bypass acquisition and select that installation consistently. If you want a
managed bundle instead, unset those roots. Combining an explicit SDK root with
a version or manifest selector is an error; the implementation does not guess
which SDK you meant. Exact `CLUMSY_*_LIBRARY` overrides remain runtime choices.

Initial built-in profiles:

| Backend | Release | Payload |
|---|---|---|
| NVIDIA Linux x86-64 | CUDA 13.3.1 | Runtime/type headers, CRT and CCCL; cuBLAS and NVTX archives follow enabled components. |
| AMD Linux x86-64 | ROCm 7.14.1, `gfx120X-all` | Complete official SDK tarball, including dependencies and RX 9070/XT GPU resources. |

The NVIDIA cuBLASLt profile is about 821 MB compressed. The complete selected
CUDA/cuBLAS/NVTX set is 821,014,488 bytes; the AMD tarball is 2,335,973,100
bytes. Archives are shared by SHA256 across feature combinations. The initial
AMD path keeps the monolithic SDK intact instead of reconstructing its dependency
and resource layout. Bundled compilers are not executed or configured.

System GPU drivers and platform libraries remain prerequisites. CUDA still uses
the system `libcuda.so.1`, never a toolkit stub. GPU artifact compilation retains
its separate LLVM/assembler requirements. A managed host runtime does not install
the full Clumsy build toolchain.

## Versions and maintenance without a crate update

| Variable | Contract |
|---|---|
| `CLUMSY_CUDA_VERSION` | Exact Toolkit release label. Additional releases use NVIDIA's redistribution JSON, including distinct component versions. |
| `CLUMSY_ROCM_VERSION` | Exact ROCm release. Default: `7.14.1`. |
| `CLUMSY_ROCM_ARCH` | Required for built-in AMD acquisition, e.g. `gfx120X-all`. Select the deployment GPU family explicitly. |
| `CLUMSY_ROCM_SHA256` | Expected tarball digest for another release/family; optional for the pinned default pair. |
| `CLUMSY_VENDOR_MANIFEST` | Absolute path to a schema-1 JSON manifest. |
| `CLUMSY_VENDOR_CACHE` | Absolute cache root. Default: `clumsy-vendor/` under Cargo's target output tree. |
| `CLUMSY_VENDOR_OFFLINE` | `1` or `true` prohibits network access. `CARGO_NET_OFFLINE=true` is also honored. |
| `CLUMSY_VENDOR_ACCEPT_LICENSES` | `1` or `true` permits downloads under the selected components' terms. |
| `CLUMSY_VENDOR_ROOT` | Absolute runtime relocation root containing matching `artifacts/` and `bundles/` directories. |

NVIDIA default hashes come from its official release manifest. AMD's published
tarball index has no checksum; the default digest was measured from the official
HTTPS acquisition and pinned by Clumsy. This is recorded as Clumsy provenance,
not an AMD signature or published checksum. Another AMD version/family needs an
explicit digest or a complete manifest. There is no implicit `latest`.

An unchanged consumed API/ABI can use a new package without a Clumsy release.
Changed URLs, mirrors, archive layouts and dependency sets can be described by
the external manifest. Missing APIs, changed structures or incompatible wrapper
assumptions still need an adapter. `vendor-header` regenerates declarations when
the source API remains usable; it cannot repair arbitrary incompatibility.

## Prefetch, offline builds and relocation

The small acquisition crate also exposes a standalone prefetch command:

```sh
CLUMSY_VENDOR_ACCEPT_LICENSES=1 \
  cargo run --release -p clumsy-vendor -- cuda cublaslt nvtx

CLUMSY_VENDOR_ACCEPT_LICENSES=1 CLUMSY_ROCM_ARCH=gfx120X-all \
  cargo run --release -p clumsy-vendor -- rocm hipblaslt roctx
```

It prints the bundle root, identity and receipt. Each bundle also contains a
complete `manifest.json` that can be reused with `CLUMSY_VENDOR_MANIFEST`. Start
with this generated manifest when adapting a release; no Rust match-arm update
is needed. A combined manifest can contain one CUDA and one ROCm SDK record.

The resolver understands `.tar`, `.tar.gz` and `.tar.xz` archives over HTTPS or
`file:/absolute/path`. Every archive needs its exact SHA256, component version,
license label and terms references. Archive-relative `include_dirs`, component
`header` and `library` locations select the payload. An external profile declares
the complete archive/dependency/resource set; the helper does not infer that set
from a top-level `.so`. `"schema": 1` and unknown-field checks catch typos.

After prefetch, use `CLUMSY_VENDOR_OFFLINE=1` for deterministic cached builds.
External files can also be acquired offline through a manifest. Cargo's lockfile
does not replace the vendor manifest and receipt; retain both for reproduction.

For deployment, copy the selected `artifacts/<sha256>/` directories and matching
`bundles/<identity>/` directories together. Keep their payloads, notices,
inventories and receipts. Set `CLUMSY_VENDOR_ROOT` to the new root before first
GPU use. Libraries are loaded from exact recorded paths; failure does not switch
to another installed SDK. Dependencies retain vendor RPATH/resource relationships.
The platform loader still honors its own environment, so avoid conflicting
`LD_LIBRARY_PATH` or preloaded GPU libraries when qualifying a deployment.

## Cache and failure behavior

Population takes a filesystem lock. Downloads are streamed and checked before
extraction. New entries use private temporary directories and are published by
rename only after extraction, inventory and notice retention succeed. Archive
paths, links and entry types are checked; links are created after regular files,
and escaping, dangling or cyclic links are rejected. Package installation
scripts are not run. No system library search path or driver is modified.

Original payload files remain present. Recognized LICENSE, LICENCE, COPYING,
NOTICE, copyright, EULA and third-party notice trees are additionally copied
byte-for-byte into each artifact's `notices/` directory with hashes and original
paths. Archive inventories record file hashes and link targets. Every archive
must contain notice material before it can become ready.

Reuse checks the inventory receipt, retained notice hashes and selected files.
It does not rehash every multi-gigabyte payload on each Cargo invocation. Treat
the cache as user-owned immutable build data. A damaged entry is reported with
its exact path; remove that generated artifact directory to reconstruct it from
the verified archive. Interrupted temporary directories are never treated as
ready. The archive download cap is 16 GiB; extraction is capped at 48 GiB and
500,000 entries per archive.

Acquisition verification, native ABI validation and redistribution qualification
are different claims. Receipts state those limits. If an application ships vendor
payloads, it must retain the selected packages' notices and satisfy their own
redistribution terms. Clumsy's source license does not replace those terms.

## Package limits

The built-in profiles select CUDA 13.3.1 and ROCm 7.14.1. Other package versions
and platforms require their own ABI and runtime checks; see the
[acquisition guide](../tools/vendor-library.md).
