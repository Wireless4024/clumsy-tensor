# Managed vendor libraries

`vendor-library` optionally acquires matching SDK headers, userspace libraries,
dependencies and GPU resources. `vendor-header` independently selects generated
bindings. The default selected-ABI path does not acquire a package or require
bindgen/libclang.

Start with the [usage and maintenance guide](../clumsy-vendor/README.md) for
build commands, environment variables, manifest fields, prefetch and deployment.
The [component and licensing guide](vendor-dependencies.md) records original
vendor references and the dependency boundary.

## Package selection and compatibility

Built-in acquisition profiles target Linux x86-64. NVIDIA packages use exact
Toolkit release labels and the component versions in NVIDIA's redistribution
manifest. AMD acquisition requires an explicit GPU-family selection and retains
the complete SDK dependency/resource layout.

An explicit CUDA/ROCm SDK root bypasses acquisition. Combining that root with a
managed version or manifest selector is an error. Exact runtime library overrides
remain available. A managed runtime does not install a GPU driver or replace
the LLVM/assembler setup for building Clumsy kernels.
CUDA uses the system driver library, never a toolkit stub.

There is no implicit `latest`. Exact release overrides or an external manifest
can describe another release, local archives, mirrors, layouts and dependency
sets. A compatible package need not wait for a Clumsy release, but missing
symbols, changed structures or incompatible wrapper assumptions need code changes.
Generating bindings cannot repair arbitrary runtime incompatibility.

## Acquisition and licensing

Clumsy's acquisition code is `MIT OR Apache-2.0`. Downloaded payloads retain their
original licenses and EULAs; Clumsy's source license does not replace those terms.
`CLUMSY_VENDOR_ACCEPT_LICENSES=1` explicitly permits network acquisition under
the selected terms. Feature unification or `--all-features` alone does not grant
that permission, and the setting does not establish redistribution rights.

The helper preserves complete archive contents and additionally retains recognized
license, copyright, EULA and third-party notice files with their original paths.
Vendor binaries and generated receipts remain in the build cache, outside
Clumsy's source distribution.

NVIDIA archive hashes come from its official release manifest. The pinned AMD
digest comes from Clumsy's acquisition of the official HTTPS archive; it is not
an AMD-published checksum or signature. Other AMD releases/families require an
explicit digest or complete manifest. Keep acquisition provenance, native ABI
validation and redistribution eligibility as separate claims.

An application redistributing vendor payloads must carry their required notices
and satisfy the selected packages' own terms. A package license label or link
to a current vendor webpage does not replace the archive's notice material.

## Cache, offline use and relocation

Population uses a filesystem lock, streamed downloads with archive verification,
private temporary directories and publication by rename. Extraction rejects
escaping, dangling or cyclic links, unsupported entry types and duplicate entries.
Package installation scripts are not executed, and acquisition does not modify
drivers or the system library search path.

A cache entry becomes ready only after extraction, inventory and notice retention
succeed. Reuse checks receipts, retained notices and selected files; it does not
rehash every extracted payload byte on each Cargo invocation. Treat the cache as
user-owned immutable build data. A damaged entry is reported with its path and
can be reconstructed from the verified archive.

Prefetch before using `CLUMSY_VENDOR_OFFLINE=1`. A missing offline artifact reports
the underlying cache miss instead of selecting an unrelated installed SDK.
Cargo's lockfile does not replace the vendor manifest and receipt.

For relocation, preserve the selected `artifacts/` and matching `bundles/`
directories, including payloads, notices, inventories and receipts. Set
`CLUMSY_VENDOR_ROOT` before first GPU use. Recorded library paths and vendor
resource relationships remain intact; a missing managed bundle does not silently
switch to another SDK. The platform loader can still honor conflicting
`LD_LIBRARY_PATH` settings or already loaded libraries.
