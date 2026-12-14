# CudaForge attribution and licensing

This directory contains a modified CudaForge package. It uses version `0.1.6`
to satisfy the workspace-root development patch for the published dependency,
but is not the unmodified upstream release and has publishing disabled.
The patch does not propagate to downstream workspaces.

- Upstream author, as declared in its package manifest: **Guoqing Bao**.
- Upstream repository: [guoqingbao/cudaforge](https://github.com/guoqingbao/cudaforge).
- Upstream declared license: **MIT OR Apache-2.0**.
- License texts supplied here: [MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE).

## Vendoring source

This fork was imported from Cargo's registry source cache for the
[published `cudaforge 0.1.6` archive](https://static.crates.io/crates/cudaforge/cudaforge-0.1.6.crate).
The package declares that version, author and license in `Cargo.toml.orig`. Its
`.cargo_vcs_info.json` identifies the imported upstream base as Git revision
[`903f226b64b737a23610df361ec6371aaebdfd0d`](https://github.com/guoqingbao/cudaforge/tree/903f226b64b737a23610df361ec6371aaebdfd0d).

The published `0.1.6` archive contains no standalone license/notice files or
copyright statements. The license files supplied here contain the standard
texts corresponding to its declared SPDX expression; they are not represented
as recovered upstream files. No unverified copyright year or holder notice has
been added.

Retain this attribution and the applicable license texts with redistributions
of this vendored package. Its upstream source is not relicensed merely by being
included in Clumsy.
