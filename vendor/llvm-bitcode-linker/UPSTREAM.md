# Upstream attribution

This package contains Rust's LLVM bitcode linker, version 0.0.1, from the
[tool directory in rust-lang/rust](https://github.com/rust-lang/rust/tree/8eb778d04094d3af4b26580cab327e0413eb1e02/src/tools/llvm-bitcode-linker)
at revision 8eb778d04094d3af4b26580cab327e0413eb1e02
(the Rust nightly compiler dated 2026-11-12).

Copyright (c) The Rust Project Contributors. The imported files are licensed
under MIT OR Apache-2.0. Complete license texts are shipped as
[LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

## Imported files

The donor directory's Cargo.toml, README.md, src/lib.rs,
src/linker.rs, src/opt.rs, src/target.rs and
src/bin/llvm-bitcode-linker.rs retain those relative paths here.
The license texts come from the same revision's repository root.
The upstream REUSE.toml assigns MIT OR Apache-2.0 to src/**;
no nested license exception applies to this tool.

## Local changes

- The manifest declares a standalone workspace for the optional local tool build.
- Cargo.lock records the dependencies used for that build.
- README.md adds installation guidance and the supported response-file grammar.
- The CLI expands rustc-generated response files before Clap parsing.
- src/response.rs and its tests are original Clumsy's Tensor additions. They
  decode the documented producer format; no compiler implementation was copied.

The LLVM tools invoked by this package are separate installed components.
This source package does not include LLVM executables, SDK libraries or device
images; their own notices and distribution terms continue to apply.
