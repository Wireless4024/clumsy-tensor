# LLVM Bitcode Linker
The LLVM bitcode linker can be used to link targets without any dependency on system libraries.
The code will be linked in llvm-bc before compiling to native code. For some of these targets
(e.g. ptx) there does not exist a sensible way to link the native format at all. A bitcode linker
is required to link code compiled for such targets.

<!-- Local documentation added for Clumsy's Tensor. -->

## Clumsy's Tensor Windows response-file workaround

This optional copy adds response-file decoding before the upstream CLI parser.
Rust's Windows NVPTX linker driver switches to a response file for moderately
long argument lists, while the corresponding upstream tool did not expand it.
The link, optimization and PTX-generation pipeline in src/linker.rs is unchanged.

The decoder follows rustc's Llbc producer: UTF-8 without a BOM, one argument per
LF-terminated line, with backslashes and ASCII spaces backslash-escaped. Quotes,
tabs and empty arguments are literal. Response-file contents are already
serialized arguments; a leading @ inside them remains an ordinary argument.
Direct process arguments retain their OS-native representation.

This grammar is specific to rustc's response files. It is not the Windows CRT
response grammar or a shell command string. Unreadable files, invalid UTF-8 and
malformed escapes report the file and, for escape errors, its line number.

From this package directory, build with `cargo build --release --locked`, or
install with `cargo install --locked --path . --root F:\SDK\clumsy-bitcode-linker`.
For integrated Cargo configuration, see the Windows setup guide at
`docs/src/getting-started/windows.md` in the
[Clumsy's Tensor repository](https://github.com/Wireless4024/clumsy-tensor).
The optional tool uses its own workspace and lockfile; it is not part of
ordinary Tensor dependency resolution.
Build it with the same nightly used for the device code. The downstream
llvm-link, opt and llc executables must come from that nightly's llvm-tools
component; no LLVM tools are bundled here.

The verified boundary is large exported-symbol lists: the existing optimizer
already receives symbols through a file. The upstream llvm-link subprocess
still receives input paths as ordinary arguments. Extremely large input-path
lists are a separate, unqualified limit.

Source provenance, local modifications and licensing are recorded in
[UPSTREAM.md](UPSTREAM.md).
