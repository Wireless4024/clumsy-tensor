# clumsy-simd

Shared SIMD utilities for Clumsy's workspace crates. The `utf8` module provides
UTF-8 conversions; valid host input uses
`simdutf8`; the public APIs retain the standard library's error types, borrowing,
owned allocations, and lossy replacement behavior.

| API | Contract |
| --- | --- |
| `utf8::from_utf8(&[u8])` | Borrows validated text; returns `core::str::Utf8Error` with the standard position and error length. |
| `utf8::from_utf8_owned(Vec<u8>)` | Preserves the vector allocation and capacity; an error retains its original bytes in `FromUtf8Error`. |
| `utf8::from_utf8_lossy(&[u8])` | Borrows valid input and uses the standard replacement rules for malformed sequences. |

The `memchr` module supplies allocation-free byte searches backed by `memchr`:

| API | Contract |
| --- | --- |
| `memchr::memchr`, `memchr::memrchr` | First or last position of one byte; arguments are `(needle, haystack)`. |
| `memchr::memchr2`, `memchr::memrchr2` | First or last position of either byte; arguments are `(first, second, haystack)`. |
| `memchr::memchr3`, `memchr::memrchr3` | First or last position of any of three bytes; arguments are `(first, second, third, haystack)`. |
| `memchr::count` | Number of occurrences of one byte, with no intermediate collection. |
| `memchr::memmem::find`, `memchr::memmem::rfind` | First or last substring position; arguments are `(haystack, needle)`. Empty needles match at zero or at the end, respectively. |

All search positions are byte offsets and input need not be UTF-8. The loader
uses these searches for newline discovery and physical line numbering. This is
a focused search surface, not a re-export of every upstream iterator/finder type.

The default `simd` feature enables host acceleration for both modules. `alloc`
enables the owned and lossy UTF-8 APIs. `std` includes `alloc` and enables the
dependencies' host CPU detection;
this wrapper itself remains `no_std`. Without `std`, SIMD selection uses the
target's compile-time CPU features. Unsupported CPUs use the dependency's scalar
fallback. Inputs shorter than a SIMD block need not be faster.

## Scalar execution and Miri

Miri automatically takes the standard scalar path through `cfg(miri)`. GPU
targets (`nvptx64` and `amdgpu`) also use that path and have no
`simdutf8` or `memchr` dependency. No caller needs a separate conditional operation.

To use the helper without SIMD in a standalone consumer, disable its default
features and enable only the allocation/runtime support you need:

```toml
clumsy-simd = { version = "0.1.0", default-features = false, features = ["std"] }
```

Cargo features are additive: another dependency can enable `simd` in an ordinary
build. The Miri and GPU fallbacks apply even when that feature is enabled. This
choice governs calls through this helper; dependencies that call `simdutf8` or
`memchr` directly retain their own behavior. Disabling those dependencies' `std`
feature alone does not disable their compile-time SIMD implementations.

Invalid host input is validated again by the standard conversion to preserve
diagnostics and replacement grouping. This can be slower on malformed input,
especially when an error occurs near the start of a large buffer. The adapter
does not promise a speedup for every input.

Scalar byte search uses slice iterators. Scalar substring search checks successive
windows, taking up to `haystack.len() * needle.len()` comparisons. SIMD builds use
the upstream substring search algorithms; the scalar fallback does not promise
their linear worst-case complexity.

## Checks

```sh
cargo test -p clumsy-simd --all-features
cargo test -p clumsy-simd --no-default-features --features std
cargo check -p clumsy-simd --no-default-features
cargo miri test -p clumsy-simd --all-features
```

Miri requires the toolchain's Miri component. Tests use the standard library as
an independent oracle for malformed UTF-8, SIMD-block boundaries, unaligned
slices, allocation preservation, and lossy decoding. A scalar Miri run does not
validate the dependency's SIMD implementation.

The workspace uses published `simdutf8` and `memchr` dependencies. See
[dependency attribution](THIRD_PARTY_NOTICES.md) for licenses and the upstream
AVX2 prefetch issue in `simdutf8 0.1.5`. The Miri fallback bypasses SIMD calls
through this helper; it does not correct the host dependency implementation.
