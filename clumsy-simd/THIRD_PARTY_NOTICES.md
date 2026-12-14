# SIMD dependency attribution

The adapter source is original Clumsy code under `MIT OR Apache-2.0`. It calls
public dependency APIs without copying their implementations.

- `simdutf8 0.1.5`, from [rusticstuff/simdutf8](https://github.com/rusticstuff/simdutf8),
  is licensed under `MIT OR Apache-2.0`.
- `memchr 2.8.3`, from [BurntSushi/memchr](https://github.com/BurntSushi/memchr),
  is licensed under `Unlicense OR MIT`.

Binary distributions must retain the applicable license and attribution notices
for dependencies they include. Clumsy's license does not replace those terms.
The workspace uses published registry packages without a local source fork.

## Upstream implementation note

`simdutf8 0.1.5` has an open AVX2 prefetch-pointer issue:
[upstream #129](https://github.com/rusticstuff/simdutf8/issues/129). The report
identifies out-of-allocation pointer arithmetic in the prefetch address, even
though the prefetched address is not loaded normally. This affects the host SIMD
path, not only Miri. This package does not patch that implementation. Its scalar
and Miri paths bypass SIMD calls made through this helper; unrelated dependencies
retain their own validator selection. Follow the upstream release for a fix.
