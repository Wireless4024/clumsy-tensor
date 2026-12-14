# Licensing and Zstandard adaptations

The source-package expression is `(MIT OR Apache-2.0) AND BSD-3-Clause`.
Original Clumsy code is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE). The Zstandard adaptations use upstream's
BSD-3-Clause option. The package retains the complete
Meta Platforms copyright notice, BSD redistribution conditions and disclaimer
in [LICENSE-ZSTD](LICENSE-ZSTD).

## Adapted source

Parts of the encoder are modified Rust adaptations of Zstandard's reference
implementation, including its FSE entropy coder. The exact historical donor
revision was not recorded. The source mapping below was checked against
[Zstandard v1.5.7](https://github.com/facebook/zstd/tree/v1.5.7), the version
resolved by the interoperability-test dependency. This is a verified comparison
version, not a claim that v1.5.7 was the original donor or that Clumsy produces
identical compressed bytes.

The linked upstream file headers offer BSD-style or GPLv2 licensing, at the
recipient's option. These adaptations select the BSD-3-Clause option; the full
text from upstream's [LICENSE](https://github.com/facebook/zstd/blob/v1.5.7/LICENSE)
is retained in `LICENSE-ZSTD`.

All local paths below are relative to this package.

| Local owner | Upstream v1.5.7 source and correspondence |
| --- | --- |
| [src/zstd/bits.rs](src/zstd/bits.rs), `Writer` | [lib/common/bitstream.h](https://github.com/facebook/zstd/blob/v1.5.7/lib/common/bitstream.h): `BIT_initCStream`, `BIT_addBits`, `BIT_flushBits`, `BIT_closeCStream`; full-container writes, bounded cursor and overflow detection at close. |
| [src/zstd/fse.rs](src/zstd/fse.rs), `Encoder` and `State` | [lib/compress/fse_compress.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/fse_compress.c): `FSE_buildCTable_wksp`, `FSE_buildCTable_rle`; [lib/common/fse.h](https://github.com/facebook/zstd/blob/v1.5.7/lib/common/fse.h): `FSE_initCState2`, `FSE_encodeSymbol`, `FSE_flushCState`. |
| `src/zstd/fse.rs`, normalization, headers and two-state compression | `lib/compress/fse_compress.c`: `FSE_optimalTableLog`, `FSE_normalizeCount`, `FSE_normalizeM2`, `FSE_writeNCount_generic`, `FSE_compress_usingCTable_generic`; includes the rounding-threshold table, two-stage redistribution and state-interleaving order. |
| [src/zstd/huffman.rs](src/zstd/huffman.rs), `compress_weights` and `Code::write_weights` | [lib/compress/huf_compress.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/huf_compress.c): `HUF_compressWeights`, `HUF_writeCTable_wksp`; weight histogram special cases, FSE normalization and compressed-versus-direct weight selection. |
| [src/zstd/sequences.rs](src/zstd/sequences.rs), cost table, estimates and `choose` | [lib/compress/zstd_compress_sequences.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/zstd_compress_sequences.c): `kInverseProbabilityLog256`, `ZSTD_entropyCost`, `ZSTD_crossEntropyCost`, `ZSTD_NCountCost`, `ZSTD_selectEncodingType`, `ZSTD_buildCTable`; retains the cost table and small-sequence/low-probability heuristics. |
| [src/zstd/optimal.rs](src/zstd/optimal.rs), `weight`, `Prices` and `parse` | [lib/compress/zstd_opt.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/zstd_opt.c): `ZSTD_fracWeight`, `ZSTD_rescaleFreqs`, `ZSTD_scaleStats`, `ZSTD_rawLiteralsCost`, `ZSTD_litLengthPrice`, `ZSTD_getMatchPrice`, `ZSTD_updateStats`, `ZSTD_compressBlock_opt_generic`; adaptive prices, initial frequencies, match penalty and path search. |
| [src/zstd/block.rs](src/zstd/block.rs), sequence bitstream and short-table fallback | `lib/compress/zstd_compress_sequences.c`: `ZSTD_encodeSequences_body`; [lib/compress/zstd_compress.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/zstd_compress.c): `ZSTD_buildSequencesStatistics`, `ZSTD_entropyCompressSeqStore_internal`; state/extra-bit order, flush thresholds and the compatibility fallback for decoders through v1.3.4. |

## Local changes and format references

- **Memory and tables:** Clumsy's memory accessors, byte stores and fixed-size
  Rust tables replace C pointers, packed table allocations and caller-managed
  workspaces. Predefined FSE tables are built at compile time. The bit writer
  uses a fixed 64-bit container, and two-state FSE encoding uses its four-symbol
  loop without the upstream 32-bit and unchecked-flush variants.
- **FSE normalization:** The two-stage method and rounding thresholds are
  retained. Table-log selection uses saturating subtraction for tiny inputs;
  table construction uses the ordinary spreading loop without v1.5.7's bulk
  no-low-probability optimization. Local failure results use `bool` or `Option`.
- **Huffman coding:** Local tree construction uses ascending insertion sorting
  and separate arrays. Length limiting repeatedly halves nonzero frequencies
  and rebuilds the tree until it fits, instead of `HUF_setMaxHeight`'s rank
  rebalancing. Literal encoding uses the shared single-container bit writer.
- **Sequence tables:** Each block chooses predefined, repeated-symbol or new
  compressed tables from its own counts. It does not carry the upstream
  previous-block table-reuse mode or strategy-specific selection paths. The
  final table log is chosen after discounting the final symbol's count, while
  upstream `ZSTD_buildCTable` chooses it before that discount.
- **Parsing and execution:** The optimal parser consumes Clumsy's
  [match candidates](src/lz.rs) and shares search and pricing work across a CTA.
  Each block initializes its own statistics; optional further passes reuse
  that block's statistics. Upstream also has first-block warm-up parsing, while
  Clumsy applies its pass setting to each block. The resident frame pipeline in
  [src/zstd/frame.rs](src/zstd/frame.rs) uses Clumsy's grid barriers, device
  cursor, ring buffer and shared CPU/GPU execution infrastructure.

The lazy parser's repeat-offset gain heuristic in `src/zstd/block.rs`
corresponds to `ZSTD_compressBlock_lazy_generic` in
[lib/compress/zstd_lazy.c](https://github.com/facebook/zstd/blob/v1.5.7/lib/compress/zstd_lazy.c).
The nearest-occurrence three-byte tier in `src/lz.rs` follows the short-prefix
heuristic in `ZSTD_insertBtAndGetAllMatches` (`lib/compress/zstd_opt.c`);
Clumsy's sorted-bucket match finder has its own implementation.

## Related algorithms and format choices

The predefined distributions, extra-bit widths, repeat-offset rules, Huffman
weight representation and frame layout also implement the
[Zstandard format](https://github.com/facebook/zstd/blob/v1.5.7/doc/zstd_compression_format.md).
Their agreement alone does not establish a source adaptation.

The frame-header writer in `src/zstd/frame.rs`, and `frame_header` in the host
package's
[src/zstd.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-misc/src/zstd.rs),
use the same content-size selection policy as `ZSTD_writeFrameHeader` in
`lib/compress/zstd_compress.c`. This includes choosing an eight-byte size field
at `2^32 - 1`, even though the format permits four bytes for that value. The
local writers omit dictionary fields and integrate with Clumsy's host buffers
and resident-frame state. This records a shared implementation policy without
establishing its historical source revision.

The content checksum uses Yann Collet's XXH64 algorithm with seed zero and emits
the low 32 bits, as required by the format. Its constants and mixing steps
correspond to `XXH64_round`, `XXH64_mergeRound`, `XXH64_finalize` and the
streaming helpers in
[lib/common/xxhash.h](https://github.com/facebook/zstd/blob/v1.5.7/lib/common/xxhash.h).
The host uses Rust slices; the device path stages stripes in shared memory and
stores unfinished stripes in the frame cursor. Matching the required equations
alone does not establish copied xxHash source. The compared bundled header
credits Yann Collet and Meta Platforms and offers the same BSD/GPLv2 choice;
this inventory does not infer a source import or borrow a license from a
different standalone xxHash release.

## Interoperability validation

The `clumsy-misc` interoperability tests decode produced frames with the Rust
`zstd` crate (`0.13.5`) and compare the decoded bytes with the original input.
The recorded dependency resolution uses `zstd-sys 2.1.3+zstd.1.5.7`, identifying
Zstandard 1.5.7 as the validation reference. An installed `zstd` command is an
additional optional decoder. Successful decoding validates the format and
recovered bytes, not the historical source revision or compressed-output identity.

## Retained notices and redistribution

Preserve the copyright notices, conditions and disclaimers with source
redistributions and reproduce them in documentation or other accompanying
materials for binaries. In particular, downstream applications embedding these
device images, including `clumsy-misc`, must retain the applicable BSD notices.
A convenient notice bundle is this document, `LICENSE-ZSTD`, `LICENSE-MIT` and
`LICENSE-APACHE`. Dependencies and linked device libraries retain their own
terms; this inventory does not cover an entire linked application.
