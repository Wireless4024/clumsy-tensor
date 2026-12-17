# Clumsy's Misc: non-tensor compute on the device runtime

`clumsy-misc` is the library of showcases that use clumsy's device runtime without
a tensor; GPU zstd compression is the first. `clumsy-misc-kernels` (this
directory's `kernels/`) holds their device entries. The `clumsy-misc` binary is a
reference command line over the library, so every subcommand is also an example
of the library call behind it.

## How the device code gets there

`clumsy-misc-kernels` is an ordinary `no_std` kernel crate. The host packages its
PTX/HSA images with `ModuleBuilder` and declares `MISC` as a `LazyLock<Module>`
initialized by `include_module!`. This direct descriptor retains independent
CUDA/HIP variants. The helper derives and checks each variant's ABI from its
actual artifacts. It is the same
packaging API available to independent downstream crates; no catalogue edit is
required. See [the artifact builder](../clumsy-kernels/artifact/README.md) and the
[standalone example](../tools/downstream-kernel-example/README.md).

CUDA builds only misc's own artifact: backend features do not compile the built-in
Tensor GPU families. HIP accepts `CLUMSY_AMDGPU_MISC` or this package's `artifacts`
directory, rather than assuming a sibling Clumsy target directory, and the `hip`
build fails when neither holds the image. For example,
from the workspace root after installing the author-side tool:

```sh
clumsy-kernels-artifact amdgpu --manifest-path clumsy-misc/kernels/Cargo.toml \
    --gfx gfx1201 --name misc --out-dir clumsy-misc/artifacts \
    --plugin require
```

These plugin settings preserve the misc kernels' device-local-atomic and maximum
workgroup assumptions. `cargo xtask amdgpu --package clumsy-misc-kernels --test`
also delegates to the shared builder and explicitly supplies the produced image
to its tests. It publishes `target/kernels/images/misc.<gfx>.hsaco`, or directly
to another image store with `--out-dir`. Different processors coexist.

`clumsy_misc::open` uses the ordinary Tensor device constructors, which load modules on first use.
`Device::launch` validates and caches the extension module on the same stream
as Tensor work. `default-features=false` is inherited from the workspace; this
crate does not request built-in Tensor images. Another consumer may enable them
through Cargo feature unification. With `cuda` or `hip`, `clumsy_misc::buffer::Buffer`
holds the device bytes of launches that use no tensor.

## Features

| Feature | Effect |
| --- | --- |
| `zstd` | The zstd pipeline (`clumsy_misc::zstd`), its tests and the `zstd` command. |
| `bpe` | Byte-pair encoding (`clumsy_misc::bpe`), its tests and the `bpe` commands. |
| `cli` | The `clumsy-misc` binary (clap). |
| `cuda`, `hip` | A GPU backend and this extension's artifact, without built-in Tensor GPU images. |
| `vendor-math` | Forwards Tensor's `vendor-math` feature; `cargo xtask amdgpu --vendor-math --test` builds the host suite with it. |

Without a GPU feature the library still builds, and every pipeline runs its
entries on the CPU owner through the same kernel bodies. Device-side calls with
large frames are hazardous on AMD: the block encoder produced corrupt Huffman
streams on gfx1036 while its two biggest functions stayed out of line with
hundreds of register spills, and forcing those two inline fixed it, so after an
AMD build `llvm-readobj --notes` on the published image is where to check the
entry's spill counts and private segment against the previous build. The kernels crate has
no showcase features: the artifact is one module and `cargo xtask amdgpu` builds
it with none, so every entry is always compiled. CPU shared-memory algorithms
keep scratch in caller-owned stack arrays and pass pointers to the shared
bodies. Those bodies are available without the kernels crate's `alloc` feature.

## Commands

```sh
cargo test -p clumsy-misc --features zstd,bpe,cli
cargo test -p clumsy-misc --features zstd,cli,cuda --test zstd -- --include-ignored --test-threads=1
cargo test -p clumsy-misc --features bpe,cuda --test bpe -- --include-ignored
cargo xtask amdgpu --gfx gfx1036 --package clumsy-misc-kernels --test
cargo run -p clumsy-misc --features zstd,cli,cuda -- devices
cargo run -p clumsy-misc --features zstd,cli,cuda -- --device 'cuda(0)' probe
cargo run -p clumsy-misc --features zstd,cli,cuda --release -- --device 'cuda(0)' sort --len 50000000 --bits 32
cargo run -p clumsy-misc --features zstd,cli,cuda -- --device 'cuda(0)' zstd histogram corpus.txt --block-bytes 131072 --kernel shared
cargo run -p clumsy-misc --features zstd,cli,cuda -- --device 'cuda(0)' zstd compress corpus.txt -o corpus.txt.zst --parse optimal --verify
cargo run -p clumsy-misc --features bpe,cli,cuda --release -- --device 'cuda(0)' bpe train corpus.txt --vocab 4096 -o tokenizer.model
cargo run -p clumsy-misc --features bpe,cli,cuda --release -- --device 'cuda(0)' bpe encode corpus.txt --model tokenizer.model -o corpus.tokens
```

Replace `corpus.txt` with an existing input file for the file-based examples.

`--device` (or `CLUMSY_DEVICE`) takes `cpu`, `cuda(N)` or `hip(N)`.

The two full CPU compression and streaming checks are slow, so they are
unregistered: neither `--ignored` nor `--include-ignored` selects them.
[MANUAL_TESTS.md](MANUAL_TESTS.md) names them and links the procedure for
running one by hand.

## sort

`clumsy_misc::sort::sort_pairs` is a stable least-significant-digit radix sort of
`u32` keys carrying `u32` values, four key bits per pass, so a 20-bit hash key costs
five passes. Each pass is three entries over the bodies in `clumsy_compute::sort`
(the data family's descriptors; GPU owners resolve them by name in the misc image,
the CPU owner runs them directly) on one argument record: per-tile digit counts, one exclusive scan of every count in
digit-major order, and the stable scatter; the host alternates two key/value
buffers between passes. Tiles are 4096 pairs handled by 256 work-items, each owning
16 consecutive pairs, with the tile's keys, the per-item counts, their column
scans and the tile's sorted order in `LaunchShared` regions: the keys are staged
with coalesced loads, and the scatter orders the tile in shared memory first so
its writes to each digit's run are coalesced too. The CPU owner visits all
work-items in order within each phase, so the same bodies are the reference.
`clumsy-misc sort --len N --bits B` sorts
pseudo-random pairs on the selected owner, checks the order against the standard
library and reports the time including transfers. The compressor's match finder
sorts (hash, position) pairs with it to form candidate buckets.

## matches

`clumsy_misc::lz::find_matches` gives every position of an input up to three
matches within the window, in tiers of prefix length (`--prefixes`, 3, 4, 8, 16
and 32 bytes by default): in each tier, two entries of the kernels' `lz` module
and the sort hash every position's prefix (`clumsy_lz_hash` writes (hash,
position) pairs), the sort orders them so each bucket lists its positions in
order, and `clumsy_lz_candidates` walks the nearest `depth` bucket members of
every position, skipping a candidate that cannot beat the best by its byte just
past the best length, and keeps the first match met and the last two
improvements on it, so a parser can weigh a short match nearby against longer
ones further back. A longer prefix's buckets are sparser, so the same depth
reaches much further back for the long matches that a 4-byte bucket of a common
word never gets to; each tier's candidates merge with the earlier tiers' into
the matches no other beats on both length and offset. Candidates are compared
no further than a sufficient length (256 by default, libzstd's target at level
19), so a long run or a repeated block costs a position no more than any other;
the block parser extends the match it takes. The 3-byte tier, like libzstd's
`hash3`, takes only the nearest occurrence within 256 KiB, for the three-byte
matches and repeats that the optimal parse prices from `--min-match 3`. Each
tier costs a sort of as many pairs as positions, 5 passes for the 4-byte tier's
20-bit hash and 6 for the 24-bit hashes of the others. The input is one
window-addressed segment of at most 4 GiB; `zstd::compress` feeds it segments.
`clumsy-misc matches <file>` summarizes how much of a file matches, how long
and how far back.

## benchmark

`clumsy-misc/tools/zstd_bench.py` compares compressors on files: nvCOMP's GPU
zstd in its standard-frame mode, libzstd levels with and without long-distance
matching, and clumsy-misc's compressor through its command line once it emits
frames; every output is decoded by libzstd and compared with the input. It needs
a Python environment with `nvidia-nvcomp-cu12` and `zstandard`:

```sh
python3 -m venv target/nvcomp-venv && target/nvcomp-venv/bin/pip install nvidia-nvcomp-cu12 zstandard
target/nvcomp-venv/bin/python clumsy-misc/tools/zstd_bench.py --json target/bench/silesia.json target/corpus/silesia/*
```

## zstd

Stages of the compressor land as kernels and are exposed by `clumsy_misc::zstd`.
`compress` turns an input into one standard zstd frame that libzstd and the
`zstd` command decode: a frame header with the content size and window, then
blocks of up to 128 KiB, each compressed when that is smaller and stored raw
otherwise. The input is processed in segments (`--segment-log`, 32 MiB by
default), each matched together with the window of input before it, so matches
reach across segment boundaries, the output does not depend on the segment
size, and the finder's device memory scales with the segment: it needs about
48 bytes per input byte, 32 of them the matches, three per position in one
32-byte sector each. The matches come from `find_matches`, three per
position in increasing length; `clumsy_zstd_parse` then assigns one workgroup
per Zstandard block to parse them into sequences and literals by the chosen `--parse`: `optimal`
(the default) follows libzstd's ultra-level parsing strategy in the kernels'
`zstd::optimal` module, pricing every path over a stretch of positions with
adaptive fractional-bit statistics in shared memory and taking the cheapest,
the workgroup's 64 work-items pricing the candidate lengths of each position together
and lane zero keeping the path; `lazy` weighs the
finder's longest match against a repeat of the most recent offset by libzstd's
lazy gain and defers to a better match at the next position; `greedy` takes
every match. Repeat offsets follow the decoder's history exactly; since blocks
encode in parallel, a block other than the first reuses only offsets it has
set itself, which takes three sequences. `clumsy_zstd_body` then writes the block
body with one work-item per block: literals Huffman-coded by the kernels' `zstd::huffman`
module (canonical codes of at most eleven bits, weights FSE-compressed or direct,
one stream or four) when that is smaller and raw otherwise, then the sequences,
each field coded as `zstd::sequences` chooses from the block's own code counts
by libzstd's estimates: the format's predefined distribution, one repeated
symbol, or a table normalized from the counts and described before the stream,
all through the FSE encoder in `zstd::fse` and the backward bit writer in
`zstd::bits`. The body's histogram, Huffman streams and copies are the
parallel work to come.
The frame ends with the content checksum, the low 32 bits of XXH64 as the
`zstd` command writes it, unless `--checksum false`. `clumsy-misc zstd compress
<file> [-o out] [--verify]` writes the frame and, with `--verify`, decodes it
with libzstd and compares.

The whole frame can also be built inside one resident launch, `clumsy_zstd_frame`
in the kernels' `zstd::frame` module: a grid of 64-item workgroups, as many as the GPU
keeps resident at once (152 on an RTX 4080, one on a gfx1036 APU), runs the
finder's hash, sort and walk, the parse, the body and the packing of each
segment's blocks behind their headers, with a grid barrier in global memory (an
arrival count and a generation word) between the phases, keeps the content
checksum on the device and delivers the frame into the output buffer until it is
full or the content ends. A cursor of sixteen words in device memory carries the
state from one launch to the next, so the host only submits buffers and reads
the cursor back: `Encoder::round_device` launches one round over content that is
already on the device, `round_host` runs the same body on the CPU owner as a grid
of one workgroup, and `compress_resident` drains a frame through an output of a chosen
size (`clumsy-misc zstd compress --resident [--chunk bytes]`). Content may arrive
in pieces across rounds: a block is encoded once the lookahead after it is
present, and a frame whose size is not pledged gets a header without the content
size, as the `zstd` command writes when streaming. The frames are byte-identical
to `compress` on every owner; the tests hold them against each other drained in
1 MiB, 4 KiB and 1000-byte rounds, from a single workgroup, and fed in pieces. The
launch is cooperative: the driver sizes the grid to what it keeps resident and
refuses one it cannot, so the barriers complete (a device without cooperative
launches, like the gfx1036 APU, runs that grid as a normal launch); should a
defect still leave a barrier waiting, it traps the launch a minute into the
wait by the device clock (`clumsy_compute::execution::clock`, which the
`clumsy_clock` entry reads back and the tests hold against the host's clock)
rather than hang. It shows that no part of zstd needs the host; it is
not the fast path: one kernel's grid is bounded by its largest phase (the sort's 40 KiB of shared memory and the
parse's registers), so mozilla takes 1.7 s against 0.76 s for the launched
pipeline, still ahead of libzstd level 19 on all 32 threads of a 9950X3D (3.0 s).

`block_histograms` gives the per-block byte counts a Huffman literal table starts
from, with two entries that must agree: `clumsy_zstd_histogram_shared` counts into
bins in the shared memory the launch sizes (a `LaunchShared` region, so it runs on
CUDA and AMD alike) and publishes the row once; `clumsy_zstd_histogram` adds with
workgroup-scope atomics straight into the block's global row. Both run one
workgroup of 256 work-items per Zstandard block, and the CPU owner runs the
same bodies. `summarize` reports
distinct symbols and the zero-order entropy bound.

Where it stands against the target, libzstd level 19 with an 8 MiB window
(`--long=23`; lower levels are a CPU's job): on the Silesia corpus the frames
are 98.9% as small as level 19's (total ratio 3.96 against 4.01), every file
within 2% and one ahead, at 15 to 56 MB/s on an RTX 4080 against level 19's 4
to 9 MB/s on one core. Level 19 is `btultra2`: a binary tree over the window
searched 128 nodes deep, minimum match 3, a two-pass optimal parse and a block
splitter. What remains of that, and of the speed:

- The block splitter: libzstd cuts a block where its entropy statistics change,
  so its frames carry four to five times as many blocks with tables fitted to
  each; the per-block tables here are fitted to 128 KiB at a time.
- The parse's statistics start every block from the block's byte histogram and
  libzstd's base code frequencies; `--passes 2` reruns a block from the
  statistics the first pass gathered, as libzstd carries them between blocks,
  for a few tenths of a percent at twice the parse time.
- The block body (histogram, Huffman streams, sequence coding) still runs on
  one work-item per block; the finder's sorts take four bits per pass.
- A pinned double-buffered host pipeline overlapping a segment's finder with
  the previous segment's encode.

## bpe

Byte-level byte-pair encoding with nothing but launches on the owner: `bpe
train <file> --vocab N -o <model>` trains a tokenizer, `bpe encode <file>
--model <model> [-o <tokens>]` encodes a file and checks the round trip, `bpe
decode <tokens> --model <model> [-o <file>]` decodes little-endian token words.
The bytes split into chunks without a regex (`chunk_start` in the kernels'
`bpe` module): at the first byte, where the byte class changes (whitespace,
letter or any byte above ASCII, digit, other) and at the last whitespace byte
before a word, while a space before a word attaches to it, so `" the"`,
`" 12"`, `"\n"` and `" ."` are chunks as GPT-2's pattern makes them. A chunk's
tokens stay in its byte slots, packed to the front with a marker after them,
so one work-item rewrites a chunk in place; merges never cross a chunk or a
64-byte boundary within one. Ids are stored at one of two widths: 16 bits for
vocabularies up to 65535 tokens and 24 bits (`clumsy_compute::U24`, three
bytes) beyond, up to 16777215, with pair keys of 32 and 64 bits; every entry
that touches ids comes in both (`clumsy_bpe_count16`, `clumsy_bpe_count24`,
...), `train` and
`encode` take the narrowest that holds the vocabulary unless `--width` says
otherwise, and the host sees ids as `u32`. Training repeats three entries per
merge: `clumsy_bpe_count` tallies every adjacent pair into a hash table with
device atomics, `clumsy_bpe_best` picks the most frequent pair (the smallest
among equals) and clears the table. Each workgroup reduces its share of the
table to one candidate in shared memory. The last workgroup to finish reduces
the candidates. `clumsy_bpe_merge` rewrites every piece holding the pair and
records the merge and the new token's byte length; the host submits
`vocab - 256` rounds of them and reads the merges back at the end, a round
with no pair left recording nothing.
The vocabulary's byte strings are built from the merges on the owner too
(`clumsy_bpe_vocab`), encoding applies the merges by rank to each piece
(`clumsy_bpe_encode`, the merges as a sorted key table) and packs the tokens
(`clumsy_bpe_gather`), decoding sizes every token (`clumsy_bpe_sizes`) and
copies its bytes (`clumsy_bpe_expand`), and the offsets between those steps
are the `scan` entries' exclusive prefix sums. A model file is a version line
and one `a b` line per merge in rank order. The tests hold every owner against
a plain reference of the same rules, merge for merge, and the owners against
each other.

Training recounts every pair each round. An incremental implementation could
restrict recounting to the pieces that changed.

## Licensing

Parts of the Zstandard encoder are modified Rust adaptations of Zstandard's
reference implementation: FSE tables and normalization, Huffman weight
compression, bitstream writing, sequence-cost estimates and optimal parsing.
Clumsy supplies its memory accessors, GPU match finder, cooperative parser and
resident frame pipeline, with local changes such as Huffman length limiting by
frequency rescaling. The kernel package's
[adaptation inventory](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-misc/kernels/THIRD_PARTY_NOTICES.md)
maps the upstream routines and local differences. The content checksum uses
XXH64 with seed zero and emits its low 32 bits, as required by the format.

Interoperability tests decode produced frames with the Rust `zstd` crate
(`0.13.5`) and compare the decoded bytes with the original input. The recorded
dependency resolution uses `zstd-sys 2.1.3+zstd.1.5.7`, identifying
[Zstandard 1.5.7](https://github.com/facebook/zstd/tree/v1.5.7) as the validation
and source-comparison reference. The exact historical donor revision is unknown.
The tests also use an installed `zstd` command when available. They verify
decoded bytes, not identical compressed output.

This host package's own source remains [MIT](LICENSE-MIT) OR
[Apache-2.0](LICENSE-APACHE). The kernel package declares
`(MIT OR Apache-2.0) AND BSD-3-Clause`, selecting upstream's BSD license option
for the adaptations. The project retains the complete
Zstandard BSD notice in [LICENSE-ZSTD](LICENSE-ZSTD) with these packages and
embedded kernel images. Verification links libzstd itself through the `zstd`
crate, whose dependencies retain their own terms. The workspace's original-code
license is not a replacement for applicable third-party notices.
