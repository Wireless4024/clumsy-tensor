# Third-party notices

Original code and generated-in-test fixtures retain MIT OR Apache-2.0.
Complete texts are shipped as [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE).

The dataset streams, line framing, training-record schema, JSONL adapters and
Parquet adapter are independent implementations using dependency public APIs.
No upstream implementation source is copied, translated or vendored into this
crate. Linked dependencies and their bundled components retain their own terms.

The crate versions named here are the ones `Cargo.lock` records. A manifest
accepts compatible later releases unless it pins one with `=`.

## Default JSON dependency

JSONL parsing/serialization and function-argument conversion link `simd-json`
**0.19.0**, whose release manifest declares `Apache-2.0 OR MIT`:

[simd-json 0.19.0 release](https://crates.io/crates/simd-json/0.19.0)

The workspace enables its Serde integration and runtime CPU detection. This is
a Cargo dependency; using its public API does not change the loader's original
code license. Preserve the dependency's applicable license notices when
redistributing it. Serde, serde_json, futures-util and the other linked
dependencies likewise retain their own license and notice requirements.

The local executor is provided by `clumsy-runtime`. Its imported owned-buffer
interfaces retain MIT notices alongside the original Clumsy code; see
[runtime licensing](../clumsy-runtime/README.md#licensing) and its
[third-party license inventory](../clumsy-runtime/THIRD-PARTY-LICENSES).

## Optional Parquet dependency

The opt-in `parquet` feature links Apache Arrow's Rust `parquet` **60.2.0**
crate, published under Apache-2.0:

[parquet 60.2.0 release](https://crates.io/crates/parquet/60.2.0)

This is a Cargo dependency, not vendored or translated source. Its release
ships `LICENSE.txt` and `NOTICE.txt`, including the Apache Software Foundation,
chronoutil and compact-thrift notices. Binary redistributors must retain the
applicable dependency notices. The independently written `src/parquet.rs`
adapter retains the project's license choice. The feature enables Snappy and
Zstd codecs while leaving Arrow and other dependency defaults disabled.

No WikiText content or other external dataset is shipped; callers supply runtime
input under its own terms. Test fixtures are generated from original test data.
