//! Ordered asynchronous datasets and portable, model-independent training records.
//!
//! Text and JSONL are available by default; JSON uses `simd-json`. Parquet is an
//! optional format. Tokenization, loss masks and device placement belong to the
//! model layer. Use these streams inside `clumsy_runtime::block_on` or `nested`.
//!
//! [`Dataset`] keeps in-flight work when a borrowed `next()` is cancelled. Dropping
//! the dataset stops its producer. Runtime-owned I/O/blocking jobs are drained on
//! shutdown; running Rayon jobs retain their owned data independently. Prefetch
//! and parallel transforms bound items, not arbitrary decoded-record byte sizes.

pub mod dataset;
pub mod jsonl;
pub mod lines;
pub mod mmap;
pub mod record;
pub mod source;

#[cfg(feature = "parquet")]
pub mod parquet;

pub use dataset::Dataset;
pub use record::{
    ChatExample,
    ChatMessage,
    Content,
    Role,
    TrainingRecord,
};
pub use source::{
    DatasetSource,
    SourceFormat,
};
