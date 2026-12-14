//! Byte-pair encoding on any owner: train a tokenizer on bytes, encode bytes
//! into tokens and decode tokens into bytes, each a sequence of the `bpe`
//! entries over data that stays on the owner, with the `scan` entries where a
//! step needs offsets. The host uploads the input and the tokenizer's tables,
//! submits the launches and reads the result back. Ids are stored on the
//! owner at a `Width`, 16 or 24 bits; the host sees them as `u32`.
use crate::scan::exclusive_scan;
use crate::words::{
    Bytes,
    Words,
    run,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::TypedKernel;
use clumsy_compute::memory::{
    Global,
    Memory,
};
use clumsy_misc_kernels::bpe::{
    BASE,
    ChunkArgs,
    DecodeArgs,
    EncodeArgs,
    FlagArgs,
    GatherArgs,
    NO_MERGE,
    Narrow,
    STATE_FULL,
    STATE_WORDS,
    TABLE_BITS,
    Token,
    TrainArgs,
    VocabArgs,
    Wide,
    clumsy_bpe_best16,
    clumsy_bpe_best24,
    clumsy_bpe_chunks,
    clumsy_bpe_count16,
    clumsy_bpe_count24,
    clumsy_bpe_encode16,
    clumsy_bpe_encode24,
    clumsy_bpe_expand,
    clumsy_bpe_flags16,
    clumsy_bpe_flags24,
    clumsy_bpe_gather16,
    clumsy_bpe_gather24,
    clumsy_bpe_merge16,
    clumsy_bpe_merge24,
    clumsy_bpe_sizes,
    clumsy_bpe_vocab,
    recorded,
};
use clumsy_tensor::{
    Device,
    Result,
};
use std::collections::HashSet;
use std::io::{
    BufRead,
    Write,
};

const HEADER: &str = "clumsy-bpe 1";

/// How ids are stored on the owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Width {
    /// 16 bits: vocabularies up to 65535 tokens, pair keys of 32 bits.
    Narrow,
    /// 24 bits: vocabularies up to 16777215 tokens, pair keys of 64 bits.
    Wide,
}
impl Width {
    /// The narrowest width that holds a vocabulary.
    pub fn for_vocab(vocab_size: u32) -> Self {
        if vocab_size <= Narrow::MAX_VOCAB {
            Self::Narrow
        } else {
            Self::Wide
        }
    }
    fn max_vocab(self) -> u32 {
        match self {
            Self::Narrow => Narrow::MAX_VOCAB,
            Self::Wide => Wide::MAX_VOCAB,
        }
    }
}
/// The entries of one width.
trait Entries: Token {
    const FLAGS: TypedKernel<FlagArgs<Self>, ()>;
    const COUNT: TypedKernel<TrainArgs<Self>, ()>;
    const BEST: TypedKernel<TrainArgs<Self>, ()>;
    const MERGE: TypedKernel<TrainArgs<Self>, ()>;
    const ENCODE: TypedKernel<EncodeArgs<Self>, ()>;
    const GATHER: TypedKernel<GatherArgs<Self>, ()>;
}
impl Entries for Narrow {
    const FLAGS: TypedKernel<FlagArgs<Self>, ()> = clumsy_bpe_flags16::TYPED;
    const COUNT: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_count16::TYPED;
    const BEST: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_best16::TYPED;
    const MERGE: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_merge16::TYPED;
    const ENCODE: TypedKernel<EncodeArgs<Self>, ()> = clumsy_bpe_encode16::TYPED;
    const GATHER: TypedKernel<GatherArgs<Self>, ()> = clumsy_bpe_gather16::TYPED;
}
impl Entries for Wide {
    const FLAGS: TypedKernel<FlagArgs<Self>, ()> = clumsy_bpe_flags24::TYPED;
    const COUNT: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_count24::TYPED;
    const BEST: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_best24::TYPED;
    const MERGE: TypedKernel<TrainArgs<Self>, ()> = clumsy_bpe_merge24::TYPED;
    const ENCODE: TypedKernel<EncodeArgs<Self>, ()> = clumsy_bpe_encode24::TYPED;
    const GATHER: TypedKernel<GatherArgs<Self>, ()> = clumsy_bpe_gather24::TYPED;
}

/// A trained tokenizer: the merges in rank order, each the pair of earlier
/// tokens that token `BASE + rank` stands for, and every token's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokenizer {
    merges: Vec<(u32, u32)>,
    vocab: Vec<Vec<u8>>,
}
impl Tokenizer {
    /// The tokenizer the merges describe, its byte strings built here.
    pub fn from_merges(merges: Vec<(u32, u32)>) -> Result<Self> {
        let mut vocab: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        let mut seen = HashSet::new();
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let known = vocab.len() as u32;
            ensure!(
                known < Wide::MAX_VOCAB,
                "more merges than the vocabulary limit of {} tokens allows",
                Wide::MAX_VOCAB
            );
            ensure!(
                a < known && b < known,
                "merge {rank} pairs {a} and {b}, beyond the {known} tokens before it"
            );
            ensure!(seen.insert((a, b)), "merge {rank} repeats the pair {a} {b}");
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(bytes);
        }
        Ok(Self { merges, vocab })
    }
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }
    pub fn vocab(&self) -> &[Vec<u8>] {
        &self.vocab
    }
    pub fn vocab_size(&self) -> u32 {
        self.vocab.len() as u32
    }
    /// A version line, then one line per merge in rank order: `a b`.
    pub fn write_to(&self, mut out: impl Write) -> std::io::Result<()> {
        writeln!(out, "{HEADER}")?;
        for &(a, b) in &self.merges {
            writeln!(out, "{a} {b}")?;
        }
        Ok(())
    }
    /// What `write_to` wrote.
    pub fn read_from(input: impl BufRead) -> Result<Self> {
        let mut lines = input.lines();
        let header = lines.next().context("an empty tokenizer file")??;
        ensure!(header == HEADER, "not a clumsy-bpe tokenizer: {header:?}");
        let mut merges = Vec::new();
        for (index, line) in lines.enumerate() {
            let line = line?;
            let parse = |field: &str| {
                field
                    .parse::<u32>()
                    .with_context(|| format!("line {}: {line:?} is not `a b`", index + 2))
            };
            let (a, b) = line
                .split_once(' ')
                .with_context(|| format!("line {}: {line:?} is not `a b`", index + 2))?;
            merges.push((parse(a)?, parse(b)?));
        }
        Self::from_merges(merges)
    }
    // The merges as keys in ascending order with their ranks, as encoding looks them up.
    fn sorted<T: Token>(&self) -> (Vec<T::Key>, Vec<u32>) {
        let mut table: Vec<(T::Key, u32)> = self
            .merges
            .iter()
            .enumerate()
            .map(|(rank, &(a, b))| (T::key(a, b), rank as u32))
            .collect();
        table.sort_unstable();
        (
            table.iter().map(|&(key, _)| key).collect(),
            table.iter().map(|&(_, rank)| rank).collect(),
        )
    }
    // Every token's byte length and offset, and the bytes in token order.
    fn tables(&self) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
        let mut offsets = Vec::with_capacity(self.vocab.len());
        let mut bytes = Vec::new();
        for token in &self.vocab {
            offsets.push(bytes.len() as u32);
            bytes.extend_from_slice(token);
        }
        (
            self.vocab.iter().map(|token| token.len() as u32).collect(),
            offsets,
            bytes,
        )
    }
}

/// How to train.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainOptions {
    /// Tokens after training, the 256 bytes and one per merge, at most the
    /// width's limit; fewer when the input runs out of pairs first.
    pub vocab_size: u32,
    /// The pair table has `1 << table_bits` slots for the distinct adjacent
    /// pairs of one step; training fails when they fill up.
    pub table_bits: u32,
    /// The id width on the owner; the narrowest that holds `vocab_size` when unset.
    pub width: Option<Width>,
}
impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            table_bits: 22,
            width: None,
        }
    }
}

/// The input on the owner, split into chunks: its tokens (one per byte at
/// first), the chunk starts with the byte count after them, and their number.
struct Chunked {
    input: Bytes,
    tokens: Bytes,
    starts: Words,
    chunks: usize,
}
fn chunk<T: Entries>(device: &Device, text: &[u8]) -> Result<Chunked> {
    ensure!(
        text.len() <= u32::MAX as usize,
        "{} bytes exceed the 32-bit positions of one input",
        text.len()
    );
    let len = text.len();
    let input = Bytes::upload(device, text)?;
    let mut tokens = Bytes::new(device, len * size_of::<T::Id>())?;
    let mut flags = Words::new(device, len)?;
    {
        let (input, _input) = input.read();
        let (flags, _flags) = flags.write();
        let (tokens, _tokens) = tokens.write();
        // The buffers hold the extents the entries read and write, on `device`.
        unsafe {
            run(
                device,
                &T::FLAGS,
                FlagArgs {
                    input,
                    flags,
                    tokens: tokens.cast::<T::Id>(),
                    len: len as u64,
                },
            )?;
        }
    }
    let chunks = exclusive_scan(device, &mut flags, len)? as usize;
    let mut starts = Words::new(device, chunks + 1)?;
    {
        let (input, _input) = input.read();
        let (flags, _flags) = flags.read();
        let (starts, _starts) = starts.write();
        unsafe {
            run(
                device,
                &clumsy_bpe_chunks::TYPED,
                ChunkArgs {
                    input,
                    flags,
                    starts,
                    len: len as u64,
                    chunks: chunks as u64,
                },
            )?;
        }
    }
    Ok(Chunked {
        input,
        tokens,
        starts,
        chunks,
    })
}

/// Train on `text` on `device`: the most frequent adjacent pair becomes a
/// token, `vocab_size - 256` times or until no pair is left.
pub fn train(device: &Device, text: &[u8], options: &TrainOptions) -> Result<Tokenizer> {
    let width = options.width.unwrap_or_else(|| Width::for_vocab(options.vocab_size));
    ensure!(
        options.vocab_size > BASE && options.vocab_size <= width.max_vocab(),
        "the vocabulary must have more than {BASE} and at most {} tokens at the {width:?} width, not {}",
        width.max_vocab(),
        options.vocab_size
    );
    ensure!(
        TABLE_BITS.contains(&options.table_bits),
        "table bits must be within {TABLE_BITS:?}, not {}",
        options.table_bits
    );
    match width {
        Width::Narrow => train_as::<Narrow>(device, text, options),
        Width::Wide => train_as::<Wide>(device, text, options),
    }
}
fn train_as<T: Entries>(device: &Device, text: &[u8], options: &TrainOptions) -> Result<Tokenizer> {
    if text.is_empty() {
        return Tokenizer::from_merges(Vec::new());
    }
    let steps = (options.vocab_size - BASE) as usize;
    let Chunked {
        input: _input,
        mut tokens,
        starts,
        chunks,
    } = chunk::<T>(device, text)?;
    let slots = 1usize << options.table_bits;
    let mut keys = Bytes::upload_values(device, &vec![T::EMPTY; slots])?;
    let mut counts = Words::filled(device, 0, slots)?;
    let mut state = Bytes::upload_values(device, &[0u64; STATE_WORDS])?;
    let mut merges = Bytes::upload_values(device, &vec![NO_MERGE; steps])?;
    let mut lengths = Words::upload(device, &[vec![1u32; BASE as usize], vec![0; steps]].concat())?;
    for step in 0..steps {
        let (tokens, _tokens) = tokens.write();
        let (starts, _starts) = starts.read();
        let (keys, _keys) = keys.write();
        let (counts, _counts) = counts.write();
        let (state, _state) = state.write();
        let (merges, _merges) = merges.write();
        let (lengths, _lengths) = lengths.write();
        let args = TrainArgs {
            tokens: tokens.cast::<T::Id>(),
            starts,
            keys: keys.cast::<T::Key>(),
            counts,
            state: state.cast::<u64>(),
            merges: merges.cast::<u64>(),
            lengths,
            chunks: chunks as u64,
            table_bits: options.table_bits,
            merge: step as u32,
        };
        unsafe {
            run(device, &T::COUNT, args)?;
            run(device, &T::BEST, args)?;
            run(device, &T::MERGE, args)?;
        }
    }
    // Every word of the state, the merges and the lengths was uploaded or written.
    let state = unsafe { state.download_values::<u64>()? };
    ensure!(
        state[STATE_FULL] == 0,
        "the pair table of {slots} slots filled up; raise table_bits above {}",
        options.table_bits
    );
    let merged = unsafe { merges.download_values::<u64>()? };
    let done = merged.iter().position(|&record| record == NO_MERGE).unwrap_or(steps);
    let vocab = BASE as usize + done;
    // The byte strings, on the owner from the merges and the lengths, which
    // their scan turns into offsets in place.
    let total = exclusive_scan(device, &mut lengths, vocab)? as usize;
    let mut bytes = Bytes::new(device, total)?;
    {
        let (merges, _merges) = merges.read();
        let (offsets, _offsets) = lengths.read();
        let (bytes, _bytes) = bytes.write();
        unsafe {
            run(
                device,
                &clumsy_bpe_vocab::TYPED,
                VocabArgs {
                    merges: merges.cast::<u64>(),
                    offsets,
                    bytes,
                    vocab: vocab as u64,
                },
            )?;
        }
    }
    // The vocabulary entry wrote every byte of every token.
    let bytes = unsafe { bytes.download()? };
    let offsets = unsafe { lengths.download()? };
    let strings = (0..vocab)
        .map(|token| {
            let end = if token + 1 < vocab {
                offsets[token + 1] as usize
            } else {
                total
            };
            bytes[offsets[token] as usize..end].to_vec()
        })
        .collect();
    Ok(Tokenizer {
        merges: merged[..done].iter().map(|&record| recorded(record)).collect(),
        vocab: strings,
    })
}

/// `text` as tokens of `tokenizer`, each chunk merged by rank, at the
/// narrowest width that holds the vocabulary.
pub fn encode(device: &Device, tokenizer: &Tokenizer, text: &[u8]) -> Result<Vec<u32>> {
    encode_with(device, tokenizer, text, Width::for_vocab(tokenizer.vocab_size()))
}
/// `encode` at a chosen width, which must hold the vocabulary.
pub fn encode_with(device: &Device, tokenizer: &Tokenizer, text: &[u8], width: Width) -> Result<Vec<u32>> {
    ensure!(
        tokenizer.vocab_size() <= width.max_vocab(),
        "{} tokens exceed the {width:?} width's {}",
        tokenizer.vocab_size(),
        width.max_vocab()
    );
    match width {
        Width::Narrow => encode_as::<Narrow>(device, tokenizer, text),
        Width::Wide => encode_as::<Wide>(device, tokenizer, text),
    }
}
fn encode_as<T: Entries>(device: &Device, tokenizer: &Tokenizer, text: &[u8]) -> Result<Vec<u32>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let (keys, ranks) = tokenizer.sorted::<T>();
    let keys = Bytes::upload_values(device, &keys)?;
    let ranks = Words::upload(device, &ranks)?;
    let Chunked {
        input: _input,
        mut tokens,
        starts,
        chunks,
    } = chunk::<T>(device, text)?;
    let mut counts = Words::new(device, chunks)?;
    {
        let (tokens, _tokens) = tokens.write();
        let (starts, _starts) = starts.read();
        let (keys, _keys) = keys.read();
        let (ranks, _ranks) = ranks.read();
        let (counts, _counts) = counts.write();
        let args = EncodeArgs {
            tokens: tokens.cast::<T::Id>(),
            starts,
            keys: keys.cast::<T::Key>(),
            ranks,
            counts,
            chunks: chunks as u64,
            merges: tokenizer.merges.len() as u64,
        };
        unsafe {
            run(device, &T::ENCODE, args)?;
        }
    }
    let total = exclusive_scan(device, &mut counts, chunks)? as usize;
    let mut out = Words::new(device, total)?;
    {
        let (tokens, _tokens) = tokens.read();
        let (starts, _starts) = starts.read();
        let (offsets, _offsets) = counts.read();
        let (out, _out) = out.write();
        unsafe {
            run(
                device,
                &T::GATHER,
                GatherArgs {
                    tokens: tokens.cast::<T::Id>(),
                    starts,
                    offsets,
                    out,
                    chunks: chunks as u64,
                },
            )?;
        }
    }
    // The gather entry wrote every token.
    unsafe { out.download() }
}

/// The bytes `tokens` of `tokenizer` stand for.
pub fn decode(device: &Device, tokenizer: &Tokenizer, tokens: &[u32]) -> Result<Vec<u8>> {
    ensure!(
        tokens.len() <= u32::MAX as usize,
        "{} tokens exceed the 32-bit positions of one input",
        tokens.len()
    );
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let len = tokens.len();
    let vocab = tokenizer.vocab_size() as u64;
    let (lengths, offsets, bytes) = tokenizer.tables();
    // The output size in full width, since the entries sum it in 32 bits, and
    // every id checked against the vocabulary.
    let mut total = 0u64;
    for &token in tokens {
        let length = lengths
            .get(token as usize)
            .with_context(|| format!("token {token} is outside the vocabulary of {vocab} tokens"))?;
        total += u64::from(*length);
    }
    ensure!(
        total <= u64::from(u32::MAX),
        "{total} bytes of output exceed the 32-bit offsets of one decode"
    );
    let total = total as usize;
    let tokens = Words::upload(device, tokens)?;
    let lengths = Words::upload(device, &lengths)?;
    let offsets = Words::upload(device, &offsets)?;
    let bytes = Bytes::upload(device, &bytes)?;
    let mut sizes = Words::new(device, len)?;
    let args = {
        let (tokens, _tokens) = tokens.read();
        let (lengths, _lengths) = lengths.read();
        let (offsets, _offsets) = offsets.read();
        let (bytes, _bytes) = bytes.read();
        let (sizes, _sizes) = sizes.write();
        let args = DecodeArgs {
            tokens,
            lengths,
            offsets,
            bytes,
            sizes,
            out: Global::new_mut(core::ptr::null_mut()),
            len: len as u64,
            vocab,
        };
        // The sizes entry writes only the sizes.
        unsafe {
            run(device, &clumsy_bpe_sizes::TYPED, args)?;
        }
        args
    };
    let scanned = exclusive_scan(device, &mut sizes, len)? as usize;
    ensure!(
        scanned == total,
        "the owner sized the output at {scanned} bytes, the host at {total}"
    );
    let mut out = Bytes::new(device, total)?;
    {
        let (_tokens, _lengths, _offsets, _bytes) = (tokens.read(), lengths.read(), offsets.read(), bytes.read());
        let (sizes, _sizes) = sizes.write();
        let (out, _out) = out.write();
        unsafe {
            run(device, &clumsy_bpe_expand::TYPED, DecodeArgs { sizes, out, ..args })?;
        }
    }
    // The expand entry wrote every byte.
    unsafe { out.download() }
}
