//! Reference command line over the clumsy-misc library: each subcommand is a
//! thin call into a library pipeline, so it doubles as usage documentation.
use anyhow::Context;
use clap::{
    Parser,
    Subcommand,
};
use clumsy_misc::{
    Device,
    DeviceRef,
    DeviceSelector,
    Result,
};

#[derive(Parser)]
#[command(
    name = "clumsy-misc",
    version,
    about = "Non-tensor compute showcases on the clumsy device runtime"
)]
struct Cli {
    /// Execution owner: cpu, cuda:N or hip:N (also cuda(N) or hip(N)); defaults to CLUMSY_DEVICE, then cpu.
    #[arg(long, global = true, value_parser = parse_selector)]
    device: Option<DeviceSelector>,
    #[command(subcommand)]
    command: Command,
}
fn parse_selector(value: &str) -> Result<DeviceSelector> {
    value.parse()
}

#[derive(Subcommand)]
enum Command {
    /// List the physical devices every enabled backend reports.
    Devices,
    /// Open the selected owner and print the hardware facts its launches plan against.
    Probe,
    /// Sort pseudo-random key/value pairs on the selected owner, check the result and time it.
    Sort {
        /// Number of pairs.
        #[arg(long, default_value_t = 1 << 20)]
        len: usize,
        /// Key bits to draw and sort by, 1 to 32.
        #[arg(long, default_value_t = 32)]
        bits: u32,
        /// Seed of the pseudo-random keys and values.
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Find every position's best match in a file and summarize them.
    Matches {
        path: std::path::PathBuf,
        #[arg(long, default_value_t = 23)]
        window_log: u32,
        #[arg(long, default_value_t = 20)]
        hash_bits: u32,
        #[arg(long, default_value_t = 24)]
        long_hash_bits: u32,
        #[arg(long, default_value_t = 32)]
        depth: u32,
        #[arg(long, default_value_t = 256)]
        sufficient: u32,
        /// Prefix lengths hashed, one tier each: 3, then increasing multiples of four from 4 to 32.
        #[arg(long, value_delimiter = ',', default_value = "3,4,8,16,32")]
        prefixes: Vec<u32>,
    },
    /// zstd building blocks.
    #[cfg(feature = "zstd")]
    Zstd {
        #[command(subcommand)]
        command: Zstd,
    },
    /// Byte-pair encoding: train a tokenizer, encode and decode with it.
    #[cfg(feature = "bpe")]
    Bpe {
        #[command(subcommand)]
        command: Bpe,
    },
}
#[cfg(feature = "bpe")]
#[derive(Subcommand)]
enum Bpe {
    /// Train a tokenizer on a file and write its merges.
    Train {
        path: std::path::PathBuf,
        /// Tokens after training, the 256 bytes and one per merge, at most 65535 at 16 bits and 16777215 at 24; fewer
        /// when the file runs out of pairs.
        #[arg(long, default_value_t = 4096)]
        vocab: u32,
        /// The pair table holds `1 << table_bits` distinct adjacent pairs per step.
        #[arg(long, default_value_t = 22)]
        table_bits: u32,
        /// Id width on the owner, 16 or 24 bits; the narrowest that holds the vocabulary when omitted.
        #[arg(long, value_enum)]
        width: Option<clumsy_misc::bpe::Width>,
        #[arg(short, long)]
        output: std::path::PathBuf,
    },
    /// Encode a file with a tokenizer, check the round trip, and write the tokens as little-endian words.
    Encode {
        path: std::path::PathBuf,
        #[arg(long)]
        model: std::path::PathBuf,
        /// Id width on the owner; the narrowest that holds the vocabulary when omitted.
        #[arg(long, value_enum)]
        width: Option<clumsy_misc::bpe::Width>,
        #[arg(short, long)]
        output: Option<std::path::PathBuf>,
    },
    /// Decode little-endian token words with a tokenizer, to the output path or standard output.
    Decode {
        path: std::path::PathBuf,
        #[arg(long)]
        model: std::path::PathBuf,
        #[arg(short, long)]
        output: Option<std::path::PathBuf>,
    },
}
#[cfg(feature = "zstd")]
#[derive(Subcommand)]
enum Zstd {
    /// Compress a file into one zstd frame, written to the output path or standard output.
    Compress {
        path: std::path::PathBuf,
        #[arg(short, long)]
        output: Option<std::path::PathBuf>,
        #[arg(long, default_value_t = 17)]
        block_log: u32,
        #[arg(long, default_value_t = 23)]
        window_log: u32,
        #[arg(long, default_value_t = 20)]
        hash_bits: u32,
        #[arg(long, default_value_t = 24)]
        long_hash_bits: u32,
        #[arg(long, default_value_t = 32)]
        depth: u32,
        #[arg(long, default_value_t = 256)]
        sufficient: u32,
        /// Prefix lengths hashed, one finder tier each: 3, then increasing multiples of four from 4 to 32.
        #[arg(long, value_delimiter = ',', default_value = "3,4,8,16,32")]
        prefixes: Vec<u32>,
        #[arg(long, value_enum, default_value_t = clumsy_misc::zstd::Parse::Optimal)]
        parse: clumsy_misc::zstd::Parse,
        /// Process the input `1 << segment_log` bytes at a time, each with a window of context before it.
        #[arg(long, default_value_t = 25)]
        segment_log: u32,
        /// Optimal parse passes per block; later passes start from the statistics of the previous one. Other parses
        /// run once.
        #[arg(long, default_value_t = 1)]
        passes: u32,
        /// Shortest match the optimal parse takes, 3 or 4.
        #[arg(long, default_value_t = 3)]
        min_match: u32,
        /// End the frame with the content checksum, as the zstd command does.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        checksum: bool,
        /// Decode the frame with libzstd and compare it with the input.
        #[arg(long)]
        verify: bool,
        /// Build the frame inside the resident entry, one launch per `chunk` bytes of output, instead of the host
        /// assembling the blocks.
        #[arg(long)]
        resident: bool,
        /// Output bytes delivered per launch of the resident entry.
        #[arg(long, default_value_t = 1 << 24)]
        chunk: usize,
    },
    /// Byte histogram of each block of a file, with its zero-order entropy.
    Histogram {
        path: std::path::PathBuf,
        /// Block size in bytes, at most 131072.
        #[arg(long, default_value_t = clumsy_misc::zstd::DEFAULT_BLOCK_BYTES)]
        block_bytes: u32,
        /// Which histogram entry counts.
        #[arg(long, value_enum, default_value_t = clumsy_misc::zstd::Histogram::Shared)]
        kernel: clumsy_misc::zstd::Histogram,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Devices => print!("{}", Device::list()),
        Command::Probe => {
            let device = open(cli.device)?;
            match device.as_ref() {
                DeviceRef::Cpu => println!("cpu: entries run on one host thread"),
                #[cfg(feature = "cuda")]
                DeviceRef::Cuda(cuda) => println!("cuda({}): {:#?}", cuda.ordinal(), cuda.gpu()),
                #[cfg(feature = "hip")]
                DeviceRef::Hip(hip) => println!("hip({}): {:#?}", hip.ordinal(), hip.gpu()),
                other => println!("{other:?}"),
            }
        }
        Command::Sort { len, bits, seed } => {
            let device = open(cli.device)?;
            let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
            let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
            let keys: Vec<u32> = (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (state >> 32) as u32 & mask
                })
                .collect();
            let values: Vec<u32> = (0..len as u32).collect();
            let started = std::time::Instant::now();
            let (sorted_keys, sorted_values) = clumsy_misc::sort::sort_pairs(&device, &keys, &values, bits)?;
            let elapsed = started.elapsed();
            let mut order: Vec<usize> = (0..len).collect();
            order.sort_by_key(|&index| keys[index]);
            anyhow::ensure!(
                order.iter().map(|&index| keys[index]).eq(sorted_keys.iter().copied())
                    && order
                        .iter()
                        .map(|&index| index as u32)
                        .eq(sorted_values.iter().copied()),
                "the sorted pairs disagree with the host order"
            );
            let rate = len as f64 / elapsed.as_secs_f64() / 1e6;
            println!(
                "{len} pairs, {bits} key bits, {} passes: {:.1} ms including transfers, {rate:.1} M pairs/s, order verified",
                bits.div_ceil(4),
                elapsed.as_secs_f64() * 1e3
            );
        }
        Command::Matches {
            path,
            window_log,
            hash_bits,
            long_hash_bits,
            depth,
            sufficient,
            prefixes,
        } => {
            let device = open(cli.device)?;
            let input = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            let options = clumsy_misc::lz::MatchOptions {
                window_log,
                hash_bits,
                long_hash_bits,
                depth,
                sufficient,
                prefixes: prefix_tiers(&prefixes)?,
            };
            let started = std::time::Instant::now();
            let matches = clumsy_misc::lz::find_matches(&device, &input, &options)?;
            let elapsed = started.elapsed();
            let summary = clumsy_misc::lz::summarize(&matches);
            println!(
                "{} bytes in {:.1} ms including transfers: {} of {} positions matched ({:.1}%), mean length {:.1}, max {}, mean log2 offset {:.1}",
                input.len(),
                elapsed.as_secs_f64() * 1e3,
                summary.matched,
                summary.positions,
                100.0 * summary.matched as f64 / summary.positions.max(1) as f64,
                summary.mean_len,
                summary.max_len,
                summary.mean_log2_off
            );
        }
        #[cfg(feature = "zstd")]
        Command::Zstd { command } => {
            let device = open(cli.device)?;
            match command {
                Zstd::Compress {
                    path,
                    output,
                    block_log,
                    window_log,
                    hash_bits,
                    long_hash_bits,
                    depth,
                    sufficient,
                    prefixes,
                    parse,
                    segment_log,
                    passes,
                    min_match,
                    checksum,
                    verify,
                    resident,
                    chunk,
                } => {
                    let input = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let matches = clumsy_misc::lz::MatchOptions {
                        window_log,
                        hash_bits,
                        long_hash_bits,
                        depth,
                        sufficient,
                        prefixes: prefix_tiers(&prefixes)?,
                    };
                    let options = clumsy_misc::zstd::CompressOptions {
                        block_log,
                        matches,
                        parse,
                        segment_log,
                        passes,
                        min_match,
                        checksum,
                    };
                    let started = std::time::Instant::now();
                    let frame = if resident {
                        let mut encoder = clumsy_misc::zstd::Encoder::new(&device, &options, Some(input.len() as u64))?;
                        if let Ok(clumsy_compute::launch::LaunchDecision::Run(plan)) = encoder.plan() {
                            eprintln!(
                                "resident entry: {} workgroups of {} work items, {} bytes of output per launch{}",
                                plan.config.workgroup_count[0],
                                plan.config.workgroup_size[0],
                                chunk,
                                if plan.config.cooperative {
                                    ""
                                } else {
                                    ", a normal launch: the device has no cooperative launches"
                                }
                            );
                        }
                        clumsy_misc::zstd::compress_resident_with(&mut encoder, &input, chunk)?
                    } else {
                        clumsy_misc::zstd::compress(&device, &input, &options)?
                    };
                    let elapsed = started.elapsed();
                    if verify {
                        let decoded = libzstd::stream::decode_all(&frame[..]).context("libzstd rejects the frame")?;
                        anyhow::ensure!(decoded == input, "the decoded frame differs from the input");
                    }
                    eprintln!(
                        "{} -> {} bytes, ratio {:.3}, {:.1} ms including transfers{}{}",
                        input.len(),
                        frame.len(),
                        input.len() as f64 / frame.len().max(1) as f64,
                        elapsed.as_secs_f64() * 1e3,
                        if resident { ", resident entry" } else { "" },
                        if verify { ", verified" } else { "" }
                    );
                    match output {
                        Some(output) => {
                            std::fs::write(&output, &frame).with_context(|| format!("write {}", output.display()))?
                        }
                        None => {
                            use std::io::Write;
                            std::io::stdout().lock().write_all(&frame).context("write the frame")?;
                        }
                    }
                }
                Zstd::Histogram {
                    path,
                    block_bytes,
                    kernel,
                } => {
                    let input = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let histograms = clumsy_misc::zstd::block_histograms_with(&device, &input, block_bytes, kernel)?;
                    println!("{:>6} {:>8} {:>8} {:>9}", "block", "bytes", "distinct", "bits/byte");
                    let mut bound = 0.0;
                    for (index, counts) in histograms.iter().enumerate() {
                        let summary = clumsy_misc::zstd::summarize(counts);
                        bound += summary.entropy_bits * summary.bytes as f64 / 8.0;
                        println!(
                            "{index:>6} {:>8} {:>8} {:>9.3}",
                            summary.bytes, summary.distinct, summary.entropy_bits
                        );
                    }
                    println!(
                        "{} bytes in {} blocks; zero-order literal bound {bound:.0} bytes",
                        input.len(),
                        histograms.len()
                    );
                }
            }
        }
        #[cfg(feature = "bpe")]
        Command::Bpe { command } => {
            let device = open(cli.device)?;
            let load = |model: &std::path::Path| -> Result<clumsy_misc::bpe::Tokenizer> {
                let file = std::fs::File::open(model).with_context(|| format!("open {}", model.display()))?;
                clumsy_misc::bpe::Tokenizer::read_from(std::io::BufReader::new(file))
                    .with_context(|| format!("read {}", model.display()))
            };
            match command {
                Bpe::Train {
                    path,
                    vocab,
                    table_bits,
                    width,
                    output,
                } => {
                    let input = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let started = std::time::Instant::now();
                    let tokenizer = clumsy_misc::bpe::train(
                        &device,
                        &input,
                        &clumsy_misc::bpe::TrainOptions {
                            vocab_size: vocab,
                            table_bits,
                            width,
                        },
                    )?;
                    let elapsed = started.elapsed();
                    let file =
                        std::fs::File::create(&output).with_context(|| format!("create {}", output.display()))?;
                    tokenizer
                        .write_to(std::io::BufWriter::new(file))
                        .with_context(|| format!("write {}", output.display()))?;
                    println!(
                        "{} bytes: {} merges in {:.1} ms including transfers, {} tokens written to {}",
                        input.len(),
                        tokenizer.merges().len(),
                        elapsed.as_secs_f64() * 1e3,
                        tokenizer.vocab_size(),
                        output.display()
                    );
                }
                Bpe::Encode {
                    path,
                    model,
                    width,
                    output,
                } => {
                    let input = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let tokenizer = load(&model)?;
                    let width = width.unwrap_or_else(|| clumsy_misc::bpe::Width::for_vocab(tokenizer.vocab_size()));
                    let started = std::time::Instant::now();
                    let tokens = clumsy_misc::bpe::encode_with(&device, &tokenizer, &input, width)?;
                    let encoded = started.elapsed();
                    let started = std::time::Instant::now();
                    let decoded = clumsy_misc::bpe::decode(&device, &tokenizer, &tokens)?;
                    let round_trip = started.elapsed();
                    anyhow::ensure!(decoded == input, "the decoded tokens differ from the input");
                    println!(
                        "{} bytes -> {} tokens ({:.2} bytes per token) in {:.1} ms including transfers, decoded back in {:.1} ms, round trip verified",
                        input.len(),
                        tokens.len(),
                        input.len() as f64 / tokens.len().max(1) as f64,
                        encoded.as_secs_f64() * 1e3,
                        round_trip.as_secs_f64() * 1e3
                    );
                    if let Some(output) = output {
                        let words: Vec<u8> = tokens.iter().flat_map(|token| token.to_le_bytes()).collect();
                        std::fs::write(&output, words).with_context(|| format!("write {}", output.display()))?;
                    }
                }
                Bpe::Decode { path, model, output } => {
                    let words = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                    let (tokens, rest) = words.as_chunks::<4>();
                    anyhow::ensure!(rest.is_empty(), "{} is not whole little-endian words", path.display());
                    let tokens: Vec<u32> = tokens.iter().map(|word| u32::from_le_bytes(*word)).collect();
                    let bytes = clumsy_misc::bpe::decode(&device, &load(&model)?, &tokens)?;
                    match output {
                        Some(output) => {
                            std::fs::write(&output, &bytes).with_context(|| format!("write {}", output.display()))?
                        }
                        None => {
                            use std::io::Write;
                            std::io::stdout().lock().write_all(&bytes).context("write the bytes")?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The finder's prefix tiers from the command line's list.
fn prefix_tiers(prefixes: &[u32]) -> Result<[u32; clumsy_misc::lz::TIERS]> {
    anyhow::ensure!(
        !prefixes.is_empty() && prefixes.len() <= clumsy_misc::lz::TIERS,
        "between 1 and {} prefixes are needed, not {}",
        clumsy_misc::lz::TIERS,
        prefixes.len()
    );
    let mut tiers = [0; clumsy_misc::lz::TIERS];
    tiers[..prefixes.len()].copy_from_slice(prefixes);
    Ok(tiers)
}

fn open(selector: Option<DeviceSelector>) -> Result<Device> {
    let selector = match selector {
        Some(selector) => selector,
        None => clumsy_misc::selector_from_env()?,
    };
    clumsy_misc::open(selector)
}
