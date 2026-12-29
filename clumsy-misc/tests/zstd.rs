//! The zstd stages against direct host counts: on the CPU owner always, on each
//! GPU owner when one is present.
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
use clumsy_misc::Device;
use clumsy_misc::zstd::{
    Histogram,
    block_histograms,
    block_histograms_with,
    summarize,
};
use clumsy_misc_kernels::zstd::BINS;

// Deterministic, every byte value reachable, uneven distribution.
fn pattern(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9u32;
    (0..len)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if index % 5 == 0 {
                (state >> 24) as u8
            } else {
                (state >> 29) as u8
            }
        })
        .collect()
}
fn direct(input: &[u8], block_bytes: usize) -> Vec<[u32; BINS]> {
    input
        .chunks(block_bytes)
        .map(|block| {
            let mut counts = [0u32; BINS];
            for &byte in block {
                counts[byte as usize] += 1;
            }
            counts
        })
        .collect()
}
const CASES: &[(usize, u32)] = &[
    (0, 1024),
    (1, 1024),
    (1023, 1024),
    (1024, 1024),
    (1025, 1024),
    (300_000, 128 << 10),
    (70_000, 1),
    (5000, 4099),
    (3 * (128 << 10), 128 << 10),
];

const KERNELS: [Histogram; 2] = [Histogram::Shared, Histogram::Global];

fn check(device: &Device) {
    for &(len, block_bytes) in CASES {
        let input = pattern(len);
        let expected = direct(&input, block_bytes as usize);
        for kernel in KERNELS {
            let counts = block_histograms_with(device, &input, block_bytes, kernel).unwrap();
            assert_eq!(counts, expected, "{kernel:?} len {len} block {block_bytes}");
        }
    }
    assert_eq!(
        block_histograms(device, &pattern(5000), 4099).unwrap(),
        direct(&pattern(5000), 4099)
    );
    assert!(block_histograms(device, &[1, 2, 3], 0).is_err());
    assert!(block_histograms(device, &[1, 2, 3], (128 << 10) + 1).is_err());
}

#[test]
fn cpu_owner_counts_every_block() {
    check(&Device::Cpu);
}

#[test]
fn summaries_follow_the_counts() {
    let mut counts = [0u32; BINS];
    counts[7] = 16;
    let one = summarize(&counts);
    assert_eq!((one.bytes, one.distinct, one.entropy_bits), (16, 1, 0.0));
    counts[9] = 16;
    let two = summarize(&counts);
    assert_eq!((two.bytes, two.distinct, two.entropy_bits), (32, 2, 1.0));
    assert_eq!(
        summarize(&[0; BINS]),
        clumsy_misc::zstd::Summary {
            bytes: 0,
            distinct: 0,
            entropy_bits: 0.0
        }
    );
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod gpu {
    use super::*;
    use clumsy_compute::launch::LaunchDecision;
    use clumsy_misc::MISC;
    use clumsy_misc_kernels::zstd::{
        BLOCK_WORKGROUP_SIZE,
        HistogramArgs,
        shared::BINS_REGION,
    };

    #[test]
    fn the_symbol_table_declares_both_histogram_entries() {
        for backend in [clumsy_kernels::BackendKey::CUDA, clumsy_kernels::BackendKey::HIP] {
            clumsy_kernels::catalogue::with_variant(&MISC, backend, |_, variant| {
                // A backend without a published image has no direct variant.
                let Some(variant) = variant else { return };
                assert_eq!(variant.backend(), backend);
                for kernel in KERNELS {
                    let symbol = variant
                        .symbol(kernel.kernel().name())
                        .unwrap_or_else(|| panic!("misc declares {kernel:?} for {backend}"));
                    assert_eq!(symbol.parameter_bytes, size_of::<HistogramArgs>());
                    assert!(symbol.parameter_align >= align_of::<HistogramArgs>());
                }
                assert!(variant.symbol("clumsy_zstd_missing").is_none());
            });
        }
    }

    // Planning is metadata only: null addresses never reach the device.
    fn plans(device: &Device) {
        let args = HistogramArgs {
            input: Global::new(std::ptr::null()),
            histograms: Global::new_mut(std::ptr::null_mut()),
            len: 300_000,
            block_bytes: 128 << 10,
        };
        for kernel in KERNELS {
            let typed = kernel.kernel();
            let LaunchDecision::Run(plan) = device.plan(&MISC, &typed, &args, &()).unwrap() else {
                panic!("a nonempty input runs")
            };
            let shared = if kernel == Histogram::Shared {
                BINS_REGION.end()
            } else {
                0
            };
            assert_eq!(
                (
                    plan.config.workgroup_count,
                    plan.config.workgroup_size,
                    plan.config.dynamic_shared_bytes,
                    plan.work_items
                ),
                ([3, 1, 1], [BLOCK_WORKGROUP_SIZE, 1, 1], shared, 3),
                "{kernel:?}"
            );
            let empty = HistogramArgs { len: 0, ..args };
            assert_eq!(device.plan(&MISC, &typed, &empty, &()).unwrap(), LaunchDecision::Skip);
            let oversized = HistogramArgs {
                block_bytes: (128 << 10) + 1,
                ..args
            };
            assert!(device.plan(&MISC, &typed, &oversized, &()).is_err());
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn cuda_owner_matches_the_host_entry() {
        let device = clumsy_misc::DeviceSelector::Cuda(0).open_with_env_images().unwrap();
        plans(&device);
        check(&device);
        // The module stays loaded; a second pass reuses it.
        check(&device);
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
    fn hip_owner_matches_the_host_entry() {
        let device = clumsy_misc::DeviceSelector::Hip(0).open_with_env_images().unwrap();
        plans(&device);
        check(&device);
        check(&device);
    }
}

mod frames {
    //! Frames decode with libzstd, and with the zstd command when it is installed,
    //! back to the input: on the CPU owner always, on each GPU owner when present.
    use super::*;
    use clumsy_misc::zstd::{
        CompressOptions,
        Encoder,
        Parse,
        compress,
        compress_resident,
        compress_resident_with,
    };

    fn text(len: usize) -> Vec<u8> {
        let words = [
            "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ", "zstd ", "frame ", "block ",
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut out = Vec::with_capacity(len + 16);
        while out.len() < len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.extend_from_slice(words[(state % words.len() as u64) as usize].as_bytes());
            if state.is_multiple_of(97) {
                out.push(b'\n');
            }
        }
        out.truncate(len);
        out
    }
    fn random(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect()
    }
    fn decoded_by_the_command(frame: &[u8]) -> Option<Vec<u8>> {
        use std::io::Write;
        let mut child = std::process::Command::new("zstd")
            .args(["-d", "-c", "-q"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .ok()?;
        child.stdin.take().unwrap().write_all(frame).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "zstd -d: {}",
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
        Some(output.stdout)
    }
    fn roundtrip(device: &Device, input: &[u8], options: &CompressOptions, label: &str) -> usize {
        let frame = compress(device, input, options).unwrap();
        assert_eq!(&frame[..4], &0xFD2F_B528u32.to_le_bytes(), "{label}: magic");
        let decoded =
            libzstd::stream::decode_all(&frame[..]).unwrap_or_else(|error| panic!("{label}: libzstd: {error}"));
        assert!(
            decoded == input,
            "{label}: libzstd decodes {} bytes that differ",
            decoded.len()
        );
        if let Some(decoded) = decoded_by_the_command(&frame) {
            assert!(decoded == input, "{label}: zstd -d differs");
        }
        frame.len()
    }
    fn check(device: &Device) {
        let defaults = CompressOptions::default();
        let small_blocks = CompressOptions {
            block_log: 12,
            ..defaults
        };
        let greedy = CompressOptions {
            parse: Parse::Greedy,
            ..defaults
        };
        let lazy = CompressOptions {
            parse: Parse::Lazy,
            ..defaults
        };
        let real = include_bytes!("../../Cargo.lock").to_vec();
        roundtrip(device, b"", &defaults, "empty");
        roundtrip(device, b"a", &defaults, "one byte");
        roundtrip(device, b"abcd", &defaults, "one prefix");
        roundtrip(device, b"abcabcabcabcabcabcabcabc", &defaults, "short repeat");
        for &(len, label, bound) in &[
            (300usize, "tiny text", 300usize),
            (5000, "text", 2500),
            (300_000, "text over blocks", 150_000),
        ] {
            let compressed = roundtrip(device, &text(len), &defaults, label);
            assert!(compressed < bound, "{label}: {compressed} bytes for {len}");
            roundtrip(device, &text(len), &small_blocks, &format!("{label}, 4 KiB blocks"));
            let greedy_size = roundtrip(device, &text(len), &greedy, &format!("{label}, greedy"));
            let lazy_size = roundtrip(device, &text(len), &lazy, &format!("{label}, lazy"));
            assert!(
                compressed <= lazy_size && lazy_size <= greedy_size + len / 100,
                "{label}: optimal {compressed}, lazy {lazy_size}, greedy {greedy_size}"
            );
        }
        // Every byte value above 128 present and compressible: the weight table must be FSE-coded.
        let shifted: Vec<u8> = text(60_000).iter().map(|byte| byte | 0x80).collect();
        let shifted_size = roundtrip(device, &shifted, &defaults, "text above 128");
        assert!(shifted_size < 30_000, "text above 128: {shifted_size} bytes");
        let mut chunks = random(4096);
        for _ in 0..40 {
            let more: Vec<u8> = chunks[..4096].to_vec();
            chunks.extend_from_slice(&more);
        }
        let chunk_size = roundtrip(device, &chunks, &defaults, "repeated noise");
        assert!(chunk_size < 20_000, "repeated noise: {chunk_size} bytes");
        let zeros = roundtrip(device, &vec![0u8; 300_000], &defaults, "zeros");
        assert!(zeros < 400, "zeros: {zeros} bytes");
        let noise = roundtrip(device, &random(200_000), &defaults, "random");
        assert!(
            noise <= 200_000 + 3 * 2 + 16,
            "random: {noise} bytes should be stored raw"
        );
        let real_size = roundtrip(device, &real, &defaults, "real file");
        roundtrip(
            device,
            &real,
            &CompressOptions { passes: 2, ..defaults },
            "real file, two passes",
        );
        // Decoders verify the checksum, so these roundtrips check it; the known values check the hash itself.
        let bare = roundtrip(
            device,
            &real,
            &CompressOptions {
                checksum: false,
                ..defaults
            },
            "real file without checksum",
        );
        assert_eq!(bare + 4, real_size, "the checksum is four bytes");
        assert_eq!(
            roundtrip(
                device,
                b"",
                &CompressOptions {
                    checksum: false,
                    ..defaults
                },
                "empty without checksum"
            ) + 4,
            roundtrip(device, b"", &defaults, "empty with checksum")
        );
        let counting: Vec<u8> = (0..100).collect();
        for (input, hash) in [
            (&b""[..], 0xEF46_DB37_51D8_E999u64),
            (b"a", 0xD24E_C4F1_A98C_6E5B),
            (b"abc", 0x44BC_2CF5_AD77_0999),
            (b"*", 0x0A9E_DECE_BEB0_3AE4),
            (b"Hello, world!\0", 0x7B06_C531_EA43_E89F),
            (&counting, 0x6AC1_E580_3216_6597),
        ] {
            assert_eq!(clumsy_misc::zstd::xxh64(input), hash, "xxh64 of {input:?}");
        }
        // Format thresholds: literal counts around the raw and Huffman header sizes
        // and the one-or-four-streams choice, sequence counts around the count
        // header sizes, a block of matches alone, and an offset of exactly the window.
        // A little-endian counter repeats no three bytes, so it is exactly that many
        // literals, and its skewed high bytes make them Huffman-coded; the same
        // counter between `xyz` groups makes every group but the first one sequence.
        let counter = |count: usize| -> Vec<u8> { (0..count as u16).flat_map(u16::to_le_bytes).collect() };
        for literals in [30usize, 32, 254, 256, 1022, 1024, 4094, 4096, 16382, 16384] {
            let mut input = counter(literals / 2);
            input.extend_from_slice(&b"the end of the literals ".repeat(16));
            roundtrip(
                device,
                &input,
                &defaults,
                &format!("{literals} literals before matches"),
            );
        }
        for sequences in [126usize, 127, 128, 129, 0x7EFF, 0x7F00, 0x7F01] {
            let mut input = Vec::new();
            for group in 0..=sequences as u16 {
                input.extend_from_slice(&group.to_le_bytes());
                input.extend_from_slice(b"xyz");
            }
            roundtrip(device, &input, &defaults, &format!("{sequences} short sequences"));
        }
        roundtrip(device, &text(4096).repeat(40), &small_blocks, "blocks of matches alone");
        let mut window_edge = random(1024);
        window_edge.extend_from_within(..64);
        window_edge.extend_from_slice(&random(256));
        let tiny_window = CompressOptions {
            block_log: 10,
            matches: clumsy_misc::lz::MatchOptions {
                window_log: 10,
                ..defaults.matches
            },
            ..defaults
        };
        roundtrip(device, &window_edge, &tiny_window, "offset at the window");
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    block_log: 12,
                    ..tiny_window
                }
            )
            .is_err()
        );
        let four_size = roundtrip(
            device,
            &real,
            &CompressOptions {
                min_match: 4,
                ..defaults
            },
            "real file, matches from four bytes",
        );
        assert!(
            real_size <= four_size,
            "real file: three-byte matches {real_size} bytes, four-byte {four_size}"
        );
        assert!(compress(device, b"abc", &CompressOptions { passes: 0, ..defaults }).is_err());
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    min_match: 2,
                    ..defaults
                }
            )
            .is_err()
        );
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    min_match: 5,
                    ..defaults
                }
            )
            .is_err()
        );
        // Segments with a window of context reproduce the unsegmented frame exactly.
        let narrow = CompressOptions {
            block_log: 12,
            matches: clumsy_misc::lz::MatchOptions {
                window_log: 13,
                ..defaults.matches
            },
            ..defaults
        };
        let whole = compress(device, &text(300_000), &narrow).unwrap();
        for segment_log in [13, 14, 17] {
            let segmented = compress(device, &text(300_000), &CompressOptions { segment_log, ..narrow }).unwrap();
            assert!(
                segmented == whole,
                "segment log {segment_log}: {} bytes against {}",
                segmented.len(),
                whole.len()
            );
        }
        let segmented_real = compress(
            device,
            &real,
            &CompressOptions {
                segment_log: 14,
                ..narrow
            },
        )
        .unwrap();
        assert!(
            segmented_real == compress(device, &real, &narrow).unwrap(),
            "real file in 16 KiB segments"
        );
        roundtrip(
            device,
            &text(100_000),
            &CompressOptions {
                segment_log: 13,
                ..narrow
            },
            "segments of 8 KiB",
        );
        let reference = libzstd::bulk::compress(&real, 1).unwrap().len();
        assert!(
            real_size < reference * 2,
            "real file: {real_size} bytes against libzstd level 1's {reference}"
        );
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    block_log: 18,
                    ..defaults
                }
            )
            .is_err()
        );
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    segment_log: 16,
                    ..defaults
                }
            )
            .is_err()
        );
        assert!(
            compress(
                device,
                b"abc",
                &CompressOptions {
                    matches: clumsy_misc::lz::MatchOptions {
                        window_log: 26,
                        ..defaults.matches
                    },
                    ..defaults
                }
            )
            .is_err()
        );
    }

    /// The resident entry, draining its frame through `chunk`-byte outputs, writes what `compress` writes.
    fn check_resident(device: &Device) {
        let defaults = CompressOptions::default();
        let narrow = CompressOptions {
            block_log: 12,
            matches: clumsy_misc::lz::MatchOptions {
                window_log: 13,
                ..defaults.matches
            },
            segment_log: 14,
            ..defaults
        };
        let real = include_bytes!("../../Cargo.lock").to_vec();
        let cases = [
            (text(150_000), defaults, "text"),
            (real.clone(), defaults, "real file"),
            (random(5000), defaults, "random"),
            (vec![0u8; 100_000], defaults, "zeros"),
            (Vec::new(), defaults, "empty"),
            (b"a".to_vec(), defaults, "one byte"),
            (text(100_000), narrow, "text in 4 KiB blocks and 16 KiB segments"),
            (
                real.clone(),
                CompressOptions {
                    parse: Parse::Lazy,
                    ..narrow
                },
                "lazy",
            ),
            (
                real.clone(),
                CompressOptions {
                    checksum: false,
                    min_match: 4,
                    ..defaults
                },
                "no checksum, matches from four bytes",
            ),
            // Segments of 16 bytes carry a partial checksum stripe from one to the next.
            (
                text(5000),
                CompressOptions {
                    block_log: 4,
                    segment_log: 4,
                    matches: clumsy_misc::lz::MatchOptions {
                        window_log: 10,
                        ..defaults.matches
                    },
                    ..defaults
                },
                "16-byte blocks and segments",
            ),
        ];
        for (input, options, label) in &cases {
            let whole = compress(device, input, options).unwrap();
            for chunk in [1 << 20, 4096, 1000] {
                let resident = compress_resident(device, input, options, chunk).unwrap();
                assert!(
                    resident == whole,
                    "{label}, {chunk}-byte output: {} bytes against {}",
                    resident.len(),
                    whole.len()
                );
            }
        }
        // Outputs smaller than the header and than the empty block with its checksum.
        for (input, chunk) in [(&b"abc"[..], 1usize), (b"abc", 5), (b"", 1), (b"", 3)] {
            assert!(
                compress_resident(device, input, &defaults, chunk).unwrap()
                    == compress(device, input, &defaults).unwrap(),
                "{input:?} in {chunk}-byte rounds"
            );
        }
        // A single workgroup runs every phase alone.
        let mut single = Encoder::new(device, &narrow, Some(60_000)).unwrap();
        single.set_grid(1);
        assert!(
            compress_resident_with(&mut single, &text(60_000), 4096).unwrap()
                == compress(device, &text(60_000), &narrow).unwrap(),
            "one workgroup"
        );
        assert!(compress_resident(device, b"abc", &defaults, 0).is_err());
        assert!(compress_resident(device, b"abc", &CompressOptions { passes: 0, ..defaults }, 4096).is_err());
    }
    #[test]
    fn cpu_sequence_tables_and_small_frame_decode() {
        use clumsy_misc_kernels::zstd::sequences::{
            COMPRESSED,
            Counted,
            Defaults,
            LL_DEFAULTS,
            ML_DEFAULTS,
            OF_DEFAULTS,
            choose,
        };
        fn field<const STATES: usize, const SYMBOLS: usize>(defaults: &Defaults<'_, STATES, SYMBOLS>) {
            let mut counts = [0; SYMBOLS];
            counts[0] = 1024;
            counts[SYMBOLS / 2] = 512;
            counts[SYMBOLS - 1] = 512;
            let counted = Counted {
                counts,
                nb_seq: 2048,
                last: SYMBOLS - 1,
            };
            let mut bytes = [0xA5u8; 162];
            // Distinct symbols force cost estimation through the private
            // scratch writer. The skew makes a custom table worthwhile.
            let (written, field) = unsafe { choose(defaults, &counted, &bytes.as_mut_ptr(), 1, 160).unwrap() };
            assert_eq!(field.mode, COMPRESSED);
            assert!((1..=160).contains(&written));
            assert_eq!(u32::from(bytes[1] & 15) + 5, field.table.table_log);
            assert_eq!(bytes[0], 0xA5);
            assert!(bytes[1 + written..].iter().all(|&byte| byte == 0xA5));
        }
        field(&LL_DEFAULTS);
        field(&ML_DEFAULTS);
        field(&OF_DEFAULTS);
        let input = text(2048);
        let frame = compress(&Device::Cpu, &input, &CompressOptions::default()).unwrap();
        assert_eq!(libzstd::stream::decode_all(&frame[..]).unwrap(), input);
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn partial_output_slots_match_cpu(selector: clumsy_misc::DeviceSelector) {
        let device = selector.open_with_env_images().unwrap();
        let options = CompressOptions {
            block_log: 10,
            parse: Parse::Greedy,
            ..CompressOptions::default()
        };
        // A compressed block and a one-byte raw block share one readback. Initcheck
        // checks the unused slot bytes too, which frame comparison cannot see.
        let mut input = vec![b'x'; 1 << options.block_log];
        input.push(b'y');
        let frame = compress(&device, &input, &options).unwrap();
        assert_eq!(frame, compress(&Device::Cpu, &input, &options).unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA; run under compute-sanitizer --tool initcheck --error-exitcode 1"]
    fn cuda_partial_output_slots() {
        partial_output_slots_match_cpu(clumsy_misc::DeviceSelector::Cuda(0));
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
    fn hip_partial_output_slots() {
        partial_output_slots_match_cpu(clumsy_misc::DeviceSelector::Hip(0));
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[test]
    #[ignore = "focused native resident-sort barrier check; set CLUMSY_DEVICE and CLUMSY_KERNEL_IMAGES"]
    fn resident_sort_crosses_count_chunks_with_one_and_many_workgroups() {
        use clumsy_compute::launch::LaunchDecision;
        let device = Device::from_env().unwrap();
        assert!(!matches!(device, Device::Cpu), "this check needs a native owner");
        let options = CompressOptions {
            segment_log: 17,
            ..CompressOptions::default()
        };
        // Nineteen sort tiles produce more than 256 digit-count words, with
        // both a partial tile and a partial count chunk. Each of the frame
        // workgroup's 64 work-items executes four logical sort workers.
        for input in [text(18 * 4096 + 17), random(18 * 4096 + 17)] {
            let reference = compress(&device, &input, &options).unwrap();
            for grid in [0, 1] {
                let mut encoder = Encoder::new(&device, &options, Some(input.len() as u64)).unwrap();
                encoder.set_grid(grid);
                let LaunchDecision::Run(plan) = encoder.plan().unwrap() else {
                    panic!("resident sort entry must run")
                };
                assert_eq!(plan.config.workgroup_size, [64, 1, 1]);
                assert!(plan.config.cooperative);
                if grid == 0 {
                    assert!(
                        plan.config.workgroup_count[0] > 1,
                        "multi-workgroup case needs multiple resident workgroups"
                    );
                } else {
                    assert_eq!(plan.config.workgroup_count[0], 1);
                }
                let frame = compress_resident_with(&mut encoder, &input, 4096).unwrap();
                assert_eq!(frame, reference, "grid {grid}");
                assert_eq!(libzstd::stream::decode_all(&frame[..]).unwrap(), input);
            }
        }
    }

    /// Bytes of a frame's header, from its descriptor.
    fn header_len(frame: &[u8]) -> usize {
        let descriptor = frame[4];
        let single = descriptor & 0x20 != 0;
        5 + usize::from(!single)
            + match descriptor >> 6 {
                0 => usize::from(single),
                1 => 2,
                2 => 4,
                _ => 8,
            }
    }
    /// Feed `len` bytes of content `piece` at a time, draining after each feed
    /// until a round leaves room in its `capacity`-byte output; `round` runs one
    /// round over the first `fed` bytes and returns what it delivered and whether
    /// the frame finished.
    fn stream(
        len: usize,
        piece: usize,
        capacity: usize,
        mut round: impl FnMut(usize, bool) -> (Vec<u8>, bool),
    ) -> Vec<u8> {
        let mut frame = Vec::new();
        let mut fed = 0;
        loop {
            fed = (fed + piece).min(len);
            loop {
                let (bytes, finished) = round(fed, fed == len);
                let full = bytes.len() == capacity;
                frame.extend_from_slice(&bytes);
                if finished {
                    return frame;
                }
                if !full {
                    break;
                }
            }
            assert!(fed < len, "the frame did not finish after the last piece");
        }
    }
    /// A streamed frame of unknown size: six header bytes without the size, then
    /// exactly the one-shot frame's blocks and checksum.
    fn streamed_like_whole(device: &Device, input: &[u8], options: &CompressOptions, frame: &[u8], label: &str) {
        let whole = compress(device, input, options).unwrap();
        assert_eq!(header_len(frame), 6, "{label}: the header leaves the size out");
        assert!(
            frame[6..] == whole[header_len(&whole)..],
            "{label}: {} bytes after the header against {}",
            frame.len() - 6,
            whole.len() - header_len(&whole)
        );
        let decoded = libzstd::stream::decode_all(frame).unwrap_or_else(|error| panic!("{label}: libzstd: {error}"));
        assert!(
            decoded == input,
            "{label}: libzstd decodes {} bytes that differ",
            decoded.len()
        );
        if let Some(decoded) = decoded_by_the_command(frame) {
            assert!(decoded == input, "{label}: zstd -d differs");
        }
    }
    fn check_stream(device: &Device) {
        let defaults = CompressOptions::default();
        let narrow = CompressOptions {
            block_log: 12,
            matches: clumsy_misc::lz::MatchOptions {
                window_log: 13,
                ..defaults.matches
            },
            segment_log: 14,
            ..defaults
        };
        let input = text(100_000);
        for (piece, slide) in [(1000usize, false), (4097, false), (40_000, true)] {
            let mut output = vec![0u8; 3000];
            let mut encoder = Encoder::new(device, &narrow, None).unwrap();
            let frame = stream(input.len(), piece, output.len(), |fed, final_input| {
                // Sliding keeps only the window of whole blocks before the consumed position.
                let base = if slide {
                    (encoder.consumed() as usize).saturating_sub(1 << 13) / 4096 * 4096
                } else {
                    0
                };
                let round = encoder
                    .round_host(&input[base..fed], base as u64, final_input, &mut output)
                    .unwrap();
                (output[..round.delivered].to_vec(), round.finished)
            });
            streamed_like_whole(
                device,
                &input,
                &narrow,
                &frame,
                &format!("{piece}-byte pieces{}", if slide { ", sliding" } else { "" }),
            );
            assert!(
                encoder.round_host(&input, 0, true, &mut output).is_err(),
                "a finished frame takes no more"
            );
            encoder.restart().unwrap();
            assert!(
                compress_resident_with(&mut encoder, &input, 4096).unwrap() == frame,
                "{piece}-byte pieces: restarted"
            );
        }
        let mut empty = Encoder::new(device, &narrow, None).unwrap();
        let mut output = [0u8; 64];
        let frame = stream(0, 1, output.len(), |_, final_input| {
            let round = empty.round_host(&[], 0, final_input, &mut output).unwrap();
            (output[..round.delivered].to_vec(), round.finished)
        });
        streamed_like_whole(device, b"", &narrow, &frame, "empty");
        // A pledged size, fed in pieces, writes the one-shot frame exactly.
        let mut pledged = Encoder::new(device, &narrow, Some(input.len() as u64)).unwrap();
        let mut output = vec![0u8; 3000];
        let frame = stream(input.len(), 4097, output.len(), |fed, final_input| {
            let round = pledged.round_host(&input[..fed], 0, final_input, &mut output).unwrap();
            (output[..round.delivered].to_vec(), round.finished)
        });
        assert!(
            frame == compress(device, &input, &narrow).unwrap(),
            "pledged size in pieces"
        );
        assert!(
            Encoder::new(device, &defaults, Some(2))
                .unwrap()
                .round_host(b"abc", 0, true, &mut output)
                .is_err(),
            "more content than pledged"
        );
        assert!(
            Encoder::new(device, &defaults, None)
                .unwrap()
                .round_host(b"abc", 4096, false, &mut output)
                .is_err(),
            "content past the consumed position"
        );
        assert!(
            Encoder::new(device, &defaults, None)
                .unwrap()
                .round_host(b"abc", 0, false, &mut [])
                .is_err(),
            "no output room"
        );
        // Content may not shrink, and the end, once declared, is fixed.
        let mut small = [0u8; 8];
        let mut shrinking = Encoder::new(device, &narrow, None).unwrap();
        shrinking.round_host(&input[..20_000], 0, false, &mut small).unwrap();
        // Shrinking to a point past the consumed position is rejected for the shrinking alone.
        assert!(
            shrinking.consumed() <= 18_000,
            "the lookahead holds back the last blocks"
        );
        assert!(
            shrinking.round_host(&input[..18_000], 0, true, &mut small).is_err(),
            "content shrank"
        );
        // A rejected round declares nothing: the pledged size still accepts the right content.
        let mut pledged = Encoder::new(device, &defaults, Some(2)).unwrap();
        assert!(
            pledged.round_host(b"abc", 0, true, &mut small).is_err(),
            "more content than pledged"
        );
        assert!(
            pledged.round_host(b"ab", 0, true, &mut small).is_ok(),
            "the pledged content after a rejected round"
        );
        let mut declared = Encoder::new(device, &narrow, None).unwrap();
        assert!(
            !declared
                .round_host(&input[..10_000], 0, true, &mut small)
                .unwrap()
                .finished,
            "the frame outgrows eight bytes"
        );
        assert!(
            declared.round_host(&input[..20_000], 0, true, &mut small).is_err(),
            "content after the end"
        );
        assert!(
            declared.round_host(&input[..10_000], 0, false, &mut small).is_err(),
            "the end withdrawn"
        );
        assert!(
            declared.round_host(&input[..10_000], 0, true, &mut small).is_ok(),
            "the end repeated"
        );
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn check_stream_device(device: &Device) {
        use clumsy_compute::launch::LaunchDecision;
        use clumsy_misc::buffer::Buffer;
        let defaults = CompressOptions::default();
        let narrow = CompressOptions {
            block_log: 12,
            matches: clumsy_misc::lz::MatchOptions {
                window_log: 13,
                ..defaults.matches
            },
            segment_log: 14,
            ..defaults
        };
        let input = text(200_000);
        let source = Buffer::upload(device, &input).unwrap();
        let mut output = Buffer::upload(device, &[0u8; 3000]).unwrap();
        let mut encoder = Encoder::new(device, &narrow, None).unwrap();
        let frame = stream(input.len(), 4097, 3000, |fed, final_input| {
            let round = encoder.round_device(&source, 0, fed, final_input, &mut output).unwrap();
            // The upload initialized every byte.
            (
                unsafe { output.download().unwrap() }[..round.delivered].to_vec(),
                round.finished,
            )
        });
        streamed_like_whole(device, &input, &narrow, &frame, "4097-byte pieces on the device");
        let LaunchDecision::Run(plan) = encoder.plan().unwrap() else {
            panic!("the frame entry runs")
        };
        assert_eq!(
            (plan.config.workgroup_size, plan.config.dynamic_shared_bytes),
            ([64, 1, 1], clumsy_misc_kernels::zstd::frame::SHARED)
        );
        // The driver sized the grid; a device without cooperative launches says so in the plan.
        assert!(plan.config.workgroup_count[0] >= 1, "{plan:?}");
        #[cfg(feature = "cuda")]
        if matches!(device, Device::Cuda(_)) {
            assert!(plan.config.cooperative, "{plan:?}");
        }
    }

    // Manual-only slow CPU compression; --include-ignored must not select it.
    // #[test]
    #[allow(dead_code)]
    fn cpu_owner_frames_decode() {
        check(&Device::Cpu);
    }
    // Manual-only slow CPU compression; --include-ignored must not select it.
    // #[test]
    #[allow(dead_code)]
    fn cpu_owner_resident_frames_match() {
        check_resident(&Device::Cpu);
        check_stream(&Device::Cpu);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn cuda_owner_frames_decode() {
        check(&clumsy_misc::DeviceSelector::Cuda(0).open_with_env_images().unwrap());
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device; run explicitly with --ignored"]
    fn cuda_owner_resident_frames_match() {
        let device = clumsy_misc::DeviceSelector::Cuda(0).open_with_env_images().unwrap();
        check_resident(&device);
        check_stream_device(&device);
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
    fn hip_owner_frames_decode() {
        check(&clumsy_misc::DeviceSelector::Hip(0).open_with_env_images().unwrap());
    }
    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
    fn hip_owner_resident_frames_match() {
        let device = clumsy_misc::DeviceSelector::Hip(0).open_with_env_images().unwrap();
        check_resident(&device);
        check_stream_device(&device);
    }
}
