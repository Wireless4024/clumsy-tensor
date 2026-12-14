//! The match finder against a direct search with the same contract: on the CPU
//! owner always, on each GPU owner when one is present.
use clumsy_misc::Device;
use clumsy_misc::lz::{
    MatchOptions,
    Matches,
    find_matches,
};
use clumsy_misc_kernels::lz::{
    CANDIDATES,
    MIN_MATCH,
    SHORT_MATCH,
    SHORT_WINDOW,
    SLOT_WORDS,
    hash_words,
};
use std::collections::HashMap;

fn prefix_hash(input: &[u8], at: usize, prefix: usize, bits: u32) -> u32 {
    let words: Vec<u32> = input[at..at + prefix]
        .chunks(4)
        .map(|word| {
            let mut padded = [0u8; 4];
            padded[..word.len()].copy_from_slice(word);
            u32::from_le_bytes(padded)
        })
        .collect();
    hash_words(&words, bits)
}
// The slot policy: the nearest match and the longest `CANDIDATES - 1` of a list in increasing length.
fn policy(kept: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if kept.len() <= CANDIDATES {
        return kept.to_vec();
    }
    let mut out = vec![kept[0]];
    out.extend_from_slice(&kept[kept.len() - (CANDIDATES - 1)..]);
    out
}
fn direct(input: &[u8], options: &MatchOptions) -> Matches {
    let len = input.len();
    let window = 1usize << options.window_log;
    let mut matches = Matches {
        words: vec![0; len * SLOT_WORDS],
    };
    let mut per_position: Vec<Vec<(usize, usize)>> = vec![Vec::new(); len];
    for (tier, &prefix) in options.tiers().iter().enumerate() {
        let prefix = prefix as usize;
        let short = prefix == SHORT_MATCH;
        let bits = if prefix == MIN_MATCH {
            options.hash_bits
        } else {
            options.long_hash_bits
        };
        let (window, depth, min_match) = if short {
            (window.min(SHORT_WINDOW as usize), 1, SHORT_MATCH)
        } else {
            (window, options.depth as usize, MIN_MATCH)
        };
        let entries = len.saturating_sub(prefix - 1);
        let mut buckets: HashMap<u32, Vec<usize>> = HashMap::new();
        for at in 0..entries {
            buckets
                .entry(prefix_hash(input, at, prefix, bits))
                .or_default()
                .push(at);
        }
        for at in 0..entries {
            let bucket = &buckets[&prefix_hash(input, at, prefix, bits)];
            let index = bucket.binary_search(&at).unwrap();
            let limit = (len - at).min(options.sufficient as usize);
            let mut best_len = 0usize;
            let mut kept: Vec<(usize, usize)> = Vec::new();
            for &earlier in bucket[index.saturating_sub(depth)..index].iter().rev() {
                if at - earlier > window || best_len == limit {
                    break;
                }
                let length = input[at..at + limit]
                    .iter()
                    .zip(&input[earlier..earlier + limit])
                    .take_while(|(a, b)| a == b)
                    .count();
                if length >= min_match && length > best_len {
                    best_len = length;
                    kept.push((length, at - earlier));
                }
            }
            let kept = policy(&kept);
            if tier == 0 {
                per_position[at] = kept;
                continue;
            }
            // Merge: the union's matches that no other beats on both length and offset.
            let mut union = per_position[at].clone();
            union.extend(kept);
            union.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let mut frontier = Vec::new();
            let mut nearest = usize::MAX;
            for &(length, offset) in union.iter().rev() {
                if offset < nearest {
                    nearest = offset;
                    frontier.push((length, offset));
                }
            }
            frontier.reverse();
            per_position[at] = policy(&frontier);
        }
    }
    for (at, kept) in per_position.iter().enumerate() {
        assert!(
            kept.windows(2)
                .all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1),
            "{at}: {kept:?}"
        );
        for (slot, &(length, offset)) in kept.iter().enumerate() {
            matches.words[at * SLOT_WORDS + slot] = length as u32;
            matches.words[at * SLOT_WORDS + CANDIDATES + slot] = offset as u32;
        }
    }
    matches
}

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

fn check(device: &Device, large: usize) {
    let defaults = MatchOptions::default();
    let single = MatchOptions {
        prefixes: [4, 0, 0, 0, 0],
        ..defaults
    };
    let narrow = MatchOptions {
        window_log: 10,
        hash_bits: 12,
        long_hash_bits: 14,
        depth: 3,
        sufficient: 8,
        prefixes: [3, 4, 8, 0, 0],
    };
    let deep = MatchOptions {
        hash_bits: 10,
        long_hash_bits: 12,
        ..defaults
    };
    let real = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.lock")).unwrap();
    let cases: Vec<(&str, Vec<u8>, MatchOptions)> = vec![
        ("empty", Vec::new(), defaults),
        ("two", b"ab".to_vec(), defaults),
        ("short", b"abc".to_vec(), defaults),
        ("four", b"abcd".to_vec(), defaults),
        ("seven", b"abcdefg".to_vec(), defaults),
        ("text", text(50_000), defaults),
        ("text single", text(50_000), single),
        ("text narrow", text(50_000), narrow),
        ("text few buckets", text(50_000), deep),
        ("random", random(30_000), defaults),
        ("zeros", vec![0; 70_000], defaults),
        ("zeros narrow", vec![0; 70_000], narrow),
        ("real", real.clone(), defaults),
        ("real single", real.clone(), single),
        ("real narrow", real.clone(), narrow),
        ("real few buckets", real, deep),
        ("large text", text(large), defaults),
        ("large text narrow", text(large), narrow),
    ];
    for (label, input, options) in &cases {
        assert_eq!(
            &find_matches(device, input, options).unwrap(),
            &direct(input, options),
            "{label}"
        );
    }
    assert!(
        find_matches(
            device,
            b"abcd",
            &MatchOptions {
                window_log: 0,
                ..defaults
            }
        )
        .is_err()
    );
    assert!(
        find_matches(
            device,
            b"abcd",
            &MatchOptions {
                hash_bits: 33,
                ..defaults
            }
        )
        .is_err()
    );
    assert!(find_matches(device, b"abcd", &MatchOptions { depth: 0, ..defaults }).is_err());
    assert!(
        find_matches(
            device,
            b"abcd",
            &MatchOptions {
                sufficient: 3,
                ..defaults
            }
        )
        .is_err()
    );
    for prefixes in [
        [0, 0, 0, 0, 0],
        [8, 4, 0, 0, 0],
        [4, 6, 0, 0, 0],
        [4, 0, 8, 0, 0],
        [4, 36, 0, 0, 0],
        [2, 4, 0, 0, 0],
        [3, 3, 0, 0, 0],
    ] {
        assert!(
            find_matches(device, b"abcd", &MatchOptions { prefixes, ..defaults }).is_err(),
            "{prefixes:?}"
        );
    }
}

#[test]
fn cpu_owner_finds_the_same_matches() {
    check(&Device::Cpu, 100_000);
}

#[test]
fn zeros_match_to_the_end_at_offset_one() {
    let matches = find_matches(&Device::Cpu, &[0; 5000], &MatchOptions::default()).unwrap();
    assert_eq!(matches.longest(0), (0, 0));
    assert_eq!(matches.longest(1), (256, 1));
    assert_eq!(matches.longest(4996), (4, 1));
    assert_eq!(matches.longest(4997), (3, 1));
    assert_eq!(matches.longest(4998), (0, 0));
    let summary = clumsy_misc::lz::summarize(&matches);
    assert_eq!(
        (
            summary.positions,
            summary.matched,
            summary.max_len,
            summary.mean_log2_off
        ),
        (5000, 4997, 256, 0.0)
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
fn cuda_owner_finds_the_same_matches() {
    check(&Device::cuda(0).unwrap(), 1 << 18);
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
fn hip_owner_finds_the_same_matches() {
    check(&Device::hip(0).unwrap(), 1 << 18);
}
