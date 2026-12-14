//! Byte-pair encoding against a plain reference with the same rules: the CPU
//! owner always, each GPU owner against the CPU owner when one is present.
use clumsy_misc::Device;
use clumsy_misc::bpe::{
    Tokenizer,
    TrainOptions,
    Width,
    decode,
    encode,
    encode_with,
    train,
};
use clumsy_misc::scan::exclusive_scan_of;
use clumsy_misc_kernels::bpe::{
    BASE,
    PIECE,
};
use std::collections::HashMap;

// The chunking rule, spelled out independently of the entries' predicate.
fn class(byte: u8) -> u8 {
    match byte {
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => 0,
        b'A'..=b'Z' | b'a'..=b'z' | 0x80..=0xff => 1,
        b'0'..=b'9' => 2,
        _ => 3,
    }
}
fn natural_start(bytes: &[u8], at: usize) -> bool {
    at == 0 || {
        let (prev, byte) = (bytes[at - 1], bytes[at]);
        let next_word = bytes.get(at + 1).is_some_and(|&next| class(next) != 0);
        if class(byte) == 0 {
            class(prev) != 0 || next_word
        } else {
            prev != b' ' && class(prev) != class(byte)
        }
    }
}
fn pieces(text: &[u8]) -> Vec<Vec<u32>> {
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    for at in 0..text.len() {
        if natural_start(text, at) {
            chunks.push((at, at + 1));
        } else {
            chunks.last_mut().unwrap().1 = at + 1;
        }
    }
    let mut pieces = Vec::new();
    for (start, end) in chunks {
        for piece in text[start..end].chunks(PIECE) {
            pieces.push(piece.iter().map(|&byte| u32::from(byte)).collect());
        }
    }
    pieces
}
fn merge_piece(piece: &mut Vec<u32>, pair: (u32, u32), new: u32) {
    let mut out = Vec::with_capacity(piece.len());
    let mut at = 0;
    while at < piece.len() {
        if at + 1 < piece.len() && (piece[at], piece[at + 1]) == pair {
            out.push(new);
            at += 2;
        } else {
            out.push(piece[at]);
            at += 1;
        }
    }
    *piece = out;
}
fn reference_train(text: &[u8], vocab_size: u32) -> Vec<(u32, u32)> {
    let mut pieces = pieces(text);
    let mut merges = Vec::new();
    while BASE + merges.len() as u32 != vocab_size {
        let mut counts: HashMap<(u32, u32), u64> = HashMap::new();
        for piece in &pieces {
            for pair in piece.windows(2) {
                *counts.entry((pair[0], pair[1])).or_default() += 1;
            }
        }
        // The most frequent pair, the smallest among equals.
        let Some((&pair, _)) = counts
            .iter()
            .max_by_key(|&(&pair, &count)| (count, std::cmp::Reverse(pair)))
        else {
            break;
        };
        let new = BASE + merges.len() as u32;
        for piece in &mut pieces {
            merge_piece(piece, pair, new);
        }
        merges.push(pair);
    }
    merges
}
fn reference_encode(merges: &[(u32, u32)], text: &[u8]) -> Vec<u32> {
    let ranks: HashMap<(u32, u32), u32> = merges
        .iter()
        .enumerate()
        .map(|(rank, &pair)| (pair, rank as u32))
        .collect();
    let mut out = Vec::new();
    for mut piece in pieces(text) {
        while let Some((rank, pair)) = piece
            .windows(2)
            .filter_map(|pair| ranks.get(&(pair[0], pair[1])).map(|&rank| (rank, (pair[0], pair[1]))))
            .min()
        {
            merge_piece(&mut piece, pair, BASE + rank);
        }
        out.extend(piece);
    }
    out
}
fn reference_decode(tokenizer: &Tokenizer, tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|&token| tokenizer.vocab()[token as usize].clone())
        .collect()
}

const PROSE: &[u8] = b"The quick brown fox jumps over the lazy dog. The dog, lazy as ever, sleeps 12 hours a day;\n\
the fox sleeps 8.5 hours and runs 3 miles.\n\n  Indented lines keep their spaces: \"quoted\", (parenthesised) and -- dashed --\n\
tabs\tseparate\tcolumns 1\t22\t333\r\nWindows line endings too. Repetition repetition repetition: the the the fox fox fox.\n";

fn corpus() -> Vec<u8> {
    let mut text = Vec::new();
    for round in 0..40 {
        text.extend_from_slice(PROSE);
        text.extend_from_slice(
            format!("Round {round}: {} bytes so far, {}\n", text.len(), "ab".repeat(round)).as_bytes(),
        );
    }
    text.extend(std::iter::repeat_n(b'a', 3 * PIECE + 5));
    text.extend_from_slice(b"\n");
    text.extend(std::iter::repeat_n(b'b', PIECE));
    text.extend_from_slice(b"\n");
    text.extend(std::iter::repeat_n(b'c', 2 * PIECE));
    text.extend_from_slice(" \u{e9}l\u{e8}ve caf\u{e9} na\u{ef}ve \u{1F600}\u{1F600} ".as_bytes());
    text.extend((0..=255u8).cycle().take(2000));
    text
}

fn check_scan(device: &Device) {
    for len in [
        0usize,
        1,
        2,
        255,
        256,
        257,
        4095,
        4096,
        4097,
        3 * 4096 + 7,
        257 * 4096 + 1,
    ] {
        let words: Vec<u32> = (0..len as u32)
            .map(|at| at.wrapping_mul(2_654_435_761) % 1000)
            .collect();
        let (scanned, total) = exclusive_scan_of(device, &words).unwrap();
        let mut running = 0u32;
        let expected: Vec<u32> = words
            .iter()
            .map(|&word| {
                let before = running;
                running += word;
                before
            })
            .collect();
        assert_eq!(scanned, expected, "scan of {len} words");
        assert_eq!(total, running, "total of {len} words");
    }
}
// Both widths train the same merges; the reference has none.
fn check_training(device: &Device, text: &[u8], vocab_size: u32) -> Tokenizer {
    let merges = reference_train(text, vocab_size);
    let trained = [Width::Narrow, Width::Wide].map(|width| {
        train(
            device,
            text,
            &TrainOptions {
                vocab_size,
                table_bits: 16,
                width: Some(width),
            },
        )
        .unwrap()
    });
    for tokenizer in &trained {
        assert_eq!(
            tokenizer.merges(),
            &merges[..],
            "merges for {} bytes into {vocab_size} tokens",
            text.len()
        );
        assert_eq!(
            tokenizer.vocab(),
            Tokenizer::from_merges(merges.clone()).unwrap().vocab(),
            "byte strings for {} bytes",
            text.len()
        );
    }
    let [narrow, wide] = trained;
    assert_eq!(narrow, wide);
    narrow
}
fn check_coding(device: &Device, tokenizer: &Tokenizer, text: &[u8]) {
    let tokens = encode(device, tokenizer, text).unwrap();
    assert_eq!(
        tokens,
        reference_encode(tokenizer.merges(), text),
        "tokens of {} bytes",
        text.len()
    );
    assert_eq!(
        encode_with(device, tokenizer, text, Width::Wide).unwrap(),
        tokens,
        "wide tokens of {} bytes",
        text.len()
    );
    assert_eq!(
        decode(device, tokenizer, &tokens).unwrap(),
        text,
        "round trip of {} bytes",
        text.len()
    );
    assert_eq!(
        decode(device, tokenizer, &tokens).unwrap(),
        reference_decode(tokenizer, &tokens)
    );
}
fn check(device: &Device) {
    check_scan(device);
    let text = corpus();
    // The corpus runs out of pairs short of 1200 tokens.
    let tokenizer = check_training(device, &text, 1200);
    assert!(
        tokenizer.vocab_size() > 800 && tokenizer.vocab_size() < 1200,
        "{}",
        tokenizer.vocab_size()
    );
    assert_eq!(
        tokenizer.vocab_size() as usize,
        BASE as usize + tokenizer.merges().len()
    );
    assert_eq!(
        check_training(device, &text, 600).merges(),
        &tokenizer.merges()[..600 - BASE as usize]
    );
    for sample in [
        &text[..],
        PROSE,
        b"",
        b"a",
        b"ab",
        b"   ",
        b"\n\n\n",
        b"fox fox fox",
        b"zzzz",
        &[0xff; 200][..],
        &text[1000..3000],
    ] {
        check_coding(device, &tokenizer, sample);
    }
    // A tiny input runs out of pairs before the vocabulary is full.
    let small = check_training(device, b"ab ab ab", 300);
    assert!(
        small.vocab_size() < 300 && small.vocab_size() > BASE,
        "{}",
        small.vocab_size()
    );
    check_coding(device, &small, b"ab ab abab b a");
    // One merge, and the first byte-level tokenizer without any.
    check_coding(device, &check_training(device, &text, BASE + 1), PROSE);
    let base = Tokenizer::from_merges(Vec::new()).unwrap();
    check_coding(device, &base, PROSE);
    assert_eq!(train(device, b"", &TrainOptions::default()).unwrap(), base);
    // No pair at all.
    let lone = check_training(device, b"a", 300);
    assert_eq!(lone.merges().len(), 0);
    check_coding(device, &lone, b"aaa a");
    // Every byte pair at once overfills a small table.
    let dense: Vec<u8> = (0..=255u8)
        .flat_map(|a| (0..=255u8).flat_map(move |b| [a, b]))
        .collect();
    assert!(
        train(
            device,
            &dense,
            &TrainOptions {
                vocab_size: 300,
                table_bits: 10,
                width: None
            }
        )
        .is_err()
    );
    // A loaded tokenizer may hold tokens longer than a piece; the output size is bounded.
    let doubling: Vec<(u32, u32)> = (0..20)
        .map(|rank| {
            if rank == 0 {
                (0, 0)
            } else {
                (BASE + rank - 1, BASE + rank - 1)
            }
        })
        .collect();
    let huge = Tokenizer::from_merges(doubling).unwrap();
    assert_eq!(huge.vocab()[275].len(), 1 << 20);
    assert_eq!(
        decode(device, &huge, &[275, 0]).unwrap(),
        [vec![0u8; 1 << 20], vec![0]].concat()
    );
    assert!(decode(device, &huge, &vec![275; 4096]).is_err());
    // A vocabulary beyond 16 bits needs the wide width, chosen by default.
    assert_eq!(
        (Width::for_vocab(65535), Width::for_vocab(65536)),
        (Width::Narrow, Width::Wide)
    );
    // Merges that never match zero bytes, then the one that does at rank 69999.
    let mut junk: Vec<(u32, u32)> = (1..=255u32).flat_map(|a| (0..=255u32).map(move |b| (a, b))).collect();
    junk.extend((0..70_000 - junk.len() as u32 - 1).map(|k| (BASE + k, 0)));
    junk.push((0, 0));
    let tall = Tokenizer::from_merges(junk).unwrap();
    assert_eq!(tall.vocab_size(), BASE + 70_000);
    let zeros = [vec![0u8; 300], b"\n".to_vec(), vec![0u8; 70_002], b"\n\n\0".to_vec()].concat();
    let tokens = encode(device, &tall, &zeros).unwrap();
    assert_eq!(tokens, reference_encode(tall.merges(), &zeros));
    assert!(
        tokens.iter().filter(|&&token| token == BASE + 69_999).count() > 35_000,
        "{}",
        tokens.len()
    );
    assert_eq!(decode(device, &tall, &tokens).unwrap(), zeros);
    assert!(encode_with(device, &tall, &zeros, Width::Narrow).is_err());
    assert!(
        train(
            device,
            b"ab",
            &TrainOptions {
                vocab_size: 70_000,
                table_bits: 16,
                width: Some(Width::Narrow)
            }
        )
        .is_err()
    );
    // Misuse.
    assert!(
        train(
            device,
            b"ab",
            &TrainOptions {
                vocab_size: BASE,
                table_bits: 16,
                width: None
            }
        )
        .is_err()
    );
    assert!(
        train(
            device,
            b"ab",
            &TrainOptions {
                vocab_size: 300,
                table_bits: 2,
                width: None
            }
        )
        .is_err()
    );
    assert!(decode(device, &small, &[small.vocab_size()]).is_err());
    assert!(Tokenizer::from_merges(vec![(97, 98), (97, 98)]).is_err());
    assert!(Tokenizer::from_merges(vec![(97, 300)]).is_err());
    // The file form round-trips.
    let mut file = Vec::new();
    tokenizer.write_to(&mut file).unwrap();
    assert_eq!(Tokenizer::read_from(file.as_slice()).unwrap(), tokenizer);
    assert_eq!(Tokenizer::read_from(b"clumsy-bpe 1\n".as_slice()).unwrap(), base);
    for bad in [
        &b"nope\n"[..],
        b"clumsy-bpe 1\n1 2 3\n",
        b"clumsy-bpe 1\n\n",
        b"clumsy-bpe 1\n97\n",
        b"",
    ] {
        assert!(Tokenizer::read_from(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn chunks_follow_the_rule() {
    let text = b"The dog, lazy  as\tever,\n\nsleeps 12 hours.  ";
    let words: Vec<String> = pieces(text)
        .iter()
        .map(|piece| piece.iter().map(|&byte| byte as u8 as char).collect())
        .collect();
    assert_eq!(
        words,
        [
            "The", " dog", ",", " lazy", " ", " as", "\t", "ever", ",", "\n", "\n", "sleeps", " 12", " hours", ".",
            "  "
        ]
    );
    // The entries' predicate agrees with the reference on every neighbourhood.
    let bytes: Vec<u8> = (0..20_000u32)
        .map(|at| {
            let mix = at.wrapping_mul(2_654_435_761) >> 24;
            if mix % 3 == 0 {
                b" \t\n0aA.\xc3"[(mix % 8) as usize]
            } else {
                mix as u8
            }
        })
        .collect();
    for at in 0..bytes.len() {
        let predicate = clumsy_misc_kernels::bpe::chunk_start(
            at.checked_sub(1).map(|prev| bytes[prev]),
            bytes[at],
            bytes.get(at + 1).copied(),
        );
        assert_eq!(predicate, natural_start(&bytes, at), "byte {at}");
    }
}

#[test]
fn cpu_owner_matches_the_reference() {
    check(&Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; run explicitly with --ignored"]
fn cuda_owner_matches_the_reference() {
    check(&clumsy_misc::DeviceSelector::Cuda(0).open_with_env_images().unwrap());
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and a published misc image; run explicitly with --ignored"]
fn hip_owner_matches_the_reference() {
    check(&clumsy_misc::DeviceSelector::Hip(0).open_with_env_images().unwrap());
}
