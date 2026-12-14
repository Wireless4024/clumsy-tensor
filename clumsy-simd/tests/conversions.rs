use clumsy_simd::utf8::from_utf8;

// Standard-library conversions deliberately remain the independent oracle.
fn check(input: &[u8]) {
    match (from_utf8(input), std::str::from_utf8(input)) {
        (Ok(actual), Ok(expected)) => {
            assert_eq!(actual, expected);
            assert_eq!(actual.as_ptr(), input.as_ptr());
        }
        (Err(actual), Err(expected)) => {
            assert_eq!(actual.valid_up_to(), expected.valid_up_to());
            assert_eq!(actual.error_len(), expected.error_len());
            assert_eq!(actual.to_string(), expected.to_string());
        }
        other => panic!("validation disagrees for {input:?}: {other:?}"),
    }

    #[cfg(feature = "alloc")]
    {
        use std::borrow::Cow;
        let actual = clumsy_simd::utf8::from_utf8_lossy(input);
        let expected = String::from_utf8_lossy(input);
        assert_eq!(actual, expected);
        assert_eq!(matches!(actual, Cow::Borrowed(_)), matches!(expected, Cow::Borrowed(_)));
        if let Cow::Borrowed(text) = actual {
            assert_eq!(text.as_ptr(), input.as_ptr());
        }
    }
}

#[test]
fn all_one_and_two_byte_inputs_match_standard() {
    check(&[]);
    for first in 0..=u8::MAX {
        check(&[first]);
        for second in 0..=u8::MAX {
            check(&[first, second]);
        }
    }
}

#[test]
fn unicode_and_errors_cross_simd_blocks_and_unaligned_slices() {
    let sequences: &[&[u8]] = &[
        b"a",
        b"\0",
        "é".as_bytes(),
        "ไทย".as_bytes(),
        "🙂".as_bytes(),
        "\u{80}\u{7ff}\u{800}\u{d7ff}\u{e000}\u{ffff}\u{10000}\u{10ffff}".as_bytes(),
        &[0x80],
        &[0xc0, 0xaf],
        &[0xc1, 0xbf],
        &[0xc2],
        &[0xe0, 0x80, 0x80],
        &[0xed, 0xa0, 0x80],
        &[0xe2, 0x82],
        &[0xe2, b'(', 0xa1],
        &[0xf0, 0x80, 0x80, 0x80],
        &[0xf4, 0x90, 0x80, 0x80],
        &[0xf0, 0x9f, 0x92],
        &[0xf5, 0x80, 0x80, 0x80],
        &[0xff, 0xfe],
    ];
    for offset in [0, 1, 3, 15, 31] {
        for prefix in [0, 1, 61, 62, 63, 64, 65, 125, 126, 127, 128, 255, 1024] {
            for sequence in sequences {
                let mut input = vec![b'a'; offset + prefix];
                input.extend_from_slice(sequence);
                // Exercise both a truncated ending and an invalid sequence followed by ASCII.
                check(&input[offset..]);
                input.extend_from_slice(&[b'b'; 130]);
                check(&input[offset..]);
            }
        }
    }
    // Exact allocations exercise the upstream AVX2 prefetch boundary. Ordinary
    // execution checks results; it does not replace Miri's pointer-validity checks.
    for length in [128, 191, 192, 200, 256, 4096] {
        let mut input = "é".repeat(length / 2).into_bytes();
        if length % 2 != 0 {
            input.push(b'a');
        }
        check(&input.into_boxed_slice());
    }
}

#[cfg(feature = "alloc")]
#[test]
fn owned_results_preserve_allocation_and_standard_errors() {
    for input in [b"".as_slice(), "ภาษาไทย🙂".as_bytes(), &[0xe2, 0x82], &[0xff, b'x']] {
        let mut bytes = Vec::with_capacity(input.len() + 257);
        bytes.extend_from_slice(input);
        let pointer = bytes.as_ptr();
        let capacity = bytes.capacity();
        let expected = String::from_utf8(bytes.clone());
        match (clumsy_simd::utf8::from_utf8_owned(bytes), expected) {
            (Ok(actual), Ok(expected)) => {
                assert_eq!(actual, expected);
                assert_eq!(actual.as_ptr(), pointer);
                assert_eq!(actual.capacity(), capacity);
            }
            (Err(actual), Err(expected)) => {
                assert_eq!(actual.utf8_error(), expected.utf8_error());
                assert_eq!(actual.to_string(), expected.to_string());
                let bytes = actual.into_bytes();
                assert_eq!(bytes, input);
                assert_eq!(bytes.as_ptr(), pointer);
                assert_eq!(bytes.capacity(), capacity);
            }
            other => panic!("owned validation disagrees: {other:?}"),
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn lossy_tail_cut_inside_a_character_matches_standard() {
    let input = format!("{}🙂suffix", "a".repeat(8191));
    for start in 8191..8196 {
        check(&input.as_bytes()[start..]);
    }
}
