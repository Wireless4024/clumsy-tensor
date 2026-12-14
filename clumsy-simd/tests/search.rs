use clumsy_simd::memchr::{
    count,
    memchr,
    memchr2,
    memchr3,
    memmem,
    memrchr,
    memrchr2,
    memrchr3,
};

#[test]
fn byte_searches_match_iterators_across_lengths_and_alignments() {
    for length in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 65536] {
        for offset in [0, 1, 17] {
            let bytes: Vec<_> = (0..length + offset).map(|i| ((i * 37 + 13) % 251) as u8).collect();
            let bytes = &bytes[offset..];
            for first in [0, 1, 10, 13, 250, 251, 255] {
                assert_eq!(memchr(first, bytes), bytes.iter().position(|&b| b == first));
                assert_eq!(memrchr(first, bytes), bytes.iter().rposition(|&b| b == first));
                assert_eq!(count(first, bytes), bytes.iter().filter(|&&b| b == first).count());
                for second in [first, 10, 255] {
                    let matches = |&b: &u8| b == first || b == second;
                    assert_eq!(memchr2(first, second, bytes), bytes.iter().position(matches));
                    assert_eq!(memrchr2(first, second, bytes), bytes.iter().rposition(matches));
                    for third in [first, second, 13] {
                        let matches = |&b: &u8| b == first || b == second || b == third;
                        assert_eq!(memchr3(first, second, third, bytes), bytes.iter().position(matches));
                        assert_eq!(memrchr3(first, second, third, bytes), bytes.iter().rposition(matches));
                    }
                }
            }
        }
    }
    assert_eq!(count(b'\n', &[b'\n'; 257]), 257);
    assert_eq!(memchr(b'x', b"x"), Some(0));
    assert_eq!(memrchr(b'x', b"x"), Some(0));
}

#[test]
fn substring_search_handles_empty_binary_overlapping_and_long_needles() {
    let haystacks = [
        Vec::new(),
        b"aaaaaaa".to_vec(),
        b"ababa".to_vec(),
        b"\0\xff\0\xff".to_vec(),
        "ภาษาไทย🙂ภาษาไทย".as_bytes().to_vec(),
        (0..1024).map(|i| (i % 251) as u8).collect(),
    ];
    for haystack in haystacks {
        let mut needles = vec![
            Vec::new(),
            b"a".to_vec(),
            b"aa".to_vec(),
            b"aba".to_vec(),
            vec![0, 255],
            vec![255; 2048],
            haystack.clone(),
        ];
        if haystack.len() > 130 {
            needles.push(haystack[63..130].to_vec());
        }
        for needle in needles {
            let first = if needle.is_empty() {
                Some(0)
            } else {
                haystack.windows(needle.len()).position(|window| window == needle)
            };
            let last = if needle.is_empty() {
                Some(haystack.len())
            } else {
                haystack.windows(needle.len()).rposition(|window| window == needle)
            };
            assert_eq!(memmem::find(&haystack, &needle), first);
            assert_eq!(memmem::rfind(&haystack, &needle), last);
        }
    }
}
