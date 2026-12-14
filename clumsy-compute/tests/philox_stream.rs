use clumsy_compute::rng::{
    self,
    PhiloxRng,
};

#[test]
fn sequential_words_follow_indexed_blocks_and_logical_streams() {
    for (seed, stream) in [(0, 0), (42, 7), (u64::MAX, u64::MAX)] {
        let mut rng = PhiloxRng::with_stream(seed, stream);
        for index in 0..17 {
            for expected in rng::block(seed, stream, index) {
                assert_eq!(rng.next_u32(), expected);
            }
        }
    }
    let mut implicit = PhiloxRng::new(9);
    let mut explicit = PhiloxRng::with_stream(9, 0);
    for _ in 0..17 {
        assert_eq!(implicit.next_u64(), explicit.next_u64());
    }
}

#[test]
fn mixed_draws_preserve_word_order_and_clone_the_cursor() {
    let words = (0..4).flat_map(|index| rng::block(17, 29, index)).collect::<Vec<_>>();
    let mut rng = PhiloxRng::with_stream(17, 29);
    assert_eq!(rng.next_u32(), words[0]);
    assert_eq!(rng.next_u64(), rng::join(words[1], words[2]));
    let mut bytes = [0; 5];
    rng.fill_bytes(&mut bytes);
    assert_eq!(&bytes[..4], &words[3].to_le_bytes());
    assert_eq!(bytes[4], words[4].to_le_bytes()[0]);

    let mut replay = rng.clone();
    assert_eq!(rng.uniform().to_bits(), rng::uniform_f32(words[5]).to_bits());
    assert_eq!(replay.uniform().to_bits(), rng::uniform_f32(words[5]).to_bits());
    assert_eq!(rng.next_u32(), words[6]);
    assert_eq!(replay.next_u32(), words[6]);
    let expected = rng::normal_f32(words[7], words[8]);
    assert_eq!(rng.normal().to_bits(), expected[0].to_bits());
    assert_eq!(replay.normal_pair_f32().map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(rng.next_u32(), words[9]);
    assert_eq!(replay.next_u32(), words[9]);
}

#[test]
fn f64_uniform_matches_the_two_word_draw_even_across_a_block_boundary() {
    let mut stream = PhiloxRng::with_stream(17, 29);
    for _ in 0..8 {
        let mut direct = stream.clone();
        let mut composed = stream.clone();
        assert_eq!(
            direct.uniform_f64().to_bits(),
            rng::uniform_f64(composed.next_u64()).to_bits()
        );
        assert_eq!(direct.next_u32(), composed.next_u32());
        stream.next_u32();
    }
}

#[test]
fn f64_normal_pairs_replay_the_indexed_draws_used_by_rotation_setup() {
    let seed = 17;
    let mut stream = PhiloxRng::new(seed);
    for index in 0..8 {
        let [a, b, c, d] = rng::block(seed, 0, index);
        let expected = rng::normal_f64(rng::join(a, b), rng::join(c, d));
        assert_eq!(stream.normal_pair_f64().map(f64::to_bits), expected.map(f64::to_bits));
    }
    assert_eq!(stream.next_u32(), rng::block(seed, 0, 8)[0]);
}

#[test]
fn byte_fills_are_little_endian_and_consume_a_partial_final_word() {
    let words = (0..6).flat_map(|index| rng::block(11, 0, index)).collect::<Vec<_>>();
    let expected = words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    for length in 0usize..=19 {
        let mut rng = PhiloxRng::new(11);
        let mut actual = vec![0; length];
        rng.fill_bytes(&mut actual);
        assert_eq!(actual, expected[..length]);
        assert_eq!(rng.next_u32(), words[length.div_ceil(4)]);
    }
}

#[cfg(feature = "rand")]
mod ecosystem {
    use super::*;
    use rand::{
        Rng,
        RngExt,
        SeedableRng,
        TryRng,
        seq::SliceRandom,
    };

    #[test]
    fn seedable_and_infallible_traits_use_the_documented_key_and_stream() {
        let key = 0x0123_4567_89ab_cdefu64;
        let stream = 0xfedc_ba98_7654_3210u64;
        let mut seed = [0; 16];
        seed[..8].copy_from_slice(&key.to_le_bytes());
        seed[8..].copy_from_slice(&stream.to_le_bytes());
        let mut from_bytes = PhiloxRng::from_seed(seed);
        let mut explicit = PhiloxRng::with_stream(key, stream);
        assert_eq!(Rng::next_u32(&mut from_bytes), explicit.next_u32());
        assert_eq!(Rng::next_u64(&mut from_bytes), explicit.next_u64());
        let mut a = [0; 19];
        let mut b = [0; 19];
        from_bytes.try_fill_bytes(&mut a).unwrap();
        explicit.fill_bytes(&mut b);
        assert_eq!(a, b);
        assert_eq!(from_bytes.try_next_u32().unwrap(), explicit.next_u32());
        assert_eq!(from_bytes.try_next_u64().unwrap(), explicit.next_u64());
        assert_eq!(PhiloxRng::seed_from_u64(key).next_u64(), PhiloxRng::new(key).next_u64());
    }

    #[test]
    fn standard_distributions_and_shuffle_use_the_shared_generator() {
        let mut rng = PhiloxRng::seed_from_u64(42);
        let mut replay = PhiloxRng::new(42);
        for _ in 0..256 {
            let index = rng.random_range(0usize..37);
            assert!(index < 37);
            assert_eq!(index, replay.random_range(0usize..37));
            let value = rng.random::<f64>();
            assert!((0.0..1.0).contains(&value));
            assert_eq!(value, replay.random::<f64>());
        }
        let mut a = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut b = a;
        a.shuffle(&mut rng);
        b.shuffle(&mut replay);
        assert_eq!(a, b);
        a.sort_unstable();
        assert_eq!(a, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
