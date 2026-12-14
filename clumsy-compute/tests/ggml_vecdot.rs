use clumsy_compute::{
    F16,
    encoding::{
        Block,
        Decode,
        IQ1_M,
        IQ1_S,
        IQ2_S,
        IQ2_XS,
        IQ2_XXS,
        IQ3_S,
        IQ3_XXS,
        Q5_K,
        Q6_K,
        ggml::{
            activation::Q8Block,
            vecdot::VectorWeight,
        },
    },
    memory::Global,
};

fn header_scale(bytes: &mut [u8]) {
    bytes[..2].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
}

fn affine_scales(bytes: &mut [u8]) {
    header_scale(bytes);
    bytes[2..4].copy_from_slice(&F16::from_f32(0.25).to_bits().to_le_bytes());
}

fn tail_scale(bytes: &mut [u8]) {
    let tail = bytes.len() - 2;
    bytes[tail..].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
}

fn packed_scale(bytes: &mut [u8]) {
    let scale = F16::from_f32(0.5).to_bits();
    for nibble in 0..4 {
        let offset = 48 + 2 * nibble;
        let word = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let word = (word & 0x0fff) | (((scale >> (4 * nibble)) & 15) << 12);
        bytes[offset..offset + 2].copy_from_slice(&word.to_le_bytes());
    }
}

fn q5_lane(index: usize) -> usize {
    4 * (index / 64) + (index % 16) / 4
}

fn q6_lane(index: usize) -> usize {
    8 * (index / 128) + 4 * ((index / 32) % 2) + (index % 32) / 8
}

fn iq_lane(index: usize) -> usize {
    index / 32
}

fn check<B: VectorWeight + Block<Parameter = ()>>(set_scale: fn(&mut [u8]), owner: fn(usize) -> usize) {
    #[repr(C, align(4))]
    struct Storage([u8; size_of::<Q6_K>() + 4]);

    assert!(size_of::<B>() <= size_of::<Q6_K>());
    assert!(align_of::<B>() <= 4);
    assert_eq!(<B as Decode<f32>>::ITEMS, 256);
    assert!(B::LANES <= 16);

    for seed in [19usize, 113, 241] {
        let mut bytes: Vec<_> = (0..size_of::<B>()).map(|i| (37 * i + seed) as u8).collect();
        set_scale(&mut bytes);
        assert_eq!(B::validate_bytes(&bytes).unwrap(), 256);
        let activation: [Q8Block; 8] = core::array::from_fn(|group| {
            let d = [0.25f32, 0.5, 1.0, 2.0][group % 4];
            // Multiples of eight make the IQ integer divisions exact. The
            // power-of-two scales keep every floating intermediate exact too.
            let codes = core::array::from_fn(|i| 8 * (((5 * i + 3 * group + seed) % 9) as i8 - 4));
            let sum: i32 = codes.iter().map(|&code| i32::from(code)).sum();
            let s = F16::from_f32(d * sum as f32);
            assert_eq!(s.to_f32(), d * sum as f32);
            Q8Block {
                d: F16::from_f32(d),
                s,
                codes,
            }
        });

        // Halfword blocks are tested at both 0 and 2 modulo four. IQ1_M is
        // byte-aligned and is tested at all four possible offsets.
        for offset in (0..4).step_by(align_of::<B>()) {
            let mut storage = Storage([0; size_of::<Q6_K>() + 4]);
            storage.0[offset..offset + bytes.len()].copy_from_slice(&bytes);
            let weights = Global::new(storage.0.as_ptr().wrapping_add(offset).cast::<B>());
            let mut expected = [0f64; 16];
            let mut counts = [0usize; 16];
            // SAFETY: Complete validated payload, aligned for B and live for
            // the call; these headerless formats use the empty parameter.
            unsafe {
                <B as Decode<f32>>::decode(&weights, &Global::new(&()), |index, weight| {
                    let lane = owner(index);
                    assert!(lane < B::LANES);
                    let y = &activation[index / 32];
                    expected[lane] += f64::from(weight) * f64::from(y.d.to_f32()) * f64::from(y.codes[index % 32]);
                    counts[lane] += 1;
                });
            }
            assert_eq!(counts.iter().sum::<usize>(), 256);
            for lane in 0..B::LANES {
                assert_eq!(counts[lane], 256 / B::LANES);
                for initial in [0f32, 1.0, -3.0] {
                    // SAFETY: Both operands cover one full 256-value block,
                    // activation has Q8Block alignment, and lane is in range.
                    let actual = unsafe { B::accumulate(weights, Global::new(activation.as_ptr()), lane, initial) };
                    assert_eq!(
                        f64::from(actual),
                        expected[lane] + f64::from(initial),
                        "{} seed={seed} offset={offset} lane={lane} initial={initial}",
                        B::FORMAT.name(),
                    );
                }
            }
        }
    }
}

macro_rules! lane_test {
    ($name:ident, $block:ty, $scale:ident, $owner:ident) => {
        #[test]
        fn $name() {
            check::<$block>($scale, $owner);
        }
    };
}

lane_test!(q5_k_lanes_match_decoded_weights, Q5_K, affine_scales, q5_lane);
lane_test!(q6_k_lanes_match_decoded_weights, Q6_K, tail_scale, q6_lane);
lane_test!(iq2_xxs_lanes_match_decoded_weights, IQ2_XXS, header_scale, iq_lane);
lane_test!(iq2_xs_lanes_match_decoded_weights, IQ2_XS, header_scale, iq_lane);
lane_test!(iq2_s_lanes_match_decoded_weights, IQ2_S, header_scale, iq_lane);
lane_test!(iq3_xxs_lanes_match_decoded_weights, IQ3_XXS, header_scale, iq_lane);
lane_test!(iq3_s_lanes_match_decoded_weights, IQ3_S, header_scale, iq_lane);
lane_test!(iq1_s_lanes_match_decoded_weights, IQ1_S, header_scale, iq_lane);
lane_test!(iq1_m_lanes_match_decoded_weights, IQ1_M, packed_scale, iq_lane);
