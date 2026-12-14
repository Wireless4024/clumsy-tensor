use clumsy_compute::{
    BF16,
    F16,
    encoding::{
        BlockError,
        Encode,
        Q8_0,
        empty,
    },
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};

fn check<const LANES: usize, const VALUES: usize>(values: &[f32; 512])
where
    Width<LANES>: SubgroupWidth,
{
    let expected = core::array::from_fn::<_, 16, _>(|group| {
        let mut block = Q8_0::default();
        unsafe { <Q8_0 as Encode<f32>>::encode_into(&empty(), &values.as_ptr().add(group * 32), &(&raw mut block)) }
            .map(|()| block)
    });
    let lanes = SubgroupValue::<[f32; VALUES], LANES>::from_fn(|lane| {
        core::array::from_fn(|i| values[lane as usize * VALUES + i])
    });
    unsafe { Q8_0::encode_lanes(lanes) }.for_each(|lane, actual| {
        let first = lane as usize * VALUES;
        assert_eq!(
            actual.map(|(scale, codes)| (scale.to_bits(), codes)),
            expected[first / 32].map(|block| {
                (
                    block.scale.to_bits(),
                    core::array::from_fn(|i| block.codes[first % 32 + i]),
                )
            }),
            "lane {lane}, width {LANES}, values {VALUES}"
        );
    });
}

fn check_sizes(values: &[f32; 512]) {
    check::<32, 1>(values);
    check::<64, 1>(values);
    check::<32, 2>(values);
    check::<64, 2>(values);
    check::<32, 4>(values);
    check::<64, 4>(values);
    check::<32, 8>(values);
    check::<64, 8>(values);
}

#[test]
fn independent_blocks_match_scalar_encoding() {
    for maximum_lane in 0..32 {
        let values = core::array::from_fn(|lane| {
            let group = lane / 32;
            let value = if lane % 32 == maximum_lane {
                -257. + group as f32 * 9.
            } else {
                (lane as f32 % 32. - 16.) * (group + 1) as f32 / 8.
            };
            BF16::from_f32(value).to_f32()
        });
        check_sizes(&values);
    }
    for magnitude in [0., f32::MIN_POSITIVE, BF16::from_bits(0x0220).to_f32(), 1e-8] {
        let values = core::array::from_fn(|lane| if lane.is_multiple_of(2) { magnitude } else { -magnitude });
        check_sizes(&values);
        let lanes =
            SubgroupValue::<[f32; 8], 64>::from_fn(|lane| core::array::from_fn(|i| values[lane as usize * 8 + i]));
        unsafe { Q8_0::encode_lanes(lanes) }.for_each(|_, encoded| assert_eq!(encoded, Ok((F16::ZERO, [0; 8]))));
    }
}

#[test]
fn lanes_preserve_halfway_rounding_and_unrounded_reciprocal() {
    for maximum in [1.0f32, 17.0, 127.0, 0.015625, 8192.0] {
        for i in -126..=126 {
            let tie = (i as f32 + 0.5) * (maximum / 127.);
            let values = core::array::from_fn(|lane| {
                let value = match lane % 32 {
                    0 => maximum,
                    1 => tie.next_down(),
                    2 => tie,
                    3 => tie.next_up(),
                    _ => 0.,
                };
                if (lane / 32).is_multiple_of(2) { value } else { -value }
            });
            check_sizes(&values);
        }
    }
    let values = SubgroupValue::<[f32; 4], 32>::from_fn(|lane| {
        core::array::from_fn(|i| {
            [127., 0.5, -0.5, 1.5, -1.5]
                .get(lane as usize * 4 + i)
                .copied()
                .unwrap_or(0.)
        })
    });
    unsafe { Q8_0::encode_lanes(values) }.for_each(|lane, actual| {
        let codes = core::array::from_fn(|i| [127, 1, -1, 2, -2].get(lane as usize * 4 + i).copied().unwrap_or(0));
        // Only the first block contains nonzero values.
        let scale = if lane < 8 { F16::from_f32(1.) } else { F16::ZERO };
        assert_eq!(actual, Ok((scale, codes)));
    });
}

#[test]
fn errors_are_uniform_and_do_not_cross_blocks() {
    for group in 0..16 {
        for lane in 0..32 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                let mut values = core::array::from_fn(|lane| (lane as f32 - 127.) / 8.);
                values[group * 32 + lane] = bad;
                // Nonfinite input takes precedence over an overflowing scale.
                values[group * 32 + (lane + 1) % 32] = f32::MAX;
                check_sizes(&values);
                let lanes = SubgroupValue::<[f32; 8], 64>::from_fn(|lane| {
                    core::array::from_fn(|i| values[lane as usize * 8 + i])
                });
                unsafe { Q8_0::encode_lanes(lanes) }.for_each(|lane, actual| {
                    if lane as usize / 4 == group {
                        assert_eq!(
                            actual,
                            Err(if bad.is_finite() {
                                BlockError::Scale
                            } else {
                                BlockError::NonFinite
                            })
                        );
                    } else {
                        assert!(actual.is_ok());
                    }
                });
            }
        }
    }
}
