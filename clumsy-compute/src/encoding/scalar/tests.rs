//! Independent, storage-exact scalar S8 reference for the compute Block codecs.
extern crate std;
use self::std::{
    vec,
    vec::Vec,
};
use super::{
    Q4S8G8,
    Q4S8G16,
    Q5S8G8,
    Q6S8G8,
    Q7S8G8,
    Q8S8G8,
    Q8S8G16,
    SubgroupS8Codec,
};
use crate::{
    BF16,
    Block,
    F16,
    encoding::{
        BlockError,
        BlockRef,
        BlockSlice,
        Decode,
        Encode,
        QuantizationStrategy,
        empty,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
    },
};

fn unpack(bytes: &[u8], bits: usize, index: usize) -> i32 {
    if bits == 8 {
        return bytes[index] as i8 as i32;
    }
    let code = if bits == 5 {
        ((bytes[index / 2] >> ((index % 2) * 4)) & 15) | (((bytes[4] >> index) & 1) << 4)
    } else {
        let mut code = 0u8;
        for j in 0..bits {
            let bit = index * bits + j;
            code |= ((bytes[bit / 8] >> (bit % 8)) & 1) << j;
        }
        code
    };
    code as i32 - (1i32 << (bits - 1))
}
#[path = "../../../tests/common/s8_reference.rs"]
mod s8_reference;
// Test the optimized sequential path against indexed reads, including an
// aligned block with byte canaries, stateful callbacks and exact
// IEEE bit-patterns for all three working-value views.
fn check_map<B, X>(raw: &[u8], values: usize, make: impl Fn(f32) -> X, bits: impl Fn(X) -> u64)
where
    B: Block<Parameter = ()> + Decode<X>,
    X: MemoryValue,
{
    let mut guarded = vec![0xa5u8; raw.len() + 8];
    let start = (4 - (guarded.as_ptr() as usize % 4)) % 4 + 4;
    guarded[start..start + raw.len()].copy_from_slice(raw);
    let source = Global::new(unsafe { guarded.as_ptr().add(start).cast::<B>() });
    let block = BlockRef::new(source, empty());
    let mut expanded = vec![make(777.); values + 2];
    let mut observed = Vec::new();
    unsafe {
        block.decode_map_into(&Global::from(expanded.as_mut_slice()).offset_elements(1), |x| {
            observed.push(x);
            make(observed.len() as f32 * 0.25)
        });
    }
    assert_eq!(
        observed.len(),
        values,
        "callback must run exactly once per decoded value"
    );
    for i in 0..values {
        let scalar = unsafe { block.get::<X>(i) }.unwrap();
        assert_eq!(
            bits(observed[i]),
            bits(scalar),
            "callback order or reconstructed value at index {i}"
        );
        assert_eq!(
            bits(expanded[i + 1]),
            bits(make((i + 1) as f32 * 0.25)),
            "mapped result at index {i}"
        );
    }
    for group in 0..B::GROUPS {
        let mut lane = 0;
        unsafe {
            let state = B::prepare_group(block.source(), block.parameters(), group);
            B::decode_group::<_, true>(block.source(), block.parameters(), &state, group, |index, value| {
                assert_eq!(index, lane);
                assert_eq!(bits(value), bits(observed[group * B::GROUP_ITEMS + lane]));
                lane += 1;
            });
        }
        assert_eq!(lane, B::GROUP_ITEMS);
    }
    assert_eq!(bits(expanded[0]), bits(make(777.)));
    assert_eq!(bits(expanded[values + 1]), bits(make(777.)));
    assert_eq!(guarded[start - 1], 0xa5);
    assert_eq!(guarded[start + raw.len()], 0xa5);
    assert_eq!(&guarded[start..start + raw.len()], raw, "decode mutated encoded source");
}
fn check_maps<B>(raw: &[u8], values: usize)
where
    B: Block<Parameter = ()> + Decode<f32> + Decode<F16> + Decode<BF16>,
{
    check_map::<B, f32>(raw, values, |x| x, |x| x.to_bits() as u64);
    check_map::<B, F16>(raw, values, F16::from_f32, |x| x.to_bits() as u64);
    check_map::<B, BF16>(raw, values, BF16::from_f32, |x| x.to_bits() as u64);
}
fn run<B>(bits: usize, group: usize, groups: usize, limit: u16, strategy: QuantizationStrategy)
where
    B: MemoryValue
        + Block<Parameter = ()>
        + Encode<f32>
        + Decode<F16>
        + Decode<BF16>
        + SubgroupS8Codec<f32>
        + SubgroupS8Codec<F16>
        + SubgroupS8Codec<BF16>
        + Default
        + Copy,
{
    let items = <B as Decode<f32>>::ITEMS;
    let name = core::any::type_name::<B>();
    assert_eq!(items, group * groups);
    assert_eq!(
        (<B as Decode<f32>>::GROUP_ITEMS, <B as Decode<f32>>::GROUPS),
        (group, groups)
    );
    assert_eq!(size_of::<B>(), items * bits / 8 + groups);
    assert_eq!(align_of::<B>(), 4);
    assert_eq!(B::HEADER_BYTES, 0);
    for trial in 0..38 {
        let values: Vec<f32> = (0..items)
            .map(|i| match trial {
                0 => 0.,
                1 => f32::from_bits(1),
                2 => -(i as f32 + 1.) / 8.,
                3 => {
                    if i % 2 == 0 {
                        61440.
                    } else {
                        -61440.
                    }
                }
                4 => {
                    if i % 2 == 0 {
                        f32::from_bits(0x37800000)
                    } else {
                        0.
                    }
                }
                _ => ((trial * 17 + i * 31) % 101) as f32 / 17. - 2.5,
            })
            .collect();
        let mut packed = B::default();
        unsafe {
            <B as Encode<f32>>::encode_into_with_strategy(
                &empty(),
                &Global::from(values.as_slice()),
                &Global::new_mut(&raw mut packed),
                strategy,
            )
            .unwrap();
        }
        let raw = unsafe { core::slice::from_raw_parts((&packed as *const B).cast::<u8>(), core::mem::size_of::<B>()) };
        let code_bytes = group * bits / 8;
        let mut expected = Vec::new();
        let mut scales = Vec::new();
        for g in 0..groups {
            let ref_group = s8_reference::group(&values[g * group..(g + 1) * group], bits, limit, strategy);
            expected.extend_from_slice(&ref_group[..code_bytes]);
            scales.push(ref_group[code_bytes]);
        }
        expected.extend_from_slice(&scales);
        assert_eq!(raw, expected, "{name} case {trial}");
        for subgroup_size in [32, 64] {
            let mut cooperative = B::default();
            let mut status = 0u32;
            let input = Global::from(values.as_slice());
            if subgroup_size == 32 {
                unsafe {
                    B::encode_subgroup_with_strategy::<32>(
                        &input,
                        &Global::new_mut(&raw mut cooperative),
                        &Global::new_mut(&raw mut status),
                        strategy,
                    );
                }
            } else {
                unsafe {
                    B::encode_subgroup_with_strategy::<64>(
                        &input,
                        &Global::new_mut(&raw mut cooperative),
                        &Global::new_mut(&raw mut status),
                        strategy,
                    );
                }
            }
            assert_eq!(status, 0, "{name} subgroup{subgroup_size} case {trial} status");
            let result = unsafe {
                core::slice::from_raw_parts((&cooperative as *const B).cast::<u8>(), core::mem::size_of::<B>())
            };
            assert_eq!(result, raw, "{name} subgroup{subgroup_size} case {trial} packing");
            let source = Global::new(&raw const cooperative);
            let mut dense = vec![0f32; items];
            if subgroup_size == 32 {
                unsafe {
                    <B as SubgroupS8Codec<f32>>::decode_subgroup::<32>(&source, &Global::from(dense.as_mut_slice()));
                }
            } else {
                unsafe {
                    <B as SubgroupS8Codec<f32>>::decode_subgroup::<64>(&source, &Global::from(dense.as_mut_slice()));
                }
            }
            let block = BlockRef::new(source, empty());
            for (i, &value) in dense[..items].iter().enumerate() {
                let reference = unsafe { block.get::<f32>(i) }.unwrap();
                assert_eq!(
                    value.to_bits(),
                    reference.to_bits(),
                    "{name} subgroup{subgroup_size} case {trial} decode index {i}"
                );
            }
        }
        check_maps::<B>(raw, items);
        let block = BlockRef::new(Global::new(&raw const packed), empty());
        for i in 0..items {
            let g = i / group;
            let q = unpack(&raw[g * code_bytes..(g + 1) * code_bytes], bits, i % group);
            let value = F16::from_bits((raw[groups * code_bytes + g] as u16) << 7).to_f32() * q as f32;
            let result = unsafe { block.get::<f32>(i) }.unwrap();
            assert_eq!(value.to_bits(), result.to_bits(), "{name} index {i}");
            let half = unsafe { block.get::<F16>(i) }.unwrap();
            assert_eq!(half.to_bits(), F16::from_f32(value).to_bits());
            let bf16 = unsafe { block.get::<BF16>(i) }.unwrap();
            assert_eq!(bf16.to_bits(), BF16::from_f32(value).to_bits());
        }
        assert!(matches!(
            BlockSlice::new(Global::new(&raw const packed), raw.len() - 1),
            Err(BlockError::Length)
        ));
    }
    // Complete arbitrary packed-code coverage independent of the encoder,
    // including scale zero, upper scale boundary and Q5's separate high mask.
    for scale in [0u8, 1, 63, 127, limit as u8] {
        let mut bytes = (0..size_of::<B>())
            .map(|i| (i as u8).wrapping_mul(97).wrapping_add(scale))
            .collect::<Vec<_>>();
        for x in bytes[groups * group * bits / 8..].iter_mut() {
            *x = scale;
        }
        check_maps::<B>(&bytes, items);
    }
    let mut encoded = B::default();
    let mut invalid = vec![0.0f32; items];
    invalid[0] = f32::NAN;
    assert!(matches!(
        unsafe {
            <B as Encode<f32>>::encode_into_with_strategy(
                &empty(),
                &Global::from(invalid.as_slice()),
                &Global::new_mut(&raw mut encoded),
                strategy,
            )
        },
        Err(BlockError::NonFinite)
    ));
}
#[test]
fn each_scalar_s8_block_exact_bytes_and_decode() {
    for strategy in [QuantizationStrategy::Fast, QuantizationStrategy::Accurate] {
        run::<Q4S8G16>(4, 16, 4, 223, strategy);
        run::<Q4S8G8>(4, 8, 4, 223, strategy);
        run::<Q5S8G8>(5, 8, 4, 215, strategy);
        run::<Q6S8G8>(6, 8, 4, 207, strategy);
        run::<Q7S8G8>(7, 8, 4, 199, strategy);
        run::<Q8S8G8>(8, 8, 4, 191, strategy);
        run::<Q8S8G16>(8, 16, 4, 191, strategy);
    }
}
#[test]
fn bf16_q8_pairs_match_scalar_blocks_and_skip_the_absent_half() {
    use crate::subgroup::{
        SubgroupWidth,
        Width,
    };
    #[repr(align(4))]
    struct Input([BF16; 65]);
    fn check<B, const LANES: usize>()
    where
        B: Block<Parameter = ()> + Encode<BF16> + SubgroupS8Codec<BF16> + Default + Copy + PartialEq + core::fmt::Debug,
        Width<LANES>: SubgroupWidth,
    {
        let values = Input(core::array::from_fn(|i| {
            BF16::from_f32(((i * 37 % 79) as f32 - 36.) * if i % 32 < 16 { 0.125 } else { 1.5 })
        }));
        for strategy in [QuantizationStrategy::Fast, QuantizationStrategy::Accurate] {
            let reference = |source: Global<BF16>| {
                let mut result = B::default();
                unsafe { B::encode_into_with_strategy(&empty(), &source, &Global::new_mut(&raw mut result), strategy) }
                    .unwrap();
                result
            };
            let guard = reference(Global::from(&[BF16::from_f32(99.); 64]));
            for origin in [0, 1] {
                let source = Global::from(&values.0).offset_elements(origin);
                for blocks in 1..=B::ENCODE_BLOCKS_PER_SUBGROUP {
                    let mut expected = [guard; 4];
                    for (i, b) in expected[1..1 + blocks].iter_mut().enumerate() {
                        *b = reference(source.offset_elements(i * <B as Decode<BF16>>::ITEMS));
                    }
                    let mut actual = [guard; 4];
                    let mut status = 0;
                    unsafe {
                        B::encode_tile::<LANES>(
                            &source,
                            &Global::from(&mut actual).offset_elements(1),
                            &Global::new_mut(&raw mut status),
                            blocks,
                            strategy,
                        );
                    }
                    assert_eq!(status, 0);
                    assert_eq!(actual, expected);
                }
            }
            let mut invalid = [BF16::from_f32(1.); 64];
            invalid[63] = BF16::from_f32(f32::NAN);
            for blocks in 1..=B::ENCODE_BLOCKS_PER_SUBGROUP {
                let mut actual = [guard; 2];
                let mut status = 0;
                unsafe {
                    B::encode_tile::<LANES>(
                        &Global::from(&invalid),
                        &Global::from(&mut actual),
                        &Global::new_mut(&raw mut status),
                        blocks,
                        strategy,
                    );
                }
                assert_eq!(status, u32::from(blocks * <B as Decode<BF16>>::ITEMS == 64));
            }
        }
    }
    check::<Q8S8G8, 32>();
    check::<Q8S8G8, 64>();
    check::<Q8S8G16, 32>();
    check::<Q8S8G16, 64>();
}
#[test]
fn q8_default_and_explicit_strategies_at_scale_boundary() {
    let mut x = [0f32; 32];
    for (i, max) in [127f32.next_down(), 127., 127f32.next_up()].into_iter().enumerate() {
        x[i * 8..i * 8 + 8].copy_from_slice(&[max, 3., -7., 13., 17., -31., 63., -97.]);
    }
    let encode = |strategy: Option<QuantizationStrategy>| {
        let mut b = Q8S8G8::default();
        let dst = Global::new_mut(&raw mut b);
        unsafe {
            match strategy {
                Some(s) => Q8S8G8::encode_into_with_strategy(&empty(), &Global::from(&x), &dst, s),
                None => Q8S8G8::encode_into(&empty(), &Global::from(&x), &dst),
            }
        }
        .unwrap();
        b
    };
    let fast = encode(Some(QuantizationStrategy::Fast));
    let accurate = encode(Some(QuantizationStrategy::Accurate));
    assert_eq!(fast.scales, [120, 120, 121, 0]);
    assert_eq!(accurate.scales, [120, 120, 120, 0]);
    let default = encode(None);
    let oracle = s8_reference::q8(&x);
    assert_eq!(&default.scales, &oracle[32..]);
    assert_eq!(default.codes, oracle[..32]);
    std::println!("clumsy.quantization.strategy = {:?}", QuantizationStrategy::default());
}
#[test]
fn q8_g16_block_geometry_and_group_errors() {
    assert_eq!(size_of::<Q8S8G16>(), 68);
    assert_eq!(align_of::<Q8S8G16>(), 4);
    assert_eq!(core::mem::offset_of!(Q8S8G16, scales), 64);
    assert_eq!(<Q8S8G16 as SubgroupS8Codec<BF16>>::ENCODE_BLOCKS_PER_SUBGROUP, 1);
    assert_eq!(<Q8S8G8 as SubgroupS8Codec<BF16>>::ENCODE_BLOCKS_PER_SUBGROUP, 2);
    let mut values = [0f32; 64];
    values[15] = f32::MAX;
    values[63] = f32::NAN;
    for strategy in [QuantizationStrategy::Fast, QuantizationStrategy::Accurate] {
        let mut block = Q8S8G16::default();
        let mut status = 0;
        unsafe {
            Q8S8G16::encode_subgroup_with_strategy::<64>(
                &Global::from(&values),
                &Global::new_mut(&raw mut block),
                &Global::new_mut(&raw mut status),
                strategy,
            );
        }
        assert_eq!(status, 2 | 1, "both groups report their error, including the last lane");
    }
}
#[test]
fn golden_high_mask_and_signed_byte() {
    let q5 = [0x10u8, 0xf8, 0x70, 0xfe, 0xf0, 120];
    let q8 = [128u8, 129, 254, 255, 0, 1, 126, 127, 120];
    for (bits, bytes) in [(5, q5.as_slice()), (8, q8.as_slice())] {
        for i in 0..8 {
            let expected = if bits == 5 {
                [-16, -15, -8, -1, 0, 7, 14, 15][i]
            } else {
                [-128, -127, -2, -1, 0, 1, 126, 127][i]
            };
            assert_eq!(unpack(bytes, bits, i), expected);
        }
    }
}
