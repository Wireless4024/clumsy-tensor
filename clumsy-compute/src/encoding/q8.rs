use crate::memory::Memory;
use core::mem::align_of;

/// Visit the signed codes belonging to one Q8 scale. The block layout selects
/// one word or two halfwords per four codes, without testing the address.
/// # Safety
/// `source` covers one valid block with codes at `CODE_OFFSET`, and `group`
/// selects a complete readable group. On aligned-IO backends, the block base
/// must satisfy `B`'s alignment.
#[inline(always)]
pub(super) unsafe fn decode_group<B, const GROUP_ITEMS: usize, const CODE_OFFSET: usize, const LOCAL_INDEX: bool>(
    source: &impl Memory<B>,
    group: usize,
    mut emit: impl FnMut(usize, i8),
) {
    const {
        assert!(GROUP_ITEMS > 0 && GROUP_ITEMS.is_multiple_of(4));
        assert!(align_of::<B>() >= 2 && CODE_OFFSET.is_multiple_of(2));
    }
    let first = group * GROUP_ITEMS;
    let codes = source.cast::<u8>().offset_elements(CODE_OFFSET + first);
    let base = if LOCAL_INDEX { 0 } else { first };
    for offset in (0..GROUP_ITEMS).step_by(4) {
        let chunk = codes.offset_elements(offset);
        // These are signed bytes in storage order, not little-endian integers.
        let [a, b, c, d] = if const { align_of::<B>() >= 4 && CODE_OFFSET.is_multiple_of(4) } {
            unsafe { chunk.load::<u32>() }.to_ne_bytes()
        } else {
            let [a, b] = unsafe { chunk.load::<u16>() }.to_ne_bytes();
            let [c, d] = unsafe { chunk.offset_elements(2).load::<u16>() }.to_ne_bytes();
            [a, b, c, d]
        };
        let index = base + offset;
        emit(index, a as i8);
        emit(index + 1, b as i8);
        emit(index + 2, c as i8);
        emit(index + 3, d as i8);
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        F16,
        encoding::{
            Decode,
            Decoded,
            Q8_0,
            empty,
            scalar::{
                Q8S8G8,
                Q8S8G16,
            },
        },
        memory::{
            Global,
            Memory,
        },
    };

    #[test]
    fn one_group_per_scale() {
        fn check<B: Decode<f32, Parameter = ()> + Default, const N: usize>(
            block: B,
            codes: [i8; N],
            group_items: usize,
            scale_at: impl Fn(usize) -> f32,
        ) {
            assert_eq!(B::ITEMS, N);
            assert_eq!((B::GROUP_ITEMS, B::GROUPS), (group_items, N / group_items));
            let expected: [f32; N] = core::array::from_fn(|i| codes[i] as f32 * scale_at(i));
            let blocks = [B::default(), block];
            let origin = Global::from(&blocks);
            let source = origin.offset_elements(1);
            let parameters = empty();
            let decoded = Decoded::<B, f32, _, _>::new(origin, parameters);
            for group in 0..B::GROUPS {
                let state = unsafe { B::prepare_group(&source, &parameters, group) };
                let first = group * group_items;
                let mut lane = 0;
                unsafe {
                    B::decode_group::<_, true>(&source, &parameters, &state, group, |index, value| {
                        assert_eq!(index, lane);
                        assert_eq!(value, expected[first + lane]);
                        lane += 1;
                    });
                }
                assert_eq!(lane, group_items);
                assert_eq!(unsafe { decoded.read(N + first) }, expected[first]);
            }
            let mut count = 0;
            unsafe {
                B::decode(&source, &parameters, |index, value| {
                    assert_eq!((index, value), (count, expected[count]));
                    count += 1;
                });
            }
            assert_eq!(count, expected.len());
            let mut output = [f32::NAN; N];
            unsafe { decoded.block_into(1, &Global::from(&mut output), |x| x) };
            assert_eq!(output, expected);
        }

        let code = |i| (i as i8).wrapping_mul(17).wrapping_add(i8::MIN);
        let signed = core::array::from_fn(code);
        check(
            Q8_0 {
                scale: F16::from_f32(0.5),
                codes: signed,
            },
            signed,
            32,
            |_| 0.5,
        );
        check(
            Q8S8G8 {
                codes: signed.map(|code| code as u8),
                scales: [112, 120, 128, 136],
            },
            signed,
            8,
            |i| [0.5, 1.0, 2.0, 4.0][i / 8],
        );
        check(
            Q8S8G16 {
                codes: core::array::from_fn(|i| code(i) as u8),
                scales: [120, 136, 0, 112],
            },
            core::array::from_fn::<_, 64, _>(code),
            16,
            |i| [1.0, 4.0, 0.0, 0.5][i / 16],
        );
    }
}
