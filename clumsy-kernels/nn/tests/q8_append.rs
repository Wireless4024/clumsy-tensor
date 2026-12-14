#![cfg(feature = "ggml")]
use clumsy_compute::{
    BF16,
    encoding::{
        Encode,
        Q8_0,
        empty,
    },
    memory::{
        Global,
        Memory,
    },
};
use clumsy_kernels_nn::paged::q8::{
    AppendArgs,
    clumsy_q8_kv_append,
};

#[test]
fn append_preserves_strides_tail_codes_and_unaddressed_bytes() {
    const TOKENS: usize = 5;
    const HEADS: usize = 3;
    const CAPACITY: usize = 13;
    const GUARD: usize = 4;
    let slots = [8u32, 1, 10, 3, 6];
    for dim in [1usize, 13, 31, 32, 33, 64, 65, 128, 512] {
        let groups = dim.div_ceil(32);
        let strides = [2usize, 3].map(|column| {
            let head = dim * column + 3;
            [HEADS * head + 7, head, column]
        });
        let inputs = core::array::from_fn::<_, 2, _>(|part| {
            let [token_stride, head_stride, column_stride] = strides[part];
            let mut input = vec![BF16::from_f32(991.); TOKENS * token_stride].into_boxed_slice();
            for token in 0..TOKENS {
                for head in 0..HEADS {
                    for col in 0..dim {
                        let value = match (token, head) {
                            (0, 0) => 0.,
                            (1, 1) => 1e-30,
                            _ => ((part * 41 + token * 29 + head * 11 + col * 7) % 127) as f32 / 16. - 4.,
                        };
                        input[token * token_stride + head * head_stride + col * column_stride] = BF16::from_f32(value);
                    }
                }
            }
            input
        });
        let region = CAPACITY * HEADS * groups * size_of::<Q8_0>();
        // A u16 backing establishes the same minimal two-byte alignment as Q8_0.
        let mut storage =
            core::array::from_fn::<_, 2, _>(|_| vec![0xa55au16; (region + 2 * GUARD) / 2].into_boxed_slice());
        let mut expected = core::array::from_fn::<_, 2, _>(|_| {
            storage[0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        for part in 0..2 {
            for (token, &slot) in slots.iter().enumerate() {
                for head in 0..HEADS {
                    for group in 0..groups {
                        let values = core::array::from_fn::<_, 32, _>(|lane| {
                            let col = group * 32 + lane;
                            if col < dim {
                                inputs[part]
                                    [token * strides[part][0] + head * strides[part][1] + col * strides[part][2]]
                            } else {
                                BF16::from_bits(0)
                            }
                        });
                        let mut block = Q8_0::default();
                        unsafe { <Q8_0 as Encode<BF16>>::encode_into(&empty(), &values.as_ptr(), &(&raw mut block)) }
                            .unwrap();
                        let base = GUARD + ((slot as usize * HEADS + head) * groups + group) * 34;
                        expected[part][base..base + 2].copy_from_slice(&block.scale.to_bits().to_le_bytes());
                        expected[part][base + 2..base + 34].copy_from_slice(&block.codes.map(|code| code as u8));
                    }
                }
            }
        }
        let cache = storage
            .each_mut()
            .map(|part| Global::from(part.as_mut()).cast::<u8>().offset_elements(GUARD));
        unsafe {
            clumsy_q8_kv_append(AppendArgs {
                input: inputs.each_ref().map(|input| Global::from(input.as_ref())),
                cache,
                slots: Global::from(&slots),
                strides: strides.map(|part| part.map(|stride| stride as u64)),
                tokens: TOKENS as u32,
                heads: HEADS as u32,
                dim: dim as u32,
            });
        }
        for (part, expected) in storage.iter().zip(expected) {
            let actual = part.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>();
            assert_eq!(actual, expected.as_ref(), "dim {dim}");
        }
    }
}
