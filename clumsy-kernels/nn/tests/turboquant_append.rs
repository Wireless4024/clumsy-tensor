#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    encoding::turboquant::Mse,
    memory::{
        Global,
        Memory,
    },
};
use clumsy_kernels_nn::cache::turboquant::{
    AppendArgs,
    clumsy_cache_turboquant,
};

#[test]
fn append_matches_codec_with_independent_layouts_and_packed_tails() {
    const TOKENS: usize = 9;
    const HEADS: usize = 2;
    const CAPACITY: usize = 11;
    const CODE_GUARD: usize = 3;
    const NORM_GUARD: usize = 2;
    let slots = [8u32, 1, 6, 3, 0, 10, 7, 4, 9];
    let cases = (1..=8)
        .flat_map(|bits| [13usize, 33, 65, 129].map(move |dim| (dim, [bits, 9 - bits])))
        .chain([1, 31, 32, 64, 128, 256, 512].map(|dim| (dim, [8, 8])))
        .chain([(64, [6, 4]), (65, [3, 5]), (128, [6, 4])]);
    for (dim, bits) in cases {
        let plans = [
            Mse::new(dim, bits[0], 123).unwrap(),
            Mse::new(dim, bits[1], 321).unwrap(),
        ];
        let parameters = plans.each_ref().map(|plan| {
            let mut values = plan.rotation().to_vec();
            values.extend_from_slice(plan.centroids());
            values.into_boxed_slice()
        });
        let strides = [2usize, 3].map(|column| {
            let head = dim * column + 3;
            [HEADS * head + 7, head, column]
        });
        let inputs = core::array::from_fn::<_, 2, _>(|part| {
            let [ts, hs, cs] = strides[part];
            let mut input = vec![BF16::from_f32(991.); TOKENS * ts].into_boxed_slice();
            for token in 0..TOKENS {
                for head in 0..HEADS {
                    for column in 0..dim {
                        let value = if (token, head) == (0, 0) {
                            0.
                        } else {
                            ((part * 41 + token * 29 + head * 11 + column * 7) % 127) as f32 / 16. - 4.
                        };
                        input[token * ts + head * hs + column * cs] = BF16::from_f32(value);
                    }
                }
            }
            input
        });
        let mut codes = plans
            .each_ref()
            .map(|plan| vec![0xa5u8; CAPACITY * HEADS * plan.codes_len() + 2 * CODE_GUARD].into_boxed_slice());
        let mut norms =
            core::array::from_fn::<_, 2, _>(|_| vec![-1234.5f32; CAPACITY * HEADS + 2 * NORM_GUARD].into_boxed_slice());
        let mut expected_codes = codes.clone();
        let mut expected_norms = norms.clone();
        for part in 0..2 {
            for (token, &slot) in slots.iter().enumerate() {
                for head in 0..HEADS {
                    let vector = slot as usize * HEADS + head;
                    let input = (0..dim)
                        .map(|column| {
                            inputs[part][token * strides[part][0] + head * strides[part][1] + column * strides[part][2]]
                                .to_f32()
                        })
                        .collect::<Vec<_>>();
                    let first = CODE_GUARD + vector * plans[part].codes_len();
                    let last = first + plans[part].codes_len();
                    expected_norms[part][NORM_GUARD + vector] = plans[part]
                        .encode(&input, &mut expected_codes[part][first..last])
                        .unwrap();
                }
            }
        }
        unsafe {
            clumsy_cache_turboquant(AppendArgs {
                input: inputs.each_ref().map(|input| Global::from(input.as_ref())),
                codes: codes
                    .each_mut()
                    .map(|part| Global::from(part.as_mut()).offset_elements(CODE_GUARD)),
                norms: norms
                    .each_mut()
                    .map(|part| Global::from(part.as_mut()).offset_elements(NORM_GUARD)),
                parameters: parameters.each_ref().map(|part| Global::from(part.as_ref())),
                slots: Global::from(&slots),
                strides: strides.map(|part| part.map(|stride| stride as u64)),
                bits: bits.map(u32::from),
                tokens: TOKENS as u32,
                heads: HEADS as u32,
                dim: dim as u32,
            });
        }
        for part in 0..2 {
            assert_eq!(codes[part], expected_codes[part], "D={dim} bits={bits:?} part={part}");
            assert_eq!(
                norms[part].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected_norms[part].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "norm D={dim} bits={bits:?} part={part}"
            );
        }
    }
}
