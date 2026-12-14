use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    memory::{
        Global,
        Memory,
    },
};
use clumsy_kernels_nn::paged::fp8::{
    AppendArgs,
    Input,
    clumsy_fp8_kv_append,
};

fn bytes_mut(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: u32 permits every bit pattern, and this borrow uniquely owns the backing.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), size_of_val(words)) }
}

#[test]
fn append_preserves_page_bytes_for_partial_runs_scales_and_strided_inputs() {
    const SIZE: usize = 16;
    const HEADS: usize = 3;
    const GUARD: usize = 16;
    // page, first, count, old scale, zero prefix, zero input, expected scale multiplier.
    // A multiplier of zero denotes the unchanged old scale, -1 denotes unit scale.
    let runs = [
        (3usize, 0usize, 1usize, 1f32, false, false, 3f32),
        (0, 7, 1, 4., false, false, 0.),
        (6, 7, 1, 1. / 64., false, false, 1.),
        (2, 3, 2, 1. / 64., false, false, 1.),
        (5, 0, 16, 1., false, false, 1.),
        (1, 7, 1, 8., true, false, 3.),
        (7, 15, 1, 8., true, false, 1.),
        (4, 7, 1, 8., true, true, -1.),
    ];
    let slots = runs
        .iter()
        .flat_map(|&(page, first, count, ..)| (0..count).map(move |i| (page * SIZE + first + i) as u32))
        .collect::<Vec<_>>()
        .into_boxed_slice();
    for dim in [1usize, 31, 32, 33, 65] {
        let width = HEADS * dim;
        let page_bytes = (16 + SIZE * width).next_multiple_of(16);
        let extent = GUARD + runs.len() * page_bytes + GUARD;
        for kinds in [[0u32, 1], [2, 3], [3, 2]] {
            let strides = [2usize, 3].map(|cs| {
                let hs = dim * cs + 3;
                [HEADS * hs + 5, hs, cs]
            });
            let scales = [0.5f32, 2.];
            let inputs = core::array::from_fn::<_, 2, _>(|part| {
                let element_bytes = match kinds[part] {
                    0 => 2,
                    1 => 4,
                    _ => 1,
                };
                let extent = GUARD + slots.len() * strides[part][0] * element_bytes + GUARD;
                let mut input = vec![0x5a5a5a5au32; extent.div_ceil(4)].into_boxed_slice();
                let mut token = 0;
                for &(_, _, count, _, _, zero_input, _) in &runs {
                    for t in token..token + count {
                        for head in 0..HEADS {
                            for col in 0..dim {
                                let peak = if part == 0 { 224. } else { 112. };
                                let value = if zero_input {
                                    if col % 2 == 0 { 0. } else { -0. }
                                } else {
                                    match col % 4 {
                                        0 => peak,
                                        1 => -peak,
                                        2 => 0.,
                                        _ => -0.,
                                    }
                                };
                                let offset = GUARD
                                    + (t * strides[part][0] + head * strides[part][1] + col * strides[part][2])
                                        * element_bytes;
                                let out = &mut bytes_mut(&mut input)[offset..];
                                match kinds[part] {
                                    0 => out[..2].copy_from_slice(&BF16::from_f32(value).to_bits().to_ne_bytes()),
                                    1 => out[..4].copy_from_slice(&value.to_ne_bytes()),
                                    2 => out[0] = F8E4M3FN::from_f32(value).to_bits(),
                                    _ => out[0] = F8E5M2::from_f32(value).to_bits(),
                                }
                            }
                        }
                    }
                    token += count;
                }
                input
            });
            let original_inputs = inputs.clone();
            let mut caches = core::array::from_fn::<_, 2, _>(|_| vec![0xa5a5a5a5u32; extent / 4].into_boxed_slice());
            for cache in &mut caches {
                for &(page, first, _, old, zero_prefix, _, _) in &runs {
                    let base = GUARD + page * page_bytes;
                    let out = &mut bytes_mut(cache)[base..];
                    out[..4].copy_from_slice(&old.to_ne_bytes());
                    for i in 0..first * width {
                        let value = if zero_prefix {
                            if i % 2 == 0 { 0. } else { -0. }
                        } else {
                            (i % 7) as f32 - 3.
                        };
                        out[16 + i] = F8E4M3FN::from_f32(value).to_bits();
                    }
                }
            }
            let mut expected = caches.clone();
            for part in 0..2 {
                let peak = if part == 0 { 224. } else { 112. };
                let input_scale = if kinds[part] < 2 { 1. } else { scales[part] };
                for &(page, first, count, old, _, zero_input, multiplier) in &runs {
                    let scale = if multiplier == 0. {
                        old
                    } else if multiplier == -1. {
                        1.
                    } else {
                        peak * input_scale / 448. * multiplier
                    };
                    let base = GUARD + page * page_bytes;
                    let out = &mut bytes_mut(&mut expected[part])[base..];
                    out[..4].copy_from_slice(&scale.to_ne_bytes());
                    out[4..16].fill(0);
                    for i in 0..first * width {
                        let value = F8E4M3FN::from_bits(out[16 + i]).to_f32();
                        if scale != old && value != 0. {
                            out[16 + i] = F8E4M3FN::from_f32(value * (old / scale)).to_bits();
                        }
                    }
                    for row in first..first + count {
                        for head in 0..HEADS {
                            for col in 0..dim {
                                let value = if zero_input {
                                    if col % 2 == 0 { 0. } else { -0. }
                                } else {
                                    match col % 4 {
                                        0 => peak,
                                        1 => -peak,
                                        2 => 0.,
                                        _ => -0.,
                                    }
                                };
                                let normalized = if kinds[part] < 2 {
                                    value / scale
                                } else {
                                    value * (input_scale / scale)
                                };
                                out[16 + row * width + head * dim + col] = F8E4M3FN::from_f32(normalized).to_bits();
                            }
                        }
                    }
                }
            }
            let input = core::array::from_fn(|part| Input {
                data: Global::new(inputs[part].as_ptr()).cast::<u8>().offset_elements(GUARD),
                scale: Global::new(if kinds[part] < 2 {
                    core::ptr::null()
                } else {
                    &scales[part]
                }),
                strides: strides[part].map(|stride| stride as u64),
                kind: kinds[part],
            });
            let cache = caches
                .each_mut()
                .map(|cache| Global::new_mut(cache.as_mut_ptr()).cast::<u8>().offset_elements(GUARD));
            // SAFETY: disjoint initialized inputs and aligned private pages, one
            // contiguous incoming run per page, valid prefixes and finite values.
            unsafe {
                clumsy_fp8_kv_append(AppendArgs {
                    input,
                    cache,
                    slots: Global::from(slots.as_ref()),
                    page_bytes: page_bytes as u64,
                    tokens: slots.len() as u32,
                    block_size: SIZE as u32,
                    heads: HEADS as u32,
                    dim: dim as u32,
                });
            }
            assert_eq!(caches, expected, "dim {dim}, input kinds {kinds:?}");
            assert_eq!(inputs, original_inputs);
        }
    }
}
