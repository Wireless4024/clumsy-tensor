use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    memory::Global,
};
use clumsy_kernels_nn::paged::flash::{
    self,
    CombineArgs,
    FlashArgs,
};

#[test]
fn split_forward_and_combine_preserve_empty_splits_and_tail_rows() {
    split::<f32>();
    split::<BF16>();
}
#[test]
fn combine_exports_cover_dimension_and_split_boundaries() {
    combine_exports::<f32>();
    combine_exports::<BF16>();
}
#[test]
fn final_lse_marks_rows_without_probability_mass() {
    dead_rows::<f32>();
    dead_rows::<BF16>();
}
#[test]
fn fp8_pages_keep_independent_scales_across_matrix_tiles() {
    use clumsy_compute::F8E4M3FN as Fp8;
    use flash::fp8::{
        Args,
        Source,
    };
    for dim in [17usize, 63, 127, 255, 511] {
        for stages in [2, 1] {
            let padded = dim.next_power_of_two().max(32);
            let block_size = 23;
            let length = 67usize;
            let heads = 3usize;
            let forward_bytes = flash::fp8::shared_bytes(padded, stages);
            let backward_bytes = flash::fp8_backward::shared_bytes(padded, stages);
            assert!(flash::fp8::entry(padded, flash::fp8::shared_bytes(padded, 1) - 1).is_none());
            assert!(flash::fp8_backward::entry(padded, flash::fp8_backward::shared_bytes(padded, 1) - 1).is_none());
            assert!(flash::fp8::entry(padded, 65536).is_some());
            assert!(flash::fp8_backward::entry(padded, 65536).is_some());
            let (forward, allocated) = flash::fp8::entry(padded, forward_bytes).unwrap();
            assert_eq!(allocated, forward_bytes);
            let (backward, allocated) = flash::fp8_backward::entry(padded, backward_bytes).unwrap();
            assert_eq!(allocated, backward_bytes);
            let page_bytes = (16 + block_size * dim).div_ceil(16) * 16;
            let blocks = [2u32, 0, 1];
            let mut key = vec![0u128; 3 * page_bytes / 16];
            let mut value = key.clone();
            let kb = unsafe { std::slice::from_raw_parts_mut(key.as_mut_ptr().cast::<u8>(), 3 * page_bytes) };
            let vb = unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), 3 * page_bytes) };
            let ks = [0.25f32, 2., 0.5];
            let vs = [4f32, 0.125, 1.];
            for page in 0..3 {
                kb[page * page_bytes..page * page_bytes + 4].copy_from_slice(&ks[page].to_le_bytes());
                vb[page * page_bytes..page * page_bytes + 4].copy_from_slice(&vs[page].to_le_bytes());
                for row in 0..block_size {
                    for d in 0..dim {
                        kb[page * page_bytes + 16 + row * dim + d] = Fp8::from_f32(0.25).to_bits();
                        vb[page * page_bytes + 16 + row * dim + d] = Fp8::from_f32((1 + d % 3) as f32).to_bits();
                    }
                }
            }
            let query = vec![Fp8::from_f32(0.5); heads * dim];
            let q_scale = 0.5f32;
            let tiles = [0u32, 1, 0, (length - 1) as u32, 0, length as u32];
            for window in [0u32, 39] {
                let mut output = vec![BF16::from_f32(99.); heads * dim + 2];
                let mut lse = vec![99f32; heads];
                let args = Args {
                    query_scale: Global::new(&q_scale),
                    attention: FlashArgs {
                        query: Global::new(query.as_ptr()),
                        key: Source {
                            bytes: Global::new(kb.as_ptr()),
                            page_bytes: page_bytes as u64,
                            offset: 0,
                        },
                        value: Source {
                            bytes: Global::new(vb.as_ptr()),
                            page_bytes: page_bytes as u64,
                            offset: 0,
                        },
                        tables: Global::new(blocks.as_ptr()),
                        tiles: Global::new(tiles.as_ptr()),
                        output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
                        partial: Global::new_mut(std::ptr::null_mut()),
                        lse: Global::new_mut(lse.as_mut_ptr()),
                        query_strides: [(heads * dim) as u64, dim as u64, 1],
                        key_strides: [dim as u64, dim as u64, 1],
                        value_strides: [dim as u64, dim as u64, 1],
                        tokens: 1,
                        tile_count: 1,
                        heads: heads as u32,
                        kv_heads: 1,
                        dim: dim as u32,
                        block_size: block_size as u32,
                        max_len: length as u32,
                        splits: 1,
                        grouped: 1,
                        scale: 1. / dim as f32,
                        causal: 1,
                        window,
                    },
                };
                unsafe {
                    forward.dispatch(args);
                }
                let start = if window == 0 { 0 } else { length - window as usize };
                let weights = (start..length)
                    .map(|p| (0.0625 * ks[blocks[p / block_size] as usize]).exp())
                    .collect::<Vec<_>>();
                let sum: f32 = weights.iter().sum();
                let average = weights
                    .iter()
                    .zip(start..length)
                    .map(|(w, p)| w * vs[blocks[p / block_size] as usize])
                    .sum::<f32>()
                    / sum;
                for head in 0..heads {
                    assert!(
                        (lse[head] - sum.ln()).abs() < 3e-5,
                        "D={dim} window={window}: LSE {} != {}",
                        lse[head],
                        sum.ln()
                    );
                    for d in 0..dim {
                        let expected = average * (1 + d % 3) as f32;
                        let got = output[1 + head * dim + d].to_f32();
                        assert!(
                            (got - expected).abs() <= 0.06 * expected.abs(),
                            "D={dim} window={window}: {got} != {expected}"
                        );
                    }
                }
                assert_eq!(output[0].to_f32(), 99.);
                assert_eq!(output.last().unwrap().to_f32(), 99.);
                // A query placed before the tile's first key sees nothing.
                let unseen = [0u32, 1, 0, 0, 1, 2];
                let mut unseen_output = vec![BF16::from_f32(99.); heads * dim];
                let mut unseen_lse = vec![99f32; heads];
                unsafe {
                    forward.dispatch(Args {
                        attention: FlashArgs {
                            tiles: Global::new(unseen.as_ptr()),
                            output: Global::new_mut(unseen_output.as_mut_ptr()),
                            lse: Global::new_mut(unseen_lse.as_mut_ptr()),
                            ..args.attention
                        },
                        ..args
                    });
                }
                assert_eq!(unseen_lse, [f32::INFINITY; 3], "D={dim} window={window}");
                assert!(
                    unseen_output.iter().all(|value| value.to_f32() == 0.0),
                    "D={dim} window={window}"
                );
                // The same row in a split launch stores the partial marker.
                let mut split_partial = vec![99f32; 2 * heads * dim];
                let mut split_lse = vec![99f32; 2 * heads];
                unsafe {
                    forward.dispatch(Args {
                        attention: FlashArgs {
                            tiles: Global::new(unseen.as_ptr()),
                            output: Global::new_mut(std::ptr::null_mut()),
                            partial: Global::new_mut(split_partial.as_mut_ptr()),
                            lse: Global::new_mut(split_lse.as_mut_ptr()),
                            splits: 2,
                            ..args.attention
                        },
                        ..args
                    });
                }
                assert_eq!(split_lse, [f32::NEG_INFINITY; 6], "D={dim} window={window}");
                assert!(
                    split_partial.iter().all(|&value| value == 0.0),
                    "D={dim} window={window}"
                );
                let grad = vec![1f32; heads * dim];
                let grad_encoded = vec![Fp8::from_f32(4.); heads * dim];
                let grad_scale = 0.25f32;
                // These small positive BF16 values and unit gradients make every
                // F32 partial sum exact, so an independent F64 sum needs no tolerance.
                let expected_delta = (0..heads)
                    .map(|head| {
                        (0..dim)
                            .map(|d| f64::from(output[1 + head * dim + d].to_f32()) * f64::from(grad[head * dim + d]))
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>();
                let mut delta = vec![0f32; heads];
                let mut dq = vec![f32::NAN; heads * dim];
                let mut dk = vec![0f32; 3 * block_size * dim];
                let mut dv = dk.clone();
                unsafe {
                    flash::prepare::clumsy_attention_backward_prepare::TYPED.dispatch(flash::prepare::PrepareArgs {
                        output: Global::new(output.as_ptr().wrapping_add(1)),
                        grad: Global::new(grad.as_ptr().cast::<u8>()),
                        delta: Global::new_mut(delta.as_mut_ptr()),
                        dq: Global::new_mut(dq.as_mut_ptr()),
                        rows: heads as u64,
                        dim: dim as u32,
                        grad_is_f32: 1,
                        dq_elements: (heads * dim) as u64,
                    });
                    assert!(dq.iter().all(|&value| value.to_bits() == 0));
                    for head in 0..heads {
                        assert_eq!(
                            f64::from(delta[head]),
                            expected_delta[head],
                            "delta D={dim} stages={stages} window={window} head={head}"
                        );
                    }
                    backward.dispatch(flash::fp8_backward::Args {
                        forward: args,
                        grad: Global::new(grad_encoded.as_ptr()),
                        grad_scale: Global::new(&grad_scale),
                        delta: Global::new(delta.as_ptr()),
                        dq: Global::new_mut(dq.as_mut_ptr()),
                        dk: Global::new_mut(dk.as_mut_ptr()),
                        dv: Global::new_mut(dv.as_mut_ptr()),
                    });
                }
                let mut eq = vec![0f64; heads * dim];
                let mut ek = vec![0f64; dk.len()];
                let mut ev = ek.clone();
                for head in 0..heads {
                    for (position, weight) in (start..length).zip(&weights) {
                        let page = blocks[position / block_size] as usize;
                        let slot = page * block_size + position % block_size;
                        let p = f64::from(*weight / sum);
                        let dp = (0..dim).map(|d| f64::from(vs[page] * (1 + d % 3) as f32)).sum::<f64>();
                        let ds = p * (dp - expected_delta[head]) * f64::from(args.attention.scale);
                        for d in 0..dim {
                            eq[head * dim + d] += ds * f64::from(0.25 * ks[page]);
                            ek[slot * dim + d] += ds * 0.25;
                            ev[slot * dim + d] += p;
                        }
                    }
                }
                for (name, actual, expected) in [("dQ", &dq, &eq), ("dK", &dk, &ek), ("dV", &dv, &ev)] {
                    let peak = expected.iter().map(|v| v.abs()).fold(0f64, f64::max);
                    for (i, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (f64::from(*actual) - expected).abs() <= 0.1 * peak + 1e-6,
                            "{name} D={dim} window={window} index={i}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
    }
}
fn combine_exports<T: flash::Element + CastImpl<f32>>()
where
    f32: CastImpl<T>,
{
    for dim in [0, 513, usize::MAX] {
        assert!(T::combine(dim, 2).is_none());
    }
    for splits in [0, 1, 129, usize::MAX] {
        assert!(T::combine(32, splits).is_none());
    }
    for dim in [1, 32, 33, 64, 65, 256, 257, 512] {
        for splits in [2, 3, 5, 9, 17, 33, 65, 128] {
            let rows = 3;
            let expected = (0..rows * dim).map(|i| 1.0 + (i % 5) as f32 / 4.0).collect::<Vec<_>>();
            let partial = expected.repeat(splits);
            let lse = vec![0f32; splits * rows];
            let mut output = vec![99f32.conv::<T>(); rows * dim + 2];
            let mut final_lse = vec![99f32; rows + 2];
            let args = CombineArgs {
                partial: Global::new(partial.as_ptr()),
                lse: Global::new(lse.as_ptr()),
                output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
                final_lse: Global::new_mut(final_lse.as_mut_ptr().wrapping_add(1)),
                rows: rows as u32,
                dim: dim as u32,
                splits: splits as u32,
            };
            unsafe {
                T::combine(dim, splits).unwrap().dispatch(args);
            }
            for (actual, expected) in output[1..=rows * dim].iter().zip(expected) {
                assert_eq!((*actual).conv::<f32>(), expected, "D={dim} splits={splits}");
            }
            for &actual in &final_lse[1..=rows] {
                assert!((actual - (splits as f32).ln()).abs() < 3e-5);
            }
            assert_eq!(output[0].conv::<f32>(), 99.0);
            assert_eq!((*output.last().unwrap()).conv::<f32>(), 99.0);
            assert_eq!(final_lse[0], 99.0);
            assert_eq!(*final_lse.last().unwrap(), 99.0);
        }
    }
}
fn split<T: flash::Element + CastImpl<f32>>()
where
    f32: CastImpl<T>,
{
    // The first query sees one key; the final two straddle an N-tile boundary.
    // Constant scores and piecewise-constant values give independent partial/LSE
    // and final-output oracles, including non-power-of-two and empty splits.
    for (dim, n, heads, splits) in [
        (32, 128, 6, 65),
        (32, 256, 2, 3),
        (64, 64, 3, 9),
        (64, 128, 3, 9),
        (64, 256, 2, 3),
        (128, 64, 2, 3),
        (128, 128, 2, 3),
        (256, 32, 2, 3),
        (256, 64, 2, 3),
        (512, 16, 2, 3),
    ] {
        let len = 2 * n + 1;
        let rows = 3 * heads;
        let query = vec![0f32.conv::<T>(); rows * dim];
        let mut cache = vec![BF16::from_f32(0.0); 2 * len * dim];
        for position in 0..len {
            for d in 0..dim {
                cache[len * dim + position * dim + d] = BF16::from_f32((position / n + 1 + d % 5) as f32);
            }
        }
        let table = [0u32];
        let tiles = [0u32, 1, 0, 0, 0, len as u32, 1, 2, 0, (2 * n - 1) as u32, 0, len as u32];
        let mut partial = vec![f32::NAN; splits * rows * dim + 2];
        let mut lse = vec![f32::NAN; splits * rows + 2];
        partial[0] = 99.0;
        partial[splits * rows * dim + 1] = 99.0;
        lse[0] = 99.0;
        lse[splits * rows + 1] = 99.0;
        let args = FlashArgs {
            query: Global::new(query.as_ptr()),
            key: Global::new(cache.as_ptr()),
            value: Global::new(cache.as_ptr().wrapping_add(len * dim)),
            tables: Global::new(table.as_ptr()),
            tiles: Global::new(tiles.as_ptr()),
            output: Global::new_mut(std::ptr::null_mut()),
            partial: Global::new_mut(partial.as_mut_ptr().wrapping_add(1)),
            lse: Global::new_mut(lse.as_mut_ptr().wrapping_add(1)),
            query_strides: [(heads * dim) as u64, dim as u64, 1],
            key_strides: [dim as u64, dim as u64, 1],
            value_strides: [dim as u64, dim as u64, 1],
            tokens: 3,
            tile_count: 2,
            heads: heads as u32,
            kv_heads: 1,
            dim: dim as u32,
            block_size: len as u32,
            max_len: len as u32,
            splits: splits as u32,
            grouped: 0,
            scale: 1.0,
            causal: 1,
            window: 0,
        };
        unsafe {
            T::entry(dim, n).unwrap().dispatch(args);
        }
        for split in 0..splits {
            for (token, end) in [1, 2 * n, len].into_iter().enumerate() {
                for head in 0..heads {
                    let count = end.saturating_sub(split * n).min(n);
                    let row = token * heads + head;
                    let actual = lse[1 + split * rows + row];
                    if count == 0 {
                        assert_eq!(actual, f32::NEG_INFINITY);
                    } else {
                        assert!(
                            (actual - (count as f32).ln()).abs() < 3e-5,
                            "D={dim} split={split} row={row} LSE={actual}"
                        );
                    }
                    for d in 0..dim {
                        let expected = if count == 0 { 0.0 } else { (split + 1 + d % 5) as f32 };
                        assert_eq!(
                            partial[1 + (split * rows + row) * dim + d],
                            expected,
                            "D={dim} split={split} row={row} d={d}"
                        );
                    }
                }
            }
        }
        let mut output = vec![99f32.conv::<T>(); rows * dim + 2];
        let mut final_lse = vec![99f32; rows + 2];
        let combine = CombineArgs {
            partial: Global::new(partial.as_ptr().wrapping_add(1)),
            lse: Global::new(lse.as_ptr().wrapping_add(1)),
            output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
            final_lse: Global::new_mut(final_lse.as_mut_ptr().wrapping_add(1)),
            rows: rows as u32,
            dim: dim as u32,
            splits: splits as u32,
        };
        unsafe {
            T::combine(dim, splits).unwrap().dispatch(combine);
        }
        for (token, end) in [1, 2 * n, len].into_iter().enumerate() {
            for head in 0..heads {
                for d in 0..dim {
                    assert!((final_lse[1 + token * heads + head] - (end as f32).ln()).abs() < 3e-5);
                    let sum = (0..end).map(|p| (p / n + 1 + d % 5) as f32).sum::<f32>();
                    let expected = BF16::from_f32(sum / end as f32).to_f32();
                    let actual = output[1 + (token * heads + head) * dim + d].conv::<f32>();
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "D={dim} token={token} d={d}: {actual} != {expected}"
                    );
                }
            }
        }
        for buffer in [&partial, &lse] {
            assert_eq!(buffer[0], 99.0);
            assert_eq!(*buffer.last().unwrap(), 99.0);
        }
        assert_eq!(output[0].conv::<f32>(), 99.0);
        assert_eq!((*output.last().unwrap()).conv::<f32>(), 99.0);
        assert_eq!(final_lse[0], 99.);
        assert_eq!(*final_lse.last().unwrap(), 99.);
    }
}
fn dead_rows<T: flash::Element + CastImpl<f32>>()
where
    f32: CastImpl<T>,
{
    for (dim, n) in [(32, 128), (64, 64), (128, 64), (256, 32), (512, 16)] {
        let heads = 2;
        let table = [0u32];
        // Causal token 0 sits before the tile's first key and sees nothing;
        // token 1 sees exactly that key.
        let query = vec![0f32.conv::<T>(); 2 * heads * dim];
        let mut cache = vec![BF16::from_f32(0.0); 4 * dim];
        cache[3 * dim..].fill(BF16::from_f32(3.0));
        let tiles = [0u32, 2, 0, 0, 1, 2];
        let mut output = vec![99f32.conv::<T>(); 2 * heads * dim];
        let mut lse = vec![99f32; 2 * heads];
        let args = FlashArgs {
            query: Global::new(query.as_ptr()),
            key: Global::new(cache.as_ptr()),
            value: Global::new(cache.as_ptr().wrapping_add(2 * dim)),
            tables: Global::new(table.as_ptr()),
            tiles: Global::new(tiles.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            partial: Global::new_mut(std::ptr::null_mut()),
            lse: Global::new_mut(lse.as_mut_ptr()),
            query_strides: [(heads * dim) as u64, dim as u64, 1],
            key_strides: [dim as u64, dim as u64, 1],
            value_strides: [dim as u64, dim as u64, 1],
            tokens: 2,
            tile_count: 1,
            heads: heads as u32,
            kv_heads: 1,
            dim: dim as u32,
            block_size: 2,
            max_len: 2,
            splits: 1,
            grouped: 0,
            scale: 1.0,
            causal: 1,
            window: 0,
        };
        unsafe {
            T::entry(dim, n).unwrap().dispatch(args);
        }
        for head in 0..heads {
            assert_eq!(lse[head], f32::INFINITY, "D={dim} head={head}: unseen row");
            assert!(
                lse[heads + head].abs() < 3e-5,
                "D={dim} head={head}: {}",
                lse[heads + head]
            );
            for d in 0..dim {
                assert_eq!(output[head * dim + d].conv::<f32>(), 0.0, "D={dim} head={head} d={d}");
                assert_eq!(
                    output[(heads + head) * dim + d].conv::<f32>(),
                    3.0,
                    "D={dim} head={head} d={d}"
                );
            }
        }

        // A NaN query poisons every score of its row, so no split has
        // probability mass and the final LSE is the same marker whether or not
        // the launch was split.
        let len = 2 * n + 1;
        let splits = 3;
        let query = vec![f32::NAN.conv::<T>(); heads * dim];
        let mut cache = vec![BF16::from_f32(0.0); 2 * len * dim];
        cache[len * dim..].fill(BF16::from_f32(1.0));
        let tiles = [0u32, 1, 0, (len - 1) as u32, 0, len as u32];
        let packet = |splits: usize, output: *mut T, partial: *mut f32, lse: *mut f32| -> FlashArgs<T> {
            FlashArgs {
                query: Global::new(query.as_ptr()),
                key: Global::new(cache.as_ptr()),
                value: Global::new(cache.as_ptr().wrapping_add(len * dim)),
                tables: Global::new(table.as_ptr()),
                tiles: Global::new(tiles.as_ptr()),
                output: Global::new_mut(output),
                partial: Global::new_mut(partial),
                lse: Global::new_mut(lse),
                query_strides: [(heads * dim) as u64, dim as u64, 1],
                key_strides: [dim as u64, dim as u64, 1],
                value_strides: [dim as u64, dim as u64, 1],
                tokens: 1,
                tile_count: 1,
                heads: heads as u32,
                kv_heads: 1,
                dim: dim as u32,
                block_size: len as u32,
                max_len: len as u32,
                splits: splits as u32,
                grouped: 0,
                scale: 1.0,
                causal: 1,
                window: 0,
            }
        };
        let mut output = vec![99f32.conv::<T>(); heads * dim];
        let mut unsplit = vec![99f32; heads];
        unsafe {
            T::entry(dim, n).unwrap().dispatch(packet(
                1,
                output.as_mut_ptr(),
                std::ptr::null_mut(),
                unsplit.as_mut_ptr(),
            ));
        }
        let mut partial = vec![99f32; splits * heads * dim];
        let mut partial_lse = vec![99f32; splits * heads];
        unsafe {
            T::entry(dim, n).unwrap().dispatch(packet(
                splits,
                std::ptr::null_mut(),
                partial.as_mut_ptr(),
                partial_lse.as_mut_ptr(),
            ));
        }
        assert!(
            partial_lse.iter().all(|&value| value == f32::NEG_INFINITY),
            "D={dim}: {partial_lse:?}"
        );
        let mut combined = vec![99f32.conv::<T>(); heads * dim];
        let mut combined_lse = vec![99f32; heads];
        unsafe {
            T::combine(dim, splits).unwrap().dispatch(CombineArgs {
                partial: Global::new(partial.as_ptr()),
                lse: Global::new(partial_lse.as_ptr()),
                output: Global::new_mut(combined.as_mut_ptr()),
                final_lse: Global::new_mut(combined_lse.as_mut_ptr()),
                rows: heads as u32,
                dim: dim as u32,
                splits: splits as u32,
            });
        }
        assert_eq!(unsplit, [f32::INFINITY; 2], "D={dim} unsplit");
        assert_eq!(combined_lse, [f32::INFINITY; 2], "D={dim} combined");
        assert!(
            output
                .iter()
                .chain(&combined)
                .all(|value| (*value).conv::<f32>().is_nan()),
            "D={dim}: a poisoned row must stay visible in the output"
        );
    }
}
