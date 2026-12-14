use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::paged::flash::{
    Element,
    FlashArgs,
};

#[test]
fn dense_128_row_tiles_preserve_distinct_rows_and_channel_tails() {
    check::<BF16>();
    check::<f32>();
}

fn check<T>()
where
    T: Element + MemoryValue + CastImpl<BF16> + PartialEq + core::fmt::Debug,
    BF16: CastImpl<T>,
    f32: CastImpl<T>,
{
    let (tokens, heads, keys) = (97usize, 2usize, 128usize);
    for (dim, padded, columns) in [(33, 64, 128), (64, 64, 128), (128, 128, 32), (128, 128, 64)] {
        let query = (0..tokens * heads * dim)
            .map(|i| {
                let sign: f32 = if (i / dim).is_multiple_of(3) { 1.0 } else { -1.0 };
                (if i % dim == 0 { sign * 64.0 } else { 0.0 }).conv::<T>()
            })
            .collect::<Vec<_>>();
        let key = (0..keys * dim)
            .map(|i| {
                BF16::from_f32(if i % dim == 0 {
                    if (i / dim).is_multiple_of(2) { 2.0 } else { -2.0 }
                } else {
                    0.0
                })
            })
            .collect::<Vec<_>>();
        let value = (0..keys * dim)
            .map(|i| {
                let sign = if (i / dim).is_multiple_of(2) { 1.0 } else { -1.0 };
                BF16::from_f32(sign * (0.5 + (i % dim % 7) as f32 * 0.125))
            })
            .collect::<Vec<_>>();
        let tiles = [0u32, tokens as u32, 0, 0, 0, keys as u32];
        let poison = 99.0f32.conv::<T>();
        let count = tokens * heads * dim;
        let mut output = vec![poison; count + 8];
        let mut lse = vec![99.0f32; tokens * heads + 8];
        unsafe {
            T::dense_entry(padded, 128, columns).unwrap().dispatch(FlashArgs {
                query: Global::new(query.as_ptr()),
                key: Global::new(key.as_ptr()),
                value: Global::new(value.as_ptr()),
                tables: Global::new(core::ptr::null()),
                tiles: Global::new(tiles.as_ptr()),
                output: Global::new_mut(output.as_mut_ptr().add(4)),
                partial: Global::new_mut(core::ptr::null_mut()),
                lse: Global::new_mut(lse.as_mut_ptr().add(4)),
                query_strides: [(heads * dim) as u64, dim as u64, 1],
                key_strides: [dim as u64, dim as u64, 1],
                value_strides: [dim as u64, dim as u64, 1],
                tokens: tokens as u32,
                tile_count: 1,
                heads: heads as u32,
                kv_heads: 1,
                dim: dim as u32,
                block_size: 0,
                max_len: keys as u32,
                splits: 1,
                grouped: 0,
                scale: 1.0,
                causal: 0,
                window: 0,
            });
        }
        assert_eq!(&output[..4], &[poison; 4]);
        assert_eq!(&output[count + 4..], &[poison; 4]);
        assert_eq!(&lse[..4], &[99.0; 4]);
        assert_eq!(&lse[tokens * heads + 4..], &[99.0; 4]);
        // The opposite-sign keys have exp(-256) mass, which rounds to zero.
        // The 64 equal winning keys give an exact dyadic output independently
        // for every row, including the second MR fragment and its 33-row tail.
        for (i, actual) in output[4..count + 4].iter().enumerate() {
            let sign: f32 = if (i / dim).is_multiple_of(3) { 1.0 } else { -1.0 };
            let expected = (sign * (0.5 + (i % dim % 7) as f32 * 0.125)).conv::<T>();
            assert_eq!(*actual, expected, "D={dim} N={columns} element={i}");
        }
        for &actual in &lse[4..tokens * heads + 4] {
            assert!(
                (actual - (128.0 + 64.0f32.ln())).abs() < 3e-5,
                "D={dim} N={columns} LSE={actual}"
            );
        }
    }
}
