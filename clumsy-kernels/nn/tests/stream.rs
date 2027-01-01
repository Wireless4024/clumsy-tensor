use clumsy_compute::{
    BF16,
    memory::Global,
    subgroup::DEFAULT_LANES,
};
use clumsy_kernels_nn::stream::{
    StreamBackwardArgs,
    clumsy_attention_stream_backward_bf16,
};

#[test]
fn query_gradient_reordered_pages_and_strided_query() {
    let lanes = DEFAULT_LANES;
    for dim in [
        1,
        lanes - 1,
        lanes,
        lanes + 1,
        2 * lanes - 1,
        2 * lanes,
        2 * lanes + 1,
        4 * lanes + 1,
    ] {
        let zero = BF16::from_f32(0.0);
        let query = vec![zero; 4 * dim * 2].into_boxed_slice();
        let output = vec![zero; 4 * dim].into_boxed_slice();
        let grad = vec![BF16::from_f32(1.0); 4 * dim].into_boxed_slice();
        let mut cache = vec![BF16::from_f32(f32::NAN); 18 * dim].into_boxed_slice();
        let pages = [2u32, 0, 1];
        let queries = [0u32, 7, 0, 7];
        for position in 0..8 {
            let slot = pages[position / 3] as usize * 3 + position % 3;
            let sign = if position % 2 == 0 { 1.0 } else { -1.0 };
            for d in 0..dim {
                let key = if d % 2 == 0 { 0.125 } else { -0.125 };
                cache[slot * dim + d] = BF16::from_f32(sign * key);
                cache[(9 + slot) * dim + d] = BF16::from_f32(sign);
            }
        }
        let lse = [8f32.ln(); 4];
        let mut dq = vec![123f32; 4 * dim + 8].into_boxed_slice();
        let mut dk = vec![0f32; 18 * dim].into_boxed_slice();
        let mut dv = vec![0f32; 18 * dim].into_boxed_slice();
        let args = StreamBackwardArgs {
            query: Global::new(query.as_ptr()),
            cache: Global::new(cache.as_ptr()),
            output: Global::new(output.as_ptr()),
            grad: Global::new(grad.as_ptr()),
            lse: Global::new(lse.as_ptr()),
            tables: Global::new(pages.as_ptr()),
            queries: Global::new(queries.as_ptr()),
            dq: Global::new_mut(dq.as_mut_ptr().wrapping_add(4)),
            dk: Global::new_mut(dk.as_mut_ptr()),
            dv: Global::new_mut(dv.as_mut_ptr()),
            query_strides: [(4 * dim) as u64, (2 * dim) as u64, 2],
            value_offset: (9 * dim) as u64,
            tokens: 2,
            heads: 2,
            kv_heads: 1,
            dim: dim as u32,
            block_size: 3,
            scale: 0.5,
            window: 0,
            causal: 0,
            key_length: 8,
            scale_log2: (0.5 * core::f64::consts::LOG2_E) as f32,
            round_probability: 0,
        };
        // Q is zero, so P=1/8. Alternating V gives O=0 and dP=±dim.
        // dS and K have the same position sign, hence dQ=±dim/16.
        // Each query head receives two tokens' dV contributions.
        // SAFETY: both heads visit the same eight initialized positions;
        // each has separate zeroed physical gradients.
        unsafe { clumsy_attention_stream_backward_bf16(args) };
        assert_eq!(&dq[..4], &[123.0; 4]);
        assert_eq!(&dq[4 + 4 * dim..], &[123.0; 4]);
        for (index, value) in dq[4..4 + 4 * dim].iter().enumerate() {
            let expected = dim as f32 / 16.0 * if index % dim % 2 == 0 { 1.0 } else { -1.0 };
            assert_eq!(*value, expected, "dim={dim}, element={index}");
        }
        assert!(dk.iter().all(|value| *value == 0.0));
        for slot in 0..9 {
            let expected = if slot == 5 { 0.0 } else { 0.25 };
            assert!(
                dv[slot * 2 * dim..(slot + 1) * 2 * dim]
                    .iter()
                    .all(|value| *value == expected)
            );
        }
    }
}

#[test]
fn streaming_attention_masks_page_padding_and_rescales_prior_tiles() {
    use clumsy_kernels_nn::stream::{
        StreamArgs,
        TrainingArgs,
        clumsy_attention_stream_bf16,
        clumsy_attention_stream_training_bf16,
    };
    // The latest page comes first in memory. The largest score in the
    // window is in the earlier tile; masked values must never contribute.
    // K stores channel pairs. V stores two independent planes of 32 slots.
    let mut keys = [BF16::ZERO; 64];
    let mut values = [BF16::from_f32(f32::NAN); 64];
    keys[31 * 2] = BF16::from_f32(1.);
    values[31] = BF16::from_f32(3.);
    values[0] = BF16::from_f32(6.);
    values[32 + 31] = BF16::from_f32(6.);
    values[32] = BF16::from_f32(3.);
    let mut output = [BF16::ZERO; 4];
    let mut lse = [f32::NAN; 2];
    let query = [BF16::from_f32(1.), BF16::ZERO, BF16::ZERO, BF16::ZERO];
    let tables = [1, 0];
    let queries = [0, 16];
    // SAFETY: both heads read the same two valid positions of the one KV
    // head and write distinct output elements. The supplied table covers both.
    unsafe {
        let stream = StreamArgs {
            query: Global::new(query.as_ptr()),
            key: Global::new(keys.as_ptr()),
            value: Global::new(values.as_ptr()),
            tables: Global::new(tables.as_ptr()),
            queries: Global::new(queries.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            strides: [[4, 2, 1], [2, 2, 1], [1, 64, 32]],
            tokens: 1,
            heads: 2,
            kv_heads: 1,
            dim: 2,
            block_size: 16,
            max_len: 32,
            window: 2,
            causal: 1,
            ascending: 0,
            columns: 16,
            scale: core::f32::consts::LN_2,
        };
        clumsy_attention_stream_bf16(stream);
        assert_eq!(output.map(BF16::to_f32), [4., 5., 4.5, 4.5]);
        clumsy_attention_stream_training_bf16(TrainingArgs {
            stream,
            lse: Global::new_mut(lse.as_mut_ptr()),
        });
    }
    assert_eq!(output.map(BF16::to_f32), [4., 5., 4.5, 4.5]);
    for (actual, expected) in lse.into_iter().zip([3f32.ln(), 2f32.ln()]) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn streaming_attention_pairs_match_strided_rows_with_scalar_tails() {
    use clumsy_kernels_nn::stream::{
        StreamArgs,
        TrainingArgs,
        clumsy_attention_stream_training_bf16,
    };
    // An odd row starts alternate pairs halfway through a word, leaves a
    // single query/key channel and spans one full output strip plus a tail.
    const DIM: usize = 259;
    let run = |stride: usize| {
        let rows = |count: usize, seed: usize| {
            let mut data = vec![BF16::from_f32(f32::NAN); count * DIM * stride].into_boxed_slice();
            for (i, x) in data.iter_mut().step_by(stride).enumerate() {
                *x = BF16::from_f32(((i * seed % 47) as f32 - 23.) / 31.);
            }
            data
        };
        let q = rows(1, 7);
        let k = rows(17, 11);
        let v = rows(17, 13);
        let queries = [0, 16];
        let tables = [0];
        let mut output = [BF16::from_f32(f32::NAN); DIM];
        let mut lse = [f32::NAN];
        // SAFETY: one query attends to all 17 dense keys in two tiles. Each
        // row spans DIM strided elements and the two outputs are disjoint.
        unsafe {
            clumsy_attention_stream_training_bf16(TrainingArgs {
                stream: StreamArgs {
                    query: Global::new(q.as_ptr()),
                    key: Global::new(k.as_ptr()),
                    value: Global::new(v.as_ptr()),
                    tables: Global::new(tables.as_ptr()),
                    queries: Global::new(queries.as_ptr()),
                    output: Global::new_mut(output.as_mut_ptr()),
                    strides: [[(DIM * stride) as u64, (DIM * stride) as u64, stride as u64]; 3],
                    tokens: 1,
                    heads: 1,
                    kv_heads: 1,
                    dim: DIM as u32,
                    block_size: 0,
                    max_len: 17,
                    window: 0,
                    causal: 1,
                    ascending: 0,
                    columns: 16,
                    scale: 0.0625,
                },
                lse: Global::new_mut(lse.as_mut_ptr()),
            });
        }
        assert!(lse[0].is_finite() && output.iter().all(|x| x.is_finite()));
        (output.map(BF16::to_bits), lse[0].to_bits())
    };
    assert_eq!(run(1), run(2));
}
