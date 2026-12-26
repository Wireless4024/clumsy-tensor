use clumsy_compute::memory::Global;
use clumsy_kernels_nn::paged::{
    AppendArgs,
    AttentionArgs,
    clumsy_kv_append_f32,
    clumsy_paged_av_f32,
    clumsy_paged_qk_f32,
};

#[test]
fn grouped_queries_read_only_the_appended_prefix() {
    let mut cache = [0.; 4];
    let mut scores = [0.; 4];
    let mut values = [0.; 2];
    // SAFETY: slot one is the sole visible token. Both query heads
    // share one KV head and each writes a disjoint output row.
    unsafe {
        clumsy_kv_append_f32(AppendArgs {
            key: Global::new([2.].as_ptr()),
            value: Global::new([5.].as_ptr()),
            slots: Global::new([1].as_ptr()),
            cache: Global::new_mut(cache.as_mut_ptr()),
            key_strides: [1; 3],
            value_strides: [1; 3],
            key_offset: 0,
            value_offset: 2,
            len: 1,
            heads: 1,
            dim: 1,
        });
        let args = AttentionArgs {
            query: Global::new([3., 4.].as_ptr()),
            cache: Global::new(cache.as_ptr()),
            tables: Global::new([1].as_ptr()),
            queries: Global::new([0, 0].as_ptr()),
            weights: Global::new([1., 0., 1., 0.].as_ptr()),
            output: Global::new_mut(scores.as_mut_ptr()),
            query_strides: [2, 1, 1],
            key_offset: 0,
            value_offset: 2,
            len: 4,
            heads: 2,
            kv_heads: 1,
            dim: 1,
            block_size: 1,
            max_len: 2,
            scale: 0.5,
        };
        clumsy_paged_qk_f32(args);
        clumsy_paged_av_f32(AttentionArgs {
            len: 2,
            output: Global::new_mut(values.as_mut_ptr()),
            ..args
        });
    }
    assert_eq!(scores, [3., f32::NEG_INFINITY, 4., f32::NEG_INFINITY]);
    assert_eq!(values, [5.; 2]);
}

#[test]
fn streaming_attention_masks_page_padding_and_rescales_prior_tiles() {
    use clumsy_compute::BF16;
    use clumsy_kernels_nn::paged::portable::{
        StreamArgs,
        TrainingArgs,
        clumsy_attention_stream_bf16,
        clumsy_attention_stream_training_bf16,
    };
    // The latest page comes first in memory. The largest score in the
    // window is in the earlier tile; masked values must never contribute.
    let mut keys = [BF16::ZERO; 32];
    let mut values = [BF16::from_f32(f32::NAN); 32];
    keys[31] = BF16::from_f32(1.);
    values[31] = BF16::from_f32(3.);
    values[0] = BF16::from_f32(6.);
    let mut output = [BF16::ZERO; 2];
    let mut lse = [f32::NAN; 2];
    let query = [BF16::from_f32(1.), BF16::ZERO];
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
            strides: [[1; 3]; 3],
            tokens: 1,
            heads: 2,
            kv_heads: 1,
            dim: 1,
            block_size: 16,
            max_len: 32,
            window: 2,
            causal: 1,
            ascending: 0,
            columns: 16,
            scale: core::f32::consts::LN_2,
        };
        clumsy_attention_stream_bf16(stream);
        assert_eq!(output.map(BF16::to_f32), [4., 4.5]);
        clumsy_attention_stream_training_bf16(TrainingArgs {
            stream,
            lse: Global::new_mut(lse.as_mut_ptr()),
        });
    }
    assert_eq!(output.map(BF16::to_f32), [4., 4.5]);
    for (actual, expected) in lse.into_iter().zip([3f32.ln(), 2f32.ln()]) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}
