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
