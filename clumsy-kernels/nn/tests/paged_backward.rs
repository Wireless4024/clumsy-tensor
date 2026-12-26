use clumsy_compute::{
    BF16,
    memory::{
        Global,
        Memory,
    },
    ops::NumericalPolicy,
    subgroup::DEFAULT_LANES,
};
use clumsy_kernels_nn::paged::backward::{
    BackwardArgs,
    clumsy_masked_backward_bf16,
    clumsy_paged_backward_bf16,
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
        for entry in [
            Some(clumsy_paged_backward_bf16::TYPED),
            Some(clumsy_masked_backward_bf16::TYPED),
            None,
        ] {
            let mut dq = vec![123f32; 4 * dim + 8].into_boxed_slice();
            let mut dk = vec![0f32; 18 * dim].into_boxed_slice();
            let mut dv = vec![0f32; 18 * dim].into_boxed_slice();
            let args = BackwardArgs {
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
                tiles: Global::new(std::ptr::null()),
                tile_count: 0,
                group_count: 0,
                groups: Global::new(std::ptr::null()),
                delta: Global::new(std::ptr::null()),
                dq_accum: Global::new_mut(std::ptr::null_mut()),
                tile_rows: 64,
                requested: 7,
                schedule: 0,
            };
            // Q is zero, so P=1/8. Alternating V gives O=0 and dP=±dim.
            // dS and K have the same position sign, hence dQ=±dim/16.
            // Each query head receives two tokens' dV contributions.
            if let Some(entry) = entry {
                unsafe { prepared_dispatch(entry, args) };
            } else {
                unsafe {
                    clumsy_kernels_nn::paged::portable::clumsy_attention_stream_backward_bf16(args.stream(false))
                };
            }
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
}

#[test]
fn empty_key_range_respects_initialization_contract() {
    let dim = 2 * DEFAULT_LANES + 1;
    let input = vec![BF16::from_f32(0.0); dim].into_boxed_slice();
    let lse = [f32::INFINITY];
    let queries = [0u32, 0];
    let tiles = [0u32, 1, 0, 0, 0, 0];
    let groups = [0u32, 1];
    let empty = [];
    for entry in [clumsy_paged_backward_bf16::TYPED, clumsy_masked_backward_bf16::TYPED] {
        let initial = if matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
            0.0
        } else {
            f32::NAN
        };
        let mut dq = vec![initial; dim].into_boxed_slice();
        let mut dk = [];
        let mut dv = [];
        let args = BackwardArgs {
            query: Global::new(input.as_ptr()),
            cache: Global::new(input.as_ptr()),
            output: Global::new(input.as_ptr()),
            grad: Global::new(input.as_ptr()),
            lse: Global::new(lse.as_ptr()),
            tables: Global::new(empty.as_ptr()),
            queries: Global::new(queries.as_ptr()),
            dq: Global::new_mut(dq.as_mut_ptr()),
            dk: Global::new_mut(dk.as_mut_ptr()),
            dv: Global::new_mut(dv.as_mut_ptr()),
            query_strides: [dim as u64, dim as u64, 1],
            value_offset: 0,
            tokens: 1,
            heads: 1,
            kv_heads: 1,
            dim: dim as u32,
            block_size: 3,
            scale: 0.5,
            window: 0,
            causal: 0,
            key_length: 0,
            tiles: Global::new(tiles.as_ptr()),
            tile_count: 1,
            group_count: 1,
            groups: Global::new(groups.as_ptr()),
            delta: Global::new(std::ptr::null()),
            dq_accum: Global::new_mut(std::ptr::null_mut()),
            tile_rows: 64,
            requested: 7,
            schedule: 0,
        };
        unsafe { prepared_dispatch(entry, args) };
        assert!(dq.iter().all(|value| value.to_bits() == 0));
    }
}

#[test]
fn query_tiles_sum_shared_pages_and_preserve_padded_channels() {
    const TOKENS: usize = 67;
    const HEADS: usize = 2;
    let pages = [2u32, 0, 1];
    let tiles = [0u32, 64, 0, 0, 0, 8, 64, 3, 0, 64, 0, 8];
    let queries = (0..TOKENS)
        .flat_map(|_| [0u32, 7])
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let groups = [0u32, 2];
    for dim in [1usize, 32, 33, 64, 80, 128] {
        let rows = TOKENS * HEADS;
        let query = vec![BF16::from_f32(0.0); rows * dim * 2].into_boxed_slice();
        let output = vec![BF16::from_f32(0.0); rows * dim].into_boxed_slice();
        let grad = vec![BF16::from_f32(1.0); rows * dim].into_boxed_slice();
        let lse = vec![8f32.ln(); rows].into_boxed_slice();
        let mut cache = vec![BF16::from_f32(f32::NAN); 18 * dim].into_boxed_slice();
        for position in 0..8 {
            let slot = pages[position / 3] as usize * 3 + position % 3;
            let sign = if position % 2 == 0 { 1.0 } else { -1.0 };
            for col in 0..dim {
                cache[slot * dim + col] = BF16::from_f32(sign * if col % 2 == 0 { 0.125 } else { -0.125 });
                cache[(9 + slot) * dim + col] = BF16::from_f32(sign);
            }
        }
        for entry in [clumsy_paged_backward_bf16::TYPED, clumsy_masked_backward_bf16::TYPED] {
            for prepare in [true, false] {
                let mut dq = vec![123f32; rows * dim + 8].into_boxed_slice();
                if matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
                    dq[4..4 + rows * dim].fill(0.0);
                }
                let mut dk = vec![0f32; 9 * HEADS * dim + 8].into_boxed_slice();
                let mut dv = vec![0f32; 9 * HEADS * dim + 8].into_boxed_slice();
                dk[..4].fill(123.0);
                dk[4 + 9 * HEADS * dim..].fill(123.0);
                dv[..4].fill(123.0);
                dv[4 + 9 * HEADS * dim..].fill(123.0);
                let args = BackwardArgs {
                    query: Global::new(query.as_ptr()),
                    cache: Global::new(cache.as_ptr()),
                    output: Global::new(output.as_ptr()),
                    grad: Global::new(grad.as_ptr()),
                    lse: Global::new(lse.as_ptr()),
                    tables: Global::new(pages.as_ptr()),
                    queries: Global::new(queries.as_ptr()),
                    dq: Global::new_mut(dq.as_mut_ptr().wrapping_add(4)),
                    dk: Global::new_mut(dk.as_mut_ptr().wrapping_add(4)),
                    dv: Global::new_mut(dv.as_mut_ptr().wrapping_add(4)),
                    query_strides: [(HEADS * dim * 2) as u64, (dim * 2) as u64, 2],
                    value_offset: (9 * dim) as u64,
                    tokens: TOKENS as u32,
                    heads: HEADS as u32,
                    kv_heads: 1,
                    dim: dim as u32,
                    block_size: 3,
                    scale: 0.5,
                    window: 0,
                    causal: 0,
                    key_length: 8,
                    tiles: Global::new(tiles.as_ptr()),
                    tile_count: 2,
                    group_count: 1,
                    groups: Global::new(groups.as_ptr()),
                    delta: Global::new(std::ptr::null()),
                    dq_accum: Global::new_mut(std::ptr::null_mut()),
                    tile_rows: 64,
                    requested: 7,
                    schedule: 0,
                };
                // A caller that prepared nothing still passes its saved tiles, as a host
                // built with another numerical policy does. The entry then takes the
                // scalar path whichever policy built it.
                if prepare {
                    unsafe { prepared_dispatch(entry, args) };
                } else {
                    unsafe { entry.dispatch(args) };
                }
                for buffer in [&dq, &dk, &dv] {
                    assert_eq!(&buffer[..4], &[123.0; 4]);
                    assert_eq!(&buffer[buffer.len() - 4..], &[123.0; 4]);
                }
                for (index, actual) in dq[4..4 + rows * dim].iter().enumerate() {
                    let expected = dim as f32 / 16.0 * if index % dim % 2 == 0 { 1.0 } else { -1.0 };
                    assert_eq!(*actual, expected, "dim={dim}, element={index}");
                }
                assert!(dk[4..4 + 9 * HEADS * dim].iter().all(|value| *value == 0.0));
                for slot in 0..9 {
                    let expected = if slot == 5 { 0.0 } else { TOKENS as f32 / 8.0 };
                    for value in &dv[4 + slot * HEADS * dim..4 + (slot + 1) * HEADS * dim] {
                        assert_eq!(*value, expected, "dim={dim}, slot={slot}");
                    }
                }
            }
        }
    }
}

#[test]
fn key_groups_preserve_window_gaps_and_shared_physical_pages() {
    const TOKENS: usize = 6;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const SLOTS: usize = 15;
    // Group order is independent of table order. Group A revisits its first
    // panel after a large unmapped gap; group B crosses the 64-key boundary.
    let tiles = [0u32, 2, 32, 8, 0, 50, 2, 1, 32, 49, 0, 50, 3, 3, 0, 64, 0, 67];
    let groups = [2u32, 3, 0, 2];
    let queries = [32u32, 8, 32, 9, 32, 49, 0, 64, 0, 65, 0, 66];
    let mut tables = [u32::MAX; 49];
    for (table, page, physical) in [
        (32, 1, 2),
        (32, 2, 0),
        (32, 3, 1),
        (32, 15, 3),
        (32, 16, 4),
        (0, 20, 2),
        (0, 21, 0),
        (0, 22, 1),
    ] {
        tables[table + page] = physical;
    }
    let slot = |table: u32, position: u32| (tables[table as usize + position as usize / 3] * 3 + position % 3) as usize;
    for dim in [4usize, 80] {
        let rows = TOKENS * HEADS;
        let width = KV_HEADS * dim;
        let mut query = vec![BF16::from_f32(f32::NAN); rows * dim * 2];
        for value in query.iter_mut().step_by(2) {
            *value = BF16::from_f32(0.25);
        }
        let mut output = vec![BF16::from_f32(0.0); rows * dim];
        let grad = vec![BF16::from_f32(1.0); rows * dim];
        let lse = vec![4f32.ln(); rows];
        let mut cache = vec![BF16::from_f32(f32::NAN); 2 * SLOTS * width];
        for token in 0..TOKENS {
            let table = queries[token * 2];
            let position = queries[token * 2 + 1];
            for key in position - 3..=position {
                let physical = slot(table, key);
                for head in 0..KV_HEADS {
                    let value = (physical % 4) as f32 * 0.25 - 0.375;
                    for col in 0..dim {
                        let index = (physical * KV_HEADS + head) * dim + col;
                        let sign = if col % 2 == 0 { 1.0 } else { -1.0 };
                        cache[index] = BF16::from_f32((physical + 1) as f32 * 0.0625 * sign);
                        cache[SLOTS * width + index] = BF16::from_f32(value * (head + 1) as f32);
                    }
                }
            }
            for head in 0..HEADS {
                let kv_head = head / (HEADS / KV_HEADS);
                let mean = (position - 3..=position)
                    .map(|key| cache[SLOTS * width + (slot(table, key) * KV_HEADS + kv_head) * dim].to_f32())
                    .sum::<f32>()
                    * 0.25;
                output[(token * HEADS + head) * dim..(token * HEADS + head + 1) * dim].fill(BF16::from_f32(mean));
            }
        }
        // Paired key channels make QK exactly zero. All probabilities, dS and
        // products are dyadic, so the scalar control needs no error tolerance.
        for entry in [clumsy_paged_backward_bf16::TYPED, clumsy_masked_backward_bf16::TYPED] {
            let mut expected = None;
            for (tiled, requested) in [(false, 7), (true, 7)]
                .into_iter()
                .chain((0..7).map(|requested| (true, requested)))
                .chain([(false, 4)])
            {
                let mut dq = vec![123.0f32; rows * dim + 8];
                let mut dk = vec![123.0f32; SLOTS * HEADS * dim + 8];
                let mut dv = dk.clone();
                dq[4..4 + rows * dim].fill(if tiled { 0.0 } else { f32::NAN });
                dk[4..4 + SLOTS * HEADS * dim].fill(0.0);
                dv[4..4 + SLOTS * HEADS * dim].fill(0.0);
                let args = BackwardArgs {
                    query: Global::new(query.as_ptr()),
                    cache: Global::new(cache.as_ptr()),
                    output: Global::new(output.as_ptr()),
                    grad: Global::new(grad.as_ptr()),
                    lse: Global::new(lse.as_ptr()),
                    tables: Global::new(tables.as_ptr()),
                    queries: Global::new(queries.as_ptr()),
                    dq: Global::new_mut(dq.as_mut_ptr().wrapping_add(4)),
                    dk: Global::new_mut(dk.as_mut_ptr().wrapping_add(4)),
                    dv: Global::new_mut(dv.as_mut_ptr().wrapping_add(4)),
                    query_strides: [(HEADS * dim * 2) as u64, (dim * 2) as u64, 2],
                    value_offset: (SLOTS * width) as u64,
                    tokens: TOKENS as u32,
                    heads: HEADS as u32,
                    kv_heads: KV_HEADS as u32,
                    dim: dim as u32,
                    block_size: 3,
                    scale: 0.5,
                    window: 4,
                    causal: 1,
                    key_length: 130,
                    tiles: Global::new(tiles.as_ptr()),
                    tile_count: 3,
                    group_count: if tiled { 2 } else { 0 },
                    groups: Global::new(groups.as_ptr()),
                    delta: Global::new(std::ptr::null()),
                    dq_accum: Global::new_mut(std::ptr::null_mut()),
                    tile_rows: 64,
                    requested,
                    schedule: 0,
                };
                if tiled && requested == 7 && dim == 80 && matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
                    check_key_group_launches(&args);
                }
                unsafe { prepared_dispatch(entry, args) };
                let active = if tiled && matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
                    requested
                } else {
                    7
                };
                for (side, buffer) in [&dq, &dk, &dv].into_iter().enumerate() {
                    assert_eq!(&buffer[..4], &[123.0; 4]);
                    assert_eq!(&buffer[buffer.len() - 4..], &[123.0; 4]);
                    assert!(buffer.iter().all(|value| value.is_finite()));
                    if active & (1 << side) != 0 {
                        assert!(buffer[4..buffer.len() - 4].iter().any(|value| *value != 0.0));
                        if let Some(reference) = &expected {
                            let reference: &[Vec<f32>; 3] = reference;
                            assert_eq!(
                                buffer, &reference[side],
                                "dim={dim}, requested={requested}, side={side}"
                            );
                        }
                    } else {
                        assert!(buffer[4..buffer.len() - 4].iter().all(|value| value.to_bits() == 0));
                    }
                }
                if expected.is_none() {
                    expected = Some([dq, dk, dv]);
                }
            }
        }
    }
}

#[test]
fn saved_128_row_tiles_match_split_tiles_in_both_schedules() {
    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        return;
    }
    let (tokens, heads, dim) = (97usize, 2usize, 33usize);
    let count = tokens * heads * dim;
    // Alternating key channels make Q*K exactly zero. Alternating values
    // make O zero, while nonzero Q keeps dK observable as well as dQ/dV.
    let query = (0..count)
        .map(|i| BF16::from_f32(if i % dim == 32 { 0.0 } else { 0.125 }))
        .collect::<Vec<_>>();
    let output = vec![BF16::from_f32(0.0); count];
    let grad = vec![BF16::from_f32(1.0); count];
    let queries = (0..tokens).flat_map(|token| [0, token as u32]).collect::<Vec<_>>();
    // K128 admits a full 64x128 rectangle; K8 and the final 33 rows use the
    // masked path. Reordered three-row pages exercise both with identical math.
    for keys in [8usize, 128] {
        let lse = vec![(keys as f32).ln(); tokens * heads];
        let mut pages = (0..keys.div_ceil(3) as u32).collect::<Vec<_>>();
        pages.swap(0, 1);
        let slots = pages.len() * 3;
        let mut cache = vec![BF16::from_f32(f32::NAN); 2 * slots * dim];
        let mut positions = vec![None; slots];
        for position in 0..keys {
            let slot = pages[position / 3] as usize * 3 + position % 3;
            positions[slot] = Some(position);
            let sign = if position % 2 == 0 { 1.0 } else { -1.0 };
            for col in 0..dim {
                cache[slot * dim + col] = BF16::from_f32(sign * if col % 2 == 0 { 0.125 } else { -0.125 });
                cache[(slots + slot) * dim + col] = BF16::from_f32(sign);
            }
        }
        let wide = [0u32, 97, 0, 0, 0, keys as u32];
        let split = [0u32, 64, 0, 0, 0, keys as u32, 64, 33, 0, 64, 0, keys as u32];
        let mut reference = None;
        for entry in [clumsy_paged_backward_bf16::TYPED, clumsy_masked_backward_bf16::TYPED] {
            for schedule in [0, 1] {
                for (tile_rows, tiles) in [(128, wide.as_slice()), (64, split.as_slice())] {
                    let groups = [0u32, (tiles.len() / 6) as u32];
                    let mut dq = vec![123.0f32; count + 8];
                    let mut dk = vec![0.0f32; slots * heads * dim];
                    let mut dv = dk.clone();
                    unsafe {
                        prepared_dispatch(
                            entry,
                            BackwardArgs {
                                query: Global::new(query.as_ptr()),
                                cache: Global::new(cache.as_ptr()),
                                output: Global::new(output.as_ptr()),
                                grad: Global::new(grad.as_ptr()),
                                lse: Global::new(lse.as_ptr()),
                                tables: Global::new(pages.as_ptr()),
                                queries: Global::new(queries.as_ptr()),
                                dq: Global::new_mut(dq.as_mut_ptr().add(4)),
                                dk: Global::new_mut(dk.as_mut_ptr()),
                                dv: Global::new_mut(dv.as_mut_ptr()),
                                query_strides: [(heads * dim) as u64, dim as u64, 1],
                                value_offset: (slots * dim) as u64,
                                tokens: tokens as u32,
                                heads: heads as u32,
                                kv_heads: 1,
                                dim: dim as u32,
                                block_size: 3,
                                scale: 0.5,
                                window: 0,
                                causal: 0,
                                key_length: keys as u32,
                                schedule,
                                tiles: Global::new(tiles.as_ptr()),
                                tile_count: groups[1],
                                group_count: 1,
                                groups: Global::new(groups.as_ptr()),
                                delta: Global::new(std::ptr::null()),
                                dq_accum: Global::new_mut(std::ptr::null_mut()),
                                tile_rows,
                                requested: 7,
                            },
                        );
                    }
                    assert_eq!(&dq[..4], &[123.0; 4]);
                    assert_eq!(&dq[count + 4..], &[123.0; 4]);
                    for (i, &value) in dq[4..count + 4].iter().enumerate() {
                        assert_eq!(value, dim as f32 / 16.0 * if i % dim % 2 == 0 { 1.0 } else { -1.0 });
                    }
                    for (slot, position) in positions.iter().enumerate() {
                        for head in 0..heads {
                            for col in 0..dim {
                                let i = (slot * heads + head) * dim + col;
                                let sign = position.map_or(0.0, |p| if p % 2 == 0 { 1.0 } else { -1.0 });
                                assert_eq!(
                                    dk[i],
                                    if col == 32 {
                                        0.0
                                    } else {
                                        sign * tokens as f32 * dim as f32 / (8 * keys) as f32
                                    }
                                );
                                assert_eq!(
                                    dv[i],
                                    if position.is_some() {
                                        tokens as f32 / keys as f32
                                    } else {
                                        0.0
                                    }
                                );
                            }
                        }
                    }
                    let result = (dq, dk, dv);
                    if let Some(reference) = &reference {
                        assert_eq!(&result, reference, "rows={tile_rows} schedule={schedule}");
                    } else {
                        reference = Some(result);
                    }
                }
            }
        }
    }
}

fn check_key_group_launches(args: &BackwardArgs) {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    };
    // The host plans from prepared arguments. Planning reads neither buffer.
    let args = &BackwardArgs {
        delta: Global::new(core::ptr::NonNull::dangling().as_ptr()),
        dq_accum: Global::new_mut(core::ptr::NonNull::dangling().as_ptr()),
        ..*args
    };
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let mut gpu = Gpu {
            backend,
            compute_capability: (8, 9),
            compute_unit_count: 76,
            multiprocessor_count: 76,
            subgroup_size,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [2147483647, 65535, 65535],
            max_work_items_per_multiprocessor: 1536,
            max_workgroups_per_multiprocessor: 24,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 102400,
            shared_bytes_per_workgroup: 49152,
            shared_bytes_per_workgroup_optin: 65536,
            l2_bytes: 0,
        };
        let mut function = KernelResources {
            max_work_items_per_workgroup: 256,
            registers_per_work_item: 0,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 49152,
        };
        for entry in [clumsy_paged_backward_bf16::TYPED, clumsy_masked_backward_bf16::TYPED] {
            let plan = |gpu: &Gpu, function: &KernelResources| entry.plan(args, &(), &LaunchContext { gpu, function });
            assert!(matches!(plan(&gpu, &function), Err(LaunchError::InvalidGeometry(_))));
            function.max_dynamic_shared_bytes = 65536;
            let LaunchDecision::Run(full) = plan(&gpu, &function).unwrap() else {
                panic!("nonempty key groups skipped");
            };
            assert_eq!(full.config.workgroup_size, [256, 1, 1]);
            assert_eq!(full.config.workgroup_count, [24, 1, 1]);
            assert_eq!(full.work_items, 24); // Two groups, three key panels, four query heads.
            assert_eq!(full.config.dynamic_shared_bytes, 65536);
            gpu.max_grid_dim[0] = 5;
            let LaunchDecision::Run(limited) = plan(&gpu, &function).unwrap() else {
                panic!("nonempty limited grid skipped");
            };
            assert_eq!(limited.config.workgroup_count, [5, 1, 1]);
            assert_eq!(limited.work_items, 24);
            gpu.max_grid_dim[0] = 2147483647;
            function.max_dynamic_shared_bytes = 49152;
        }
    }
}

// Exercise the same prepare/main dependency as the Fast caller. Scalar cases
// keep their original output initialization and reduction behavior.
unsafe fn prepared_dispatch(entry: clumsy_compute::TypedKernel<BackwardArgs>, mut args: BackwardArgs) {
    use clumsy_kernels_nn::paged::backward::{
        ConvertArgs,
        accumulator_elements,
        clumsy_attention_backward_convert,
    };
    let prepared = clumsy_kernels_nn::paged::backward::shared_bytes(args.dim, args.schedule) != 0
        && args.tokens != 0
        && args.tile_count != 0
        && args.group_count != 0;
    let mut delta = vec![f32::NAN; args.tokens as usize * args.heads as usize];
    let count = if prepared {
        accumulator_elements(args.tile_count, args.heads, args.dim, args.tile_rows).unwrap() as usize
    } else {
        0
    };
    let mut scratch = vec![123f32; count + 8];
    if prepared {
        unsafe {
            clumsy_kernels_nn::paged::flash::prepare::clumsy_attention_backward_prepare::TYPED.dispatch(
                clumsy_kernels_nn::paged::flash::prepare::PrepareArgs {
                    output: args.output,
                    grad: Global::new(args.grad.as_ptr().cast::<u8>()),
                    delta: Global::new_mut(delta.as_mut_ptr()),
                    dq: Global::new_mut(scratch.as_mut_ptr().add(4)),
                    rows: u64::from(args.tokens) * u64::from(args.heads),
                    dim: args.dim,
                    grad_is_f32: 0,
                    dq_elements: count as u64,
                },
            );
        }
        args.delta = Global::new(delta.as_ptr());
        args.dq_accum = Global::new_mut(scratch.as_mut_ptr().wrapping_add(4));
    }
    unsafe { entry.dispatch(args) };
    if prepared {
        if args.requested & 1 != 0 {
            unsafe {
                clumsy_attention_backward_convert::TYPED.dispatch(ConvertArgs {
                    accumulator: Global::new(scratch.as_ptr().add(4)),
                    tiles: args.tiles,
                    dq: args.dq,
                    tile_count: args.tile_count,
                    heads: args.heads,
                    dim: args.dim,
                    tile_rows: args.tile_rows,
                    scale: args.scale,
                });
            }
        } else {
            assert!(scratch[4..count + 4].iter().all(|value| value.to_bits() == 0));
        }
        assert_eq!(&scratch[..4], &[123.0; 4]);
        assert_eq!(&scratch[count + 4..], &[123.0; 4]);
    }
}
