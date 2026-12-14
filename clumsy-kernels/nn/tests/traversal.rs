#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    memory::Memory,
};
use clumsy_kernels_nn::{
    MatmulTraversal,
    PreparedMatmul,
    arguments::MatrixStrides,
};

fn assert_bound(prepared: &PreparedMatmul, expected: MatmulTraversal<'_>) {
    let traversal = prepared.traversal();
    assert_eq!(traversal, expected);
    let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let rank = args.batch_rank as usize;
    assert_eq!(prepared.metadata().len(), 3 * rank);
    // The prepared owner keeps this native metadata alive. No data pointers are
    // dereferenced, including for the wide-stride and empty-domain cases.
    let words = unsafe { core::slice::from_raw_parts(args.axes.as_ptr(), 3 * rank) };
    let (batch_dims, strides) = words.split_at(rank);
    let (lhs_batch_strides, rhs_batch_strides) = strides.split_at(rank);
    assert_eq!(
        traversal,
        MatmulTraversal {
            len: args.len,
            m: args.m,
            n: args.n,
            k: args.k,
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            batch_dims,
            lhs_batch_strides,
            rhs_batch_strides,
        }
    );
    assert_eq!(traversal.len, prepared.output_layout().numel() as u64);
    assert_eq!(traversal.batch_dims.as_ptr(), prepared.metadata().as_ptr());
}

#[test]
fn singleton_batches_preserve_logical_shape_and_matrix_strides() {
    for (left_rank, right_rank) in [(1, 0), (0, 2), (2, 1), (1, 3)] {
        let mut left_dims = vec![1; left_rank];
        left_dims.extend_from_slice(&[2, 3]);
        let mut right_dims = vec![1; right_rank];
        right_dims.extend_from_slice(&[3, 4]);
        let mut left_strides = vec![usize::MAX; left_rank];
        left_strides.extend_from_slice(&[7, 1]);
        let mut right_strides = vec![usize::MAX; right_rank];
        right_strides.extend_from_slice(&[1, 5]);
        let prepared = PreparedMatmul::new(
            &DynLayout::strided(&left_dims, &left_strides).unwrap(),
            &DynLayout::strided(&right_dims, &right_strides).unwrap(),
        )
        .unwrap();
        assert_bound(
            &prepared,
            MatmulTraversal {
                len: 8,
                m: 2,
                n: 4,
                k: 3,
                lhs_strides: [7, 1],
                rhs_strides: [1, 5],
                batch_dims: &[],
                lhs_batch_strides: &[],
                rhs_batch_strides: &[],
            },
        );
        let inline = prepared
            .bind_inline::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
            .unwrap();
        assert_eq!((inline.m, inline.n, inline.k, inline.batches), (2, 4, 3, 1));
        assert_eq!(inline.batch_axes.rank(), 0);
        assert_eq!(inline.lhs_strides, MatrixStrides { row: 7, column: 1 });
        assert_eq!(inline.rhs_strides, MatrixStrides { row: 1, column: 5 });
        assert!(!inline.tiled());
        let mut expected = vec![1; left_rank.max(right_rank)];
        expected.extend_from_slice(&[2, 4]);
        assert!(prepared.output_layout().dims().eq(expected.iter().copied()));
        assert!(prepared.into_output_layout().dims().eq(expected));
    }
}

#[test]
fn batch_domains_stay_distinct_when_matrix_dimensions_are_empty() {
    for batch in [0, 1, 2] {
        for (m, n) in [(3, 4), (0, 4), (3, 0), (0, 0)] {
            let left = DynLayout::contiguous(&[1, batch, 1, m, 5]).unwrap();
            let right = DynLayout::contiguous(&[1, 5, n]).unwrap();
            let prepared = PreparedMatmul::new(&left, &right).unwrap();
            let batch_dims = [1, batch as u64, 1];
            let left_strides = [0, left.stride(1) as u64, 0];
            let expected_rank = if batch == 1 { 0 } else { 3 };
            assert_bound(
                &prepared,
                MatmulTraversal {
                    len: (batch * m * n) as u64,
                    m: m as u64,
                    n: n as u64,
                    k: 5,
                    lhs_strides: [left.stride(3) as u64, left.stride(4) as u64],
                    rhs_strides: [right.stride(1) as u64, right.stride(2) as u64],
                    batch_dims: &batch_dims[..expected_rank],
                    lhs_batch_strides: &left_strides[..expected_rank],
                    rhs_batch_strides: &[0; 3][..expected_rank],
                },
            );
            assert!(prepared.output_layout().dims().eq([1, batch, 1, m, n]));
        }
    }
}

#[test]
fn contiguous_and_broadcast_transposed_matrices_match_bound_arguments() {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[2, 3]).unwrap(),
        &DynLayout::contiguous(&[3, 4]).unwrap(),
    )
    .unwrap();
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 8,
            m: 2,
            n: 4,
            k: 3,
            lhs_strides: [3, 1],
            rhs_strides: [4, 1],
            batch_dims: &[],
            lhs_batch_strides: &[],
            rhs_batch_strides: &[],
        },
    );

    let prepared = PreparedMatmul::new(
        &DynLayout::strided(&[2, 1, 2, 3], &[12, 0, 1, 2]).unwrap(),
        &DynLayout::strided(&[1, 3, 3, 4], &[0, 24, 8, 1]).unwrap(),
    )
    .unwrap();
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 48,
            m: 2,
            n: 4,
            k: 3,
            lhs_strides: [1, 2],
            rhs_strides: [8, 1],
            batch_dims: &[2, 3],
            lhs_batch_strides: &[12, 0],
            rhs_batch_strides: &[0, 24],
        },
    );

    let lhs: Vec<f32> = (0..18).map(|value| value as f32).collect();
    let rhs: Vec<f32> = (0..68).map(|value| value as f32).collect();
    let mut output = [f32::NAN; 48];
    // The two input spans cover all pitched/transposed reads and output is fresh.
    unsafe {
        prepared
            .bind(lhs.as_ptr(), rhs.as_ptr(), output.as_mut_ptr())
            .dispatch()
    };
    let traversal = prepared.traversal();
    for batch in 0..6 {
        let a = batch / 3 * traversal.lhs_batch_strides[0] as usize;
        let b = batch % 3 * traversal.rhs_batch_strides[1] as usize;
        for row in 0..traversal.m as usize {
            for column in 0..traversal.n as usize {
                let expected: f32 = (0..traversal.k as usize)
                    .map(|inner| {
                        lhs[a + row * traversal.lhs_strides[0] as usize + inner * traversal.lhs_strides[1] as usize]
                            * rhs[b
                                + inner * traversal.rhs_strides[0] as usize
                                + column * traversal.rhs_strides[1] as usize]
                    })
                    .sum();
                assert_eq!(output[batch * 8 + row * 4 + column], expected);
            }
        }
    }
}

#[test]
fn high_rank_batches_borrow_the_existing_metadata_without_flattening() {
    let mut dims = vec![1; 131];
    dims[0] = 2;
    dims[129] = 2;
    dims[130] = 3;
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&dims).unwrap(),
        &DynLayout::contiguous(&[3, 4]).unwrap(),
    )
    .unwrap();
    let mut batch_dims = vec![1; 129];
    batch_dims[0] = 2;
    let mut lhs_strides = vec![0; 129];
    lhs_strides[0] = 6;
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 16,
            m: 2,
            n: 4,
            k: 3,
            lhs_strides: [3, 1],
            rhs_strides: [4, 1],
            batch_dims: &batch_dims,
            lhs_batch_strides: &lhs_strides,
            rhs_batch_strides: &[0; 129],
        },
    );
}

#[test]
fn empty_outputs_and_contractions_preserve_the_validated_domain() {
    let prepared = PreparedMatmul::new(
        &DynLayout::strided(&[2, 0], &[usize::MAX, usize::MAX]).unwrap(),
        &DynLayout::strided(&[0, 3], &[usize::MAX, usize::MAX]).unwrap(),
    )
    .unwrap();
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 6,
            m: 2,
            n: 3,
            k: 0,
            lhs_strides: [usize::MAX as u64; 2],
            rhs_strides: [usize::MAX as u64; 2],
            batch_dims: &[],
            lhs_batch_strides: &[],
            rhs_batch_strides: &[],
        },
    );
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[0, 3]).unwrap(),
        &DynLayout::contiguous(&[3, 2]).unwrap(),
    )
    .unwrap();
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 0,
            m: 0,
            n: 2,
            k: 3,
            // Contiguous empty layouts canonicalize every stride to zero.
            lhs_strides: [0, 0],
            rhs_strides: [2, 1],
            batch_dims: &[],
            lhs_batch_strides: &[],
            rhs_batch_strides: &[],
        },
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn wide_batch_strides_are_not_truncated() {
    let wide = u64::from(u32::MAX) + 1;
    let prepared = PreparedMatmul::new(
        &DynLayout::strided(&[2, 2, 3], &[wide as usize, 3, 1]).unwrap(),
        &DynLayout::contiguous(&[1, 3, 4]).unwrap(),
    )
    .unwrap();
    assert_bound(
        &prepared,
        MatmulTraversal {
            len: 16,
            m: 2,
            n: 4,
            k: 3,
            lhs_strides: [3, 1],
            rhs_strides: [4, 1],
            batch_dims: &[2],
            lhs_batch_strides: &[wide],
            rhs_batch_strides: &[0],
        },
    );
}

#[test]
fn inline_packet_exists_for_a_single_product_that_fits_32_bits() {
    let bind = |lhs: &DynLayout, rhs: &DynLayout| {
        PreparedMatmul::new(lhs, rhs).unwrap().bind_inline::<f32>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        )
    };
    // A pitched left operand against a transposed right one.
    let packet = bind(
        &DynLayout::strided(&[2, 3], &[5, 1]).unwrap(),
        &DynLayout::strided(&[3, 4], &[1, 3]).unwrap(),
    )
    .unwrap();
    assert_eq!((packet.m, packet.n, packet.k), (2, 4, 3));
    assert_eq!(packet.lhs_strides, MatrixStrides { row: 5, column: 1 });
    assert_eq!(packet.rhs_strides, MatrixStrides { row: 1, column: 3 });
    assert_eq!((packet.batches, packet.batch_axes.rank()), (1, 0));
    assert!(!packet.tiled());
    let dense = bind(
        &DynLayout::contiguous(&[2, 3]).unwrap(),
        &DynLayout::contiguous(&[3, 4]).unwrap(),
    )
    .unwrap();
    assert!(dense.tiled());
    let wide = u32::MAX as usize + 1;
    assert!(
        bind(
            &DynLayout::strided(&[2, 3], &[wide, 1]).unwrap(),
            &DynLayout::contiguous(&[3, 4]).unwrap(),
        )
        .is_none()
    );
    assert!(
        bind(
            &DynLayout::contiguous(&[2, 3]).unwrap(),
            &DynLayout::strided(&[3, 4], &[4, wide]).unwrap(),
        )
        .is_none()
    );
}

#[test]
fn inline_packet_keeps_a_batch_in_its_simplest_form() {
    let bind = |lhs: &DynLayout, rhs: &DynLayout| {
        PreparedMatmul::new(lhs, rhs).unwrap().bind_inline::<f32>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        )
    };
    // The packet's dimensions, batch count and inline batch planes.
    let shape = |lhs: &DynLayout, rhs: &DynLayout| {
        let packet = bind(lhs, rhs).unwrap();
        let rank = packet.batch_axes.rank();
        // SAFETY: a bound packet's axes are flat or inline.
        let planes = unsafe { packet.batch_axes.inline_planes() };
        (
            [packet.m, packet.n, packet.k, packet.batches],
            planes.map(|plane| plane[..rank].to_vec()),
            packet.tiled(),
        )
    };
    let dense = |dims: &[usize]| DynLayout::contiguous(dims).unwrap();
    // A stack of row vectors against one matrix is one product with more rows.
    assert_eq!(
        shape(&dense(&[2, 3, 4, 5]), &dense(&[5, 6])),
        ([24, 6, 5, 1], [vec![], vec![], vec![]], true)
    );
    // A weight stored [out, in] is read transposed and the rows still become
    // one product, which the tile takes as it lies under an output of at
    // least one tile and leaves to the reference worker under a smaller one.
    let weight = DynLayout::strided(&[5, 130], &[1, 5]).unwrap();
    let packet = bind(&dense(&[2, 40, 5]), &weight).unwrap();
    assert_eq!([packet.m, packet.n, packet.k, packet.batches], [80, 130, 5, 1]);
    assert!(packet.tiled() && packet.transposed());
    let packet = bind(&dense(&[2, 20, 5]), &weight).unwrap();
    assert_eq!([packet.m, packet.n, packet.k, packet.batches], [40, 130, 5, 1]);
    assert!(!packet.tiled() && !packet.transposed());
    // An axis of one matrix names nothing.
    assert_eq!(
        shape(&dense(&[1, 4, 5]), &dense(&[1, 1, 5, 6])),
        ([4, 6, 5, 1], [vec![], vec![], vec![]], true)
    );
    // Axes that are contiguous in both operands are one axis.
    assert_eq!(
        shape(&dense(&[2, 3, 4, 5]), &dense(&[2, 3, 5, 6])),
        ([4, 6, 5, 6], [vec![6], vec![20], vec![30]], false)
    );
    // The right operand follows the inner axis only, so the outer one stays;
    // nothing becomes rows past an axis that is kept.
    assert_eq!(
        shape(&dense(&[2, 3, 4, 5]), &dense(&[3, 5, 6])),
        ([4, 6, 5, 6], [vec![2, 3], vec![60, 20], vec![0, 30]], false)
    );
    // Matrices that share the left operand cannot be its rows.
    assert_eq!(
        shape(&dense(&[4, 5]), &dense(&[3, 5, 6])),
        ([4, 6, 5, 3], [vec![3], vec![0], vec![30]], false)
    );
    // Rows that do not continue into the next matrix stay a batch.
    assert_eq!(
        shape(&DynLayout::strided(&[2, 4, 5], &[40, 5, 1]).unwrap(), &dense(&[5, 6])),
        ([4, 6, 5, 2], [vec![2], vec![40], vec![0]], false)
    );
    // Four axes fit the packet and a fifth does not.
    let stepped = |rank: usize| {
        let dims: Vec<usize> = std::iter::repeat_n(2, rank).chain([4, 5]).collect();
        let strides: Vec<usize> = (0..rank).map(|axis| 100 << (2 * (rank - axis))).chain([5, 1]).collect();
        DynLayout::strided(&dims, &strides).unwrap()
    };
    assert_eq!(bind(&stepped(4), &dense(&[5, 6])).unwrap().batches, 16);
    assert!(bind(&stepped(5), &dense(&[5, 6])).is_none());
}
