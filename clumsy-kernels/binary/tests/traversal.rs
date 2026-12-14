#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    ops::Add,
};
use clumsy_kernels_binary::{
    Prepared,
    Traversal,
    prepare,
};

fn assert_axes(prepared: &Prepared, expected: &[[u64; 3]]) {
    let traversal: Traversal<'_> = prepared.traversal();
    assert_eq!(traversal.len(), prepared.output_layout().numel());
    assert_eq!(traversal.is_empty(), prepared.output_layout().numel() == 0);
    assert_eq!(traversal.rank(), expected.len());
    assert_eq!(traversal.axes().len(), expected.len());
    assert!(traversal.axes().eq(expected.iter().copied()));
    assert!(traversal.axes().rev().eq(expected.iter().rev().copied()));
    assert_eq!(traversal.axis(expected.len()), None);
    assert_eq!(traversal.axis(usize::MAX), None);

    let args = prepared.bind::<f32, f32, f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    assert_eq!(args.len, traversal.len() as u64);
    if args.is_contiguous() {
        assert_eq!(expected, &[[args.len, 1, 1]]);
    } else if args.is_indirect() {
        // The prepared owner keeps the bound external metadata alive. Data
        // pointers are never dereferenced by these metadata accessors.
        let [dims, lhs, rhs] = unsafe { args.axes_external() };
        assert_eq!(args.rank(), traversal.rank());
        for (index, &axis) in expected.iter().enumerate() {
            assert_eq!(traversal.axis(index), Some(axis));
            assert_eq!(axis, [dims[index], lhs[index], rhs[index]]);
        }
    } else {
        // Preparation selected the inline packet and validated its rank.
        let [(_, dims), (_, lhs), (_, rhs)] = unsafe { args.inline_axes() };
        assert_eq!(args.rank(), traversal.rank());
        for (index, &axis) in expected.iter().enumerate() {
            assert_eq!(traversal.axis(index), Some(axis));
            assert_eq!(
                axis,
                [u64::from(dims[index]), u64::from(lhs[index]), u64::from(rhs[index])]
            );
        }
    }
}

fn assert_cpu_offsets(prepared: &Prepared) {
    // These small cases stay within 1094 input elements, including the seven
    // deliberately unmergeable axes used to select external metadata.
    let lhs: Vec<f32> = (0..1094).map(|index| index as f32).collect();
    let rhs: Vec<f32> = (0..1094).map(|index| 1000. + 2. * index as f32).collect();
    let traversal = prepared.traversal();
    let mut output = vec![-1.; traversal.len() + 2];
    let args = prepared
        .bind(lhs.as_ptr(), rhs.as_ptr(), output.as_mut_ptr().wrapping_add(1))
        .with_parameter(Add);
    // Inputs cover all prepared strides and the output domain is disjoint.
    unsafe { args.kernel().dispatch(args) };
    for (index, &value) in output[1..traversal.len() + 1].iter().enumerate() {
        let mut remaining = index as u64;
        let mut offsets = [0u64; 2];
        for [dim, a, b] in traversal.axes().rev() {
            let coordinate = remaining % dim;
            remaining /= dim;
            offsets[0] += coordinate * a;
            offsets[1] += coordinate * b;
        }
        assert_eq!(value, lhs[offsets[0] as usize] + rhs[offsets[1] as usize]);
    }
    assert_eq!((output[0], output[output.len() - 1]), (-1., -1.));
}

#[test]
fn flat_domains_have_one_logical_axis_including_empty_and_scalar() {
    for dims in [&[][..], &[0_usize], &[1], &[2, 3]] {
        let layout = DynLayout::contiguous(dims).unwrap();
        let prepared = prepare(&layout, &layout).unwrap();
        assert_axes(&prepared, &[[layout.numel() as u64, 1, 1]]);
        assert_eq!(prepared.traversal().axis(0), Some([layout.numel() as u64, 1, 1]));
        assert_cpu_offsets(&prepared);
    }
}

#[test]
fn broadcast_transpose_and_high_rank_normalization_match_native_mapping() {
    let broadcast = prepare(
        &DynLayout::contiguous(&[2, 3, 4]).unwrap(),
        &DynLayout::contiguous(&[4]).unwrap(),
    )
    .unwrap();
    assert_axes(&broadcast, &[[6, 4, 0], [4, 1, 1]]);
    assert_cpu_offsets(&broadcast);

    let transposed = prepare(
        &DynLayout::strided(&[3, 2], &[1, 3]).unwrap(),
        &DynLayout::contiguous(&[3, 1]).unwrap(),
    )
    .unwrap();
    assert_axes(&transposed, &[[3, 1, 1], [2, 3, 0]]);
    assert_cpu_offsets(&transposed);

    let mut dims = vec![1; 129];
    dims[0] = 3;
    dims[128] = 17;
    let high_rank = prepare(
        &DynLayout::contiguous(&dims).unwrap(),
        &DynLayout::contiguous(&[17]).unwrap(),
    )
    .unwrap();
    assert_axes(&high_rank, &[[3, 17, 0], [17, 1, 1]]);
    assert_cpu_offsets(&high_rank);
}

#[test]
fn external_metadata_exposes_each_unmergeable_axis() {
    let strides = [1, 3, 9, 27, 81, 243, 729];
    let layout = DynLayout::strided(&[2; 7], &strides).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert!(!prepared.metadata().is_empty());
    assert_axes(&prepared, &strides.map(|stride| [2, stride as u64, stride as u64]));
    assert_cpu_offsets(&prepared);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn wide_strides_and_large_flat_domains_are_not_truncated() {
    let wide = u64::from(u32::MAX) + 1;
    let layout = DynLayout::strided(&[2, 2], &[wide as usize, 1]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert!(!prepared.metadata().is_empty());
    assert_axes(&prepared, &[[2, wide, wide], [2, 1, 1]]);

    let layout = DynLayout::contiguous(&[wide as usize]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert!(prepared.metadata().is_empty());
    assert_axes(&prepared, &[[wide, 1, 1]]);
}

#[test]
fn zero_broadcasts_and_late_mismatches_keep_shape_validation_order() {
    use clumsy_kernels_binary::PrepareError;
    let empty = DynLayout::contiguous(&[0]).unwrap();
    let one = DynLayout::contiguous(&[1]).unwrap();
    assert_axes(&prepare(&empty, &one).unwrap(), &[[0, 1, 1]]);
    assert_axes(&prepare(&one, &empty).unwrap(), &[[0, 1, 1]]);
    let two = DynLayout::contiguous(&[2]).unwrap();
    assert!(matches!(
        prepare(&empty, &two),
        Err(PrepareError::Broadcast {
            axis: 0,
            lhs: 0,
            rhs: 2
        })
    ));

    // The provisional broadcast product overflows, but the last axis is invalid.
    // Complete shape validation must still report that mismatch first.
    let lhs = DynLayout::strided(&[usize::MAX / 2, 1, 2], &[0, 0, 0]).unwrap();
    let rhs = DynLayout::strided(&[1, 3, 3], &[0, 0, 0]).unwrap();
    assert!(matches!(
        prepare(&lhs, &rhs),
        Err(PrepareError::Broadcast {
            axis: 2,
            lhs: 2,
            rhs: 3
        })
    ));
}

#[test]
fn singleton_strides_do_not_block_broadcast_collapse() {
    let layout = DynLayout::strided(&[2, 1, 3], &[0, usize::MAX, 0]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert!(prepared.metadata().is_empty());
    assert_axes(&prepared, &[[6, 0, 0]]);
    assert_cpu_offsets(&prepared);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn wide_dimensions_and_overflowing_stride_products_stay_external() {
    let wide = u32::MAX as usize + 1;
    let layout = DynLayout::strided(&[wide], &[0]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert!(!prepared.metadata().is_empty());
    assert_axes(&prepared, &[[wide as u64, 0, 0]]);

    let stride = usize::MAX / 2 + 1;
    let layout = DynLayout::strided(&[2, 2], &[0, stride]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    assert_axes(&prepared, &[[2, 0, 0], [2, stride as u64, stride as u64]]);
}
