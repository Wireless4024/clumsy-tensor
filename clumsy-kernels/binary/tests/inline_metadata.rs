#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    ops::Add,
};
use clumsy_kernels_binary::{
    arguments::BinaryArgs,
    prepare,
};

#[test]
fn pitched_and_non_last_axes_are_inline_not_flattened() {
    for (dims, sa, sb) in [([3, 17], [24, 1], [0, 1]), ([17, 3], [1, 24], [1, 0])] {
        let plan = prepare(
            &DynLayout::strided(&dims, &sa).unwrap(),
            &DynLayout::strided(&dims, &sb).unwrap(),
        )
        .unwrap();
        assert!(plan.metadata().is_empty());
        let a: Vec<f32> = (0..100).map(|v| v as f32).collect();
        let b: Vec<f32> = (0..100).map(|v| v as f32 * 2.0).collect();
        let mut out = vec![0.0; dims.iter().product()];
        let args = plan.bind(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        assert_eq!(args.rank(), 2);
        assert!(!args.is_indirect());
        assert_eq!(args.with_parameter(Add).kernel().parameter_size(), 160);
        // Inline metadata has value ownership; the planning object can be dropped.
        drop(plan);
        unsafe {
            args.with_parameter(Add).kernel().dispatch(args.with_parameter(Add));
        }
        for r in 0..dims[0] {
            for c in 0..dims[1] {
                assert_eq!(
                    out[r * dims[1] + c],
                    a[r * sa[0] + c * sa[1]] + b[r * sb[0] + c * sb[1]]
                );
            }
        }
    }
}
#[test]
fn normalization_precedes_capacity_and_large_flat_counts_need_no_axes() {
    let mut dims = vec![1; 129];
    dims[0] = 3;
    dims[128] = 17;
    let a = DynLayout::contiguous(&dims).unwrap();
    let b = DynLayout::contiguous(&[17]).unwrap();
    let plan = prepare(&a, &b).unwrap();
    assert!(plan.metadata().is_empty());
    let args = plan.bind(
        core::ptr::null::<f32>(),
        core::ptr::null::<f32>(),
        core::ptr::null_mut::<f32>(),
    );
    assert!(!args.is_contiguous());
    assert!(!args.is_indirect());
    if usize::BITS > 32 {
        let a = DynLayout::contiguous(&[(u32::MAX as usize) + 1]).unwrap();
        let plan = prepare(&a, &a).unwrap();
        let args = plan.bind(
            core::ptr::null::<f32>(),
            core::ptr::null::<f32>(),
            core::ptr::null_mut::<f32>(),
        );
        assert!(plan.metadata().is_empty());
        assert!(args.is_contiguous());
        assert_eq!(args.with_parameter(Add).kernel().parameter_size(), 160);
    }
    let a = DynLayout::strided(&[2; 5], &[1, 3, 7, 17, 41]).unwrap();
    let plan = prepare(&a, &a).unwrap();
    assert!(plan.metadata().is_empty());
    let args: BinaryArgs<f32> = plan.bind(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    assert_eq!(args.rank(), 5);
    assert!(!args.is_indirect());
}
