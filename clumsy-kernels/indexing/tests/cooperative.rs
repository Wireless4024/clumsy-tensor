use clumsy_compute::memory::Global;
use clumsy_kernels_indexing::{
    IndexOp,
    arguments::{
        IndexArgs,
        IndexKernel,
    },
};

// This raw-entry test also runs without the indexing crate's alloc feature.
#[test]
fn shared_updates_preserve_masks_and_guards_without_alloc() {
    let source = [1e20f32, 3., -1e20, 7., 11., 13., 17., 19.];
    let indices = [1i64, 1, 1, 0, i64::MAX, -1, 99, 2];
    let base = [2f32, 5., 23.];
    let axes = [1u64, 3, 8, 1, 8, 1, 3, 1];
    for (operation, expected) in [
        (IndexOp::Scatter, [7., -1e20, 19.]),
        (IndexOp::ScatterAdd, [9., 14., 42.]),
        (IndexOp::IndexAdd, [9., 0., 42.]),
    ] {
        let source = if operation == IndexOp::ScatterAdd {
            [1., 3., 5., 7., 11., 13., 17., 19.]
        } else {
            source
        };
        let axes = if operation == IndexOp::ScatterAdd {
            [3, 1, 1, 1, 1, 1, 1, 1]
        } else {
            axes
        };
        let mut output = [37f32; 5];
        let mut args = IndexArgs {
            source: Global::new(source.as_ptr()),
            indices: Global::new(indices.as_ptr()),
            base: Global::new(base.as_ptr()),
            output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
            axes: clumsy_compute::element::packet::Axes::external(Global::new(axes.as_ptr()), 2),

            axis: 1,
            left: 1,
            source_dim: 8,
            output_dim: 3,
            right: 1,
            read_slice: 0,
            update_phase: 0,
        };
        let entry = if operation == IndexOp::ScatterAdd {
            <i64 as IndexKernel<f32>>::atomic_scatter_add().unwrap()
        } else {
            <i64 as IndexKernel<f32>>::kernel(operation)
        };
        if operation == IndexOp::ScatterAdd {
            args.axis = 0;
            args.update_phase = 1;
            unsafe {
                entry.dispatch(args);
            }
            args.update_phase = 2;
        }
        unsafe {
            entry.dispatch(args);
        }
        assert_eq!(
            output.map(f32::to_bits),
            [37., expected[0], expected[1], expected[2], 37.].map(f32::to_bits)
        );
    }
}
