//! Sum, minimum and maximum reductions over strided layouts with an independent
//! logical-order scatter oracle and guarded output buffers.
use super::*;
use clumsy_compute::DynLayout;
use clumsy_kernels_reduce::{
    PreparedReduce,
    arguments::{
        ExtremeKernel,
        ReduceKernel,
    },
};

#[derive(Clone, Copy, PartialEq)]
enum Reduction {
    Sum,
    Min,
    Max,
}

/// Small guarded fixtures use a single pass. Their source origin is one scalar past a
/// 16-byte boundary, so binding to the real device address selects the scalar-width entry.
pub(super) fn planned_extreme<T: ExtremeKernel>(
    runner: &mut Runner,
    recipe: &PreparedReduce,
    source: (&[u8], usize),
    output: (&[u8], usize),
    index_strict: Option<bool>,
    maximum: bool,
) -> Result<Vec<Vec<u8>>> {
    let plan = recipe.extreme_plan::<T>(None, index_strict.is_some())?;
    let strict = index_strict.unwrap_or(false);
    assert_eq!(plan.scratch_bytes(), 0);
    let entry = plan.kernel(maximum, strict);
    let work = recipe.output_layout().numel() as u64;
    runner.dispatch(
        &clumsy_kernels::REDUCE,
        entry,
        &[(0, source.0.to_vec()), (2, output.0.to_vec())],
        &bytes(plan.metadata()),
        &[Step { work }, Step { work }],
        |_, p, axes| {
            let passes = plan.bind(
                (p[0] + source.1) as *const T,
                (p[1] + output.1) as *mut u8,
                axes as *const u64,
                std::ptr::null_mut(),
                maximum,
                strict,
            );
            assert!(passes.second().is_none());
            let (selected, args) = *passes.first();
            assert_eq!(selected.name(), entry.name());
            args
        },
    )
}

fn reference<T: ReduceKernel + ExtremeKernel + Copy + PartialOrd + core::ops::Add<Output = T>>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
    large: f64,
    kind: Reduction,
) -> Result<()> {
    let width = size_of::<T>();
    let prefix = 16 + width;
    for case in 0..if kind == Reduction::Sum { 12 } else { 16 } {
        let (shape, strides, target) = match case {
            0 => (vec![2, 3], vec![3, 1], vec![3]),
            1 => (vec![2, 3], vec![1, 4], vec![2, 1]),
            2 => (vec![2, 3], vec![3, 1], vec![]),
            3 => (vec![0, 3], vec![3, 1], vec![1, 3]),
            4 => (vec![2, 0, 3], vec![0, 3, 1], vec![0, 3]),
            5 => (vec![], vec![], vec![]),
            6 => (vec![2, 3], vec![0, 1], vec![3]),
            7 => (vec![2; 7], vec![257, 109, 47, 19, 7, 3, 1], vec![1, 2, 1, 2, 1, 2, 1]),
            8 => (vec![2, 257], vec![257, 1], vec![257]),
            9 => (vec![2, 2], vec![1, 2], vec![]),
            10 => (vec![4], vec![1], vec![]),
            11 => (vec![2, 2], vec![2, 1], vec![2]),
            12 => (vec![2, 2], vec![2, 1], vec![2, 1]),
            13 => (vec![3, 4], vec![4, 1], vec![3, 1]),
            14 => (vec![2, 3, 5], vec![1, 17, 3], vec![1, 3, 1]),
            _ => (vec![2, 3], vec![3, 1], vec![2, 1]),
        };
        let layout = DynLayout::strided(&shape, &strides)?;
        let prepared = PreparedReduce::new(&layout, &target)?;
        let output_layout = DynLayout::contiguous(&target)?;
        let len = output_layout.numel();
        let mut values: Vec<T> = (0..layout.span_elements())
            .map(|i| convert((i % 17) as f64 - 8.))
            .collect();
        if case == 9 {
            values = [large, -large, 1., 1.].into_iter().map(&convert).collect();
        }
        if case == 10 {
            values = [large, 1., 1., -large].into_iter().map(&convert).collect();
        }
        if case == 11 {
            values = [f64::INFINITY, 0., -f64::INFINITY, 1.]
                .into_iter()
                .map(&convert)
                .collect();
        }
        if case == 12 {
            values = [0., -0., -0., 0.].into_iter().map(&convert).collect();
        }
        if case == 13 {
            values = [
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.,
                3.,
                3.,
                -2.,
                -2.,
            ]
            .into_iter()
            .map(&convert)
            .collect();
        }
        if case == 15 {
            values = [
                f64::NAN,
                f64::INFINITY,
                f64::INFINITY,
                f64::NAN,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ]
            .into_iter()
            .map(&convert)
            .collect();
        }
        // Independent oracle: scatter source values in original logical order
        // into output buckets, never decode a reduction's retained/reduced axes.
        let identity = match kind {
            Reduction::Sum => 0.,
            Reduction::Min => f64::INFINITY,
            Reduction::Max => f64::NEG_INFINITY,
        };
        let mut expected = vec![convert(identity); len];
        let leading = shape.len() - target.len();
        for mut index in 0..layout.numel() {
            let mut source = 0;
            let mut destination = 0;
            for axis in (0..shape.len()).rev() {
                let coordinate = index % shape[axis];
                index /= shape[axis];
                source += coordinate * strides[axis];
                if axis >= leading && target[axis - leading] != 1 {
                    destination += coordinate * output_layout.stride(axis - leading);
                }
            }
            let value = values[source];
            let current = expected[destination];
            // Value extrema propagate NaNs, without specifying their payload.
            match kind {
                Reduction::Sum => expected[destination] = current + value,
                Reduction::Min | Reduction::Max if wide(current).is_nan() => {}
                Reduction::Min if wide(value).is_nan() || value < current => expected[destination] = value,
                Reduction::Max if wide(value).is_nan() || value > current => expected[destination] = value,
                _ => {}
            }
        }
        let payload = bytes(&values);
        let mut source = padded(prefix + payload.len() + 17, 0x53);
        source[prefix..prefix + payload.len()].copy_from_slice(&payload);
        let initial = padded(prefix + len * width + 17, 0xa7);
        // Queue two writes to the same destination. Each must fully overwrite
        // its result; prior output values never participate in the reduction.
        let output = if kind == Reduction::Sum {
            runner.dispatch(
                &clumsy_kernels::REDUCE,
                T::KERNEL,
                &[(0, source.clone()), (2, initial.clone())],
                &bytes(prepared.metadata()),
                &[Step { work: len as u64 }, Step { work: len as u64 }],
                |_, p, axes| {
                    prepared
                        .bind((p[0] + prefix) as *const T, (p[1] + prefix) as *mut T)
                        .with_metadata(axes as *const u64)
                },
            )?
        } else {
            planned_extreme::<T>(
                runner,
                &prepared,
                (&source, prefix),
                (&initial, prefix),
                None,
                kind == Reduction::Max,
            )?
        };
        runner.bytes(&output[0], &source, "reduction source");
        runner.bytes(&output[1][..prefix], &initial[..prefix], "reduction prefix");
        runner.bytes(
            &output[1][prefix + len * width..],
            &initial[prefix + len * width..],
            "reduction suffix",
        );
        for (actual, expected) in output[1][prefix..prefix + len * width]
            .chunks_exact(width)
            .zip(expected)
        {
            if kind == Reduction::Sum {
                let value = unsafe { actual.as_ptr().cast::<T>().read_unaligned() };
                if matches!(case, 9 | 10) {
                    // Cancellation against `large`: the row tree promises no serial
                    // addition order, and every association of these terms rounds
                    // to exactly 0, 1 or 2.
                    let value = wide(value);
                    assert!(
                        [0., 1., 2.].contains(&value),
                        "reduction cancellation case {case}: {value}"
                    );
                    runner.comparisons += 1;
                } else {
                    // Integer-valued inputs sum exactly in every association order.
                    runner.close(wide(value), wide(expected), 0., "reduction logical scatter oracle");
                }
            }
            if kind != Reduction::Sum && (case == 12 || wide(expected).is_nan()) {
                let got = wide(unsafe { actual.as_ptr().cast::<T>().read_unaligned() });
                assert!(got == wide(expected) || (got.is_nan() && wide(expected).is_nan()));
                runner.comparisons += 1;
            } else if kind != Reduction::Sum || layout.numel() == 0 {
                runner.bytes(
                    actual,
                    &bytes(&[expected]),
                    &format!("reduction exact identity/selected bits, case {case}"),
                );
            }
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    reference::<f32>(runner, |x| x as f32, f64::from, 16777216., Reduction::Sum)?;
    reference::<f64>(runner, |x| x, |x| x, 9007199254740992., Reduction::Sum)?;
    Ok(())
}

pub fn extrema(runner: &mut Runner) -> Result<()> {
    for kind in [Reduction::Min, Reduction::Max] {
        reference::<f32>(runner, |x| x as f32, f64::from, 16777216., kind)?;
        reference::<f64>(runner, |x| x, |x| x, 9007199254740992., kind)?;
    }
    Ok(())
}
