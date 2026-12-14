//! Dense TurboQuant rotations preserve orientation, strided inputs, and the
//! output prefix. Fast permits TF32 operand rounding with F32 accumulation.
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::paged::turboquant::{
    TransformArgs,
    clumsy_turboquant_output,
    clumsy_turboquant_output_tiled,
    clumsy_turboquant_query,
    clumsy_turboquant_query_tiled,
};

fn check<I, O>(transpose: bool, dispatch: impl Fn(TransformArgs<I, O>))
where
    I: MemoryValue + CastImpl<f32>,
    O: MemoryValue + CastImpl<f32>,
    f32: CastImpl<I> + CastImpl<O>,
{
    assert_eq!(core::mem::size_of::<TransformArgs<I, O>>(), 64);
    for (tokens, heads, dim, strided, trim) in [
        (1usize, 1usize, 1usize, false, 0usize),
        (1, 3, 7, true, 1),
        (3, 5, 33, true, 0),
        (5, 13, 64, false, 0),
        (1, 16, 128, false, 0),
        (1, 3, 129, true, 3),
        (1, 1, 512, false, 0),
    ] {
        let strides = if strided {
            [heads * (2 * dim + 7) + 13, 2 * dim + 7, 2]
        } else {
            [heads * dim, dim, 1]
        };
        let span = (tokens - 1) * strides[0] + (heads - 1) * strides[1] + (dim - 1) * strides[2] + 1;
        let mut input = vec![91f32.conv::<I>(); span + 4].into_boxed_slice();
        for token in 0..tokens {
            for head in 0..heads {
                for column in 0..dim {
                    let logical = (token * heads + head) * dim + column;
                    input[1 + token * strides[0] + head * strides[1] + column * strides[2]] =
                        (((logical * 17 % 67) as f32 / 31.) - 1.).conv();
                }
            }
        }
        // A nonsymmetric matrix makes exchanging R and R^T observable.
        let rotation = (0..dim * dim)
            .map(|i| {
                let (r, c) = (i / dim, i % dim);
                (((r * 13 + c * 7 + r * c * 3) % 71) as f32 / 35. - 1.) / (dim as f32).sqrt()
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let len = tokens * heads * dim - trim;
        let mut output = vec![79f32.conv::<O>(); len + 4].into_boxed_slice();
        output[1..1 + len].fill(f32::NAN.conv());
        dispatch(TransformArgs {
            input: Global::new(input.as_ptr().wrapping_add(1)),
            rotation: Global::from(rotation.as_ref()),
            output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
            strides: strides.map(|x| x as u64),
            len: len as u64,
            heads: heads as u32,
            dim: dim as u32,
        });
        assert_eq!(output[0].conv::<f32>(), 79.);
        assert!(output[1 + len..].iter().all(|x| (*x).conv::<f32>() == 79.));
        let mut error2 = 0f64;
        let mut reference2 = 0f64;
        let mut max_error = 0f32;
        let mut max_reference = 1f32;
        for index in 0..len {
            let row = index / dim;
            let coordinate = index % dim;
            let base = row / heads * strides[0] + row % heads * strides[1];
            let expected = (0..dim)
                .map(|column| {
                    let matrix = if transpose {
                        column * dim + coordinate
                    } else {
                        coordinate * dim + column
                    };
                    f64::from(input[1 + base + column * strides[2]].conv::<f32>()) * f64::from(rotation[matrix])
                })
                .sum::<f64>() as f32;
            let expected = expected.conv::<O>().conv::<f32>();
            let actual = output[1 + index].conv::<f32>();
            assert!(actual.is_finite(), "unwritten or nonfinite output at {index}");
            let error = (actual - expected).abs();
            error2 += f64::from(error).powi(2);
            reference2 += f64::from(expected).powi(2);
            max_error = max_error.max(error);
            max_reference = max_reference.max(expected.abs());
        }
        let relative_l2 = (error2 / reference2.max(1e-20)).sqrt();
        assert!(
            relative_l2 <= 3e-3 && max_error <= 1.5e-2 * max_reference,
            "rotation error: D={dim} rows={} transpose={transpose} L2={relative_l2} max={max_error}",
            tokens * heads
        );
    }
}

#[test]
fn query_and_inverse_match_the_dense_formula_with_strides_and_tails() {
    check::<BF16, f32>(false, |args| unsafe { clumsy_turboquant_query::TYPED.dispatch(args) });
    check::<f32, BF16>(true, |args| unsafe { clumsy_turboquant_output::TYPED.dispatch(args) });
}

#[test]
fn tiled_rotations_match_the_same_dense_formula_with_strides_and_tails() {
    check::<BF16, f32>(false, |args| unsafe {
        clumsy_turboquant_query_tiled::TYPED.dispatch(args)
    });
    check::<f32, BF16>(true, |args| unsafe {
        clumsy_turboquant_output_tiled::TYPED.dispatch(args)
    });
}

#[test]
fn empty_rotations_do_not_read_or_divide() {
    unsafe {
        clumsy_turboquant_query::TYPED.dispatch(TransformArgs {
            input: Global::new(core::ptr::null()),
            rotation: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            strides: [u64::MAX; 3],
            len: 0,
            heads: 0,
            dim: 0,
        });
        clumsy_turboquant_output::TYPED.dispatch(TransformArgs {
            input: Global::new(core::ptr::null()),
            rotation: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            strides: [u64::MAX; 3],
            len: 0,
            heads: 0,
            dim: 0,
        });
        clumsy_turboquant_query_tiled::TYPED.dispatch(TransformArgs {
            input: Global::new(core::ptr::null()),
            rotation: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            strides: [u64::MAX; 3],
            len: 0,
            heads: 0,
            dim: 0,
        });
        clumsy_turboquant_output_tiled::TYPED.dispatch(TransformArgs {
            input: Global::new(core::ptr::null()),
            rotation: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            strides: [u64::MAX; 3],
            len: 0,
            heads: 0,
            dim: 0,
        });
    }
}
