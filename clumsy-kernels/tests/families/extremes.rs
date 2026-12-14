//! Index reductions on the native owners use an independent position oracle.
//! Native row controls remain held against shared CPU entries.
use super::*;
use clumsy_compute::{
    DynLayout,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_reduce::{
    PreparedReduce,
    arguments::{
        ExtremeKernel,
        NormArgs,
        RowArgs,
        RowKernel,
    },
};

/// Guard bytes after every output, so an empty result still has a buffer and a tail to check.
const TAIL: usize = 16;

/// Values in [-48, 48] with repeats, so ties and sign changes occur.
fn values<T: MemoryValue + Copy>(len: usize, convert: impl Fn(f64) -> T) -> Vec<T> {
    (0..len).map(|i| convert(((i * 7919 + 13) % 97) as f64 - 48.)).collect()
}
fn index_cases<T: MemoryValue + Copy + ExtremeKernel + PartialOrd>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64,
    label: &str,
) -> Result<()> {
    // The strict planned index entry retains the first logical winner, including NaNs.
    let wins = |value: T, best: Option<T>, maximum: bool| {
        let Some(best) = best else { return true };
        let better = if maximum { value > best } else { value < best };
        !wide(best).is_nan() && (wide(value).is_nan() || better)
    };
    let width = size_of::<T>();
    let source_at = 16 + width;
    let output_at = 52;
    for case in 0..19 {
        let (shape, strides, target) = match case {
            0 => (vec![2, 3], vec![3, 1], vec![3]),
            1 => (vec![2, 3], vec![1, 4], vec![2, 1]),
            2 => (vec![2, 3, 5], vec![1, 17, 3], vec![1, 3, 1]),
            3 => (vec![2, 0, 3], vec![0, 3, 1], vec![2, 1, 3]),
            4 => (vec![0, 2, 3], vec![6, 3, 1], vec![0, 1, 1]),
            5 => (vec![], vec![], vec![]),
            6 => (vec![4, 3], vec![0, 2], vec![1, 3]),
            7 => (vec![2; 7], vec![257, 109, 47, 19, 7, 3, 1], vec![1, 2, 1, 2, 1, 2, 1]),
            8 => (vec![2, 257], vec![257, 1], vec![257]),
            9 => (vec![2, 2], vec![2, 1], vec![2, 1]),
            10 => (vec![3, 4], vec![4, 1], vec![3, 1]),
            11 => (vec![3], vec![1], vec![3]),
            12 => (vec![2, 3, 5], vec![15, 5, 1], vec![3, 1]),
            13 => (vec![2, 3], vec![3, 1], vec![2, 1]),
            14 => (vec![2, 3], vec![3, 1], vec![]),
            15 => (vec![2, 5], vec![5, 1], vec![2, 1]),
            16 => (vec![2, 3], vec![3, 1], vec![2, 1]),
            17 => (vec![2, 3], vec![3, 1], vec![2, 1]),
            _ => (vec![2, 1, 3, 1], vec![7, 7, 2, 1], vec![1, 1, 3, 1]),
        };
        let layout = DynLayout::strided(&shape, &strides)?;
        let prepared = PreparedReduce::new(&layout, &target)?;
        let output_layout = DynLayout::contiguous(&target)?;
        let len = output_layout.numel();
        let values: Vec<f64> = match case {
            9 => vec![0., -0., -0., 0.],
            10 => vec![f64::NAN; 4]
                .into_iter()
                .chain([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1., 3., 3., -2., -2.])
                .collect(),
            11 => vec![f64::NAN, -0., f64::INFINITY],
            13 => vec![
                f64::NAN,
                f64::INFINITY,
                f64::INFINITY,
                f64::NAN,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            15 => vec![5., 1., 1., 5., f64::NAN, -2., 7., 7., -2., f64::NAN],
            16 => vec![
                1. + 2f64.powi(-40),
                1.,
                1. + 2f64.powi(-41),
                1.,
                1. + 2f64.powi(-41),
                1. + 2f64.powi(-40),
            ],
            17 => vec![f64::NAN, f64::NAN, f64::INFINITY, f64::NAN, f64::NAN, f64::NEG_INFINITY],
            _ => (0..layout.span_elements())
                .map(|i| (i * 19 % 31) as f64 - 15.)
                .collect(),
        };
        let values: Vec<T> = values.into_iter().map(&convert).collect();
        let payload = bytes(&values);
        let mut source = padded(source_at + payload.len() + 19, 0x53);
        source[source_at..source_at + payload.len()].copy_from_slice(&payload);
        let initial = padded(output_at + len * 4 + 19, 0xa7);
        for (maximum, name) in [(false, "argmin"), (true, "argmax")] {
            // Independent original-coordinate scatter over the reduced positions.
            let mut best = vec![None; len];
            let mut positions = vec![0u32; len];
            let mut indices = vec![0u32; len];
            let mut tied = vec![false; len];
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
                if wins(value, best[destination], maximum) {
                    best[destination] = Some(value);
                    indices[destination] = positions[destination];
                    tied[destination] = false;
                } else if best[destination] == Some(value) {
                    tied[destination] = true;
                }
                positions[destination] += 1;
            }
            let mut expected = initial.clone();
            expected[output_at..output_at + len * 4].copy_from_slice(&bytes(&indices));
            for strict in [true, false] {
                // Only strict mode promises a particular index on ties or NaNs.
                if !strict && (tied.contains(&true) || best.iter().flatten().any(|v| wide(*v).is_nan())) {
                    continue;
                }
                let output = super::reduce::planned_extreme::<T>(
                    runner,
                    &prepared,
                    (&source, source_at),
                    (&initial, output_at),
                    Some(strict),
                    maximum,
                )?;
                runner.bytes(
                    &output[0],
                    &source,
                    &format!("{label}: {name} case {case} source unchanged"),
                );
                runner.bytes(
                    &output[1],
                    &expected,
                    &format!("{label}: {name} case {case} strict={strict} indices and guards"),
                );
            }
        }
    }
    Ok(())
}
pub fn index_reductions(runner: &mut Runner) -> Result<()> {
    index_cases::<f32>(runner, |x| x as f32, f64::from, "f32")?;
    index_cases::<f64>(runner, |x| x, |x| x, "f64")?;
    eprintln!("index reduction fixture: {} dispatches so far", runner.dispatches);
    Ok(())
}
/// Row results within `tolerance` of the host run, scaled by magnitude; guard bytes exact.
fn compare<T: MemoryValue + Copy>(
    runner: &mut Runner,
    actual: &[u8],
    expected: &[u8],
    count: usize,
    wide: impl Fn(T) -> f64,
    tolerance: f64,
    context: &str,
) {
    let width = size_of::<T>();
    for (got, want) in actual[..count * width]
        .chunks_exact(width)
        .zip(expected[..count * width].chunks_exact(width))
    {
        let got = wide(unsafe { got.as_ptr().cast::<T>().read_unaligned() });
        let want = wide(unsafe { want.as_ptr().cast::<T>().read_unaligned() });
        runner.close(got, want, tolerance * want.abs().max(1.), context);
    }
    runner.bytes(
        &actual[count * width..],
        &expected[count * width..],
        &format!("{context} tail"),
    );
}
fn rows<T: MemoryValue + Copy + RowKernel>(
    runner: &mut Runner,
    convert: impl Fn(f64) -> T,
    wide: impl Fn(T) -> f64 + Copy,
    tolerance: f64,
    label: &str,
) -> Result<()> {
    for (rows, cols) in [(3usize, 5usize), (2, 1), (1, 0), (0, 4), (4, 257)] {
        let count = rows * cols;
        let source: Vec<T> = values(count.max(1), &convert);
        let weight: Vec<T> = (0..cols.max(1)).map(|i| convert(0.5 + (i % 3) as f64 * 0.25)).collect();
        let bias: Vec<T> = (0..cols.max(1)).map(|i| convert((i % 5) as f64 - 2.)).collect();
        let eps = convert(1e-3);
        let initial = padded(count * size_of::<T>() + TAIL, 0xa7);
        let mut expected = initial.clone();
        unsafe {
            T::SOFTMAX.dispatch(RowArgs {
                source: Global::new(source.as_ptr()),
                output: Global::new_mut(expected.as_mut_ptr().cast::<T>()),
                rows: rows as u64,
                cols: cols as u64,
            });
        }
        let output = runner.dispatch(
            &clumsy_kernels::REDUCE,
            T::SOFTMAX,
            &[(0, bytes(&source)), (2, initial.clone())],
            &[],
            // The forward softmax plans skip empty rows.
            &[Step {
                work: if cols == 0 { 0 } else { rows as u64 },
            }],
            |_, p, _| RowArgs {
                source: Global::new(p[0] as *const T),
                output: Global::new_mut(p[1] as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
        runner.bytes(
            &output[0],
            &bytes(&source),
            &format!("{label}: softmax {rows}x{cols} source unchanged"),
        );
        compare(
            runner,
            &output[1],
            &expected,
            count,
            wide,
            tolerance,
            &format!("{label}: softmax {rows}x{cols}"),
        );
        super::training::layernorm(runner, [rows, cols], [&source, &weight, &bias], eps, wide, tolerance)?;
        {
            let kernel = T::RMSNORM;
            let name = "rmsnorm";
            let mut expected = initial.clone();
            unsafe {
                kernel.dispatch(NormArgs {
                    source: Global::new(source.as_ptr()),
                    weight: Global::new(weight.as_ptr()),
                    bias: Global::new(std::ptr::null()),
                    output: Global::new_mut(expected.as_mut_ptr().cast::<T>()),
                    rows: rows as u64,
                    cols: cols as u64,
                    eps,
                });
            }
            let output = runner.dispatch(
                &clumsy_kernels::REDUCE,
                kernel,
                &[
                    (0, bytes(&source)),
                    (1, bytes(&weight)),
                    (3, bytes(&bias)),
                    (2, initial.clone()),
                ],
                &[],
                &[Step { work: rows as u64 }],
                |_, p, _| NormArgs {
                    source: Global::new(p[0] as *const T),
                    weight: Global::new(p[1] as *const T),
                    bias: Global::new(std::ptr::null()),
                    output: Global::new_mut(p[3] as *mut T),
                    rows: rows as u64,
                    cols: cols as u64,
                    eps,
                },
            )?;
            runner.bytes(
                &output[0],
                &bytes(&source),
                &format!("{label}: {name} {rows}x{cols} source unchanged"),
            );
            runner.bytes(
                &output[1],
                &bytes(&weight),
                &format!("{label}: {name} {rows}x{cols} weight unchanged"),
            );
            runner.bytes(
                &output[2],
                &bytes(&bias),
                &format!("{label}: {name} {rows}x{cols} bias unchanged"),
            );
            compare(
                runner,
                &output[3],
                &expected,
                count,
                wide,
                tolerance,
                &format!("{label}: {name} {rows}x{cols}"),
            );
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    rows::<f32>(runner, |x| x as f32, f64::from, 1e-6, "f32")?;
    rows::<f64>(runner, |x| x, |x| x, 1e-13, "f64")?;
    eprintln!("reduce extension fixture: {} dispatches so far", runner.dispatches);
    Ok(())
}
