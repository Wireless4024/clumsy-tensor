use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_reduce::{
    arguments::{
        ColumnSumArgs,
        ReduceKernel,
    },
    backward::bf16::rows::{
        SoftmaxArgs,
        clumsy_softmax_backward_bf16,
    },
};

fn same(actual: f32, expected: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{actual} != {expected}");
    }
}

fn aligned_origin(values: &[f32]) -> usize {
    4 + (4 - values.as_ptr() as usize / 4 % 4) % 4
}

fn column_sum(source: *const f32, output: &mut [f32], rows: usize, cols: usize) {
    unsafe {
        f32::COLUMN_SUM.dispatch(ColumnSumArgs {
            source: Global::new(source),
            output: Global::new_mut(output.as_mut_ptr()),
            columns: rows as u64,
            rows: cols as u64,
            column_stride: cols as u64,
            row_stride: 1,
            batches: 1,
            batch_stride: 0,
            parts: 1,
            height: 16,
            output_vec: 1,
            reduce_x: 1,
            final_pass: 0,
            reserved: [0; _],
        });
    }
}

#[test]
fn softmax_preserves_virtual_f32_alignment_rounding_and_guards() {
    for cols in [128usize, 129, 130, 131, 256, 4097, 8160] {
        let rows = 17;
        let n = rows * cols;
        for origin in [0, 1] {
            let mut g = (0..n + 4)
                .map(|i| BF16::from_f32(((i % 17) as f32 - 8.) / 4.))
                .collect::<Vec<_>>();
            for (row, value) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.]
                .into_iter()
                .enumerate()
            {
                g[(row + 1) * cols + 1 - origin] = BF16::from_f32(value);
            }
            let p = vec![BF16::from_f32(1. / cols as f32); n + 2];
            let mut terms = vec![37f32; n + 16];
            let start = aligned_origin(&terms);
            for i in 0..n {
                let product = p[i + origin].to_f32() * g[i + 1 - origin].to_f32();
                terms[start + i] = BF16::from_f32(product).to_f32();
            }
            let mut expected = vec![0f32; rows];
            unsafe {
                column_sum(terms.as_ptr().add(start), &mut expected, rows, cols);
            }
            let guard = BF16::from_f32(37.);
            let mut out = vec![guard; n + 2];
            unsafe {
                clumsy_softmax_backward_bf16::TYPED.dispatch(SoftmaxArgs {
                    values: Global::new(p.as_ptr().add(origin)),
                    grad: Global::new(g.as_ptr().add(1 - origin)),
                    output: Global::new_mut(out.as_mut_ptr().add(1)),
                    rows: rows as u64,
                    cols: cols as u64,
                });
            }
            for i in 0..n {
                let e = BF16::from_f32(terms[start + i] - p[i + origin].to_f32() * expected[i / cols]).to_f32();
                same(out[i + 1].to_f32(), e);
            }
            same(out[0].to_f32(), 37.);
            same(out[n + 1].to_f32(), 37.);
            assert!(terms[..start].iter().chain(&terms[start + n..]).all(|&v| v == 37.));
        }
    }
}

#[test]
fn softmax_retains_the_logical32_tree() {
    let (rows, cols) = (17usize, 256usize);
    let p = vec![BF16::from_f32(1. / 256.); rows * cols];
    let mut g = vec![BF16::from_f32(0.); rows * cols];
    g[0] = BF16::from_f32(4294967296.);
    g[32] = BF16::from_f32(256.);
    g[128] = BF16::from_f32(-4294967296.);
    let mut dx = vec![BF16::from_f32(0.); rows * cols];
    unsafe {
        clumsy_softmax_backward_bf16::TYPED.dispatch(SoftmaxArgs {
            values: Global::from(p.as_slice()),
            grad: Global::from(g.as_slice()),
            output: Global::new_mut(dx.as_mut_ptr()),
            rows: rows as u64,
            cols: cols as u64,
        });
    }
    assert_eq!(
        dx[1].to_f32(),
        -1. / 256.,
        "a striped single-accumulator tree would return zero"
    );
}
