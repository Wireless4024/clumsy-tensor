//! Exact same-format products shared by the CPU and native image tests.
use clumsy_compute::{
    BF16,
    F16,
    memory::Global,
    nn::Gemm,
};
use clumsy_kernels_nn::gemm::{
    Bf16Args,
    GemmArgs,
};

pub struct Case<T> {
    pub lhs: Box<[T]>,
    pub rhs: Box<[T]>,
    pub bias: Box<[BF16]>,
    pub axes: [u64; 3],
    bias_stride: Option<usize>,
    shape: [usize; 3],
    start: usize,
    step: usize,
    transposed: bool,
}

impl<T> Case<T> {
    pub fn args(&self, lhs: *const T, rhs: *const T, axes: *const u64, output: *mut T) -> GemmArgs<T> {
        let [m, n, k] = self.shape.map(|x| x as u32);
        let step = self.step as u32;
        // Empty contractions have no readable input or batch descriptors.
        GemmArgs {
            lhs: Global::new(if k == 0 { core::ptr::null() } else { lhs }),
            rhs: Global::new(if k == 0 { core::ptr::null() } else { rhs }),
            axes: Global::new(if k == 0 { core::ptr::null() } else { axes }),
            output: Global::new_mut(output.wrapping_add(self.start)),
            len: self.axes[0] * u64::from(m) * u64::from(n),
            m,
            n,
            k,
            batch_rank: u32::from(self.axes[0] > 1),
            lhs_strides: [k * step, step],
            rhs_strides: if self.transposed { [1, k] } else { [n, 1] },
        }
    }
}

impl Case<BF16> {
    pub fn packet(&self, gemm: GemmArgs<BF16>, ptr: *const BF16) -> Bf16Args {
        Bf16Args {
            gemm,
            bias: Global::new(if self.bias_stride.is_some() {
                ptr.wrapping_add(1)
            } else {
                core::ptr::null()
            }),
            bias_stride: self.bias_stride.unwrap_or(0) as u64,
        }
    }
}

pub fn check<T: Copy>(
    dense: [usize; 3],
    with_bias: bool,
    encode: fn(f32) -> T,
    bits: fn(T) -> u16,
    mut run: impl FnMut(&Case<T>, &mut [T]),
) {
    let guard = encode(-37.0);
    for (shape, batches, stride, transposed) in [
        ([0, 7, 5], 1, 1, false),
        ([3, 35, 0], 2, 3, false),
        ([35, 71, 17], 2, 3, false),
        ([33, 65, 33], 1, 0, false),
        ([1, 37, 129], 2, 3, false),
        ([69, 1, 257], 2, 1, false),
        // Both edges masked. Row-major B has only word-aligned rows;
        // transposed B can copy whole packets even at odd widths.
        ([35, 42, 64], 1, 3, false),
        ([35, 37, 64], 1, 3, true),
        ([dense[0] - 1, dense[1] - 1, 32], 1, 0, true),
        ([dense[0], dense[1], 32], 1, 3, true),
        ([dense[0], dense[1], 17], 1, 1, false),
        ([dense[0], dense[1], 16], 1, 3, false),
        (dense, 1, 1, false),
    ] {
        let [m, n, k] = shape;
        let step = if batches > 1 { 2 } else { 1 };
        let mut lhs = vec![encode(0.0); (batches * m * k * step).max(1)].into_boxed_slice();
        let mut rhs = vec![encode(0.0); (k * n).max(1)].into_boxed_slice();
        // A period coprime to the tile widths exposes a missing column origin.
        let base = |row: usize| 1.0 + (row % 5) as f32;
        let half_ulp = 1.0 / 2048.0;
        let tail = |col: usize| [1., 2., 3., 7., 8., 15., 31.][col % 7] * half_ulp;
        if k > 0 {
            for row in 0..batches * m {
                lhs[row * k * step] = encode(base(row));
                lhs[(row * k + 1) * step] = encode(1.0);
                lhs[(row * k + k - 1) * step] = encode(1.0);
            }
            for col in 0..n {
                let at = |p: usize| if transposed { col * k + p } else { p * n + col };
                rhs[at(0)] = encode(1.0);
                rhs[at(1)] = encode(half_ulp);
                rhs[at(k - 1)] = encode(tail(col));
            }
        }
        let mut bias = vec![BF16::NAN; 2 + (n - 1) * stride].into_boxed_slice();
        for col in 0..n {
            bias[1 + col * stride] = match (k, col * stride) {
                (0, 0) => BF16::from_bits(0x8000),
                (0, 3) => BF16::from_bits(0x7f81),
                _ => BF16::from_f32(-base(col * stride)),
            };
        }
        let mut case = Case {
            shape,
            step,
            transposed,
            lhs,
            rhs,
            axes: [batches as u64, (m * k * step) as u64, 0],
            bias,
            bias_stride: None,
            start: 16,
        };
        for biased in [false, true] {
            if biased && !with_bias {
                continue;
            }
            case.bias_stride = biased.then_some(stride);
            // Aligned pairs and a destination aligned only to its element.
            for start in [16, 17] {
                case.start = start;
                let end = start + batches * m * n;
                let mut output = vec![guard; end + 16].into_boxed_slice();
                run(&case, &mut output);
                assert!(
                    output[..start]
                        .iter()
                        .chain(&output[end..])
                        .all(|&x| bits(x) == bits(guard))
                );
                for (i, &value) in output[start..end].iter().enumerate() {
                    let col = i % n;
                    let sum = if k == 0 {
                        0.0
                    } else {
                        base(i / n) + half_ulp + tail(col)
                    };
                    let b = case.bias[1 + col * stride];
                    let expected = match (biased, k) {
                        (false, _) => bits(encode(sum)),
                        (true, 0) => b.to_bits(),
                        (true, _) => bits(encode(sum + b.to_f32())),
                    };
                    assert_eq!(bits(value), expected, "{shape:?} bias={biased} start={start} at={i}");
                }
            }
        }
    }
}

// Dyadic products keep every partial exact, including in F16. The single-row
// cases instead separate three terms across K16 steps to expose precision.
fn precision<T: Copy + PartialEq + core::fmt::Debug>(
    encode: impl Fn(f64) -> T,
    probe: [(f64, f64); 3],
    expected: T,
    mut run: impl FnMut(&Case<T>, &mut [T]),
) {
    for ([m, n, k], batches) in [
        ([0, 7, 5], 1),
        ([3, 35, 0], 2),
        ([35, 37, 41], 2),
        ([35, 24, 64], 1),
        ([32, 32, 64], 1),
        ([64, 64, 64], 1),
        ([256, 256, 64], 1),
        ([1, 24, 128], 1),
        ([1, 1, 33], 1),
    ] {
        let step = batches;
        let mut case = Case {
            lhs: vec![encode(f64::NAN); (m * k * step * batches).max(1)].into_boxed_slice(),
            rhs: vec![encode(f64::NAN); (k * n).max(1)].into_boxed_slice(),
            axes: [batches as u64, (m * k * step) as u64, 0],
            shape: [m, n, k],
            bias: Box::new([]),
            bias_stride: None,
            step,
            start: 1,
            transposed: false,
        };
        let input = |row: usize, p: usize| (((row * 5 + p * 2 + row * p) % 11) as f64 - 5.) / 8.;
        let weight = |p: usize, col: usize| (((col * 3 + p * 5 + col * p) % 13) as f64 - 6.) / 4.;
        for row in 0..m * batches {
            for p in 0..k {
                case.lhs[(row * k + p) * step] = encode(input(row, p));
            }
        }
        for transposed in [false, true] {
            case.transposed = transposed;
            for p in 0..k {
                for col in 0..n {
                    case.rhs[if transposed { col * k + p } else { p * n + col }] = encode(weight(p, col));
                }
            }
            if m == 1 {
                case.lhs.fill(encode(0.));
                case.rhs.fill(encode(0.));
                for (i, (a, b)) in probe.into_iter().enumerate() {
                    case.lhs[i * 16] = encode(a);
                    for col in 0..n {
                        case.rhs[if transposed { col * k + i * 16 } else { i * 16 * n + col }] = encode(b);
                    }
                }
            }
            let guard = encode(-99.);
            let mut output = vec![guard; m * n * batches + 2].into_boxed_slice();
            run(&case, &mut output);
            assert_eq!((output[0], output[output.len() - 1]), (guard, guard));
            for row in 0..m * batches {
                for col in 0..n {
                    let want = if m == 1 {
                        expected
                    } else {
                        encode((0..k).map(|p| input(row, p) * weight(p, col)).sum())
                    };
                    assert_eq!(
                        output[1 + row * n + col],
                        want,
                        "{m}×{n}×{k} BT={transposed} [{row},{col}]"
                    );
                }
            }
        }
    }
}

pub fn check_f64(f64_product: impl FnMut(&Case<f64>, &mut [f64])) {
    let e = f64::EPSILON;
    precision(
        core::convert::identity,
        [(-1., 1.), (0., 0.), (1. + e, 1. - e)],
        -e * e,
        f64_product,
    );
}

pub fn check_acc16(mut half: impl FnMut(Gemm, &Case<F16>, &mut [F16])) {
    for reduced in [false, true] {
        let op = Gemm {
            reduced_accumulator_precision: reduced,
            ..Gemm::default()
        };
        precision(
            |x| F16::from_f32(x as f32),
            [(2048., 1.), (0.5, 1.), (-2048., 1.)],
            F16::from_f32(if reduced { 0. } else { 0.5 }),
            |case, out| half(op, case, out),
        );
    }
}

pub fn check_tf32(tf32: bool, mut single: impl FnMut(Gemm, &Case<f32>, &mut [f32])) {
    for reduced in [false, true] {
        let op = Gemm {
            reduced_precision: reduced,
            ..Gemm::default()
        };
        // Opposite rounding directions, outside the range of F16. The
        // final term survives only with a wider accumulator than F16.
        let x = (1. + 1. / 4096.) * 65536.;
        let y = (1. + 3. / 4096.) / 65536.;
        let product = if tf32 && reduced {
            1. + 1. / 1024.
        } else {
            (x * y) as f32
        };
        precision(
            |x| x as f32,
            [(x, y), (0., 0.), (1. / 4096., 1.)],
            product + 1. / 4096.,
            |case, out| single(op, case, out),
        );
    }
}

pub fn check_fp8<T: Copy>(
    grid: usize,
    largest: Option<[usize; 3]>,
    encode: fn(f32) -> T,
    bits: fn(T) -> u8,
    mut run: impl FnMut(Gemm, &Case<T>, &mut [T]),
) {
    for (shape, batches, transposed) in [
        ([0, 7, 4], 1, false),
        ([5, 33, 0], 2, true),
        ([32, 64, 64], 1, false),
        ([17, 96, 320], 1, false),
        ([8, 80, 288], 1, true),
        ([16, 128, 320], 1, true),
        ([17, 128, 320], 1, true),
        ([31, 80, 288], 1, true),
        ([64, 49, 128], 1, true),
        ([64 * grid, 64 * grid, 64], 1, false),
        ([64 * grid, 64 * grid, 64], 1, true),
        ([128 * grid, 64 * grid, 128], 1, true),
        ([128 * grid, 64 * grid, 96], 1, false),
        ([128 * grid, 128 * grid, 128], 1, true),
        ([35, 69, 67], 2, true),
        ([1, 37, 129], 1, false),
        ([1, 43, 257], 1, true),
        ([1, 71, 260], 1, true),
        ([4, 512, 1024], 1, true),
        ([37, 1, 256], 1, false),
        ([39, 1, 131], 2, false),
        ([3, 19, 1025], 2, true),
        ([1, 5, 65], 1, false),
        ([1, 5, 129], 1, false),
    ]
    .into_iter()
    .chain(largest.map(|shape| (shape, 1, true)))
    {
        let [m, n, k] = shape;
        let step = if batches > 1 { 2 } else { 1 };
        let mut lhs = vec![encode(0.); (batches * m * k * step).max(1)].into_boxed_slice();
        let mut rhs = vec![encode(0.); (n * k).max(1)].into_boxed_slice();
        // Dyadic products have exact partial sums even in half precision.
        let a = |row: usize, p: usize| (((13 * row + 17 * p + p / 5) % 9) as f32 - 4.) / 4.;
        let b = |p: usize, col: usize| (((5 * col + 3 * p + p / 3) % 7) as f32 - 3.) / 4.;
        let precision = m == 1 && n == 5;
        if precision {
            // Separate K32 panels: overflow before cancellation, negative
            // saturation, and values just above both formats' rounding ties.
            lhs[0] = encode(256.);
            lhs[1] = encode(1.);
            lhs[32] = encode(1. / 64.);
            lhs[64] = encode(-256.);
            rhs[..n].copy_from_slice(&[256., -256., 1. / 256., 1. / 256., 1. / 16.].map(encode));
            rhs[n + 2] = encode(1. / 16.);
            rhs[n + 3] = encode(1. / 8.);
            rhs[32 * n + 2..33 * n].copy_from_slice(&[1. / 64., 1. / 64., 1. / 4.].map(encode));
            rhs[64 * n] = encode(256.);
            rhs[64 * n + 4] = encode(1. / 16.);
        } else {
            for row in 0..batches * m {
                for p in 0..k {
                    lhs[(row * k + p) * step] = encode(a(row, p));
                }
            }
            for p in 0..k {
                for col in 0..n {
                    rhs[if transposed { col * k + p } else { p * n + col }] = encode(b(p, col));
                }
            }
        }
        let case = Case {
            lhs,
            rhs,
            shape,
            step,
            transposed,
            axes: [batches as u64, (m * k * step) as u64, 0],
            bias: Box::new([BF16::NAN]),
            bias_stride: None,
            // Exercise both CUDA's aligned pair store and odd byte origins.
            start: if transposed { 2 } else { 1 },
        };
        let end = case.start + batches * m * n;
        // The operands repeat every nine rows and seven columns. Evaluate
        // the full K reduction once per distinct pair, not once per GPU cell.
        let sums: [[f32; 7]; 9] = core::array::from_fn(|row| {
            core::array::from_fn(|col| (0..k).fold(0., |sum, p| sum + a(row, p) * b(p, col)))
        });
        for reduced in [false, true] {
            let op = Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: reduced,
            };
            let guard = encode(-37.);
            let mut output = vec![guard; end + 1].into_boxed_slice();
            run(op, &case, &mut output);
            assert!(output[..case.start].iter().all(|&x| bits(x) == bits(guard)));
            assert_eq!(bits(output[end]), bits(guard));
            for (i, &value) in output[case.start..end].iter().enumerate() {
                let sum = if precision {
                    let prefix = if reduced { f32::INFINITY } else { 0. };
                    let tiny = if reduced { 0. } else { 1. / 4096. };
                    [prefix, -65536., 1.0625 + tiny, 1.125 + tiny, tiny * 16.][i]
                } else {
                    sums[i / n % 9][i % n % 7]
                };
                assert_eq!(bits(value), bits(encode(sum)), "{shape:?} reduced={reduced} at={i}");
            }
        }
    }
}
