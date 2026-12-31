//! Product cases shared by the CPU entry and the native launches: every
//! operand layout, held against a scalar fused multiply-add in ascending K
//! order. The dyadic inputs fit F16 and BF16 exactly, and even the largest sum of
//! absolute products fits F32 exactly, independent of matrix reduction order.
use clumsy_compute::memory::Global;
use clumsy_kernels_nn::gemm::GemmArgs;

/// One operand of `[batch.., rows, cols]` in a NaN-filled allocation: a read
/// outside the logical view poisons the product it reaches.
struct Operand {
    data: Box<[f32]>,
    origin: usize,
    strides: [usize; 2],
    batch: Box<[usize]>,
}

#[derive(Clone, Copy)]
struct Layout {
    transposed: bool,
    padding: usize,
    step: usize,
    /// Batch axes this operand repeats with a zero stride.
    broadcast: u32,
}

fn operand(rows: usize, cols: usize, dims: &[usize], layout: Layout, seed: usize) -> Operand {
    let (inner, outer) = if layout.transposed { (rows, cols) } else { (cols, rows) };
    let pitch = (inner + layout.padding) * layout.step;
    let strides = if layout.transposed {
        [layout.step, pitch]
    } else {
        [pitch, layout.step]
    };
    // A gap after each matrix keeps batch strides from being a dense product.
    let mut block = outer * pitch + 5;
    let mut batch = vec![0; dims.len()].into_boxed_slice();
    for axis in (0..dims.len()).rev() {
        if layout.broadcast & (1 << axis) == 0 {
            batch[axis] = block;
            block *= dims[axis];
        }
    }
    // The plain view preserves packet alignment; the other layouts start
    // three elements in. Neither can silently read the leading sentinel.
    let origin = if layout.padding == 0 && layout.step == 1 { 8 } else { 3 };
    let mut data = vec![f32::NAN; origin + block].into_boxed_slice();
    let matrices: usize = dims
        .iter()
        .enumerate()
        .map(|(axis, &dim)| if batch[axis] == 0 { 1 } else { dim })
        .product();
    for matrix in 0..matrices {
        let mut at = origin;
        let mut rest = matrix;
        for axis in (0..dims.len()).rev() {
            if batch[axis] != 0 {
                at += rest % dims[axis] * batch[axis];
                rest /= dims[axis];
            }
        }
        for row in 0..rows {
            for col in 0..cols {
                let cell = at + row * strides[0] + col * strides[1];
                data[cell] = ((cell * 7 + seed) % 23) as f32 * 0.125 - 1.25;
            }
        }
    }
    Operand {
        data,
        origin,
        strides,
        batch,
    }
}

/// Minimum number of sentinel elements on each side of the output.
const GUARD: usize = 16;
const SENTINEL: u32 = 0x7fc0_a5a5;

pub struct Case<T> {
    pub lhs: Box<[T]>,
    pub rhs: Box<[T]>,
    /// The batch planes and one unread trailing word, so no buffer is empty.
    pub axes: Box<[u64]>,
    expected: Box<[f32]>,
    output_origin: usize,
    origins: [usize; 2],
    shape: [u32; 4],
    strides: [[u32; 2]; 2],
    label: Box<str>,
}

impl<T> Case<T> {
    fn new(m: usize, n: usize, k: usize, dims: &[usize], lhs: Layout, rhs: Layout, encode: &impl Fn(f32) -> T) -> Self {
        let a = operand(m, k, dims, lhs, 1);
        let b = operand(k, n, dims, rhs, 11);
        let batches: usize = dims.iter().product();
        let mut expected = vec![0.0f32; batches * m * n].into_boxed_slice();
        for batch in 0..batches {
            let (mut left, mut right, mut rest) = (a.origin, b.origin, batch);
            for axis in (0..dims.len()).rev() {
                left += rest % dims[axis] * a.batch[axis];
                right += rest % dims[axis] * b.batch[axis];
                rest /= dims[axis];
            }
            for row in 0..m {
                for col in 0..n {
                    expected[(batch * m + row) * n + col] = (0..k).fold(0.0, |sum, inner| {
                        a.data[left + row * a.strides[0] + inner * a.strides[1]]
                            .mul_add(b.data[right + inner * b.strides[0] + col * b.strides[1]], sum)
                    });
                }
            }
        }
        Self {
            axes: dims
                .iter()
                .chain(&a.batch)
                .chain(&b.batch)
                .map(|&word| word as u64)
                .chain([u64::MAX])
                .collect(),
            expected,
            output_origin: GUARD,
            origins: [a.origin, b.origin],
            shape: [m, n, k, dims.len()].map(|value| value as u32),
            strides: [a.strides, b.strides].map(|pair| pair.map(|stride| stride as u32)),
            label: format!(
                "m={m} n={n} k={k} dims={dims:?} transposed={:?} padding={} step={} broadcast={:?}",
                [lhs.transposed, rhs.transposed],
                lhs.padding,
                lhs.step,
                [lhs.broadcast, rhs.broadcast]
            )
            .into_boxed_str(),
            lhs: a.data.into_iter().map(encode).collect(),
            rhs: b.data.into_iter().map(encode).collect(),
        }
    }
    /// The guarded output allocation before the product.
    pub fn output(&self) -> Box<[f32]> {
        vec![f32::from_bits(SENTINEL); self.output_origin + self.expected.len() + GUARD].into_boxed_slice()
    }
    /// The packet over the four allocations at these addresses.
    pub fn args(&self, lhs: *const T, rhs: *const T, output: *mut f32, axes: *const u64) -> GemmArgs<T, T, f32> {
        GemmArgs {
            lhs: Global::new(lhs.wrapping_add(self.origins[0])),
            rhs: Global::new(rhs.wrapping_add(self.origins[1])),
            output: Global::new_mut(output.wrapping_add(self.output_origin)),
            axes: Global::new(axes),
            len: self.expected.len() as u64,
            m: self.shape[0],
            n: self.shape[1],
            k: self.shape[2],
            batch_rank: self.shape[3],
            lhs_strides: self.strides[0],
            rhs_strides: self.strides[1],
        }
    }
    pub fn check(&self, output: &[f32]) {
        let start = self.output_origin;
        let end = start + self.expected.len();
        assert_eq!(output.len(), end + GUARD, "{}", self.label);
        let guards = output[..start].iter().chain(&output[end..]);
        assert!(
            guards.into_iter().all(|value| value.to_bits() == SENTINEL),
            "{} output_origin={start}: guard",
            self.label
        );
        for (at, (actual, expected)) in output[start..end].iter().zip(&self.expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{} output_origin={start} at={at}: {actual} != {expected}",
                self.label
            );
        }
    }
}

/// Run the layout matrix and, if requested, a full grid of wide 16-bit tiles.
pub fn every_layout<T>(
    encode: impl Fn(f32) -> T,
    dense: Option<[usize; 3]>,
    mut product: impl FnMut(&Case<T>) -> Box<[f32]>,
) {
    let mut run = |mut case: Case<T>, full: bool| {
        case.check(&product(&case));
        if full {
            // Both full 16-bit tiles accept a destination aligned to just one F32.
            case.output_origin += 1;
            case.check(&product(&case));
        }
    };
    let plain = Layout {
        transposed: false,
        padding: 0,
        step: 1,
        broadcast: 0,
    };
    // Enough short K-major strips for a second grid-stride pass on HIP.
    let bt = Layout {
        transposed: true,
        ..plain
    };
    run(Case::new(1, 2048, 129, &[], plain, bt, &encode), false);
    if let Some([m, n, k]) = dense {
        // A product outside F16 range and a residual that BF16 would discard.
        // Cross a panel boundary, then exercise the Fast vector route too.
        for depth in [17, 129] {
            let mut case = Case::new(1, 1, depth, &[], plain, plain, &encode);
            for i in 0..depth {
                let value = if i == 0 { 256.0 } else { f32::from(i == depth - 1) };
                case.lhs[case.origins[0] + i] = encode(value);
                case.rhs[case.origins[1] + i] = encode(value);
            }
            case.expected[0] = 65537.0;
            run(case, false);
        }
        run(Case::new(m, n, k, &[], plain, plain, &encode), true);
        // On HIP the selector needs a tile per CU. If the requested grid
        // exceeds our 64-tile fixture, cover the other promotions too.
        let tiles = m * n / (128 * 256);
        if tiles > 64 {
            run(Case::new(128 * tiles, 64, 16, &[], plain, plain, &encode), true);
            run(Case::new(64 * tiles, 64, 17, &[], plain, plain, &encode), false);
        }
    }
    const TALL: (usize, usize, usize, &[usize]) = (1024, 512, 48, &[]);
    let shapes: &[(usize, usize, usize, &[usize])] = &[
        // Empty output and an empty contraction.
        (0, 5, 3, &[]),
        (5, 0, 3, &[]),
        (3, 5, 0, &[]),
        (3, 5, 7, &[0]),
        // Single rows and short stacks of rows against wide weights.
        (1, 1, 1, &[]),
        (1, 128, 96, &[]),
        (7, 130, 33, &[]),
        // Vector tails, including a column result (operands swap roles),
        // and short stacks with enough K for the split reduction.
        (1, 37, 259, &[2, 3]),
        (69, 1, 257, &[2]),
        (3, 17, 1025, &[]),
        (8, 33, 256, &[]),
        // Skinny, exact and overhanging tiles; partial K panels.
        (42, 70, 65, &[]),
        (64, 64, 16, &[]),
        (65, 67, 17, &[]),
        (127, 3, 97, &[]),
        (129, 255, 5, &[]),
        // Large register tile, one partial row tile and reuse of slot zero.
        (513, 512, 48, &[]),
        // Exactly 64 complete tall tiles for aligned 16-bit inputs. The other
        // layouts exercise square tiles on the same shape.
        TALL,
        // Batches, including a tile grid inside each matrix.
        (3, 5, 7, &[2]),
        // Three full K panels and a padded row tile. The five-element batch
        // gap breaks packet alignment even when both row pitches preserve it.
        (17, 32, 48, &[2]),
        (65, 9, 20, &[2, 3]),
    ];
    for &(m, n, k, dims) in shapes {
        // With no batch axes both all-axis broadcast masks are zero, so
        // the plain layout must only run once.
        let broadcasts: &[[u32; 2]] = match dims.len() {
            0 => &[[0, 0]],
            1 => &[[0, 0], [1, 0], [0, 1]],
            2 => &[[0, 0], [3, 0], [0, 3], [1, 2]],
            _ => unreachable!(),
        };
        for transposed in [[false, false], [false, true], [true, false], [true, true]] {
            for (padding, step) in [(0, 1), (3, 1), (0, 2), (2, 3)] {
                for &broadcast in broadcasts {
                    let layout = |side: usize| Layout {
                        transposed: transposed[side],
                        padding,
                        step,
                        broadcast: broadcast[side],
                    };
                    let case = Case::new(m, n, k, dims, layout(0), layout(1), &encode);
                    let tall = dense.is_some()
                        && (m, n, k, dims) == TALL
                        && transposed == [false; 2]
                        && padding == 0
                        && step == 1;
                    run(case, tall);
                }
            }
        }
    }
}
