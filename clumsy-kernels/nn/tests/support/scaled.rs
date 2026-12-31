//! The CPU and both native loaders bind the same encoded views. Exact binary
//! fractions keep instruction-internal error separate from scale addressing.
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    F8E4M3FN,
    F8E5M2,
    F16,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::gemm::{
    Fp8Scales,
    GemmArgs,
    ScaledFp8,
    ScaledFp8Args,
};

pub trait Runner {
    const LARGE_SIDE: usize;

    fn run<T: MemoryValue, D: MemoryValue>(&mut self, case: &Case<T>, out: &mut [D])
    where
        ScaledFp8Args<T, D>: ScaledFp8;
}

pub struct Case<T> {
    pub a: Box<[T]>,
    pub b: Box<[T]>,
    pub scales: Box<[f32]>,
    pub axes: [u64; 6],
    shape: [usize; 3],
    strides: [[u32; 2]; 2],
    offsets: [usize; 2],
    columns: [u32; 2],
    rhs_scale: usize,
}

impl<T> Case<T> {
    pub fn bind<D>(
        &self,
        a: *const T,
        b: *const T,
        scales: *const f32,
        axes: *const u64,
        out: *mut D,
    ) -> ScaledFp8Args<T, D> {
        let [m, n, k] = self.shape;
        let len = self.axes[0] * self.axes[1] * (m * n) as u64;
        let read = k != 0 && len != 0;
        let scale = |i: usize, start| Fp8Scales {
            values: Global::new(if read {
                scales.wrapping_add(start)
            } else {
                core::ptr::null()
            }),
            offset: self.offsets[i] as u64,
            columns: self.columns[i],
        };
        ScaledFp8Args {
            gemm: GemmArgs {
                lhs: Global::new(if read {
                    a.wrapping_add(self.offsets[0])
                } else {
                    core::ptr::null()
                }),
                rhs: Global::new(if read {
                    b.wrapping_add(self.offsets[1])
                } else {
                    core::ptr::null()
                }),
                axes: Global::new(if read { axes } else { core::ptr::null() }),
                output: Global::new_mut(out.wrapping_add(1)),
                len,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                batch_rank: if self.axes[..2] == [1, 1] { 0 } else { 2 },
                lhs_strides: self.strides[0],
                rhs_strides: self.strides[1],
            },
            lhs: scale(0, 0),
            rhs: scale(1, self.rhs_scale),
        }
    }
}

fn check_entry<T: MemoryValue, D: MemoryValue + PartialEq + core::fmt::Debug, R: Runner>(
    runner: &mut R,
    encode: fn(f32) -> T,
    e4: bool,
) where
    ScaledFp8Args<T, D>: ScaledFp8,
    f32: CastImpl<D>,
{
    let mut check = |case: Case<T>, expected: &[f32]| {
        let guard = (-777f32).conv::<D>();
        let mut out = vec![guard; expected.len() + 2];
        runner.run(&case, &mut out);
        assert_eq!([out[0], out[expected.len() + 1]], [guard; 2]);
        for (i, &x) in expected.iter().enumerate() {
            assert_eq!(
                out[i + 1],
                x.conv::<D>(),
                "{} {:?} grid {:?}, cell {i}",
                core::any::type_name::<(T, D)>(),
                case.shape,
                case.columns
            );
        }
    };

    // Unaligned and stepped tensorwide A and B, opposite batch broadcasts.
    // Full-row scales cross M32. The block view starts partway through an
    // original scale cell on N and one group into a non-multiple-of-128 K row.
    for (shape, columns) in [
        ([33, 35, 65], [0, 0]),
        ([33, 3, 63], [63, 0]),
        ([3, 35, 259], [263, 391]),
        ([3, 5, 0], [0, 0]),
        ([0, 5, 1], [0, 0]),
    ] {
        let [m, n, k] = shape;
        let row = columns[0] != 0;
        let block = columns[1] != 0;
        if row && !e4 {
            continue;
        }
        let (ap, ak, a0) = if row {
            (columns[0], 1, columns[0])
        } else {
            (2 * k + 1, 2, 1)
        };
        let (bk, bp, b0) = if block {
            (1, columns[1], 126 * columns[1] + 128)
        } else {
            (2 * n + 1, 2, 3)
        };
        let ab = m * ap;
        let bb = if block { 128 * bp } else { k * bk };
        let mut a = vec![encode(7.); a0 + 2 * ab];
        let mut b = vec![encode(7.); b0 + 2 * bb];
        let left = |r: usize, j: usize| ((r + 3 * j) % 5) as f32 - 2.;
        let right = |c: usize, j: usize| ((c + j / 3) % 7) as f32 - 3.;
        for r in 0..2 * m {
            for j in 0..k {
                a[a0 + r * ap + j * ak] = encode(left(r, j));
            }
        }
        for c in 0..2 * n {
            for j in 0..k {
                b[b0 + (c / n) * bb + (c % n) * bp + j * bk] = encode(right(c, j));
            }
        }
        let ls = |i: usize| {
            if block {
                (i + 1) as f32 / 16.
            } else if row {
                i as f32 % 13. / 8.
            } else {
                0.375
            }
        };
        let rs = |i: usize| (i + 3) as f32 / 8.;
        let rhs_scale = if block {
            (2 * m + 1) * 3
        } else if row {
            2 * m + 1
        } else {
            1
        };
        let scales = (0..rhs_scale)
            .map(ls)
            .chain((0..if block { 12 } else { 1 }).map(rs))
            .collect();
        let mut expected = Vec::new();
        for batch in 0..4 {
            for i in 0..m {
                let r = batch / 2 * m + i;
                for col in 0..n {
                    let c = batch % 2 * n + col;
                    let mut total = 0.;
                    for g in 0..k.div_ceil(128) {
                        let raw: f32 = (g * 128..k.min((g + 1) * 128)).map(|j| left(r, j) * right(c, j)).sum();
                        let l = if block {
                            (1 + r) * 3 + g
                        } else if row {
                            1 + r
                        } else {
                            0
                        };
                        let w = if block {
                            (batch % 2 + (126 + col) / 128) * 4 + 1 + g
                        } else {
                            0
                        };
                        total += (raw * ls(l)) * rs(w);
                    }
                    expected.push(total);
                }
            }
        }
        check(
            Case {
                a: a.into(),
                b: b.into(),
                scales,
                axes: [2, 2, ab as u64, 0, 0, bb as u64],
                shape,
                strides: [[ap as u32, ak as u32], [bk as u32, bp as u32]],
                offsets: [a0, b0],
                columns: columns.map(|v| v as u32),
                rhs_scale,
            },
            &expected,
        );
    }

    // Staged and direct BT, row-major B, and the largest BT tile. Shift
    // the physical grid by a row on A and 127 columns on B. The direct
    // wave has one last K32 after the complete K128 groups.
    for (m, n, k, bt) in [
        (17, 32, 64usize, true),
        (17, 144, 544, true),
        (64, 64, 32, false),
        (R::LARGE_SIDE, R::LARGE_SIDE, 256, true),
    ] {
        let block = e4 && bt;
        let groups = if block { k.div_ceil(128) } else { 1 };
        let lhs = if e4 { (m + 1) * groups } else { 1 };
        let rhs = if block { (n + 127).div_ceil(128) * groups } else { 1 };
        let scale = |i: usize| ((i % 7 + 1) as f32) / 8.;
        let mut expected = Vec::with_capacity(m * n);
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.;
                for g in 0..groups {
                    let a = if e4 { (r + 1) * groups + g } else { 0 };
                    let b = if block { c.div_ceil(128) * groups + g } else { 0 };
                    let terms = if block { (k - 128 * g).min(128) } else { k };
                    sum += terms as f32 * scale(a) * scale(lhs + b);
                }
                expected.push(sum);
            }
        }
        let k32 = k as u32;
        let start = if block { 127 * k } else { 0 };
        check(
            Case {
                a: vec![encode(1.); (m + 1) * k].into(),
                b: vec![encode(1.); start + n * k].into(),
                scales: (0..lhs + rhs).map(scale).collect(),
                axes: [1, 1, 0, 0, 0, 0],
                shape: [m, n, k],
                strides: [[k32, 1], if bt { [1, k32] } else { [n as u32, 1] }],
                offsets: [k, start],
                columns: [if e4 { k32 } else { 0 }, if block { k32 } else { 0 }],
                rhs_scale: lhs,
            },
            &expected,
        );
    }

    // The second K32 contributes 3/4 ULP to the first partial. Carrying a
    // sum through individual products or adding K16 halves would lose it.
    // Scaling at K128 instead of the end would overflow (2^17 * 2^111).
    let mut a = vec![encode(64.); 160];
    let mut b = a.clone();
    a[32..64].fill(encode(1. / 64.));
    b[32..64].fill(encode(3. / 128.));
    a[64..128].fill(encode(0.));
    a[128..].fill(encode(-64.));
    let dot = |a: Vec<T>, b: Vec<T>, scales: Vec<f32>| Case {
        shape: [1, 1, a.len()],
        strides: [[a.len() as u32, 1], [1, 1]],
        offsets: [0; 2],
        columns: [0; 2],
        axes: [1, 1, 0, 0, 0, 0],
        rhs_scale: 1,
        a: a.into(),
        b: b.into(),
        scales: scales.into(),
    };
    let large = 2f32.powi(111);
    // Check independent K32 dots across CUDA K64 copies and across the
    // direct worker's K128 bursts, including its masked third row tile.
    for (m, n, k) in [(64, 64, 192), (42, 16, 1056)] {
        let padded = |row: &[T], count| {
            let mut codes = row.to_vec();
            codes.resize(k, encode(0.));
            codes.repeat(count).into_boxed_slice()
        };
        check(
            Case {
                shape: [m, n, k],
                strides: [[k as u32, 1], [1, k as u32]],
                a: padded(&a, m),
                b: padded(&b, n),
                offsets: [0; 2],
                columns: [0; 2],
                axes: [1, 1, 0, 0, 0, 0],
                rhs_scale: 1,
                scales: Box::new([large, large.recip()]),
            },
            &vec![1. / 64.; m * n],
        );
    }
    check(dot(a, b, vec![large, large.recip()]), &[1. / 64.]);
    if e4 {
        // Scaling any earlier than K128 overflows before the fourth K32
        // cancels the first. Only the single tail term should survive.
        let mut a = vec![encode(0.); 129];
        a[0] = encode(2.);
        a[96] = encode(-2.);
        a[128] = encode(3.);
        let mut block = dot(a, vec![encode(2.); 129], vec![1e38, 0.5, 1., 1.5]);
        block.columns = [129; 2];
        block.strides[1] = [1, 129];
        block.rhs_scale = 2;
        check(block, &[4.5]);
    }
    // Multiplying the scales first would overflow. Swapping the scales in
    // the second dot would instead hide the required intermediate overflow.
    for (code, l, r) in [(1. / 64., 1e20, 1e20), (2., 1e38, 2e-38)] {
        check(
            dot(vec![encode(code)], vec![encode(code)], vec![l, r]),
            &[((code * code) * l) * r],
        );
    }
}

pub fn check(runner: &mut impl Runner) {
    macro_rules! outputs {
        ($($d:ty),+) => {$(
            check_entry::<F8E4M3FN, $d, _>(runner, F8E4M3FN::from_f32_saturating, true);
            check_entry::<F8E5M2, $d, _>(runner, F8E5M2::from_f32_saturating, false);
        )+};
    }
    outputs!(f32, F16, BF16);
}
