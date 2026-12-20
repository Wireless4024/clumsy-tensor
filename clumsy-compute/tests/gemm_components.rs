//! CPU-testable GEMM numerical and register-building blocks, independent of
//! clumsy-kernels-nn ABI, kernel export metadata, and device compilation.
use clumsy_compute::{
    FusedMulAdd,
    memory::{
        Global,
        ReadWrite,
    },
    nn::gemm::{
        Dense,
        fragment::Fragment4,
        reference,
    },
};

struct Matrix<'a> {
    a: &'a [f32],
    b: &'a [f32],
    /// `m * n` elements that only the worker touches while it runs.
    c: *mut f32,
    m: u64,
    n: u64,
    k: u64,
    /// B is stored as `[N, K]` instead of `[K, N]`.
    b_transposed: bool,
}
impl Dense<f32> for Matrix<'_> {
    type Dim = u64;
    type LhsMemory = Global<f32>;
    type RhsMemory = Global<f32>;
    type OutputMemory = Global<f32, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Global<f32> {
        Global::new(self.a.as_ptr())
    }
    fn rhs(&self) -> Global<f32> {
        Global::new(self.b.as_ptr())
    }
    fn output(&self) -> Global<f32, ReadWrite> {
        Global::new_mut(self.c)
    }
    fn len(&self) -> u64 {
        self.m * self.n
    }
    fn m(&self) -> u64 {
        self.m
    }
    fn n(&self) -> u64 {
        self.n
    }
    fn k(&self) -> u64 {
        self.k
    }
    fn lhs_strides(&self) -> [u64; 2] {
        [self.k, 1]
    }
    fn rhs_strides(&self) -> [u64; 2] {
        if self.b_transposed { [1, self.k] } else { [self.n, 1] }
    }
    fn axes(&self) -> Global<u64> {
        Global::new(core::ptr::null())
    }
    fn batch_rank(&self) -> u64 {
        0
    }
}

#[test]
fn reference_dense_f32_and_empty_k() {
    let a = [1., -2., 3., 4., 5., 6., -7., 8.];
    let b = [2., 1., -1., 4., 3., -2., 6., -3., 0., 5., 1., 7.];
    let mut c = [f32::NAN; 6];
    let matrix = Matrix {
        a: &a,
        b: &b,
        c: c.as_mut_ptr(),
        m: 2,
        n: 3,
        k: 4,
        b_transposed: false,
    };
    unsafe {
        reference::map(&matrix);
    }
    for row in 0..2 {
        for col in 0..3 {
            let mut expected = 0f32;
            for p in 0..4 {
                expected = FusedMulAdd::mul_add(a[row * 4 + p], b[p * 3 + col], expected);
            }
            assert_eq!(c[row * 3 + col].to_bits(), expected.to_bits());
        }
    }
    let mut zeros = [f32::NAN; 6];
    let no_product = Matrix {
        a: &[],
        b: &[],
        c: zeros.as_mut_ptr(),
        m: 2,
        n: 3,
        k: 0,
        b_transposed: false,
    };
    unsafe {
        reference::map(&no_product);
    }
    assert!(zeros.iter().all(|&x| x.to_bits() == 0));
    unsafe {
        reference::map_with_epilogue(&no_product, |column, product| product + [1., 2., 3.][column]);
    }
    assert_eq!(zeros, [1., 2., 3., 1., 2., 3.]);
}

/// `len` values in [-0.5, 0.5) that start `shift` elements past a 16-byte boundary. They carry
/// up to 24 significant bits and do not repeat along the index, so products round and a
/// misplaced element changes a result.
fn operand(len: usize, shift: usize, seed: u32) -> (Vec<f32>, usize) {
    let mut storage = vec![0f32; len + 4];
    let start = storage.as_ptr().align_offset(16) + shift;
    for (i, slot) in storage[start..start + len].iter_mut().enumerate() {
        let word = (i as u32 ^ seed).wrapping_mul(2_654_435_761) >> 8;
        *slot = word as f32 / 16_777_216. - 0.5;
    }
    (storage, start)
}

/// The tiled ALU worker against the scalar fused contraction in K order: full and partial tiles
/// in every dimension, fewer rows than one tile, K a multiple of four on and off a 16-byte
/// boundary (packed and scalar loads), and B stored as `[N, K]`.
#[test]
fn tiled_alu_worker_matches_the_scalar_contraction() {
    use clumsy_compute::nn::gemm::{
        alu,
        arithmetic::Widen,
    };
    #[repr(align(16))]
    struct Aligned([f32; alu::shared_elements::<f32>()]);
    for (m, n, k, shift, b_transposed) in [
        (64, 128, 16, 0, false),
        (65, 131, 17, 0, false),
        (65, 132, 20, 0, false),
        (65, 132, 20, 1, false),
        (3, 132, 17, 0, false),
        (64, 128, 16, 0, true),
        (65, 131, 17, 0, true),
        (65, 132, 20, 0, true),
        (65, 132, 20, 1, true),
    ] {
        let (a, a_start) = operand(m * k, shift, 0x5bd1_e995);
        let (b, b_start) = operand(k * n, shift, 0x1b87_3593);
        let (a, b) = (&a[a_start..a_start + m * k], &b[b_start..b_start + k * n]);
        let mut c = vec![31f32; m * n + 2];
        let mut shared = Aligned([0.; alu::shared_elements::<f32>()]);
        let matrix = Matrix {
            a,
            b,
            c: c[1..=m * n].as_mut_ptr(),
            m: m as u64,
            n: n as u64,
            k: k as u64,
            b_transposed,
        };
        let scratch = Global::new_mut(shared.0.as_mut_ptr());
        if b_transposed {
            assert!(alu::tiled::<true, _>(&matrix));
            unsafe {
                alu::run::<Widen<f32, f32>, _, true>(&matrix, scratch);
            }
        } else {
            assert!(alu::tiled::<false, _>(&matrix));
            unsafe {
                alu::run::<Widen<f32, f32>, _, false>(&matrix, scratch);
            }
        }
        assert_eq!([c[0], c[m * n + 1]], [31.; 2], "{m}x{n}x{k} wrote outside its output");
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0f32;
                for p in 0..k {
                    let rhs = if b_transposed { b[col * k + p] } else { b[p * n + col] };
                    expected = a[row * k + p].mul_add(rhs, expected);
                }
                assert_eq!(
                    c[1 + row * n + col].to_bits(),
                    expected.to_bits(),
                    "{m}x{n}x{k} shift={shift} transposed={b_transposed} ({row},{col})"
                );
            }
        }
    }
}

#[test]
fn split_k_worker_writes_each_partial_plane_in_k_order() {
    use clumsy_compute::{
        memory::CpuScratch,
        nn::gemm::splitk::{
            AWORDS,
            BWORDS,
            SplitKArgs,
            partition_64x128,
        },
    };
    const M: usize = 64;
    const N: usize = 128;
    const K: usize = 64;
    const P: usize = 2;
    let (a, i) = operand(M * K, 0, 11);
    let (b, j) = operand(K * N, 0, 19);
    let (a, b) = (&a[i..i + M * K], &b[j..j + K * N]);
    const GUARD: u32 = 0x7fc0_abcd;
    let mut partials = vec![f32::from_bits(GUARD); P * M * N + 8];
    let start = 1 + partials[1..].as_ptr().align_offset(16);
    let out = &mut partials[start..start + P * M * N];
    let args = SplitKArgs {
        lhs: Global::new(a.as_ptr()),
        rhs: Global::new(b.as_ptr()),
        partial: Global::new_mut(out.as_mut_ptr()),
        m: M as u64,
        n: N as u64,
        k: K as u64,
        partitions: P as u64,
    };
    let mut stage = CpuScratch::<u32, BWORDS>::uninit();
    let mut transpose = CpuScratch::<f32, AWORDS>::uninit();
    // Complete, disjoint aligned tiles; each partition consumes two 16-wide panels.
    unsafe { partition_64x128(args, stage.view_mut(), transpose.view_mut()) };
    for part in 0..P {
        for r in 0..M {
            for c in 0..N {
                let want =
                    (part * (K / P)..(part + 1) * (K / P)).fold(0f32, |v, k| a[r * K + k].mul_add(b[k * N + c], v));
                assert_eq!(out[(part * M + r) * N + c].to_bits(), want.to_bits());
            }
        }
    }
    for guard in partials[..start].iter().chain(&partials[start + P * M * N..]) {
        assert_eq!(guard.to_bits(), GUARD);
    }
}

#[test]
fn fragment4_register_outer_product_and_epilogue() {
    let mut c = Fragment4::zero();
    let a = [1., 2., 3., 4.];
    let b = [5., 6., 7., 8.];
    let d = [-2., 4., 1., 3.];
    let e = [2., -3., 9., 10.];
    c.step(a, b);
    c.step(d, e);
    let mut out = [f32::NAN; 16];
    unsafe {
        c.write(Global::new_mut(out.as_mut_ptr()), 4, 0, 0);
    }
    for row in 0..4 {
        for col in 0..4 {
            let expected = FusedMulAdd::mul_add(d[row], e[col], FusedMulAdd::mul_add(a[row], b[col], 0f32));
            assert_eq!(out[row * 4 + col].to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn generic_alu_and_mma_tiles_derive_geometry_from_dtype_and_atom() {
    use clumsy_compute::{
        F16,
        mma::Tf32Rna,
        nn::gemm::{
            AluGemm,
            MmaGemm,
        },
    };
    type Small = AluGemm<f32, 8, 2, 16, 32, 8, 2>;
    type SmallHalf = AluGemm<F16, 8, 2, 16, 32, 8, 2>;
    type Direct = AluGemm<f32, 8, 1, 8, 128, 16, 1>;
    type Tf32 = MmaGemm<Tf32Rna, 4, 2, 2, 4, 32, 2>;
    type Tf32Wide = MmaGemm<Tf32Rna, 4, 2, 2, 8, 16, 3>;
    assert_eq!([Small::M, Small::N, Small::K, Small::WORKGROUP_SIZE], [64, 64, 8, 256]);
    assert_eq!(
        [Direct::M, Direct::N, Direct::K, Direct::WORKGROUP_SIZE],
        [64, 128, 16, 256]
    );
    assert_eq!(SmallHalf::M, Small::M);
    assert_eq!(SmallHalf::N, Small::N);
    assert_eq!([Tf32::M, Tf32::N, Tf32::K, Tf32::WORKGROUP_SIZE], [64, 64, 32, 128]);
    assert_eq!([Tf32Wide::M, Tf32Wide::N, Tf32Wide::K], [64, 128, 16]);
    assert_eq!(Tf32::SHARED_BYTES, (64 + 64) * 32 * 2 * size_of::<f32>());
}
