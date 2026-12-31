#![cfg(feature = "bigdecimal")]
//! CPU decimal entries over the same strided packet as binary GEMM.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    launch::LaunchError,
    memory::Global,
};
use clumsy_kernels_nn::gemm::{
    GemmArgs,
    clumsy_gemm_decimal128,
    clumsy_gemm_decimal512,
};

type Dispatch<const N: usize> = unsafe fn(GemmArgs<BigDecimal<N>>) -> Result<(), LaunchError>;

fn broadcast<const N: usize>(dispatch: Dispatch<N>) {
    let int = |x: i32| BigDecimal::<N>::from_parts(BigInteger::from(x), 0);
    // A [2,1,3,3] and transposed B [1,2,3,3], both stepped by two.
    // Row r is [1,r,-1]; column c is [c,2,3]. Both axes end mid-tile.
    let mut lhs = [int(99); 36];
    let mut rhs = [int(99); 36];
    for i in 0..6 {
        let base = 6 * i;
        lhs[base] = int(1);
        lhs[base + 2] = int(i as i32);
        lhs[base + 4] = int(-1);
        rhs[base] = int(i as i32);
        rhs[base + 2] = int(2);
        rhs[base + 4] = int(3);
    }
    let axes = [2, 2, 18, 0, 0, 18];
    let mut out = [int(99); 38];
    let args = GemmArgs {
        lhs: Global::new(lhs.as_ptr()),
        rhs: Global::new(rhs.as_ptr()),
        output: Global::new_mut(out[1..].as_mut_ptr()),
        axes: Global::new(axes.as_ptr()),
        len: 36,
        m: 3,
        n: 3,
        k: 3,
        batch_rank: 2,
        lhs_strides: [6, 2],
        rhs_strides: [2, 6],
    };
    // SAFETY: the planes address the initialized rows/columns above; output
    // covers four dense 3×3 matrices between guards.
    unsafe { dispatch(args) }.unwrap();
    for (i, &actual) in out[1..37].iter().enumerate() {
        let r = i / 18 * 3 + i / 3 % 3;
        let c = i / 9 % 2 * 3 + i % 3;
        assert_eq!(actual, int((c + 2 * r) as i32 - 3), "row {r}, column {c}");
    }
    assert_eq!([out[0], out[37]], [int(99); 2]);
}

fn accumulation<const N: usize>(dispatch: Dispatch<N>) {
    let unit = |scale| BigDecimal::<N>::from_parts(BigInteger::ONE, scale);
    let one = unit(0);
    let large = unit(-(BigDecimal::<N>::max_precision() as i32 + 1));
    let mut out = [BigDecimal::ZERO; 5];
    let axes = [5, 3, 3];
    let (lo, hi) = (unit(i32::MIN), unit(i32::MAX));
    let lhs = [
        [lo, -lo, one],
        [hi, -hi, one],
        [lo, one, -one],
        [large, one, -large],
        [unit(-1000), one, -unit(-1000)],
    ];
    let rhs = [[lo, lo, one], [hi, hi, one], [unit(-1), one, one], [one; 3], [one; 3]];
    let args = GemmArgs {
        lhs: Global::new(lhs.as_flattened().as_ptr()),
        rhs: Global::new(rhs.as_flattened().as_ptr()),
        output: Global::new_mut(out.as_mut_ptr()),
        axes: Global::new(axes.as_ptr()),
        len: 5,
        m: 1,
        n: 1,
        k: 3,
        batch_rank: 1,
        lhs_strides: [3, 1],
        rhs_strides: [1, 1],
    };
    // SAFETY: one pair of three-term inputs per scalar output.
    unsafe { dispatch(args) }.unwrap();
    assert_eq!(&out[..2], &[one; 2]); // Both product scales are outside i32.
    assert_eq!(out[2].coefficient(), BigInteger::TEN);
    assert_eq!(out[2].scale(), i32::MIN);
    // Keep the unit beyond storage precision, but not beyond working precision.
    assert_eq!(out[3], one);
    assert_eq!(out[4], BigDecimal::ZERO);
}

fn empty<const N: usize>(dispatch: Dispatch<N>) {
    let mut out = [BigDecimal::ONE; 6];
    let args = GemmArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(out.as_mut_ptr()),
        axes: Global::new(core::ptr::null()),
        len: 6,
        m: 3,
        n: 2,
        k: 0,
        batch_rank: 1,
        lhs_strides: [u32::MAX; 2],
        rhs_strides: [u32::MAX; 2],
    };
    // SAFETY: K=0 needs only output. Incomplete matrices are rejected and
    // empty output is skipped before any pointer access.
    unsafe {
        dispatch(args).unwrap();
        assert!(matches!(
            dispatch(GemmArgs { len: 5, ..args }),
            Err(LaunchError::InvalidWork(_))
        ));
        dispatch(GemmArgs {
            output: Global::new_mut(core::ptr::null_mut()),
            len: 0,
            k: 1,
            ..args
        })
        .unwrap();
    }
    assert_eq!(out, [BigDecimal::ZERO; 6]);
}

#[test]
fn decimal128() {
    broadcast(clumsy_gemm_decimal128::dispatch_checked);
    accumulation(clumsy_gemm_decimal128::dispatch_checked);
    empty(clumsy_gemm_decimal128::dispatch_checked);
}

#[test]
fn decimal512() {
    broadcast(clumsy_gemm_decimal512::dispatch_checked);
    accumulation(clumsy_gemm_decimal512::dispatch_checked);
    empty(clumsy_gemm_decimal512::dispatch_checked);
}
