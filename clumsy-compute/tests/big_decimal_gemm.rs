use clumsy_compute::{
    BigDecimal,
    BigInteger,
    DecimalError,
    memory::{
        Global,
        ReadWrite,
    },
    nn::gemm::Dense,
};
#[path = "support/big_decimal_gemm_fixtures.rs"]
mod fixtures;

struct Batch<const N: usize> {
    lhs: *const BigDecimal<N>,
    rhs: *const BigDecimal<N>,
    output: *mut BigDecimal<N>,
    k: usize,
    axes: [u64; 3],
}
impl<const N: usize> Dense<BigDecimal<N>> for Batch<N> {
    type Dim = u64;
    type LhsMemory = Global<BigDecimal<N>>;
    type RhsMemory = Global<BigDecimal<N>>;
    type OutputMemory = Global<BigDecimal<N>, ReadWrite>;
    type AxesMemory = Global<u64>;
    fn lhs(&self) -> Self::LhsMemory {
        Global::new(self.lhs)
    }
    fn rhs(&self) -> Self::RhsMemory {
        Global::new(self.rhs)
    }
    fn output(&self) -> Self::OutputMemory {
        Global::new_mut(self.output)
    }
    fn len(&self) -> u64 {
        self.axes[0]
    }
    fn m(&self) -> u64 {
        1
    }
    fn n(&self) -> u64 {
        1
    }
    fn k(&self) -> u64 {
        self.k as u64
    }
    fn lhs_strides(&self) -> [u64; 2] {
        [self.k as u64, 1]
    }
    fn rhs_strides(&self) -> [u64; 2] {
        [1, 1]
    }
    fn axes(&self) -> Self::AxesMemory {
        Global::new(self.axes.as_ptr())
    }
    fn batch_rank(&self) -> u64 {
        1
    }
}
fn reference<const N: usize, const A: usize>() {
    let f = fixtures::fixture::<N, A>();
    let mut output = vec![BigDecimal::<N>::ONE; f.expected.len()];
    let args = Batch {
        lhs: f.lhs.as_ptr(),
        rhs: f.rhs.as_ptr(),
        output: output.as_mut_ptr(),
        k: f.k,
        axes: [f.expected.len() as u64, f.k as u64, f.k as u64],
    };
    unsafe {
        clumsy_compute::nn::gemm::decimal::map::<N, A>(&args);
    }
    for ((actual, expected), label) in output.iter().zip(f.expected).zip(f.labels) {
        assert_eq!(actual.coefficient(), expected.coefficient(), "{label}");
        assert_eq!(actual.scale(), expected.scale(), "{label}");
    }
}
fn finish<const N: usize, const A: usize>() {
    let source = BigDecimal::<N>::from_parts(BigInteger::NEG_ONE, 17);
    let (coefficient, scale) = unsafe { BigDecimal::<N>::load_widened_parts::<A>(&source as *const _) };
    assert_eq!(coefficient, BigInteger::<A>::NEG_ONE);
    assert_eq!(scale, 17);
    let value = BigDecimal::<A, i64>::from_parts(BigInteger::ONE, i64::from(i32::MIN) - 1);
    let result = value.round_then_narrow::<N>().unwrap();
    assert_eq!(result.coefficient(), BigInteger::<N>::TEN);
    assert_eq!(result.scale(), i32::MIN);
    let value = BigDecimal::<A, i64>::from_parts(BigInteger::ONE, i64::from(i32::MAX));
    assert_eq!(
        value.round_then_narrow::<N>().unwrap(),
        BigDecimal::<N>::from_parts(BigInteger::ONE, i32::MAX)
    );
    let value = BigDecimal::<A, i64>::from_parts(BigInteger::ONE, i64::from(i32::MAX) + 1);
    assert_eq!(value.round_then_narrow::<N>(), Err(DecimalError::ScaleOverflow));
    let value = BigDecimal::<A, i64>::from_parts(
        BigInteger::ONE,
        i64::from(i32::MIN) - i64::from(BigDecimal::<N>::max_precision()),
    );
    assert_eq!(value.round_then_narrow::<N>(), Err(DecimalError::ScaleOverflow));
    // Further below the floor than the work coefficient can restore zeros for.
    let value = BigDecimal::<A, i64>::from_parts(BigInteger::ONE, i64::from(i32::MIN) - 1_000_000);
    assert_eq!(value.round_then_narrow::<N>(), Err(DecimalError::ScaleOverflow));
}
#[test]
fn narrowing_preserves_the_order_of_fit_and_rounding() {
    let wide = BigDecimal::<2, i64>::from_parts(BigInteger::from(10_000_000_001i64), 0);
    let context = BigDecimal::<1>::default_context();
    assert_eq!(
        wide.narrow_then_round::<1>(&context),
        Err(DecimalError::CoefficientOverflow)
    );
    assert_eq!(
        wide.round_then_narrow::<1>().unwrap(),
        BigDecimal::from_parts(BigInteger::ONE, -10)
    );
}
#[test]
fn decimal128_reference() {
    reference::<3, 9>();
}
#[test]
fn decimal512_reference() {
    reference::<15, 33>();
}
#[test]
fn decimal128_storage_boundaries() {
    finish::<3, 9>();
}
#[test]
fn decimal512_storage_boundaries() {
    finish::<15, 33>();
}
