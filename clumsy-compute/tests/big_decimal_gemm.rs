use clumsy_compute::{
    BigDecimal,
    BigInteger,
    nn::tile::{
        Decimal,
        Epilogue,
        Position,
        Tile,
    },
};
#[path = "support/big_decimal_gemm_fixtures.rs"]
mod fixtures;

const CELL: Position = Position {
    batch: 0,
    row: 0,
    col: 0,
    rows: 1,
    cols: 1,
    item: 0,
};

fn reference<const N: usize, const A: usize>() {
    let f = fixtures::fixture::<N, A>();
    for (row, (expected, label)) in f.expected.iter().zip(f.labels).enumerate() {
        let mut sum = Decimal::<N, A>::zero();
        for k in 0..f.k {
            let at = row * f.k + k;
            // SAFETY: both fixture planes have one contiguous K-vector per case.
            unsafe { Decimal::<N, A>::step::<1, 1>(0, &mut sum, f.lhs.as_ptr(), f.rhs.as_ptr(), at, at) };
        }
        let [actual] = Decimal::<N, A>.apply(sum, CELL);
        assert_eq!(actual.coefficient(), expected.coefficient(), "{label}");
        assert_eq!(actual.scale(), expected.scale(), "{label}");
    }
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
#[should_panic(expected = "decimal GEMM result out of range")]
fn final_scale_must_fit_storage() {
    let outside = BigDecimal::from_parts(BigInteger::ONE, i64::from(i32::MAX) + 1);
    Decimal::<3, 9>.apply(outside, CELL);
}
