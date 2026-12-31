use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Complex,
};

macro_rules! width {
    ($name:ident, $limbs:literal, $precision:literal, $sqrt_two:literal) => {
        #[test]
        fn $name() {
            type D = BigDecimal<$limbs>;
            type I = BigInteger<$limbs>;
            let z = Complex::<D>::new;
            let value = D::from_parts;
            let one = z(D::ONE, D::ZERO);
            let diagonal = z(D::ONE, D::ONE);
            // Python Decimal(2).sqrt() with the corresponding context precision.
            assert_eq!(diagonal.abs(), $sqrt_two.parse::<D>().unwrap());
            assert_eq!(diagonal.abs_squared(), D::TWO);

            // Both the norm and numerator products are outside the stored scale range.
            for scale in [i32::MIN, i32::MAX] {
                let unit = value(I::ONE, scale);
                let w = z(value(I::from(3), scale), value(I::from(4), scale));
                assert_eq!(w.abs(), value(I::from(5), scale));
                assert_eq!(w / z(unit, unit), z(value(I::from(35), 1), value(I::from(5), 1)));
            }
            let tiny = value(I::ONE, i32::MAX);
            let huge = value(I::ONE, i32::MIN);
            let extremes = z(huge, tiny);
            assert_eq!(extremes.abs(), huge);
            assert_eq!(extremes / extremes, one);
            assert_eq!(extremes / one, extremes);

            let k = $precision - 1;
            let t = (0..k).fold(I::ONE, |x, _| x * I::TEN);
            // A raw component at the exact halfway point rounds down. Even
            // the smallest nonzero imaginary part puts its magnitude above it.
            let half = value(t * I::TEN + I::from(5), k + 1);
            assert_eq!(z(half, D::ZERO).abs(), D::ONE);
            assert_eq!(z(half, tiny).abs(), value(t + I::ONE, k));

            // With t=10^k the real dot product is (t+1)(t-1)-t² = -1.
            // The quotient is (-1 + 2it²)/(2t²-2t+1); the first two
            // terms of 1/(1-1/t+1/(2t²)) give all p significant digits.
            let lhs = z(value(t + I::ONE, 0), value(t, 0));
            let rhs = z(value(t - I::ONE, 0), value(t, 0));
            assert_eq!(lhs * rhs, z(D::NEG_ONE, value(I::TWO, -2 * k)));
            assert_eq!(
                lhs / rhs.conj(),
                z(value(I::from(-5) * (t + I::ONE), 3 * k + 1), value(t + I::ONE, k))
            );
        }
    };
}
width!(decimal128, 3, 28, "1.414213562373095048801688724");
width!(
    decimal512,
    15,
    144,
    "1.41421356237309504880168872420969807856967187537694807317667973799073247846210703885038753432764157273501384623091229702492483605585073721264412"
);
