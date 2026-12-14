use crate::PreparedReduce;
use alloc::vec;
use clumsy_compute::DynLayout;

#[test]
fn affine_fold_keeps_original_rounding() {
    macro_rules! check {
        ($ty:ty) => {{
            // Every lane sees [large, 1, -large, 3] repeatedly. Its left fold
            // ends at 3; reassociating into independent accumulators would
            // retain a different number of the small terms.
            for cols in [128usize, 16_383, 16_384] {
                for stride in [1usize, 3] {
                    let row_stride = cols * stride + 7;
                    let origin = 5;
                    let mut source = vec![19.25 as $ty; origin + 3 * row_stride].into_boxed_slice();
                    for head in 0..3 {
                        let scale = (head + 1) as $ty;
                        for col in 0..cols {
                            let value = match (col / 32) % 4 {
                                0 => 1e20 as $ty,
                                1 => 1. as $ty,
                                2 => -1e20 as $ty,
                                _ => 3. as $ty,
                            };
                            source[origin + head * row_stride + col * stride] = value * scale;
                        }
                    }
                    let layout = DynLayout::strided(&[3, cols], &[row_stride, stride]).unwrap();
                    let prepared = PreparedReduce::new(&layout, &[3, 1]).unwrap();
                    let mut output = [19.25 as $ty; 7];
                    // SAFETY: the prepared strides select initialized source
                    // elements; three output slots are disjoint and guarded.
                    unsafe {
                        prepared
                            .bind(source.as_ptr().add(origin), output.as_mut_ptr().add(2))
                            .dispatch();
                    }
                    let total = if cols == 16_383 { 93. as $ty } else { 96. as $ty };
                    let expected = [
                        19.25 as $ty,
                        19.25 as $ty,
                        total,
                        total * 2.,
                        total * 3.,
                        19.25 as $ty,
                        19.25 as $ty,
                    ];
                    assert_eq!(output.map(<$ty>::to_bits), expected.map(<$ty>::to_bits));
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
}
