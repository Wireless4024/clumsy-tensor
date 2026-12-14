use clumsy_compute::ops::{
    Add,
    BinaryOp,
    Div,
};
use clumsy_kernels_binary::{
    arguments::{
        BinaryArgs,
        BinaryEntry,
        BinaryKernel,
    },
    exports::*,
};

fn offset(mut index: usize, dims: &[u32], strides: &[u32]) -> usize {
    let mut at = 0;
    for axis in (0..dims.len()).rev() {
        at += (index % dims[axis] as usize) * strides[axis] as usize;
        index /= dims[axis] as usize;
    }
    at
}

#[test]
fn selected_inline_entries_use_host_prepared_axes() {
    let cases: &[(&[u32], &[u32], &[u32])] = &[
        (&[], &[], &[]),
        (&[257], &[2], &[0]),
        (&[0, 3], &[3, 1], &[0, 2]),
        (&[2, 257], &[257, 1], &[515, 2]),
        (&[2, 3, 5], &[1, 13, 2], &[0, 1, 9]),
        (&[2, 2, 2, 2, 2, 3], &[100, 40, 15, 6, 3, 1], &[0, 1, 2, 4, 8, 16]),
    ];
    macro_rules! dtype {
        ($ty:ty,$add:ident,$div:ident) => {{
            for &(dims, sa, sb) in cases {
                let len = dims.iter().map(|&d| d as usize).product::<usize>();
                let span = |strides: &[u32]| {
                    if len == 0 {
                        0
                    } else {
                        1 + dims
                            .iter()
                            .zip(strides)
                            .map(|(&d, &s)| (d as usize - 1) * s as usize)
                            .sum::<usize>()
                    }
                };
                let a: Vec<$ty> = (0..span(sa)).map(|i| ((i % 41) as $ty - 20.) * 0.25).collect();
                let b: Vec<$ty> = (0..span(sb)).map(|i| (i % 29 + 1) as $ty * 0.125).collect();
                macro_rules! operation {
                    ($op:expr,$entry:ident) => {{
                        let op = $op;
                        let guard = -12345.;
                        let mut output = vec![guard; len + 6];
                        let args = BinaryArgs::new(
                            a.as_ptr(),
                            b.as_ptr(),
                            output.as_mut_ptr().wrapping_add(3),
                            len,
                        )
                        .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                            dims,
                            [sa, sb],
                            clumsy_compute::element::packet::Dividers::Count,
                        ))
                        .with_parameter(op);
                        assert_eq!(args.len, len as u64);
                        assert_eq!($entry::TYPED.parameter_size(), size_of_val(&args));
                        assert!($entry::TYPED.name().ends_with("_inline_strided"));
                        if len != 0 && !dims.is_empty() {
                            assert_eq!(args.kernel().name(), $entry::TYPED.name());
                        }
                        unsafe {
                            args.kernel().dispatch(args);
                        }
                        for i in 0..len {
                            let expected = op.scalar(a[offset(i, dims, sa)], b[offset(i, dims, sb)]);
                            assert_eq!(
                                output[i + 3].to_bits(),
                                expected.to_bits(),
                                "{} {:?} {i}",
                                stringify!($entry),
                                dims
                            );
                        }
                        assert!(
                            output[..3]
                                .iter()
                                .chain(&output[len + 3..])
                                .all(|&value| value == guard)
                        );
                    }};
                }
                operation!(Add, $add);
                operation!(Div::default(), $div);
            }
            assert_eq!(<Add as BinaryKernel<$ty>>::KERNELS.len(), 3);
            let generic = BinaryArgs::<$ty, $ty>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 4)
                .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                    &[2, 2],
                    [&[2, 1], &[0, 1]],
                    clumsy_compute::element::packet::Dividers::Count,
                ))
                .with_parameter(Add);
            assert_eq!(generic.entry(), BinaryEntry::InlineStrided);
        }};
    }
    dtype!(f32, clumsy_add_f32_inline_strided, clumsy_div_f32_inline_strided);
    dtype!(f64, clumsy_add_f64_inline_strided, clumsy_div_f64_inline_strided);
}
