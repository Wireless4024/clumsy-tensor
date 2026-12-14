use clumsy_compute::{
    BF16,
    Cast,
    Division,
    F16,
    ops::{
        Div,
        Policy,
        Rounding,
    },
};
use clumsy_kernels_binary::arguments::{
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
};

#[test]
fn division_has_three_entries_and_selects_the_leaf_by_policy() {
    #[repr(align(64))]
    struct Aligned<T>([T; 17]);
    // Entry identity is independent of the policy; the launch parameter selects the leaf.
    macro_rules! check {
        ($ty:ty,$tag:literal) => {{
            let a = Aligned([3f32.conv::<$ty>(); 17]);
            let b = Aligned([2f32.conv::<$ty>(); 17]);
            let mut output = Aligned([0f32.conv::<$ty>(); 17]);
            for (role, suffix) in BinaryEntry::ALL
                .into_iter()
                .zip(["contiguous", "inline_strided", "strided"])
            {
                let kernel = <Div as BinaryKernel<$ty>>::KERNELS[role as usize];
                assert_eq!(kernel.name(), concat!("clumsy_div_", $tag, "_").to_owned() + suffix);
                assert_eq!(kernel.parameter_size(), 168);
                for (policy, expected) in [
                    (Policy::Full, a.0[0].div_full(b.0[0])),
                    (Policy::Approx, a.0[0].div_approx(b.0[0])),
                ] {
                    let mut args = BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr(), 17)
                        .with_parameter(Div(policy, Rounding::Default));
                    if role == BinaryEntry::InlineStrided {
                        args = args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                            &[17],
                            [&[1], &[1]],
                            clumsy_compute::element::packet::Dividers::Count,
                        ));
                    }
                    unsafe {
                        kernel.dispatch(args);
                    }
                    for value in output.0 {
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                }
            }
        }};
    }
    check!(f32, "f32");
    check!(f64, "f64");
    check!(F16, "f16");
    check!(BF16, "bf16");
}
