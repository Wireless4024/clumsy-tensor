//! Independent coverage of the three generated entries for every signature.
use clumsy_compute::{
    BF16,
    Cast,
    F16,
    ops::{
        Add,
        Div,
        Mul,
        Sub,
    },
};
use clumsy_kernels_binary::arguments::{
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
};
use core::{
    fmt::Debug,
    hint::black_box,
};
use std::collections::BTreeSet;

fn check<T: Copy + Debug + PartialEq, Op: BinaryKernel<T, Output = T>>(
    op: &Op,
    name: &str,
    sample: impl Fn(usize) -> T,
    names: &mut BTreeSet<&'static str>,
) {
    #[repr(align(64))]
    struct Aligned<T>([T; 288]);
    let a = Aligned(core::array::from_fn(&sample));
    let b = Aligned(core::array::from_fn(|i| sample(i + 17)));
    for len in 0usize..130 {
        for role in BinaryEntry::ALL {
            // All roles exercise independent offsets and odd counts against the
            // exact same scalar oracle.
            let (sa, sb, so) = (len % 8, 7 - len % 8, 17);
            let guard = sample(123);
            let mut out = Aligned([guard; 288]);
            let mut args = BinaryArgs::new(
                a.0.as_ptr().wrapping_add(sa),
                b.0.as_ptr().wrapping_add(sb),
                out.0.as_mut_ptr().wrapping_add(so),
                len,
            )
            .with_parameter(*op);
            let wide = [len as u64, 1, 1];
            if role == BinaryEntry::InlineStrided {
                args = args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                    &[len as u32],
                    [&[1], &[1]],
                    clumsy_compute::element::packet::Dividers::Count,
                ));
            } else if role == BinaryEntry::Strided {
                args = if len % 2 == 0 {
                    args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                        &[len as u32],
                        [&[1], &[1]],
                        clumsy_compute::element::packet::Dividers::Count,
                    ))
                } else {
                    args.with_strides(wide.as_ptr(), 1)
                };
            }
            let kernel = black_box(Op::KERNELS[role as usize]);
            let suffix = match role {
                BinaryEntry::Contiguous => "contiguous",
                BinaryEntry::InlineStrided => "inline_strided",
                BinaryEntry::Strided => "strided",
            };
            assert_eq!(kernel.name(), format!("clumsy_{name}_{suffix}"));
            assert_eq!(kernel.parameter_size(), (160 + size_of::<Op>()).next_multiple_of(8));
            names.insert(kernel.name());
            unsafe {
                kernel.dispatch(args);
            }
            for i in 0..len {
                assert_eq!(
                    out.0[so + i],
                    op.scalar(a.0[sa + i], b.0[sb + i]),
                    "{name} {suffix} {i}"
                );
            }
            assert!(out.0[..so].iter().all(|v| *v == guard));
            assert!(out.0[so + len..].iter().all(|v| *v == guard));
        }
    }
    for (dims, sa, sb) in [([3u32, 17], [24, 1], [0, 1]), ([17, 3], [1, 24], [1, 0])] {
        let guard = sample(123);
        let mut out = Aligned([guard; 288]);
        let args = BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), out.0.as_mut_ptr().wrapping_add(1), 51)
            .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                &dims,
                [&sa, &sb],
                clumsy_compute::element::packet::Dividers::Count,
            ))
            .with_parameter(*op);
        unsafe {
            black_box(Op::KERNELS[BinaryEntry::Strided as usize]).dispatch(args);
        }
        for i in 0..51 {
            let (r, c) = (i / dims[1] as usize, i % dims[1] as usize);
            assert_eq!(
                out.0[1 + i],
                op.scalar(
                    a.0[r * sa[0] as usize + c * sa[1] as usize],
                    b.0[r * sb[0] as usize + c * sb[1] as usize]
                )
            );
        }
        assert_eq!(out.0[0], guard);
        assert_eq!(out.0[52], guard);
    }
}
#[test]
fn all_sixteen_signatures_have_exactly_three_execution_roles() {
    let mut names = BTreeSet::new();
    macro_rules! dtype {
        ($ty:ty,$name:literal) => {{
            let sample = |i| ((i % 23 + 1) as f64 * 0.25).conv::<$ty>();
            check(&Add, concat!("add_", $name), sample, &mut names);
            check(&Sub, concat!("sub_", $name), sample, &mut names);
            check(&Mul, concat!("mul_", $name), sample, &mut names);
            check(&Div::default(), concat!("div_", $name), sample, &mut names);
        }};
    }
    dtype!(F16, "f16");
    dtype!(BF16, "bf16");
    dtype!(f32, "f32");
    dtype!(f64, "f64");
    assert_eq!(names.len(), 48);
}
