//! Concrete descriptors share an ABI, not an execution precondition.
use clumsy_compute::ops::Add;
use clumsy_kernels_binary::arguments::{
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
    Kernel,
};
use core::{
    hint::black_box,
    ptr,
};
type Args = BinaryArgs<f32, f32, Add>;
static FLAT: Kernel<Args> = <Add as BinaryKernel<f32>>::KERNELS[BinaryEntry::Contiguous as usize];
static STRIDED: Kernel<Args> = <Add as BinaryKernel<f32>>::KERNELS[BinaryEntry::Strided as usize];
fn args(a: *const f32, b: *const f32, out: *mut f32, len: usize) -> Args {
    BinaryArgs::new(a, b, out, len).with_parameter(Add)
}
fn equal(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
    }
}
fn value(i: usize) -> f32 {
    const BITS: [u32; 10] = [
        0, 0x80000000, 1, 0x80000001, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00123, 0x3f800000, 0xbf800000,
    ];
    if i.is_multiple_of(7) {
        f32::from_bits(BITS[i / 7 % BITS.len()])
    } else {
        (i % 127) as f32 * 0.25 - 9.
    }
}
#[test]
fn immutable_descriptors_are_send_sync_copy_without_argument_auto_traits() {
    fn traits<T: Send + Sync + Copy>() {}
    traits::<Kernel<Args>>();
    assert_eq!((FLAT.parameter_size(), STRIDED.parameter_size()), (160, 160));
    let kernel = black_box(FLAT);
    let output = std::thread::spawn(move || {
        let a = [1f32; 19];
        let b = [2f32; 19];
        let mut out = [0f32; 19];
        unsafe {
            kernel.dispatch(args(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 19));
        }
        out
    })
    .join()
    .unwrap();
    assert_eq!(output, [3.; 19]);
}
#[test]
fn cached_contiguous_descriptor_handles_exact_ends_tails_and_special_values() {
    for len in (0..130).chain([255, 256, 257, 1025]) {
        for skew in 0..4 {
            let a: Vec<f32> = (0..len + skew).map(value).collect();
            let b: Vec<f32> = (0..len + 3 - skew).map(|i| value(i + 17)).collect();
            let mut out = vec![-999.; len + 2];
            let mut direct = out.clone();
            let selected = args(
                a.as_ptr().wrapping_add(skew),
                b.as_ptr().wrapping_add(3 - skew),
                out.as_mut_ptr().wrapping_add(1),
                len,
            );
            assert_eq!(selected.kernel_params()[0], ptr::from_ref(&selected).cast_mut().cast());
            unsafe {
                black_box(FLAT).dispatch(selected);
                args(
                    a.as_ptr().wrapping_add(skew),
                    b.as_ptr().wrapping_add(3 - skew),
                    direct.as_mut_ptr().wrapping_add(1),
                    len,
                )
                .dispatch(&Add);
            }
            equal(&out, &direct);
            for i in 0..len {
                equal(&out[i + 1..i + 2], &[a[i + skew] + b[i + 3 - skew]]);
            }
            assert_eq!((out[0], out[len + 1]), (-999., -999.));
        }
    }
}
#[test]
fn one_strided_descriptor_handles_inline_and_external_metadata() {
    let a: Vec<f32> = (0..256).map(value).collect();
    let b: Vec<f32> = (0..256).map(|i| value(i + 9)).collect();
    for (dims, sa, sb) in [
        ([3u32, 17], [24, 1], [0, 1]),
        ([17, 3], [1, 24], [1, 0]),
        ([4, 8], [12, 1], [16, 1]),
        ([2, 3], [8, 2], [0, 1]),
    ] {
        let wide: Vec<u64> = dims.into_iter().chain(sa).chain(sb).map(u64::from).collect();
        let len = (dims[0] * dims[1]) as usize;
        for external in [false, true] {
            let mut out = vec![-999.; len + 2];
            let mut params = args(a.as_ptr(), b.as_ptr(), out.as_mut_ptr().wrapping_add(1), len);
            params = if external {
                params.with_strides(wide.as_ptr(), 2)
            } else {
                params.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                    &dims,
                    [&sa, &sb],
                    clumsy_compute::element::packet::Dividers::Count,
                ))
            };
            unsafe {
                black_box(STRIDED).dispatch(params);
            }
            for i in 0..len {
                let (r, c) = (i / dims[1] as usize, i % dims[1] as usize);
                equal(
                    &out[i + 1..i + 2],
                    &[a[r * sa[0] as usize + c * sa[1] as usize] + b[r * sb[0] as usize + c * sb[1] as usize]],
                );
            }
            assert_eq!((out[0], out[len + 1]), (-999., -999.));
        }
    }
}
#[test]
fn empty_and_rank_zero_never_dereference_null_metadata() {
    let mut out = [0f32];
    let a = [3f32];
    unsafe {
        STRIDED.dispatch(args(a.as_ptr(), a.as_ptr(), out.as_mut_ptr(), 1).with_strides(ptr::null(), 0));
        assert_eq!(out, [6.]);
        STRIDED.dispatch(args(a.as_ptr(), a.as_ptr(), out.as_mut_ptr(), 1).with_inline(
            clumsy_compute::element::packet::Axes::<5>::inline(
                &[],
                [&[], &[]],
                clumsy_compute::element::packet::Dividers::Count,
            ),
        ));
        FLAT.dispatch(args(ptr::null(), ptr::null(), ptr::null_mut(), 0));
        STRIDED.dispatch(args(ptr::null(), ptr::null(), ptr::null_mut(), 0).with_strides(ptr::null(), 129));
    }
}
