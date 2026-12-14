use clumsy_compute::ops::{
    Add,
    BinaryOp,
    Sub,
};
use clumsy_kernels_binary::arguments::BinaryArgs;

#[test]
fn direct_dispatch_has_no_export_or_dtype_registry_requirement() {
    let a = [9u32; 19];
    let b = [4u32; 19];
    let mut out = [0u32; 19];
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 19);
    unsafe {
        args.dispatch(&Sub);
    }
    assert_eq!(out, [5; 19]);
    struct Wide;
    impl BinaryOp<u32> for Wide {
        type Output = u64;
        fn scalar(&self, a: u32, b: u32) -> u64 {
            u64::from(a) + u64::from(b)
        }
    }
    let mut wide = [0u64; 19];
    unsafe {
        BinaryArgs::new(a.as_ptr(), b.as_ptr(), wide.as_mut_ptr(), 19).dispatch(&Wide);
    }
    assert_eq!(wide, [13; 19]);
    struct Borrowed<'a>(&'a u32);
    impl BinaryOp<u32> for Borrowed<'_> {
        type Output = u32;
        fn scalar(&self, a: u32, b: u32) -> u32 {
            a - b + *self.0
        }
    }
    let bias = 7;
    unsafe {
        args.dispatch(&Borrowed(&bias));
    }
    assert_eq!(out, [12; 19]);
}

#[test]
fn names_match_the_actual_exports_and_dispatch_reuses_the_same_fields() {
    let a = [1.0f32; 4];
    let b = [2.0f32; 4];
    let mut out = [0.0f32; 4];
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 4);
    let address = clumsy_compute::memory::Memory::as_ptr(&args.lhs);
    let params = args.kernel_params();
    let kernel = args.with_parameter(Add).kernel();
    assert_eq!(kernel.name(), "clumsy_add_f32_contiguous");
    unsafe {
        args.dispatch(&Add);
    }
    assert_eq!(clumsy_compute::memory::Memory::as_ptr(&args.lhs), address);
    assert_eq!(params, args.kernel_params());
    unsafe {
        kernel.dispatch(args.with_parameter(Add));
    }
    assert_eq!(out, [3.0; 4]);
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 4).with_inline(
        clumsy_compute::element::packet::Axes::<5>::inline(
            &[4],
            [&[1], &[1]],
            clumsy_compute::element::packet::Dividers::Count,
        ),
    );
    assert_eq!(
        args.with_parameter(Add).kernel().name(),
        "clumsy_add_f32_inline_strided"
    );
    unsafe {
        args.with_parameter(Add).kernel().dispatch(args.with_parameter(Add));
    }
    unsafe {
        args.dispatch(&Add);
    }
    assert_eq!(out, [3.0; 4]);
    let axes64 = [4u64, 1, 1];
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 4).with_strides(axes64.as_ptr(), 1);
    assert_eq!(args.with_parameter(Add).kernel().name(), "clumsy_add_f32_strided");
    unsafe {
        args.with_parameter(Add).kernel().dispatch(args.with_parameter(Add));
    }
    assert_eq!(out, [3.0; 4]);
}
