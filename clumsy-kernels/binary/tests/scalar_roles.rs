//! The three explicit roles do not silently acquire packed/vector arithmetic.
use clumsy_compute::{
    F16,
    Simd128,
    ops::BinaryOp,
};
use clumsy_kernels_binary::{
    self as binary,
    arguments::BinaryArgs,
};
use std::cell::Cell;
struct Count(Cell<usize>);
impl BinaryOp<F16> for Count {
    type Output = F16;
    fn scalar(&self, a: F16, b: F16) -> F16 {
        self.0.set(self.0.get() + 1);
        a + b
    }
    fn vector128(&self, _: Simd128<F16>, _: Simd128<F16>) -> [F16; 8] {
        panic!("scalar entry invoked vector arithmetic")
    }
}
#[test]
fn aligned_even_contiguous_data_still_uses_one_scalar_call_per_element() {
    #[repr(align(16))]
    struct Aligned([F16; 32]);
    let a = Aligned([F16::ONE; 32]);
    let mut out = Aligned([F16::ZERO; 32]);
    for len in [1, 2, 16, 17, 32] {
        let op = Count(Cell::new(0));
        let args = BinaryArgs::new(a.0.as_ptr(), a.0.as_ptr(), out.0.as_mut_ptr(), len);
        unsafe {
            binary::map_selected(&op, &args);
        }
        assert_eq!(op.0.get(), len);
        assert!(out.0[..len].iter().all(|v| v.to_f32() == 2.));
    }
    let op = Count(Cell::new(0));
    let args = BinaryArgs::new(a.0.as_ptr(), a.0.as_ptr(), out.0.as_mut_ptr(), 16).with_inline(
        clumsy_compute::element::packet::Axes::<5>::inline(
            &[2, 8],
            [&[16, 1], &[0, 1]],
            clumsy_compute::element::packet::Dividers::Count,
        ),
    );
    unsafe {
        binary::map_selected(&op, &args);
    }
    assert_eq!(op.0.get(), 16);
    assert!(out.0[..16].iter().all(|v| v.to_f32() == 2.));
    let op = Count(Cell::new(0));
    let axes = [2u64, 8, 16, 1, 0, 1];
    let args = args.with_strides(axes.as_ptr(), 2);
    unsafe {
        binary::map_selected(&op, &args);
    }
    assert_eq!(op.0.get(), 16);
    assert!(out.0[..16].iter().all(|v| v.to_f32() == 2.));
}

#[test]
fn explicit_packet_io_keeps_scalar_into_and_workspace_semantics() {
    use clumsy_compute::memory::{
        Memory,
        ReadWrite,
        Writable,
    };
    struct MemoryOnly(Cell<usize>);
    impl BinaryOp<u32> for MemoryOnly {
        type Output = u32;
        type Scratch = u32;
        fn scalar(&self, _: u32, _: u32) -> u32 {
            panic!("memory-owned operation was evaluated through its value hook")
        }
        fn vector128(&self, _: Simd128<u32>, _: Simd128<u32>) -> [u32; 4] {
            panic!("explicit packet role invoked a custom vector hook")
        }
        unsafe fn scalar_into<A: Writable>(
            &self,
            lhs: impl Memory<u32>,
            rhs: impl Memory<u32>,
            output: impl Memory<u32, Access = A>,
            scratch: impl Memory<u32, Access = ReadWrite>,
        ) {
            self.0.set(self.0.get() + 1);
            // SAFETY: the mapper gives this lane live, disjoint scalar storage
            // and its exclusive workspace. Initialize scratch before reading it.
            unsafe {
                scratch.store(lhs.load::<u32>() + rhs.load::<u32>());
                output.store(scratch.load::<u32>());
            }
        }
    }
    #[repr(align(64))]
    struct Aligned([u32; 48]);
    let lhs = Aligned([3; 48]);
    let rhs = Aligned([5; 48]);
    let mut output = Aligned([u32::MAX; 48]);
    let args = BinaryArgs::new(
        lhs.0.as_ptr(),
        rhs.0.as_ptr(),
        output.0.as_mut_ptr().wrapping_add(16),
        17,
    );
    let op = MemoryOnly(Cell::new(0));
    // SAFETY: the flat inputs and output are 64-byte aligned with room for 17
    // values; output is disjoint and both sides are guarded.
    unsafe { binary::map_packet128(&op, &args) };
    assert_eq!(op.0.get(), 17);
    assert_eq!(&output.0[16..33], &[8; 17]);
    assert!(
        output.0[..16]
            .iter()
            .chain(&output.0[33..])
            .all(|&value| value == u32::MAX)
    );
}
