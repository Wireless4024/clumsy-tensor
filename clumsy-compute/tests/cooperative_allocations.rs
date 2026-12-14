//! Allocation check after scratch acquisition; no host scheduler or queue.
#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::subgroup::{
    FULL_MASK,
    SubgroupValue,
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {
    static ACTIVE:Cell<bool>=const {Cell::new(false)};
    static ALLOCATIONS:Cell<usize>=const {Cell::new(0)};
}
fn note() {
    if ACTIVE.try_with(|x| x.get()).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|x| x.set(x.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
#[test]
fn workgroup_values_allocate_once_at_construction_and_never_in_phases() {
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    let mut values =
        clumsy_compute::workgroup::WorkgroupValue::<_, 4>::from_fn(|w| SubgroupValue::<_, 32>::from_fn(|l| w + l));
    // With an allocator the CPU oracle holds its W subgroup values in one heap
    // buffer; without one they are inline. Phases never allocate.
    assert_eq!(ALLOCATIONS.with(|x| x.get()), usize::from(cfg!(feature = "alloc")));
    ALLOCATIONS.with(|x| x.set(0));
    values.for_each_mut(|_, v| {
        *v = unsafe { v.shuffle_xor::<32>(SubgroupValue::splat(FULL_MASK), SubgroupValue::splat(1)) }
    });
    let mut sum = 0;
    values.for_each(|_, v| v.for_each(|_, x| sum += x));
    std::hint::black_box(sum);
    ACTIVE.with(|x| x.set(false));
    assert_eq!(sum, 2176);
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
#[test]
fn consumed_workgroup_values_keep_subgroup_identity_without_phase_allocation() {
    struct Input(u32);
    let mut values = clumsy_compute::workgroup::WorkgroupValue::<_, 3, 32>::from_fn(|w| (w, 0));
    let inputs = clumsy_compute::workgroup::WorkgroupValue::<_, 3, 32>::from_fn(|w| Input(7 * w + 3));
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    values.zip_mut(inputs, |subgroup, value, input| {
        assert_eq!(value.0, subgroup);
        assert_eq!(input.0, 7 * subgroup + 3);
        value.1 = input.0;
        input.0 = 0;
    });
    values.for_each(|subgroup, value| assert_eq!(*value, (subgroup, 7 * subgroup + 3)));
    ACTIVE.with(|x| x.set(false));
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
#[test]
fn unsigned_integer_stack_views_and_arithmetic_do_not_allocate() {
    use clumsy_compute::big_integer::{
        UnsignedView,
        add_into,
        sub_into,
    };
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    let input = [u32::MAX; 128];
    let unit = [1u32];
    let mut output = [0; 128];
    let a = UnsignedView::new(input.as_ptr(), 128);
    let b = UnsignedView::new(unit.as_ptr(), 1).zero_extend(128);
    let out = UnsignedView::new(output.as_mut_ptr(), 128);
    let mut carry = 0;
    let mut borrow = 0;
    unsafe {
        add_into::<32>(&a, &b, &out).write_lane(&raw mut carry, 0);
    }
    std::hint::black_box(&output);
    unsafe {
        sub_into::<64>(&a, &b, &out).write_lane(&raw mut borrow, 0);
    }
    ACTIVE.with(|x| x.set(false));
    assert_eq!(carry, 1);
    assert_eq!(borrow, 0);
    assert_eq!(output[0], u32::MAX - 1);
    assert!(output[1..].iter().all(|&x| x == u32::MAX));
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
#[test]
fn bigint_scalar_arithmetic_and_bits_do_not_allocate() {
    use clumsy_compute::{
        BigInteger,
        UBigInteger,
    };
    let a = std::hint::black_box(UBigInteger::<8>::MAX);
    let b = std::hint::black_box(UBigInteger {
        limbs: [3, 1, 0, 0, 0, 0, 0, 0],
    });
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    std::hint::black_box(a * b);
    std::hint::black_box(a.div_rem(b));
    std::hint::black_box((a / b, a % b));
    std::hint::black_box((a & b, a | b, a ^ b, !a));
    std::hint::black_box((a << 33u32, a >> 33u32, a << 33u64, a >> 33u64));
    let a = BigInteger { limbs: a.limbs };
    let b = BigInteger { limbs: b.limbs };
    std::hint::black_box((a + b, a - b, a * b, -a));
    std::hint::black_box(a.div_rem(b));
    std::hint::black_box((a / b, a % b));
    std::hint::black_box((a & b, a | b, a ^ b, !a));
    std::hint::black_box((a << 33u32, a >> 33u32, a << 33u64, a >> 33u64));
    std::hint::black_box((BigInteger::<8>::from(-1i128), i128::from(a), u64::from(a)));
    ACTIVE.with(|x| x.set(false));
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}

#[test]
fn cooperative_word_product_does_not_allocate() {
    use clumsy_compute::big_integer::{
        UnsignedView,
        mul_word_into,
    };
    let mut input = [0xaaaaaaaa; 132];
    input[0] = u32::MAX;
    let mut output = [0; 132];
    let mut high = 0;
    let a = UnsignedView::new(input.as_ptr(), 132);
    let out = UnsignedView::new(output.as_mut_ptr(), 132);
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    unsafe {
        mul_word_into::<32>(&a, 3, &out).write_lane(&raw mut high, 0);
    }
    std::hint::black_box(&output);
    unsafe {
        mul_word_into::<64>(&a, 3, &out).write_lane(&raw mut high, 0);
    }
    ACTIVE.with(|x| x.set(false));
    assert_eq!(high, 2);
    assert_eq!(output[0], u32::MAX - 2);
    assert!(output[1..].iter().all(|&x| x == 0));
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
#[test]
fn bigint_display_does_not_allocate_and_propagates_writer_errors() {
    use clumsy_compute::{
        BigInteger,
        UBigInteger,
    };
    use core::fmt::{
        self,
        Write,
    };
    struct Buffer<'a> {
        bytes: &'a mut [u8],
        len: usize,
    }
    impl Write for Buffer<'_> {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            if text.len() > self.bytes.len() - self.len {
                return Err(fmt::Error);
            }
            self.bytes[self.len..self.len + text.len()].copy_from_slice(text.as_bytes());
            self.len += text.len();
            Ok(())
        }
    }
    let unsigned = std::hint::black_box(UBigInteger::<8>::MAX);
    let signed = std::hint::black_box(BigInteger::<8>::MIN);
    let expected = format!("{} {:+084}", unsigned, signed);
    let mut output = Buffer {
        bytes: &mut [0; 256],
        len: 0,
    };
    let mut short = Buffer {
        bytes: &mut [0; 4],
        len: 0,
    };
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    let result = write!(&mut output, "{} {:+084}", unsigned, signed);
    let failure = write!(&mut short, "{:+08}", BigInteger::<1>::from(-123i8));
    ACTIVE.with(|x| x.set(false));
    assert_eq!(result, Ok(()));
    assert_eq!(failure, Err(fmt::Error));
    assert_eq!(&output.bytes[..output.len], expected.as_bytes());
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
#[test]
fn decimal_arithmetic_and_formatting_do_not_allocate() {
    use clumsy_compute::{
        BigDecimal,
        BigInteger,
        MathContext,
        RoundingMode,
    };
    use core::fmt::{
        self,
        Write,
    };
    struct Sink(usize);
    impl Write for Sink {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            if text.len() > self.0 {
                return Err(fmt::Error);
            }
            self.0 -= text.len();
            Ok(())
        }
    }
    let a = BigDecimal::<8>::from_parts(BigInteger::from(123456789i64), -12);
    let b = BigDecimal::<8>::from_parts(BigInteger::from(-987654321i64), 8);
    let ctx = MathContext::new(30, RoundingMode::HalfEven).unwrap();
    ALLOCATIONS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    let exact = (a.exact_add(b), a.exact_sub(b), a.exact_mul(b), a.exact_rescale(0));
    let rounded = (
        a.add_with_context(b, &ctx),
        a.sub_with_context(b, &ctx),
        a.mul_with_context(b, &ctx),
        a.div_with_context(b, &ctx),
    );
    std::hint::black_box((a + b, a - b, a * b, a / b));
    let mut assigned = a;
    assigned += b;
    assigned -= b;
    assigned *= b;
    assigned /= b;
    std::hint::black_box(assigned);
    std::hint::black_box(a.cmp(&b));
    let formatted = write!(&mut Sink(256), "{:+064} {:e}", a, b);
    let failed = write!(&mut Sink(2), "{}", a);
    ACTIVE.with(|x| x.set(false));
    assert!(exact.0.is_ok() && exact.1.is_ok() && exact.2.is_ok() && exact.3.is_ok());
    assert!(rounded.0.is_ok() && rounded.1.is_ok() && rounded.2.is_ok() && rounded.3.is_ok());
    assert_eq!(formatted, Ok(()));
    assert_eq!(failed, Err(fmt::Error));
    assert_eq!(ALLOCATIONS.with(|x| x.get()), 0);
}
cfg_if::cfg_if! {
 if #[cfg(feature="alloc")] {
    #[test]
    fn staged_tiled_transfers_do_not_allocate_after_scratch_acquisition() {
        use clumsy_compute::{memory::{Global,CpAsync,TiledCopy},layout::{Layout,Mapping,ByteOffset}};
        #[repr(align(16))]struct Data([u32;76]);
        let input=Data(core::array::from_fn(|i|i as u32));let mut output=Data([0;76]);
        let source=Global::from(&input.0);let destination=Global::from(&mut output.0);
        let mut scratch_storage=Buffer::<u32,12>::new();let scratch=scratch_storage.memory();let copy=TiledCopy::<u32,4,16>::new([1,4]);
        let layout=Layout::row_major::<u32>([1,4]);
        ALLOCATIONS.with(|x|x.set(0));ACTIVE.with(|x|x.set(true));
        unsafe {CpAsync::staged::<3>(19,
            |step,slot|copy.copy_async(&source,layout.then(ByteOffset(step*16)),&scratch,layout.then(ByteOffset(slot*16))),
            |step,slot|copy.copy(&scratch,layout.then(ByteOffset(slot*16)),&destination,layout.then(ByteOffset(step*16))));}
        ACTIVE.with(|x|x.set(false));
        assert_eq!(output.0,input.0);assert_eq!(ALLOCATIONS.with(|x|x.get()),0);
    }
 }
}
