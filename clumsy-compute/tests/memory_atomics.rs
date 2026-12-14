//! Atomic and unaligned Memory operations on the CPU reference handles. The
//! generic byte-exact and word-spanning defaults are exercised through a
//! wrapper that forwards only aligned IO, as a GPU handle would.
#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::DType;
use clumsy_compute::memory::{
    Access,
    AtomicOp,
    AtomicValue,
    Global,
    Memory,
    MemoryCapabilities,
    MemoryInfo,
    MemoryValue,
    OrdinaryAccess,
    ReadWrite,
    Scope,
    Writable,
    fence,
};
use core::sync::atomic::Ordering;
#[cfg(feature = "alloc")]
use stack_memory::Buffer;

const SCOPES: [Scope; 3] = [Scope::Workgroup, Scope::Device, Scope::System];
const ORDERS: [Ordering; 5] = [
    Ordering::Relaxed,
    Ordering::Acquire,
    Ordering::Release,
    Ordering::AcqRel,
    Ordering::SeqCst,
];

#[test]
fn native_pointer_atomics_keep_width_and_const_load_permission() {
    let mut cell = 0u64;
    let pointer = &raw mut cell;
    unsafe {
        pointer.atomic_store(1u64 << 40, Ordering::Release, Scope::System);
        assert_eq!(
            pointer.read_only().atomic_load(Ordering::Acquire, Scope::System),
            1u64 << 40
        );
        assert_eq!(
            pointer.atomic_rmw(AtomicOp::Add, 7, Ordering::AcqRel, Scope::System),
            1u64 << 40
        );
        assert_eq!(
            pointer.atomic_compare_exchange((1u64 << 40) + 7, 19, Ordering::SeqCst, Scope::System),
            (1u64 << 40) + 7
        );
    }
    assert_eq!(cell, 19);
    let mut value = 1.5f32;
    let pointer = &raw mut value;
    assert_eq!(
        unsafe { pointer.atomic_rmw(AtomicOp::Add, 0.5, Ordering::Relaxed, Scope::Device) },
        1.5
    );
    assert_eq!(value, 2.0);
}

#[test]
fn native_handles_advertise_every_atomic_capability() {
    let caps = <Global<u32> as Memory<u32>>::CAPABILITIES;
    for bit in [
        MemoryCapabilities::ATOMIC_32,
        MemoryCapabilities::ATOMIC_64,
        MemoryCapabilities::ATOMIC_CAS,
    ] {
        assert!(caps.contains(bit));
        assert!(!MemoryCapabilities::NONE.contains(bit));
    }
    assert!(!MemoryCapabilities::ATOMIC_32.contains(MemoryCapabilities::ATOMIC_64));
    assert!(!MemoryCapabilities::ATOMIC_64.contains(MemoryCapabilities::ATOMIC_CAS));
}

fn rmw_sequence<V: AtomicValue + PartialEq + core::fmt::Debug + From<u8>>(
    seven: V,
    three: V,
    mask: V,
    all: V,
    zero: V,
) {
    let mut cell = seven;
    let m = Global::from(&mut cell as *mut V);
    for scope in SCOPES {
        for order in ORDERS {
            unsafe {
                m.atomic_store(
                    seven,
                    match order {
                        Ordering::Acquire | Ordering::AcqRel => Ordering::Release,
                        o => o,
                    },
                    scope,
                );
                assert_eq!(
                    m.atomic_load(
                        match order {
                            Ordering::Release | Ordering::AcqRel => Ordering::Acquire,
                            o => o,
                        },
                        scope
                    ),
                    seven
                );
                assert_eq!(m.atomic_rmw(AtomicOp::Add, three, order, scope), seven);
                assert_eq!(m.atomic_rmw(AtomicOp::Sub, three, order, scope), V::from(10));
                assert_eq!(m.atomic_rmw(AtomicOp::Max, three, order, scope), seven);
                assert_eq!(m.atomic_rmw(AtomicOp::Min, three, order, scope), seven);
                assert_eq!(m.atomic_rmw(AtomicOp::Or, mask, order, scope), three);
                assert_eq!(m.atomic_rmw(AtomicOp::And, mask, order, scope), all);
                assert_eq!(m.atomic_rmw(AtomicOp::Xor, mask, order, scope), mask);
                assert_eq!(m.atomic_rmw(AtomicOp::Exchange, seven, order, scope), zero);
                assert_eq!(m.atomic_compare_exchange(three, seven, order, scope), seven);
                assert_eq!(m.atomic_compare_exchange(seven, three, order, scope), seven);
                assert_eq!(m.atomic_load(Ordering::Relaxed, scope), three);
                m.atomic_store(seven, Ordering::Relaxed, scope);
                fence(order, scope);
            }
        }
    }
    assert_eq!(cell, seven);
}

#[test]
fn integer_read_modify_write_matches_sequential_semantics() {
    rmw_sequence::<u32>(7, 3, 0xf0, 0xf3, 0);
    rmw_sequence::<u64>(7, 3, 0xf0, 0xf3, 0);
    rmw_sequence::<i32>(7, 3, 0xf0, 0xf3, 0);
    rmw_sequence::<i64>(7, 3, 0xf0, 0xf3, 0);
}

#[test]
fn signed_min_max_and_subtraction_follow_the_value_type() {
    let mut cell = -5i32;
    let m = Global::from(&mut cell as *mut i32);
    unsafe {
        assert_eq!(m.atomic_rmw(AtomicOp::Max, -9, Ordering::Relaxed, Scope::Device), -5);
        assert_eq!(m.atomic_rmw(AtomicOp::Min, 3, Ordering::Relaxed, Scope::Device), -5);
        assert_eq!(m.atomic_rmw(AtomicOp::Sub, -10, Ordering::Relaxed, Scope::Device), -5);
        assert_eq!(m.atomic_load(Ordering::Relaxed, Scope::Device), 5);
    }
    let mut wide = i64::MIN + 1;
    let w = Global::from(&mut wide as *mut i64);
    unsafe {
        assert_eq!(
            w.atomic_rmw(AtomicOp::Min, 0, Ordering::SeqCst, Scope::System),
            i64::MIN + 1
        );
        assert_eq!(
            w.atomic_rmw(AtomicOp::Max, 0, Ordering::SeqCst, Scope::System),
            i64::MIN + 1
        );
    }
    assert_eq!(wide, 0);
    let mut unsigned = u32::MAX;
    let u = Global::from(&mut unsigned as *mut u32);
    unsafe {
        assert_eq!(
            u.atomic_rmw(AtomicOp::Max, 1, Ordering::Relaxed, Scope::Workgroup),
            u32::MAX
        );
    }
    assert_eq!(unsigned, u32::MAX);
}

#[test]
fn floating_point_add_sub_and_exchange_are_exact_for_representable_sums() {
    let mut cell = 0.5f32;
    let m = Global::from(&mut cell as *mut f32);
    unsafe {
        assert_eq!(m.atomic_rmw(AtomicOp::Add, 2.0, Ordering::Relaxed, Scope::Device), 0.5);
        assert_eq!(m.atomic_rmw(AtomicOp::Sub, 1.0, Ordering::AcqRel, Scope::Device), 2.5);
        assert_eq!(
            m.atomic_rmw(AtomicOp::Exchange, -0.0, Ordering::Relaxed, Scope::Device),
            1.5
        );
        assert_eq!(
            m.atomic_load(Ordering::Relaxed, Scope::Device).to_bits(),
            (-0.0f32).to_bits()
        );
        // Comparison is bitwise: positive zero does not match the stored negative zero.
        assert_eq!(
            m.atomic_compare_exchange(0.0f32, 9.0, Ordering::Relaxed, Scope::Device)
                .to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(
            m.atomic_compare_exchange(-0.0f32, 9.0, Ordering::Relaxed, Scope::Device)
                .to_bits(),
            (-0.0f32).to_bits()
        );
    }
    assert_eq!(cell, 9.0);
    let mut wide = 1.0f64;
    let w = Global::from(&mut wide as *mut f64);
    unsafe {
        assert_eq!(w.atomic_rmw(AtomicOp::Add, 0.25, Ordering::Relaxed, Scope::System), 1.0);
    }
    assert_eq!(wide, 1.25);
    assert!(
        std::panic::catch_unwind(|| unsafe {
            let mut value = 1.0f32;
            Global::from(&mut value as *mut f32).atomic_rmw(AtomicOp::Max, 2.0, Ordering::Relaxed, Scope::Device)
        })
        .is_err()
    );
}

#[test]
fn invalid_load_and_store_orderings_panic_like_core() {
    let mut cell = 1u32;
    let pointer = &mut cell as *mut u32;
    assert!(
        std::panic::catch_unwind(|| unsafe { Global::from(pointer).atomic_load(Ordering::Release, Scope::Device) })
            .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| unsafe {
            Global::from(pointer).atomic_store(2u32, Ordering::Acquire, Scope::Device)
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| unsafe {
            Global::from(pointer).atomic_store(2u32, Ordering::AcqRel, Scope::Device)
        })
        .is_err()
    );
    assert_eq!(cell, 1);
}

#[test]
fn global_handles_and_scratch_share_the_native_implementation() {
    let mut cell = 10u64;
    let handle = Global::from(&mut cell as *mut u64);
    unsafe {
        assert_eq!(
            handle.atomic_rmw(AtomicOp::Add, 5u64, Ordering::Relaxed, Scope::Device),
            10
        );
        assert_eq!(handle.read_only().atomic_load(Ordering::Acquire, Scope::Workgroup), 15);
    }
    #[cfg(feature = "alloc")]
    {
        let mut storage = Buffer::<u32, 4>::new();
        let scratch = storage.memory();
        unsafe {
            scratch
                .offset_elements(1)
                .atomic_store(4u32, Ordering::Release, Scope::Workgroup);
            assert_eq!(
                scratch
                    .offset_elements(1)
                    .atomic_rmw(AtomicOp::Xor, 6u32, Ordering::Relaxed, Scope::Workgroup),
                4
            );
            assert_eq!(
                scratch
                    .offset_elements(1)
                    .atomic_compare_exchange(2u32, 8u32, Ordering::AcqRel, Scope::Workgroup),
                2
            );
            assert_eq!(scratch.get(1), 8);
        }
    }
}

// Forwards only aligned IO, so the trait defaults implement the unaligned
// transfers exactly as a GPU handle without native unaligned access would.
struct AlignedOnly<T, A: Access>(Global<T, A>);
impl<T, A: Access> Copy for AlignedOnly<T, A> {}
impl<T, A: Access> Clone for AlignedOnly<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access> MemoryInfo for AlignedOnly<T, A> {
    fn capabilities(&self) -> MemoryCapabilities {
        MemoryCapabilities::NONE
    }
    fn dtype(&self) -> Option<DType> {
        self.0.dtype()
    }
    fn element_layout(&self) -> core::alloc::Layout {
        self.0.element_layout()
    }
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.0.is_aligned_by(bytes)
    }
}
impl<T, A: Access> Memory<T> for AlignedOnly<T, A> {
    const CAPABILITIES: MemoryCapabilities = MemoryCapabilities::NONE;
    type Access = A;
    type Rebind<U> = AlignedOnly<U, A>;
    type ReadOnly = AlignedOnly<T, A::ReadOnly>;
    type ReadWrite = AlignedOnly<T, ReadWrite>;
    fn read_only(self) -> Self::ReadOnly {
        AlignedOnly(self.0.read_only())
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        AlignedOnly(self.0.read_write())
    }
    fn as_ptr(&self) -> *const T {
        self.0.as_ptr()
    }
    fn offset_elements(self, elements: usize) -> Self {
        AlignedOnly(self.0.offset_elements(elements))
    }
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        AlignedOnly(self.0.offset_bytes(bytes))
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        AlignedOnly(self.0.cast())
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        assert!(
            self.0.is_aligned_by(clumsy_compute::memory::alignment::<V>()),
            "default unaligned IO issued a misaligned transfer"
        );
        self.0.load_aligned()
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        assert!(
            self.0.is_aligned_by(clumsy_compute::memory::alignment::<V>()),
            "default unaligned IO issued a misaligned transfer"
        );
        self.0.store_aligned(value);
    }
}

#[test]
fn byte_exact_defaults_transfer_every_width_at_every_skew() {
    #[repr(align(16))]
    struct Row([u8; 64]);
    let input = Row(core::array::from_fn(|i| i as u8 * 3 + 1));
    for skew in 0..14 {
        let source = AlignedOnly(Global::from(&input.0)).offset_elements(skew);
        let mut output = Row([0xa5; 64]);
        let destination = AlignedOnly(Global::from(&mut output.0)).offset_elements(skew);
        unsafe {
            let a: u16 = source.load_unaligned();
            let b: u32 = source.offset_elements(2).load_unaligned();
            let c: u64 = source.offset_elements(6).load_unaligned();
            let d: u128 = source.offset_elements(14).load_unaligned();
            let e: [u8; 5] = source.offset_elements(30).load_unaligned();
            let f: clumsy_compute::Simd128<u8> = source.offset_elements(35).load_unaligned_spanning();
            assert_eq!(a.to_le_bytes(), input.0[skew..skew + 2]);
            assert_eq!(b.to_le_bytes(), input.0[skew + 2..skew + 6]);
            assert_eq!(c.to_le_bytes(), input.0[skew + 6..skew + 14]);
            assert_eq!(d.to_le_bytes(), input.0[skew + 14..skew + 30]);
            assert_eq!(e, input.0[skew + 30..skew + 35]);
            assert_eq!(f.into_buffer(), input.0[skew + 35..skew + 51]);
            destination.store_unaligned(a);
            destination.offset_elements(2).store_unaligned(b);
            destination.offset_elements(6).store_unaligned(c);
            destination.offset_elements(14).store_unaligned(d);
            destination.offset_elements(30).store_unaligned(e);
            destination.offset_elements(35).store_unaligned(f);
        }
        assert_eq!(output.0[skew..skew + 51], input.0[skew..skew + 51]);
        assert!(
            output.0[..skew]
                .iter()
                .chain(&output.0[skew + 51..])
                .all(|&b| b == 0xa5),
            "bytes outside the values were touched"
        );
    }
}

#[test]
fn unaligned_entry_points_exist_on_every_handle_kind() {
    let mut values = [0u8; 12];
    let pointer = values.as_mut_ptr();
    unsafe {
        Global::from(pointer.add(1)).store_unaligned(0x0403_0201u32);
        assert_eq!(
            Global::from(pointer.add(1).cast_const()).load_unaligned::<u32>(),
            0x0403_0201
        );
        assert_eq!(
            Global::from(pointer.add(2).cast_const()).load_unaligned_spanning::<u16>(),
            0x0302
        );
        assert_eq!(Global::from(pointer.add(3)).load_unaligned_spanning::<u8>(), 3);
        assert_eq!(
            clumsy_compute::Simd128::<u8>::load_unaligned(&Global::from(pointer.add(1).cast_const())).into_buffer()
                [..4],
            [1, 2, 3, 4]
        );
    }
    assert_eq!(values, [0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0]);
}
