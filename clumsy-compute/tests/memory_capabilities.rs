//! Capabilities describe permitted operations, not runtime allocation proofs.
#![feature(const_trait_impl)]

#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Contiguous,
    DType,
    F16,
    RawTensor,
    memory::{
        Access,
        Global,
        Memory,
        MemoryCapabilities,
        MemoryInfo,
        MemoryValue,
        OrdinaryAccess,
        ReadOnly,
        ReadWrite,
        Writable,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;

const _: () = {
    type Caps = MemoryCapabilities;
    const NATIVE: Caps = <Global<u32> as Memory<u32>>::CAPABILITIES;
    assert!(NATIVE.contains(Caps::RAW_POINTER));
    assert!(NATIVE.contains(Caps::UNALIGNED_LOAD));
    assert!(NATIVE.contains(Caps::UNALIGNED_STORE));
    assert!(!Caps::NONE.contains(Caps::RAW_POINTER));
    assert!(!Caps::RAW_POINTER.contains(Caps::UNALIGNED_LOAD));
    assert!(
        Caps::UNALIGNED_LOAD
            .union(Caps::UNALIGNED_STORE)
            .contains(Caps::UNALIGNED_LOAD.union(Caps::UNALIGNED_STORE))
    );
};

#[repr(align(64))]
struct Aligned<T>(T);

#[test]
fn dangling_global_preserves_pointer_permission_and_alignment() {
    type T = Aligned<()>;
    const READ: Global<T> = Global::dangling();
    const WRITE: Global<T, ReadWrite> = Global::dangling();

    let read: *const T = ReadOnly::dangling_ptr();
    let write: *mut T = ReadWrite::dangling_ptr();
    assert!(!read.is_null() && read.is_aligned());
    assert!(!write.is_null() && write.is_aligned());
    assert_eq!(READ.as_ptr(), read);
    assert_eq!(WRITE.as_mut_ptr(), write);
}

#[test]
fn address_alignment_and_capabilities_follow_native_view_offsets() {
    let input = Aligned([0u32; 32]);
    let view = Global::from(&input.0);
    assert!(view.is_aligned_by(64));
    assert!(view.is_aligned_by(16));
    for byte in 0..64 {
        let cursor = view.cast::<u8>().offset_elements(byte);
        for width in [1, 2, 4, 8, 16, 32, 64] {
            assert_eq!(cursor.packet_offset(width), Some(byte % width));
            assert_eq!(cursor.read_only().packet_offset(width), Some(byte % width));
        }
    }
    let shifted = view.offset_elements(1);
    assert!(shifted.is_aligned_by(4));
    assert!(!shifted.is_aligned_by(8));
    assert!(shifted.cast::<u8>().is_aligned_by(4));
    assert!(shifted.read_only().is_aligned_by(4));
    let erased: &dyn MemoryInfo = &view;
    assert!(erased.capabilities().contains(MemoryCapabilities::RAW_POINTER));
    assert!(erased.is_aligned_by(16));
    assert_eq!(erased.dtype(), Some(DType::U32));
    assert_eq!(erased.element_layout(), core::alloc::Layout::new::<u32>());
    assert!(std::panic::catch_unwind(|| view.is_aligned_by(0)).is_err());
    assert!(std::panic::catch_unwind(|| view.is_aligned_by(3)).is_err());
    assert!(std::panic::catch_unwind(|| view.packet_offset(0)).is_err());
    assert!(std::panic::catch_unwind(|| view.packet_offset(3)).is_err());
}

// A host wrapper that can load/store through Memory but has deliberately no
// public raw-pointer escape. A pointer query here would panic immediately.
struct HiddenPointer<T, A: Access>(Global<T, A>);
impl<T, A: Access> Copy for HiddenPointer<T, A> {}
impl<T, A: Access> Clone for HiddenPointer<T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access> MemoryInfo for HiddenPointer<T, A> {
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
        assert!(bytes.is_power_of_two());
        false
    }
}

#[test]
fn dtype_recognizes_scalars_but_layout_cannot_prove_element_identity() {
    let a = [0.0f32; 4];
    let b = [0u32; 4];
    let c = [1.0f32; 4];
    let f32_info: &dyn MemoryInfo = &Global::from(&a);
    let u32_info: &dyn MemoryInfo = &Global::from(&b);
    let other_f32: &dyn MemoryInfo = &Global::from(&c);

    assert_eq!(f32_info.dtype(), Some(DType::F32));
    assert_eq!(u32_info.dtype(), Some(DType::U32));
    assert!(f32_info.same_dtype(other_f32));
    assert!(!f32_info.same_dtype(u32_info));
    assert_eq!(f32_info.element_layout(), u32_info.element_layout());
    assert_eq!(f32_info.element_layout(), core::alloc::Layout::new::<f32>());

    let half = F16::from_bits(0);
    let half_info: &dyn MemoryInfo = &Global::from(&half as *const F16);
    assert_eq!(half_info.dtype(), Some(DType::F16));
    assert_eq!(half_info.element_layout().size(), 2);

    // An arbitrary 4-byte storage type and a fixed array have no scalar
    // dtype. Neither should be mistaken for the recognized U32/F32 values.
    #[repr(transparent)]
    struct Opaque(u32);
    let value = Opaque(1);
    let blob = [0u8; 4];
    let custom: &dyn MemoryInfo = &Global::from(&value as *const Opaque);
    let array: &dyn MemoryInfo = &Global::from(&blob as *const [u8; 4]);
    assert_eq!(custom.dtype(), None);
    assert_eq!(array.dtype(), None);
    assert_eq!(custom.element_layout(), f32_info.element_layout());
    assert!(!custom.same_dtype(array));
    assert!(!custom.same_dtype(custom));
    assert!(!array.same_dtype(u32_info));

    // Changing the element interpretation changes the metadata, even when
    // both handles still point to the very same byte address.
    let reinterpreted = Global::from(&a).cast::<u8>();
    assert_eq!(reinterpreted.dtype(), Some(DType::U8));
    assert_eq!(reinterpreted.element_layout().size(), 1);
}
impl<T, A: Access> Memory<T> for HiddenPointer<T, A> {
    const CAPABILITIES: MemoryCapabilities = MemoryCapabilities::NONE;
    type Access = A;
    type Rebind<U> = Global<U, A>;
    type ReadOnly = Global<T, A::ReadOnly>;
    type ReadWrite = Global<T, ReadWrite>;
    fn read_only(self) -> Self::ReadOnly {
        self.0.read_only()
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        self.0.read_write()
    }
    fn as_ptr(&self) -> *const T {
        panic!("raw pointer capability is absent")
    }
    fn offset_elements(self, elements: usize) -> Self {
        Self(self.0.offset_elements(elements))
    }
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self(self.0.offset_bytes(bytes))
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        self.0.cast()
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        self.0.load_aligned()
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        self.0.store_aligned(value);
    }
    unsafe fn load_unaligned<V: MemoryValue>(&self) -> V {
        self.0.load_unaligned()
    }
    unsafe fn store_unaligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        self.0.store_unaligned(value);
    }
}

#[test]
fn pointerless_memory_can_map_but_cannot_generate_address_based_work_proofs() {
    use clumsy_compute::ops::Add;
    let left = Aligned([2.0f32; 32]);
    let right = Aligned([3.0f32; 32]);
    let mut result = Aligned([0.0f32; 32]);
    let a = RawTensor::new(HiddenPointer(Global::from(&left.0)), Contiguous::new(32));
    let b = RawTensor::new(HiddenPointer(Global::from(&right.0)), Contiguous::new(32));
    let out = RawTensor::new(HiddenPointer(Global::from(&mut result.0)), Contiguous::new(32));

    // Querying alignment without a native-pointer capability is conservative
    // and never calls the deliberately panicking as_ptr implementation.
    assert!(!a.memory().is_aligned_by(16));
    assert_eq!(a.memory().packet_offset(16), None);
    // Type-erased MemoryInfo can conservatively choose scalar jobs without
    // attempting any raw-pointer query on this handle.
    assert_eq!(a.map_work(&out).unwrap().packet_jobs(), 0);
    assert_eq!(a.map2_work(&b, &out).unwrap().packet_jobs(), 0);
    assert_eq!(a.map3_work(&b, &b, &out).unwrap().packet_jobs(), 0);
    // The value transport path still works without ever querying as_ptr.
    unsafe {
        a.map2(&b, &out, &Add);
    }
    assert_eq!(result.0, [5.0; 32]);
    let mut copied = [0.0f32; 32];
    unsafe {
        a.memory().copy_to(&HiddenPointer(Global::from(&mut copied)), 32);
    }
    assert_eq!(copied, left.0);
}

#[cfg(feature = "alloc")]
#[test]
fn stack_memory_has_native_pointer_and_unaligned_transfer_capabilities() {
    let mut memory_storage = Buffer::<u32, 4>::new();
    let memory = memory_storage.memory();
    let caps = <Global<u32> as Memory<u32>>::CAPABILITIES;
    assert!(caps.contains(MemoryCapabilities::RAW_POINTER));
    assert!(caps.contains(MemoryCapabilities::UNALIGNED_LOAD));
    assert!(caps.contains(MemoryCapabilities::UNALIGNED_STORE));
    assert!(memory.is_aligned_by(64));
    let shifted = memory.cast::<u8>().offset_elements(1);
    assert!(!shifted.is_aligned_by(4));
    unsafe { shifted.store(7u8) };
    assert_eq!(unsafe { shifted.load::<u8>() }, 7);
}
