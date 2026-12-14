//! Device view: a CUDA shared address or AMD LDS pointer, never a global handle.
use super::{
    Access,
    AsyncCopyTarget,
    AtomicOp,
    AtomicValue,
    Global,
    L2Prefetch,
    Memory,
    MemoryCapabilities,
    MemoryInfo,
    MemoryValue,
    OrdinaryAccess,
    ReadWrite,
    Scope,
    Writable,
    device,
};
use core::{
    marker::PhantomData,
    sync::atomic::Ordering,
};

// CUDA unaligned IO is byte-exact or word-spanning emulation over ld/st.shared.
const CAPABILITIES: MemoryCapabilities = MemoryCapabilities::RAW_POINTER
    .union(MemoryCapabilities::UNALIGNED_LOAD)
    .union(MemoryCapabilities::UNALIGNED_STORE)
    .union(MemoryCapabilities::ATOMIC_32)
    .union(MemoryCapabilities::ATOMIC_64)
    .union(MemoryCapabilities::ATOMIC_CAS);

/// GPU shared-memory view. Copy aliases the same workgroup storage, never allocates.
/// CUDA retains a shared-window address; AMD retains a pointer derived from
/// static or launch-sized LDS, preserving LLVM address space 3 through inlining.
/// Lifetime and participation remain unsafe caller obligations; no slice is lent.
#[repr(transparent)]
pub struct SharedMemory<T, A = ReadWrite> {
    address: device::SharedAddress,
    marker: PhantomData<(*mut T, A)>,
}
impl<T, A> Clone for SharedMemory<T, A> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A> Copy for SharedMemory<T, A> {}
impl<T> SharedMemory<T> {
    /// Declaration adapter, not an arbitrary generic address conversion.
    /// # Safety
    /// Address denotes live workgroup shared memory (an LDS pointer on AMD, a
    /// shared-window address on CUDA); subsequent IO must stay within its
    /// initialized/writable extent. All work items synchronize publication and reuse.
    #[doc(hidden)]
    #[inline(always)]
    pub unsafe fn __from_shared(address: device::SharedAddress) -> Self {
        Self {
            address,
            marker: PhantomData,
        }
    }
}
impl<T, A: Access> MemoryInfo for SharedMemory<T, A> {
    #[inline(always)]
    fn capabilities(&self) -> MemoryCapabilities {
        CAPABILITIES
    }
    #[inline(always)]
    fn dtype(&self) -> Option<crate::DType> {
        <T as crate::dtype::OptionalDType>::dtype()
    }
    #[inline(always)]
    fn element_layout(&self) -> core::alloc::Layout {
        core::alloc::Layout::new::<T>()
    }
    #[inline(always)]
    fn is_aligned_by(&self, bytes: usize) -> bool {
        super::check_alignment(bytes);
        (self.address as usize).is_multiple_of(bytes)
    }
}
impl<T, A: Access> Memory<T> for SharedMemory<T, A> {
    const CAPABILITIES: MemoryCapabilities = CAPABILITIES;
    type Access = A;
    type Rebind<U> = SharedMemory<U, A>;
    type ReadOnly = SharedMemory<T, A::ReadOnly>;
    type ReadWrite = SharedMemory<T, ReadWrite>;
    #[inline(always)]
    fn read_only(self) -> Self::ReadOnly {
        SharedMemory {
            address: self.address,
            marker: PhantomData,
        }
    }
    #[inline(always)]
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        SharedMemory {
            address: self.address,
            marker: PhantomData,
        }
    }
    #[inline(always)]
    fn as_ptr(&self) -> *const T {
        unsafe { super::device::shared_pointer(self.address).cast() }
    }
    #[inline(always)]
    fn offset_elements(self, elements: usize) -> Self {
        const {
            assert!(size_of::<T>() != 0, "zero-sized memory element");
        }
        // SAFETY: unproven. The trait lets a cursor wrap; this safe method
        // has no way to keep the byte offset inside the shared address space.
        unsafe {
            crate::device_assume!(
                elements
                    .checked_mul(size_of::<T>())
                    .is_some_and(|n| n <= u32::MAX as usize),
                "shared::offset"
            )
        };
        Self {
            address: device::shared_offset(self.address, elements.wrapping_mul(size_of::<T>()) as u32),
            marker: PhantomData,
        }
    }
    #[inline(always)]
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self {
            address: device::shared_offset(self.address, bytes as u32),
            marker: PhantomData,
        }
    }
    #[inline(always)]
    fn cast<U>(self) -> SharedMemory<U, A> {
        SharedMemory {
            address: self.address,
            marker: PhantomData,
        }
    }
    #[inline(always)]
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<V>()),
            "shared::alignment"
        );
        super::device::shared_load(self.address)
    }
    #[inline(always)]
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<V>()),
            "shared::alignment"
        );
        super::device::shared_store(self.address, value);
    }
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            #[inline(always)] unsafe fn load_unaligned_spanning<V:MemoryValue>(&self)->V {
                let base=self.address&!3;
                device::spanning::<V>((self.address&3) as usize,#[inline(always)] |word| device::shared_load::<u32>(base+4*word as u32))
            }
        } else {
            #[inline(always)] unsafe fn load_unaligned<V:MemoryValue>(&self)->V {
                super::width::<V>(); device::shared_pointer(self.address).cast::<V>().read_unaligned()
            }
            #[inline(always)] unsafe fn store_unaligned<V:MemoryValue>(&self,value:V) where A:Writable {
                super::width::<V>(); device::shared_pointer(self.address).cast::<V>().write_unaligned(value);
            }
        }
    }
    #[inline(always)]
    unsafe fn atomic_load(&self, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
    {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<T>()),
            "shared::alignment"
        );
        device::atomic_load(self.address, order, scope)
    }
    #[inline(always)]
    unsafe fn atomic_store(&self, value: T, order: Ordering, scope: Scope)
    where
        T: AtomicValue,
        A: Writable,
    {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<T>()),
            "shared::alignment"
        );
        device::atomic_store(self.address, value, order, scope);
    }
    #[inline(always)]
    unsafe fn atomic_rmw(&self, op: AtomicOp, value: T, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
        A: Writable,
    {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<T>()),
            "shared::alignment"
        );
        device::atomic_rmw(self.address, op, value, order, scope)
    }
    #[inline(always)]
    unsafe fn atomic_compare_exchange(&self, expected: T, desired: T, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
        A: Writable,
    {
        crate::device_assume!(
            (self.address as usize).is_multiple_of(super::alignment::<T>()),
            "shared::alignment"
        );
        device::atomic_compare_exchange(self.address, expected, desired, order, scope)
    }
}
impl<T, A: Writable> SharedMemory<T, A> {
    #[inline(always)]
    unsafe fn copy_from<const GLOBAL: bool>(
        &self,
        source: *const u8,
        bytes: usize,
        valid_bytes: usize,
        hint: L2Prefetch,
    ) {
        crate::device_assume!(bytes.is_multiple_of(4) && valid_bytes <= bytes, "cp_async::extent");
        if bytes == 0 {
            return;
        }
        let src = if valid_bytes == 0 { core::ptr::null() } else { source };
        crate::device_assume!(bytes <= u32::MAX as usize, "cp_async::size");
        cfg_if::cfg_if! {
            if #[cfg(debug_assertions)] {
                let width=super::transaction_width(bytes);
                crate::device_assert!((self.address as usize).is_multiple_of(width),"cp_async::destination_alignment");
                crate::device_assert!(valid_bytes==0 || src.addr().is_multiple_of(width),"cp_async::source_alignment");
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda, target_feature = "sm_80"))] {
                if GLOBAL {device::copy(self.address,src,bytes,valid_bytes,hint);}
                else {device::copy_blocking(self.address,src,bytes,valid_bytes);}
            } else {
                if GLOBAL && valid_bytes != 0 {Global::new(src).prefetch_l2(hint);}
                device::copy(self.address,src,bytes,valid_bytes);
            }
        }
    }
}
impl<T, A: Access, B: Writable> AsyncCopyTarget<Global<T, A>> for SharedMemory<T, B> {
    #[cfg(clumsy_cuda)]
    const NATIVE_CP_ASYNC: bool = device::NATIVE_CP_ASYNC;

    #[inline(always)]
    unsafe fn copy(source: &Global<T, A>, destination: &Self, bytes: usize, valid_bytes: usize, hint: L2Prefetch) {
        destination.copy_from::<true>(source.pointer.as_ptr().cast(), bytes, valid_bytes, hint);
    }
}
macro_rules! native_copy {
    ($source:ty) => {
        impl<T, A: Writable> AsyncCopyTarget<$source> for SharedMemory<T, A> {
            #[inline(always)]
            unsafe fn copy(source: &$source, destination: &Self, bytes: usize, valid_bytes: usize, _: L2Prefetch) {
                // A native pointer may address shared memory, not only global memory.
                destination.copy_from::<false>(*source as *const u8, bytes, valid_bytes, L2Prefetch::None);
            }
        }
    };
}
native_copy!(*const T);
native_copy!(*mut T);
