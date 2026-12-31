//! Typed, copyable memory handles. Offsets explicitly count stored T elements or bytes.
//!
//! Every handle is nonowning and Copy. `offset_by`, `offset_elements`,
//! `offset_bytes` and `cast` return independently positioned views.
//! Loads return owned values, never references into storage. All IO is unsafe:
//! handles do not prove allocation lifetime, initialization, alignment or race freedom.
//! CPU default access is unaligned; GPU default access is aligned. CPU scratch
//! belongs to the caller: declare a stack array and pass its pointer to the algorithm.
//! Native `*const T` and `*mut T` are nonowning read-only and writable handles.
//! Unlike `Global`, a native pointer does not promise GPU global address space.
//! copy/offset_by/offset_elements/offset_bytes/cast/read_only views preserve it.
//!
//! ```
//! use clumsy_compute::{Simd128, memory::{Global, Memory}};
//! let input = [1.0f32, 2.0, 3.0, 4.0, 5.0];
//! let source = Global::from(&input).offset_elements(1);
//! let values = unsafe { Simd128::load(&source) };
//! assert_eq!(values.into_buffer(), [2.0, 3.0, 4.0, 5.0]);
//! ```
//! ```compile_fail
//! use clumsy_compute::memory::{Global, Memory};
//! let input = [1u32; 4]; let source = Global::from(&input);
//! unsafe { source.store(2u32); } // A read-only handle cannot write.
//! ```
//! ```compile_fail
//! use clumsy_compute::memory::Memory;
//! let mut value = 1u32; let source = (&raw mut value).read_only();
//! unsafe { source.store(2u32); } // A const pointer cannot write through Memory.
//! ```
//! ```compile_fail
//! use clumsy_compute::memory::{Global, Memory};
//! let input = [0u8; 16]; let source = Global::from(&input);
//! let _: bool = unsafe { source.load() }; // Not a transfer representation.
//! ```
use crate::{
    DType,
    Simd128,
    VectorElement,
    dtype::OptionalDType,
};
use core::{
    alloc::Layout as ElementLayout,
    mem::{
        align_of,
        size_of,
    },
    sync::atomic::Ordering,
};

mod sealed {
    pub trait Access {}
    pub trait PermissionConversion {}
}
#[derive(Clone, Copy, Debug)]
pub struct ReadOnly;
#[derive(Clone, Copy, Debug)]
pub struct ReadWrite;
/// Read-only input whose accessed bytes remain unwritten for its enclosing
/// operation. On a device this covers the entire executing kernel invocation,
/// including inlined helpers. This is not unique ownership or permanent
/// allocation immutability.
///
/// Copies, offsets and pointee casts retain the same contract. Read inputs may
/// overlap each other. Raw-pointer extraction does not release the promise:
/// no route may write the physical bytes read through the input until the
/// invocation completes, including device completion for asynchronous launches.
/// The ordinary extent, initialization, lifetime and alignment rules still apply.
/// Use [`Global::new_noalias`] to accept this contract explicitly.
/// With the optional native LLVM plugin, CUDA/HIP loads communicate this
/// read-access set as invocation-scoped alias metadata, without references.
/// Without that capability they retain ordinary load code generation.
/// Ordinary raw accesses, atomics and asynchronous copies remain conservative.
/// CPU and shader loads retain ordinary code generation. Constructing the handle
/// alone neither tags a pointer nor changes the storage lifetime.
///
/// Permission projection preserves this mode rather than exposing an ordinary
/// read-only handle that could subsequently regain write permission.
/// ```compile_fail
/// use clumsy_compute::memory::{Global, Memory, NoAlias, ReadOnly};
/// let values = [1u32; 4];
/// let input = unsafe { Global::<_, NoAlias>::new_noalias(values.as_ptr()) };
/// let _: Global<u32, ReadOnly> = input.read_only();
/// ```
/// ```compile_fail
/// use clumsy_compute::memory::{Global, Memory, NoAlias};
/// let values = [1u32; 4];
/// let input = unsafe { Global::<_, NoAlias>::new_noalias(values.as_ptr()) };
/// let _ = unsafe { Memory::read_write(input) };
/// ```
/// ```compile_fail
/// use clumsy_compute::memory::{Global, Memory, NoAlias};
/// let values = [1u32; 4];
/// let input = unsafe { Global::<_, NoAlias>::new_noalias(values.as_ptr()) };
/// unsafe { input.read_only().cast::<u8>().store(0u8); }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct NoAlias;
impl sealed::Access for ReadOnly {}
impl sealed::Access for ReadWrite {}
impl sealed::Access for NoAlias {}
impl sealed::PermissionConversion for ReadOnly {}
impl sealed::PermissionConversion for ReadWrite {}
/// Compile-time access contract, without allocation or lifetime ownership.
pub const trait Access: sealed::Access {
    /// Whether native loads carry the invocation-scoped read-only promise.
    const NO_ALIAS: bool = false;
    /// Native representation; the handle separately retains this access contract.
    type Pointer<T>: Memory<T>;
    /// Access retained after dropping write permission.
    type ReadOnly: Access;

    /// An aligned, non-null placeholder that does not point to backing storage.
    fn dangling_ptr<T>() -> Self::Pointer<T>;
    /// Reinterpret the same address without changing its permission.
    fn cast_ptr<T, U>(pointer: Self::Pointer<T>) -> Self::Pointer<U>;
    /// Project the representation while preserving any stronger read contract.
    fn read_only_ptr<T>(pointer: Self::Pointer<T>) -> <Self::ReadOnly as Access>::Pointer<T>;
}
/// Ordinary permissions that can explicitly regain write access.
/// The private seal excludes [`NoAlias`], including trait-qualified conversions.
pub trait OrdinaryAccess: Access<ReadOnly = ReadOnly> + sealed::PermissionConversion {}
pub trait Writable: OrdinaryAccess {}
const impl Access for ReadOnly {
    type Pointer<T> = *const T;
    type ReadOnly = Self;

    #[inline(always)]
    fn dangling_ptr<T>() -> Self::Pointer<T> {
        core::ptr::dangling()
    }
    #[inline(always)]
    fn cast_ptr<T, U>(pointer: Self::Pointer<T>) -> Self::Pointer<U> {
        pointer.cast()
    }
    #[inline(always)]
    fn read_only_ptr<T>(pointer: Self::Pointer<T>) -> *const T {
        pointer
    }
}
const impl Access for ReadWrite {
    type Pointer<T> = *mut T;
    type ReadOnly = ReadOnly;

    #[inline(always)]
    fn dangling_ptr<T>() -> Self::Pointer<T> {
        core::ptr::dangling_mut()
    }
    #[inline(always)]
    fn cast_ptr<T, U>(pointer: Self::Pointer<T>) -> Self::Pointer<U> {
        pointer.cast()
    }
    #[inline(always)]
    fn read_only_ptr<T>(pointer: Self::Pointer<T>) -> *const T {
        pointer.cast_const()
    }
}
const impl Access for NoAlias {
    const NO_ALIAS: bool = true;
    type Pointer<T> = *const T;
    type ReadOnly = Self;

    #[inline(always)]
    fn dangling_ptr<T>() -> Self::Pointer<T> {
        core::ptr::dangling()
    }
    #[inline(always)]
    fn cast_ptr<T, U>(pointer: Self::Pointer<T>) -> Self::Pointer<U> {
        pointer.cast()
    }
    #[inline(always)]
    fn read_only_ptr<T>(pointer: Self::Pointer<T>) -> *const T {
        pointer
    }
}
impl OrdinaryAccess for ReadOnly {}
impl OrdinaryAccess for ReadWrite {}
impl Writable for ReadWrite {}

/// An offset from the current memory-handle position, with explicit units.
/// Multiplication preserves units. A 32-bit offset times u32 wraps in u32;
/// a usize count on either side uses ordinary usize multiplication and variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelativeOffset {
    /// Count stored elements of the handle's current T, including after a cast.
    Elements(usize),
    /// Count bytes without scaling by the stored element size.
    Bytes(usize),
    /// Count stored elements using a 32-bit offset.
    Elements32(u32),
    /// Count bytes using a 32-bit offset.
    Bytes32(u32),
}

impl RelativeOffset {
    pub const fn size_of<T>() -> Self {
        let size = size_of::<T>();
        if size > u32::MAX as usize {
            Self::Bytes(size)
        } else {
            Self::Bytes32(size as u32)
        }
    }
}

impl core::ops::Mul<u32> for RelativeOffset {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: u32) -> Self {
        match self {
            Self::Elements(n) => Self::Elements(n * rhs as usize),
            Self::Bytes(n) => Self::Bytes(n * rhs as usize),
            Self::Elements32(n) => Self::Elements32(n.wrapping_mul(rhs)),
            Self::Bytes32(n) => Self::Bytes32(n.wrapping_mul(rhs)),
        }
    }
}
impl core::ops::Mul<usize> for RelativeOffset {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: usize) -> Self {
        match self {
            Self::Elements(n) => Self::Elements(n * rhs),
            Self::Bytes(n) => Self::Bytes(n * rhs),
            Self::Elements32(n) => Self::Elements(n as usize * rhs),
            Self::Bytes32(n) => Self::Bytes(n as usize * rhs),
        }
    }
}
impl core::ops::Mul<RelativeOffset> for u32 {
    type Output = RelativeOffset;
    #[inline(always)]
    fn mul(self, rhs: RelativeOffset) -> RelativeOffset {
        rhs * self
    }
}
impl core::ops::Mul<RelativeOffset> for usize {
    type Output = RelativeOffset;
    #[inline(always)]
    fn mul(self, rhs: RelativeOffset) -> RelativeOffset {
        rhs * self
    }
}
/// A bare count is an element offset, so an unsuffixed literal infers as usize;
/// byte and 32-bit offsets are always spelled out as variants.
impl From<usize> for RelativeOffset {
    #[inline(always)]
    fn from(elements: usize) -> Self {
        Self::Elements(elements)
    }
}

/// Compile-time operations supported by one memory-handle backend, not an access proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryCapabilities(u8);
impl MemoryCapabilities {
    pub const NONE: Self = Self(0);
    pub const RAW_POINTER: Self = Self(1 << 0);
    pub const UNALIGNED_LOAD: Self = Self(1 << 1);
    pub const UNALIGNED_STORE: Self = Self(1 << 2);
    /// Four-byte `atomic_load`/`atomic_store`/`atomic_rmw` on this backend. The
    /// shader target supplies a subset of the operations
    /// (`memory/spirv_atomic.rs`).
    pub const ATOMIC_32: Self = Self(1 << 3);
    /// Eight-byte atomics.
    pub const ATOMIC_64: Self = Self(1 << 4);
    /// `atomic_compare_exchange` on this backend.
    pub const ATOMIC_CAS: Self = Self(1 << 5);
    #[inline(always)]
    pub const fn contains(self, capability: Self) -> bool {
        self.0 & capability.0 == capability.0
    }
    #[inline(always)]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Object-safe metadata, independent of the generic `Memory<T>` load/store API.
/// `dtype` recognizes scalar storage only; unknown types report None.
/// `element_layout` describes the stored T, not tensor shape/strides.
pub trait MemoryInfo {
    fn capabilities(&self) -> MemoryCapabilities;
    /// Whether this handle guarantees the requested alignment. Backends with
    /// logical pointers may conservatively return false for stronger alignment.
    fn is_aligned_by(&self, bytes: usize) -> bool;
    fn dtype(&self) -> Option<DType>;
    fn element_layout(&self) -> ElementLayout;
    /// Only recognized scalar dtypes can be compared. Two None values are not equal.
    #[inline(always)]
    fn same_dtype(&self, other: &dyn MemoryInfo) -> bool {
        matches!((self.dtype(), other.dtype()), (Some(a), Some(b)) if a == b)
    }
}
#[inline(always)]
fn check_alignment(bytes: usize) {
    assert!(
        bytes.is_power_of_two(),
        "memory alignment must be a nonzero power of two"
    );
}
// NVPTX unaligned IO is byte-exact emulation, never a native wide access.
const NATIVE_CAPABILITIES: MemoryCapabilities = {
    let pointer = MemoryCapabilities::RAW_POINTER;
    let unaligned = MemoryCapabilities::UNALIGNED_LOAD.union(MemoryCapabilities::UNALIGNED_STORE);
    pointer.union(unaligned).union(ATOMIC_CAPABILITIES)
};
#[cfg(not(clumsy_spirv))]
const ATOMIC_CAPABILITIES: MemoryCapabilities = MemoryCapabilities::ATOMIC_32
    .union(MemoryCapabilities::ATOMIC_64)
    .union(MemoryCapabilities::ATOMIC_CAS);
// Shader words are U32, and LLVM 23's shader encoder has no compare-exchange.
#[cfg(clumsy_spirv)]
const ATOMIC_CAPABILITIES: MemoryCapabilities = MemoryCapabilities::ATOMIC_32;

/// A representation that can be transported as initialized raw bits.
///
/// # Safety
/// Every valid value has no padding, pointers or uninitialized bytes. Self is
/// Copy. Zero-sized transfers are rejected at IO. This does NOT require every bit pattern to be valid:
/// callers of unsafe loads must supply valid encodings (including FP4 padding).
/// No references or arbitrary Copy structs are admitted implicitly.
pub unsafe trait MemoryValue: Copy + 'static {
    /// Require packet alignment for a 16-byte value, even for arrays. Composite
    /// scalars exposed at component alignment can opt out, allowing the backend
    /// to split the transfer without promising more than Rust's alignment.
    const ALIGN_AS_PACKET: bool = true;
}
macro_rules! values { ($($ty:ty),+ $(,)?) => { $(unsafe impl MemoryValue for $ty {})+ }; }
values!(
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    u128,
    i128,
    usize,
    isize,
    f32,
    f64,
    crate::F16,
    crate::BF16,
    crate::F8E4M3FN,
    crate::F8E5M2,
    crate::F8E8M0FNU,
    crate::F4E2M1FN,
    crate::U24,
    crate::F16x2,
    crate::BF16x2,
    crate::F8E4M3FNx2,
    crate::F8E5M2x2,
    crate::F8E4M3FNx4,
    crate::F8E5M2x4,
    crate::F4E2M1FNx2,
    crate::F4E2M1FNx4
);
// Arrays preserve initialized/padding-free element representation. IO rejects
// zero-sized instantiations; device IO additionally restricts transfer widths.
unsafe impl<V: MemoryValue, const N: usize> MemoryValue for [V; N] {}
unsafe impl<T: VectorElement<16>> MemoryValue for Simd128<T> {}
cfg_if::cfg_if! {
    if #[cfg(not(any(clumsy_cuda, clumsy_hip)))] {
        unsafe impl<T: VectorElement<32>> MemoryValue for crate::Simd256<T> {}
        unsafe impl<T: VectorElement<64>> MemoryValue for crate::Simd512<T> {}
    }
}

/// Exact representation equality, not numeric equality or bytewise ordering.
/// Distinguishes signed zeros and compares NaN payloads unchanged. Empty values
/// compare equal. Native-word reads and the remainder stay within each value;
/// MemoryValue supplies initialized, padding-free bytes, not word alignment.
#[inline(always)]
pub fn bitwise_eq<T: MemoryValue>(lhs: &T, rhs: &T) -> bool {
    let lhs = core::ptr::from_ref(lhs).cast::<u8>();
    let rhs = core::ptr::from_ref(rhs).cast::<u8>();
    let len = size_of::<T>();
    let mut at = 0;
    // MemoryValue makes every inspected byte initialized. Integer reads accept
    // every bit pattern, and read_unaligned adds no alignment requirement on T.
    unsafe {
        while len - at >= size_of::<usize>() {
            if lhs.add(at).cast::<usize>().read_unaligned() != rhs.add(at).cast::<usize>().read_unaligned() {
                return false;
            }
            at += size_of::<usize>();
        }
        if len - at >= 4 {
            if lhs.add(at).cast::<u32>().read_unaligned() != rhs.add(at).cast::<u32>().read_unaligned() {
                return false;
            }
            at += 4;
        }
        if len - at >= 2 {
            if lhs.add(at).cast::<u16>().read_unaligned() != rhs.add(at).cast::<u16>().read_unaligned() {
                return false;
            }
            at += 2;
        }
        at == len || lhs.add(at).read() == rhs.add(at).read()
    }
}

/// Participants whose accesses one atomic operation or fence is ordered with.
/// `Workgroup` covers one workgroup, `Device` one GPU, and `System` the host
/// and peer devices as well. NVPTX and AMDGPU honor it (`memory/atomic.rs`). The CPU
/// ignores it: Rust cannot express an LLVM syncscope, so its atomics carry
/// system scope. A shader takes `Workgroup` as its workgroup and both wider scopes
/// as the device (`memory/spirv_atomic.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Workgroup,
    Device,
    System,
}

/// Read-modify-write selections for `Memory::atomic_rmw`. Floating-point values
/// support Add, Sub and Exchange; Min/Max follow the
/// value's signedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicKind {
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

/// Values with a native atomic representation. Bits transfer unchanged; the
/// kind selects width, signedness and the floating-point add instruction.
/// The accessors are named apart from the inherent float `to_bits`, which
/// would otherwise be shadowed on not-yet-inferred literals.
///
/// # Safety
/// The accessors must round-trip every value through the low KIND bits.
pub unsafe trait AtomicValue: MemoryValue {
    #[doc(hidden)]
    const KIND: AtomicKind;
    #[doc(hidden)]
    fn atomic_bits(self) -> u64;
    #[doc(hidden)]
    fn from_atomic_bits(bits: u64) -> Self;
}
macro_rules! atomic_values {
    ($($ty:ty => $kind:ident, |$v:ident| $to:expr, |$b:ident| $from:expr;)+) => { $(
        unsafe impl AtomicValue for $ty {
            const KIND: AtomicKind = AtomicKind::$kind;
            #[inline(always)] fn atomic_bits(self) -> u64 { let $v = self; $to }
            #[inline(always)] fn from_atomic_bits($b: u64) -> Self { $from }
        }
    )+ };
}
atomic_values! {
    u32 => U32, |v| v as u64, |b| b as u32;
    i32 => I32, |v| v as u32 as u64, |b| b as u32 as i32;
    u64 => U64, |v| v, |b| b;
    i64 => I64, |v| v as u64, |b| b as i64;
    f32 => F32, |v| v.to_bits() as u64, |b| f32::from_bits(b as u32);
    f64 => F64, |v| v.to_bits(), |b| f64::from_bits(b);
}
#[cold]
#[inline(never)]
fn unsupported_atomic<V>() -> V {
    panic!("atomic IO is unsupported by this memory backend")
}

/// Required address alignment for an aligned transfer of `V`.
pub const fn alignment<V: MemoryValue>() -> usize {
    if V::ALIGN_AS_PACKET && size_of::<V>() == 16 && align_of::<V>() < 16 {
        16
    } else {
        align_of::<V>()
    }
}
// On AMD the only caller is the debug alignment check in the shared-memory `copy_from`.
#[cfg(all(not(clumsy_spirv), any(not(clumsy_hip), debug_assertions)))]
#[inline(always)]
fn transaction_width(bytes: usize) -> usize {
    if bytes.is_multiple_of(16) {
        16
    } else if bytes.is_multiple_of(8) {
        8
    } else {
        4
    }
}
#[inline(always)]
fn width<V: MemoryValue>() {
    const {
        assert!(size_of::<V>() != 0, "zero-sized memory transfer");
    }
}

/// A typed view, stored by value in algorithms. T defines element-offset units and
/// get/set values; V in load/store defines the transferred value. Cast preserves
/// the exact byte address. get/set leave the current cursor unchanged.
/// Handles are nonowning and Copy; copying a view never extends storage lifetime.
/// No dynamic dispatch, allocation, or per-width method family is required.
pub trait Memory<T>: MemoryInfo + Copy {
    /// Backend operations available for compile-time selection; no runtime probing.
    const CAPABILITIES: MemoryCapabilities;
    type Access: Access;
    type Rebind<U>: Memory<U, Access = Self::Access>;
    type ReadOnly: Memory<T, Access = <Self::Access as Access>::ReadOnly>;
    type ReadWrite: Memory<T, Access = ReadWrite>;
    /// Drop write permission on this view; other aliases are not revoked.
    /// Stronger read contracts such as [`NoAlias`] remain in the projected view.
    fn read_only(self) -> Self::ReadOnly;
    /// Restore write permission without copying the backing.
    /// # Safety
    /// The backing must permit writes. This does not make immutable storage
    /// writable, create exclusivity, or relax any store's alias/lifetime rules.
    /// ```compile_fail
    /// use clumsy_compute::memory::{Global, Memory};
    /// let mut storage=0u32;
    /// let readonly=Global::from(&mut storage as *mut u32).read_only();
    /// let _=readonly.read_write(); // Upgrading permission requires unsafe.
    /// ```
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        Self::Access: OrdinaryAccess;
    /// Raw pointer at the current view position, without a reference or ownership
    /// transfer. It may be uninitialized, unaligned or device-only. Keep the owner
    /// alive; all dereferences retain their validity, space and access obligations.
    /// GPU shared handles convert or reconstruct a generic pointer to their storage.
    /// Pointerless implementations **panic** here; prefer `get/set` or `load/store` for such memory handles.
    /// Use `CAPABILITIES::RAW_POINTER` to check pointer representation support.
    /// For a concrete `*const [T; N]`, use `Memory::as_ptr(&pointer)` to retain
    /// the array pointee rather than selecting the inherent element-pointer method.
    fn as_ptr(&self) -> *const T;
    /// Byte position within a packet of `bytes`, a nonzero power of two.
    /// Native memory uses the address remainder; logical memory uses its
    /// resource-relative offset. This describes packet partitioning, not a
    /// physical alignment guarantee. Pointerless implementations return a
    /// phase only when alignment proves zero, unless they override this query.
    #[inline(always)]
    fn packet_offset(&self, bytes: usize) -> Option<usize> {
        check_alignment(bytes);
        if Self::CAPABILITIES.contains(MemoryCapabilities::RAW_POINTER) {
            cfg_if::cfg_if! {
                if #[cfg(clumsy_spirv)] { Some(crate::spirv::packet_offset(self.as_ptr().cast(), bytes)) }
                else { Some(self.as_ptr().addr() & (bytes - 1)) }
            }
        } else {
            self.is_aligned_by(bytes).then_some(0)
        }
    }
    /// Mutable raw pointer, not an exclusive borrow or proof of initialization.
    /// The caller keeps the backing alive and initializes every byte before a read.
    /// Use `Memory::as_mut_ptr(&pointer)` for a concrete `*mut [T; N]` to retain
    /// the array pointee rather than selecting the inherent element-pointer method.
    /// ```compile_fail
    /// use clumsy_compute::memory::{Global, Memory};
    /// let storage=0u32;
    /// let readonly=Global::from(&storage as *const u32);
    /// let _=readonly.as_mut_ptr(); // No mutable-pointer escape from read-only view.
    /// ```
    #[inline(always)]
    fn as_mut_ptr(&self) -> *mut T
    where
        Self::Access: Writable,
    {
        self.as_ptr().cast_mut()
    }
    // Alignment and capability introspection belong to the MemoryInfo supertrait.
    /// Move this cursor forward by stored T elements, not logical packed lanes.
    /// Does not authorize any subsequent access. Cursors may wrap and still
    /// require a valid address at each IO; built-in handles carry no allocation bounds.
    fn offset_elements(self, elements: usize) -> Self;
    /// Move this cursor forward by bytes, without scaling by `size_of::<T>()` or
    /// changing T or access permissions. No storage is accessed or alignment restored.
    /// Cursors may wrap; built-in handles carry no allocation bounds.
    /// # Safety
    /// Arbitrary byte offsets can produce an unaligned pointer, even for T.
    /// Before subsequent IO or dereferencing, establish the required alignment
    /// for the actual transferred type, or use explicit unaligned IO where supported.
    /// GPU default loads/stores and atomic operations still require alignment.
    /// All lifetime, extent, initialization and access obligations remain unchanged.
    unsafe fn offset_bytes(self, bytes: usize) -> Self;
    /// Move this cursor using explicit element or byte units, preserving its type
    /// and access permissions. The selected backend retains its offset checks.
    /// # Safety
    /// For byte variants, offset_bytes's alignment, extent and access obligations apply.
    /// Neither variant authorizes subsequent IO or establishes initialization.
    #[inline(always)]
    unsafe fn offset_by(self, offset: RelativeOffset) -> Self {
        match offset {
            RelativeOffset::Elements(elements) => self.offset_elements(elements),
            RelativeOffset::Bytes(bytes) => unsafe { self.offset_bytes(bytes) },
            RelativeOffset::Elements32(elements) => self.offset_elements(elements as usize),
            RelativeOffset::Bytes32(bytes) => unsafe { self.offset_bytes(bytes as usize) },
        }
    }
    /// Load one stored T at an offset from this cursor, leaving the cursor unchanged.
    /// A bare count (`usize`, including an unsuffixed literal) counts elements;
    /// `RelativeOffset::Bytes` addresses bytes. Uses the backend-default `load`.
    /// # Examples
    /// ```
    /// use clumsy_compute::memory::{Global, Memory, RelativeOffset};
    /// let mut values = [1u32, 2, 3, 4];
    /// let memory = Global::from(&mut values);
    /// unsafe {
    ///     memory.set(3, 40);
    ///     assert_eq!(memory.get(3), 40);
    ///     assert_eq!(memory.get(RelativeOffset::Bytes(4)), 2);
    /// }
    /// ```
    /// # Safety
    /// `offset_by`'s obligations for the offset, then `load`'s for one T there. A byte
    /// offset that misaligns T is undefined under the GPU aligned-only default IO.
    #[inline(always)]
    unsafe fn get(&self, offset: impl Into<RelativeOffset>) -> T
    where
        T: MemoryValue,
    {
        unsafe { (*self).offset_by(offset.into()).load::<T>() }
    }
    /// Store one T at an offset from this cursor; units follow `get`.
    /// # Safety
    /// `offset_by`'s obligations for the offset, then `store`'s for one T there. A byte
    /// offset that misaligns T is undefined under the GPU aligned-only default IO.
    #[inline(always)]
    unsafe fn set(&self, offset: impl Into<RelativeOffset>, value: T)
    where
        T: MemoryValue,
        Self::Access: Writable,
    {
        unsafe { (*self).offset_by(offset.into()).store::<T>(value) }
    }
    /// Change interpretation, without conversion, allocation or a reference.
    /// Does not certify U encodings or restore alignment after a byte offset.
    fn cast<U>(self) -> Self::Rebind<U>;

    /// Backend-default load: CPU unaligned, GPU aligned. No address inspection.
    /// # Safety
    /// Full initialized readable V, valid encoding, lifetime, address space and
    /// no conflicting writes. GPUs additionally require `alignment::<V>()`.
    #[inline(always)]
    unsafe fn load<V: MemoryValue>(&self) -> V {
        cfg_if::cfg_if! {
            if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] { self.load_aligned() }
            else { if Self::CAPABILITIES.contains(MemoryCapabilities::UNALIGNED_LOAD) {
                self.load_unaligned()
            } else { self.load_aligned() } }
        }
    }
    /// # Safety
    /// load's obligations plus `alignment::<V>()` for the complete transfer.
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V;
    /// Backend-default store. Old contents need not be initialized.
    /// # Safety
    /// Full writable V extent, correct address space/lifetime and no conflicting
    /// accesses or live references invalidated by this write. GPUs require `alignment::<V>()`.
    #[inline(always)]
    unsafe fn store<V: MemoryValue>(&self, value: V)
    where
        Self::Access: Writable,
    {
        cfg_if::cfg_if! {
            if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] { self.store_aligned(value); }
            else { if Self::CAPABILITIES.contains(MemoryCapabilities::UNALIGNED_STORE) {
                self.store_unaligned(value);
            } else { self.store_aligned(value); } }
        }
    }
    /// # Safety
    /// store's obligations plus `alignment::<V>()`. Not atomic or synchronizing.
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        Self::Access: Writable;

    /// Copy `elements` stored T values synchronously, without materializing T.
    /// Transfers use bounded SIMD temporaries (up to 64 bytes on AVX-512 CPU
    /// targets, 32 on AVX2, otherwise 16), following the compile-time ActiveSimd
    /// selection. CPU handles use unaligned IO where supported; other handles
    /// select chunks by effective address alignment. All paths copy exact tails.
    /// Empty copies do not inspect either handle. No allocation,
    /// work distribution, commit/wait or peer synchronization is performed.
    /// This is a non-overlapping copy, not memmove.
    /// Byte-count overflow panics before either handle is accessed.
    /// For native pointers, use `Memory::copy_to(&source, &destination, elements)`
    /// to avoid selecting the pointer's inherent `copy_to` method.
    /// # Safety
    /// Source covers initialized, readable representations of `elements` T
    /// values; destination covers the same writable extent. The regions are
    /// disjoint and valid in their memory spaces, with no conflicting accesses.
    /// Backend physical-word extent rules still apply to subword IO.
    /// ```compile_fail
    /// use clumsy_compute::memory::{Global, Memory};
    /// let source = [1u32; 4]; let destination = [0u32; 4];
    /// unsafe { Global::from(&source).copy_to(&Global::from(&destination), 4); }
    /// ```
    #[inline(always)]
    unsafe fn copy_to<D: Memory<T, Access: Writable>>(&self, destination: &D, elements: usize)
    where
        T: MemoryValue,
    {
        let bytes = element_bytes::<T>(elements);
        if bytes == 0 {
            return;
        }
        let source = (*self).cast::<u8>();
        let destination = (*destination).cast::<u8>();
        let cpu = !cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv));
        let unaligned_load = cpu && <Self::Rebind<u8>>::CAPABILITIES.contains(MemoryCapabilities::UNALIGNED_LOAD);
        let unaligned_store = cpu && <D::Rebind<u8>>::CAPABILITIES.contains(MemoryCapabilities::UNALIGNED_STORE);
        let mut at = 0;
        macro_rules! chunks {
            ($value:ty, $width:expr) => {
                if bytes - at >= $width
                    && (unaligned_load || source.is_aligned_by($width))
                    && (unaligned_store || destination.is_aligned_by($width))
                {
                    while bytes - at >= $width {
                        destination
                            .offset_elements(at)
                            .store(source.offset_elements(at).load::<$value>());
                        at += $width;
                    }
                }
            };
        }
        #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
        {
            if crate::ACTIVE_SIMD_BYTES >= 64 {
                chunks!(crate::Simd512<u8>, 64);
            }
            if crate::ACTIVE_SIMD_BYTES >= 32 {
                chunks!(crate::Simd256<u8>, 32);
            }
        }
        chunks!(Simd128<u8>, 16);
        chunks!(u64, 8);
        chunks!(u32, 4);
        chunks!(u16, 2);
        while at < bytes {
            destination
                .offset_elements(at)
                .store_aligned(source.offset_elements(at).load_aligned::<u8>());
            at += 1;
        }
    }

    /// Explicit byte-aligned access. Prefer a byte view for element-misaligned data.
    /// The default is byte-exact: one byte transfer per value byte, never touching
    /// storage outside the value. CPU and AMDGPU handles override it with native
    /// unaligned IO.
    /// # Safety
    /// Same full extent, initialization, validity and race requirements as
    /// load. Does not make a misaligned source safe to borrow as &T or &V.
    #[inline(always)]
    unsafe fn load_unaligned<V: MemoryValue>(&self) -> V {
        width::<V>();
        let bytes = (*self).cast::<u8>();
        let mut value = core::mem::MaybeUninit::<V>::uninit();
        let destination = value.as_mut_ptr().cast::<u8>();
        let mut byte = 0;
        while byte < size_of::<V>() {
            destination
                .add(byte)
                .write(bytes.offset_elements(byte).load_aligned::<u8>());
            byte += 1;
        }
        value.assume_init()
    }
    /// # Safety
    /// Same writable extent/access requirements as store; byte alignment
    /// suffices. No reference into the destination is constructed.
    #[inline(always)]
    unsafe fn store_unaligned<V: MemoryValue>(&self, value: V)
    where
        Self::Access: Writable,
    {
        width::<V>();
        let bytes = (*self).cast::<u8>();
        let source = core::ptr::from_ref(&value).cast::<u8>();
        let mut byte = 0;
        while byte < size_of::<V>() {
            bytes.offset_elements(byte).store_aligned(source.add(byte).read());
            byte += 1;
        }
    }
    /// Unaligned load that may read every aligned four-byte word the value
    /// spans, which beats byte transfers in CUDA shared memory. Backends without
    /// a wider implementation use byte-exact `load_unaligned`.
    /// # Safety
    /// load_unaligned's obligations, and every word overlapping the value must
    /// be readable: pad staged buffers instead of ending them inside a word.
    #[inline(always)]
    unsafe fn load_unaligned_spanning<V: MemoryValue>(&self) -> V {
        self.load_unaligned()
    }

    /// Atomic read among `scope` with `order` (Relaxed, Acquire or SeqCst).
    /// Atomics use the stored element type, like Rust's typed atomics from a
    /// pointer: `cast` the handle to select another width, so an untyped
    /// literal cannot pick a narrower operation than the cell. Requires
    /// `ATOMIC_32`, plus `ATOMIC_64` for eight-byte T; the default panics.
    /// # Safety
    /// A live, initialized, naturally aligned T in this handle's address space,
    /// with no conflicting non-atomic access. The backing must be writable
    /// memory even for a load: the CPU goes through `AtomicU32::from_ptr` and
    /// friends, whose contract requires validity for reads and writes.
    #[inline(always)]
    unsafe fn atomic_load(&self, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
    {
        let _ = (order, scope);
        unsupported_atomic()
    }
    /// Atomic write with `order` (Relaxed, Release or SeqCst).
    /// # Safety
    /// atomic_load's obligations on a writable extent.
    #[inline(always)]
    unsafe fn atomic_store(&self, value: T, order: Ordering, scope: Scope)
    where
        T: AtomicValue,
        Self::Access: Writable,
    {
        let _ = (value, order, scope);
        unsupported_atomic()
    }
    /// Read-modify-write returning the previous value. SeqCst follows LLVM's PTX
    /// mapping: a sequentially consistent fence, then the acquire operation.
    /// Floating-point Add/Sub are exact IEEE additions on CPU and AMDGPU, while
    /// PTX global-memory F32 addition maps subnormal operands and results to
    /// signed zero. Shared-memory F32 addition and F64 addition retain subnormals.
    /// <https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-atom>
    ///
    /// The shader target supplies Exchange alone for floating-point values and
    /// unsigned Min and Max only (`memory/spirv_atomic.rs`).
    /// # Safety
    /// atomic_store's obligations; floating-point values permit Add, Sub and Exchange.
    #[inline(always)]
    unsafe fn atomic_rmw(&self, op: AtomicOp, value: T, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
        Self::Access: Writable,
    {
        let _ = (op, value, order, scope);
        unsupported_atomic()
    }
    /// Store `desired` when the current bits equal `expected`; returns the
    /// previous value, so success is a bitwise match with `expected`. Requires
    /// `ATOMIC_CAS`. A failed exchange observes at most the load half of `order`.
    /// # Safety
    /// atomic_store's obligations.
    #[inline(always)]
    unsafe fn atomic_compare_exchange(&self, expected: T, desired: T, order: Ordering, scope: Scope) -> T
    where
        T: AtomicValue,
        Self::Access: Writable,
    {
        let _ = (expected, desired, order, scope);
        unsupported_atomic()
    }

    /// Issue an exact copy of `elements` stored T values to a matching typed view.
    /// CPU, shader, AMD and CUDA without native copy support complete synchronously.
    /// Native CUDA copies only issue, not commit/wait. Every backend provides
    /// the same completion API; synchronous backends need no runtime wait.
    /// Use byte views for partial-element tails. Empty copies touch neither backing.
    /// # Safety
    /// Live disjoint regions, no conflicts, transaction alignment (largest of
    /// 16/8/4 dividing the byte count). Bytes must be a multiple of four. Source
    /// remains unchanged and destination unaccessed until completion on CUDA.
    /// Issuing work items commit/wait; peer publication/reuse requires separate barriers.
    #[inline(always)]
    unsafe fn cp_async<D: Memory<T> + AsyncCopyTarget<Self>>(&self, destination: &D, elements: usize) {
        self.cp_async_zfill(destination, elements, elements);
    }
    /// Copy a valid source prefix and zero-fill the remaining destination bytes.
    /// Zero is a byte pattern, not necessarily numerical zero. No ignored-source arithmetic.
    /// # Safety
    /// cp_async's obligations apply; only valid_elements source values need exist.
    /// valid_elements <= elements; the complete destination extent is written.
    /// Shader subword inputs require their complete containing physical words
    /// to be initialized and readable; destination words need no prior initialization.
    #[inline(always)]
    unsafe fn cp_async_zfill<D: Memory<T> + AsyncCopyTarget<Self>>(
        &self,
        destination: &D,
        elements: usize,
        valid_elements: usize,
    ) {
        D::copy(
            self,
            destination,
            element_bytes::<T>(elements),
            element_bytes::<T>(valid_elements),
            L2Prefetch::None,
        );
    }
}

/// Pair-selected byte transport; no blanket fallback for unsupported directions.
pub trait AsyncCopyTarget<S: ?Sized> {
    /// True if this transport can issue copies that require a later commit/wait.
    const NATIVE_CP_ASYNC: bool = false;

    /// # Safety
    /// Memory::cp_async_zfill's extent, alignment, access and completion obligations.
    /// These INTERNAL transport counts are bytes; cp_async counts are stored T elements.
    unsafe fn copy(source: &S, destination: &Self, bytes: usize, valid_bytes: usize, hint: L2Prefetch);
}

/// Advisory read-ahead footprint, independent of alignment and transfer width.
/// A target may fetch one cache line, choose another cache level, or do nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Prefetch {
    None,
    B64,
    B128,
    B256,
}

/// Whether copies from `S` to `D` can overlap computation on this compile target.
pub const fn support_cp_async<S: ?Sized, D: AsyncCopyTarget<S>>() -> bool {
    D::NATIVE_CP_ASYNC
}

#[inline(always)]
pub(crate) fn element_bytes<T>(elements: usize) -> usize {
    const {
        assert!(size_of::<T>() != 0, "zero-sized memory element");
    }
    elements
        .checked_mul(size_of::<T>())
        .expect("memory element extent overflow")
}

/// External global memory on GPUs, native host memory on CPU. One pointer, no
/// allocation or lifetime ownership, Copy.
/// Constructing/casting/offsetting a handle does not make its eventual IO valid.
/// `From` accepts a raw pointer, a slice or an array reference, read-only
/// unless mutable; a slice or array handle addresses the elements and carries
/// neither the lifetime nor the length. One value, or an array as one element,
/// is a raw pointer: `Global::from(&raw mut value)`.
/// [`Global::new_noalias`] instead opts into the stronger [`NoAlias`] input
/// contract; copying or extracting its pointer does not end that obligation.
///
/// On `wasm32` (both browser host and shader donor), a zero upper word keeps
/// the handle eight bytes wide and eight-byte aligned. That preserves the
/// 64-bit host's field offsets in the [shader argument format](crate::shader_arg).
#[cfg_attr(not(target_arch = "wasm32"), repr(transparent))]
#[cfg_attr(target_arch = "wasm32", repr(C, align(8)))]
pub struct Global<T, A: Access = ReadOnly> {
    pointer: A::Pointer<T>,
    #[cfg(target_arch = "wasm32")]
    upper: u32,
}
impl<T, A: Access> Copy for Global<T, A> {}
impl<T, A: Access> Clone for Global<T, A> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access> Global<T, A> {
    #[inline(always)]
    const fn from_pointer(pointer: A::Pointer<T>) -> Self {
        Self {
            pointer,
            #[cfg(target_arch = "wasm32")]
            upper: 0,
        }
    }

    /// Suggest fetching the cache line containing this address. No value is
    /// loaded and no ordering or completion is implied. The hint does not
    /// require `T` alignment or readable padding after the addressed byte.
    /// # Safety
    /// For a nonempty hint the address must identify live global storage.
    #[inline(always)]
    pub unsafe fn prefetch_l2(&self, hint: L2Prefetch) {
        if hint != L2Prefetch::None {
            let pointer = self.as_ptr().cast::<u8>();
            #[cfg(clumsy_cuda)]
            device::prefetch_l2(pointer);
            #[cfg(not(clumsy_cuda))]
            core::intrinsics::prefetch_read_data::<u8, 2>(pointer);
        }
    }

    /// An aligned, non-null handle with no backing storage. Do not load,
    /// store, or offset it. Its address is not a sentinel for testing emptiness.
    #[inline(always)]
    pub const fn dangling() -> Self
    where
        A: [const] Access,
    {
        Self::from_pointer(A::dangling_ptr::<T>())
    }
}
impl<T> Global<T, ReadOnly> {
    /// A read-only handle at `pointer`, also in constant contexts.
    #[inline(always)]
    pub const fn new(pointer: *const T) -> Self {
        Self::from_pointer(pointer)
    }
}
impl<T> Global<T, ReadWrite> {
    /// A writable handle at `pointer`, also in constant contexts.
    #[inline(always)]
    pub const fn new_mut(pointer: *mut T) -> Self {
        Self::from_pointer(pointer)
    }
}
impl<T> Global<T, NoAlias> {
    /// A read-only input with the invocation-scoped [`NoAlias`] contract.
    /// Constructing this handle neither reads the storage nor starts a borrow.
    ///
    /// # Safety
    /// For each enclosing operation or kernel invocation using this handle or
    /// a derived view, uphold [`NoAlias`]'s contract for every physical byte read.
    /// The promise covers the complete invocation, not only an individual load.
    ///
    /// ```compile_fail
    /// use clumsy_compute::memory::{Global, NoAlias};
    /// let value = 1u32;
    /// let input = Global::<_, NoAlias>::new_noalias(&value);
    /// ```
    #[inline(always)]
    pub const unsafe fn new_noalias(pointer: *const T) -> Self {
        Self::from_pointer(pointer)
    }
}
impl<T> From<*const T> for Global<T, ReadOnly> {
    #[inline(always)]
    fn from(p: *const T) -> Self {
        Self::new(p)
    }
}
impl<T> From<*mut T> for Global<T, ReadWrite> {
    #[inline(always)]
    fn from(p: *mut T) -> Self {
        Self::new_mut(p)
    }
}
impl<T> From<&[T]> for Global<T, ReadOnly> {
    #[inline(always)]
    fn from(values: &[T]) -> Self {
        Self::from(values.as_ptr())
    }
}
impl<T> From<&mut [T]> for Global<T, ReadWrite> {
    #[inline(always)]
    fn from(values: &mut [T]) -> Self {
        Self::from(values.as_mut_ptr())
    }
}
impl<T, const N: usize> From<&[T; N]> for Global<T, ReadOnly> {
    #[inline(always)]
    fn from(values: &[T; N]) -> Self {
        Self::from(values.as_ptr())
    }
}
impl<T, const N: usize> From<&mut [T; N]> for Global<T, ReadWrite> {
    #[inline(always)]
    fn from(values: &mut [T; N]) -> Self {
        Self::from(values.as_mut_ptr())
    }
}
impl<T, A: Access> MemoryInfo for Global<T, A> {
    #[inline(always)]
    fn capabilities(&self) -> MemoryCapabilities {
        NATIVE_CAPABILITIES
    }
    #[inline(always)]
    fn dtype(&self) -> Option<DType> {
        <T as OptionalDType>::dtype()
    }
    #[inline(always)]
    fn element_layout(&self) -> ElementLayout {
        ElementLayout::new::<T>()
    }
    #[inline(always)]
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.pointer.is_aligned_by(bytes)
    }
}
impl<T, A: Access> Memory<T> for Global<T, A> {
    const CAPABILITIES: MemoryCapabilities = NATIVE_CAPABILITIES;
    type Access = A;
    type Rebind<U> = Global<U, A>;
    type ReadOnly = Global<T, A::ReadOnly>;
    type ReadWrite = Global<T, ReadWrite>;
    #[inline(always)]
    fn read_only(self) -> Self::ReadOnly {
        Global::from_pointer(A::read_only_ptr(self.pointer))
    }
    #[inline(always)]
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        Global::new_mut(self.pointer.as_ptr().cast_mut())
    }
    #[inline(always)]
    fn as_ptr(&self) -> *const T {
        cfg_if::cfg_if! {
            if #[cfg(clumsy_hip)] { device::global_pointer(self.pointer.as_ptr().cast_mut()).cast_const() }
            else { self.pointer.as_ptr() }
        }
    }
    #[inline(always)]
    fn offset_elements(self, elements: usize) -> Self {
        Self::from_pointer(self.pointer.offset_elements(elements))
    }
    #[inline(always)]
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self::from_pointer(unsafe { self.pointer.offset_bytes(bytes) })
    }
    #[inline(always)]
    fn cast<U>(self) -> Global<U, A> {
        Global::from_pointer(A::cast_ptr::<T, U>(self.pointer))
    }
    #[inline(always)]
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        width::<V>();
        #[cfg(all(any(clumsy_cuda, clumsy_hip), clumsy_noalias_plugin))]
        if A::NO_ALIAS {
            return unsafe { noalias::load::<V, true>(self.pointer.as_ptr().cast()) };
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] { device::global_load(self.as_ptr().cast()) }
            else { self.as_ptr().cast::<V>().read() }
        }
    }
    #[inline(always)]
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        width::<V>();
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] { device::global_store(self.as_ptr().cast_mut().cast(),value); }
            else { self.as_ptr().cast::<V>().cast_mut().write(value); }
        }
    }
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            #[inline(always)] unsafe fn load_unaligned_spanning<V:MemoryValue>(&self) -> V {
                #[cfg(clumsy_noalias_plugin)]
                if A::NO_ALIAS {
                    let pointer = self.pointer.as_ptr().cast::<u8>();
                    let misalignment = pointer.addr() & 3;
                    let base = pointer.wrapping_sub(misalignment);
                    return device::spanning::<V>(misalignment, #[inline(always)] |word| {
                        noalias::load::<u32, true>(base.wrapping_add(word * 4))
                    });
                }
                device::global_spanning_load::<V>(self.as_ptr().cast())
            }
        } else {
            #[inline(always)] unsafe fn load_unaligned<V:MemoryValue>(&self) -> V {
                width::<V>();
                #[cfg(all(clumsy_hip, clumsy_noalias_plugin))]
                if A::NO_ALIAS {
                    return noalias::load::<V, false>(self.pointer.as_ptr().cast());
                }
                self.as_ptr().cast::<V>().read_unaligned()
            }
            #[inline(always)] unsafe fn store_unaligned<V:MemoryValue>(&self, value:V) where A:Writable {
                width::<V>(); self.as_ptr().cast::<V>().cast_mut().write_unaligned(value);
            }
            #[inline(always)] unsafe fn load_unaligned_spanning<V:MemoryValue>(&self) -> V { self.load_unaligned() }
        }
    }
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            #[inline(always)] unsafe fn atomic_load(&self, order:Ordering, scope:Scope) -> T where T:AtomicValue {
                atomic::load(self.as_ptr().cast_mut().cast(), atomic::GLOBAL, order, scope)
            }
            #[inline(always)] unsafe fn atomic_store(&self, value:T, order:Ordering, scope:Scope) where T:AtomicValue, A:Writable {
                atomic::store(self.as_ptr().cast_mut().cast(), atomic::GLOBAL, value, order, scope);
            }
            #[inline(always)] unsafe fn atomic_rmw(&self, op:AtomicOp, value:T, order:Ordering, scope:Scope) -> T where T:AtomicValue, A:Writable {
                atomic::rmw(self.as_ptr().cast_mut().cast(), atomic::GLOBAL, op, value, order, scope)
            }
            #[inline(always)] unsafe fn atomic_compare_exchange(&self, expected:T, desired:T, order:Ordering, scope:Scope) -> T where T:AtomicValue, A:Writable {
                atomic::compare_exchange(self.as_ptr().cast_mut().cast(), atomic::GLOBAL, expected, desired, order, scope)
            }
        } else {
            #[inline(always)] unsafe fn atomic_load(&self, order:Ordering, scope:Scope) -> T where T:AtomicValue {
                native_atomic::load(self.as_ptr().cast_mut(), order, scope)
            }
            #[inline(always)] unsafe fn atomic_store(&self, value:T, order:Ordering, scope:Scope) where T:AtomicValue, A:Writable {
                native_atomic::store(self.as_ptr().cast_mut(), value, order, scope);
            }
            #[inline(always)] unsafe fn atomic_rmw(&self, op:AtomicOp, value:T, order:Ordering, scope:Scope) -> T where T:AtomicValue, A:Writable {
                native_atomic::rmw(self.as_ptr().cast_mut(), op, value, order, scope)
            }
            #[inline(always)] unsafe fn atomic_compare_exchange(&self, expected:T, desired:T, order:Ordering, scope:Scope) -> T where T:AtomicValue, A:Writable {
                native_atomic::compare_exchange(self.as_ptr().cast_mut(), expected, desired, order, scope)
            }
        }
    }
}

macro_rules! native_memory {
    ($pointer:ty,$rebind:ty,$access:ty) => {
        impl<T> MemoryInfo for $pointer {
            #[inline(always)] fn capabilities(&self)->MemoryCapabilities { NATIVE_CAPABILITIES }
            #[inline(always)] fn dtype(&self)->Option<DType> { <T as OptionalDType>::dtype() }
            #[inline(always)] fn element_layout(&self)->ElementLayout { ElementLayout::new::<T>() }
            #[inline(always)] fn is_aligned_by(&self, bytes:usize)->bool {
                check_alignment(bytes);
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_spirv)] { crate::spirv::is_aligned(*self as *const u8, bytes) }
                    else { NATIVE_CAPABILITIES.contains(MemoryCapabilities::RAW_POINTER) && self.addr().is_multiple_of(bytes) }
                }
            }
        }
        impl<T> Memory<T> for $pointer {
            const CAPABILITIES: MemoryCapabilities = NATIVE_CAPABILITIES;
            type Access=$access;
            type Rebind<U>=$rebind;
            type ReadOnly=*const T;
            type ReadWrite=*mut T;
            #[inline(always)] fn read_only(self)->*const T { self as *const T }
            #[inline(always)] unsafe fn read_write(self)->*mut T { self as *mut T }
            #[inline(always)] fn as_ptr(&self)->*const T { *self as *const T }
            #[inline(always)] fn offset_elements(self,elements:usize)->Self {
                const {assert!(size_of::<T>()!=0,"zero-sized memory element");}
                self.wrapping_add(elements)
            }
            #[inline(always)] unsafe fn offset_bytes(self,bytes:usize)->Self {
                self.wrapping_byte_add(bytes)
            }
            #[inline(always)] fn cast<U>(self)->Self::Rebind<U> { self.cast::<U>() }
            #[inline(always)] unsafe fn load_aligned<V:MemoryValue>(&self)->V {
                width::<V>(); (*self).cast::<V>().read()
            }
            #[inline(always)] unsafe fn store_aligned<V:MemoryValue>(&self,value:V) {
                width::<V>(); (*self as *mut V).write(value);
            }
            cfg_if::cfg_if! {
                if #[cfg(clumsy_cuda)] {
                    // Native pointers keep generic addressing: they may name shared memory.
                    #[inline(always)] unsafe fn load_unaligned_spanning<V:MemoryValue>(&self)->V {
                        device::spanning_load::<V>(*self as *const u8)
                    }
                } else {
                    #[inline(always)] unsafe fn load_unaligned<V:MemoryValue>(&self)->V {
                        width::<V>(); (*self).cast::<V>().read_unaligned()
                    }
                    #[inline(always)] unsafe fn store_unaligned<V:MemoryValue>(&self,value:V) {
                        width::<V>(); (*self as *mut V).write_unaligned(value);
                    }
                    #[inline(always)] unsafe fn load_unaligned_spanning<V:MemoryValue>(&self)->V { self.load_unaligned() }
                }
            }
            cfg_if::cfg_if! {
                if #[cfg(any(clumsy_cuda,clumsy_hip))] {
                    #[inline(always)] unsafe fn atomic_load(&self,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        atomic::load(*self as *mut u8,atomic::GENERIC,order,scope)
                    }
                    #[inline(always)] unsafe fn atomic_store(&self,value:T,order:Ordering,scope:Scope) where T:AtomicValue {
                        atomic::store(*self as *mut u8,atomic::GENERIC,value,order,scope);
                    }
                    #[inline(always)] unsafe fn atomic_rmw(&self,op:AtomicOp,value:T,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        atomic::rmw(*self as *mut u8,atomic::GENERIC,op,value,order,scope)
                    }
                    #[inline(always)] unsafe fn atomic_compare_exchange(&self,expected:T,desired:T,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        atomic::compare_exchange(*self as *mut u8,atomic::GENERIC,expected,desired,order,scope)
                    }
                } else {
                    #[inline(always)] unsafe fn atomic_load(&self,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        native_atomic::load(*self as *mut T,order,scope)
                    }
                    #[inline(always)] unsafe fn atomic_store(&self,value:T,order:Ordering,scope:Scope) where T:AtomicValue {
                        native_atomic::store(*self as *mut T,value,order,scope);
                    }
                    #[inline(always)] unsafe fn atomic_rmw(&self,op:AtomicOp,value:T,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        native_atomic::rmw(*self as *mut T,op,value,order,scope)
                    }
                    #[inline(always)] unsafe fn atomic_compare_exchange(&self,expected:T,desired:T,order:Ordering,scope:Scope)->T where T:AtomicValue {
                        native_atomic::compare_exchange(*self as *mut T,expected,desired,order,scope)
                    }
                }
            }
        }
    };
}
native_memory!(*const T, *const U, ReadOnly);
native_memory!(*mut T, *mut U, ReadWrite);

cfg_if::cfg_if! {
    if #[cfg(any(clumsy_cuda, clumsy_hip))] {
        #[cfg_attr(clumsy_hip, path = "memory/amdgpu.rs")]
        mod device;
        #[cfg(clumsy_noalias_plugin)]
        mod noalias;
        mod atomic;
        mod shared;
        pub use shared::SharedMemory;
    }
}
/// Shader view of a workgroup variable. The shader target has logical
/// resources, not addresses, so this is a [`Global`] whose origin is the
/// variable that `shared_memory!` declared; the artifact pass tells it from a
/// storage binding by that origin. Its values pack into U32 words as a
/// storage binding's do.
#[cfg(clumsy_spirv)]
pub type SharedMemory<T, A = ReadWrite> = Global<T, A>;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
mod cpu_copy;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
mod cpu_scratch;
#[cfg(any(clumsy_spirv, test))]
mod spirv_copy;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use cpu_scratch::CpuScratch;
mod launch;
pub use launch::{
    LAUNCH_SHARED_ALIGN,
    LaunchShared,
};
mod workgroup_scratch;
pub use workgroup_scratch::WorkgroupScratch;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[cfg_attr(clumsy_spirv, path = "memory/spirv_atomic.rs")]
mod native_atomic;

/// Order this work item's earlier and later memory accesses with other work items in
/// `scope`. Relaxed is a no-op. NVPTX and AMDGPU emit an LLVM fence at that
/// scope; the CPU uses `core::sync::atomic::fence`. Not a workgroup execution
/// barrier.
#[inline(always)]
pub fn fence(order: Ordering, scope: Scope) {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] { atomic::fence(order, scope) }
        else { native_atomic::fence(order, scope) }
    }
}
mod completion;
mod staged;
pub(crate) use staged::LoopIndex;
mod tile;
pub use completion::{
    Completion,
    CpAsync,
};
pub use tile::TiledCopy;

/// Validate a shared declaration without allocating; exported only for the macro.
#[doc(hidden)]
pub const fn __shared_bytes<T, const N: usize, const ALIGN: usize>() -> usize {
    assert!(size_of::<T>() != 0, "zero-sized shared element");
    assert!(
        ALIGN.is_power_of_two() && ALIGN >= align_of::<T>(),
        "invalid shared alignment"
    );
    let Some(bytes) = N.checked_mul(size_of::<T>()) else {
        panic!("shared extent overflow");
    };
    assert!(
        bytes <= u32::MAX as usize && bytes <= isize::MAX as usize,
        "shared extent too large"
    );
    bytes
}

/// Preserve a known index bound through shader optimization. This optional
/// hint survives until memory accesses are resolved, then becomes an unsigned
/// minimum with `count - 1`. `count` must be a nonzero constant in the shader.
/// It is not required to lower ordinary valid workgroup accesses, and does
/// not establish the extent, lifetime or synchronization of a memory view.
///
/// Every other target returns `index` unchanged and checks the promise only
/// under debug assertions.
/// ```
/// use clumsy_compute::memory::bounded;
/// let lane = 5usize;
/// assert_eq!(bounded(lane - 2, 32), 3);
/// ```
#[inline(always)]
pub fn bounded(index: usize, count: usize) -> usize {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_spirv)] {
            crate::spirv::below(index as u32, count as u32) as usize
        } else {
            debug_assert!(index < count, "index is not below its bound");
            index
        }
    }
}

/// Declare one static GPU workgroup region. Callers at the same GPU site share
/// storage; declarations do not initialize it or synchronize work items. Copy aliases;
/// offset_elements/offset_bytes/cast return views. No escaping references into scratch are supplied. Shared IO
/// remains unsafe. AMDGPU requires the `clumsy-amdgpu` LLVM pass (`--plugin require`
/// in the HSA builder). Static storage needs no launch-sized shared allocation;
/// use `LaunchShared` when the launch supplies the size instead.
///
/// The shader target declares a workgroup variable of U32 words. Ordinary
/// scalar byte spans up to sixteen bytes use the same storage lowering as
/// buffers; supported arithmetic depends on the record's capabilities.
/// Staying inside the extent remains the caller's obligation. Wrapped cursors
/// are allowed when each complete final access stays inside the declaration.
/// Different bytes of one word stay independent between invocations.
/// Alignment queries answer up to four bytes whatever alignment is declared,
/// and one shader record's declarations together must fit the device's workgroup
/// storage grant, each counted in units of sixteen bytes.
/// [`LaunchShared::with_scratch`] can also declare a fixed region under this limit.
///
/// On CPU, declare a stack array in the calling scope and pass its pointer to the
/// algorithm instead of invoking this macro. Keep the array alive for every use
/// of its handles. Use aligned storage for vector/async transfers, and initialize
/// each value before loading it; raw handles carry no bounds or initialization tracking.
/// ```
/// use clumsy_compute::memory::Memory;
/// #[repr(C, align(16))] struct Scratch([core::mem::MaybeUninit<u32>; 4]);
/// let mut storage = Scratch([core::mem::MaybeUninit::uninit(); 4]);
/// let scratch = storage.0.as_mut_ptr().cast::<u32>();
/// unsafe {
///     scratch.set(2, 7);
///     assert_eq!(scratch.get(2), 7);
/// }
/// ```
#[macro_export]
macro_rules! shared_memory {
    ($name:ident: [$ty:ty; $len:expr] $(,)?) => { $crate::shared_memory!($name: [$ty; $len], align = 16); };
    ($name:ident: [$ty:ty; $len:expr], align = $align:expr $(,)?) => {
        #[cfg(any(target_arch = "nvptx64", target_arch = "amdgpu"))]
        let $name: $crate::memory::SharedMemory<$ty> = {
            const { let _ = $crate::memory::__shared_bytes::<$ty, { $len }, { $align }>(); }
            $crate::__cfg_if! {
                if #[cfg(target_arch = "nvptx64")] {
                    let address:u32;
                    if $len == 0 { address=0; } else {
                        unsafe { ::core::arch::asm!(
                            "{{ .shared .align {alignment} .b8 __clumsy_scratch[{bytes}]; mov.u32 {address}, __clumsy_scratch; }}",
                            alignment=const $align, bytes=const $crate::memory::__shared_bytes::<$ty, { $len }, { $align }>(),
                            address=out(reg32)address, options(nostack)); }
                    }
                    unsafe { $crate::memory::SharedMemory::__from_shared(address) }
                } else if #[cfg(target_arch = "amdgpu")] {
                    // A mutable static gives this declaration a non-mergeable identity.
                    // The LLVM pass replaces the marker with a real aligned AS3 global.
                    static mut SITE:u8=0;
                    unsafe extern "C" {
                        fn __clumsy_amdgpu_shared_memory_requires_plugin(site:*mut u8,bytes:usize,alignment:usize)->*mut u8;
                    }
                    let address=if $len==0 { ::core::ptr::null_mut() } else {
                        unsafe { __clumsy_amdgpu_shared_memory_requires_plugin(&raw mut SITE,
                            const { $crate::memory::__shared_bytes::<$ty, { $len }, { $align }>() },const { $align }) }
                    };
                    unsafe { $crate::memory::SharedMemory::__from_shared(address) }
                }
            }
        };
        #[cfg(clumsy_spirv)]
        let $name: $crate::memory::SharedMemory<$ty> = {
            // A mutable static gives this declaration a non-mergeable identity.
            // The artifact pass replaces the marker with a workgroup variable.
            static mut SITE: u8 = 0;
            if $len == 0 {
                $crate::memory::Global::new_mut(::core::ptr::null_mut())
            } else {
                unsafe {
                    $crate::spirv::__workgroup::<$ty>(
                        &raw mut SITE,
                        const { $crate::memory::__shared_bytes::<$ty, { $len }, { $align }>() },
                    )
                }
            }
        };
        #[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]
        ::core::compile_error!("shared_memory! is GPU-only; on CPU declare a stack array and pass its pointer");
    };
}

#[cfg(test)]
mod tests {
    use super::bitwise_eq;

    #[test]
    fn bitwise_equality_preserves_float_representations() {
        let nan = f32::from_bits(0x7fc0_1234);
        let pair = [0.0f32, nan];
        assert_ne!(pair, pair);
        assert!(bitwise_eq(&pair, &pair));
        assert!(!bitwise_eq(&pair, &[-0.0, nan]));
        assert!(!bitwise_eq(&pair, &[0.0, f32::from_bits(0x7fc0_1235)]));
        assert!(bitwise_eq(&[1.0f32, -2.0], &[1.0f32, -2.0]));
    }

    #[test]
    fn bitwise_equality_checks_exact_unaligned_extents() {
        #[repr(align(8))]
        struct Aligned([u8; 48]);
        fn check<const N: usize>() {
            for (left, right) in [(0, 0), (1, 3)] {
                let mut lhs = Aligned([0xa5; 48]);
                let mut rhs = Aligned([0x5a; 48]);
                lhs.0[left..left + N].fill(7);
                rhs.0[right..right + N].fill(7);
                let lhs: &[u8; N] = lhs.0[left..left + N].try_into().unwrap();
                let rhs: &mut [u8; N] = (&mut rhs.0[right..right + N]).try_into().unwrap();
                assert!(bitwise_eq(lhs, rhs));
                for at in 0..N {
                    rhs[at] ^= 1;
                    assert!(!bitwise_eq(lhs, rhs), "length {N}, byte {at}");
                    rhs[at] ^= 1;
                }
            }
        }
        macro_rules! sizes { ($($n:literal),+) => { $(check::<$n>();)+ }; }
        sizes!(0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31);
    }
}
