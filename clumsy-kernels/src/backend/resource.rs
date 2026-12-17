use super::ErasedBuffer;
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    DType,
    DynLayout,
    encoding::QuantizedFormat,
};
use std::rc::Rc;

/// Physical byte representation. Decoded value dtype and logical view offsets
/// are separate (`TensorSpec`); an encoded pointer remains at its header/base.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Dense(DType),
    Encoded(QuantizedFormat),
}
impl Format {
    pub fn bytes_for_shape(self, shape: &[usize]) -> Result<usize> {
        let bytes = match self {
            Self::Dense(dtype) => dtype
                .storage_bytes(DynLayout::contiguous(shape)?.numel())
                .ok_or_else(|| anyhow::anyhow!("dense storage extent overflows"))?,
            Self::Encoded(format) => format.bytes_for_shape(shape)?,
        };
        ensure!(bytes <= isize::MAX as usize, "storage extent exceeds isize::MAX");
        Ok(bytes)
    }
}

/// Logical allocation extent and requested alignment. Device implementations
/// may pad physical allocations while retaining this exact exposed byte extent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferSpec {
    format: Format,
    bytes: usize,
    alignment: usize,
}
impl BufferSpec {
    pub fn new(format: Format, bytes: usize, alignment: usize) -> Result<Self> {
        core::alloc::Layout::from_size_align(bytes, alignment)?;
        Ok(Self {
            format,
            bytes,
            alignment,
        })
    }
    pub fn for_shape(format: Format, shape: &[usize], alignment: usize) -> Result<Self> {
        Self::new(format, format.bytes_for_shape(shape)?, alignment)
    }
    pub const fn format(self) -> Format {
        self.format
    }
    pub const fn bytes(self) -> usize {
        self.bytes
    }
    pub const fn alignment(self) -> usize {
        self.alignment
    }
}

/// Initialized execution-owner identity. Equal backend names or hardware
/// ordinals do not make independently initialized owners interchangeable.
#[derive(Clone, Debug)]
pub struct Owner(Rc<usize>);
impl Owner {
    pub(super) fn new() -> Self {
        use core::sync::atomic::{
            AtomicUsize,
            Ordering,
        };
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("initialized owner identity exhausted");
        Self(Rc::new(id))
    }
    /// Process-local identity for detached plans. Unlike an address, it
    /// cannot be recycled while a report outlives the execution owner.
    pub fn id(&self) -> usize {
        *self.0
    }
    pub fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
/// One root logical allocation, shared by every range into it. Never serialized.
#[derive(Clone, Debug)]
pub struct AllocationId(Rc<()>);
impl AllocationId {
    pub(super) fn new() -> Self {
        Self(Rc::new(()))
    }
    pub fn same(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}
impl Access {
    pub const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}
/// Initialization at the declared execution point. Write-only work may consume
/// uninitialized output/scratch but must initialize values before reading them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Initialization {
    Uninitialized,
    Initialized,
}

/// A bounded physical range. Arbitrary byte origins are permitted; each backend
/// admits its own alignment requirements. Fields are checked, but access and
/// initialization are caller declarations, not ownership guards.
#[derive(Clone, Copy)]
pub struct ResourceView<'a> {
    buffer: &'a dyn ErasedBuffer,
    offset: usize,
    bytes: usize,
    access: Access,
    initialization: Initialization,
}
impl<'a> ResourceView<'a> {
    pub fn new(
        buffer: &'a dyn ErasedBuffer,
        offset: usize,
        bytes: usize,
        access: Access,
        initialization: Initialization,
    ) -> Result<Self> {
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= buffer.spec().bytes()),
            "resource range exceeds allocation"
        );
        ensure!(
            !access.reads() || initialization == Initialization::Initialized || bytes == 0,
            "read access requires initialized bytes"
        );
        Ok(Self {
            buffer,
            offset,
            bytes,
            access,
            initialization,
        })
    }
    pub fn buffer(self) -> &'a dyn ErasedBuffer {
        self.buffer
    }
    pub const fn offset(self) -> usize {
        self.offset
    }
    pub const fn bytes(self) -> usize {
        self.bytes
    }
    pub const fn access(self) -> Access {
        self.access
    }
    pub const fn initialization(self) -> Initialization {
        self.initialization
    }
}

/// Checked recovery of a resource at preparation. The concrete Rc and all view
/// facts are retained by the adapter's prepared dispatch. A backend can copy
/// scalar metadata or clone the Rc for its command representation.
pub struct TypedResource<B> {
    pub buffer: Rc<B>,
    pub allocation: AllocationId,
    pub spec: BufferSpec,
    pub offset: usize,
    pub bytes: usize,
    pub access: Access,
    pub initialization: Initialization,
}
