//! Exact-size CPU ownership, from the global allocator or as pages of the
//! block's own. Layout is the only stored extent.
//! <https://doc.rust-lang.org/std/alloc/fn.dealloc.html>
use crate::{
    LayoutError,
    Result,
    TensorElement,
    TensorError,
};
use std::{
    alloc::{
        Layout,
        alloc,
        dealloc,
    },
    ptr::NonNull,
};

/// From this size on, a block allocated for work in a domain that places its
/// memory takes pages of its own. A smaller block stays in the global
/// allocator and follows first touch: placement pays where memory traffic
/// does, and a mapping for every small block would cost a system call and
/// at least a page each.
#[cfg(target_os = "linux")]
const PLACED_MIN_BYTES: usize = 128 * 1024;

/// No page is smaller, so a weaker alignment marks no block as page-owned
/// and never asks for the page size.
const SMALLEST_PAGE: usize = 4096;

/// Whether a block of this layout is a mapping of its own.
#[cfg(target_os = "linux")]
fn owns_pages(layout: Layout) -> bool {
    layout.size() != 0 && layout.align() >= SMALLEST_PAGE && layout.align() >= clumsy_runtime::pages::page_size()
}
#[cfg(not(target_os = "linux"))]
fn owns_pages(_: Layout) -> bool {
    false
}

/// Exact-size, dtype-independent CPU allocation. New storage is uninitialized;
/// raw writes and unsafe typed reads are available for external kernel authors.
/// Ownership fields cannot be replaced; Drop always uses the original layout.
///
/// A nonempty block whose alignment is at least the page size owns its pages:
/// it is a mapping of its own, which the kernel can place, where every other
/// block comes from the global allocator and shares its pages. The layout
/// says which, so no field does. Page-owned blocks exist on Linux only,
/// where `clumsy_runtime::pages::placement` reads the policy such a block
/// was mapped with and `clumsy_runtime::pages::residency` the memory node of
/// each of its pages.
pub struct CpuAllocation {
    pub(crate) pointer: NonNull<u8>,
    pub(crate) layout: Layout,
}
impl CpuAllocation {
    /// Allocate exactly bytes with the requested power-of-two alignment.
    /// No initialization or element destructors are implied, including for zero bytes.
    ///
    /// On Linux the block owns its pages in two cases. One is an `alignment`
    /// of at least the page size, whatever the caller runs in: such a block
    /// is a mapping and never the global allocator's. The other is work
    /// that runs in a domain that places its memory: [`PoolSelector::Inherit`]
    /// finds the domain, and a [policy] of `Prefer` or `Bind` maps a block of
    /// 128 KiB or more on that domain's memory nodes, whichever thread
    /// writes it first. Its alignment is then the page size, if that is the
    /// stronger.
    ///
    /// [`PoolSelector::Inherit`]: clumsy_runtime::PoolSelector::domain
    /// [policy]: clumsy_runtime::Domain::memory_policy
    pub fn new(bytes: usize, alignment: usize) -> Result<Self> {
        let layout = Layout::from_size_align(bytes, alignment)
            .map_err(|_| TensorError::AllocationLayout { bytes, alignment })?;
        if bytes == 0 {
            return Ok(Self {
                pointer: layout.dangling_ptr(),
                layout,
            });
        }
        #[cfg(target_os = "linux")]
        {
            let home = if bytes >= PLACED_MIN_BYTES {
                clumsy_runtime::PoolSelector::Inherit
                    .domain()
                    .filter(|home| home.memory_policy() != clumsy_runtime::pages::PagePolicy::FirstTouch)
            } else {
                None
            };
            if home.is_some() || owns_pages(layout) {
                return Self::pages(layout, home.as_ref());
            }
        }
        // SAFETY: `layout` was validated by `Layout::from_size_align` and has nonzero size here; null is rejected.
        let pointer =
            NonNull::new(unsafe { alloc(layout) }).ok_or(TensorError::Layout(LayoutError::AllocationFailed))?;
        Ok(Self { pointer, layout })
    }
    /// A mapping of the block's own, placed as `home` asks before any of its
    /// pages exists.
    #[cfg(target_os = "linux")]
    fn pages(layout: Layout, home: Option<&clumsy_runtime::Domain>) -> Result<Self> {
        use anyhow::Context;
        use clumsy_runtime::pages::{
            PagePolicy,
            Pages,
            page_size,
        };
        let (policy, nodes) = home.map_or((PagePolicy::FirstTouch, &[][..]), |home| {
            (home.memory_policy(), home.memory_nodes())
        });
        let alignment = layout.align().max(page_size());
        let placed = Layout::from_size_align(layout.size(), alignment).map_err(|_| TensorError::AllocationLayout {
            bytes: layout.size(),
            alignment,
        })?;
        let pages = Pages::map(placed.size(), placed.align(), policy, nodes)
            .with_context(|| format!("mapping {} bytes of CPU storage under {policy:?}", placed.size()))?;
        Ok(Self {
            pointer: pages.into_raw(),
            layout: placed,
        })
    }
    pub fn from_boxed_slice<T: TensorElement>(values: Box<[T]>) -> Self {
        // A boxed slice is the global allocator's, so its layout must never
        // read as a page-owned block's.
        const { assert!(align_of::<T>() < SMALLEST_PAGE) };
        let layout = Layout::for_value(values.as_ref());
        // Box is nonnull even when empty. Its exact original layout must be
        // retained: an accidentally over-aligned address is not a new contract.
        // SAFETY: `Box::into_raw` never returns null, including for empty slices and zero-sized T.
        let pointer = unsafe { NonNull::new_unchecked(Box::into_raw(values).cast::<T>().cast::<u8>()) };
        Self { pointer, layout }
    }
    pub fn copy(bytes: &[u8], alignment: usize) -> Result<Self> {
        let allocation = Self::new(bytes.len(), alignment)?;
        if !bytes.is_empty() {
            // SAFETY: `allocation` is a fresh, distinct block of exactly `bytes.len()` bytes; u8 has alignment 1.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), allocation.pointer.as_ptr(), bytes.len());
            }
        }
        Ok(allocation)
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn num_bytes(&self) -> usize {
        self.layout.size()
    }
    /// Whether the block is a mapping of its own, whose pages the kernel
    /// places apart from every other block's.
    pub fn owns_pages(&self) -> bool {
        owns_pages(self.layout)
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.pointer.as_ptr()
    }
    /// Raw access only. Do not write through it while references to the data live.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    /// # Safety
    /// T must be nonzero-sized; the byte extent must be a multiple of its size
    /// and the pointer aligned for T. Every element must be fully initialized and
    /// valid as T, with no conflicting writes for the returned reference's lifetime.
    pub unsafe fn slice<T>(&self) -> &[T] {
        core::slice::from_raw_parts(self.pointer.as_ptr().cast(), self.layout.size() / size_of::<T>())
    }
}
impl Drop for CpuAllocation {
    fn drop(&mut self) {
        if self.layout.size() == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        if owns_pages(self.layout) {
            // SAFETY: an owned block with this layout came from `pages`, which gave up a mapping made for this size:
            // `new` sends every such layout there and a Box never has one. Region descriptors stay in
            // `ManuallyDrop` and never drop here.
            drop(unsafe { clumsy_runtime::pages::Pages::from_raw(self.pointer, self.layout.size()) });
            return;
        }
        // SAFETY: an owned nonzero-size allocation that is no mapping came from `alloc(layout)` or a Box with
        // `Layout::for_value`, so `layout` is its original layout. Region descriptors stay in `ManuallyDrop` and
        // never drop here.
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}
impl core::fmt::Debug for CpuAllocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CpuAllocation")
            .field("pointer", &self.pointer)
            .field("layout", &self.layout)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_extent_and_alignment_have_no_length_or_capacity_word() {
        assert_eq!(
            size_of::<CpuAllocation>(),
            size_of::<NonNull<u8>>() + size_of::<Layout>()
        );
        for alignment in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            for bytes in [0, 1, 3, 12, 17, 68, 513] {
                let value = CpuAllocation::new(bytes, alignment).unwrap();
                assert_eq!(value.layout.size(), bytes);
                assert_eq!(value.pointer.as_ptr().addr() % alignment, 0);
                assert!(!value.owns_pages());
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_block_aligned_to_pages_is_a_mapping_of_its_own() {
        use clumsy_runtime::pages::{
            page_size,
            residency,
        };
        let page = page_size();
        // A sandbox may deny the call that tells which node a page is on. It is told as
        // a denial, and the block is then checked without it.
        let written = 1u8;
        let shown = match residency(&raw const written, 1) {
            Ok(_) => true,
            Err(denied) => {
                assert_eq!(denied.kind(), std::io::ErrorKind::PermissionDenied, "{denied}");
                false
            }
        };
        for alignment in [page, 4 * page] {
            let mut value = CpuAllocation::new(2 * page + 3, alignment).unwrap();
            assert!(value.owns_pages());
            assert_eq!((value.num_bytes(), value.layout().align()), (2 * page + 3, alignment));
            assert_eq!(value.as_ptr().addr() % alignment, 0);
            // Fresh pages: none exists until it is written, and the tail of
            // the last page is the block's too.
            if shown {
                assert_eq!(*residency(value.as_ptr(), value.num_bytes()).unwrap(), [None; 3]);
            }
            // SAFETY: the offsets are inside the block.
            unsafe {
                value.as_mut_ptr().write(1);
                value.as_mut_ptr().add(2 * page + 2).write(1);
            }
            if shown {
                let seen = residency(value.as_ptr(), value.num_bytes()).unwrap();
                assert!(seen[0].is_some() && seen[1].is_none() && seen[2].is_some(), "{seen:?}");
            }
            // A copy asks for the same alignment, so it owns its pages too.
            // SAFETY: only the bytes written above are read back.
            let copy = CpuAllocation::copy(unsafe { &value.slice::<u8>()[..1] }, alignment).unwrap();
            assert!(copy.owns_pages() && copy.num_bytes() == 1);
        }
        // An empty block maps nothing, whatever its alignment.
        assert!(!CpuAllocation::new(0, page).unwrap().owns_pages());
    }
}
