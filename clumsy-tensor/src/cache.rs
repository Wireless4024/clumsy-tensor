//! Fixed-layout TLS allocation caches for Rc/Box owners, separate from TensorPool.
//!
//! [`crate::tls_pool!`] declares one concrete alias, zero-sized allocator, and
//! bounded pointer queue. Only unused allocation memory is retained; Rc/Box still
//! destroy their values normally. Rc allocation reuse waits for the final Weak.
//! These controls affect Tensor's installed owner caches, not custom declarations
//! or numerical TensorPool backing. Each declaration retains at most 512 slots.
//!
//! <https://doc.rust-lang.org/std/alloc/trait.Allocator.html>

/// Enable/disable Tensor header, Storage header, Backprop, and PoolCache queues
/// on this thread. Disabling drains idle slots; live owners remain valid.
pub fn set_enabled(enabled: bool) {
    crate::tensor::TensorHeaderAlloc::set_enabled(enabled);
    crate::tensor::StorageHeaderAlloc::set_enabled(enabled);
    crate::tensor::BackpropAlloc::set_enabled(enabled);
    crate::PoolCache::set_enabled(enabled);
}
/// Release idle host owner slots, not live tensors or TensorPool backing.
pub fn clear() {
    crate::tensor::TensorHeaderAlloc::clear();
    crate::tensor::StorageHeaderAlloc::clear();
    crate::tensor::BackpropAlloc::clear();
    crate::PoolCache::clear();
}
/// Total idle slots in Tensor's installed queues on this thread. The 512-slot
/// limit is per declaration, not an aggregate limit over all declared caches.
pub fn cached_blocks() -> usize {
    let count = crate::tensor::TensorHeaderAlloc::cached_blocks()
        + crate::tensor::StorageHeaderAlloc::cached_blocks()
        + crate::PoolCache::cached_blocks();
    count + crate::tensor::BackpropAlloc::cached_blocks()
}

/// Declare a fixed-layout Rc/Box alias, its zero-sized allocator, and one TLS queue.
/// Use explicit names; only the outer `Rc<T>` or `Box<T>` allocation is interpreted.
/// The contained T must be Sized. Construction uses `new_in(value, AllocatorName)`;
/// an alias does not redirect the standard `new` constructor.
///
/// ```
/// #![feature(allocator_api)]
/// use clumsy_tensor::tls_pool;
/// tls_pool!(Shared, SharedAlloc = Rc<[u8; 13]>);
/// tls_pool!(Owned, OwnedAlloc = Box<[u8; 13]>);
/// let a = Shared::new_in([1; 13], SharedAlloc);
/// let weak = Shared::downgrade(&a);
/// drop(a);
/// assert_eq!(SharedAlloc::cached_blocks(), 0);
/// drop(weak); // Rc retains its allocation until this point.
/// assert_eq!(SharedAlloc::cached_blocks(), 1);
/// let b = Owned::new_in([2; 13], OwnedAlloc);
/// assert_eq!(*b, [2; 13]);
/// ```
///
/// ```compile_fail
/// #![feature(allocator_api)]
/// clumsy_tensor::tls_pool!(Bad, BadAlloc = Rc<[u8]>);
/// ```
/// ```compile_fail
/// #![feature(allocator_api)]
/// clumsy_tensor::tls_pool!(Bad, BadAlloc = Box<dyn core::fmt::Debug>);
/// ```
/// ```compile_fail
/// #![feature(allocator_api)]
/// clumsy_tensor::tls_pool!(Value, ValueAlloc = Rc<u32>);
/// let value: Value = Value::new(3); // Use new_in(3, ValueAlloc).
/// ```
///
/// The actual allocation request is checked against LAYOUT before touching the
/// queue. A mismatch returns AllocError even when caching is disabled. Disabled,
/// full, reentrant, or unavailable TLS caches otherwise fall back to Global.
/// Allocator callbacks do not panic; an invalid unsafe deallocation aborts.
///
/// Rc layout follows the pinned standard library's repr(C) header plus T using
/// Layout::extend/pad_to_align, not `size_of::<Rc<T>>()` or a hardcoded header size.
/// This is an implementation detail: keep the real-Rc layout tests on toolchain
/// updates. Only sized allocation bodies are declared; separately unsizing an
/// existing Rc/Box preserves its original allocation and allocator.
/// <https://doc.rust-lang.org/src/alloc/rc.rs.html>
#[macro_export]
macro_rules! tls_pool {
    ($(#[$attr:meta])* $vis:vis $alias:ident, $allocator:ident = Rc<$ty:ty> $(;)?) => {
        $crate::tls_pool!(@allocator $(#[$attr])* $vis $allocator, $crate::cache::__private::rc_layout::<$ty>());
        $(#[$attr])* $vis type $alias = ::std::rc::Rc<$ty, $allocator>;
    };
    ($(#[$attr:meta])* $vis:vis $alias:ident, $allocator:ident = Box<$ty:ty> $(;)?) => {
        $crate::tls_pool!(@allocator $(#[$attr])* $vis $allocator, ::std::alloc::Layout::new::<$ty>());
        $(#[$attr])* $vis type $alias = ::std::boxed::Box<$ty, $allocator>;
    };
    (@allocator $(#[$attr:meta])* $vis:vis $allocator:ident, $layout:expr) => {
        $(#[$attr])* const _: ::std::alloc::Layout = $layout;
        $(#[$attr])* #[derive(Clone, Copy, Debug)] $vis struct $allocator;
        // Private declarations need not call every generated diagnostic/control.
        $(#[$attr])* #[allow(dead_code)] impl $allocator {
            pub const LAYOUT: ::std::alloc::Layout = $layout;
            pub const LIMIT: usize = $crate::cache::__private::LIMIT;
            pub fn set_enabled(enabled: bool) { $crate::cache::__private::set_enabled::<Self>(enabled); }
            pub fn is_enabled() -> bool { $crate::cache::__private::is_enabled::<Self>() }
            pub fn cached_blocks() -> usize { $crate::cache::__private::cached_blocks::<Self>() }
            pub fn clear() { $crate::cache::__private::clear::<Self>(); }
        }
        // SAFETY: the generated concrete TLS queue has this exact immutable layout.
        $(#[$attr])* unsafe impl $crate::cache::__private::CacheSpec for $allocator {
            const LAYOUT: ::std::alloc::Layout = $layout;
            fn cache() -> &'static ::std::thread::LocalKey<::std::cell::RefCell<$crate::cache::__private::Slots>> {
                ::std::thread_local! {
                    static CACHE: ::std::cell::RefCell<$crate::cache::__private::Slots> = const {
                        ::std::cell::RefCell::new($crate::cache::__private::Slots::new($layout))
                    };
                }
                &CACHE
            }
        }
        // SAFETY: zero-sized clones identify the same cache and Global fallback.
        $(#[$attr])* unsafe impl ::std::alloc::AllocatorClone for $allocator {}
        // SAFETY: blocks come from Global with exactly LAYOUT, directly or via this thread's queue of unused blocks;
        // deallocate aborts on any other layout. Copies of this zero-sized type share the queue and Global fallback.
        $(#[$attr])* unsafe impl ::std::alloc::Allocator for $allocator {
            fn allocate(&self, layout: ::std::alloc::Layout)
                -> ::std::result::Result<::std::ptr::NonNull<[u8]>, ::std::alloc::AllocError> {
                $crate::cache::__private::allocate::<Self>(layout)
            }
            unsafe fn deallocate(&self, pointer: ::std::ptr::NonNull<u8>, layout: ::std::alloc::Layout) {
                // SAFETY: Allocator::deallocate's caller guarantees `pointer` is live from this allocator
                // and that `layout` fits it.
                unsafe { $crate::cache::__private::deallocate::<Self>(pointer, layout); }
            }
        }
    };
}

// Public only for expansion of the exported macro in downstream crates.
#[doc(hidden)]
pub mod __private {
    use std::{
        alloc::{
            AllocError,
            Allocator,
            Global,
            Layout,
        },
        cell::{
            Cell,
            RefCell,
        },
        collections::VecDeque,
        ptr::NonNull,
        thread::LocalKey,
    };
    pub const LIMIT: usize = 512;

    // Mirror of the pinned alloc/src/rc.rs RcInner<()>; never dereferenced or
    // used to reconstruct an Rc. Only Layout arithmetic depends on its fields.
    #[repr(C, align(2))]
    struct RcHeader {
        strong: Cell<usize>,
        weak: Cell<usize>,
    }
    pub const fn rc_layout<T>() -> Layout {
        match Layout::new::<RcHeader>().extend(Layout::new::<T>()) {
            Ok((layout, _)) => layout.pad_to_align(),
            Err(_) => panic!("Rc heap layout overflow"),
        }
    }
    pub struct Slots {
        layout: Layout,
        free: VecDeque<NonNull<u8>>,
        enabled: bool,
    }
    impl Slots {
        pub const fn new(layout: Layout) -> Self {
            Self {
                layout,
                free: VecDeque::new(),
                enabled: true,
            }
        }
    }
    impl Drop for Slots {
        fn drop(&mut self) {
            while let Some(pointer) = self.free.pop_back() {
                // SAFETY: queued pointers are unused Global blocks of exactly `self.layout`, each
                // popped once before freeing.
                unsafe {
                    Global.deallocate(pointer, self.layout);
                }
            }
        }
    }
    /// # Safety
    /// cache() must always identify a concrete TLS queue initialized with LAYOUT.
    /// Slots must contain only unused Global allocations of exactly that layout.
    /// Implementations must not panic, change layout, or invalidate live blocks.
    pub unsafe trait CacheSpec: 'static {
        const LAYOUT: Layout;
        fn cache() -> &'static LocalKey<RefCell<Slots>>;
    }
    pub fn allocate<S: CacheSpec>(layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout != S::LAYOUT {
            return Err(AllocError);
        }
        if layout.size() != 0 {
            let slot = S::cache()
                .try_with(|cache| {
                    let mut slots = cache.try_borrow_mut().ok()?;
                    if slots.enabled { slots.free.pop_back() } else { None }
                })
                .ok()
                .flatten();
            if let Some(pointer) = slot {
                return Ok(NonNull::slice_from_raw_parts(pointer, layout.size()));
            }
        }
        // Limit the reported extent to the declared layout, including on a miss.
        Global
            .allocate(layout)
            .map(|pointer| NonNull::slice_from_raw_parts(pointer.cast(), layout.size()))
    }
    /// # Safety
    /// pointer must be currently allocated through this exact cache allocator;
    /// layout must fit the block. No references may survive invalidation.
    pub unsafe fn deallocate<S: CacheSpec>(pointer: NonNull<u8>, layout: Layout) {
        // Allocator callbacks may not unwind, including on contract violations.
        if layout != S::LAYOUT {
            std::process::abort();
        }
        if layout.size() != 0
            && S::cache()
                .try_with(|cache| {
                    let Ok(mut slots) = cache.try_borrow_mut() else {
                        return false;
                    };
                    if !slots.enabled || slots.free.len() >= LIMIT {
                        return false;
                    }
                    if slots.free.capacity() < LIMIT {
                        let additional = LIMIT - slots.free.len();
                        if slots.free.try_reserve_exact(additional).is_err() {
                            return false;
                        }
                    }
                    slots.free.push_back(pointer);
                    true
                })
                .unwrap_or(false)
        {
            return;
        }
        // SAFETY: per the caller's contract `pointer` is a live Global block of `S::LAYOUT`, which equals `layout`
        // (checked above), and it was not queued.
        unsafe {
            Global.deallocate(pointer, layout);
        }
    }
    pub fn set_enabled<S: CacheSpec>(enabled: bool) {
        let _ = S::cache().try_with(|cache| {
            if let Ok(mut slots) = cache.try_borrow_mut() {
                slots.enabled = enabled;
            }
        });
        if !enabled {
            clear::<S>();
        }
    }
    pub fn is_enabled<S: CacheSpec>() -> bool {
        S::cache()
            .try_with(|cache| cache.try_borrow().is_ok_and(|slots| slots.enabled))
            .unwrap_or(false)
    }
    pub fn cached_blocks<S: CacheSpec>() -> usize {
        S::cache()
            .try_with(|cache| cache.try_borrow().map_or(0, |slots| slots.free.len()))
            .unwrap_or(0)
    }
    pub fn clear<S: CacheSpec>() {
        let free = S::cache()
            .try_with(|cache| {
                cache
                    .try_borrow_mut()
                    .ok()
                    .map(|mut slots| core::mem::take(&mut slots.free))
            })
            .ok()
            .flatten();
        if let Some(mut free) = free {
            while let Some(pointer) = free.pop_back() {
                // SAFETY: the taken queue held unused Global blocks of `S::LAYOUT`, each popped once before freeing.
                unsafe {
                    Global.deallocate(pointer, S::LAYOUT);
                }
            }
        }
    }
}
