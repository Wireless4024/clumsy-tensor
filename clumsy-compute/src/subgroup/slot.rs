//! Keep lane membership separate from payload niches and collective control flow.
use core::{
    fmt,
    mem::MaybeUninit,
};

#[derive(Clone, Copy)]
pub(super) struct Slot<T: Copy> {
    active: bool,
    value: MaybeUninit<T>,
}

impl<T: Copy> Slot<T> {
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self {
            active: true,
            value: MaybeUninit::new(value),
        }
    }
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            active: false,
            value: MaybeUninit::uninit(),
        }
    }
    // Release device builds never call this accessor.
    #[cfg(any(debug_assertions, clumsy_host))]
    #[inline(always)]
    pub const fn active(&self) -> bool {
        self.active
    }
    #[cfg(any(clumsy_host, clumsy_hip))]
    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.active
    }
    #[cfg(clumsy_host)]
    #[inline(always)]
    pub const fn is_none(self) -> bool {
        !self.active
    }
    #[inline(always)]
    pub fn get(self) -> Option<T> {
        if self.active {
            Some(unsafe { self.value.assume_init() })
        } else {
            None
        }
    }
    // Test membership directly; Option<&mut T> adds a pointer-niche check on GPUs.
    #[inline(always)]
    pub fn with_mut(&mut self, f: impl FnOnce(&mut T)) {
        if self.active {
            f(unsafe { self.value.assume_init_mut() });
        }
    }
    #[inline(always)]
    pub fn expect(self, message: &str) -> T {
        assert!(self.active, "{message}");
        // Only new/map initialize an active slot. Restriction can only remove it.
        unsafe { self.value.assume_init() }
    }
    #[cfg(clumsy_host)]
    #[inline(always)]
    pub fn unwrap(self) -> T {
        self.expect("subgroup lane has no value")
    }
    #[inline(always)]
    pub fn map<U: Copy>(self, f: impl FnOnce(T) -> U) -> Slot<U> {
        let value = if self.active {
            MaybeUninit::new(f(unsafe { self.value.assume_init() }))
        } else {
            MaybeUninit::uninit()
        };
        Slot {
            active: self.active,
            value,
        }
    }
    #[inline(always)]
    pub fn zip<U: Copy, V: Copy>(self, other: Slot<U>, f: impl FnOnce(T, U) -> V) -> Slot<V> {
        assert!(
            self.active == other.active,
            "subgroup operands have different executing lanes"
        );
        self.map(
            #[inline(always)]
            |a| f(a, other.expect("subgroup operand has no value")),
        )
    }
    #[inline(always)]
    pub fn restrict(self, predicate: Slot<bool>) -> Self {
        let active = self.active && predicate.expect("missing subgroup restriction predicate");
        Self {
            active,
            value: self.value,
        }
    }
}
impl<T: Copy + fmt::Debug> fmt::Debug for Slot<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}
