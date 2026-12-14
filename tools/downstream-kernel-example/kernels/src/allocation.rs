//! The ordinary downstream launch exercises the same allocator as device callers.
use alloc::{
    boxed::Box,
    vec,
    vec::Vec,
};
use core::cell::Cell;

#[repr(align(4096))]
struct Aligned(u32);
#[repr(align(64))]
struct Dropped<'a>(u32, &'a Cell<u32>);
impl Drop for Dropped<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() + 1);
    }
}

pub(super) fn check(input: u32) {
    let boxed = Box::new(Aligned(input));
    let address = (&*boxed as *const Aligned).addr();
    assert_eq!(unsafe { core::ptr::read_volatile(&address) } % 4096, 0);
    assert_eq!(unsafe { core::ptr::read_volatile(&boxed.0) }, input);
    drop(boxed);

    let dropped = Cell::new(0);
    let mut values = Vec::new();
    for i in 0..37 {
        values.push(Dropped(input + i, &dropped));
    }
    values.shrink_to_fit();
    let address = values.as_ptr().addr();
    assert_eq!(unsafe { core::ptr::read_volatile(&address) } % 64, 0);
    for (i, value) in values.iter().enumerate() {
        assert_eq!(unsafe { core::ptr::read_volatile(&value.0) }, input + i as u32);
    }
    drop(values);
    assert_eq!(dropped.get(), 37);

    let mut bytes = vec![0u8; 257];
    assert!(
        bytes
            .iter()
            .all(|value| unsafe { core::ptr::read_volatile(value) } == 0)
    );
    bytes[256] = 7;
    assert_eq!(bytes[256], 7);
    drop(bytes);

    // Above even the largest supported inline-rank configuration.
    let dims = vec![1usize; 256];
    let layout = clumsy_compute::DynLayout::contiguous(&dims).unwrap();
    assert!(!layout.is_inline());
    let cloned = layout.clone();
    drop(layout);
    assert_eq!(cloned.rank(), 256);
    assert_eq!(cloned.numel(), 1);
    assert_eq!(cloned.offset(&vec![0; 256]).unwrap(), 0);
}
