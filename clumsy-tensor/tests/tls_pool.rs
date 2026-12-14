#![feature(allocator_ext)]
//! Exercise actual Rc/Box allocator requests rather than a guessed handle layout.
use clumsy_tensor::tls_pool;
use std::{
    alloc::{
        Allocator,
        GlobalAlloc,
        Layout,
        System,
    },
    cell::{
        Cell,
        RefCell,
    },
    hint::black_box,
    rc::{
        Rc,
        Weak,
    },
};

tls_pool!(BytesRc, BytesRcAlloc = Rc<[u8;13]>);
tls_pool!(BytesBox, BytesBoxAlloc = Box<[u8;13]>);
tls_pool!(OtherRc, OtherRcAlloc = Rc<[u8;13]>);
#[repr(align(64))]
struct Wide([u8; 3]);
tls_pool!(WideRc, WideRcAlloc = Rc<Wide>);
tls_pool!(WideBox, WideBoxAlloc = Box<Wide>);
tls_pool!(UnitRc, UnitRcAlloc = Rc<()>);
tls_pool!(UnitBox, UnitBoxAlloc = Box<()>);
tls_pool!(Nested, NestedAlloc = Box<Rc<[u8;13]>>);

struct Count;
thread_local! {
    static ACTIVE:Cell<bool>=const{Cell::new(false)};
    static COUNTS:Cell<[usize;2]>=const{Cell::new([0;2])};
}
fn note(index: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|c| {
            let mut n = c.get();
            n[index] += 1;
            c.set(n);
        });
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(0);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note(1);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
fn measured(work: impl FnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|a| a.set(false));
        }
    }
    COUNTS.with(|c| c.set([0; 2]));
    ACTIVE.with(|a| a.set(true));
    let stop = Stop;
    work();
    drop(stop);
    COUNTS.with(Cell::get)
}

#[test]
fn actual_layouts_include_rc_padding_and_only_the_outer_allocation() {
    BytesRcAlloc::clear();
    BytesBoxAlloc::clear();
    UnitRcAlloc::clear();
    UnitBoxAlloc::clear();
    drop(BytesRc::new_in([1; 13], BytesRcAlloc));
    drop(BytesBox::new_in([2; 13], BytesBoxAlloc));
    let wide = WideRc::new_in(Wide([3; 3]), WideRcAlloc);
    assert_eq!(wide.0, [3; 3]);
    assert_eq!(Rc::as_ptr(&wide).addr() % 64, 0);
    drop(wide);
    let wide = WideBox::new_in(Wide([4; 3]), WideBoxAlloc);
    assert_eq!(wide.0, [4; 3]);
    drop(wide);
    drop(UnitRc::new_in((), UnitRcAlloc));
    drop(UnitBox::new_in((), UnitBoxAlloc));
    let nested = Nested::new_in(Rc::new([5; 13]), NestedAlloc);
    assert_eq!(**nested, [5; 13]);
    drop(nested);
    assert_eq!(NestedAlloc::LAYOUT, Layout::new::<Rc<[u8; 13]>>());
    assert_eq!(BytesBoxAlloc::LAYOUT, Layout::new::<[u8; 13]>());
    assert_eq!(BytesRcAlloc::cached_blocks(), 1);
    assert_eq!(BytesBoxAlloc::cached_blocks(), 1);
    assert_eq!(UnitRcAlloc::cached_blocks(), 1);
    assert_eq!(UnitBoxAlloc::cached_blocks(), 0);
    assert_eq!(size_of::<BytesRcAlloc>(), 0);
    assert_eq!(size_of::<BytesBoxAlloc>(), 0);
    assert_eq!(size_of::<BytesRc>(), size_of::<Rc<[u8; 13]>>());
    assert_eq!(size_of::<BytesBox>(), size_of::<Box<[u8; 13]>>());
}

#[test]
fn warm_rc_and_box_cycles_avoid_global_allocation_and_free() {
    BytesRcAlloc::set_enabled(true);
    BytesBoxAlloc::set_enabled(true);
    drop(BytesRc::new_in([1; 13], BytesRcAlloc));
    drop(BytesBox::new_in([2; 13], BytesBoxAlloc));
    let counts = measured(|| {
        for _ in 0..1000 {
            let a = BytesRc::new_in([1; 13], BytesRcAlloc);
            drop(black_box(a.clone()));
            drop(black_box(a));
            drop(black_box(BytesBox::new_in([2; 13], BytesBoxAlloc)));
        }
    });
    assert_eq!(counts, [0, 0]);
    BytesRcAlloc::set_enabled(false);
    BytesBoxAlloc::set_enabled(false);
    let counts = measured(|| {
        for _ in 0..1000 {
            drop(black_box(BytesRc::new_in([1; 13], BytesRcAlloc)));
            drop(black_box(BytesBox::new_in([2; 13], BytesBoxAlloc)));
        }
    });
    assert_eq!(counts, [2000, 2000]);
    BytesRcAlloc::set_enabled(true);
    BytesBoxAlloc::set_enabled(true);
}

#[test]
fn final_weak_release_not_value_drop_controls_slot_reuse() {
    BytesRcAlloc::clear();
    OtherRcAlloc::clear();
    let a = BytesRc::new_in([1; 13], BytesRcAlloc);
    let pointer = Rc::as_ptr(&a);
    let weak = Rc::downgrade(&a);
    drop(a);
    assert!(weak.upgrade().is_none());
    assert_eq!(BytesRcAlloc::cached_blocks(), 0);
    let b = BytesRc::new_in([2; 13], BytesRcAlloc);
    assert_ne!(Rc::as_ptr(&b), pointer);
    drop(weak);
    assert_eq!(BytesRcAlloc::cached_blocks(), 1);
    let c = BytesRc::new_in([3; 13], BytesRcAlloc);
    assert_eq!(Rc::as_ptr(&c), pointer);
    assert_eq!(*b, [2; 13]);
    assert_eq!(*c, [3; 13]);
    drop((b, c));
    assert_eq!(OtherRcAlloc::cached_blocks(), 0);
    let other = OtherRc::new_in([4; 13], OtherRcAlloc);
    drop(other);
    assert_eq!(OtherRcAlloc::cached_blocks(), 1);
}

#[test]
fn make_mut_cyclic_and_unsizing_preserve_standard_rc_semantics() {
    let mut a = BytesRc::new_in([1; 13], BytesRcAlloc);
    let shared = a.clone();
    Rc::make_mut(&mut a)[0] = 9;
    assert_eq!(a[0], 9);
    assert_eq!(shared[0], 1);
    let weak = Rc::downgrade(&a);
    Rc::make_mut(&mut a)[1] = 8;
    assert!(weak.upgrade().is_none());
    let erased: Rc<dyn core::fmt::Debug, BytesRcAlloc> = a;
    assert!(format!("{erased:?}").contains('9'));
    drop(erased);
    drop(weak);
    drop(shared);
    let erased: Box<dyn core::fmt::Debug, BytesBoxAlloc> = BytesBox::new_in([7; 13], BytesBoxAlloc);
    assert!(format!("{erased:?}").contains('7'));
    drop(erased);
    struct Node {
        myself: Weak<Node, NodeAlloc>,
    }
    tls_pool!(NodeRc, NodeAlloc = Rc<Node>);
    let node = NodeRc::new_cyclic_in(|myself| Node { myself: myself.clone() }, NodeAlloc);
    assert!(Rc::ptr_eq(&node, &node.myself.upgrade().unwrap()));
    let weak = Rc::downgrade(&node);
    drop(node);
    assert_eq!(NodeAlloc::cached_blocks(), 0);
    drop(weak);
    assert_eq!(NodeAlloc::cached_blocks(), 1);
}

#[test]
fn mismatches_and_resize_requests_do_not_consume_or_invalidate_slots() {
    BytesRcAlloc::clear();
    drop(BytesRc::new_in([1; 13], BytesRcAlloc));
    let layout = BytesRcAlloc::LAYOUT;
    assert!(BytesRcAlloc.allocate(Layout::new::<[u8; 13]>()).is_err());
    assert!(
        BytesRcAlloc
            .allocate(Layout::from_size_align(layout.size(), 64).unwrap())
            .is_err()
    );
    assert_eq!(BytesRcAlloc::cached_blocks(), 1);
    let pointer = BytesRcAlloc.allocate(layout).unwrap().cast::<u8>();
    unsafe {
        pointer.as_ptr().write_bytes(0xa5, layout.size());
        let bigger = Layout::from_size_align(layout.size() + 8, layout.align()).unwrap();
        let smaller = Layout::from_size_align(layout.size() - 8, layout.align()).unwrap();
        assert!(BytesRcAlloc.grow(pointer, layout, bigger).is_err());
        assert!(BytesRcAlloc.shrink(pointer, layout, smaller).is_err());
        assert_eq!(pointer.as_ptr().read(), 0xa5);
        BytesRcAlloc.deallocate(pointer, layout);
        let pointer = BytesRcAlloc.allocate_zeroed(layout).unwrap().cast::<u8>();
        assert!(
            core::slice::from_raw_parts(pointer.as_ptr(), layout.size())
                .iter()
                .all(|&x| x == 0)
        );
        BytesRcAlloc.deallocate(pointer, layout);
    }
    assert_eq!(BytesRcAlloc::cached_blocks(), 1);
}

#[test]
fn bounds_thread_isolation_and_clear_leave_live_objects_intact() {
    BytesBoxAlloc::set_enabled(true);
    BytesBoxAlloc::clear();
    let values = (0..600)
        .map(|_| BytesBox::new_in([6; 13], BytesBoxAlloc))
        .collect::<Vec<_>>();
    drop(values);
    assert_eq!(BytesBoxAlloc::cached_blocks(), BytesBoxAlloc::LIMIT);
    let live = BytesBox::new_in([9; 13], BytesBoxAlloc);
    BytesBoxAlloc::clear();
    assert_eq!(*live, [9; 13]);
    drop(live);
    assert_eq!(BytesBoxAlloc::cached_blocks(), 1);
    BytesBoxAlloc::set_enabled(false);
    std::thread::spawn(|| {
        assert!(BytesBoxAlloc::is_enabled());
        assert_eq!(BytesBoxAlloc::cached_blocks(), 0);
        drop(BytesBox::new_in([8; 13], BytesBoxAlloc));
        assert_eq!(BytesBoxAlloc::cached_blocks(), 1);
    })
    .join()
    .unwrap();
    assert!(!BytesBoxAlloc::is_enabled());
    assert_eq!(BytesBoxAlloc::cached_blocks(), 0);
    BytesBoxAlloc::set_enabled(true);
}

#[test]
fn value_destructors_run_before_memory_enters_the_cache() {
    struct Value(Rc<Cell<usize>>);
    impl Drop for Value {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    tls_pool!(ValueRc, ValueAlloc = Rc<Value>);
    let count = Rc::new(Cell::new(0));
    let value = ValueRc::new_in(Value(count.clone()), ValueAlloc);
    let weak = Rc::downgrade(&value);
    drop(value);
    assert_eq!(count.get(), 1);
    assert_eq!(ValueAlloc::cached_blocks(), 0);
    drop(weak);
    assert_eq!(ValueAlloc::cached_blocks(), 1);
    assert_eq!(Rc::strong_count(&count), 1);
    ValueAlloc::clear();
    assert_eq!(count.get(), 1);
}

#[test]
fn send_box_can_return_to_another_threads_cache() {
    BytesBoxAlloc::set_enabled(true);
    BytesBoxAlloc::clear();
    let value = BytesBox::new_in([9; 13], BytesBoxAlloc);
    std::thread::spawn(move || {
        assert_eq!(BytesBoxAlloc::cached_blocks(), 0);
        assert_eq!(*value, [9; 13]);
        drop(value);
        assert_eq!(BytesBoxAlloc::cached_blocks(), 1);
    })
    .join()
    .unwrap();
    assert_eq!(BytesBoxAlloc::cached_blocks(), 0);
}

#[test]
fn reentrancy_and_tls_teardown_fall_back_without_panicking() {
    use clumsy_tensor::cache::__private::CacheSpec;
    BytesRcAlloc::clear();
    BytesRcAlloc::cache().with(|queue| {
        let held = queue.borrow_mut();
        drop(BytesRc::new_in([1; 13], BytesRcAlloc));
        drop(held);
        assert_eq!(BytesRcAlloc::cached_blocks(), 0);
    });
    std::thread::spawn(|| {
        thread_local! {static LATE:RefCell<Option<BytesRc>>=const{RefCell::new(None)};}
        LATE.with(|late| assert!(late.borrow().is_none()));
        drop(BytesRc::new_in([1; 13], BytesRcAlloc));
        LATE.with(|late| *late.borrow_mut() = Some(BytesRc::new_in([2; 13], BytesRcAlloc)));
        drop(BytesRc::new_in([3; 13], BytesRcAlloc));
    })
    .join()
    .unwrap();
}
