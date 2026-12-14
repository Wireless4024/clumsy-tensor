//! Observe actual Memory transfer widths, not only numerical equivalence.
use clumsy_compute::memory::{
    Access,
    Global,
    Memory,
    MemoryCapabilities,
    MemoryInfo,
    MemoryValue,
    OrdinaryAccess,
    Writable,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    ops::Add,
};
use std::cell::Cell;

#[derive(Default)]
struct Transfers {
    packets: Cell<usize>,
    scalars: Cell<usize>,
}
struct Counted<'a, T, A: Access> {
    memory: Global<T, A>,
    transfers: &'a Transfers,
}
impl<T, A: Access> Copy for Counted<'_, T, A> {}
impl<T, A: Access> Clone for Counted<'_, T, A> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, A: Access> MemoryInfo for Counted<'_, T, A> {
    fn capabilities(&self) -> MemoryCapabilities {
        self.memory.capabilities()
    }
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.memory.is_aligned_by(bytes)
    }
    fn dtype(&self) -> Option<clumsy_compute::DType> {
        self.memory.dtype()
    }
    fn element_layout(&self) -> core::alloc::Layout {
        self.memory.element_layout()
    }
}
impl<'a, T, A: Access> Memory<T> for Counted<'a, T, A> {
    const CAPABILITIES: clumsy_compute::memory::MemoryCapabilities = <Global<T, A> as Memory<T>>::CAPABILITIES;
    type Access = A;
    type Rebind<U> = Counted<'a, U, A>;
    type ReadOnly = Counted<'a, T, A::ReadOnly>;
    type ReadWrite = Counted<'a, T, clumsy_compute::memory::ReadWrite>;
    fn read_only(self) -> Self::ReadOnly {
        Counted {
            memory: self.memory.read_only(),
            transfers: self.transfers,
        }
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        A: OrdinaryAccess,
    {
        Counted {
            memory: self.memory.read_write(),
            transfers: self.transfers,
        }
    }
    fn as_ptr(&self) -> *const T {
        self.memory.as_ptr()
    }
    fn offset_elements(self, elements: usize) -> Self {
        Self {
            memory: self.memory.offset_elements(elements),
            transfers: self.transfers,
        }
    }
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self {
            memory: self.memory.offset_bytes(bytes),
            transfers: self.transfers,
        }
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        Counted {
            memory: self.memory.cast(),
            transfers: self.transfers,
        }
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        self.note::<V>();
        self.memory.load_aligned()
    }
    unsafe fn load_unaligned<V: MemoryValue>(&self) -> V {
        self.note::<V>();
        self.memory.load_unaligned()
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        self.note::<V>();
        self.memory.store_aligned(value);
    }
    unsafe fn store_unaligned<V: MemoryValue>(&self, value: V)
    where
        A: Writable,
    {
        self.note::<V>();
        self.memory.store_unaligned(value);
    }
}
impl<T, A: Access> Counted<'_, T, A> {
    fn note<V>(&self) {
        let count = if size_of::<V>() >= 16 {
            &self.transfers.packets
        } else {
            &self.transfers.scalars
        };
        count.set(count.get() + 1);
    }
}

fn check(dims: [usize; 2], sa: [usize; 2], sb: [usize; 2], offsets: [usize; 2], packets: bool) {
    let n = dims[0] * dims[1];
    let extent = |s: [usize; 2]| (dims[0] - 1) * s[0] + (dims[1] - 1) * s[1] + 1;
    let a: Vec<f32> = (0..offsets[0] + extent(sa)).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..offsets[1] + extent(sb)).map(|i| i as f32 * 2.0).collect();
    let mut out = vec![-99.0f32; n + 2];
    let reads = Transfers::default();
    let writes = Transfers::default();
    let left = Counted {
        memory: Global::from(&a[offsets[0]..]),
        transfers: &reads,
    };
    let right = Counted {
        memory: Global::from(&b[offsets[1]..]),
        transfers: &reads,
    };
    let output = Counted {
        memory: Global::from(&mut out[1..]),
        transfers: &writes,
    };
    unsafe {
        RawTensor::new(left, (n, dims, sa)).map2(
            &RawTensor::new(right, (n, dims, sb)),
            &RawTensor::new(output, Contiguous::new(n)),
            &Add,
        );
    }
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            assert_eq!(
                out[1 + i * dims[1] + j],
                a[offsets[0] + i * sa[0] + j * sa[1]] + b[offsets[1] + i * sb[0] + j * sb[1]]
            );
        }
    }
    assert_eq!(out[0], -99.0);
    assert_eq!(out[n + 1], -99.0);
    if packets {
        assert!(reads.packets.get() > 0, "a contiguous axis was silently scalarized");
    }
}
#[test]
fn pitched_rows_and_broadcast_still_use_packets() {
    check([5, 31], [33, 1], [35, 1], [1, 2], true);
    check([5, 31], [33, 1], [0, 1], [1, 0], true);
    check([5, 31], [33, 1], [1, 0], [1, 0], true);
}
#[test]
fn first_axis_contiguity_is_not_lost_to_outer_pitch() {
    check([31, 5], [1, 33], [1, 35], [1, 2], true);
}
