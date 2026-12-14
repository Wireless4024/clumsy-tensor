#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    ActiveSimd,
    DenseBlock,
    F4E2M1FN,
    F16x2,
    Simd128,
    Simd256,
    Simd512,
    SimdView,
    memory::{
        Global,
        Memory,
        MemoryCapabilities,
        MemoryInfo,
        MemoryValue,
        OrdinaryAccess,
        Writable,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
use std::cell::Cell;
#[repr(C, align(64))]
struct Aligned<T>(T);

// MemoryValue guarantees fully initialized, padding-free representation bytes.
// Packed formats deliberately need not implement numerical equality.
fn bytes<V: MemoryValue>(v: &[V]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast(), core::mem::size_of_val(v)) }
}
fn verify<T, P, M, N, const A: bool>(body: SimdView<'_, T, P, M, A>, tail: SimdView<'_, T, T, N, false>, input: &[T])
where
    T: MemoryValue,
    P: DenseBlock<Element = T> + MemoryValue,
    M: Memory<T>,
    N: Memory<T>,
{
    assert_eq!(body.len() * P::VALUES + tail.len(), input.len());
    assert_eq!(body.len(), input.len() / P::VALUES);
    assert_eq!(tail.len(), input.len() % P::VALUES);
    for i in (0..body.len()).rev() {
        let expected = bytes(&input[i * P::VALUES..(i + 1) * P::VALUES]);
        assert_eq!(bytes(unsafe { body.load(i) }.into_buffer().as_ref()), expected);
        assert_eq!(
            bytes(unsafe { body.load_unchecked(i) }.into_buffer().as_ref()),
            expected
        );
    }
    for i in 0..tail.len() {
        assert_eq!(
            bytes(core::slice::from_ref(&unsafe { tail.load(i) })),
            bytes(&input[body.len() * P::VALUES + i..body.len() * P::VALUES + i + 1])
        );
    }
    for middle in 0..=body.len() {
        let (left, right) = body.split_at(middle);
        assert_eq!(left.len() + right.len(), body.len());
        if !right.is_empty() {
            assert_eq!(
                bytes(unsafe { right.load(0) }.into_buffer().as_ref()),
                bytes(&input[middle * P::VALUES..(middle + 1) * P::VALUES])
            );
        }
        let nested = right.subslice(0..right.len());
        assert_eq!(nested.len(), right.len());
        if !nested.is_empty() {
            assert_eq!(
                bytes(unsafe { nested.load(nested.len() - 1) }.into_buffer().as_ref()),
                bytes(&input[(body.len() - 1) * P::VALUES..body.len() * P::VALUES])
            );
        }
    }
    for middle in 0..=tail.len() {
        let (left, right) = tail.split_at(middle);
        assert_eq!(left.len() + right.len(), tail.len());
        if !right.is_empty() {
            assert_eq!(
                bytes(core::slice::from_ref(&unsafe { right.load(0) })),
                bytes(&input[body.len() * P::VALUES + middle..body.len() * P::VALUES + middle + 1])
            );
        }
    }
    for jobs in 1..=7 {
        let mut seen = vec![0u8; body.len()];
        let per = body.len().div_ceil(jobs);
        for job in 0..jobs {
            let start = (job * per).min(body.len());
            let end = (start + per).min(body.len());
            let partition = body.subslice(start..end);
            for local in 0..partition.len() {
                seen[start + local] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
    }
}

#[test]
fn no_head_all_widths_residues_lengths_and_stored_types() {
    let mut cases = 0;
    macro_rules! check {
        ($packet:ident,$mode:literal,$values:expr) => {{
            let input = $values;
            for len in 0..=129 {
                let memory = Global::from(input);
                let (body, tail) = unsafe { $packet::split_simd::<$mode>(&memory, len) };
                verify(body, tail, &input[..len]);
                cases += 1;
            }
        }};
    }
    macro_rules! run_type {
        ($ty:ty,$value:expr) => {{
            let input = Aligned(core::array::from_fn::<_, 256, _>(|i| $value(i)));
            for offset in [0, 1, 2, 3, 4, 8, 16, 32, 48, 64] {
                if offset % size_of::<$ty>() != 0 {
                    continue;
                }
                let values = &input.0[offset / size_of::<$ty>()..];
                check!(Simd128, false, values);
                check!(Simd256, false, values);
                check!(Simd512, false, values);
                if offset % 16 == 0 {
                    check!(Simd128, true, values);
                }
                if offset % 32 == 0 {
                    check!(Simd256, true, values);
                }
                if offset % 64 == 0 {
                    check!(Simd512, true, values);
                }
            }
        }};
    }
    run_type!(u8, |i| i as u8);
    run_type!(u16, |i| i as u16);
    run_type!(u32, |i| i as u32);
    run_type!(f32, |i| i as f32);
    run_type!(F16x2, |i| F16x2::from_bits((i as u32).wrapping_mul(0x1234_5679)));
    run_type!(F4E2M1FN, |i| F4E2M1FN::from_bits((i as u8) & 15));
    println!("BODY_COVERAGE cases={cases} widths=3 stored_types=6 unaligned_cpu=true");
}

struct Observed<'a, M> {
    inner: M,
    clones: &'a Cell<usize>,
    reads: &'a Cell<usize>,
    queries: &'a Cell<usize>,
}
impl<M: Copy> Copy for Observed<'_, M> {}
#[expect(
    clippy::non_canonical_clone_impl,
    reason = "the counter detects accidental cloning of Copy memory handles"
)]
impl<M: Copy> Clone for Observed<'_, M> {
    fn clone(&self) -> Self {
        self.clones.set(self.clones.get() + 1);
        *self
    }
}
impl<M: MemoryInfo> MemoryInfo for Observed<'_, M> {
    fn capabilities(&self) -> MemoryCapabilities {
        self.inner.capabilities()
    }
    fn dtype(&self) -> Option<clumsy_compute::DType> {
        self.inner.dtype()
    }
    fn element_layout(&self) -> core::alloc::Layout {
        self.inner.element_layout()
    }
    fn is_aligned_by(&self, bytes: usize) -> bool {
        self.queries.set(self.queries.get() + 1);
        self.inner.is_aligned_by(bytes)
    }
}
impl<T, M: Memory<T>> Memory<T> for Observed<'_, M> {
    const CAPABILITIES: clumsy_compute::memory::MemoryCapabilities = M::CAPABILITIES;
    type Access = M::Access;
    type Rebind<U> = M::Rebind<U>;
    type ReadOnly = M::ReadOnly;
    type ReadWrite = M::ReadWrite;
    fn read_only(self) -> Self::ReadOnly {
        self.inner.read_only()
    }
    unsafe fn read_write(self) -> Self::ReadWrite
    where
        Self::Access: OrdinaryAccess,
    {
        self.inner.read_write()
    }
    fn as_ptr(&self) -> *const T {
        self.queries.set(self.queries.get() + 1);
        self.inner.as_ptr()
    }
    fn offset_elements(self, n: usize) -> Self {
        Self {
            inner: self.inner.offset_elements(n),
            ..self
        }
    }
    unsafe fn offset_bytes(self, bytes: usize) -> Self {
        Self {
            inner: self.inner.offset_bytes(bytes),
            ..self
        }
    }
    fn cast<U>(self) -> Self::Rebind<U> {
        self.inner.cast()
    }
    unsafe fn load_aligned<V: MemoryValue>(&self) -> V {
        self.reads.set(self.reads.get() + 1);
        self.inner.load_aligned()
    }
    unsafe fn load_unaligned<V: MemoryValue>(&self) -> V {
        self.reads.set(self.reads.get() + 1);
        self.inner.load_unaligned()
    }
    unsafe fn store_aligned<V: MemoryValue>(&self, v: V)
    where
        Self::Access: Writable,
    {
        self.inner.store_aligned(v);
    }
    unsafe fn store_unaligned<V: MemoryValue>(&self, v: V)
    where
        Self::Access: Writable,
    {
        self.inner.store_unaligned(v);
    }
}
fn fails(f: impl FnOnce()) {
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err());
}

#[test]
fn native_pointer_wrappers_retain_exact_packet_phase() {
    let input = Aligned([0u32; 8]);
    let clones = Cell::new(0);
    let reads = Cell::new(0);
    let queries = Cell::new(0);
    let memory = Observed {
        inner: Global::from(&input.0),
        clones: &clones,
        reads: &reads,
        queries: &queries,
    };
    for phase in 0..4 {
        assert_eq!(memory.offset_elements(phase).packet_offset(16), Some(phase * 4));
    }
    assert_eq!((clones.get(), reads.get()), (0, 0));
}

#[test]
fn empty_ranges_and_rejected_indices_never_touch_memory() {
    let clones = Cell::new(0);
    let reads = Cell::new(0);
    let queries = Cell::new(0);
    let memory = Observed {
        inner: Global::from(core::ptr::null::<u32>()),
        clones: &clones,
        reads: &reads,
        queries: &queries,
    };
    let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 0) };
    assert_eq!((body.len(), tail.len()), (0, 0));
    assert!(body.subslice(0..0).is_empty());
    assert!(body.split_at(0).1.is_empty());
    fails(|| unsafe {
        body.load(0);
    });
    fails(|| unsafe {
        tail.load(0);
    });
    fails(|| {
        let _ = body.subslice(0..1);
    });
    fails(|| {
        let _ = body.split_at(usize::MAX);
    });
    assert_eq!((clones.get(), reads.get(), queries.get()), (0, 0, 0));
    let input = Aligned([0u32; 19]);
    let memory = Observed {
        inner: Global::from(&input.0),
        clones: &clones,
        reads: &reads,
        queries: &queries,
    };
    let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 19) };
    fails(|| unsafe {
        body.load(body.len());
    });
    fails(|| unsafe {
        body.load(usize::MAX);
    });
    fails(|| unsafe {
        tail.load(tail.len());
    });
    fails(|| {
        let _ = body.subslice(core::ops::Range { start: 3, end: 2 });
    });
    fails(|| {
        let _ = body.subslice(0..usize::MAX);
    });
    fails(|| {
        let _ = tail.split_at(tail.len() + 1);
    });
    assert_eq!((clones.get(), reads.get(), queries.get()), (0, 0, 0));
}

#[test]
fn active_width_and_typed_inference_work_without_extension_traits() {
    let input = Aligned(core::array::from_fn::<_, 35, _>(|i| i as f32));
    let memory = Global::from(&input.0);
    let (body, tail) = unsafe { ActiveSimd::split_simd::<true>(&memory, input.0.len()) };
    assert_eq!(body.len() * ActiveSimd::<f32>::VALUES + tail.len(), input.0.len());
    assert_eq!(unsafe { body.load(0) }.into_buffer().as_ref()[0], 0.0);
    let input = Aligned([1u32, 2, 3]);
    let memory = Global::from(&input.0);
    let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 3) };
    assert!(body.is_empty());
    assert_eq!(tail.len(), 3);
    assert_eq!(unsafe { tail.load(2) }, 3);
}

cfg_if::cfg_if! {
    if #[cfg(feature="alloc")] {
        #[test]
        fn metadata_and_reads_copy_handles_to_existing_stack_storage() {
            let clones=Cell::new(0);let reads=Cell::new(0);let queries=Cell::new(0);
            let mut storage=Buffer::<u32,19>::new();let scratch=storage.memory();
            for i in 0..19 {unsafe {scratch.set(i, i as u32);}}
            let memory=Observed{inner:scratch,clones:&clones,reads:&reads,queries:&queries};
            let (body,tail)=unsafe {Simd128::split_simd::<true>(&memory,19)};
            let partition=body.subslice(1..4);let (a,b)=partition.split_at(1);
            let copied=a;let again=a;
            assert_eq!((clones.get(),queries.get(),reads.get()),(0,0,0));
            assert_eq!(copied.len(),again.len());
            assert_eq!(unsafe {a.load(0)}.into_buffer(),[4,5,6,7]);
            assert_eq!(unsafe {b.load(1)}.into_buffer(),[12,13,14,15]);
            assert_eq!(unsafe {tail.load(2)},18);
            unsafe {memory.inner.set(4, 99u32);}
            assert_eq!(unsafe {a.load(0)}.into_buffer()[0],99);
            assert_eq!((clones.get(),queries.get(),reads.get()),(0,0,4));
        }
    }
}
