//! A fixed-depth workgroup copy/consume schedule, not a pipeline owner or queue.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all>
use super::CpAsync;

/// Unsigned loop counters. Conversion from a size requires a caller-proven bound;
/// conversion back to usize precedes any storage offset calculation.
pub(crate) trait LoopIndex: Copy + Ord + core::ops::Sub<Output = Self> + core::ops::AddAssign {
    fn from_size(x: usize) -> Self;
    fn size(self) -> usize;
}
macro_rules! index {
    ($t:ty) => {
        impl LoopIndex for $t {
            #[inline(always)]
            fn from_size(x: usize) -> Self {
                x as Self
            }
            #[inline(always)]
            fn size(self) -> usize {
                self as usize
            }
        }
    };
}
index!(u32);
index!(u64);
index!(usize);

// Private test seam, not another public completion domain or owner.
/// # Safety
/// Commit delimits one producer batch; wait<N> completes all but N newer groups.
unsafe trait GroupOps {
    unsafe fn commit_raw();
    unsafe fn wait_group<const N: u32>();
}
unsafe impl GroupOps for CpAsync {
    #[inline(always)]
    unsafe fn commit_raw() {
        CpAsync::commit_raw();
    }
    #[inline(always)]
    unsafe fn wait_group<const N: u32>() {
        CpAsync::wait_group::<N>();
    }
}

impl CpAsync {
    /// Run a one-, two- or three-slot ring of global-to-shared copy batches.
    /// `issue(step, slot)` issues ALL copies for one logical stage, without
    /// committing or waiting. `consume(step, slot)` uses that completed stage.
    /// Both callbacks are workgroup-wide phases, not lane-local callbacks. Storage and
    /// persistent accumulators are borrowed through ordinary closures; this
    /// function owns neither and allocates nothing.
    ///
    /// Prefill at most STAGES-1 slots, issue the next stage before consuming the
    /// oldest, then wait with the exact number of newer groups (0,1,2). A workgroup
    /// barrier publishes the completed stage before consume; a second finishes
    /// all consumers before any slot can be reused. The final wait drains ALL
    /// groups issued here. No dummy stages, zero-fill, padding or tail reads.
    /// STAGES=1 is the serial control. Zero steps performs no callback, commit,
    /// wait or barrier. More slots permit overlap, not a guaranteed speedup.
    ///
    /// CPU, AMD and pre-SM80 copies complete synchronously with the SAME issue/consume order.
    /// CPU tests cannot establish GPU race freedom or catch every omitted wait.
    /// # Safety
    /// All work items of one workgroup execute with common steps/STAGES and consistent
    /// slot storage; no independent early exits. The cp.async domain must be
    /// idle on entry (no uncommitted or pending work), and exclusively controlled
    /// by this call until return: callbacks must not commit/wait, issue unrelated
    /// async work, or retain wait-on-drop guards. All producer work items commit,
    /// including those with no copy transactions. Issue must not access a live
    /// consumer slot or race other producers; slots are disjoint and valid for
    /// their entire transfers. Consume must finish all uses before returning;
    /// no escaping asynchronous readers. Sources stay unchanged until completed.
    /// Callback control flow and any additional collectives satisfy their own
    /// participation contracts. Like raw copies, these are not safe Rust borrows
    /// proving collective execution or lifetime through panic/early termination.
    /// ```
    /// use clumsy_compute::{layout::{Layout,Mapping,ByteOffset},
    ///     memory::{Memory,Global,CpAsync,TiledCopy}};
    /// #[repr(align(16))] struct Input([u32; 12]);
    /// #[repr(align(16))] struct Scratch([u32; 8]);
    /// let input=Input(core::array::from_fn(|i| i as u32));
    /// let mut storage=Scratch([0u32; 8]); // Two 16-byte slots.
    /// let scratch=storage.0.as_mut_ptr();
    /// let mut output=Input([0u32; 12]);
    /// let source=Global::from(&input.0);let destination=Global::from(&mut output.0);
    /// let copy=TiledCopy::<u32,1,16>::new([1,4]);
    /// let layout=Layout::row_major::<u32>([1,4]);
    /// unsafe { CpAsync::staged::<2>(3,
    ///     |step,slot| copy.copy_async(&source,layout.then(ByteOffset(step*16)),
    ///         &scratch,layout.then(ByteOffset(slot*16))),
    ///     |step,slot| copy.copy(&scratch,layout.then(ByteOffset(slot*16)),
    ///         &destination,layout.then(ByteOffset(step*16))),
    /// ); }
    /// assert_eq!(output.0,input.0);
    /// ```
    /// ```compile_fail
    /// use clumsy_compute::memory::CpAsync;
    /// unsafe { CpAsync::staged::<0>(1, |_,_| {}, |_,_| {}); }
    /// ```
    /// ```compile_fail
    /// use clumsy_compute::memory::CpAsync;
    /// unsafe { CpAsync::staged::<4>(1, |_,_| {}, |_,_| {}); }
    /// ```
    #[inline(always)]
    pub unsafe fn staged<const STAGES: usize>(
        steps: usize,
        issue: impl FnMut(usize, usize),
        consume: impl FnMut(usize, usize),
    ) {
        unsafe {
            Self::staged_index::<STAGES, false, _>(steps, issue, consume);
        }
    }

    /// Stage copies with workgroup-shared ordering between issue and consume.
    /// With `UNIFORM` and multiple slots, wait before issuing the next group.
    /// One barrier then publishes this slot and releases the previous one.
    /// The final barrier still releases the last slot before return.
    /// # Safety
    /// All of `staged`'s requirements apply. In addition, neither callback may
    /// rely on these barriers to order cross-work-item global-memory accesses,
    /// including reads that must finish before another work item overwrites them.
    /// Cross-work-item handoffs and reuse ordered here must be in workgroup-shared
    /// storage. The HIP target requires the shared-memory lowering plugin.
    #[inline(always)]
    pub unsafe fn staged_shared<const STAGES: usize, const UNIFORM: bool>(
        steps: usize,
        issue: impl FnMut(usize, usize),
        consume: impl FnMut(usize, usize),
    ) {
        unsafe {
            run::<Self, STAGES, true, UNIFORM, _>(steps, issue, consume);
        }
    }

    /// Same completion contract as `staged`. With `SHARED_ONLY`, the additional
    /// shared-only ordering contract of `staged_shared` also applies.
    #[inline(always)]
    pub(crate) unsafe fn staged_index<const STAGES: usize, const SHARED_ONLY: bool, C: LoopIndex>(
        steps: C,
        issue: impl FnMut(C, usize),
        consume: impl FnMut(C, usize),
    ) {
        unsafe {
            run::<Self, STAGES, SHARED_ONLY, false, C>(steps, issue, consume);
        }
    }
}

// The completion primitive is replaceable in tests so they can inspect group
// ordering without pretending synchronous CPU copies detect missing waits.
#[inline(always)]
unsafe fn run<G: GroupOps, const STAGES: usize, const SHARED_ONLY: bool, const UNIFORM: bool, C: LoopIndex>(
    steps: C,
    mut issue: impl FnMut(C, usize),
    mut consume: impl FnMut(C, usize),
) {
    const {
        assert!(
            STAGES >= 1 && STAGES <= 3,
            "workgroup copy schedule supports 1..=3 stages"
        );
    }
    let zero = C::from_size(0);
    let one = C::from_size(1);
    let mut produce = #[inline(always)]
    |step, slot| {
        issue(step, slot);
        unsafe { G::commit_raw() };
    };
    let barrier = #[inline(always)]
    || unsafe {
        if SHARED_ONLY {
            crate::workgroup::shared_barrier()
        } else {
            crate::workgroup::barrier()
        }
    };
    if steps == zero {
        return;
    }
    if UNIFORM && STAGES > 1 {
        produce(zero, 0);
        let mut next = one;
        if STAGES == 3 && next < steps {
            produce(next, 1);
            next += one;
        }
        // Keep one slot free until the barrier retires its last reader.
        // The other slots hold the oldest batch and up to one newer batch.
        #[cfg_attr(clumsy_cuda, rustc_unroll(2))]
        while next < steps {
            if STAGES == 3 {
                unsafe { G::wait_group::<1>() };
            } else {
                unsafe { G::wait_group::<0>() };
            }
            barrier();
            let write = next.size() % STAGES;
            produce(next, write);
            consume(next - C::from_size(STAGES - 1), (write + 1) % STAGES);
            next += one;
        }
        let last = steps - one;
        if STAGES == 3 && last != zero {
            unsafe { G::wait_group::<1>() };
            barrier();
            let prior = last - one;
            consume(prior, prior.size() % STAGES);
        }
        unsafe { G::wait_group::<0>() };
        barrier();
        consume(last, last.size() % STAGES);
        barrier();
        return;
    }
    let mut issued = zero;
    while issued < steps && issued < C::from_size(STAGES - 1) {
        produce(issued, issued.size());
        issued += one;
    }
    let mut write = issued.size();
    let mut read = 0;
    let mut step = zero;
    while step < steps {
        // Keep the uniform single-slot path straight-line: a conditional
        // here prevents HIP from scheduling those panel loads together.
        if (UNIFORM && STAGES == 1) || issued < steps {
            produce(issued, write);
            issued += one;
            write += 1;
            if write == STAGES {
                write = 0;
            }
        }
        // We have produced min(steps, step + STAGES) groups, mathematically.
        // The newer-group count is min(steps - step - 1, STAGES - 1).
        // Select its bounded wait without relying on a relation between the
        // issued/step counters or narrowing a potentially wide remaining count.
        unsafe {
            let remaining = steps - step;
            if STAGES == 1 || remaining == one {
                G::wait_group::<0>();
            } else if STAGES == 2 || remaining == C::from_size(2) {
                G::wait_group::<1>();
            } else {
                G::wait_group::<2>();
            }
        }
        barrier();
        consume(step, read);
        barrier();
        read += 1;
        if read == STAGES {
            read = 0;
        }
        step += one;
    }
}

cfg_if::cfg_if! {
    if #[cfg(all(test,not(clumsy_cuda)))] {
        mod tests {
    extern crate std;
    use super::*;
    use std::{cell::RefCell,collections::VecDeque,vec::Vec};
    #[derive(Default)]
    struct Trace { pending: VecDeque<(usize,usize)>, issued: Option<(usize,usize)>,
        ready: [Option<usize>;3], commits: usize, waits: Vec<usize>, consumed: usize }
    std::thread_local! { static TRACE: RefCell<Trace> = RefCell::new(Trace::default()); }
    enum Recorded {}
    unsafe impl GroupOps for Recorded {
        unsafe fn commit_raw() { TRACE.with(|t| {
            let mut t=t.borrow_mut(); let item=t.issued.take().expect("missing producer");
            t.pending.push_back(item); t.commits+=1;
        }); }
        unsafe fn wait_group<const N:u32>() { TRACE.with(|t| {
            let mut t=t.borrow_mut(); t.waits.push(N as usize);
            while t.pending.len()>N as usize {
                let(step,slot)=t.pending.pop_front().unwrap();
                assert!(t.ready[slot].replace(step).is_none(),"overwrite a live slot");
            }
        }); }
    }
    fn check<const S:usize, const UNIFORM:bool>(n:usize) {
        TRACE.with(|t|*t.borrow_mut()=Trace::default());
        unsafe { run::<Recorded,S,false,UNIFORM,_>(n,|step,slot|TRACE.with(|t| {
            let mut t=t.borrow_mut();assert_eq!(step,t.commits);assert_eq!(slot,step%S);
            assert!(t.issued.is_none() && t.ready[slot].is_none());
            assert!(!t.pending.iter().any(|&(_,s)|s==slot));
            assert!(t.pending.len()<S);t.issued=Some((step,slot));
        }),|step,slot|TRACE.with(|t| {
            let mut t=t.borrow_mut();assert_eq!(step,t.consumed);
            assert_eq!(t.ready[slot].take(),Some(step),"consume before completion");
            assert_eq!(t.commits,(step+S).min(n));t.consumed+=1;
        })); }
        TRACE.with(|t| { let t=t.borrow();assert_eq!((t.commits,t.consumed),(n,n));
            assert!(t.pending.is_empty() && t.issued.is_none() && t.ready.iter().all(Option::is_none));
            let pending = if UNIFORM { S.saturating_sub(2) } else { S-1 };
            for (step,&wait) in t.waits.iter().enumerate() { assert_eq!(wait,(n-step-1).min(pending)); }
            assert_eq!(t.waits.len(),n);
        });
    }
    #[test]
    fn groups_prefill_drain_and_reuse_without_dummy_stages() {
        for n in 0..130 {
            check::<1,false>(n);check::<2,false>(n);check::<3,false>(n);
            check::<1,true>(n);check::<2,true>(n);check::<3,true>(n);
        }
    }
}
    }
}
