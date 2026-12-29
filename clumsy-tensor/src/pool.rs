//! Bounded, thread-local recycling of exact-size CPU/CUDA/HIP allocation owners.
//! No dtype, shape, graph, or initialized-value promise belongs to the free list.
//! <https://doc.rust-lang.org/std/alloc/trait.GlobalAlloc.html>
use crate::storage::Allocation;
use crate::{
    CpuAllocation,
    DeviceRef,
    Result,
    Storage,
    TensorElement,
    TensorError,
};
use std::{
    cell::RefCell,
    rc::{
        Rc,
        Weak,
    },
};

mod cache;
mod import;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use import::unwritten;
mod scope;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) use scope::upload_metadata;
pub(crate) use scope::{
    allocate,
    current,
    current_for,
    in_scope,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
mod pinned;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use pinned::PinnedTensor;
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
pub(crate) mod card;
pub(crate) mod host;
mod loading;
pub use cache::PoolCache;
pub(crate) use cache::PooledBox;
pub use host::{
    HostBuffer,
    HostBufferRead,
    HostBufferWriter,
};
pub use loading::{
    FileImport,
    FileLoadBuffers,
    FileLoadCapacity,
    FileRange,
    Fp8FileRegion,
    HostBufferCapacity,
    HostBuffers,
    UploadStream,
};

// Bound metadata as well as bytes, including workloads with many tiny sizes.
const MAX_CACHED_BLOCKS: usize = 128;
const CPU_ALIGNMENT: usize = 16;

/// Activity of one shared CPU/CUDA/HIP allocation pool.
///
/// Hits and misses are cumulative; cached counts describe the idle inventory at
/// the time of the snapshot. Checked-out allocations, live tensors, Rust metadata
/// and a GPU driver's own allocation cache are outside these byte/block counts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PoolStats {
    /// Nonempty requests satisfied by an idle block of the exact size, owner
    /// and home domain.
    pub hits: usize,
    /// Validated nonempty requests without a matching idle block, before allocation.
    /// A subsequent allocation failure still counts as a miss.
    pub misses: usize,
    /// Payload bytes currently available for reuse; excludes all live backing.
    pub cached_bytes: usize,
    /// Idle allocation owners currently retained, at most 128.
    pub cached_blocks: usize,
}

/// Demand after matching a batch against the pool's current idle inventory.
#[derive(Debug)]
pub struct AllocationPlan {
    pub additional_bytes: u64,
    /// Request indices backed by distinct idle allocations, in request order.
    pub reused: Box<[usize]>,
}

#[derive(Debug)]
pub(crate) struct State {
    free: Vec<Bucket>,
    recent: usize,
    limit: usize,
    stats: PoolStats,
}
// Every admitted CPU block is at least sixteen-byte aligned. Select an execution
// owner, an exact byte count and a home once; a hit simply pops its bin, with no
// block scan. Exact sizes let callers initialize precisely the requested extent
// before publication; a larger backing would also need its unused tail initialized.
//
// The bins are kept in this order, and trimming takes the last one first: an
// owner's largest blocks go before its smaller ones, whatever their homes.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Key {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    owner: usize,
    bytes: usize,
    home: u64,
}

/// The home of a block acquired on the calling thread now: the serial of the
/// domain its work is selected to run in, and zero for none.
///
/// An idle CPU block returns only to work selected for the domain it was
/// acquired for, so a block the pool allocates for one domain, with the
/// pages that domain's workers wrote or its memory policy placed, is never
/// handed to another. The home says where the block was asked for and not
/// where its pages are: an output written inline or imported is first
/// written by the thread that polls the work, a block under 128 KiB follows
/// first touch under every policy, and an adopted block keeps the pages it
/// came with. No CPU domain places GPU memory, whose home is always zero.
fn home(device: DeviceRef<'_>) -> u64 {
    match device {
        DeviceRef::Cpu => clumsy_runtime::PoolSelector::Inherit
            .domain()
            .map_or(0, |domain| domain.serial()),
        #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
        _ => 0,
    }
}
impl Key {
    /// The bin of a request made here, now.
    fn here(bytes: usize, device: DeviceRef<'_>) -> Self {
        Self::new(bytes, device, home(device))
    }
    fn new(bytes: usize, _device: DeviceRef<'_>, home: u64) -> Self {
        Self {
            bytes,
            home,
            #[cfg(any(feature = "cuda", feature = "hip"))]
            owner: match _device {
                DeviceRef::Cpu => 0,
                // Each execution owner creates its own stream. Cached/live blocks
                // retain it; a stale identity can occur only in an empty, reusable bin.
                #[cfg(feature = "cuda")]
                DeviceRef::Cuda(device) => std::rc::Rc::as_ptr(device.stream()).addr(),
                #[cfg(feature = "hip")]
                DeviceRef::Hip(device) => std::rc::Rc::as_ptr(device.stream()).addr(),
                #[cfg(feature = "dynamic")]
                DeviceRef::Dynamic(device) => (device.erased() as *const dyn clumsy_kernels::backend::ErasedDevice)
                    .cast::<()>()
                    .addr(),
            },
        }
    }
}
// Empty bins stay warm but bounded; no tensor dtype or shape is retained.
#[derive(Debug)]
struct Bucket {
    key: Key,
    free: Vec<Allocation>,
}
impl State {
    fn bucket(&self, key: Key) -> core::result::Result<usize, usize> {
        // Repeated sizes use the recent bin; sorted keys bound other lookups.
        // Empty bins retain capacity for reuse and are pruned only on insertion.
        if self.free.get(self.recent).is_some_and(|bucket| bucket.key == key) {
            Ok(self.recent)
        } else {
            self.free.binary_search_by_key(&key, |bucket| bucket.key)
        }
    }
}

/// A local cache that retains idle CPU/CUDA/HIP backing for later allocations.
///
/// For training, pass a clone to [`crate::GradStore::with_pool`]. Fresh forward
/// graphs produce new intermediate identities, but their detached backward
/// scratch and ordinary derivative outputs can reuse backing of the same byte
/// size after the previous users finish. [`Self::scope`] selects the same pool
/// for ordinary operation outputs and detached functional derivatives.
/// Persistent leaf-gradient slots keep their own buffers separately.
/// This reduces repeated scratch allocation; it does not pool every Tensor,
/// graph node, optimizer state or host collection created by training.
///
/// The pool starts empty. Its budget limits **idle payload bytes**, not live
/// tensors or total process/device memory; zero disables retention. Clones share
/// the inventory and counters on the same thread, not a synchronized worker pool.
/// A lease or published Storage owns its backing until final release, including
/// any Tensor aliases. Unlike a bump arena, there is no bulk reset that invalidates
/// live values. Dropping the last pool handle also leaves outstanding values valid.
///
/// CPU blocks have at least sixteen-byte base alignment, CUDA blocks keep
/// 256-byte alignment, and HIP alignment is checked from its address. Sizes are
/// never padded. Bins select byte count, execution owner and home, not dtype/shape.
/// The same GPU ordinal is not the same execution owner. At most 128 idle blocks
/// are retained; a request beyond the budget can still allocate normally.
///
/// A CPU block's home is the [domain](clumsy_runtime::Domain) its work is
/// selected to run in when it is acquired, as
/// [`PoolSelector::domain`](clumsy_runtime::PoolSelector::domain) finds it, or
/// none. An idle block serves requests of the same home only and is a miss
/// for every other, so a block the pool allocates for one domain is not
/// handed to another. Blocks whose domain has ended match no later request:
/// they stay idle, counted in the budget and among the 128, until the pool
/// is trimmed or cleared. Clear a pool that outlives the runtime it served.
///
/// Checkout does not clear memory. Initialize all values before publishing a
/// Storage. A pool hit retains the GPU allocation owner and adds no host wait.
/// Native graphs must not use pooled addresses: acquire rejects a capturing
/// stream. Backing that a captured graph does hold is not kept when its tensor
/// is released. Implicit scope selection bypasses the pool during native resource
/// recording and capture, preserving the driver's direct allocation sequence.
///
/// ```
/// use clumsy_tensor::{TensorPool,Device,Tensor,DynLayout};
/// let pool=TensorPool::new(1024*1024);
/// let mut block=pool.acquire(16,Device::Cpu.as_ref())?;
/// let ptr=block.cpu_mut()?.as_mut_ptr().cast::<f32>();
/// unsafe { for i in 0..4 {ptr.add(i).write(i as f32);} }
/// let storage=unsafe {block.into_storage::<f32>()?};
/// let tensor=Tensor::from_storage(storage,DynLayout::contiguous(&[4])?,0)?;
/// assert_eq!(tensor.as_slice::<f32>()?,[0.,1.,2.,3.]);
/// drop(tensor); // Final storage release, not each view/handle drop.
/// assert_eq!(pool.stats().cached_bytes,16);
/// pool.clear();
/// # Ok::<(),clumsy_tensor::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct TensorPool(Rc<RefCell<State>>);
impl TensorPool {
    /// Reuse backing for ordinary unary and binary pointwise, F32/F64 sum, fill
    /// and copy outputs while polling `work`. Sorting rows wider than 4096 also
    /// reuses one output-sized temporary, not the result. The caller supplies the
    /// idle-byte budget and keeps the pool across requests; nested scopes restore
    /// the enclosing selection.
    ///
    /// Outputs and saved values retain their backing until final release, even
    /// after the scope ends. Independently spawned tasks need their own scope.
    /// Explicit destination pools take precedence; persistent leaf gradients
    /// keep their existing direct allocation policy. Imports and other kernel
    /// families may still allocate. F32/F64 reductions also reuse their native
    /// metadata backing; borrowed host uploads still complete before returning.
    /// Implicit selection bypasses the pool during native resource recording
    /// and capture; existing pooled addresses are not graph resources.
    pub fn scope<F: core::future::Future>(&self, work: F) -> impl core::future::Future<Output = F::Output> {
        in_scope(Some(self.clone()), work)
    }

    /// Create an empty cache with an idle-byte budget. No payload is preallocated.
    /// A zero budget keeps allocation usable but releases backing on return.
    pub fn new(max_cached_bytes: usize) -> Self {
        Self(Rc::new(RefCell::new(State {
            free: Vec::new(),
            recent: 0,
            limit: max_cached_bytes,
            stats: PoolStats::default(),
        })))
    }
    /// Snapshot shared cumulative activity and current idle inventory.
    /// Clear/trim operations do not reset hit and miss counters.
    pub fn stats(&self) -> PoolStats {
        self.0.borrow().stats
    }
    /// Additional native/CPU backing for a batch of exact-size requests after
    /// matching this pool's idle inventory. Each idle allocation is credited at
    /// most once, on its execution owner and for the home selected where this
    /// is called. This does not reserve or trim blocks; later consumers or
    /// import-quota trimming can change the inventory.
    pub fn allocation_plan(&self, sizes: &[usize], device: DeviceRef<'_>) -> Result<AllocationPlan> {
        use anyhow::Context;
        let state = self.0.borrow();
        let mut remaining = state.free.iter().map(|bucket| bucket.free.len()).collect::<Vec<_>>();
        let mut bytes = 0u64;
        let mut reused = Vec::new();
        let home = home(device);
        for (request, &size) in sizes.iter().enumerate() {
            if size == 0 {
                continue;
            }
            if let Ok(index) = state.bucket(Key::new(size, device, home))
                && remaining[index] > 0
            {
                remaining[index] -= 1;
                reused.push(request);
            } else {
                bytes = bytes
                    .checked_add(u64::try_from(size)?)
                    .context("pool requirement overflow")?;
            }
        }
        Ok(AllocationPlan {
            additional_bytes: bytes,
            reused: reused.into_boxed_slice(),
        })
    }
    /// Maximum retained idle payload bytes, excluding checked-out/live backing.
    pub fn limit(&self) -> usize {
        self.0.borrow().limit
    }
    /// Change the idle-byte budget and release excess idle backing immediately.
    /// Live leases/tensors are not invalidated and obey the new limit on return.
    pub fn set_limit(&self, bytes: usize) {
        self.0.borrow_mut().limit = bytes;
        self.trim_to(bytes);
    }
    /// Release idle blocks until no more than bytes remain; live values are intact.
    /// This does not change CUDA's driver-pool retention policy or synchronize it.
    pub fn trim_to(&self, bytes: usize) {
        loop {
            let block = {
                let mut state = self.0.borrow_mut();
                if state.stats.cached_bytes <= bytes {
                    break;
                }
                let bucket = state
                    .free
                    .iter_mut()
                    .rfind(|bucket| !bucket.free.is_empty())
                    .expect("cached bytes have backing");
                let block = bucket.free.pop().expect("nonempty size bucket");
                state.stats.cached_bytes -= block.num_bytes();
                state.stats.cached_blocks -= 1;
                block
            };
            drop(block); // Never destroy a backend owner while borrowing the list.
        }
    }
    /// Release all idle backing. Outstanding values may return after this call.
    /// To keep retention disabled, use [`Self::set_limit`] with zero instead.
    pub fn clear(&self) {
        self.trim_to(0);
        self.0.borrow_mut().free.clear();
    }

    /// Acquire exact bytes. CPU alignment is uniformly at least sixteen; consumers
    /// needing a stronger contract can use CpuAllocation::new outside this pool.
    /// Dynamic provider buffers require a physical format and are not eligible
    /// for this byte-only cache; format-aware imports upload them directly.
    pub fn acquire(&self, bytes: usize, device: DeviceRef<'_>) -> Result<PooledAllocation> {
        #[cfg(feature = "dynamic")]
        if matches!(device, DeviceRef::Dynamic(_)) {
            return Err(TensorError::UnsupportedBackend {
                operation: "untyped dynamic pool allocation; use format-aware Tensor import",
            }
            .into());
        }
        std::alloc::Layout::from_size_align(bytes, CPU_ALIGNMENT).map_err(|_| TensorError::AllocationLayout {
            bytes,
            alignment: CPU_ALIGNMENT,
        })?;
        #[cfg(feature = "cuda")]
        if let DeviceRef::Cuda(gpu) = device
            && gpu.stream().is_capturing()?
        {
            return Err(TensorError::UnsupportedBackend {
                operation: "TensorPool during CUDA graph capture",
            }
            .into());
        }
        #[cfg(feature = "hip")]
        if let DeviceRef::Hip(gpu) = device
            && gpu.stream().is_capturing()?
        {
            return Err(TensorError::UnsupportedBackend {
                operation: "TensorPool during HIP graph capture",
            }
            .into());
        }
        let home = home(device);
        let allocation = if bytes == 0 {
            None
        } else {
            let mut state = self.0.borrow_mut();
            let allocation = state.bucket(Key::new(bytes, device, home)).ok().and_then(|bucket| {
                state.recent = bucket;
                state.free[bucket].free.pop()
            });
            match allocation {
                Some(value) => {
                    state.stats.cached_bytes -= bytes;
                    state.stats.cached_blocks -= 1;
                    state.stats.hits = state.stats.hits.saturating_add(1);
                    Some(value)
                }
                None => {
                    state.stats.misses = state.stats.misses.saturating_add(1);
                    None
                }
            }
        };
        let allocation = match allocation {
            Some(value) => value,
            None => match device {
                DeviceRef::Cpu => Allocation::Cpu(CpuAllocation::new(bytes, CPU_ALIGNMENT)?),
                #[cfg(feature = "cuda")]
                DeviceRef::Cuda(gpu) => Allocation::Cuda(crate::CudaAllocation::new(bytes, gpu)?),
                #[cfg(feature = "hip")]
                DeviceRef::Hip(gpu) => Allocation::Hip(crate::HipAllocation::new(bytes, gpu)?),
                #[cfg(feature = "dynamic")]
                DeviceRef::Dynamic(_) => unreachable!("untyped dynamic allocation rejected before pool lookup"),
            },
        };
        Ok(PooledAllocation {
            allocation: Some(allocation),
            recycler: if bytes == 0 {
                Weak::new()
            } else {
                Rc::downgrade(&self.0)
            },
            home,
            #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
            loan: None,
        })
    }

    /// Transfer an existing CPU owner without copying or changing its original
    /// deallocation Layout. A sixteen-byte-aligned nonempty address is eligible
    /// even if allocated with weaker alignment. Other owners remain usable but
    /// unpooled. Old users must already have released ownership; arbitrary live
    /// Tensor views cannot donate their backing through this API. The block's
    /// home is the domain selected where it is adopted.
    pub fn adopt_cpu(&self, allocation: CpuAllocation) -> PooledAllocation {
        let eligible = allocation.num_bytes() != 0 && allocation.as_ptr().addr().is_multiple_of(CPU_ALIGNMENT);
        PooledAllocation {
            allocation: Some(Allocation::Cpu(allocation)),
            recycler: if eligible { Rc::downgrade(&self.0) } else { Weak::new() },
            home: home(DeviceRef::Cpu),
            #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
            loan: None,
        }
    }
}

/// A non-cloneable owner of writable bytes, returned automatically on drop.
/// CPU pointers and GPU addresses remain governed by their existing allocation
/// contracts. A raw pointer alone must not outlive this owner or published Storage.
#[derive(Debug)]
pub struct PooledAllocation {
    allocation: Option<Allocation>,
    // A lease must not keep the cache alive. The external cache can retain GPU
    // owners without a device -> pool -> allocation -> device ownership cycle.
    recycler: Weak<RefCell<State>>,
    // The bin the block came from and returns to; see `home`.
    home: u64,
    // What gives memory that a lane lent for a landing back to that lane. Dropped after the
    // allocation, which is then no user of that memory.
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    loan: Option<card::Loan>,
}
impl PooledAllocation {
    pub(crate) fn unpooled(allocation: Allocation) -> Self {
        Self {
            allocation: Some(allocation),
            recycler: Weak::new(),
            home: 0,
            #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
            loan: None,
        }
    }
    /// Memory of a card that a lane lent for one tensor, which `loan` gives back.
    #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
    pub(crate) fn lent(allocation: Allocation, loan: card::Loan) -> Self {
        let mut lent = Self::unpooled(allocation);
        lent.loan = Some(loan);
        lent
    }
    pub(crate) fn allocation_mut(&mut self) -> &mut Allocation {
        self.allocation.as_mut().expect("live allocation")
    }
    pub(crate) fn allocation(&self) -> &Allocation {
        self.allocation.as_ref().expect("live allocation")
    }
    pub fn num_bytes(&self) -> usize {
        self.allocation().num_bytes()
    }
    /// Original guaranteed alignment, strengthened to sixteen when the actual CPU
    /// address permits it. The owner's original deallocation Layout is unchanged.
    pub fn alignment(&self) -> usize {
        let original = self.allocation().alignment();
        match self.allocation() {
            Allocation::Cpu(value) if value.as_ptr().addr().is_multiple_of(CPU_ALIGNMENT) => {
                original.max(CPU_ALIGNMENT)
            }
            _ => original,
        }
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.allocation().device()
    }
    /// CPU ownership only; slice reads still require initialization via its unsafe API.
    pub fn cpu_mut(&mut self) -> Result<&mut CpuAllocation> {
        self.allocation_mut().cpu_mut("PooledAllocation::cpu_mut")
    }
    #[cfg(feature = "cuda")]
    pub fn cuda(&self) -> Result<&crate::CudaAllocation> {
        match self.allocation() {
            Allocation::Cuda(value) => Ok(value),
            _ => Err(TensorError::UnsupportedBackend {
                operation: "PooledAllocation::cuda",
            }
            .into()),
        }
    }
    #[cfg(feature = "cuda")]
    pub fn cuda_mut(&mut self) -> Result<&mut crate::CudaAllocation> {
        match self.allocation_mut() {
            Allocation::Cuda(value) => Ok(value),
            _ => Err(TensorError::UnsupportedBackend {
                operation: "PooledAllocation::cuda_mut",
            }
            .into()),
        }
    }
    #[cfg(feature = "hip")]
    pub fn hip(&self) -> Result<&crate::HipAllocation> {
        match self.allocation() {
            Allocation::Hip(value) => Ok(value),
            _ => Err(TensorError::UnsupportedBackend {
                operation: "PooledAllocation::hip",
            }
            .into()),
        }
    }
    #[cfg(feature = "hip")]
    pub fn hip_mut(&mut self) -> Result<&mut crate::HipAllocation> {
        match self.allocation_mut() {
            Allocation::Hip(value) => Ok(value),
            _ => Err(TensorError::UnsupportedBackend {
                operation: "PooledAllocation::hip_mut",
            }
            .into()),
        }
    }
    /// Publish typed storage with this lease's return link. No copy or clear.
    /// # Safety
    /// Initialize every element to a valid `T`. On CUDA/HIP, initialization must
    /// be complete and visible to the retained stream, or successfully enqueued
    /// on that stream with access guards alive through enqueue. No conflicting
    /// raw access may outlive publication. A cache hit does not guarantee valid values.
    pub unsafe fn into_storage<T: TensorElement>(self) -> Result<Storage> {
        const {
            assert!(
                align_of::<T>() <= CPU_ALIGNMENT,
                "tensor-pool scalar requires stronger alignment"
            );
        }
        if !self.num_bytes().is_multiple_of(size_of::<T>()) || self.alignment() < align_of::<T>() {
            return Err(TensorError::AllocationLayout {
                bytes: self.num_bytes(),
                alignment: align_of::<T>(),
            }
            .into());
        }
        Ok(self.assume_init(T::DTYPE))
    }
    /// Caller has initialized the full, correctly aligned dtype extent.
    pub(crate) unsafe fn assume_init(mut self, dtype: crate::DType) -> Storage {
        // An owner with somewhere to return its memory stays the storage's owner.
        let returns = self.recycler.strong_count() != 0;
        #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
        let returns = returns || self.loan.is_some();
        if returns {
            Storage::pooled(dtype, self)
        } else {
            Storage::initialized(dtype, self.allocation.take().expect("live allocation"))
        }
    }
}
impl Drop for PooledAllocation {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            recycle(&self.recycler, allocation, self.home);
        }
    }
}

fn recycle(recycler: &Weak<RefCell<State>>, allocation: Allocation, home: u64) {
    // Card memory goes to the next tensor on its stream, behind whatever that stream was
    // already given. A range of it that is still leased is not ordered so, as one whose
    // native drain is uncertain keeps its permission, and a captured graph reads and writes
    // what it holds at every later launch: neither is kept, even after the last Tensor dies.
    let pending = match &allocation {
        Allocation::Cpu(_) => false,
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => return,
        #[cfg(feature = "cuda")]
        Allocation::Cuda(value) => value.data.as_ref().is_some_and(|data| {
            let memory = data.allocation();
            memory.captured() || memory.access().has_leases()
        }),
        #[cfg(feature = "hip")]
        Allocation::Hip(value) => value.data.as_ref().is_some_and(|data| {
            let memory = data.allocation();
            memory.captured() || memory.access().has_leases()
        }),
    };
    if pending {
        return;
    }
    let Some(owner) = recycler.upgrade() else {
        return;
    };
    let Ok(mut state) = owner.try_borrow_mut() else {
        return;
    };
    let bytes = allocation.num_bytes();
    if bytes == 0
        || bytes > state.limit.saturating_sub(state.stats.cached_bytes)
        || state.stats.cached_blocks >= MAX_CACHED_BLOCKS
    {
        return;
    }
    // Public cpu_mut() allows replacing the entire owner. Admission on return
    // preserves the uniform invariant without inspecting blocks during checkout.
    let aligned = match &allocation {
        Allocation::Cpu(value) => value.as_ptr().addr().is_multiple_of(CPU_ALIGNMENT),
        #[cfg(feature = "cuda")]
        Allocation::Cuda(_) => true,
        #[cfg(feature = "hip")]
        Allocation::Hip(_) => true,
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => false,
    };
    if !aligned {
        return;
    }
    // Returning a buffer must not panic on capacity allocation failure, including
    // while unwinding a partially initialized writer. Fall back to normal drop.
    let key = Key::new(bytes, allocation.device(), home);
    let bucket = match state.bucket(key) {
        Ok(at) => at,
        Err(mut at) => {
            if state.free.len() == MAX_CACHED_BLOCKS {
                // At least one bin is empty: the number of idle blocks is below
                // the same bound. Prune only on a new size, never on a warm hit.
                let empty = state
                    .free
                    .iter()
                    .position(|bucket| bucket.free.is_empty())
                    .expect("an idle bin is empty");
                state.free.remove(empty);
                if empty < at {
                    at -= 1;
                }
            }
            if state.free.try_reserve(1).is_err() {
                return;
            }
            state.free.insert(at, Bucket { key, free: Vec::new() });
            at
        }
    };
    state.recent = bucket;
    if state.free[bucket].free.try_reserve(1).is_err() {
        return;
    }
    state.free[bucket].free.push(allocation);
    state.stats.cached_bytes += bytes;
    state.stats.cached_blocks += 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_plan_matches_exact_idle_blocks_once() -> Result<()> {
        let pool = TensorPool::new(128);
        let cached = pool.acquire(16, DeviceRef::Cpu)?;
        let live = pool.acquire(32, DeviceRef::Cpu)?;
        drop(cached);
        let stats = pool.stats();
        let plan = pool.allocation_plan(&[0, 16, 16, 32, 8], DeviceRef::Cpu)?;
        assert_eq!(plan.additional_bytes, 56);
        assert_eq!(&*plan.reused, &[1]);
        assert_eq!(pool.stats(), stats);
        drop(live);
        assert_eq!(pool.allocation_plan(&[16, 32], DeviceRef::Cpu)?.additional_bytes, 0);
        if usize::BITS == 64 {
            assert!(pool.allocation_plan(&[usize::MAX, usize::MAX], DeviceRef::Cpu).is_err());
        }
        Ok(())
    }
    #[test]
    fn changing_sizes_keep_empty_bin_metadata_bounded() {
        let pool = TensorPool::new(1024 * 1024);
        let blocks = (1..=MAX_CACHED_BLOCKS)
            .map(|i| pool.acquire(i * 8, DeviceRef::Cpu).unwrap())
            .collect::<Vec<_>>();
        drop(blocks);
        let mut live = (1..=MAX_CACHED_BLOCKS)
            .map(|i| pool.acquire(i * 8, DeviceRef::Cpu).unwrap())
            .collect::<Vec<_>>();
        for i in MAX_CACHED_BLOCKS + 1..=512 {
            drop(pool.acquire(i * 8, DeviceRef::Cpu).unwrap());
            live.push(pool.acquire(i * 8, DeviceRef::Cpu).unwrap());
            let state = pool.0.borrow();
            assert!(state.free.len() <= MAX_CACHED_BLOCKS);
            assert!(state.free.windows(2).all(|bins| bins[0].key < bins[1].key));
            assert_eq!(state.stats.cached_blocks, 0);
        }
        drop(live);
        assert!(pool.stats().cached_blocks <= MAX_CACHED_BLOCKS);
        pool.clear();
        assert!(pool.0.borrow().free.is_empty());
    }
}
