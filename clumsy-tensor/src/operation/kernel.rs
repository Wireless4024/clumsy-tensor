//! Guarded bindings for a downstream Module/TypedKernel on an existing owner.
//! Raw kernels remain unsafe: the bridge validates metadata and owns lifetimes,
//! not the kernel's addressing, synchronization or initialization algorithm.
use super::{
    Operation,
    SaveContext,
    SaveSet,
    Vjp,
};
use crate::storage::Allocation;
use crate::{
    Device,
    DynLayout,
    EncodedBlock,
    GradientSpec,
    Module,
    OutputSpec,
    Result,
    Storage,
    StorageFormat,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
    ValueSpec,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::{
    TypedKernel,
    memory::MemoryValue,
};
#[cfg(feature = "dynamic")]
use futures_util::FutureExt;
use std::cell::Ref;
use std::ops::Range;
type OperandRanges = [(usize, Vec<Range<usize>>)];
mod binding;
mod prepared;
#[cfg(feature = "dynamic")]
mod resources;
pub use prepared::{
    DeviceTiming,
    Prepared,
};
#[cfg(all(feature = "dynamic", feature = "ggml"))]
pub(crate) use resources::binding_limit;
#[cfg(feature = "dynamic")]
pub(crate) use resources::{
    launch_family,
    launch_reserved,
    offer_family,
};

/// Give one result of a fused launch its logical inputs and derivative rule.
///
/// For a launch producing `state = f(x)` and `y = g(state, q)`, compute both
/// values once under [`crate::no_grad`]. Stage the state first, then use the
/// returned handle as an input when staging `y`. Unlike sibling outputs of one
/// [`super::invoke`], the state remains a differentiation target for `y`.
///
/// Supply the original inputs in port order, an untracked primal and its
/// cotangent domain. The caller owns the numerical correspondence and input
/// contracts. As for `invoke`, `save` runs only when recording tracked inputs;
/// use managed saves for all derivative dependencies. The usual VJP, JVP and
/// single-output Taylor rules apply. This describes no replayable forward, so
/// raw stages are rejected during capture outside an opaque operation.
pub fn stage<R: Operation + Vjp<I, 1>, const I: usize>(
    inputs: [&Tensor; I],
    output: Tensor,
    cotangent: GradientSpec,
    save: impl FnOnce(&mut SaveContext<'_>) -> Result<R>,
) -> Result<Tensor> {
    crate::capture::native_kernel()?;
    super::validate_ports::<R, I, 1>()?;
    ensure!(!output.requires_grad(), "a kernel stage requires an untracked result");
    let value = ValueSpec::of(&output);
    cotangent.validate_domain(&value)?;
    if !crate::autograd::recording() || !inputs.iter().any(|t| t.requires_grad()) {
        return Ok(output);
    }
    let inputs = inputs.map(Tensor::clone);
    let mut saves = SaveSet::default();
    let rule = save(&mut SaveContext {
        inputs: &inputs,
        outputs: &output,
        set: &mut saves,
    })?;
    let spec = OutputSpec {
        value,
        cotangent: Some(cotangent),
    };
    super::record::attach::<R, _, I, 1>(output, inputs, [spec], saves, rule)
}

/// A read-only input, valid through the enclosing binding/submission call. GPU
/// pointers are device addresses, never host references. On a dynamic device
/// every pointer of an invocation (input, output or scratch) is a stand-in
/// that only names its resource and byte offset: the binding callback may copy
/// and offset it into the packet, never read or write through it. Layout
/// strides are in logical values; encoded pointers stay at the physical
/// block-storage base.
pub struct Input<'a> {
    value: &'a Tensor,
    base: usize,
    bytes: usize,
}
impl Input<'_> {
    pub fn layout(&self) -> &DynLayout {
        self.value.layout()
    }
    pub fn logical_offset(&self) -> usize {
        self.value.start_offset()
    }
    pub fn format(&self) -> StorageFormat {
        self.value.format()
    }
    pub fn dtype(&self) -> crate::DType {
        self.value.dtype()
    }
    pub fn num_bytes(&self) -> usize {
        self.bytes
    }
    /// Dense pointer with the Tensor origin already applied. Strides are not packed.
    pub fn dense<T: TensorElement>(&self) -> Result<*const T> {
        self.dense_at::<T>(self.logical_offset())
    }
    /// Preflight a dense packet over a broadcast view. Only a materialized
    /// copy has a fresh, zero-origin backing. A contiguous view keeps its offset.
    #[cfg(feature = "dynamic")]
    pub(crate) fn after_packing<T: TensorElement>(&self, pack: bool) -> Result<*const T> {
        if pack && !self.layout().is_contiguous() {
            self.dense_at::<T>(0)
        } else {
            self.dense::<T>()
        }
    }
    fn dense_at<T: TensorElement>(&self, origin: usize) -> Result<*const T> {
        ensure!(
            self.format() == StorageFormat::Dense(T::DTYPE),
            "dense input requires {:?}, got {:?}",
            T::DTYPE,
            self.format()
        );
        let offset = origin.checked_mul(size_of::<T>()).ok_or(TensorError::StorageBounds)?;
        ensure!(offset <= self.bytes, "dense input origin exceeds storage");
        let address = self.base.checked_add(offset).ok_or(TensorError::StorageBounds)?;
        ensure!(
            address.is_multiple_of(align_of::<T>()),
            "dense input alignment mismatch"
        );
        Ok(address as *const T)
    }
    /// Physical blocks, NOT a pointer to decoded values. Apply logical_offset
    /// through the codec's reader; a valid logical view may start within a block.
    pub fn encoded<B: EncodedBlock>(&self) -> Result<*const B> {
        ensure!(
            self.format() == StorageFormat::Encoded(B::FORMAT),
            "encoded input format mismatch"
        );
        let header = B::FORMAT.header_bytes();
        ensure!(
            self.bytes >= header
                && (self.bytes - header).is_multiple_of(size_of::<B>())
                && self.base.is_multiple_of(B::FORMAT.storage_alignment()),
            "encoded storage extent/alignment mismatch"
        );
        Ok(self.base.wrapping_add(header) as *const B)
    }
    /// The start of the complete encoded backing, header included, for an
    /// entry chosen by format that reads the blocks through its own decoder.
    pub fn encoded_storage(&self, format: crate::QuantizedFormat) -> Result<*const u8> {
        ensure!(
            self.format() == StorageFormat::Encoded(format),
            "encoded input format mismatch"
        );
        let header = format.header_bytes();
        ensure!(
            self.bytes >= header
                && (self.bytes - header).is_multiple_of(format.block_bytes())
                && self.base.is_multiple_of(format.storage_alignment()),
            "encoded storage extent/alignment mismatch"
        );
        Ok(self.base as *const u8)
    }
    /// Shared parameter table at the start of the *complete* encoded backing.
    /// A zero-header codec has no table and returns a null pointer.
    pub fn encoded_parameters<B: EncodedBlock>(&self) -> Result<*const B::Parameter> {
        ensure!(
            self.format() == StorageFormat::Encoded(B::FORMAT),
            "encoded parameter format mismatch"
        );
        if B::FORMAT.header_bytes() == 0 {
            return Ok(core::ptr::null());
        }
        ensure!(
            self.bytes >= B::FORMAT.header_bytes() && self.base.is_multiple_of(B::FORMAT.storage_alignment()),
            "encoded parameter alignment mismatch"
        );
        Ok(self.base as *const B::Parameter)
    }
}

/// Dense output binding. Fresh outputs have no readable initialized values;
/// write_into outputs are already initialized. The binding callback receives no
/// owning Tensor handle; fresh values are published only after submission succeeds.
pub struct Output<'a> {
    value: &'a ValueSpec,
    base: usize,
    bytes: usize,
    initialized: bool,
}
impl Output<'_> {
    pub fn layout(&self) -> &DynLayout {
        &self.value.layout
    }
    pub fn dtype(&self) -> crate::DType {
        self.value.dtype
    }
    pub fn num_bytes(&self) -> usize {
        self.bytes
    }
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }
    pub fn dense<T: TensorElement>(&self) -> Result<*mut T> {
        ensure!(
            self.value.format == StorageFormat::Dense(T::DTYPE),
            "output requires {:?}, got {:?}",
            T::DTYPE,
            self.value.format
        );
        let offset = self
            .value
            .offset
            .checked_mul(size_of::<T>())
            .ok_or(TensorError::StorageBounds)?;
        ensure!(offset <= self.bytes, "output origin exceeds storage");
        let address = self.base.checked_add(offset).ok_or(TensorError::StorageBounds)?;
        ensure!(address.is_multiple_of(align_of::<T>()), "output alignment mismatch");
        Ok(address as *mut T)
    }
}
/// Explicit uninitialized scratch, aligned to at least 64 bytes. It is retained
/// on the execution owner through submission and its ordinary completion/free.
pub struct Scratch {
    base: usize,
    bytes: usize,
}
impl Scratch {
    pub fn num_bytes(&self) -> usize {
        self.bytes
    }
    pub fn pointer<T: MemoryValue>(&self) -> Result<*mut T> {
        ensure!(
            align_of::<T>() <= 64 && size_of::<T>() != 0 && self.base.is_multiple_of(align_of::<T>()),
            "scratch element alignment is unsupported"
        );
        Ok(self.base as *mut T)
    }
}

/// A borrowed kernel/owner selection, not another module registry or allocator.
/// No resource or kernel is loaded merely by constructing this value.
pub struct Kernel<'a, A, W = ()> {
    owner: &'a Device,
    module: &'a Module,
    entry: &'a TypedKernel<A, W>,
    input_ranges: &'a OperandRanges,
    output_ranges: &'a OperandRanges,
    input_footprints: Option<&'a dyn Fn() -> Result<Vec<(usize, Vec<Range<usize>>)>>>,
}
struct Destinations<'a, 'b> {
    specs: &'a [ValueSpec],
    allocations: &'a mut [&'b mut Allocation],
    initialized: bool,
    ranges: &'a OperandRanges,
}
impl<'a, A, W> Kernel<'a, A, W> {
    pub fn new(owner: &'a Device, module: &'a Module, entry: &'a TypedKernel<A, W>) -> Self {
        Self {
            owner,
            module,
            entry,
            input_ranges: &[],
            output_ranges: &[],
            input_footprints: None,
        }
    }
    /// Declare exact byte footprints relative to each operand's storage base.
    /// Undeclared operands retain the full-storage contract. The unsafe execution
    /// contract additionally requires all accesses to stay in the declared ranges.
    pub fn read_ranges(mut self, ranges: &'a OperandRanges) -> Self {
        self.input_ranges = ranges;
        self
    }
    /// Writable footprints include any bytes read for read-modify-write kernels.
    pub fn write_ranges(mut self, ranges: &'a OperandRanges) -> Self {
        self.output_ranges = ranges;
        self
    }
    /// Resolve footprints after the cooperative yield, so a newly acquired
    /// background write cannot turn a disjoint read into a full-slab conflict.
    pub fn read_ranges_with(mut self, build: &'a dyn Fn() -> Result<Vec<(usize, Vec<Range<usize>>)>>) -> Self {
        self.input_footprints = Some(build);
        self
    }
    /// Run this entry for a built-in operation on a dynamic device, over
    /// storage the caller holds.
    ///
    /// # Safety
    /// The contract of the dynamic resources' built-in launch: the entry and
    /// the packet agree, reads are initialized, and every destination is
    /// exactly the bytes the entry writes.
    #[cfg(feature = "dynamic")]
    pub(crate) unsafe fn built_in(
        &self,
        device: &crate::DynamicDevice,
        inputs: &[&Tensor],
        reads: &[&Allocation],
        outputs: &[ValueSpec],
        writes: &[&mut Allocation],
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> impl Future<Output = Result<()>> {
        // SAFETY: the caller upholds the same contract.
        unsafe { resources::built_in(self, device, inputs, reads, outputs, writes, bind) }
    }
    /// As [`Self::built_in`], into fresh outputs allocated once the device
    /// admits the launch.
    ///
    /// # Safety
    /// The contract of the dynamic resources' fresh built-in launch: as for
    /// [`Self::built_in`], and the entry writes every output in full without
    /// reading it.
    #[cfg(feature = "dynamic")]
    pub(crate) unsafe fn built_in_fresh(
        &self,
        device: &crate::DynamicDevice,
        inputs: &[&Tensor],
        reads: &[&Allocation],
        outputs: &[ValueSpec],
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> impl Future<Output = Result<Vec<Allocation>>> {
        // SAFETY: the caller upholds the fresh launch contract; there is no scratch.
        unsafe { resources::launch_fresh(self, device, inputs, reads, outputs, &[], bind) }
    }
    /// Whether `device` takes this entry for `inputs` and fresh `outputs`,
    /// asked before a value moves to it; [`Self::built_in_fresh`] asks again
    /// with the ranges its allocations have.
    #[cfg(feature = "dynamic")]
    pub(crate) fn offered_fresh(
        &self,
        device: &crate::DynamicDevice,
        inputs: &[&Tensor],
        outputs: &[ValueSpec],
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<()> {
        resources::offer_family(self, device, inputs, outputs, &[], bind)
    }
    fn resolved<'s>(&'s self, ranges: &'s Option<Vec<(usize, Vec<Range<usize>>)>>) -> Kernel<'s, A, W> {
        Kernel {
            owner: self.owner,
            module: self.module,
            entry: self.entry,
            input_ranges: ranges.as_deref().unwrap_or(self.input_ranges),
            output_ranges: self.output_ranges,
            input_footprints: None,
        }
    }
    fn read_input<'s>(&self, index: usize, input: &'s Tensor) -> Result<Ref<'s, Allocation>> {
        match operand_ranges(self.input_ranges, index) {
            Some(ranges) => input.storage().read_encoded_ranges(ranges),
            None => input.storage().read_encoded(),
        }
    }
    pub(crate) fn entry_missing(&self, error: &anyhow::Error) -> bool {
        use clumsy_kernels::SymbolError;
        matches!(error.downcast_ref::<SymbolError>(),
            Some(SymbolError::Missing { module, name })
            if *module == self.module.name() && *name == self.entry.name())
    }
    /// Whether this entry was unavailable to [`Self::allocate`]: a missing
    /// native image or symbol, or a dynamic provider declining this exact
    /// operation. Invalid images, allocation and execution errors are not refusals.
    pub fn unavailable(&self, error: &anyhow::Error) -> bool {
        #[cfg(feature = "dynamic")]
        if let Device::Dynamic(device) = self.owner {
            return error
                .downcast_ref::<clumsy_kernels::backend::UnsupportedOperation>()
                .is_some_and(|e| e.backend == device.erased().backend() && e.operation == self.entry.name());
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if error
            .downcast_ref::<clumsy_kernels::MissingImage>()
            .is_some_and(|m| m.0 == self.module.name())
        {
            return true;
        }
        self.entry_missing(error)
    }
    /// Resolve an optional CPU/CUDA/HIP entry without allocating or launching.
    /// CPU entries are linked. A missing native image or exact entry returns
    /// `false`; invalid images and other loader failures propagate. Dynamic
    /// providers return `false`: they require resource and packet admission.
    /// This does not validate a launch plan or make execution errors retryable.
    pub fn native_available(&self) -> Result<bool> {
        #[cfg(feature = "dynamic")]
        if matches!(self.owner, Device::Dynamic(_)) {
            return Ok(false);
        }
        match self.resolve_native() {
            Ok(()) => Ok(true),
            Err(e) if self.unavailable(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }
    fn resolve_native(&self) -> Result<()> {
        match self.owner {
            Device::Cpu => {}
            #[cfg(feature = "dynamic")]
            Device::Dynamic(_) => return Err(resources::unsupported(self.owner, self.entry.name())),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => {
                device.modules().borrow_mut().resources(self.module, self.entry)?;
            }
            #[cfg(feature = "hip")]
            Device::Hip(device) => {
                device.modules().borrow_mut().resources(self.module, self.entry)?;
            }
        }
        Ok(())
    }
    fn preflight(&self, inputs: &[&Tensor], outputs: &[ValueSpec], scratch: &[usize]) -> Result<bool> {
        let nonempty = self.preflight_values(inputs, outputs, scratch)?;
        if nonempty {
            self.resolve_native()?;
        }
        Ok(nonempty)
    }
    fn preflight_values(&self, inputs: &[&Tensor], outputs: &[ValueSpec], scratch: &[usize]) -> Result<bool> {
        crate::capture::native_kernel()?;
        ensure!(
            !crate::autograd::recording() || !inputs.iter().any(|v| v.requires_grad()),
            "raw kernel on tracked inputs needs operation::invoke with a VJP, or explicit no_grad"
        );
        ensure!(!outputs.is_empty(), "kernel call needs an output domain");
        for (ranges, count) in [(self.input_ranges, inputs.len()), (self.output_ranges, outputs.len())] {
            for (at, (index, _)) in ranges.iter().enumerate() {
                ensure!(
                    *index < count && !ranges[..at].iter().any(|(prior, _)| prior == index),
                    "invalid or duplicate kernel footprint operand"
                );
            }
        }
        for (i, input) in inputs.iter().enumerate() {
            ensure!(
                input.device().same_device(&self.owner.as_ref()),
                "input {i} owner {:?} differs from kernel owner {:?}; prepare with to_device",
                input.device(),
                self.owner
            );
            drop(self.read_input(i, input)?);
        }
        for (i, value) in outputs.iter().enumerate() {
            ensure!(
                value.owner.same_device(self.owner),
                "output {i} execution owner mismatch"
            );
            ensure!(
                value.format == StorageFormat::Dense(value.dtype),
                "output {i} requires a dense physical format"
            );
            ensure!(
                value.offset == 0 && value.layout.is_contiguous(),
                "output {i} must be dense and zero-origin"
            );
            crate::spec::extent(&value.layout, value.dtype)?;
        }
        ensure!(
            scratch.iter().all(|bytes| *bytes <= isize::MAX as usize),
            "scratch extent exceeds addressable storage"
        );
        Ok(outputs.iter().any(|v| !v.layout.is_empty()))
    }
    /// Allocate final dense outputs and publish them only after successful execution.
    /// An all-empty output set is a no-op: no bind callback, scratch or image needed.
    ///
    /// # Safety
    /// The selected CPU/device entry and packet must agree. The binding callback
    /// only builds the packet; it must not submit independent work or retain/use
    /// addresses beyond this call. On a dynamic device the entry's admission
    /// predicate counts the work the launch covers, so it must count every item
    /// the kernel has to visit. Kernel accesses stay within the supplied extents,
    /// read only initialized input bytes, initialize EVERY fresh output value, and
    /// obey scratch/participation/ordering rules. It must not read fresh outputs or
    /// uninitialized scratch before writing them, mutate inputs, or stash pointers.
    /// Native accesses use only this owner's stream. No implicit transfer or fallback.
    pub async unsafe fn allocate<const O: usize>(
        &self,
        inputs: &[&Tensor],
        outputs: [ValueSpec; O],
        scratch: &[usize],
        work: &W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<[Tensor; O]> {
        // SAFETY: The caller supplies the same entry, extent, initialization
        // and ordering guarantees required by the shared allocation path.
        let storage = unsafe { self.allocate_storage(inputs, &outputs, scratch, work, bind).await? };
        storage
            .into_iter()
            .zip(outputs)
            .map(|(storage, value)| Tensor::from_storage(storage, value.layout, 0))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("kernel output arity changed"))
    }
    /// Allocate final dense writable outputs and publish them after initialization.
    /// Ownership starts at the fresh allocation; existing read-only values are not
    /// upgraded. The returned values can be passed directly to [`Self::write_into`].
    ///
    /// # Safety
    /// The complete initialization, extent, aliasing and ordering requirements of
    /// [`Self::allocate`] apply. Empty outputs do not invoke the binding callback.
    pub async unsafe fn allocate_mut<const O: usize>(
        &self,
        inputs: &[&Tensor],
        outputs: [ValueSpec; O],
        scratch: &[usize],
        work: &W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<[TensorMut; O]> {
        // SAFETY: This method requires the same complete initialization and
        // access contract as allocate_storage before publishing its backing.
        let storage = unsafe { self.allocate_storage(inputs, &outputs, scratch, work, bind).await? };
        storage
            .into_iter()
            .zip(outputs)
            .map(|(storage, value)| TensorMut::from_storage(storage, &value.layout.dims().collect::<Vec<_>>()))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("kernel output arity changed"))
    }
    async unsafe fn allocate_storage<const O: usize>(
        &self,
        inputs: &[&Tensor],
        outputs: &[ValueSpec; O],
        scratch: &[usize],
        work: &W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<[Storage; O]> {
        self.owner.cooperate().await;
        let ranges = self.input_footprints.map(|build| build()).transpose()?;
        let current = self.resolved(&ranges);
        (async {
            #[cfg(feature = "dynamic")]
            if let Device::Dynamic(device) = current.owner {
                // SAFETY: the caller supplies the same access/initialization
                // contract; `bind` builds the same packet over resource offsets.
                // Boxed, so a native owner's call does not carry this state.
                return unsafe {
                    resources::allocate(&current, device, inputs, outputs, scratch, bind)
                        .boxed_local()
                        .await
                };
            }
            let run = current.preflight(inputs, outputs, scratch)?;
            let mut allocations = outputs
                .iter()
                .map(|v| Allocation::new(v.layout.numel() * v.dtype.size_in_bytes(), current.owner.as_ref()))
                .collect::<Result<Vec<_>>>()?;
            if run {
                // SAFETY: the caller upholds allocate's `# Safety` contract for the entry and `bind`;
                // destinations are fresh allocations of exactly the preflight-checked dense, zero-origin
                // output specs on this owner, disjoint from every input and from each other.
                unsafe {
                    current.submit(
                        inputs,
                        Destinations {
                            specs: outputs,
                            allocations: &mut allocations.iter_mut().collect::<Vec<_>>(),
                            initialized: false,
                            ranges: current.output_ranges,
                        },
                        scratch,
                        work,
                        bind,
                    )?;
                }
            }
            let result = allocations
                .into_iter()
                .zip(outputs)
                .map(|(allocation, value)| {
                    // The raw caller promises complete initialization; errors never publish.
                    // SAFETY: submit returned Ok (or every output is empty and zero bytes), and allocate's
                    // contract requires the entry to initialize every value of each fresh output.
                    Ok(unsafe { Storage::initialized(value.dtype, allocation) })
                })
                .collect::<Result<Vec<_>>>()?;
            result
                .try_into()
                .map_err(|_| anyhow::anyhow!("kernel output arity changed"))
        })
        .await
        .with_context(|| format!("{}::{}", current.module.name(), current.entry.name()))
    }
    /// Use initialized, disjoint destinations, including a GradientSink's buffer.
    /// Existing handles/allocations cannot be replaced through this API. A failed
    /// call may have partially written values; the caller's store owns validity.
    ///
    /// # Safety
    /// The allocate contract applies except that outputs are initialized and may
    /// be read for accumulation. The caller chooses overwrite/add semantics. All
    /// outputs remain disjoint from inputs and one another, including empty views.
    pub async unsafe fn write_into(
        &self,
        inputs: &[&Tensor],
        outputs: &mut [&mut TensorMut],
        scratch: &[usize],
        work: &W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<()> {
        self.owner.cooperate().await;
        let ranges = self.input_footprints.map(|build| build()).transpose()?;
        let current = self.resolved(&ranges);
        (async {
            crate::reject_capture("kernel writes to existing storage")?;
            #[cfg(feature = "dynamic")]
            if let Device::Dynamic(device) = current.owner {
                // SAFETY: write_into's contract covers initialized destinations
                // on every owner; `bind` builds the same packet over resource offsets.
                // Boxed, so a native owner's call does not carry this state.
                return unsafe {
                    resources::write_into(&current, device, inputs, outputs, scratch, bind)
                        .boxed_local()
                        .await
                };
            }
            let descriptions = current.writable_specs(inputs, outputs)?;
            let run = current.preflight(inputs, &descriptions, scratch)?;
            let mut guards = outputs
                .iter()
                .enumerate()
                .map(|(index, v)| match operand_ranges(current.output_ranges, index) {
                    Some(ranges) => v.storage().write_ranges(ranges),
                    None => v.storage().write(),
                })
                .collect::<Result<Vec<_>>>()?;
            if run {
                // SAFETY: the caller upholds write_into's `# Safety` contract; writable_specs rejected
                // destinations sharing storage with inputs or each other, preflight checked owner and dense
                // zero-origin layouts, and the write guards keep the destinations exclusive throughout.
                unsafe {
                    current.submit(
                        inputs,
                        Destinations {
                            specs: &descriptions,
                            allocations: &mut guards.iter_mut().map(|g| &mut **g).collect::<Vec<_>>(),
                            initialized: true,
                            ranges: current.output_ranges,
                        },
                        scratch,
                        work,
                        bind,
                    )?;
                }
            }
            anyhow::Ok(())
        })
        .await
        .with_context(|| format!("{}::{}", current.module.name(), current.entry.name()))
    }
    fn writable_specs(&self, inputs: &[&Tensor], outputs: &[&mut TensorMut]) -> Result<Vec<ValueSpec>> {
        for (i, output) in outputs.iter().enumerate() {
            ensure!(
                !inputs.iter().any(|v| output.shares_storage(v))
                    && !outputs[..i].iter().any(|v| output.shares_storage(v)),
                "kernel destination aliases another operand"
            );
            ensure!(
                !output.requires_grad(),
                "kernel destination must not replace a tracked value's contents"
            );
        }
        Ok(outputs.iter().map(|v| ValueSpec::of(v)).collect())
    }
    unsafe fn submit(
        &self,
        inputs: &[&Tensor],
        destinations: Destinations<'_, '_>,
        scratch: &[usize],
        work: &W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<()> {
        let reads = inputs
            .iter()
            .enumerate()
            .map(|(index, v)| self.read_input(index, v))
            .collect::<Result<Vec<_>>>()?;
        let mut temporaries = scratch
            .iter()
            .map(|bytes| Allocation::new(*bytes, self.owner.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: submit's callers (allocate, write_into) carry their `# Safety` contract for this entry
        // and `bind`; with_bindings passes only this owner's guarded input, output and scratch addresses,
        // and keeps the storage and stream guards alive until execute has run or enqueued the entry.
        binding::with_bindings(
            self.owner,
            self.input_ranges,
            inputs,
            &reads,
            destinations,
            scratch,
            &mut temporaries,
            |a, b, s| unsafe { binding::execute(self.owner, self.module, self.entry, bind(a, b, s)?, work) },
        )
    }
}
fn operand_ranges(ranges: &OperandRanges, index: usize) -> Option<&[Range<usize>]> {
    ranges
        .iter()
        .find(|(operand, _)| *operand == index)
        .map(|(_, ranges)| ranges.as_slice())
}
