//! Dynamic devices take an entry's packet in its shader argument form. The
//! binding callback that builds a native packet builds this one as well, over
//! stand-in addresses that name the invocation's resources instead of memory.
//! The entry's admission predicate counts the work, since a launch policy
//! needs a native driver's device facts.
use super::*;
use crate::DynamicDevice;
use crate::storage::DynamicAllocation;
use clumsy_compute::Passes;
use clumsy_kernels::backend::{
    Access,
    ErasedDispatch,
    ErasedModule,
    Initialization,
    KernelPacket,
    PrepareOptions,
    ResourceView,
    UnsupportedOperation,
};
use futures_util::future::LocalBoxFuture;
use std::{
    cell::RefMut,
    rc::Rc,
};

/// Stand-ins must fit a host pointer before the shader packet widens them
/// to u64. Reserve the high bits for resource numbers 1..=count (zero means
/// null). Keep up to 40 low bits for physical byte offsets, so alignment
/// checks see the same origin as a backend binding the whole allocation.
fn slot_bits(count: usize) -> u32 {
    count.leading_zeros().min(40)
}

/// Where a resource lies in its root allocation.
#[derive(Clone, Copy, Eq, PartialEq)]
struct Extent {
    origin: usize,
    bytes: usize,
}
impl Extent {
    /// A fresh allocation is its own root.
    fn fresh(bytes: usize) -> Self {
        Self { origin: 0, bytes }
    }
    fn of(allocation: &Allocation) -> Result<Self> {
        // Access and initialization do not move the range.
        let view = view(allocation, Access::Write, Initialization::Uninitialized)?;
        Ok(Self {
            origin: view.offset(),
            bytes: view.bytes(),
        })
    }
    fn fits(self, bits: u32) -> bool {
        self.origin.checked_add(self.bytes).is_some_and(|end| end < 1 << bits)
    }
    fn stand_in(self, resource: usize, bits: u32) -> Result<usize> {
        ensure!(
            self.fits(bits),
            "dynamic kernel resource ends at or past 2^{bits} bytes"
        );
        let limit = 1u64 << bits;
        let base = (resource as u64 + 1)
            .checked_mul(limit)
            .and_then(|slot| slot.checked_add(self.origin as u64))
            .and_then(|base| usize::try_from(base).ok());
        base.context("dynamic kernel binds too many resources")
    }
}

/// A planned family needs room for the physical input ranges, not just the
/// logical views. Return the largest fresh binding its stand-ins can encode.
#[cfg(feature = "ggml")]
pub(crate) fn binding_limit(inputs: &[&Tensor], fresh: usize) -> Result<Option<usize>> {
    let bits = slot_bits(inputs.len() + fresh);
    for input in inputs {
        let allocation = input.storage().read_encoded()?;
        if !Extent::of(&allocation)?.fits(bits) {
            return Ok(None);
        }
    }
    Ok(Some((1 << bits) - 1))
}

/// The resource a stand-in address names and the byte offset inside it.
fn resolve(address: u64, extents: &[Extent]) -> Result<(usize, u64)> {
    let bits = slot_bits(extents.len());
    let resource = (address >> bits)
        .checked_sub(1)
        .and_then(|resource| usize::try_from(resource).ok());
    let found = resource.and_then(|resource| Some((resource, extents.get(resource)?)));
    let (resource, extent) = found.context("kernel packet view names no bound input, output or scratch")?;
    let physical = address & ((1 << bits) - 1);
    let offset = physical
        .checked_sub(extent.origin as u64)
        .filter(|offset| *offset <= extent.bytes as u64);
    Ok((
        resource,
        offset.context("kernel packet view starts outside its resource")?,
    ))
}

pub(super) fn unsupported(owner: &Device, operation: &'static str) -> anyhow::Error {
    match owner {
        Device::Dynamic(device) => UnsupportedOperation {
            backend: device.erased().backend(),
            operation,
        }
        .into(),
        _ => TensorError::UnsupportedBackend { operation }.into(),
    }
}

/// One admitted entry. All passes in a family use the same bindings.
struct Launch {
    entry: &'static str,
    packet: KernelPacket,
    work_items: u64,
}
struct Bindings {
    module: Rc<dyn ErasedModule>,
    extents: Box<[Extent]>,
}

/// Bind once at the actual logical origins, including when alignment selects
/// which entries run. Each pass sees the same resource numbering.
fn bind_values<B>(
    inputs: &[&Tensor],
    outputs: &[ValueSpec],
    extents: &[Extent],
    initialized: bool,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<B>,
) -> Result<B> {
    let bits = slot_bits(extents.len());
    let bases = extents
        .iter()
        .enumerate()
        .map(|(resource, extent)| extent.stand_in(resource, bits))
        .collect::<Result<Vec<_>>>()?;
    let mut bound = extents.iter().zip(&bases);
    let inputs = inputs
        .iter()
        .zip(&mut bound)
        .map(|(value, (extent, base))| Input {
            value,
            base: *base,
            bytes: extent.bytes,
        })
        .collect::<Vec<_>>();
    let outputs = outputs
        .iter()
        .zip(&mut bound)
        .map(|(value, (extent, base))| Output {
            value,
            base: *base,
            bytes: extent.bytes,
            initialized,
        })
        .collect::<Vec<_>>();
    let scratch = bound
        .map(|(extent, base)| Scratch {
            base: *base,
            bytes: extent.bytes,
        })
        .collect::<Vec<_>>();
    bind(&inputs, &outputs, &scratch)
}

/// Check the descriptor before calling a raw kernel's binding callback.
fn offer<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    extents: &[Extent],
    bind: impl FnOnce() -> Result<A>,
) -> Result<Launch> {
    let name = kernel.entry.name();
    let (Some(form), Some(admission)) = (kernel.entry.shader_form(), kernel.entry.admission()) else {
        return Err(unsupported(kernel.owner, name));
    };
    let args = bind()?;
    let work_items = admission(&args)?;
    ensure!(work_items != 0, "nonempty output kernel skipped initialization");
    let packet = KernelPacket::resolved(form, &args, |address| resolve(address, extents))?;
    if !device
        .erased()
        .supports(&packet.operation(Some(kernel.module), name, work_items))?
    {
        return Err(unsupported(kernel.owner, name));
    }
    Ok(Launch {
        entry: name,
        packet,
        work_items,
    })
}

/// Check support before user inputs or a layout table move. Stand-ins have
/// the same resource order as `launch_family`: inputs, outputs, then scratch.
pub(crate) fn offer_family<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &[ValueSpec],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<()> {
    // A launch with nothing to write is skipped, so there is nothing to refuse.
    if outputs.iter().all(|value| value.layout.is_empty()) {
        return Ok(());
    }
    let extents = inputs
        .iter()
        .map(|input| input.storage().try_num_bytes().map(Extent::fresh))
        .chain(outputs.iter().map(|value| output_bytes(value).map(Extent::fresh)))
        .chain(scratch.iter().map(|bytes| Ok(Extent::fresh(*bytes))))
        .collect::<Result<Vec<_>>>()?;
    offer(kernel, device, &extents, || {
        bind_values(inputs, outputs, &extents, false, bind)
    })
    .map(drop)
}

/// Admit a single entry over its destination extents, before allocating scratch.
async fn admit<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    destinations: impl Iterator<Item = Result<Extent>>,
    scratch: &[usize],
    initialized: bool,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<(Launch, Bindings)> {
    let extents = ranges(reads, destinations, scratch)?;
    let launch = offer(kernel, device, &extents, || {
        bind_values(inputs, outputs, &extents, initialized, bind)
    })?;
    let module = device.load_module(kernel.module).await?;
    Ok((launch, Bindings { module, extents }))
}

fn ranges(
    reads: &[&Allocation],
    destinations: impl Iterator<Item = Result<Extent>>,
    scratch: &[usize],
) -> Result<Box<[Extent]>> {
    reads
        .iter()
        .map(|read| Extent::of(read))
        .chain(destinations)
        .chain(scratch.iter().map(|bytes| Ok(Extent::fresh(*bytes))))
        .collect()
}

async fn temporaries(device: &DynamicDevice, scratch: &[usize], dtype: crate::DType) -> Result<Vec<Allocation>> {
    let mut allocations = Vec::with_capacity(scratch.len());
    for bytes in scratch {
        allocations.push(Allocation::Dynamic(
            DynamicAllocation::new(StorageFormat::Dense(dtype), *bytes, device).await?,
        ));
    }
    Ok(allocations)
}

fn view(allocation: &Allocation, access: Access, initialization: Initialization) -> Result<ResourceView<'_>> {
    match allocation {
        Allocation::Dynamic(allocation) => allocation.resource(access, initialization),
        _ => Err(TensorError::BackendMismatch.into()),
    }
}

/// Which writable resources are readable at this submission. A scratch
/// producer never makes the fresh final outputs readable.
#[derive(Clone, Copy, PartialEq)]
enum Initialized {
    Neither,
    Outputs,
    Scratch,
}

/// Caller holds the Storage leases and the raw entry's full access contract.
async unsafe fn dispatch(
    device: &DynamicDevice,
    module: &Module,
    bindings: &Bindings,
    launch: &Launch,
    reads: &[&Allocation],
    outputs: &[&mut Allocation],
    scratch: &[Allocation],
    initialized: Initialized,
) -> Result<Box<dyn ErasedDispatch>> {
    let mut resources = Vec::with_capacity(reads.len() + outputs.len() + scratch.len());
    for input in reads {
        resources.push(view(input, Access::Read, Initialization::Initialized)?);
    }
    let writable = |allocation, kind| {
        if initialized == kind {
            view(allocation, Access::ReadWrite, Initialization::Initialized)
        } else {
            view(allocation, Access::Write, Initialization::Uninitialized)
        }
    };
    for output in outputs {
        resources.push(writable(&**output, Initialized::Outputs)?);
    }
    for temporary in scratch {
        resources.push(writable(temporary, Initialized::Scratch)?);
    }
    // The packet's offsets were resolved against these extents.
    ensure!(
        resources
            .iter()
            .map(|view| Extent {
                origin: view.offset(),
                bytes: view.bytes(),
            })
            .eq(bindings.extents.iter().copied()),
        "dynamic kernel resources differ from the extents its packet was bound to"
    );
    // SAFETY: the caller holds initialized reads, exclusive outputs and owned
    // scratch through preparation (which may tune); the packet obeys the same
    // raw entry contract. The returned command retains resources, not leases.
    unsafe {
        device
            .erased()
            .prepare(
                launch.packet.operation(Some(module), launch.entry, launch.work_items),
                &resources,
                Some(&*bindings.module),
                PrepareOptions {
                    tuning: crate::tuning::requested_policy(),
                },
            )
            .await
    }
}

/// Admit the launch, then allocate its outputs and scratch and run it. A
/// refusal by the device's `supports` or the admission predicate, or a module
/// error, therefore precedes every allocation; a provider may still decline
/// when it prepares the launch, after they exist.
///
/// # Safety
/// The caller holds initialized read access to `reads[n]` for `inputs[n]`,
/// and the entry and the packet `bind` builds agree. The entry stays inside
/// the bound extents, writes every byte of each fresh output and never reads
/// output or scratch bytes before writing them.
pub(super) async unsafe fn launch_fresh<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<Vec<Allocation>> {
    paired(inputs.len(), reads.len())?;
    // SAFETY: the single pass fulfills the fresh output and scratch contract.
    let (outputs, _) = unsafe {
        launch_family(
            kernel.owner,
            device,
            kernel.module,
            inputs,
            reads,
            outputs,
            (crate::DType::U8, scratch),
            |i, o, s| {
                // A raw caller must not be asked to bind an unsupported entry.
                if kernel.entry.shader_form().is_none() || kernel.entry.admission().is_none() {
                    return Err(unsupported(kernel.owner, kernel.entry.name()));
                }
                Ok(Passes::new((*kernel.entry, bind(i, o, s)?), None))
            },
        )
        .await?
    };
    Ok(outputs)
}

/// Bind the selected family passes once. Admit *all* required passes before
/// allocating anything, then prepare and run each one in order. Preparation
/// may execute the entry, so a consumer must not even prepare before the
/// producer has submitted its writes. Return scratch in its original physical
/// format for families that save intermediates. An empty launch has no scratch.
///
/// # Safety
/// As for `launch_fresh`, across the whole sequence. In a two-pass launch
/// the first pass initializes every scratch byte and the second writes all
/// fresh outputs. All leases remain held until the last submission. The
/// caller must prove full initialization before publishing any scratch.
///
/// The whole launch is one boxed future. Every fresh launch on a dynamic
/// device passes through here, so each operation that can reach one holds a
/// pointer in place of the bindings, the provider's allocations and its
/// prepared command. The buffers inside come straight from the provider.
pub(crate) unsafe fn launch_family<'a, A: 'a, W: 'a>(
    owner: &'a Device,
    device: &'a DynamicDevice,
    module: &'a Module,
    inputs: &'a [&'a Tensor],
    reads: &'a [&'a Allocation],
    outputs: &'a [ValueSpec],
    (scratch_dtype, scratch): (crate::DType, &'a [usize]),
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<Passes<(TypedKernel<A, W>, A)>> + 'a,
) -> LocalBoxFuture<'a, Result<(Vec<Allocation>, Vec<Allocation>)>> {
    async move {
        if outputs.iter().all(|v| v.layout.is_empty()) {
            return Ok((fresh(device, outputs).await?, Vec::new()));
        }
        let destinations = outputs.iter().map(|value| output_bytes(value).map(Extent::fresh));
        let extents = ranges(reads, destinations, scratch)?;
        let passes = bind_values(inputs, outputs, &extents, false, bind)?.try_map(|(entry, args)| {
            let kernel = Kernel::new(owner, module, &entry);
            offer(&kernel, device, &extents, || Ok(args))
        })?;
        let bindings = Bindings {
            module: device.load_module(module).await?,
            extents,
        };
        let mut allocations = fresh(device, outputs).await?;
        let scratch = temporaries(device, scratch, scratch_dtype).await?;
        let writes = allocations.iter_mut().collect::<Vec<_>>();
        let mut initialized = Initialized::Neither;
        for launch in passes {
            // SAFETY: leases cover every trial and submission. Only a submitted
            // producer grants its consumer access to initialized scratch.
            unsafe {
                dispatch(
                    device,
                    module,
                    &bindings,
                    &launch,
                    reads,
                    &writes,
                    &scratch,
                    initialized,
                )
                .await?
                .run()?;
            }
            initialized = Initialized::Scratch;
        }
        Ok((allocations, scratch))
    }
    .boxed_local()
}

fn output_bytes(value: &ValueSpec) -> Result<usize> {
    value
        .layout
        .numel()
        .checked_mul(value.dtype.size_in_bytes())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| TensorError::StorageBounds.into())
}

async fn fresh(device: &DynamicDevice, outputs: &[ValueSpec]) -> Result<Vec<Allocation>> {
    let mut allocations = Vec::with_capacity(outputs.len());
    for value in outputs {
        allocations.push(Allocation::Dynamic(
            DynamicAllocation::new(value.format, output_bytes(value)?, device).await?,
        ));
    }
    Ok(allocations)
}

/// A clone may draw during any preparation, including a retry. Discard
/// stale commands and reserve only the exact packet the provider accepted.
/// No other task can advance the local counter between the check and reservation.
async fn prepare_reserved<C>(
    position: impl Fn() -> u64,
    reserve: impl FnOnce() -> Result<u64>,
    mut prepare: impl AsyncFnMut(u64) -> Result<C>,
) -> Result<C> {
    loop {
        let stream = position();
        let command = prepare(stream).await?;
        if position() == stream {
            ensure!(reserve()? == stream, "reserved stream differs from the prepared packet");
            return Ok(command);
        }
    }
}

/// Launch one fresh output. An offered entry can still lack a runnable
/// variant; preparation must succeed before consuming a stream.
///
/// # Safety
/// The entry reads only initialized input values and writes the entire
/// destination without reading it, for every stream ID. `bind` is pure.
#[allow(clippy::await_holding_refcell_ref)] // Lease inputs through submission.
pub(crate) async unsafe fn launch_reserved<A>(
    kernel: &Kernel<'_, A>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    output: &ValueSpec,
    position: impl Fn() -> u64,
    reserve: impl FnOnce() -> Result<u64>,
    bind: impl Fn(&[Input<'_>], &Output<'_>, u64) -> Result<A>,
) -> Result<Allocation> {
    let bytes = output_bytes(output)?;
    if bytes == 0 {
        return Allocation::new_format(0, output.format, kernel.owner.as_ref()).await;
    }
    let leases = inputs
        .iter()
        .map(|input| input.storage().read())
        .collect::<Result<Vec<_>>>()?;
    let reads = leases.iter().map(|lease| &**lease).collect::<Vec<_>>();
    let outputs = core::slice::from_ref(output);
    let destination = core::iter::once(Ok(Extent::fresh(bytes)));
    let predicted = position();
    let (mut launch, bindings) = admit(
        kernel,
        device,
        inputs,
        &reads,
        outputs,
        destination,
        &[],
        false,
        |i, o, _| bind(i, &o[0], predicted),
    )
    .await?;
    let mut allocation = Allocation::new_format(bytes, output.format, kernel.owner.as_ref()).await?;
    let mut command = prepare_reserved(position, reserve, async |stream| {
        if stream != predicted {
            launch = offer(kernel, device, &bindings.extents, || {
                bind_values(inputs, outputs, &bindings.extents, false, |i, o, _| {
                    bind(i, &o[0], stream)
                })
            })?;
        }
        // SAFETY: leases cover every preparation trial. For any stream
        // the entry writes the entire fresh output without reading it.
        unsafe {
            dispatch(
                device,
                kernel.module,
                &bindings,
                &launch,
                &reads,
                &[&mut allocation],
                &[],
                Initialized::Neither,
            )
            .await
        }
    })
    .await?;
    // SAFETY: the prepared resources and access grants remain live.
    unsafe { command.run()? };
    Ok(allocation)
}

pub(super) async unsafe fn allocate<A, W, const O: usize>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &[ValueSpec; O],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<[Storage; O]> {
    kernel.preflight_values(inputs, outputs, scratch)?;
    let leases = inputs
        .iter()
        .map(|v| v.storage().read_encoded())
        .collect::<Result<Vec<_>>>()?;
    let reads = leases.iter().map(|lease| &**lease).collect::<Vec<_>>();
    // SAFETY: inputs are read leased. allocate's caller promises complete
    // output initialization on success and write-before-read temporary use
    // for every preparation trial and the run.
    let allocations = unsafe { launch_fresh(kernel, device, inputs, &reads, outputs, scratch, bind).await? };
    allocations
        .into_iter()
        .zip(outputs)
        .map(|(allocation, value)| {
            // SAFETY: successful run initialized the complete fresh output; empty
            // outputs contain no values. Failed preparation/run never publishes.
            unsafe { Storage::initialized(value.dtype, allocation) }
        })
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("kernel output arity changed"))
}

pub(super) struct Bound<'buffers> {
    // Destroy commands before releasing their Storage access grants.
    pub dispatch: Option<Box<dyn ErasedDispatch>>,
    pub reads: Vec<Ref<'buffers, Allocation>>,
    pub writes: Vec<RefMut<'buffers, Allocation>>,
    pub scratch: Vec<Allocation>,
}

pub(super) async unsafe fn prepare_into<'buffers, A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&'buffers Tensor],
    outputs: &'buffers mut [&mut TensorMut],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<Bound<'buffers>> {
    let specs = kernel.writable_specs(inputs, outputs)?;
    let run = kernel.preflight_values(inputs, &specs, scratch)?;
    let reads = inputs
        .iter()
        .map(|v| v.storage().read_encoded())
        .collect::<Result<Vec<_>>>()?;
    let mut writes = outputs
        .iter()
        .map(|v| v.storage().write())
        .collect::<Result<Vec<_>>>()?;
    let (dispatch, scratch) = if run {
        let destinations = writes.iter().map(|write| Extent::of(write));
        let leased = reads.iter().map(|lease| &**lease).collect::<Vec<_>>();
        let (launch, bindings) = admit(
            kernel,
            device,
            inputs,
            &leased,
            &specs,
            destinations,
            scratch,
            true,
            bind,
        )
        .await?;
        let scratch = temporaries(device, scratch, crate::DType::U8).await?;
        // SAFETY: writable_specs checked disjoint destinations. The retained
        // Storage reads/writes grant access through preparation and replay;
        // caller guarantees the packet and entry contract.
        let command = unsafe {
            dispatch(
                device,
                kernel.module,
                &bindings,
                &launch,
                &leased,
                &writes.iter_mut().map(|v| &mut **v).collect::<Vec<_>>(),
                &scratch,
                Initialized::Outputs,
            )
            .await?
        };
        (Some(command), scratch)
    } else {
        (None, Vec::new())
    };
    Ok(Bound {
        dispatch,
        reads,
        writes,
        scratch,
    })
}

/// Run an entry for a built-in operation over storage its caller holds: read
/// access to `reads` and exclusive access to `writes`. Each destination is
/// exactly the bytes the entry writes, so it is bound write-only whether or
/// not the storage around it is initialized. Capture and gradients stay with
/// the caller, which a raw kernel call has to refuse.
///
/// # Safety
/// `reads[n]` is the allocation of `inputs[n]` and `writes[n]` the storage of
/// `outputs[n]`. The entry and the packet `bind` builds agree. The entry stays
/// inside the bound extents, reads only initialized bytes of `reads` and
/// writes every byte of each destination, which is disjoint from every input.
pub(super) async unsafe fn built_in<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    writes: &[&mut Allocation],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<()> {
    paired(inputs.len(), reads.len())?;
    paired(outputs.len(), writes.len())?;
    let destinations = writes.iter().map(|write| Extent::of(write));
    let (launch, bindings) = admit(kernel, device, inputs, reads, outputs, destinations, &[], false, bind).await?;
    // SAFETY: the caller holds the read and exclusive write access this
    // function's contract names through preparation and the run.
    let mut command = unsafe {
        dispatch(
            device,
            kernel.module,
            &bindings,
            &launch,
            reads,
            writes,
            &[],
            Initialized::Neither,
        )
        .await?
    };
    // SAFETY: the same access and entry contract still hold.
    unsafe { command.run() }
}

/// Admission binds resource `n` to value `n`.
fn paired(values: usize, allocations: usize) -> Result<()> {
    ensure!(
        values == allocations,
        "a built-in launch pairs each value with its allocation"
    );
    Ok(())
}

pub(super) async unsafe fn write_into<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &mut [&mut TensorMut],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<()> {
    // SAFETY: write_into's caller supplies the entry contract. This Bound owns
    // exactly the same Storage leases as the retained preparation path.
    let mut bound = unsafe { prepare_into(kernel, device, inputs, outputs, scratch, bind).await? };
    if let Some(dispatch) = &mut bound.dispatch {
        // SAFETY: Bound still holds every lease and the invocation is unchanged.
        unsafe {
            dispatch.run()?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[clumsy_compute_macros::test]
async fn interleaved_streams_reserve_only_an_accepted_replacement() -> Result<()> {
    use std::cell::Cell;

    for refuse in [true, false] {
        let next = Rc::new(Cell::new(0));
        let peer = next.clone();
        let result = prepare_reserved(
            || next.get(),
            || Ok(next.replace(next.get() + 1)),
            async |stream| {
                if stream == 0 {
                    // A peer takes stream zero while the first packet is being prepared.
                    peer.set(1);
                } else if refuse {
                    return Err(UnsupportedOperation {
                        backend: clumsy_kernels::catalogue::BackendKey::new("test"),
                        operation: "random fill",
                    }
                    .into());
                }
                Ok(stream)
            },
        )
        .await;
        if refuse {
            assert!(result.unwrap_err().is::<UnsupportedOperation>());
            assert_eq!(next.get(), 1);
        } else {
            assert_eq!(result?, 1);
            assert_eq!(next.get(), 2);
        }
    }
    Ok(())
}
