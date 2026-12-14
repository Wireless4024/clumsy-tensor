//! Dynamic devices take an entry's packet in its shader argument form. The
//! binding callback that builds a native packet builds this one as well, over
//! stand-in addresses that name the invocation's resources instead of memory.
//! The entry's admission predicate counts the work, since a launch policy
//! needs a native driver's device facts.
use super::*;
use crate::DynamicDevice;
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
use std::{
    cell::RefMut,
    rc::Rc,
};

/// Resource `n` of an invocation (its inputs, outputs, then scratch) owns the
/// stand-in addresses from `(n + 1) << SLOT_BITS`. The low bits are a byte's
/// physical offset in its root allocation, so the binding callback's alignment
/// checks judge the address of a backend that binds whole roots. A backend
/// that binds elsewhere rebases the views and judges its own packet.
/// No resource owns address zero: a null handle names none.
const SLOT_BITS: u32 = 40;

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
    fn stand_in(self, resource: usize) -> Result<usize> {
        let limit = 1u64 << SLOT_BITS;
        let end = self.origin.checked_add(self.bytes).map(|end| end as u64);
        ensure!(
            end.is_some_and(|end| end < limit),
            "dynamic kernel resource ends at or past 2^{SLOT_BITS} bytes"
        );
        let base = (resource as u64 + 1)
            .checked_mul(limit)
            .and_then(|slot| slot.checked_add(self.origin as u64))
            .and_then(|base| usize::try_from(base).ok());
        base.context("dynamic kernel binds too many resources")
    }
}

/// The resource a stand-in address names and the byte offset inside it.
fn resolve(address: u64, extents: &[Extent]) -> Result<(usize, u64)> {
    let resource = (address >> SLOT_BITS)
        .checked_sub(1)
        .and_then(|resource| usize::try_from(resource).ok());
    let found = resource.and_then(|resource| Some((resource, extents.get(resource)?)));
    let (resource, extent) = found.context("kernel packet view names no bound input, output or scratch")?;
    let physical = address & ((1 << SLOT_BITS) - 1);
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

/// An admitted invocation: everything a launch needs except the resources.
struct Launch {
    packet: KernelPacket,
    work_items: u64,
    module: Rc<dyn ErasedModule>,
    /// The extents the packet was bound to, in resource order.
    extents: Vec<Extent>,
}

/// Bind the entry's packet over the extents `ranges` gives, which follow the
/// inputs, the outputs and then the scratch, and ask the device for the
/// launch. Nothing is allocated.
fn offer<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &[ValueSpec],
    ranges: impl FnOnce() -> Result<Vec<Extent>>,
    initialized: bool,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<(KernelPacket, u64, Vec<Extent>)> {
    let name = kernel.entry.name();
    // A dynamic device runs entries whose packet has a shader argument form
    // and whose work a metadata predicate counts.
    let (Some(form), Some(admission)) = (kernel.entry.shader_form(), kernel.entry.admission()) else {
        return Err(unsupported(kernel.owner, name));
    };
    let extents = ranges()?;
    let bases = extents
        .iter()
        .enumerate()
        .map(|(resource, extent)| extent.stand_in(resource))
        .collect::<Result<Vec<_>>>()?;
    let args = {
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
        bind(&inputs, &outputs, &scratch)?
    };
    let work_items = admission(&args)?;
    ensure!(work_items != 0, "nonempty output kernel skipped initialization");
    let packet = KernelPacket::resolved(form, &args, |address| resolve(address, &extents))?;
    if !device
        .erased()
        .supports(&packet.operation(Some(kernel.module), name, work_items))?
    {
        return Err(unsupported(kernel.owner, name));
    }
    Ok((packet, work_items, extents))
}

/// Whether the device takes the entry for these values and fresh outputs,
/// asked before a value moves to it. Each value stands in as a root of its own
/// size: the packet is the one the launch then admits, resolved against those
/// stand-in ranges.
pub(super) fn offered_fresh<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &[ValueSpec],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<()> {
    // A launch with nothing to write is skipped, so there is nothing to refuse.
    if outputs.iter().all(|value| value.layout.is_empty()) {
        return Ok(());
    }
    let ranges = || {
        inputs
            .iter()
            .map(|input| Ok(Extent::fresh(input.storage().num_bytes())))
            .chain(outputs.iter().map(|value| output_bytes(value).map(Extent::fresh)))
            .collect()
    };
    offer(kernel, device, inputs, outputs, ranges, false, bind).map(drop)
}

/// Bind the entry's packet and admit it, before any fresh output or scratch
/// exists. `destinations` holds the outputs' extents.
async fn admit<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    destinations: Vec<Extent>,
    scratch: &[usize],
    initialized: bool,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<Launch> {
    let ranges = || {
        let mut extents = reads.iter().map(|read| Extent::of(read)).collect::<Result<Vec<_>>>()?;
        extents.extend(destinations);
        extents.extend(scratch.iter().map(|bytes| Extent::fresh(*bytes)));
        Ok(extents)
    };
    let (packet, work_items, extents) = offer(kernel, device, inputs, outputs, ranges, initialized, bind)?;
    let module = device.load_module(kernel.module).await?;
    Ok(Launch {
        packet,
        work_items,
        module,
        extents,
    })
}

async fn temporaries(owner: &Device, scratch: &[usize]) -> Result<Vec<Allocation>> {
    let mut allocations = Vec::with_capacity(scratch.len());
    for bytes in scratch {
        allocations.push(Allocation::new_format(*bytes, StorageFormat::Dense(crate::DType::U8), owner.as_ref()).await?);
    }
    Ok(allocations)
}

fn view(allocation: &Allocation, access: Access, initialization: Initialization) -> Result<ResourceView<'_>> {
    match allocation {
        Allocation::Dynamic(allocation) => allocation.resource(access, initialization),
        _ => Err(TensorError::BackendMismatch.into()),
    }
}

/// Caller holds the Storage leases and the raw entry's full access contract.
async unsafe fn dispatch(
    device: &DynamicDevice,
    module: &Module,
    entry: &'static str,
    launch: &Launch,
    reads: &[&Allocation],
    outputs: &[&mut Allocation],
    scratch: &[Allocation],
    initialized: bool,
) -> Result<Box<dyn ErasedDispatch>> {
    let mut resources = Vec::with_capacity(reads.len() + outputs.len() + scratch.len());
    for input in reads {
        resources.push(view(input, Access::Read, Initialization::Initialized)?);
    }
    for output in outputs {
        resources.push(view(
            output,
            if initialized { Access::ReadWrite } else { Access::Write },
            if initialized {
                Initialization::Initialized
            } else {
                Initialization::Uninitialized
            },
        )?);
    }
    for temporary in scratch {
        resources.push(view(temporary, Access::Write, Initialization::Uninitialized)?);
    }
    // The packet's offsets were resolved against these extents.
    ensure!(
        resources
            .iter()
            .map(|view| Extent {
                origin: view.offset(),
                bytes: view.bytes(),
            })
            .eq(launch.extents.iter().copied()),
        "dynamic kernel resources differ from the extents its packet was bound to"
    );
    // SAFETY: the caller holds initialized reads, exclusive outputs and owned
    // scratch through preparation (which may tune); the packet obeys the same
    // raw entry contract. The returned command retains resources, not leases.
    unsafe {
        device
            .erased()
            .prepare(
                launch.packet.operation(Some(module), entry, launch.work_items),
                &resources,
                Some(&*launch.module),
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
/// The caller holds initialized read access to `reads`, and the entry and the
/// packet `bind` builds agree. The entry stays inside the bound extents,
/// writes every byte of each output and writes scratch before reading it.
async unsafe fn launch_fresh<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<Vec<Allocation>> {
    let destinations = outputs
        .iter()
        .map(|value| output_bytes(value).map(Extent::fresh))
        .collect::<Result<_>>()?;
    let launch = admit(
        kernel,
        device,
        inputs,
        reads,
        outputs,
        destinations,
        scratch,
        false,
        bind,
    )
    .await?;
    let mut allocations = fresh(kernel.owner, outputs).await?;
    let scratch = temporaries(kernel.owner, scratch).await?;
    // SAFETY: the caller holds the reads; outputs and scratch are fresh and
    // private, and the caller's entry contract covers every preparation trial
    // and the run.
    let mut command = unsafe {
        dispatch(
            device,
            kernel.module,
            kernel.entry.name(),
            &launch,
            reads,
            &allocations.iter_mut().collect::<Vec<_>>(),
            &scratch,
            false,
        )
        .await?
    };
    // SAFETY: the same access and entry contract still hold.
    unsafe {
        command.run()?;
    }
    Ok(allocations)
}

fn output_bytes(value: &ValueSpec) -> Result<usize> {
    value
        .layout
        .numel()
        .checked_mul(value.dtype.size_in_bytes())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| TensorError::StorageBounds.into())
}

async fn fresh(owner: &Device, outputs: &[ValueSpec]) -> Result<Vec<Allocation>> {
    let mut allocations = Vec::with_capacity(outputs.len());
    for value in outputs {
        allocations.push(Allocation::new_format(output_bytes(value)?, value.format, owner.as_ref()).await?);
    }
    Ok(allocations)
}

pub(super) async unsafe fn allocate<A, W, const O: usize>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    outputs: &[ValueSpec; O],
    scratch: &[usize],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<[Storage; O]> {
    let run = kernel.preflight_values(inputs, outputs, scratch)?;
    let leases = inputs
        .iter()
        .map(|v| v.storage().read_encoded())
        .collect::<Result<Vec<_>>>()?;
    let reads = leases.iter().map(|lease| &**lease).collect::<Vec<_>>();
    let allocations = if run {
        // SAFETY: inputs are read leased. allocate's caller promises complete
        // output initialization on success and write-before-read temporary use
        // for every preparation trial and the run.
        unsafe { launch_fresh(kernel, device, inputs, &reads, outputs, scratch, bind).await? }
    } else {
        fresh(kernel.owner, outputs).await?
    };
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
        let destinations = writes
            .iter()
            .map(|write| Extent::of(write))
            .collect::<Result<Vec<_>>>()?;
        let leased = reads.iter().map(|lease| &**lease).collect::<Vec<_>>();
        let launch = admit(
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
        let scratch = temporaries(kernel.owner, scratch).await?;
        // SAFETY: writable_specs checked disjoint destinations. The retained
        // Storage reads/writes grant access through preparation and replay;
        // caller guarantees the packet and entry contract.
        let command = unsafe {
            dispatch(
                device,
                kernel.module,
                kernel.entry.name(),
                &launch,
                &leased,
                &writes.iter_mut().map(|v| &mut **v).collect::<Vec<_>>(),
                &scratch,
                true,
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
    paired(inputs, reads, outputs.len(), writes.len())?;
    let destinations = writes
        .iter()
        .map(|write| Extent::of(write))
        .collect::<Result<Vec<_>>>()?;
    let launch = admit(kernel, device, inputs, reads, outputs, destinations, &[], false, bind).await?;
    // SAFETY: the caller holds the read and exclusive write access this
    // function's contract names through preparation and the run.
    let mut command = unsafe {
        dispatch(
            device,
            kernel.module,
            kernel.entry.name(),
            &launch,
            reads,
            writes,
            &[],
            false,
        )
        .await?
    };
    // SAFETY: the same access and entry contract still hold.
    unsafe { command.run() }
}

/// As [`built_in`], into outputs this call allocates once the launch is
/// admitted. An output with no values is allocated without a launch.
///
/// # Safety
/// As for [`built_in`], with every output fresh: the entry writes each one
/// in full and reads none of them.
pub(super) async unsafe fn built_in_fresh<A, W>(
    kernel: &Kernel<'_, A, W>,
    device: &DynamicDevice,
    inputs: &[&Tensor],
    reads: &[&Allocation],
    outputs: &[ValueSpec],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<Vec<Allocation>> {
    paired(inputs, reads, outputs.len(), outputs.len())?;
    if outputs.iter().all(|value| value.layout.is_empty()) {
        return fresh(kernel.owner, outputs).await;
    }
    // SAFETY: the caller upholds the same contract; the outputs are fresh.
    unsafe { launch_fresh(kernel, device, inputs, reads, outputs, &[], bind).await }
}

/// Admission binds resource `n` to value `n`, so each list pairs with its values.
fn paired(inputs: &[&Tensor], reads: &[&Allocation], outputs: usize, writes: usize) -> Result<()> {
    ensure!(
        inputs.len() == reads.len() && outputs == writes,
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
