//! Shared guarded bindings for one-shot and prepared Tensor kernel execution.
use super::*;
use clumsy_compute::launch::LaunchDecision;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::ResolvedKernel;

/// A checked entry retained by one prepared binding. Native entries carry the
/// loaded image and owner identity; arguments and policy work remain per call.
pub(super) enum Entry<A, W> {
    Cpu(TypedKernel<A, W>),
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Native(ResolvedKernel<A, W>),
}
impl<A, W> Entry<A, W> {
    pub(super) fn resolve(owner: &Device, module: &Module, entry: &TypedKernel<A, W>) -> Result<Self> {
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let _ = module;
        Ok(match owner {
            Device::Cpu => Self::Cpu(*entry),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(_) => return Err(resources::unsupported(owner, entry.name())),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => Self::Native(ResolvedKernel::Cuda(
                device.modules().try_borrow_mut()?.resolve(module, entry)?,
            )),
            #[cfg(feature = "hip")]
            Device::Hip(device) => Self::Native(ResolvedKernel::Hip(
                device.modules().try_borrow_mut()?.resolve(module, entry)?,
            )),
        })
    }

    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Cpu(entry) => entry.name(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Native(entry) => entry.name(),
        }
    }

    pub(super) fn plan(&self, owner: &Device, args: &A, work: &W) -> Result<Option<LaunchDecision>> {
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let _ = (args, work);
        #[allow(unreachable_patterns)]
        match (self, owner) {
            (Self::Cpu(_), Device::Cpu) => Ok(None),
            #[cfg(feature = "cuda")]
            (Self::Native(ResolvedKernel::Cuda(entry)), Device::Cuda(device)) => Ok(Some(
                device.modules().try_borrow_mut()?.plan_resolved(entry, args, work)?,
            )),
            #[cfg(feature = "hip")]
            (Self::Native(ResolvedKernel::Hip(entry)), Device::Hip(device)) => Ok(Some(
                device.modules().try_borrow_mut()?.plan_resolved(entry, args, work)?,
            )),
            _ => Err(TensorError::BackendMismatch.into()),
        }
    }

    /// # Safety
    /// The packet obeys this entry's access and initialization contract, and the
    /// owner's allocation guards stay live until all work has been enqueued.
    pub(super) unsafe fn execute(&self, owner: &Device, args: A, work: &W) -> Result<()> {
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        let _ = work;
        #[allow(unreachable_patterns)]
        let decision: Option<LaunchDecision> = match (self, owner) {
            (Self::Cpu(entry), Device::Cpu) => {
                // SAFETY: the caller supplies this entry's packet over live CPU
                // bindings, with the retained read/write and scratch contracts.
                unsafe { entry.dispatch(args) };
                None
            }
            #[cfg(feature = "cuda")]
            (Self::Native(ResolvedKernel::Cuda(entry)), Device::Cuda(device)) => {
                // SAFETY: the caller retains this owner's allocation guards and
                // the resolved entry has already checked its complete host ABI.
                Some(unsafe {
                    device
                        .modules()
                        .try_borrow_mut()?
                        .launch_resolved(device.stream(), entry, &args, work)?
                })
            }
            #[cfg(feature = "hip")]
            (Self::Native(ResolvedKernel::Hip(entry)), Device::Hip(device)) => {
                // SAFETY: the caller retains this owner's allocation guards and
                // the resolved entry has already checked its complete host ABI.
                Some(unsafe {
                    device
                        .modules()
                        .try_borrow_mut()?
                        .launch_resolved(device.stream(), entry, &args, work)?
                })
            }
            _ => return Err(TensorError::BackendMismatch.into()),
        };
        if let Some(decision) = decision {
            ensure!(
                matches!(decision, LaunchDecision::Run(_)),
                "nonempty output kernel skipped initialization"
            );
        }
        Ok(())
    }
}

pub(super) fn with_bindings<R>(
    owner: &Device,
    input_ranges: &OperandRanges,
    inputs: &[&Tensor],
    reads: &[Ref<'_, Allocation>],
    destinations: Destinations<'_, '_>,
    scratch: &[usize],
    temporaries: &mut [Allocation],
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<R>,
) -> Result<R> {
    let Destinations {
        specs: outputs,
        allocations,
        initialized,
        ranges: output_ranges,
    } = destinations;
    let input_bytes = reads.iter().map(|v| v.num_bytes()).collect::<Vec<_>>();
    let output_bytes = allocations.iter().map(|v| v.num_bytes()).collect::<Vec<_>>();
    with_addresses(
        owner,
        input_ranges,
        output_ranges,
        reads,
        allocations,
        temporaries,
        |input_bases, output_bases, scratch_bases| {
            let inputs = inputs
                .iter()
                .zip(input_bases)
                .zip(input_bytes)
                .map(|((value, base), bytes)| Input {
                    value,
                    base: *base,
                    bytes,
                })
                .collect::<Vec<_>>();
            let outputs = outputs
                .iter()
                .zip(output_bases)
                .zip(output_bytes)
                .map(|((value, base), bytes)| Output {
                    value,
                    base: *base,
                    bytes,
                    initialized,
                })
                .collect::<Vec<_>>();
            let scratch = scratch
                .iter()
                .zip(scratch_bases)
                .map(|(bytes, base)| Scratch {
                    base: *base,
                    bytes: *bytes,
                })
                .collect::<Vec<_>>();
            bind(&inputs, &outputs, &scratch)
        },
    )
}

pub(super) fn with_addresses<R>(
    owner: &Device,
    input_ranges: &OperandRanges,
    output_ranges: &OperandRanges,
    reads: &[Ref<'_, Allocation>],
    allocations: &mut [&mut Allocation],
    temporaries: &mut [Allocation],
    call: impl FnOnce(&[usize], &[usize], &[usize]) -> Result<R>,
) -> Result<R> {
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = (input_ranges, output_ranges);
    match owner {
        #[cfg(feature = "dynamic")]
        Device::Dynamic(_) => Err(resources::unsupported(owner, "native pointer binding")),
        Device::Cpu => {
            let inputs = reads
                .iter()
                .map(|a| match &**a {
                    Allocation::Cpu(a) => Ok(a.as_ptr() as usize),
                    #[allow(unreachable_patterns)]
                    _ => Err(TensorError::BackendMismatch),
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut address = |a: &mut Allocation| match a {
                Allocation::Cpu(a) => Ok(a.as_mut_ptr() as usize),
                #[allow(unreachable_patterns)]
                _ => Err(TensorError::BackendMismatch),
            };
            let outputs = allocations
                .iter_mut()
                .map(|a| address(a))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let scratch = temporaries
                .iter_mut()
                .map(&mut address)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            call(&inputs, &outputs, &scratch)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            device.context().bind_to_thread()?;
            let mut guards = Vec::new();
            let mut input_addresses = Vec::new();
            let mut output_addresses = Vec::new();
            let mut scratch_addresses = Vec::new();
            for (index, a) in reads.iter().enumerate() {
                let Allocation::Cuda(a) = &**a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                // SAFETY: the enclosing Kernel contract bounds every access to
                // its declared footprint; ordinary callers bind the full extent.
                let (address, guard) = unsafe {
                    a.read_ranges(
                        operand_ranges(input_ranges, index).unwrap_or(core::slice::from_ref(&(0..a.num_bytes()))),
                    )?
                };
                input_addresses.push(address as usize);
                guards.push(guard);
            }
            for (index, a) in allocations.iter_mut().enumerate() {
                let Allocation::Cuda(a) = a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                let bytes = a.num_bytes();
                // SAFETY: the Kernel contract bounds writes to this footprint;
                // the checked allocation and guard remain owned through enqueue.
                let (address, guard) = unsafe {
                    a.write_ranges(operand_ranges(output_ranges, index).unwrap_or(core::slice::from_ref(&(0..bytes))))?
                };
                output_addresses.push(address as usize);
                guards.push(guard);
            }
            for a in temporaries {
                let Allocation::Cuda(a) = a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                let (address, guard) = a.write();
                scratch_addresses.push(address as usize);
                guards.push(guard);
            }
            let result = call(&input_addresses, &output_addresses, &scratch_addresses);
            drop(guards);
            device.context().check_err()?;
            result
        }
        #[cfg(feature = "hip")]
        Device::Hip(device) => {
            device.context().bind_to_thread()?;
            let mut guards = Vec::new();
            let mut input_addresses = Vec::new();
            let mut output_addresses = Vec::new();
            let mut scratch_addresses = Vec::new();
            for (index, a) in reads.iter().enumerate() {
                let Allocation::Hip(a) = &**a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                // SAFETY: the Kernel contract bounds reads to the declared footprint;
                // these guards retain the input until its enqueue completes.
                let (address, guard) = unsafe {
                    a.read_ranges(
                        operand_ranges(input_ranges, index).unwrap_or(core::slice::from_ref(&(0..a.num_bytes()))),
                    )?
                };
                input_addresses.push(address as usize);
                guards.push(guard);
            }
            for (index, a) in allocations.iter_mut().enumerate() {
                let Allocation::Hip(a) = a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                let bytes = a.num_bytes();
                // SAFETY: the Kernel contract bounds writes to this footprint;
                // the checked allocation and guard remain owned through enqueue.
                let (address, guard) = unsafe {
                    a.write_ranges(operand_ranges(output_ranges, index).unwrap_or(core::slice::from_ref(&(0..bytes))))?
                };
                output_addresses.push(address as usize);
                guards.push(guard);
            }
            for a in temporaries {
                let Allocation::Hip(a) = a else {
                    return Err(TensorError::BackendMismatch.into());
                };
                let (address, guard) = a.write();
                scratch_addresses.push(address as usize);
                guards.push(guard);
            }
            let result = call(&input_addresses, &output_addresses, &scratch_addresses);
            drop(guards);
            device.context().check_err()?;
            result
        }
    }
}

pub(super) unsafe fn execute<A, W>(
    owner: &Device,
    module: &Module,
    entry: &TypedKernel<A, W>,
    args: A,
    work: &W,
) -> Result<()> {
    if matches!(owner, Device::Cpu) {
        // SAFETY: Kernel::submit holds an allocate/write_into contract
        // that makes `args` this entry's packet over the live CPU addresses with_addresses supplied;
        // a CPU owner's bindings never carry device pointers.
        unsafe { entry.dispatch(args) };
    } else {
        // SAFETY: the same caller contract makes `args` match this entry's device ABI over this owner's
        // addresses, and the enclosing with_addresses keeps their stream guards live through enqueue.
        let decision = unsafe { owner.launch(module, entry, &args, work)? };
        ensure!(
            matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
            "nonempty output kernel skipped initialization"
        );
    }
    Ok(())
}
