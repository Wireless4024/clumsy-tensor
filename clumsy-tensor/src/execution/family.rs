//! Launch kernel-family entries over inputs on their owner. The caller
//! binds the operation's packets; this module owns leases and fresh results.
use super::calibration;
use crate::storage::Allocation;
use crate::{
    Result,
    Tensor,
    TensorError,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
use clumsy_compute::{
    Passes,
    TypedKernel,
    element::packet::Axes,
    execution::with_share,
    memory::Global,
};

/// Equal-shape gradient workers read the seed and saved values in one pass.
/// External axes have no shader binding: materialize just the non-dense views
/// on that owner instead of uploading a table the shader can't use.
pub(crate) async fn gradient_axes<const N: usize, const ROWS: usize>(
    sources: &mut [Tensor; N],
) -> Result<(Axes<ROWS>, Option<Tensor>)> {
    if sources.iter().all(|x| x.layout().is_contiguous()) {
        return Ok((Axes::flat(), None));
    }
    let layout = sources[0].layout();
    let rank = layout.rank();
    let mut words = Vec::with_capacity((N + 1) * rank);
    words.extend(layout.dims().map(|d| d as u64));
    for source in sources.iter() {
        words.extend((0..rank).map(|axis| source.layout().stride(axis) as u64));
    }
    if let Some(axes) = Axes::try_prepared::<N>(&words, rank, layout.numel()) {
        return Ok((axes, None));
    }
    #[cfg(feature = "dynamic")]
    if matches!(sources[0].device(), crate::DeviceRef::Dynamic(_)) {
        for source in sources {
            *source = crate::data::packed(source).await?;
        }
        return Ok((Axes::flat(), None));
    }
    let owner = sources[0].device().to_owned();
    let table = Tensor::from_slice_on(&words, &[words.len()], &owner).await?;
    Ok((Axes::external(Global::new(core::ptr::null()), rank), Some(table)))
}

/// The built-in family whose image holds the entry on a GPU backend.
#[derive(Clone, Copy)]
pub(crate) enum Family {
    #[cfg(all(feature = "dynamic", feature = "ggml"))]
    Ggml,
    #[cfg(feature = "dynamic")]
    Nn,
    Ternary,
    Data,
    Reduce,
    Indexing,
    Conv,
}
#[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
impl Family {
    fn module(self) -> &'static clumsy_kernels::Module {
        match self {
            #[cfg(all(feature = "dynamic", feature = "ggml"))]
            Family::Ggml => &clumsy_kernels::GGML,
            #[cfg(feature = "dynamic")]
            Family::Nn => &clumsy_kernels::NN,
            Family::Ternary => &clumsy_kernels::TERNARY,
            Family::Data => &clumsy_kernels::DATA,
            Family::Reduce => &clumsy_kernels::REDUCE,
            Family::Indexing => &clumsy_kernels::INDEXING,
            Family::Conv => &clumsy_kernels::CONV,
        }
    }
}

/// Validate differentiable value operands before a family forward is recorded.
/// Integer masks/indices are not value operands and must not be included here.
pub(crate) fn track_values(inputs: &[&Tensor], operation: &'static str) -> Result<bool> {
    let tracked = crate::autograd::recording() && inputs.iter().any(|t| t.requires_grad());
    if tracked {
        for input in inputs {
            check_same_dtype(input, operation)?;
        }
    }
    Ok(tracked)
}
/// Opt-in signature adapter for same-dtype F32, F64 and registered Decimal rules.
/// Frozen value operands still need readable supported values, not gradient slots.
pub(crate) fn check_same_dtype(tensor: &Tensor, operation: &'static str) -> Result<()> {
    tensor.storage().require_dense(operation)?;
    float_gradient(tensor.dtype(), operation)?;
    if let Some(node) = tensor.backprop()
        && node.gradient.dtype != tensor.dtype()
    {
        return Err(TensorError::UnsupportedGradient {
            operation,
            expected: tensor.dtype(),
            actual: node.gradient.dtype,
        }
        .into());
    }
    Ok(())
}
/// Explicit F32, F64 and registered Decimal cotangent policy for dense reference operations,
/// not an autograd admission rule. Other operation signatures use their own services.
pub(crate) fn float_gradient(
    dtype: crate::DType,
    operation: &'static str,
) -> Result<&'static crate::spec::GradientServices> {
    crate::capabilities::working_services(dtype)
        .ok_or_else(|| TensorError::UnsupportedOperation { operation, dtype }.into())
}
/// Opt-in first-order BF16 signatures. Explicit BF16 leaves keep BF16 boundaries;
/// the existing default-F32 leaf policy propagates F32 cotangents instead.
pub(crate) fn bf16_gradient(
    inputs: &[&Tensor],
    operation: &'static str,
) -> Result<&'static crate::spec::GradientServices> {
    let mut wide = false;
    for input in inputs {
        input.storage().require_dense(operation)?;
        anyhow::ensure!(input.dtype() == crate::DType::BF16, "{operation} requires BF16 values");
        if let Some(gradient) = input.gradient_spec() {
            anyhow::ensure!(
                matches!(gradient.dtype(), crate::DType::BF16 | crate::DType::F32),
                "{operation} requires BF16 or F32 cotangents"
            );
            wide |= gradient.dtype() == crate::DType::F32;
        }
    }
    Ok(if wide {
        crate::spec::services::<f32>()
    } else {
        crate::spec::services::<crate::BF16>()
    })
}
pub(crate) fn output_bytes(count: usize, width: usize) -> Result<usize> {
    count
        .checked_mul(width)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| TensorError::Layout(crate::LayoutError::ArithmeticOverflow).into())
}
/// Metadata was checked by the caller. Resolve the selected numerical entry
/// before copying any incompatible inputs, then re-enter its ordinary same-owner
/// path using these prepared graph values. No work/allocation on a compatible call.
pub(crate) async fn prepare<A>(
    family: Family,
    target: &Tensor,
    inputs: &[&Tensor],
    bytes: usize,
    kernel: TypedKernel<A>,
    operation: &'static str,
) -> Result<Option<Vec<Tensor>>> {
    prepare_entries(family, target, inputs, bytes, &[kernel], operation).await
}
pub(crate) async fn prepare_entries<A>(
    family: Family,
    target: &Tensor,
    inputs: &[&Tensor],
    bytes: usize,
    kernels: &[TypedKernel<A>],
    operation: &'static str,
) -> Result<Option<Vec<Tensor>>> {
    if inputs.iter().all(|value| value.device().same_device(&target.device())) {
        return Ok(None);
    }
    crate::transfer::check_implicit_inputs(operation, target, inputs)?;
    match target.device() {
        crate::DeviceRef::Cpu => {}
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => {
            if bytes != 0 {
                for kernel in kernels {
                    device.modules().borrow_mut().resources(family.module(), kernel)?;
                }
            }
        }
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => {
            if bytes != 0 {
                for kernel in kernels {
                    device.modules().borrow_mut().resources(family.module(), kernel)?;
                }
            }
        }
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(device) => {
            return Err(clumsy_kernels::backend::UnsupportedOperation {
                backend: device.erased().backend(),
                operation,
            }
            .into());
        }
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = (family, bytes, kernels);
    let mut prepared = Vec::with_capacity(inputs.len());
    for value in inputs {
        prepared.push(
            crate::transfer::prepare_input(value, target.device())
                .await?
                .into_owned(),
        );
    }
    Ok(Some(prepared))
}

/// Built-in family entries on a Dynamic owner. Each output and each
/// scratch range has its own root. The enclosing operation owns tracking
/// and capture, including whether any auxiliary results may be retained.
///
/// # Safety
/// Bind only the declared resources, at the extents each entry requires.
/// A single pass writes every output and writes scratch before reading it.
/// In a pair the first initializes all scratch and the second writes every
/// output. Neither may read a fresh output or modify an input. Only retain
/// scratch as a value if all its bytes were written in the declared dtype.
#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)] // Keep the input leases through both submissions.
pub(crate) async unsafe fn launch_dynamic<A, const O: usize>(
    family: Family,
    device: &crate::DynamicDevice,
    inputs: &[&Tensor],
    outputs: [(crate::DType, &crate::DynLayout); O],
    scratch: (crate::DType, &[usize]),
    bind: impl FnOnce(
        &[crate::operation::kernel::Input<'_>],
        &[crate::operation::kernel::Output<'_>],
        &[crate::operation::kernel::Scratch],
    ) -> Result<Passes<(TypedKernel<A>, A)>>,
) -> Result<([Allocation; O], Vec<Allocation>)> {
    let owner = crate::Device::Dynamic(device.clone());
    if inputs.iter().any(|input| !input.device().same_device(&owner.as_ref())) {
        return Err(TensorError::BackendMismatch.into());
    }
    anyhow::ensure!(
        O != 0 && outputs.iter().all(|(_, layout)| layout.is_contiguous()),
        "expected dense family outputs"
    );
    let destinations = outputs.map(|(dtype, layout)| crate::ValueSpec {
        layout: layout.clone(),
        offset: 0,
        dtype,
        format: crate::StorageFormat::Dense(dtype),
        owner: owner.clone(),
    });
    let leases = inputs
        .iter()
        .map(|input| match family {
            #[cfg(all(feature = "dynamic", feature = "ggml"))]
            Family::Ggml => input.storage().read_encoded(),
            _ => input.storage().read(),
        })
        .collect::<Result<Vec<_>>>()?;
    let reads = leases.iter().map(|lease| &**lease).collect::<Vec<_>>();
    // SAFETY: same-owner reads are held through submission and the caller
    // supplies the selected entries' extent and initialization guarantees.
    let (outputs, scratch) = unsafe {
        crate::operation::kernel::launch_family(
            &owner,
            device,
            family.module(),
            inputs,
            &reads,
            &destinations,
            scratch,
            bind,
        )
        .await?
    };
    let outputs = outputs
        .try_into()
        .map_err(|_| anyhow::anyhow!("family output count changed"))?;
    Ok((outputs, scratch))
}

/// One dense source (possibly strided) and a fresh contiguous result of the
/// same type. `bind` sees logical origins, not allocation bases. It must be
/// pure: a provider can inspect the packet before metadata moves to it.
///
/// # Safety
/// The caller selects an entry for `T`, checks the source layout, metadata
/// and output shape against its contract, and binds the same packet on all
/// owners. The entry must initialize the entire result without reading it.
/// Capture and gradient admission belong to the enclosing Tensor operation.
#[allow(clippy::await_holding_refcell_ref)] // Keep both read grants through preparation and submission.
pub(crate) async unsafe fn launch_dense<T: crate::TensorElement, A>(
    family: Family,
    source: &Tensor,
    output: &crate::DynLayout,
    metadata: &[u64],
    entry: TypedKernel<A>,
    operation: &'static str,
    bind: impl Fn(*const T, *mut T, *const u64) -> A,
) -> Result<Allocation> {
    let bytes = output_bytes(output.numel(), size_of::<T>())?;
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = source.device() {
        use crate::operation::kernel::{
            Input,
            Kernel,
            Output,
            Scratch,
        };

        let owner = source.device().to_owned();
        let destination = crate::ValueSpec {
            layout: output.clone(),
            offset: 0,
            dtype: T::DTYPE,
            format: crate::StorageFormat::Dense(T::DTYPE),
            owner: owner.clone(),
        };
        let kernel = Kernel::new(&owner, family.module(), &entry);
        let packet = |inputs: &[Input<'_>], outputs: &[Output<'_>], _: &[Scratch]| {
            let axes = match inputs.get(1) {
                Some(input) => input.dense::<u64>()?,
                None => core::ptr::null(),
            };
            Ok(bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?, axes))
        };
        let read = source.storage().read()?;
        let table;
        let axes;
        let (inputs, reads): (&[&Tensor], &[&Allocation]) = if metadata.is_empty() || output.is_empty() {
            (&[source], &[&read])
        } else {
            // The table is initialized input, not scratch. Reject a missing
            // entry before uploading even this small amount of device data.
            let shape = &[metadata.len()];
            let host = Tensor::from_slice(metadata, shape)?;
            kernel.offered_fresh(device, &[source, &host], core::slice::from_ref(&destination), packet)?;
            table = Tensor::from_slice_on(metadata, shape, &owner).await?;
            axes = table.storage().read()?;
            (&[source, &table], &[&read, &axes])
        };
        // SAFETY: read and axes grant initialized access, the destination is
        // fresh, and the caller supplies the entry's complete extent contract.
        let mut outputs = unsafe {
            kernel
                .built_in_fresh(device, inputs, reads, &[destination], packet)
                .await?
        };
        return outputs.pop().ok_or_else(|| anyhow::anyhow!("missing family output"));
    }
    launch(family, &[source], bytes, metadata, entry, operation, |p, out, axes| {
        bind(p[0] as *const T, out as *mut T, axes as *const u64)
    })
}

/// Only these built-in forwards may bind and run a shorter flat packet more
/// than once. A kernel taking the same arguments need not be pure.
pub(crate) enum Ternary {
    Where,
    Clamp,
    Fma(clumsy_compute::ops::Policy),
    #[cfg(test)]
    Count,
}

/// Single-output where, tensor clamp and FMA forwards. Their flat entries divide
/// work by CPU share; the family tag alone says nothing about that property.
/// `axes` is the unpacked broadcast plan: only an empty plan is flat. An inline
/// strided packet also needs no upload, but must stay on the caller.
// Hold all three read grants across the fork's barrier, including on drop.
#[allow(clippy::await_holding_refcell_ref)]
pub(crate) async fn map_ternary<A: 'static>(
    inputs: &[&Tensor; 3],
    layout: &crate::DynLayout,
    axes: &[u64],
    bytes: usize,
    kernel: TypedKernel<A>,
    forward: Ternary,
    bind: impl Fn(&[usize], usize, usize, Axes<6>) -> A + Send + Sync + 'static,
) -> Result<Allocation> {
    let (operation, policy) = match forward {
        Ternary::Where => ("where_cond", Some(0)),
        Ternary::Clamp => ("clamp", Some(0)),
        Ternary::Fma(policy) => ("FMA", Some(policy as u8)),
        #[cfg(test)]
        Ternary::Count => ("count_ternary", None),
    };
    let len = layout.numel();
    let sample = calibration::candidate(len) && policy.is_some();
    if (sample || len >= super::parallel::MIN_ELEMENTS)
        && axes.is_empty()
        && inputs
            .iter()
            .all(|input| matches!(input.device(), crate::DeviceRef::Cpu))
    {
        let [a, b, c] = inputs.map(|input| input.storage().read());
        let reads = [a?, b?, c?];
        let mut addresses = [0; 3];
        for (i, read) in reads.iter().enumerate() {
            let offset = inputs[i].start_offset() * inputs[i].dtype().size_in_bytes();
            addresses[i] = read.cpu(operation)?.as_ptr() as usize + offset;
        }
        let mut output = crate::CpuAllocation::new(bytes, 64)?;
        let destination = output.as_mut_ptr() as usize;
        let overhead = if sample {
            clumsy_runtime::rayon_fork_overhead().await
        } else {
            None
        };
        let run = move |out, count, share, shares| {
            let args = bind(&addresses, out, count, Axes::flat());
            // SAFETY: where (select or generate), clamp (generate) and FMA (map3)
            // divide these flat, equally sized spans by share. The output is
            // fresh and the guards and owners outlive every dispatch.
            unsafe { with_share(share, shares, || kernel.dispatch(args)) };
        };
        let Some(grain) = calibration::grain::<A>(len, overhead, policy.unwrap_or_default(), bytes / len, |out| {
            run(out as usize, calibration::SAMPLE, 0, 1);
        }) else {
            run(destination, len, 0, 1);
            return Ok(Allocation::Cpu(output));
        };
        let forked = super::parallel::fork(len, grain, *inputs, output, move |share, shares| {
            run(destination, len, share, shares);
        });
        return Ok(Allocation::Cpu(forked.join().await?));
    }

    let inline = Axes::<6>::try_prepared::<3>(axes, layout.rank(), len);
    let metadata = if inline.is_some() { &[][..] } else { axes };
    launch(
        Family::Ternary,
        inputs,
        bytes,
        metadata,
        kernel,
        operation,
        |p, out, meta| {
            let packet = inline.unwrap_or_else(|| {
                if axes.is_empty() {
                    Axes::flat()
                } else {
                    Axes::external(Global::new(meta as *const u64), layout.rank())
                }
            });
            bind(p, out, len, packet)
        },
    )
}

/// `bind` receives the inputs' element addresses (start offsets applied), the
/// output address and the uploaded metadata address; `metadata` is uploaded when
/// it is not empty.
pub(crate) fn launch<A>(
    family: Family,
    inputs: &[&Tensor],
    bytes: usize,
    metadata: &[u64],
    kernel: TypedKernel<A>,
    operation: &'static str,
    bind: impl Fn(&[usize], usize, usize) -> A,
) -> Result<Allocation> {
    launch_fallible(family, inputs, bytes, metadata, kernel, operation, |p, out, axes| {
        Ok(bind(p, out, axes))
    })
}
/// Fallible binding permits RNG reservation after allocation, before submission.
/// The ordinary wrapper above retains the same statically dispatched fast path.
pub(crate) fn launch_fallible<A>(
    family: Family,
    inputs: &[&Tensor],
    bytes: usize,
    metadata: &[u64],
    kernel: TypedKernel<A>,
    operation: &'static str,
    bind: impl Fn(&[usize], usize, usize) -> Result<A>,
) -> Result<Allocation> {
    launch_dispatches(family, inputs, bytes, metadata, 0, operation, |p, out, axes, _| {
        Ok(Passes::new((kernel, bind(p, out, axes)?), None))
    })
}
fn required_passes<P>(passes: impl IntoIterator<Item = P>) -> Result<impl Iterator<Item = P>> {
    let mut passes = passes.into_iter();
    let first = passes
        .next()
        .ok_or_else(|| anyhow::anyhow!("output initialization has no bound dispatch"))?;
    Ok(core::iter::once(first).chain(passes))
}

/// Submit every pass bound for a nonempty native output, in order. A first pass
/// may only initialize scratch or copy a base; its success cannot stand in for
/// a second pass. A skipped prerequisite must not be followed by another pass.
#[cfg(any(feature = "cuda", feature = "hip", test))]
fn submit_required<P>(
    passes: impl IntoIterator<Item = P>,
    mut submit: impl FnMut(P) -> Result<clumsy_compute::launch::LaunchDecision>,
) -> Result<()> {
    for pass in required_passes(passes)? {
        anyhow::ensure!(
            matches!(submit(pass)?, clumsy_compute::launch::LaunchDecision::Run(_)),
            "nonempty output kernel skipped initialization"
        );
    }
    Ok(())
}

/// One or more typed entries share the output, metadata and scratch
/// lifetime. Binding sees logical origins; every bound dispatch is required.
pub(crate) fn launch_dispatches<A, P: IntoIterator<Item = (TypedKernel<A>, A)>>(
    family: Family,
    inputs: &[&Tensor],
    bytes: usize,
    metadata: &[u64],
    scratch_bytes: usize,
    operation: &'static str,
    bind: impl Fn(&[usize], usize, usize, usize) -> Result<P>,
) -> Result<Allocation> {
    launch_dispatches_retained(family, inputs, bytes, metadata, scratch_bytes, operation, bind)
        .map(|(output, _)| output)
}

/// Retain the scratch owner for operation-managed numerical saves. The caller
/// must establish which scratch elements the dispatches initialize before
/// publishing them as a Tensor. Empty native outputs have no scratch owner.
pub(crate) fn launch_dispatches_retained<A, P: IntoIterator<Item = (TypedKernel<A>, A)>>(
    family: Family,
    inputs: &[&Tensor],
    bytes: usize,
    metadata: &[u64],
    scratch_bytes: usize,
    operation: &'static str,
    bind: impl Fn(&[usize], usize, usize, usize) -> Result<P>,
) -> Result<(Allocation, Option<Allocation>)> {
    let mut scratch = None;
    let output = launch_with_scratch(
        family,
        inputs,
        bytes,
        metadata,
        |device| {
            if scratch_bytes != 0 {
                scratch = Some(Allocation::new(scratch_bytes, device)?);
            }
            Ok(scratch.as_mut())
        },
        operation,
        bind,
    )?;
    Ok((output, scratch))
}

/// Request the caller's scratch on the output owner after output allocation.
/// Keep its exclusive write guard across every pass, including reads of previous
/// passes. A temporary can then return to its stream's pool without a host wait.
pub(crate) fn launch_with_scratch<'a, A, P: IntoIterator<Item = (TypedKernel<A>, A)>>(
    family: Family,
    inputs: &[&Tensor],
    bytes: usize,
    metadata: &[u64],
    scratch: impl FnOnce(crate::DeviceRef<'_>) -> Result<Option<&'a mut Allocation>>,
    operation: &'static str,
    bind: impl Fn(&[usize], usize, usize, usize) -> Result<P>,
) -> Result<Allocation> {
    for input in &inputs[1..] {
        if !input.device().same_device(&inputs[0].device()) {
            return Err(anyhow::Error::new(TensorError::BackendMismatch).context(operation));
        }
    }
    let storages = inputs
        .iter()
        .map(|input| input.storage().read())
        .collect::<Result<Vec<_>>>()?;
    let offsets: Vec<usize> = inputs
        .iter()
        .map(|input| input.start_offset() * input.dtype().size_in_bytes())
        .collect();
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = family;
    let result = match &*storages[0] {
        Allocation::Cpu(_) => {
            let addresses = storages
                .iter()
                .zip(&offsets)
                .map(|(storage, offset)| match &**storage {
                    Allocation::Cpu(data) => Ok(data.as_ptr() as usize + offset),
                    #[allow(unreachable_patterns)]
                    _ => Err(TensorError::BackendMismatch),
                })
                .collect::<core::result::Result<Vec<_>, _>>()?;
            let mut output = crate::CpuAllocation::new(bytes, 64)?;
            let scratch = scratch(crate::DeviceRef::Cpu)?
                .map(|a| a.cpu_mut(operation))
                .transpose()?;
            let passes = required_passes(bind(
                &addresses,
                output.as_mut_ptr() as usize,
                metadata.as_ptr() as usize,
                scratch.map_or(0, |v| v.as_mut_ptr() as usize),
            )?)?;
            // SAFETY: the dispatched arguments are whatever `bind` built from the inputs' guarded element
            // addresses, the fresh `bytes`-sized output, the metadata and the scratch; the entries stay in
            // bounds only if the caller derived extents and strides from the validated layouts and the sizes
            // it passed here. Row sort, for example, binds two disjoint output-sized buffers
            // and initializes each run before merging. The guards outlive the dispatch.
            unsafe {
                for (entry, args) in passes {
                    entry.dispatch(args);
                }
            }
            Ok(Allocation::Cpu(output))
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(first) => {
            use clumsy_kernels::cuda::UseGuard;
            let device = &first.device;
            let stream = device.stream();
            let mut output = crate::CudaAllocation::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::Cuda(output));
            }
            let scratch = scratch(crate::DeviceRef::Cuda(device))?;
            device.context().bind_to_thread()?;
            let uploaded = if metadata.is_empty() {
                None
            } else if matches!(family, Family::Data) {
                Some(device.layout_axes(metadata).context("prepare data layout metadata")?)
            } else {
                Some(stream.clone_htod(metadata).context("upload kernel metadata")?)
            };
            {
                let mut guards = Vec::new();
                let mut addresses = Vec::new();
                for (storage, offset) in storages.iter().zip(&offsets) {
                    let Allocation::Cuda(data) = &**storage else {
                        return Err(TensorError::BackendMismatch.into());
                    };
                    let (address, guard) = data.read();
                    addresses.push(address as usize + offset);
                    guards.push(guard);
                }
                let (destination, _output_guard) = output.write();
                let (axes, _axes_guard) = match &uploaded {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let (scratch_address, _scratch_guard) = match scratch {
                    Some(Allocation::Cuda(data)) => data.write(),
                    Some(_) => return Err(TensorError::BackendMismatch.into()),
                    None => (0, UseGuard::empty()),
                };
                let passes = bind(
                    &addresses,
                    destination as usize,
                    axes as usize,
                    scratch_address as usize,
                )?;
                // SAFETY: the same caller-built arguments as the CPU path, bound to this device's guarded
                // addresses; the entries read and write within the validated input spans, the fresh output and
                // the scratch only if the caller sized them from its layouts, and the guards outlive the launch.
                submit_required(passes, |(entry, args)| unsafe {
                    device.launch(family.module(), &entry, &args, &())
                })?;
            }
            device.context().check_err()?;
            Ok(Allocation::Cuda(output))
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(first) => {
            use clumsy_kernels::hip::UseGuard;
            let device = &first.device;
            let stream = device.stream();
            let mut output = crate::HipAllocation::new(bytes, device)?;
            if bytes == 0 {
                return Ok(Allocation::Hip(output));
            }
            let scratch = scratch(crate::DeviceRef::Hip(device))?;
            device.context().bind_to_thread()?;
            let uploaded = if metadata.is_empty() {
                None
            } else {
                Some(device.upload(metadata).context("upload kernel metadata")?)
            };
            {
                let mut guards = Vec::new();
                let mut addresses = Vec::new();
                for (storage, offset) in storages.iter().zip(&offsets) {
                    let Allocation::Hip(data) = &**storage else {
                        return Err(TensorError::BackendMismatch.into());
                    };
                    let (address, guard) = data.read();
                    addresses.push(address as usize + offset);
                    guards.push(guard);
                }
                let (destination, _output_guard) = output.write();
                let (axes, _axes_guard) = match &uploaded {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let (scratch_address, _scratch_guard) = match scratch {
                    Some(Allocation::Hip(data)) => data.write(),
                    Some(_) => return Err(TensorError::BackendMismatch.into()),
                    None => (0, UseGuard::empty()),
                };
                let passes = bind(
                    &addresses,
                    destination as usize,
                    axes as usize,
                    scratch_address as usize,
                )?;
                // SAFETY: the same caller-built arguments as the CPU path, bound to this device's guarded
                // addresses; the entries read and write within the validated input spans, the fresh output and
                // the scratch only if the caller sized them from its layouts, and the guards outlive the launch.
                submit_required(passes, |(entry, args)| unsafe {
                    device.launch(family.module(), &entry, &args, &())
                })?;
            }
            device.context().check_err()?;
            Ok(Allocation::Hip(output))
        }
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(value) => Err(clumsy_kernels::backend::UnsupportedOperation {
            backend: value.device().erased().backend(),
            operation,
        }
        .into()),
    };
    if result.is_ok() {
        match family {
            Family::Reduce => crate::tuning::unenrolled(crate::tuning::ProfileFamily::Reduce),
            Family::Data => crate::tuning::unenrolled(crate::tuning::ProfileFamily::Data),
            _ => {}
        }
    }
    result
}

/// One source and two independently owned outputs, used by one-pass checked
/// conversion. The caller validates both initialized extents before publication.
pub(crate) fn launch_pair<A>(
    family: Family,
    source: &Tensor,
    bytes: [usize; 2],
    metadata: &[u64],
    kernel: TypedKernel<A>,
    bind: impl Fn(usize, [usize; 2], usize) -> A,
) -> Result<[Allocation; 2]> {
    let storage = source.storage().read()?;
    let offset = source.start_offset() * source.dtype().size_in_bytes();
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    let _ = family;
    match &*storage {
        Allocation::Cpu(input) => {
            let mut output = crate::CpuAllocation::new(bytes[0], 64)?;
            let mut status = crate::CpuAllocation::new(bytes[1], 64)?;
            let args = bind(
                input.as_ptr() as usize + offset,
                [output.as_mut_ptr() as usize, status.as_mut_ptr() as usize],
                metadata.as_ptr() as usize,
            );
            // SAFETY: `args` binds the source's guarded element address, both fresh outputs sized by
            // `bytes` and the metadata; the kernel stays within them only if the caller (checked conversion
            // in cast.rs) derived every extent from the validated layouts, which it does.
            unsafe {
                kernel.dispatch(args);
            }
            Ok([Allocation::Cpu(output), Allocation::Cpu(status)])
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(input) => {
            use clumsy_kernels::cuda::UseGuard;
            let device = &input.device;
            let stream = device.stream();
            let mut output = crate::CudaAllocation::new(bytes[0], device)?;
            let mut status = crate::CudaAllocation::new(bytes[1], device)?;
            if bytes == [0, 0] {
                return Ok([Allocation::Cuda(output), Allocation::Cuda(status)]);
            }
            device.context().bind_to_thread()?;
            let uploaded = if metadata.is_empty() {
                None
            } else {
                Some(stream.clone_htod(metadata).context("upload checked cast metadata")?)
            };
            {
                let (source, _source_guard) = input.read();
                let (destination, _output_guard) = output.write();
                let (flags, _status_guard) = status.write();
                let (axes, _axes_guard) = match &uploaded {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = bind(
                    source as usize + offset,
                    [destination as usize, flags as usize],
                    axes as usize,
                );
                // SAFETY: `args` binds the source's guarded element address, both fresh outputs sized by
                // `bytes` and the metadata; the kernel stays within them only if the caller (checked conversion
                // in cast.rs) derived every extent from the validated layouts, which it does.
                submit_required(Passes::new(args, None), |args| unsafe {
                    device.launch(family.module(), &kernel, &args, &())
                })?;
            }
            device.context().check_err()?;
            Ok([Allocation::Cuda(output), Allocation::Cuda(status)])
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(input) => {
            use clumsy_kernels::hip::UseGuard;
            let device = &input.device;
            let stream = device.stream();
            let mut output = crate::HipAllocation::new(bytes[0], device)?;
            let mut status = crate::HipAllocation::new(bytes[1], device)?;
            if bytes == [0, 0] {
                return Ok([Allocation::Hip(output), Allocation::Hip(status)]);
            }
            device.context().bind_to_thread()?;
            let uploaded = if metadata.is_empty() {
                None
            } else {
                Some(device.upload(metadata).context("upload checked cast metadata")?)
            };
            {
                let (source, _source_guard) = input.read();
                let (destination, _output_guard) = output.write();
                let (flags, _status_guard) = status.write();
                let (axes, _axes_guard) = match &uploaded {
                    Some(data) => data.device_ptr(stream)?,
                    None => (0, UseGuard::empty()),
                };
                let args = bind(
                    source as usize + offset,
                    [destination as usize, flags as usize],
                    axes as usize,
                );
                // SAFETY: `args` binds the source's guarded element address, both fresh outputs sized by
                // `bytes` and the metadata; the kernel stays within them only if the caller (checked conversion
                // in cast.rs) derived every extent from the validated layouts, which it does.
                submit_required(Passes::new(args, None), |args| unsafe {
                    device.launch(family.module(), &kernel, &args, &())
                })?;
            }
            device.context().check_err()?;
            Ok([Allocation::Hip(output), Allocation::Hip(status)])
        }
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(value) => Err(clumsy_kernels::backend::UnsupportedOperation {
            backend: value.device().erased().backend(),
            operation: kernel.name(),
        }
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::submit_required;
    use clumsy_compute::Passes;
    use clumsy_compute::launch::{
        LaunchConfig,
        LaunchDecision,
        LaunchPlan,
    };
    use clumsy_kernels::ternary::fma::{
        self,
        FmaArgs,
    };
    use std::sync::atomic::{
        AtomicUsize,
        Ordering::Relaxed,
    };

    static ENTRIES: AtomicUsize = AtomicUsize::new(0);
    static ELEMENTS: AtomicUsize = AtomicUsize::new(0);

    #[clumsy_compute::kernel]
    /// # Safety
    /// The packet must satisfy the flat CPU contract of `fma::map`.
    unsafe fn count_ternary(args: FmaArgs<f32>) {
        ENTRIES.fetch_add(1, Relaxed);
        let count = |a: f32, b: f32, c: f32| {
            ELEMENTS.fetch_add(1, Relaxed);
            a.mul_add(b, c)
        };
        // SAFETY: the caller supplies three dense spans and a fresh output.
        unsafe { fma::map(&count, &args) };
    }

    #[clumsy_compute_macros::test]
    async fn ternary_threshold_changes_entry_count_not_element_count() -> crate::Result<()> {
        let min = super::super::parallel::MIN_ELEMENTS;
        if min > 1 << 24 {
            return Ok(());
        }
        for len in [min - 1, min, min + 17] {
            let x = crate::Tensor::from_vec(vec![2f32; len], &[len])?;
            super::map_ternary(
                &[&x; 3],
                x.layout(),
                &[],
                len * size_of::<f32>(),
                count_ternary::TYPED,
                super::Ternary::Count,
                |p, out, len, _| {
                    FmaArgs::new(
                        p[0] as *const f32,
                        p[1] as *const f32,
                        p[2] as *const f32,
                        out as *mut f32,
                        len,
                        Default::default(),
                    )
                },
            )
            .await?;
            assert_eq!(ELEMENTS.swap(0, Relaxed), len);
            let entries = ENTRIES.swap(0, Relaxed);
            if len < min {
                assert_eq!(entries, 1);
            } else {
                assert!(entries > 1, "{len} elements ran in a single entry");
            }
        }
        Ok(())
    }

    #[test]
    fn nonempty_output_requires_each_bound_pass() {
        let run = LaunchDecision::Run(LaunchPlan {
            config: LaunchConfig {
                workgroup_count: [1; 3],
                workgroup_size: [1; 3],
                dynamic_shared_bytes: 0,
                cooperative: false,
            },
            work_items: 1,
        });
        let skip = LaunchDecision::Skip;
        for (first, second, expected_calls, ok) in [
            (skip, None, 1, false),
            (skip, Some(run), 1, false),
            (run, Some(skip), 2, false),
            (run, Some(run), 2, true),
        ] {
            let mut calls = Vec::new();
            let passes = Passes::new((0, first), second.map(|decision| (1, decision)));
            let result = submit_required(passes, |(label, decision)| {
                calls.push(label);
                Ok(decision)
            });
            assert_eq!(calls, [0, 1][..expected_calls]);
            assert_eq!(result.is_ok(), ok);
        }
        let mut calls = Vec::new();
        let error = submit_required(Passes::new(0, Some(1)), |label| {
            calls.push(label);
            anyhow::bail!("first pass failed")
        })
        .unwrap_err();
        assert_eq!(calls, [0]);
        assert_eq!(error.to_string(), "first pass failed");

        for (decisions, expected_calls, ok) in [
            (&[][..], 0, false),
            (&[run, run, run][..], 3, true),
            (&[run, skip, run][..], 2, false),
        ] {
            let mut calls = 0;
            let result = submit_required(decisions.iter().copied(), |decision| {
                calls += 1;
                Ok(decision)
            });
            assert_eq!(calls, expected_calls);
            assert_eq!(result.is_ok(), ok);
        }
        let mut calls = Vec::new();
        let result = submit_required(0..3, |index| {
            calls.push(index);
            anyhow::ensure!(index != 1, "middle pass failed");
            Ok(run)
        });
        assert_eq!(calls, [0, 1]);
        assert_eq!(result.unwrap_err().to_string(), "middle pass failed");
    }

    #[clumsy_compute_macros::test]
    async fn cpu_rejects_an_empty_dispatch_sequence() -> crate::Result<()> {
        let source = crate::Tensor::from_slice_on(&[1f32], &[1], &crate::Device::Cpu).await?;
        let result = super::launch_dispatches::<clumsy_kernels::data::row_sort::RowSortArgs<f32, u32>, _>(
            super::Family::Data,
            &[&source],
            4,
            &[],
            0,
            "empty_dispatch_test",
            |_, _, _, _| Ok(core::iter::empty()),
        );
        assert!(result.is_err());
        Ok(())
    }
}
