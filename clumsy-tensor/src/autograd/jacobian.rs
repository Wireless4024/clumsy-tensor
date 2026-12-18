//! Dense output-major Jacobian blocks assembled from ordinary product sweeps.
use super::{
    ConstantOutputs,
    functional,
    in_mode,
    jvp_many,
    jvp_many_graph,
    vjp_many,
    vjp_many_graph,
};
use crate::operation::shape;
use crate::{
    DType,
    DynLayout,
    Result,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};

fn shapes(outputs: &[&Tensor], inputs: &[&Tensor], constants: ConstantOutputs) -> Result<Vec<Vec<Vec<usize>>>> {
    crate::reject_capture("functional Jacobian execution inside forward capture")?;
    functional::targets(inputs)?;
    ensure!(!outputs.is_empty(), "functional Jacobian requires outputs");
    let first = inputs[0];
    for &value in inputs.iter().chain(outputs) {
        functional::domain(value)?;
        if value.dtype() != first.dtype() {
            return Err(TensorError::DType {
                expected: first.dtype(),
                actual: value.dtype(),
            }
            .into());
        }
        if !value.device().same_device(&first.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
        crate::spec::extent(value.layout(), value.dtype())?;
    }
    for output in outputs {
        ensure!(
            output.requires_grad() || constants == ConstantOutputs::Allow,
            TensorError::NoGradient
        );
    }
    let count = |values: &[&Tensor]| {
        values.iter().try_fold(0usize, |n, value| {
            n.checked_add(value.numel())
                .context("Jacobian coordinate count overflow")
        })
    };
    let n = count(inputs)?;
    let m = count(outputs)?;
    crate::spec::extent(&DynLayout::contiguous(&[m, n])?, first.dtype())?;
    outputs
        .iter()
        .map(|output| {
            inputs
                .iter()
                .map(|input| {
                    let rank = output
                        .layout()
                        .rank()
                        .checked_add(input.layout().rank())
                        .context("Jacobian rank overflow")?;
                    let mut dims = Vec::new();
                    dims.try_reserve_exact(rank)?;
                    dims.extend(output.layout().dims());
                    dims.extend(input.layout().dims());
                    crate::spec::extent(&DynLayout::contiguous(&dims)?, first.dtype())?;
                    Ok(dims)
                })
                .collect()
        })
        .collect()
}
async fn zero(value: &Tensor, dims: &[usize]) -> Result<Tensor> {
    crate::data::scalar_like(value, 0.).await?.broadcast_as(dims)
}
async fn basis(value: &Tensor, coordinate: usize) -> Result<Tensor> {
    // Never mutate a previous basis: a graph result may retain its storage.
    let dims = value.layout().dims().collect::<Vec<_>>();
    let device = value.device().to_owned();
    match value.dtype() {
        DType::F32 => {
            let mut data = Vec::new();
            data.try_reserve_exact(value.numel())?;
            data.resize(value.numel(), 0f32);
            data[coordinate] = 1.;
            Tensor::from_slice_on(&data, &dims, &device).await
        }
        DType::F64 => {
            let mut data = Vec::new();
            data.try_reserve_exact(value.numel())?;
            data.resize(value.numel(), 0f64);
            data[coordinate] = 1.;
            Tensor::from_slice_on(&data, &dims, &device).await
        }
        DType::DECIMAL128 => {
            let mut data = Vec::new();
            data.try_reserve_exact(value.numel())?;
            data.resize(value.numel(), clumsy_compute::BigDecimal::<3>::ZERO);
            data[coordinate] = clumsy_compute::BigDecimal::<3>::ONE;
            Tensor::from_slice_on(&data, &dims, &device).await
        }
        DType::DECIMAL512 => {
            let mut data = Vec::new();
            data.try_reserve_exact(value.numel())?;
            data.resize(value.numel(), clumsy_compute::BigDecimal::<15>::ZERO);
            data[coordinate] = clumsy_compute::BigDecimal::<15>::ONE;
            Tensor::from_slice_on(&data, &dims, &device).await
        }
        _ => unreachable!("validated Jacobian dtype"),
    }
}
async fn sweep(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    row: &[Tensor],
    constants: ConstantOutputs,
    forward: bool,
    graph: bool,
) -> Result<Vec<Tensor>> {
    let refs = row.iter().collect::<Vec<_>>();
    let rows = [refs.as_slice()];
    let mut values = match (forward, graph) {
        (true, false) => jvp_many(outputs, inputs, &rows, constants).await?,
        (true, true) => jvp_many_graph(outputs, inputs, &rows, constants).await?,
        (false, false) => vjp_many(outputs, inputs, &rows, constants).await?,
        (false, true) => vjp_many_graph(outputs, inputs, &rows, constants).await?,
    };
    Ok(values.remove(0))
}
async fn jacobian(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
    forward: bool,
    graph: bool,
) -> Result<Vec<Vec<Tensor>>> {
    let dims = shapes(outputs, inputs, constants)?;
    // The assembly operations must also record when the caller is inside no_grad.
    in_mode(graph, async {
        let seeded = if forward { inputs } else { outputs };
        let mut zeros = Vec::with_capacity(seeded.len());
        for value in seeded {
            zeros.push(zero(value, &value.layout().dims().collect::<Vec<_>>()).await?);
        }
        let mut pieces = outputs
            .iter()
            .map(|_| inputs.iter().map(|_| Vec::new()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut any = false;
        for (active, value) in seeded.iter().enumerate() {
            for coordinate in 0..value.numel() {
                any = true;
                let mut row = zeros.clone();
                row[active] = basis(value, coordinate).await?;
                let values = sweep(outputs, inputs, &row, constants, forward, graph).await?;
                for (other, derivative) in values.into_iter().enumerate() {
                    let (o, i) = if forward { (other, active) } else { (active, other) };
                    if outputs[o].is_empty() || inputs[i].is_empty() {
                        continue;
                    }
                    let width = if forward { outputs[o].numel() } else { inputs[i].numel() };
                    pieces[o][i].push(derivative.contiguous().await?.reshape(&[1, width])?);
                }
            }
        }
        // A zero coordinate domain still observes ordinary capability/replay rules.
        if !any {
            sweep(outputs, inputs, &zeros, constants, forward, graph).await?;
        }
        let mut result = Vec::with_capacity(dims.len());
        for (o, blocks) in dims.into_iter().enumerate() {
            let mut row = Vec::with_capacity(blocks.len());
            for (i, dims) in blocks.into_iter().enumerate() {
                if outputs[o].is_empty() || inputs[i].is_empty() {
                    row.push(zero(inputs[i], &dims).await?);
                    continue;
                }
                // Forward columns are packed as rows, then transposed once. Packing
                // [m,1] along axis 1 would make cat issue m copies per input column.
                let packed = shape::cat(&pieces[o][i].iter().collect::<Vec<_>>(), 0).await?;
                let packed = if forward {
                    packed.permute(&[1, 0])?.contiguous().await?
                } else {
                    packed
                };
                row.push(packed.reshape(&dims)?);
            }
            result.push(row);
        }
        Ok(result)
    })
    .await
}

/// Dense Jacobian blocks in output-major then selected-input order, detached.
/// Each block has shape output_shape ++ input_shape in logical row-major order;
/// scalars contribute no axes and repeated output positions duplicate blocks.
/// Inputs are unique tracked values not computed from one another. All inputs and outputs must
/// share one exact device owner and F32/F64 or registered decimal dtype, with matching cotangent dtype.
/// Uses N ordinary whole-tuple JVP sweeps for N selected input coordinates,
/// or one numerical-zero sweep when N=0, preserving capability/replay checks.
/// Basis rows are independent constants; numerical zeros are not structural
/// absence. Dense results contain M*N scalars. No full identity is constructed.
pub async fn jacfwd(outputs: &[&Tensor], inputs: &[&Tensor], constants: ConstantOutputs) -> Result<Vec<Vec<Tensor>>> {
    jacobian(outputs, inputs, constants, true, false).await
}
/// jacfwd with recording enabled for both products and assembly, even in no_grad.
/// Results can retain primal, basis and replay-created values across all sweeps;
/// bounded basis construction does not bound total retained graph memory.
/// Constant or empty blocks need not have history. Unsupported JVP rules reject.
pub async fn jacfwd_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    jacobian(outputs, inputs, constants, true, true).await
}
/// Dense detached Jacobian blocks with the same layout and metadata contract as
/// jacfwd. Uses M ordinary whole-tuple VJP sweeps for M output coordinates,
/// or one numerical-zero sweep when M=0. Repeated output positions each get
/// their own rows; seeds within a row retain ordinary joint-VJP semantics.
/// Requires only terminal VJP capability, with no JVP requirement.
pub async fn jacrev(outputs: &[&Tensor], inputs: &[&Tensor], constants: ConstantOutputs) -> Result<Vec<Vec<Tensor>>> {
    jacobian(outputs, inputs, constants, false, false).await
}
/// jacrev retaining primal history through products and assembly, even in no_grad.
/// Requires graph VJP capability, never JVP. Each sweep owns fresh reverse and
/// checkpoint state. Constant-output rows in mixed requests still seed tracked
/// outputs with numerical zeros and can retain syntactic primal history.
pub async fn jacrev_graph(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    jacobian(outputs, inputs, constants, false, true).await
}
