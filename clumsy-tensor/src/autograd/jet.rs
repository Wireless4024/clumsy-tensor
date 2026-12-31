//! Normalized polynomial-path coefficients composed from fresh ordinary JVPs.
use super::{
    ConstantOutputs,
    functional,
    in_mode,
    jvp,
    jvp_graph,
};
use crate::operation::creation;
use crate::{
    DType,
    Result,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};

fn owner(value: &Tensor, first: &Tensor) -> Result<()> {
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
    crate::spec::extent(value.layout(), value.dtype())
}
fn inputs(primals: &[&Tensor], coefficients: &[&[&Tensor]]) -> Result<usize> {
    crate::reject_capture("Taylor coefficient execution inside forward capture")?;
    ensure!(!primals.is_empty(), "jet requires primal inputs");
    ensure!(
        primals.len() == coefficients.len(),
        "jet requires one coefficient list per input"
    );
    let order = coefficients[0].len();
    order.checked_add(1).context("jet order count overflow")?;
    for (i, (&primal, row)) in primals.iter().zip(coefficients).enumerate() {
        ensure!(row.len() == order, "jet input {i} has a different coefficient count");
        owner(primal, primals[0]).with_context(|| format!("jet primal {i}"))?;
        for (k, &coefficient) in row.iter().enumerate() {
            owner(coefficient, primals[0]).with_context(|| format!("jet input {i}, coefficient {}", k + 1))?;
            functional::seed(primal, coefficient).with_context(|| format!("jet input {i}, coefficient {}", k + 1))?;
        }
    }
    Ok(order)
}
async fn normalize(value: &Tensor, order: usize) -> Result<Tensor> {
    if order == 1 {
        return Ok(value.clone());
    }
    match value.dtype() {
        DType::F32 => value.mul_scalar(1f32 / order as f32).await,
        DType::F64 => value.mul_scalar(1f64 / order as f64).await,
        DType::DECIMAL128 => {
            value
                .div_scalar(clumsy_compute::BigDecimal::<3>::from(clumsy_compute::BigInteger::from(
                    order as u128,
                )))
                .await
        }
        DType::DECIMAL512 => {
            value
                .div_scalar(clumsy_compute::BigDecimal::<15>::from(
                    clumsy_compute::BigInteger::from(order as u128),
                ))
                .await
        }
        _ => unreachable!("validated jet dtype"),
    }
}
async fn jet_mode(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    graph: bool,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    let order = inputs(primals, coefficients)?;
    in_mode(true, async {
        let parameter = if order == 0 {
            None
        } else {
            Some(crate::data::scalar_like(primals[0], 0u8).await?.with_grad()?)
        };
        let mut paths = Vec::with_capacity(primals.len());
        for (&primal, row) in primals.iter().zip(coefficients) {
            let Some(t) = &parameter else {
                paths.push(primal.clone());
                continue;
            };
            let t = t.broadcast_as(&primal.layout().dims().collect::<crate::ShapeVec>())?;
            let mut value = (*row[order - 1]).clone();
            for coefficient in row[..order - 1].iter().rev() {
                value = value.mul(&t).await?.add(coefficient).await?;
            }
            paths.push(value.mul(&t).await?.add(primal).await?);
        }
        let mut values = function(&paths).await?;
        ensure!(!values.is_empty(), "jet callback requires outputs");
        for (i, value) in values.iter().enumerate() {
            owner(value, primals[0]).with_context(|| format!("jet output {i}"))?;
            ensure!(
                value.requires_grad() || constants == ConstantOutputs::Allow,
                TensorError::NoGradient
            );
        }
        let rows = order + 1;
        let bytes = rows
            .checked_mul(values.len())
            .and_then(|n| n.checked_mul(core::mem::size_of::<Tensor>()))
            .context("jet result count overflow")?;
        ensure!(
            bytes <= isize::MAX as usize,
            "jet result collection exceeds addressable size"
        );
        let mut result = Vec::new();
        result.try_reserve_exact(rows)?;
        result.push(
            values
                .iter()
                .map(|v| if graph { v.clone() } else { v.detach() })
                .collect(),
        );
        if let Some(t) = parameter {
            let one = creation::ones_like(&t).await?;
            for k in 1..=order {
                // Intermediate coefficient graphs are required even for terminal jets.
                // Only t is selected; caller coefficient histories remain unseeded.
                let recorded = graph || k < order;
                values = in_mode(recorded, async {
                    let refs = values.iter().collect::<Vec<_>>();
                    let derivatives = if recorded {
                        jvp_graph(&refs, &[&t], &[&one], ConstantOutputs::Allow).await?
                    } else {
                        jvp(&refs, &[&t], &[&one], ConstantOutputs::Allow).await?
                    };
                    let mut normalized = Vec::with_capacity(derivatives.len());
                    for value in derivatives {
                        normalized.push(normalize(&value, k).await?);
                    }
                    Ok::<_, crate::Error>(normalized)
                })
                .await
                .with_context(|| format!("jet coefficient {k}"))?;
                result.push(
                    values
                        .iter()
                        .map(|v| if graph { v.clone() } else { v.detach() })
                        .collect(),
                );
            }
        }
        Ok(result)
    })
    .await
}

/// Normalized coefficients of f(x(t)), detached, including the order-zero value.
/// `coefficients[i][k-1]` is a_k for input i: x_i(t)=primal_i+sum(a_k*t^k).
/// Every input list has the same length P; `results[k][o]` is output o's coefficient
/// of t^k, for k=0..=P. No factorial scaling is applied to supplied coefficients.
/// The callback runs once on polynomial-path inputs. Checkpoint replays are separate.
///
/// Inputs may be detached, nonleaf, repeated or aliased. All primals, coefficients
/// and callback outputs share one exact owner and dense F32/F64 or registered decimal dtype, with matching
/// tracked cotangent dtypes. Each coefficient matches its primal's logical shape.
/// Input metadata is checked before path construction or the callback. Empty input
/// or output tuples reject; empty tensors and uniform zero-length lists are valid.
///
/// Reject requires recorded initial output history, including at P=0; Allow accepts
/// constants. Order zero passes unchanged cloned primals to the callback and does
/// not check derivative capabilities. Later constant coefficients produce zeros.
/// Path construction and the callback record even inside no_grad. For P>0, stages
/// before the last require graph JVP support; the last only needs terminal JVP.
/// All reachable tracked histories undergo ordinary JVP preflight, including
/// unseeded primal/coefficient branches. No missing history is reconstructed.
///
/// Uses a private tracked scalar and P fresh ordinary JVP sweeps, with Horner path
/// construction and b_k=(1/k)*D_t(b_{k-1}). This is a reference composition, not
/// specialized jet propagation; graph size can grow rapidly with P. Numerical
/// zeros are not structural absence and can propagate nonfinite arithmetic.
/// An error returns no partial series; callback side effects are not rolled back.
pub async fn jet(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    jet_mode(primals, coefficients, constants, false, function).await
}
/// jet retaining primal and coefficient history for subsequent differentiation.
/// Coefficients are fixed with respect to the private path parameter during
/// extraction, but their later caller-variable derivatives remain in the results.
/// All stages require graph JVP support. Constant coefficients need not be tracked.
/// Returned graphs may retain path and replay-created values; do not mutate their
/// shared inputs. This follows existing AD rules and adds no smoothness guarantee.
pub async fn jet_graph(
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    constants: ConstantOutputs,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    jet_mode(primals, coefficients, constants, true, function).await
}
