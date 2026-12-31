//! Differentiable integration of separable Hamiltonian systems.
use crate::data::scalar_like;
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
use clumsy_compute::BigDecimal;

fn domain(value: &Tensor) -> Result<()> {
    value.storage().require_dense("Hamiltonian dynamics")?;
    ensure!(
        matches!(
            value.dtype(),
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ),
        "Hamiltonian dynamics requires F32/F64 or a registered decimal dtype"
    );
    if let Some(spec) = value.gradient_spec() {
        ensure!(
            spec.dtype() == value.dtype(),
            "Hamiltonian dynamics requires matching primal and cotangent dtypes"
        );
    }
    Ok(())
}
fn owner(value: &Tensor, reference: &Tensor) -> Result<()> {
    domain(value)?;
    ensure!(
        value.dtype() == reference.dtype(),
        TensorError::DType {
            expected: reference.dtype(),
            actual: value.dtype()
        }
    );
    ensure!(
        value.device().same_device(&reference.device()),
        TensorError::BackendMismatch
    );
    Ok(())
}
fn signature(value: &Tensor, reference: &Tensor) -> Result<()> {
    owner(value, reference)?;
    ensure!(
        value.layout().dims().eq(reference.layout().dims()),
        TensorError::ShapeMismatch
    );
    Ok(())
}

/// One kick–drift–kick Störmer–Verlet step for `H(q,p) = T(p) + V(q)`.
///
/// `kinetic_gradient(p)` supplies `dT/dp`; `potential_gradient(q)` supplies
/// `dV/dq`. The callbacks run in potential, kinetic, potential order. They must
/// return the coordinate's exact shape, dtype and execution owner; strides may
/// differ. The state pair has matching shapes, and `h` is a rank-zero Tensor on
/// that same owner and in the same dtype. Signed and zero timesteps are allowed.
///
/// The step uses ordinary Tensor operations in the caller's recording mode.
/// It never mutates or detaches its inputs, including a live timestep. At zero
/// timestep the arithmetic is still evaluated so derivatives with respect to
/// `h` survive. Numerical finiteness and a stable timestep are the caller's
/// responsibility; validation does not copy GPU values to the host.
///
/// Symplecticity requires the callbacks to be gradients of the separate scalar
/// energies, and the timestep to be independent of the evolving state. For
/// sufficiently smooth energies this fixed-step method is second order and
/// reversible; it generally does not exactly conserve the physical energy.
/// A general nonseparable `H(q,p)` needs another splitting or an implicit method.
///
/// Method reference: Hairer, *Geometric Numerical Integration*, Lecture 2,
/// <https://www.unige.ch/~hairer/poly_geoint/week2.pdf>.
pub async fn verlet_step<K, V>(
    q: &Tensor,
    p: &Tensor,
    h: &Tensor,
    mut kinetic_gradient: K,
    mut potential_gradient: V,
) -> Result<(Tensor, Tensor)>
where
    K: AsyncFnMut(&Tensor) -> Result<Tensor>,
    V: AsyncFnMut(&Tensor) -> Result<Tensor>,
{
    domain(q)?;
    signature(p, q)?;
    owner(h, q)?;
    ensure!(h.layout().rank() == 0, "Hamiltonian timestep must be a scalar");
    // The decimal half widens exactly to DECIMAL512. Keep h live even at zero.
    let half_h = {
        let half = match h.dtype() {
            DType::BigDecimal { .. } => scalar_like(h, BigDecimal::<3>::from_parts(5.into(), 1)).await?,
            _ => scalar_like(h, 0.5f32).await?,
        };
        h.mul(&half).await?
    };
    let force = potential_gradient(q).await?;
    signature(&force, q).context("potential gradient at the initial position")?;
    let half_p = p.sub(&half_h.mul(&force).await?).await?;
    let velocity = kinetic_gradient(&half_p).await?;
    signature(&velocity, p).context("kinetic gradient at the half-step momentum")?;
    let next_q = q.add(&h.mul(&velocity).await?).await?;
    let force = potential_gradient(&next_q).await?;
    signature(&force, &next_q).context("potential gradient at the final position")?;
    let next_p = half_p.sub(&half_h.mul(&force).await?).await?;
    Ok((next_q, next_p))
}

/// Differentiate a user-supplied scalar energy and retain its gradient graph.
///
/// Both the energy forward and the VJP record, even inside `no_grad`, like the
/// other `*_graph` transforms. Existing input and captured parameter histories
/// survive. An untracked coordinate becomes a local leaf without copying its
/// values; the returned gradient may depend on that leaf and captured parameters.
///
/// `constants` explicitly selects whether an untracked scalar energy is allowed
/// to produce zero. A tracked energy disconnected from the coordinate also has
/// zero gradient. The energy must be rank zero, with the input dtype and owner.
///
/// Use separate calls for `T(p)` and `V(q)` at each split stage. The surrounding
/// `verlet_step` still respects its caller's recording mode. Analytic gradients
/// avoid building these local energy graphs during long inference rollouts.
pub async fn energy_gradient_graph<F>(
    input: &Tensor,
    constants: crate::autograd::ConstantOutputs,
    energy: F,
) -> Result<Tensor>
where
    F: AsyncFnOnce(&Tensor) -> Result<Tensor>,
{
    domain(input)?;
    let coordinate = input.with_grad()?;
    crate::autograd::with_recording(async {
        let loss = energy(&coordinate).await?;
        owner(&loss, &coordinate)?;
        ensure!(loss.layout().rank() == 0, "Hamiltonian energy must be a scalar");
        let seed = creation::ones_like(&loss).await?;
        Ok(crate::autograd::vjp_graph(&[(&loss, &seed)], &[&coordinate], constants)
            .await?
            .remove(0))
    })
    .await
}
