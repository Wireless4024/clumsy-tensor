//! Derivative graph for one cached gated-delta step.
use crate::{
    Result,
    Tensor,
    autograd::TaylorSeries,
    operation::{
        Contribution,
        GradientSink,
        record::{
            SingleRule,
            record_single,
        },
    },
};

pub(super) fn record(
    output: Tensor,
    next: Tensor,
    [state, key, query, value, decay, beta]: [&Tensor; 6],
    recording: bool,
) -> Result<(Tensor, Tensor)> {
    let next = if recording && [state, key, value, decay, beta].iter().any(|t| t.requires_grad()) {
        // Separate key roles preserve their sequential additions when key, query or a retained store
        // share an identity. The adapter retains original handles, including their derivative history.
        record_single(
            next,
            [
                state.clone(),
                key.clone(),
                value.clone(),
                decay.clone(),
                beta.clone(),
                key.clone(),
            ],
            NextState,
            crate::spec::services::<f32>(),
        )?
    } else {
        next
    };
    let output = if recording && (next.requires_grad() || query.requires_grad()) {
        record_single(
            output,
            [next.clone(), query.clone()],
            Readout,
            crate::spec::services::<f32>(),
        )?
    } else {
        output
    };
    // Readout consumes exactly the state handle returned to callers. It is an ordinary selectable
    // nonleaf edge, and each single-output producer retains the existing Taylor adapter contract.
    Ok((output, next))
}

#[derive(Debug)]
struct NextState;
impl SingleRule<6> for NextState {
    fn key(&self) -> &'static str {
        "clumsy.function.cached_gated_delta_state128"
    }
    fn names(&self) -> &'static [&'static str] {
        &["state", "key_update", "value", "decay", "beta", "key_memory"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    fn supports_taylor(&self, _: bool) -> bool {
        true
    }

    async fn backward(
        &self,
        [state, key_update, value, decay, beta, key_memory]: &[Tensor; 6],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<6>()?;
        let mut contributions: [Option<Tensor>; 6] = core::array::from_fn(|_| None);
        // Recompute with the original handles in the ambient derivative mode, so later derivatives
        // see primal dependencies. State/decay/value-only backwards need none of these forward values.
        let decayed = if needed[1] || needed[4] || needed[5] {
            Some(state.mul(decay).await?)
        } else {
            None
        };
        let error = if needed[1] || needed[4] {
            let memory = decayed
                .as_ref()
                .unwrap()
                .mul(key_memory)
                .await?
                .sum_to_shape(&shape(value))
                .await?;
            Some(value.sub(&memory).await?)
        } else {
            None
        };
        if needed[1] {
            let update = error.as_ref().unwrap().mul(beta).await?;
            contributions[1] = Some(grad.mul(&update).await?.sum_to_shape(&shape(key_update)).await?);
        }
        let update_grad = if needed[0] || needed[2] || needed[3] || needed[4] || needed[5] {
            Some(grad.mul(key_update).await?.sum_to_shape(&shape(value)).await?)
        } else {
            None
        };
        if needed[4] {
            contributions[4] = Some(
                update_grad
                    .as_ref()
                    .unwrap()
                    .mul(error.as_ref().unwrap())
                    .await?
                    .sum_to_shape(&shape(beta))
                    .await?,
            );
        }
        let error_grad = if needed[0] || needed[2] || needed[3] || needed[5] {
            Some(update_grad.as_ref().unwrap().mul(beta).await?)
        } else {
            None
        };
        if needed[2] {
            contributions[2] = error_grad.clone();
        }
        if needed[0] || needed[3] || needed[5] {
            let memory_grad = negate(error_grad.as_ref().unwrap()).await?;
            if needed[5] {
                contributions[5] = Some(
                    memory_grad
                        .mul(decayed.as_ref().unwrap())
                        .await?
                        .sum_to_shape(&shape(key_memory))
                        .await?,
                );
            }
            if needed[0] || needed[3] {
                // Eager first publishes the direct contribution to decayed state, then adds memory's.
                let decayed_grad = grad.add(&memory_grad.mul(key_memory).await?).await?;
                if needed[0] {
                    contributions[0] = Some(decayed_grad.mul(decay).await?);
                }
                if needed[3] {
                    contributions[3] = Some(decayed_grad.mul(state).await?.sum_to_shape(&shape(decay)).await?);
                }
            }
        }
        for i in [1, 4, 2, 5, 0, 3] {
            sink.contribute(
                i,
                contributions[i]
                    .take()
                    .map_or(Contribution::Unrequested, Contribution::Value),
            )
            .await?;
        }
        Ok(())
    }

    async fn tangent(
        &self,
        [state, key_update, value, decay, beta, key_memory]: &[Tensor; 6],
        _: &Tensor,
        [ds, dku, dv, dd, db, dkm]: &[Option<&Tensor>; 6],
    ) -> Result<Option<Tensor>> {
        let decayed = state.mul(decay).await?;
        let d_decayed = product_tangent(state, decay, *ds, *dd).await?;
        let memory = decayed.mul(key_memory).await?.sum_to_shape(&shape(value)).await?;
        let d_product = product_tangent(&decayed, key_memory, d_decayed.as_ref(), *dkm).await?;
        let d_memory = sum_tangent(d_product, &shape(value)).await?;
        let error = value.sub(&memory).await?;
        let d_error = add_tangents(
            dv.cloned(),
            match d_memory {
                Some(t) => Some(negate(&t).await?),
                None => None,
            },
        )
        .await?;
        let update = error.mul(beta).await?;
        let d_update = product_tangent(&error, beta, d_error.as_ref(), *db).await?;
        let d_correction = product_tangent(key_update, &update, *dku, d_update.as_ref()).await?;
        add_tangents(d_decayed, d_correction).await
    }

    async fn taylor(
        &self,
        [state, key_update, value, decay, beta, key_memory]: &[TaylorSeries; 6],
        output: &Tensor,
        order: usize,
    ) -> Result<TaylorSeries> {
        let decayed = product_series(state, decay, order).await?;
        let products = product_series(&decayed, key_memory, order).await?;
        let memory = sum_series(&products, &shape(&value.coefficients()[0])).await?;
        let error = subtract_series(value, &memory, order).await?;
        let update = product_series(&error, beta, order).await?;
        let correction = product_series(key_update, &update, order).await?;
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(
                decayed
                    .coefficient(k)
                    .await?
                    .add(&correction.coefficient(k).await?)
                    .await?,
            )?;
        }
        Ok(result)
    }
}

#[derive(Debug)]
struct Readout;
impl SingleRule<2> for Readout {
    fn key(&self) -> &'static str {
        "clumsy.function.cached_gated_delta_readout128"
    }
    fn names(&self) -> &'static [&'static str] {
        &["next_state", "query"]
    }
    fn graph(&self) -> bool {
        true
    }
    fn supports_jvp(&self, _: bool) -> bool {
        true
    }
    fn supports_taylor(&self, _: bool) -> bool {
        true
    }
    async fn backward(
        &self,
        [next, query]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let [state_needed, query_needed] = sink.needed::<2>()?;
        sink.contribute(
            0,
            if state_needed {
                Contribution::Value(grad.mul(query).await?)
            } else {
                Contribution::Unrequested
            },
        )
        .await?;
        sink.contribute(
            1,
            if query_needed {
                Contribution::Value(grad.mul(next).await?.sum_to_shape(&shape(query)).await?)
            } else {
                Contribution::Unrequested
            },
        )
        .await
    }
    async fn tangent(
        &self,
        [next, query]: &[Tensor; 2],
        output: &Tensor,
        [dn, dq]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        sum_tangent(product_tangent(next, query, *dn, *dq).await?, &shape(output)).await
    }
    async fn taylor(&self, [next, query]: &[TaylorSeries; 2], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(
                next.mul_coefficient(query, k)
                    .await?
                    .sum_to_shape(&shape(output))
                    .await?,
            )?;
        }
        Ok(result)
    }
}

async fn negate(value: &Tensor) -> Result<Tensor> {
    // The owning subtraction rule multiplies by a typed -1, preserving its signed-zero behavior.
    value.mul(&crate::data::scalar_like(value, -1.).await?).await
}
async fn add_tangents(a: Option<Tensor>, b: Option<Tensor>) -> Result<Option<Tensor>> {
    match (a, b) {
        (Some(a), Some(b)) => Ok(Some(a.add(&b).await?)),
        (a, None) => Ok(a),
        (None, b) => Ok(b),
    }
}
async fn product_tangent(a: &Tensor, b: &Tensor, da: Option<&Tensor>, db: Option<&Tensor>) -> Result<Option<Tensor>> {
    let left = match da {
        Some(t) => Some(t.mul(b).await?),
        None => None,
    };
    let right = match db {
        Some(t) => Some(t.mul(a).await?),
        None => None,
    };
    add_tangents(left, right).await
}
async fn sum_tangent(value: Option<Tensor>, shape: &[usize]) -> Result<Option<Tensor>> {
    match value {
        Some(t) => Ok(Some(t.sum_to_shape(shape).await?)),
        None => Ok(None),
    }
}
async fn product_series(a: &TaylorSeries, b: &TaylorSeries, order: usize) -> Result<TaylorSeries> {
    let mut result = TaylorSeries::constant(a.coefficients()[0].mul(&b.coefficients()[0]).await?)?;
    // An inactive eager producer is a constant series. Padding it would turn structural absence into
    // numerical zero and introduce products such as 0*infinity in an otherwise unrelated coefficient.
    if a.order() != 0 || b.order() != 0 {
        for k in 1..=order {
            result.push(a.mul_coefficient(b, k).await?)?;
        }
    }
    Ok(result)
}
async fn sum_series(value: &TaylorSeries, shape: &[usize]) -> Result<TaylorSeries> {
    let mut result = TaylorSeries::constant(value.coefficients()[0].sum_to_shape(shape).await?)?;
    for coefficient in &value.coefficients()[1..] {
        result.push(coefficient.sum_to_shape(shape).await?)?;
    }
    Ok(result)
}
async fn subtract_series(a: &TaylorSeries, b: &TaylorSeries, order: usize) -> Result<TaylorSeries> {
    let mut result = TaylorSeries::constant(a.coefficients()[0].sub(&b.coefficients()[0]).await?)?;
    if a.order() != 0 || b.order() != 0 {
        for k in 1..=order {
            result.push(a.coefficient(k).await?.sub(&b.coefficient(k).await?).await?)?;
        }
    }
    Ok(result)
}

// Admission and the derivative engine preserve rank four for every role and result.
fn shape(value: &Tensor) -> [usize; 4] {
    core::array::from_fn(|i| value.layout().dim(i))
}

#[cfg(test)]
mod tests;
