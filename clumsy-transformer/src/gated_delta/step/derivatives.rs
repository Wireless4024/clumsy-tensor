//! One launch, two logical operations: the readout consumes the returned state.
use clumsy_tensor::{
    GradientSpec,
    Result,
    Tensor,
    autograd::TaylorSeries,
    operation::{
        Contribution,
        DerivativeContext,
        Jvp,
        Operation,
        Saved,
        Taylor,
        Vjp,
        kernel::stage,
    },
};

pub(super) fn record(
    output: Tensor,
    next: Tensor,
    [state, key, query, value, decay, beta]: [&Tensor; 6],
) -> Result<(Tensor, Tensor)> {
    // Publish contributions in eager backward order. The two key roles can
    // share a primal save, but must not be summed before adding to the store.
    let next = stage(
        [key, beta, value, key, state, decay],
        next,
        GradientSpec::dense::<f32>(&shape(state), state.device().to_owned())?,
        |save| {
            Ok(NextState {
                key: save.input(0)?,
                beta: save.input(1)?,
                value: save.input(2)?,
                state: save.input(4)?,
                decay: save.input(5)?,
            })
        },
    )?;
    let output = stage(
        [&next, query],
        output,
        GradientSpec::dense::<f32>(&shape(value), value.device().to_owned())?,
        |save| {
            Ok(Readout {
                next: save.input(0)?,
                query: save.input(1)?,
            })
        },
    )?;
    Ok((output, next))
}

struct NextState {
    key: Saved,
    beta: Saved,
    value: Saved,
    state: Saved,
    decay: Saved,
}
impl Operation for NextState {
    const KEY: &'static str = "clumsy.function.cached_gated_delta_state128";
    const INPUTS: &'static [&'static str] = &["key_update", "beta", "value", "key_memory", "state", "decay"];
}

fn absent(needed: bool) -> Contribution {
    if needed {
        Contribution::Zero
    } else {
        Contribution::Unrequested
    }
}

impl Vjp<6, 1> for NextState {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn gradients(
        &self,
        cx: &DerivativeContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 6],
    ) -> Result<[Contribution; 6]> {
        let Some(grad) = *grad else {
            return Ok(needed.map(absent));
        };
        let [key_update, want_beta, want_value, key_memory, want_state, want_decay] = needed;
        let key = cx.value(&self.key)?;
        let beta = cx.value(&self.beta)?;
        let value = cx.value(&self.value)?;
        let state = cx.value(&self.state)?;
        let decay = cx.value(&self.decay)?;
        let mut result = core::array::from_fn(|_| Contribution::Unrequested);
        // Recompute in the ambient derivative mode to preserve primal and seed histories.
        let decayed = if key_update || want_beta || key_memory {
            Some(state.mul(&decay).await?)
        } else {
            None
        };
        let error = if key_update || want_beta {
            let memory = decayed
                .as_ref()
                .unwrap()
                .mul(&key)
                .await?
                .sum_to_shape(&shape(&value))
                .await?;
            Some(value.sub(&memory).await?)
        } else {
            None
        };
        if key_update {
            let update = error.as_ref().unwrap().mul(&beta).await?;
            result[0] = Contribution::Value(grad.mul(&update).await?.sum_to_shape(&shape(&key)).await?);
        }
        let through_memory = key_memory || want_state || want_decay;
        if !(want_beta || want_value || through_memory) {
            return Ok(result);
        }
        let update_grad = grad.mul(&key).await?.sum_to_shape(&shape(&value)).await?;
        if want_beta {
            result[1] = Contribution::Value(
                update_grad
                    .mul(error.as_ref().unwrap())
                    .await?
                    .sum_to_shape(&shape(&beta))
                    .await?,
            );
        }
        if !(want_value || through_memory) {
            return Ok(result);
        }
        let error_grad = update_grad.mul(&beta).await?;
        if want_value {
            result[2] = Contribution::Value(error_grad.clone());
        }
        if !through_memory {
            return Ok(result);
        }
        let memory_grad = negate(&error_grad).await?;
        if key_memory {
            result[3] = Contribution::Value(
                memory_grad
                    .mul(decayed.as_ref().unwrap())
                    .await?
                    .sum_to_shape(&shape(&key))
                    .await?,
            );
        }
        if want_state || want_decay {
            // Eager adds the memory path to the direct state contribution, in that order.
            let decayed_grad = grad.add(&memory_grad.mul(&key).await?).await?;
            if want_state {
                result[4] = Contribution::Value(decayed_grad.mul(&decay).await?);
            }
            if want_decay {
                result[5] = Contribution::Value(decayed_grad.mul(&state).await?.sum_to_shape(&shape(&decay)).await?);
            }
        }
        Ok(result)
    }
}

impl Jvp<6, 1> for NextState {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn tangents(
        &self,
        cx: &DerivativeContext<'_>,
        [dku, db, dv, dkm, ds, dd]: &[Option<&Tensor>; 6],
    ) -> Result<[Option<Tensor>; 1]> {
        let key = cx.value(&self.key)?;
        let beta = cx.value(&self.beta)?;
        let value = cx.value(&self.value)?;
        let state = cx.value(&self.state)?;
        let decay = cx.value(&self.decay)?;
        let decayed = state.mul(&decay).await?;
        let d_decayed = product_tangent(&state, &decay, *ds, *dd).await?;
        let memory = decayed.mul(&key).await?.sum_to_shape(&shape(&value)).await?;
        let d_product = product_tangent(&decayed, &key, d_decayed.as_ref(), *dkm).await?;
        let d_memory = sum_tangent(d_product, &shape(&value)).await?;
        let error = value.sub(&memory).await?;
        let d_error = add_tangents(
            dv.cloned(),
            match d_memory {
                Some(t) => Some(negate(&t).await?),
                None => None,
            },
        )
        .await?;
        let update = error.mul(&beta).await?;
        let d_update = product_tangent(&error, &beta, d_error.as_ref(), *db).await?;
        let d_correction = product_tangent(&key, &update, *dku, d_update.as_ref()).await?;
        Ok([add_tangents(d_decayed, d_correction).await?])
    }
}

impl Taylor<6, 1> for NextState {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn coefficients(
        &self,
        _: &DerivativeContext<'_>,
        [key_update, beta, value, key_memory, state, decay]: &[TaylorSeries; 6],
        output: &Tensor,
        order: usize,
    ) -> Result<[Option<TaylorSeries>; 1]> {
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
        Ok([Some(result)])
    }
}

struct Readout {
    next: Saved,
    query: Saved,
}
impl Operation for Readout {
    const KEY: &'static str = "clumsy.function.cached_gated_delta_readout128";
    const INPUTS: &'static [&'static str] = &["next_state", "query"];
}
impl Vjp<2, 1> for Readout {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn gradients(
        &self,
        cx: &DerivativeContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 2],
    ) -> Result<[Contribution; 2]> {
        let Some(grad) = *grad else {
            return Ok(needed.map(absent));
        };
        let query = cx.value(&self.query)?;
        Ok([
            if needed[0] {
                Contribution::Value(grad.mul(&query).await?)
            } else {
                Contribution::Unrequested
            },
            if needed[1] {
                Contribution::Value(
                    grad.mul(&cx.value(&self.next)?)
                        .await?
                        .sum_to_shape(&shape(&query))
                        .await?,
                )
            } else {
                Contribution::Unrequested
            },
        ])
    }
}
impl Jvp<2, 1> for Readout {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn tangents(
        &self,
        cx: &DerivativeContext<'_>,
        [dn, dq]: &[Option<&Tensor>; 2],
    ) -> Result<[Option<Tensor>; 1]> {
        let next = cx.value(&self.next)?;
        let query = cx.value(&self.query)?;
        let [batch, heads, _, width] = shape(&next);
        Ok([sum_tangent(
            product_tangent(&next, &query, *dn, *dq).await?,
            &[batch, heads, 1, width],
        )
        .await?])
    }
}
impl Taylor<2, 1> for Readout {
    fn supports_graph(&self) -> bool {
        true
    }

    async fn coefficients(
        &self,
        _: &DerivativeContext<'_>,
        [next, query]: &[TaylorSeries; 2],
        output: &Tensor,
        order: usize,
    ) -> Result<[Option<TaylorSeries>; 1]> {
        let mut result = TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(
                next.mul_coefficient(query, k)
                    .await?
                    .sum_to_shape(&shape(output))
                    .await?,
            )?;
        }
        Ok([Some(result)])
    }
}

async fn negate(value: &Tensor) -> Result<Tensor> {
    // Match subtraction's typed multiply, including signed zero.
    value
        .mul(&Tensor::from_slice_on(&[-1f32], &[], &value.device().to_owned()).await?)
        .await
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
