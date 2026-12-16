//! F32 gated delta rule: chunked prefill/cached chunks, recurrent single-token decode
//! and the same recurrence row by row for a speculative block.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md
// at the package root. Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
// All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust tensor composition; native shared scan/triangular-solve owners;
// out-of-place state publication rather than mutable HF cache storage.
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
};

async fn zeros(dims: &[usize], device: &Device) -> Result<Tensor> {
    Ok(TensorMut::full(0f32, dims, device).await?.into_tensor())
}
async fn pad(input: &Tensor, axis: usize, count: usize) -> Result<Tensor> {
    if count == 0 {
        return Ok(input.clone());
    }
    let mut dims: Vec<_> = input.layout().dims().collect();
    dims[axis] = count;
    Tensor::cat(&[input, &zeros(&dims, &input.device().to_owned()).await?], axis).await
}
async fn l2norm(input: &Tensor) -> Result<Tensor> {
    let dims: Vec<_> = input.layout().dims().collect();
    let width = *dims.last().unwrap();
    let rows = input.numel() / width;
    // HF's TensorIterator coalesces the retained axes before its row reduction.
    let input = input.reshape(&[rows, width])?;
    let inverse = input
        .sqr()
        .await?
        .sum_to_shape(&[rows, 1])
        .await?
        .add_scalar(1e-6f32)
        .await?
        .rsqrt()
        .await?;
    input.mul(&inverse).await?.reshape(&dims)
}
async fn transpose_float(input: &Tensor) -> Result<Tensor> {
    let axes: &[usize] = if input.layout().rank() == 4 {
        &[0, 2, 1, 3]
    } else {
        &[0, 2, 1]
    };
    input.permute(axes)?.to_dtype(DType::F32).await?.contiguous().await
}

pub(super) async fn forward(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: Option<&super::Past>,
) -> Result<(Tensor, Option<Tensor>)> {
    let dtype = query.dtype();
    let n = query.layout().dim(1);
    let h = value.layout().dim(2);
    let k = key.layout().dim(3);
    let v = value.layout().dim(3);
    let normalize = async |input: &Tensor| -> Result<Tensor> {
        if let Some(output) = input.try_delta_norm128().await? {
            return Ok(output);
        }
        l2norm(&transpose_float(input).await?).await
    };
    let query = normalize(query).await?;
    let key = normalize(key).await?;
    let value = transpose_float(value).await?;
    let beta = transpose_float(beta).await?;
    let decay = transpose_float(g).await?;
    // Selection uses the presence of the caller's state, not the padded length.
    let recurrent = n == 1 && state.is_some();
    const CHUNK_ROWS: usize = 64;
    // Keep prefill's reference geometry. A short cached block has no second
    // chunk and needs no padded rows in its scan or triangular solves.
    let tile = if state.is_some() {
        n.clamp(1, CHUNK_ROWS)
    } else {
        CHUNK_ROWS
    };
    if let Some(past) = state.filter(|_| recurrent) {
        // ATen scalar division forms the reciprocal in F64, then multiplies in F32.
        let query = query
            .mul_scalar((1.0 / (k as f64).sqrt()) as f32)
            .await?
            .reshape(&[1, h, k, 1])?;
        let key = key.reshape(&[1, h, k, 1])?;
        let decay = decay.exp().await?.reshape(&[1, h, 1, 1])?;
        let beta = beta.reshape(&[1, h, 1, 1])?;
        let (output, state) = match past {
            super::Past::Slots { index, recurrent, .. } => {
                let output = recurrent
                    .clone()
                    .gated_delta_slots128(index, &key, &query, &value, &decay, &beta)
                    .await?;
                (output, None)
            }
            super::Past::Values(past) => {
                let (output, next) = step(&past.recurrent, &key, &query, &value, &decay, &beta).await?;
                (output, Some(next))
            }
        };
        return Ok((
            output
                .permute(&[0, 2, 1, 3])?
                .contiguous()
                .await?
                .to_dtype(dtype)
                .await?,
            state,
        ));
    }
    let mut state = match state {
        Some(super::Past::Values(past)) => past.recurrent.clone(),
        Some(super::Past::Slots { .. }) => anyhow::bail!("paired state requires a single token"),
        None => zeros(&[1, h, k, v], &query.device().to_owned()).await?,
    };
    let (output, next) = chunk(&query, &key, &value, &decay, &beta, &mut state, tile, h, k, v, dtype).await?;
    Ok((output, Some(next)))
}

/// One decode step on a `[1,h,k,v]` state. Key and scaled query are `[1,h,k,1]`,
/// value is `[1,h,1,v]`, exponentiated decay and beta are `[1,h,1,1]`. Returns
/// the `[1,h,1,v]` readout and the next state.
async fn step(
    state: &Tensor,
    key: &Tensor,
    query: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<(Tensor, Tensor)> {
    if let Some(stepped) = state
        .try_cached_gated_delta_step(key, query, value, decay, beta)
        .await?
    {
        return Ok(stepped);
    }
    let h = state.layout().dim(1);
    let v = state.layout().dim(3);
    let state = state.mul(decay).await?;
    let memory = state.mul(key).await?.sum_to_shape(&[1, h, 1, v]).await?;
    let delta = value.sub(&memory).await?.mul(beta).await?;
    let state = state.add(&key.mul(&delta).await?).await?;
    let output = state.mul(query).await?.sum_to_shape(&[1, h, 1, v]).await?;
    Ok((output, state))
}

/// Evaluate a cached block as consecutive decode steps, returning the
/// `[1,n,h,v]` readout and the state after every row. Each row applies the
/// single-token recurrence to the state its predecessors left, so a kept prefix
/// owns exactly the state its own rows produced, whatever followed it.
pub(super) async fn steps(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Vec<Tensor>)> {
    let dtype = query.dtype();
    let n = query.layout().dim(1);
    let h = value.layout().dim(2);
    let k = key.layout().dim(3);
    let v = value.layout().dim(3);
    // A token-major row is already one contiguous single-token input.
    let float = async |input: &Tensor| input.to_dtype(DType::F32).await?.contiguous().await;
    // Rows normalize independently, so the block is `n * h` one-head tokens.
    let normalize = async |input: &Tensor| -> Result<Tensor> {
        if let Some(output) = input.reshape(&[1, n * h, 1, k])?.try_delta_norm128().await? {
            return output.reshape(&[1, n, h, k]);
        }
        l2norm(&float(input).await?).await
    };
    let query = normalize(query)
        .await?
        .mul_scalar((1.0 / (k as f64).sqrt()) as f32)
        .await?;
    let key = normalize(key).await?;
    let value = float(value).await?;
    let beta = float(beta).await?;
    let decay = float(g).await?.exp().await?;
    let mut state = state.clone();
    let mut outputs = Vec::with_capacity(n);
    let mut states = Vec::with_capacity(n);
    for row in 0..n {
        let at = |input: &Tensor, dims: [usize; 4]| input.narrow(1, row, 1)?.reshape(&dims);
        let (output, next) = step(
            &state,
            &at(&key, [1, h, k, 1])?,
            &at(&query, [1, h, k, 1])?,
            &at(&value, [1, h, 1, v])?,
            &at(&decay, [1, h, 1, 1])?,
            &at(&beta, [1, h, 1, 1])?,
        )
        .await?;
        outputs.push(output.reshape(&[1, 1, h, v])?);
        states.push(next.clone());
        state = next;
    }
    let output = Tensor::cat(&outputs.iter().collect::<Vec<_>>(), 1)
        .await?
        .to_dtype(dtype)
        .await?;
    Ok((output, states))
}

async fn chunk(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    tile: usize,
    h: usize,
    k: usize,
    v: usize,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let n = query.layout().dim(2);
    let padded = n.next_multiple_of(tile);
    let chunks = padded / tile;
    let query = pad(&query.mul_scalar((k as f64).powf(-0.5) as f32).await?, 2, padded - n).await?;
    let key = pad(key, 2, padded - n).await?;
    let value = pad(value, 2, padded - n).await?;
    let beta = pad(beta, 2, padded - n).await?.reshape(&[1, h, padded, 1])?;
    let decay = pad(decay, 2, padded - n).await?.reshape(&[1, h, chunks, tile])?;
    let v_beta = value.mul(&beta).await?.reshape(&[1, h, chunks, tile, v])?;
    let k_beta = key.mul(&beta).await?.reshape(&[1, h, chunks, tile, k])?;
    let query = query.reshape(&[1, h, chunks, tile, k])?;
    let key = key.reshape(&[1, h, chunks, tile, k])?;
    let cumulative = decay.cumsum_last_dim().await?;
    let pairwise = cumulative
        .reshape(&[1, h, chunks, tile, 1])?
        .sub(&cumulative.reshape(&[1, h, chunks, 1, tile])?)
        .await?;
    let device = query.device().to_owned();
    let upper: Vec<u8> = (0..tile)
        .flat_map(|row| (0..tile).map(move |col| u8::from(col > row)))
        .collect();
    let upper = Tensor::from_slice_on(&upper, &[tile, tile], &device).await?;
    let negative = Tensor::from_slice_on(&[f32::NEG_INFINITY], &[], &device).await?;
    let pairwise = upper.where_cond(&negative, &pairwise).await?.exp().await?;
    let key_t = key.permute(&[0, 1, 2, 4, 3])?;
    let system = k_beta.matmul(&key_t).await?.mul(&pairwise).await?;
    let attention = query.matmul(&key_t).await?.mul(&pairwise).await?;
    let cumulative_exp = cumulative.exp().await?.reshape(&[1, h, chunks, tile, 1])?;
    let decayed_k_beta = k_beta.mul(&cumulative_exp).await?;
    let new_values = system.solve_lower_unit(&v_beta).await?;
    let k_cumdecay = system.solve_lower_unit(&decayed_k_beta).await?;
    let query = query.mul(&cumulative_exp).await?;
    let last = cumulative.narrow(3, tile - 1, 1)?;
    let key = key
        .mul(
            &last
                .sub(&cumulative)
                .await?
                .exp()
                .await?
                .reshape(&[1, h, chunks, tile, 1])?,
        )
        .await?;
    let chunk_decay = last.exp().await?;
    let mut outputs = Vec::with_capacity(chunks);
    for i in 0..chunks {
        let matrix = async |x: &Tensor, width| x.narrow(2, i, 1)?.contiguous().await?.reshape(&[1, h, tile, width]);
        let v_new = matrix(&new_values, v)
            .await?
            .sub(&matrix(&k_cumdecay, k).await?.matmul(state).await?)
            .await?;
        let inter = matrix(&query, k).await?.matmul(state).await?;
        outputs.push(
            inter
                .add(&matrix(&attention, tile).await?.matmul(&v_new).await?)
                .await?,
        );
        let decay = chunk_decay
            .narrow(2, i, 1)?
            .contiguous()
            .await?
            .reshape(&[1, h, 1, 1])?;
        *state = state
            .mul(&decay)
            .await?
            .add(&matrix(&key, k).await?.permute(&[0, 1, 3, 2])?.matmul(&v_new).await?)
            .await?;
    }
    let output = Tensor::cat(&outputs.iter().collect::<Vec<_>>(), 2)
        .await?
        .narrow(2, 0, n)?;
    Ok((
        output
            .permute(&[0, 2, 1, 3])?
            .contiguous()
            .await?
            .to_dtype(dtype)
            .await?,
        state.clone(),
    ))
}
