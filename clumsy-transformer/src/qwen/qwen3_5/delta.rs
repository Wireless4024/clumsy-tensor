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
use crate::gated_delta::{
    normalize,
    slots,
    step,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
};
use clumsy_tensor::operation::linalg::solve_lower_unit;
use clumsy_tensor::operation::shape;

const CHUNK_ROWS: usize = 64;

/// All DeltaNet layers on the model's device use the same strict upper triangle
/// and fill value. Initialize on first chunk, not during a load preview or decode.
#[derive(Default)]
pub(super) struct ChunkMask {
    values: std::cell::OnceCell<(Tensor, Tensor)>,
}

impl ChunkMask {
    async fn apply(&self, pairwise: &Tensor, tile: usize) -> Result<Tensor> {
        let (upper, negative) = match self.values.get() {
            Some(values) => values,
            None => {
                let device = pairwise.device().to_owned();
                let upper: Vec<u8> = (0..CHUNK_ROWS)
                    .flat_map(|row| (0..CHUNK_ROWS).map(move |col| u8::from(col > row)))
                    .collect();
                let upper = Tensor::from_slice_on(&upper, &[CHUNK_ROWS, CHUNK_ROWS], &device).await?;
                let negative = Tensor::from_slice_on(&[f32::NEG_INFINITY], &[], &device).await?;
                self.values.get_or_init(|| (upper, negative))
            }
        };
        let upper = if tile == CHUNK_ROWS {
            upper.clone()
        } else {
            upper.narrow(0, 0, tile)?.narrow(1, 0, tile)?
        };
        upper.where_cond(negative, pairwise).await
    }
}

async fn zeros(dims: &[usize], device: &Device) -> Result<Tensor> {
    Ok(TensorMut::full(0f32, dims, device).await?.into_tensor())
}
async fn pad(input: &Tensor, axis: usize, count: usize) -> Result<Tensor> {
    if count == 0 {
        return Ok(input.clone());
    }
    let mut dims: Vec<_> = input.layout().dims().collect();
    dims[axis] = count;
    shape::cat(&[input, &zeros(&dims, &input.device().to_owned()).await?], axis).await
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
    mask: &ChunkMask,
    state: Option<&super::Past>,
    rows: Option<&mut super::Rows>,
) -> Result<(Tensor, Option<Tensor>)> {
    let dtype = query.dtype();
    let n = query.layout().dim(1);
    let h = value.layout().dim(2);
    let k = key.layout().dim(3);
    let v = value.layout().dim(3);
    // Only cached tokens use the recurrence. A speculative block also keeps
    // each intermediate state, so accepting a prefix never replays its rows.
    if let Some(past) = state.filter(|_| n == 1 || rows.is_some()) {
        // A token-major row is already one contiguous single-token input.
        let float = async |input: &Tensor| input.to_dtype(DType::F32).await?.contiguous().await;
        // Rows normalize independently, so the block is `n * h` one-head tokens.
        let normalize_rows = async |input: &Tensor| -> Result<Tensor> {
            normalize(&input.reshape(&[1, n * h, 1, k])?)
                .await?
                .reshape(&[n, h, k, 1])
        };
        // ATen scalar division forms the reciprocal in F64, then multiplies in F32.
        let query = normalize_rows(query)
            .await?
            .mul_scalar((1.0 / (k as f64).sqrt()) as f32)
            .await?;
        let key = normalize_rows(key).await?;
        let value = float(value).await?.reshape(&[n, h, 1, v])?;
        let beta = float(beta).await?.reshape(&[n, h, 1, 1])?;
        let decay = float(g).await?.exp().await?.reshape(&[n, h, 1, 1])?;
        if let (Some(rows), super::Past::Values(past)) = (rows, past) {
            let mut state = past.recurrent.clone();
            let mut outputs = Vec::with_capacity(n);
            rows.recurrent.reserve(n);
            for row in 0..n {
                let (output, next) = step(
                    &state,
                    &key.narrow(0, row, 1)?,
                    &query.narrow(0, row, 1)?,
                    &value.narrow(0, row, 1)?,
                    &decay.narrow(0, row, 1)?,
                    &beta.narrow(0, row, 1)?,
                )
                .await?;
                outputs.push(output.reshape(&[1, 1, h, v])?);
                rows.recurrent.push(next.clone());
                state = next;
            }
            let output = shape::cat(&outputs, 1).await?.to_dtype(dtype).await?;
            return Ok((output, Some(state)));
        }
        let (output, state) = match past {
            super::Past::Slots { index, recurrent, .. } => {
                let output = slots::step(&mut recurrent.clone(), index, &key, &query, &value, &decay, &beta).await?;
                (output, None)
            }
            super::Past::Values(past) => {
                let (output, next) = step(&past.recurrent, &key, &query, &value, &decay, &beta).await?;
                (output, Some(next))
            }
        };
        return Ok((output.reshape(&[1, 1, h, v])?.to_dtype(dtype).await?, state));
    }
    let query = normalize(query).await?;
    let key = normalize(key).await?;
    let value = transpose_float(value).await?;
    let beta = transpose_float(beta).await?;
    let decay = transpose_float(g).await?;
    // Keep prefill's reference geometry. A short cached block has no second
    // chunk and needs no padded rows in its scan or triangular solves.
    let tile = if state.is_some() {
        n.clamp(1, CHUNK_ROWS)
    } else {
        CHUNK_ROWS
    };
    let mut state = match state {
        Some(super::Past::Values(past)) => past.recurrent.clone(),
        Some(super::Past::Slots { .. }) => anyhow::bail!("paired state requires a single token"),
        None => zeros(&[1, h, k, v], &query.device().to_owned()).await?,
    };
    let (output, next) = chunk(
        &query, &key, &value, &decay, &beta, mask, &mut state, tile, h, k, v, dtype,
    )
    .await?;
    Ok((output, Some(next)))
}

async fn chunk(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    mask: &ChunkMask,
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
    let cumulative = decay.cumsum(-1).await?;
    let pairwise = cumulative
        .reshape(&[1, h, chunks, tile, 1])?
        .sub(&cumulative.reshape(&[1, h, chunks, 1, tile])?)
        .await?;
    let pairwise = mask.apply(&pairwise, tile).await?.exp().await?;
    let key_t = key.permute(&[0, 1, 2, 4, 3])?;
    let system = k_beta.matmul(&key_t, None).await?.mul(&pairwise).await?;
    let attention = query.matmul(&key_t, None).await?.mul(&pairwise).await?;
    let cumulative_exp = cumulative.exp().await?.reshape(&[1, h, chunks, tile, 1])?;
    let decayed_k_beta = k_beta.mul(&cumulative_exp).await?;
    let new_values = solve_lower_unit(&system, &v_beta).await?;
    let k_cumdecay = solve_lower_unit(&system, &decayed_k_beta).await?;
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
            .sub(&matrix(&k_cumdecay, k).await?.matmul(state, None).await?)
            .await?;
        let inter = matrix(&query, k).await?.matmul(state, None).await?;
        outputs.push(
            inter
                .add(&matrix(&attention, tile).await?.matmul(&v_new, None).await?)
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
            .add(
                &matrix(&key, k)
                    .await?
                    .permute(&[0, 1, 3, 2])?
                    .matmul(&v_new, None)
                    .await?,
            )
            .await?;
    }
    let output = shape::cat(&outputs, 2).await?.narrow(2, 0, n)?;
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

#[cfg(test)]
#[clumsy_compute_macros::test]
#[ignore = "select CPU or a native device with CLUMSY_DEVICE"]
async fn chunk_mask_keeps_the_diagonal_for_short_cached_blocks() -> Result<()> {
    let device = Device::from_env()?;
    let mask = ChunkMask::default();
    for tile in [CHUNK_ROWS, 3] {
        let values = vec![1f32; tile * tile];
        let pairs = Tensor::from_slice_on(&values, &[1, 1, 1, tile, tile], &device).await?;
        let masked = mask.apply(&pairs, tile).await?.to_device(&Device::Cpu).await?;
        for (i, row) in masked.as_slice::<f32>()?.chunks_exact(tile).enumerate() {
            assert!(row[..=i].iter().all(|&x| x == 1.));
            assert!(row[i + 1..].iter().all(|&x| x == f32::NEG_INFINITY));
        }
    }
    Ok(())
}
