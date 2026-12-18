//! Matrix derivative composition, owned by the matrix operation rather than traversal.
use crate::operation::{
    Contribution,
    GradientSink,
    record::{
        SingleRule,
        record_single,
    },
};
use crate::{
    DType,
    Result,
    Tensor,
    autograd::TaylorSeries,
    execution::without_cpu_fallback,
};

// Forward admission checks a contiguous cotangent. Actual seeds and directions
// can have different strides. Keep the device's refusal even in first-order
// mode, where the derivative operations themselves aren't recorded.
#[derive(Debug)]
struct Matmul<const GRAPH: bool>;
impl<const GRAPH: bool> SingleRule<2> for Matmul<GRAPH> {
    fn key(&self) -> &'static str {
        "clumsy.nn.matmul"
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs"]
    }
    fn graph(&self) -> bool {
        GRAPH
    }
    fn supports_jvp(&self, _: bool) -> bool {
        GRAPH
    }
    fn supports_taylor(&self, _: bool) -> bool {
        GRAPH
    }
    async fn taylor(&self, [lhs, rhs]: &[TaylorSeries; 2], output: &Tensor, order: usize) -> Result<TaylorSeries> {
        without_cpu_fallback(output, async {
            let mut result = TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                result.push(lhs.matmul_coefficient(rhs, k).await?)?;
            }
            Ok(result)
        })
        .await
    }
    async fn tangent(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        output: &Tensor,
        [left, right]: &[Option<&Tensor>; 2],
    ) -> Result<Option<Tensor>> {
        without_cpu_fallback(output, async {
            let left = match left {
                Some(value) => Some(value.matmul(rhs, None).await?),
                None => None,
            };
            let right = match right {
                Some(value) => Some(lhs.matmul(value, None).await?),
                None => None,
            };
            Ok(match (left, right) {
                (Some(a), Some(b)) => Some(a.add(&b).await?),
                (a, None) => a,
                (None, b) => b,
            })
        })
        .await
    }
    async fn backward(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        without_cpu_fallback(output, async {
            let needed = sink.needed::<2>()?;
            for (i, input) in [lhs, rhs].into_iter().enumerate() {
                let value = if needed[i] {
                    let dims = input.layout().dims().collect::<Vec<_>>();
                    let value = if GRAPH {
                        let value = if i == 0 {
                            activation_gradient(grad, &transpose(rhs)?).await?
                        } else {
                            transpose_for_weight_gradient(lhs, grad)
                                .await?
                                .matmul(grad, None)
                                .await?
                        };
                        crate::reduce::sum_to_shape(&value, &dims).await?
                    } else {
                        // Differentiate the logical product at the actual saved storage
                        // values, not the forward kernel's rounding or accumulator steps.
                        let dtype = input.backprop().expect("requested tracked input").gradient.dtype;
                        let work = if input.dtype() == DType::F64 || dtype == DType::F64 {
                            DType::F64
                        } else {
                            DType::F32
                        };
                        let grad = grad.detach().to_dtype(work).await?;
                        let other = if i == 0 { rhs } else { lhs };
                        let other = transpose_as(other, &grad, i == 1).await?;
                        let value = if i == 0 {
                            activation_gradient(&grad, &other).await?
                        } else {
                            other.matmul(&grad, None).await?
                        };
                        crate::reduce::sum_to_shape(&value, &dims)
                            .await?
                            .to_dtype(dtype)
                            .await?
                    };
                    Contribution::Value(value)
                } else {
                    Contribution::Unrequested
                };
                sink.contribute(i, value).await?;
            }
            Ok(())
        })
        .await
    }
}

/// Fold independent activation-gradient rows while retaining the portable
/// contraction's FMA sequence. Recorded backward keeps its batch axes because
/// flattening them would regroup the next weight derivative's reductions.
pub(super) async fn activation_gradient(grad: &Tensor, weight: &Tensor) -> Result<Tensor> {
    if crate::autograd::recording() {
        return grad.matmul(weight, None).await;
    }
    let compute_units = match grad.device() {
        #[cfg(all(feature = "cuda", not(feature = "cublaslt")))]
        crate::DeviceRef::Cuda(device) => device.gpu().compute_unit_count,
        #[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
        crate::DeviceRef::Hip(device) => device.gpu().compute_unit_count,
        _ => 0u32,
    };
    let seed = grad.layout();
    let saved = weight.layout();
    let m = seed.dim(seed.rank() - 2);
    let k = seed.dim(seed.rank() - 1);
    let n = saved.dim(saved.rank() - 1);
    let rows = grad.numel().checked_div(k).unwrap_or(0);
    let fold = compute_units != 0
        && grad.dtype() == DType::F32
        && weight.dtype() == DType::F32
        && seed.is_contiguous()
        && saved.is_contiguous()
        && seed.dims().take(seed.rank() - 2).any(|dim| dim > 1)
        && saved.dims().take(saved.rank() - 2).all(|dim| dim == 1)
        && saved.dim(saved.rank() - 2) == k
        && m >= 32
        && n >= 32
        && k >= 32
        && (rows as u128) * (n as u128) >= u128::from(compute_units) * 64 * 32
        // Retiling is useful only when it removes padded output tiles.
        && rows.div_ceil(64) < (rows / m) * m.div_ceil(64)
        // Full M64 tiles can expose split-K through the nonbatched tuner.
        && !rows.is_multiple_of(64)
        // Shared64 and scalar fallback must execute the same K steps,
        // including their handling of a final signed zero.
        && k.is_multiple_of(32);
    if !fold {
        return grad.matmul(weight, None).await;
    }
    let mut dims = seed.dims().collect::<Vec<_>>();
    *dims.last_mut().expect("matrix cotangent") = n;
    grad.reshape(&[rows, k])?
        .matmul(&weight.reshape(&[k, n])?, None)
        .await?
        .reshape(&dims)
}

/// Materialize a saved F32 activation's transpose when it opens enough portable
/// Shared64 work to amortize the copy. Batch origins and reductions stay with
/// matmul; the public copy keeps the activation's history in graph backward.
async fn transpose_for_weight_gradient(tensor: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let transposed = transpose(tensor)?;
    let compute_units = match tensor.device() {
        #[cfg(all(feature = "cuda", not(feature = "cublaslt")))]
        crate::DeviceRef::Cuda(device) => device.gpu().compute_unit_count,
        #[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
        crate::DeviceRef::Hip(device) => device.gpu().compute_unit_count,
        _ => 0u32,
    };
    let layout = tensor.layout();
    let seed = grad.layout();
    let m = layout.dim(layout.rank() - 1);
    let n = seed.dim(seed.rank() - 1);
    let k = layout.dim(layout.rank() - 2);
    let pack = compute_units != 0
        && tensor.dtype() == DType::F32
        && grad.dtype() == DType::F32
        && layout.stride(layout.rank() - 1) == 1
        && layout.stride(layout.rank() - 2) == m
        && seed.stride(seed.rank() - 1) == 1
        && seed.stride(seed.rank() - 2) == n
        && m >= 32
        && n >= 32
        && k >= 32
        // Count useful output before broadcast reduction, including batches.
        // Four 64x64 tiles per unit amortize preparation for short reductions.
        && (grad.numel() as u128 / k as u128) * m as u128 >= u128::from(compute_units) * (4 * 64 * 64);
    if pack {
        transposed.contiguous().await
    } else {
        Ok(transposed)
    }
}

/// Pack a transposed saved operand during widening when it opens useful native
/// F32 tiling. `lhs` says whether this operand is on the left of `grad`.
pub(super) async fn transpose_as(tensor: &Tensor, grad: &Tensor, lhs: bool) -> Result<Tensor> {
    let tensor = tensor.detach();
    let (compute_units, portable, dense_rhs_k_min) = match tensor.device() {
        #[cfg(feature = "cuda")]
        crate::DeviceRef::Cuda(device) => (device.gpu().compute_unit_count, !cfg!(feature = "cublaslt"), 32),
        #[cfg(feature = "hip")]
        crate::DeviceRef::Hip(device) => (device.gpu().compute_unit_count, !cfg!(feature = "hipblaslt"), 64),
        _ => (0u32, false, 32),
    };
    let layout = tensor.layout();
    let seed = grad.layout();
    let (m, n, k) = if lhs {
        (
            layout.dim(layout.rank() - 1),
            seed.dim(seed.rank() - 1),
            layout.dim(layout.rank() - 2),
        )
    } else {
        (
            seed.dim(seed.rank() - 2),
            layout.dim(layout.rank() - 2),
            seed.dim(seed.rank() - 1),
        )
    };
    // Shared64 packs 64x64 outputs with K32 panels. A transposed-left product
    // needs four useful output tiles per compute unit to amortize preparation
    // and dispatch over short reductions. Short-row dX requires half a wave;
    // singleton-prefix full-row dX already admits tiled kernels without
    // repacking. Genuine batches need row-major operands at every row count.
    // Keep at least half of either output extent and a complete K panel useful.
    let output_work_per_unit = if lhs { 4 * 64 * 64 } else { 64 * 32 };
    let singleton =
        layout.dims().take(layout.rank() - 2).all(|n| n == 1) && seed.dims().take(seed.rank() - 2).all(|n| n == 1);
    let pack = compute_units != 0
        && grad.dtype() == DType::F32
        && tensor.dtype() != DType::F32
        && seed.is_contiguous()
        && m >= 32
        && n >= 32
        && k >= 32
        && if singleton {
            (lhs || m < 64) && (m as u128) * (n as u128) >= u128::from(compute_units) * output_work_per_unit
        } else {
            portable
                && matches!(tensor.dtype(), DType::BF16 | DType::F16)
                // A dense saved RHS becomes a strided cast. HIP uploads its
                // layout synchronously, so dX needs two useful K32 panels
                // to amortize that preparation.
                && (lhs || !layout.is_contiguous() || k >= dense_rhs_k_min)
                // Count every output batch before reducing broadcast inputs.
                && (grad.numel() as u128 / k as u128) * (if lhs { m } else { n }) as u128
                    >= u128::from(compute_units) * output_work_per_unit
        };
    if pack {
        transpose(&tensor)?.to_dtype(grad.dtype()).await
    } else {
        // This also preserves dynamic providers' contiguous-source casts.
        transpose(&tensor.to_dtype(grad.dtype()).await?)
    }
}

fn transpose_axes(rank: usize) -> Vec<usize> {
    let mut axes: Vec<_> = (0..rank).collect();
    axes.swap(rank - 2, rank - 1);
    axes
}
fn transpose(tensor: &Tensor) -> Result<Tensor> {
    tensor.permute(transpose_axes(tensor.rank()))
}

/// Check the two sides of `Matmul::backward` independently. Folding rows in
/// the forward packet need not be possible after transposition. Use layouts
/// only: a prospective transpose must not become a node in forward capture.
#[cfg(feature = "dynamic")]
pub(crate) fn matmul_gradients_offered(
    device: &crate::DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    output: &crate::DynLayout,
) -> Result<()> {
    use crate::{
        BF16,
        cast::contiguous_cast_offered,
        execution::dynamic,
    };

    if bf16_output_cotangent(lhs, rhs) {
        contiguous_cast_offered::<BF16, f32>(device, 0, output.numel())?;
    }
    let seed = dynamic::output_spec(DType::F32, output);
    for (left, input, other) in [(true, lhs, rhs), (false, rhs, lhs)] {
        let Some(node) = input.backprop() else { continue };
        if !matches!(node.gradient.dtype, DType::F32 | DType::BF16) {
            return Err(dynamic::unsupported(
                device,
                "matrix product with a gradient outside F32 or BF16",
            ));
        }
        // `transpose_as` widens a saved narrow view in logical order first.
        // Its transpose therefore has dense-source strides, not the view's.
        let dense;
        let mut saved = if other.dtype() == DType::F32 {
            dynamic::tensor_spec(other)
        } else {
            let widen = match other.dtype() {
                DType::BF16 => contiguous_cast_offered::<BF16, f32>,
                DType::F16 => contiguous_cast_offered::<crate::F16, f32>,
                DType::F8E4M3FN => contiguous_cast_offered::<crate::F8E4M3FN, f32>,
                DType::F8E5M2 => contiguous_cast_offered::<crate::F8E5M2, f32>,
                _ => return Err(dynamic::unsupported(device, "matmul saved operand cast")),
            };
            let origin = crate::data::packing_offered(device, other)?;
            widen(device, origin, other.numel())?;
            dense = crate::DynLayout::contiguous(other.layout())?;
            dynamic::output_spec(DType::F32, &dense)
        };
        let transposed = saved.layout.permute(&transpose_axes(other.rank()))?;
        saved.layout = &transposed;
        let expanded = if left {
            dynamic::adjoint_product(device, seed, saved)?
        } else {
            dynamic::adjoint_product(device, saved, seed)?
        };
        crate::reduce::sum_to_offered(device, &expanded, input.layout())?;
        if node.gradient.dtype == DType::BF16 {
            contiguous_cast_offered::<f32, BF16>(device, 0, input.numel())?;
        }
    }
    Ok(())
}
pub(super) fn tracked(lhs: &Tensor, rhs: &Tensor) -> Result<bool> {
    let tracked = crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad());
    if tracked {
        for input in [lhs, rhs] {
            input.storage().require_dense("matmul")?;
            if let Some(node) = input.backprop() {
                if matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512) {
                    anyhow::ensure!(
                        node.gradient.dtype == input.dtype(),
                        "decimal GEMM requires same-width gradients"
                    );
                } else {
                    anyhow::ensure!(
                        matches!(node.gradient.dtype, DType::BF16 | DType::F32 | DType::F64),
                        "dense GEMM requires BF16, F32 or F64 gradients"
                    );
                }
            }
        }
    }
    Ok(tracked)
}
pub(super) fn record(output: Tensor, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let gradient = crate::execution::family::float_gradient(output.dtype(), "matmul")?;
    let graph = [lhs, rhs]
        .iter()
        .all(|input| input.backprop().is_none_or(|node| node.gradient.dtype == input.dtype()));
    if graph {
        record_single(output, [lhs.clone(), rhs.clone()], Matmul::<true>, gradient)
    } else {
        record_single(output, [lhs.clone(), rhs.clone()], Matmul::<false>, gradient)
    }
}
/// Only a BF16 product whose tracked inputs all request BF16 keeps a
/// BF16 output cotangent. The contractions still accumulate in F32 or F64.
fn bf16_output_cotangent(lhs: &Tensor, rhs: &Tensor) -> bool {
    lhs.dtype() == DType::BF16
        && [lhs, rhs]
            .iter()
            .all(|value| value.backprop().is_none_or(|node| node.gradient.dtype == DType::BF16))
}
pub(super) fn configured(output: Tensor, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let gradient = if bf16_output_cotangent(lhs, rhs) {
        crate::spec::services::<crate::BF16>()
    } else {
        crate::spec::services::<f32>()
    };
    record_single(output, [lhs.clone(), rhs.clone()], Matmul::<false>, gradient)
}

/// Straight-through first-order adjoint of the logical product. Packing is a
/// forward-only approximation: dX uses the unquantized cotangent and decoded
/// weights; dW uses the original activation. Neither differentiates storage codes,
/// scales or lookup tables. Broadcast axes are reduced for each requested input.
#[derive(Debug)]
struct Quantized;
impl SingleRule<2> for Quantized {
    fn key(&self) -> &'static str {
        "clumsy.nn.quantized_matmul"
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs"]
    }
    fn graph(&self) -> bool {
        false
    }
    async fn backward(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<2>()?;
        for (i, input) in [lhs, rhs].into_iter().enumerate() {
            let value = if needed[i] {
                let value = if i == 0 {
                    super::quantized::activation_adjoint(grad, &transpose(rhs)?).await?
                } else {
                    transpose(&lhs.detach().to_dtype(crate::DType::F32).await?)?
                        .matmul(grad, None)
                        .await?
                };
                let value = crate::reduce::sum_to_shape(&value, &input.layout().dims().collect::<Vec<_>>()).await?;
                let dtype = input.backprop().expect("requested tracked input").gradient.dtype;
                Contribution::Value(value.to_dtype(dtype).await?)
            } else {
                Contribution::Unrequested
            };
            sink.contribute(i, value).await?;
        }
        Ok(())
    }
}
pub(super) fn quantized(output: Tensor, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    record_single(
        output,
        [lhs.clone(), rhs.clone()],
        Quantized,
        crate::spec::services::<f32>(),
    )
}

/// Logical-value adjoint at the actual FP8 operands. The original dense LHS
/// remains the graph parent; its rounded copy is saved only as a primal value.
#[derive(Debug)]
struct Fp8 {
    activation: Option<Tensor>,
}
impl SingleRule<2> for Fp8 {
    fn key(&self) -> &'static str {
        "clumsy.nn.fp8_matmul"
    }
    fn names(&self) -> &'static [&'static str] {
        &["lhs", "rhs"]
    }
    fn saved_values<'a>(&'a self, visit: &mut dyn FnMut(&'a Tensor)) {
        if let Some(activation) = &self.activation {
            visit(activation);
        }
    }
    async fn backward(
        &self,
        [lhs, rhs]: &[Tensor; 2],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        let needed = sink.needed::<2>()?;
        let Some(activation) = &self.activation else {
            // Empty output or contraction did not inspect either operand. Its
            // adjoint is structurally zero, even if unused values are nonfinite.
            for (i, needed) in needed.into_iter().enumerate() {
                sink.contribute(
                    i,
                    if needed {
                        Contribution::Zero
                    } else {
                        Contribution::Unrequested
                    },
                )
                .await?;
            }
            return Ok(());
        };
        let grad = grad.detach().to_dtype(DType::F32).await?;
        for (i, input) in [lhs, rhs].into_iter().enumerate() {
            let value = if needed[i] {
                let value = if i == 0 {
                    let weight = rhs.detach().with_dequant_dtype(DType::F32)?;
                    grad.matmul(&transpose(&weight)?, None).await?
                } else {
                    let activation = activation.with_dequant_dtype(DType::F32)?;
                    fp8_weight_gradient(&activation, &grad, rhs).await?
                };
                let dtype = input.backprop().expect("requested tracked FP8 input").gradient.dtype;
                Contribution::Value(
                    crate::reduce::sum_to_shape(&value, &input.layout().dims().collect::<Vec<_>>())
                        .await?
                        .to_dtype(dtype)
                        .await?,
                )
            } else {
                Contribution::Unrequested
            };
            sink.contribute(i, value).await?;
        }
        Ok(())
    }
}

/// Decode the saved rounded activation in its consumption order when a native
/// unsplit F32 product can amortize preparation and contiguous publication.
async fn fp8_weight_gradient(activation: &Tensor, grad: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let compute_units = match grad.device() {
        #[cfg(all(feature = "cuda", not(feature = "cublaslt")))]
        crate::DeviceRef::Cuda(device) => device.gpu().compute_unit_count,
        #[cfg(all(feature = "hip", not(feature = "hipblaslt")))]
        crate::DeviceRef::Hip(device) => device.gpu().compute_unit_count,
        _ => 0u32,
    };
    let saved = activation.layout();
    let seed = grad.layout();
    if compute_units != 0 && saved.rank() == 2 && seed.rank() == 2 && weight.layout().rank() == 2 {
        let m = saved.dim(0);
        let k = saved.dim(1);
        let n = seed.dim(1);
        if seed.is_contiguous()
            && m >= 32
            && m.is_multiple_of(32)
            && k >= 32
            && n >= 32
            && (k as u128) * (n as u128) >= u128::from(compute_units) * (4 * 64 * 64)
        {
            let decoded = crate::quantized::dequantize::<f32>(&transpose(activation)?).await?;
            // Complete K32 panels and the uncached unsplit heuristic preserve
            // the old scalar FMA sequence. The internal entry also keeps the
            // full F32 cotangent outside ordinary dense projection autocast.
            return crate::tuning::without_tuning(|| super::matmul(&decoded, grad, Default::default())).await;
        }
    }
    // The encoded entry may accept a degenerate layout; other layouts decode
    // through its established fallback and retain their batch reduction tree.
    transpose(&transpose(grad)?.matmul(activation, None).await?)
}

pub(super) fn fp8_tracked(lhs: &Tensor, rhs: &Tensor) -> Result<bool> {
    let tracked = crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad());
    if tracked {
        for input in [lhs, rhs] {
            if let Some(node) = input.backprop()
                && !matches!(node.gradient.dtype, DType::BF16 | DType::F32)
            {
                return Err(crate::TensorError::UnsupportedGradient {
                    operation: "FP8 matmul",
                    expected: DType::F32,
                    actual: node.gradient.dtype,
                }
                .into());
            }
        }
    }
    Ok(tracked)
}
pub(super) fn fp8(output: Tensor, lhs: &Tensor, rhs: &Tensor, activation: Option<Tensor>) -> Result<Tensor> {
    record_single(
        output,
        [lhs.clone(), rhs.clone()],
        Fp8 { activation },
        crate::spec::services::<f32>(),
    )
}
