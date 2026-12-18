//! Stable, unweighted class-index cross-entropy; explicit axis and label bounds errors.
use crate::execution::family;
use crate::operation::creation;
use crate::{
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_kernels::reduce::cross_entropy::{
    ClassArgs,
    ClassKernel,
    CrossEntropyArgs,
    CrossEntropyKernel,
};

/// How to combine individual losses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Return one loss per target.
    None,
    /// Return the scalar mean over supervised targets.
    Mean,
    /// Return the scalar sum.
    Sum,
}

/// Unweighted cross-entropy from raw F32/F64 logits along the class axis `dim`.
///
/// Targets are U8/U16/U24/U32/I64 with the logits' shape minus that axis.
/// The target dtype's maximum is ignored (zero loss and gradient); every
/// other label must be in `[0, classes)`. With no supervised targets, the
/// sum is zero and the mean is NaN, both with zero logits gradients.
/// Matching F32/F64 logits gradients can retain a graph for repeated
/// differentiation on CPU, CUDA and HIP.
pub async fn cross_entropy(
    logits: &Tensor,
    targets: &Tensor,
    dim: impl crate::Dim,
    reduction: Reduction,
) -> Result<Tensor> {
    let dim = dim.to_index(logits.layout(), "cross entropy")?;
    let source = logits.movedim(dim, crate::D::Minus1)?;
    let losses = rows(&source, targets).await?;
    match reduction {
        Reduction::None => Ok(losses),
        Reduction::Sum => losses.sum(.., false).await,
        Reduction::Mean => {
            let count = supervised_rows(&source, targets).await?.sum(.., false).await?;
            losses.sum(.., false).await?.div(&count).await
        }
    }
}

async fn rows(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let attempt = rows_on_owner(logits, targets).await;
    crate::execution::or_last_resort(logits, attempt, [logits, targets], async |[logits, targets]| {
        Box::pin(rows(&logits, &targets)).await
    })
    .await
}

async fn rows_on_owner(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    logits.storage().require_dense("cross entropy")?;
    targets.storage().require_dense("cross entropy labels")?;
    ensure!(logits.layout().rank() != 0, "cross entropy requires a class axis");
    ensure!(
        matches!(logits.dtype(), DType::F32 | DType::F64),
        "cross entropy requires F32 or F64 logits"
    );
    ensure!(
        matches!(
            targets.dtype(),
            DType::U8 | DType::U16 | DType::U24 | DType::U32 | DType::I64
        ),
        "unsupported cross entropy label dtype"
    );
    let shape = logits
        .layout()
        .dims()
        .take(logits.layout().rank() - 1)
        .collect::<Box<[_]>>();
    ensure!(
        targets.layout().dims().eq(shape.iter().copied()),
        "cross entropy target shape must omit the class axis"
    );
    let cols = logits.layout().dim(logits.layout().rank() - 1);
    let rows = targets.numel();
    ensure!(
        rows == 0 || cols != 0,
        "nonempty cross entropy requires at least one class"
    );
    crate::capture::reject("cross entropy capture")?;
    let tracked = family::track_values(&[logits], "cross entropy")?;
    macro_rules! run {
        ($T:ty,$I:ty) => {{
            let moved = family::prepare(
                family::Family::Reduce,
                logits,
                &[logits, targets],
                family::output_bytes(rows, size_of::<$T>())?,
                <$T as CrossEntropyKernel<$I>>::FORWARD,
                "cross entropy",
            )
            .await?;
            let (source, targets) = moved
                .as_ref()
                .map_or((logits, targets), |values| (&values[0], &values[1]));
            let source = source.contiguous().await?;
            let targets = targets.contiguous().await?;
            let result = forward::<$T, $I>(&source, &targets, &shape, rows, cols).await?;
            let result = if tracked {
                vjp::record(result, source, targets)?
            } else {
                result
            };
            Ok(result)
        }};
    }
    macro_rules! values {
        ($I:ty) => {
            match logits.dtype() {
                DType::F32 => run!(f32, $I),
                DType::F64 => run!(f64, $I),
                _ => unreachable!(),
            }
        };
    }
    match targets.dtype() {
        DType::U8 => values!(u8),
        DType::U16 => values!(u16),
        DType::U24 => values!(crate::U24),
        DType::U32 => values!(u32),
        DType::I64 => values!(i64),
        _ => unreachable!(),
    }
}
// Index-select already owns the maximum-index mask convention. A broadcast scalar
// avoids allocating a vocabulary-sized mask. The checked selection revalidates the
// labels: the second-order backward reuses labels saved at record time, which a
// writable alias can change after the forward pass validated them.
async fn supervised_rows(x: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let cols = x.layout().dim(x.layout().rank() - 1);
    let ones = crate::data::scalar_like(x, 1.).await?.broadcast_as(&[cols])?;
    let indices = labels.contiguous().await?.reshape(&[labels.numel()])?;
    ones.index_select(&indices, 0)
        .await?
        .reshape(&labels.layout().dims().collect::<Vec<_>>())
}
async fn forward<T: TensorElement + CrossEntropyKernel<I>, I: TensorElement + ClassKernel>(
    x: &Tensor,
    labels: &Tensor,
    shape: &[usize],
    rows: usize,
    cols: usize,
) -> Result<Tensor> {
    if rows != 0 {
        let status = family::launch(
            family::Family::Reduce,
            &[labels],
            8,
            &[],
            I::VALIDATE,
            "cross entropy labels",
            |p, out, _| ClassArgs {
                labels: Global::new(p[0] as *const I),
                output: Global::new_mut(out as *mut u64),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
        let status = Tensor::from_storage(
            // SAFETY: the single-thread label validator stores the one u64 status this 8-byte allocation holds,
            // ordered on the labels' owner stream before the CPU readback below.
            unsafe { Storage::initialized(DType::U64, status) },
            DynLayout::contiguous(&[1])?,
            0,
        )?
        .to_device(&Device::Cpu)
        .await?;
        if let Some(position) = clumsy_compute::KernelStatus::from_raw(status.as_slice::<u64>()?[0]).position() {
            anyhow::bail!("cross entropy label at row {position} is outside [0, {cols})");
        }
    }
    let allocation = family::launch(
        family::Family::Reduce,
        &[x, labels],
        family::output_bytes(rows, size_of::<T>())?,
        &[],
        T::FORWARD,
        "cross entropy",
        |p, out, _| CrossEntropyArgs {
            logits: Global::new(p[0] as *const T),
            labels: Global::new(p[1] as *const I),
            grad: Global::new(core::ptr::null()),
            output: Global::new_mut(out as *mut T),
            rows: rows as u64,
            cols: cols as u64,
        },
    )?;
    Tensor::from_storage(
        // SAFETY: the allocation holds rows T values and the forward entry writes one loss per row (zero for
        // masked labels, NaN for raw invalid ones), inline on CPU or enqueued on the logits owner's stream;
        unsafe { Storage::initialized(T::DTYPE, allocation) },
        DynLayout::contiguous(shape)?,
        0,
    )
}
async fn backward(x: &Tensor, labels: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let tracked = family::track_values(&[x, grad], "cross entropy backward")?;
    let grad = grad.contiguous().await?;
    let rows = labels.numel();
    let cols = x.layout().dim(x.layout().rank() - 1);
    fn run<T: TensorElement + CrossEntropyKernel<I>, I: TensorElement + ClassKernel>(
        x: &Tensor,
        labels: &Tensor,
        grad: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor> {
        let a = family::launch(
            family::Family::Reduce,
            &[x, labels, grad],
            family::output_bytes(x.numel(), size_of::<T>())?,
            &[],
            T::BACKWARD,
            "cross entropy backward",
            |p, out, _| CrossEntropyArgs {
                logits: Global::new(p[0] as *const T),
                labels: Global::new(p[1] as *const I),
                grad: Global::new(p[2] as *const T),
                output: Global::new_mut(out as *mut T),
                rows: rows as u64,
                cols: cols as u64,
            },
        )?;
        // SAFETY: the allocation holds x.numel() = rows*cols T values and the backward entry writes every
        // column of every row (zero or NaN for unsupervised rows), inline on CPU or enqueued on the logits
        // owner's stream.
        Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, a) }, x.layout().clone(), 0)
    }
    macro_rules! values {
        ($I:ty) => {
            match x.dtype() {
                DType::F32 => run::<f32, $I>(x, labels, &grad, rows, cols),
                DType::F64 => run::<f64, $I>(x, labels, &grad, rows, cols),
                _ => unreachable!(),
            }
        };
    }
    let output = match labels.dtype() {
        DType::U8 => values!(u8),
        DType::U16 => values!(u16),
        DType::U24 => values!(crate::U24),
        DType::U32 => values!(u32),
        DType::I64 => values!(i64),
        _ => unreachable!(),
    }?;
    if tracked {
        vjp::record_backward(output, x.clone(), labels.clone(), grad)
    } else {
        Ok(output)
    }
}

mod vjp {
    use super::*;
    use crate::operation::{
        Contribution,
        GradientSink,
        record::{
            SingleRule,
            record_single,
        },
    };
    async fn sum_classes(product: &Tensor, dims: &[usize]) -> Result<Tensor> {
        let mut rows = dims.to_vec();
        rows.push(1);
        // Match the scalar class reduction's initial +0 for singleton classes.
        let sum = if product.layout().dims().eq(rows.iter().copied()) {
            crate::data::scalar_like(product, 0.).await?.add(product).await?
        } else {
            crate::reduce::sum_to_shape(product, &rows).await?
        };
        sum.reshape(dims)
    }
    async fn mask_rows(value: &Tensor, input: &Tensor, labels: &Tensor) -> Result<Tensor> {
        let mut shape = labels.layout().dims().collect::<Vec<_>>();
        shape.push(1);
        let zero = crate::data::scalar_like(value, 0.).await?;
        let mask = supervised_rows(input, labels).await?.reshape(&shape)?.ne(&zero).await?;
        mask.where_cond(value, &zero).await
    }
    #[derive(Debug)]
    struct CrossEntropy;
    impl SingleRule<2> for CrossEntropy {
        fn key(&self) -> &'static str {
            "cross entropy"
        }
        fn names(&self) -> &'static [&'static str] {
            &["logits", "labels"]
        }
        fn graph(&self) -> bool {
            true
        }
        fn supports_jvp(&self, _: bool) -> bool {
            true
        }
        async fn tangent(
            &self,
            [input, labels]: &[Tensor; 2],
            output: &Tensor,
            tangents: &[Option<&Tensor>; 2],
        ) -> Result<Option<Tensor>> {
            let Some(direction) = tangents[0] else {
                return Ok(None);
            };
            let unit = super::backward(input, labels, &creation::ones_like(output).await?).await?;
            Ok(Some(
                sum_classes(&unit.mul(direction).await?, &output.layout().dims().collect::<Vec<_>>()).await?,
            ))
        }
        async fn backward(
            &self,
            [input, labels]: &[Tensor; 2],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            sink.contribute(0, Contribution::Value(super::backward(input, labels, grad).await?))
                .await?;
            sink.contribute(1, Contribution::Unrequested).await
        }
    }
    pub(super) fn record(output: Tensor, input: Tensor, labels: Tensor) -> Result<Tensor> {
        let gradient = family::float_gradient(output.dtype(), "cross entropy")?;
        record_single(output, [input, labels], CrossEntropy, gradient)
    }
    // K(x, labels, g) is the existing fused (softmax(x)-indicator)*g.
    // Its first value and all later unit-seed values use the same native kernel.
    #[derive(Debug)]
    struct CrossEntropyBackward;
    impl SingleRule<3> for CrossEntropyBackward {
        fn key(&self) -> &'static str {
            "cross entropy backward"
        }
        fn names(&self) -> &'static [&'static str] {
            &["logits", "labels", "seed"]
        }
        fn graph(&self) -> bool {
            true
        }
        fn supports_jvp(&self, _: bool) -> bool {
            true
        }
        async fn tangent(
            &self,
            [input, labels, seed]: &[Tensor; 3],
            _: &Tensor,
            tangents: &[Option<&Tensor>; 3],
        ) -> Result<Option<Tensor>> {
            let mut value = if let Some(direction) = tangents[0] {
                let mut rows = seed.layout().dims().collect::<Vec<_>>();
                rows.push(1);
                let probability = crate::reduce::softmax_vjp(&input.softmax(-1).await?, direction).await?;
                Some(mask_rows(&probability.mul(&seed.reshape(&rows)?).await?, input, labels).await?)
            } else {
                None
            };
            if let Some(direction) = tangents[2] {
                // The actual seed tangent keeps its history without reading the old seed.
                let term = super::backward(input, labels, direction).await?;
                value = Some(if let Some(value) = value {
                    value.add(&term).await?
                } else {
                    term
                });
            }
            Ok(value)
        }
        async fn backward(
            &self,
            [input, labels, seed]: &[Tensor; 3],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            let needed = sink.needed::<3>()?;
            let seed_dims = seed.layout().dims().collect::<Vec<_>>();
            let mut rows = seed_dims.clone();
            rows.push(1);
            if needed[0] {
                let weighted = grad.mul(&seed.reshape(&rows)?).await?;
                let value = crate::reduce::softmax_vjp(&input.softmax(-1).await?, &weighted).await?;
                sink.contribute(0, Contribution::Value(mask_rows(&value, input, labels).await?))
                    .await?;
            } else {
                sink.contribute(0, Contribution::Unrequested).await?;
            }
            sink.contribute(1, Contribution::Unrequested).await?;
            if needed[2] {
                // Structural ones avoid reading a zero/nonfinite original seed.
                // Record this recursive K so later primal/seed cross terms survive.
                let unit = super::backward(input, labels, &creation::ones_like(seed).await?).await?;
                let product = grad.mul(&unit).await?;
                sink.contribute(2, Contribution::Value(sum_classes(&product, &seed_dims).await?))
                    .await
            } else {
                sink.contribute(2, Contribution::Unrequested).await
            }
        }
    }
    pub(super) fn record_backward(output: Tensor, input: Tensor, labels: Tensor, seed: Tensor) -> Result<Tensor> {
        let gradient = family::float_gradient(output.dtype(), "cross entropy backward")?;
        record_single(output, [input, labels, seed], CrossEntropyBackward, gradient)
    }
}
