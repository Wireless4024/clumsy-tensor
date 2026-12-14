//! Dense row packing through the existing copy family; no host payload readback.
use crate::storage::Allocation;
use crate::{
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorError,
    TensorMut,
};
use anyhow::ensure;

fn check(value: &Tensor) -> Result<()> {
    value.storage().require_dense("row selection")?;
    ensure!(value.layout().rank() == 2, "row selection requires a rank-two tensor");
    crate::capture::reject("row selection or mutation inside capture")?;
    Ok(())
}
fn row(value: &Tensor, index: usize) -> Result<Tensor> {
    let width = value.layout().dim(1);
    let offset = if width == 0 {
        value.start_offset()
    } else {
        index
            .checked_mul(value.layout().stride(0))
            .and_then(|n| n.checked_add(value.start_offset()))
            .ok_or(TensorError::StorageBounds)?
    };
    value.view_unrecorded(DynLayout::strided(&[1, width], &[0, value.layout().stride(1)])?, offset)
}
impl Tensor {
    /// Pack selected matrix rows in the supplied order into independent storage
    /// on this owner. Repeated indices are allowed. All indices are checked before
    /// allocation; strided input rows use the shared data-copy kernels. No payload
    /// is read on the host. First-order F32/F64 cotangents use index_add to sum
    /// repeated reads into the original logical rows. Matching F32/F64 graph
    /// backward is qualified on CPU. Native derivatives require
    /// matching F32/F64 values and cotangents. Capture is not implemented.
    pub async fn gather_rows(&self, indices: &[usize]) -> Result<Self> {
        let attempt = self.gather_rows_on_owner(indices).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.gather_rows(indices)).await
        })
        .await
    }
    async fn gather_rows_on_owner(&self, indices: &[usize]) -> Result<Self> {
        check(self)?;
        ensure!(
            indices.iter().all(|&i| i < self.layout().dim(0)),
            "row index out of bounds"
        );
        if crate::autograd::recording() && self.requires_grad() {
            ensure!(
                matches!(
                    self.backprop().expect("tracked rows").gradient.dtype,
                    crate::DType::F32 | crate::DType::F64
                ),
                "gather_rows needs F32/F64 cotangents"
            );
        }
        let width = self.layout().dim(1);
        let layout = DynLayout::contiguous(&[indices.len(), width])?;
        let bytes = layout
            .numel()
            .checked_mul(self.dtype().size_in_bytes())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(TensorError::StorageBounds)?;
        let format = crate::StorageFormat::Dense(self.dtype());
        let mut allocation = Allocation::new_format(bytes, format, self.device()).await?;
        if bytes != 0 {
            for (destination, &source) in indices.iter().enumerate() {
                super::copy_into(&row(self, source)?, &mut allocation, destination * width).await?;
            }
        }
        // Every output row was copied, or its initialization enqueued, before
        // publishing Storage. Failure drops the ordinary owner, not pooled bytes.
        // SAFETY: in-bounds row `destination` fills `destination * width..`, so the rows cover all `numel` values.
        let output = Tensor::from_storage(unsafe { Storage::initialized(self.dtype(), allocation) }, layout, 0)?;
        let output = if crate::autograd::recording() && self.requires_grad() {
            let gradient = self.backprop().expect("tracked rows").gradient;
            let graph = matches!(self.dtype(), crate::DType::F32 | crate::DType::F64) && gradient.dtype == self.dtype();
            crate::operation::record::record_single(
                output,
                [self.clone()],
                Rows {
                    indices: indices.to_vec(),
                    graph,
                },
                gradient,
            )?
        } else {
            output
        };
        Ok(output)
    }
}
impl TensorMut {
    /// Copy packed source rows into this matrix at the supplied row indices.
    /// All metadata is checked before writing. Repeated destinations are applied
    /// in order (last write wins); overlapping source/destination backing is
    /// rejected. Owner transfer is explicit, independent of auto-transfer policy.
    /// Destination storage identity is preserved. Backend errors may leave partial
    /// writes; no rollback is promised. This does not record backward.
    // The exclusive grant on this matrix excludes every other access while a
    // dynamic device copies each row. Nothing reborrows this cell meanwhile.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn set_rows(&mut self, indices: &[usize], source: &Tensor) -> Result<()> {
        check(self)?;
        check(source)?;
        if crate::autograd::recording() && (self.requires_grad() || source.requires_grad()) {
            return Err(TensorError::BackwardNotSupported {
                operation: "row mutation",
            }
            .into());
        }
        ensure!(
            indices.iter().all(|&i| i < self.layout().dim(0)),
            "row index out of bounds"
        );
        ensure!(
            source.layout().dim(0) == indices.len() && source.layout().dim(1) == self.layout().dim(1),
            "source row shape mismatch"
        );
        if self.dtype() != source.dtype() {
            return Err(TensorError::DType {
                expected: self.dtype(),
                actual: source.dtype(),
            }
            .into());
        }
        if !self.device().same_device(&source.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
        if indices.is_empty() || self.layout().dim(1) == 0 {
            return Ok(());
        }
        if self.shares_storage(source) {
            return Err(TensorError::AliasedMutation.into());
        }
        let width = self.layout().dim(1);
        let mut allocation = self.storage().write()?;
        for (input, &destination) in indices.iter().enumerate() {
            super::copy_into(&row(source, input)?, &mut allocation, destination * width).await?;
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Rows {
    indices: Vec<usize>,
    graph: bool,
}
impl crate::operation::record::SingleRule<1> for Rows {
    fn key(&self) -> &'static str {
        "clumsy.view.gather_rows"
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    fn graph(&self) -> bool {
        self.graph
    }
    fn supports_jvp(&self, _: bool) -> bool {
        self.graph
    }
    fn supports_taylor(&self, _: bool) -> bool {
        self.graph
    }
    async fn taylor(
        &self,
        [input]: &[crate::autograd::TaylorSeries; 1],
        output: &Tensor,
        order: usize,
    ) -> Result<crate::autograd::TaylorSeries> {
        let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(input.coefficient(k).await?.gather_rows(&self.indices).await?)?;
        }
        Ok(result)
    }
    async fn tangent(&self, _: &[Tensor; 1], _: &Tensor, [tangent]: &[Option<&Tensor>; 1]) -> Result<Option<Tensor>> {
        match tangent {
            Some(value) => Ok(Some(value.gather_rows(&self.indices).await?)),
            None => Ok(None),
        }
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        _: &Tensor,
        grad: &Tensor,
        sink: &mut crate::operation::GradientSink<'_>,
    ) -> Result<()> {
        use crate::operation::Contribution;
        if crate::autograd::recording() {
            crate::execution::family::check_same_dtype(grad, "gather_rows backward")?;
        }
        if grad.numel() == 0 {
            return sink.contribute(0, Contribution::Zero).await;
        }
        let indices = self
            .indices
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let indices = Tensor::from_slice_on(&indices, &[indices.len()], &grad.device().to_owned()).await?;
        let zero = input
            .gradient_spec()
            .expect("row input contract")
            .zeros(None)
            .await?
            .into_tensor();
        sink.contribute(0, Contribution::Value(zero.index_add(&indices, grad, 0).await?))
            .await
    }
}
