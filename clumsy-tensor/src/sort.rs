//! Row sorting along one axis through the existing data-family launch boundary.
//! The launch sorts last-axis rows; another axis moves there and back.
use crate::execution::family;
use crate::{
    DType,
    LayoutError,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::data::row_sort::{
    RowSortArgs,
    RowSortKernel,
    large,
};
pub use clumsy_kernels::data::row_sort::{
    Sort,
    SortOrder,
    SortStability,
};

impl Tensor {
    /// Sort indices along `dim` under `arg_sort_last_dim`'s ordering policy.
    /// Preserves axis order; non-last-axis results may be strided.
    pub async fn arg_sort(&self, sort: Sort, dim: impl crate::Dim) -> Result<Self> {
        let dim = dim.to_index(self.layout(), "arg_sort")?;
        self.movedim(dim, crate::D::Minus1)?
            .sort_rows(sort, true)
            .await?
            .movedim(crate::D::Minus1, dim)
    }
    /// Sort values along `dim`. Tracked inputs use [`Tensor::sort`]'s saved
    /// permutation; untracked inputs allocate no index tensor.
    pub async fn sort_keys(&self, sort: Sort, dim: impl crate::Dim) -> Result<Self> {
        let dim = dim.to_index(self.layout(), "sort_keys")?;
        let rows = self.movedim(dim, crate::D::Minus1)?;
        let values = if crate::autograd::recording() && self.requires_grad() {
            rows.sort_last_dim(sort).await?.0
        } else {
            rows.sort_rows(sort, false).await?
        };
        values.movedim(crate::D::Minus1, dim)
    }
    /// Return (sorted values, U32 indices) along `dim`, preserving axis order.
    /// Indices are untracked. Value derivatives hold the saved permutation fixed.
    /// F32/F64 support matching-dtype graph VJPs and JVPs. BF16 supports
    /// first-order reverse mode only, with F32 cotangents by default or BF16
    /// when explicitly requested with [`Tensor::with_grad_dtype`].
    pub async fn sort(&self, sort: Sort, dim: impl crate::Dim) -> Result<(Self, Self)> {
        let dim = dim.to_index(self.layout(), "sort")?;
        if crate::autograd::recording() && self.requires_grad() {
            if self.dtype() == DType::BF16 {
                family::bf16_gradient(&[self], "sort")?;
            } else {
                family::track_values(&[self], "sort")?;
            }
        }
        let indices = self.arg_sort(sort, dim).await?;
        let values = self.gather(&indices, dim).await?;
        Ok((values, indices))
    }
    /// Return U32 indices sorting the last axis, with the same shape. Stable ties
    /// retain original column order in either direction. Floating keys use total
    /// bit order (including NaNs and signed zeros), not partial comparisons.
    /// CPU/CUDA/HIP. Indices are untracked; strided inputs materialize on their owner.
    pub async fn arg_sort_last_dim(&self, sort: Sort) -> Result<Self> {
        self.arg_sort(sort, crate::D::Minus1).await
    }
    /// Sort last-axis values into independent dense storage, preserving every
    /// value's bits. See [`Tensor::sort_keys`] for permutation and tracking behavior.
    pub async fn sort_keys_last_dim(&self, sort: Sort) -> Result<Self> {
        self.sort_keys(sort, crate::D::Minus1).await
    }
    /// Return (sorted values, U32 indices). Composes argsort and checked gather so
    /// the pair agrees even with unstable ties. Use [`Tensor::sort_keys_last_dim`]
    /// to avoid gather's native bounds-status wait for untracked inputs.
    /// See [`Tensor::sort`] for gradient support.
    pub async fn sort_last_dim(&self, sort: Sort) -> Result<(Self, Self)> {
        self.sort(sort, crate::D::Minus1).await
    }
    async fn sort_rows(&self, sort: Sort, indices: bool) -> Result<Self> {
        let attempt = self.sort_rows_on_owner(sort, indices).await;
        crate::execution::or_last_resort(self, attempt, [self], async |[input]| {
            Box::pin(input.sort_rows(sort, indices)).await
        })
        .await
    }
    async fn sort_rows_on_owner(&self, sort: Sort, indices: bool) -> Result<Self> {
        let operation = if indices {
            "arg_sort_last_dim"
        } else {
            "sort_keys_last_dim"
        };
        self.storage().require_dense(operation)?;
        crate::capture::reject(operation)?;
        let rank = self.layout().rank();
        if rank == 0 {
            return Err(TensorError::Layout(LayoutError::RankMismatch).into());
        }
        let cols = self.layout().dim(rank - 1);
        anyhow::ensure!(cols <= u32::MAX as usize, "row sort columns exceed U32 indices");
        macro_rules! types {($($variant:ident=>$ty:ty),+) => {match self.dtype() {$(
            DType::$variant=>typed::<$ty>(self,sort,indices,operation).await,
        )+ dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into())}};}
        types!(U8=>u8,U16=>u16,U32=>u32,I64=>i64,F16=>crate::F16,BF16=>crate::BF16,F32=>f32,F64=>f64)
    }
}
async fn typed<T: TensorElement + RowSortKernel>(
    source: &Tensor,
    sort: Sort,
    indices: bool,
    operation: &'static str,
) -> Result<Tensor> {
    let width = if indices { size_of::<u32>() } else { size_of::<T>() };
    let bytes = family::output_bytes(source.numel(), width)?;
    let source = &source.detach();
    let source = source.contiguous().await?;
    let cols = source.layout().dim(source.layout().rank() - 1);
    let rows = source.numel().checked_div(cols).unwrap_or(0);
    let large_rows = rows != 0 && cols > large::RUN_COLS as usize;
    let allocation = if indices
        && large_rows
        && let Some(entries) = T::LARGE_ARGSORT
    {
        launch_large(&source, bytes, entries, rows, cols, sort, operation)?
    } else if !indices
        && large_rows
        && let Some(entries) = T::LARGE_KEYS
    {
        launch_large(&source, bytes, entries, rows, cols, sort, operation)?
    } else if indices {
        family::launch(
            family::Family::Data,
            &[&source],
            bytes,
            &[],
            T::ARGSORT,
            operation,
            |p, out, _| RowSortArgs::new(p[0] as *const T, out as *mut u32, rows, cols, sort),
        )?
    } else {
        family::launch(
            family::Family::Data,
            &[&source],
            bytes,
            &[],
            T::KEYS,
            operation,
            |p, out, _| RowSortArgs::new(p[0] as *const T, out as *mut T, rows, cols, sort),
        )?
    };
    Tensor::from_storage(
        // SAFETY: each ordinary entry initializes every output. The large-row
        // pipeline initializes all seed runs, then reads only the preceding
        // pass's completed buffer. Its parity ends in this fresh output; every
        // required dispatch runs inline on CPU or on the owner's ordered stream.
        unsafe { Storage::initialized(if indices { DType::U32 } else { T::DTYPE }, allocation) },
        source.layout().clone(),
        0,
    )
}

fn launch_large<T: Copy, U: Copy>(
    source: &Tensor,
    bytes: usize,
    entries: large::Entries<T, U>,
    rows: usize,
    cols: usize,
    sort: Sort,
    operation: &'static str,
) -> Result<crate::storage::Allocation> {
    let plan = large::Plan::new(entries, rows, cols, sort)?;
    family::launch_dispatches(
        family::Family::Data,
        &[source],
        bytes,
        &[],
        bytes,
        operation,
        |p, output, _, scratch| Ok(plan.bind(p[0] as *const T, output as *mut U, scratch as *mut U)),
    )
}
