//! Row sorting along one axis through the existing data-family launch boundary.
//! The launch sorts last-axis rows; another axis moves there and back.
use crate::execution::family;
use crate::{
    DType,
    LayoutError,
    Result,
    Sort,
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

/// Return untracked U32 indices sorting `input` along `dim`. Stable ties
/// retain original order in either direction. Floating keys use total bit
/// order, including NaNs and signed zeros. Strided rows are packed on
/// their owner; restoring a non-last axis can give a strided result.
/// WGPU supports U8, U16, U32, I64, F16 and BF16 keys.
pub async fn argsort(input: &Tensor, dim: impl crate::Dim, options: Sort) -> Result<Tensor> {
    let dim = dim.to_index(input.layout(), "argsort")?;
    let rows = input.movedim(dim, crate::D::Minus1)?;
    sort_rows(&rows, options, true).await?.movedim(crate::D::Minus1, dim)
}

/// Sort values along `dim`, preserving every input bit. Tracked inputs use
/// [`sort`]'s saved permutation. Untracked inputs use keys-only sorting
/// except on WGPU for narrow keys, where [`sort`] avoids shared word writes.
pub async fn sort_values(input: &Tensor, dim: impl crate::Dim, options: Sort) -> Result<Tensor> {
    let dim = dim.to_index(input.layout(), "sort_values")?;
    let rows = input.movedim(dim, crate::D::Minus1)?;
    let permutation = crate::autograd::recording() && input.requires_grad();
    #[cfg(feature = "dynamic")]
    let permutation = permutation
        || (matches!(input.device(), crate::DeviceRef::Dynamic(_))
            && matches!(input.dtype(), DType::U8 | DType::U16 | DType::F16 | DType::BF16));
    let values = if permutation {
        sort(&rows, -1, options).await?.0
    } else {
        sort_rows(&rows, options, false).await?
    };
    values.movedim(crate::D::Minus1, dim)
}

/// Return `(sorted_values, indices)` along `dim`. Gather uses the exact
/// permutation from [`argsort`], even for unstable ties. Value derivatives
/// hold that permutation fixed; indices are untracked.
///
/// F32/F64 support matching-dtype graph VJPs and JVPs. BF16 supports
/// first-order reverse mode only, with F32 cotangents by default or BF16
/// when explicitly requested with [`Tensor::with_grad_dtype`].
pub async fn sort(input: &Tensor, dim: impl crate::Dim, options: Sort) -> Result<(Tensor, Tensor)> {
    let dim = dim.to_index(input.layout(), "sort")?;
    if crate::autograd::recording() && input.requires_grad() {
        if input.dtype() == DType::BF16 {
            family::bf16_gradient(&[input], "sort")?;
        } else {
            family::track_values(&[input], "sort")?;
        }
    }
    let indices = argsort(input, dim, options).await?;
    let values = input.gather(&indices, dim).await?;
    Ok((values, indices))
}

async fn sort_rows(input: &Tensor, options: Sort, indices: bool) -> Result<Tensor> {
    let attempt = sort_rows_on_owner(input, options, indices).await;
    crate::execution::or_last_resort(input, attempt, [input], async |[input]| {
        sort_rows_on_owner(&input, options, indices).await
    })
    .await
}

async fn sort_rows_on_owner(input: &Tensor, options: Sort, indices: bool) -> Result<Tensor> {
    let operation = if indices { "argsort" } else { "sort_values" };
    input.storage().require_dense(operation)?;
    crate::capture::reject(operation)?;
    let rank = input.layout().rank();
    if rank == 0 {
        return Err(TensorError::Layout(LayoutError::RankMismatch).into());
    }
    let cols = input.layout().dim(rank - 1);
    anyhow::ensure!(cols <= u32::MAX as usize, "row sort columns exceed U32 indices");
    macro_rules! types {($($variant:ident=>$ty:ty),+) => {match input.dtype() {$(
            DType::$variant=>typed::<$ty>(input,options,indices,operation).await,
        )+ dtype=>Err(TensorError::UnsupportedOperation {operation,dtype}.into())}};}
    types!(U8=>u8,U16=>u16,U32=>u32,I64=>i64,F16=>crate::F16,BF16=>crate::BF16,F32=>f32,F64=>f64)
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
    // Dynamic providers receive a single ordinary packet; only built-in
    // owners can bind the scratch shared by the ordered merge dispatches.
    #[cfg(feature = "dynamic")]
    let large_rows = large_rows && !matches!(source.device(), crate::DeviceRef::Dynamic(_));
    if !large_rows {
        return if indices {
            single(&source, T::ARGSORT, rows, cols, sort).await
        } else {
            single(&source, T::KEYS, rows, cols, sort).await
        };
    }
    let allocation = if indices {
        launch_large(&source, bytes, T::LARGE_ARGSORT, rows, cols, sort, operation)?
    } else {
        launch_large(&source, bytes, T::LARGE_KEYS, rows, cols, sort, operation)?
    };
    Tensor::from_storage(
        // SAFETY: the large-row pipeline initializes all seed runs, then reads only
        // the preceding pass's completed buffer. Its parity ends in this fresh output.
        unsafe { Storage::initialized(if indices { DType::U32 } else { T::DTYPE }, allocation) },
        source.layout().clone(),
        0,
    )
}

async fn single<T: TensorElement, U: TensorElement>(
    source: &Tensor,
    entry: clumsy_compute::TypedKernel<RowSortArgs<T, U>>,
    rows: usize,
    cols: usize,
    sort: Sort,
) -> Result<Tensor> {
    let owner = source.device().to_owned();
    let output = crate::ValueSpec::dense::<U>(&source.shape(), owner.clone())?;
    // SAFETY: disjoint contiguous rows cover both tensors. Each row initializes
    // its entire output before using that row as sorting workspace.
    let [result] = unsafe {
        crate::operation::kernel::Kernel::new(&owner, &clumsy_kernels::DATA, &entry)
            .allocate(&[source], [output], &[], &(), |i, o, _| {
                Ok(RowSortArgs::new(i[0].dense()?, o[0].dense()?, rows, cols, sort))
            })
            .await?
    };
    Ok(result)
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
    let mut scratch = None;
    family::launch_with_scratch(
        family::Family::Data,
        &[source],
        bytes,
        &[],
        |device| {
            // The intermediate stores only U scalars, not over-aligned kernel workspace.
            let block = scratch.insert(crate::pool::allocate(bytes, device)?);
            anyhow::ensure!(block.alignment() >= align_of::<U>(), "misaligned row sort scratch");
            Ok(Some(block.allocation_mut()))
        },
        operation,
        |p, output, _, scratch| Ok(plan.bind(p[0] as *const T, output as *mut U, scratch as *mut U)),
    )
}
