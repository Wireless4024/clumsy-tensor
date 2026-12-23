use crate::{
    DType,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
    operation::{
        Forward,
        ForwardContext,
        Operation,
        Saved,
        TensorOperation,
        Vjp,
        invoke,
        kernel::Kernel,
    },
};
use clumsy_compute::memory::Global;
use clumsy_kernels::NN;
use clumsy_kernels::nn::triangular::{
    SolveLowerUnitArgs,
    clumsy_solve_lower_unit_f32,
};

/// Solve A*X=B for F32 unit-lower A and F32 B on the same owner.
/// A is `[...,N,N]`; B is `[...,N,K]` with identical batch dimensions.
/// Diagonal/upper A entries are ignored. Inputs are packed without mutation;
/// X is fresh. First-order F32 gradients of ignored A entries are zero.
/// On dynamic devices the adjoint requires index selection; tracking A
/// also requires the F32 product, negation and mask selection.
pub async fn solve_lower_unit(matrix: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let attempt = invoke(SolveLowerUnit, &[matrix.clone(), rhs.clone()]).await;
    crate::execution::or_last_resort(matrix, attempt, [matrix, rhs], async |inputs| {
        invoke(SolveLowerUnit, &inputs).await
    })
    .await
}

struct SolveLowerUnit;
impl Operation for SolveLowerUnit {
    const KEY: &'static str = "clumsy.function.solve_lower_unit";
    const INPUTS: &'static [&'static str] = &["matrix", "rhs"];
}
struct Backward {
    matrix: Saved,
    solution: Saved,
}
impl TensorOperation<2, 1> for SolveLowerUnit {
    type Output = Tensor;
    type Backward = Backward;
    fn resolve(&self, inputs: &[ValueSpec; 2], gradients: &[Option<GradientSpec>; 2]) -> Result<[OutputSpec; 1]> {
        let a = inputs[0].layout.dims().collect::<Vec<_>>();
        let b = inputs[1].layout.dims().collect::<Vec<_>>();
        anyhow::ensure!(
            a.len() >= 2 && a.len() == b.len(),
            "solve_lower_unit requires equally ranked matrices"
        );
        let rank = a.len();
        let rows = a[rank - 1];
        anyhow::ensure!(
            a[rank - 2] == rows && a[..rank - 1] == b[..rank - 1],
            "solve_lower_unit shape mismatch"
        );
        anyhow::ensure!(
            inputs.iter().all(|input| input.dtype == DType::F32),
            "solve_lower_unit requires F32 inputs"
        );
        anyhow::ensure!(
            inputs[0].owner.same_device(&inputs[1].owner),
            "solve_lower_unit requires the same execution owner"
        );
        anyhow::ensure!(
            gradients
                .iter()
                .all(|g| g.as_ref().is_none_or(|g| g.dtype() == DType::F32)),
            "solve_lower_unit requires F32 cotangents"
        );
        #[cfg(feature = "dynamic")]
        if let crate::Device::Dynamic(device) = &inputs[0].owner
            && gradients.iter().any(Option::is_some)
            && !inputs[1].layout.is_empty()
        {
            adjoint_offered(device, &inputs[0].layout, &b, gradients[0].is_some())?;
        }
        Ok([OutputSpec {
            value: ValueSpec::dense::<f32>(&b, inputs[0].owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&b, inputs[0].owner.clone())?),
        }])
    }
    async fn forward(self, [a, b]: &[Tensor; 2], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Backward>> {
        let shape = a.layout().dims().collect::<Vec<_>>();
        let rank = shape.len();
        let rows = shape[rank - 1];
        let cols = b.layout().dim(rank - 1);
        let batches = shape[..rank - 2].iter().product::<usize>();
        let a = a.contiguous().await?;
        let b = b.contiguous().await?;
        let owner = a.device().to_owned();
        let kernel = Kernel::new(&owner, &NN, &clumsy_solve_lower_unit_f32::TYPED);
        let dims = b.layout().dims().collect::<Vec<_>>();
        // SAFETY: `resolve` fixed F32 A [..., N, N] and B [..., N, K] with equal batch dimensions; the contiguous
        // inputs cover `batches * rows * {rows, cols}`, and the kernel writes each output column before reading it.
        let [output] = unsafe {
            kernel
                .allocate(
                    &[&a, &b],
                    [ValueSpec::dense::<f32>(&dims, owner.clone())?],
                    &[],
                    &(),
                    |inputs, outputs, _| {
                        Ok(SolveLowerUnitArgs {
                            a: Global::new(inputs[0].dense::<f32>()?),
                            b: Global::new(inputs[1].dense::<f32>()?),
                            output: Global::new_mut(outputs[0].dense::<f32>()?),
                            batches: batches as u64,
                            rows: rows as u64,
                            cols: cols as u64,
                        })
                    },
                )
                .await?
        };
        cx.finish(output, |save| {
            Ok(Backward {
                matrix: save.input(0)?,
                solution: save.output(0)?,
            })
        })
    }
}
#[cfg(feature = "dynamic")]
fn adjoint_offered(device: &crate::DynamicDevice, a: &crate::DynLayout, b: &[usize], matrix: bool) -> Result<()> {
    use crate::{
        DynLayout,
        execution::dynamic,
    };
    use clumsy_kernels::{
        indexing::{
            IndexOp,
            PreparedIndex,
        },
        ternary::{
            WhereArgs,
            WhereKernel,
        },
    };
    use core::ptr::{
        null,
        null_mut,
    };

    // Every reversal uses the same unchecked I64 selection. The second
    // solve has the forward shape and entry, so needs no separate offer.
    let rank = b.len();
    let rows = b[rank - 2];
    let ids = DynLayout::contiguous(&[rows])?;
    let x = DynLayout::contiguous(b)?;
    let mut transpose = (0..rank).collect::<Vec<_>>();
    transpose.swap(rank - 2, rank - 1);
    let at = a.permute(&transpose)?;
    let dense = DynLayout::contiguous(a)?;
    for (source, axis) in [(&at, rank - 2), (&dense, rank - 1), (&x, rank - 2)] {
        let selection = PreparedIndex::new(IndexOp::IndexSelect, source, &ids, None, axis)?;
        let mut args = selection.bind(null(), null(), null(), null_mut()).with_metadata(null());
        args.read_slice = 0;
        dynamic::planned_kernel::<f32, _>(
            device,
            &clumsy_kernels::INDEXING,
            selection.kernel::<i64, f32>(),
            args,
            &[0, 1, 0, 3, 2],
            source.numel(),
        )?;
    }
    if !matrix {
        return Ok(());
    }

    let da = dynamic::adjoint_product(
        device,
        dynamic::output_spec(DType::F32, &x),
        dynamic::output_spec(DType::F32, &x.permute(&transpose)?),
    )?;
    let neg = clumsy_kernels::unary::prepare(&da)?.bind(null::<f32>(), null_mut(), ());
    dynamic::planned_kernel::<f32, _>(
        device,
        &clumsy_kernels::UNARY,
        neg.kernel(&clumsy_compute::ops::Neg),
        neg,
        &[0, 1],
        da.numel(),
    )?;

    let mask = DynLayout::contiguous(&[rows, rows])?;
    let zero = DynLayout::contiguous(&[])?;
    let (_, axes) = crate::selection::broadcast_layouts([&mask, &da, &zero])?;
    let plan = dynamic::ternary_entry(
        &da,
        &axes,
        <u8 as WhereKernel<f32>>::CONTIGUOUS,
        <u8 as WhereKernel<f32>>::INLINE_GRID_STRIDE1,
    );
    let mut args = WhereArgs::new(null(), null(), null(), null_mut(), da.numel());
    if let Some(axes) = plan.inline {
        args = args.with_inline(axes);
    }
    dynamic::planned_kernel::<f32, _>(
        device,
        &clumsy_kernels::TERNARY,
        plan.entry,
        args,
        &[0, 1, 2, 3],
        da.numel(),
    )
}

impl Vjp<2, 1> for Backward {
    async fn gradients(
        &self,
        cx: &crate::operation::BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 2],
    ) -> Result<[crate::operation::Contribution; 2]> {
        use crate::operation::Contribution;
        let mut result = needed.map(|needed| {
            if needed {
                Contribution::Zero
            } else {
                Contribution::Unrequested
            }
        });
        let Some(grad) = grad.filter(|g| g.numel() != 0 && needed.iter().any(|&needed| needed)) else {
            return Ok(result);
        };
        let a = cx.value(&self.matrix)?;
        let rank = a.layout().rank();
        let rows = a.layout().dim(rank - 1);
        let mut transpose = (0..rank).collect::<Vec<_>>();
        transpose.swap(rank - 2, rank - 1);
        let reverse = (0..i64::try_from(rows)?).rev().collect::<Box<[_]>>();
        let reverse = Tensor::from_slice_on(&reverse, &[rows], &a.device().to_owned()).await?;
        // P A^T P is unit-lower: reuse the same solve for A^T dB = dX.
        // SAFETY: resolve proved both matrix axes have `rows` elements. This private, immutable vector contains
        // exactly 0..rows in reverse order; checked conversion excludes the I64 maximum sentinel. Both permutations
        // preserve these axis extents, including the vacuous rows == 0 case.
        let adjoint = unsafe {
            a.permute(&transpose)?
                .index_select_unchecked(&reverse, rank - 2)
                .await?
                .index_select_unchecked(&reverse, rank - 1)
                .await?
        };
        // SAFETY: the validated output cotangent has the RHS shape [..., rows, cols], so the same private indices
        // are in bounds on its row axis. No caller can mutate the reverse vector between these uses.
        let rhs = unsafe { grad.index_select_unchecked(&reverse, rank - 2).await? };
        // SAFETY: solve_lower_unit preserves its RHS shape, including the row extent and empty domains.
        let db = unsafe {
            solve_lower_unit(&adjoint, &rhs)
                .await?
                .index_select_unchecked(&reverse, rank - 2)
                .await?
        };
        if needed[0] {
            let x = cx.value(&self.solution)?;
            let da = db.matmul(&x.permute(&transpose)?, None).await?.neg().await?;
            let lower = (0..rows)
                .flat_map(|i| (0..rows).map(move |j| u8::from(i > j)))
                .collect::<Vec<_>>();
            let lower = Tensor::from_slice_on(&lower, &[rows, rows], &a.device().to_owned()).await?;
            let zero = Tensor::from_slice_on(&[0f32], &[], &a.device().to_owned()).await?;
            result[0] = Contribution::Value(lower.where_cond(&da, &zero).await?);
        }
        if needed[1] {
            result[1] = Contribution::Value(db);
        }
        Ok(result)
    }
}
