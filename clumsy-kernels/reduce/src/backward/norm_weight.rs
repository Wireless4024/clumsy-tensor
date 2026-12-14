//! Coalesced column loads with the normalization weight gradient's striped sum.
use super::NormGradArgsView;
use crate::row_execution::phased::{
    Workgroup,
    each_strided_workgroup,
    with_scratch,
};
use clumsy_compute::{
    IeeeFloat,
    memory::{
        Memory,
        MemoryValue,
    },
    ops::{
        Rsqrt,
        UnaryOp,
        backward::row::{
            self,
            ScalarAlgebra,
        },
    },
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
        SubgroupValue,
    },
    workgroup::shared_barrier,
};
use core::ops::{
    Add,
    Div,
    Mul,
    Sub,
};

/// Reduce adjacent columns without changing their row stripes or sum tree.
///
/// # Safety
/// Source and grad span `rows * cols`, stats spans `2 * rows`, and output spans
/// `cols` disjoint elements. Weight is not read. Native callers launch exactly
/// 128 work items per one-dimensional workgroup, using the compiled physical subgroup size.
#[inline(always)]
pub unsafe fn tiled<T>(a: &impl NormGradArgsView<T>)
where
    T: IeeeFloat + MemoryValue + ShuffleValue + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
    Rsqrt: UnaryOp<T, Output = T>,
{
    const COLUMNS: usize = 128 / DEFAULT_LANES;
    const PITCH: usize = COLUMNS + 1;
    let cols = a.cols() as usize;
    let rows = a.rows() as usize;
    each_strided_workgroup(
        cols.div_ceil(COLUMNS),
        #[inline(always)]
        |tile| {
            let mut workers = Workgroup::<T, 128>::new(T::ZERO);
            workers.phase_linear(
                #[inline(always)]
                |local_id, sum| {
                    let local_id = local_id as usize;
                    let col = tile * COLUMNS + local_id % COLUMNS;
                    let mut index = local_id / COLUMNS;
                    if col < cols {
                        while index < rows {
                            let mean = a.stats().get(2 * index);
                            let inverse_std = a.stats().get(2 * index + 1);
                            let xhat = row::scalar(row::normalized(
                                &ScalarAlgebra::<T>::new(),
                                &a.source().get(index * cols + col),
                                &mean,
                                &inverse_std,
                            ));
                            *sum = *sum + a.grad().get(index * cols + col) * xhat;
                            index += DEFAULT_LANES;
                        }
                    }
                },
            );
            with_scratch::<T, { 128 + DEFAULT_LANES }>(
                #[inline(always)]
                |partials| {
                    workers.phase_linear(
                        #[inline(always)]
                        |local_id, sum| {
                            let local_id = local_id as usize;
                            partials.set(local_id / COLUMNS * PITCH + local_id % COLUMNS, *sum);
                        },
                    );
                    shared_barrier();
                    // Restore the original physical-subgroup-per-column ownership
                    // before its increasing-XOR butterfly. Padding keeps the
                    // transposed F32 reads in distinct shared-memory banks.
                    workers.phase_linear(
                        #[inline(always)]
                        |local_id, sum| {
                            let local_id = local_id as usize;
                            *sum = partials.get(local_id % DEFAULT_LANES * PITCH + local_id / DEFAULT_LANES);
                        },
                    );
                    workers.subgroup(
                        #[inline(always)]
                        |sum| *sum,
                        #[inline(always)]
                        |sum| {
                            sum.fold_shuffle_xor::<{ DEFAULT_LANES as u32 }>(
                                SubgroupValue::full_mask(),
                                1,
                                #[inline(always)]
                                |distance| {
                                    if distance < DEFAULT_LANES as u32 / 2 {
                                        distance * 2
                                    } else {
                                        0
                                    }
                                },
                                #[inline(always)]
                                |a, b| a + b,
                            )
                        },
                        #[inline(always)]
                        |sum, value| *sum = value,
                    );
                    workers.phase_linear(
                        #[inline(always)]
                        |local_id, sum| {
                            let local_id = local_id as usize;
                            let col = tile * COLUMNS + local_id / DEFAULT_LANES;
                            if local_id.is_multiple_of(DEFAULT_LANES) && col < cols {
                                a.output().set(col, *sum);
                            }
                        },
                    );
                    shared_barrier();
                },
            );
        },
    );
}
