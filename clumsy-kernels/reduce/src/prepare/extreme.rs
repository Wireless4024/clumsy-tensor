//! TensorIterator traversal and ReduceConfig adaptation. See the package's
//! THIRD_PARTY_NOTICES.md for the pinned ATen source and BSD-3-Clause license.
use super::PreparedReduce;
use crate::arguments::{
    ExtremeArgs,
    ExtremeEntry,
    ExtremeKernel,
    ExtremeWidth,
    Kernel,
};
use crate::extremes::aten::Indexed;
use alloc::{
    boxed::Box,
    vec::Vec,
};
use clumsy_compute::{
    LayoutError,
    Passes,
    launch::{
        Gpu,
        Lanes,
        LaunchError,
    },
    memory::Global,
};

#[derive(Clone, Copy, Debug)]
struct Geometry {
    x: u32,
    y: u32,
    groups: u32,
    parts: u32,
    reduce_y: bool,
}
/// Owns traversal, pointer-dependent vector selection, and partition geometry.
/// Bindings may be replayed sequentially on one stream; partial scratch is exclusive to that execution.
/// CPU uses one logical 512-work-item resident workgroup by default; supplying GPU facts
/// executes that device's launch/partition policy through the CPU thread adapter.
pub struct ExtremePlan<T> {
    axes: Box<[u64]>,
    reduced_rank: u32,
    len: u64,
    reduced_len: u64,
    index: bool,
    reduce_x: bool,
    input_vec: bool,
    max_vector: u32,
    simple_index: bool,
    geometry: [Geometry; 3],
    scratch_bytes: usize,
    marker: core::marker::PhantomData<T>,
}
type Dispatch<T> = (Kernel<ExtremeArgs<T>>, ExtremeArgs<T>);

/// Failure to prepare an extreme reduction's layout or native launch geometry.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ExtremeError {
    #[error("{0}")]
    Layout(#[from] LayoutError),
    #[error("{0}")]
    Launch(#[from] LaunchError),
}

impl PreparedReduce {
    /// Prepare layout-dependent traversal and, when supplied, the device's
    /// partition geometry. Empty work needs no native subgroup width.
    pub fn extreme_plan<T: ExtremeKernel>(
        &self,
        gpu: Option<&Gpu>,
        index: bool,
    ) -> Result<ExtremePlan<T>, ExtremeError> {
        self.prepare_extreme(gpu, index, false)
    }

    /// One shader workgroup tile owns each output, with no partial values
    /// crossing dispatches. Scalar outputs avoid assuming vector alignment
    /// before a provider rebases the source onto its physical buffer.
    pub fn shader_extreme_plan<T: ExtremeKernel>(&self, index: bool) -> Result<ExtremePlan<T>, ExtremeError> {
        self.prepare_extreme(None, index, true)
    }

    fn prepare_extreme<T: ExtremeKernel>(
        &self,
        gpu: Option<&Gpu>,
        index: bool,
        shader: bool,
    ) -> Result<ExtremePlan<T>, ExtremeError> {
        if index && self.reduced_len > u32::MAX as usize {
            return Err(LayoutError::ArithmeticOverflow.into());
        }
        let old_rank = self.axes.len() / 2;
        let mut reduced = Vec::<[u64; 3]>::new();
        let mut retained = Vec::<[u64; 3]>::new();
        reduced
            .try_reserve_exact(old_rank - self.kept_rank)
            .map_err(|_| LayoutError::AllocationFailed)?;
        retained
            .try_reserve_exact(self.kept_rank)
            .map_err(|_| LayoutError::AllocationFailed)?;
        for (start, end, group) in [
            (self.kept_rank, old_rank, &mut reduced),
            (0, self.kept_rank, &mut retained),
        ] {
            let mut logical = 1;
            for axis in (start..end).rev() {
                group.push([self.axes[axis], self.axes[old_rank + axis], logical]);
                logical = logical
                    .checked_mul(self.axes[axis])
                    .ok_or(LayoutError::ArithmeticOverflow)?;
            }
        }
        // Dense output strides fix retained-axis order. Only reduced dimensions
        // are physically reordered; index reductions retain a logical coordinate map.
        for i in 1..reduced.len() {
            let mut at = i;
            for prior in (0..i).rev() {
                let (a, b) = (reduced[prior], reduced[at]);
                if a[1] == 0 || b[1] == 0 {
                    continue;
                }
                if a[1] > b[1] || (a[1] == b[1] && a[0] > b[0]) {
                    reduced.swap(prior, at);
                    at = prior;
                } else if a[1] < b[1] {
                    break;
                }
            }
        }
        coalesce(&mut reduced, index)?;
        coalesce(&mut retained, true)?;
        if !index {
            for axis in &mut reduced {
                axis[2] = 0;
            }
        }
        let reduced_rank = u32::try_from(reduced.len()).map_err(|_| LayoutError::ArithmeticOverflow)?;
        let rank = reduced.len() + retained.len();
        u32::try_from(rank).map_err(|_| LayoutError::ArithmeticOverflow)?;
        let mut axes = Vec::new();
        axes.try_reserve_exact(rank.checked_mul(3).ok_or(LayoutError::ArithmeticOverflow)?)
            .map_err(|_| LayoutError::AllocationFailed)?;
        for field in 0..3 {
            for axis in reduced.iter().chain(&retained) {
                axes.push(axis[field]);
            }
        }
        let len = self.output.numel() as u64;
        let reduced_len = self.reduced_len as u64;
        let reduce_x = retained.is_empty() || reduced.first().is_none_or(|r| r[1] < retained[0][1]);
        let input_vec = reduce_x && reduced.len() == 1 && reduced[0][1] == 1 && reduced_len >= 128;
        let mut max_vector = if !shader && !reduce_x && retained[0][1] == 1 {
            [4, 2, 1]
                .into_iter()
                .find(|&v| {
                    retained[0][0].is_multiple_of(v)
                        && reduced
                            .iter()
                            .chain(retained.iter().skip(1))
                            .all(|axis| axis[1].is_multiple_of(v))
                })
                .unwrap() as u32
        } else {
            1
        };
        let mut geometry = [Geometry {
            x: 1,
            y: 1,
            groups: 1,
            parts: 1,
            reduce_y: false,
        }; 3];
        let mut scratch_bytes = 0usize;
        for (slot, vector) in [1, 2, 4].into_iter().enumerate() {
            if vector > max_vector || len == 0 || reduced_len == 0 {
                continue;
            }
            let mut g = geometry_for(len, reduced_len, reduce_x, input_vec, vector, gpu)?;
            if shader {
                g.parts = 1;
            }
            if g.parts > 1 {
                let slots = u64::from(g.groups)
                    .checked_mul(u64::from(g.parts))
                    .and_then(|n| n.checked_mul(u64::from(if reduce_x { 1 } else { g.x })))
                    .and_then(|n| n.checked_mul(u64::from(vector)))
                    .ok_or(LayoutError::ArithmeticOverflow)?;
                let bytes = slots
                    .checked_mul(if index { size_of::<Indexed<T>>() } else { size_of::<T>() } as u64)
                    .filter(|&n| n <= isize::MAX as u64)
                    .ok_or(LayoutError::ArithmeticOverflow)? as usize;
                scratch_bytes = scratch_bytes.max(bytes);
            }
            geometry[slot] = g;
        }
        // A single output keeps the existing multi-workgroup reduction when needed.
        // Otherwise one workgroup per output needs no logical-coordinate decode in its scan.
        let simple_x = reduced_len.min(1024).next_power_of_two() as u32;
        let simple_index = !shader
            && index
            && reduced_rank == 1
            && len != 0
            && reduced_len != 0
            && len <= gpu.map_or(u32::MAX, |g| g.max_grid(0, simple_x)) as u64
            && (len > 1 || geometry[0].parts == 1);
        if simple_index {
            geometry[0] = Geometry {
                x: simple_x,
                y: 1,
                groups: len as u32,
                parts: 1,
                reduce_y: false,
            };
            max_vector = 1;
            scratch_bytes = 0;
        }
        Ok(ExtremePlan {
            axes: axes.into_boxed_slice(),
            reduced_rank,
            len,
            reduced_len,
            index,
            reduce_x,
            input_vec,
            max_vector,
            simple_index,
            geometry,
            scratch_bytes,
            marker: core::marker::PhantomData,
        })
    }
}
fn coalesce(axes: &mut Vec<[u64; 3]>, logical: bool) -> Result<(), LayoutError> {
    let mut next = 0;
    for i in 0..axes.len() {
        let axis = axes[i];
        if next != 0
            && axes[next - 1][0].checked_mul(axes[next - 1][1]) == Some(axis[1])
            && (!logical || axes[next - 1][0].checked_mul(axes[next - 1][2]) == Some(axis[2]))
        {
            axes[next - 1][0] = axes[next - 1][0]
                .checked_mul(axis[0])
                .ok_or(LayoutError::ArithmeticOverflow)?;
        } else {
            axes[next] = axis;
            next += 1;
        }
    }
    axes.truncate(next);
    Ok(())
}
fn geometry_for(
    outputs: u64,
    inputs: u64,
    reduce_x: bool,
    input_vec: bool,
    vector: u32,
    gpu: Option<&Gpu>,
) -> Result<Geometry, ExtremeError> {
    let subgroup_size = u64::from(gpu.map_or(Ok(Lanes::L32), Gpu::lanes)?.get());
    let limit = 512 / u64::from(vector);
    let (dim0, dim1) = if reduce_x {
        (inputs / if input_vec { 4 } else { 1 }, outputs)
    } else {
        (outputs / u64::from(vector), inputs)
    };
    let pow2 = |n: u64| 1u64 << (63 - n.max(1).leading_zeros());
    let (p0, p1) = (pow2(dim0).min(limit), pow2(dim1).min(limit));
    let mut x = p0.min(subgroup_size);
    let y = p1.min(limit / x);
    x = p0.min(limit / y);
    let mut step_input = if reduce_x { x } else { 1 };
    let mut step_output = if reduce_x { 1 } else { x };
    let reduce_y = inputs.div_ceil(step_input) >= (y * 16).min(256);
    if reduce_y {
        step_input *= y;
    } else {
        step_output *= y;
    }
    let groups = (outputs / u64::from(vector)).div_ceil(step_output);
    let values = inputs.div_ceil(step_input);
    let target = gpu.map_or(1, |g| {
        u64::from(g.multiprocessor_count) * (u64::from(g.max_work_items_per_multiprocessor) / (x * y))
    });
    let parts = if reduce_y && values >= 256 && groups <= target {
        target
            .div_ceil(groups)
            .min(values.div_ceil(16))
            .max(values.div_ceil(256))
    } else {
        1
    };
    let groups = u32::try_from(groups).map_err(|_| LayoutError::ArithmeticOverflow)?;
    let parts = u32::try_from(parts).map_err(|_| LayoutError::ArithmeticOverflow)?;
    Ok(Geometry {
        x: x as u32,
        y: y as u32,
        groups,
        parts,
        reduce_y,
    })
}
impl<T: ExtremeKernel> ExtremePlan<T> {
    pub fn metadata(&self) -> &[u64] {
        &self.axes
    }
    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }
    /// Scalar catalogue entry; bind selects the specialization for the actual address.
    pub fn kernel(&self, maximum: bool, strict: bool) -> Kernel<ExtremeArgs<T>> {
        self.vector_kernel(maximum, ExtremeWidth::V1, strict)
    }
    /// Strict index entries select the first logical index for ties and NaNs.
    fn vector_kernel(&self, maximum: bool, width: ExtremeWidth, strict: bool) -> Kernel<ExtremeArgs<T>> {
        if self.simple_index {
            ExtremeEntry::SimpleIndex { maximum, strict }
        } else if self.index {
            ExtremeEntry::Index { maximum, strict, width }
        } else {
            ExtremeEntry::Value { maximum, width }
        }
        .kernel()
    }
    /// Output owns len T values or U32 indices; scratch owns scratch_bytes bytes
    /// aligned for T/u64. Axes is metadata() uploaded to the execution device.
    /// All pointers are logical origins in disjoint allocations. Each replay must
    /// execute the returned dispatches in order; the first overwrites every
    /// partial consumed by the second.
    pub fn bind(
        &self,
        source: *const T,
        output: *mut u8,
        axes: *const u64,
        scratch: *mut u8,
        maximum: bool,
        strict: bool,
    ) -> Passes<Dispatch<T>> {
        let width = [ExtremeWidth::V4, ExtremeWidth::V2, ExtremeWidth::V1]
            .into_iter()
            .find(|w| {
                w.elements() <= self.max_vector
                    && (source as usize).is_multiple_of(w.elements() as usize * size_of::<T>())
            })
            .unwrap();
        let g = self.geometry[width as usize];
        let args = ExtremeArgs {
            source: Global::new(source),
            output: Global::new_mut(output),
            partials: Global::new_mut(scratch),
            axes: Global::new(axes),
            len: self.len,
            reduced_len: self.reduced_len,
            rank: (self.axes.len() / 3) as u32,
            reduced_rank: self.reduced_rank,
            workgroup_size_x: g.x,
            workgroup_size_y: g.y,
            groups: g.groups,
            parts: g.parts,
            reduce_x: u32::from(self.reduce_x),
            reduce_y: u32::from(g.reduce_y),
            input_vec: u32::from(self.input_vec),
            output_vec: width.elements(),
            final_pass: 0,
            reserved: 0,
        };
        let kernel = self.vector_kernel(maximum, width, strict);
        if g.parts > 1 {
            Passes::new((kernel, args), Some((kernel, ExtremeArgs { final_pass: 1, ..args })))
        } else {
            Passes::new((kernel, args), None)
        }
    }
}
