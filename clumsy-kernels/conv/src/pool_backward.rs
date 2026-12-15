//! Ordered per-input gathering from overlapping full pooling windows.
use crate::pool::PoolValue;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    element::{
        Dense4,
        Strides4,
    },
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct PoolBackwardArgs<T> {
    pub source: Global<T>,
    pub gradient: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub channels: u64,
    pub kernel: [u64; 2],
    pub stride: [u64; 2],
    pub source_strides: [u64; 4],
    pub gradient_strides: [u64; 4],
}

/// Select the maximum-pooling tangent entry.
pub struct Tangent;
/// Validate scalar metadata and return the logical work count.
pub fn admit<T>(a: &PoolBackwardArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window(a.kernel, a.stride, [1; 2]) {
        return Err(LaunchError::InvalidWork(
            "pooling adjoint needs positive kernel and stride",
        ));
    }
    a.kernel[0]
        .checked_mul(a.kernel[1])
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if a.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if a.len != 0 && (a.input_size.contains(&0) || a.channels == 0) {
        return Err(LaunchError::InvalidWork("pooling adjoint input shape"));
    }
    Ok(a.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(a: &PoolBackwardArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(a)?, context)
}
/// Validate scalar metadata and return the logical work count.
pub fn tangent_admit<T>(a: &PoolBackwardArgs<T>) -> Result<u64, LaunchError> {
    if a.len != 0 && a.output_size.contains(&0) {
        return Err(LaunchError::InvalidWork("max pooling tangent output shape"));
    }
    admit(a)
}
#[clumsy_compute::kernel(plan)]
pub fn tangent_plan<T>(a: &PoolBackwardArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(tangent_admit(a)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: PoolValue<Sum = T>, const MAX: bool>(
    args: PoolBackwardArgs<T>,
) -> Result<(), LaunchError>
where
    PoolBackwardArgs<T>: clumsy_compute::Entry<crate::pool::Average> + clumsy_compute::Entry<crate::pool::Maximum>,
{
    crate::admission::dispatch(
        args,
        if MAX {
            <PoolBackwardArgs<T> as clumsy_compute::Entry<crate::pool::Maximum>>::KERNEL
        } else {
            <PoolBackwardArgs<T> as clumsy_compute::Entry<crate::pool::Average>>::KERNEL
        },
        admit,
    )
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`tangent`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn tangent_dispatch_checked<T: PoolValue<Sum = T>>(args: PoolBackwardArgs<T>) -> Result<(), LaunchError>
where
    PoolBackwardArgs<T>: clumsy_compute::Entry<Tangent>,
{
    crate::admission::dispatch(
        args,
        <PoolBackwardArgs<T> as clumsy_compute::Entry<Tangent>>::KERNEL,
        tangent_admit,
    )
}

/// # Safety
/// PreparedPool2d's full-window contract holds. Source is the original input;
/// gradient is an input-shaped direction with its own strides. Output is
/// len=N*C*Hout*Wout dense writable scalars, disjoint from both inputs. All
/// extents/addresses fit usize and retained allocations. GPU addresses are
/// scalar aligned; retain owners through completion and guards through enqueue.
/// GPU Y/Z axes are one. Empty output touches no pointers. Decisions use only
/// source; exactly one selected direction is read, including for NaN windows.
#[inline(always)]
pub unsafe fn tangent<T: PoolValue<Sum = T>>(a: &impl PoolBackwardArgsView<T>) {
    if a.len() == 0 {
        return;
    }
    let out = RawTensor::new(a.output(), Contiguous::new(a.len() as usize));
    let dense = Dense4::new_unchecked([
        a.channels() as usize,
        a.output_size()[0] as usize,
        a.output_size()[1] as usize,
    ]);
    let k = a.kernel().map(|n| n as usize);
    let s = a.stride().map(|n| n as usize);
    let ss = Strides4::new(a.source_strides().map(|s| s as usize));
    let gs = Strides4::new(a.gradient_strides().map(|s| s as usize));
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, oy, ox] = dense.unravel(index);
            let base = ss.offset([batch, channel, oy * s[0], ox * s[1]]);
            let mut best = a.source().get(base);
            let mut winner = [0, 0];
            for ky in 0..k[0] {
                for kx in 0..k[1] {
                    let value = a.source().get(base + ss.offset([0, 0, ky, kx]));
                    if value.better(best) {
                        best = value;
                        winner = [ky, kx];
                    }
                }
            }
            a.gradient()
                .get(gs.offset([batch, channel, oy * s[0] + winner[0], ox * s[1] + winner[1]]))
        },
    );
}
/// # Safety
/// PreparedPool2d's full-window shape/coordinate contract holds; for MAXIMUM,
/// source is its original strided input. Average never reads source or its strides.
/// Gradient matches the forward output. All extents
/// and addresses fit usize and retained allocations. Output is len=N*C*Hin*Win
/// dense writable scalars, disjoint from both inputs. GPU addresses are scalar
/// aligned; retain owners/allocations through completion and access guards through
/// enqueue. GPU Y/Z axes are one. Empty domains touch no pointers; a nonempty
/// input with no output windows gets zeros. Max replays first equal maxima and
/// the last NaN in a window, using PoolValue::better.
#[inline(always)]
pub unsafe fn map<T: PoolValue<Sum = T>, const MAXIMUM: bool>(a: &impl PoolBackwardArgsView<T>) {
    if a.len() == 0 {
        return;
    }
    let out = RawTensor::new(a.output(), Contiguous::new(a.len() as usize));
    if a.output_size().contains(&0) {
        out.fill(T::zero());
        return;
    }
    let input = a.input_size().map(|n| n as usize);
    let size = a.output_size().map(|n| n as usize);
    let dense = Dense4::new_unchecked([a.channels() as usize, input[0], input[1]]);
    let k = a.kernel().map(|n| n as usize);
    let s = a
        .stride()
        .map(|n| core::num::NonZeroUsize::new_unchecked(n as usize).get());
    let ss = Strides4::new(a.source_strides().map(|s| s as usize));
    let gs = Strides4::new(a.gradient_strides().map(|s| s as usize));
    let count = a.kernel()[0] * a.kernel()[1];
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, iy, ix] = dense.unravel(index);
            let mut sum = T::zero();
            let ys = iy.saturating_sub(k[0] - 1).div_ceil(s[0]);
            let ye = (iy / s[0]).min(size[0] - 1);
            let xs = ix.saturating_sub(k[1] - 1).div_ceil(s[1]);
            let xe = (ix / s[1]).min(size[1] - 1);
            for oy in ys..=ye {
                for ox in xs..=xe {
                    if MAXIMUM {
                        let base = ss.offset([batch, channel, oy * s[0], ox * s[1]]);
                        let mut best = a.source().get(base);
                        let mut winner = [0, 0];
                        for ky in 0..k[0] {
                            for kx in 0..k[1] {
                                let value = a.source().get(base + ss.offset([0, 0, ky, kx]));
                                if value.better(best) {
                                    best = value;
                                    winner = [ky, kx];
                                }
                            }
                        }
                        if oy * s[0] + winner[0] != iy || ox * s[1] + winner[1] != ix {
                            continue;
                        }
                    }
                    let value = a.gradient().get(gs.offset([batch, channel, oy, ox]));
                    sum = T::add(sum, if MAXIMUM { value } else { T::average(value, count) });
                }
            }
            sum
        },
    );
}
macro_rules! exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Average)]
    /// # Safety
    /// pool_backward::map's original-window, address and completion contract.
    pub unsafe fn [<clumsy_avg_pool2d_backward_ $name>](args:PoolBackwardArgs<$ty>) {map::<$ty,false>(&args);}
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Maximum)]
    /// # Safety
    /// pool_backward::map's original-window, address and completion contract.
    pub unsafe fn [<clumsy_max_pool2d_backward_ $name>](args:PoolBackwardArgs<$ty>) {map::<$ty,true>(&args);}
    #[clumsy_compute::kernel(launch=tangent_plan, admit=tangent_admit, entry = Tangent)]
    /// # Safety
    /// pool_backward::tangent's original-window, address and completion contract.
    pub unsafe fn [<clumsy_max_pool2d_tangent_ $name>](args:PoolBackwardArgs<$ty>) {tangent::<$ty>(&args);}


)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_avg_pool2d_backward_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_backward_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_tangent_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>f32,f64=>f64);
