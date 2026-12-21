//! Ordered per-input gathering from overlapping full pooling windows.
use crate::pool::PoolValue;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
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
pub struct PoolBackwardArgs<T, S = T> {
    /// Original input for replay, or one U8 window-relative offset per pooled value.
    pub source: Global<S>,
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
pub fn admit<T, S>(a: &PoolBackwardArgs<T, S>) -> Result<u64, LaunchError> {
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
pub fn plan<T, S>(a: &PoolBackwardArgs<T, S>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(a)?, context)
}
pub fn saved_admit<T>(a: &PoolBackwardArgs<T, u8>) -> Result<u64, LaunchError> {
    let len = admit(a)?;
    if !crate::pool::byte_winners(a.kernel) {
        return Err(LaunchError::InvalidWork("pooling winner exceeds byte range"));
    }
    Ok(len)
}
#[clumsy_compute::kernel(plan)]
pub fn saved_plan<T>(a: &PoolBackwardArgs<T, u8>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(saved_admit(a)?, context)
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
pub unsafe fn tangent<T: PoolValue<Sum = T>>(a: &impl PoolBackwardArgsView<T, T>) {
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
            let (_, winner) = crate::pool::winner(a.source(), base, ss, k);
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
pub unsafe fn map<T: PoolValue + CastImpl<T::Sum>, S: PoolValue, const MAXIMUM: bool>(
    a: &impl PoolBackwardArgsView<T, S>,
) where
    T::Sum: CastImpl<T>,
{
    let k = a.kernel().map(|n| n as usize);
    let s = a.stride().map(|n| n as usize);
    let ss = Strides4::new(a.source_strides().map(|n| n as usize));
    gather::<T, S, MAXIMUM>(
        a,
        #[inline(always)]
        |[b, c, y, x], [ky, kx]| {
            let base = ss.offset([b, c, y * s[0], x * s[1]]);
            // Array equality can pack the two shader coordinates into a live i64.
            let (_, [wy, wx]) = crate::pool::winner(a.source(), base, ss, k);
            wy == ky && wx == kx
        },
    );
}

#[inline(always)]
unsafe fn saved<T: PoolValue + CastImpl<T::Sum>>(a: &impl PoolBackwardArgsView<T, u8>)
where
    T::Sum: CastImpl<T>,
{
    let ss = Strides4::new(a.source_strides().map(|n| n as usize));
    let width = a.kernel()[1] as usize;
    gather::<T, u8, true>(
        a,
        #[inline(always)]
        |window, [ky, kx]| a.source().get(ss.offset(window)) as usize == ky * width + kx,
    );
}

/// First and last full windows containing `i`. A gap gives first > last.
#[inline(always)]
fn windows(i: usize, kernel: usize, stride: usize, size: usize) -> (usize, usize) {
    // The first possible window starts strictly after i - kernel. Common
    // power-of-two strides need no wide integer divisions for either bound.
    if stride.is_power_of_two() {
        let shift = stride.trailing_zeros();
        let first = if i < kernel { 0 } else { ((i - kernel) >> shift) + 1 };
        (first, (i >> shift).min(size - 1))
    } else {
        (
            i.saturating_sub(kernel - 1).div_ceil(stride),
            (i / stride).min(size - 1),
        )
    }
}

#[inline(always)]
unsafe fn gather<T: PoolValue + CastImpl<T::Sum>, S: clumsy_compute::memory::MemoryValue, const MAXIMUM: bool>(
    a: &impl PoolBackwardArgsView<T, S>,
    selected: impl Fn([usize; 4], [usize; 2]) -> bool,
) where
    T::Sum: CastImpl<T>,
{
    if a.len() == 0 {
        return;
    }
    let out = RawTensor::new(a.output(), Contiguous::new(a.len() as usize));
    if a.output_size().contains(&0) {
        out.fill(T::zero().conv());
        return;
    }
    let input = a.input_size().map(|n| n as usize);
    let size = a.output_size().map(|n| n as usize);
    let dense = Dense4::new_unchecked([a.channels() as usize, input[0], input[1]]);
    let k = a.kernel().map(|n| n as usize);
    let s = a
        .stride()
        .map(|n| core::num::NonZeroUsize::new_unchecked(n as usize).get());
    let gs = Strides4::new(a.gradient_strides().map(|s| s as usize));
    let count = a.kernel()[0] * a.kernel()[1];
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, iy, ix] = dense.unravel(index);
            let mut sum = T::zero();
            let (ys, ye) = windows(iy, k[0], s[0], size[0]);
            let (xs, xe) = windows(ix, k[1], s[1], size[1]);
            for oy in ys..=ye {
                for ox in xs..=xe {
                    let window = [batch, channel, oy, ox];
                    if MAXIMUM && !selected(window, [iy - oy * s[0], ix - ox * s[1]]) {
                        continue;
                    }
                    let value = a.gradient().get(gs.offset(window));
                    sum = T::add(
                        sum,
                        if MAXIMUM {
                            value
                        } else {
                            T::average(value.conv(), count)
                        },
                    );
                }
            }
            // In particular, round a BF16 cotangent only after the ordered window sum.
            sum.conv()
        },
    );
}
macro_rules! exports {(
    full: $($name:ident=>$ty:ty),+;
    replay: $($replay:ident=>($grad:ty,$src:ty)),+;
    saved: $($saved:ident=>$cotangent:ty),+;
) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Average)]
    /// # Safety
    /// pool_backward::map's original-window, address and completion contract.
    pub unsafe fn [<clumsy_avg_pool2d_backward_ $name>](args:PoolBackwardArgs<$ty>) {map::<$ty,$ty,false>(&args);}
    #[clumsy_compute::kernel(launch=tangent_plan, admit=tangent_admit, entry = Tangent)]
    /// # Safety
    /// pool_backward::tangent's original-window, address and completion contract.
    pub unsafe fn [<clumsy_max_pool2d_tangent_ $name>](args:PoolBackwardArgs<$ty>) {tangent::<$ty>(&args);}
)+$(
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Maximum)]
    /// # Safety
    /// pool_backward::map's original-window, address and completion contract.
    pub unsafe fn [<clumsy_max_pool2d_backward_ $replay>](args:PoolBackwardArgs<$grad,$src>) {map::<$grad,$src,true>(&args);}
)+$(
    #[clumsy_compute::kernel(launch=saved_plan, admit=saved_admit, entry = crate::pool::Maximum)]
    /// # Safety
    /// As for `map`, except source is an output-shaped U8 winner map from
    /// the same full windows (area ≤256), addressed with source_strides.
    pub unsafe fn [<clumsy_max_pool2d_saved_backward_ $saved>](args:PoolBackwardArgs<$cotangent,u8>) {saved::<$cotangent>(&args);}
)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_avg_pool2d_backward_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_tangent_ $name>]::TYPED));
        )+$(
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_backward_ $replay>]::TYPED));
        )+$(
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_saved_backward_ $saved>]::TYPED));
        )+
    }
}};}
exports! {
    full: f32=>f32, f64=>f64;
    replay: f32=>(f32,f32), f64=>(f64,f64), f16_f32=>(f32,clumsy_compute::F16),
        bf16_f32=>(f32,clumsy_compute::BF16), bf16=>(clumsy_compute::BF16,clumsy_compute::BF16);
    saved: f32=>f32, f64=>f64, bf16=>clumsy_compute::BF16;
}
