//! Dense input adjoints; reuse the forward's exact coordinate calculation.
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
pub struct ResizeBackwardArgs<T> {
    pub gradient: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub channels: u64,
    pub gradient_strides: [u64; 4],
    pub align_corners: u32,
    /// Initialized ABI padding.
    pub reserved: u32,
}
pub trait ResizeGradient: crate::resize::LinearValue {
    fn zero() -> Self;
    fn add(a: Self, b: Self) -> Self;
    /// One adjoint edge, including zero-weight products, with the same rounded
    /// coordinates as the forward. Multiply the spatial weights before the seed.
    fn part(gradient: Self, tx: f64, ty: f64, upper_x: bool, upper_y: bool) -> Self;
}
macro_rules! values {($($ty:ty),+) => {$(impl ResizeGradient for $ty {
    #[inline(always)] fn zero()->Self {0.}
    #[inline(always)] fn add(a:Self,b:Self)->Self {a+b}
    #[inline(always)] fn part(g:Self,tx:f64,ty:f64,upper_x:bool,upper_y:bool)->Self {
        let tx=tx as Self;let ty=ty as Self;
        (if upper_y {ty} else {1.-ty})*(if upper_x {tx} else {1.-tx})*g
    }
})+};}
values!(f32, f64);

/// Validate scalar metadata and return the logical work count.
pub fn admit<T>(a: &ResizeBackwardArgs<T>) -> Result<u64, LaunchError> {
    if a.align_corners > 1 {
        return Err(LaunchError::InvalidWork("resize adjoint corner flag"));
    }
    if a.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if a.len != 0 && (a.input_size.contains(&0) || a.channels == 0) {
        return Err(LaunchError::InvalidWork("resize adjoint input shape"));
    }
    Ok(a.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(a: &ResizeBackwardArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(a)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: ResizeGradient, const BILINEAR: bool>(
    args: ResizeBackwardArgs<T>,
) -> Result<(), LaunchError>
where
    ResizeBackwardArgs<T>:
        clumsy_compute::Entry<crate::resize::Nearest> + clumsy_compute::Entry<crate::resize::Bilinear>,
{
    crate::admission::dispatch(
        args,
        if BILINEAR {
            <ResizeBackwardArgs<T> as clumsy_compute::Entry<crate::resize::Bilinear>>::KERNEL
        } else {
            <ResizeBackwardArgs<T> as clumsy_compute::Entry<crate::resize::Nearest>>::KERNEL
        },
        admit,
    )
}

/// # Safety
/// Corresponding PreparedResize2d validation holds, including integer nearest
/// products or F64 bilinear coordinate precision; all scalars/offsets fit usize.
/// Gradient covers the strided forward output; output covers len=N*C*Hin*Win
/// dense writable scalars disjoint from it. GPU scalar alignment, retained
/// owner/allocation completion lifetime and enqueue access guards are required.
/// GPU Y/Z axes are one. Empty input-gradient domains touch no pointer; empty
/// forward output yields initialized zero input gradients. Bilinear follows
/// the forward's working-type coordinates; zero-weight products are not masked.
#[inline(always)]
pub unsafe fn map<T: ResizeGradient, const BILINEAR: bool>(a: &impl ResizeBackwardArgsView<T>) {
    if a.len() == 0 {
        return;
    }
    let out = RawTensor::new(a.output(), Contiguous::new(a.len() as usize));
    if a.output_size().contains(&0) {
        out.fill(T::zero());
        return;
    }
    let input = a.input_size().map(|n| n as usize);
    let size = a
        .output_size()
        .map(|n| core::num::NonZeroUsize::new_unchecked(n as usize).get());
    let dense = Dense4::new_unchecked([a.channels() as usize, input[0], input[1]]);
    let [_, h, w] = dense.inner();
    let gs = Strides4::new(a.gradient_strides().map(|s| s as usize));
    let align = a.align_corners() != 0;
    let scales = if BILINEAR {
        [
            crate::resize::scale(h, size[0], align),
            crate::resize::scale(w, size[1], align),
        ]
    } else {
        [(0., 0.); 2]
    };
    fn first_false(mut end: usize, before: impl Fn(usize) -> bool) -> usize {
        let mut start = 0;
        while start < end {
            let mid = start + (end - start) / 2;
            if before(mid) {
                start = mid + 1;
            } else {
                end = mid;
            }
        }
        start
    }
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, iy, ix] = dense.unravel(index);
            let base = gs.offset([batch, channel, 0, 0]);
            let mut sum = T::zero();
            if BILINEAR && crate::resize::GPU && a.input_size() == a.output_size() {
                return a.gradient().get(base + gs.offset([0, 0, iy, ix]));
            }
            let window = |i, n, m, scale| {
                if !BILINEAR {
                    // floor(o*n/m) == i from ceil(i*m/n) up to the next boundary.
                    // Overflow means k*m exceeds the validated (m-1)*n: the boundary is m.
                    let boundary = |k: usize| k.checked_mul(m).map_or(m, |v| v.div_ceil(n));
                    return boundary(i)..boundary(i + 1);
                }
                // The rounded lower and upper coordinates are nondecreasing. Invert those,
                // not the real-valued scale, which can miss edges after forward rounding.
                let coord = |p| T::coordinate(p, n, m, align, scale);
                first_false(m, |p| coord(p).1 < i)..first_false(m, |p| coord(p).0 <= i)
            };
            let ys = window(iy, h, size[0], scales[0]);
            let xs = window(ix, w, size[1], scales[1]);
            for oy in ys {
                for ox in xs.clone() {
                    if BILINEAR {
                        let (y0, y1, ty) = T::coordinate(oy, h, size[0], align, scales[0]);
                        let (x0, x1, tx) = T::coordinate(ox, w, size[1], align, scales[1]);
                        if (iy != y0 && iy != y1) || (ix != x0 && ix != x1) {
                            continue;
                        }
                        let g = a.gradient().get(base + gs.offset([0, 0, oy, ox]));
                        for (y, upper_y) in [(y0, false), (y1, true)] {
                            if y == iy {
                                for (x, upper_x) in [(x0, false), (x1, true)] {
                                    if x == ix {
                                        sum = T::add(sum, T::part(g, tx, ty, upper_x, upper_y));
                                    }
                                }
                            }
                        }
                    } else {
                        sum = T::add(sum, a.gradient().get(base + gs.offset([0, 0, oy, ox])));
                    }
                }
            }
            sum
        },
    );
}
macro_rules! exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::resize::Nearest)]
    /// # Safety
    /// resize_backward::map's matching coordinate, address and completion contract.
    pub unsafe fn [<clumsy_nearest2d_backward_ $name>](args:ResizeBackwardArgs<$ty>) {map::<$ty,false>(&args);}
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::resize::Bilinear)]
    /// # Safety
    /// resize_backward::map's matching coordinate, address and completion contract.
    pub unsafe fn [<clumsy_bilinear2d_backward_ $name>](args:ResizeBackwardArgs<$ty>) {map::<$ty,true>(&args);}

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_nearest2d_backward_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_bilinear2d_backward_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>f32,f64=>f64);
