//! Serial full-window pooling. One independent job per dense NCHW output.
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
        MemoryValue,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Pool2dArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub output_size: [u64; 2],
    pub channels: u64,
    pub kernel: [u64; 2],
    pub stride: [u64; 2],
    pub source_strides: [u64; 4],
    /// Only `WithWinners` writes this dense byte per output window.
    pub winners: Global<u8, ReadWrite>,
}
/// Ordered sum/mean; maximum stores original values, keeping first ties and last NaNs.
pub trait PoolValue: MemoryValue {
    type Sum: Copy;
    fn zero() -> Self::Sum;
    fn add(sum: Self::Sum, value: Self) -> Self::Sum;
    fn average(sum: Self::Sum, count: u64) -> Self;
    fn better(self, current: Self) -> bool;
}
macro_rules! floats {($($ty:ty),+) => {$(impl PoolValue for $ty {
    type Sum=Self;
    #[inline(always)] fn zero()->Self {0.}
    #[inline(always)] fn add(sum:Self,value:Self)->Self {sum+value}
    #[inline(always)] fn average(sum:Self,count:u64)->Self {sum/count as Self}
    #[inline(always)] fn better(self,current:Self)->bool {self>current || self.is_nan()}
})+};}
floats!(f32, f64);
macro_rules! narrow {($($ty:ty),+) => {$(impl PoolValue for $ty {
    type Sum=f32;
    #[inline(always)] fn zero()->f32 {0.}
    #[inline(always)] fn add(sum:f32,value:Self)->f32 {sum+value.to_f32()}
    #[inline(always)] fn average(sum:f32,count:u64)->Self {Self::from_f32(sum/count as f32)}
    #[inline(always)] fn better(self,current:Self)->bool {let a=self.to_f32();let b=current.to_f32();a>b || a.is_nan()}
})+};}
narrow!(clumsy_compute::F16, clumsy_compute::BF16);
// Unsigned sums accumulate in a 32-bit register. A window of up to 16,843,009
// U8 or 65,537 U16 elements cannot wrap it; U32 wraps at its stored width.
macro_rules! unsigned {($($ty:ty),+) => {$(impl PoolValue for $ty {
    type Sum=u32;
    #[inline(always)] fn zero()->u32 {0}
    #[inline(always)] fn add(sum:u32,value:Self)->u32 {sum.wrapping_add(u32::from(value))}
    #[inline(always)] fn average(sum:u32,count:u64)->Self {(u64::from(sum)/count) as Self}
    #[inline(always)] fn better(self,current:Self)->bool {self>current}
})+};}
unsigned!(u8, u16, u32);
impl PoolValue for i64 {
    type Sum = Self;
    #[inline(always)]
    fn zero() -> Self {
        0
    }
    #[inline(always)]
    fn add(sum: Self, value: Self) -> Self {
        sum.wrapping_add(value)
    }
    #[inline(always)]
    fn average(sum: Self, count: u64) -> Self {
        let magnitude = (sum.unsigned_abs() / count) as i64;
        if sum < 0 { magnitude.wrapping_neg() } else { magnitude }
    }
    #[inline(always)]
    fn better(self, current: Self) -> bool {
        self > current
    }
}
/// Select average pooling for a pooling packet.
pub struct Average;
/// Select maximum pooling for a pooling packet.
pub struct Maximum;
/// Maximum pooling with one saved row-major offset within each window.
pub struct WithWinners;

/// Whether a row-major window-relative offset fits in one byte.
pub fn byte_winners(kernel: [u64; 2]) -> bool {
    matches!(kernel[0].checked_mul(kernel[1]), Some(1..=256))
}
/// Validate scalar metadata and return the logical work count.
pub fn admit<T>(args: &Pool2dArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window(args.kernel, args.stride, [1; 2]) {
        return Err(LaunchError::InvalidWork("pool windows and strides must be positive"));
    }
    args.kernel[0]
        .checked_mul(args.kernel[1])
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0 && (args.output_size.contains(&0) || args.channels == 0) {
        return Err(LaunchError::InvalidWork(
            "nonempty pooling needs positive output extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &Pool2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(args)?, context)
}

pub fn winners_admit<T>(args: &Pool2dArgs<T>) -> Result<u64, LaunchError> {
    let len = admit(args)?;
    if !byte_winners(args.kernel) {
        return Err(LaunchError::InvalidWork("pooling winner exceeds byte range"));
    }
    Ok(len)
}
#[clumsy_compute::kernel(plan)]
pub fn winners_plan<T>(args: &Pool2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(winners_admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: PoolValue, const MAX: bool>(args: Pool2dArgs<T>) -> Result<(), LaunchError>
where
    Pool2dArgs<T>: clumsy_compute::Entry<Average> + clumsy_compute::Entry<Maximum>,
{
    crate::admission::dispatch(
        args,
        if MAX {
            <Pool2dArgs<T> as clumsy_compute::Entry<Maximum>>::KERNEL
        } else {
            <Pool2dArgs<T> as clumsy_compute::Entry<Average>>::KERNEL
        },
        admit,
    )
}

/// The primal, tangent and adjoint must break ties and select NaNs identically.
#[inline(always)]
pub(crate) unsafe fn winner<T: PoolValue>(
    source: impl Memory<T>,
    base: usize,
    ss: Strides4,
    k: [usize; 2],
) -> (T, [usize; 2]) {
    let mut best = source.get(base);
    let mut at = [0, 0];
    for ky in 0..k[0] {
        for kx in usize::from(ky == 0)..k[1] {
            let value = source.get(base + ss.offset([0, 0, ky, kx]));
            if value.better(best) {
                best = value;
                at = [ky, kx];
            }
        }
    }
    (best, at)
}

/// # Safety
/// PreparedPool2d's checked full-window shape/stride contract holds and fits usize.
/// Source covers all selected NCHW elements; output has len=N*C*Hout*Wout disjoint,
/// exclusive writable elements. GPU pointers have T's scalar alignment; CPU may
/// use unaligned Memory access. Keep allocations/native owners through completion,
/// access guards through submission. GPU Y/Z axes are one. Empty output touches
/// no pointer. Kernel dimensions and strides are positive, kernel area fits u64.
/// SAVE also requires area ≤256 and len exclusive writable winner bytes,
/// disjoint from source and output.
#[inline(always)]
pub unsafe fn map<T: PoolValue, const MAXIMUM: bool, const SAVE: bool>(args: &impl Pool2dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let size = args.output_size();
    let dense = Dense4::new_unchecked([args.channels() as usize, size[0] as usize, size[1] as usize]);
    // Each loop has at least one iteration at the target's index width,
    // not merely a nonzero product in the 64-bit packet.
    let k = args
        .kernel()
        .map(|n| core::num::NonZeroUsize::new_unchecked(n as usize).get());
    let stride = args.stride();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let count = core::num::NonZeroU64::new_unchecked(k[0] as u64 * k[1] as u64).get();
    let out = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, y, x] = dense.unravel(index);
            let base = ss.offset([batch, channel, y * stride[0] as usize, x * stride[1] as usize]);
            if MAXIMUM {
                let (value, [ky, kx]) = winner(args.source(), base, ss, k);
                if SAVE {
                    args.winners().set(index, (ky * k[1] + kx) as u8);
                }
                return value;
            }
            let mut sum = T::zero();
            for ky in 0..k[0] {
                for kx in 0..k[1] {
                    let value = args.source().get(base + ss.offset([0, 0, ky, kx]));
                    sum = T::add(sum, value);
                }
            }
            T::average(sum, count)
        },
    );
}

macro_rules! tracked {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=winners_plan, admit=winners_admit, entry = crate::pool::WithWinners)]
    /// # Safety
    /// `map`'s full-window, memory and saved byte contracts hold.
    pub unsafe fn [<clumsy_max_pool2d_with_winners_ $name>](args:Pool2dArgs<$ty>) {map::<$ty,true,true>(&args);}
)+
    #[cfg(test)]
    fn tracked_capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(rows.push(crate::capabilities::entry([<clumsy_max_pool2d_with_winners_ $name>]::TYPED));)+
    }
}};}
tracked!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16);
macro_rules! exports {($($name:ident=>$ty:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Average)]
    /// # Safety
    /// Arguments satisfy pool::map's checked full-window and memory contract.
    pub unsafe fn [<clumsy_avg_pool2d_ $name>](args:Pool2dArgs<$ty>) {map::<$ty,false,false>(&args);}
    #[clumsy_compute::kernel(launch=plan, admit=admit, entry = crate::pool::Maximum)]
    /// # Safety
    /// Arguments satisfy pool::map's checked full-window and memory contract.
    pub unsafe fn [<clumsy_max_pool2d_ $name>](args:Pool2dArgs<$ty>) {map::<$ty,true,false>(&args);}

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        tracked_capabilities(rows);
        $(
        rows.push(crate::capabilities::entry([<clumsy_avg_pool2d_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_max_pool2d_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>f32,f64=>f64,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16,u8=>u8,u16=>u16,u32=>u32,i64=>i64);
