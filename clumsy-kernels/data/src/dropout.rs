//! Indexed Philox dropout. Apply and replay/backward use this same body; no mask
//! tensor or mutable device RNG. Logical samples use four words per counter.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    IeeeFloat,
    Scalar,
    Simd128,
    TypedKernel,
    execution,
    memory::{
        Global,
        Memory,
        MemoryInfo,
        MemoryValue,
        ReadWrite,
    },
    rng,
};
use core::ops::Mul;

#[cfg(not(clumsy_spirv))]
pub mod projected;

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DropoutArgs<T, C> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    #[shader_arg(full_width)]
    pub seed: u64,
    #[shader_arg(full_width)]
    pub stream: u64,
    #[shader_arg(full_width)]
    pub offset: u64,
    #[shader_arg(full_width)]
    pub cutoff: u64,
    pub scale: C,
}
pub trait DropoutKernel: Scalar {
    type Compute: Scalar;
    const KERNEL: TypedKernel<DropoutArgs<Self, Self::Compute>>;
}
#[clumsy_compute::kernel(plan)]
fn admit<T: DropoutKernel>(a: &DropoutArgs<T, T::Compute>) -> Result<u64, LaunchError> {
    if a.cutoff > 1u64 << 32 || a.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    rng::groups(a.offset, a.len, 4).ok_or(LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T: DropoutKernel>(a: &DropoutArgs<T, T::Compute>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit(a)?, 256, 4, context)
}
/// # Safety
/// Output covers len scalar elements, disjoint from the source. Unless cutoff
/// is 2^32, source covers len scalar elements. Logical offset+len-1 fits U64.
/// cutoff is at most 2^32, scale is the requested inverted-dropout multiplier.
/// A word below cutoff is discarded without reading its source, producing +0.
/// Narrow values multiply in F32 then round once; F64 uses F64 arithmetic.
#[inline(always)]
pub unsafe fn apply<T, C>(a: &impl DropoutArgsView<T, C>)
where
    T: MemoryValue + CastImpl<C>,
    C: IeeeFloat + MemoryValue + Mul<Output = C> + CastImpl<T>,
{
    replay(a, |i| i, |_, value| value);
}

// Only physical source addressing and publication differ for views and gradients.
// Counter position, cutoff and the contribution's rounding stay in logical order.
#[inline(always)]
unsafe fn replay<T, C>(a: &impl DropoutArgsView<T, C>, offset: impl Fn(usize) -> usize, publish: impl Fn(usize, T) -> T)
where
    T: MemoryValue + CastImpl<C>,
    C: IeeeFloat + MemoryValue + Mul<Output = C> + CastImpl<T>,
{
    let Some(count) = rng::groups(a.offset(), a.len(), 4) else {
        return;
    };
    if count == 0 {
        return;
    }
    let first = a.offset() / 4;
    let mut job = execution::global_id_x() as u64;
    let step = execution::global_size_x() as u64;
    let sample = #[inline(always)]
    |at: usize, word: u32| {
        let value = if word as u64 >= a.cutoff() {
            (a.source().get(offset(at)).conv::<C>() * a.scale()).conv::<T>()
        } else {
            C::ZERO.conv::<T>()
        };
        publish(at, value)
    };
    let bytes = size_of::<[T; 4]>();
    if matches!(bytes, 8 | 16 | 32)
        && a.offset().is_multiple_of(4)
        && a.len().is_multiple_of(4)
        && a.output().is_aligned_by(bytes.min(16))
    {
        while job < count {
            let index = first + job;
            let [w0, w1, w2, w3] = if a.cutoff() == 0 || a.cutoff() == 1u64 << 32 {
                [0; 4]
            } else {
                rng::block(a.seed(), a.stream(), index)
            };
            // Read retained scalars only; the packet combines already rounded outputs.
            let lane = #[inline(always)]
            |lane: usize, word: u32| sample(job as usize * 4 + lane, word);
            let values = [lane(0, w0), lane(1, w1), lane(2, w2), lane(3, w3)];
            let source = core::ptr::from_ref(&values).cast::<u8>();
            let destination = a.output().offset_elements(job as usize * 4);
            if bytes == 8 {
                destination.store_aligned(source.cast::<u64>().read_unaligned());
            } else {
                destination.store_aligned(source.cast::<Simd128<u64>>().read_unaligned());
                if bytes == 32 {
                    destination
                        .offset_bytes(16)
                        .store_aligned(source.add(16).cast::<Simd128<u64>>().read_unaligned());
                }
            }
            match job.checked_add(step) {
                Some(next) => job = next,
                None => break,
            }
        }
        return;
    }
    while job < count {
        let index = first + job;
        let base = index * 4;
        let [w0, w1, w2, w3] = if a.cutoff() == 0 || a.cutoff() == 1u64 << 32 {
            [0; 4]
        } else {
            rng::block(a.seed(), a.stream(), index)
        };
        // Fixed scalar lanes keep the indexed words out of local iterator storage.
        let lane = #[inline(always)]
        |lane: u64, word: u32| {
            if let Some(at) = base.checked_add(lane).and_then(|v| v.checked_sub(a.offset()))
                && at < a.len()
            {
                a.output().set(at as usize, sample(at as usize, word));
            }
        };
        lane(0, w0);
        lane(1, w1);
        lane(2, w2);
        lane(3, w3);
        match job.checked_add(step) {
            Some(next) => job = next,
            None => break,
        }
    }
}
macro_rules! exports {
    ($($name:ident=>$ty:ty,$compute:ty),+)=>{paste::paste! {$(
        #[clumsy_compute::kernel(launch=plan, admit=admit)]
        /// # Safety
        /// See apply's exclusive dense-source and logical-sample contract.
        pub unsafe fn [<clumsy_dropout_ $name>](a:DropoutArgs<$ty,$compute>) {apply(&a);}
        impl DropoutKernel for $ty {
            type Compute=$compute;
            const KERNEL:TypedKernel<DropoutArgs<Self,Self::Compute>>=[<clumsy_dropout_ $name>]::TYPED;
        }
    )+}};
}
exports!(f32=>f32,f32,f64=>f64,f64,f16=>clumsy_compute::F16,f32,bf16=>clumsy_compute::BF16,f32);
