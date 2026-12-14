//! Joint decimal coefficient traversal. Each input owns one bounded scratch
//! region and writes degree-major output planes; the numerical body is shared.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BigDecimal,
    DecimalCoefficientScratch,
    TypedKernel,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct PrefixArgs<T> {
    pub input: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub scratch: Global<u8, ReadWrite>,
    pub len: u64,
    pub first: u32,
    pub end: u32,
    pub deflated: u32,
}
impl<T> Copy for PrefixArgs<T> {}
impl<T> Clone for PrefixArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
pub trait PrefixKernel: MemoryValue {
    const LOG_GAMMA: TypedKernel<PrefixArgs<Self>>;
    const ZETA: TypedKernel<PrefixArgs<Self>>;
    const SCRATCH_PER_DEGREE: usize;
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &PrefixArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(args.len, 32, 1, context)
}
macro_rules! registered {($n:literal,$_e:literal,$_c:literal,$a:literal,$tag:ident)=>{paste::paste! {
    #[inline(always)]
    unsafe fn [<map_ $tag>](args:&PrefixArgs<BigDecimal<$n>>,zeta:bool) {
        assert!(args.first<=args.end && args.end<=128 && args.deflated<=1,"invalid decimal coefficient prefix");
        let len=args.len as usize;let span=args.end as usize+1;
        let mut at=clumsy_compute::execution::global_id_x();let step=clumsy_compute::execution::global_size_x();
        while at<len {
            let input=args.input.get(at);
            let scratch=args.scratch.cast::<DecimalCoefficientScratch<$a>>().offset_elements(at*span);
            let output=args.output.offset_elements(at);let context=BigDecimal::<$n>::default_context();
            let result=if zeta {input.zeta_coefficients_into(args.first,args.end,args.deflated!=0,&context,output,len,scratch)}
                else {input.log_gamma_coefficients_into(args.first,args.end,&context,output,len,scratch)};
            result.expect("decimal coefficient prefix failed");at+=step;
        }
    }
    #[clumsy_compute::kernel(launch=plan,selection=[<clumsy_log_gamma_coefficient_ $tag>])]
    /// # Safety
    /// Input has len initialized values; output has len*(end-first+1) values.
    /// Scratch has len*(end+1) exclusive DecimalCoefficientScratch entries.
    /// All extents fit usize; input/output/scratch are disjoint. Unit Y/Z launch.
    pub unsafe fn [<clumsy_log_gamma_prefix_ $tag>](args:PrefixArgs<BigDecimal<$n>>) {[<map_ $tag>](&args,false);}
    #[clumsy_compute::kernel(launch=plan,selection=[<clumsy_zeta_coefficient_ $tag>])]
    /// # Safety
    /// The log-gamma prefix entry's extent, storage and launch contract applies.
    pub unsafe fn [<clumsy_zeta_prefix_ $tag>](args:PrefixArgs<BigDecimal<$n>>) {[<map_ $tag>](&args,true);}
    impl PrefixKernel for BigDecimal<$n> {
        const LOG_GAMMA:TypedKernel<PrefixArgs<Self>>=[<clumsy_log_gamma_prefix_ $tag>]::TYPED;
        const ZETA:TypedKernel<PrefixArgs<Self>>=[<clumsy_zeta_prefix_ $tag>]::TYPED;
        const SCRATCH_PER_DEGREE:usize=core::mem::size_of::<DecimalCoefficientScratch<$a>>();
    }
}};}
clumsy_compute::registered_decimal_widths!(registered);
