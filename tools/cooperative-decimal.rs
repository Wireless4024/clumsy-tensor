//! Native qualification uses the public memory entries with identical external
//! workspaces. Each scalar thread or complete native group owns one decimal.
use clumsy_compute::{
    BigDecimal,
    DecimalScale,
    DecimalScratch,
    MathContext,
    RoundingMode,
    execution,
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Parameters {
    pub operation: u32,
    pub precision: u32,
    pub rounding: u32,
    pub reserved: u32,
    pub scale: i64,
}
#[inline(always)]
pub unsafe fn run<
    const COOPERATIVE: bool,
    const GROUPED: bool,
    const LANES: usize,
    const N: usize,
    S: DecimalScale + TryFrom<i64>,
>(
    lhs: *const BigDecimal<N, S>,
    rhs: *const BigDecimal<N, S>,
    out: *mut BigDecimal<N, S>,
    scratch: *mut DecimalScratch<N>,
    status: *mut u32,
    parameters: *const Parameters,
    count: usize,
) where
    Width<LANES>: SubgroupWidth,
{
    let thread = execution::global_id_x();
    let index = thread / if COOPERATIVE || GROUPED { LANES } else { 1 };
    if index >= count {
        return;
    }
    // A scalar owner with the cooperative launch geometry isolates numerical
    // collaboration from the benefit of distributing work over more groups.
    if GROUPED && !COOPERATIVE && thread % LANES != 0 {
        return;
    }
    let p = unsafe { parameters.add(index).read() };
    let rounding = match p.rounding {
        0 => RoundingMode::HalfEven,
        1 => RoundingMode::HalfUp,
        2 => RoundingMode::HalfDown,
        3 => RoundingMode::TowardZero,
        4 => RoundingMode::AwayFromZero,
        5 => RoundingMode::TowardPositive,
        6 => RoundingMode::TowardNegative,
        7 => RoundingMode::Unnecessary,
        _ => panic!("fixture rounding"),
    };
    let a = unsafe { lhs.add(index) };
    let b = unsafe { rhs.add(index) };
    let out = unsafe { out.add(index) };
    let scratch = unsafe { scratch.add(index) };
    macro_rules! binary {
        ($exact:ident,$rounded:ident,$cooperative_exact:ident,$cooperative_rounded:ident) => {
            if p.precision == 0 {
                if COOPERATIVE {
                    unsafe { BigDecimal::$cooperative_exact::<LANES, 0, _>(a, b, out, scratch) }
                } else {
                    unsafe { BigDecimal::$exact(a, b, out, scratch) }
                }
            } else {
                let context = MathContext::new(p.precision, rounding).unwrap();
                if COOPERATIVE {
                    unsafe { BigDecimal::$cooperative_rounded::<LANES, 0, _>(a, b, out, scratch, &context) }
                } else {
                    unsafe { BigDecimal::$rounded(a, b, out, scratch, &context) }
                }
            }
        };
    }
    let result = match p.operation {
        0 => binary!(
            exact_add_into,
            add_with_context_into,
            exact_add_cooperative_into,
            add_with_context_cooperative_into
        ),
        1 => binary!(
            exact_sub_into,
            sub_with_context_into,
            exact_sub_cooperative_into,
            sub_with_context_cooperative_into
        ),
        2 => binary!(
            exact_mul_into,
            mul_with_context_into,
            exact_mul_cooperative_into,
            mul_with_context_cooperative_into
        ),
        3 => {
            let scale = S::try_from(p.scale).ok().expect("fixture scale");
            if COOPERATIVE {
                unsafe { BigDecimal::rescale_cooperative_into::<LANES, 0, _>(a, scale, rounding, out, scratch) }
            } else {
                unsafe { BigDecimal::rescale_into(a, scale, rounding, out, scratch) }
            }
        }
        _ => panic!("fixture operation"),
    };
    let code = match result {
        Ok(()) => 0,
        Err(error) => u32::from(error.code()),
    };
    if !status.is_null() {
        if COOPERATIVE {
            SubgroupValue::<u32, LANES>::lanes().for_each(
                #[inline(always)]
                |lane, _| unsafe {
                    status.add(index * LANES + lane as usize).write(code);
                },
            );
        } else {
            unsafe {
                status.add(index * LANES).write(code);
            }
        }
    }
}

macro_rules! entries {($abi:literal,$lanes:expr) => {
    macro_rules! one {($name:ident,$cooperative:literal,$grouped:literal,$n:literal,$scale:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $name(lhs:*const clumsy_compute::BigDecimal<$n,$scale>,
            rhs:*const clumsy_compute::BigDecimal<$n,$scale>,out:*mut clumsy_compute::BigDecimal<$n,$scale>,
            scratch:*mut clumsy_compute::DecimalScratch<$n>,status:*mut u32,
            parameters:*const crate::decimal::Parameters,count:usize) {
            unsafe {crate::decimal::run::<$cooperative,$grouped,{$lanes},$n,$scale>(lhs,rhs,out,scratch,status,parameters,count);}
        }
    };}
    one!(decimal_scalar_3,false,false,3,i32);one!(decimal_cooperative_3,true,true,3,i32);one!(decimal_grouped_3,false,true,3,i32);
    one!(decimal_scalar_15,false,false,15,i32);one!(decimal_cooperative_15,true,true,15,i32);one!(decimal_grouped_15,false,true,15,i32);
    one!(decimal_scalar_33,false,false,33,i64);one!(decimal_cooperative_33,true,true,33,i64);one!(decimal_grouped_33,false,true,33,i64);
};}
pub(crate) use entries;
