//! Native AMD entry wrappers for the shared CPU/GPU width fixtures.
#![no_std]
#![feature(abi_gpu_kernel, core_intrinsics, gpu_intrinsics, stmt_expr_attributes)]
#![allow(internal_features, unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    workgroup::WorkgroupValue,
    execution as e,
    memory::{
        Global,
        LaunchShared,
    },
    subgroup::{
        ShuffleValue,
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};
#[path = "../clumsy-compute/tests/common/subgroup_width.rs"]
mod algorithm;
#[path = "cooperative-bigint.rs"]
mod bigint_product;
#[path = "../clumsy-compute/tests/common/byte_splat.rs"]
mod byte_splat;
#[cfg(feature = "bigdecimal")]
#[path = "cooperative-decimal.rs"]
mod decimal;
#[path = "../clumsy-compute/tests/common/staged_copy.rs"]
mod staged_copy;
#[cfg(feature = "bigdecimal")]
decimal::entries!("gpu-kernel", clumsy_compute::subgroup::DEFAULT_LANES);
#[path = "cooperative-shared-amdgpu.rs"]
mod shared;
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    clumsy_compute::kernel_panic("AMD cooperative fixture panic")
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn splat_bytes(input: *const u8, out: *mut u8, count: u32) {
    byte_splat::run(input, out, count);
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn default_width(out: *mut u64) {
    algorithm::default_width(Global::new_mut(out));
}

macro_rules! specialize {
 ($n:literal; $($s:literal),+) => {
    const _:()=assert!(size_of::<SubgroupValue<u64,$n>>()<=16);
    const _:()=assert!(size_of::<WorkgroupValue<SubgroupValue<u64,$n>,3,$n>>()==size_of::<SubgroupValue<u64,$n>>());
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_native_width(out:*mut u32) {out.write($n);}
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_mul_word(a:*const u32,out:*mut u32,high:*mut u32,n:usize,stored:usize,m:u32) {
        bigint_product::product::<$n>(a,out,high,n,stored,m);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_mul_word_chain(a:*mut u32,b:*mut u32,high:*mut u32,n:usize,stride:usize,count:usize,steps:u32,m:u32) {
        bigint_product::chain::<true,$n>(a,b,high,n,stride,count,steps,m);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_mul_word_scalar_chain(a:*mut u32,b:*mut u32,high:*mut u32,n:usize,stride:usize,count:usize,steps:u32,m:u32) {
        bigint_product::chain::<false,$n>(a,b,high,n,stride,count,steps,m);
    }
    #[inline(always)]
    unsafe fn exchange<T:ShuffleValue>(input:*const u64,operands:*const u32,out:*mut u64,executing:u64,mode:u32,subgroup:u32) {
        let executing=Width::<$n>::mask_from_bits(executing);
        match subgroup {$($s=>algorithm::exchange::<T,$n,$s>(Global::new(input),Global::new(operands),Global::new_mut(out),executing,mode),)+_=>panic!("invalid fixture subgroup")}
    }
    #[inline(always)]
    unsafe fn groups<T:ShuffleValue>(keys:*const u64,input:*const i32,predicates:u64,out:*mut u64,executing:u64) {
        algorithm::groups::<T,$n,$n>(Global::new(keys),Global::new(input),predicates,Global::new_mut(out),Width::<$n>::mask_from_bits(executing));
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn unsigned(input:*const u32,masks:*const u64,out:*mut u32,executing:u64) {
        algorithm::unsigned::<$n>(Global::new(input),Global::new(masks),Global::new_mut(out),Width::<$n>::mask_from_bits(executing));
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_add(a:*const u32,b:*const u32,out:*mut u32,flag:*mut u32,n:usize) {
        use clumsy_compute::big_integer::{UnsignedView,add_into};
        add_into::<$n>(&UnsignedView::new(Global::from(a),n),&UnsignedView::new(Global::from(b),n),
            &UnsignedView::new(Global::from(out),n)).write_lane(flag,0);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_sub(a:*const u32,b:*const u32,out:*mut u32,flag:*mut u32,n:usize) {
        use clumsy_compute::big_integer::{UnsignedView,sub_into};
        sub_into::<$n>(&UnsignedView::new(Global::from(a),n),&UnsignedView::new(Global::from(b),n),
            &UnsignedView::new(Global::from(out),n)).write_lane(flag,0);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn bigint_compare(a:*const u32,b:*const u32,out:*mut i32,n:usize) {
        use clumsy_compute::big_integer::{UnsignedView,compare};
        compare::<$n>(&UnsignedView::new(Global::from(a),n),&UnsignedView::new(Global::from(b),n))
            .map(|order|order as i32).write_lane(out,0);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn filtered(out:*mut u32,executing:u64,predicates:u64) {
        algorithm::filtered::<$n>(Global::new_mut(out),Width::<$n>::mask_from_bits(executing),predicates);
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn handoff_global(memory:*mut u32,masks:*const u64,out:*mut u32,executing:u64) {
        algorithm::handoff::<$n>(Global::new_mut(memory),Global::new(masks),Global::new_mut(out),Width::<$n>::mask_from_bits(executing));
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn handoff_lds(_memory:*mut u32,masks:*const u64,out:*mut u32,executing:u64) {
        let memory=LaunchShared::<u32>::first($n).view();
        algorithm::handoff::<$n>(memory,Global::new(masks),Global::new_mut(out),Width::<$n>::mask_from_bits(executing));
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn phases_global(memory:*mut u32,out:*mut u32) {algorithm::phases::<$n>(Global::new_mut(memory),Global::new_mut(out));}
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn phases_lds(_memory:*mut u32,out:*mut u32) {
        algorithm::phases::<$n>(LaunchShared::<u32>::first(3*$n).view(),Global::new_mut(out));
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "gpu-kernel" fn geometry(out:*mut u32) {
        let linear=(e::local_id_x()+e::workgroup_size_x()*(e::local_id_y()+e::workgroup_size_y()*e::local_id_z())) as usize;
        let _=WorkgroupValue::<_,3,$n>::from_fn(#[inline(always)] |w|SubgroupValue::<_, $n>::lanes().for_each(|l,_|{
            out.add(linear*4).write(linear as u32);out.add(linear*4+1).write(w);
            out.add(linear*4+2).write(l);out.add(linear*4+3).write(clumsy_compute::subgroup::native_width());
        }));
    }
 };
}
#[cfg(not(feature = "wave64"))]
specialize!(32;1,2,4,8,16,32);
#[cfg(feature = "wave64")]
specialize!(64;1,2,4,8,16,32,64);
macro_rules! entries {
    ($exchange:ident,$groups:ident,$t:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $exchange(
            input: *const u64,
            operands: *const u32,
            out: *mut u64,
            executing: u64,
            mode: u32,
            subgroup: u32,
        ) {
            exchange::<$t>(input, operands, out, executing, mode, subgroup);
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $groups(
            keys: *const u64,
            input: *const i32,
            predicates: u64,
            out: *mut u64,
            executing: u64,
        ) {
            groups::<$t>(keys, input, predicates, out, executing);
        }
    };
}
entries!(exchange_i8, groups_i8, i8);
entries!(exchange_u64, groups_u64, u64);
entries!(exchange_f32, groups_f32, f32);
entries!(exchange_f64, groups_f64, f64);
