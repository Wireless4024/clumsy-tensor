//! The same body runs as the CPU reference and a native CUDA/HIP entry.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#![cfg_attr(target_arch = "amdgpu", feature(abi_gpu_kernel))]
#![cfg_attr(target_arch = "amdgpu", allow(improper_gpu_kernel_arg))]
clumsy_compute::device_runtime!();
extern crate alloc;
mod allocation;
use clumsy_compute::{
    execution,
    launch::{
        LaunchContext,
        LaunchPlan,
        PlanResult,
    },
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args {
    pub values: Global<u32, ReadWrite>,
    pub len: u64,
}
pub fn plan(args: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(args.len, 64, 4, context)
}
#[clumsy_compute::kernel(launch=plan)]
/// # Safety
/// values addresses len initialized writable u32 values on the selected owner.
pub unsafe fn external_add(args: Args) {
    let values = args.values();
    let len = args.len() as usize;
    let mut i = execution::global_id_x();
    let stride = execution::global_size_x();
    while i < len {
        let input = unsafe { values.get(i) };
        for _ in 0..8 {
            allocation::check(input);
        }
        unsafe {
            values.set(i, input + 7);
        }
        i += stride;
    }
}

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct RowArgs<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub row_stride: u64,
    pub col_stride: u64,
    pub gain: T,
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct RowBackwardArgs<T> {
    pub source: Global<T>,
    pub gradient: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub row_stride: u64,
    pub col_stride: u64,
    pub gradient_stride: u64,
    pub gain: T,
    pub add: u32,
}
pub fn row_plan<T>(a: &RowArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(a.rows, 64, 4, context)
}
pub fn row_backward_plan<T>(a: &RowBackwardArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let n = a
        .rows
        .checked_mul(a.cols)
        .ok_or(clumsy_compute::launch::LaunchError::ArithmeticOverflow)?;
    LaunchPlan::linear(n, 64, 4, context)
}
macro_rules! rows {
    ($ty:ty,$forward:ident,$backward:ident) => {
        #[clumsy_compute::kernel(launch=row_plan)]
        /// # Safety
        /// source addresses the strided rows/cols, output has rows disjoint values.
        /// Nonempty rows with zero columns write zero without reading source.
        pub unsafe fn $forward(a: RowArgs<$ty>) {
            let (rows, cols) = (a.rows() as usize, a.cols() as usize);
            let (row_stride, col_stride) = (a.row_stride() as usize, a.col_stride() as usize);
            let mut row = execution::global_id_x();
            let step = execution::global_size_x();
            while row < rows {
                let mut sum = 0 as $ty;
                for col in 0..cols {
                    let x = unsafe { a.source().get(row * row_stride + col * col_stride) };
                    sum += x * x;
                }
                unsafe {
                    a.output().set(row, sum * a.gain());
                }
                row += step;
            }
        }
        #[clumsy_compute::kernel(launch=row_backward_plan)]
        /// # Safety
        /// Strided source and gradient cover their domains; output is dense
        /// rows*cols and disjoint. add=1 requires initialized output values.
        pub unsafe fn $backward(a: RowBackwardArgs<$ty>) {
            let cols = a.cols() as usize;
            let (row_stride, col_stride) = (a.row_stride() as usize, a.col_stride() as usize);
            let gradient_stride = a.gradient_stride() as usize;
            let n = a.rows() as usize * cols;
            let mut i = execution::global_id_x();
            let step = execution::global_size_x();
            while i < n {
                let row = i / cols;
                let col = i % cols;
                let x = unsafe { a.source().get(row * row_stride + col * col_stride) };
                let g = unsafe { a.gradient().get(row * gradient_stride) };
                let value = ((2 as $ty) * a.gain() * x) * g;
                let out = a.output();
                unsafe {
                    out.set(i, if a.add() == 0 { value } else { out.get(i) + value });
                }
                i += step;
            }
        }
    };
}
rows!(f32, external_rows_f32, external_rows_backward_f32);
rows!(f64, external_rows_f64, external_rows_backward_f64);

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct ScratchArgs {
    pub source: Global<u32>,
    pub output: Global<u32, ReadWrite>,
    pub scratch: Global<u32, ReadWrite>,
    pub len: u64,
}
pub fn scratch_plan(a: &ScratchArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(a.len, 64, 4, context)
}
#[clumsy_compute::kernel(launch=scratch_plan)]
/// # Safety
/// Disjoint source/output/scratch each cover len values. Each thread reads only
/// its own initialized scratch value; no cross-thread barrier is needed.
pub unsafe fn external_scratch(a: ScratchArgs) {
    let len = a.len() as usize;
    let mut i = execution::global_id_x();
    let step = execution::global_size_x();
    while i < len {
        let scratch = a.scratch();
        unsafe {
            scratch.set(i, a.source().get(i) + 3);
            a.output().set(i, scratch.get(i));
        }
        i += step;
    }
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct DecodeArgs {
    pub source: Global<clumsy_compute::encoding::Q8_0>,
    pub output: Global<f32, ReadWrite>,
    pub offset: u64,
    pub len: u64,
}
pub fn decode_plan(a: &DecodeArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(a.len, 64, 4, context)
}
#[clumsy_compute::kernel(launch=decode_plan)]
/// # Safety
/// source covers the logical offset/len in valid Q8_0 blocks; output is disjoint.
pub unsafe fn external_decode(a: DecodeArgs) {
    use clumsy_compute::encoding::{
        Decode,
        Q8_0,
        empty,
    };
    let (offset, len) = (a.offset() as usize, a.len() as usize);
    let mut i = execution::global_id_x();
    let step = execution::global_size_x();
    while i < len {
        let at = offset + i;
        let value = unsafe {
            let block = a.source().offset_elements(at / 32);
            let scale = <Q8_0 as Decode<f32>>::prepare_group(&block, &empty(), 0);
            <Q8_0 as Decode<f32>>::read_memory(&block, &empty(), &scale, at % 32)
        };
        unsafe {
            a.output().set(i, value);
        }
        i += step;
    }
}
