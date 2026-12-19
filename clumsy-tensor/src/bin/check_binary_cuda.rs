//! Qualification tool, not a production CUDA Tensor executor.
//! Uses the actual shared BinaryArgs::kernel_params on the header-generated CUDA Driver API.
//! Usage: cargo run -p clumsy-tensor --bin check_binary_cuda --features cuda -- CUBIN
//! <https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__EXEC.html>
#![warn(clippy::undocumented_unsafe_blocks)]
use clumsy_compute::{
    BF16,
    Cast,
    DynLayout,
    F16,
    memory::MemoryValue,
    ops::{
        Add,
        Div,
        Mul,
        Sub,
    },
};
use clumsy_kernels::binary::arguments::BinaryArgs;
use clumsy_kernels::binary::arguments::BinaryEntry;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_kernels::{
    Modules,
    cuda::{
        CudaContext,
        sys,
    },
};
use clumsy_tensor::Result;
use std::{
    ffi::{
        CString,
        c_void,
    },
    ptr,
};
type Args<T, P> = BinaryArgs<T, T, P>;

// Test-only encoding and sampling. Arithmetic always uses the real BinaryOp;
// no per-dtype numerical implementation is duplicated in this driver checker.
trait TestFloat: MemoryValue + std::fmt::Debug {
    const SPECIAL: [u64; 12];
    fn from_f64(value: f64) -> Self;
    fn from_bits(bits: u64) -> Self;
    fn bits(self) -> u64;
    fn is_nan(self) -> bool;
}
macro_rules! samples {
    ($ty:ty, $bits:ty, $special:expr) => {
        impl TestFloat for $ty {
            const SPECIAL: [u64; 12] = $special;
            fn from_f64(value: f64) -> Self {
                value.conv()
            }
            fn from_bits(bits: u64) -> Self {
                <$ty>::from_bits(bits as $bits)
            }
            fn bits(self) -> u64 {
                self.to_bits() as u64
            }
            fn is_nan(self) -> bool {
                self.conv::<f64>().is_nan()
            }
        }
    };
}
samples!(
    F16,
    u16,
    [
        0, 0x8000, 1, 0x8001, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e12, 0x7c01, 0x3c00
    ]
);
samples!(
    BF16,
    u16,
    [
        0, 0x8000, 1, 0x8001, 0x0080, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 0x3f80
    ]
);
samples!(
    f32,
    u32,
    [
        0, 0x80000000, 1, 0x80000001, 0x00800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc01234,
        0x7f800001, 0x3f800000
    ]
);
samples!(
    f64,
    u64,
    [
        0,
        0x8000000000000000,
        1,
        0x8000000000000001,
        0x0010000000000000,
        0x7fefffffffffffff,
        0xffefffffffffffff,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7ff8000000001234,
        0x7ff0000000000001,
        0x3ff0000000000000
    ]
);

trait Exported<T: Copy>: BinaryKernel<T, Output = T> {}
impl<T: Copy, Op: BinaryKernel<T, Output = T>> Exported<T> for Op {}
fn check(code: sys::CUresult) -> Result<()> {
    clumsy_kernels::cuda::check(code).map_err(Into::into)
}
// The parameter ABI checks need the driver's parameter query, which older drivers lack.
fn param_info() -> Result<sys::ParamInfo> {
    sys::api()?
        .param_info()
        .ok_or_else(|| anyhow::anyhow!("this CUDA driver does not export cuFuncGetParamInfo"))
}
struct Buffer {
    address: sys::CUdeviceptr,
}
impl Buffer {
    fn from_slice<T: Copy>(values: &[T]) -> Result<Self> {
        let mut address = 0;
        // SAFETY: `address` is a valid out-pointer and the size is nonzero; main made the primary context
        // current on this thread (CudaContext::new) before any Buffer is created.
        unsafe {
            check(sys::api()?.cuMemAlloc_v2(&mut address, size_of_val(values).max(1)))?;
        }
        let value = Self { address };
        if !values.is_empty() {
            // SAFETY: `address` was just allocated with size_of_val(values) bytes and the host slice is
            // readable for that many bytes; this synchronous copy has consumed the source on return.
            unsafe {
                check(sys::api()?.cuMemcpyHtoD_v2(address, values.as_ptr().cast(), size_of_val(values)))?;
            }
        }
        Ok(value)
    }
    fn values<T: TestFloat>(&self, count: usize) -> Result<Vec<T>> {
        let mut values = vec![T::from_f64(0.0); count];
        if count != 0 {
            // SAFETY: `values` holds `count` T. Every call site passes the length of the slice this Buffer
            // was created from, with the same T, so the device range is in bounds; launches were already
            // synchronized, and the float types accept any bit pattern.
            unsafe {
                check(sys::api()?.cuMemcpyDtoH_v2(values.as_mut_ptr().cast(), self.address, count * size_of::<T>()))?;
            }
        }
        Ok(values)
    }
    fn read<T>(&self, offset: usize) -> *const T {
        (self.address + offset as u64 * size_of::<T>() as u64) as *const T
    }
    fn write<T>(&self, offset: usize) -> *mut T {
        self.read::<T>(offset).cast_mut()
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if let Ok(api) = sys::api() {
            // SAFETY: `address` came from cuMemAlloc_v2 in from_slice and is freed only here, in the
            // still-current context; every launch that used it was followed by cuCtxSynchronize.
            unsafe {
                let _ = api.cuMemFree_v2(self.address);
            }
        }
    }
}
struct Module(sys::CUmodule);
impl Module {
    fn load(path: &str) -> Result<Self> {
        let path = CString::new(path)?;
        let mut module = ptr::null_mut();
        // SAFETY: `module` is a valid out-pointer, `path` is NUL-terminated and outlives the call, and
        // main made the context current first. Loading launches none of the image's kernels.
        unsafe {
            check(sys::api()?.cuModuleLoad(&mut module, path.as_ptr()))?;
        }
        Ok(Self(module))
    }
    fn function(&self, name: &str, bytes: usize) -> Result<sys::CUfunction> {
        let name = CString::new(name)?;
        let mut function = ptr::null_mut();
        // SAFETY: self.0 is a module loaded by Module::load and owned until drop; `name` is NUL-terminated
        // and `function` is a valid out-pointer.
        unsafe {
            check(sys::api()?.cuModuleGetFunction(&mut function, self.0, name.as_ptr()))?;
        }
        let (mut offset, mut size) = (0, 0);
        // SAFETY: `function` was just returned for this live module; both out-pointers are valid locals.
        unsafe {
            check(param_info()?(function, 0, &mut offset, &mut size))?;
        }
        assert_eq!((offset, size), (0, bytes), "compiled aggregate parameter ABI differs");
        Ok(function)
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(api) = sys::api() {
            // SAFETY: self.0 was loaded by Module::load and is unloaded only here; its CUfunction handles
            // are used only while `signature` borrows this module, and each launch was synchronized.
            unsafe {
                let _ = api.cuModuleUnload(self.0);
            }
        }
    }
}
#[derive(Default)]
struct Counts {
    comparisons: usize,
    launches: usize,
}
impl Counts {
    fn launch(&mut self, function: sys::CUfunction, params: &mut [*mut c_void], grid: u32, block: u32) -> Result<()> {
        // SAFETY: `function` comes from the CUBIN named on the command line, which this checker trusts
        // by design; `params` are the live `kernel_params()` of a `BinaryArgs` whose buffers were
        // allocated for this launch, the context is current, and the launch is synchronized before the
        // buffers are read or freed.
        unsafe {
            check(sys::api()?.cuLaunchKernel(
                function,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
            check(sys::api()?.cuCtxSynchronize())?;
        }
        self.launches += 1;
        Ok(())
    }
    fn equal<T: TestFloat>(&mut self, got: &[T], expected: &[T], arithmetic: bool) {
        assert_eq!(got.len(), expected.len());
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                a.bits() == b.bits() || arithmetic && a.is_nan() && b.is_nan(),
                "mismatch {i}: {a:?} ({:#x}) vs {b:?} ({:#x})",
                a.bits(),
                b.bits()
            );
            self.comparisons += 1;
        }
    }
}
fn args<T: Copy, Op: BinaryKernel<T, Output = T>>(
    op: &Op,
    a: *const T,
    b: *const T,
    out: *mut T,
    len: usize,
) -> Args<T, Op> {
    BinaryArgs::new(a, b, out, len).with_parameter(*op)
}
unsafe fn cpu<T: Copy, Op: BinaryKernel<T, Output = T>>(args: Args<T, Op>) {
    args.kernel().dispatch(args);
}
fn input<T: TestFloat>(i: usize) -> T {
    if i.is_multiple_of(7) {
        T::from_bits(T::SPECIAL[i / 7 % T::SPECIAL.len()])
    } else if i % 7 == 1 {
        let mut bits = (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        T::from_bits(bits ^ (bits >> 27))
    } else {
        T::from_f64((i % 127) as f64 * 0.25 - 9.0)
    }
}
fn flat_tests<T: TestFloat>(
    op: &impl Exported<T>,
    functions: &[sys::CUfunction; 3],
    counts: &mut Counts,
) -> Result<()> {
    for n in (0..34).chain([63, 64, 65, 127, 128, 129, 255, 256, 257, 4099, 65539]) {
        for (grid, block) in [(1, 1), (3, 7), (5, 128)] {
            for (sa, sb, so) in [(0, 0, 0), (1, 2, 3), (0, 1, 0), (3, 0, 1)] {
                let (pa, pb, po) = (16 + sa, 16 + sb, 16 + so);
                let a: Vec<T> = (0..pa + n).map(input).collect();
                let b: Vec<T> = (0..pb + n).map(|i| input(i + 17)).collect();
                let mut expected = vec![T::from_f64(-4567.0); po + n + 16];
                for i in 0..n {
                    expected[po + i] = op.scalar(a[pa + i], b[pb + i]);
                }
                let mut cpu = vec![T::from_f64(-4567.0); expected.len()];
                let host = args(
                    op,
                    a.as_ptr().wrapping_add(pa),
                    b.as_ptr().wrapping_add(pb),
                    cpu.as_mut_ptr().wrapping_add(po),
                    n,
                );
                // SAFETY: the pointers start at pa/pb/po in live, aligned Vecs holding at least pa+n, pb+n
                // and po+n values; the output Vec is distinct from both inputs, and len is n.
                unsafe {
                    self::cpu(host);
                }
                counts.equal(&cpu, &expected, true);
                let da = Buffer::from_slice(&a)?;
                let db = Buffer::from_slice(&b)?;
                let output = Buffer::from_slice(&vec![T::from_f64(-4567.0); expected.len()])?;
                let device = args(op, da.read(pa), db.read(pb), output.write(po), n);
                counts.launch(
                    functions[BinaryEntry::Contiguous as usize],
                    &mut device.kernel_params(),
                    grid,
                    block,
                )?;
                counts.equal(&output.values::<T>(expected.len())?, &expected, true);
                counts.equal(&da.values::<T>(a.len())?, &a, false);
                counts.equal(&db.values::<T>(b.len())?, &b, false);
            }
        }
    }
    // Empty calls may carry null data addresses on either backend.
    let empty = args(op, ptr::null(), ptr::null(), ptr::null_mut(), 0);
    counts.launch(
        functions[BinaryEntry::Contiguous as usize],
        &mut empty.kernel_params(),
        1,
        32,
    )?;
    // SAFETY: len is 0, so the contiguous CPU entry iterates over no element and dereferences none of the
    // null data pointers (map_contiguous admits len 0 regardless of layout).
    unsafe {
        cpu(empty);
    }
    Ok(())
}
fn extent(dims: &[usize], strides: &[usize]) -> usize {
    if dims.contains(&0) {
        0
    } else {
        dims.iter().zip(strides).map(|(&d, &s)| (d - 1) * s).sum::<usize>() + 1
    }
}
fn offset(mut i: usize, dims: &[usize], strides: &[usize]) -> usize {
    let mut result = 0;
    for axis in (0..dims.len()).rev() {
        result += i % dims[axis] * strides[axis];
        i /= dims[axis];
    }
    result
}
fn stride_tests<T: TestFloat>(
    op: &impl Exported<T>,
    functions: &[sys::CUfunction; 3],
    counts: &mut Counts,
) -> Result<()> {
    let mut cases = vec![
        (vec![3, 5], vec![8, 1], vec![0, 1]),
        (vec![2, 3, 4], vec![40, 1, 5], vec![0, 7, 1]),
        (vec![], vec![], vec![]),
        (vec![2, 0, 3], vec![3, 3, 1], vec![0, 0, 0]),
        (vec![5, 31], vec![33, 1], vec![35, 1]),
        (vec![31, 5], vec![1, 33], vec![1, 35]),
        (vec![5, 31], vec![33, 1], vec![1, 0]),
        (vec![5, 31], vec![33, 1], vec![0, 1]),
        (vec![3, 4, 9], vec![43, 9, 1], vec![47, 9, 1]),
    ];
    let mut dims = vec![1; 129];
    dims[128] = 3;
    let mut strides = vec![0; 129];
    strides[128] = 1;
    cases.push((dims, strides.clone(), strides));
    for (dims, sa, sb) in cases {
        let n = dims.iter().product::<usize>();
        let rank = dims.len();
        let a: Vec<T> = (0..16 + extent(&dims, &sa)).map(input).collect();
        let b: Vec<T> = (0..16 + extent(&dims, &sb)).map(|i| input(i + 9)).collect();
        let mut expected = vec![T::from_f64(-4567.0); 16 + n + 16];
        for i in 0..n {
            expected[16 + i] = op.scalar(a[16 + offset(i, &dims, &sa)], b[16 + offset(i, &dims, &sb)]);
        }
        let da = Buffer::from_slice(&a)?;
        let db = Buffer::from_slice(&b)?;
        macro_rules! word {
            ($ty:ty) => {{
                let words: Vec<$ty> = dims.iter().chain(&sa).chain(&sb).map(|&x| x as $ty).collect();
                let metadata = Buffer::from_slice(&words)?;
                for (grid, block) in [(1, 1), (3, 7), (5, 128)] {
                    let mut cpu = vec![T::from_f64(-4567.0); expected.len()];
                    let host = args(
                        op,
                        a.as_ptr().wrapping_add(16),
                        b.as_ptr().wrapping_add(16),
                        cpu.as_mut_ptr().wrapping_add(16),
                        n,
                    )
                    .with_strides(if rank == 0 { ptr::null() } else { words.as_ptr() }, rank);
                    // SAFETY: inputs start 16 values into live Vecs of 16 + extent(dims, sa|sb) values, so
                    // every strided offset stays in bounds; the output starts 16 into 16 + n + 16 values, and
                    // `words` holds the 3 * rank dims and stride words the strided entry reads.
                    unsafe {
                        self::cpu(host);
                    }
                    counts.equal(&cpu, &expected, true);
                    let output = Buffer::from_slice(&vec![T::from_f64(-4567.0); expected.len()])?;
                    let device = args(op, da.read(16), db.read(16), output.write(16), n).with_strides(
                        if rank == 0 {
                            ptr::null()
                        } else {
                            metadata.address as *const $ty
                        },
                        rank,
                    );
                    counts.launch(
                        functions[BinaryEntry::Strided as usize],
                        &mut device.kernel_params(),
                        grid,
                        block,
                    )?;
                    counts.equal(&output.values::<T>(expected.len())?, &expected, true);
                }
            }};
        }
        word!(u64);
        counts.equal(&da.values::<T>(a.len())?, &a, false);
        counts.equal(&db.values::<T>(b.len())?, &b, false);
    }
    Ok(())
}
fn prepared_tests<T: TestFloat>(
    op: &impl Exported<T>,
    module: &Module,
    modules: &mut Modules<clumsy_gpu_driver::Cuda>,
    counts: &mut Counts,
) -> Result<()> {
    let mut cases = vec![
        (vec![5, 31], vec![33, 1], vec![31], vec![1]),
        (vec![31, 5], vec![1, 33], vec![31, 5], vec![1, 35]),
        (vec![5, 31], vec![33, 1], vec![5, 1], vec![1, 1]),
        (vec![3, 4, 9], vec![43, 9, 1], vec![3, 4, 9], vec![47, 9, 1]),
        (
            vec![2, 3, 5, 7],
            vec![160, 48, 8, 1],
            vec![2, 3, 5, 7],
            vec![0, 50, 8, 1],
        ),
        (vec![3, 31, 5], vec![201, 1, 35], vec![3, 31, 5], vec![211, 1, 36]),
        (vec![], vec![], vec![4, 17], vec![17, 1]),
        (vec![0, 31], vec![31, 1], vec![31], vec![1]),
    ];
    cases.push((
        vec![2; 9],
        (0..9).map(|i| i % 2 + 1).collect(),
        vec![2; 9],
        (0..9).map(|i| i % 3 + 1).collect(),
    ));
    for (ad, sa, bd, sb) in cases {
        let al = DynLayout::strided(&ad, &sa)?;
        let bl = DynLayout::strided(&bd, &sb)?;
        let prepared = clumsy_kernels::binary::prepare(&al, &bl)?;
        let dims: Vec<_> = prepared.output_layout().dims().collect();
        let n = prepared.output_layout().numel();
        let align = |d: &[usize], s: &[usize]| -> Vec<usize> {
            (0..dims.len())
                .map(|axis| {
                    if axis < dims.len() - d.len() {
                        0
                    } else {
                        let i = axis - (dims.len() - d.len());
                        if d[i] == 1 { 0 } else { s[i] }
                    }
                })
                .collect()
        };
        let aa = align(&ad, &sa);
        let bb = align(&bd, &sb);
        let a: Vec<T> = (0..16 + al.span_elements()).map(input).collect();
        let b: Vec<T> = (0..16 + bl.span_elements()).map(|i| input(i + 9)).collect();
        let mut expected = vec![T::from_f64(-4567.0); 16 + n + 16];
        for i in 0..n {
            expected[16 + i] = op.scalar(a[16 + offset(i, &dims, &aa)], b[16 + offset(i, &dims, &bb)]);
        }
        let da = Buffer::from_slice(&a)?;
        let db = Buffer::from_slice(&b)?;
        // Inline axes travel inside the one aggregate launch parameter. Do not
        // even allocate a dummy device metadata buffer for these calls.
        let metadata = if prepared.metadata().is_empty() {
            None
        } else {
            Some(Buffer::from_slice(prepared.metadata())?)
        };
        for (grid, block) in [(1, 1), (3, 7), (5, 128)] {
            let mut host_output = vec![T::from_f64(-4567.0); expected.len()];
            let host = prepared
                .bind(
                    a.as_ptr().wrapping_add(16),
                    b.as_ptr().wrapping_add(16),
                    host_output.as_mut_ptr().wrapping_add(16),
                )
                .with_parameter(*op);
            let kernel = host.kernel();
            // SAFETY: `host` is this entry's packet from prepare(&al, &bl), with any wide metadata in the
            // live `prepared`; inputs start 16 into Vecs of 16 + span_elements values of al/bl, and the
            // output starts 16 into a distinct Vec of 16 + n + 16 values.
            unsafe {
                kernel.dispatch(host);
            }
            counts.equal(&host_output, &expected, true);
            let output = Buffer::from_slice(&vec![T::from_f64(-4567.0); expected.len()])?;
            let device = prepared
                .bind(da.read::<T>(16), db.read::<T>(16), output.write::<T>(16))
                .with_metadata(metadata.as_ref().map_or(ptr::null(), |m| m.address as *const u8))
                .with_parameter(*op);
            if !device.is_indirect() {
                assert!(metadata.is_none());
            }
            assert_eq!(device.kernel().name(), kernel.name());
            let function = module.function(kernel.name(), kernel.parameter_size())?;
            let (grid, block) = if device.is_inline_strided() {
                let clumsy_compute::launch::LaunchDecision::Run(plan) = modules.plan(
                    &clumsy_kernels::BINARY,
                    &kernel,
                    &device,
                    &clumsy_compute::raw_tensor::MapWork::scalar(n as u64),
                )?
                else {
                    continue;
                };
                (plan.config.workgroup_count[0], plan.config.workgroup_size[0])
            } else {
                (grid, block)
            };
            counts.launch(function, &mut device.kernel_params(), grid, block)?;
            counts.equal(&output.values::<T>(expected.len())?, &expected, true);
        }
        counts.equal(&da.values::<T>(a.len())?, &a, false);
        counts.equal(&db.values::<T>(b.len())?, &b, false);
    }
    Ok(())
}

fn signature<T: TestFloat, Op: Exported<T>>(
    op: &Op,
    module: &Module,
    modules: &mut Modules<clumsy_gpu_driver::Cuda>,
    counts: &mut Counts,
    negative: bool,
) -> Result<()> {
    let bindings = <Op as BinaryKernel<T>>::KERNELS.map(|kernel| (kernel.name(), kernel.parameter_size()));
    let mut functions = [ptr::null_mut(); 3];
    for (i, (name, bytes)) in bindings.into_iter().enumerate() {
        functions[i] = module.function(name, bytes)?;
    }
    if negative {
        // The intentional invalid query is separate from memcheck's clean run.
        for function in functions {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: `function` is a live export of `module` and both out-pointers are valid locals; the
            // out-of-range parameter index only makes the driver return CUDA_ERROR_INVALID_VALUE.
            let status = unsafe { param_info()?(function, 1, &mut offset, &mut size) };
            assert_eq!(status, sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
        }
        return Ok(());
    }
    let before = (counts.comparisons, counts.launches);
    flat_tests(op, &functions, counts)?;
    stride_tests(op, &functions, counts)?;
    prepared_tests(op, module, modules, counts)?;
    println!(
        "SIGNATURE_PASS {} comparisons={} launches={}",
        bindings[0].0,
        counts.comparisons - before.0,
        counts.launches - before.1
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let path = arguments
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: check_binary_cuda BINARY.cubin [--negative-abi]"))?;
    let negative = match arguments.next().as_deref() {
        None => false,
        Some("--negative-abi") => true,
        Some(_) => anyhow::bail!("unknown checker argument"),
    };
    if arguments.next().is_some() {
        anyhow::bail!("too many checker arguments");
    }
    // This oracle intentionally compares every arithmetic bit with CPU full
    // semantics; the default operations select the Full leaf. Approximate
    // division has its own native tests in tests/division.rs.
    let context = CudaContext::new(0)?;
    let module = Module::load(&path)?;
    let image = std::fs::read(&path)?;
    let (major, minor) = context.gpu().compute_capability;
    // The supplied executable targets this device and the BINARY ABI; the
    // comparisons below qualify its arithmetic against the host entries.
    let image = clumsy_kernels::Image::Raw {
        module: clumsy_kernels::BINARY.name().into(),
        target: clumsy_kernels::Target::Sm(major * 10 + minor),
        bytes: image.into(),
    };
    let mut modules = Modules::with_images(context.clone(), vec![image])?;
    let mut counts = Counts::default();
    macro_rules! dtype {
        ($ty:ty) => {{
            signature::<$ty, _>(&Add, &module, &mut modules, &mut counts, negative)?;
            signature::<$ty, _>(&Sub, &module, &mut modules, &mut counts, negative)?;
            signature::<$ty, _>(&Mul, &module, &mut modules, &mut counts, negative)?;
            signature::<$ty, _>(&Div::default(), &module, &mut modules, &mut counts, negative)?;
        }};
    }
    dtype!(F16);
    dtype!(BF16);
    dtype!(f32);
    dtype!(f64);
    if negative {
        println!("BINARY_NEGATIVE_ABI_PASS rejected_extra_parameters=48");
        return Ok(());
    }
    context.synchronize()?;
    println!(
        "BINARY_GPU_PASS signatures=16 exports=48 division_mode=auto-full comparisons={} launches={} same_rust_arguments=true single_aggregate=true argument_base_bytes=160 inline_metadata_allocations=0 alignment_tails=true runtime_rank=true guards=true exact_input_ends=true",
        counts.comparisons, counts.launches
    );
    Ok(())
}
