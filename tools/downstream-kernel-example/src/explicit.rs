//! External CUDA parameters need not be a single by-value aggregate.
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    ParamAbi,
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchPlan,
        PlanResult,
    },
};
use clumsy_tensor::Device;

static MODULE: std::sync::LazyLock<clumsy_kernels::Module> =
    std::sync::LazyLock::new(|| clumsy_kernels::include_module!("explicit"));

#[repr(C)]
struct WriteValue {
    value: u32,
    dst: *mut u32,
}

unsafe extern "C" fn host(args: WriteValue) {
    unsafe { args.dst.write(args.value) }
}

fn one(_: &WriteValue, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(1, 1, 1, context)
}

// The CPU adapter takes the entire record; the PTX entry names the two fields separately.
const WRITE: TypedKernel<WriteValue> = unsafe {
    TypedKernel::from_cuda_parameters(
        "write_value",
        host,
        one,
        &[
            ParamAbi::at::<u32>(core::mem::offset_of!(WriteValue, value)),
            ParamAbi::at::<*mut u32>(core::mem::offset_of!(WriteValue, dst)),
        ],
    )
};

pub(super) fn check<B: clumsy_gpu_driver::GpuBackend>(
    device: &Device,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
) -> Result<()> {
    let value = 0x51a7_c0de;
    let mut output = stream.clone_htod(&[0_u32])?;
    let (ptr, guard) = output.device_ptr_mut(stream)?;
    unsafe {
        device.launch(
            &MODULE,
            &WRITE,
            &WriteValue {
                value,
                dst: ptr as *mut u32,
            },
            &(),
        )?
    };
    drop(guard);
    ensure!(
        stream.clone_dtoh(&output)? == [value],
        "two-parameter CUDA write did not reach its destination"
    );
    println!("CUDA_EXPLICIT_PASS value={value:#x} parameters=2");
    Ok(())
}

#[test]
fn cpu_adapter_takes_the_whole_record() {
    let mut output = 0;
    unsafe {
        WRITE.dispatch(WriteValue {
            value: 42,
            dst: &mut output,
        })
    };
    assert_eq!(output, 42);
}
