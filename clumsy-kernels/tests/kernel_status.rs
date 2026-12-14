#![cfg(any(feature = "cuda", feature = "hip"))]
//! Status publication through current production images, without Tensor execution.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    KernelStatus,
    encoding::{
        Fp8Header,
        ScaledF8E4M3FN,
        codec::{
            EncodeArgs,
            EncodeKernel,
        },
    },
    launch::LaunchDecision,
    memory::Global,
};
use clumsy_gpu_driver::{
    CaptureFrame,
    Device,
    Error,
    Stream,
};
use clumsy_kernels::{
    DATA,
    INDEXING,
    Image,
    Modules,
    NativeLoader,
    REDUCE,
    Target,
    data::block_codec::Codecs,
    indexing::arguments::{
        ValidateArgs,
        ValidateKernel,
    },
    reduce::cross_entropy::{
        ClassArgs,
        ClassKernel,
    },
};
use std::{
    borrow::Cow,
    rc::Rc,
};

type Zero<B> = unsafe fn(&Stream<B>, u64, u32, usize) -> clumsy_gpu_driver::Result<()>;

fn images(target: Target) -> Result<Vec<Image>> {
    [
        ("data", "CLUMSY_STATUS_DATA_IMAGE"),
        ("indexing", "CLUMSY_STATUS_INDEXING_IMAGE"),
        ("reduce", "CLUMSY_STATUS_REDUCE_IMAGE"),
    ]
    .into_iter()
    .map(|(module, variable)| {
        let path = std::env::var_os(variable).with_context(|| format!("set {variable} to the current artifact"))?;
        Ok(Image::Raw {
            module: Cow::Borrowed(module),
            target: target.clone(),
            bytes: Cow::Owned(std::fs::read(path)?),
        })
    })
    .collect()
}

fn run<B: NativeLoader>(context: Rc<Device<B>>, images: Vec<Image>, zero: Zero<B>) -> Result<()> {
    const HEADER: Fp8Header = Fp8Header {
        scale: 0.25,
        reserved: [0; 12],
    };
    const MESSAGE: &str = "captured codec status failed";
    const LEFT: u64 = 0x1234_5678_9abc_def0;
    const RIGHT: u64 = 0xfedc_ba98_7654_3210;
    const OLD: u64 = 0xaaaa_bbbb_cccc_dddd;
    let stream = context.new_stream()?;
    let mut modules = Modules::<B>::with_images(context.clone(), images)?;
    let encode = <f32 as EncodeKernel<ScaledF8E4M3FN, Codecs>>::ENCODE;
    let encode_entry = modules.resolve(&DATA, &encode)?;
    let index_entry = modules.resolve(&INDEXING, &<i64 as ValidateKernel>::VALIDATE)?;
    let label_entry = modules.resolve(&REDUCE, &<i64 as ClassKernel>::VALIDATE)?;
    let mut release = context.new_event(false)?;
    let mut source = stream.clone_htod(&[1.0_f32, -2.0, 0.0, 0.25])?;
    let header = stream.clone_htod(&[HEADER])?;
    let mut output = stream.clone_htod(&[0xa5u8; 4])?;
    let mut status = stream.clone_htod(&[0xa5a5_a5a5u32])?;
    let graph = {
        let mut operation = || -> Result<()> {
            {
                let (source_address, _source_guard) = source.device_ptr(&stream)?;
                let (header_address, _header_guard) = header.device_ptr(&stream)?;
                let (output_address, _output_guard) = output.device_ptr_mut(&stream)?;
                let (status_address, _status_guard) = status.device_ptr_mut(&stream)?;
                let args = EncodeArgs::<f32, ScaledF8E4M3FN> {
                    source: Global::new(source_address as *const f32),
                    parameters: Global::new(header_address as *const Fp8Header),
                    output: Global::new_mut(output_address as *mut ScaledF8E4M3FN),
                    status: Global::new_mut(status_address as *mut u32),
                    blocks: 4,
                };
                // Buffers cover the packet, guards span enqueue, and reset is an
                // operation in the captured stream rather than a one-time upload.
                unsafe {
                    zero(&stream, status_address, 0, 1)?;
                    assert!(matches!(
                        modules.launch_resolved(&stream, &encode_entry, &args, &())?,
                        LaunchDecision::Run(_)
                    ));
                }
            }
            if !stream.defer_zero_check(&status, MESSAGE)? {
                ensure!(
                    KernelStatus::from_raw(stream.clone_dtoh(&status)?[0]).is_success(),
                    "warm codec status"
                );
            }
            Ok(())
        };
        operation()?;
        let mut frame = CaptureFrame::record(&stream)?;
        operation()?;
        // Fixed buffers and entries remain live. Capture acquires fresh guards
        // to retain their allocations, and uses no host uploads or device-buffer allocations.
        unsafe {
            frame.begin_capture()?;
        }
        let captured_operation = operation();
        let captured_graph = frame.finish();
        captured_operation?;
        captured_graph?
    };
    for (values, expected) in [
        ([1.0, -2.0, 0.0, 0.25], Some([0x48, 0xd0, 0x00, 0x38])),
        ([f32::NAN, -2.0, 0.0, 0.25], None),
        ([-1.0, 2.0, 0.5, -0.5], Some([0xc8, 0x50, 0x40, 0xc0])),
    ] {
        stream.memcpy_htod(&mut source, &values)?;
        // The checked graph owns buffers but still needs the live module. Save
        // both success and failure before the caller's release, then inspect it.
        let replay = unsafe { graph.launch() };
        release.record(&stream)?;
        release.synchronize()?;
        if let Some(expected) = expected {
            replay?;
            let mut cpu = [ScaledF8E4M3FN::default(); 4];
            let mut cpu_status = 0u32;
            // Four disjoint host values and one initialized status word.
            unsafe {
                encode.dispatch(EncodeArgs {
                    source: Global::from(&values),
                    parameters: Global::new(&HEADER),
                    output: Global::from(&mut cpu[..]),
                    status: Global::new_mut(&raw mut cpu_status),
                    blocks: 4,
                });
            }
            assert_eq!(cpu_status, 0);
            assert_eq!(cpu.map(|v| v.0.to_bits()), expected);
            assert_eq!(stream.clone_dtoh(&status)?, [0]);
            assert_eq!(stream.clone_dtoh(&output)?, expected);
        } else {
            assert!(matches!(replay, Err(Error::Invalid(MESSAGE))));
            assert_eq!(stream.clone_dtoh(&status)?, [1]);
        }
    }

    let mut positions = stream.clone_htod(&[LEFT, OLD, RIGHT])?;
    let mut indices = stream.clone_htod(&[1i64, 88, i64::MAX, 88, 2])?;
    let axes = stream.clone_htod(&[3u64, 2])?;
    for (values, empty, expected) in [
        ([1, 88, i64::MAX, 88, 2], false, 0),
        ([1, 88, i64::MAX, 88, -1], false, 3),
        ([1, 88, i64::MAX, 88, -1], true, 0),
    ] {
        stream.memcpy_htod(&mut indices, &values)?;
        {
            let (indices_address, _indices_guard) = indices.device_ptr(&stream)?;
            let (axes_address, _axes_guard) = axes.device_ptr(&stream)?;
            let (positions_address, _positions_guard) = positions.device_ptr_mut(&stream)?;
            let args = ValidateArgs::new(
                if empty {
                    core::ptr::null()
                } else {
                    indices_address as *const i64
                },
                (positions_address + 8) as *mut u64,
                if empty {
                    core::ptr::null()
                } else {
                    axes_address as *const u64
                },
                usize::from(!empty),
                if empty { 0 } else { 3 },
                if empty { 0 } else { 3 },
            );
            // Strided reads remain inside the guarded input; only the middle
            // output word is writable. Empty input must still submit its reset.
            unsafe {
                assert!(matches!(
                    modules.launch_resolved(&stream, &index_entry, &args, &())?,
                    LaunchDecision::Run(_)
                ));
            }
        }
        assert_eq!(stream.clone_dtoh(&positions)?, [LEFT, expected, RIGHT]);
    }
    stream.memcpy_htod(&mut positions, &[LEFT, OLD, RIGHT])?;
    let mut labels = stream.clone_htod(&[i64::MAX, 2, 0, 1])?;
    for (values, empty, expected) in [
        ([i64::MAX, 2, 0, 1], false, 0),
        ([i64::MAX, 2, -1, 5], false, 3),
        ([i64::MAX, 2, -1, 5], true, 0),
    ] {
        stream.memcpy_htod(&mut labels, &values)?;
        {
            let (labels_address, _labels_guard) = labels.device_ptr(&stream)?;
            let (positions_address, _positions_guard) = positions.device_ptr_mut(&stream)?;
            let args = ClassArgs {
                labels: Global::new(if empty {
                    core::ptr::null()
                } else {
                    labels_address as *const i64
                }),
                output: Global::new_mut((positions_address + 8) as *mut u64),
                rows: if empty { 0 } else { 4 },
                cols: if empty { 0 } else { 3 },
            };
            // All labels and the single output word are guarded until enqueue.
            unsafe {
                assert!(matches!(
                    modules.launch_resolved(&stream, &label_entry, &args, &())?,
                    LaunchDecision::Run(_)
                ));
            }
        }
        assert_eq!(stream.clone_dtoh(&positions)?, [LEFT, expected, RIGHT]);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and explicit current DATA/INDEXING/REDUCE image paths"]
fn cuda_status_words_and_captured_reset() -> Result<()> {
    use clumsy_gpu_driver::Cuda;
    let context = Device::<Cuda>::new(0)?;
    let (major, minor) = context.gpu().compute_capability;
    run(
        context.clone(),
        images(Target::Sm(major * 10 + minor))?,
        Stream::<Cuda>::memset_d32,
    )?;
    context.synchronize()?;
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and explicit current DATA/INDEXING/REDUCE image paths"]
fn hip_status_words_and_captured_reset() -> Result<()> {
    use clumsy_gpu_driver::Hip;
    let context = Device::<Hip>::new(0)?;
    let target = Target::Gfx(context.gfx_arch()?.into());
    run(context.clone(), images(target)?, Stream::<Hip>::memset_d32)?;
    context.synchronize()?;
    Ok(())
}
