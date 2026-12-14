//! Actual event queries distinguish file/compute overlap from future concurrency.
use super::*;
use clumsy_gpu_driver::{
    Buffer,
    Event,
    GpuBackend,
    Stream,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    future::poll_fn,
    rc::Rc,
    task::Poll,
};

type Launch<B> = fn(&Rc<Stream<B>>, &clumsy_gpu_driver::Module<B>, &mut Buffer<B, u32>) -> Result<()>;
struct Probe<B: GpuBackend> {
    stream: Rc<Stream<B>>,
    module: clumsy_gpu_driver::Module<B>,
    work: RefCell<Buffer<B, u32>>,
    launch: Launch<B>,
    event: RefCell<Option<Event<B>>>,
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_pipeline_probe(phase: u32) {
    std::hint::black_box(phase);
}
impl<B: GpuBackend> Probe<B> {
    fn start(&self) -> Result<()> {
        (self.launch)(&self.stream, &self.module, &mut self.work.borrow_mut())?;
        let event = self.stream.record_event()?;
        assert!(!event.query()?, "native compute must actually be pending");
        *self.event.borrow_mut() = Some(event);
        clumsy_pipeline_probe(1);
        Ok(())
    }
}
struct ObservedExpert<B: GpuBackend> {
    layer: Linear,
    probe: Option<Rc<Probe<B>>>,
}
impl<B: GpuBackend> ModuleImpl for ObservedExpert<B> {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.layer.execution_group()
    }
    fn validate_placement_inputs(&self, input: &Self::Parameters) -> Result<()> {
        self.layer.validate_placement_inputs(input)
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, train: bool) -> Result<Tensor> {
        let result = self.layer.forward_single_t(input, train).await?;
        if let Some(probe) = &self.probe {
            probe.start()?;
        }
        Ok(result)
    }
}
async fn native_overlap<B: GpuBackend>(
    device: Device,
    stream: Rc<Stream<B>>,
    image: &str,
    launch: Launch<B>,
    label: &str,
    copy_stream: bool,
) -> Result<()> {
    let module = unsafe { clumsy_gpu_driver::Module::<B>::load(stream.context(), fs::read(image)?)? };
    let probe = Rc::new(Probe {
        work: RefCell::new(unsafe { stream.alloc::<u32>(1)? }),
        stream,
        module,
        launch,
        event: RefCell::new(None),
    });
    for cancelled in [false, true] {
        probe.event.take();
        let f = Fixture::new(&format!("pipeline-{label}-{cancelled}"))?;
        let source = SourceArchive::open(&f.0).await?;
        let p = Placement::new(source, vec![PlacementOwner::new("compute", device.clone(), 48)])?;
        let vb = p.builder(DType::F32)?;
        let modules = [
            ObservedExpert {
                layer: linear(2, 2, vb.pp("experts.0.a")).await?,
                probe: Some(probe.clone()),
            },
            ObservedExpert {
                layer: linear(2, 2, vb.pp("experts.2.a")).await?,
                probe: None,
            },
        ];
        let loader = WeightLoader::new(
            p.clone(),
            LoadOptions {
                slot_bytes: 16,
                slots_per_owner: 2,
            },
        )
        .await?;
        if copy_stream {
            loader.enable_copy_stream()?;
        }
        p.resolve(Some(&streamed()))?;
        let routes = ExpertRouting::new(2, vec![0, 2], vec![choice(0, 1.), choice(1, 1.)])?;
        let input = Tensor::from_slice_on(&[1f32, 2.], &[1, 2], &device).await?;
        loader
            .prepare(modules[0].execution_group().unwrap())
            .await?
            .finish()
            .await?;
        let overlapped_read = Cell::new(false);
        let observe = || {
            if let Some(event) = &*probe.event.borrow()
                && p.stats().unwrap().source.payload_bytes > 24
                && !event.query().unwrap()
            {
                overlapped_read.set(true);
                clumsy_pipeline_probe(2);
            }
        };
        let mut request = Box::pin(routes.execute_pipelined(&input, 2, 2, &loader, &modules));
        if cancelled {
            (async {
                let until = std::time::Instant::now() + Duration::from_secs(5);
                while !overlapped_read.get() {
                    poll_fn(|cx| {
                        assert!(request.as_mut().poll(cx).is_pending());
                        observe();
                        Poll::Ready(())
                    })
                    .await;
                    assert!(std::time::Instant::now() < until);
                    clumsy_runtime::yield_now().await;
                }
            })
            .await;
            assert!(!probe.event.borrow().as_ref().unwrap().query()?);
            clumsy_pipeline_probe(4);
            drop(request);
            assert!(
                probe.event.borrow().as_ref().unwrap().query()?,
                "cancellation must drain recorded work"
            );
            clumsy_pipeline_probe(3);
        } else {
            let mut uploaded_while_compute = false;
            let (out, stats) = (poll_fn(|cx| {
                let result = request.as_mut().poll(cx);
                observe();
                if p.stats().unwrap().resident_weight_bytes["compute"] == 48
                    && probe.event.borrow().as_ref().is_some_and(|e| !e.query().unwrap())
                {
                    uploaded_while_compute = true;
                    clumsy_pipeline_probe(5);
                }
                result
            }))
            .await?;
            drop(request);
            clumsy_pipeline_probe(3);
            assert_eq!(
                uploaded_while_compute, copy_stream,
                "next complete group must be ready during current compute only with an independent upload stream"
            );
            assert_eq!(loader.stats()?.copy_streams, [copy_stream]);
            assert_eq!(stats.ahead_admissions, 1);
            assert_eq!(stats.capacity_fallbacks, 0);
            assert_eq!(out.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [12., 26.]);
            assert_eq!(p.stats()?.source.payload_bytes, 48);
        }
        assert!(
            overlapped_read.get(),
            "next file read must complete before current GPU event"
        );
        assert_eq!(p.stats()?.cache.reserved_bytes, [0]);
        assert_eq!(p.stats()?.active_leases, 0);
        assert!(p.stats()?.failure.is_none());
        assert!(p.stats()?.cache.peak_allocated_bytes[0] <= 48);
        // No returned/recycled allocation is treated as initialized during cancellation.
        if cancelled {
            (async {
                let until = std::time::Instant::now() + Duration::from_secs(5);
                while loader.stats().unwrap().staging_in_use != [0] {
                    assert!(std::time::Instant::now() < until);
                    clumsy_runtime::yield_now().await;
                }
            })
            .await;
        }
    }
    let actual = probe.stream.clone_dtoh(&probe.work.borrow())?;
    let mut expected = 7u32;
    for _ in 0..40_000_000 {
        expected ^= expected << 13;
        expected ^= expected >> 17;
        expected ^= expected << 5;
    }
    assert_eq!(actual, [expected]);
    println!(
        "PIPELINE_NATIVE_OVERLAP_PASS {label}: actual next-expert reads during pending GPU work; dedicated upload overlap={copy_stream}; cancellation drained safely"
    );
    Ok(())
}
fn cuda_launch(
    stream: &Rc<Stream<clumsy_gpu_driver::Cuda>>,
    module: &clumsy_gpu_driver::Module<clumsy_gpu_driver::Cuda>,
    out: &mut Buffer<clumsy_gpu_driver::Cuda, u32>,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut iterations = 40_000_000u32;
    let mut seed = 7u32;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::cuda::check(stream.context().api().cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
fn hip_launch(
    stream: &Rc<Stream<clumsy_gpu_driver::Hip>>,
    module: &clumsy_gpu_driver::Module<clumsy_gpu_driver::Hip>,
    out: &mut Buffer<clumsy_gpu_driver::Hip, u32>,
) -> Result<()> {
    let function = module.function(c"completion_work")?;
    let (mut pointer, _guard) = out.device_ptr_mut(stream)?;
    let mut iterations = 40_000_000u32;
    let mut seed = 7u32;
    let mut args = [
        (&mut pointer as *mut u64).cast(),
        (&mut iterations as *mut u32).cast(),
        (&mut seed as *mut u32).cast(),
    ];
    unsafe {
        clumsy_gpu_driver::hip::check(stream.context().api().hipModuleLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream.raw(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    Ok(())
}
#[test]
#[ignore = "requires io_uring host, explicit CUDA/HIP completion fixtures and model kernels; bounded native work only"]
fn file_reads_overlap_native_compute_and_cancel_safely() -> Result<()> {
    run_native(async {
        // Physical overlap is a cooperative-mode contract; the environment
        // may select blocking waits for other tests in the same process.
        let cuda = clumsy_tensor::CudaDevice::with_options(0, DeviceOptions::default())?;
        native_overlap(
            Device::Cuda(cuda.clone()),
            cuda.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?,
            cuda_launch,
            "cuda",
            false,
        )
        .await?;
        let hip = clumsy_tensor::HipDevice::with_options(0, DeviceOptions::default())?;
        native_overlap(
            Device::Hip(hip.clone()),
            hip.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE")?,
            hip_launch,
            "hip",
            false,
        )
        .await
    })
}

#[test]
#[ignore = "requires io_uring host and native completion fixtures; verifies completed next uploads during current compute"]
fn dedicated_upload_stream_overlaps_native_compute_and_cancels_safely() -> Result<()> {
    run_native(async {
        let cuda = clumsy_tensor::CudaDevice::with_options(0, DeviceOptions::default())?;
        native_overlap(
            Device::Cuda(cuda.clone()),
            cuda.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?,
            cuda_launch,
            "copy-cuda",
            true,
        )
        .await?;
        let hip = clumsy_tensor::HipDevice::with_options(0, DeviceOptions::default())?;
        native_overlap(
            Device::Hip(hip.clone()),
            hip.stream().clone(),
            &std::env::var("CLUMSY_COMPLETION_HIP_IMAGE")?,
            hip_launch,
            "copy-hip",
            true,
        )
        .await
    })
}
