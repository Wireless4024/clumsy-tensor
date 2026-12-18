use clumsy_compute::{
    encoding::{
        Decoded,
        Fp8Header,
        ScaledF8E4M3FN,
    },
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::kernel::Kernel;
use clumsy_tensor::{
    Device,
    DynLayout,
    Module,
    Result,
    Tensor,
    TensorMut,
    ValueSpec,
};
use std::cell::Cell;

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
struct Args {
    source: Global<f64>,
    output: Global<f64, ReadWrite>,
    scratch: Global<f64, ReadWrite>,
    len: u64,
    stride: u64,
    add: u32,
}
#[clumsy_compute::kernel]
/// # Safety
/// CPU-only test. Pointers cover the declared source/destination/scratch extents.
unsafe fn scale(args: Args) {
    for i in 0..args.len as usize {
        let x = args.source.get(i * args.stride as usize);
        args.scratch.set(i, x * 2.);
        let out = args.output;
        let value = args.scratch.get(i);
        out.set(i, if args.add == 0 { value } else { out.get(i) + value });
    }
}
#[clumsy_compute::kernel]
/// # Safety
/// CPU-only test. The preceding scale invocation initializes every scratch value.
unsafe fn finish_scale(args: Args) {
    for i in 0..args.len as usize {
        args.output.set(i, args.scratch.get(i) + f64::from(args.add));
        args.scratch.set(i, f64::NAN);
    }
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
struct BlockArgs {
    source: Global<ScaledF8E4M3FN>,
    parameters: Global<Fp8Header>,
    output: Global<f32, ReadWrite>,
    offset: u64,
    len: u64,
}
#[clumsy_compute::kernel]
/// # Safety
/// CPU-only test. Logical source interval and output are in bounds.
unsafe fn decode(args: BlockArgs) {
    let source = Decoded::<ScaledF8E4M3FN, f32, _, _>::new(args.source, args.parameters);
    for i in 0..args.len as usize {
        args.output.set(i, source.read(args.offset as usize + i));
    }
}
static MODULE: Module = Module::new("test-guarded-kernel");
fn spec(n: usize) -> Result<ValueSpec> {
    ValueSpec::dense::<f64>(&[n], Device::Cpu)
}

#[clumsy_compute_macros::test]
async fn kernel_stages_preserve_dependencies_and_reject_invalid_results() -> Result<()> {
    use clumsy_tensor::{
        GradientSpec,
        operation::{
            BackwardContext,
            Contribution,
            Operation,
            Saved,
            Vjp,
            kernel::stage,
        },
    };
    struct Square(Saved);
    impl Operation for Square {
        const KEY: &'static str = "test.square";
        const INPUTS: &'static [&'static str] = &["x"];
    }
    impl Vjp<1, 1> for Square {
        async fn gradients(
            &self,
            cx: &BackwardContext<'_>,
            [grad]: &[Option<&Tensor>; 1],
            [needed]: [bool; 1],
        ) -> Result<[Contribution; 1]> {
            Ok([match (needed, grad) {
                (false, _) => Contribution::Unrequested,
                (true, None) => Contribution::Zero,
                (true, Some(g)) => Contribution::Value(g.mul(&cx.value(&self.0)?).await?.mul_scalar(2f64).await?),
            }])
        }
    }

    let x = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
    let (a, b) = clumsy_tensor::no_grad(async {
        let a = x.sqr().await?;
        Ok::<_, anyhow::Error>((a.clone(), a.sqr().await?))
    })
    .await?;
    let domain = GradientSpec::dense::<f64>(&[], Device::Cpu)?;
    let saves = Cell::new(0);
    let square = |input: &Tensor, output: Tensor| {
        stage([input], output, domain.clone(), |save| {
            saves.set(saves.get() + 1);
            Ok(Square(save.input(0)?))
        })
    };
    assert!(square(&x, x.clone()).is_err());
    assert!(square(&x, creation::full(0f64, &[2], &Device::Cpu).await?).is_err());
    assert!(
        !clumsy_tensor::no_grad(async { square(&x, a.clone()) })
            .await?
            .requires_grad()
    );
    assert!(!square(&x.detach(), a.clone())?.requires_grad());
    assert!(
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            square(&x, a.clone())
        })
        .await
        .is_err()
    );
    assert_eq!(saves.get(), 0);
    let state = square(&x, a)?;
    let result = square(&state, b)?;
    assert_eq!(saves.get(), 2);
    for (target, expected) in [(&state, 8.), (&x, 32.)] {
        let gradient = clumsy_tensor::autograd::grad(&result, &[target]).await?;
        assert_eq!(gradient[0].as_slice::<f64>()?, [expected]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_kernel_checkpoints_precede_input_and_output_guards() -> Result<()> {
    use std::rc::Rc;
    let kernel = Kernel::new(&Device::Cpu, &MODULE, &scale::TYPED);
    let mut source = TensorMut::from_slice(&[1f64; 3], &[3])?;
    let input = source.to_tensor();
    let updated = Rc::new(Cell::new(false));
    let flag = updated.clone();
    let update = clumsy_runtime::spawn(async move {
        source.fill(3f64).await?;
        flag.set(true);
        Ok::<_, anyhow::Error>(())
    });
    let [output] = unsafe {
        kernel
            .allocate(&[&input], [spec(3)?], &[24], &(), |a, b, s| {
                assert!(updated.get(), "peer must run before binding the input");
                Ok(Args {
                    source: Global::new(a[0].dense()?),
                    output: Global::new_mut(b[0].dense()?),
                    scratch: Global::new_mut(s[0].pointer()?),
                    len: 3,
                    stride: 1,
                    add: 0,
                })
            })
            .await?
    };
    update.await??;
    assert_eq!(output.as_slice::<f64>()?, [6.; 3]);

    let mut target = TensorMut::from_slice(&[7f64; 3], &[3])?;
    let view = target.to_tensor();
    let observed = Rc::new(Cell::new(false));
    let flag = observed.clone();
    let reader = clumsy_runtime::spawn(async move {
        assert_eq!(view.as_slice::<f64>()?, [7.; 3]);
        flag.set(true);
        Ok::<_, anyhow::Error>(())
    });
    unsafe {
        kernel
            .write_into(&[&input], &mut [&mut target], &[24], &(), |a, b, s| {
                assert!(observed.get(), "peer must run before taking the output write guard");
                Ok(Args {
                    source: Global::new(a[0].dense()?),
                    output: Global::new_mut(b[0].dense()?),
                    scratch: Global::new_mut(s[0].pointer()?),
                    len: 3,
                    stride: 1,
                    add: 0,
                })
            })
            .await?;
    }
    reader.await??;
    assert_eq!(target.as_slice::<f64>()?, [6.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_bindings_hold_aliases_and_reuse_packet_and_scratch() -> Result<()> {
    let mut input = TensorMut::from_slice(&[1f64, 2., 3.], &[3])?;
    let source = input.to_tensor();
    let mut output = TensorMut::from_slice(&[0f64; 3], &[3])?;
    let observed = output.to_tensor();
    let kernel = Kernel::new(&Device::Cpu, &MODULE, &scale::TYPED);
    let calls = Cell::new(0);
    let mut destinations = [&mut output];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[&source], &mut destinations, &[24], &(), |a, b, s| {
                calls.set(calls.get() + 1);
                Ok(Args {
                    source: Global::new(a[0].dense()?),
                    output: Global::new_mut(b[0].dense()?),
                    scratch: Global::new_mut(s[0].pointer()?),
                    len: 3,
                    stride: 1,
                    add: 1,
                })
            })
            .await?
    };
    assert_eq!(prepared.launch_decision(), None);
    assert!(observed.as_slice::<f64>().is_err());
    assert!(input.fill(9f64).await.is_err());
    prepared.run()?;
    prepared.run()?;
    assert_eq!(calls.get(), 1);
    assert!(prepared.time(0).is_err());
    assert!(
        prepared.time(1).is_err(),
        "CPU must not substitute wall time for device timing"
    );
    drop(prepared);
    assert_eq!(observed.as_slice::<f64>()?, [4., 8., 12.]);
    input.fill(9f64).await?;
    let mut empty = TensorMut::from_slice::<f64>(&[], &[0])?;
    let mut destinations = [&mut empty];
    let mut prepared = unsafe {
        kernel
            .prepare_into(&[], &mut destinations, &[1024], &(), |_, _, _| {
                calls.set(calls.get() + 1);
                anyhow::bail!("empty binding ran")
            })
            .await?
    };
    prepared.run()?;
    assert!(prepared.time(1).is_err());
    assert_eq!(calls.get(), 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prepared_pair_retains_both_entries_and_initializes_scratch_each_run() -> Result<()> {
    let mut source = TensorMut::from_slice(&[1f64, 2., 3.], &[3])?;
    let input = source.to_tensor();
    let mut output = TensorMut::from_slice(&[f64::NAN; 3], &[3])?;
    let observed = output.to_tensor();
    let kernel = Kernel::new(&Device::Cpu, &MODULE, &scale::TYPED);
    let calls = Cell::new(0);
    let mut outputs = [&mut output];
    // SAFETY: both packets refer only to the guarded input/output and retained
    // scratch. Scale writes every scratch value before finish_scale reads it.
    let mut prepared = unsafe {
        kernel.prepare_dispatches_into(&[&input], &mut outputs, &[24], &(), |a, b, scratch| {
            calls.set(calls.get() + 1);
            let args = Args {
                source: Global::new(a[0].dense()?),
                output: Global::new_mut(b[0].dense()?),
                scratch: Global::new_mut(scratch[0].pointer()?),
                len: 3,
                stride: 1,
                add: 0,
            };
            Ok(clumsy_compute::Passes::new(
                (scale::TYPED, args),
                Some((finish_scale::TYPED, Args { add: 1, ..args })),
            ))
        })?
    };
    assert_eq!(prepared.entry_name(), scale::TYPED.name());
    assert_eq!(prepared.second_entry_name(), Some(finish_scale::TYPED.name()));
    assert_eq!(prepared.launch_decision(), None);
    assert_eq!(prepared.second_launch_decision(), None);
    assert!(observed.as_slice::<f64>().is_err());
    assert!(source.fill(9f64).await.is_err());
    prepared.run()?;
    prepared.run()?;
    assert!(observed.as_slice::<f64>().is_err());
    assert!(source.fill(9f64).await.is_err());
    assert_eq!(calls.get(), 1);
    drop(prepared);
    assert_eq!(observed.as_slice::<f64>()?, [3., 5., 7.]);
    source.fill(9f64).await?;
    assert_eq!(input.as_slice::<f64>()?, [9.; 3]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod native_prepared {
    use super::*;
    use clumsy_compute::{
        TypedKernel,
        launch::{
            LaunchContext,
            LaunchDecision,
            PlanResult,
        },
        ops::Add,
        raw_tensor::MapWork,
    };
    use clumsy_kernels::binary::BinaryArgs;
    use clumsy_tensor::operation::kernel::{
        Input,
        Output,
        Scratch,
    };

    type Packet = BinaryArgs<f32, f32, Add>;
    struct Work {
        original: TypedKernel<Packet, MapWork>,
        binary: MapWork,
        calls: Cell<usize>,
        skip: Cell<bool>,
    }
    fn plan(args: &Packet, work: &Work, context: &LaunchContext<'_>) -> PlanResult {
        work.calls.set(work.calls.get() + 1);
        if work.skip.get() {
            Ok(LaunchDecision::Skip)
        } else {
            work.original.plan(args, &work.binary, context)
        }
    }

    async fn current_work(owner: Device) -> Result<()> {
        let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], &owner).await?;
        let y = Tensor::from_slice_on(&[0.5f32, 1., 1.5, 2.], &[4], &owner).await?;
        let mut output = TensorMut::full(f32::NAN, &[4], &owner).await?;
        let layout = clumsy_kernels::binary::prepare(x.layout(), y.layout())?;
        let original = clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
        let work = Work {
            original,
            binary: layout.work::<f32>()?,
            calls: Cell::new(0),
            skip: Cell::new(false),
        };
        // SAFETY: only the host work/policy changes. The original code and its
        // complete aggregate argument ABI remain paired, and plan delegates its
        // non-skipped launch to the original validated policy.
        let entry = unsafe { TypedKernel::from_raw(original.code(), Some(plan)) };
        let kernel = Kernel::new(&owner, &clumsy_kernels::BINARY, &entry);
        let bind = |inputs: &[Input<'_>], outputs: &[Output<'_>], _: &[Scratch]| -> Result<Packet> {
            Ok(layout
                .bind(
                    inputs[0].dense::<f32>()?,
                    inputs[1].dense::<f32>()?,
                    outputs[0].dense::<f32>()?,
                )
                .with_parameter(Add))
        };
        let mut outputs = [&mut output];
        #[cfg(not(feature = "fastrace"))]
        let initial_prepare = std::time::Instant::now();
        // SAFETY: the ordinary Add packet uses the two guarded initialized
        // inputs and disjoint output; all four elements are in bounds each run.
        let mut prepared = unsafe { kernel.prepare_into(&[&x, &y], &mut outputs, &[], &work, bind).await? };
        #[cfg(not(feature = "fastrace"))]
        let initial_prepare_us = initial_prepare.elapsed().as_secs_f64() * 1e6;
        assert_eq!(work.calls.get(), 1);
        #[cfg(feature = "fastrace")]
        let discovery = clumsy_kernels::profiling::discovery_counters();
        prepared.run()?;
        assert_eq!(work.calls.get(), 2);
        work.skip.set(true);
        let error = prepared.run().expect_err("current work must be replanned");
        assert!(format!("{error:#}").contains("nonempty output kernel skipped initialization"));
        assert_eq!(work.calls.get(), 3);
        work.skip.set(false);
        prepared.run()?;
        assert_eq!(work.calls.get(), 4);
        #[cfg(feature = "fastrace")]
        assert_eq!(clumsy_kernels::profiling::discovery_counters(), discovery);
        drop(prepared);
        assert_eq!(
            output.as_tensor().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            [1.5, 3., 4.5, 6.]
        );
        // Compare ordinary guarded binding/submission against the retained
        // binding on identical buffers. Synchronization, warmup and preparation
        // are outside each host interval; no graph replay enters either path.
        // Instrumented builds exercise discovery assertions instead of reporting
        // host performance with tracing/counter costs mixed into it.
        #[cfg(not(feature = "fastrace"))]
        {
            const REPETITIONS: usize = 256;
            const ROUNDS: usize = 6;
            let mut samples = [[0f64; ROUNDS]; 2];
            for round in 0..ROUNDS {
                let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
                for mode in order {
                    let mut outputs = [&mut output];
                    let elapsed = if mode == 1 {
                        // SAFETY: the same checked Add packet and retained
                        // initialized buffers satisfy every repeated launch.
                        let mut prepared =
                            unsafe { kernel.prepare_into(&[&x, &y], &mut outputs, &[], &work, bind).await? };
                        prepared.run()?;
                        owner.synchronize().await?;
                        let started = std::time::Instant::now();
                        for _ in 0..REPETITIONS {
                            prepared.run()?;
                        }
                        let elapsed = started.elapsed();
                        owner.synchronize().await?;
                        drop(prepared);
                        elapsed
                    } else {
                        // SAFETY: each ordinary binding uses the same valid
                        // inputs and disjoint initialized destination as above.
                        unsafe { kernel.write_into(&[&x, &y], &mut outputs, &[], &work, bind).await? };
                        owner.synchronize().await?;
                        let started = std::time::Instant::now();
                        for _ in 0..REPETITIONS {
                            // SAFETY: write_into acquires fresh guards for the
                            // same valid complete Add invocation on each call.
                            unsafe { kernel.write_into(&[&x, &y], &mut outputs, &[], &work, bind).await? };
                        }
                        let elapsed = started.elapsed();
                        owner.synchronize().await?;
                        elapsed
                    };
                    samples[mode][round] = elapsed.as_secs_f64() * 1e6 / REPETITIONS as f64;
                }
            }
            let mut sorted = samples;
            for values in &mut sorted {
                values.sort_by(f64::total_cmp);
            }
            let ordinary = (sorted[0][ROUNDS / 2 - 1] + sorted[0][ROUNDS / 2]) * 0.5;
            let retained = (sorted[1][ROUNDS / 2 - 1] + sorted[1][ROUNDS / 2]) * 0.5;
            println!(
                "PREPARED_HOST_SUBMISSION owner={owner} initial_prepare_us={initial_prepare_us:.3} repetitions={REPETITIONS} rounds={ROUNDS} ordinary_guarded_us={:?} retained_us={:?} median_retained_over_ordinary={:.3} scope=host_submission_excludes_preparation_and_synchronization graph_replay=false",
                samples[0],
                samples[1],
                retained / ordinary
            );
            assert_eq!(
                output.as_tensor().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
                [1.5, 3., 4.5, 6.]
            );
        }
        owner.synchronize().await
    }

    #[cfg(feature = "cuda")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires CUDA and binary/data images embedded or supplied through CLUMSY_KERNEL_IMAGES"]
    async fn cuda_prepared_entry_replans_current_work_without_discovery() -> Result<()> {
        current_work(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
    }

    #[cfg(feature = "hip")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires HIP and binary/data images embedded or supplied through CLUMSY_KERNEL_IMAGES"]
    async fn hip_prepared_entry_replans_current_work_without_discovery() -> Result<()> {
        current_work(clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
    }
}

#[clumsy_compute_macros::test]
async fn guarded_dense_origins_scratch_and_direct_destinations() -> Result<()> {
    let x = Tensor::from_slice(&[99f64, 1., 99., 2., 99., 3., 99.], &[7])?.view(DynLayout::strided(&[3], &[2])?, 1)?;
    let kernel = Kernel::new(&Device::Cpu, &MODULE, &scale::TYPED);
    assert!(kernel.native_available()?);
    let [output] = unsafe {
        kernel
            .allocate(&[&x], [spec(3)?], &[24], &(), |a, b, s| {
                assert!(!b[0].is_initialized());
                assert_eq!(a[0].logical_offset(), 1);
                assert_eq!(s[0].num_bytes(), 24);
                Ok(Args {
                    source: Global::new(a[0].dense()?),
                    output: Global::new_mut(b[0].dense()?),
                    scratch: Global::new_mut(s[0].pointer()?),
                    len: 3,
                    stride: 2,
                    add: 0,
                })
            })
            .await?
    };
    assert_eq!(output.as_slice::<f64>()?, [2., 4., 6.]);
    assert!(!output.shares_storage(&x));
    let [mut target] = unsafe {
        kernel
            .allocate_mut(&[&x], [spec(3)?], &[24], &(), |a, b, s| {
                assert!(!b[0].is_initialized());
                Ok(Args {
                    source: Global::new(a[0].dense()?),
                    output: Global::new_mut(b[0].dense()?),
                    scratch: Global::new_mut(s[0].pointer()?),
                    len: 3,
                    stride: 2,
                    add: 0,
                })
            })
            .await?
    };
    assert_eq!(target.as_slice::<f64>()?, [2., 4., 6.]);
    let retained = target.to_tensor();
    for add in [0, 1] {
        unsafe {
            kernel
                .write_into(&[&x], &mut [&mut target], &[24], &(), |a, b, s| {
                    assert!(b[0].is_initialized());
                    Ok(Args {
                        source: Global::new(a[0].dense()?),
                        output: Global::new_mut(b[0].dense()?),
                        scratch: Global::new_mut(s[0].pointer()?),
                        len: 3,
                        stride: 2,
                        add,
                    })
                })
                .await?;
        }
    }
    assert!(retained.shares_storage(&target));
    assert_eq!(retained.as_slice::<f64>()?, [4., 8., 12.]);
    assert_eq!(x.get::<f64>(&[1])?, 2.);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn encoded_bindings_keep_physical_blocks_and_logical_origins() -> Result<()> {
    let mut codes = [clumsy_tensor::F8E4M3FN::from_f32(2.); 64];
    codes[32..].fill(clumsy_tensor::F8E4M3FN::from_f32(12.));
    let x = clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice(&codes, &[64])?, 0.5)
        .await?
        .view(DynLayout::contiguous(&[4])?, 30)?;
    let [y] = unsafe {
        Kernel::new(&Device::Cpu, &MODULE, &decode::TYPED)
            .allocate(
                &[&x],
                [ValueSpec::dense::<f32>(&[4], Device::Cpu)?],
                &[],
                &(),
                |a, b, _| {
                    assert_eq!(a[0].num_bytes(), 80);
                    assert!(a[0].dense::<f32>().is_err());
                    Ok(BlockArgs {
                        source: Global::new(a[0].encoded::<ScaledF8E4M3FN>()?),
                        parameters: Global::new(a[0].encoded_parameters::<ScaledF8E4M3FN>()?),
                        output: Global::new_mut(b[0].dense()?),
                        offset: a[0].logical_offset() as u64,
                        len: 4,
                    })
                },
            )
            .await?
    };
    assert_eq!(y.as_slice::<f32>()?, [1., 1., 6., 6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_calls_and_aliases_fail_without_writing_and_empty_calls_do_not_bind() -> Result<()> {
    let kernel = Kernel::new(&Device::Cpu, &MODULE, &scale::TYPED);
    let mut target = TensorMut::from_slice(&[7f64; 3], &[3])?;
    let source = target.to_tensor();
    let called = Cell::new(false);
    assert!(
        unsafe {
            kernel
                .write_into(&[&source], &mut [&mut target], &[], &(), |_, _, _| {
                    called.set(true);
                    anyhow::bail!("must not bind")
                })
                .await
        }
        .is_err()
    );
    assert!(!called.get());
    assert_eq!(target.as_slice::<f64>()?, [7.; 3]);
    let held = source.as_slice::<f64>()?;
    assert!(
        unsafe {
            kernel
                .write_into(&[], &mut [&mut target], &[], &(), |_, _, _| {
                    called.set(true);
                    anyhow::bail!("held output")
                })
                .await
        }
        .is_err()
    );
    drop(held);
    let [empty] = unsafe {
        kernel
            .allocate(&[], [spec(0)?], &[256], &(), |_, _, _| {
                called.set(true);
                anyhow::bail!("empty output")
            })
            .await?
    };
    assert_eq!(empty.numel(), 0);
    assert!(!called.get());
    let [empty_mut] = unsafe {
        kernel
            .allocate_mut(&[], [spec(0)?], &[256], &(), |_, _, _| {
                called.set(true);
                anyhow::bail!("empty mutable output")
            })
            .await?
    };
    assert_eq!(empty_mut.numel(), 0);
    assert!(!called.get());
    let mut invalid_mut = spec(3)?;
    invalid_mut.offset = 1;
    assert!(
        unsafe {
            kernel
                .allocate_mut(&[], [invalid_mut], &[], &(), |_, _, _| {
                    called.set(true);
                    anyhow::bail!("invalid mutable output")
                })
                .await
        }
        .is_err()
    );
    assert!(!called.get());
    let mut invalid = spec(3)?;
    invalid.offset = 1;
    assert!(
        unsafe {
            kernel
                .allocate(&[], [invalid], &[], &(), |_, _, _| {
                    called.set(true);
                    anyhow::bail!("invalid output")
                })
                .await
        }
        .is_err()
    );
    assert!(!called.get());
    let error = unsafe {
        kernel
            .allocate(&[&source], [spec(3)?], &[], &(), |_, _, _| {
                clumsy_runtime::block_on(target.fill(9f64))?;
                anyhow::bail!("must not mutate a held input")
            })
            .await
    }
    .unwrap_err();
    assert!(format!("{error:#}").contains("borrow"));
    assert_eq!(target.as_slice::<f64>()?, [7.; 3]);
    Ok(())
}
