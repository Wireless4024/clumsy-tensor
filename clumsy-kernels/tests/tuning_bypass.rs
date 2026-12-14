//! Native bypass and enabled heuristic use identical current argument bindings.
#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::{
    Context,
    Result,
};
use clumsy_compute::memory::Global;
use clumsy_kernels::{
    Image,
    ModuleRuntime,
    NN,
    TuningLevel,
    autotune::{
        TuningCache,
        TuningOptions,
        execute_heuristic,
    },
    gemm::GemmImpl,
    nn::arguments::MatmulArgs,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

fn images() -> Result<Vec<Image>> {
    let directory =
        std::env::var_os("CLUMSY_GEMM_IMAGES").context("set CLUMSY_GEMM_IMAGES to the NN artifacts under test")?;
    Image::from_directory(std::path::Path::new(&directory))
}

#[cfg(feature = "fastrace")]
fn tuning_counts() -> [u64; 10] {
    let counts = clumsy_kernels::profiling::discovery_counters();
    [
        counts.tuning_module_lookups,
        counts.tuning_family_lookups,
        counts.tuning_keys,
        counts.tuning_candidates,
        counts.tuning_fingerprints,
        counts.tuning_disk_setups,
        counts.tuning_disk_reads,
        counts.tuning_disk_writes,
        counts.tuning_timers,
        counts.tuning_measurements,
    ]
}

macro_rules! native {
    ($name:ident, $backend:ident, $context:ident) => {
        #[test]
        #[ignore = "requires the native GPU and current NN images in CLUMSY_GEMM_IMAGES"]
        fn $name() -> Result<()> {
            use clumsy_kernels::{Modules, $backend::{
                $context,
            }};
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            // Keep this empty, memory-only bucket with one execution owner so
            // ambient persisted winners cannot change the compared heuristic.
            let cache = Rc::new(RefCell::new(TuningCache::<GemmImpl>::default()));
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let (m, n, k) = (64, 128, 16);
            let lhs = stream.clone_htod(&vec![1f32; m * k])?;
            let rhs = stream.clone_htod(&vec![0.5f32; k * n])?;
            let mut output = stream.clone_htod(&vec![0f32; m * n])?;
            let (lhs_address, lhs_guard) = lhs.device_ptr(&stream)?;
            let (rhs_address, rhs_guard) = rhs.device_ptr(&stream)?;
            let (output_address, output_guard) = output.device_ptr_mut(&stream)?;
            let args = MatmulArgs {
                lhs: Global::new(lhs_address as *const f32),
                rhs: Global::new(rhs_address as *const f32),
                output: Global::new_mut(output_address as *mut f32),
                len: (m * n) as u64,
                m: m as u64,
                n: n as u64,
                k: k as u64,
                lhs_strides: [k as u64, 1],
                rhs_strides: [n as u64, 1],
                axes: Global::new(core::ptr::null()),
                batch_rank: 0,
            };
            // SAFETY: current initialized inputs and disjoint output remain
            // guarded on this runtime's stream through every submission.
            let bypass = unsafe { execute_heuristic::<GemmImpl>(&mut runtime, &args)? };
            let enabled = unsafe {
                runtime.execute_tuned::<GemmImpl>(&cache, &args, TuningOptions::new(TuningLevel::Heuristic))?
            };
            assert_eq!(bypass, enabled, "both paths must select the ordinary heuristic");
            stream.synchronize()?;

            #[cfg(feature = "fastrace")]
            {
                let before = tuning_counts();
                for _ in 0..3 {
                    // SAFETY: the same guarded complete invocation is repeated.
                    unsafe { execute_heuristic::<GemmImpl>(&mut runtime, &args)? };
                }
                assert_eq!(tuning_counts(), before);
            }

            #[cfg(not(feature = "fastrace"))]
            {
                const ROUNDS: usize = 6;
                const REPETITIONS: usize = 256;
                let mut samples = [[0f64; ROUNDS]; 2];
                for round in 0..ROUNDS {
                    for mode in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                        let mut submit = || -> Result<()> {
                            // SAFETY: both paths bind the same valid packet and
                            // stream, with all pointees guarded through enqueue.
                            unsafe {
                                if mode == 0 {
                                    runtime.execute_tuned::<GemmImpl>(
                                        &cache,
                                        &args,
                                        TuningOptions::new(TuningLevel::Heuristic),
                                    )?;
                                } else {
                                    execute_heuristic::<GemmImpl>(&mut runtime, &args)?;
                                }
                            }
                            Ok(())
                        };
                        submit()?;
                        stream.synchronize()?;
                        let started = std::time::Instant::now();
                        for _ in 0..REPETITIONS {
                            submit()?;
                        }
                        let elapsed = started.elapsed();
                        stream.synchronize()?;
                        samples[mode][round] = elapsed.as_secs_f64() * 1e6 / REPETITIONS as f64;
                    }
                }
                let mut sorted = samples;
                for values in &mut sorted {
                    values.sort_by(f64::total_cmp);
                }
                let enabled_us = (sorted[0][ROUNDS / 2 - 1] + sorted[0][ROUNDS / 2]) * 0.5;
                let bypass_us = (sorted[1][ROUNDS / 2 - 1] + sorted[1][ROUNDS / 2]) * 0.5;
                println!(
                    "TUNING_BYPASS_HOST backend={} choice={bypass:?} shape={m}x{n}x{k} repetitions={REPETITIONS} rounds={ROUNDS} enabled_heuristic_us={:?} bypass_us={:?} median_bypass_over_enabled={:.3} scope=module_runtime_host_submission_setup_and_sync_excluded graph_replay=false",
                    stringify!($backend), samples[0], samples[1], bypass_us / enabled_us
                );
            }
            drop((lhs_guard, rhs_guard, output_guard));
            assert!(stream.clone_dtoh(&output)?.iter().all(|&value| value == 8.));
            Ok(())
        }
    };
}

#[cfg(feature = "cuda")]
native!(cuda_bypass_and_enabled_heuristic_share_bindings, cuda, CudaContext);
#[cfg(feature = "hip")]
native!(hip_bypass_and_enabled_heuristic_share_bindings, hip, HipContext);
