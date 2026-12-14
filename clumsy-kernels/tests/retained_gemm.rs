//! Prepared candidate repetitions retain entries, while new invocations rebind buffers.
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
    autotune::AutotunableImpl,
    gemm::GemmImpl,
    nn::arguments::MatmulArgs,
};

fn images() -> Result<Vec<Image>> {
    let path =
        std::env::var_os("CLUMSY_GEMM_IMAGES").context("set CLUMSY_GEMM_IMAGES to the NN artifacts under test")?;
    Image::from_directory(std::path::Path::new(&path))
}

macro_rules! native_bf16_edges {
    ($name:ident, $backend:ident, $context:ident) => {
        #[test]
        #[ignore = "requires a native GPU and CLUMSY_GEMM_IMAGES with its NN artifact"]
        fn $name() -> Result<()> {
            use clumsy_compute::{
                BF16,
                launch::LaunchDecision,
                nn::Gemm,
            };
            use clumsy_kernels::{
                Modules,
                nn::{
                    arguments::WideMatmulArgs,
                    matmul::{
                        GemmLaunch,
                        MatmulChoice,
                    },
                },
                $backend::$context,
            };
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let legacy = std::env::var_os("CLUMSY_GEMM_EXPECT_LEGACY").is_some();
            for (m, n, k, workgroup_count) in [
                (1usize, 128usize, 96usize, 0),
                (42, 12288, 4096, 0),
                (42, 4096, 12288, 0),
                (65, 256, 96, 1),
            ] {
                for bt in [false, true] {
                    let av = |row: usize, p: usize| ((row * 3 + p * 5) % 7) as i32 - 3;
                    let bv = |p: usize, col: usize| ((p * 5 + col * 11) % 5) as i32 - 2;
                    let a: Vec<u16> = (0..m * k)
                        .map(|i| BF16::from_f32(av(i / k, i % k) as f32 / 8.).to_bits())
                        .collect();
                    let b: Vec<u16> = (0..n * k)
                        .map(|i| {
                            let (p, col) = if bt { (i % k, i / k) } else { (i / n, i % n) };
                            BF16::from_f32(bv(p, col) as f32 / 8.).to_bits()
                        })
                        .collect();
                    let lhs = stream.clone_htod(&a)?;
                    let rhs = stream.clone_htod(&b)?;
                    const GUARD: usize = 128;
                    let mut output = stream.clone_htod(&vec![0xa5a5u16; m * n + 2 * GUARD])?;
                    let (la, lg) = lhs.device_ptr(&stream)?;
                    let (ra, rg) = rhs.device_ptr(&stream)?;
                    let (oa, og) = output.device_ptr_mut(&stream)?;
                    let args: WideMatmulArgs<BF16> = WideMatmulArgs {
                        lhs: Global::new(la as *const BF16),
                        rhs: Global::new(ra as *const BF16),
                        output: Global::new_mut((oa + (GUARD * size_of::<u16>()) as u64) as *mut BF16),
                        len: (m * n) as u64,
                        m: m as u64,
                        n: n as u64,
                        k: k as u64,
                        lhs_strides: [k as u64, 1],
                        rhs_strides: if bt { [1, k as u64] } else { [n as u64, 1] },
                        axes: Global::new(core::ptr::null()),
                        batch_rank: 0,
                    };
                    let choice = runtime
                        .dense_kernel(&args, Gemm::default())?
                        .context("BF16 kernel")?;
                    let work = GemmLaunch { workgroup_count };
                    let (plan, abi) = match &choice {
                        MatmulChoice::Alu(kernel) => {
                            anyhow::ensure!(
                                legacy,
                                "M-only edge unexpectedly selected scalar/ALU: {}",
                                choice.name()
                            );
                            let plan = runtime.plan(kernel, &args, &work)?;
                            // An older image can safely execute its established ALU contract.
                            unsafe {
                                runtime.launch(kernel, &args, &work)?;
                            }
                            (plan, size_of_val(&args))
                        }
                        MatmulChoice::Mma { kernel, .. } => {
                            let plan = runtime.plan(kernel, &args, &work)?;
                            // Typed packet, disjoint live operands and access guards cover the enqueue.
                            unsafe {
                                runtime.launch(kernel, &args, &work)?;
                            }
                            (plan, size_of_val(&args))
                        }
                        MatmulChoice::NarrowMma { kernel, args: narrow } => {
                            let plan = runtime.plan(kernel, narrow, &work)?;
                            // Coordinate narrowing retains the wide storage spans and guards.
                            unsafe {
                                runtime.launch(kernel, narrow, &work)?;
                            }
                            (plan, size_of_val(narrow))
                        }
                    };
                    assert_eq!(matches!(choice, MatmulChoice::Alu(_)), legacy);
                    assert!(matches!(plan, LaunchDecision::Run(_)));
                    println!(
                        "BF16_M_EDGE_AUTO backend={} m={m} n={n} k={k} bt={bt} entry={} abi={abi} plan={plan:?}",
                        stringify!($backend),
                        choice.name()
                    );
                    drop((lg, rg, og));
                    let actual = stream.clone_dtoh(&output)?;
                    assert!(
                        actual[..GUARD]
                            .iter()
                            .chain(actual[GUARD + m * n..].iter())
                            .all(|&x| x == 0xa5a5)
                    );
                    for row in 0..m {
                        let row_sum = (0..k).map(|p| av(row, p)).sum::<i32>();
                        for col in 0..n {
                            // bv is constant along K; this independent exact contraction avoids
                            // repeating the device loop for every large projection output.
                            let numerator: i32 = row_sum * bv(0, col);
                            assert_eq!(
                                actual[GUARD + row * n + col],
                                BF16::from_f32(numerator as f32 / 64.).to_bits()
                            );
                        }
                    }
                    assert_eq!(stream.clone_dtoh(&lhs)?, a);
                    assert_eq!(stream.clone_dtoh(&rhs)?, b);
                }
            }
            Ok(())
        }
    };
}

#[cfg(feature = "cuda")]
native_bf16_edges!(cuda_bf16_m_edges_use_native_image_and_guard_outputs, cuda, CudaContext);
#[cfg(feature = "hip")]
native_bf16_edges!(hip_bf16_m_edges_use_native_image_and_guard_outputs, hip, HipContext);

macro_rules! native {
    ($name:ident, $backend:ident, $context:ident) => {
        #[test]
        #[ignore = "requires the native GPU and CLUMSY_GEMM_IMAGES with its NN artifact"]
        fn $name() -> Result<()> {
            use clumsy_kernels::{
                Modules,
                $backend::$context,
            };
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let (m, n, k) = (128, 128, 512);
            for value in [1_f32, 3_f32] {
                let lhs = stream.clone_htod(&vec![value; m * k])?;
                let rhs = stream.clone_htod(&vec![0.5_f32; k * n])?;
                let mut output = stream.clone_htod(&vec![0_f32; m * n])?;
                for candidate in [
                    GemmImpl::Reference,
                    GemmImpl::SplitK {
                        partitions: 2,
                        fused: false,
                    },
                    GemmImpl::SplitK {
                        partitions: 2,
                        fused: true,
                    },
                ] {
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
                    let Some(mut prepared) = candidate.prepare(&mut runtime, &args)? else {
                        assert_ne!(candidate, GemmImpl::Reference, "reference entry is required");
                        println!(
                            "RETAINED_GEMM_UNSUPPORTED backend={} candidate={candidate:?}",
                            stringify!($backend)
                        );
                        continue;
                    };
                    #[cfg(feature = "fastrace")]
                    let before = clumsy_kernels::profiling::discovery_counters();
                    for _ in 0..3 {
                        // Inputs and output are disjoint, their guards cover every
                        // enqueue, and each candidate resets its own scratch.
                        unsafe { candidate.run(&mut runtime, &mut prepared)? };
                    }
                    #[cfg(feature = "fastrace")]
                    assert_eq!(before, clumsy_kernels::profiling::discovery_counters());
                    drop((lhs_guard, rhs_guard, output_guard));
                    assert!(
                        stream
                            .clone_dtoh(&output)?
                            .iter()
                            .all(|&x| x == value * k as f32 * 0.5)
                    );
                    println!(
                        "RETAINED_GEMM_PASS backend={} candidate={candidate:?} input={value}",
                        stringify!($backend)
                    );
                }
            }
            Ok(())
        }
    };
}

#[cfg(feature = "cuda")]
native!(
    cuda_prepared_candidates_retain_entries_and_rebind_inputs,
    cuda,
    CudaContext
);
#[cfg(feature = "hip")]
native!(
    hip_prepared_candidates_retain_entries_and_rebind_inputs,
    hip,
    HipContext
);

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and CLUMSY_GEMM_IMAGES with its NN artifact"]
fn hip_transposed_heuristic_selects_direct_and_preserves_fallbacks() -> Result<()> {
    use clumsy_kernels::{
        Modules,
        autotune::execute_heuristic,
        hip::HipContext,
    };
    let context = HipContext::new(0)?;
    let stream = context.new_stream()?;
    let mut modules = Modules::with_images(context, images()?)?;
    let mut runtime = ModuleRuntime::hip(&NN, &mut modules, &stream);
    // Complete tiles, a misaligned output, tails, a short row domain and the
    // tuner's existing K16 exclusion exercise the actual prepared route.
    for (m, n, k, offset, expected_choice) in [
        (128usize, 256usize, 48usize, 4usize, GemmImpl::Direct),
        (128, 256, 48, 1, GemmImpl::Shared64),
        (65, 132, 49, 4, GemmImpl::Shared64),
        (32, 128, 48, 4, GemmImpl::Reference),
        (128, 256, 16, 4, GemmImpl::Reference),
    ] {
        let av = |row: usize, p: usize| ((row * 7 + p * 3 + 5) % 17) as i32 - 8;
        let bv = |p: usize, col: usize| ((p * 5 + col * 11 + 3) % 13) as i32 - 6;
        let a: Vec<f32> = (0..m * k).map(|i| av(i / k, i % k) as f32 / 8.).collect();
        let b: Vec<f32> = (0..n * k).map(|i| bv(i % k, i / k) as f32 / 8.).collect();
        let lhs = stream.clone_htod(&a)?;
        let rhs = stream.clone_htod(&b)?;
        let mut output = stream.clone_htod(&vec![99_f32; offset + m * n + 4])?;
        let (lhs_address, lhs_guard) = lhs.device_ptr(&stream)?;
        let (rhs_address, rhs_guard) = rhs.device_ptr(&stream)?;
        let (output_address, output_guard) = output.device_ptr_mut(&stream)?;
        let args = MatmulArgs {
            lhs: Global::new(lhs_address as *const f32),
            rhs: Global::new(rhs_address as *const f32),
            output: Global::new_mut((output_address + (offset * size_of::<f32>()) as u64) as *mut f32),
            len: (m * n) as u64,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lhs_strides: [k as u64, 1],
            rhs_strides: [1, k as u64],
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        };
        // SAFETY: guarded, initialized dense inputs and disjoint guarded output
        // cover this packet and remain alive through the stream's submission.
        let choice = unsafe { execute_heuristic::<GemmImpl>(&mut runtime, &args)? };
        assert_eq!(choice, expected_choice);
        drop((lhs_guard, rhs_guard, output_guard));
        let actual = stream.clone_dtoh(&output)?;
        assert!(actual[..offset].iter().all(|&x| x == 99.));
        assert!(actual[offset + m * n..].iter().all(|&x| x == 99.));
        for row in 0..m {
            for col in 0..n {
                // Every partial dyadic sum is exactly representable in F32.
                let numerator: i32 = (0..k).map(|p| av(row, p) * bv(p, col)).sum();
                assert_eq!(actual[offset + row * n + col], numerator as f32 / 64.);
            }
        }
        assert_eq!(stream.clone_dtoh(&lhs)?, a);
        assert_eq!(stream.clone_dtoh(&rhs)?, b);
        println!("DIRECT_BT_HEURISTIC_PASS shape={m}x{n}x{k} offset={offset} choice={choice:?}");
    }
    Ok(())
}
