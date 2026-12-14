//! Public selection, resource planning and arithmetic of small-output BT ALU entries.
#![cfg(any(feature = "cuda", feature = "hip"))]

use anyhow::{
    Context,
    Result,
};
use clumsy_kernels::Image;

fn images() -> Result<Vec<Image>> {
    let path =
        std::env::var_os("CLUMSY_GEMM_IMAGES").context("set CLUMSY_GEMM_IMAGES to the NN artifacts under test")?;
    Image::from_directory(std::path::Path::new(&path))
}

macro_rules! native {
    ($name:ident, $backend:ident, $context:ident, $f16_half:expr) => {
        #[test]
        #[ignore = "requires a native GPU and CLUMSY_GEMM_IMAGES with its NN artifact"]
        fn $name() -> Result<()> {
            use clumsy_compute::{
                BF16, Cast, F8E4M3FN, F8E5M2, F16, FusedMulAdd,
                launch::LaunchDecision, memory::Global, nn::Gemm,
            };
            use clumsy_kernels::{
                ModuleRuntime, Modules, NN,
                nn::{arguments::WideMatmulArgs, matmul::{GemmLaunch, MatmulChoice, alu::AluMatmulKernel}},
                $backend::$context,
            };
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let units = runtime.gpu().compute_unit_count as usize;
            assert!(units > 0);
            let n = 16 * units + 1; // A useful output budget and an N tail that rejects MMA.
            let unavailable = std::env::var_os("CLUMSY_GEMM_EXPECT_SMALL_UNAVAILABLE").is_some();
            macro_rules! check {
                ($storage:ty, $bits:ty, $half:expr, $shared:expr) => {
                    for (m, n, k, aoff, boff, workgroup_count, eligible, overflow) in [
                        (42usize, n, 64usize, 0usize, 0usize, 0, true, false),
                        (42, n, 128, 4, 4, 1, true, false),
                        (8, 64 * units + 1, 64, 0, 0, 0, true, false),
                        (7, 96 * units + 1, 64, 0, 0, 0, false, false),
                        (42, n, 60, 0, 0, 0, false, false),
                        (42, n, 65, 0, 0, 0, false, false),
                        (42, n, 64, 1, 0, 0, false, false),
                        (42, n, 64, 0, 1, 0, false, false),
                        (42, 63, 64, 0, 0, 0, false, false),
                        (4096, 15, 64, 0, 0, 0, false, false),
                        (42, n, 128, 0, 0, 0, true, true),
                    ] {
                        const GUARD: usize = 128;
                        let mut a = vec![0x3c as $bits; 2 * GUARD + aoff + m * k];
                        let mut b = vec![0x3c as $bits; 2 * GUARD + boff + n * k];
                        for row in 0..m {
                            for p in 0..k {
                                let value = if overflow {
                                    if p < 2 { 448. } else { 0. }
                                } else { ((row * 3 + p * 5) % 11) as f32 / 4. - 1. };
                                a[GUARD + aoff + row * k + p] = <$storage>::from_f32(value).to_bits();
                            }
                        }
                        for col in 0..n {
                            for p in 0..k {
                                let value = if overflow {
                                    match p { 0 => 448., 1 => -448., _ => 0. }
                                } else { ((p * 7 + col * 3) % 13) as f32 / 4. - 1.5 };
                                b[GUARD + boff + col * k + p] = <$storage>::from_f32(value).to_bits();
                            }
                        }
                        let lhs = stream.clone_htod(&a)?;
                        let rhs = stream.clone_htod(&b)?;
                        let poison = 0xa5 as $bits;
                        let mut output = stream.clone_htod(&vec![poison; 2 * GUARD + m * n])?;
                        let (la, lg) = lhs.device_ptr(&stream)?;
                        let (ra, rg) = rhs.device_ptr(&stream)?;
                        let (oa, og) = output.device_ptr_mut(&stream)?;
                        let args = WideMatmulArgs::<$storage> {
                            lhs: Global::new((la + ((GUARD + aoff) * size_of::<$bits>()) as u64) as *const $storage),
                            rhs: Global::new((ra + ((GUARD + boff) * size_of::<$bits>()) as u64) as *const $storage),
                            output: Global::new_mut((oa + (GUARD * size_of::<$bits>()) as u64) as *mut $storage),
                            len: (m * n) as u64, m: m as u64, n: n as u64, k: k as u64,
                            lhs_strides: [k as u64, 1], rhs_strides: [1, k as u64],
                            axes: Global::new(core::ptr::null()), batch_rank: 0,
                        };
                        let op = Gemm { reduced_precision: false, reduced_accumulator_precision: $half };
                        let choice = runtime.dense_kernel(&args, op)?.context("small BT GEMM kernel")?;
                        let MatmulChoice::Alu(kernel) = choice else {
                            anyhow::bail!("N tail unexpectedly selected {}", choice.name());
                        };
                        let ordinary = <$storage>::alu_kernel(op).unwrap();
                        let selected = eligible && !unavailable;
                        let expected = if selected { format!("{}_bt_small", ordinary.name()) }
                            else { ordinary.name().to_owned() };
                        assert_eq!(kernel.name(), expected);
                        let work = GemmLaunch { workgroup_count };
                        let LaunchDecision::Run(plan) = runtime.plan(&kernel, &args, &work)? else {
                            anyhow::bail!("nonempty small BT fallback skipped");
                        };
                        assert_eq!(plan.config.dynamic_shared_bytes, if selected { $shared } else { 0 });
                        if selected {
                            assert_eq!(plan.config.workgroup_size, [32, 1, 1]);
                            if workgroup_count == 0 {
                                assert_eq!(plan.config.workgroup_count, [(m.div_ceil(8) * n.div_ceil(16)) as u32, 1, 1]);
                            }
                        }
                        if workgroup_count > 0 { assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]); }
                        // Live disjoint buffers and their access guards cover this typed enqueue.
                        unsafe { runtime.launch(&kernel, &args, &work)?; }
                        drop((lg, rg, og));
                        let actual = stream.clone_dtoh(&output)?;
                        assert!(actual[..GUARD].iter().chain(actual[GUARD + m * n..].iter()).all(|&x| x == poison));
                        for row in 0..m {
                            for col in 0..n {
                                let mut sum = 0_f32;
                                for p in 0..k {
                                    let a = <$storage>::from_bits(a[GUARD + aoff + row * k + p]).to_f32();
                                    let b = <$storage>::from_bits(b[GUARD + boff + col * k + p]).to_f32();
                                    sum = if $half {
                                        F16::from_f32(a).mul_add(F16::from_f32(b), F16::from_f32(sum)).to_f32()
                                    } else { a.mul_add(b, sum) };
                                }
                                if overflow { assert_eq!(sum.is_infinite(), $half); }
                                // GEMM uses Cast's finite-saturating FP8 conversion after accumulation.
                                assert_eq!(actual[GUARD + row * n + col], sum.conv::<$storage>().to_bits(),
                                    "{} {m}x{n}x{k} ({row},{col})", kernel.name());
                            }
                        }
                        assert_eq!(stream.clone_dtoh(&lhs)?, a);
                        assert_eq!(stream.clone_dtoh(&rhs)?, b);
                        println!("ALU_BT_SMALL_AUTO backend={} entry={} m={m} n={n} k={k} aoff={aoff} boff={boff} eligible={eligible} unavailable={unavailable} overflow={overflow} plan={plan:?}", stringify!($backend), kernel.name());
                    }
                };
            }
            if let Some(half) = $f16_half {
                check!(F16, u16, half, 1024);
            } else {
                check!(BF16, u16, false, 1024);
                check!(F8E4M3FN, u8, false, 640);
                check!(F8E4M3FN, u8, true, 640);
                check!(F8E5M2, u8, false, 640);
                check!(F8E5M2, u8, true, 640);
            }
            Ok(())
        }
    };
}
#[cfg(feature = "cuda")]
native!(cuda_small_transposed_alu_selection_and_outputs, cuda, CudaContext, None);
#[cfg(feature = "cuda")]
native!(
    cuda_small_transposed_f16_half_selection_and_outputs,
    cuda,
    CudaContext,
    Some(true)
);
#[cfg(feature = "cuda")]
native!(
    cuda_small_transposed_f16_full_selection_and_outputs,
    cuda,
    CudaContext,
    Some(false)
);
#[cfg(feature = "hip")]
native!(hip_small_transposed_alu_selection_and_outputs, hip, HipContext, None);
#[cfg(feature = "hip")]
native!(
    hip_small_transposed_f16_half_selection_and_outputs,
    hip,
    HipContext,
    Some(true)
);
#[cfg(feature = "hip")]
native!(
    hip_small_transposed_f16_full_selection_and_outputs,
    hip,
    HipContext,
    Some(false)
);

macro_rules! singleton {
    ($name:ident, $backend:ident, $context:ident) => {
        #[test]
        #[ignore = "requires a native GPU and CLUMSY_GEMM_IMAGES with NN MMA and small BT entries"]
        fn $name() -> Result<()> {
            use clumsy_compute::{BF16, DynLayout, F16, launch::LaunchDecision, nn::Gemm};
            use clumsy_kernels::{
                ModuleRuntime, Modules, NN,
                nn::{PreparedMatmul, matmul::{GemmLaunch, MatmulChoice}},
                $backend::$context,
            };
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let units = runtime.gpu().compute_unit_count as usize;
            assert!(units > 0);
            macro_rules! check {
                ($storage:ty, $half:expr) => {
                    for (bt, n, small) in [(false, 128usize, false), (true, 128, false), (true, 16 * units + 1, true)] {
                        if $half && !small { continue; }
                        let (m, k) = (42usize, 64usize);
                        let rs = if bt { [1, k] } else { [n, 1] };
                        let prepared = PreparedMatmul::new(
                            &DynLayout::strided(&[1, 1, m, k], &[usize::MAX, usize::MAX, k, 1])?,
                            &DynLayout::strided(&[1, k, n], &[usize::MAX, rs[0], rs[1]])?,
                        )?;
                        let flat = PreparedMatmul::new(
                            &DynLayout::contiguous(&[m, k])?,
                            &DynLayout::strided(&[k, n], &rs)?,
                        )?;
                        assert!(prepared.output_layout().dims().eq([1, 1, m, n]));
                        assert!(prepared.metadata().is_empty());
                        assert!(prepared.traversal().batch_dims.is_empty());
                        assert_eq!(prepared.traversal(), flat.traversal());
                        let operation = Gemm { reduced_precision: false, reduced_accumulator_precision: $half };
                        // The exact fixture varies both inputs along K. Every partial
                        // sum is representable even in F16, independently of MMA grouping.
                        let av = |row: usize, p: usize| ((row * 3 + p * 5) % 7) as i32 - 3;
                        let bv = |p: usize, col: usize| ((p * 7 + col * 3) % 5) as i32 - 2;
                        for varied in [false, true] {
                            const GUARD: usize = 128;
                            const ORIGIN: usize = GUARD + 8;
                            let mut a = vec![0x3c3cu16; ORIGIN + m * k + GUARD];
                            let mut b = vec![0x3c3cu16; ORIGIN + n * k + GUARD];
                            let sample = |index: usize, salt: usize| {
                                (((index * 17 + salt) % 1021) as f32 - 510.) / 257.
                                    * 2f32.powi(((index * 7 + salt) % 7) as i32 - 3)
                            };
                            for row in 0..m {
                                for p in 0..k {
                                    let value = if varied { sample(row * k + p, 17) } else { av(row, p) as f32 / 8. };
                                    a[ORIGIN + row * k + p] = <$storage>::from_f32(value).to_bits();
                                }
                            }
                            for col in 0..n {
                                for p in 0..k {
                                    let value = if varied { sample(p * n + col, 731) } else { bv(p, col) as f32 / 8. };
                                    b[ORIGIN + if bt { col * k + p } else { p * n + col }] = <$storage>::from_f32(value).to_bits();
                                }
                            }
                            let lhs = stream.clone_htod(&a)?;
                            let rhs = stream.clone_htod(&b)?;
                            let (la, lg) = lhs.device_ptr(&stream)?;
                            let (ra, rg) = rhs.device_ptr(&stream)?;
                            let mut results = Vec::new();
                            let mut selected = Vec::new();
                            for layout in [&prepared, &flat] {
                                let poison = 0xa5a5u16;
                                let mut output = stream.clone_htod(&vec![poison; 2 * GUARD + m * n])?;
                                let (oa, og) = output.device_ptr_mut(&stream)?;
                                let args = layout.bind::<$storage>(
                                    (la + (ORIGIN * 2) as u64) as *const $storage,
                                    (ra + (ORIGIN * 2) as u64) as *const $storage,
                                    (oa + (GUARD * 2) as u64) as *mut $storage,
                                ).with_metadata(core::ptr::null());
                                assert_eq!(args.batch_rank, 0);
                                let choice = runtime.dense_kernel(&args, operation)?.context("singleton GEMM kernel")?;
                                assert_eq!(matches!(choice, MatmulChoice::Alu(_)), small,
                                    "unexpected route {}", choice.name());
                                let work = GemmLaunch::default();
                                // All data spans are live, initialized, disjoint, and
                                // covered by access guards for the typed enqueue.
                                let decision = match &choice {
                                    MatmulChoice::Alu(kernel) | MatmulChoice::Mma { kernel, .. } => {
                                        let plan = runtime.plan(kernel, &args, &work)?;
                                        unsafe { runtime.launch(kernel, &args, &work)?; }
                                        plan
                                    }
                                    MatmulChoice::NarrowMma { kernel, args: narrow } => {
                                        let plan = runtime.plan(kernel, narrow, &work)?;
                                        unsafe { runtime.launch(kernel, narrow, &work)?; }
                                        plan
                                    }
                                };
                                let LaunchDecision::Run(plan) = decision else {
                                    anyhow::bail!("nonempty singleton GEMM skipped");
                                };
                                assert!(plan.config.dynamic_shared_bytes > 0);
                                if small {
                                    let acc = if $half { "f16" } else { "f32" };
                                    let storage = if stringify!($storage) == "BF16" { "bf16" } else { "f16" };
                                    assert_eq!(choice.name(), format!("clumsy_matmul_{storage}_{acc}_bt_small"));
                                    assert_eq!(plan.config.workgroup_size, [32, 1, 1]);
                                    assert_eq!(plan.config.dynamic_shared_bytes, 1024);
                                }
                                selected.push((choice.name(), plan.config.workgroup_count, plan.config.workgroup_size, plan.config.dynamic_shared_bytes));
                                drop(og);
                                let actual = stream.clone_dtoh(&output)?;
                                assert!(actual[..GUARD].iter().chain(actual[GUARD + m * n..].iter()).all(|&x| x == poison));
                                if !varied {
                                    for row in 0..m {
                                        for col in 0..n {
                                            let numerator: i32 = (0..k).map(|p| av(row, p) * bv(p, col)).sum();
                                            assert_eq!(actual[GUARD + row * n + col],
                                                <$storage>::from_f32(numerator as f32 / 64.).to_bits(),
                                                "{} ({row},{col})", choice.name());
                                        }
                                    }
                                }
                                results.push(actual);
                            }
                            assert_eq!(selected[0], selected[1]);
                            assert_eq!(results[0], results[1], "singleton and flat native outputs differ");
                            drop((lg, rg));
                            assert_eq!(stream.clone_dtoh(&lhs)?, a);
                            assert_eq!(stream.clone_dtoh(&rhs)?, b);
                            println!("SINGLETON_GEMM_VALID backend={} storage={} half={} m={m} n={n} k={k} bt={bt} varied={varied} entry={} grid={:?} block={:?} shared={} checked={} guards=true inputs_unchanged=true flat_equal=true",
                                stringify!($backend), stringify!($storage), $half, selected[0].0, selected[0].1,
                                selected[0].2, selected[0].3, m * n);
                        }
                    }
                };
            }
            check!(BF16, false);
            check!(F16, false);
            check!(F16, true);
            Ok(())
        }
    };
}

#[cfg(feature = "cuda")]
singleton!(
    cuda_singleton_batches_use_existing_cooperative_routes,
    cuda,
    CudaContext
);
#[cfg(feature = "hip")]
singleton!(hip_singleton_batches_use_existing_cooperative_routes, hip, HipContext);
