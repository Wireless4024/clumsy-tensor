//! Native selector and launch allocation for transposed narrow ALU fallbacks.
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
    ($name:ident, $backend:ident, $context:ident, $f16_only:literal) => {
        #[test]
        #[ignore = "requires a native GPU and CLUMSY_GEMM_IMAGES with its NN artifact"]
        fn $name() -> Result<()> {
            use clumsy_compute::{
                BF16, F8E4M3FN, F8E5M2, F16, FusedMulAdd,
                launch::LaunchDecision, memory::Global, nn::Gemm,
            };
            use clumsy_kernels::{
                ModuleRuntime, Modules, NN,
                nn::{
                    arguments::WideMatmulArgs,
                    matmul::{GemmLaunch, MatmulChoice, alu::AluMatmulKernel},
                },
                $backend::$context,
            };
            let context = $context::new(0)?;
            let stream = context.new_stream()?;
            let mut modules = Modules::with_images(context, images()?)?;
            let mut runtime = ModuleRuntime::$backend(&NN, &mut modules, &stream);
            let units = runtime.gpu().compute_unit_count as usize;
            assert!(units > 0);
            let legacy = std::env::var_os("CLUMSY_GEMM_EXPECT_LEGACY").is_some();
            macro_rules! check {
                ($storage:ty, $bits:ty, $half:expr, $shared:expr) => {
                    let wide_shared = if $f16_only { 0 } else { $shared };
                    let mut cases = vec![
                        (64usize, 131usize, 64usize, 0usize, 0usize, 0, wide_shared),
                        (65, 128, 17, 0, 0, 1, wide_shared),
                        (64, 128, 64, 1, 0, 0, wide_shared),
                        (64, 128, 64, 0, 1, 0, wide_shared),
                        (63, 128, 17, 0, 0, 0, 0),
                        (64, 127, 17, 0, 0, 0, 0),
                    ];
                    if $f16_only {
                        let n = 128 * units;
                        cases.extend([
                            (64, n + 1, 64, 0, 0, 0, $shared),
                            (65, n + 1, 68, 4, 4, 1, $shared),
                            (64, n - 1, 64, 0, 0, 0, 0),
                            (64, n + 1, 60, 0, 0, 0, 0),
                            (64, n + 1, 65, 0, 0, 0, 0),
                            (64, n + 1, 64, 1, 0, 0, 0),
                            (64, n + 1, 64, 0, 1, 0, 0),
                        ]);
                    }
                    for (m, n, k, aoff, boff, workgroup_count, shared) in cases {
                        const GUARD: usize = 128;
                        let av = |row: usize, p: usize| ((row * 3 + p * 5) % 11) as f32 / 4. - 1.;
                        let bv = |p: usize, col: usize| ((p * 7 + col * 3) % 13) as f32 / 4. - 1.5;
                        let mut a = vec![0x3c as $bits; 2 * GUARD + aoff + m * k];
                        let mut b = vec![0x3c as $bits; 2 * GUARD + boff + n * k];
                        for row in 0..m {
                            for p in 0..k {
                                a[GUARD + aoff + row * k + p] = <$storage>::from_f32(av(row, p)).to_bits();
                            }
                        }
                        for col in 0..n {
                            for p in 0..k {
                                b[GUARD + boff + col * k + p] = <$storage>::from_f32(bv(p, col)).to_bits();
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
                            len: (m * n) as u64,
                            m: m as u64,
                            n: n as u64,
                            k: k as u64,
                            lhs_strides: [k as u64, 1],
                            rhs_strides: [1, k as u64],
                            axes: Global::new(core::ptr::null()),
                            batch_rank: 0,
                        };
                        let op = Gemm { reduced_precision: false, reduced_accumulator_precision: $half };
                        let choice = runtime.dense_kernel(&args, op)?.context("narrow GEMM kernel")?;
                        let MatmulChoice::Alu(kernel) = choice else {
                            anyhow::bail!("N/K tail or alignment rejection unexpectedly selected {}", choice.name());
                        };
                        let ordinary = <$storage>::alu_kernel(op).unwrap();
                        let expected = if !legacy && shared > 0 {
                            format!("{}_bt", ordinary.name())
                        } else {
                            ordinary.name().to_owned()
                        };
                        assert_eq!(kernel.name(), expected);
                        let work = GemmLaunch { workgroup_count };
                        let plan = runtime.plan(&kernel, &args, &work)?;
                        let LaunchDecision::Run(plan) = plan else {
                            anyhow::bail!("nonempty transposed fallback skipped");
                        };
                        let shared = if legacy { 0 } else { shared };
                        assert_eq!(plan.config.dynamic_shared_bytes, shared);
                        if shared > 0 {
                            assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
                        }
                        if workgroup_count > 0 {
                            assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]);
                        }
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
                                    } else {
                                        a.mul_add(b, sum)
                                    };
                                }
                                assert_eq!(actual[GUARD + row * n + col], <$storage>::from_f32(sum).to_bits(),
                                    "{} {m}x{n}x{k} ({row},{col})", kernel.name());
                            }
                        }
                        assert_eq!(stream.clone_dtoh(&lhs)?, a);
                        assert_eq!(stream.clone_dtoh(&rhs)?, b);
                        println!("ALU_BT_AUTO backend={} entry={} m={m} n={n} k={k} aoff={aoff} boff={boff} shared={shared} plan={plan:?}",
                            stringify!($backend), kernel.name());
                    }
                };
            }
            if $f16_only {
                check!(F16, u16, true, 6400);
            } else {
                check!(BF16, u16, false, 6400);
                check!(F8E4M3FN, u8, false, 3328);
                check!(F8E4M3FN, u8, true, 3328);
                check!(F8E5M2, u8, false, 3328);
                check!(F8E5M2, u8, true, 3328);
            }
            Ok(())
        }
    };
}
#[cfg(feature = "cuda")]
native!(cuda_transposed_narrow_alu_fallbacks, cuda, CudaContext, false);
#[cfg(feature = "cuda")]
native!(cuda_transposed_f16_half_alu_fallbacks, cuda, CudaContext, true);
#[cfg(feature = "hip")]
native!(hip_transposed_narrow_alu_fallbacks, hip, HipContext, false);
#[cfg(feature = "hip")]
native!(hip_transposed_f16_half_alu_fallbacks, hip, HipContext, true);
